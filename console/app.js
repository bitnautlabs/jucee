(() => {
'use strict';

const params = new URLSearchParams(location.search);
const MOCK = params.get('mock') === '1';
const SETUP_ASKED = params.get('setup') === '1';
const API_BASE = params.get('api')
  ? params.get('api').replace(/\/+$/, '') + '/'
  : MOCK ? new URL('mock/', location.href).href
  : new URL('/', location.href).href;
const POLL_MS = Math.max(50, parseInt(params.get('poll') || '2000', 10) || 2000);

const CONSOLE_GIT = (() => {
  const meta = document.querySelector('meta[name="console-git"]');
  return meta ? meta.getAttribute('content') : null;
})();
const CONSOLE_VERSION = (() => {
  const m = document.querySelector('meta[name="console-version"]');
  return m ? m.getAttribute('content') : null;
})();

async function checkConsoleVersion() {
  if (!CONSOLE_VERSION) return;
  if (chat.sending) return;
  if (loginShown) return;
  try {
    const res = await fetch(urlFor('console-version'), { cache: 'no-store' });
    if (!res.ok) return;
    const body = JSON.parse(await res.text());
    if (body && body.version && body.version === CONSOLE_VERSION) {
      ui.staleBuild = false;
    }
    if (body && body.version && body.version !== CONSOLE_VERSION) {
      let last = 0, tries = 0;
      try {
        last = Number(sessionStorage.getItem('ds4-console-reloaded') || 0);
        tries = Number(sessionStorage.getItem('ds4-console-reloads') || 0);
      } catch (e) { }
      const now = Date.now();
      if (now - last > 5000) {
        try {
          sessionStorage.setItem('ds4-console-reloaded', String(now));
          sessionStorage.setItem('ds4-console-reloads', String(tries + 1));
        } catch (e) { }
        ui.staleBuild = false;
        location.reload();
        return;
      }
      ui.staleBuild = tries > 2;
    }
  } catch (e) { }
}
const STALE_MS = 5000;
const START_TAB = params.get('tab');

const TABS = {
  topology: 'Topology',
  models: 'Models',
  chat: 'Chat',
  bench: 'Benchmark',
  metrics: 'Metrics',
  requests: 'Requests',
  logs: 'Logs',
  engine: 'Engine settings',
};

const ui = {
  servedBy: null,
  removeModel: null,
  workspaceEmpty: null,
  busyAction: null,
  fetchingRun: null,
  fetchingRunAt: 0,
  pendingTransfer: null,
  addOpen: false,
  fetchOpen: false,
  fetchTouched: false,
  kind: 'configured',
  placement: 'single',
  placementAuto: false,
  blend: null,
  blendNameEditing: false,
  blendNameFor: null,
  blendRenameNote: '',
  blendRenameTone: '',
  streamRun: null,
  streamRunFor: null,
  ctxRun: null,
  ctxRunFor: null,
  ngramRun: null,
  ngramRunFor: null,
  logsNode: 'self',
  logsAll: false,
  logsVoice: 'all',
  logsFollow: true,
  logsSearch: '',
  logsLevel: 'all',
  chartView: 'prefill',
  chartMeasure: 'share',
  chartScale: 'log',
  modelsSearch: '',
  selected: null,
  pickerOpen: false,
  pickerSearch: '',
  pickerShowUnavailable: false,
  modelHover: null,
  machOpen: false,

  configId: null,
  configBuiltFor: null,
  configNote: '',
  configTone: '',
  nameEditing: false,
  fetchNote: '',

  tab: TABS[START_TAB] ? START_TAB : 'topology',
  node: null,
  members: null,
  failoverSeen: null,
  bannerShut: null,
  stopAsked: new Map(),
  startAsked: new Map(),
  queuedLaunch: false,
  search: '',
  errorsOnly: false,
  reqClient: '',
  live: 'connecting',
  lastPollAt: 0,
  updateStagedAt: 0,
  lastSeq: 0,
  error: null,
  errorDetail: null,
};

const URL_STATE = [
  ['q', () => ui.search.trim(), (v) => { ui.search = v; }],
  ['mq', () => ui.modelsSearch.trim(), (v) => { ui.modelsSearch = v; }],
  ['logq', () => ui.logsSearch.trim(), (v) => { ui.logsSearch = v; }],
  ['kind', () => (ui.kind === 'configured' ? '' : ui.kind), (v) => { ui.kind = v; }],
  ['level', () => (ui.logsLevel === 'all' ? '' : ui.logsLevel), (v) => { ui.logsLevel = v; }],
  ['source', () => (ui.logsVoice === 'all' ? '' : ui.logsVoice), (v) => { ui.logsVoice = v; }],
  ['log', () => (ui.logsAll ? 'all' : ''), (v) => { ui.logsAll = v === 'all'; }],
  ['errors', () => (ui.errorsOnly ? '1' : ''), (v) => { ui.errorsOnly = v === '1'; }],
];

function readUrlState() {
  for (const [key, , set] of URL_STATE) {
    const value = params.get(key);
    if (value !== null && value !== '') set(value);
  }
}

function seedControlsFromState() {
  const seed = (id, value, prop) => {
    const el = $(id);
    if (el && value) el[prop || 'value'] = value;
  };
  seed('search', ui.search);
  seed('models-search', ui.modelsSearch);
  seed('logs-search', ui.logsSearch);
  seed('logs-level', ui.logsLevel);
  seed('logs-voice', ui.logsVoice);
  seed('logs-scope', ui.logsAll ? 'all' : 'current');
  seed('models-kind', ui.kind === 'blend' ? '' : ui.kind);
}

function writeUrlState(tab) {
  try {
    const next = new URL(location.href);
    next.searchParams.set('tab', tab || ui.tab);
    for (const [key, get] of URL_STATE) {
      const value = get();
      if (value) next.searchParams.set(key, value);
      else next.searchParams.delete(key);
    }
    history.replaceState(null, '', next);
  } catch (e) { }
}
readUrlState();

let state = null;
let flags = {};
let sup = null;
let registry = null;
let scan = null;
let catalog = null;
let catalogPlan = null;
let catalogPlanKey = '';
let catalogPlanSeq = 0;
const lastAnswer = {};
let dl = null;
let partials = null;
let partialConfirm = null;
let partialBusy = null;
let slices = null;
let sliceConfirm = null;
let sliceBusy = null;
let hfSaved = null;
let hfWrote = false;
let selfPull = null;
let peers = null;
let logs = null;
let peerInfo = {};
let peerInfoByEndpoint = new Map();
let peersAbsent = false;
let dlOptimisticAt = 0;
let dlWasActive = null;
let pollTimer = 0;
let staleTimer = 0;

const $ = (id) => document.getElementById(id);
const DASH = '\u2014';
const RDMA_SWITCH = 'it is switched on once, in System Settings > Privacy & Security > Developer Tools '
  + 'on macOS 27 or in macOS Recovery (rdma_ctl enable in its Terminal) on macOS 26, then restart.';

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

function awaitingFirstAnswer() {
  return state === null && !ui.error;
}

function thisMachineRunning() {
  return runUp((sup && sup.instance) || null);
}

function planIncludes(answer, id) {
  const plan = planOf(answer);
  return !!(plan && id && plan.per.has(id) && !plan.leftOut.has(id));
}

function releaseSelectionForRunElsewhere(runIncludesHere) {
  if (ui.benchSetupOn || runIncludesHere || thisMachineRunning()) return;
  dropBlend();
  clearRunCtx();
  ui.selected = null;
  saveSelected(null);
}

const BANNER_DISMISSED_KEY = 'ds4-banner-dismissed-v1';

function isPersistentBannerKey(key) {
  return typeof key === 'string' && key.startsWith('wired-high:');
}

function readDismissedBanners() {
  try {
    const arr = JSON.parse(localStorage.getItem(BANNER_DISMISSED_KEY) || '[]');
    return new Set(Array.isArray(arr) ? arr.filter((x) => typeof x === 'string' && x) : []);
  } catch (e) {
    return new Set();
  }
}

function dismissPersistentBanner(key) {
  if (!isPersistentBannerKey(key)) return;
  try {
    const arr = Array.from(readDismissedBanners());
    if (!arr.includes(key)) arr.push(key);
    localStorage.setItem(BANNER_DISMISSED_KEY, JSON.stringify(arr.slice(-32)));
  } catch (e) { }
}

function bannerKey(severity, text) {
  return severity + '|' + text;
}

function failedLaunchText(inst) {
  const said = String(inst.lastError || '').trim();
  if (!said) return 'The model stopped.';
  return sentenceCase(said) + (/[.!?]$/.test(said) ? '' : '.');
}

function failoverCoversFailure(handOn, inst) {
  if (!handOn || !inst || inst.state !== 'failed') return false;
  if (inst.lostMachine && inst.lostMachine === handOn.failover.lost) return true;
  const selfName = (sup && sup.node && (sup.node.friendlyName || sup.node.host)) || '';
  return !!(selfName && handOn.failover.lost === selfName
    && (!inst.modelId || !handOn.run.model || handOn.run.model === inst.modelId));
}

function failedLaunchShown(inst) {
  return !!inst && inst.state === 'failed'
    && !failoverCoversFailure(failoverRun(), inst)
    && ui.bannerShut !== bannerKey('error', failedLaunchText(inst));
}

function showWait(box, label) {
  if (box.firstElementChild && box.firstElementChild.classList.contains('view-wait')) return;
  clear(box);
  const w = el('div', 'view-wait');
  w.setAttribute('role', 'status');
  w.setAttribute('aria-label', label);
  w.append(waitMark());
  box.append(w);
}

function showEmpty(box, text) {
  const first = box.firstElementChild;
  if (first && first.classList.contains('view-empty') && first.textContent === text) return;
  clear(box);
  box.append(el('div', 'view-empty', text));
}

function waitMark(cls) {
  const wrap = el('span', 'wait-mark jucee-mascot' + (cls ? ' ' + cls : ''));
  wrap.setAttribute('aria-hidden', 'true');
  const img = el('img', 'jucee-mascot-hop');
  img.src = 'jucee-bounce.svg';
  img.alt = '';
  img.draggable = false;
  wrap.append(el('span', 'jucee-mascot-shadow'), img);
  return wrap;
}

const userTouched = new Set();
const pendingUserState = new WeakMap();
const scrollKept = new Map();
let scrollRestoreQueued = false;
let userStateGiving = 0;

function noteUserTouch(e) {
  const target = e.target === document ? document.scrollingElement : e.target;
  if (target && target.nodeType === 1) userTouched.add(target);
}

function keepScrollAround(node) {
  for (let n = node; n && n.nodeType === 1; n = n.parentElement) {
    if (!userTouched.has(n) || scrollKept.has(n)) continue;
    scrollKept.set(n, [n.scrollLeft, n.scrollTop]);
  }
  if (scrollKept.size && !scrollRestoreQueued) {
    scrollRestoreQueued = true;
    queueMicrotask(() => { queueMicrotask(restoreKeptScroll); });
  }
}

function restoreKeptScroll() {
  if (userStateGiving > 0) { queueMicrotask(restoreKeptScroll); return; }
  scrollRestoreQueued = false;
  for (const [n, [left, top]] of scrollKept) {
    if (!n.isConnected) continue;
    if (n.scrollTop < top) n.scrollTop = top;
    if (n.scrollLeft < left) n.scrollLeft = left;
  }
  scrollKept.clear();
}

document.addEventListener('scroll', noteUserTouch, true);
document.addEventListener('toggle', noteUserTouch, true);

function pathFrom(root, node) {
  const path = [];
  for (let n = node; n && n !== root; n = n.parentNode) {
    if (!n.parentNode) return null;
    path.push([Array.prototype.indexOf.call(n.parentNode.childNodes, n), n.nodeName]);
  }
  return path.reverse();
}

function nodeAt(root, path) {
  let n = root;
  for (const [index, name] of path || []) {
    n = n && n.childNodes[index];
    if (!n || n.nodeName !== name) return null;
  }
  return n;
}

function takeUserState(root) {
  const scroll = [], open = [];
  for (const n of userTouched) {
    if (!n.isConnected) { userTouched.delete(n); continue; }
    if (n === root || !root.contains(n)) continue;
    const path = pathFrom(root, n);
    if (!path) continue;
    if (n.tagName === 'DETAILS') open.push([path, n.open]);
    if (n.scrollLeft || n.scrollTop) scroll.push([path, n.scrollLeft, n.scrollTop]);
  }
  let focus = null;
  const active = document.activeElement;
  if (active && active !== root && root.contains(active)) {
    focus = { path: pathFrom(root, active), start: null, end: null };
    try { focus.start = active.selectionStart; focus.end = active.selectionEnd; } catch (e) { }
  }
  let selection = null;
  const sel = typeof window.getSelection === 'function' ? window.getSelection() : null;
  if (sel && sel.rangeCount && !sel.isCollapsed && root.contains(sel.anchorNode) && root.contains(sel.focusNode)) {
    selection = { anchor: pathFrom(root, sel.anchorNode), anchorOffset: sel.anchorOffset,
      focus: pathFrom(root, sel.focusNode), focusOffset: sel.focusOffset };
  }
  return scroll.length || open.length || focus || selection ? { scroll, open, focus, selection } : null;
}

function giveUserState(root, kept) {
  for (const [path, open] of kept.open) {
    const n = nodeAt(root, path);
    if (n && n.tagName === 'DETAILS' && n.open !== open) n.open = open;
  }
  for (const [path, left, top] of kept.scroll) {
    const n = nodeAt(root, path);
    if (!n || n.scrollLeft || n.scrollTop) continue;
    n.scrollLeft = left;
    n.scrollTop = top;
    userTouched.add(n);
  }
  const active = document.activeElement;
  if (kept.focus && (!active || active === document.body)) {
    const n = nodeAt(root, kept.focus.path);
    if (n && typeof n.focus === 'function') {
      n.focus({ preventScroll: true });
      try { if (kept.focus.start !== null) n.setSelectionRange(kept.focus.start, kept.focus.end); } catch (e) { }
    }
  }
  const sel = kept.selection && typeof window.getSelection === 'function' ? window.getSelection() : null;
  if (sel && (!sel.rangeCount || sel.isCollapsed)) {
    const a = nodeAt(root, kept.selection.anchor), f = nodeAt(root, kept.selection.focus);
    const room = (n) => (n.nodeType === 3 ? n.length : n.childNodes.length);
    if (a && f) {
      try {
        sel.setBaseAndExtent(a, Math.min(kept.selection.anchorOffset, room(a)),
          f, Math.min(kept.selection.focusOffset, room(f)));
      } catch (e) { }
    }
  }
}

function clear(node) {
  keepScrollAround(node);
  if (!pendingUserState.has(node)) {
    const kept = takeUserState(node);
    if (kept) {
      pendingUserState.set(node, kept);
      userStateGiving++;
      queueMicrotask(() => {
        userStateGiving--;
        pendingUserState.delete(node);
        giveUserState(node, kept);
      });
    }
  }
  while (node.firstChild) node.removeChild(node.firstChild);
}

function clearKeepingOpen(node) {
  const open = new Set([...node.querySelectorAll('details[open] > summary')]
    .map((s) => s.textContent));
  clear(node);
  return () => {
    if (!open.size) return;
    node.querySelectorAll('details > summary').forEach((s) => {
      if (open.has(s.textContent)) s.parentElement.open = true;
    });
  };
}

function measured(v) {
  return typeof v === 'number' && isFinite(v) ? v : null;
}

const nfInt = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const nfOne = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const nfDecimals = new Map();
const clockFormat = new Intl.DateTimeFormat(undefined, {
  hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
});
const updatedFormat = new Intl.DateTimeFormat(undefined, {
  month: 'short', day: 'numeric', year: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
});

function fmtInt(v) { return v === null ? DASH : nfInt.format(Math.round(v)); }
function fmtDec(v, d) {
  if (v === null) return DASH;
  let f = nfDecimals.get(d);
  if (!f) {
    f = new Intl.NumberFormat(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
    nfDecimals.set(d, f);
  }
  return f.format(v);
}
function fmtBytes(v) {
  if (v === null) return DASH;
  if (v <= 0) return '0 B';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
  let i = 0, n = v;
  while (i < units.length - 1) {
    const whole = n >= 100 || i === 0;
    const shown = whole ? Math.round(n) : Math.round(n * 10) / 10;
    if (shown < 1024) return (whole ? nfInt : nfOne).format(shown) + ' ' + units[i];
    n /= 1024; i += 1;
  }
  return nfInt.format(Math.round(n)) + ' ' + units[i];
}

function fmtWatts(v) {
  return Math.round(v) + ' W';
}

function fmtCelsius(v) {
  return Math.round(v) + ' \u00b0C';
}

function fmtBytesPair(a, b) {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
  let i = 0, n = b;
  while (i < units.length - 1 && Math.round(n) >= 1024) { n /= 1024; i += 1; }
  const div = Math.pow(1024, i);
  const part = (bytes) => {
    const v = bytes / div;
    return (v >= 100 ? nfInt : nfOne).format(v >= 100 ? Math.round(v) : Math.round(v * 10) / 10);
  };
  return part(a) + ' / ' + part(b) + ' ' + units[i];
}
function fmtDuration(s) {
  if (s === null) return DASH;
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600),
        m = Math.floor((s % 3600) / 60);
  if (d) return d + 'd ' + h + 'h';
  if (h) return h + 'h ' + m + 'm';
  if (m) return m + 'm ' + (s % 60) + 's';
  return s + 's';
}
function fmtClock(unixSeconds) {
  return unixSeconds === null ? DASH : clockFormat.format(unixSeconds * 1000);
}
function fmtSecSince(unixSeconds) {
  const now = Date.now() / 1000;
  const delta = Math.max(0, Math.round(now - unixSeconds));
  if (delta < 60) return delta + 's ago';
  if (delta < 3600) return Math.floor(delta / 60) + 'm ago';
  if (delta < 86400) return Math.floor(delta / 3600) + 'h ago';
  const at = new Date(unixSeconds * 1000);
  const opts = { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' };
  if (at.getFullYear() !== new Date().getFullYear()) opts.year = 'numeric';
  return at.toLocaleString(undefined, opts);
}

const GLYPHS = {
  ok: 'M4 12.5l5 5L20 6.5',
  warn: 'M12 4l9 16H3zM12 10v4m0 3v.5',
  error: 'M12 3a9 9 0 100 18 9 9 0 000-18zm0 5v5m0 3v.5',
  unknown: 'M9.2 9a2.9 2.9 0 015.6 1c0 2-2.8 2.3-2.8 4.2m0 2.6v.5',
  disabled: 'M12 3a9 9 0 100 18 9 9 0 000-18zM5.6 5.6l12.8 12.8',
};

function glyph(kind) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'glyph glyph-' + kind);
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', GLYPHS[kind] || GLYPHS.unknown);
  svg.appendChild(path);
  return svg;
}

function stateNode(kind, text, title) {
  const wrap = el('span', 'state');
  wrap.appendChild(glyph(kind));
  const chip = el('span', 'chip chip-' + (kind === 'ok' ? 'ok' : kind === 'warn' ? 'warn'
    : kind === 'error' ? 'err' : 'unknown'), text);
  if (title) chip.title = title;
  wrap.appendChild(chip);
  return wrap;
}

function unavailable(reason) {
  const chip = el('span', 'chip chip-unknown', 'unavailable');
  chip.title = reason || 'There\'s no supported source for this value on this server.';
  return chip;
}

function selfId() {
  if (state && state.nodeId) return state.nodeId;
  if (sup && sup.nodeId) return sup.nodeId;
  if (peers && peers.thisNode) return peers.thisNode;
  return null;
}

function nodeIdentity(nodeId) {
  const ids = (state && state.nodeIdentities) || {};
  if (ids[nodeId]) return ids[nodeId];
  const peer = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .find((p) => peerNodeId(p) === nodeId);
  if (peer) {
    const payload = peerPayload(peer) || {};
    const n = payload.node || {};
    if (n.friendlyName || n.chipId) {
      return { friendlyName: n.friendlyName, modelId: n.modelId, chipId: n.chipId,
               productName: n.productName, osVersion: n.osVersion };
    }
  }
  if (nodeId && nodeId === selfId() && sup && sup.node) {
    return {
      friendlyName: sup.node.friendlyName,
      modelId: sup.node.modelId,
      chipId: sup.node.chipId,
      productName: sup.node.productName,
      osVersion: sup.node.osVersion,
      identitySource: sup.node.identityPersisted ? 'persisted' : 'ephemeral',
    };
  }
  return {};
}

function nodeLabel(nodeId) {
  const id = nodeIdentity(nodeId);
  if (id.friendlyName) return id.friendlyName;
  if (id.modelId) return id.modelId;
  if (!nodeId) return DASH;
  return nodeId.slice(0, 8);
}

function urlFor(path) {
  return API_BASE + path;
}

const READ_TIMEOUT_MS = 20000;
async function getJSON(path) {
  const ctl = typeof AbortController === 'function' ? new AbortController() : null;
  const timer = ctl ? setTimeout(() => ctl.abort(), READ_TIMEOUT_MS) : null;
  let res;
  try {
    res = await fetch(urlFor(path), {
      cache: 'no-store',
      headers: { Accept: 'application/json' },
      signal: ctl ? ctl.signal : undefined,
    });
  } finally {
    if (timer) clearTimeout(timer);
  }
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    let payload = null;
    if (body) { try { payload = JSON.parse(body); } catch (e) { payload = null; } }
    const code = payload && payload.error && payload.error.code;
    if (res.status === 401 && (code === 'login_required' || code === 'unsigned' || /"(login_required|unsigned)"/.test(body))) {
      requireLogin();
    }
    const fromServer = payload && payload.error && payload.error.message;
    const err = new Error(fromServer || (res.status === 404
      ? 'This server doesn\'t offer ' + path + '.'
      : 'The server couldn\'t provide ' + path + '.'));
    err.status = res.status;
    err.detail = path + ' \u2192 HTTP ' + res.status;
    console.warn(err.detail);
    throw err;
  }
  const text = await res.text();
  const seen = lastAnswer[path];
  if (seen && seen.text === text) return seen.value;
  try {
    const value = JSON.parse(text);
    lastAnswer[path] = { text, value };
    return value;
  } catch (e) {
    const err = new Error(path + ' returned something that isn\'t valid JSON.');
    err.detail = 'expected JSON from ' + path + ', first bytes: ' + text.slice(0, 120);
    console.warn(err.detail);
    throw err;
  }
}

async function postJSON(path, body, method) {
  const headers = body === undefined ? {} : { 'Content-Type': 'application/json' };
  const res = await fetch(urlFor(path), {
    method: method || (body === undefined ? 'POST' : 'POST'),
    cache: 'no-store',
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let payload = null;
  if (text) {
    try { payload = JSON.parse(text); } catch (e) { payload = null; }
  }
  if (!res.ok) {
    const code = payload && payload.error && payload.error.code;
    if (res.status === 401 && (code === 'login_required' || code === 'unsigned') && path !== 'login') requireLogin();
    const fromServer = payload && payload.error && payload.error.message;
    const err = new Error(fromServer || text.slice(0, 200)
      || ('That didn\u2019t work: the server answered with error ' + res.status + '.'));
    err.status = res.status;
    throw err;
  }
  return payload;
}

const dialogInvokers = new WeakMap();
const PRESSABLE = 'button, a[href], summary, input, select, textarea, '
  + '[role="button"], [role="radio"], [role="tab"], [role="menuitem"], [role="option"], tr[tabindex]';
let lastPress = null, lastPressAt = 0, lastPressByKey = false;
document.addEventListener('click', (e) => {
  lastPress = e.target && e.target.closest ? e.target.closest(PRESSABLE) : null;
  lastPressAt = Date.now();
  lastPressByKey = e.detail === 0;
}, true);

let pointerDownAt = 0;
document.addEventListener('pointerdown', () => { pointerDownAt = Date.now(); }, true);
document.addEventListener('focusin', (e) => {
  const t = e.target;
  if (!t || !t.classList) return;
  t.classList.toggle('focus-by-pointer', Date.now() - pointerDownAt < 500);
}, true);

function openDialog(dialog, invoker) {
  if (!dialog || dialog.open) return;
  const now = Date.now() - lastPressAt < 1000;
  dialogInvokers.set(dialog, {
    control: invoker !== undefined ? invoker : (now ? lastPress : null),
    byKey: invoker !== null && now && lastPressByKey,
  });
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', '');
}

function closeDialog(dialog) {
  if (!dialog || !dialog.open) return;
  if (typeof dialog.close === 'function') dialog.close();
  else dialog.removeAttribute('open');
  giveFocusBack(dialog);
}

function giveFocusBack(dialog) {
  const opened = dialogInvokers.get(dialog);
  if (!opened || dialog.open) return;
  dialogInvokers.delete(dialog);
  const invoker = opened.control;
  if (opened.byKey && invoker && invoker.isConnected && !invoker.disabled && !invoker.closest('[hidden]')) {
    invoker.focus({ preventScroll: true });
    if (document.activeElement === invoker) return;
  }
  const at = document.activeElement;
  const keptField = !!at && !at.closest('dialog') && at.matches('input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=button]):not([type=submit]), '
    + 'textarea, [contenteditable="true"]');
  if (at && at !== document.body && !at.closest('dialog[open]') && !keptField && typeof at.blur === 'function') at.blur();
}

let loginShown = false;
let autoLoginTried = false;
function showLoginDialog() {
  if (loginShown) return;
  const dialog = $('login-dialog');
  if (!dialog) return;
  loginShown = true;
  stopPolling();
  document.body.classList.add('locked');
  const host = location.hostname || '';
  const local = !host || ['127.0.0.1', 'localhost', '::1', '[::1]'].includes(host);
  const title = $('login-title');
  if (title) title.textContent = local ? 'Log in' : 'Log in to ' + host;
  const back = $('login-back');
  if (back) back.hidden = !(window.juceeSetupWindow && !local);
  $('login-error').hidden = true;
  openDialog(dialog, null);
  $('login-key').focus();
}
function requireLogin() {
  if (loginShown) return;
  const host = location.hostname || '';
  const local = !host || ['127.0.0.1', 'localhost', '::1', '[::1]'].includes(host);
  const bridge = window.juceeSetupWindow && !local ? window.webkit?.messageHandlers?.juceeSetup : null;
  if (bridge && !autoLoginTried) {
    autoLoginTried = true;
    stopPolling();
    bridge.postMessage('autologin');
    return;
  }
  showLoginDialog();
}
window.__juceeAutoLogin = async (link) => {
  if (link) {
    try {
      await postJSON('login', { link, remember: true });
      autoLoginTried = false;
      startPolling();
      return;
    } catch (e) { }
  }
  showLoginDialog();
};
function wireLogin() {
  const form = $('login-form');
  if (!form) return;
  const back = $('login-back');
  if (back) {
    back.addEventListener('click', () => {
      const bridge = window.webkit?.messageHandlers?.juceeSetup;
      if (bridge) bridge.postMessage('home');
      else history.back();
    });
  }
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const key = $('login-key').value.trim();
    if (!key) return;
    $('login-go').disabled = true;
    try {
      await postJSON('login', { key, remember: $('login-remember').checked });
      loginShown = false;
      document.body.classList.remove('locked');
      $('login-key').value = '';
      closeDialog($('login-dialog'));
      startPolling();
    } catch (err) {
      $('login-error').textContent = err.message;
      $('login-error').hidden = false;
      $('login-key').select();
    } finally {
      $('login-go').disabled = false;
    }
  });
  $('login-dialog').addEventListener('cancel', (e) => e.preventDefault());
}

async function consumeLoginLink() {
  const link = params.get('login');
  if (!link || MOCK) return;
  try { await postJSON('login', { link }); } catch (e) { }
  const u = new URL(location.href);
  u.searchParams.delete('login');
  history.replaceState(null, '', u.pathname + u.search + u.hash);
}

const cluster = { keyed: false, link: '', linkAt: 0 };
function localThunderboltNeedsSetup() {
  const tb = window.juceeThunderbolt;
  if (!tb || !pageIsOwnWindow()) return false;
  if (tb.needed === true || tb.checked === false) return true;
  return !!(sup && sup.thunderbolt && sup.thunderbolt.ready === false && tb.needed !== false);
}

function finishJoinedSetup() {
  if (localThunderboltNeedsSetup()) {
    if (!setup.step) openSetup(null, false);
    setup.icloudFinish = true;
    setupGo('thunderbolt');
  } else if (setup.step) {
    closeSetup();
  }
}

function syncClusterKeyed(sp) {
  if (!sp) return;
  cluster.keyed = !!sp.clusterKeyed;
  if ((!cluster.keyed || joining.open) && pageIsOwnWindow()) pollJoin();
  if (setup.autoOpened && setup.step === 'welcome' && !MOCK
      && sp.clusterKeyed && sp.account && sp.account.status === 'available' && sp.account.cluster === 'same'
      && setupMacs().some((m) => !m.self)) {
    setup.autoOpened = false;
    finishJoinedSetup();
  }
  if (cluster.keyed && Date.now() - cluster.linkAt > 30000) {
    cluster.linkAt = Date.now();
    getJSON('cluster/login-link').then((r) => { cluster.link = (r && r.link) || ''; }).catch(() => {});
  }
}
function wireApiKey() {
  document.addEventListener('click', (e) => {
    const a = e.target.closest && e.target.closest('a[href]');
    if (!a || !cluster.keyed || !cluster.link) return;
    let u;
    try { u = new URL(a.getAttribute('href'), location.href); } catch (err) { return; }
    if (u.host === location.host || u.pathname !== '/' || !/^https?:$/.test(u.protocol)) return;
    u.searchParams.set('login', cluster.link);
    a.href = u.href;
  }, true);
}

const NO_MODEL = Symbol('no_model');
let lastSelfRunningId = null;

async function pollOnce() {
  if (MOCK) {
    const variant = params.get('variant');
    let s = null;
    const [sp, f] = await Promise.all([
      getJSON('supervisor.json').catch(() => null),
      getJSON('flags.json'),
    ]);
    try {
      s = await getJSON(variant ? 'state.' + variant + '.json' : 'state.json');
    } catch (err) {
      if (err && err.status === 503 && isSupervisor(sp)) s = null;
      else throw err;
    }
    const mm = await getJSON('models.json').catch(() => null);
    const cat = catalog || await getJSON('catalog.json').catch(() => null);
    const d = await getJSON('download.json').catch(() => null);
    const pp = await getJSON('peers.json').catch(() => null);
    const sc = await getJSON('scan.json').catch(() => null);
    const spl = await getJSON('pull.json').catch(() => null);
    const lg = ui.tab === 'logs'
      ? await getJSON('logs' + (ui.logsAll ? '?all=1' : '')).catch(() => null)
      : null;
    const pinfo = await getJSON('peerinfo.json').catch(() => null);
    return { sup: sp, state: s, flags: f, registry: mm, peerInfo: pinfo,
             catalog: cat, download: d, peers: pp, scan: sc, logs: lg, selfPull: spl };
  }
  let stateErr = null;
  let supErr = null;
  const knownSup = isSupervisor(sup);
  const quiet = ui.live === 'noapi';
  const supish = knownSup || (!sup && !quiet);
  const downloading = !!(dl && (dl.active || dl.state === 'queued' || (Array.isArray(dl.queue) && dl.queue.length > 0)));
  const wantsDl = knownSup && !quiet && (downloading || !!ui.pendingUpdateLaunch || ui.tab === 'models' || setup.step === 'download');
  const wantsPeers = !quiet && !peersAbsent;
  const wantsModels = supish && !quiet &&
    (ui.tab === 'models' || ui.tab === 'bench' || ui.pickerOpen || !!ui.selected || !!setup.step);
  const wantsScan = wantsModels && !scan;
  const wantsCatalog = wantsModels && !catalog;
  const wantsLogs = knownSup && !quiet && ui.tab === 'logs';
  const wantsPeersInfo = !quiet;
  const wantsState = !knownSup || !!(sup && runHasEngine(sup.instance));
  let [sp, s, f, mm, d, cat, pp, sc, lg, pinfo, selfpl] = await Promise.all([
    quiet ? Promise.resolve(null) : getJSON('supervisor').catch((err) => { supErr = err; return sup; }),
    wantsState ? getJSON('state').catch((err) => { stateErr = err; return null; }) : Promise.resolve(null),
    quiet ? Promise.resolve(null) : getJSON('v1/feature-flags').catch(() => null),
    supish && (ui.tab === 'models' || ui.pickerOpen || !registry)
      ? getJSON('models').catch(() => null) : Promise.resolve(registry),
    wantsDl ? getJSON('models/download').catch(() => dl) : Promise.resolve(dl),
    wantsCatalog ? getJSON('models/catalog').catch(() => catalog)
                 : Promise.resolve(catalog),
    wantsPeers ? getJSON('peers').catch((err) => {
      if (err && err.status === 404) peersAbsent = true;
      return null;
    }) : Promise.resolve(peers),
    wantsScan ? getJSON('models/scan').catch(() => scan) : Promise.resolve(scan),
    wantsLogs ? getJSON(ui.logsAll ? 'logs?all=1' : 'logs').catch(() => null)
              : Promise.resolve(logs),
    wantsPeersInfo ? fetchPeerInfo() : Promise.resolve(null),
    knownSup && !quiet ? getJSON('models/pull').catch(() => selfPull)
                       : Promise.resolve(selfPull),
  ]);
  if (!wantsState && sp && runHasEngine(sp.instance)) {
    s = await getJSON('state').catch((err) => { stateErr = err; return null; });
  }
  if (s === null && stateErr) {
    const noStateHere = stateErr.status === 503 || stateErr.status === 502;
    if (!noStateHere || !isSupervisor(sp)) throw stateErr;
  }
  if (!quiet && supErr && (!wantsState || s === null)) throw supErr;
  return { sup: sp, state: s, flags: f, registry: mm,
           catalog: cat, download: d, peers: pp, scan: sc, logs: lg,
           peerInfo: pinfo?.byNode, peerInfoByEndpoint: pinfo?.byEndpoint, selfPull: selfpl };
}

function peerSupervisorKey(p) {
  return JSON.stringify([peerNodeId(p), p.host, p.port]);
}

function peerSupervisorMatches(p, status) {
  return isSupervisor(status) && (!p.nodeId || !status.nodeId || p.nodeId === status.nodeId);
}

async function fetchPeerInfo() {
  const out = {};
  const byEndpoint = new Map();
  const list = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  for (const p of list) {
    if (p.self || p.offline) continue;
    const status = p.probe?.supervisor;
    if (!isSupervisor(status)) continue;
    const info = Object.assign({ reachable: true }, status);
    out[peerNodeId(p)] = info;
    if (!cluster.keyed && benchPeerEligible(p) && peerSupervisorMatches(p, status)) {
      byEndpoint.set(peerSupervisorKey(p), info);
    }
  }
  const here = cluster.keyed ? [] : list.filter((p) => !p.self && !p.offline && p.host && p.port);
  await Promise.all(here.map(async (p) => {
    const key = peerNodeId(p);
    const needsNode = !out[key];
    const endpoint = benchPeerEligible(p) && !peerSupervisorMatches(p, p.probe.supervisor) ? peerSupervisorKey(p) : null;
    if (!needsNode && !endpoint) return;
    const url = '/peer/supervisor?host=' + encodeURIComponent(p.host) + '&port=' + encodeURIComponent(p.port);
    try {
      const ctl = typeof AbortController === 'function' ? new AbortController() : null;
      const timer = ctl ? setTimeout(() => ctl.abort(), 2500) : null;
      const res = await fetch(url, { cache: 'no-store', signal: ctl ? ctl.signal : undefined });
      if (timer) clearTimeout(timer);
      if (!res.ok) {
        if (needsNode && !out[key]) out[key] = { reachable: false, status: res.status };
        return;
      }
      const body = await res.json();
      const info = Object.assign({ reachable: true }, body);
      if (needsNode) out[key] = info;
      if (endpoint && peerSupervisorMatches(p, body)) {
        byEndpoint.set(endpoint, info);
      }
    } catch (e) {
      const prev = needsNode && peerInfo[key];
      if (prev && prev.reachable) out[key] = prev;
      const endpointPrev = endpoint && peerInfoByEndpoint.get(endpoint);
      if (endpointPrev) byEndpoint.set(endpoint, endpointPrev);
    }
  }));
  return { byNode: out, byEndpoint };
}

function isSupervisor(payload) {
  return !!payload && payload.role === 'supervisor';
}

let floorProbed = false, floorModel = undefined;
async function probeFloor() {
  if (floorProbed) return floorModel;
  floorProbed = true;
  try {
    const res = await fetch(urlFor('v1/models'), {
      cache: 'no-store', headers: { Accept: 'application/json' },
    });
    if (!res.ok) { floorModel = null; return floorModel; }
    const body = JSON.parse(await res.text());
    const m = Array.isArray(body && body.data) ? body.data[0] : null;
    floorModel = m ? { id: m.id || '?', name: m.name || m.id || '?' } : {};
  } catch (e) { floorModel = null; }
  return floorModel;
}

let tickStarted = 0;
let tickLanded = 0;
let tickStartedAt = 0;
async function tick() {
  if (loginShown) return;
  const mine = ++tickStarted;
  tickStartedAt = Date.now();
  try {
    const next = await pollOnce();
    if (mine < tickLanded) return;
    tickLanded = mine;
    sup = next.sup;
    const servedBy = sup && sup.build ? sup.build.git : null;
    if (servedBy && ui.servedBy && servedBy !== ui.servedBy) {
      scan = null;
      catalog = null;
      catalogPlan = null;
      catalogPlanKey = '';
      next.scan = null;
      next.catalog = null;
      invalidateRegistry();
      invalidateFetch();
    }
    if (servedBy) ui.servedBy = servedBy;
    if (sup && sup.replaced === true) ui.sawReplacedAt = Date.now();
    if (next.registry) registry = next.registry;
    syncClusterKeyed(sup);
    portRunning = runHasEngine(sup && sup.instance);
    syncPortSection();
    syncBlendFromPayload();
    syncSelectedFromPayload();
    if (next.catalog) {
      catalog = next.catalog;
      if (!hfWrote) hfSaved = catalog.hfToken === true;
    }
    if (next.peers) peers = next.peers;
    if (next.scan) scan = next.scan;
    if (next.logs !== undefined) logs = next.logs;
    if (next.peerInfo) peerInfo = next.peerInfo;
    if (next.peerInfoByEndpoint) peerInfoByEndpoint = next.peerInfoByEndpoint;
    if (next.flags) flags = next.flags;
    if (next.selfPull) {
      selfPull = next.selfPull;
      ui.updateStagedAt = selfPull.app === true && selfPull.staged === true
        ? Date.now() : 0;
    }

    ingestPoll(next);
    planWorldAt = Date.now();

    if (next.download) {
      const staleIdle = dlOptimisticAt && dl && dl.active
        && next.download.state === 'idle' && next.download.stage !== 'cancelled'
        && Date.now() - dlOptimisticAt < 3 * POLL_MS;
      if (!staleIdle) dl = next.download;
      if (dl && dl.state !== 'idle') dlOptimisticAt = 0;
      const wasRunning = !!(dlWasActive && dlWasActive.active);
      const nowStopped = !(dl && dl.active);
      if (wasRunning && nowStopped) {
        const ended = dl && (dl.state === 'complete' || dl.state === 'failed');
        if (ended) {
          catalog = null;
          catalogPlan = null;
          catalogPlanKey = '';
          scan = null;
          invalidateRegistry();
        }
        invalidateFetch();
      }
      dlWasActive = dl;
      maybeTriggerPendingUpdateLaunch();
    }

    if (state && next.state && typeof next.state.seq === 'number'
        && next.state.seq === ui.lastSeq
        && ui.live === 'live' && !setup.step && ui.tab !== 'models' && ui.tab !== 'topology'
        && ui.tab !== 'metrics' && ui.tab !== 'requests' && ui.tab !== 'bench') {
      ui.lastPollAt = Date.now();
      setLive('live');
      renderRunElapsed();
      renderChips();
      renderModelPicker();
      renderLaunchNote();
      renderBanner();
      renderNotice();
      if (ui.tab === 'logs') renderLogs();
      if (ui.tab === 'chat') renderChatMeta();
      return;
    }
    state = next.state;
    ui.lastSeq = next.state && typeof next.state.seq === 'number' ? next.state.seq : 0;
    ui.lastPollAt = Date.now();
    ui.error = null;
    setLive('live');
    const selfModel = thisMachineRunning() ? (sup.instance.modelId || null) : null;
    const blendMatches = !!(ui.blend && blendEntry() && blendEntry().blend === selfModel);
    if (selfModel && (selfModel !== lastSelfRunningId || !ui.selected)) {
      if (!ui.benchSetupOn) {
        if (!launchBesideRuns() && !stopIsPending() && !ui.queuedLaunch && !blendMatches) {
          if (ui.selected !== selfModel) clearRunCtx();
          ui.selected = selfModel;
          ui.blend = null;
          saveSelected(ui.selected);
        }
      } else if (ui.launchSetup) {
        const launchBlendMatches = !!(ui.launchSetup.blend
          && modelRows().some((r) => r.blend === selfModel && r.id === ui.launchSetup.blend));
        if (!launchBlendMatches) {
          ui.launchSetup.selected = selfModel;
          ui.launchSetup.blend = null;
        }
      }
    }
    lastSelfRunningId = selfModel;
    renderAll();
  } catch (err) {
    if (mine < tickLanded) return;
    const floor = err && err.status === 404 ? await probeFloor() : null;
    if (mine < tickLanded) return;
    ui.error = String(err && err.message ? err.message : err);
    ui.errorDetail = (err && err.detail) || null;
    if (floor) {
      setLive('noapi');
      ui.error = 'This server is running ' + (floor.name || floor.id)
        + ', but it doesn\'t offer any telemetry.';
      ui.errorDetail = 'It responds to /v1/models but not /state, so it\'s older '
        + 'than the console expects. Telemetry, topology, logs and the model picker '
          + 'won\'t have anything to show. Chat should still work if it serves '
            + '/v1/chat/completions. To fix this, run a jucee-engine that provides '
              + '/state, or point ?api= at one.';
    } else {
      setLive('down');
    }
    renderBanner();
  } finally {
    maybeFireQueued();
    benchTick();
    partialsTick();
    followChange();
  }
}

async function partialsTick() {
  if (ui.tab !== 'models' || !isSupervisor(sup)) return;
  const [r, sl] = await Promise.all([
    getJSON(MOCK ? 'partials.json' : 'models/partials').catch(() => null),
    getJSON(MOCK ? 'slices.json' : 'models/slices').catch(() => null),
  ]);
  if (r && Array.isArray(r.partials)) { partials = r.partials; renderPartials(); }
  if (sl && Array.isArray(sl.slices)) { slices = sl.slices; renderSlices(); }
}

function sliceLayerWords(text) {
  return String(text || '').split(',').filter(Boolean).map((piece) => {
    const hit = /^(\d+):(output|\d+)$/.exec(piece);
    if (hit) return 'layers ' + hit[1] + '\u2013' + hit[2];
    if (piece === 'token') return 'token embeddings';
    if (piece === 'output') return 'the output head';
    return piece;
  }).join(', ');
}

function renderSlices() {
  const panel = $('models-slices');
  const list = $('models-slices-list');
  if (!panel || !list) return;
  const rows = slices || [];
  panel.hidden = !rows.length;
  const canControl = !!(registry && registry.canControl);
  const signature = JSON.stringify([rows, sliceConfirm, sliceBusy, canControl]);
  if (list.dataset.draw === signature) return;
  list.dataset.draw = signature;
  clear(list);
  for (const sl of rows) {
    const row = el('div', 'partial-row');
    const what = el('div', 'partial-what');
    const entry = sl.modelId ? modelRows().find((m) => m.id === sl.modelId) || null : null;
    what.append(el('b', null, entry ? modelLabelWithTier(entry) : sl.model));
    const age = measured(sl.modifiedAt) !== null ? 'last used ' + fmtAgo(Date.now() / 1000 - sl.modifiedAt) : null;
    what.append(el('small', null, [sliceLayerWords(sl.layers), fmtBytes(sl.bytes), age]
      .filter(Boolean).join(' \u00b7 ')));
    if (sl.inUse) {
      what.append(el('small', 'slice-busy', 'In use by the running model'
        + (sl.inUseLayers ? ': ' + sliceLayerWords(sl.inUseLayers) : '')));
    } else if (sl.onlyCopy && sliceConfirm === sl.model) {
      what.append(el('small', 'slice-busy', 'Removes the cluster\u2019s only copy of this part.'));
    }
    what.title = sl.model;
    row.append(what);
    const acts = el('div', 'partial-acts');
    if (sliceConfirm === sl.model) {
      const yes = el('button', 'btn btn-stop', sliceBusy === sl.model ? 'Deleting\u2026' : (sl.onlyCopy ? 'Delete only copy' : 'Delete'));
      yes.type = 'button';
      yes.disabled = !!sliceBusy || !canControl || !!sl.inUse;
      yes.addEventListener('click', () => doSliceDelete(sl));
      const no = el('button', 'btn', 'Keep');
      no.type = 'button';
      no.disabled = !!sliceBusy;
      no.addEventListener('click', () => { sliceConfirm = null; renderSlices(); });
      acts.append(yes, no);
    } else {
      const rm = el('button', 'btn btn-icon btn-danger');
      rm.type = 'button';
      rm.setAttribute('aria-label', 'Delete the part of ' + sl.model + ' kept here');
      rm.title = sl.inUse ? 'The running model is using this part of ' + sl.model : 'Delete the part of ' + sl.model + ' kept here';
      rm.disabled = !canControl || !!sliceBusy || !!sl.inUse;
      rm.append(svgIcon('trash'));
      rm.addEventListener('click', () => { sliceConfirm = sl.model; renderSlices(); });
      acts.append(rm);
    }
    row.append(acts);
    list.append(row);
  }
}

async function doSliceDelete(sl) {
  sliceBusy = sl.model;
  setActionError(null);
  renderSlices();
  try {
    const r = await postJSON('models/slices?model=' + encodeURIComponent(sl.model), undefined, 'DELETE');
    if (r && Array.isArray(r.slices)) slices = r.slices;
    sliceConfirm = null;
  } catch (e) {
    setActionError(e.message);
  } finally {
    sliceBusy = null;
    renderSlices();
  }
}

function renderPartials() {
  const panel = $('models-partials');
  const list = $('models-partials-list');
  if (!panel || !list) return;
  const rows = partials || [];
  panel.hidden = !rows.length;
  const signature = JSON.stringify([rows, partialConfirm, partialBusy, !!(registry && registry.canControl)]);
  if (list.dataset.draw === signature) return;
  list.dataset.draw = signature;
  clear(list);
  const canControl = !!(registry && registry.canControl);
  for (const p of rows) {
    const row = el('div', 'partial-row');
    const what = el('div', 'partial-what');
    what.append(el('b', null, p.base || p.file));
    const kind = p.kind === 'conversion' ? 'Conversion stopped \u00b7 resume it with its script\u2019s --resume'
      : p.kind === 'transfer' ? 'Transfer from another machine stopped'
        : (p.kind === 'split' || p.grouped)
          ? ('Split download stopped' + (Array.isArray(p.nodes) && p.nodes.length ? ' \u00b7 ' + p.nodes.join(', ') : ''))
          : 'Download stopped';
    const size = measured(p.totalBytes) !== null
      ? fmtBytes(p.bytes) + ' of ' + fmtBytes(p.totalBytes) : fmtBytes(p.bytes);
    const age = measured(p.modifiedAt) !== null ? 'last written ' + fmtAgo(Date.now() / 1000 - p.modifiedAt) : null;
    what.append(el('small', null, [kind, size, age].filter(Boolean).join(' \u00b7 ')));
    what.title = p.file;
    row.append(what);
    const acts = el('div', 'partial-acts');
    if (partialConfirm === p.file) {
      const grouped = p.kind === 'split' || p.grouped === true;
      const yesLabel = partialBusy === p.file ? 'Deleting\u2026' : (grouped ? 'Delete on all Macs' : 'Delete');
      const yes = el('button', 'btn btn-stop', yesLabel);
      yes.type = 'button';
      yes.disabled = !!partialBusy || !canControl;
      if (grouped) yes.title = 'Delete this unfinished split download on every participating Mac.';
      yes.addEventListener('click', () => doPartialDelete(p));
      const no = el('button', 'btn', 'Keep');
      no.type = 'button';
      no.disabled = !!partialBusy;
      no.addEventListener('click', () => { partialConfirm = null; renderPartials(); });
      acts.append(yes, no);
    } else {
      if (p.catalogId) {
        const resume = el('button', 'btn', 'Resume');
        resume.type = 'button';
        resume.disabled = !canControl || !!ui.busyAction || !!(dl && dl.active);
        resume.title = 'Carry the download on from ' + fmtBytes(p.bytes) + '.';
        const isSplit = p.kind === 'split' || p.grouped === true;
        resume.addEventListener('click', () => doFetch(p.catalogId, isSplit ? {
          forceSplit: true,
          members: Array.isArray(p.memberIds) && p.memberIds.length ? p.memberIds : undefined,
          mode: p.mode || undefined,
        } : false));
        acts.append(resume);
      }
      const grouped = p.kind === 'split' || p.grouped === true;
      const labelName = grouped ? (p.base || p.file) : p.file;
      const rm = el('button', 'btn btn-icon btn-danger');
      rm.type = 'button';
      rm.setAttribute('aria-label', grouped ? ('Delete the unfinished download of ' + labelName) : ('Delete the unfinished ' + p.file));
      rm.title = grouped ? ('Delete the unfinished download of ' + labelName + ' on all participating Macs') : ('Delete ' + p.file + ' and its notes');
      rm.disabled = !canControl || !!partialBusy;
      rm.append(svgIcon('trash'));
      rm.addEventListener('click', () => { partialConfirm = p.file; renderPartials(); });
      acts.append(rm);
    }
    row.append(acts);
    list.append(row);
  }
}

async function doPartialDelete(p) {
  partialBusy = p.file;
  setActionError(null);
  renderPartials();
  try {
    const r = await postJSON('models/partials?file=' + encodeURIComponent(p.file), undefined, 'DELETE');
    if (r && Array.isArray(r.partials)) partials = r.partials;
    if (r && r.note) setActionError(r.note);
    partialConfirm = null;
  } catch (e) {
    setActionError(e.message);
  } finally {
    partialBusy = null;
    renderPartials();
  }
}

const FOLLOW_MS = 500;
let followTimer = 0;
function changing() {
  if (ui.busyAction || ui.queuedLaunch) return true;
  const between = (inst) => !!inst && ['starting', 'stopping'].includes(inst.state);
  if (between(sup && sup.instance)) return true;
  for (const n of clusterNodes()) {
    if (n.self) continue;
    const p = topoPeer(n.id);
    if (between(((p && peerPayload(p)) || {}).instance || null)) return true;
  }
  return false;
}
function followChange() {
  if (followTimer || document.hidden || POLL_MS <= FOLLOW_MS || !changing()) return;
  followTimer = setTimeout(() => { followTimer = 0; tick(); }, FOLLOW_MS);
}

function setLive(next) {
  if (next === 'down' && ui.live !== 'down') ui.downSince = Date.now();
  if (next !== 'down') ui.downSince = 0;
  ui.live = next;
}

function startPolling() {
  stopPolling();
  tick();
  pollTimer = setInterval(() => {
    if (document.hidden) return;
    tick();
  }, POLL_MS);
  staleTimer = setInterval(() => {
    if (document.hidden || !ui.lastPollAt) return;
    if (ui.live === 'live' && Date.now() - ui.lastPollAt > STALE_MS) setLive('stale');
    if (Date.now() - ui.lastPollAt > 3 * POLL_MS && Date.now() - tickStartedAt > 3 * POLL_MS) tick();
  }, 1000);
}

function stopPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = 0;
  if (staleTimer) clearInterval(staleTimer);
  staleTimer = 0;
}

document.addEventListener('visibilitychange', () => { if (!document.hidden) tick(); });
window.addEventListener('focus', () => tick());
window.addEventListener('pageshow', () => tick());

function renderRunElapsed() {
  const node = $('run-elapsed');
  const s = state && state.engine && state.engine.server;
  if (!s || s.startedAt === null || s.startedAt === undefined) {
    node.textContent = '';
    node.title = '';
    return;
  }
  const since = ui.lastPollAt ? Math.max(0, (Date.now() - ui.lastPollAt) / 1000) : 0;
  const total = Math.max(0, Math.round((s.uptimeSeconds || 0) + since));
  const h = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), sec = total % 60;
  node.textContent = String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0')
    + ':' + String(sec).padStart(2, '0');
  node.title = 'How long this machine\'s engine has been serving'
    + (s.model ? ' ' + s.model : '') + '.';
}

function renderChips() {
  const d = (state && state.engine) || {};
  const build = d.build || {};
  const tp = d.tp;
  const server = d.server || {};

  const tChip = $('chip-transport');
  clear(tChip);
  tChip.hidden = !tp;
  if (!tp) {
    tChip.className = 'chip chip-neutral';
    tChip.textContent = '';
  } else if (tp.failed) {
    tChip.className = 'chip chip-err';
    tChip.append('link failed');
    tChip.title = 'The link between the machines failed. Stop the run and launch it again.';
  } else if (tp.transport !== 'tcp') {
    tChip.hidden = true;
    tChip.className = 'chip chip-neutral';
    tChip.textContent = '';
  } else {
    tChip.className = 'chip chip-warn';
    tChip.append('Not on Thunderbolt');
    const off = rdmaOffMachines();
    tChip.title = off.length
      ? 'Tensor runs over the ordinary network (TCP): RDMA is off on ' + off.join(' and ') + '. It is switched on once per Mac, in '
        + 'System Settings > Privacy & Security > Developer Tools on macOS 27 or in macOS Recovery '
        + '(Terminal: rdma_ctl enable) on macOS 26, then restart.'
      : 'Tensor runs over the ordinary network (TCP), because the Thunderbolt link (RDMA) couldn\'t be set up.';
  }

  renderRunPlacement();
}

function renderMachineChip() {
  const wrap = $('mach-wrap');
  const list = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  if (!list.length) { wrap.hidden = true; return; }
  wrap.hidden = false;

  const inst = (sup && sup.instance) || null;
  const servingNow = runUp(inst);
  const btn = $('mach-btn');
  btn.dataset.serving = servingNow ? 'true' : 'false';

  const id = selfId();
  const self = list.find((p) => p.self) || null;
  const selfName = nodeLabel(id) || (self && self.name) || selfHost();
  $('mach-name').textContent = selfName;
  $('mach-host').textContent = '';
  const api = $('api-addr');
  const address = apiAddress();
  api.hidden = false;
  if (api.dataset.address !== address) {
    api.dataset.address = address;
    $('api-addr-text').textContent = address;
    api.setAttribute('aria-label', 'Copy the cluster API address, ' + address);
    api.title = API_HINT;
  }

  const selfRow = $('mach-self');
  clear(selfRow);
  selfRow.dataset.serving = servingNow ? 'true' : 'false';
  selfRow.append(el('span', 'mach-dot'), el('span', 'mach-name', selfName),
                 el('span', 'mach-host', selfHost()));

  const others = list.filter((p) => !p.self && peerNodeId(p) !== selfId());
  const othersHead = $('mach-pop-others-head');
  const othersBox = $('mach-others');
  othersHead.hidden = othersBox.hidden = others.length === 0;
  if (others.length) {
    clear(othersBox);
    for (const p of others) {
      const pid = peerNodeId(p);
      const name = nodeLabel(pid) || p.name || pid || p.host;
      const offline = !!(p.offline);
      const row = offline ? el('button', 'mach-row') : el('a', 'mach-row');
      if (offline) {
        row.disabled = true;
        row.dataset.offline = 'true';
        row.setAttribute('role', 'menuitem');
        row.setAttribute('aria-label', name + ', offline');
      } else {
        let themeParam = '';
        try {
          const saved = localStorage.getItem('ds4-console-theme');
          if (themeById(saved)) themeParam = '&theme=' + encodeURIComponent(saved);
        } catch (e) { }
        row.href = 'http://' + p.host + ':' + (p.port || '') + '/?tab=' + ui.tab + themeParam;
        row.target = '_blank';
        row.rel = 'noreferrer';
        row.dataset.offline = 'false';
        row.setAttribute('role', 'menuitem');
        row.setAttribute('aria-label', 'Open the console on ' + name);
      }
      const payload = peerPayload(p) || {};
      const pinst = payload.instance || {};
      const peerServing = runUp(pinst);
      row.dataset.serving = peerServing ? 'true' : 'false';
      row.append(el('span', 'mach-dot'), el('span', 'mach-name', name),
                 el('span', 'mach-host', offline ? 'offline' : (p.host || '')));
      othersBox.append(row);
    }
  }
}

function renderRunPlacement() {
  const chip = $('chip-run');
  const inst = (sup && sup.instance) || null;
  if (!chip) return;
  clear(chip);
  if (!runUp(inst)) {
    chip.hidden = true;
    return;
  }
  let text = null;
  if (inst.tensorParallel) text = 'tensor';
  else if (inst.role === 'helper' || inst.helper) text = 'co-prefill' + (inst.layers ? ' \u00b7 ' + inst.layers : '');
  else if (inst.layers) text = 'pipeline \u00b7 ' + inst.layers;
  if (!text) {
    chip.hidden = true;
    return;
  }
  chip.hidden = false;
  chip.textContent = text;
  chip.title = inst.role ? ('Running as the ' + inst.role) : 'Running';
}

function pullStateForNode(nodeId) {
  if (!nodeId) return { active: false, error: null, gen: null };
  const self = nodeId === selfId();
  const peer = self ? null : peerForNode(nodeId);
  const sources = [];
  if (self) {
    sources.push({ pull: selfPull, inst: sup && sup.instance });
  } else if (peer) {
    const payload = peerPayload(peer);
    if (payload) sources.push({ pull: payload.pull, inst: payload.instance });
    const probeSup = peer.probe && peer.probe.supervisor;
    if (probeSup && probeSup !== payload) {
      sources.push({ pull: probeSup.pull, inst: probeSup.instance });
    }
  }
  let gen = null;
  for (const s of sources) {
    if (s.pull && typeof s.pull.generation === 'number' && Number.isFinite(s.pull.generation) && gen === null) {
      gen = s.pull.generation;
    }
    if (s.pull && s.pull.active) return { active: true, error: null, gen };
  }
  for (const s of sources) {
    if (s.pull && s.pull.stage === 'failed' && typeof s.pull.error === 'string' && s.pull.error.trim()) {
      return { active: false, error: s.pull.error.trim(), gen };
    }
    if (s.inst && s.inst.state === 'off' && typeof s.inst.pullError === 'string' && s.inst.pullError.trim()) {
      return { active: false, error: s.inst.pullError.trim(), gen };
    }
  }
  return { active: false, error: null, gen };
}

function reconcilePendingTransfer() {
  const pt = ui.pendingTransfer;
  if (pt) {
    const running = clusterRuns().some((r) => r.machines.some((m) => m.id === pt.nodeId));
    if (running) {
      ui.pendingTransfer = null;
      ui.fetchingRun = null;
      return;
    }
    const active = modelTransfers().some((t) => t.id === pt.nodeId);
    if (active) {
      pt.sawActive = true;
      return;
    }
    const st = pullStateForNode(pt.nodeId);
    if (st.active) {
      pt.sawActive = true;
      return;
    }
    if (!st.error) {
      pt.sawClear = true;
    } else {
      const genChanged = st.gen !== null && pt.priorGen !== null && st.gen !== pt.priorGen;
      const freshErr = pt.sawActive || pt.sawClear || genChanged || st.error !== pt.priorError;
      if (freshErr) {
        ui.pendingTransfer = null;
        ui.fetchingRun = null;
        if (!ui.selected && pt.modelId) {
          ui.selected = pt.modelId;
          saveSelected(pt.modelId);
        }
        ui.actionError = { message: (pt.name ? pt.name + ': ' : '') + st.error, at: Date.now() };
        return;
      }
    }
    if ((pt.sawActive && Date.now() - pt.at > 5000) || Date.now() - pt.at > 20000) {
      ui.pendingTransfer = null;
      ui.fetchingRun = null;
    }
  } else if (ui.fetchingRun && Date.now() - ui.fetchingRunAt > 8000
      && modelTransfers().length === 0 && !liveRun()) {
    ui.fetchingRun = null;
  }
}

function renderBanner() {
  reconcilePendingTransfer();
  const banner = $('banner');
  const main = $('banner-main');
  const inst = (sup && sup.instance) || null;
  const actionErr = actionErrorText();
  if (ui.staleBuild && !actionErr) {
    const key = 'stale';
    banner.hidden = ui.bannerShut === key;
    banner.dataset.severity = 'warn';
    banner.dataset.key = key;
    clear(main);
    main.append(el('span', 'banner-dot'));
    main.append(el('span', null, 'This page is an older console'));
    main.append(el('span', 'banner-action', 'Reload'));
    return;
  }
  const down = ui.live === 'down';
  const failed = !!(inst && inst.state === 'failed');
  const moving = modelTransfers();
  const failedAction = !!actionErr;
  const handOn = failoverRun();
  const handedOn = handOn && (!failed || failoverCoversFailure(handOn, inst)) ? handOn : null;
  const clamped = clampedGpus();
  const blockedLocalNet = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .filter((p) => p && !p.self && !p.offline && p.member !== false && p.probe && p.probe.supervisor
      && p.probe.supervisor.localNetworkBlocked === true)
    .map((p) => joinName(p));
  if (sup && sup.localNetworkBlocked === true) blockedLocalNet.unshift('this Mac');
  const blockedFirewall = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .filter((p) => p && !p.self && !p.offline && p.member !== false && p.probe && p.probe.supervisor
      && p.probe.supervisor.firewallBlocked === true)
    .map((p) => joinName(p));
  if (sup && sup.firewallBlocked === true) blockedFirewall.unshift('this Mac');
  const highWired = highWiredLimits();
  let severity = null, text = '', go = null, title = '', customKey = null;

  const silence = ui.downSince ? Date.now() - ui.downSince : 0;
  if (down && ui.updateStagedAt && Date.now() - ui.updateStagedAt < 120000) {
    severity = 'warn';
    text = 'Updating';
    title = 'A new version is ready, and the app is restarting to use it.';
    go = 'logs';
  } else if (down && ui.sawReplacedAt && Date.now() - ui.sawReplacedAt < 120000) {
    severity = 'warn';
    text = 'Restarting with the new version';
    title = 'The app on your disk is newer than the one that\'s running, so it\'s starting the new one now.';
    go = 'logs';
  } else if (down && silence < 15000) {
    severity = 'warn';
    text = 'Reconnecting';
    title = 'The server hasn\'t responded in ' + Math.round(silence / 1000) + 's.';
  } else if (down) {
    severity = 'error';
    text = ui.lastPollAt
      ? 'Connection lost: reconnecting to the server'
      : 'Connection lost: no data from the server yet';
    title = ui.errorDetail || ui.error || '';
    go = 'logs';
  } else if (sup && sup.replaced === true) {
    severity = 'warn';
    text = 'App updated, restarting';
    title = 'The copy of Jucee in /Applications is newer than the one serving this page, so '
      + 'it\'s restarting to catch up.';
  } else if (handedOn && ui.failoverSeen === handedOn.run.runId) {
  } else if (handedOn) {
    severity = 'warn';
    text = failoverNotice(handedOn);
    title = 'A machine of the last run stopped. The model was started again on the machines that are left.';
  } else if (failed) {
    severity = 'error';
    text = failedLaunchText(inst);
    title = (inst.modelId || 'The model') + ' stopped. Its output is in the Logs tab.';
    go = 'logs';
  } else if (dl && dl.active && !failedAction && ui.tab !== 'models') {
    severity = 'warn';
    const dlName = dl.label || dl.id || 'model';
    const pct = typeof dl.percent === 'number' && dl.havePercent !== false
      ? ' \u00b7 ' + Math.round(dl.percent) + '%' : '';
    const willLaunch = !!(ui.pendingUpdateLaunch && ui.pendingUpdateLaunch.targetId === dl.id);
    text = 'Downloading ' + dlName + pct + (willLaunch ? ' \u00b7 will launch when ready' : '');
    title = 'Open the Models screen for download progress.';
    go = 'models';
  } else if (moving.length && !failedAction && ui.tab !== 'models') {
    severity = 'warn';
    text = transferNotice(moving);
    title = 'Open the Models screen for the figures.';
    go = 'models';
  } else if (moving.length && !failedAction) {
  } else if (ui.pendingTransfer && !failedAction) {
    severity = 'warn';
    const who = ui.pendingTransfer.name;
    text = (who ? who + ': ' : '') + ui.pendingTransfer.detail;
  } else if (actionErr) {
    severity = 'error';
    text = 'Failed: ' + actionErr;
    title = actionErr;
  } else if (ui.error) {
    severity = 'warn';
    text = ui.error;
    title = ui.errorDetail || ui.error;
    go = 'logs';
  } else if (clamped.length) {
    severity = 'warn';
    text = gpuClampNotice(clamped);
    title = gpuClampTitle(clamped);
    customKey = 'gpu-clamp:' + clamped.map((c) => c.id).sort().join(',');
  } else if (blockedLocalNet.length) {
    const names = blockedLocalNet.join(', ');
    const canOpen = blockedLocalNet.includes('this Mac') && canOpenLocalNetHere();
    severity = 'warn';
    text = canOpen
      ? 'Allow Local Network access for Jucee on ' + names
      : 'Allow Local Network access for Jucee on ' + names
        + ' (click Allow on its screen or enable Jucee in System Settings > Privacy & Security > Local Network)';
    title = 'macOS is blocking Jucee on ' + names + ' from reaching your other Macs on the local network.';
    if (canOpen) go = 'sys:localNetwork';
    customKey = 'local-net:' + blockedLocalNet.slice().sort().join(',');
  } else if (blockedFirewall.length) {
    const names = blockedFirewall.join(', ');
    const canFix = blockedFirewall.includes('this Mac') && canFixFirewallHere();
    severity = 'warn';
    text = canFix
      ? 'Allow incoming connections for jucee-engine on ' + names
      : 'Allow incoming connections for jucee-engine on ' + names
        + ' (open Jucee there and click Allow in Firewall, or click Allow when macOS prompts)';
    title = 'macOS Firewall is blocking incoming connections to jucee-engine on ' + names
      + ', which multi-Mac runs need.';
    if (canFix) go = 'sys:firewall';
    customKey = 'firewall:' + blockedFirewall.slice().sort().join(',');
  } else if (highWired.length) {
    severity = 'warn';
    text = highWiredNotice(highWired);
    title = highWiredTitle(highWired);
    if (highWired.some((w) => w.self) && isSupervisor(sup) && ui.tab !== 'engine') go = 'engine';
    customKey = 'wired-high:' + highWired.map((w) => w.id + ':' + w.wiredMb).sort().join(',');
  }

  const key = severity ? (customKey || bannerKey(severity, text)) : '';
  const shut = !!key && (ui.bannerShut === key || (isPersistentBannerKey(key) && readDismissedBanners().has(key)));
  if (!severity || shut) {
    banner.hidden = true;
    clear(main);
    if (!severity) ui.bannerShut = null;
    return;
  }
  banner.hidden = false;
  banner.dataset.severity = severity;
  banner.dataset.key = key;
  clear(main);
  main.append(el('span', 'banner-dot'));
  main.append(el('span', null, text));
  if (go) main.append(el('span', 'banner-action',
    go === 'logs' ? 'Logs'
      : go === 'models' ? 'Models'
      : go === 'engine' ? 'Engine'
      : go === 'sys:localNetwork' ? 'Open Settings'
      : go === 'sys:firewall' ? 'Allow in Firewall'
      : 'Plan'));
  banner.title = title;
  banner.dataset.go = go || '';
  banner.dataset.run = handedOn && !go ? handedOn.run.runId || '' : '';
}

function failoverRun() {
  for (const run of clusterRuns()) {
    const m = run.machines.find((x) => x.inst && x.inst.failover && x.inst.failover.lost);
    if (m) return { run, failover: m.inst.failover };
  }
  return null;
}

function failoverNotice(h) {
  const names = h.run.machines.map((m) => (m.self ? 'this machine' : runMachineName(m)));
  const where = names.length === 1 ? names[0] + ' alone' : names.join(' and ');
  return 'The model moved off ' + h.failover.lost + '. Running on ' + where + '.';
}

function clampedGpus() {
  const out = [];
  const add = (id, name, self, host, inst) => {
    const c = host && host.gpuClamped;
    if (!c || typeof c !== 'object') return;
    const clock = measured(c.clockMHz);
    if (clock === null || clock <= 0) return;
    out.push({
      id, name, self, clockMHz: clock,
      maxMHz: measured(c.maxMHz),
      tempC: measured(c.tempC),
      idle: !runUp(inst),
    });
  };
  const sid = selfId() || 'self';
  add(sid, selfId() ? nodeLabel(selfId()) : 'this machine', true, sup && sup.host, sup && sup.instance);
  for (const p of (peers && Array.isArray(peers.peers)) ? peers.peers : []) {
    if (p.self || p.offline) continue;
    const pid = peerNodeId(p);
    if (!pid || out.some((x) => x.id === pid)) continue;
    const info = peerPayload(p);
    const host = (info && info.host) || (p.probe && p.probe.supervisor && p.probe.supervisor.host);
    const inst = (info && info.instance) || (p.probe && p.probe.supervisor && p.probe.supervisor.instance);
    const ident = nodeIdentity(pid);
    add(pid, ident.friendlyName || p.name || nodeLabel(pid), false, host, inst);
  }
  return out;
}

function gpuClampNotice(list) {
  if (list.length === 1) {
    const c = list[0];
    const temp = c.tempC !== null ? ' (' + fmtDec(c.tempC, 1) + ' \u00b0C)' : '';
    const verb = c.idle ? 'held ' : 'is holding ';
    const when = c.idle ? ' under load' : ' while cool';
    if (c.self) {
      return 'macOS ' + verb + 'this GPU at ' + fmtInt(c.clockMHz) + ' MHz' + when + temp
        + '. Reboot this Mac to restore full speed.';
    }
    return 'macOS ' + verb + c.name + '\u2019s GPU at ' + fmtInt(c.clockMHz) + ' MHz' + when + temp
      + '. Reboot ' + c.name + ' to restore full speed.';
  }
  const names = list.map((c) => (c.self ? 'this machine' : c.name)).join(' and ');
  return 'macOS is holding GPUs at low clocks while cool on ' + names + '. Reboot them to restore full speed.';
}

function gpuClampTitle(list) {
  return list.map((c) => {
    const who = c.self ? 'This machine' : c.name;
    const cap = c.maxMHz > 0 ? ' of ' + fmtInt(c.maxMHz) : '';
    return who + ': ' + fmtInt(c.clockMHz) + cap + ' MHz';
  }).join('; ') + '.';
}

function wiredLimitOverSafe(phys, gpu) {
  if (phys === null || gpu === null || phys <= 0 || gpu <= 0) return null;
  const mib = 1024 * 1024;
  const safeMb = Math.floor((phys - Math.floor(phys / 20)) / mib);
  const wiredMb = Math.round(gpu / mib);
  if (wiredMb <= safeMb) return null;
  return { phys, gpu, wiredMb, safeMb, cmd: 'sudo sysctl iogpu.wired_limit_mb=' + safeMb };
}

function highWiredLimits() {
  const out = [];
  const add = (id, name, self, host) => {
    if (!host) return;
    const over = wiredLimitOverSafe(measured(host.memoryPhysicalBytes), measured(host.gpuBudgetBytes));
    if (!over) return;
    out.push(Object.assign({ id, name, self }, over));
  };
  const sid = selfId() || 'self';
  add(sid, selfId() ? nodeLabel(selfId()) : 'this Mac', true, sup && sup.host);
  for (const p of (peers && Array.isArray(peers.peers)) ? peers.peers : []) {
    if (!p || p.self || p.offline || p.member === false) continue;
    const pid = peerNodeId(p);
    if (!pid || out.some((x) => x.id === pid)) continue;
    const info = peerPayload(p);
    const host = (info && info.host) || (p.probe && p.probe.supervisor && p.probe.supervisor.host);
    const ident = nodeIdentity(pid);
    add(pid, ident.friendlyName || p.name || nodeLabel(pid), false, host);
  }
  return out;
}

function highWiredNotice(list) {
  if (list.length === 1) {
    const w = list[0];
    const who = w.self ? 'this Mac' : w.name;
    return 'GPU wired limit on ' + who + ' (' + fmtBytes(w.gpu) + ' of ' + fmtBytes(w.phys)
      + ') leaves macOS under 5% headroom. Lower it with ' + w.cmd + ' to avoid memory-pressure kills.';
  }
  const names = list.map((w) => (w.self ? 'this Mac' : w.name)).join(' and ');
  const first = list[0];
  const firstWho = first.self ? 'this Mac' : first.name;
  return 'GPU wired limit leaves macOS under 5% headroom on ' + names
    + '. Lower iogpu.wired_limit_mb to 95% of RAM (e.g. ' + first.cmd + ' on ' + firstWho
    + ') to avoid memory-pressure kills.';
}

function highWiredTitle(list) {
  return list.map((w) => (w.self ? 'This Mac' : w.name) + ': ' + w.wiredMb + ' MB set, safe max '
    + w.safeMb + ' MB (95% of ' + fmtBytes(w.phys) + ')').join('; ')
    + '. Running too close to 100% can cause macOS to force-quit apps and leave GPU memory stuck until a restart.';
}

function transferNotice(moving) {
  if (moving.length > 1) return moving.length + ' machines are receiving models';
  const t = moving[0];
  const pct = transferPercent(t.d);
  return (t.self ? 'This machine' : t.name) + ' is receiving '
    + (t.d.file || 'a model') + (pct !== null ? ' \u00b7 ' + Math.floor(pct) + '%' : '');
}

function metricsFor(id) {
  const key = id || selfId();
  const self = selfId();
  if (key && self && key !== self) {
    const p = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
      .find((x) => !x.self && peerNodeId(x) === key);
    const m = p && p.probe && p.probe.supervisor && p.probe.supervisor.metrics;
    if (m) return m;
  }
  const fromState = (state && state.engine && state.engine.metrics) || null;
  const stateHas = fromState && ((measured(fromState.requestsTotal) || 0) > 0
    || (Array.isArray(fromState.recent) && fromState.recent.length > 0)
    || (Array.isArray(fromState.samples) && fromState.samples.length > 0)
    || (Array.isArray(fromState.memorySamples) && fromState.memorySamples.length > 0));
  if (stateHas) return fromState;
  const fromSupervisor = isSupervisor(sup) && sup.metrics ? sup.metrics : null;
  return fromSupervisor || fromState || {};
}

function metricsNode() {
  const runs = clusterRuns();
  const head = (run) => {
    const lead = run && (run.coordinator || run.machines[0]);
    return lead ? lead.id : null;
  };
  const pointed = ui.node ? runOf(runs, ui.node) : null;
  if (pointed && !pointed.coordinator) return ui.node;
  const own = runs.find((r) => r.machines.some((m) => m.self)) || null;
  const run = pointed || own || (runs.length === 1 ? runs[0] : null);
  if (run) return head(run);
  const lastAt = (id) => {
    const recent = (metricsFor(id) || {}).recent;
    const tail = Array.isArray(recent) && recent.length ? recent[recent.length - 1] : null;
    return tail ? measured(tail.at) || 0 : 0;
  };
  let best = ui.node || selfId();
  let bestAt = lastAt(best);
  for (const n of clusterNodes()) {
    const at = lastAt(n.id);
    if (at > bestAt) { best = n.id; bestAt = at; }
  }
  return best;
}

function peerFor(id) {
  const key = id || selfId();
  const self = selfId();
  if (!key || !self || key === self) return null;
  return ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .find((x) => !x.self && peerNodeId(x) === key) || null;
}

const HISTORY_KEY = 'jucee-requests-';
const HISTORY_FIELDS = ['at', 'endpoint', 'model', 'promptTokens', 'completionTokens',
  'seconds', 'tokensPerSecond', 'prefillTokensPerSecond', 'ttftSeconds',
  'ok', 'stream', 'specPrefill',
  'promptRawTokens', 'cachedTokens', 'client', 'userAgent',
  'specPrefillTokensPerSecond', 'specPrefillSeconds'];
const HISTORY_MAX = 2000;
const historyStore = new Map();

function historyRecordKey(a) { return a[0] + '|' + a[3] + '|' + a[4]; }

function packRequest(r) {
  return HISTORY_FIELDS.map((k) => (r[k] === undefined ? null : r[k]));
}

function unpackRequest(a) {
  const out = {};
  HISTORY_FIELDS.forEach((k, i) => {
    if (a[i] !== null && a[i] !== undefined) out[k] = a[i];
  });
  return out;
}

function nodeInstance(id) {
  const key = id || selfId();
  const self = selfId();
  if (key && self && key !== self) {
    const p = peerFor(key);
    return ((p && peerPayload(p)) || {}).instance || null;
  }
  return (sup && sup.instance) || null;
}

function runSessionOf(inst) {
  return String((inst && inst.processId) || 0) + ':' + String((inst && inst.port) || 0);
}

function loadHistory(id) {
  if (historyStore.has(id)) return historyStore.get(id);
  let stored = { session: '', total: 0, recs: [], seen: new Set(), version: 0 };
  try {
    const raw = localStorage.getItem(HISTORY_KEY + id);
    const parsed = raw ? JSON.parse(raw) : null;
    if (parsed && Array.isArray(parsed.r)) {
      stored = { session: String(parsed.s || ''),
                 total: measured(parsed.t) === null ? 0 : parsed.t,
                 recs: parsed.r,
                 seen: new Set(parsed.r.map(historyRecordKey)),
                 version: 0 };
    }
  } catch (e) { }
  historyStore.set(id, stored);
  return stored;
}

function saveHistory(id, hist) {
  let trimmed = false;
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      localStorage.setItem(HISTORY_KEY + id,
        JSON.stringify({ s: hist.session, t: hist.total, r: hist.recs }));
      if (trimmed) hist.seen = new Set(hist.recs.map(historyRecordKey));
      return;
    } catch (e) {
      if (hist.recs.length < 2) break;
      hist.recs = hist.recs.slice(Math.ceil(hist.recs.length / 4));
      trimmed = true;
    }
  }
  if (trimmed) hist.seen = new Set(hist.recs.map(historyRecordKey));
}

function ingestMetrics(id, m, inst) {
  if (!m) return;
  const total = measured(m.requestsTotal);
  const session = runSessionOf(inst);
  const hist = loadHistory(id);
  if ((hist.session && hist.session !== session)
      || (total !== null && total < hist.total)) {
    hist.session = session;
    hist.recs = [];
    hist.seen = new Set();
    hist.version++;
  }
  if (!hist.session) hist.session = session;
  if (total !== null) hist.total = total;
  if (!(hist.seen instanceof Set)) hist.seen = new Set(hist.recs.map(historyRecordKey));
  const seen = hist.seen;
  let added = 0;
  for (const list of [m.recent, m.errors]) {
    if (!Array.isArray(list)) continue;
    for (const r of list) {
      if (!r || measured(r.at) === null) continue;
      const packed = packRequest(r);
      const key = historyRecordKey(packed);
      if (seen.has(key)) continue;
      seen.add(key);
      hist.recs.push(packed);
      added++;
    }
  }
  if (!added) return;
  hist.recs.sort((a, b) => a[0] - b[0]);
  if (hist.recs.length > HISTORY_MAX) {
    hist.recs = hist.recs.slice(hist.recs.length - HISTORY_MAX);
    hist.seen = new Set(hist.recs.map(historyRecordKey));
  }
  hist.version++;
  saveHistory(id, hist);
}

function ingestPoll(next) {
  if (!next) return;
  const id = selfId() || 'self';
  const fromState = (next.state && next.state.engine && next.state.engine.metrics) || null;
  const fromSup = (next.sup && isSupervisor(next.sup) && next.sup.metrics) || null;
  const stateHas = fromState && ((measured(fromState.requestsTotal) || 0) > 0
    || (Array.isArray(fromState.recent) && fromState.recent.length > 0));
  ingestMetrics(id, stateHas ? fromState : (fromSup || fromState),
                (next.sup && next.sup.instance) || (state && state.engine && state.engine.instance) || null);
  const list = (next.peers && Array.isArray(next.peers.peers)) ? next.peers.peers : [];
  for (const p of list) {
    if (p.self || p.offline || !p.probe || !p.probe.supervisor) continue;
    const payload = p.probe.supervisor;
    ingestMetrics(peerNodeId(p), payload.metrics, payload.instance || null);
  }
}

function sessionRequests(machine) {
  const node = machine === undefined ? metricsNode() : machine;
  const id = node || selfId() || 'self';
  const m = metricsFor(node);
  const hist = loadHistory(id);
  const usable = hist.session === runSessionOf(nodeInstance(id)) ? hist.recs : [];
  const out = [];
  const seen = new Set();
  const add = (r) => {
    if (!r || measured(r.at) === null) return;
    const key = r.at + '|' + r.promptTokens + '|' + r.completionTokens;
    if (seen.has(key)) return;
    seen.add(key);
    out.push(r);
  };
  for (const list of [m.recent, m.errors]) if (Array.isArray(list)) list.forEach(add);
  usable.forEach((a) => add(unpackRequest(a)));
  return out.sort((a, b) => (measured(b.at) || 0) - (measured(a.at) || 0));
}

function requestRing() {
  return sessionRequests();
}

function failureRing() {
  return sessionRequests().filter((r) => r.ok === false);
}

function requestSource() {
  return ui.errorsOnly ? failureRing() : requestRing();
}

function selfRunningId() {
  const inst = (sup && sup.instance) || null;
  const id = selfId();
  if (id && ui.stopAsked.has(id)) return null;
  return runUp(inst) ? inst.modelId : null;
}

function benchBusyNodeIds() {
  const ids = new Set();
  if (!isSupervisor(sup)) return ids;
  const live = benchLivePeers();
  for (const run of benchActivities(live)) {
    if (run.id) ids.add(run.id);
    for (const id of (run.brief && Array.isArray(run.brief.machineIds) ? run.brief.machineIds : [])) {
      if (id) ids.add(id);
    }
  }
  return ids;
}

function runningNodeIds() {
  const ids = new Set([].concat(...clusterRuns().map((r) => r.machines.map((m) => m.id))));
  for (const id of benchBusyNodeIds()) ids.add(id);
  return ids;
}

function freeNodes() {
  const busy = runningNodeIds();
  return clusterNodes().filter((n) => !busy.has(n.id));
}

function leadFromFreeNode() {
  if (ui.blend || ui.tab === 'bench' || launchBesideRuns() || !runningNodeIds().size) return;
  const free = freeNodes().sort((a, b) => (b.memFree || 0) - (a.memFree || 0));
  if (free.length) ui.node = free[0].id;
}

function launchBesideRuns() {
  if (!ui.node || ui.blend) return false;
  const busy = runningNodeIds();
  return busy.size > 0 && !busy.has(ui.node);
}

function pressIsStop(row) {
  const runningId = selfRunningId();
  if (launchBesideRuns()) return false;
  if (liveRun()) return true;
  return !!(row && runningId && runningId === row.id);
}

function renderLaunchNote() {
  const note = $('model-launch-note');
  if (!note) return;
  const inst = (sup && sup.instance) || null;
  const busy = ui.busyAction !== null;
  let text = '', tone = '';
  if (ui.tab === 'bench') {
    text = '';
    tone = '';
  } else if (ui.queuedLaunch) {
    text = 'waiting for the model to unload';
    tone = 'info';
  } else if (busy) {
    text = '';
  } else if (failedLaunchShown(inst)) {
    text = 'Launch failed';
    tone = 'err';
  } else if (inst && inst.state === 'failed') {
    text = '';
  } else if (inst && inst.state === 'starting') {
    text = '';
  } else if (liveRun()) {
    const run = liveRun();
    const lead = run.coordinator || run.machines[0];
    text = 'on ' + (lead && lead.self ? 'this machine' : runMachineName(lead));
    tone = 'info';
  } else if (!inst || inst.state === 'off') {
    const lead = leaderNode();
    if (lead && !lead.self) {
      text = 'on ' + (lead.name || lead.host);
      tone = 'info';
    }
  }
  if (note.textContent !== text) note.textContent = text;
  if (note.dataset.tone !== tone) note.dataset.tone = tone;
  note.title = (failedLaunchShown(inst) && inst.lastError) ? inst.lastError : text;
  renderLoadBar(inst);
}

function renderLoadBar(inst) {
  const bar = $('model-launch-bar');
  if (!bar) return;
  const starting = !!(inst && inst.state === 'starting');
  const l = (inst && inst.loading) || null;
  bar.classList.toggle('is-on', starting);
  if (!starting) return;
  const fill = $('model-launch-fill');
  const pctText = $('model-launch-pct');
  const stage = l && l.label ? l.label : 'starting';
  const target = l ? measured(l.targetBytes) : null;
  const resident = l ? measured(l.residentBytes) : null;
  let pct = l && measured(l.percent) !== null ? measured(l.percent) : 0;
  let label = stage;
  if (target && resident !== null && target > 0) {
    const byMemory = Math.min(99, Math.max(pct, Math.round((resident / target) * 100)));
    pct = byMemory;
    label = fmtBytes(resident) + ' of ' + fmtBytes(target);
  }
  if (fill) fill.style.transform = 'scaleX(' + (Math.max(0, Math.min(100, pct)) / 100) + ')';
  if (pctText) pctText.textContent = pct + '% \u00b7 ' + label;
  bar.title = 'Loading ' + (inst.modelId || 'the model') + ': ' + label;
}

function renderPlanningTab() {
  if (ui.tab === 'topology') renderTopology();
  else if (ui.tab === 'bench') renderBench();
}

function renderView() {
  if (ui.tab === 'logs') renderLogs();
  const modelsTab = $('tab-models');
  if (modelsTab) {
    const available = isSupervisor(sup);
    if (modelsTab.hidden !== !available) modelsTab.hidden = !available;
    if (!available && ui.tab === 'models' && ui.lastPollAt) { setTab('topology'); return; }
  }
  const benchTab = $('tab-bench');
  if (benchTab) {
    const available = isSupervisor(sup);
    if (benchTab.hidden !== !available) benchTab.hidden = !available;
    if (!available && ui.tab === 'bench' && ui.lastPollAt) { setTab('topology'); return; }
  }
  $('tab-engine').hidden = !isSupervisor(sup);
  renderRelease();
  renderNotice();
  for (const key of Object.keys(TABS)) {
    const view = $('view-' + key);
    if (view) view.hidden = key !== ui.tab;
  }
  $('canvas').setAttribute('aria-labelledby', 'tab-' + ui.tab);
  if (ui.tab === 'models') renderModels();
  renderPlanningTab();
  if (ui.tab === 'metrics') renderMetrics();
  if (ui.tab === 'requests') renderRequests();
  if (ui.tab === 'chat') renderChatMeta();
  if (ui.tab === 'engine') renderEngineSheet();
}

function renderAll() {
  renderChips();
  renderMachineChip();
  renderEngineAbout();
  syncPlacement();
  renderModelPicker();
  if (ui.pickerOpen) renderPickerList();
  renderBanner();
  renderView();
  renderRunElapsed();
  renderSetupLive();
}

function baseName(path) {
  if (!path) return DASH;
  const i = String(path).lastIndexOf('/');
  return i >= 0 ? String(path).slice(i + 1) : String(path);
}

function deriveId(file) {
  let base = String(file || '');
  const slash = base.lastIndexOf('/');
  if (slash >= 0) base = base.slice(slash + 1);
  if (/\.gguf$/i.test(base)) base = base.slice(0, -5);
  const cleaned = base.toLowerCase().replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^[-._]+/, '').replace(/[-._]+$/, '');
  return cleaned || 'model';
}

const RAIL_NOTICE_KEY = 'ds4-rail-notice-dismissed-v1';
const RAIL_NOTICE_TABS = new Set(['topology', 'models', 'chat', 'bench', 'metrics', 'requests', 'logs', 'engine']);

function railNoticeHref(raw) {
  const s = String(raw || '').trim();
  if (!s || s.length >= 256 || /[\s"'<>]/.test(s)) return '';
  if (/^https:\/\/[^/]+/.test(s)) return s;
  if (s.startsWith('#') && RAIL_NOTICE_TABS.has(s.slice(1))) return s;
  return '';
}

function readDismissedNotices() {
  try {
    const arr = JSON.parse(localStorage.getItem(RAIL_NOTICE_KEY) || '[]');
    return new Set(Array.isArray(arr) ? arr.filter((x) => typeof x === 'string' && x) : []);
  } catch (e) {
    return new Set();
  }
}

function dismissRailNotice(id) {
  if (!id) return;
  try {
    const arr = Array.from(readDismissedNotices());
    if (!arr.includes(id)) arr.push(id);
    localStorage.setItem(RAIL_NOTICE_KEY, JSON.stringify(arr.slice(-32)));
  } catch (e) { }
  ui.noticePop = false;
  renderNotice();
}

function renderNotice() {
  const wrap = $('rail-notice-wrap');
  const card = $('rail-notice');
  const toggle = $('rail-notice-toggle');
  if (!wrap || !card || !toggle) return;
  const n = (sup && sup.notice && typeof sup.notice === 'object') ? sup.notice : null;
  const id = n && typeof n.id === 'string' ? n.id.trim() : '';
  const text = n && typeof n.text === 'string' ? n.text.trim() : '';
  const show = !!(id && text && !readDismissedNotices().has(id));
  if (wrap.hidden !== !show) wrap.hidden = !show;
  if (!show) {
    ui.noticePop = false;
    card.classList.remove('is-pop');
    toggle.setAttribute('aria-expanded', 'false');
    card.dataset.noticeId = '';
    return;
  }
  const titleText = n && typeof n.title === 'string' ? n.title.trim() : '';
  const titleEl = $('rail-notice-title');
  const textEl = $('rail-notice-text');
  const tipEl = $('rail-notice-tip');
  const ctaEl = $('rail-notice-cta');
  if (card.dataset.noticeId !== id) card.dataset.noticeId = id;
  titleEl.hidden = !titleText;
  card.classList.toggle('no-title', !titleText);
  if (titleEl.textContent !== titleText) titleEl.textContent = titleText;
  if (textEl.textContent !== text) textEl.textContent = text;
  const tip = titleText || 'Announcement';
  if (tipEl.textContent !== tip) tipEl.textContent = tip;
  const href = railNoticeHref(n.href);
  if (href) {
    const cta = (typeof n.cta === 'string' && n.cta.trim()) ? n.cta.trim() : 'Learn more';
    ctaEl.hidden = false;
    if (ctaEl.textContent !== cta) ctaEl.textContent = cta;
    if (ctaEl.getAttribute('href') !== href) ctaEl.setAttribute('href', href);
    if (href.startsWith('#')) {
      ctaEl.removeAttribute('target');
      ctaEl.removeAttribute('rel');
    } else {
      ctaEl.setAttribute('target', '_blank');
      ctaEl.setAttribute('rel', 'noreferrer');
    }
  } else {
    ctaEl.hidden = true;
    ctaEl.removeAttribute('href');
  }
  const collapsed = document.body.classList.contains('rail-closed');
  const popOpen = collapsed && !!ui.noticePop;
  card.classList.toggle('is-pop', popOpen);
  toggle.setAttribute('aria-expanded', String(popOpen));
}

function renderRelease() {
  const btn = $('rail-update');
  const r = (sup && sup.release) || null;
  const offered = !!r && (r.state === 'ready' || r.state === 'staged') && !!(registry && registry.canControl);
  if (btn.hidden !== !offered) btn.hidden = !offered;
  const notes = $('rail-update-notes');
  const showNotes = offered && r.state === 'ready' && /^https:\/\//.test(r.notes || '');
  if (notes.hidden !== !showNotes) notes.hidden = !showNotes;
  if (showNotes && notes.getAttribute('href') !== r.notes) notes.setAttribute('href', r.notes);
  if (!offered) return;
  const label = r.state === 'staged' ? 'Installs when idle' : 'Update to ' + r.tag;
  const text = $('rail-update-label');
  if (text.textContent !== label) text.textContent = label;
  btn.disabled = r.state === 'staged' || !!ui.releaseBusy;
}

async function doReleaseInstall() {
  ui.releaseBusy = true;
  setActionError(null);
  renderRelease();
  try {
    const r = await postJSON('app/release/install', {});
    if (sup && r && r.release) sup.release = r.release;
    const bridge = setupWindowBridge();
    const tag = r && r.release && r.release.tag;
    if (bridge && tag) bridge.postMessage('update:' + tag);
  } catch (e) {
    setActionError(e.message);
  } finally {
    ui.releaseBusy = false;
    renderRelease();
  }
}

function setActionError(message) {
  ui.actionError = message ? { message, at: Date.now() } : null;
  renderBanner();
  renderLaunchNote();
}

function actionErrorText() {
  if (!ui.actionError) return null;
  if (Date.now() - ui.actionError.at > 20000) { ui.actionError = null; return null; }
  return ui.actionError.message;
}

let registryAsked = false;

function ensureRegistry() {
  if (registry || registryAsked || MOCK || !isSupervisor(sup)) return;
  registryAsked = true;
  getJSON('models').then((m) => {
    if (m) { registry = m; syncBlendFromPayload(); syncSelectedFromPayload(); invalidateRegistry(); renderModelPicker(); }
  }).catch(() => {}).finally(() => { registryAsked = false; });
}

function renderModelPicker() {
  const toggle = $('model-picker-toggle');
  const tierEl = $('model-picker-tier');
  const blendEl = $('model-picker-blend');
  const label = $('model-picker-label');
  const sub = $('model-picker-sub');
  const launch = $('model-launch');
  if (!label || !launch) return;
  launch.hidden = ui.tab === 'bench';
  ensureRegistry();

  const paint = (kind) => { launch.className = 'btn' + (kind ? ' btn-' + kind : ''); };
  const setPickerTier = (info, isBlend) => {
    if (blendEl) {
      if (isBlend) {
        clear(blendEl);
        blendEl.append(blendMarkEl());
        blendEl.hidden = false;
      } else {
        blendEl.hidden = true;
        clear(blendEl);
      }
    }
    if (!tierEl || !toggle) return;
    if (!info && !isBlend) {
      tierEl.hidden = true;
      clear(tierEl);
      delete tierEl.dataset.tier;
      delete tierEl.dataset.blend;
      toggle.classList.remove('has-tier');
      return;
    }
    populateTierStrip(tierEl, info, { iconOnly: true, blend: !!isBlend });
    tierEl.hidden = false;
    toggle.classList.add('has-tier');
  };
  reconcilePendingTransfer();
  const row = selectedRow();
  const blend = blendEntry();
  const inst = (sup && sup.instance) || null;
  const runningId = selfRunningId();
  if (ui.fetchingRun && (modelTransfers().length > 0 || liveRun())) ui.fetchingRun = null;
  let word = 'Launch';

  if (!row && !blend) {
    setPickerTier(null, false);
    const fetching = ui.fetchingRun || (ui.pendingTransfer && ui.pendingTransfer.modelId) || null;
    const receiving = modelTransfers().length > 0;
    const chosenNode = ui.node
      ? (clusterNodes().find((n) => n.id === ui.node)
        || ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
          .find((p) => peerNodeId(p) === ui.node))
      : null;
    const nodeOffline = !!(chosenNode && (chosenNode.offline === true
      || chosenNode.status === 'offline' || chosenNode.status === 'down'));
    const chosenName = chosenNode
      ? (chosenNode.label || chosenNode.name || nodeLabel(ui.node)) : '';
    label.textContent = fetching || (receiving ? 'Fetching'
      : (ui.selected ? ui.selected + ' (gone)' : 'Select a model'));
    label.classList.toggle('is-placeholder', !fetching && !receiving);
    sub.textContent = (fetching || receiving) ? 'fetching the weights' : '';
    word = (fetching || receiving) ? 'Fetching' : 'Launch';
    paint('launch');
    launch.disabled = true;
    launch.title = nodeOffline ? chosenName + " isn't responding"
      : (fetching || receiving)
        ? 'The model is on its way to this machine; the launch starts when it lands.'
        : (ui.selected
          ? 'The model you picked isn\'t on this machine anymore. Choose another one.'
          : 'Pick a model first.');
  } else {
    const kind = modelKind(row || blend);
    const runNow = clusterRuns().find((r) => r.model === (row ? row.id : blend.blend)) || null;
    const runsRow = !!runNow;
    const remoteStarting = runsRow && runNow.machines.some((m) => m.inst.state === 'starting');
    const runningOn = runsRow && !runNow.machines.some((m) => m.self)
      ? (remoteStarting ? 'starting on ' : 'running on ')
        + runNow.machines.map(runMachineName).join(', ')
      : null;
    const blendState = blend
      ? (blend.running === true ? 'running' : (blend.status || 'ready'))
      : null;
    const state = runningOn || (blend ? blendState : (row && runningId === row.id
      ? (inst && inst.state === 'starting' ? 'starting' : 'running')
      : elsewhere(row) ? whereWord(row)
        : (!row.gguf || row.gguf.readable === false ? 'unreadable' : 'on disk')));
    label.textContent = blend ? blend.id : modelLabel(row);
    label.classList.remove('is-placeholder');
    const blendTarget = blend ? (modelRows().find((x) => !x.blend && x.id === blend.blend) || null) : null;
    setPickerTier(blend ? tierForModel(blendTarget) : tierForModel(row), !!blend);
    const gg = (blend ? (row || {}).gguf : row.gguf) || {};
    const chromeSize = measured(gg.diskOnlyBytes) > 0 && measured(gg.residentBytes) > 0
      ? fmtBytes(measured(gg.residentBytes)) + ' resident'
      : measured(gg.fileBytes) > 0 ? fmtBytes(measured(gg.fileBytes)) : null;
    const blendNamesLine = blend
      ? [row ? modelLabel(row) : null,
         blend.mode + ' across ' + ((blend.machines || []).length || 1)
           + (((blend.machines || []).length || 1) === 1 ? ' machine' : ' machines')]
           .filter(Boolean).join(' \u00b7 ')
      : null;
    sub.textContent = [blend ? null : modelCheckpointTag(row),
                       chromeSize,
                       blend ? blendNamesLine : entryTag(row),
                       kind !== 'chat' && kind !== 'blend' ? KIND_LABEL[kind] : null,
                       blend ? 'blend' : null,
                       state].filter(Boolean).join(' \u00b7 ');
    const busy = ui.busyAction !== null;
    const beside = launchBesideRuns();
    const run = beside ? null : liveRun();
    if (run) {
      const starting = runPending(run);
      word = ui.busyAction === 'stop' ? 'Stopping\u2026'
        : (starting ? 'Starting' : 'Stop');
      paint('stop');
      launch.disabled = busy || !(registry && registry.canControl);
      launch.title = 'Stop ' + (run.model || 'the run')
        + (starting ? ' while it starts, on ' : ' on ')
        + run.machines.map((m) => (m.self ? 'this machine' : runMachineName(m))).join(', ')
        + '.\n\nEach machine in the run is asked to stop.';
    } else if (modelTransfers().length > 0) {
      const receiving = modelTransfers()
        .map((t) => (t.self ? 'this machine' : t.name)).join(' and ');
      word = 'Fetching';
      paint('launch');
      launch.disabled = true;
      launch.title = 'A model is still on its way to ' + receiving
        + '. The launch starts when it lands, or cancel the transfer on the '
        + 'Models screen if it is not wanted.';
    } else if (blend && !row) {
      word = 'Launch';
      paint('launch');
      launch.disabled = true;
      launch.title = 'The model this blend names isn\u2019t on this machine anymore.';
    } else if (!beside && runningId === row.id) {
      const starting = !!(inst && inst.state === 'starting');
      word = starting ? 'Starting' : 'Stop';
      paint('stop');
      launch.disabled = busy || !(inst && inst.allowControl);
      launch.title = starting ? 'Stop ' + row.id + ' while it starts.'
        : 'Stop ' + row.id + '.';
    } else if (ui.busyAction === 'run:' + row.id || pendingRemoteStart(row, leaderNode())) {
      const remoteFetch = elsewhere(row) && !isSlicedOnlyRow(row);
      word = remoteFetch ? 'Fetching\u2026' : 'Starting\u2026';
      paint('launch');
      launch.disabled = true;
      launch.title = remoteFetch
        ? 'Fetching ' + row.id + ' for the machine that will run it.'
        : 'Waiting for this server to respond.';
    } else if (kind !== 'chat') {
      word = 'Companion';
      paint(null);
      launch.disabled = true;
      launch.title = '';
    } else if (elsewhere(row) && !entryHolders(row).length && !isSlicedOnlyRow(row)) {
      word = 'Launch';
      paint('launch');
      launch.disabled = true;
      launch.title = '';
    } else if (row.gguf && row.gguf.readable === false) {
      word = 'Unreadable';
      paint(null);
      launch.disabled = true;
      launch.title = '';
    } else {
      const why = placementRefusal();
      const lead = leaderNode();
      const on = !lead || lead.self ? 'this machine' : (lead.name || lead.host);
      const queued = ui.queuedLaunch;
      const waiting = stopIsPending();
      const startUnit = blend
        ? 'the ' + blend.id + ' blend (' + row.id + ')'
        : row.id;
      if (queued) {
        word = 'Queued';
        paint('launch');
        launch.disabled = !(registry && registry.canControl);
        launch.title = 'Start ' + startUnit + ' as soon as the machine has finished '
          + 'unloading. Press again to cancel.';
      } else {
        word = 'Launch';
        paint('launch');
        launch.disabled = (busy && !waiting) || !(registry && registry.canControl) || !!why;
        launch.title = why || ('Start ' + startUnit + ' on ' + on
          + '.');
      }
    }
  }
  actionFace(launch, word);
  renderLaunchNote();
  $('model-picker-toggle').title = label.textContent
    + (sub.textContent ? ' \u00b7 ' + sub.textContent : '');
  $('model-picker-toggle').setAttribute('aria-expanded', String(ui.pickerOpen));
  $('model-picker').hidden = !ui.pickerOpen;
  if (!ui.pickerOpen) ui.modelHover = null;
  renderRunsMenu();
}

const ACTION_ICON = {
  Launch: '<path class="face-fill" d="M8 5.5v13l10.5-6.5z"/>',
  Send: '<path d="M21 3L10 14M21 3l-6.5 18-4.5-7L3 9.5 21 3z"/>',
  Stop: '<rect class="face-fill" x="6.5" y="6.5" width="11" height="11" rx="1.5"/>',
  Starting: '<circle class="face-spin" cx="12" cy="12" r="9"/><rect class="face-fill" x="8.5" y="8.5" width="7" height="7" rx="1"/>',
  Stopping: '<circle class="face-spin" cx="12" cy="12" r="8"/>',
  Fetching: '<path d="M12 4v11M7 10.5l5 5 5-5M5 19.5h14"/>',
  Queued: '<circle cx="12" cy="12" r="8"/><path d="M12 7.5V12l3 2"/>',
  Companion: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
  Unreadable: '<path d="M12 4l9 15.5H3z"/><path d="M12 10v4M12 16.8v.2"/>',
};
function actionFace(btn, word) {
  const key = word.replace(/…$/, '').split(' ')[0];
  const icon = ACTION_ICON[key];
  const rest = icon ? word.replace(/…$/, '').split(' ').slice(1).join(' ') : '';
  btn.classList.toggle('is-icon', !!icon);
  if (btn.dataset.face === word) return;
  btn.dataset.face = word;
  if (!icon) { btn.textContent = word; return; }
  btn.innerHTML = '<svg class="action-face" viewBox="0 0 24 24" aria-hidden="true">' + icon + '</svg>';
  if (!rest) { btn.append(el('span', 'sr-only', word)); return; }
  btn.append(el('span', 'sr-only', key + ' '), el('span', 'action-face-rest', rest));
}

function runsWhere(run) {
  return run.machines.map((m) => (m.self ? 'this machine' : runMachineName(m))).join(' + ');
}
function runsModeWord(run) {
  return run.mode === 'single' ? 'Single' : run.mode === 'pipeline' ? 'Pipeline'
    : run.mode === 'helper' ? 'Co-Prefill' : 'Tensor';
}
async function doStopAll(runs) {
  for (const run of runs) await doStop(run);
}
function renderRunsMenu() {
  const more = $('model-runs');
  const pop = $('model-runs-pop');
  const wrap = $('launch-split');
  if (!more || !pop || !wrap) return;
  const runs = clusterRuns();
  const shown = runs.length > 0;
  more.hidden = !shown;
  wrap.classList.toggle('has-more', shown);
  if (!shown) ui.runsOpen = false;
  const launch = $('model-launch');
  const kind = (/\bbtn-(launch|stop)\b/.exec(launch.className) || [])[1] || null;
  more.className = 'btn launch-more' + (kind ? ' btn-' + kind : '');
  $('model-runs-n').textContent = String(runs.length);
  more.setAttribute('aria-label', runs.length + (runs.length === 1 ? ' model running' : ' models running')
    + ': show and stop them');
  more.title = runs.length === 1 ? '1 model running' : runs.length + ' models running';
  more.setAttribute('aria-expanded', String(!!ui.runsOpen));
  pop.hidden = !ui.runsOpen;
  if (!ui.runsOpen) { pop.dataset.draw = ''; return; }
  const signature = JSON.stringify([runs.map((r) => [r.runId, r.model, r.mode, runPending(r),
    r.machines.map((m) => [m.id, ui.stopAsked.has(m.id)])]), ui.busyAction, !!(registry && registry.canControl)]);
  if (pop.dataset.draw === signature) return;
  pop.dataset.draw = signature;
  clear(pop);
  pop.append(el('h4', 'runs-pop-head', 'Running'));
  const canControl = !!(registry && registry.canControl);
  const busy = ui.busyAction !== null;
  for (const run of runs) {
    const row = el('div', 'runs-row');
    row.setAttribute('role', 'menuitem');
    const dot = el('span', 'runs-dot' + (runPending(run) ? ' is-starting' : ''));
    dot.setAttribute('aria-hidden', 'true');
    const what = el('span', 'runs-what');
    const entry = modelRows().find((r) => r.id === run.model) || null;
    what.append(el('b', null, entry ? modelLabelWithTier(entry) : (run.model || 'a model')));
    const sub = el('small');
    sub.append(el('em', null, runsWhere(run)), document.createTextNode(' \u00b7 ' + runsModeWord(run)));
    what.append(sub);
    const stopping = runStopping(run);
    const stop = el('button', 'btn runs-stop');
    stop.type = 'button';
    actionFace(stop, stopping ? 'Stopping\u2026' : 'Stop');
    stop.disabled = busy || stopping || !canControl;
    stop.title = 'Stop ' + (run.model || 'the run') + ' on ' + runsWhere(run) + '.';
    stop.addEventListener('click', (e) => { e.stopPropagation(); doStop(run); });
    row.append(dot, what, stop);
    pop.append(row);
  }
  if (runs.length > 1) {
    const foot = el('div', 'runs-foot');
    const all = el('button', 'btn runs-stop runs-stop-all');
    all.type = 'button';
    actionFace(all, 'Stop all');
    all.disabled = busy || !canControl;
    all.title = 'Stop every model running on your machines.';
    all.addEventListener('click', (e) => { e.stopPropagation(); doStopAll(runs); });
    foot.append(all);
    pop.append(foot);
  }
}

function pickerRows() {
  const rows = modelRows();
  return rows.filter((m) => m.configured && modelKind(m) === 'chat').concat(rows.filter((m) => m.blend));
}

let pickerIdsFor = null;
let pickerIds = [];
function pickerRowIds() {
  if (pickerIdsFor !== registry) {
    pickerIdsFor = registry;
    pickerIds = pickerRows().map((m) => (m.blend ? m.blend : m.id))
      .filter((id, i, a) => id && a.indexOf(id) === i);
  }
  return pickerIds;
}

function setModelHover(row) {
  if (ui.modelHover === row) return;
  ui.modelHover = row;
  renderPlanningTab();
}

function renderPickerList() {
  const box = $('model-picker-list');
  const count = $('model-picker-count');
  if (!box) return;
  clear(box);
  const needle = ui.pickerSearch.trim().toLowerCase();
  const inst = (sup && sup.instance) || null;
  const runningId = selfRunningId();
  const runningBlendTargets = new Set(modelRows()
    .filter((m) => m.blend && m.running === true)
    .map((m) => m.blend));

  const all = pickerRows();
  const missingIds = new Set(all.filter((m) => missingEverywhere(m)).map((m) => m.id));
  const missingCount = missingIds.size;
  const verdicts = new Map(((mainAnswer() || {}).rows || []).map((r) => [r.id, r.runnable]));
  const runsNow = clusterRuns();
  const pickerNodes = planNodes();
  const pickerMode = shownPlacement();
  const pickerAuto = pickerRowsAuto();
  const shown = all.filter((m) => {
    if (needle) {
      const target = m.blend ? (modelRows().find((x) => !x.blend && x.id === m.blend) || null) : m;
      const tier = tierForModel(target);
      const holders = m.blend
        ? (Array.isArray(m.machines) ? m.machines.map((x) => x.name).join(' ') : '')
        : entryHolders(m).map((h) => h.name || h.nodeId).join(' ');
      return (m.id + ' ' + modelLabel(m) + ' ' + (m.label || '') + ' ' + (m.file || '') + ' '
              + (rowFile(m) || '') + ' '
              + ((m.gguf || {}).arch || '') + ' ' + (tier ? tier.name + ' ' + tier.sub : '')
              + ' ' + (m.blend ? 'blend ' + (target ? modelLabel(target) : m.blend) : '')
              + ' ' + holders).toLowerCase().indexOf(needle) >= 0;
    }
    return (modelKind(m) === 'chat' || modelKind(m) === 'blend')
      && (ui.pickerShowUnavailable
        || !missingIds.has(m.id)
        || (ui.selected === m.id && !m.blend));
  }).sort((a, b) => {
    const rank = (m) => (runningId === m.id ? 0 : 1);
    return rank(a) - rank(b) || String(a.id).localeCompare(String(b.id));
  });

  const collisionCounts = new Map();
  shown.forEach((m) => {
    if (m.blend) return;
    const t = entryTitle(m);
    const tier = tierForModel(m);
    if (!tier) return;
    const key = t.name + '\0' + tier.key + '\0' + (t.suffix || '');
    collisionCounts.set(key, (collisionCounts.get(key) || 0) + 1);
  });

  if (count) {
    const models = all.filter((m) => modelKind(m) === 'chat').length;
    const blends = all.filter((m) => modelKind(m) === 'blend').length;
    count.textContent = needle ? shown.length + ' of ' + all.length
      : models + ' configured'
        + (blends ? ' \u00b7 ' + blends + (blends === 1 ? ' blend' : ' blends') : '');
  }
  if (!shown.length) {
    box.append(el('div', 'empty', needle
      ? 'No model matches "' + ui.pickerSearch + '".'
      : missingCount ? 'Every model is missing from disk.'
        : 'This server doesn\'t have any models available.'));
  } else shown.forEach((m) => {
    const row = el('button', 'picker-row');
    row.type = 'button';
    row.dataset.id = m.id;
    if (m.blend) row.dataset.blend = '1';
    row.setAttribute('role', 'option');
    const picked = m.blend ? (ui.blend === m.id)
      : (ui.selected === m.id && !ui.blend);
    row.setAttribute('aria-selected', String(picked));
    if (picked) row.classList.add('is-selected');
    const blendRunsThis = runningBlendTargets.has(m.id);
    if (runningId === m.id && !m.blend && !blendRunsThis) row.classList.add('is-running');
    const hoverTarget = m.blend
      ? (modelRows().find((x) => !x.blend && x.id === m.blend) || null) : m;
    row.addEventListener('mouseenter', () => { if (!touchLed()) setModelHover(hoverTarget); });
    row.addEventListener('mouseleave', () => setModelHover(null));
    row.addEventListener('focus', () => { if (!touchLed()) setModelHover(hoverTarget); });
    row.addEventListener('blur', () => setModelHover(null));

    const main = el('div', 'picker-main');
    const title = entryTitle(m);
    const nameLine = el('div', 'picker-name');
    const kind = modelKind(m);
    if (m.blend) {
      const target = hoverTarget;
      const mach = Array.isArray(m.machines) ? m.machines : [];
      const word = m.running === true ? 'running' : (m.status || 'ready');
      const bTier = tierForModel(target);
      const cap = el('span', 'picker-row-tier');
      populateTierStrip(cap, bTier, { iconOnly: true, blend: true });
      row.classList.add('has-tier');
      row.append(cap);
      nameLine.append(blendMarkEl(), el('span', 'picker-name-text', title.name));
      if (title.suffix) nameLine.append(chip(title.suffix, 'chip-neutral'));
      row.title = [m.id,
                   (target ? modelLabel(target) : m.blend),
                   bTier ? bTier.name + ' Blend' : 'Blend',
                   blendSpread(m, mach),
                   mach.length ? mach.map((x) => x.name).filter(Boolean).join(', ') : '',
                   blendStateWord(word),
                   ...mach.filter((x) => x.busy && x.modelId)
                     .map((x) => x.name + ' is already serving ' + x.modelId)]
        .filter(Boolean).join(' \u00b7 ');
      main.append(nameLine);
      main.append(el('div', 'picker-meta', [
        (target ? modelLabel(target) : m.blend),
        blendSpread(m, mach),
      ].filter(Boolean).join(' \u00b7 ')));
      row.append(main);
      const broken = m.status === 'absent' || m.status === 'degraded';
      if (broken) row.classList.add('is-unrunnable');
      const st = m.running === true ? 'ok'
        : (broken ? 'err' : (m.status === 'busy' ? 'warn' : 'idle'));
      const labelWord = word === 'degraded' ? 'offline' : blendStateWord(word);
      row.append(stateDot(st, labelWord));
      box.append(row);
      return;
    }
    nameLine.append(el('span', 'picker-name-text', title.name));
    if (title.suffix) nameLine.append(chip(title.suffix, 'chip-neutral'));
    const g = m.gguf || {};
    const size = modelSizeLine(g);
    const tier = tierForModel(m);
    const fullWhere = whereWord(m);
    row.title = [
      title.name + (title.name !== m.id ? ' (' + m.id + ')' : ''),
      tier ? tier.name + ' \u00b7 ' + tier.sub : null,
      title.suffix,
      fullWhere,
    ].filter(Boolean).join(' \u00b7 ');
    if (kind === 'chat') {
      const cap = el('span', 'picker-row-tier');
      populateTierStrip(cap, tier, { iconOnly: true });
      row.classList.add('has-tier');
      row.append(cap);
    }
    const colKey = tier ? (title.name + '\0' + tier.key + '\0' + (title.suffix || '')) : '';
    const needsId = !tier || (collisionCounts.get(colKey) || 0) > 1;
    main.append(nameLine);
    const ckpt = modelCheckpointTag(m);
    const metaBits = [
      needsId ? m.id : null,
      ckpt,
      size,
      kind !== 'chat' ? KIND_LABEL[kind] : null,
    ].filter(Boolean);
    if (metaBits.length) main.append(el('div', 'picker-meta', metaBits.join(' \u00b7 ')));
    row.append(main);

    const activeRun = !blendRunsThis
      ? runsNow.find((r) => r.model === m.id) || null
      : null;
    const isSelfRunning = runningId === m.id && !blendRunsThis;
    const away = !isSelfRunning && !activeRun && elsewhere(m);
    const localUnreadable = !elsewhere(m) && g.readable === false;
    const holders = entryHolders(m);
    const missing = missingIds.has(m.id);
    const planRefused = verdicts.get(m.id) === false;
    const modeAllowsStream = pickerAuto
      ? (!isSlicedOnlyRow(m) || m.pipelineStreamsOffered === true)
      : (pickerMode !== 'helper'
        && (pickerMode !== 'pipeline' || m.pipelineStreamsOffered !== false)
        && (!isSlicedOnlyRow(m) || (pickerMode === 'pipeline' && m.pipelineStreamsOffered === true)));
    const streamCat = planRefused && !m.ssdStreaming && streamsOffered(m) && !missing && modeAllowsStream
      ? catalogItemForModel(m) : null;
    const streamMinGb = streamCat ? catalogStreamGb(streamCat.memory) : 0;
    const selfNode = pickerNodes.find((n) => n.self) || null;
    const holderNodes = isSlicedOnlyRow(m) ? pickerNodes : [
      ...(!away && selfNode ? [selfNode] : []),
      ...holders.map((h) => pickerNodes.find((n) => n.id === h.nodeId)).filter(Boolean),
    ];
    const needsSsdStream = !!(streamMinGb > 0 && holderNodes.length > 0 && holderNodes.some((node) => {
      const gb = machineGB(node);
      return gb === null || gb >= streamMinGb;
    }));

    let dotState = 'idle';
    let dotLabel = 'ready';
    if (isSelfRunning || (activeRun && activeRun.machines.some((x) => x.self))) {
      dotState = 'ok';
      dotLabel = (inst && inst.state === 'starting') || (activeRun && runPending(activeRun))
        ? 'starting' : 'running';
    } else if (activeRun) {
      dotState = 'ok';
      const names = activeRun.machines.map(runMachineName).filter(Boolean);
      dotLabel = names.length === 1 ? 'running on ' + names[0]
        : 'running \u00b7 ' + activeRun.machines.length + ' Macs';
    } else if (localUnreadable) {
      row.classList.add('is-unrunnable');
      dotState = 'err';
      dotLabel = 'unreadable';
    } else if (missing) {
      row.classList.add('is-unrunnable');
      dotState = 'err';
      dotLabel = 'not on any machine';
    } else if (needsSsdStream) {
      dotState = 'warn';
      dotLabel = 'needs SSD streaming';
    } else if (planRefused) {
      row.classList.add('is-unrunnable');
      dotState = 'err';
      dotLabel = "won't run";
    } else if (away) {
      dotState = 'idle';
      dotLabel = isSlicedOnlyRow(m) ? 'split across Macs' : pickerAwayWord(holders);
    }
    row.append(stateDot(dotState, dotLabel));
    box.append(row);
  });
  if (!needle && missingCount) {
    const more = el('button', 'picker-unavailable');
    more.type = 'button';
    more.dataset.pickerMore = '1';
    more.setAttribute('aria-expanded', String(!!ui.pickerShowUnavailable));
    more.textContent = (ui.pickerShowUnavailable ? 'Hide ' : 'Show ')
      + missingCount + ' unavailable';
    box.append(more);
  }
}

function opensOnDownloads() {
  return !ui.fetchTouched && !ui.fetchOpen && !!registry && !!scan
    && registry.canDownload === true && registry.canControl !== false
    && modelRows().length === 0;
}

function renderModels() {
  if (opensOnDownloads()) ui.fetchOpen = true;
  if (!modelRows().some((r) => r.configured && r.id === ui.configId)) {
    const first = modelRows().find((r) => r.configured);
    ui.configId = first ? first.id : null;
    ui.configBuiltFor = null;
  }
  renderTransfers();
  renderRunBar();
  renderRegistry();
  renderMissingStrip();
  renderConfigPanel();
  renderAddPanel();
  const blendsView = ui.kind === 'blend' && !ui.fetchOpen && !ui.addOpen;
  renderBlendPanel(blendsView);
  const workspaceEmpty = ui.workspaceEmpty;
  $('models-table-panel').hidden = ui.addOpen || ui.fetchOpen || !!workspaceEmpty;
  const emptyBox = $('models-empty');
  emptyBox.hidden = !workspaceEmpty || ui.addOpen || ui.fetchOpen;
  if (workspaceEmpty) {
    $('models-empty-title').textContent = workspaceEmpty.title;
    $('models-empty-line').textContent = workspaceEmpty.line;
    const line2 = $('models-empty-line2');
    line2.hidden = !workspaceEmpty.line2;
    if (workspaceEmpty.line2) line2.textContent = workspaceEmpty.line2;
    const action = $('models-empty-action');
    action.hidden = !workspaceEmpty.action;
    if (workspaceEmpty.action) action.textContent = 'Go to Topology';
  }
  $('models-registration').hidden = !ui.addOpen;
  $('models-kind').hidden = ui.addOpen || ui.fetchOpen || blendsView;
  $('models-kind-label').hidden = ui.addOpen || ui.fetchOpen || blendsView;
  $('models-installed-toggle').setAttribute('aria-checked', String(!ui.fetchOpen && !blendsView));
  $('models-fetch-toggle').setAttribute('aria-checked', String(ui.fetchOpen));
  $('models-blends-toggle').setAttribute('aria-checked', String(blendsView));
  $('models-registry-note').hidden = ui.fetchOpen;
  $('models-catalog-note').hidden = !ui.fetchOpen;
  $('models-add-toggle').textContent = ui.addOpen ? 'Back to models' : 'Add model';
  $('models-token').hidden = !ui.fetchOpen;
  renderFetchPanel();
}

function renderRunBar() {
  const box = $('models-run');
  const inst = (sup && sup.instance) || null;
  const st = inst ? inst.state : 'off';
  const entry = findEntry(inst && inst.modelId);
  clear(box);

  const stateField = field('State', '');
  const run = el('span', 'runstate');
  run.dataset.state = st;
  run.append(el('span', 'runstate-dot'));
  run.append(RUN_STATE_LABEL[st] || st);
  stateField.lastChild.append(run);
  box.append(stateField);

  box.append(field('Model', inst && inst.modelId ? inst.modelId : DASH,
                   inst && inst.modelId ? 'accent' : ''));
  const runCtx = inst && inst.ctx > 0 ? inst.ctx : (entry && entry.ctx > 0 ? entry.ctx : 0);
  box.append(field('Context', runCtx > 0 ? fmtInt(runCtx) : DASH, '',
    entry ? 'This model doesn\'t have a context size set.'
          : 'Nothing in the registry matches this model ID, so its context size is unknown.'));
  const dead = st === 'failed';
  const exit = dead && inst
    ? (inst.exitSignal ? 'signal ' + inst.exitSignal
       : (inst.exitCode === null || inst.exitCode === undefined ? null
          : 'exit ' + inst.exitCode))
    : null;
  box.append(field('Port', (st === 'ready' || st === 'starting' || dead) && inst && inst.port
    ? inst.port : DASH,
    '', (st === 'ready' || st === 'starting')
      ? 'The model server is listening on this port.'
      : 'The port this run was assigned. Nothing is listening on it now.'));
  box.append(field(dead ? 'Exit' : 'Process',
    dead ? (exit || DASH) : (inst && inst.processId ? fmtInt(inst.processId) : DASH),
    dead && exit ? 'err' : '',
    dead ? 'How the model process ended.' : 'The operating system\'s process ID.'));
  const ran = dead ? (inst && inst.lastUptimeSeconds)
    : (inst && inst.uptimeSeconds);
  box.append(field(dead ? 'Ran for' : 'Uptime',
    ran ? fmtDuration(ran) : DASH, '',
    dead ? 'How long the model process ran before it ended.'
         : 'How long the current process has been running.'));

  const actions = el('div', 'runbar-actions');
  if (runHasEngine(inst)) {
    const stop = el('button', 'btn btn-icon');
    stop.setAttribute('aria-label', st === 'stopping' ? 'Stopping the model' : 'Stop the model');
    stop.append(svgIcon('stop'));
    stop.type = 'button';
    stop.dataset.action = 'stop';
    stop.disabled = st === 'stopping' || ui.busyAction === 'stop' || !(inst && inst.allowControl);
    stop.title = inst && inst.allowControl
      ? 'Stop the model process. Any requests in progress will be cut off. The registry isn\'t affected.'
      : 'This Jucee is read-only, so it can\'t stop the model.';
    actions.append(stop);
  }
  box.append(actions);
  box.querySelectorAll('.runbar-field').forEach((node) => {
    if (node.querySelector('.runbar-value').textContent === DASH) node.remove();
  });
  $('models-run-panel').classList.toggle('is-empty', st === 'off');
  $('models-run-panel').hidden = !sup || (st === 'off' && !actionErrorText());
  box.hidden = st === 'off';

  const note = $('models-run-note');
  note.dataset.tone = '';
  const err = actionErrorText();
  if (err) {
    note.textContent = err;
    note.dataset.tone = 'err';
  } else if (st === 'failed') {
    note.textContent = (inst && inst.lastError) ? failedLaunchText(inst) : 'The model stopped before it was ready.';
    note.dataset.tone = 'err';
  } else if (st === 'off') {
    note.textContent = '';
  } else {
    note.textContent = '';
  }

  const prog = $('models-progress');
  const timeout = (sup && sup.readyTimeoutSeconds) || 0;
  if (st === 'starting') {
    prog.hidden = false;
    clear(prog);
    const used = (inst && inst.uptimeSeconds) || 0;
    const isWorker = !!(inst && inst.role && inst.role !== 'coordinator');
    const copy = el('div', 'runprogress-copy');
    if (isWorker) {
      copy.append('waiting for the machine that leads this run \u00b7 ' + fmtDuration(used) + ' elapsed');
    } else {
      const track = el('div', 'runprogress-track');
      const fill = el('div', 'runprogress-fill');
      fill.style.transform = 'scaleX(' + (timeout ? Math.min(100, (used / timeout) * 100) / 100 : 0) + ')';
      track.append(fill);
      prog.append(track);
      copy.append('loading weights \u00b7 ' + fmtDuration(used) + ' elapsed');
      if (timeout) copy.append(' \u00b7 the supervisor will wait ' + fmtDuration(timeout));
    }
    prog.append(copy);
  } else {
    prog.hidden = true;
    clear(prog);
  }
}

const pullCancelAsked = new Set();

function renderTransfers() {
  const panel = $('models-transfers');
  const list = $('models-transfers-list');
  const moving = modelTransfers();
  panel.hidden = moving.length === 0;
  const activeKeys = new Set();
  const existing = new Map();
  for (const child of Array.from(list.children)) {
    if (child.dataset && child.dataset.transferKey) existing.set(child.dataset.transferKey, child);
  }
  const ordered = [];
  for (const t of moving) {
    const d = t.d;
    const key = t.id || (t.self ? 'self' : ((t.host || '') + ':' + String(t.port || 0)));
    activeKeys.add(key);
    const pct = transferPercent(d);
    const from = machineAt(d.from);
    const stats = [];
    if (d.have > 0 && d.total > 0) stats.push([d.slice ? 'Copied' : 'Downloaded', fmtBytesPair(d.have, d.total)]);
    if (d.rate !== null && d.rate > 0) {
      stats.push(['Speed', fmtBytes(d.rate) + '/s']);
      if (d.total > d.have) stats.push(['Time left', fmtDuration((d.total - d.have) / d.rate)]);
    }
    if (from) stats.push(['From', from]);
    const route = transferRoute(d);
    if (route) stats.push(['Over', route]);

    let bar = existing.get(key) || null;
    if (!bar || !bar._live) {
      bar = el('div', 'fetchbar transfer');
      bar.dataset.transferKey = key;
      bar.dataset.state = 'running';
      const top = el('div', 'fetchbar-top');
      const who = el('div', 'fetchbar-who');
      who.append(el('span', 'fetchbar-dot'));
      const verb = el('span', 'fetchbar-verb');
      const name = el('span', 'fetchbar-name');
      const sliceTag = el('span', 'fetchbar-quant', 'slice');
      const stepTag = el('span', 'fetchbar-quant');
      who.append(verb, name, sliceTag, stepTag);
      top.append(who);
      const actions = el('div', 'fetchbar-actions');
      const pctEl = el('span', 'fetchbar-pct');
      const cancel = el('button', 'btn', 'Cancel');
      cancel.type = 'button';
      cancel.dataset.action = 'cancel-pull';
      actions.append(pctEl, cancel);
      top.append(actions);
      bar.append(top);
      const track = el('div', 'runprogress-track');
      const fill = el('div', 'runprogress-fill');
      track.append(fill);
      bar.append(track);
      const stage = el('div', 'fetchbar-stage');
      bar.append(stage);
      const statsEl = el('div', 'fetchbar-stats');
      bar.append(statsEl);
      bar._live = { verb, name, sliceTag, stepTag, pctEl, cancel, track, fill, stage, statsEl };
    }
    const live = bar._live;
    bar.dataset.node = t.id || '';
    bar.dataset.paused = String(d.reconnecting);
    live.verb.textContent = (t.self ? 'This Mac' : t.name) + ' is receiving';
    live.name.textContent = d.file || 'a model';
    live.name.title = d.file || '';
    live.sliceTag.hidden = !d.slice;
    live.sliceTag.textContent = d.slice ? 'its share' : '';
    live.stepTag.hidden = !d.steps;
    live.stepTag.textContent = d.steps ? ('file ' + d.step + ' of ' + d.steps) : '';
    live.pctEl.hidden = pct === null;
    live.pctEl.textContent = pct !== null ? Math.floor(pct) + '%' : '';
    const cancelling = pullCancelAsked.has(key);
    live.cancel.dataset.transferKey = key;
    if (t.self) {
      live.cancel.dataset.self = '1';
      delete live.cancel.dataset.host;
      delete live.cancel.dataset.port;
    } else {
      delete live.cancel.dataset.self;
      live.cancel.dataset.host = t.host || '';
      live.cancel.dataset.port = String(t.port || 0);
    }
    live.cancel.textContent = cancelling ? 'Cancelling\u2026' : 'Cancel';
    live.cancel.disabled = cancelling || ui.busyAction === 'cancel-pull' || !(registry && registry.canControl);
    live.cancel.title = 'Stop this transfer. What has arrived stays on '
      + (t.self ? 'this machine' : t.name)
      + ', unregistered, and the launch it came from waits for weights that '
      + 'will not come.';
    live.track.classList.toggle('indeterminate', pct === null);
    live.fill.style.transform = 'scaleX(' + (pct === null ? 1 : Math.max(0, Math.min(100, pct)) / 100) + ')';
    live.stage.hidden = !(d.reconnecting || d.slice);
    live.stage.textContent = d.reconnecting
      ? ('Reconnecting to ' + (from || 'the sender') + ', what has arrived is kept')
      : d.slice
        ? 'This is a copy of its share from ' + (from || (t.self ? 'another Mac' : 'this Mac'))
          + (route ? ' over ' + route : '') + ', not an Internet download.'
        : '';
    live.statsEl.hidden = stats.length === 0;
    populateFetchStats(live.statsEl, stats);
    ordered.push(bar);
  }
  for (const key of Array.from(pullCancelAsked)) {
    if (!activeKeys.has(key)) pullCancelAsked.delete(key);
  }
  for (const [key, node] of existing) {
    if (!activeKeys.has(key)) node.remove();
  }
  for (let i = 0; i < ordered.length; i++) {
    if (list.children[i] !== ordered[i]) list.insertBefore(ordered[i], list.children[i] || null);
  }
}

const RUN_STATE_LABEL = {
  off: 'No model loaded',
  starting: 'Starting',
  ready: 'Ready',
  stopping: 'Stopping',
  failed: 'Failed',
};

function runUp(inst) {
  return !!inst && (inst.state === 'ready' || inst.state === 'starting');
}

function runHasEngine(inst) {
  return runUp(inst) || (!!inst && inst.state === 'stopping');
}

function machineStopping(m) {
  return ui.stopAsked.has(m.id);
}

function runStopping(run) {
  return run.machines.some(machineStopping);
}

function field(label, value, cls, why) {
  const f = el('div', 'runbar-field');
  f.append(el('div', 'runbar-label', label));
  const v = el('div', 'runbar-value' + (cls ? ' ' + cls : ''),
               value === undefined || value === null ? DASH : value);
  if (why) v.title = why;
  f.append(v);
  return f;
}

function findEntry(id) {
  if (!id || !registry || !Array.isArray(registry.models)) return null;
  return registry.models.filter((m) => m.id === id)[0] || null;
}

let lastRegistryDraw = { registry: null, scan: null, catalog: null, ui: null };
function invalidateRegistry() {
  lastRegistryDraw = { registry: null, scan: null, catalog: null, ui: null };
}
function companionFileNames() {
  const set = new Set();
  ((registry && Array.isArray(registry.models)) ? registry.models : []).forEach((m) => {
    [m.vision, m.mtpModel, m.specPrefillModel].forEach((p) => {
      if (p) set.add(baseName(p));
    });
  });
  const draft = specDraftModel();
  if (draft) set.add(baseName(draft));
  return set;
}

function catalogSideFiles() {
  const set = new Set();
  ((catalog && Array.isArray(catalog.items)) ? catalog.items : []).forEach((item) => {
    if (item.runnable === false && item.path) set.add(baseName(item.path));
  });
  return set;
}

function catalogRunnableFiles() {
  const set = new Set();
  ((catalog && Array.isArray(catalog.items)) ? catalog.items : []).forEach((item) => {
    if (item.runnable !== false && item.path) set.add(baseName(item.path));
  });
  return set;
}

function rowFile(m) {
  const own = m.file || String(m.model || '');
  return own ? baseName(own) : '';
}

function companionOwner(file) {
  if (!file) return null;
  const base = baseName(file);
  for (const m of ((registry && Array.isArray(registry.models)) ? registry.models : [])) {
    for (const key of ['vision', 'mtpModel', 'specPrefillModel']) {
      if (m[key] && baseName(m[key]) === base) return m.id;
    }
  }
  return null;
}

function entryTitle(m) {
  const spec = /-spec$/.test(String(m.id || ''));
  const base = modelLabel(m);
  const name = spec ? String(base).replace(/-spec$/, '') : base;
  const suffix = spec || (m.specPrefill && /-spec$/.test(String(m.id || '')))
    ? 'spec prefill'
    : (m.specPrefill ? 'spec prefill' : null);
  return { name, suffix };
}

function componentArchKind(arch) {
  const a = String(arch || '').toLowerCase();
  if (a === 'clip') return 'projector';
  if (a.indexOf('vision') >= 0) return 'encoder';
  if (a === 'dflash' || a === 'dflash2' || a === 'dfly2' || a === 'deepseek4-dspark' || a === 'dspark') return 'companion';
  return null;
}

function modelKind(m) {
  if (m && m.blend) return 'blend';
  const component = componentArchKind((m.gguf || {}).arch);
  if (component) return component;
  const file = rowFile(m);
  if (!file) return 'chat';
  if (catalogRunnableFiles().has(file)) return 'chat';
  if (companionFileNames().has(file) || catalogSideFiles().has(file)) return 'companion';
  return 'chat';
}

const KIND_LABEL = {
  chat: 'chat',
  projector: 'vision projector',
  encoder: 'vision encoder',
  companion: 'companion',
  blend: 'blend',
};

function kindMatches(m, filter) {
  const kind = modelKind(m);
  switch (filter) {
    case 'all': return true;
    case 'configured': return !!m.configured && modelKind(m) === 'chat';
    case 'folder': return !!m.unregistered;
    case 'companion': return kind === 'projector' || kind === 'encoder'
      || kind === 'companion';
    case 'blend': return kind === 'blend';
    default: return !!m.configured;
  }
}

const SELECTED_KEY = 'ds4-console-selected-model';
function selectedRow() {
  if (!ui.selected) return null;
  return modelRows().find((m) => m.id === ui.selected) || null;
}

function loadSelected() {
  try { return localStorage.getItem(SELECTED_KEY) || null; } catch (e) { return null; }
}

function saveSelected(id) {
  if (ui.benchSetupOn) { benchSetupSave(); return; }
  try {
    if (id) localStorage.setItem(SELECTED_KEY, id);
    else localStorage.removeItem(SELECTED_KEY);
  } catch (e) { }
}

const BLEND_KEY = 'ds4-console-selected-blend';
function loadBlend() {
  try { return localStorage.getItem(BLEND_KEY) || null; } catch (e) { return null; }
}

function saveBlend(id) {
  if (ui.benchSetupOn) { benchSetupSave(); return; }
  try {
    if (id) localStorage.setItem(BLEND_KEY, id);
    else localStorage.removeItem(BLEND_KEY);
  } catch (e) { }
}

function baseName(p) {
  const s = String(p || '');
  const i = s.lastIndexOf('/');
  return i < 0 ? s : s.slice(i + 1);
}

function registryEntry(id) {
  const models = (registry && registry.models) || [];
  return models.find((m) => m.id === id) || null;
}

function stripTrailingQuant(text, quant) {
  let out = String(text || '').trim();
  if (!out) return '';
  if (quant) {
    const esc = String(quant).trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    if (esc) out = out.replace(new RegExp('[\\s_-]+' + esc + '$', 'i'), '').trim();
  }
  const QUANT_TAIL = /(?:[\s_-]+(?:(?:u?d-?)?(?:(?:iq|q)[0-9](?:[_-][0-9a-z]+)*\s*\/\s*(?:iq|q)[0-9](?:[_-][0-9a-z]+)*|(?:iq|q)[0-9](?:[_-][0-9a-z]+)*|mxfp[0-9]+|fp[0-9]+|bf16|f16|q40routed|attnq[0-9]+|imatrix)))+$/i;
  return out.replace(QUANT_TAIL, '').trim();
}

function cleanCatalogTitle(rawTitle, item) {
  const title = String(rawTitle || '').trim();
  if (!title) return '';
  const stripped = stripTrailingQuant(title, item && item.quant);
  if (item && item.packageName) {
    const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
    if (stripped && norm(stripped) === norm(item.packageName)) return item.packageName;
    return title;
  }
  return stripped || title;
}

function modelLabel(m) {
  if (!m) return '';
  if (m.title) {
    const item = catalogItemForModel(m);
    if (item && item.packageName) {
      const cleaned = cleanCatalogTitle(m.title, item);
      if (cleaned === item.packageName) return item.packageName;
    }
    return m.title;
  }
  const own = (m.gguf && m.gguf.name) || m.name || '';
  if (!own) return m.label || m.id || '';
  const item = catalogItemForModel(m);
  if (item && item.packageName) return item.packageName;
  return modelOwnName(own);
}

function modelLabelWithTier(m) {
  if (!m) return '';
  const name = modelLabel(m);
  const tier = tierForModel(m);
  return tier ? name + ' \u00b7 ' + tier.name : name;
}

function modelOwnName(own) {
  const RECIPE = /(?:^|[\s_-])(?:u?d-?)?(?:iq?[0-9]|q[0-9])[_0-9kx]*|mxfp[0-9]|layers?[ 0-9,-]|\d{1,3},\s*\d{1,3}|gate[ /]|down|a-?proj|s-?exp|experts?|out\b|imatrix|chat|fixed|support|encoder|linearattention|attention/i;
  const at = own.search(RECIPE);
  const name = (at < 0 ? own : own.slice(0, at)).replace(/[\s_-]+$/, '').trim();
  return name || own;
}

function entryTag(m) {
  if (!m || !m.configured || !m.id) return '';
  return modelLabel(m) === m.id ? '' : m.id;
}

function fileCheckpointTag(file, arch) {
  if (!file) return null;
  const a = String(arch || '').toLowerCase();
  if (a !== 'deepseek41' && a !== 'deepseek4' && !/^DeepSeek-V4/i.test(file)) return null;
  const base = String(file).replace(/\.gguf$/i, '');
  const match = base.match(/(?:^|[-_])((?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01]))(?=$|[-_])/);
  return match ? match[1] : null;
}

function modelCheckpointTag(m) {
  if (!m || m.blend) return null;
  return fileCheckpointTag(rowFile(m), m.gguf && m.gguf.arch);
}

function modelNameById(id) {
  if (!id) return '';
  const row = modelRows().find((r) => r.id === id) || findEntry(id);
  return (row && modelLabel(row)) || id;
}

function modelRows() {
  const rows = [];
  const seenPaths = new Set();
  const list = (registry && Array.isArray(registry.models)) ? registry.models : [];
  list.forEach((m) => {
    if (m.model) seenPaths.add(m.model);
    m.configured = true;
    rows.push(m);
  });
  const files = (scan && Array.isArray(scan.files)) ? scan.files : [];
  files.forEach((f) => {
    if (f.registeredId) return;
    const dir = (registry && registry.modelsDir) || '';
    const path = dir ? dir.replace(/\/$/, '') + '/' + f.file : f.file;
    if (seenPaths.has(path)) return;
    seenPaths.add(path);
    rows.push({
      id: f.registeredId || f.file.replace(/\.gguf$/i, ''),
      model: path,
      file: f.file,
      ctx: 0,
      gguf: f.gguf || { readable: false, detail: 'not read' },
      unregistered: true,
      bytes: f.bytes,
    });
  });
  rows.sort((a, b) => String(a.id).localeCompare(String(b.id)));
  return rows;
}

function elsewhere(m) {
  return !!(m && m.configured && m.onDisk === false);
}

function entryHolders(m) {
  return (m && Array.isArray(m.holders)) ? m.holders.filter((h) => h && h.nodeId) : [];
}

function pickerAwayWord(holders) {
  const names = [];
  for (const h of holders || []) {
    const name = h.name || h.nodeId;
    if (name && names.indexOf(name) < 0) names.push(name);
  }
  if (!names.length) return 'not on any machine';
  if (names.length === 1) return 'on ' + names[0];
  return 'on ' + names.length + ' Macs';
}

function whereWord(m, opts) {
  const self = (sup && sup.nodeId) || null;
  const names = [];
  if (m && m.onDisk !== false) names.push({ id: self, name: 'this machine' });
  for (const h of entryHolders(m)) {
    const name = h.name || h.nodeId;
    if (names.some((x) => (h.nodeId && x.id === h.nodeId)
        || (!h.nodeId && x.name === name))) continue;
    names.push({ id: h.nodeId || null, name });
  }
  if (!names.length) return isSlicedOnlyRow(m) ? 'split across Macs' : 'not on any machine';
  if (opts && opts.compact && names.length >= 4) {
    return m && m.onDisk !== false
      ? 'on this machine + ' + (names.length - 1) + ' others'
      : 'on ' + names.length + ' Macs';
  }
  return 'on ' + names.map((x) => x.name).join(', ');
}

function peerReportsHere(node) {
  if (!node || node.self) return false;
  const p = topoPeer(node.id);
  const pay = p && peerPayload(p);
  return !!(pay && pay.reachable && pay.here);
}

function modelIsRunning(row) {
  if (!row || row.blend) return false;
  if (row.running === true) return true;
  if (!row.id) return false;
  if (selfRunningId() === row.id) return true;
  return clusterRuns().some((run) => run.model === row.id);
}

function missingEverywhere(row) {
  return !!(row && row.configured && modelKind(row) !== 'blend'
    && row.onDisk === false
    && entryHolders(row).length === 0
    && !isSlicedOnlyRow(row)
    && !modelIsRunning(row));
}

function missingCanRemoveDirectly(row) {
  return missingEverywhere(row) && !((row && row.files) || []).length;
}

function pairedPeerIds() {
  const self = selfId();
  if (!self) return [];
  const ids = [];
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (!p || p.self || !peerInCluster(p)) continue;
    const id = peerNodeId(p);
    if (!id || id === self) continue;
    if (ids.indexOf(id) < 0) ids.push(id);
  }
  return ids;
}

function offlinePairedPeers() {
  const out = [];
  for (const id of pairedPeerIds()) {
    const p = peerForNode(id);
    const read = p ? peerReadState(p) : { ok: false, why: 'unreachable' };
    if (!p || p.offline || !read.ok) {
      out.push({ id, name: (p && p.name) || nodeLabel(id),
                 why: p ? read.why : 'unreachable' });
    }
  }
  return out;
}

function pairedPeersReachable() {
  if (!peers || !Array.isArray(peers.peers) || !selfId()) return false;
  return offlinePairedPeers().length === 0;
}

function leaderLacksWeights(row, node) {
  if (!row || !node) return false;
  if (elsewhere(row)) {
    if (node.self) return true;
    return !entryHolders(row).some((h) => h.nodeId === node.id);
  }
  if (node.self || !row.configured || row.onDisk !== true) return false;
  if (!peerReportsHere(node)) return false;
  return !entryHolders(row).some((h) => h.nodeId === node.id);
}

function entryConflicts(m) {
  return (m && Array.isArray(m.conflicts)) ? m.conflicts.filter((c) => c && c.nodeId) : [];
}

function renderRegistry() {
  const uiKey = JSON.stringify([ui.busyAction, ui.addOpen, ui.addNote,
                                ui.addTone, ui.kind, ui.modelsSearch, ui.configId, ui.configNote,
                                ui.blend]);
  const drawn = lastRegistryDraw;
  if (registry === drawn.registry && scan === drawn.scan && catalog === drawn.catalog
      && uiKey === drawn.ui) return;
  lastRegistryDraw = { registry, scan, catalog, ui: uiKey };

  const tbody = $('models-table').tBodies[0];
  clear(tbody);
  const canControl = !!(registry && registry.canControl);
  const all = modelRows();
  const needle = ui.modelsSearch.trim().toLowerCase();
  const rows = all.filter((m) => {
    if (!kindMatches(m, ui.kind)) return false;
    if (!needle) return true;
    const target = m.blend ? (all.find((x) => !x.blend && x.id === m.blend) || null) : m;
    const tier = tierForModel(target);
    return (m.id + ' ' + modelLabel(m) + ' ' + (m.label || '') + ' ' + (m.file || '')
            + ' ' + (m.model || '') + ' ' + (tier ? tier.name + ' ' + tier.sub : '')).toLowerCase().indexOf(needle) >= 0;
  });
  const list = registry ? rows : null;
  const note = $('models-registry-note');
  note.textContent = '';
  if (registry) {
    const configured = all.filter((r) => r.configured && modelKind(r) === 'chat').length;
    const inFolder = all.filter((r) => r.unregistered).length;
    const companions = all.filter((r) => {
      const k = modelKind(r);
      return k === 'projector' || k === 'encoder' || k === 'companion';
    }).length;
    const blends = all.filter((r) => modelKind(r) === 'blend').length;
    const bits = [];
    bits.push(rows.length === all.length
      ? all.length + (all.length === 1 ? ' entry' : ' entries')
      : rows.length + ' of ' + all.length + ' shown');
    bits.push(configured + ' configured');
    if (inFolder) bits.push(inFolder + ' in the folder');
    if (companions) bits.push(companions + ' companion' + (companions === 1 ? '' : 's'));
    if (blends) bits.push(blends + ' blend' + (blends === 1 ? '' : 's'));
    const noun = ui.kind === 'blend' ? (rows.length === 1 ? ' blend' : ' blends')
      : (rows.length === 1 ? ' model' : ' models');
    note.append(rows.length + noun);
    note.title = bits.join(', ') + (registry.registryPath ? '. Saved in ' + registry.registryPath : '');
    if (registry.canControl === false) {
      note.append(' \u00b7 ');
      note.append(el('span', 'note-warn', 'read-only'));
    }
  }
  $('models-add-toggle').hidden = registry
    ? !(registry.canAdd && registry.canControl !== false) : false;

  ui.workspaceEmpty = null;
  if (!registry) return;
  if (!list.length) {
    let empty = null;
    if (ui.kind === 'blend' && !all.some((r) => modelKind(r) === 'blend')) {
      empty = { title: 'No blends yet.',
        line: 'A blend is a saved cluster setup: a model, a run mode '
          + '(Single, Pipeline or Tensor), and the machines it runs on. Save one '
          + 'and you can relaunch the exact same setup in one click.',
        line2: 'To make one, go to Topology, pick a model, choose a mode, '
          + 'select your machines, and save it as a blend.',
        action: 'topology' };
    } else if (!all.length) {
      empty = { title: 'No models yet.',
        line: registry.modelsDir
          ? 'Nothing in ' + registry.modelsDir + ' yet. Fetch one and it will appear here.'
          : 'This Jucee has no model folder, so it has nothing to list and nowhere to download to.' };
    }
    ui.workspaceEmpty = empty;
    if (empty) return;
    tbody.append(emptyRow(6, 'No models match this filter.'));
    return;
  }
  ui.workspaceEmpty = null;
  for (const m of list) {
    tbody.append(m.blend ? blendRow(m, canControl) : modelRow(m, canControl));
  }
}

function renderMissingStrip() {
  const strip = $('models-missing-strip');
  if (!strip) return;
  const text = $('models-missing-text');
  const button = $('models-missing-clean');
  const missing = modelRows().filter(missingCanRemoveDirectly);
  const installed = !ui.addOpen && !ui.fetchOpen && ui.kind !== 'blend'
    && (ui.kind === 'configured' || ui.kind === 'all');
  const show = installed && !!(registry && registry.canControl)
    && missing.length >= 2 && pairedPeersReachable();
  const sig = show ? missing.map((m) => m.id).join('\u0000') + '|' + String(ui.busyAction) : '';
  if (strip.dataset.draw === sig) return;
  strip.dataset.draw = sig;
  strip.hidden = !show;
  if (text) text.textContent = show ? missing.length + ' missing from disk' : '';
  if (button) {
    button.hidden = !show;
    button.disabled = !show || ui.busyAction !== null;
  }
}

function emptyRow(cols, message) {
  const tr = el('tr');
  const td = el('td', null, message);
  td.colSpan = cols;
  td.className = 'empty';
  td.style.textAlign = 'center';
  tr.append(td);
  return tr;
}

function modelRow(m, canControl) {
  const tr = el('tr');
  const g = m.gguf || {};
  const running = m.running === true;
  if (running) tr.className = 'is-running';
  if (m.configured) {
    tr.dataset.modelId = m.id;
    tr.tabIndex = 0;
    tr.setAttribute('aria-selected', String(ui.configId === m.id));
    tr.setAttribute('aria-label', 'Settings for ' + m.id);
    if (m.file || m.model) tr.title = m.file || m.model;
  }

  const kind = modelKind(m);
  if (kind === 'chat') {
    const tierTd = el('td', 'model-tier-cell');
    const tierCol = el('span', 'model-tier-col');
    populateTierStrip(tierCol, tierForModel(m), { compact: true });
    tierTd.append(tierCol);
    tr.append(tierTd);
  }

  const main = el('td', 'model-cell');
  const title = entryTitle(m);
  const nameLine = el('div', 'model-name');
  nameLine.append(el('span', 'model-title', title.name));
  if (g.readable && measured(g.fileBytes) !== null)
    nameLine.append(el('span', 'model-size', fmtBytes(measured(g.fileBytes))));
  main.append(nameLine);
  const meta = el('div', 'model-meta');
  const fact = (node) => {
    if (meta.childNodes.length) meta.append(el('span', 'model-sep', '\u00b7'));
    meta.append(node);
    return node;
  };
  if (!m.configured && m.file) fact(el('span', 'model-entry', m.file));
  const ckpt = m.configured ? modelCheckpointTag(m) : null;
  if (ckpt) fact(el('span', 'model-entry', ckpt));
  if (kind !== 'chat') {
    const k = el('span', 'model-kind' + (kind === 'companion' ? '' : ' is-warn'), KIND_LABEL[kind]);
    k.title = kind === 'projector'
      ? 'A vision projector. It loads alongside a model rather than replacing one.'
      : kind === 'encoder'
        ? 'A vision encoder. It loads alongside a model and can\'t run on its own.'
        : 'A file in the folder that one of the models on this machine is set up to load alongside itself.';
    fact(k);
  }
  if (kind === 'chat' && g.readable && g.ds4Family === false) {
    const warn = el('span', 'model-kind is-warn', 'Can\u2019t run: unsupported model type');
    warn.title = 'This engine doesn\'t support the "' + (g.arch || 'unknown')
      + '" architecture, so it can\'t run this file.';
    fact(warn);
  }
  const peerRun = !running
    ? clusterRuns().find((r) => r.model === m.id && !r.machines.some((x) => x.self)) : null;
  if (running) {
    fact(stateDot('ok', 'Running', 'This is the model the server is running right now.'));
  } else if (peerRun) {
    const peerWhere = peerRun.machines.map(runMachineName).join(', ');
    fact(stateDot('ok', (runPending(peerRun) ? 'Starting on ' : 'Running on ') + peerWhere,
      'This model is ' + (runPending(peerRun) ? 'starting' : 'running') + ' on ' + peerWhere + '.'));
  } else if (elsewhere(m)) {
    fact(stateDot('idle', whereWord(m, { compact: true }),
      isSlicedOnlyRow(m)
        ? 'This model is split across your Macs. It runs in Tensor or Pipeline mode across the Macs holding its parts.'
        : whereWord(m) + '. The registry is shared across your machines; the weights are not. '
          + 'Its settings can be changed here, and it runs from a machine that has the file.'));
  } else if (!g.readable) {
    fact(stateDot('err', 'unreadable', g.detail || 'This file couldn\'t be read.'));
    if (g.detail) fact(el('span', 'model-why', g.detail));
  } else if (m.unregistered) {
    fact(stateDot('info', 'on disk',
      'This file is in your model folder, and the engine can read its header. '
      + 'It isn\'t in ' + ((registry && registry.registryPath) || 'the registry')
      + ' yet, so it has no saved context size or flags. Starting it will use the '
      + 'engine\'s defaults.'));
  } else {
    fact(stateDot('idle', whereWord(m, { compact: true }),
      entryHolders(m).some((h) => h.nodeId && h.nodeId !== (sup && sup.nodeId))
        ? whereWord(m) + '. The registry is shared across your machines; the weights are not. '
          + 'Its settings can be changed here, and it runs from a machine that has the file.'
        : undefined));
  }
  for (const c of entryConflicts(m)) {
    fact(stateDot('warn', 'Settings differ on ' + (c.name || c.nodeId),
      'Written differently on ' + (c.name || c.nodeId) + ' before your machines shared one registry. '
      + 'Open its settings to choose which to keep.'));
  }
  const upd = kind === 'chat' ? updateInfoForModel(m) : null;
  if (upd) {
    const badge = el('button', 'model-update-badge', 'Newer version');
    badge.type = 'button';
    badge.dataset.action = 'open-update';
    badge.dataset.id = m.id || '';
    badge.dataset.target = upd.targetId || '';
    badge.title = upd.state === 'switch'
      ? 'A newer version is already on disk. Click to switch in Downloads.'
      : 'A newer version of this model is available. Click to view in Downloads.';
    fact(badge);
  }
  main.append(meta);
  tr.append(main);

  if (kind !== 'chat') {
    const acts = el('td', 'actions');
    const owner = companionOwner(rowFile(m));
    const hint = el('span', 'dim', owner ? 'attached to ' + owner : 'attach to a model');
    hint.title = owner
      ? 'This file loads alongside ' + owner + ', not instead of one. The model\'s row is where the attachment is named.'
      : 'This file loads alongside a model rather than replacing one. '
        + 'To use it, open that model\'s Settings and choose it there.';
    acts.append(hint);
    tr.append(acts);
    return tr;
  }

  const acts = el('td', 'actions');
  const row = el('div', 'model-actions');
  const unsupportedFolder = m.unregistered && g.readable && g.ds4Family === false;
  if (m.unregistered) {
    const hint = el('span', 'dim', unsupportedFolder ? 'unsupported' : 'not added');
    hint.title = unsupportedFolder
      ? 'This engine doesn\'t support the "' + (g.arch || 'unknown') + '" architecture, so it can\'t be added or run.'
      : 'It\'s in the folder but not in the registry yet. Add it with Add model.';
    row.append(hint);
    acts.append(row);
    tr.append(acts);
    return tr;
  }

  const missing = missingEverywhere(m);
  const rm = el('button', 'btn btn-icon btn-danger');
  rm.setAttribute('aria-label', 'Remove ' + m.id);
  rm.title = running
    ? 'Stop this model before you remove it from the registry.'
    : missing && missingCanRemoveDirectly(m)
      ? 'Remove "' + m.id + '" from the registry. No weights are on disk.'
      : 'Remove "' + m.id + '" from the registry, and say which files go with it';
  if (missing) {
    rm.classList.add('is-missing-remove');
    const offline = offlinePairedPeers().map((p) => p.name).filter(Boolean);
    if (offline.length) {
      rm.title += ' ' + offline.join(', ') + (offline.length === 1 ? ' is' : ' are')
        + ' offline, so the file may still be on ' + (offline.length === 1 ? 'it.' : 'them.');
    }
  }
  rm.append(svgIcon('trash'));
  rm.type = 'button';
  rm.dataset.action = 'remove-model';
  rm.dataset.id = m.id;
  rm.disabled = !canControl || ui.busyAction !== null || running;
  row.append(rm);
  acts.append(row);
  tr.append(acts);
  return tr;
}

function blendStateWord(w) {
  return w === 'busy' ? 'Blocked' : w;
}

function blendRow(m, canControl) {
  const tr = el('tr');
  const target = modelRows().find((x) => !x.blend && x.id === m.blend) || null;
  const mach = Array.isArray(m.machines) ? m.machines : [];
  const word = m.running === true ? 'running' : (m.status || 'ready');
  const loaded = mach.filter((x) => x.busy && x.modelId);
  const missing = mach.filter((x) => !x.online);
  const picked = ui.blend === m.id;
  tr.dataset.modelId = m.id;
  tr.dataset.blend = '1';
  tr.tabIndex = 0;
  tr.setAttribute('aria-selected', String(picked));
  tr.setAttribute('aria-label', 'Select blend ' + m.id);
  tr.title = [m.id,
              (target ? modelLabel(target) : m.blend),
              blendSpread(m, mach),
              blendStateWord(word)].filter(Boolean).join(' \u00b7 ');

  const tierTd = el('td', 'model-tier-cell');
  const tierCol = el('span', 'model-tier-col');
  populateTierStrip(tierCol, tierForModel(target), { compact: true, blend: true });
  tierTd.append(tierCol);
  tr.append(tierTd);

  const main = el('td', 'model-cell');
  main.append(el('div', 'model-name', m.id));
  const meta = el('div', 'model-meta');
  const fact = (node) => {
    if (meta.childNodes.length) meta.append(el('span', 'model-sep', '\u00b7'));
    meta.append(node);
    return node;
  };
  fact(el('span', 'model-entry', target ? modelLabel(target) : m.blend));
  fact(el('span', 'model-kind', blendSpread(m, mach)));
  const st = m.running === true ? 'ok'
    : (word === 'absent' || word === 'degraded' ? 'err' : (word === 'busy' ? 'warn' : 'idle'));
  const why = m.running === true
    ? 'Every machine this blend names is running ' + (target ? target.id : m.blend) + '.'
    : word === 'absent'
      ? 'The model this blend names is not an entry in the registry, so there is nothing to launch.'
      : word === 'degraded'
        ? 'A machine this blend names is missing: ' + missing.map((x) => x.name).join(', ')
          + '. A deployment that cannot count a machine is unavailable, not slower.'
        : word === 'busy'
          ? loaded.map((x) => x.name + ' is already serving ' + x.modelId).join(', ')
            + '. Stop that run from the list beside Launch to free this blend.'
          : 'Every machine this blend names is free.';
  fact(stateDot(st, blendStateWord(word), why));
  main.append(meta);
  tr.append(main);

  const acts = el('td', 'actions');
  const row = el('div', 'model-actions');
  const run = el('button', 'btn btn-icon');
  run.setAttribute('aria-label', 'Run ' + m.id);
  run.title = 'Start the ' + m.id + ' blend: '
    + (target ? target.id : m.blend) + ', ' + blendSpread(m, mach) + '.';
  run.append(svgIcon('play'));
  run.type = 'button';
  run.dataset.action = 'run';
  run.dataset.id = m.id;
  run.disabled = ui.busyAction !== null || !canControl
    || m.running === true
    || (m.running !== true && (word === 'absent' || word === 'degraded' || word === 'busy'));
  if (!canControl) {
    run.title = 'This Jucee is read-only: it can list blends but can\'t start them.';
  } else if (run.disabled) {
    run.title = why;
  }
  row.append(run);

  const rm = el('button', 'btn btn-icon btn-danger');
  rm.setAttribute('aria-label', 'Remove blend ' + m.id);
  rm.title = 'Remove "' + m.id + '" from the registry. The saved setup only, '
    + 'the model and its files stay where they are.';
  rm.append(svgIcon('trash'));
  rm.type = 'button';
  rm.dataset.action = 'remove-blend';
  rm.dataset.id = m.id;
  rm.disabled = !canControl || ui.busyAction !== null || m.running === true;
  row.append(rm);
  acts.append(row);
  tr.append(acts);
  return tr;
}

function blendRenameValue() {
  const input = $('blend-name-input');
  return input ? input.value.replace(/[\u0000-\u001f\u007f]+/g, ' ').trim() : '';
}

function blendIsDirty() {
  const blend = blendEntry();
  const input = $('blend-name-input');
  return !!blend && ui.blendNameFor === blend.id && !!input && input.value !== input.defaultValue;
}

function syncBlendRenameActions() {
  const actions = $('blend-actions');
  const save = $('blend-save');
  const cancel = $('blend-cancel');
  const note = $('blend-note');
  if (!actions || !save || !cancel || !note) return;
  const blend = blendEntry();
  const dirty = blendIsDirty();
  const typed = blendRenameValue();
  const canControl = !!(registry && registry.canControl);
  const busy = ui.busyAction !== null;
  const noteText = ui.blendRenameNote || '';
  actions.hidden = !dirty && !noteText;
  actions.classList.toggle('is-editing', dirty);
  save.hidden = !dirty;
  cancel.hidden = !dirty;
  save.disabled = !canControl || busy || !blend || !typed || typed === blend.id;
  save.classList.toggle('btn-primary', dirty && canControl && !!typed && typed !== (blend && blend.id));
  cancel.disabled = busy;
  note.textContent = noteText;
  note.dataset.tone = ui.blendRenameTone || '';
}

function renderBlendName(blend) {
  if (!blend) return;
  const input = $('blend-name-input');
  if (ui.blendNameFor !== blend.id) {
    ui.blendNameFor = blend.id;
    ui.blendNameEditing = false;
    ui.blendRenameNote = '';
    ui.blendRenameTone = '';
    if (input) {
      input.defaultValue = blend.id;
      input.value = blend.id;
      input.placeholder = blend.id;
    }
  }
  const title = $('blend-title');
  if (title && title.textContent !== blend.id) title.textContent = blend.id;
  const editing = ui.blendNameEditing || (!!input && input.value !== input.defaultValue);
  const head = $('blend-name');
  const btn = $('blend-rename');
  if (head) head.hidden = editing;
  if (input) input.hidden = !editing;
  if (btn) btn.disabled = !(registry && registry.canControl) || ui.busyAction !== null;
  syncBlendRenameActions();
}

function startBlendRename() {
  if (!(registry && registry.canControl) || ui.busyAction !== null) return;
  const blend = blendEntry();
  if (!blend) return;
  ui.blendNameFor = blend.id;
  ui.blendNameEditing = true;
  const input = $('blend-name-input');
  if (input && input.value === input.defaultValue) {
    input.defaultValue = blend.id;
    input.value = blend.id;
  }
  renderBlendName(blend);
  if (input) {
    input.focus();
    input.select();
  }
}

function leaveBlendRename(revert, refocus) {
  const blend = blendEntry();
  const input = $('blend-name-input');
  if (revert && input && blend) {
    input.value = input.defaultValue;
    ui.blendRenameNote = '';
    ui.blendRenameTone = '';
  }
  ui.blendNameEditing = false;
  if (blend) renderBlendName(blend);
  if (refocus && $('blend-rename') && !$('blend-name').hidden) $('blend-rename').focus();
}

async function doBlendRename() {
  if (ui.busyAction !== null || !(registry && registry.canControl)) return;
  const blend = blendEntry();
  if (!blend) return;
  const nextId = blendRenameValue();
  if (!nextId || nextId === blend.id) {
    leaveBlendRename(true, true);
    return;
  }
  const oldId = blend.id;
  ui.busyAction = 'blend-rename';
  ui.blendRenameNote = '';
  ui.blendRenameTone = '';
  syncBlendRenameActions();
  try {
    const res = await postJSON('blends', { from: oldId, id: nextId });
    if (res && Array.isArray(res.models)) registry = res;
    ui.blend = nextId;
    saveBlend(nextId);
    ui.blendNameFor = nextId;
    ui.blendNameEditing = false;
    const input = $('blend-name-input');
    if (input) {
      input.defaultValue = nextId;
      input.value = nextId;
      input.placeholder = nextId;
    }
    invalidateRegistry();
  } catch (err) {
    ui.blendRenameNote = String(err && err.message ? err.message : err);
    ui.blendRenameTone = 'err';
  } finally {
    ui.busyAction = null;
    renderModels();
    renderModelPicker();
    if (!ui.blendNameEditing && !blendIsDirty() && $('blend-rename') && !$('blend-name').hidden) {
      $('blend-rename').focus();
    }
  }
}

function renderBlendPanel(on) {
  const panel = $('models-blend');
  const blend = on ? blendEntry() : null;
  if (on) $('models-config').hidden = true;
  panel.hidden = !blend;
  if (!blend) {
    ui.blendNameEditing = false;
    ui.blendNameFor = null;
    ui.blendRenameNote = '';
    ui.blendRenameTone = '';
    const input = $('blend-name-input');
    if (input) input.value = input.defaultValue;
    return;
  }
  const target = modelRows().find((x) => !x.blend && x.id === blend.blend) || null;
  const mach = Array.isArray(blend.machines) ? blend.machines : [];
  const word = blend.running === true ? 'running' : (blend.status || 'ready');
  const blendMode = blend.mode === 'pipeline' || blend.mode === 'tensor' || blend.mode === 'helper'
    ? blend.mode : 'single';
  const liveBlendRun = word === 'running'
    ? clusterRuns().find((r) => r.model === blend.blend
        && mach.every((x) => r.machines.some((m) => blendMachineMatch(m, x.name)))) || null
    : null;
  const loaded = mach.filter((x) => x.online === true && x.busy === true && !!x.modelId);
  renderBlendName(blend);
  const blendHead = $('blend-head');
  const blendTierCol = $('blend-tier');
  if (blendHead && blendTierCol) {
    populateTierStrip(blendTierCol, tierForModel(target), { compact: false, blend: true });
    blendTierCol.hidden = false;
    blendHead.classList.add('has-tier');
  }

  const facts = $('blend-facts');
  clear(facts);
  const fact = (label, value) => {
    const cell = el('div');
    cell.append(el('dt', null, label), el('dd', null, value));
    facts.append(cell);
  };
  fact('Model', target ? modelLabel(target) : blend.blend);
  fact('Strategy', blend.mode);

  const tIds = topoClusterIds();
  const tMachines = tIds.map(topoMachine);
  const tById = new Map(tMachines.map((m) => [m.id, m]));
  const tLinks = topoLinks().filter((l) => tById.has(l.a) && tById.has(l.b));
  const plan = liveBlendRun ? null : planDrawn('blend', { mode: blendMode });

  const sizeErr = plan ? plan.issues.some((i) => i.size === true) : false;
  const stateWord = word === 'ready' && sizeErr ? 'Won\u2019t fit'
    : blendStateWord(word);
  fact('State', stateWord);
  const stateCells = facts.querySelectorAll('dd');
  if (stateCells.length === 3 && stateWord !== word) {
    stateCells[2].classList.add('w');
  } else if (stateCells.length === 3 && word === 'running') {
    stateCells[2].classList.add('ok');
  }

  const heading = $('blend-plan-heading');
  const planBox = $('blend-plan');
  const rowsBox = $('blend-plan-rows');
  const split = $('blend-split');
  const scale = $('blend-split-scale');
  const notes = $('blend-notes');
  const notesList = $('blend-notes-list');
  const banner = $('blend-banner');
  const out = $('blend-out');
  heading.textContent = liveBlendRun ? 'Running now' : 'Plan if launched now';
  clear(rowsBox);
  clear(split);
  clear(scale);
  clear(notesList);
  clear(banner);
  clear(out);
  banner.hidden = true;
  banner.classList.remove('w', 'ok');
  out.hidden = true;
  const drawable = liveBlendRun
    ? true
    : !!plan.model && plan.nodes.length > 0;
  const covered = liveBlendRun
    ? true
    : mach.every((x) => plan.nodes.some((n) => blendMachineMatch(n, x.name)));
  const absentMachines = liveBlendRun
    ? []
    : mach.filter((x) => !plan.nodes.some((n) => blendMachineMatch(n, x.name)));
  heading.hidden = !drawable;
  planBox.hidden = !drawable;
  notes.hidden = true;
  const linkTextFor = (links, a, b) => {
    const l = topoLinkBetween(links, a, b);
    if (!l) return '\u2014';
    return l.answered ? topoLinkLabel(l) : topoMissLabel(l);
  };
  const drawNotInBlend = () => {
    const named = planNodes();
    const others = clusterNodes().filter((n) => !named.some((p) => p.id === n.id));
    if (!others.length) return;
    const runs = clusterRuns();
    out.textContent = 'Not in this blend: ' + others.map((n) => {
      const r = runs.find((x) => x.machines.some((mm) => mm.id === n.id));
      return (n.self ? 'this machine' : (n.label || n.name || n.host))
        + ' (' + (typeof n.memTotal === 'number' ? fmtBytes(n.memTotal) : DASH) + ')'
        + (r && r.model ? ' \u00b7 running ' + r.model : '');
    }).join(', ');
    out.hidden = false;
  };
  if (drawable && liveBlendRun) {
    const run = liveBlendRun;
    const stageOf = (m) => {
      const hit = /^(\d+):/.exec(String((m.inst && m.inst.layers) || ''));
      return hit ? parseInt(hit[1], 10) : 0;
    };
    const ordered = run.machines.slice().sort((a, b) => stageOf(a) - stageOf(b));
    const tensor = run.mode === 'tensor' && ordered.length > 1;
    const single = ordered.length < 2 || (run.mode !== 'pipeline' && run.mode !== 'tensor');
    const spread = !single;
    const blocks = (target && target.gguf && target.gguf.blockCount) || null;
    banner.hidden = false;
    banner.classList.add('ok');
    const bline = el('div');
    bline.append(el('b', null, 'Running now'),
      ' \u00b7 ' + fmtDuration(run.uptimeSeconds) + ' up \u00b7 serving on '
      + ordered.length + (ordered.length === 1 ? ' machine.' : ' machines.'));
    banner.append(bline, el('small', null,
      'Stop it from the cluster bar on Topology. Nothing in this blend can be launched again until it stops.'));
    if (spread && !tensor && blocks) {
      let at = 0;
      ordered.forEach((m) => {
        const hit = /^(\d+):(\d+|output)$/.exec(String((m.inst && m.inst.layers) || ''));
        const from = hit ? parseInt(hit[1], 10) : 0;
        const count = hit ? (hit[2] === 'output' ? blocks - from
          : parseInt(hit[2], 10) - from + 1) : 0;
        const seg = el('div');
        seg.style.flex = String(Math.max(count, 1));
        seg.style.background = 'var(--node-' + machineColour(m) + ')';
        if (count >= 4) seg.textContent = at + '\u2013' + (at + count - 1);
        at += count;
        split.append(seg);
      });
      split.hidden = false;
      scale.append(el('span', null, 'layer 0'));
      scale.append(el('span', null, blocks + ' layers across ' + ordered.length + ' machines'));
      scale.append(el('span', null, String(blocks - 1)));
      scale.hidden = false;
    }
    const head = el('div', 'blend-plan-row head');
    ['\u00a0', 'Machine', spread ? (tensor ? 'Share' : 'Layers') : 'Layers',
     'Memory resident / total', spread ? (tensor ? 'Link' : 'To next stage') : 'Link', 'Now']
      .forEach((t) => head.append(el('span', null, t)));
    rowsBox.append(head);
    const coordinatorId = run.coordinator ? run.coordinator.id : null;
    ordered.forEach((m, i) => {
      const row = el('div', 'blend-plan-row');
      const swatch = el('span', 'blend-swatch');
      swatch.style.background = 'var(--node-' + machineColour(m) + ')';
      row.append(swatch);
      const name = el('span', 'blend-plan-name', m.label || m.name || m.host || m.id);
      const subs = [];
      if (m.self) subs.push('this machine');
      if (spread && coordinatorId && m.id === coordinatorId) subs.push('leader');
      if (subs.length) name.append(el('small', null, subs.join(' \u00b7 ')));
      row.append(name);
      const lay = el('span', 'blend-plan-lay');
      if (!spread) {
        lay.textContent = 'full';
      } else if (tensor) {
        const tx = m.inst && m.inst.tpExperts;
        lay.textContent = tx && tx.of && tx.count * ordered.length !== tx.of
          ? tx.count + '/' + tx.of : '1/' + ordered.length;
      } else {
        const hit = /^(\d+):(\d+|output)$/.exec(String((m.inst && m.inst.layers) || ''));
        if (hit && blocks) {
          const from = parseInt(hit[1], 10);
          const to = hit[2] === 'output' ? blocks - 1 : parseInt(hit[2], 10);
          lay.textContent = String(from) === String(to) ? from : from + '\u2013' + to;
        } else {
          lay.textContent = '\u2014';
        }
      }
      row.append(lay);
      const mem = el('span', 'blend-plan-mem');
      const meter = el('div', 'meter');
      const fill = el('i');
      const resident = measured(metricsFor(m.id).residentModelBytes);
      const total = typeof m.memTotal === 'number' ? m.memTotal : null;
      const ratio = resident !== null && total ? resident / total : null;
      if (ratio !== null) {
        fill.style.width = (Math.min(ratio, 1) * 100).toFixed(1) + '%';
        fill.className = ratio > 1 ? 'o' : (ratio > 0.9 ? 't' : '');
      }
      meter.append(fill);
      const txt = el('div', 'txt');
      txt.append(el('b', (ratio !== null && ratio > 1) ? 'e' : null,
        resident !== null && resident > 0 ? fmtBytes(resident) : '\u2014'));
      txt.append(' of ' + (total !== null ? fmtBytes(total) : DASH) + ' total');
      mem.append(meter, txt);
      row.append(mem);
      const lnk = el('span', 'blend-plan-lnk');
      let linkText = '\u2014';
      if (spread && tensor) {
        linkText = m.id === coordinatorId ? 'leader' : linkTextFor(tLinks, m.id, coordinatorId);
      } else if (spread && i + 1 < ordered.length) {
        linkText = linkTextFor(tLinks, m.id, ordered[i + 1].id);
      }
      lnk.textContent = linkText;
      row.append(lnk);
      const st = el('span', 'blend-plan-st');
      st.append(stateDot('ok', spread && !tensor ? 'serving stage ' + (i + 1) : 'serving'));
      row.append(st);
      rowsBox.append(row);
    });
    notes.hidden = false;
    notesList.append(el('p', 'm',
      'Layers and sizes are what the engine reports for the live run, not a fresh plan.'));
    drawNotInBlend();
  } else if (drawable) {
    const ordered = plan.nodes.map((n) => ({ n, e: plan.per.get(n.id) }))
      .sort((a, b) => ((a.e && a.e.stage) || 99) - ((b.e && b.e.stage) || 99));
    const tensor = plan.mode === 'tensor' && plan.nodes.length > 1;
    const single = plan.mode === 'single' || plan.nodes.length < 2;
    const spread = !single;
    const head = el('div', 'blend-plan-row head');
    ['\u00a0', 'Machine', spread ? (tensor ? 'Share' : 'Layers') : 'Layers',
     'Memory needed / free', spread ? (tensor ? 'Link' : 'To next stage') : 'Link', 'Now']
      .forEach((t) => head.append(el('span', null, t)));
    rowsBox.append(head);
    if (covered && plan.mode === 'pipeline' && plan.nodes.length > 1) {
      let at = 0;
      ordered.forEach(({ n, e }, i) => {
        const seg = el('div');
        const count = e ? e.layerCount : 0;
        seg.style.flex = String(Math.max(count, 1));
        seg.style.background = 'var(--node-' + machineColour(n) + ')';
        if (count >= 4) {
          seg.textContent = at + '\u2013' + (at + count - 1);
        }
        at += count;
        split.append(seg);
      });
      split.hidden = false;
      scale.append(el('span', null, 'layer 0'));
      scale.append(el('span', null, plan.blocks + ' layers across ' + plan.nodes.length + ' machines'));
      scale.append(el('span', null, String(plan.blocks - 1)));
      scale.hidden = false;
    } else {
      split.hidden = true;
      scale.hidden = true;
    }
    let at = 0;
    const isLeader = (n) => {
      const lead = leaderNode();
      return lead && lead.id === n.id;
    };
    ordered.forEach(({ n, e }, i) => {
      const row = el('div', 'blend-plan-row');
      const swatch = el('span', 'blend-swatch');
      swatch.style.background = 'var(--node-' + machineColour(n) + ')';
      row.append(swatch);
      const name = el('span', 'blend-plan-name', n.label || n.name || n.host || n.id);
      const subs = [];
      if (n.self) subs.push('this machine');
      if (isLeader(n) && spread) subs.push('leader');
      if (subs.length) name.append(el('small', null, subs.join(' \u00b7 ')));
      row.append(name);
      const bm = mach.find((x) => (n.self && x.self === true)
        || blendMachineMatch(n, x.name)) || null;
      const lay = el('span', 'blend-plan-lay');
      if (!spread) {
        lay.textContent = 'full';
      } else if (tensor) {
        lay.textContent = e && e.experts != null ? e.experts + '/' + e.expertTotal
          : '1/' + plan.nodes.length;
      } else if (e && e.layers) {
        const hit = /^(\d+):(output|\d+)$/.exec(String(e.layers));
        if (hit) {
          const from = parseInt(hit[1], 10);
          const to = hit[2] === 'output' ? plan.blocks - 1 : parseInt(hit[2], 10);
          lay.textContent = String(from) === String(to) ? from : from + '\u2013' + to;
        } else {
          lay.textContent = '\u2014';
        }
      } else {
        lay.textContent = '\u2014';
      }
      row.append(lay);
      const mem = el('span', 'blend-plan-mem');
      const meter = el('div', 'meter');
      const fill = el('i');
      const need = e ? e.cost : 0;
      const loadedBytes = word === 'busy' && bm && bm.busy === true && bm.modelId
        ? (measured(metricsFor(n.id).residentModelBytes) || 0) : 0;
      const free = typeof n.memFree === 'number'
        ? n.memFree + loadedBytes : null;
      const freeWord = word === 'busy' ? ' available once stopped' : ' free';
      const ratio = free ? need / free : null;
      if (ratio !== null) {
        fill.style.width = (Math.min(ratio, 1) * 100).toFixed(1) + '%';
        fill.className = ratio > 1 ? 'o' : (ratio > 0.9 ? 't' : '');
      }
      meter.append(fill);
      const txt = el('div', 'txt');
      const b = el('b', (ratio !== null && ratio > 1) ? 'e' : null,
        need > 0 ? fmtBytes(need) : '\u2014');
      txt.append(b);
      txt.append(' of ' + (free !== null ? fmtBytes(free) : DASH) + freeWord);
      mem.append(meter, txt);
      row.append(mem);
      const lnk = el('span', 'blend-plan-lnk');
      let linkText = '\u2014';
      if (spread && tensor) {
        linkText = isLeader(n) ? 'leader' : linkTextFor(tLinks, n.id, (leaderNode() || {}).id);
      } else if (spread && i + 1 < ordered.length) {
        linkText = linkTextFor(tLinks, n.id, ordered[i + 1].id);
      }
      lnk.textContent = linkText;
      row.append(lnk);
      const loadedNow = bm && bm.online === true && bm.busy === true && !!bm.modelId;
      const says = bm && bm.online !== true ? 'offline'
        : loadedNow ? modelNameById(bm.modelId) + ' loaded'
          : 'free';
      const st = el('span', 'blend-plan-st');
      st.append(stateDot(bm && bm.online !== true ? 'err' : loadedNow ? 'warn' : 'idle', says));
      row.append(st);
      if (ratio !== null && ratio > 1) row.classList.add('bad');
      rowsBox.append(row);
    });
    for (const x of absentMachines) {
      const row = el('div', 'blend-plan-row is-offline');
      const swatch = el('span', 'blend-swatch');
      swatch.style.background = 'var(--node-' + nodeColour(x.nodeId) + ')';
      row.append(swatch);
      const name = el('span', 'blend-plan-name', x.name || 'this machine');
      row.append(name);
      row.append(el('span', 'blend-plan-lay', DASH));
      const mem = el('span', 'blend-plan-mem');
      row.append(mem);
      row.append(el('span', 'blend-plan-lnk', DASH));
      const st = el('span', 'blend-plan-st');
      st.append(stateDot('err', 'offline'));
      row.append(st);
      rowsBox.append(row);
    }
    const msgs = covered
      ? plan.issues.filter((i) => !(word === 'busy' && i.level === 'info'
          && /left out/.test(i.text))
        && !(word === 'busy'
          && /is already running .*\. Stop (?:it|those runs) first to run this blend\./.test(i.text)))
      : [];
    notes.hidden = msgs.length === 0;
    if (msgs.length) {
      for (const issue of msgs) {
        notesList.append(el('p',
          issue.level === 'error' ? 'e' : issue.level === 'warn' ? 'w' : 'm',
          issue.text));
      }
    }
    if (word === 'busy' && loaded.length) {
      banner.hidden = false;
      banner.classList.add('w');
      const bline = el('div');
      bline.append(el('b', null, 'Can\u2019t launch yet. '), loaded.map((x) => {
        const node = clusterNodes().find((m) => blendMachineMatch(m, x.name));
        const size = measured(metricsFor(x.nodeId).residentModelBytes);
        return (node ? (node.label || node.name) : (x.name || 'this machine'))
          + ' has ' + modelNameById(x.modelId) + ' loaded'
          + (size ? ' (' + fmtBytes(size) + ')' : '');
      }).join(' and ') + '. Stop it on Topology first.');
      banner.append(bline, el('small', null,
        'The plan below is what this blend gets once those machines are empty.'));
      drawNotInBlend();
    }
  }

  const saved = $('blend-saved');
  const savedLines = $('blend-saved-lines');
  saved.hidden = false;
  clear(savedLines);
  [['blend', blend.id], ['mode', blend.mode],
   ['machines', mach.map((x) => x.name || 'this machine').join(', ')]]
    .forEach(([k, v], i) => {
      if (i) savedLines.append('\n');
      savedLines.append(el('span', 'k', k.padEnd(9, ' ')));
      savedLines.append(v);
    });

  const missing = mach.filter((x) => x.online !== true).map((x) => x.name);
  const refusal = word === 'absent'
    ? ['The model this blend names is not an entry in the registry, so there is nothing to launch.', 'is-err']
    : word === 'degraded'
      ? ['A machine this blend names is offline: ' + missing.join(', ')
         + '. A deployment that cannot count a machine is unavailable, not slower.', 'is-err']
      : null;
  const line = $('blend-why');
  clear(line);
  line.hidden = refusal === null;
  if (refusal) line.append(el('div', 'plan-msg' + (refusal[1] ? ' ' + refusal[1] : ''), refusal[0]));
}

const DRAFT_MODEL = 'Qwen3.5-0.8B-Q4_K_M.gguf';
const DRAFT_CONTEXT_MAX = 262144;
const DRAFT_MIN_BYTES = 8192;
const LAUNCH_DEFAULT_CONTEXT = 131072;

function specDraftModel() {
  const files = ((scan && Array.isArray(scan.files)) ? scan.files : [])
    .filter((f) => f.gguf && f.gguf.readable);
  const arch = (f) => String((f.gguf || {}).arch || '').toLowerCase();
  const named = files.find((f) => f.file === DRAFT_MODEL && arch(f) === 'qwen35');
  if (named) return named.file;
  const drafts = files.filter((f) => arch(f) === 'qwen35' && /0\.8b/i.test(String(f.file || '')));
  if (drafts.length) return drafts[0].file;
  const qwen = files.filter((f) => arch(f) === 'qwen35');
  return qwen.length === 1 ? qwen[0].file : '';
}

function specPrefillDefaults(mainCtx) {
  const ctx = measured(mainCtx) || LAUNCH_DEFAULT_CONTEXT;
  return {
    model: specDraftModel(),
    draftCtx: Math.min(DRAFT_CONTEXT_MAX, ctx),
    minBytes: DRAFT_MIN_BYTES,
  };
}

const KV_DISK_DEFAULT_DIR = '~/Library/Caches/jucee';
const ENGINE_FIELDS = [
  { key: 'kvMemCache', group: 'ram', label: 'In memory', placeholder: '0', unit: 'GB',
    size: 'ram',
    tip: 'Keep recent conversations in memory so the next message resumes without re-reading them.' },
  { key: 'batchedSession', group: 'ram', label: 'Batched sessions', placeholder: '2', inputMode: 'numeric',
    tip: 'How many concurrent conversations the model keeps in memory, each with its own state. 1 keeps one.' },
  { key: 'memoryGuardAggressive', group: 'ram', label: 'Aggressive memory guard', type: 'checkbox',
    tip: 'Gives every launch more of this machine’s memory: macOS keeps 4 GiB free instead of 6, other apps keep a fifth of their memory instead of half, and the balanced guard’s 10 GiB minimum is off.' },
  { key: 'communityUpload', group: 'community', label: 'Upload finished benchmarks — all Macs', type: 'checkbox', defaultOn: true, keepOnReset: true,
    tip: 'Sends each finished benchmark to Community Benchmarks on jucee.ai. One choice applies to every Mac in this cluster; offline Macs catch up when they return.' },
  { key: 'kvDiskDir', group: 'disk', label: 'Cache folder', placeholder: KV_DISK_DEFAULT_DIR, wide: true,
    tip: 'Where saved conversations are kept, so an earlier conversation resumes without re-reading it.' },
  { key: 'kvDiskSpaceMb', group: 'disk', label: 'On disk', placeholder: '4', unit: 'GB',
    size: 'disk', scale: 1024,
    tip: 'How much disk saved conversations may take before the oldest are dropped.' },
  { key: 'ttl', group: 'lifetime', label: 'Unload when idle', placeholder: '1800', unit: 's',
    tip: 'Seconds with no requests before the model is unloaded. 0 keeps it loaded; a model\u2019s own setting overrides this.' },
  { key: 'temperature', group: 'sampling', label: 'Temperature', placeholder: '1', inputMode: 'decimal',
    tip: 'How varied an answer’s wording is, from 0 for the same words every time.' },
  { key: 'top_p', group: 'sampling', label: 'Top-p', placeholder: '1', inputMode: 'decimal',
    tip: 'How much of the likely wording an answer may draw from.' },
  { key: 'top_k', group: 'sampling', label: 'Top-k', placeholder: '0', inputMode: 'numeric',
    tip: 'How many of the most likely words an answer may draw from.' },
  { key: 'min_p', group: 'sampling', label: 'Min-p', placeholder: '0.05', inputMode: 'decimal',
    tip: 'The smallest chance of a word, relative to the likeliest, that may still be drawn.' },
  { key: 'maxTokens', group: 'sampling', label: 'Max tokens', placeholder: '393216', inputMode: 'numeric',
    unit: 'tokens',
    tip: 'The longest answer when a request names no limit of its own. A model\u2019s Max tokens overrides this.' },
  { key: 'kvCacheMinTokens', group: 'policy', label: 'Minimum tokens', placeholder: '512', unit: 'tokens',
    inputMode: 'numeric', positive: true,
    tip: 'Requests shorter than this are never cached.' },
  { key: 'kvCacheColdMaxTokens', group: 'policy', label: 'Cold prompt limit', placeholder: '30000', unit: 'tokens',
    tip: 'A first prompt up to this long is cached before the answer starts. 0 turns it off.' },
  { key: 'kvCacheContinuedIntervalTokens', group: 'policy', label: 'Continued prompt interval', placeholder: '10000', unit: 'tokens',
    tip: 'How often a long prompt is saved while it grows. 0 saves it only when its conversation ends or the model stops.' },
  { key: 'kvCacheBoundaryTrimTokens', group: 'boundary', label: 'Trim tokens', placeholder: '32', unit: 'tokens',
    tip: 'Tokens dropped from the end of a first-prompt save.' },
  { key: 'kvCacheBoundaryAlignTokens', group: 'boundary', label: 'Alignment tokens', placeholder: '2048', unit: 'tokens',
    tip: 'First-prompt saves land on multiples of this.' },
  { key: 'kvCacheRejectDifferentQuant', group: 'compatibility', label: 'Reject other quantizations', type: 'checkbox',
    tip: 'A saved conversation is reused only by a model quantized the same way.' },
];

let configBaseline = '';
let engineBaseline = '';
let engineLoaded = false;
let engineLoading = false;
let engineSaving = false;
let engineError = '';
let engineSaved = '';
const ENGINE_FOOT_RULE = 'Empty fields keep the engine’s default.';

function buildEngineSheet() {
  const form = $('engine-form');
  if (form.querySelector('.panel')) return;
  const groups = {};
  const panels = [
    ['samp', 'Model sampling', [['sampling', null]]],
    ['life', 'Model lifetime', [['lifetime', null]]],
    ['kv', 'Conversation cache', [['ram', null], ['disk', 'Disk storage']]],
    ['community', 'Community Benchmarks', [['community', null]]],
    ['advanced', 'Advanced settings', [['policy', 'Checkpoint policy'], ['boundary', 'Boundary saves'],
      ['compatibility', 'Compatibility']]],
  ];
  if ($('engine-port')) form.insertBefore($('engine-port'), form.firstChild);
  for (const [id, title] of panels) {
    const panel = id === 'advanced' ? engineDisclosure(title) : el('section', 'panel sec-card');
    panel.id = 'engine-sec-' + id;
    if (id !== 'advanced') panel.append(el('h2', null, title));
    form.append(panel);
    for (const [key] of panels.find((p) => p[0] === id)[2]) groups[key] = panel;
  }
  const about = el('section', 'panel sec-card');
  about.id = 'engine-about-panel';
  about.append(el('h2', null, 'About'));
  const aboutBody = el('div', 'engine-about');
  aboutBody.id = 'engine-about';
  about.append(aboutBody);
  form.append(about);
  renderEngineAbout();
  buildEngineNav();
  const SUBHEAD = Object.fromEntries(panels.flatMap((p) => p[2]).filter(([, head]) => head));
  let lastGroup = null;
  for (const f of ENGINE_FIELDS) {
    const isSwitch = f.type === 'checkbox';
    const row = el('label', 'field-row' + (isSwitch ? ' toggle' : '')
      + (f.wide ? ' wide' : '') + (f.size ? ' slider' : ''));
    row.htmlFor = 'engine-' + f.key;
    const copy = el('span', 'field-copy');
    const head = el('span', 'field-head', f.label);
    const description = el('span', 'field-hint', f.tip);
    description.id = 'engine-help-' + f.key;
    copy.append(head, description);
    const input = el('input');
    input.id = 'engine-' + f.key; input.name = f.key;
    input.type = f.type || 'text'; input.autocomplete = 'off';
    input.setAttribute('aria-describedby', description.id);
    if (!isSwitch) {
      if (f.placeholder) input.placeholder = f.placeholder;
      if (f.inputMode) input.inputMode = f.inputMode;
      else if (f.unit && f.size !== 'ram') input.inputMode = 'numeric';
    }
    if (isSwitch) {
      const track = el('span', 'switch-track');
      track.setAttribute('aria-hidden', 'true');
      row.append(input, copy, track);
    } else {
      const control = el('span', 'field-control' + (f.size ? ' size' : ''));
      let meter = null;
      if (f.size) {
        meter = el('span', 'field-extra size-meter');
        meter.id = 'engine-' + f.key + '-meter';
        meter.hidden = true;
        const bar = el('span', 'size-bar');
        bar.id = 'engine-' + f.key + '-bar';
        bar.append(el('i', 'size-fill'), el('i', 'size-model'));
        const range = el('input');
        range.type = 'range'; range.id = 'engine-' + f.key + '-range';
        range.className = 'size-range';
        range.min = '0'; range.step = '1'; range.max = '0';
        range.hidden = true;
        range.setAttribute('aria-label', f.label);
        range.addEventListener('input', () => {
          const notches = Number(range.value);
          input.value = notches > 0 ? engineSizeWrite(f, notches) : '';
        });
        bar.append(range);
        const legend = el('span', 'field-legend');
        legend.id = 'engine-' + f.key + '-extra';
        meter.append(bar, legend);
      }
      if (f.unit) {
        const box = el('span', 'engine-box');
        box.append(input, el('span', 'field-unit', f.unit));
        input.style.paddingRight = 'calc(' + String(f.unit).length + 'ch + 1.375rem)';
        control.append(box);
      } else {
        control.append(input);
      }
      if (f.key === 'kvDiskDir') {
        const browse = el('button', 'btn', 'Browse…');
        browse.type = 'button'; browse.dataset.engineBrowse = 'true';
        browse.addEventListener('click', () => openEngineFolderPicker(input, browse));
        control.append(browse);
        input.addEventListener('input', () => askEngineVolume(input.value || KV_DISK_DEFAULT_DIR));
      }
      row.append(copy, control);
      if (meter) row.append(meter);
      if (f.key === 'kvDiskDir') {
        const volume = el('span', 'field-vol');
        volume.id = 'engine-folder-volume';
        volume.hidden = true;
        row.append(volume);
      }
    }
    if (f.group !== lastGroup) {
      if (SUBHEAD[f.group]) groups[f.group].append(el('h3', 'field-group', SUBHEAD[f.group]));
      lastGroup = f.group;
    }
    groups[f.group].append(row);
    if (f.key === 'memoryGuardAggressive') {
      const wiredWarn = el('div', 'engine-wired-warn');
      wiredWarn.id = 'engine-wired-warn';
      wiredWarn.hidden = true;
      groups[f.group].append(wiredWarn);
    }
  }
}

function engineDisclosure(title) {
  const panel = el('details', 'panel sec-card engine-advanced');
  const summary = el('summary');
  const mark = svgIcon('chevron');
  mark.setAttribute('class', 'engine-advanced-chevron');
  summary.append(mark, el('h2', null, title));
  panel.append(summary);
  return panel;
}

function buildEngineNav() {
  const nav = $('engine-nav');
  if (!nav) return;
  clear(nav);
  for (const sec of $('engine-form').querySelectorAll('.sec-card')) {
    const link = el('a', null, sec.querySelector('h2').textContent);
    link.href = '#' + sec.id;
    link.dataset.id = sec.id;
    link.addEventListener('click', (e) => {
      e.preventDefault();
      if (sec.tagName === 'DETAILS') sec.open = true;
      const scroller = document.querySelector('#view-engine .engine-scroll');
      if (!scroller) return;
      const top = sec.getBoundingClientRect().top
        - scroller.getBoundingClientRect().top
        + scroller.scrollTop;
      if (typeof scroller.scrollTo === 'function') {
        try { scroller.scrollTo({ top, behavior: 'smooth' }); }
        catch (err) { scroller.scrollTo(0, top); }
      } else {
        scroller.scrollTop = top;
      }
    });
    nav.append(link);
  }
  nav.hidden = false;
  engineScrollSpy();
}

function engineScrollSpy() {
  if (typeof IntersectionObserver !== 'function') return;
  const scroller = document.querySelector('#view-engine .engine-scroll');
  const nav = $('engine-nav');
  if (!scroller || !nav || !nav.children.length) return;
  const spy = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      for (const a of nav.children) {
        if (a.classList.contains('on') !== (a.dataset.id === entry.target.id)) {
          a.classList.toggle('on', a.dataset.id === entry.target.id);
        }
      }
    }
  }, { root: scroller, rootMargin: '-80px 0px -65% 0px' });
  for (const sec of $('engine-form').querySelectorAll('.sec-card')) spy.observe(sec);
}

let engineFolderPath = '';
let engineFolderRoots = [];
let engineFolderLoading = false;
let engineFolderAsk = 0;

function engineFolderCrumbs(path) {
  const root = $('engine-folder-crumbs');
  clear(root);
  if (!path) return;
  const add = (label, value) => {
    const button = el('button', null, label); button.type = 'button';
    button.addEventListener('click', () => loadEngineFolders(value)); root.append(button);
  };
  let start = '';
  for (const offered of engineFolderRoots) {
    if (path === offered || path.startsWith(offered + '/')) { start = offered; break; }
  }
  if (!start) start = '/' + (path.split('/').filter(Boolean)[0] || '');
  add(start === engineFolderRoots[0] ? 'Home' : (start.split('/').filter(Boolean).pop() || start), start);
  let walked = start === '/' ? '' : start;
  for (const part of path.slice(walked.length).split('/').filter(Boolean)) {
    walked += '/' + part;
    const sep = el('span', 'crumb-sep');
    sep.append(svgIcon('chevronRight'));
    root.append(sep);
    add(part, walked);
  }
}

function engineFolderPlaceName(place) {
  if (place === engineFolderRoots[0]) return 'Home';
  if (place === '/Volumes') return 'Drives';
  return place.split('/').filter(Boolean).pop() || place;
}

function engineFolderPlaces(path) {
  const box = $('engine-folder-places');
  if (!box) return;
  clear(box);
  box.hidden = engineFolderRoots.length < 2;
  for (const place of engineFolderRoots) {
    const button = el('button', null, engineFolderPlaceName(place));
    button.type = 'button';
    button.setAttribute('aria-pressed', String(!!path && (path === place || path.startsWith(place + '/'))));
    button.addEventListener('click', () => loadEngineFolders(place));
    box.append(button);
  }
}

function engineFolderShown(path) {
  const home = engineFolderRoots[0];
  if (home && (path === home || path.startsWith(home + '/'))) return '~' + path.slice(home.length);
  return path;
}

function showTip(mark) {
  const text = mark.dataset.tip;
  if (!text) return;
  let layer = $('tip-layer');
  if (!layer) {
    layer = el('div', 'tip-layer');
    layer.id = 'tip-layer'; layer.hidden = true;
    layer.setAttribute('role', 'tooltip');
    document.body.append(layer);
  }
  layer.textContent = text;
  layer.hidden = false;
  const markBox = mark.getBoundingClientRect();
  const box = layer.getBoundingClientRect();
  const room = 6;
  const below = markBox.bottom + 7;
  const above = markBox.top - box.height - 7;
  const flip = below + box.height > window.innerHeight - room && above > room;
  layer.style.left = Math.max(room,
    Math.min(markBox.left, window.innerWidth - box.width - room)) + 'px';
  layer.style.top = (flip ? above : below) + 'px';
}

function hideTip() {
  const layer = $('tip-layer');
  if (layer) layer.hidden = true;
}

function tipMarkOf(node) {
  return node && node.closest ? node.closest('[data-tip]') : null;
}

let touchAt = 0;
function touchLed() {
  return Date.now() - touchAt < 1000;
}

function syncEngineFolderActions() {
  const select = $('engine-folder-select');
  if (select) select.disabled = engineFolderLoading || !engineFolderPath;
}

async function loadEngineFolders(path) {
  const asked = (path || '').trim();
  engineFolderLoading = true;
  engineFolderPath = '';
  $('engine-folder-path').textContent = asked || 'This machine';
  engineFolderCrumbs(asked);
  const list = $('engine-folder-list');
  const ask = ++engineFolderAsk;
  const slow = window.setTimeout(() => {
    if (ask !== engineFolderAsk) return;
    clear(list);
    const waiting = el('li', 'engine-folder-empty engine-folder-wait');
    waiting.append(waitMark());
    list.append(waiting);
  }, 250);
  syncEngineFolderActions();
  try {
    const payload = await getJSON(MOCK ? 'engine-directories.json?path=' + encodeURIComponent(asked)
      : 'engine/directories?path=' + encodeURIComponent(asked));
    window.clearTimeout(slow);
    if (ask !== engineFolderAsk) return;
    if (Array.isArray(payload.roots) && payload.roots.length) engineFolderRoots = payload.roots;
    if (typeof payload.path === 'string' && payload.path) {
      engineFolderPath = payload.path;
      $('engine-folder-path').textContent = engineFolderShown(payload.path);
      engineFolderCrumbs(payload.path);
    }
    engineFolderPlaces(engineFolderPath);
    clear(list);
    const dirs = Array.isArray(payload.directories) ? payload.directories : [];
    if (!engineFolderPath) {
      list.append(el('li', 'engine-folder-empty',
        payload.why || 'This machine did not offer that folder.'));
    } else if (!dirs.length) {
      list.append(el('li', 'engine-folder-empty', 'No subfolders here.'));
    }
    for (const dir of dirs) {
      const item = el('li');
      const button = el('button');
      button.type = 'button';
      const mark = svgIcon('folder');
      mark.setAttribute('class', 'folder-icon');
      const next = svgIcon('chevronRight');
      next.setAttribute('class', 'folder-next');
      button.append(mark, el('span', 'folder-name', dir.name), next);
      button.addEventListener('click', () => loadEngineFolders(dir.path));
      item.append(button);
      list.append(item);
    }
  } catch (err) {
    window.clearTimeout(slow);
    if (ask !== engineFolderAsk) return;
    clear(list); list.append(el('li', 'engine-folder-empty', err.message));
  } finally {
    if (ask === engineFolderAsk) {
      engineFolderLoading = false;
      syncEngineFolderActions();
    }
  }
}

async function openEngineFolderPicker(input, invoker) {
  if (typeof window.pickFolder === 'function') {
    try {
      const picked = await window.pickFolder();
      if (picked) {
        input.value = picked;
        input.dispatchEvent(new Event('input', { bubbles: true }));
      }
    } catch (_) { }
    return;
  }
  const dialog = $('engine-folder-dialog');
  if (!dialog) return;
  loadEngineFolders(input.value.trim());
  openDialog(dialog, invoker || null);
}

function closeEngineFolderPicker() {
  closeDialog($('engine-folder-dialog'));
}

const ENGINE_GIB = 1024 * 1024 * 1024;

function engineSizeBytes(f, raw) {
  const text = String(raw == null ? '' : raw).trim();
  if (!text) return null;
  if (f.size === 'disk') return /^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$/.test(text) ? Number(text) * ENGINE_GIB : null;
  if (/^[0-9]+(?:\.[0-9]+)?$/.test(text)) return Number(text) * ENGINE_GIB;
  const sized = /^([0-9]+)([KMGT])i?B?$/i.exec(text);
  if (!sized) return null;
  return Number(sized[1]) * Math.pow(2, { K: 10, M: 20, G: 30, T: 40 }[sized[2].toUpperCase()]);
}

function engineSizeWrite(f, notches) {
  return String(notches);
}

function engineMemory() {
  const live = ((state && state.memoryUsage) || {})[selfId()] || {};
  const host = (sup && sup.host) || {};
  const read = (liveKey, hostKey) => {
    const fromEngine = measured((live[liveKey] || {}).inBytes);
    return fromEngine !== null ? fromEngine : measured(host[hostKey]);
  };
  return {
    total: read('physical', 'memoryPhysicalBytes'),
    free: read('available', 'memoryAvailableBytes'),
    budget: measured(host.gpuBudgetBytes),
  };
}

let engineVolume = null;
let engineVolumeFor = '';
let engineVolumeAsked = '';
let engineVolumeTimer = 0;

function askEngineVolume(value, now = false) {
  const path = String(value || '').trim();
  window.clearTimeout(engineVolumeTimer);
  engineVolumeTimer = 0;
  if (!path) {
    engineVolume = null; engineVolumeFor = ''; engineVolumeAsked = '';
    paintEngineSizes();
    return;
  }
  if (now) { fetchEngineVolume(path); return; }
  engineVolumeTimer = window.setTimeout(() => fetchEngineVolume(path), 400);
}

async function fetchEngineVolume(path) {
  if (engineVolumeAsked === path && engineVolumeFor === path) return;
  engineVolumeAsked = path;
  let volume = null;
  try {
    const payload = await getJSON(MOCK ? 'engine-space.json?path=' + encodeURIComponent(path)
      : 'engine/space?path=' + encodeURIComponent(path));
    if (engineVolumeAsked !== path) return;
    const answered = payload && payload.volume;
    volume = answered && typeof answered.name === 'string' && answered.name
      && measured(answered.freeBytes) !== null ? answered : null;
  } catch (err) {
    if (engineVolumeAsked !== path) return;
    volume = null;
  }
  engineVolume = volume;
  engineVolumeFor = volume ? path : '';
  paintEngineSizes();
}

function paintEngineSizes() {
  const put = (node, prop, value) => { if (node[prop] !== value) node[prop] = value; };
  const memory = engineMemory();
  const serving = findEntry(selfRunningId());
  const modelBytes = serving && serving.gguf
    ? measured(serving.gguf.residentBytes || serving.gguf.fileBytes) : null;
  const ramLimit = memory.budget > 0 ? memory.budget : memory.total;
  const ramFree = memory.budget > 0
    ? (ramLimit - (modelBytes === null ? 0 : modelBytes))
    : memory.free;
  for (const f of ENGINE_FIELDS) {
    if (f.size) {
      const input = $('engine-' + f.key);
      const range = $('engine-' + f.key + '-range');
      const extra = $('engine-' + f.key + '-extra');
      const meter = $('engine-' + f.key + '-meter');
      const bar = $('engine-' + f.key + '-bar');
      if (!input || !range || !extra || !meter || !bar) continue;
      const typed = engineSizeBytes(f, input.value);
      const byDefault = typed === null && f.size === 'disk' && !input.value.trim();
      const bytes = byDefault ? engineSizeBytes(f, f.placeholder) : typed;
      const limit = f.size === 'ram' ? ramLimit
        : (engineVolume && measured(engineVolume.freeBytes) !== null ? measured(engineVolume.freeBytes) : null);
      const end = limit !== null && limit > 0 ? Math.floor(limit / ENGINE_GIB) : null;
      put(range, 'hidden', end === null);
      put(meter, 'hidden', end === null);
      if (end !== null) {
        const cacheShare = Math.min(100, ((bytes || 0) / limit) * 100);
        const model = f.size === 'ram' && modelBytes !== null ? Math.min(100 - cacheShare, (modelBytes / limit) * 100) : 0;
        bar.firstElementChild.style.width = cacheShare + '%';
        bar.children[1].style.left = cacheShare + '%';
        bar.children[1].style.width = model + '%';
        const roomFor = f.size === 'ram' ? ramFree : limit;
        bar.classList.toggle('is-over', bytes !== null && roomFor !== null && bytes > roomFor);
      }
      if (end !== null) {
        put(range, 'max', String(end));
        const notches = bytes === null ? 0 : bytes / ENGINE_GIB;
        put(range, 'disabled', !(registry && registry.canControl) || !engineLoaded
          || engineLoading || engineSaving || (bytes !== null && !Number.isInteger(notches)));
        const at = String(Math.max(0, Math.min(end, Math.floor(notches))));
        if (range.value !== at) range.value = at;
      }
      const free = f.size === 'ram' ? ramFree : limit;
      const key = limit === null || limit <= 0 ? ''
        : JSON.stringify([bytes, byDefault, limit, free, modelBytes, f.size,
          f.size === 'disk' ? engineVolume.name : '']);
      if (extra.dataset.paint === key) continue;
      extra.dataset.paint = key;
      clear(extra);
      if (key) engineSizeLegend(extra, f, bytes, limit, free, modelBytes, byDefault);
    }
    if (f.key === 'kvDiskDir') {
      const line = $('engine-folder-volume');
      if (!line) continue;
      const name = engineVolume ? engineVolume.name : '';
      const free = engineVolume ? measured(engineVolume.freeBytes) : null;
      const key = name && free !== null ? name + '|' + free : '';
      if (line.dataset.paint === key) continue;
      line.dataset.paint = key;
      clear(line);
      line.hidden = !key;
      if (key) {
        line.append(el('span', null, 'Volume '), el('b', null, name),
          el('span', null, ' · '), el('b', null, fmtBytes(free)), el('span', null, ' free'));
      }
    }
  }
  const wiredWarn = $('engine-wired-warn');
  if (wiredWarn) {
    const hostPhys = measured(sup && sup.host ? sup.host.memoryPhysicalBytes : null);
    const over = wiredLimitOverSafe(hostPhys !== null ? hostPhys : memory.total, memory.budget);
    const key = over ? (over.wiredMb + ':' + over.safeMb + ':' + over.phys) : '';
    if (wiredWarn.dataset.paint !== key) {
      wiredWarn.dataset.paint = key;
      clear(wiredWarn);
      wiredWarn.hidden = !over;
      if (over) {
        const msg = el('p', 'engine-wired-warn-copy',
          'GPU wired limit is set to ' + fmtBytes(over.gpu) + ' of ' + fmtBytes(over.phys)
          + ', leaving macOS less than 5% headroom. Under heavy loads macOS can force-quit apps and leave '
          + 'wired GPU memory stuck until a restart. Recommended max: ' + fmtInt(over.safeMb)
          + ' MB (95% of RAM).');
        const cmdRow = el('div', 'engine-wired-warn-cmd');
        cmdRow.append(el('code', null, over.cmd));
        const copyBtn = el('button', 'btn btn-icon');
        copyBtn.type = 'button';
        copyBtn.setAttribute('aria-label', 'Copy the command to lower the GPU memory limit');
        copyBtn.title = 'Copy the command to lower the GPU memory limit';
        copyBtn.append(svgIcon('copy'));
        copyBtn.addEventListener('click', async () => {
          const ok = await copyText(over.cmd);
          copyBtn.classList.toggle('is-done', ok);
          copyBtn.classList.toggle('is-error', !ok);
          copyBtn.title = ok ? 'Copied' : 'Copy failed';
          copyBtn.setAttribute('aria-label', ok ? 'Copied' : 'Copy failed');
          window.setTimeout(() => {
            copyBtn.classList.remove('is-done', 'is-error');
            copyBtn.title = 'Copy the command to lower the GPU memory limit';
            copyBtn.setAttribute('aria-label', 'Copy the command to lower the GPU memory limit');
          }, 1800);
        });
        cmdRow.append(copyBtn);
        wiredWarn.append(msg, cmdRow);
      }
    }
  }
}

function engineSizeLegend(legend, f, bytes, limit, free, modelBytes, byDefault) {
  const left = el('span');
  left.append(el('i', 'field-mark'));
  if (bytes === null || bytes <= 0) {
    left.append(el('span', null, 'Cache off'));
  } else {
    const share = (bytes / limit) * 100;
    const shown = share > 0 && share < 1 ? '<1' : String(Math.round(share));
    left.append(el('span', null, f.size === 'ram' ? 'KV cache ' : 'Budget '),
      el('b', null, fmtBytes(bytes)),
      el('span', null, f.size === 'ram'
        ? ' (' + shown + '%)'
        : ' (' + (byDefault ? 'the default, ' : '') + shown + '% of free space)'));
  }
  if (f.size === 'ram' && modelBytes !== null) {
    left.append(el('i', 'field-mark field-mark-model'), el('span', null, 'Model '),
      el('b', null, fmtBytes(modelBytes)));
  }
  legend.append(left);
  bytes = bytes || 0;
  const over = free !== null && bytes > free;
  const right = el('span', over ? 'field-warn' : null);
  if (f.size === 'ram') {
    right.textContent = over
      ? 'Over by ' + fmtBytes(bytes - free) + '. The model and cache need more '
        + 'than the ' + fmtBytes(limit) + ' wired for the GPU.'
      : 'of ' + fmtBytes(limit) + ' RAM';
    const freeChip = el('span');
    freeChip.append(el('b', over ? 'field-warn' : null, fmtBytes(Math.max(0, free - bytes))), document.createTextNode(' left'));
    legend.append(freeChip, right);
  } else {
    right.textContent = over
      ? 'Only ' + fmtBytes(free) + ' free on ' + engineVolume.name + '.'
      : 'on ' + engineVolume.name;
    legend.append(right);
  }
}

const SAMPLING_SHAPE = /^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$/;
const COUNT_SHAPE = /^(?:0|[1-9][0-9]*)$/;

function samplingNumber(text, count = false) {
  let v = String(text == null ? '' : text).trim();
  if (!v) return '';
  if (v[0] === '.') v = '0' + v;
  return (count ? COUNT_SHAPE : SAMPLING_SHAPE).test(v) ? v : null;
}

function samplingBadField(fields) {
  for (const f of fields) {
    const input = $(f.id);
    if (!input) continue;
    const typed = input.value.trim();
    const count = !!f.count;
    if (input.validity && input.validity.badInput) {
      return `${f.label} is not a number. It takes ${samplingWants(count)}`;
    }
    if (samplingNumber(typed, count) === null) {
      return `${f.label} cannot be saved: ${typed} is not a number the registry ` +
             `can hold. It takes ${samplingWants(count)}`;
    }
  }
  return '';
}

function samplingWants(count) {
  return count ? 'a whole number like 40.' : 'a decimal like 0.95.';
}

function engineFieldValue(f) {
  const input = $('engine-' + f.key);
  if (!input) return '';
  if (f.type === 'checkbox' && f.defaultOn) return input.checked ? '' : 'false';
  if (f.type === 'checkbox') return input.checked ? 'true' : '';
  const typed = input.value.trim();
  if (f.size === 'ram' && /^[0-9]+$/.test(typed)) return typed + 'GB';
  if (f.size === 'ram' && /^[0-9]*\.[0-9]+$/.test(typed)) return Math.round(Number(typed) * 1024) + 'MB';
  if (f.scale) {
    const n = Number(typed);
    return typed !== '' && isFinite(n) && n >= 0 ? String(Math.round(n * f.scale)) : typed;
  }
  if (f.inputMode !== 'decimal' && f.inputMode !== 'numeric') return typed;
  const n = samplingNumber(typed, f.inputMode === 'numeric');
  return n === null ? typed : n;
}

function engineSamplingBad() {
  return samplingBadField(ENGINE_FIELDS
    .filter((f) => f.inputMode === 'decimal' || f.inputMode === 'numeric')
    .map((f) => ({
      id: 'engine-' + f.key, label: f.label, count: f.inputMode === 'numeric',
    })));
}

function engineKvTooBig() {
  const f = ENGINE_FIELDS.find((x) => x.key === 'kvMemCache');
  const input = f && $('engine-' + f.key);
  if (!input) return '';
  const bytes = engineSizeBytes(f, input.value);
  const memory = engineMemory();
  const wired = memory.budget > 0;
  const limit = wired ? memory.budget : memory.total;
  if (bytes === null || !(limit > 0) || bytes <= limit) return '';
  return 'Conversations in memory need ' + fmtBytes(bytes) + '. This machine '
    + (wired ? 'wires ' + fmtBytes(limit) + ' for the GPU.' : 'has ' + fmtBytes(limit) + ' of RAM.');
}

const ENGINE_DISK_MB_MAX = 2147483647;

function engineSizesBad() {
  for (const f of ENGINE_FIELDS) {
    if (!f.size) continue;
    const input = $('engine-' + f.key);
    if (!input) continue;
    const typed = input.value.trim();
    if (!typed) continue;
    if (engineSizeBytes(f, typed) !== null) {
      const mb = f.scale ? Math.round(Number(typed) * f.scale) : null;
      if (mb !== null && mb < 1) return f.label + ' is a size above 0, like 4.';
      if (mb !== null && mb > ENGINE_DISK_MB_MAX) return f.label + ' is at most ' + fmtInt(Math.floor(ENGINE_DISK_MB_MAX / f.scale)) + ' GB.';
      continue;
    }
    return f.size === 'disk'
      ? f.label + ' is a number of gigabytes, like 4.'
      : f.label + ' is not a size the engine reads. Write it as 5 (gigabytes) or 512MB.';
  }
  return '';
}

function enginePositiveBad() {
  for (const f of ENGINE_FIELDS) {
    if (!f.positive) continue;
    const input = $('engine-' + f.key);
    if (!input) continue;
    const typed = input.value.trim();
    if (!typed) continue;
    const n = Number(typed);
    if (!Number.isInteger(n) || n < 1) return f.label + ' is a whole number above 0, like ' + (f.placeholder || '1') + '.';
    if (n > ENGINE_DISK_MB_MAX) return f.label + ' is at most ' + fmtInt(ENGINE_DISK_MB_MAX) + '.';
  }
  return '';
}

function engineFieldsBad() {
  return engineSamplingBad() || enginePositiveBad() || engineSizesBad() || engineKvTooBig();
}

function engineHasOverride() {
  return ENGINE_FIELDS.some((f) => !f.keepOnReset && engineFieldValue(f) !== '');
}

function engineValues() {
  return JSON.stringify(ENGINE_FIELDS.map(f => [f.key, engineFieldValue(f)]));
}

function engineIsDirty() {
  return engineLoaded && engineValues() !== engineBaseline;
}

function fillEngineValues(values) {
  for (const f of ENGINE_FIELDS) {
    const input = $('engine-' + f.key);
    const value = values[f.key] == null ? '' : String(values[f.key]);
    if (f.type === 'checkbox' && f.defaultOn) input.checked = !(value === 'false' || value === '0');
    else if (f.type === 'checkbox') input.checked = value === 'true' || value === '1';
    else if (f.scale && value !== '' && isFinite(Number(value))) input.value = String(Number(value) / f.scale);
    else if (f.size === 'ram' && /^[0-9]+(?:\.[0-9]+)?\s*Gi?B?$/i.test(value)) input.value = value.replace(/\s*Gi?B?$/i, '');
    else if (f.size === 'ram' && /^[0-9]+\s*Mi?B?$/i.test(value)) input.value = String(parseInt(value, 10) / 1024);
    else input.value = value;
  }
  askEngineVolume(values.kvDiskDir || KV_DISK_DEFAULT_DIR, true);
}

function syncEngineActions() {
  const dirty = engineIsDirty();
  const canWrite = !!(registry && registry.canControl);
  const bad = engineFieldsBad();
  const note = bad || engineError || (engineLoading ? '' :
    !canWrite && engineLoaded ? 'This supervisor is read-only. You can view settings, but you can’t save changes.' : engineSaved);
  const put = (node, prop, value) => { if (node[prop] !== value) node[prop] = value; };
  put($('engine-note'), 'textContent', note);
  put($('engine-note'), 'hidden', !note);
  put($('engine-retry'), 'hidden', engineLoaded || engineLoading || !engineError);
  const editing = dirty || engineSaving;
  put($('engine-actions'), 'hidden', !editing);
  put($('engine-foot-note'), 'textContent', editing ? 'Unsaved changes' : ENGINE_FOOT_RULE);
  if ($('engine-foot').classList.contains('is-editing') !== editing) $('engine-foot').classList.toggle('is-editing', editing);
  put($('engine-save'), 'disabled', !canWrite || !engineLoaded || engineLoading || engineSaving || !dirty || !!bad);
  put($('engine-save'), 'textContent', engineSaving ? 'Saving…' : 'Save settings');
  put($('engine-cancel'), 'disabled', engineSaving || engineLoading);
  put($('engine-reset'), 'disabled',
    !canWrite || !engineLoaded || engineLoading || engineSaving || !engineHasOverride());
  for (const input of $('engine-form').querySelectorAll('input')) {
    put(input, 'disabled', !canWrite || !engineLoaded || engineLoading || engineSaving);
  }
  for (const browse of $('engine-form').querySelectorAll('[data-engine-browse]')) {
    put(browse, 'disabled', !canWrite || !engineLoaded || engineLoading || engineSaving);
  }
  paintEngineSizes();
}

function renderEngineSheet() {
  buildEngineSheet();
  syncEngineActions();
}

function renderEngineAbout() {
  const panel = $('engine-about-panel');
  if (!panel) return;
  const box = $('engine-about');
  const build = (sup && sup.build) || {};
  const rows = [];
  const commit = String(build.git || '').replace(/^jucee-supervisor-/, '');
  const version = [build.app, commit].filter((v, i, all) => v && all.indexOf(v) === i).join(' \u00b7 ');
  if (version) rows.push(['Version', version, 'console ' + (CONSOLE_GIT || CONSOLE_VERSION || 'unknown')]);
  const updated = build.time ? new Date(String(build.time).replace(/\s+/g, ' ')) : null;
  if (build.time) rows.push(['Updated', updated && !isNaN(updated) ? updatedFormat.format(updated) : build.time]);
  panel.hidden = !rows.length;
  clear(box);
  for (const [name, value, tip] of rows) {
    const row = el('div', 'engine-about-row');
    row.append(el('span', 'engine-about-label', name));
    const cell = el('span', 'engine-about-value', value);
    if (tip) cell.title = tip;
    row.append(cell);
    box.append(row);
  }
}

let portRunning = false;
let portNow = null;
let portFollowTimer = null;
async function openPortSection() {
  if (!$('engine-port')) return;
  let now = null;
  try { now = (await getJSON(MOCK ? 'cluster-port.json' : 'cluster/port')).port; } catch (e) { now = null; }
  portNow = now || null;
  if (portNow) {
    $('engine-port-value').value = String(portNow);
    $('engine-port-value').dataset.now = String(portNow);
  }
  syncPortSection();
}
function syncPortSection() {
  const sec = $('engine-port');
  const input = $('engine-port-value');
  if (!sec || !input) return;
  sec.hidden = !(portNow && registry && registry.canControl);
  const link = document.querySelector('#engine-nav a[data-id="engine-port"]');
  if (link) link.hidden = sec.hidden;
  input.disabled = sec.hidden;
  if (sec.hidden) { $('engine-port-move').disabled = true; return; }
  const want = parseInt(input.value, 10);
  const moving = input.dataset.moving === '1';
  $('engine-port-move').disabled = moving || portRunning || !(want >= 1024 && want <= 49151)
    || String(want) === input.dataset.now;
  const note = $('engine-port-note');
  if (portRunning && !moving) { note.textContent = 'This Mac is running a model: stop it to move the port.'; note.hidden = false; }
  else if (!moving && note.dataset.said !== '1') note.hidden = true;
  syncClusterHostSetting();
}
async function movePort() {
  const input = $('engine-port-value');
  const want = parseInt(input.value, 10);
  const note = $('engine-port-note');
  input.dataset.moving = '1';
  syncPortSection();
  try {
    const r = await postJSON('cluster/port', { port: want });
    note.textContent = 'Every Mac of the cluster (' + r.machines + ') is moving to port ' + want
      + '. This page follows in a few seconds.';
    note.dataset.said = '1';
    note.hidden = false;
    portFollowTimer = setTimeout(() => { location.port = String(want); }, 4000);
  } catch (err) {
    input.dataset.moving = '';
    note.textContent = err.message;
    note.dataset.said = '1';
    note.hidden = false;
    syncPortSection();
  }
}
let apiKeyNow = '';
let apiKeyRemoving = false;
function setApiKeyVisible(shown) {
  const input = $('engine-apikey-value');
  const eye = $('engine-apikey-toggle');
  if (input) input.type = shown ? 'text' : 'password';
  if (!eye) return;
  eye.classList.toggle('is-shown', !!shown);
  eye.setAttribute('aria-pressed', String(!!shown));
  eye.setAttribute('aria-label', shown ? 'Hide API key' : 'Show API key');
  eye.title = shown ? 'Hide API key' : 'Show API key';
}
async function openApiKeySetting() {
  const row = $('engine-apikey-row');
  if (!row) return;
  row.hidden = !pageIsOwnWindow() || !(registry && registry.canControl);
  for (const c of row.querySelectorAll('input, button')) c.disabled = row.hidden;
  setApiKeyVisible(false);
  if (row.hidden) return;
  let r = null;
  try { r = await getJSON('cluster/apikey'); } catch (e) { r = null; }
  apiKeyNow = (r && r.apiKey) || '';
  $('engine-apikey-value').value = apiKeyNow;
  apiKeyRemoving = false;
  syncApiKeySetting();
}
function apiKeyValid(k) { return k.length >= 8 && k.length <= 128 && /^[\x21-\x7e]+$/.test(k); }
function syncApiKeySetting() {
  const v = $('engine-apikey-value').value;
  $('engine-apikey-save').disabled = !apiKeyValid(v) || v === apiKeyNow;
  const rm = $('engine-apikey-remove');
  rm.disabled = !apiKeyNow;
  $('engine-apikey-copy').hidden = !apiKeyNow;
  $('engine-apikey-copy').classList.remove('is-done');
  rm.textContent = apiKeyRemoving ? 'Unlock every Mac' : 'Remove';
  rm.classList.toggle('btn-stop', apiKeyRemoving);
}
function apiKeySay(text) {
  $('engine-apikey-note').textContent = text || '';
  $('engine-apikey-note').hidden = !text;
}
async function apiKeySecureOthers() {
  let c = null;
  try { c = await getJSON('cluster/candidates'); } catch (e) { return { secured: [], left: [] }; }
  const lower = (h) => String(h || '').toLowerCase();
  const remote = new Set(((c && c.remoteLogin) || []).filter((m) => m && m.host).map((m) => lower(m.host)));
  const open = ((peers && Array.isArray(peers.peers)) ? peers.peers : []).filter((p) => p && !p.self && !p.offline
    && p.probe && p.probe.supervisor && p.probe.supervisor.clusterKeyed === false);
  const secured = [], left = [];
  for (const p of open) {
    const name = joinName(p);
    if (!remote.has(lower(p.host))) { left.push(name); continue; }
    let k = null;
    try { k = await getJSON('cluster/hostkey?host=' + encodeURIComponent(p.host)); } catch (e) { k = null; }
    if (!k || !k.keyLogin || k.passwordNeeded || !k.trusted) { left.push(name); continue; }
    apiKeySay('Securing ' + name + '\u2026');
    try {
      await postJSON('cluster/add', { host: p.host, user: k.user || '', password: '', fingerprint: k.fingerprint });
      let s = null;
      for (let i = 0; i < 120; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        try { s = await getJSON('cluster/add'); } catch (e) { s = null; }
        if (s && s.done) break;
      }
      if (s && s.done && s.ok) secured.push(name); else left.push(name);
    } catch (e) { left.push(name); }
  }
  return { secured, left };
}

async function saveApiKey(random) {
  const k = $('engine-apikey-value').value;
  $('engine-apikey-save').disabled = true;
  $('engine-apikey-new').disabled = true;
  try {
    const r = random ? await postJSON('cluster/apikey/new', {}) : await postJSON('cluster/apikey/set', { key: k });
    $('engine-apikey-value').value = r.apiKey || k;
    apiKeyNow = r.apiKey || k;
    const done = await apiKeySecureOthers();
    const missed = (r.others || 0) - (r.told || 0);
    apiKeySay('Saved. Every login with the old key has ended.'
      + (done.secured.length ? ' ' + done.secured.join(', ') + (done.secured.length === 1 ? ' is' : ' are') + ' secured with it.' : '')
      + (missed > 0 ? ' ' + missed + (missed === 1 ? ' Mac' : ' Macs') + ' that did not answer get it when next seen.' : '')
      + (done.left.length ? ' ' + done.left.join(', ') + (done.left.length === 1 ? ' is' : ' are')
        + ' not secured yet: secure ' + (done.left.length === 1 ? 'it' : 'them') + ' from Add machines.' : ''));
    $('engine-apikey-new').disabled = false;
    apiKeyRemoving = false;
    syncApiKeySetting();
    return;
  } catch (err) {
    apiKeySay(err.message);
  }
  $('engine-apikey-new').disabled = false;
  apiKeyRemoving = false;
  syncApiKeySetting();
}
async function removeApiKey() {
  if (!apiKeyRemoving) {
    apiKeyRemoving = true;
    apiKeySay('Removing the API key unlocks every Mac of the cluster: no key for a login or an API call, and your '
      + 'Macs trust your network again, as before they were secured.');
    syncApiKeySetting();
    return;
  }
  $('engine-apikey-remove').disabled = true;
  try {
    await postJSON('cluster/apikey', undefined, 'DELETE');
    apiKeyNow = '';
    $('engine-apikey-value').value = '';
    apiKeySay('Removed. Your Macs trust your network again.');
  } catch (err) {
    apiKeySay(err.message);
  }
  apiKeyRemoving = false;
  syncApiKeySetting();
}

let clusterHostNow = '';
let clusterHostLoaded = false;
function clusterHostNormalize(v) {
  let s = String(v || '').trim().toLowerCase();
  if (s.endsWith('.')) s = s.slice(0, -1);
  if (s.length > 6 && s.endsWith('.local')) s = s.slice(0, -6);
  return s;
}
function clusterHostValid(v) {
  const trimmed = String(v || '').trim();
  if (!trimmed) return true;
  const s = clusterHostNormalize(trimmed);
  return /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(s);
}
async function openClusterHostSetting() {
  const row = $('engine-host-row');
  if (!row) return;
  let r = null;
  try { r = await getJSON(MOCK ? 'cluster-host.json' : 'cluster/host'); } catch (e) { r = null; }
  if (!r || typeof r.host !== 'string') {
    clusterHostLoaded = false;
    row.hidden = true;
    clusterHostSay('');
    return;
  }
  clusterHostLoaded = true;
  clusterHostNow = r.host;
  $('engine-host-value').value = clusterHostNow;
  if (r.conflict && clusterHostNow) {
    clusterHostSay(clusterHostNow + '.local is already taken on this network; using a Mac\u2019s own name until free.');
  } else {
    clusterHostSay('');
  }
  syncClusterHostSetting();
}
function syncClusterHostSetting() {
  const row = $('engine-host-row');
  if (!row) return;
  const can = !!(clusterHostLoaded && portNow && registry && registry.canControl);
  row.hidden = !can;
  for (const c of row.querySelectorAll('input, button')) c.disabled = row.hidden;
  if (row.hidden) return;
  const norm = clusterHostNormalize($('engine-host-value').value);
  $('engine-host-save').disabled = !clusterHostValid($('engine-host-value').value) || norm === clusterHostNow;
}
function clusterHostSay(text) {
  const note = $('engine-host-note');
  if (!note) return;
  note.textContent = text || '';
  note.hidden = !text;
}
async function saveClusterHost() {
  const input = $('engine-host-value');
  const save = $('engine-host-save');
  save.disabled = true;
  try {
    const r = await postJSON('cluster/host', { host: input.value });
    clusterHostNow = (r && typeof r.host === 'string') ? r.host : clusterHostNormalize(input.value);
    input.value = clusterHostNow;
    if (sup) {
      sup.clusterHost = clusterHostNow;
      if (r && typeof r.active === 'boolean') sup.clusterHostActive = r.active;
      if (r && typeof r.conflict === 'boolean') sup.clusterHostConflict = r.conflict;
    }
    const missed = (r && r.others ? r.others - (r.told || 0) : 0);
    const tail = missed > 0
      ? ' ' + missed + (missed === 1 ? ' Mac' : ' Macs') + ' that did not answer will catch up when next seen.'
      : '';
    clusterHostSay(clusterHostNow
      ? 'Saved. Cluster URL: http://' + clusterHostNow + '.local:' + (portNow || location.port || 8000) + '/v1.' + tail
      : 'Cleared. Using a Mac\u2019s own name for the cluster URL.' + tail);
    renderMachineChip();
  } catch (err) {
    clusterHostSay(err.message);
  }
  syncClusterHostSetting();
}

function wirePortSection() {
  const input = $('engine-port-value');
  if (input) {
    input.addEventListener('input', () => { $('engine-port-note').dataset.said = ''; syncPortSection(); });
    $('engine-port-move').addEventListener('click', () => { movePort(); });
  }
  const hostInput = $('engine-host-value');
  if (hostInput) {
    hostInput.addEventListener('input', () => { clusterHostSay(''); syncClusterHostSetting(); });
    $('engine-host-save').addEventListener('click', () => { saveClusterHost(); });
  }
}

async function openEngineSheet() {
  if (engineLoading || engineSaving || engineIsDirty()) return;
  buildEngineSheet();
  openPortSection();
  openClusterHostSetting();
  openApiKeySetting();
  engineLoading = true; engineError = ''; engineSaved = ''; syncEngineActions();
  try {
    const values = await getJSON(MOCK ? 'engine.json' : 'engine');
    if (!values || typeof values !== 'object' || Array.isArray(values)) throw new Error('The engine settings couldn’t be read. Try again.');
    fillEngineValues(values);
    engineLoaded = true;
    engineBaseline = engineValues();
  } catch (err) {
    engineLoaded = false;
    engineError = err.message;
  } finally {
    engineLoading = false;
    syncEngineActions();
  }
}

async function doEngineSave(event) {
  event.preventDefault();
  if (engineFieldsBad()) { syncEngineActions(); return; }
  if (engineSaving || engineLoading || !engineIsDirty() || !(registry && registry.canControl)) return;
  const body = Object.fromEntries(ENGINE_FIELDS.map(f => [f.key, engineFieldValue(f)]));
  const submitted = engineValues();
  const uploadChanged = Object.fromEntries(JSON.parse(engineBaseline)).communityUpload
    !== body.communityUpload;
  engineSaving = true; engineError = ''; engineSaved = ''; syncEngineActions();
  try {
    const result = await postJSON('engine', body);
    engineBaseline = submitted;
    if (uploadChanged) {
      const off = body.communityUpload === 'false';
      const told = result && Number.isFinite(Number(result.communityUploadTold))
        ? Number(result.communityUploadTold) : null;
      const others = result && Number.isFinite(Number(result.communityUploadOthers))
        ? Number(result.communityUploadOthers) : null;
      const tail = off ? 'off' : 'on';
      engineSaved = told !== null && others !== null
        ? told < others
          ? 'Settings saved for this Mac. Upload finished benchmarks is ' + tail + ' here; '
            + (others - told) + (others - told === 1 ? ' Mac did' : ' Macs did')
            + ' not answer and will catch up when they return.'
          : 'Settings saved. Upload finished benchmarks is ' + tail
            + ' on every Mac that is online; any Mac that is offline catches up when it returns.'
        : 'Settings saved. Upload finished benchmarks is ' + tail
          + ' on this Mac; online peers receive this choice too.';
    } else {
      engineSaved = 'Settings saved. The TTL and Upload finished benchmarks apply right away; the engine reads the rest on the next start.';
    }
  } catch (err) {
    engineError = err.message;
  } finally {
    engineSaving = false;
    syncEngineActions();
  }
}

function configValues() {
  const name = $('config-name-input');
  return JSON.stringify(Array.from($('models-config-form').querySelectorAll('input, select'))
    .map((control) => [control.id, control.type === 'checkbox' ? control.checked : control.value])
    .concat([[name.id, name.value === name.defaultValue ? null : name.value]]));
}
function configIsDirty() {
  return !!ui.configId && configValues() !== configBaseline;
}

const DRAFTER_SWITCHES = [
  { id: 'config-mtp', key: 'mtp', offered: mtpOfferedFor },
  { id: 'config-dspark', key: 'dspark', offered: dsparkDraftFor },
  { id: 'config-dflash', key: 'dflash', offered: dflashDraftFor },
];

const TP_SWITCHES = [
  { id: 'config-tp-kda', key: 'tpKdaSplit', families: ['glm'] },
  { id: 'config-tp-dense', key: 'tpDenseSplit', families: ['glm'] },
  { id: 'config-tp-vocab', key: 'tpVocabSplit', families: ['glm', 'qwen', 'muse', 'ergo', 'mistral5'] },
  { id: 'config-tp-attn', key: 'tpAttnSplit', families: ['qwen', 'muse', 'hy4', 'ergo', 'mistral5'] },
  { id: 'config-kv-f32', key: 'hy4KvF32', families: ['hy4'] },
  { id: 'config-tp-shared', key: 'tpSharedSplit', families: ['qwen'] },
  { id: 'config-tp-delta', key: 'tpDeltaSplit', families: ['qwen'] },
  { id: 'config-tp-rows', key: 'tpRowSplit', families: ['qwen'] },
  { id: 'config-tp-merge', key: 'tpReducedMerge', families: ['v4'] },
  { id: 'config-tp-follow', key: 'tpFollow', families: ['v41', 'glm', 'qwen', 'muse', 'v4'] },
  { id: 'config-tp-lead', key: 'tpDecodeLeader', families: ['v41', 'glm', 'qwen', 'muse', 'v4'] },
  { id: 'config-tp-home', key: 'tpRowsHome', families: ['qwen'] },
];
function modelArchFamily(arch) { return arch === 'hy4' ? 'hy_v4_flash' : arch; }

function tpSwitchFamily(row) {
  const arch = modelArchFamily(row && row.gguf && row.gguf.arch);
  if (arch === 'glm5-next' || arch === 'glm-dsa') return 'glm';
  if (arch === 'qwen4exp') return 'qwen';
  if (arch === 'deepseek4') return 'v4';
  if (arch === 'deepseek41') return 'v41';
  if (arch === 'muse-spark') return 'muse';
  if (arch === 'hy_v4_flash') return 'hy4';
  if (arch === 'ergo') return 'ergo';
  if (arch === 'mistral5') return 'mistral5';
  return null;
}

function streamFullLayersOffered(row) {
  return streamsOffered(row) && tpSwitchFamily(row) === 'glm';
}

const NGRAM_FAMILIES = ['qwen', 'v41', 'hy4'];
function ngramTablesOffered(row) {
  const family = tpSwitchFamily(row);
  return measured(row && row.gguf && row.gguf.diskOnlyBytes) > 0
    && !!family && NGRAM_FAMILIES.includes(family);
}

const CONFIG_SAMPLING = [
  { id: 'config-temperature', label: 'Temperature' },
  { id: 'config-top_p', label: 'Top-p' },
  { id: 'config-top_k', label: 'Top-k', count: true },
  { id: 'config-min_p', label: 'Min-p' },
  { id: 'config-max_tokens', label: 'Max tokens', count: true },
];

function configSamplingBad() { return samplingBadField(CONFIG_SAMPLING); }

function renderConfigNote(dirty) {
  const note = $('config-note');
  if (!note) return;
  const bad = configSamplingBad();
  const answered = !dirty;
  const text = bad || (answered ? ui.configNote : '') || '';
  const tone = bad ? 'err' : (answered ? (ui.configTone || '') : '');
  if (note.textContent !== text) note.textContent = text;
  if (note.dataset.tone !== tone) note.dataset.tone = tone;
}

function syncConfigActions() {
  const dirty = configValues() !== configBaseline;
  const bad = configSamplingBad();
  renderConfigNote(dirty);
  $('config-cancel').hidden = !dirty;
  $('config-save').hidden = !dirty;
  $('config-save').disabled = !!bad || !(registry && registry.canControl) ||
    ui.busyAction !== null;
  $('config-cancel').disabled = ui.busyAction === 'config';
  $('config-actions').hidden = !dirty && !$('config-note').textContent;
  $('config-actions').classList.toggle('is-editing', dirty);
}

function showConfigCopy(button, said, icon) {
  button.replaceChildren(svgIcon(icon));
  button.setAttribute('aria-label', said);
  button.title = said;
}

function resetConfigCopyButton() {
  const button = $('config-copy-path');
  if (!button) return;
  button.classList.remove('is-done', 'is-error');
  showConfigCopy(button, 'Copy path', 'copy');
}

function ownModelLabel(row) {
  return modelLabel(Object.assign({}, row, { title: '' }));
}

function configTitle(row) {
  const input = $('config-name-input');
  if (input.value === input.defaultValue) return undefined;
  const typed = input.value.replace(/[\u0000-\u001f\u007f]+/g, ' ').trim();
  return !typed || typed === ownModelLabel(row) ? '' : typed;
}

function renderConfigName(row) {
  const name = modelLabel(row);
  if ($('config-title').textContent !== name) $('config-title').textContent = name;
  const input = $('config-name-input');
  const editing = ui.nameEditing || input.value !== input.defaultValue;
  $('config-name').hidden = editing;
  input.hidden = !editing;
  $('config-rename').disabled = !(registry && registry.canControl);
}

function startRename() {
  if (!(registry && registry.canControl)) return;
  ui.nameEditing = true;
  const input = $('config-name-input');
  const row = modelRows().find((r) => r.id === ui.configId && r.configured);
  if (row && input.value === input.defaultValue) {
    input.defaultValue = modelLabel(row);
    input.value = input.defaultValue;
  }
  $('config-name').hidden = true;
  input.hidden = false;
  input.focus();
  input.select();
}

function leaveRename(revert, refocus) {
  const input = $('config-name-input');
  if (revert) input.value = input.defaultValue;
  ui.nameEditing = false;
  const row = modelRows().find((r) => r.id === ui.configId && r.configured);
  if (row) renderConfigName(row);
  syncConfigActions();
  if (refocus && !$('config-name').hidden) $('config-rename').focus();
}

function fmtParams(n) {
  if (!(n > 0)) return '';
  if (n >= 1e12) return (n / 1e12).toFixed(1).replace(/\.0$/, '') + 'T';
  if (n >= 100e9) return Math.round(n / 1e9) + 'B';
  if (n >= 1e9) return (n / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
  if (n >= 1e6) return Math.round(n / 1e6) + 'M';
  return fmtInt(Math.round(n));
}

function modelParamsText(g) {
  if (!g || !(g.parameterCount > 0)) return null;
  const total = fmtParams(g.parameterCount);
  if (g.activeParameterCount > 0 && g.activeParameterCount < g.parameterCount * 0.95) {
    return total + ' \u00b7 ' + fmtParams(g.activeParameterCount) + ' active';
  }
  return total;
}

function renderConfigTier(row) {
  const head = $('config-head');
  const col = $('config-tier');
  if (!head || !col) return;
  if (!row || modelKind(row) !== 'chat') {
    col.hidden = true;
    clear(col);
    delete col.dataset.tier;
    head.classList.remove('has-tier');
    return;
  }
  populateTierStrip(col, tierForModel(row), { compact: false });
  col.hidden = false;
  head.classList.add('has-tier');
}

function syncConfigMissing(row) {
  const box = $('config-missing');
  if (!box) return;
  const show = !!(row && missingEverywhere(row) && registry && registry.canControl);
  box.hidden = !show;
  const button = $('config-missing-remove');
  if (!button) return;
  button.hidden = !show;
  if (!show) {
    button.dataset.id = '';
    return;
  }
  const offline = offlinePairedPeers().map((p) => p.name).filter(Boolean);
  const note = $('config-missing-note');
  if (note) {
    note.textContent = offline.length
      ? offline.join(', ') + (offline.length === 1 ? ' is' : ' are')
        + ' offline, so this file may still be on ' + (offline.length === 1 ? 'it.' : 'them.')
      : '';
  }
  button.dataset.id = row.id;
  button.disabled = ui.busyAction !== null;
  button.title = missingCanRemoveDirectly(row)
    ? 'Remove "' + row.id + '" from the registry. No weights are on disk.'
    : 'Remove "' + row.id + '" from the registry, and say which files go with it';
}

function renderConfigPanel() {
  const panel = $('models-config');
  const id = ui.configId;
  const row = id ? modelRows().find((r) => r.id === id && r.configured) : null;
  if (!panel) return;
  if (!row) {
    panel.hidden = true;
    syncConfigMissing(null);
    ui.configId = null;
    ui.configBuiltFor = null;
    return;
  }
  panel.hidden = ui.addOpen || ui.fetchOpen;
  syncConfigMissing(row);
  renderConfigConflicts(row);
  renderConfigTier(row);
  if (ui.configBuiltFor === id) {
    renderConfigName(row);
    syncConfigActions();
    return;
  }
  ui.configBuiltFor = id;
  ui.nameEditing = false;
  const nameInput = $('config-name-input');
  nameInput.defaultValue = modelLabel(row);
  nameInput.value = nameInput.defaultValue;
  nameInput.placeholder = ownModelLabel(row);
  renderConfigName(row);

  const tag = entryTag(row) || row.id || '';
  const alias = $('config-alias');
  alias.textContent = tag;
  $('config-detail-id').hidden = !tag;
  const path = row.model || row.file || '';
  $('config-full-path').textContent = path;
  $('config-file').hidden = !path;
  $('config-copy-path').hidden = !path;
  clearTimeout(ui.configCopyTimer);
  resetConfigCopyButton();
  const disclosure = $('config-fullpath');
  disclosure.hidden = !path && !tag;
  disclosure.open = false;
  const facts = $('config-facts'); clear(facts);
  const state = row.running ? ['ok', 'running']
    : elsewhere(row) ? ['idle', whereWord(row)]
      : row.gguf && !row.gguf.readable ? ['err', 'unreadable']
        : ['idle', whereWord(row)];
  const stateValue = el('dd'); stateValue.append(stateDot(state[0], state[1]));
  const paramsText = modelParamsText(row.gguf);
  for (const [label, value] of [
    ['Architecture', row.gguf && row.gguf.arch ? el('dd', null, row.gguf.arch) : null],
    ['Parameters', paramsText ? el('dd', null, paramsText) : null],
    ['Size', row.gguf && row.gguf.fileBytes ? el('dd', null, fmtBytes(row.gguf.fileBytes)) : null],
    ['State', stateValue],
  ]) {
    if (!value) continue;
    const pair = el('div'); pair.append(el('dt', null, label), value); facts.append(pair);
  }
  $('config-ctx').value = row.ctx > 0 ? String(row.ctx) : '';
  $('config-spec').checked = row.specPrefill === true;
  $('config-spec').closest('label').hidden = true;
  $('config-warm').checked = row.warmWeights === true;
  let anyDrafter = false;
  for (const sw of DRAFTER_SWITCHES) {
    const offered = sw.offered(row);
    if (offered) anyDrafter = true;
    $(sw.id).closest('label').hidden = !offered;
    $(sw.id).checked = offered && row[sw.key] !== false;
  }
  $('config-spec').closest('.sec-card').hidden = !anyDrafter;
  const slicedOnly = isSlicedOnlyRow(row);
  const streamOffered = configStreamsOffered(row);
  const streamOn = streamOffered && row.ssdStreaming === true;
  const fullLayersOffered = streamFullLayersOffered(row);
  $('config-stream').checked = streamOn;
  $('config-help-stream').textContent = slicedOnly
    ? 'Stream weights from disk instead of RAM (Pipeline mode while split across Macs)'
    : 'Stream weights from disk instead of RAM';
  $('config-stream-cache').value = streamOffered ? row.ssdStreamingCacheExperts || '' : '';
  $('config-stream-layers').value = !fullLayersOffered ? ''
    : row.ssdStreamingFullLayers === 0 || row.ssdStreamingFullLayers
      ? String(row.ssdStreamingFullLayers) : '';
  $('config-args').value = row.extraArgs || '';
  $('config-env').value = row.extraEnv || '';
  const tpFamily = tpSwitchFamily(row);
  for (const sw of TP_SWITCHES) {
    const offered = !!tpFamily && sw.families.includes(tpFamily);
    $(sw.id).closest('label').hidden = !offered;
    $(sw.id).value = offered && (row[sw.key] === 'on' || row[sw.key] === 'off') ? row[sw.key] : '';
  }
  $('config-ttl').value = row.ttl === 0 || row.ttl ? String(row.ttl) : '';
  const recommended = (row.gguf && row.gguf.recommended) || {};
  for (const key of ['temperature', 'top_p', 'top_k', 'min_p']) {
    const own = row[key] === 0 || row[key] ? row[key] : recommended[key];
    $('config-' + key).value = own === 0 || own ? String(own) : '';
  }
  $('config-max_tokens').value = row.maxTokens > 0 ? String(row.maxTokens) : '';
  const hasTables = ngramTablesOffered(row);
  $('config-ngrams').closest('label').hidden = !hasTables;
  $('config-ngrams').value = hasTables && (row.ngramTables === 'ram' || row.ngramTables === 'ssd')
    ? row.ngramTables : '';
  $('config-stream').closest('label').hidden = !streamOffered;
  $('config-stream-cache').disabled = !streamOn;
  $('config-stream-cache').closest('label').hidden = !streamOn;
  $('config-stream-layers').disabled = !(streamOn && fullLayersOffered);
  $('config-stream-layers').closest('label').hidden = !(streamOn && fullLayersOffered);
  const changed = [$('config-warm').checked, $('config-ngrams').value !== '',
    !$('config-spec').closest('label').hidden && $('config-spec').checked,
    $('config-ttl').value !== '', $('config-args').value !== '', $('config-env').value !== '']
    .filter(Boolean).length
    + DRAFTER_SWITCHES.filter((sw) => !$(sw.id).closest('label').hidden && !$(sw.id).checked).length
    + TP_SWITCHES.filter((sw) => $(sw.id).value !== '').length;
  $('config-advanced-summary').textContent = 'Advanced settings' + (changed ? ' (' + changed + ' changed)' : '');
  $('config-save').disabled = !(registry && registry.canControl) || ui.busyAction !== null;
  const note = $('config-note');
  note.dataset.tone = ui.configTone || '';
  note.textContent = ui.configNote || '';
  configBaseline = configValues();
  syncConfigActions();
}

const CONFLICT_LABEL = {
  model: 'File', title: 'Name', ctx: 'Context', vision: 'Vision encoder',
  specPrefill: 'Speculative prefill', specPrefillModel: 'Prefill draft',
  specPrefillDraftCtx: 'Prefill draft context', specPrefillMinBytes: 'Prefill minimum',
  mtp: 'MTP', mtpModel: 'Draft model', mtpDraft: 'Draft tokens', dspark: 'DSpark speculation', dflash: 'DFlash speculation',
  prefillChunk: 'Prefill chunk', batchedSession: 'Batched sessions',
  ssdStreaming: 'SSD streaming', extraArgs: 'Engine args', extraEnv: 'Engine variables', ttl: 'Unload when idle',
  tpKdaSplit: 'KDA attention split', tpDenseSplit: 'Dense FFN split',
  tpVocabSplit: 'Vocabulary split', tpAttnSplit: 'Attention split', hy4KvF32: 'Full-precision KV',
  tpSharedSplit: 'Shared expert split', tpDeltaSplit: 'Delta-net split', tpRowSplit: 'Rows by rank',
  tpReducedMerge: 'Reduced logits merge', tpFollow: 'Split follows the machines',
  tpDecodeLeader: 'Decode on the leader', tpRowsHome: 'Own rows in prefill',
  temperature: 'Temperature', top_p: 'Top-p', top_k: 'Top-k', min_p: 'Min-p',
  maxTokens: 'Max tokens', ngramTables: 'N-grams',
};

function renderConfigConflicts(row) {
  const box = $('config-conflicts');
  if (!box) return;
  const conflicts = entryConflicts(row);
  const key = JSON.stringify([row.id, conflicts, ui.busyAction === 'keep']);
  if (box.dataset.drawn === key) return;
  box.dataset.drawn = key;
  clear(box);
  box.hidden = conflicts.length === 0;
  if (!conflicts.length) return;
  const value = (v) => (v === undefined || v === null || v === '' ? 'Default'
    : v === 'true' ? 'On' : v === 'false' ? 'Off' : String(v));
  for (const c of conflicts) {
    const who = c.name || c.nodeId;
    const part = el('div', 'config-conflict');
    const head = el('p', 'config-conflict-head');
    head.append(stateDot('warn', 'Written differently on ' + who));
    part.append(head);
    const dl = el('dl', 'config-conflict-diff');
    for (const d of Array.isArray(c.differs) ? c.differs : []) {
      const pair = el('div');
      pair.append(el('dt', null, CONFLICT_LABEL[d.key] || d.key),
                  el('dd', null, value(d.here) + ' here \u00b7 ' + value(d.there) + ' on ' + who));
      dl.append(pair);
    }
    part.append(dl);
    box.append(part);
  }
  const acts = el('div', 'config-conflict-actions');
  const canControl = !!(registry && registry.canControl);
  const selfId = (sup && sup.nodeId) || null;
  const choices = [{ nodeId: selfId, label: 'Keep this machine\u2019s' }]
    .concat(conflicts.map((c) => ({ nodeId: c.nodeId, label: 'Keep ' + (c.name || c.nodeId) + '\u2019s' })));
  for (const choice of choices) {
    if (!choice.nodeId) continue;
    const b = el('button', 'btn', choice.label);
    b.type = 'button';
    b.dataset.keep = choice.nodeId;
    b.disabled = !canControl || ui.busyAction !== null;
    b.addEventListener('click', () => doKeepCopy(row.id, choice.nodeId));
    acts.append(b);
  }
  box.append(acts);
}

async function doKeepCopy(id, nodeId) {
  if (ui.busyAction !== null) return;
  ui.busyAction = 'keep';
  ui.configNote = '';
  ui.configTone = '';
  invalidateRegistry();
  renderModels();
  try {
    await postJSON('registry/keep', { id, nodeId });
    await refreshControlPlane();
    ui.configBuiltFor = null;
  } catch (e) {
    ui.configNote = e.message;
    ui.configTone = 'err';
  } finally {
    ui.busyAction = null;
    invalidateRegistry();
    renderModels();
  }
}

function chip(text, cls) { return el('span', 'chip ' + (cls || 'chip-neutral'), text); }

function stateDot(state, text, title) {
  const n = el('span', 'state-dot', text);
  n.dataset.state = state;
  if (title) n.title = title;
  return n;
}

let lastFetchDraw = { catalog: null, plan: null, dlKey: null, ui: null };
let lastFetchBarDraw = { catalog: null, dl: null, ui: null };
function invalidateFetch() {
  lastFetchDraw = { catalog: null, plan: null, dlKey: null, ui: null };
  lastFetchBarDraw = { catalog: null, dl: null, ui: null };
}
function catalogPackages() {
  const groups = new Map();
  for (const item of (catalog && catalog.items) || []) {
    if (!item.runnable) continue;
    const name = item.packageName || (item.label || item.id).split(':')[0];
    if (!groups.has(name)) groups.set(name, { name, items: [] });
    groups.get(name).items.push(item);
  }
  return Array.from(groups.values());
}

const fetchNamed = {};
function fetchTargetName(id) {
  const item = ((catalog && catalog.items) || []).find((i) => i.id === id);
  if (!item) return (id && fetchNamed[id]) || { name: id || '?', quant: '' };
  const named = {
    name: item.packageName || (item.label || item.id).split(':')[0],
    quant: item.quant || '',
  };
  if (id) fetchNamed[id] = named;
  return named;
}

function memoryNeed(item) {
  const macs = Number(item && item.memoryMacs);
  const gb = Number(item && item.memoryGb);
  if (macs > 0 && gb > 0) return { macs, gb };
  const t = String((item && item.memory) || '').trim();
  const pair = /^(\d+) × (\d+) GB$/.exec(t);
  if (pair) return { macs: Number(pair[1]), gb: Number(pair[2]) };
  const one = /^(\d+)(?: \/ \d+)? GB(?: or more)?(?:, or (\d+) GB)?(?: \+ (?:SSD streaming|n-grams on SSD))?$/.exec(t);
  return one ? { macs: 1, gb: one[2] ? Math.min(Number(one[1]), Number(one[2])) : Number(one[1]) } : null;
}

function machineGB(node) {
  const total = measured(node && node.memTotal);
  return total === null || total <= 0 ? null : Math.round(total / GIB);
}

function catalogTierGb(residentBytes) {
  const tiers = [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
  const need = residentBytes / (0.85 * GIB);
  for (const t of tiers) if (need <= t) return t;
  return Math.ceil(need / 64) * 64;
}

function catalogNodeRoom(node) {
  const total = measured(node && node.memTotal);
  if (total === null || total <= 0) return null;
  const ceiling = measured(node && node.ceiling);
  if (ceiling !== null && ceiling > 0) return ceiling * 0.90;
  return total * 0.85;
}

function catalogStreamGb(memory) {
  const t = String(memory || '');
  if (!t.includes('SSD streaming')) return 0;
  const m = /(?:or\s+)?(\d+)\s*GB/.exec(t.includes('or ') ? t.slice(t.indexOf('or ')) : t);
  return m ? Number(m[1]) : 0;
}

function packageFitFallback(item, nodes) {
  if (!nodes.length || nodes.some((n) => machineGB(n) === null)) return null;
  const where = (n) => (n.self ? 'this Mac' : n.name);
  const res = measured(item && item.residentBytes);
  if (res !== null && res > 0) {
    const minTotalGb = catalogTierGb(res);
    const rooms = nodes.map((n) => catalogNodeRoom(n));
    if (rooms.some((r) => r === null)) return null;
    const single = nodes.filter((_, i) => res <= rooms[i]);
    if (single.length) {
      const host = single.find((n) => n.self) || single[0];
      const text = nodes.length === 1 ? 'Runs on this Mac'
        : single.length === nodes.length
          ? (nodes.length === 2 ? 'Runs on either Mac' : 'Runs on any of your ' + nodes.length + ' Macs')
          : single.length === 1 ? 'Runs on ' + where(host)
            : 'Runs on ' + single.length + ' of your Macs';
      return { fits: true, fitsSingle: true, mode: 'single', machines: 1, minTotalGb, residentBytes: res, text };
    }
    const sorted = rooms.slice().sort((a, b) => b - a);
    let sum = 0, needK = 0;
    for (let i = 0; i < sorted.length; i++) {
      sum += sorted[i];
      needK = i + 1;
      if (sum >= res) break;
    }
    if (needK > 1 && sum >= res) {
      const text = needK === nodes.length
        ? 'Runs across your ' + needK + ' Macs' : 'Runs across ' + needK + ' of your Macs';
      return { fits: true, fitsSingle: false, mode: 'cluster', machines: needK, minTotalGb, residentBytes: res, text };
    }
    const sgb = catalogStreamGb(item && item.memory);
    if (sgb > 0) {
      const sh = nodes.find((n) => n.self && machineGB(n) >= sgb) || nodes.find((n) => machineGB(n) >= sgb);
      if (sh) {
        return { fits: true, fitsSingle: true, mode: 'stream', machines: 1, minTotalGb, residentBytes: res,
          text: 'Runs on ' + where(sh) + ' (SSD stream)' };
      }
    }
    const text = minTotalGb >= 384 ? 'Needs ' + minTotalGb + ' GB+ total RAM' : 'Needs ' + minTotalGb + ' GB RAM';
    return { fits: false, fitsSingle: false, mode: 'none', machines: 0, minTotalGb, residentBytes: res, text };
  }
  const need = memoryNeed(item);
  if (!need) return null;
  const minTotalGb = need.macs * need.gb;
  const roomy = nodes.filter((n) => machineGB(n) >= need.gb);
  if (need.macs === 1) {
    const host = roomy.find((n) => n.self) || roomy[0];
    return host
      ? { fits: true, fitsSingle: true, mode: 'single', machines: 1, minTotalGb, need, text: 'Runs on ' + where(host) }
      : { fits: false, fitsSingle: false, mode: 'none', machines: 0, minTotalGb, need, text: 'Needs a Mac with ' + need.gb + ' GB' };
  }
  if (roomy.length >= need.macs) {
    return { fits: true, fitsSingle: false, mode: 'cluster', machines: need.macs, minTotalGb, need,
      text: need.macs === nodes.length ? 'Runs on your ' + need.macs + ' Macs' : 'Runs on ' + need.macs + ' of your Macs' };
  }
  const big = nodes.find((n) => machineGB(n) >= minTotalGb);
  if (big) {
    return { fits: true, fitsSingle: true, mode: 'single', machines: 1, minTotalGb, need, text: 'Runs on ' + where(big) };
  }
  const totalGb = nodes.reduce((acc, n) => acc + machineGB(n), 0);
  if (nodes.length > 1 && totalGb >= minTotalGb) {
    return { fits: true, fitsSingle: false, mode: 'cluster', machines: nodes.length, minTotalGb, need,
      text: 'Runs across your ' + nodes.length + ' Macs' };
  }
  return { fits: false, fitsSingle: false, mode: 'none', machines: 0, minTotalGb, need,
    text: 'Needs ' + need.macs + ' Macs with ' + need.gb + ' GB each' };
}

function packageFit(item, nodes) {
  if (!nodes.length || nodes.some((n) => machineGB(n) === null)) return null;
  if (catalogPlan && item && item.id && catalogPlan.has(item.id)) {
    return catalogPlan.get(item.id);
  }
  return packageFitFallback(item, nodes);
}

function fitWeight(fit, item) {
  if (fit && measured(fit.residentBytes) > 0) return fit.residentBytes;
  if (item && measured(item.residentBytes) > 0) return item.residentBytes;
  if (fit && fit.minTotalGb > 0) return fit.minTotalGb * GIB;
  if (fit && fit.need) return fit.need.macs * fit.need.gb * GIB;
  return 0;
}

function recommendedPackage(items, nodes) {
  const judged = items.map((i) => ({ i, fit: packageFit(i, nodes) }));
  const best = (list) => list.sort((a, b) => fitWeight(b.fit, b.i) - fitWeight(a.fit, a.i))[0].i;
  const hereFit = judged.filter((j) => j.i.present && j.fit && j.fit.fits);
  if (hereFit.length) return best(hereFit);
  const fitting = judged.filter((j) => j.fit && j.fit.fits);
  if (fitting.length) return best(fitting);
  const here = judged.filter((j) => j.i.present);
  if (here.length) return best(here);
  const known = judged.filter((j) => j.fit);
  return known.length ? best(known) : items[0];
}

function ceilingGB(node) {
  const c = measured(node && node.ceiling);
  return c === null || c <= 0 ? null : Math.round(c / GIB);
}

function syncCatalogPlan(nodes) {
  if (!ui.fetchOpen || !catalog || !isSupervisor(sup)) return;
  const key = JSON.stringify([ui.servedBy || '', (catalog.items || []).length,
    nodes.map((n) => [n.self, n.id || '', machineGB(n), ceilingGB(n)])]);
  if (key === catalogPlanKey) return;
  catalogPlanKey = key;
  catalogPlan = null;
  const seq = ++catalogPlanSeq;
  getJSON(MOCK ? 'setup-pick.json' : 'setup/pick').then((ans) => {
    if (seq !== catalogPlanSeq) return;
    if (ans && Array.isArray(ans.catalog)) {
      const map = new Map();
      for (const c of ans.catalog) if (c && c.id) map.set(c.id, c);
      catalogPlan = map.size ? map : null;
      invalidateFetch();
      renderFetchPanel();
    }
  }).catch(() => {});
}

function splitMemoryText(memory) {
  const t = String(memory || '').trim();
  if (!t) return null;
  const idx = t.indexOf(', or ');
  if (idx > 0) return { main: t.slice(0, idx), alt: t.slice(idx + 2) };
  return { main: t, alt: '' };
}

function renderFetchRamBar(nodes, groups) {
  const bar = $('models-fetch-rambar');
  if (!bar) return;
  const allKnown = nodes.length > 0 && nodes.every((n) => machineGB(n) !== null);
  if (!allKnown || !groups.length) {
    bar.hidden = true;
    clear(bar);
    return;
  }
  const known = nodes;
  const hasMulti = known.length > 1;
  bar.hidden = false;
  clear(bar);
  const left = el('div', 'dl-cluster-ram');
  left.append(el('strong', null, known.length === 1 ? 'Your Mac' : 'Your Macs'));
  let totalGb = 0;
  for (const n of known) {
    const gb = machineGB(n);
    totalGb += gb;
    const chipEl = el('span', 'dl-mac-chip');
    chipEl.append(document.createTextNode((n.self ? n.name || 'This Mac' : n.name) + ' '));
    chipEl.append(el('span', null, gb + ' GB'));
    left.append(chipEl);
  }
  if (hasMulti) left.append(el('span', null, '\u00b7 ' + totalGb + ' GB total'));
  bar.append(left);
}

function sizeTextBytes(text) {
  const m = /^([\d.]+) (KB|MB|GB|MiB|GiB|TiB)$/.exec(String(text || '').trim());
  if (!m) return null;
  const unit = { KB: 1e3, MB: 1e6, GB: 1e9, MiB: 2 ** 20, GiB: GIB, TiB: 2 ** 40 }[m[2]];
  return Number(m[1]) * unit;
}

function nodesHaveThunderbolt(list) {
  if (!Array.isArray(list) || list.length < 2) return false;
  const selfIfs = (sup && sup.host && Array.isArray(sup.host.interfaces)) ? sup.host.interfaces : [];
  const tbNames = new Set(selfIfs.filter((x) => x && x.up && x.kind === 'thunderbolt' && x.name).map((x) => x.name));
  const peerList = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  for (const n of list) {
    if (n.self) continue;
    const p = peerList.find((x) => !x.self && peerNodeId(x) === n.id);
    if (!p) return false;
    const cables = Array.isArray(p.cables) ? p.cables : [];
    const via = p.route && p.route.via ? String(p.route.via) : '';
    const fastCable = cables.some((c) => c && c.via && tbNames.has(c.via));
    const fastRoute = !!(via && tbNames.has(via));
    const pIfs = (p.probe && p.probe.supervisor && p.probe.supervisor.host && Array.isArray(p.probe.supervisor.host.interfaces))
      ? p.probe.supervisor.host.interfaces : [];
    const peerTb = pIfs.some((x) => x && x.up && x.kind === 'thunderbolt');
    if (!fastCable && !fastRoute && !(tbNames.size > 0 && peerTb)) return false;
  }
  return true;
}

function catalogPipelineStreamsOffered(it) {
  if (!it) return true;
  const arch = String(it.arch || '');
  if (arch) return arch !== 'deepseek41' && arch !== 'qwen4exp';
  const id = String(it.id || '');
  return !id.startsWith('ds41') && !id.startsWith('qwen38') && !id.startsWith('qwen4');
}

function downloadSplitPlan(it, activeNodes) {
  const list = Array.isArray(activeNodes) && activeNodes.length ? activeNodes : [];
  const fit = it ? packageFit(it, list) : null;
  const splitStreamRefused = !!(fit && (fit.splitAllowed === false
    || (fit.mode === 'stream' && !catalogPipelineStreamsOffered(it))));
  if (splitStreamRefused) return { members: [], mode: '', splitAllowed: false };
  let members = list;
  if (!Array.isArray(ui.members) && fit && Array.isArray(fit.splitMembers) && fit.splitMembers.length >= 2) {
    const byId = new Map(list.map((n) => [n.id, n]));
    const picked = fit.splitMembers.map((id) => byId.get(id)).filter(Boolean);
    if (picked.length >= 2) members = picked;
  } else if (!Array.isArray(ui.members) && list.length >= 2) {
    members = list.slice().sort((a, b) => (measured(b.memTotal) || 0) - (measured(a.memTotal) || 0));
  }
  let mode = '';
  if (!ui.placementAuto && (ui.placement === 'pipeline' || ui.placement === 'tensor')) {
    mode = ui.placement;
  } else if (fit && (fit.splitMode === 'tensor' || fit.splitMode === 'pipeline')) {
    mode = fit.splitMode;
  } else if (members.length >= 2) {
    mode = nodesHaveThunderbolt(members) ? 'tensor' : 'pipeline';
  }
  return { members, mode, splitAllowed: true };
}

function nodeDiskFloor(h) {
  const f = measured(h && h.modelsDiskFloorBytes);
  if (f !== null) return f;
  const total = measured(h && (h.modelsDiskTotalBytes ?? h.diskTotalBytes));
  if (total !== null && total > 0) return Math.min(Math.floor(total / 10), 64 * GIB);
  return 0;
}

function downloadPlacement(it, activeNodes, diskFree, selfNode) {
  if (!it || it.present) return null;
  const fileB = measured(it.fileBytes);
  const need = fileB !== null
    ? fileB + (measured(it.joinBytes) || 0) + (measured(it.besideMissingBytes) || 0)
    : sizeTextBytes(it.size);
  if (need === null || diskFree === null) return null;
  if (diskFree >= need) return null;
  const list = Array.isArray(activeNodes) && activeNodes.length ? activeNodes : [];
  const remoteWhole = list
    .filter((n) => !n.self && n.diskFree !== null && n.diskFree >= need)
    .sort((a, b) => b.diskFree - a.diskFree);
  if (remoteWhole.length) {
    const best = remoteWhole[0];
    return {
      mode: 'delegate', warn: false, targetName: best.name,
      text: 'Downloads on ' + best.name + ' (' + fmtBytes(best.diskFree) + ' free) because this Mac has ' + fmtBytes(diskFree) + ' free.',
    };
  }
  const sp = downloadSplitPlan(it, list);
  if (sp.splitAllowed === false && list.filter((n) => n.diskFree !== null).length >= 2) {
    return {
      mode: 'short', warn: true, blockSplit: true,
      text: 'Needs the whole model on one Mac to stream from SSD. This Mac has ' + fmtBytes(diskFree) + ' free.',
    };
  }
  const splitPool = sp.members.filter((n) => n.diskFree !== null);
  const weightBytes = fileB !== null ? fileB : need;
  const fit = packageFit(it, list);
  const resB = measured(it.residentBytes) ?? measured(fit && fit.residentBytes);
  const diskOnlyB = sp.mode === 'tensor' && fileB !== null && resB !== null && resB > 0 && fileB > resB
    ? (fileB - resB) : 0;
  const splitWeightBytes = diskOnlyB > 0 ? resB : weightBytes;
  if (splitPool.length >= 2) {
    if (it.canSplit !== true) {
      return {
        mode: 'short', warn: true,
        text: 'Doesn\u2019t fit on any one Mac. This Mac has ' + fmtBytes(diskFree) + ' free.',
      };
    }
    const knownMem = splitPool.every((n) => n.memTotal !== null && n.memTotal > 0);
    const totalMem = knownMem ? splitPool.reduce((s, n) => s + n.memTotal, 0) : splitPool.length;
    const shares = splitPool.map((n) => {
      const frac = knownMem ? (n.memTotal / totalMem) : (1 / splitPool.length);
      return { node: n, share: splitWeightBytes * frac + diskOnlyB, room: n.diskFree, floor: n.diskFloor || 0 };
    });
    const selfEntry = shares.find((e) => e.node.self);
    const selfFloor = selfNode ? (selfNode.diskFloor || 0) : nodeDiskFloor(sup && sup.host);
    let relay = null;
    let selfRelay = false;
    if (selfEntry) {
      if (selfEntry.room >= selfEntry.share + GIB + selfEntry.floor) relay = selfEntry;
    } else if (diskFree >= GIB + selfFloor) {
      relay = { node: selfNode || { self: true, name: selfId() ? nodeLabel(selfId()) : 'This Mac' }, share: 0, room: diskFree, floor: selfFloor };
      selfRelay = true;
    }
    if (!relay) {
      relay = shares.slice().sort((a, b) => b.room - a.room)[0];
    }
    const allFit = shares.every((e) => e.room >= e.share + e.floor + (!selfRelay && e === relay ? GIB : 0))
      && (!selfRelay || relay.room >= GIB + relay.floor);
    if (allFit && relay) {
      const names = splitPool.map((n) => n.self ? (n.name || 'This Mac') : n.name);
      const relayName = relay.node.self ? (relay.node.name || 'This Mac') : relay.node.name;
      return {
        mode: 'split', warn: false, relayName, splitMode: sp.mode, members: splitPool.map((n) => n.id),
        text: 'Splits across ' + names.join(', ') + ' (' + relayName + ' downloads and shares each part).',
      };
    }
    return {
      mode: 'short', warn: true,
      text: 'This Mac has ' + fmtBytes(diskFree) + ' free, and your Macs do not have enough combined free disk.',
    };
  }
  return { mode: 'short', warn: true, text: 'This Mac has ' + fmtBytes(diskFree) + ' free.' };
}

function catalogPeerPresence(it) {
  if (!it) return { holders: [], split: false };
  const rows = modelRows();
  const want = it.path ? baseName(String(it.path)).toLowerCase() : '';
  const matched = rows.find((m) => m && !m.blend && m.id === it.id)
    || (want ? rows.find((m) => m && !m.blend && rowFile(m).toLowerCase() === want) : null)
    || null;
  if (!matched) return { holders: [], split: false };
  const me = selfId();
  const seen = new Set();
  const holders = [];
  for (const h of entryHolders(matched)) {
    if (me && h.nodeId === me) continue;
    const key = h.nodeId || h.name;
    if (!key || seen.has(key)) continue;
    seen.add(key);
    holders.push(h);
  }
  return { holders, split: isSlicedOnlyRow(matched) };
}

const openPackageFiles = new Set();
function renderFetchPanel() {
  const nodes = clusterNodes();
  const activeNodes = planNodes();
  syncCatalogPlan(nodes);
  const toggle = $('models-fetch-toggle');
  toggle.hidden = registry ? !(registry.canDownload && registry.canControl !== false) : false;
  $('models-fetch').hidden = !ui.fetchOpen;
  toggle.setAttribute('aria-expanded', String(ui.fetchOpen));
  renderFetchBar();
  if (!ui.fetchOpen) {
    lastFetchDraw.ui = null;
    return;
  }
  const diskFree = measured(sup && sup.host ? (sup.host.modelsDiskFreeBytes ?? sup.host.diskFreeBytes) : null);
  const selfNode = nodes.find((n) => n.self) || null;
  const groups = catalogPackages();
  const placementById = new Map();
  const peerById = new Map();
  const placementKeys = [];
  const peerKeys = [];
  for (const g of groups) {
    for (const it of g.items) {
      const peer = (it.present || it.weightsPresent || it.updateAvailable)
        ? { holders: [], split: false } : catalogPeerPresence(it);
      const onPeer = peer.holders.length > 0 || peer.split;
      if (onPeer) {
        peerById.set(it.id, peer);
        peerKeys.push([it.id, peer.split, peer.holders.map((h) => h.name || h.nodeId)]);
      } else {
        const pl = downloadPlacement(it, activeNodes, diskFree, selfNode);
        if (pl) {
          placementById.set(it.id, pl);
          placementKeys.push([it.id, pl.mode, pl.warn, !!pl.blockSplit, pl.targetName || '', pl.relayName || '']);
        }
      }
    }
  }
  const dlKey = JSON.stringify([
    dl && dl.active ? String(dl.id || '') : '',
    (dl && Array.isArray(dl.queue)) ? dl.queue : [],
  ]);
  const uiKey = JSON.stringify([ui.fetchOpen, ui.busyAction, ui.modelsSearch,
    registry && registry.canControl, registry && registry.canDownload,
    Array.isArray(ui.members) ? ui.members.slice().sort() : null,
    nodes.map((n) => [n.self, n.name, machineGB(n), ceilingGB(n)]),
    placementKeys, peerKeys]);
  const drawn = lastFetchDraw;
  if (catalog === drawn.catalog && catalogPlan === drawn.plan
      && dlKey === drawn.dlKey && uiKey === drawn.ui) {
    for (const [id, pl] of placementById) {
      const rowEl = $('models-fetch-list').querySelector('.dl-variant[data-variant="' + id + '"]');
      if (!rowEl) continue;
      const noteEl = rowEl.querySelector(pl.warn ? '.dl-warn' : '.dl-placement');
      if (noteEl && noteEl.textContent !== pl.text) noteEl.textContent = pl.text;
    }
    return;
  }
  lastFetchDraw = { catalog, plan: catalogPlan, dlKey, ui: uiKey };
  const list = $('models-fetch-list');
  clear(list);
  renderFetchRamBar(nodes, groups);
  const needle = ui.modelsSearch.trim().toLowerCase();
  const visible = groups.filter(g => (g.name + ' ' + g.items.map(i => i.label + ' ' + i.id).join(' ')).toLowerCase().includes(needle));
  $('models-catalog-note').textContent = visible.length + ' supported model' + (visible.length === 1 ? '' : 's');
  if (!catalog || catalog.error || !visible.length) {
    if (!catalog) showWait(list, 'Reading the models you can download');
    else list.append(el('p', 'empty', catalog.error || 'No matching models.'));
    return;
  }
  const canFetch = !!(registry && registry.canControl && registry.canDownload);
  const sideItem = (id) => ((catalog && Array.isArray(catalog.items)) ? catalog.items : [])
    .find((i) => i.id === id) || null;
  const fetchState = (id) => {
    const active = dl && dl.active ? String(dl.id || '') : '';
    const queued = (dl && Array.isArray(dl.queue)) ? dl.queue : [];
    return id === active ? 'running' : queued.indexOf(id) >= 0 ? 'queued' : '';
  };
  const fetchButton = (id, label, primary) => {
    const button = el('button', primary ? 'btn btn-primary' : 'btn', label);
    button.type = 'button'; button.dataset.action = 'fetch'; button.dataset.id = id;
    const state = fetchState(id);
    if (state) button.textContent = state === 'queued' ? 'Queued' : 'Fetching';
    button.dataset.state = state || '';
    button.disabled = !!state || ui.busyAction !== null || !canFetch;
    button.title = state === 'running' ? 'This is the fetch that is running.'
      : state === 'queued' ? 'Queued behind the fetch that is running.'
        : (dl && dl.active) ? 'Starts behind the fetch already running, in the order pressed.' : '';
    return button;
  };
  const companion = (it, label, fileId, size) => {
    const part = el('span', 'dl-companion', '+ ' + (size ? size + ' ' : '') + label);
    const side = fileId ? sideItem(fileId) : null;
    if (it.weightsPresent && side && side.present === false) {
      const one = fetchButton(fileId, 'Download', false);
      one.classList.add('package-component-fetch');
      if (!one.title) {
        one.title = 'Fetch only the ' + label + ': '
          + (side.path ? baseName(String(side.path)) : '') + (side.size ? ' · ' + side.size : '')
          + '. The weights are already on disk.';
      }
      part.append(one);
    }
    return part;
  };
  const TIER_ORDER = { pure: 0, fresh: 1, squeezed: 2 };
  const variantOrder = (a, b) => {
    const ta = tierForPackage(a), tb = tierForPackage(b);
    const oa = ta ? TIER_ORDER[ta.key] : 9, ob = tb ? TIER_ORDER[tb.key] : 9;
    if (oa !== ob) return oa - ob;
    return fitWeight(packageFit(b, nodes), b) - fitWeight(packageFit(a, nodes), a);
  };
  const variantRow = (it, main, title) => {
    const row = el('div', 'dl-variant' + (main ? ' is-main' : ''));
    row.dataset.variant = it.id;
    const quant = it.quant || ((it.label || it.id) === title ? '' : (it.label || it.id));
    const info = tierForPackage(it);
    const col = el('div', 'dl-tier-col');
    if (info) {
      col.dataset.tier = info.key;
      col.append(tierIconSvg(info.key), el('span', 'dl-tier-name', info.name),
        el('span', 'dl-tier-sub', info.sub));
      col.title = info.name + ' · ' + info.sub + (quant ? ' (' + quant + ')' : '');
    } else {
      col.append(el('span', 'dl-tier-name', quant || 'Standard'));
    }
    row.append(col);

    const fit = packageFit(it, nodes);
    const resBytes = measured(fit && fit.residentBytes) || measured(it.residentBytes);
    const memSplit = splitMemoryText(it.memory);
    const mid = el('div', 'dl-tier-mid');
    const top = el('div', 'dl-ram-tier');
    if (memSplit) {
      top.append(el('span', 'package-hardware', memSplit.main));
      if (memSplit.alt) top.append(el('span', 'dl-ram-alt', memSplit.alt));
    } else if (fit && fit.minTotalGb > 0) {
      top.append(el('span', 'package-hardware',
        (fit.minTotalGb >= 384 ? fit.minTotalGb + ' GB+ total' : fit.minTotalGb + ' GB')));
    }
    const upd = it.updateAvailable || null;
    if (upd) {
      const badge = el('span', 'model-update-badge', 'Newer version');
      badge.title = upd.state === 'switch'
        ? 'The newer version is already on disk and ready to switch.'
        : 'Replaces ' + (upd.currentFile || 'the older version') + ' on this Mac.';
      top.append(badge);
    }
    if (top.childNodes.length) mid.append(top);
    if (fit) {
      const verdict = el('span', 'dl-fit', fit.text);
      verdict.dataset.fit = fit.fits ? 'yes' : 'no';
      mid.append(verdict);
    }
    const sub = el('div', 'dl-ram-sub');
    if (resBytes !== null && resBytes > 0) {
      sub.append(el('span', 'dl-res', Math.round(resBytes / GIB) + ' GiB in RAM'));
    }
    if (it.size) {
      if (sub.childNodes.length) sub.append(el('span', 'dl-sub-sep', '\u00b7'));
      const wrap = el('span', 'dl-size-wrap');
      wrap.append(el('span', 'dl-size', it.size));
      if (resBytes !== null && resBytes > 0) wrap.append(document.createTextNode(' download'));
      sub.append(wrap);
    }
    if (sub.childNodes.length) mid.append(sub);
    const placement = placementById.get(it.id) || null;
    if (upd) {
      mid.append(el('p', 'dl-update-note',
        upd.state === 'switch'
          ? 'Ready to switch from the older version on this Mac'
          : 'Replaces the older version on this Mac'));
    }
    if (placement && placement.text) {
      mid.append(el('p', placement.warn ? 'dl-warn' : 'dl-placement', placement.text));
    }
    const peer = peerById.get(it.id) || null;
    const onPeer = !!peer && (peer.holders.length > 0 || peer.split);
    const files = Array.isArray(it.files) ? it.files : [];
    const facts = [['Context', it.context ? fmtInt(it.context) + ' tokens' : ''],
      ['Engine arguments', it.extraArgs], ['Requirements', it.requirements]].filter(([, v]) => v);
    if (files.length > 1 || facts.length || it.present || onPeer) {
      const more = document.createElement('details'); more.className = 'package-files';
      more.open = openPackageFiles.has(it.id);
      more.addEventListener('toggle', () => {
        if (more.open) openPackageFiles.add(it.id); else openPackageFiles.delete(it.id);
      });
      more.append(el('summary', null, files.length
        ? files.length + ' file' + (files.length === 1 ? '' : 's') : 'Details'));
      if (facts.length) {
        const dlist = el('dl', 'package-settings');
        for (const [key, value] of facts) {
          const pair = el('div'); pair.append(el('dt', null, key), el('dd', null, value)); dlist.append(pair);
        }
        more.append(dlist);
      }
      if (files.length) {
        const fileList = el('ul');
        files.forEach((f) => fileList.append(el('li', null, f)));
        more.append(fileList);
      }
      if (it.present || onPeer) {
        const again = el('div', 'dl-again');
        again.append(fetchButton(it.id, 'Download again', false));
        more.append(again);
      }
      mid.append(more);
    }
    row.append(mid);

    const act = el('div', 'dl-tier-act');
    if (upd && upd.state === 'switch') {
      const btn = el('button', 'btn btn-primary', 'Switch');
      btn.type = 'button';
      btn.dataset.action = 'switch-update';
      btn.dataset.id = it.id;
      btn.disabled = ui.busyAction !== null || !canFetch;
      btn.title = 'Switch to the newer version already on disk.';
      act.append(btn);
    } else if (upd && upd.state === 'download') {
      const state = fetchState(it.id);
      const btn = fetchButton(it.id, 'Update', true);
      if (!state) btn.dataset.action = 'update-fetch';
      if (placement && placement.blockSplit && upd.spaceMode !== 'replace_first') {
        btn.disabled = true;
        btn.title = placement.text;
      }
      act.append(btn);
    } else if (it.present) {
      const here = el('span', 'package-size on-disk', '\u2713 On disk');
      if (it.size) here.title = 'On disk · ' + it.size;
      act.append(here);
    } else if (onPeer) {
      const peerLabel = peer.holders.length === 1
        ? '\u2713 On ' + (peer.holders[0].name || 'peer Mac')
        : peer.holders.length > 1
          ? '\u2713 On ' + peer.holders.length + ' Macs'
          : '\u2713 Split across Macs';
      const awayBadge = el('span', 'package-size on-disk', peerLabel);
      awayBadge.title = peer.holders.length
        ? ('On ' + peer.holders.map((h) => h.name || h.nodeId).join(', ') + (it.size ? ' · ' + it.size : ''))
        : 'Split across your Macs';
      act.append(awayBadge);
    } else {
      const btn = fetchButton(it.id, 'Download', true);
      if (placement && placement.blockSplit) {
        btn.disabled = true;
        btn.title = placement.text;
      }
      act.append(btn);
    }
    row.append(act);
    return row;
  };
  for (const g of visible) {
    const card = el('section', 'dl-card');
    card.dataset.package = g.name;
    const pick = recommendedPackage(g.items, nodes);
    const ordered = g.items.slice().sort(variantOrder);
    const leadParams = pick.params || (ordered.find((i) => i.params) || {}).params || '';
    const head = el('div', 'dl-card-head');
    head.append(el('h3', 'package-title', g.name));
    if (leadParams) head.append(el('span', 'dl-card-params', leadParams));
    card.append(head);

    const rows = el('div', 'dl-rows');
    ordered.forEach((it) => rows.append(variantRow(it, it === pick, g.name)));
    card.append(rows);

    const footNotes = el('div', 'dl-notes');
    const seenSide = new Set();
    const addSide = (it, label, fileId, size) => {
      const key = (fileId || label) + '|' + (size || '');
      if (seenSide.has(key)) return;
      seenSide.add(key);
      footNotes.append(companion(it, label, fileId, size));
    };
    const sideOrder = ordered.slice().sort((a, b) => Number(!!b.weightsPresent) - Number(!!a.weightsPresent));
    for (const it of sideOrder) {
      if (it.visionFile) addSide(it, 'vision encoder', it.visionId, it.visionSize);
      if (it.supportFile) addSide(it, supportLabel(it.supportId), it.supportId, it.supportSize);
    }
    const seenNgrams = new Set();
    for (const it of ordered) {
      if (it.ngrams && !seenNgrams.has(it.ngrams)) {
        seenNgrams.add(it.ngrams);
        footNotes.append(el('span', 'dl-ngrams', it.ngrams));
      }
    }
    if (footNotes.childNodes.length) {
      const foot = el('div', 'dl-card-foot');
      foot.append(footNotes);
      card.append(foot);
    }
    list.append(card);
  }
  if (!(registry && registry.canControl)) list.append(el('p', 'package-note', 'This supervisor is read-only.'));
}

function populateFetchStats(row, stats) {
  clear(row);
  row.hidden = !stats.length;
  stats.forEach(([label, value], i) => {
    if (i) row.append(el('span', 'fetchbar-divider'));
    const stat = el('span', 'fetchbar-stat');
    stat.append(el('span', 'fetchbar-label', label));
    stat.append(document.createTextNode(' '));
    stat.append(el('span', 'fetchbar-value', value));
    row.append(stat);
  });
}

function renderFetchBar() {
  const bar = $('models-fetch-bar');
  const barUi = JSON.stringify([ui.busyAction, ui.fetchNote, !!(registry && registry.canControl)]);
  const drawn = lastFetchBarDraw;
  if (catalog === drawn.catalog && dl === drawn.dl && barUi === drawn.ui) return;
  lastFetchBarDraw = { catalog, dl, ui: barUi };

  const st = dl ? dl.state : 'idle';
  if (st === 'idle' && !ui.fetchNote) {
    bar.hidden = true;
    bar._live = null;
    clear(bar);
    return;
  }
  bar.hidden = false;
  const running = st === 'running';
  const waitingFor = running && typeof dl.waitingFor === 'string' && dl.waitingFor.trim() ? dl.waitingFor.trim() : '';
  const userPaused = running && dl.paused === true && !waitingFor;
  const paused = userPaused || !!waitingFor;
  const target = fetchTargetName(dl && dl.id);
  const have = measured(dl && dl.have), total = measured(dl && dl.total);
  const bytesPct = have !== null && have > 0 && total !== null && total > 0
    ? Math.min(100, (have / total) * 100) : null;
  const scriptPct = measured(dl && dl.percent);
  const rate = measured(dl && dl.bytesPerSecond);
  const pct = bytesPct !== null ? bytesPct : scriptPct;
  const rawStage = running && st !== 'paused' && typeof dl.stage === 'string'
    ? dl.stage.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, '').trim() : '';
  const stageText = waitingFor
    ? 'Saved progress will resume when it comes back online.'
    : rawStage;
  const stats = [];
  if (have !== null && have > 0 && total !== null && total > 0) {
    stats.push(['Downloaded', fmtBytesPair(have, total)]);
  } else if (have !== null && have > 0) {
    stats.push(['Downloaded', fmtBytes(have)]);
  }
  if (running && !paused && rate !== null && rate > 0) {
    stats.push(['Speed', fmtBytes(rate) + '/s']);
    if (total !== null && have !== null && total > have) {
      stats.push(['Time left', fmtDuration((total - have) / rate)]);
    }
  }
  const queuedIds = (dl && Array.isArray(dl.queue)) ? dl.queue.slice(st === 'queued' ? 1 : 0) : [];
  const errText = (dl && dl.error) || ui.fetchNote || '';
  const infoNote = (dl && dl.delegatedReason)
    || (dl && dl.delegatedName ? ('Downloading on ' + dl.delegatedName + '.') : '')
    || (dl && dl.split && dl.summary ? dl.summary : '');
  const liveKey = running ? JSON.stringify([
    st, paused, waitingFor, dl.id || '', target.name, target.quant || '', queuedIds,
    ui.busyAction, !!(registry && registry.canControl), errText, infoNote,
  ]) : '';
  if (running && bar._live && bar._live.key === liveKey) {
    const live = bar._live;
    live.pct.hidden = pct === null;
    if (pct !== null) live.pct.textContent = Math.round(pct) + '%';
    live.track.classList.toggle('indeterminate', pct === null);
    live.fill.style.transform = 'scaleX('
      + (pct === null ? 1 : Math.max(0, Math.min(100, pct)) / 100) + ')';
    live.stage.hidden = !stageText;
    live.stage.textContent = stageText;
    populateFetchStats(live.stats, stats);
    return;
  }

  bar._live = null;
  clear(bar);
  bar.dataset.state = st;
  bar.dataset.paused = String(paused);

  const who = el('div', 'fetchbar-who');
  who.append(el('span', 'fetchbar-dot'));
  who.append(el('span', 'fetchbar-verb', running ? (waitingFor ? ('Waiting for ' + waitingFor) : paused ? 'Paused' : 'Fetching')
    : st === 'queued' ? 'Queued'
      : st === 'complete' ? 'Fetched'
      : st === 'failed' ? 'Fetch failed'
        : 'Fetch'));
  who.append(el('span', 'fetchbar-name', target.name));
  if (target.quant) who.append(el('span', 'fetchbar-quant', target.quant));

  const top = el('div', 'fetchbar-top');
  top.append(who);
  const actions = el('div', 'fetchbar-actions');
  if (st === 'queued') {
    for (const [action, label] of [['force-fetch', 'Download anyway'], ['drop-fetch', 'Drop']]) {
      const button = el('button', 'btn', label);
      button.type = 'button';
      button.dataset.action = action;
      button.dataset.id = dl.id;
      button.disabled = !!ui.busyAction || !(registry && registry.canControl);
      actions.append(button);
    }
  }
  let pctEl = null;
  if (running) {
    pctEl = el('span', 'fetchbar-pct', pct === null ? '' : Math.round(pct) + '%');
    pctEl.hidden = pct === null;
    actions.append(pctEl);
    if (!waitingFor) {
      const pause = el('button', 'btn', userPaused ? 'Resume' : 'Pause');
      pause.type = 'button';
      pause.dataset.action = 'pause-fetch';
      pause.disabled = ui.busyAction === 'pause-fetch';
      pause.title = userPaused
        ? 'Carry on where it stopped.'
        : 'Stop the transfer where it is. What has arrived stays, and Resume carries on from it.';
      actions.append(pause);
    }
    const cancel = el('button', 'btn', 'Cancel');
    cancel.type = 'button';
    cancel.dataset.action = 'cancel-fetch';
    cancel.disabled = ui.busyAction === 'cancel-fetch';
    cancel.title = 'Stop this fetch. Anything already downloaded stays where it is, but it won\'t be registered. The fetches queued behind it still run.';
    actions.append(cancel);
  }
  top.append(actions);
  bar.append(top);

  let trackEl = null, fillEl = null, stageEl = null;
  if (running) {
    trackEl = el('div', 'runprogress-track' + (pct === null ? ' indeterminate' : ''));
    fillEl = el('div', 'runprogress-fill');
    fillEl.style.transform = 'scaleX('
      + (pct === null ? 1 : Math.max(0, Math.min(100, pct)) / 100) + ')';
    trackEl.append(fillEl);
    bar.append(trackEl);
    stageEl = el('div', 'fetchbar-stage', stageText);
    stageEl.hidden = !stageText;
    bar.append(stageEl);
  }

  let statsEl = null;
  if (running || stats.length) {
    statsEl = el('div', 'fetchbar-stats');
    populateFetchStats(statsEl, stats);
    bar.append(statsEl);
  }
  if (st !== 'idle' && queuedIds.length) {
    const wrap = el('div', 'fetchbar-queue');
    queuedIds.forEach((id, i) => {
      const who = fetchTargetName(id);
      const line = el('div', 'fetchbar-next');
      line.append(el('span', 'fetchbar-verb', i === 0 ? 'Next' : 'Then'));
      line.append(el('span', 'fetchbar-name', who.name));
      if (who.quant) line.append(el('span', 'fetchbar-quant', who.quant));
      const drop = el('button', 'btn btn-icon');
      drop.type = 'button';
      drop.setAttribute('aria-label', 'Drop ' + who.name + ' from the queue');
      drop.title = 'Take this fetch back out of the queue. It has not started.';
      drop.dataset.action = 'drop-fetch';
      drop.dataset.id = id;
      drop.disabled = ui.busyAction === 'drop-fetch:' + id;
      drop.append(svgIcon('close'));
      line.append(drop);
      wrap.append(line);
    });
    bar.append(wrap);
  }

  if (infoNote && running && infoNote !== stageText) {
    bar.append(el('div', 'fetchbar-note', infoNote));
  }
  if (st === 'queued') {
    bar.append(el('div', 'fetchbar-note', 'Waiting for model unload. Downloading now can slow inference.'));
  } else if (st === 'complete') {
    bar.append(el('div', 'fetchbar-note', fmtDuration(dl.seconds || 0) + ' \u00b7 '
      + (dl.registered ? 'added to the registry and ready to run'
        : 'on disk, but not added to the registry')));
  } else if (st === 'idle' && ui.fetchNote) {
    bar.append(el('div', 'fetchbar-note', ui.fetchNote));
  }
  const detail = copiedDetail();
  if (detail) bar.append(detail);
  if (running) {
    bar._live = { key: liveKey, pct: pctEl, track: trackEl, fill: fillEl, stage: stageEl, stats: statsEl };
  }
}

function copiedDetail() {
  const text = (dl && dl.error) || ui.fetchNote || '';
  if (!text) return null;
  const line = el('div', 'fetchbar-error');
  line.textContent = text;
  return line;
}

let lastAddSig = '';
function renderAddPanel() {
  const sig = JSON.stringify([scan, ui.addOpen, ui.busyAction, ui.addNote, ui.addTone,
                              $('add-model').value]);
  if (sig === lastAddSig) return;
  lastAddSig = sig;

  const panel = $('models-add');
  panel.hidden = !ui.addOpen;
  $('models-add-toggle').setAttribute('aria-expanded', String(ui.addOpen));
  if (!ui.addOpen) return;

  const list = $('models-scan-list');
  clear(list);
  const files = (scan && Array.isArray(scan.files)) ? scan.files : null;

  if (!scan) {
    if (ui.busyAction === 'scan') list.append(el('div', 'empty', 'Scanning\u2026'));
  } else if (scan.detail) {
    list.append(el('div', 'empty', 'This folder couldn\'t be read: ' + scan.detail));
  } else if (!files.length) {
    list.append(el('div', 'empty', 'No weight files found in ' + (scan.modelsDir || 'the model folder') + '.'));
  } else {
    for (const f of files) {
      if (f.registeredId) continue;
      if (f.gguf && f.gguf.readable
        && modelKind({ gguf: f.gguf, file: f.file, model: f.file }) !== 'chat') continue;
      list.append(scanRow(f));
    }
  }
  if (scan && scan.truncated) {
    list.append(el('div', 'empty', 'Only the newest ' + scan.limit + ' files are shown.'));
  }

  const select = $('add-model');
  const keep = select.value;
  clear(select);
  const offerable = (files || []).filter((f) => f.gguf && f.gguf.readable
    && f.gguf.ds4Family !== false
    && !f.registeredId
    && modelKind({ gguf: f.gguf, file: f.file, model: f.file }) === 'chat');
  for (const f of offerable) {
    const o = document.createElement('option');
    o.value = f.file;
    o.textContent = f.file + (f.gguf.arch ? '  \u00b7  ' + f.gguf.arch : '');
    select.append(o);
  }
  if (keep && offerable.some((f) => f.file === keep)) select.value = keep;
  select.disabled = !offerable.length;
  syncAddHints();
  list.querySelectorAll('input[name="add-file"]').forEach((radio) => {
    radio.checked = radio.value === select.value;
  });

  const submit = $('add-submit');
  submit.disabled = !offerable.length || ui.busyAction === 'add';
  submit.textContent = ui.busyAction === 'add' ? 'Adding\u2026' : 'Add to registry';
  const note = $('add-note');
  note.dataset.tone = ui.addTone || '';
  note.textContent = ui.addNote || (offerable.length
    ? ''
    : (files && files.length
      ? 'No supported unregistered models found in this folder.'
      : 'Scan the folder first.'));
}

function scanRow(f) {
  const row = el('div', 'scan-row');
  const g = f.gguf || {};
  const unsupported = g.readable && g.ds4Family === false;
  const label = el('label');
  const box = document.createElement('input');
  box.type = 'radio';
  box.name = 'add-file';
  box.value = f.file;
  box.checked = $('add-model').value === f.file;
  box.disabled = !g.readable || unsupported;
  label.append(box);
  label.append(el('span', 'scan-file', f.file));
  row.append(label);
  row.dataset.unreadable = (!g.readable || unsupported) ? '1' : '0';
  const meta = el('span', 'scan-meta');
  if (!g.readable) meta.textContent = g.detail || 'not a readable GGUF file';
  else if (unsupported) meta.textContent = [fmtBytes(measured(f.bytes)), g.arch, 'unsupported model type'].filter(Boolean).join(' \u00b7 ');
  else meta.textContent = [fmtBytes(measured(f.bytes)), g.arch,
    g.contextLength ? 'ctx ' + fmtInt(g.contextLength) : ''].filter(Boolean).join(' \u00b7 ');
  row.append(meta);
  return row;
}

let addHintFile = null;
function syncAddHints() {
  const file = $('add-model').value;
  const f = (scan && Array.isArray(scan.files) ? scan.files : [])
    .filter((x) => x.file === file)[0];
  const trained = f && f.gguf && f.gguf.contextLength;
  if (addHintFile !== file) {
    $('add-id').value = file ? deriveId(file) : '';
    $('add-ctx').value = trained ? String(trained) : '';
    $('add-warm').checked = false;
    addHintFile = file;
  }
  $('add-selected-file').textContent = file;
  $('add-selected-file').hidden = !file;
  $('add-ctx').closest('label').hidden = !trained;
  $('add-ctx').title = trained
    ? 'The context length this file was trained with. Leave it blank and the engine will choose.'
    : 'Leave blank and the engine will choose.';
}

async function refreshControlPlane() {
  const [sp, mm, pp] = await Promise.all([
    getJSON('supervisor').catch(() => null),
    getJSON('models').catch(() => null),
    MOCK ? Promise.resolve(null) : getJSON('peers').catch(() => null),
  ]);
  if (sp) sup = sp;
  if (mm) registry = mm;
  if (pp) peers = pp;
  syncBlendFromPayload();
}

function openConfig(id) {
  if (ui.configId === id) return;
  ui.configId = id;
  ui.configBuiltFor = null;
  ui.configNote = '';
  ui.configTone = '';
  invalidateRegistry();
  renderModels();
}

async function doConfigSave(event) {
  event.preventDefault();
  if (configSamplingBad()) { syncConfigActions(); return; }
  const id = ui.configId;
  const row = modelRows().find((r) => r.id === id && r.configured);
  if (!row) return;
  const num = (elId) => {
    const v = $(elId).value.trim();
    if (!v) return 0;
    const n = parseInt(v, 10);
    return Number.isFinite(n) && n > 0 ? n : 0;
  };
  const specHidden = $('config-spec').closest('label').hidden;
  const spec = specHidden ? null : specPrefillDefaults(num('config-ctx'));
  const specOn = specHidden ? row.specPrefill === true : ($('config-spec').checked && !!(spec && spec.model));
  const body = {
    model: baseName(row.file || row.model),
    id,
    title: configTitle(row),
    ctx: num('config-ctx'),
    vision: baseName(row.vision || ''),
    specPrefill: specOn,
    specPrefillModel: specHidden ? baseName(row.specPrefillModel || '') : (specOn ? spec.model : ''),
    specPrefillDraftCtx: specHidden ? (row.specPrefillDraftCtx > 0 ? row.specPrefillDraftCtx : 0) : (specOn ? spec.draftCtx : 0),
    specPrefillMinBytes: specHidden ? (row.specPrefillMinBytes > 0 ? row.specPrefillMinBytes : 0) : (specOn ? spec.minBytes : 0),
    warmWeights: $('config-warm').checked,
    ssdStreaming: $('config-stream').checked,
    ...Object.fromEntries(DRAFTER_SWITCHES.filter((sw) => sw.offered(row))
      .map((sw) => [sw.key, $(sw.id).checked])),
    ssdStreamingCacheExperts: $('config-stream-cache').value.trim(),
    ssdStreamingFullLayers: $('config-stream-layers').value.trim(),
    ttl: $('config-ttl').value.trim(),
    temperature: samplingNumber($('config-temperature').value),
    top_p: samplingNumber($('config-top_p').value),
    top_k: samplingNumber($('config-top_k').value, true),
    min_p: samplingNumber($('config-min_p').value),
    maxTokens: samplingNumber($('config-max_tokens').value, true),
    ngramTables: $('config-ngrams').closest('label').hidden ? (row.ngramTables || '') : $('config-ngrams').value,
    extraArgs: $('config-args').value.trim(),
    extraEnv: $('config-env').value.trim(),
    ...Object.fromEntries(TP_SWITCHES.map((sw) => [sw.key,
      $(sw.id).closest('label').hidden ? (row[sw.key] || '') : $(sw.id).value])),
    mtpModel: baseName(row.mtpModel || ''),
    mtpDraft: row.mtpDraft > 0 ? row.mtpDraft : 0,
    prefillChunk: row.prefillChunk > 0 ? row.prefillChunk : 0,
    batchedSession: row.batchedSession > 0 ? row.batchedSession : 0,
    threads: row.threads > 0 ? row.threads : 0,
  };
  ui.busyAction = 'config';
  ui.configNote = '';
  ui.configTone = '';
  invalidateRegistry();
  renderModels();
  try {
    await postJSON('models', body);
    if (ui.ctxRunFor === id || ui.ctxRun !== null) clearRunCtx();
    await refreshControlPlane();
    ui.configNote = 'Saved.';
    ui.configTone = 'ok';
    ui.configBuiltFor = null;
  } catch (e) {
    ui.configNote = e.message;
    ui.configTone = 'err';
  } finally {
    ui.busyAction = null;
    invalidateRegistry();
    renderModels();
  }
}

async function refreshTransfers(expected) {
  const read = async () => {
    const [pull, pp] = await Promise.all([
      getJSON('models/pull').catch(() => null),
      getJSON('peers').catch(() => null),
    ]);
    if (pull) selfPull = pull;
    if (pp) peers = pp;
    return modelTransfers().length > 0;
  };
  if (await read()) return;
  if (!expected) return;
  await new Promise((r) => setTimeout(r, 600));
  await read();
}

async function launchOnLeader(body, answer) {
  const lead = clusterNodeById(answer && answer.leader) || leaderNode();
  const sender = (answer && answer.weightsSender) || null;
  const launchBody = Object.assign({ allowTopup: true }, body);
  if (sender && sender.id !== selfId()) {
    return postJSON('cluster/launch', Object.assign({
      host: lead.self ? '' : (peerAddress(lead.id) || lead.host),
      port: lead.self ? 0 : lead.port,
      viaHost: peerAddress(sender.id) || sender.host,
      viaPort: sender.port,
    }, launchBody));
  }
  if (!lead || lead.self || !lead.host) return postJSON('instance', launchBody);
  return postJSON('cluster/launch',
    Object.assign({ host: peerAddress(lead.id) || lead.host, port: lead.port }, launchBody));
}

function stopIsPending() {
  if (ui.busyAction === 'stop') return true;
  const unloading = (sup && sup.instance) || null;
  if (unloading && unloading.state === 'stopping') return true;
  const id = selfId();
  if (!id || !ui.stopAsked.has(id)) return false;
  const inst = (sup && sup.instance) || null;
  return !!inst && inst.state !== 'off';
}

function queueLaunch() {
  ui.queuedLaunch = true;
  renderModelPicker();
  renderModels();
}

function maybeFireQueued() {
  if (!ui.queuedLaunch) return;
  if (ui.busyAction || stopIsPending()) return;
  const row = selectedRow();
  ui.queuedLaunch = false;
  if (!row) { setActionError('No model selected'); renderModelPicker(); return; }
  doRun(row.id);
}

function pendingRemoteStart(row, lead) {
  const now = Date.now();
  const runs = clusterRuns();
  for (const [id, info] of Array.from(ui.startAsked)) {
    const running = runs.some((r) => r.machines.some((m) => m.id === id));
    if (running || now - info.at > 6000) ui.startAsked.delete(id);
  }
  if (!lead || lead.self) return false;
  const pending = ui.startAsked.get(lead.id);
  return !!pending && (!row || pending.modelId === row.id);
}

async function doRun(id, opts) {
  if (ui.busyAction) return;
  opts = opts || {};
  const askedId = id;
  if (!opts.fromPendingUpdate) ui.pendingUpdateLaunch = null;
  const blend = modelRows().find((r) => r.blend && r.id === id) || null;
  if (blend) {
    const target = (blend.blend
      && modelRows().find((r) => !r.blend && r.id === blend.blend)) || null;
    if (!target) {
      const message = 'The model this blend names isn\u2019t on this machine';
      setActionError(message);
      return;
    }
    id = target.id;
  }
  if (!opts.skipUpdatePrompt && !opts.pulled && registry && registry.canControl && registry.canDownload) {
    const rowUpd = modelRows().find((r) => r.id === id) || null;
    const upd = updateInfoForModel(rowUpd);
    if (upd && !updatePromptSuppressed(id, upd)) {
      askModelUpdate({
        id,
        launchId: askedId,
        targetId: upd.targetId || id,
        row: rowUpd,
        upd,
        launchAfter: true,
      });
      return;
    }
  }
  if (!opts.pulled) {
    const row0 = modelRows().find((r) => r.id === id) || null;
    const lead0 = leaderNode();
    const sender0 = (mainAnswer() || {}).weightsSender || null;
    if (sender0 && leaderLacksWeights(row0, lead0)) {
      askPullWeights({
        id,
        model: (row0 && (row0.id || row0.model)) || id,
        bytes: (sender0 && sender0.bytes) || (row0 && row0.bytes),
        slice: !!(sender0 && sender0.slice),
        slicedHere: !!(row0 && row0.sliced && lead0 && lead0.self),
        from: sender0.name || sender0.id,
        to: leaderNode() && leaderNode().self ? 'this machine'
          : (leaderNode() ? (leaderNode().name || nodeLabel(leaderNode().id)) : 'this machine'),
      });
      return;
    }
  }
  ui.busyAction = 'run:' + id;
  setActionError(null);
  let fetchStarted = false;
  let transfersRefreshed = false;
  renderModelPicker();
  renderModels();
  renderPlanningTab();
  try {
    const row = modelRows().find((r) => r.id === id && r.unregistered);
    if (row) {
      await postJSON('models', { model: row.file || row.model });
      scan = null;
      await refreshControlPlane();
      const added = ((registry && registry.models) || [])
        .find((m) => m.model === row.model || m.id === id);
      if (!added) throw new Error('added, but the registry did not come back with it');
      id = added.id;
    }
    const fresh = await planNow({ failover: true });
    if (!fresh || !fresh.plan) throw new Error('The supervisor did not answer with a plan.');
    if (fresh.refusal) throw new Error(fresh.refusal);
    const placement = fresh.body || null;
    if (placement === null) {
      throw new Error(ui.placement === 'pipeline'
        ? 'pipeline needs a second machine, and this is the only one on your network'
        : 'tensor needs a second machine, and this is the only one on your network');
    }
    ui.fetchingRun = placement.ssdStreaming ? id : null;
    ui.fetchingRunAt = ui.fetchingRun ? Date.now() : 0;
    ui.pendingTransfer = null;
    const leadId = fresh.leader || (leaderNode() || {}).id;
    const priorPull = pullStateForNode(leadId);
    const failover = fresh.failover || null;
    const started = await launchOnLeader(Object.assign({ modelId: id }, placement,
      failover ? { failover } : {}), fresh);
    fetchStarted = !!(started && ((started.leader && started.leader.downloading)
      || ((started.workers || []).some((w) => w.downloading))));
    const bad = ((started && started.workers) || [])
      .filter((w) => !w.ok && !w.downloading);
    if (bad.length) {
      throw new Error(bad[0].host + ': ' + (bad[0].detail || 'would not start')
        + (bad.length > 1 ? ' (+' + (bad.length - 1) + ' more)' : ''));
    }
    if (ui.ngramRunFor === id) ui.ngramRun = ui.ngramRunFor = null;
    if (ui.ctxRunFor === id) clearRunCtx();
    const leading = started && started.leader;
    if (leading && leading.downloading) {
      ui.pendingTransfer = {
        nodeId: leadId,
        name: nodeLabel(leadId),
        modelId: id,
        detail: leading.detail || 'Sending the model. It will start when ready.',
        priorError: priorPull.error,
        priorGen: priorPull.gen,
        sawActive: false,
        sawClear: false,
        at: Date.now(),
      };
    }
    if (!fetchStarted && leadId && leadId !== selfId() && !planIncludes(fresh, selfId())) {
      ui.startAsked.set(leadId, { at: Date.now(), modelId: id });
    }
    await refreshControlPlane();
    await refreshTransfers(fetchStarted);
    transfersRefreshed = true;
    reconcilePendingTransfer();
    if (!actionErrorText()) {
      releaseSelectionForRunElsewhere(planIncludes(fresh, selfId()));
    }
  } catch (e) {
    ui.fetchingRun = null;
    ui.pendingTransfer = null;
    setActionError(e.message);
  } finally {
    ui.busyAction = null;
    if (!transfersRefreshed) await refreshTransfers(fetchStarted);
    renderModelPicker();
    renderModels();
    tick();
  }
}

function within(promise, ms, message) {
  let timer = 0;
  return Promise.race([
    promise.finally(() => clearTimeout(timer)),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(message)), ms);
    }),
  ]);
}

async function doStop(runTarget, opts) {
  if (!(opts && opts.keepPendingUpdate)) ui.pendingUpdateLaunch = null;
  ui.busyAction = 'stop';
  setActionError(null);
  renderModelPicker();
  renderModels();
  renderPlanningTab();
  try {
    const run = runTarget || liveRun();
    const targets = run ? run.machines : [];
    for (const m of targets) {
      ui.stopAsked.set(m.id, Date.now());
      ui.startAsked.delete(m.id);
    }
    let firstError = null;
    const stopBody = { by: 'console' };
    if (!targets.length) {
      await postJSON('instance', stopBody, 'DELETE');
    } else {
      for (const m of targets.filter((x) => x.self)) {
        try { await postJSON('instance', stopBody, 'DELETE'); }
        catch (e) { if (!firstError) firstError = e; }
      }
      for (const m of targets.filter((x) => !x.self)) {
        try {
          await within(postJSON('cluster/stop', { host: peerAddress(m) || m.host, port: m.port }),
                        15000, runMachineName(m) + ' did not answer');
        } catch (e) { if (!firstError) firstError = e; }
      }
    }
    await refreshControlPlane();
    if (firstError) throw firstError;
  } catch (e) {
    setActionError(e.message);
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
    tick();
  }
}

function askRemoveBlend(id) {
  ui.removeModel = { id, blend: true, files: [] };
  renderRemoveDialog();
  openDialog($('remove-model-dialog'));
  $('remove-model-cancel').focus();
}

function askRemoveModel(id) {
  const m = ((registry && registry.models) || []).find((e) => e.id === id);
  const files = (m && m.files) || [];
  let mainSeen = false;
  ui.removeModel = {
    id, files,
    picked: files.map((f) => {
      if (!f.removable || mainSeen) return false;
      mainSeen = true;
      return true;
    }),
  };
  renderRemoveDialog();
  openDialog($('remove-model-dialog'));
  $('remove-model-cancel').focus();
}

function renderRemoveDialog() {
  const job = ui.removeModel;
  if (!job) return;
  const title = $('remove-model-title');
  title.textContent = '';
  title.append(job.blend ? 'Remove blend ' : 'Remove ');
  const code = document.createElement('code');
  code.textContent = job.id;
  title.append(code);
  title.append(job.blend ? '?' : ' from the registry');
  const note = $('remove-model-note');
  note.textContent = '';
  if (job.blend) {
    note.textContent = 'This removes the saved setup only. The model and its files stay where they are.';
  } else {
    const b1 = document.createElement('b'); b1.textContent = 'Remove';
    const b2 = document.createElement('b'); b2.textContent = 'Delete';
    note.append(b1, ' takes it out of the registry and keeps every file. ',
                b2, ' also erases the checked files from disk.');
  }
  $('remove-model-files-go').hidden = job.blend;
  $('remove-model-row').textContent = job.blend ? 'Remove blend' : 'Remove';
  $('remove-model-row').classList.toggle('btn-danger', job.blend);
  if (job.blend) {
    $('remove-model-files').hidden = true;
    const busy = ui.busyAction !== null;
    $('remove-model-row').disabled = busy;
    return;
  }
  const own = job.files.filter((f) => f.removable);
  const kept = job.files.filter((f) => !f.removable);
  const box = $('remove-model-files');
  box.hidden = job.files.length === 0;
  const ownBox = $('remove-model-own');
  const keptBox = $('remove-model-kept');
  ownBox.textContent = '';
  keptBox.textContent = '';
  $('remove-model-own-head').hidden = own.length === 0;
  $('remove-model-all-wrap').hidden = own.length < 2;
  $('remove-model-kept-head').hidden = kept.length === 0;
  job.files.forEach((f, i) => {
    const row = f.removable
      ? el('label', 'remove-model-file')
      : el('div', 'remove-model-file kept');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = job.picked[i] === true;
    input.disabled = !f.removable;
    input.setAttribute('aria-label', (f.removable ? 'Delete ' : 'Kept: ') + f.name);
    if (f.removable) {
      input.addEventListener('change', () => { job.picked[i] = input.checked; renderRemoveDialog(); });
      row.append(input);
    } else {
      row.append(input);
    }
    const cell = el('div');
    cell.append(el('div', 'remove-model-name', f.name));
    if (!f.removable && f.why) cell.append(el('div', 'remove-model-why', f.why));
    row.append(cell);
    row.append(el('div', 'remove-model-bytes', fmtBytes(f.bytes)));
    (f.removable ? ownBox : keptBox).append(row);
  });
  const go = $('remove-model-files-go');
  go.hidden = own.length === 0;
  const all = $('remove-model-all');
  all.checked = own.length > 0 && job.picked.every((p, i) => !job.files[i].removable || p);
  all.indeterminate = !all.checked && job.picked.some((p, i) => job.files[i].removable && p);
  const busy = ui.busyAction !== null;
  let freed = 0;
  let any = false;
  job.files.forEach((f, i) => {
    if (f.removable && job.picked[i]) { freed += f.bytes; any = true; }
  });
  go.disabled = busy || !any;
  go.textContent = any ? 'Delete ' + fmtBytes(freed) : 'Delete';
  $('remove-model-row').disabled = busy;
  all.onchange = () => {
    job.files.forEach((f, i) => { if (f.removable) job.picked[i] = all.checked; });
    renderRemoveDialog();
  };
}

function closeRemoveDialog() {
  ui.removeModel = null;
  closeDialog($('remove-model-dialog'));
}

function askPullWeights(job) {
  ui.pullWeights = job;
  const note = $('pull-weights-note');
  note.textContent = '';
  const code = document.createElement('code');
  code.textContent = job.model;
  note.append(code);
  if (job.slice) {
    note.append(job.slicedHere ? '\u2019s missing layers' : '\u2019s layers');
    if (job.bytes) note.append(job.slicedHere ? ' (up to ' + fmtBytes(job.bytes) + ')' : ' (' + fmtBytes(job.bytes) + ')');
    note.append(' are on ' + job.from + '. They will be copied to ' + job.to
      + ' and launch automatically once the transfer is complete.');
  } else {
    if (job.bytes) note.append(' (' + fmtBytes(job.bytes) + ')');
    note.append(' is currently on ' + job.from + '. It will be copied to ' + job.to
      + ' and launch automatically once the transfer is complete.');
  }
  openDialog($('pull-weights-dialog'));
  $('pull-weights-cancel').focus();
}

const UPDATE_PROMPT_KEY = 'ds4-model-update-prompt-v1';
const UPDATE_SNOOZE_FIRST_MS = 3 * 86400 * 1000;
const UPDATE_SNOOZE_NEXT_MS = 7 * 86400 * 1000;

function readUpdatePrefs() {
  try {
    const raw = localStorage.getItem(UPDATE_PROMPT_KEY);
    const parsed = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch (e) {
    return {};
  }
}

function writeUpdatePrefs(map) {
  try {
    localStorage.setItem(UPDATE_PROMPT_KEY, JSON.stringify(map || {}));
  } catch (e) {}
}

function updatePromptKey(modelId, upd) {
  return String(modelId || '') + ':' + String((upd && upd.newFile) || '');
}

function updatePromptSuppressed(modelId, upd) {
  if (!modelId || !upd || !upd.newFile) return false;
  const entry = readUpdatePrefs()[updatePromptKey(modelId, upd)];
  if (!entry || typeof entry !== 'object') return false;
  if (entry.skip === true) return true;
  return typeof entry.until === 'number' && Date.now() < entry.until;
}

function recordUpdateSnooze(modelId, upd) {
  if (!modelId || !upd || !upd.newFile) return;
  const map = readUpdatePrefs();
  const key = updatePromptKey(modelId, upd);
  const prev = map[key] && typeof map[key] === 'object' ? map[key] : {};
  const count = (typeof prev.count === 'number' ? prev.count : 0) + 1;
  const delay = count <= 1 ? UPDATE_SNOOZE_FIRST_MS : UPDATE_SNOOZE_NEXT_MS;
  map[key] = { count, until: Date.now() + delay, skip: false };
  writeUpdatePrefs(map);
}

function recordUpdateSkip(modelId, upd) {
  if (!modelId || !upd || !upd.newFile) return;
  const map = readUpdatePrefs();
  map[updatePromptKey(modelId, upd)] = { skip: true, count: 0, until: 0 };
  writeUpdatePrefs(map);
}

function updateInfoForModel(m) {
  if (!m || m.blend) return null;
  if (m.updateAvailable && typeof m.updateAvailable === 'object') return m.updateAvailable;
  const item = catalogItemForModel(m);
  if (item && item.updateAvailable && typeof item.updateAvailable === 'object') {
    const f = rowFile(m).toLowerCase();
    const cf = String(item.updateAvailable.currentFile || '').toLowerCase();
    if (!f || !cf || f === cf) return item.updateAvailable;
  }
  return null;
}

function openModelUpdateInDownloads(targetId) {
  ui.fetchOpen = true;
  ui.blendsOpen = false;
  ui.addOpen = false;
  ui.modelsSearch = '';
  const search = $('models-search');
  if (search) search.value = '';
  if (ui.tab !== 'models') selectTab('models');
  else renderModels();
  if (targetId) {
    requestAnimationFrame(() => {
      const row = $('models-fetch-list') && $('models-fetch-list').querySelector('.dl-variant[data-variant="' + targetId + '"]');
      if (row && typeof row.scrollIntoView === 'function') row.scrollIntoView({ block: 'center' });
    });
  }
}

function closeModelUpdate() {
  ui.modelUpdate = null;
  closeDialog($('model-update-dialog'));
}

function setCompareValue(elNode, bytes, tag) {
  elNode.replaceChildren();
  const hasBytes = typeof bytes === 'number' && bytes > 0;
  if (hasBytes) {
    elNode.append(document.createTextNode(fmtBytes(bytes)));
    if (tag) elNode.append(el('span', 'model-update-compare-tag', '\u00b7 ' + tag));
  } else if (tag) {
    elNode.append(document.createTextNode(tag));
  }
}

function syncModelUpdateState() {
  const job = ui.modelUpdate;
  if (!job) return;
  const upd = job.upd || {};
  const space = $('model-update-space');
  const opts = $('model-update-opts');
  const keepWrap = $('model-update-keep-wrap');
  const keepBox = $('model-update-keep');
  const skipWrap = $('model-update-skip-wrap');
  const skipBox = $('model-update-skip');
  const later = $('model-update-later');
  const goBtn = $('model-update-go');

  const keepOn = !!(job.showKeepOpt && keepBox && keepBox.checked);
  const skipOn = !keepOn && !!(job.launchAfter && skipBox && skipBox.checked);
  space.className = 'model-update-space';
  let spaceText = '';

  if (!job.isSwitch && job.spaceMode === 'replace_first') {
    space.classList.add('is-warn');
    spaceText = 'Not enough free space to hold both'
      + (upd.freeBytes >= 0 ? ' (' + fmtBytes(upd.freeBytes) + ' free)' : '')
      + '. Updating removes the old file first.';
  } else if (job.clusterUpdate) {
    spaceText = job.dpMode === 'delegate'
      ? 'Downloads to another Mac in your cluster with free space.'
      : 'Splits the download across your Macs with free space.';
  } else if (!job.canUpdate) {
    space.classList.add('is-err');
    const shortBy = Math.max(0, (upd.needBytes || 0) - ((upd.freeBytes || 0) + (upd.currentBytes || 0)));
    spaceText = 'Not enough free disk space to update.'
      + (shortBy > 0 ? ' Free up at least ' + fmtBytes(shortBy) + ' more.' : '');
  }
  space.textContent = spaceText;
  space.hidden = !spaceText;

  keepWrap.hidden = !job.showKeepOpt;
  opts.hidden = !job.showKeepOpt;
  skipWrap.hidden = !job.launchAfter;

  keepBox.disabled = skipOn;
  keepWrap.classList.toggle('is-dim', skipOn);
  skipBox.disabled = keepOn;
  skipWrap.classList.toggle('is-dim', keepOn);

  goBtn.disabled = !job.canUpdate || skipOn;
  later.disabled = !!(job.launchAfter && keepOn);

  later.textContent = job.launchAfter ? 'Launch current' : 'Cancel';
  const primaryOnLater = !!(job.launchAfter && (skipOn || !job.canUpdate));
  goBtn.classList.toggle('btn-primary', !primaryOnLater);
  later.classList.toggle('btn-primary', primaryOnLater);
}

function askModelUpdate(job) {
  ui.modelUpdate = job;
  const upd = job.upd || {};
  const catItem = ((catalog && Array.isArray(catalog.items)) ? catalog.items : []).find((i) => i.id === job.targetId) || null;
  const label = (job.row && entryTitle(job.row).name)
    || (catItem && catItem.packageName)
    || job.targetId || job.id;
  const isSwitch = upd.state === 'switch';
  const mode = upd.spaceMode || 'alongside';
  const nodes = clusterNodes();
  const selfNode = nodes.find((n) => n.self) || null;
  const rawDiskFree = measured(sup && sup.host ? (sup.host.modelsDiskFreeBytes ?? sup.host.diskFreeBytes) : null);
  const diskFloor = measured(sup && sup.host ? sup.host.modelsDiskFloorBytes : null) || 0;
  const usableDiskFree = rawDiskFree !== null ? Math.max(0, rawDiskFree - diskFloor) : null;
  const dp = catItem ? downloadPlacement(catItem, planNodes(), usableDiskFree, selfNode) : null;
  const clusterCanUpdate = !isSwitch && mode === 'insufficient'
    && dp && (dp.mode === 'split' || dp.mode === 'delegate');
  job.isSwitch = isSwitch;
  job.spaceMode = mode;
  job.clusterUpdate = !!clusterCanUpdate;
  job.dpMode = dp ? dp.mode : '';
  job.canUpdate = isSwitch || mode === 'alongside' || mode === 'replace_first' || !!clusterCanUpdate;
  job.showKeepOpt = isSwitch || mode === 'alongside' || !!clusterCanUpdate;

  const title = $('model-update-title');
  const note = $('model-update-note');
  const compare = $('model-update-compare');
  const curEl = $('model-update-cur');
  const newEl = $('model-update-new');
  const newLabel = $('model-update-new-label');
  const keepBox = $('model-update-keep');
  const skipBox = $('model-update-skip');
  const goBtn = $('model-update-go');

  title.textContent = isSwitch ? 'Newer version ready' : 'Newer version available';
  note.textContent = isSwitch
    ? 'A newer version of ' + label + ' is already on this Mac.'
    : 'A newer version of ' + label + ' is available.';

  const arch = job.row && job.row.gguf && job.row.gguf.arch;
  const curBytes = (upd.currentBytes > 0 ? upd.currentBytes : null)
    || measured(job.row && job.row.gguf ? job.row.gguf.fileBytes : null);
  const newBytes = (upd.newBytes > 0 ? upd.newBytes : null)
    || (catItem && catItem.bytes > 0 ? catItem.bytes : null);
  const curTag = fileCheckpointTag(upd.currentFile || (job.row && rowFile(job.row)), arch);
  const newTag = fileCheckpointTag(upd.newFile || (catItem && catItem.file), arch);
  const showCompare = !!(curBytes || curTag) && !!(newBytes || newTag);
  compare.hidden = !showCompare;
  if (showCompare) {
    newLabel.textContent = isSwitch ? 'Ready on disk' : 'Available update';
    setCompareValue(curEl, curBytes, curTag);
    setCompareValue(newEl, newBytes, newTag);
  }

  keepBox.checked = false;
  skipBox.checked = false;

  if (isSwitch) {
    goBtn.textContent = job.launchAfter ? 'Switch & launch' : 'Switch';
  } else if (mode === 'alongside') {
    goBtn.textContent = job.launchAfter ? 'Update & launch' : 'Update';
  } else if (mode === 'replace_first') {
    goBtn.textContent = job.launchAfter ? 'Replace & launch' : 'Replace';
  } else if (clusterCanUpdate) {
    goBtn.textContent = job.launchAfter ? 'Update & launch' : 'Update across Macs';
  } else {
    goBtn.textContent = job.launchAfter ? 'Update & launch' : 'Update';
  }

  syncModelUpdateState();
  openDialog($('model-update-dialog'));
  if (!goBtn.disabled) goBtn.focus();
  else $('model-update-later').focus();
}

async function waitForModelUnload(maxMs) {
  const end = Date.now() + (maxMs || 15000);
  while (Date.now() < end) {
    const sp = await getJSON('supervisor').catch(() => null);
    if (sp) {
      sup = sp;
      if (!thisMachineRunning()) return true;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  return !thisMachineRunning();
}

async function doSwitchUpdate(id, targetId, removeOld) {
  ui.busyAction = 'switch:' + id;
  ui.fetchNote = '';
  setActionError(null);
  renderModels();
  try {
    await postJSON('models/switch', { id, targetId, removeOld: !!removeOld });
    catalog = null;
    catalogPlan = null;
    catalogPlanKey = '';
    scan = null;
    invalidateRegistry();
    await refreshControlPlane();
    return true;
  } catch (e) {
    ui.fetchNote = e.message;
    setActionError(e.message);
    return false;
  } finally {
    ui.busyAction = null;
    invalidateFetch();
    renderModelPicker();
    renderModels();
  }
}

async function confirmModelUpdate() {
  const job = ui.modelUpdate;
  if (!job || $('model-update-go').disabled) return;
  const upd = job.upd || {};
  const keepOld = !!(job.showKeepOpt && $('model-update-keep') && $('model-update-keep').checked);
  const removeOld = !keepOld;
  closeModelUpdate();

  if (upd.state === 'switch') {
    if (thisMachineRunning() && sup && sup.instance && sup.instance.modelId === job.id) {
      await doStop(null, { keepPendingUpdate: true });
      const unloaded = await waitForModelUnload(10000);
      if (!unloaded) {
        setActionError('Could not stop the running model before switching to the newer version.');
        return;
      }
    }
    const ok = await doSwitchUpdate(job.id, job.targetId, removeOld);
    if (ok && job.launchAfter) doRun(job.launchId || job.id, { skipUpdatePrompt: true });
    return;
  }

  const replaceOld = (!job.clusterUpdate && upd.spaceMode === 'replace_first')
    ? 'before'
    : (removeOld ? 'after' : 'keep');

  if (thisMachineRunning()) {
    await doStop(null, { keepPendingUpdate: true });
    const unloaded = await waitForModelUnload(12000);
    if (!unloaded && replaceOld === 'before') {
      ui.pendingUpdateLaunch = null;
      setActionError('Could not stop the running model before replacing the old file.');
      return;
    }
  }
  const ok = await doFetch(job.targetId, { replaceOld, oldFile: upd.currentFile || '' });
  if (ok && job.launchAfter) {
    ui.pendingUpdateLaunch = {
      id: job.launchId || job.id,
      modelId: job.id,
      targetId: job.targetId,
      startedAt: Date.now(),
    };
  } else if (!ok) {
    ui.pendingUpdateLaunch = null;
    if (ui.fetchNote) setActionError(ui.fetchNote);
  }
  renderBanner();
}

function maybeTriggerPendingUpdateLaunch() {
  const pending = ui.pendingUpdateLaunch;
  if (!pending || !dl || dl.active) return;
  if (dl.id === pending.targetId) {
    if (dl.state === 'complete' && dl.registered) {
      ui.pendingUpdateLaunch = null;
      refreshControlPlane().then(() => {
        const row = (registry && Array.isArray(registry.models))
          ? registry.models.find((m) => m.id === pending.id) : null;
        const launchTarget = (pending.targetId && pending.id !== pending.targetId
          && !(row && row.blend && row.blend === pending.targetId))
          ? pending.targetId : pending.id;
        doRun(launchTarget, { skipUpdatePrompt: true, fromPendingUpdate: true });
      });
    } else if (dl.state === 'complete' || dl.state === 'failed'
      || dl.state === 'idle' || dl.stage === 'cancelled') {
      ui.pendingUpdateLaunch = null;
    }
  } else if (dl.state === 'idle'
    && !(Array.isArray(dl.queue) && dl.queue.includes(pending.targetId))
    && Date.now() - pending.startedAt > 10000) {
    ui.pendingUpdateLaunch = null;
  }
}

const WIZARD_STEPS = [['contact', 'Log in'], ['copy', 'Copy this build'], ['install', 'Install'],
  ['key', 'Join the cluster'], ['thunderbolt', 'Set up Thunderbolt'], ['start', 'Start Jucee']];
const wizard = { host: '', name: '', fingerprint: '', timer: null, join: null, hasJucee: false,
  screen: '', wasKeyed: true, user: '' };

function pageIsOwnWindow() {
  const h = location.hostname;
  return h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '[::1]';
}

function codingTerminalBridge() {
  return pageIsOwnWindow() ? window.webkit?.messageHandlers?.juceeTerminal : null;
}

function wireCodingTerminal() {
  const bridge = codingTerminalBridge();
  if (!bridge) return;
  const view = $('view-chat');
  const panel = $('omp-chat');
  const slot = $('omp-chat-terminal');
  const chatLayout = view.querySelector('.chat-layout');
  const menus = ':is(#model-picker, #strategy-menu, #mach-pop, #model-runs-pop, #theme-pop, #plan-ctx-popover):not([hidden])';
  let sent;
  let scheduled = false;
  function place() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      const box = slot.getBoundingClientRect();
      const hidden = view.hidden || !box.width || !box.height || document.querySelector('dialog[open], ' + menus);
      const layout = hidden ? [] : [box.x, box.y, box.width, box.height, window.innerWidth];
      const signature = JSON.stringify(layout);
      if (signature !== sent) {
        sent = signature;
        bridge.postMessage(layout);
      }
    });
  }
  window.juceeTerminalState = (active) => {
    chatLayout.hidden = active;
    panel.hidden = !active;
    place();
  };
  new ResizeObserver(place).observe(slot);
  new MutationObserver(place).observe(document.body, {
    subtree: true, attributes: true, attributeFilter: ['open', 'hidden'],
  });
  window.addEventListener('resize', place);
  document.addEventListener('scroll', place, true);
  bridge.postMessage('connect');
  place();
}

function wizardScreen(screen, o) {
  wizard.screen = screen;
  if (screen !== 'list') stopAddMachinesPoll();
  const dialog = $('add-machines-dialog');
  dialog.dataset.screen = screen;
  $('add-machines-title').textContent = o.title;
  $('add-machines-note').textContent = o.note || '';
  $('add-machines-how').textContent = o.how || '';
  $('add-machines-how').hidden = !o.how;
  wizardWait(null);
  if (screen !== 'list') $('add-machines-list').replaceChildren();
  $('add-machines-login').hidden = screen !== 'login';
  $('add-machines-steps').hidden = !(screen === 'steps' || screen === 'failed');
  const key = $('add-machines-key');
  if (!o.code) { key.textContent = ''; key.classList.remove('is-code'); }
  $('add-machines-after').hidden = !o.after;
  const own = !!(window.juceeAirDrop && pageIsOwnWindow());
  $('add-machines-airdrop').hidden = !(screen === 'list' && own);
  $('add-machines-other').hidden = !(screen === 'list' && (own || o.listed));
  $('add-machines-other').textContent = own
    ? (o.listed ? 'Need Jucee on another Mac?' : 'Mac not listed?')
    : 'Mac not listed? Install Jucee there from jucee.ai, or turn on Remote Login.';
  $('add-machines-back').hidden = !(o.back || (screen === 'list' && !!setup.step));
  const go = $('add-machines-go');
  go.hidden = !o.go;
  go.textContent = o.go || '';
  go.classList.toggle('btn-primary', !!o.go && !o.quiet);
}

function wizardWait(text) {
  $('add-machines-wait').hidden = !text;
  $('add-machines-wait-text').textContent = text || '';
  for (const b of $('add-machines-list').querySelectorAll('button')) b.disabled = !!text;
}

function macGlyph(kind) {
  const g = document.createElement('span');
  g.className = 'add-machines-mac-glyph';
  if (kind && MAC_SHAPES[kind]) {
    const icon = svgEl('svg', { viewBox: '0 0 48 48', 'aria-hidden': 'true' });
    for (const [tag, attrs] of MAC_SHAPES[kind]) icon.append(svgEl(tag, attrs));
    g.append(icon);
  }
  return g;
}

function stopAddMachinesPoll() {
  if (wizard.listTimer) clearTimeout(wizard.listTimer);
  wizard.listTimer = null;
}

function scheduleAddMachinesPoll() {
  stopAddMachinesPoll();
  if (MOCK) return;
  const dialog = $('add-machines-dialog');
  if (!dialog || !dialog.open || wizard.screen !== 'list') return;
  wizard.listTimer = setTimeout(pollAddMachinesList, 3000);
}

async function pollAddMachinesList() {
  wizard.listTimer = null;
  const dialog = $('add-machines-dialog');
  if (!dialog || !dialog.open || wizard.screen !== 'list') return;
  try {
    const c = await getJSON('cluster/candidates');
    if (dialog.open && wizard.screen === 'list') renderAddMachinesList(c, true);
  } catch (err) { }
  scheduleAddMachinesPoll();
}

function renderAddMachinesList(c, quiet) {
  wizard.wasKeyed = !!(c && c.clusterKeyed);
  wizard.user = (c && c.user) || '';
  const lower = (h) => String(h || '').toLowerCase();
  const others = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .filter((p) => p && !p.self && !p.offline && p.probe && p.probe.supervisor
      && typeof p.probe.supervisor.clusterKeyed === 'boolean');
  const remote = new Set(((c && c.remoteLogin) || []).filter((m) => m && m.host).map((m) => lower(m.host)));
  const running = new Set(others.map((p) => lower(p.host)));
  const macs = ((c && c.remoteLogin) || []).filter((m) => m && m.host && !running.has(lower(m.host)));
  const open = others.filter((p) => !p.probe.supervisor.clusterKeyed);
  const shownNames = new Set([
    ...others.map((p) => lower(joinName(p))),
    ...macs.map((m) => lower(m.name)),
  ]);
  const nearby = ((c && c.nearby) || []).filter((m) => m && m.name && !shownNames.has(lower(m.name)));
  const sig = JSON.stringify([
    wizard.wasKeyed,
    open.map((p) => [p.host, joinName(p), remote.has(lower(p.host))]),
    macs.map((m) => [m.host, m.name]),
    nearby.map((m) => [m.host || '', m.name]),
  ]);
  if (quiet && sig === wizard.listSig) return;
  wizard.listSig = sig;
  const actionable = open.length + macs.length;
  const listed = actionable + nearby.length;
  const note = open.length
    ? (wizard.wasKeyed
      ? 'Macs on your network. Secure one to add it to this cluster with your key.'
      : 'Macs on your network. Secure one to lock it to this Mac with a key, or '
        + (setup.step ? 'click Back' : 'close this') + ' to use them on your local network without a key.')
    : macs.length
      ? 'Macs on your network. Install Jucee on one to add it to this cluster.'
      : nearby.length ? 'Install Jucee on your other Macs from jucee.ai or via AirDrop and open it, '
        + 'or turn on Remote Login in System Settings > General > Sharing to install it from here.'
      : 'No Mac to add here yet. Install Jucee on your other Macs from jucee.ai or via AirDrop and open it, '
        + 'or turn on Remote Login in System Settings > General > Sharing to install it from here.';
  $('add-machines-list').replaceChildren();
  wizardScreen('list', { title: 'Add machines', listed, note });
  if (!listed) return;
  const spec = (p) => {
    const sup = p.probe.supervisor;
    const mem = sup.host && sup.host.memoryPhysicalBytes;
    return [(sup.node || {}).chipId, mem ? fmtBytes(mem) : ''].filter(Boolean).join(' · ');
  };
  const group = (title) => {
    const h = document.createElement('div');
    h.className = 'add-machines-group-title';
    h.textContent = title;
    const ul = document.createElement('ul');
    ul.className = 'add-machines-group';
    $('add-machines-list').append(h, ul);
    return ul;
  };
  const row = (ul, o) => {
    const li = document.createElement('li');
    const n = document.createElement('span');
    n.className = 'add-machines-mac-name';
    n.textContent = o.name;
    n.title = o.host || o.name;
    li.append(macGlyph(o.kind), n);
    if (o.detail) {
      const w = document.createElement('span');
      w.className = 'add-machines-mac-what';
      w.textContent = o.detail;
      li.append(w);
    }
    if (o.press) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = o.secondary ? 'btn' : 'btn btn-primary';
      b.textContent = o.press;
      b.addEventListener('click', o.act);
      li.append(b);
    }
    ul.append(li);
  };
  if (open.length) {
    const ul = group('Running Jucee');
    for (const p of open) {
      const name = joinName(p);
      const kind = macKind((p.probe.supervisor.node || {}).productName) || macKind(name);
      const act = remote.has(lower(p.host))
        ? () => { chooseMac({ name, host: p.host, hasJucee: true }); }
        : () => { joinMac(p); };
      row(ul, { name, host: p.host, kind, detail: spec(p), press: 'Secure', act });
    }
  }
  if (macs.length) {
    const ul = group('Without Jucee');
    for (const m of macs) {
      row(ul, { name: m.name, host: m.host, kind: macKind(m.model) || macKind(m.name), detail: m.model || '',
        press: 'Install', act: () => { chooseMac(m); } });
    }
  }
  if (nearby.length) {
    const ul = group('On your network');
    for (const m of nearby) {
      row(ul, { name: m.name, host: m.host || '', kind: macKind(m.model) || macKind(m.name),
        detail: 'Waiting for Jucee to open there, or turn on Remote Login' });
    }
  }
}

async function openAddMachines(invoker) {
  const dialog = $('add-machines-dialog');
  if (!dialog) return;
  if (wizard.timer) clearTimeout(wizard.timer);
  wizard.timer = null;
  stopAddMachinesPoll();
  wizard.listSig = '';
  wizard.host = wizard.name = wizard.fingerprint = '';
  wizard.join = null;
  wizard.hasJucee = false;
  $('add-machines-list').replaceChildren();
  wizardScreen('list', { title: 'Add machines' });
  if (!dialog.open) {
    openDialog(dialog, invoker || null);
    dialog.focus();
  }
  let c = null;
  wizardWait('Looking for Macs on your network…');
  try {
    c = await getJSON(MOCK ? 'cluster-candidates.json' : 'cluster/candidates');
  } catch (err) {
    wizardWait(null);
    $('add-machines-note').textContent = err.message;
    scheduleAddMachinesPoll();
    return;
  }
  wizardWait(null);
  if (wizard.screen !== 'list') return;
  renderAddMachinesList(c, false);
  scheduleAddMachinesPoll();
}

async function chooseMac(m) {
  let k = null;
  wizardWait('Checking ' + m.name + '…');
  try {
    k = await getJSON((MOCK ? 'cluster-hostkey.json?host=' : 'cluster/hostkey?host=') + encodeURIComponent(m.host));
  } catch (err) {
    wizardWait(null);
    $('add-machines-note').textContent = err.message;
    return;
  }
  wizardWait(null);
  wizard.host = m.host;
  wizard.name = m.name;
  wizard.fingerprint = k.fingerprint;
  wizard.hasJucee = !!m.hasJucee;
  wizard.keyLogin = !!k.keyLogin;
  wizard.passwordNeeded = k.passwordNeeded !== false;
  $('add-machines-hostkey').textContent = 'Host key ' + k.fingerprint;
  if (wizard.keyLogin && k.user) $('add-machines-user').value = k.user;
  else if (!$('add-machines-user').value) $('add-machines-user').value = wizard.user;
  showLogin();
}

function showLogin(note) {
  const name = wizard.name;
  const what = wizard.hasJucee
    ? name + ' will share this Mac’s cluster key, so only your Macs can use them.'
    : 'Jucee will be installed on ' + name
      + (wizard.wasKeyed ? ' and share this Mac’s cluster key.' : '.');
  const how = !wizard.keyLogin ? 'Sign in with an administrator account on ' + name + '.'
    : !wizard.passwordNeeded ? 'Signs in with your SSH key. No password needed.'
    : 'Signs in with your SSH key. Enter ' + name + '’s Mac login password once to set up Thunderbolt.';
  wizardScreen('login', {
    title: wizard.hasJucee ? 'Secure ' + name : 'Install on ' + name,
    note: note || what, how,
    back: true, go: wizard.hasJucee ? 'Secure' : 'Install' });
  const askUser = !wizard.keyLogin;
  const askPassword = !wizard.keyLogin || wizard.passwordNeeded;
  $('add-machines-user').closest('label').hidden = !askUser;
  $('add-machines-password').closest('label').hidden = !askPassword;
  $('add-machines-login').classList.toggle('is-single', !askUser && askPassword);
  $('add-machines-login').hidden = !askUser && !askPassword;
  const hkWrap = $('add-machines-hostkey-wrap');
  if (hkWrap) hkWrap.open = false;
  $('add-machines-password').value = '';
  if (askUser && !$('add-machines-user').value) $('add-machines-user').focus();
  else if (askPassword) $('add-machines-password').focus();
}

const joining = { at: 0, open: false, joined: false, refused: false, closed: '' };
async function pollJoin() {
  if (Date.now() - joining.at < 2000) return;
  joining.at = Date.now();
  let j = null;
  try { j = await getJSON(MOCK ? 'cluster-join.json' : 'cluster/join'); } catch (err) { return; }
  const dialog = $('add-machines-dialog');
  if (!dialog) return;
  if (j && j.from && j.code && !joining.refused && joining.closed !== j.code) {
    joining.open = true;
    joining.joined = false;
    showJoinCode(j.code);
    wizardScreen('joining', { title: 'Join ' + j.from + '’s cluster?', code: true,
      note: 'If ' + j.from + '’s screen does not show this code, refuse.', go: 'Refuse', quiet: true });
    if (!dialog.open) {
      openDialog(dialog, null);
      dialog.focus();
    }
  } else if (joining.open && j && j.state === 'joined' && j.from) {
    joining.open = false;
    joining.joined = true;
    wizardScreen('done', { title: 'Joined',
      note: 'This Mac is in ' + j.from + '’s cluster.', go: 'Done' });
  }
  if (!(j && j.from)) { joining.refused = false; joining.closed = ''; }
}

async function refuseJoin() {
  joining.refused = true;
  joining.open = false;
  try { await postJSON('cluster/join/refuse', {}); } catch (err) { }
  closeAddMachines();
}

function showJoinCode(code) {
  const el = $('add-machines-key');
  el.replaceChildren(...[...code].map(ch => {
    const s = document.createElement('span');
    s.className = ch === ' ' ? 'code-gap' : 'code-digit';
    s.textContent = ch;
    return s;
  }));
  el.classList.add('is-code');
}

function joinName(p) {
  const n = (p.probe && p.probe.supervisor && p.probe.supervisor.node) || {};
  return n.friendlyName || p.name || p.host;
}

async function joinMac(p) {
  const name = joinName(p);
  let r = null;
  try {
    r = await postJSON('cluster/invite', { host: p.host, port: String(p.port), name });
  } catch (err) {
    $('add-machines-note').textContent = err.message;
    return;
  }
  const rdma = (p.probe && p.probe.supervisor && p.probe.supervisor.rdma) || null;
  wizard.join = { host: p.host, port: String(p.port), name, rdma };
  wizard.name = name;
  showJoinCode(r.code);
  wizardScreen('code', { title: 'Secure ' + name, code: true,
    note: 'Check that ' + name + '’s screen shows this code.', back: true, go: 'Codes match' });
}

function sendByAirDrop() {
  const h = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.juceeAirDrop;
  if (!h) return;
  h.postMessage('send');
  $('add-machines-note').textContent = 'AirDrop needs nearby Macs with Wi-Fi and Bluetooth on (or download Jucee at jucee.ai). Open Jucee there to join.';
}

function showDone(title, note, after = !wizard.wasKeyed) {
  wizardScreen('done', { title, note, go: 'Done', after });
}

async function confirmJoin() {
  const j = wizard.join;
  $('add-machines-go').hidden = true;
  $('add-machines-back').hidden = true;
  let r = null;
  try {
    r = await postJSON('cluster/invite/confirm', { host: j.host, port: j.port });
  } catch (err) {
    $('add-machines-note').textContent = err.message;
    $('add-machines-go').hidden = false;
    $('add-machines-back').hidden = false;
    return;
  }
  wizard.join = null;
  showDone('Secured', j.name + ' is in this cluster.'
    + (j.rdma && j.rdma.status !== 'enabled' ? ' RDMA over Thunderbolt is off there: ' + RDMA_SWITCH : '')
    + (r && r.unkeyedNote ? ' ' + r.unkeyedNote : ''));
}

async function addMachine() {
  if (joining.open) { refuseJoin(); return; }
  if (wizard.screen === 'done') {
    const finishJoin = joining.joined;
    joining.joined = false;
    closeAddMachines();
    if (finishJoin) finishJoinedSetup();
    return;
  }
  if (wizard.screen === 'failed') { showLogin(); return; }
  if (wizard.screen === 'code' && wizard.join) { confirmJoin(); return; }
  if (wizard.screen !== 'login') return;
  const user = $('add-machines-user').value.trim();
  const password = $('add-machines-password').value;
  $('add-machines-password').value = '';
  $('add-machines-note').textContent = '';
  try {
    await postJSON('cluster/add', { host: wizard.host, user, password, fingerprint: wizard.fingerprint });
  } catch (err) {
    $('add-machines-note').textContent = err.message;
    return;
  }
  wizardScreen('steps', { title: $('add-machines-title').textContent,
    note: 'Adding ' + wizard.name + ' to this cluster.' });
  $('add-machines-steps').replaceChildren();
  pollAddMachine();
}

function addMachinesBack() {
  if (wizard.screen === 'list' && setup.step) { closeAddMachines(); return; }
  if (wizard.screen === 'login' || wizard.screen === 'code') openAddMachines();
}

async function pollAddMachine() {
  wizard.timer = null;
  let s = null;
  try {
    s = await getJSON(MOCK ? 'cluster-add.json' : 'cluster/add');
  } catch (err) {
    $('add-machines-note').textContent = err.message;
    return;
  }
  renderAddSteps(s);
  if (!s.done && $('add-machines-dialog').open) wizard.timer = setTimeout(pollAddMachine, 1000);
}

function renderAddSteps(s) {
  const ol = $('add-machines-steps');
  ol.replaceChildren();
  const finished = s.done && s.ok;
  const label = new Map(WIZARD_STEPS);
  const ids = Array.isArray(s.steps) && s.steps.length ? s.steps : WIZARD_STEPS.map(([id]) => id);
  const at = ids.indexOf(s.step);
  ids.forEach((id, i) => {
    const li = document.createElement('li');
    li.textContent = label.get(id) || id;
    li.dataset.state = finished || i < at ? 'done' : i === at ? (s.done ? 'failed' : 'now') : 'later';
    ol.append(li);
  });
  const name = wizard.name || s.host;
  const title = $('add-machines-title').textContent;
  if (finished) showDone(wizard.hasJucee ? 'Secured' : 'Installed', name + ' is in this cluster.'
    + (s.thunderbolt ? ' ' + s.thunderbolt : '')
    + (s.unkeyedNote ? ' ' + s.unkeyedNote : ''), !wizard.wasKeyed && wizard.hasJucee);
  else if (s.done) wizardScreen('failed', { title, note: s.said || 'The add stopped.', go: 'Try again' });
  else $('add-machines-note').textContent = s.said || ('Adding ' + name + ' to this cluster.');
}

function closeAddMachines() {
  const dialog = $('add-machines-dialog');
  if (!dialog || !dialog.open) return;
  addMachinesClosed();
  closeDialog(dialog);
}

function addMachinesClosed() {
  if (joining.open) { joining.open = false; joining.closed = $('add-machines-key').textContent; }
  const finishJoin = joining.joined;
  joining.joined = false;
  if (wizard.timer) clearTimeout(wizard.timer);
  wizard.timer = null;
  stopAddMachinesPoll();
  wizard.listSig = '';
  wizard.screen = '';
  $('add-machines-password').value = '';
  if (finishJoin) finishJoinedSetup();
}

const setup = { step: '', pick: null, pickError: '', choice: null, launched: false, launchError: '', tbAsked: false,
  fetchSent: false, tb: null, tbSetUp: new Map(), launching: false, launchedIds: [], pickAsked: 0, sig: '',
  windowOpen: false };
const SETUP_TB_COUNTED_MS = 3 * 60 * 1000;
const SETUP_THUNDERBOLT_POINTS = ['Each Thunderbolt port gets its own address', 'Thunderbolt Bridge turns off',
  'Wi‑Fi and Ethernet stay as they are'];

function setupWindowBridge() {
  return pageIsOwnWindow() && window.juceeSetupWindow ? window.webkit?.messageHandlers?.juceeSetup : null;
}

function setSetupWindow(open) {
  const bridge = setupWindowBridge();
  const want = !!(open && bridge);
  document.documentElement.classList.toggle('in-setup', !!open);
  document.documentElement.classList.toggle('in-setup-window', want);
  document.body.classList.toggle('in-setup-window', want);
  if (want === setup.windowOpen) return;
  setup.windowOpen = want;
  if (bridge) bridge.postMessage(want ? 'open' : 'close');
}

function setupSteps() {
  const steps = ['welcome', 'mac'];
  if (window.juceeThunderbolt && pageIsOwnWindow()) steps.push('thunderbolt');
  return steps.concat(['macs', 'model', 'download', 'ready']);
}

function openSetup(invoker, autoOpened) {
  const dialog = $('setup-dialog');
  if (!dialog || document.body.classList.contains('locked')) return;
  if ($('add-machines-dialog')?.open) closeAddMachines();
  setup.autoOpened = !!autoOpened;
  setup.icloudFinish = false;
  setup.pick = null;
  setup.pickError = '';
  setup.choice = null;
  setup.launched = false;
  setup.tbAsked = false;
  if (!(setup.tb && setup.tb.status && !setup.tb.status.done)) setup.tb = null;
  setup.launching = false;
  setup.launchedIds = [];
  setup.step = 'welcome';
  document.body.classList.add('in-setup');
  setSetupWindow(true);
  try {
    const here = new URL(location.href);
    if (here.searchParams.has('setup')) {
      here.searchParams.delete('setup');
      history.replaceState(null, '', here);
    }
  } catch (e) { }
  if (!dialog.open) {
    openDialog(dialog, invoker || null);
    dialog.focus();
  }
  renderSetup();
}

function closeSetup() {
  setup.step = '';
  setup.icloudFinish = false;
  closeDialog($('setup-dialog'));
  document.body.classList.remove('in-setup');
  setSetupWindow(false);
}

function setupGo(step) {
  const from = setup.step;
  setup.step = step;
  if (step === 'model' && from !== 'model') setupLoadPick();
  renderSetup();
}

function setupMove(by) {
  const steps = setupSteps();
  const at = steps.indexOf(setup.step);
  const next = steps[Math.max(0, Math.min(steps.length - 1, at + by))];
  if (next === 'download' && by < 0) { setupGo('model'); return; }
  setupGo(next);
}

async function setupLoadPick() {
  const asked = ++setup.pickAsked;
  setup.pick = null;
  setup.pickError = '';
  setup.selectedId = '';
  let pick = null, error = '';
  try {
    pick = await getJSON(MOCK ? 'setup-pick.json' : 'setup/pick');
  } catch (e) {
    error = e.message;
  }
  if (asked !== setup.pickAsked) return;
  setup.pick = pick;
  setup.pickError = error;
  if (setup.step === 'model') renderSetup();
}

function setupButton(foot, label, act, kind) {
  const b = el('button', kind === 'primary' ? 'btn btn-primary' : kind === 'left' ? 'btn setup-left' : 'btn', label);
  b.type = 'button';
  b.addEventListener('click', act);
  foot.append(b);
  return b;
}

function setupHead(body, title, note) {
  const h = el('h2', 'setup-title', title);
  h.id = 'setup-title';
  body.append(h);
  if (note) body.append(el('p', 'setup-note', note));
}

function setupWait(body, text) {
  const w = el('div', 'setup-wait');
  w.setAttribute('role', 'status');
  w.append(waitMark('setup-wait-mark'), el('span', '', text));
  body.append(w);
}

function setupNav(foot, next) {
  setupButton(foot, 'Back', () => { setupMove(-1); });
  setupButton(foot, next || 'Continue', () => { setupMove(1); }, 'primary');
}

function setupMacs() {
  const out = [];
  const n = (sup && sup.node) || {};
  const h = (sup && sup.host) || {};
  out.push({ self: true, name: n.friendlyName || 'This Mac', product: n.productName, chip: n.chipId,
    mem: h.memoryPhysicalBytes, rdma: sup && sup.rdma, os: n.osVersion, tb: sup && sup.thunderbolt,
    localNetBlocked: !!(sup && sup.localNetworkBlocked),
    firewallBlocked: !!(sup && sup.firewallBlocked),
    firewallEnginePath: sup && sup.firewallEnginePath });
  const seen = new Set([selfId()]);
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (!p || p.self || p.offline || p.member === false || !p.probe || !p.probe.answered || !p.probe.supervisor) continue;
    if (p.nodeId && seen.has(p.nodeId)) continue;
    if (p.nodeId) seen.add(p.nodeId);
    const ps = p.probe.supervisor;
    out.push({ self: false, name: joinName(p), host: p.host, product: (ps.node || {}).productName,
      chip: (ps.node || {}).chipId, mem: (ps.host || {}).memoryPhysicalBytes, rdma: ps.rdma,
      os: (ps.node || {}).osVersion, tb: ps.thunderbolt, localNetBlocked: !!ps.localNetworkBlocked,
      firewallBlocked: !!ps.firewallBlocked,
      firewallEnginePath: ps.firewallEnginePath });
  }
  return out;
}

function canOpenLocalNetHere() {
  const s = window.juceeSystemSettings;
  return !!s && (s === true || s.localNetwork !== false) && pageIsOwnWindow();
}

function canFixFirewallHere() {
  const s = window.juceeSystemSettings;
  return !!s && (s === true || !!s.firewall) && pageIsOwnWindow();
}

function setupMacRow(m) {
  const li = el('li', 'setup-mac');
  li.append(macGlyph(macKind(m.product) || macKind(m.name)));
  const who = el('span', 'setup-mac-who');
  const head = el('span', 'setup-mac-head');
  head.append(el('span', 'setup-mac-name', m.self ? m.name + ' (this Mac)' : m.name));
  const what = [m.chip, measured(m.mem) !== null ? fmtBytes(m.mem) + ' memory' : ''].filter(Boolean).join(' · ');
  if (what) head.append(el('span', 'setup-mac-what', what));
  who.append(head);
  const flags = el('span', 'setup-mac-flags');
  const addFlag = (node) => {
    if (flags.childNodes.length) flags.append(el('span', 'setup-mac-sep', '·'));
    flags.append(node);
  };
  if (m.tb && typeof m.tb.ready === 'boolean') {
    const localTb = m.self && window.juceeThunderbolt
      && window.juceeThunderbolt.checked !== false && window.juceeThunderbolt.needed === false;
    const ready = m.tb.ready || setupTbCounted(m.host) || !!localTb;
    const tb = el('span', 'setup-mac-ready', ready ? 'Thunderbolt set up' : 'Thunderbolt not set up');
    tb.dataset.on = String(ready);
    addFlag(tb);
  }
  if (m.rdma && m.rdma.status) {
    const ready = el('span', 'setup-mac-ready');
    ready.dataset.on = String(m.rdma.status === 'enabled');
    ready.append('RDMA ', rdmaValue(m.rdma, { self: m.self, os: m.os, label: m.name }));
    addFlag(ready);
  }
  if (flags.childNodes.length) who.append(flags);
  if (m.localNetBlocked) {
    const canOpen = m.self && canOpenLocalNetHere();
    const ln = el('span', 'setup-mac-ready', canOpen
      ? 'Allow Local Network access on ' + m.name
      : 'Allow Local Network access on ' + m.name + ' (System Settings > Privacy & Security > Local Network)');
    ln.dataset.on = 'false';
    who.append(ln);
    if (canOpen) {
      const btn = el('button', 'btn', 'Open Settings');
      btn.type = 'button';
      btn.addEventListener('click', () => sendSystemSettings('localNetwork'));
      who.append(btn);
    }
  }
  if (m.firewallBlocked) {
    const canFix = m.self && canFixFirewallHere();
    const fw = el('span', 'setup-mac-ready', canFix
      ? 'Allow incoming connections for jucee-engine on ' + m.name
      : 'Allow incoming connections for jucee-engine on ' + m.name
        + ' (open Jucee there and click Allow in Firewall, or click Allow when macOS prompts)');
    fw.dataset.on = 'false';
    who.append(fw);
    if (canFix) {
      const btn = el('button', 'btn', 'Allow in Firewall');
      btn.type = 'button';
      btn.addEventListener('click', () => sendSystemSettings('firewall'));
      who.append(btn);
    }
  }
  li.append(who);
  return li;
}

function setupTbPending() {
  return setupMacs().filter((m) => !m.self && m.host && m.tb && m.tb.ready === false && !setupTbCounted(m.host));
}

function setupTbCounted(host) {
  const at = host ? setup.tbSetUp.get(host) : 0;
  return !!at && Date.now() - at < SETUP_TB_COUNTED_MS;
}

async function setupTbStart(macs) {
  if (setup.tb && setup.tb.status && !setup.tb.status.done) { setupGo('tball'); return; }
  const t = { macs: macs.map((m) => ({ name: m.name, host: m.host, print: '', changed: false, error: '' })),
    user: '', error: '', loading: true, sending: false, status: null };
  setup.tb = t;
  setupGo('tball');
  try {
    const c = await getJSON(MOCK ? 'cluster-candidates.json' : 'cluster/candidates');
    t.user = (c && c.user) || '';
  } catch (e) { }
  for (const m of t.macs) {
    try {
      const k = await getJSON((MOCK ? 'cluster-hostkey.json?host=' : 'cluster/hostkey?host=') + encodeURIComponent(m.host));
      m.print = (k && k.fingerprint) || '';
      m.changed = !!(k && k.changed);
    } catch (e) {
      m.error = e.message;
    }
  }
  t.loading = false;
  if (setup.tb === t && setup.step === 'tball') renderSetup();
}

async function setupTbGo() {
  const t = setup.tb;
  if (!t || t.sending || t.status) return;
  const ready = t.macs.filter((m) => m.print);
  if (!ready.length) return;
  const user = $('setup-tb-user').value.trim();
  const password = $('setup-tb-password').value;
  $('setup-tb-password').value = '';
  t.user = user;
  t.error = '';
  t.sending = true;
  renderSetup();
  try {
    t.status = await postJSON('cluster/thunderbolt', { user, password,
      macs: ready.map((m) => ({ host: m.host, name: m.name, fingerprint: m.print })) });
  } catch (e) {
    t.error = e.message;
  }
  t.sending = false;
  renderSetup();
  if (t.status) setupTbPoll(t);
}

async function setupTbPoll(t) {
  if (setup.tb !== t) return;
  try {
    t.status = await getJSON('cluster/thunderbolt');
    t.error = '';
  } catch (e) {
    t.error = e.message;
  }
  if (t.status && t.status.done) {
    for (const m of t.status.macs || []) if (m.state === 'done') setup.tbSetUp.set(m.host, Date.now());
  }
  if (setup.step === 'tball') renderSetup();
  if (!t.status || !t.status.done) setTimeout(() => { setupTbPoll(t); }, 1000);
}

const SETUP_TB_MARKS = { done: 'done', now: 'now', later: 'later', login: 'failed', failed: 'failed' };

function setupThunderboltAll(body, foot) {
  const t = setup.tb;
  if (!t) { setupGo('macs'); return; }
  if (t.status) {
    const done = !!t.status.done;
    setupHead(body, done ? 'Thunderbolt on your Macs' : 'Setting up Thunderbolt');
    const list = el('ol', 'add-machines-steps setup-tb-steps');
    for (const m of t.status.macs || []) {
      const li = el('li');
      li.dataset.state = SETUP_TB_MARKS[m.state] || 'later';
      const words = el('span', '', m.name + (m.state === 'done' ? ' is set up' : m.state === 'now' ? '…' : ''));
      if (m.said) words.append(el('span', 'setup-tb-said', m.said));
      li.append(words);
      if (done && (m.state === 'login' || m.state === 'failed')) {
        const mac = t.macs.find((x) => x.host === m.host) || { name: m.name, host: m.host };
        setupButton(li, 'Sign in to ' + m.name, () => { setupTbStart([mac]); });
      }
      list.append(li);
    }
    body.append(list);
    if (t.error) body.append(el('p', 'setup-small setup-err', t.error));
    if (done) setupButton(foot, 'Done', () => { setup.tb = null; setupGo('macs'); }, 'primary');
    else setupButton(foot, 'Back', () => { setupGo('macs'); });
    return;
  }
  if (t.loading) {
    setupHead(body, t.macs.length === 1 ? 'Set up Thunderbolt on ' + t.macs[0].name : 'Set up Thunderbolt on your Macs');
    setupWait(body, 'Reading each Mac\u2019s host key\u2026');
    setupButton(foot, 'Cancel', () => { setup.tb = null; setupGo('macs'); });
    return;
  }
  const liveByHost = new Map(setupMacs().filter((x) => !x.self && x.host).map((x) => [x.host, x]));
  const stillPending = t.macs.filter((m) => {
    const live = liveByHost.get(m.host);
    return !(live && live.tb && live.tb.ready === true);
  });
  if (!stillPending.length) {
    setupHead(body, 'Thunderbolt is set up',
      (t.macs.length === 1 ? t.macs[0].name + ' is' : 'Your Macs are')
      + ' ready to share models over Thunderbolt.');
    setupButton(foot, 'Done', () => { setup.tb = null; setupGo('macs'); }, 'primary');
    return;
  }
  const anyReady = t.macs.some((m) => m.print);
  setupHead(body, t.macs.length === 1 ? 'Set up Thunderbolt on ' + t.macs[0].name : 'Set up Thunderbolt on your Macs',
    anyReady
      ? 'Sign in once with an administrator account on ' + (t.macs.length === 1 ? 'that Mac' : 'these Macs')
        + '. Jucee uses it for each Mac below while this runs, then forgets it.'
      : 'This Mac cannot reach ' + (t.macs.length === 1 ? t.macs[0].name : 'these Macs')
        + ' over Remote Login. Open the Jucee menu bar icon on '
        + (t.macs.length === 1 ? 'that Mac' : 'each Mac')
        + ' and click Set Up Thunderbolt, or turn on Remote Login in System Settings > General > Sharing and try again.');
  const list = el('ul', 'setup-macs');
  for (const m of t.macs) {
    const li = el('li', 'setup-mac');
    const who = el('span', 'setup-mac-who');
    who.append(el('span', 'setup-mac-name', m.name));
    if (m.print) who.append(el('span', 'setup-mac-print', m.print));
    if (m.changed) {
      who.append(el('span', 'setup-mac-ready setup-mac-changed',
        'Its host key changed since this Mac last signed in there.'));
    }
    if (m.error) {
      who.append(el('span', 'setup-mac-ready setup-mac-changed',
        m.error + (anyReady ? ' It is left out.' : '')));
    }
    li.append(who);
    list.append(li);
  }
  body.append(list);
  if (!anyReady) {
    setupButton(foot, 'Back', () => { setup.tb = null; setupGo('macs'); });
    setupButton(foot, 'Try again', () => { setupTbStart(t.macs); }, 'primary');
    return;
  }
  const form = el('form', 'add-machines-login setup-tb-login');
  const field = (label, id, type, value, auto) => {
    const l = el('label', '', label + ' ');
    const input = el('input');
    input.type = type;
    input.id = id;
    input.autocomplete = auto;
    input.spellcheck = false;
    if (value) input.value = value;
    l.append(input);
    form.append(l);
  };
  field('Login', 'setup-tb-user', 'text', t.user, 'username');
  field('Password', 'setup-tb-password', 'password', '', 'current-password');
  form.addEventListener('submit', (e) => { e.preventDefault(); setupTbGo(); });
  body.append(form);
  if (t.error) body.append(el('p', 'setup-small setup-err', t.error));
  setupButton(foot, 'Cancel', () => { setup.tb = null; setupGo('macs'); });
  const go = setupButton(foot, 'Set up', () => { setupTbGo(); }, 'primary');
  go.disabled = t.sending || !anyReady;
}

const PACKAGE_TIERS = {
  'ds41f-mxfp4': 'pure',
  'hy4-flash-q8': 'pure',
  'ergo-mxfp4': 'pure',
  'mistral5-mxfp4': 'pure',
  'glm53-q4': 'fresh',
  'qwen38-q4k': 'fresh',
  'hy4-flash-q4km': 'fresh',
  'muse-spark-mxfp4': 'fresh',
  'ergo-iq2-mxfp4': 'fresh',
  'ds41f-q2': 'squeezed',
  'glm53-q2': 'squeezed',
  'qwen38-q2': 'squeezed',
  'muse-spark-iq2xxs': 'squeezed',
  'ergo-q2': 'squeezed',
};

const TIER_META = {
  pure: { key: 'pure', name: 'Pure', sub: 'Full strength', shortSub: 'Full' },
  fresh: { key: 'fresh', name: 'Fresh', sub: 'Balanced', shortSub: 'Balanced' },
  squeezed: { key: 'squeezed', name: 'Squeezed', sub: 'Compact', shortSub: 'Compact' },
};

function catalogItemForId(id) {
  if (!id) return null;
  const low = String(id).toLowerCase();
  const items = (catalog && Array.isArray(catalog.items)) ? catalog.items : [];
  const byId = items.find((i) => i.runnable !== false && i.id && String(i.id).toLowerCase() === low);
  if (byId) return byId;
  const stem = low.replace(/\.gguf$/, '');
  return items.find((i) => i.runnable !== false && i.path
    && baseName(i.path).replace(/\.gguf$/i, '').toLowerCase() === stem) || null;
}

function catalogItemForModel(m) {
  if (!m || m.blend) return null;
  const items = (catalog && Array.isArray(catalog.items)) ? catalog.items : [];
  if (m.updateAvailable && m.updateAvailable.targetId) {
    const byUpd = items.find((i) => i.runnable !== false && i.id === m.updateAvailable.targetId);
    if (byUpd) return byUpd;
  }
  if (m.id) {
    const byId = items.find((i) => i.runnable !== false && i.id === m.id);
    if (byId) return byId;
  }
  const file = rowFile(m).toLowerCase();
  if (file) {
    const byPath = items.find((i) => i.runnable !== false && i.path && baseName(i.path).toLowerCase() === file);
    if (byPath) return byPath;
  }
  return null;
}

function tierForModel(m) {
  if (!m || m.blend || modelKind(m) !== 'chat') return null;
  const item = catalogItemForModel(m);
  const catTier = item && tierForPackage(item);
  if (catTier) return catTier;
  if (m.id && PACKAGE_TIERS[m.id]) return TIER_META[PACKAGE_TIERS[m.id]];
  return null;
}

function tierForPackage(item) {
  if (!item) return null;
  const id = typeof item === 'string' ? item : item.id;
  if (id && PACKAGE_TIERS[id]) return TIER_META[PACKAGE_TIERS[id]];
  const q = typeof item === 'object' ? item.quant : '';
  if (!q) return null;
  const s = String(q).toUpperCase();
  if (/Q8|FP8|BF16|F16/.test(s)) return TIER_META.pure;
  if (/Q4|MXFP4|FP4|IQ4|Q5|Q6/.test(s)) return TIER_META.fresh;
  if (/Q2|IQ2|Q3|IQ3|Q1|IQ1/.test(s)) return TIER_META.squeezed;
  return null;
}

function tierIconSvg(key) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('aria-hidden', 'true');
  const add = (tag, attrs) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    svg.append(n);
  };
  if (key === 'pure') {
    add('path', {
      d: 'M18.3 5.7c1.2-.5 2.4.7 1.9 1.9-.3.7-.3 1.4-.1 2.2.7 2.8-.2 6.2-2.6 8.6-2.4 2.4-5.8 3.3-8.6 2.6-.8-.2-1.5-.2-2.2.1-1.2.5-2.4-.7-1.9-1.9.3-.7.3-1.4.1-2.2-.7-2.8.2-6.2 2.6-8.6 2.4-2.4 5.8-3.3 8.6-2.6.8.2 1.5.2 2.2-.1Z',
      fill: 'currentColor', 'fill-opacity': '0.26', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linejoin': 'round',
    });
    add('path', { d: 'M8.6 10.6c1-1.3 2.4-2.2 4-2.6', stroke: 'currentColor', 'stroke-width': '1.75', 'stroke-linecap': 'round' });
    add('circle', { cx: '15.2', cy: '14.2', r: '0.85', fill: 'currentColor' });
    add('circle', { cx: '13.2', cy: '16.0', r: '0.75', fill: 'currentColor', 'fill-opacity': '0.8' });
    add('circle', { cx: '15.6', cy: '16.4', r: '0.65', fill: 'currentColor', 'fill-opacity': '0.6' });
  } else if (key === 'fresh') {
    add('circle', { cx: '12', cy: '12', r: '9.2', fill: 'currentColor', 'fill-opacity': '0.16', stroke: 'currentColor', 'stroke-width': '1.8' });
    add('circle', { cx: '12', cy: '12', r: '6.6', fill: 'currentColor', 'fill-opacity': '0.22' });
    add('path', {
      d: 'M12 4.6v14.8M4.6 12h14.8M6.8 6.8l10.4 10.4M17.2 6.8L6.8 17.2',
      stroke: 'currentColor', 'stroke-width': '1.45', 'stroke-linecap': 'round',
    });
    add('circle', { cx: '12', cy: '12', r: '1.5', fill: 'currentColor' });
  } else if (key === 'squeezed') {
    add('path', {
      d: 'M2.5 14.5A9 9 0 0 1 20.5 14.5Z',
      fill: 'currentColor', 'fill-opacity': '0.16', stroke: 'currentColor', 'stroke-width': '1.75', 'stroke-linejoin': 'round',
    });
    add('path', { d: 'M5.2 12.7A6.5 6.5 0 0 1 7.6 8.8L10.3 12.7Z', fill: 'currentColor', 'fill-opacity': '0.55' });
    add('path', { d: 'M9.1 8.1A6.5 6.5 0 0 1 13.6 8.1L11.5 12.2Z', fill: 'currentColor', 'fill-opacity': '0.55' });
    add('path', { d: 'M16.5 10.6c-.4 2.5-3.4 5.2-3.4 7.3a3.4 3.4 0 0 0 6.8 0c0-2.1-3-4.8-3.4-7.3Z', fill: 'currentColor' });
  } else if (key === 'local') {
    add('rect', {
      x: '4.5', y: '4.5', width: '15', height: '15', rx: '3',
      fill: 'currentColor', 'fill-opacity': '0.1', stroke: 'currentColor', 'stroke-width': '1.7',
    });
    add('path', { d: 'M9 12h6', stroke: 'currentColor', 'stroke-width': '1.7', 'stroke-linecap': 'round' });
  }
  return svg;
}

function tierIconDataUri(key, color) {
  const svg = tierIconSvg(key);
  svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  svg.setAttribute('width', '48');
  svg.setAttribute('height', '48');
  const html = svg.outerHTML.replace(/currentColor/g, color);
  return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(html);
}

function blendMarkSvg() {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'picker-blend-mark');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('aria-hidden', 'true');
  for (const cx of ['9.2', '14.8']) {
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', cx);
    c.setAttribute('cy', '12');
    c.setAttribute('r', '5.5');
    svg.append(c);
  }
  return svg;
}

function blendMarkEl() {
  const wrap = el('span', 'picker-blend-wrap');
  wrap.title = 'Blend';
  wrap.append(blendMarkSvg(), el('span', 'sr-only', 'Blend'));
  return wrap;
}

function populateTierStrip(node, info, opts) {
  const compact = !!(opts && opts.compact);
  const inline = !!(opts && opts.inline);
  const iconOnly = !!(opts && opts.iconOnly);
  const noSub = !!(opts && opts.noSub);
  const isBlend = !!(opts && opts.blend);
  const key = info ? info.key : 'local';
  clear(node);
  node.dataset.tier = key;
  if (isBlend) node.dataset.blend = '1';
  else delete node.dataset.blend;
  node.append(tierIconSvg(key));
  if (!iconOnly) {
    node.append(el('span', 'tier-strip-name', info ? info.name : (isBlend ? 'Blend' : 'Local')));
    if (info && !inline && !noSub) {
      node.append(el('span', 'tier-strip-sub', isBlend ? 'Blend' : (compact ? info.shortSub : info.sub)));
    }
  }
  node.title = isBlend
    ? (info ? info.name + ' \u00b7 Blend' : 'Blend')
    : (info ? (info.name + ' \u00b7 ' + info.sub) : 'Local model');
}

function setupTierCol(item) {
  const info = tierForPackage(item);
  const col = el('span', 'setup-tier-col');
  if (info) {
    col.dataset.tier = info.key;
    col.append(tierIconSvg(info.key), el('span', 'setup-tier-name', info.name), el('span', 'setup-tier-sub', info.sub));
  }
  return col;
}

function setupCandidateName(c) {
  const info = tierForPackage(c);
  return c.packageName + (info ? ' \u00b7 ' + info.name : '');
}

function setupWelcome(body) {
  const box = el('div', 'setup-welcome');
  const jelly = waitMark('setup-jelly');
  const h = el('h2', 'setup-title setup-hello');
  h.id = 'setup-title';
  h.append('Welcome to ');
  const word = el('span', 'setup-word', 'jucee');
  word.append(el('span', 'setup-dot', '.'));
  h.append(word);
  const others = setupMacs().filter((m) => !m.self);
  const needsTb = localThunderboltNeedsSetup();
  const actions = el('div', 'setup-welcome-actions');
  if (others.length) {
    const skip = el('button', 'btn', needsTb ? 'Set up Thunderbolt' : 'Open Jucee');
    skip.type = 'button';
    skip.addEventListener('click', () => { finishJoinedSetup(); });
    actions.append(skip);
  }
  const go = el('button', 'btn btn-primary', 'Get started');
  go.type = 'button';
  go.addEventListener('click', () => { setupMove(1); });
  actions.append(go);
  box.append(jelly, h, el('p', 'setup-note', 'Run large models on your Macs, one or many, from one address.'));
  if (others.length) {
    const who = others.length === 1 ? others[0].name : others.length + ' Macs';
    box.append(el('p', 'setup-small',
      who + ' ' + (others.length === 1 ? 'is' : 'are')
      + ' already running Jucee on your network. Leave this open to secure from there, or '
      + (needsTb ? 'set up Thunderbolt here and skip the rest.' : 'open Jucee now.')));
  }
  box.append(actions);
  body.append(box);
}

function setupThisMac(body, foot) {
  const n = (sup && sup.node) || {};
  const h = (sup && sup.host) || {};
  setupHead(body, n.friendlyName || 'This Mac',
    [n.productName || n.chipId, measured(h.memoryPhysicalBytes) !== null ? fmtBytes(h.memoryPhysicalBytes) + ' memory' : '']
      .filter(Boolean).join(' · '));
  const rows = el('dl', 'setup-rows');
  const row = (k, v) => {
    const dd = el('dd');
    if (typeof v === 'string') dd.textContent = v; else dd.append(v);
    rows.append(el('dt', '', k), dd);
  };
  if (n.osVersion) row('macOS', n.osVersion);
  if (measured(h.modelsDiskFreeBytes) !== null) row('Free disk for models', fmtBytes(h.modelsDiskFreeBytes));
  else if (measured(h.diskFreeBytes) !== null) row('Free disk', fmtBytes(h.diskFreeBytes));
  if (sup && sup.rdma && sup.rdma.status) {
    row('RDMA over Thunderbolt', rdmaValue(sup.rdma, { self: true, os: n.osVersion, label: n.friendlyName }));
  }
  body.append(rows);
  setupNav(foot);
}

function setupThunderbolt(body, foot) {
  const tb = window.juceeThunderbolt || {};
  const points = el('ul', 'setup-points');
  for (const t of SETUP_THUNDERBOLT_POINTS) points.append(el('li', '', t));
  if (tb.checked === false) {
    setupHead(body, 'Connect Macs over Thunderbolt', 'Checking this Mac\u2019s Thunderbolt ports.');
    setupWait(body, 'Checking Thunderbolt\u2026');
    if (setup.icloudFinish) setupButton(foot, 'Not now', () => { closeSetup(); }, 'left');
    else setupButton(foot, 'Back', () => { setupMove(-1); });
    return;
  }
  if (tb.needed === false) {
    if (setup.icloudFinish) {
      const others = setupMacs().filter((m) => !m.self);
      const from = others.length === 1 ? others[0].name : 'your other Mac';
      setupHead(body, 'This Mac is ready',
        'Thunderbolt is set up. Continue setup on ' + from + ', or open Jucee here.');
      body.append(points);
      setupButton(foot, 'Open Jucee', () => { closeSetup(); }, 'primary');
    } else {
      setupHead(body, 'Thunderbolt is set up', 'This Mac shares a model with your other Macs over Thunderbolt.');
      body.append(points);
      setupNav(foot);
    }
    return;
  }
  if (setup.tbAsked || tb.applying) {
    setupHead(body, 'Connect Macs over Thunderbolt', 'macOS asks for your password.');
    setupWait(body, 'Setting up Thunderbolt…');
    return;
  }
  setupHead(body, 'Connect Macs over Thunderbolt', 'Lets your Macs share one model.');
  body.append(points, el('p', 'setup-small', 'Asks for your password once.'));
  if (tb.error) body.append(el('p', 'setup-small setup-err', tb.error));
  if (setup.icloudFinish) {
    setupButton(foot, 'Not now', () => { closeSetup(); }, 'left');
  } else {
    setupButton(foot, 'Not now', () => { setupMove(1); }, 'left');
    setupButton(foot, 'Back', () => { setupMove(-1); });
  }
  setupButton(foot, 'Set up', () => {
    const bridge = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.juceeThunderbolt;
    if (!bridge) return;
    setup.tbAsked = true;
    bridge.postMessage('setup');
    renderSetup();
  }, 'primary');
}

function sendSystemSettings(action) {
  const bridge = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.juceeSystemSettings;
  if (bridge && typeof bridge.postMessage === 'function') bridge.postMessage(action);
}

window.juceeThunderboltChanged = (state) => {
  const next = (state && typeof state === 'object')
    ? { needed: !!state.needed, checked: state.checked !== false, applying: !!state.applying,
        error: typeof state.error === 'string' ? state.error : '' }
    : { needed: !!state, checked: true, applying: false, error: '' };
  window.juceeThunderbolt = next;
  if (!next.applying) setup.tbAsked = false;
  if (setup.step === 'thunderbolt' || setup.step === 'macs') renderSetup();
};

const SETUP_ACCOUNT_WORDS = {
  same: 'iCloud on \u00b7 your Macs join on their own',
  mine: 'iCloud on \u00b7 your Macs join on their own',
  none: 'iCloud on \u00b7 Macs on your Apple Account join on their own',
  other: 'This Mac is in another cluster than the one your Apple Account holds',
};

function setupAccountRow(acct) {
  const available = acct.status === 'available';
  const words = available ? SETUP_ACCOUNT_WORDS[acct.cluster] || SETUP_ACCOUNT_WORDS.none
    : acct.status === 'noAccount' ? 'Sign in to iCloud in System Settings for your Macs to join on their own'
      : 'iCloud is unavailable on this Mac right now';
  const row = el('div', 'setup-account');
  row.append(el('span', 'setup-account-name', 'Your Apple Account'));
  const state = el('span', 'setup-account-state', words);
  state.dataset.on = String(available && acct.cluster !== 'other');
  row.append(state);
  return row;
}

function setupYourMacs(body, foot) {
  const macs = setupMacs();
  const acct = sup && sup.account;
  const joining = !!acct && acct.status === 'available' && (acct.cluster === 'same' || acct.cluster === 'mine');
  setupHead(body, 'Your Macs', joining
    ? 'Macs signed in to your Apple Account join on their own when Jucee runs on them.'
    : macs.length > 1 ? 'These Macs run Jucee together and share their memory with one model.'
      : 'Add your other Macs to run a larger model across them.');
  if (acct) body.append(setupAccountRow(acct));
  const pending = setupTbPending();
  if (pending.length) {
    const need = el('div', 'setup-need');
    need.append(el('span', '', pending.length + (pending.length === 1 ? ' Mac needs' : ' Macs need')
      + ' Thunderbolt set up'));
    if (MOCK || pageIsOwnWindow()) setupButton(need, 'Set up all from here', () => { setupTbStart(pending); });
    body.append(need);
  }
  const list = el('ul', 'setup-macs');
  for (const m of macs) list.append(setupMacRow(m));
  body.append(list);
  if (MOCK || pageIsOwnWindow()) {
    const add = el('button', 'setup-add-mac' + (macs.length === 1 ? ' is-featured' : ''));
    add.type = 'button';
    const plus = el('span', 'setup-add-mac-glyph');
    plus.setAttribute('aria-hidden', 'true');
    const plusSvg = svgEl('svg', { viewBox: '0 0 16 16', fill: 'none' });
    plusSvg.append(svgEl('path', {
      d: 'M8 3.25v9.5M3.25 8h9.5',
      stroke: 'currentColor', 'stroke-width': '1.85', 'stroke-linecap': 'round',
    }));
    plus.append(plusSvg);
    const who = el('span', 'setup-mac-who');
    who.append(el('span', 'setup-add-mac-name', macs.length === 1 ? 'Add another Mac' : 'Add a Mac'),
      el('span', 'setup-mac-what', 'Send via AirDrop, download from jucee.ai, or install over Remote Login'));
    const chev = el('span', 'setup-add-mac-chev');
    chev.setAttribute('aria-hidden', 'true');
    const chevSvg = svgEl('svg', { viewBox: '0 0 16 16', fill: 'none' });
    chevSvg.append(svgEl('path', {
      d: 'M6 3.5L10.5 8 6 12.5',
      stroke: 'currentColor', 'stroke-width': '1.7', 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    }));
    chev.append(chevSvg);
    add.append(plus, who, chev);
    add.addEventListener('click', () => { openAddMachines(add); });
    body.append(add);
  }
  setupNav(foot);
}

function setupModel(body, foot) {
  const p = setup.pick;
  if (!p && !setup.pickError) {
    setupHead(body, 'The best model for your Macs');
    setupWait(body, 'Choosing the best model for your Macs…');
    setupButton(foot, 'Skip', () => { closeSetup(); }, 'left');
    setupButton(foot, 'Back', () => { setupMove(-1); });
    return;
  }
  if (!p) {
    setupHead(body, 'The best model for your Macs', setup.pickError);
    setupButton(foot, 'Skip', () => { closeSetup(); }, 'left');
    setupButton(foot, 'Back', () => { setupMove(-1); });
    setupButton(foot, 'Try again', () => { setupLoadPick(); renderSetup(); }, 'primary');
    return;
  }
  const count = (p.macs || []).length;
  const total = measured(p.memoryBytes);
  setupHead(body, count === 1 ? 'The best model for your Mac' : 'The best model for your Macs',
    'Chosen for intelligence, with a quarter of the memory to spare'
    + (total !== null ? ': ' + fmtBytes(total) + (count === 1 ? ' on this Mac' : ' across your ' + count + ' Macs') : '') + '.');
  const fits = (p.candidates || []).filter((c) => c.machines > 0);
  const best = p.pick && fits.find((c) => c.id === p.pick.id);
  if (!best) {
    const disk = (p.candidates || []).find((c) => c.limit === 'disk');
    body.append(el('p', 'setup-small', disk
      ? setupCandidateName(disk) + ' fits in ' + (count === 1 ? 'this Mac\u2019s' : 'these Macs\u2019')
        + ' memory and needs more free disk on ' + disk.on
        + '. Free some space there, then come back to this step.'
      : 'Each release model needs more memory than '
        + (count === 1 ? 'this Mac has.' : 'these Macs have together.') + ' Add a Mac to run one.'));
    setupButton(foot, 'Skip', () => { closeSetup(); }, 'left');
    setupButton(foot, 'Back', () => { setupMove(-1); });
    return;
  }
  const others = fits.filter((c, i) => c.packageName !== best.packageName
    && fits.findIndex((o) => o.packageName === c.packageName) === i);
  const selectable = [best, ...others];
  const selected = selectable.find((c) => c.id === setup.selectedId) || best;
  const selectModel = (c) => {
    const scrollTop = body.scrollTop;
    setup.selectedId = c.id;
    renderSetup();
    body.scrollTop = scrollTop;
  };
  const own = ((p.macs || []).find((m) => m.self) || {}).memoryBytes;
  const card = el('button', 'setup-best' + (selected.id === best.id ? ' is-selected' : ''));
  card.type = 'button';
  card.setAttribute('aria-pressed', String(selected.id === best.id));
  card.addEventListener('click', () => { selectModel(best); });
  const bestMain = el('span', 'setup-best-main');
  bestMain.append(el('span', 'setup-tag', 'Best for your Macs'), el('b', 'setup-best-name', best.packageName));
  const used = best.machines > 1 ? total : own;
  const facts = el('dl', 'setup-facts');
  const fact = (k, v) => { const d = el('div'); d.append(el('dt', '', k), el('dd', '', v)); facts.append(d); };
  fact('Memory', fmtBytes(best.residentBytes) + (best.machines > 1 ? ' across ' + best.machines + ' Macs' : ''));
  if (measured(used) !== null) fact('Room to spare', fmtBytes(Math.max(0, used - best.residentBytes)) + ' free');
  fact('Download', best.present ? 'On this Mac' : fmtBytes(best.fileBytes));
  bestMain.append(facts);
  card.append(setupTierCol(best), bestMain);
  body.append(card);
  if (others.length) {
    const alts = el('ul', 'setup-alts');
    for (const c of others) {
      const li = el('li');
      const isSelected = selected.id === c.id;
      const btn = el('button', 'setup-alt-btn' + (isSelected ? ' is-selected' : ''));
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(isSelected));
      btn.addEventListener('click', () => { selectModel(c); });
      const who = el('span', 'setup-alt-who');
      who.append(el('span', 'setup-alt-name', c.packageName),
        el('span', 'setup-alt-what', fmtBytes(c.residentBytes) + ' memory · '
          + (c.present ? 'on this Mac' : fmtBytes(c.fileBytes) + ' download')
          + (c.machines > 1 ? ' · ' + c.machines + ' Macs' : '')));
      btn.append(setupTierCol(c), who);
      li.append(btn);
      alts.append(li);
    }
    body.append(alts);
  }
  setupButton(foot, 'Skip', () => { closeSetup(); }, 'left');
  setupButton(foot, 'Back', () => { setupMove(-1); });
  setupButton(foot, (selected.present ? 'Use ' : 'Download ') + selected.packageName, () => { setupChoose(selected); }, 'primary');
}

async function setupChoose(c) {
  setup.choice = c;
  setup.launched = false;
  setup.launchError = '';
  if (c.present) { setupGo('ready'); return; }
  setup.fetchSent = false;
  setupGo('download');
  await doFetch(c.id);
  setup.fetchSent = !!dl && ((dl.id === c.id && (dl.active || dl.state === 'queued' || dl.state === 'complete'))
    || (dl.queue || []).includes(c.id));
  renderSetup();
}

function setupFetched(c) {
  const fetching = dl;
  const item = ((catalog && catalog.items) || []).find((i) => i.id === c.id);
  const cancelled = !!(fetching && fetching.id === c.id && fetching.stage === 'cancelled');
  return !!c.present
    || (setup.fetchSent && !!fetching && fetching.id === c.id && fetching.state === 'complete')
    || (setup.fetchSent && !cancelled && !!item && item.present === true && !(fetching && fetching.active && fetching.id === c.id));
}

function setupDownload(body, foot) {
  const c = setup.choice;
  if (!c) { setupGo('model'); return; }
  if (setupFetched(c)) { setupGo('ready'); return; }
  const fetching = dl;
  const mine = fetching && fetching.id === c.id;
  const name = setupCandidateName(c);
  const behind = !!fetching && !mine && Array.isArray(fetching.queue) && fetching.queue.includes(c.id);
  const queued = (mine && fetching.state === 'queued') || behind;
  const running = !!(mine && (fetching.active === true || fetching.state === 'running' || fetching.state === 'cancelling'));
  const abandoned = setup.fetchSent && !running && !queued;
  if ((mine && fetching.state === 'failed') || (!setup.fetchSent && ui.fetchNote) || abandoned) {
    const cancelled = !!(fetching && fetching.stage === 'cancelled');
    const stopMsg = (mine && fetching.error) || ui.fetchNote
      || (cancelled ? 'The download was cancelled.' : 'The download stopped.');
    setupHead(body, 'Downloading ' + name, stopMsg);
    setupButton(foot, 'Back', () => { setup.fetchSent = false; setupGo('model'); });
    setupButton(foot, 'Try again', () => { setupChoose(c); }, 'primary');
    return;
  }
  setupHead(body, 'Downloading ' + name, queued
    ? 'It starts when the download ahead of it ends.'
    : 'You can keep using your Mac while it downloads.');
  const have = mine ? measured(fetching.have) : null;
  const total = mine && measured(fetching.total) > 0 ? measured(fetching.total) : c.fileBytes;
  const pct = have !== null && total > 0 ? Math.min(100, (have / total) * 100)
    : (mine && measured(fetching.percent) !== null ? measured(fetching.percent) : 0);
  const bar = el('div', 'setup-bar');
  const fill = el('i');
  fill.style.transform = 'scaleX(' + (pct / 100).toFixed(3) + ')';
  bar.append(fill);
  const meta = el('div', 'setup-meta');
  meta.append(el('span', '', (have !== null ? fmtBytes(have) : '0 B') + ' of ' + fmtBytes(total)));
  const rate = mine ? measured(fetching.bytesPerSecond) : null;
  if (rate !== null && rate > 0 && have !== null && total > have) {
    const minutes = Math.max(1, Math.round((total - have) / rate / 60));
    const hours = Math.round(minutes / 60);
    meta.append(el('span', '', 'about ' + (minutes >= 90 ? hours + ' hours'
      : minutes === 1 ? 'a minute' : minutes + ' minutes') + ' left'));
  }
  body.append(bar, meta);
  const stageText = mine && running && typeof fetching.stage === 'string'
    ? fetching.stage.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, '').trim() : '';
  if (stageText && stageText !== 'starting') {
    body.append(el('p', 'setup-small setup-stage', stageText));
  }
  if (ui.fetchNote && !setup.fetchSent) body.append(el('p', 'setup-small', ui.fetchNote));
  const cancelBtn = setupButton(foot, 'Cancel', async () => {
    if (ui.busyAction) return;
    cancelBtn.disabled = true;
    await (queued && !running ? doDropFetch(c.id) : doCancelFetch());
    setup.fetchSent = false;
    if (ui.fetchNote) renderSetup();
    else setupGo('model');
  }, 'left');
  cancelBtn.disabled = !!ui.busyAction || (!setup.fetchSent && !running && !queued);
  setupButton(foot, 'Finish later', closeSetup);
}

function setupLaunchIds(c) {
  const ids = new Set([c.id].concat(setup.launchedIds));
  const item = ((catalog && catalog.items) || []).find((i) => i.id === c.id);
  const file = item && item.path ? baseName(item.path) : '';
  if (file) {
    for (const m of ((registry && registry.models) || [])) if (m.model && baseName(m.model) === file) ids.add(m.id);
  }
  return ids;
}

function setupRun(c) {
  const ids = setupLaunchIds(c);
  return clusterRuns().find((r) => ids.has(r.model)) || null;
}

function setupRegistryId(c) {
  const rows = modelRows();
  if (rows.some((r) => r.id === c.id && !r.unregistered)) return c.id;
  const item = ((catalog && catalog.items) || []).find((i) => i.id === c.id);
  const file = item && item.path ? baseName(item.path) : '';
  const row = file ? rows.find((r) => baseName(r.file || r.model) === file) : null;
  return row ? row.id : c.id;
}

async function setupLaunch(c) {
  if (setup.launching) return;
  setup.launching = true;
  setup.launched = true;
  setup.launchError = '';
  dropBlend();
  try {
    const [mm, cat, sc] = await Promise.all([
      registry ? Promise.resolve(registry) : getJSON(MOCK ? 'models.json' : 'models').catch(() => registry),
      catalog ? Promise.resolve(catalog) : getJSON(MOCK ? 'catalog.json' : 'models/catalog').catch(() => catalog),
      scan ? Promise.resolve(scan) : getJSON(MOCK ? 'scan.json' : 'models/scan').catch(() => scan),
    ]);
    if (mm) registry = mm;
    if (cat) catalog = cat;
    if (sc) scan = sc;
    const id = setupRegistryId(c);
    setup.launchedIds.push(id);
    clearRunCtx();
    ui.selected = id;
    saveSelected(id);
    ui.members = null;
    setLeader(selfId(), false);
    await preselectStrategy();
    await doRun(id);
    if (ui.selected && ui.selected !== id) setup.launchedIds.push(ui.selected);
    setup.launchError = actionErrorText() || '';
  } catch (e) {
    setup.launchError = e.message;
  } finally {
    setup.launching = false;
  }
  renderSetup();
}

function setupReady(body, foot) {
  const c = setup.choice;
  if (!c) { setupGo('model'); return; }
  const name = setupCandidateName(c);
  const run = setupRun(c);
  const ready = !!run && run.machines.length > 0 && run.machines.every((m) => m.inst && m.inst.state === 'ready');
  if (!run && !setup.launched && !ui.busyAction) setupLaunch(c);
  if (!ready) {
    const stopped = run && run.machines.find((m) => m.inst && m.inst.state === 'failed');
    const failed = setup.launchError || (stopped ? failedLaunchText(stopped.inst) : '');
    setupHead(body, 'Starting ' + name, failed || 'Loading it into memory. A large model takes a few minutes.');
    if (!failed) setupWait(body, 'Starting ' + c.packageName + '…');
    if (failed) {
      setupButton(foot, 'Back', () => {
        setActionError(null);
        setup.launched = false;
        setup.launchError = '';
        setupGo('model');
      }, 'left');
    }
    setupButton(foot, 'Open Jucee', () => { closeSetup(); setTab('topology'); });
    if (failed) {
      const again = setupButton(foot, 'Try again', () => {
        if (setup.launching) return;
        setActionError(null);
        setup.launchError = '';
        setupLaunch(c);
        renderSetup();
      }, 'primary');
      again.disabled = setup.launching;
    }
    return;
  }
  setupHead(body, name + ' is ready', 'Talk to it here, or point your apps and coding agents at this address:');
  const addr = el('div', 'setup-addr');
  addr.append(el('code', '', apiAddress()));
  const copy = setupButton(addr, 'Copy', async () => {
    copy.textContent = (await copyText(apiAddress(), $('setup-dialog'))) ? 'Copied' : 'Copy';
  });
  body.append(addr);
  setupButton(foot, 'Open Jucee', () => { closeSetup(); setTab('topology'); });
  setupButton(foot, 'Start chatting', () => { closeSetup(); setTab('chat'); }, 'primary');
}

const SETUP_SCREENS = { welcome: setupWelcome, mac: setupThisMac, thunderbolt: setupThunderbolt, macs: setupYourMacs,
  tball: setupThunderboltAll, model: setupModel, download: setupDownload, ready: setupReady };

function renderSetup() {
  const dialog = $('setup-dialog');
  if (!dialog || !dialog.open || !SETUP_SCREENS[setup.step]) return;
  dialog.dataset.step = setup.step;
  const steps = setupSteps();
  const at = steps.indexOf(setup.step === 'tball' ? 'macs' : setup.step);
  const dots = $('setup-dots');
  dots.hidden = !!setup.icloudFinish;
  clear(dots);
  steps.forEach((s, i) => {
    const d = el('li');
    d.dataset.state = i === at ? 'now' : i < at ? 'done' : 'later';
    dots.append(d);
  });
  const body = $('setup-body');
  const foot = $('setup-foot');
  clear(body);
  clear(foot);
  SETUP_SCREENS[setup.step](body, foot);
  setup.sig = setupSig();
}

function setupSig() {
  const run = setup.choice ? setupRun(setup.choice) : null;
  const fetching = dl;
  return JSON.stringify([setup.step, setupMacs().map((m) => [m.name, m.mem, m.rdma && m.rdma.status, m.tb && m.tb.ready, !!m.localNetBlocked, !!m.firewallBlocked, m.firewallEnginePath || '']),
    canOpenLocalNetHere(), canFixFirewallHere(),
    sup && sup.account,
    fetching && [fetching.id, fetching.state, fetching.stage, fetching.error,
      fetching.have, fetching.total, fetching.percent, (fetching.queue || []).length],
    run && run.machines.map((m) => m.inst && m.inst.state),
    Array.from(setup.tbSetUp.keys()).filter(setupTbCounted).length,
    actionErrorText(), ui.busyAction]);
}

function renderSetupLive() {
  const dialog = $('setup-dialog');
  const liveTb = setup.step === 'tball' && setup.tb && !setup.tb.loading && !setup.tb.status
    && !setup.tb.macs.some((m) => m.print);
  if (!dialog || !dialog.open || (!liveTb && !['welcome', 'macs', 'download', 'ready', 'mac'].includes(setup.step))) return;
  if (setupSig() !== setup.sig) renderSetup();
}

function closePullWeights() {
  ui.pullWeights = null;
  closeDialog($('pull-weights-dialog'));
}

async function doRemoveModel(withFiles) {
  const job = ui.removeModel;
  if (!job) return;
  ui.busyAction = 'remove-model';
  setActionError(null);
  renderRemoveDialog();
  try {
    let query = '';
    if (withFiles) {
      const removable = job.files.filter((f) => f.removable);
      const chosen = job.files.filter((f, i) => f.removable && job.picked[i] === true);
      query = '?file=' + (chosen.length === removable.length
        ? '1'
        : chosen.map((f) => encodeURIComponent(f.name)).join(','));
    }
    await postJSON('models/' + encodeURIComponent(job.id) + query,
                   undefined, 'DELETE');
    closeRemoveDialog();
    await refreshControlPlane();
  } catch (e) {
    setActionError(e.message);
  } finally {
    ui.busyAction = null;
    renderRemoveDialog();
    renderModelPicker();
    renderModels();
  }
}

function requestRemoveModel(id) {
  const row = modelRows().find((m) => m.id === id);
  if (!row) return;
  if (missingCanRemoveDirectly(row)) {
    doRemoveMissingModel(id);
    return;
  }
  askRemoveModel(id);
}

async function doRemoveMissingModel(id) {
  if (ui.busyAction !== null || !(registry && registry.canControl)) return;
  const row = () => modelRows().find((m) => m.id === id);
  if (!missingCanRemoveDirectly(row())) {
    if (row()) askRemoveModel(id);
    return;
  }
  ui.busyAction = 'remove-model';
  setActionError(null);
  renderModelPicker();
  renderModels();
  try {
    await postJSON('models/' + encodeURIComponent(id), undefined, 'DELETE');
    await refreshControlPlane();
  } catch (e) {
    setActionError(e.message);
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

async function doCleanMissingModels() {
  if (ui.busyAction !== null || !(registry && registry.canControl)) return;
  if (!pairedPeersReachable()) return;
  const ids = modelRows().filter(missingCanRemoveDirectly).map((m) => m.id);
  if (ids.length < 2) return;
  ui.busyAction = 'remove-model';
  setActionError(null);
  renderModelPicker();
  renderModels();
  try {
    for (const id of ids) {
      const row = modelRows().find((m) => m.id === id);
      if (!row || !missingCanRemoveDirectly(row)) continue;
      await postJSON('models/' + encodeURIComponent(id), undefined, 'DELETE');
    }
    await refreshControlPlane();
  } catch (e) {
    setActionError(e.message);
    await refreshControlPlane().catch(() => {});
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

async function doFetch(id, opts = false) {
  const o = (opts && typeof opts === 'object') ? opts : { allowDuringInference: !!opts };
  ui.busyAction = 'fetch:' + id;
  ui.fetchNote = '';
  setActionError(null);
  renderModels();
  let ok = false;
  try {
    const body = o.allowDuringInference ? { id, allowDuringInference: true } : { id };
    if (o.replaceOld) body.replaceOld = o.replaceOld;
    if (o.oldFile) body.oldFile = o.oldFile;
    if (o.forceSplit) {
      body.forceSplit = true;
      if (Array.isArray(o.members) && o.members.length >= 2) body.members = o.members;
      if (o.mode === 'pipeline' || o.mode === 'tensor') body.mode = o.mode;
    } else if (o.replaceOld !== 'before') {
      const allNodes = clusterNodes();
      const planned = planNodes();
      const selfNode = allNodes.find((n) => n.self) || null;
      const item = ((catalog && Array.isArray(catalog.items)) ? catalog.items : []).find((x) => x.id === id) || null;
      const diskFree = measured(sup && sup.host ? (sup.host.modelsDiskFreeBytes ?? sup.host.diskFreeBytes) : null);
      const pl = item ? downloadPlacement(item, planned, diskFree, selfNode) : null;
      if (pl && pl.blockSplit) {
        ui.fetchNote = pl.text;
        return false;
      }
      const sp = downloadSplitPlan(item, planned);
      if (pl && pl.mode === 'split' && Array.isArray(pl.members) && pl.members.length >= 2) {
        body.members = pl.members;
        if (pl.splitMode === 'pipeline' || pl.splitMode === 'tensor') body.mode = pl.splitMode;
      } else if (Array.isArray(ui.members)) {
        body.members = ui.members;
        if (sp.mode === 'pipeline' || sp.mode === 'tensor') body.mode = sp.mode;
      } else if (planned.length > 0 && planned.length < allNodes.length) {
        body.members = planned.map((n) => n.id);
        if (sp.mode === 'pipeline' || sp.mode === 'tensor') body.mode = sp.mode;
      } else if (sp.members.length >= 2 && (sp.mode === 'pipeline' || sp.mode === 'tensor')) {
        body.members = sp.members.map((n) => n.id);
        body.mode = sp.mode;
      }
    }
    const record = await postJSON('models/download', body);
    if (record && typeof record === 'object' && record.state) {
      dl = record;
    } else {
      dl = { state: 'running', active: true, id, percent: null, stage: 'starting' };
    }
    dlOptimisticAt = Date.now();
    ok = true;
  } catch (e) {
    ui.fetchNote = e.message;
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
  return ok;
}

async function doDropFetch(id) {
  if (ui.pendingUpdateLaunch && ui.pendingUpdateLaunch.targetId === id) ui.pendingUpdateLaunch = null;
  ui.busyAction = 'drop-fetch:' + id;
  ui.fetchNote = '';
  renderModels();
  try {
    const record = await postJSON('models/download?id=' + encodeURIComponent(id), undefined, 'DELETE');
    if (record && typeof record === 'object' && record.state) dl = record;
  } catch (e) {
    ui.fetchNote = e.message;
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

async function doPauseFetch() {
  const pausing = !(dl && dl.paused === true);
  if (pausing) ui.pendingUpdateLaunch = null;
  ui.busyAction = 'pause-fetch';
  ui.fetchNote = '';
  renderModels();
  try {
    const record = await postJSON('models/download/pause', { paused: pausing });
    if (record && typeof record === 'object') dl = record;
  } catch (e) {
    ui.fetchNote = e.message;
  } finally {
    ui.busyAction = null;
    invalidateFetch();
    renderModels();
  }
}

async function doCancelFetch() {
  ui.pendingUpdateLaunch = null;
  ui.busyAction = 'cancel-fetch';
  ui.fetchNote = '';
  renderModels();
  try {
    const record = await postJSON('models/download', undefined, 'DELETE');
    if (record && typeof record === 'object' && record.state) dl = record;
    dlOptimisticAt = 0;
  } catch (e) {
    ui.fetchNote = e.message;
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

async function doCancelPull(btn) {
  const self = btn.dataset.self === '1';
  const host = btn.dataset.host || '';
  const port = Number(btn.dataset.port || 0);
  const key = btn.dataset.transferKey || (self ? 'self' : (host + ':' + String(port)));
  if (key) pullCancelAsked.add(key);
  ui.busyAction = 'cancel-pull';
  setActionError(null);
  renderModels();
  try {
    if (self) await postJSON('models/pull', undefined, 'DELETE');
    else {
      if (!host || !port) throw new Error('no address for the machine whose transfer should stop');
      await postJSON('cluster/pull-stop', { host, port });
    }
    await refreshControlPlane().catch(() => {});
  } catch (e) {
    if (key) pullCancelAsked.delete(key);
    setActionError(e.message);
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

let scanSeq = 0;
async function doScan() {
  const seq = ++scanSeq;
  ui.busyAction = 'scan';
  scan = null;
  renderModels();
  try {
    const fresh = await getJSON(MOCK ? 'scan.json' : 'models/scan');
    if (seq === scanSeq) scan = fresh;
  } catch (e) {
    if (seq === scanSeq) scan = { files: [], detail: e.message };
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

async function doAdd(event) {
  event.preventDefault();
  const file = $('add-model').value;
  if (!file) return;
  const body = { model: file };
  const id = $('add-id').value.trim();
  if (id) body.id = id;
  const ctx = $('add-ctx').value.trim();
  if (ctx) body.ctx = parseInt(ctx, 10);
  if ($('add-warm').checked) body.warmWeights = true;

  ui.busyAction = 'add';
  ui.addNote = '';
  ui.addTone = '';
  renderModels();
  try {
    await postJSON('models', body);
    ui.addNote = 'Added.';
    ui.addTone = 'ok';
    $('add-id').value = '';
    $('add-ctx').value = '';
    $('add-warm').checked = false;
    scanSeq++;
    scan = null;
    await doScan();
    await refreshControlPlane();
  } catch (e) {
    ui.addNote = e.message;
    ui.addTone = 'err';
  } finally {
    ui.busyAction = null;
    renderModelPicker();
    renderModels();
  }
}

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs, text) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const key of Object.keys(attrs)) {
      const v = attrs[key];
      if (v === null || v === undefined || v === false) continue;
      node.setAttribute(key, String(v));
    }
  }
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function nodeColour(id) {
  let h = 0;
  const text = String(id || '');
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) >>> 0;
  return h % 6;
}

function machineColour(node) {
  return nodeColour(node && node.id);
}

function peerInCluster(p) {
  return !!p && (p.self === true || p.member !== false || p.everMember === true);
}

function topoClusterIds() {
  const ids = [];
  const push = (id) => { if (id && ids.indexOf(id) < 0) ids.push(id); };
  for (const id of ((state && state.topology && state.topology.nodes) || [])) push(id);
  const self = selfId();
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (p.self) continue;
    if (!peerInCluster(p)) continue;
    if (self && p.nodeId && p.nodeId === self) continue;
    push(peerNodeId(p));
  }
  if (self) {
    const at = ids.indexOf(self);
    if (at >= 0) ids.splice(at, 1);
    ids.unshift(self);
  }
  return self ? ids : [];
}

function topoMachine(id, index) {
  const self = selfId();
  const isSelf = !!self && id === self;
  const p = isSelf ? null : peerForNode(id);
  const info = p ? peerPayload(p) : null;
  const read = p ? peerReadState(p) : { ok: true, why: '', detail: '' };
  const reached = !p || read.ok;
  const host = (isSelf ? (sup && sup.host) : (reached && info && info.host)) || {};
  const node = (isSelf ? (sup && sup.node) : (reached && info && info.node)) || {};
  const inst = (isSelf ? (sup && sup.instance) : (reached && info && info.instance)) || {};
  const ident = nodeIdentity(id);
  const live = ((state && state.memoryUsage) || {})[id] || {};
  const perf = ((state && state.systemPerformanceProfile) || {})[id] || {};
  const memFree = measured((live.available || {}).inBytes) !== null
    ? live.available.inBytes : measured(host.memoryAvailableBytes);
  const memTotal = measured((live.physical || {}).inBytes) !== null
    ? live.physical.inBytes : measured(host.memoryPhysicalBytes);
  const memUsed = measured((live.used || {}).inBytes) !== null
    ? live.used.inBytes : measured(host.memoryUsedBytes);
  const load = measured(perf.cpuLoad1m) !== null ? perf.cpuLoad1m : measured(host.load1m);
  const serving = runUp(inst);
  const offline = !!(p && p.offline);
  const updating = !!p && !offline && peerUpdating(p);
  const status = isSelf ? 'self'
    : updating ? 'updating'
      : offline ? 'offline'
        : reached ? 'up'
          : (read.pending ? 'pending' : 'down');
  const untouchable = !isSelf && !p;
  const role = isSelf ? 'This machine'
    : updating ? 'Updating'
      : offline ? 'Offline'
        : serving ? (inst.state === 'ready' ? 'Serving' : 'Loading')
          : ident.role ? sentenceCase(ident.role)
            : untouchable ? 'Busy in a run'
              : reached ? 'On this network' : sentenceCase(read.why || 'Unreachable');
  return {
    id,
    index,
    self: isSelf,
    peer: p,
    colour: nodeColour(id),
    label: (node.friendlyName || ident.friendlyName) || (p && p.name) || nodeLabel(id),
    chip: node.chipId || ident.chipId || null,
    product: node.productName || ident.productName || null,
    hw: node.modelId || ident.modelId || null,
    os: node.osVersion || ident.osVersion || null,
    memFree, memTotal, memUsed, load,
    cpuPct: measured(host.cpuUsagePercent),
    gpuPct: measured(host.gpuUsagePercent),
    powerW: measured(host.powerWatts),
    cpuPowerW: measured(host.cpuPowerWatts),
    gpuPowerW: measured(host.gpuPowerWatts),
    cpuTempC: measured(host.cpuTempC),
    gpuTempC: measured(host.gpuTempC),
    model: serving ? (inst.modelId || null) : null,
    rank: inst && inst.tensorParallel && inst.rank !== undefined ? inst.rank : null,
    inst,
    gpu: measured(host.gpuBudgetBytes),
    memCeiling: measured(host.memoryCeilingBytes),
    memGuard: typeof host.memoryGuard === 'string' ? host.memoryGuard : null,
    rdma: ((isSelf ? sup : (reached && info)) || {}).rdma || null,
    interfaces: Array.isArray(host.interfaces) ? host.interfaces : null,
    host,
    read,
    reached,
    updating,
    serving,
    status,
    role,
    download: isSelf ? downloadFrom(selfPull) : (p ? peerDownload(p) : null),
    ahead: isSelf ? newestPeerAhead() : null,
  };
}

function clusterInstances() {
  const map = new Map();
  for (const n of clusterNodes()) {
    const p = n.self ? null : topoPeer(n.id);
    const inst = n.self
      ? ((sup && sup.instance) || null)
      : (((p && peerPayload(p)) || {}).instance || null);
    map.set(n.id, runUp(inst) ? inst : null);
  }
  return map;
}

function instShortRole(inst) {
  if (!inst) return null;
  if (inst.tensorParallel) {
    const held = inst.tpExperts;
    const moves = (inst.tpSplit && inst.tpSplit.moves) || 0;
    return 'tensor' + (held && held.of ? ' \u00b7 ' + held.count + '/' + held.of + ' experts' : '')
      + (moves ? ' \u00b7 moved ' + moves + '\u00d7' : '');
  }
  if (inst.role && inst.layers) {
    return sliceLayerWords(inst.layers);
  }
  if (inst.layers) return String(inst.layers);
  if (inst.helper) return 'full';
  return 'serving';
}

function clusterRuns() {
  const nodes = clusterNodes();
  const insts = clusterInstances();
  const serving = [];
  let waitingFor = null;
  for (const n of nodes) {
    const inst = insts.get(n.id);
    if (!inst) continue;
    serving.push(Object.assign({}, n, { inst }));
    if (inst.waiting && inst.waiting.name) {
      const named = nodes.find((x) => x.name === inst.waiting.name
        || x.label === inst.waiting.name);
      if (named) waitingFor = { node: named, wait: inst.waiting, runId: inst.runId || null };
    }
  }
  if (!serving.length) return [];
  if (waitingFor && !serving.some((m) => m.id === waitingFor.node.id)) {
    serving.push(Object.assign({}, waitingFor.node, {
      inst: { state: 'off', awaited: true, role: 'worker', layers: waitingFor.wait.layers || null,
              tensorParallel: false, modelId: null, runId: waitingFor.runId },
    }));
  }
  const startOf = (text) => {
    const hit = /^(\d+):/.exec(String(text || ''));
    return hit ? parseInt(hit[1], 10) : 0;
  };
  const makeRun = (id, members) => {
    const isLead = (m) => m.inst.role === 'coordinator' || m.inst.helper === true;
    const ordered = members.sort((a, b) => {
      if (isLead(a) !== isLead(b)) return isLead(a) ? -1 : 1;
      const sa = startOf(a.inst.layers), sb = startOf(b.inst.layers);
      if (sa !== sb) return sa - sb;
      return (a.inst.rank ?? 0) - (b.inst.rank ?? 0);
    });
    const tensor = ordered.some((m) => m.inst.tensorParallel === true);
    const coordinator = ordered.find((m) => m.inst.role === 'coordinator')
      || ordered.find((m) => m.inst.helper === true) || null;
    const sliced = ordered.filter((m) => m.inst.layers || m.inst.role);
    const head = coordinator || ordered[0];
    const wait = head && head.inst.waiting;
    const missing = wait && wait.name
      && !ordered.some((m) => m.name === wait.name || m.label === wait.name)
      ? { name: wait.name, layers: wait.layers || null } : null;
    const helper = ordered.some((m) => m.inst.helper === true);
    return {
      runId: id,
      machines: ordered,
      missing,
      coordinator,
      orphaned: !tensor && sliced.length > 0 && !coordinator,
      model: head.inst.modelId || head.model || null,
      tensor,
      mode: helper ? 'helper' : tensor ? 'tensor' : (sliced.length ? 'pipeline' : 'single'),
      uptimeSeconds: head.inst.uptimeSeconds || 0,
    };
  };
  const byRun = new Map();
  for (const m of serving) {
    const id = m.inst.runId || null;
    if (!byRun.has(id)) byRun.set(id, []);
    byRun.get(id).push(m);
  }
  const runs = Array.from(byRun).map(([id, members]) => makeRun(id, members));
  const selfAt = runs.findIndex((r) => r.machines.some((m) => m.self));
  if (selfAt > 0) runs.unshift(runs.splice(selfAt, 1)[0]);
  return runs;
}

function runLayersText(layers) {
  if (!layers) return '';
  const hit = /^(\d+):(output|\d+)$/.exec(String(layers));
  return hit ? 'layers ' + hit[1] + '\u2013' + hit[2] : 'layers ' + layers;
}

function runAsPlan(run, machines) {
  const per = new Map();
  run.machines.forEach((m, i) => {
    const res = measured((metricsFor(m.id) || {}).residentModelBytes);
    per.set(m.id, { layers: m.inst.layers || null, layerCount: 0,
                    stage: run.mode === 'pipeline' ? i + 1 : 1,
                    weights: res !== null && res > 0 ? res : 0, cost: 0, over: 0, live: true });
  });
  const leftOut = new Set(machines.filter((m) => !per.has(m.id)).map((m) => m.id));
  const lead = run.coordinator || run.machines[0];
  return {
    mode: run.mode, per, issues: [], nodes: run.machines, blocks: 0, bytes: 0,
    model: modelRows().find((r) => r.id === run.model) || null,
    ok: true, leftOut, run, leaderId: lead ? lead.id : null,
  };
}

function runOf(runs, id) {
  return runs.find((r) => r.machines.some((m) => m.id === id)) || null;
}

function liveRun() {
  const runs = clusterRuns();
  const own = runs.find((r) => r.machines.some((m) => m.self)) || null;
  const now = Date.now();
  for (const [id, at] of Array.from(ui.stopAsked)) {
    const serving = runs.some((r) => r.machines.some((m) => m.id === id));
    if (!serving || now - at > 60000) ui.stopAsked.delete(id);
  }
  if (!own) return null;
  const machines = own.machines.filter((m) => !machineStopping(m));
  if (!machines.length) return null;
  const coordinator = machines.find((m) => m.inst.role === 'coordinator')
    || machines.find((m) => m.inst.helper === true) || null;
  const sliced = machines.filter((m) => m.inst.layers || m.inst.role);
  return Object.assign({}, own, {
    machines, coordinator,
    orphaned: !own.tensor && sliced.length > 0 && !coordinator,
  });
}

function topoPeer(id) {
  const list = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  return list.find((p) => !p.self && peerNodeId(p) === id) || null;
}

function runMachineName(m) {
  return m.name || m.label || m.host || 'a machine';
}

function runShortRole(run, m) {
  if (!run) return null;
  if (m.status === 'offline') return 'offline';
  if (m.status === 'down') return m.read && m.read.why ? m.read.why : 'unreachable';
  const taking = receivingRole(m);
  if (taking) return taking;
  const at = run.machines.findIndex((x) => x.id === m.id);
  if (at < 0) return 'idle';
  return instShortRole(run.machines[at].inst);
}

function receivingRole(m) {
  const d = m && m.download;
  if (!d || !d.active || d.app) return null;
  const pct = transferPercent(d);
  return 'receiving' + (pct !== null ? ' ' + Math.floor(pct) + '%' : '');
}

function runWaitNote(run) {
  if (!run) return '';
  const lead = run.coordinator || run.machines[0] || null;
  const label = lead && lead.inst.state === 'starting'
    ? String((lead.inst.loading || {}).label || '') : '';
  if (label) return label;
  const others = run.machines.filter((m) => m.inst.state !== 'ready'
    && !(lead && m.id === lead.id));
  return others.map((m) => 'waiting for ' + (m.self ? 'this machine' : runMachineName(m))
    + (m.inst.layers ? ' (' + m.inst.layers + ')' : '')).join(', ');
}

function runPending(run) {
  if (!run) return false;
  return run.machines.some((m) => m.inst.state !== 'ready');
}

function topoMachineRows(m) {
  return machineRows({
    chipId: m.chip,
    modelId: m.hw,
    memFree: m.memFree,
    memTotal: m.memTotal,
    host: m.host,
    load1m: m.load,
    model: m.model,
    rank: m.rank,
    gpuLimit: m.gpu,
    memCeiling: m.memCeiling,
    memGuard: m.memGuard,
    powerW: m.powerW,
    gpuPowerW: m.gpuPowerW,
    cpuTempC: m.cpuTempC,
    gpuTempC: m.gpuTempC,
    rdma: m.rdma,
    os: m.os,
    self: m.self,
    label: m.label,
    uptimeSeconds: machineUptime(m),
    nodeId: m.id === 'unknown' ? null : m.id,
  });
}

function machineUptime(m) {
  if (m.self) {
    const server = state && state.engine && state.engine.server;
    if (server && server.startedAt !== null && server.startedAt !== undefined) {
      const since = ui.lastPollAt ? Math.max(0, (Date.now() - ui.lastPollAt) / 1000) : 0;
      return (server.uptimeSeconds || 0) + since;
    }
  }
  return m.inst && runUp(m.inst) ? m.inst.uptimeSeconds : null;
}

function topoPairKey(a, b) { return a < b ? a + '|' + b : b + '|' + a; }

function sentenceCase(text) {
  const s = String(text || '');
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

function topoLinks() {
  const self = selfId() || 'unknown';
  const pairs = new Map();
  const add = (a, b, evidence) => {
    if (!a || !b || a === b) return;
    const key = topoPairKey(a, b);
    const prev = pairs.get(key);
    if (prev) {
      const rank = (e) => (e.answered ? 2 : 0) + (e.from === 'self' ? 1 : 0);
      if (rank(prev) >= rank(evidence)) return;
    }
    pairs.set(key, Object.assign({ a, b }, evidence));
  };

  const found = new Map();
  const cablesFrom = (a, b, list) => {
    const key = topoPairKey(a, b);
    if (!a || !b || a === b || found.has(key) || !Array.isArray(list) || !list.length) return;
    found.set(key, { a, list });
  };

  const foreignIds = new Set();
  const clusterIds = new Set(topoClusterIds());
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (p.self) continue;
    const id = peerNodeId(p);
    if (!id) continue;
    if (!peerInCluster(p)) {
      if (!clusterIds.has(id)) foreignIds.add(id);
      continue;
    }
    cablesFrom(self, id, p.cables);
    const read = peerReadState(p);
    const routeRtt = p.route && typeof p.route.rttMs === 'number' ? p.route.rttMs : null;
    const rtt = routeRtt !== null ? routeRtt
      : (p.probe && typeof p.probe.rttMs === 'number' ? p.probe.rttMs : null);
    add(self, id, {
      from: 'self', answered: !!read.ok, pending: !!read.pending,
      offline: !!p.offline, rttMs: read.ok ? rtt : null,
      why: read.why || '', detail: read.detail || '',
    });
  }
  for (const l of ((peers && Array.isArray(peers.links)) ? peers.links : [])) {
    if (foreignIds.has(l.a) || foreignIds.has(l.b)) continue;
    cablesFrom(l.a, l.b, l.cables);
    add(l.a, l.b, {
      from: l.from || null, answered: l.answered === true, pending: false,
      offline: l.offline === true,
      rttMs: typeof l.rttMs === 'number' ? l.rttMs : null,
      why: '', detail: '',
    });
  }
  const conns = (state && state.topology && state.topology.connections) || {};
  const tp = ((state && state.engine) || {}).tp || null;
  for (const from of Object.keys(conns)) {
    for (const to of Object.keys(conns[from] || {})) {
      if (!from || !to || from === to) continue;
      const key = topoPairKey(from, to);
      const paths = conns[from][to] || [];
      const rdma = paths.some((x) => x && (x.sourceRdmaIface || x.sinkRdmaIface));
      const current = pairs.get(key) || {
        a: from, b: to, from: 'engine', answered: true, pending: false,
        offline: false, rttMs: null, why: '', detail: '',
      };
      current.engine = true;
      const pipe = paths.find((x) => x && x.pipeline) || null;
      current.transport = (pipe ? pipe.transport === 'rdma' : rdma) ? 'rdma' : 'tcp';
      current.pipeline = !!pipe;
      current.pipeCables = pipe && pipe.cables ? Number(pipe.cables) : 0;
      current.port = pipe && pipe.port ? String(pipe.port) : '';
      current.via = pipe && pipe.via ? String(pipe.via) : '';
      if (/^Thunderbolt\b/.test(current.port)) current.port = 'Thunderbolt';
      current.linkBps = rdma && tp && typeof tp.linkGbps === 'number' ? tp.linkGbps * 1e9 : null;
      current.linkLayer = rdma && tp && tp.linkLayer ? String(tp.linkLayer) : '';
      current.rttMs = null;
      current.failed = !current.pipeline && !!(tp && tp.failed);
      current.answered = true;
      pairs.set(key, current);
    }
  }
  const named = Object.keys(conns[self] || {});
  const run = topoRunCables(tp, named.length === 1 ? named[0] : null);
  for (const [id, entry] of run) {
    const key = topoPairKey(self, id);
    if (pairs.has(key) && pairs.get(key).engine) continue;
    const current = pairs.get(key) || {
      a: self, b: id, from: 'engine', answered: true, pending: false,
      offline: false, rttMs: null, why: '', detail: '',
    };
    Object.assign(current, { engine: true, transport: 'rdma', pipeline: false, port: '',
      linkBps: entry.used.length ? entry.used[0].bps : null,
      linkLayer: entry.used.length ? entry.used[0].layer : '', rttMs: null,
      failed: !!(tp && tp.failed), answered: true });
    pairs.set(key, current);
  }
  for (const pair of pairs.values()) {
    pair.cables = topoPairCables(pair, found.get(topoPairKey(pair.a, pair.b)) || null,
                                 pair.a === self ? run.get(pair.b) : (pair.b === self ? run.get(pair.a) : null));
  }
  return [...pairs.values()];
}

function machineHolding(ip) {
  if (!ip) return null;
  const ids = [selfId()];
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (!p.self && peerNodeId(p)) ids.push(peerNodeId(p));
  }
  for (const id of ids) {
    const iface = (machineInterfaces(id) || []).find((i) => i && i.ipv4 === ip);
    if (id && iface) return { id, iface };
  }
  return null;
}

function topoRunCables(tp, sole) {
  const out = new Map();
  if (!tp || !Array.isArray(tp.cables)) return out;
  const mine = machineInterfaces(selfId()) || [];
  const byRank = new Map();
  const entry = (id) => {
    if (!out.has(id)) out.set(id, { used: [], unused: [] });
    return out.get(id);
  };
  for (const c of tp.cables) {
    const far = machineHolding(c.peer) || (sole ? { id: sole, iface: null } : null);
    if (!far || far.id === selfId()) continue;
    byRank.set(c.rank + '>' + c.peerRank, far.id);
    entry(far.id).used.push({
      near: mine.find((i) => i && i.ipv4 === c.mine) || null, far: far.iface,
      bps: typeof c.linkGbps === 'number' ? c.linkGbps * 1e9 : null,
      layer: c.linkLayer || '', device: c.device || '',
    });
  }
  for (const u of (Array.isArray(tp.cablesUnused) ? tp.cablesUnused : [])) {
    const id = byRank.get(u.rank + '>' + u.peerRank);
    if (!id) continue;
    entry(id).unused.push({
      near: u.mine ? (mine.find((i) => i && i.ipv4 === u.mine) || null) : null,
      found: typeof u.found === 'number' ? u.found : null, why: String(u.why || ''),
    });
  }
  return out;
}

function topoPairCables(pair, found, run) {
  const ifA = machineInterfaces(pair.a) || [];
  const ifB = machineInterfaces(pair.b) || [];
  const cables = [];
  if (found) {
    const flip = found.a !== pair.a;
    for (const c of found.list) {
      const near = (flip ? ifB : ifA).find((i) => i && i.name === c.via) || null;
      const far = (flip ? ifA : ifB).find((i) => i && i.ipv4 === c.addr) || null;
      const a = flip ? far : near, b = flip ? near : far;
      cables.push({ a, b, bps: slowestRate([a, b].filter(Boolean)), used: null, why: '' });
    }
  }
  const selfIsA = pair.a === selfId();
  if (run) {
    for (const c of cables) c.used = false;
    const agrees = (x, y) => !x || !y || x.name === y.name;
    for (const u of run.used) {
      const a = selfIsA ? u.near : u.far, b = selfIsA ? u.far : u.near;
      const same = cables.find((c) => c.used !== true && (c.a || c.b) && (a || b)
        && agrees(c.a, a) && agrees(c.b, b));
      if (same) Object.assign(same, { used: true, bps: u.bps || same.bps, a: a || same.a, b: b || same.b });
      else cables.push({ a, b, bps: u.bps, used: true, why: '' });
    }
    for (let k = cables.length - 1; k >= 0; k--) {
      const c = cables[k];
      if (c.used !== false) continue;
      const clash = cables.some((o) => o.used === true
        && ((c.a && o.a && c.a.name === o.a.name) || (c.b && o.b && c.b.name === o.b.name)));
      if (clash) cables.splice(k, 1);
    }
    for (const u of run.unused) {
      if (u.near) {
        const side = selfIsA ? 'a' : 'b';
        const same = cables.find((c) => c[side] && c[side].name === u.near.name && c.used === false);
        if (same) same.why = u.why;
        else cables.push({ a: selfIsA ? u.near : null, b: selfIsA ? null : u.near, bps: null, used: false, why: u.why });
      } else if (u.found) {
        for (const c of cables) if (c.used === false && !c.why) c.why = u.why;
        while (cables.length < u.found) cables.push({ a: null, b: null, bps: null, used: false, why: u.why });
      }
    }
  } else if (pair.pipeline && cables.length) {
    const via = (selfIsA ? ifA : ifB).find((i) => i && i.name === pair.via) || null;
    const every = pair.transport === 'rdma' && pair.pipeCables >= cables.length;
    for (const c of cables) {
      const end = selfIsA ? c.a : c.b;
      c.used = every || !!(via && end && end.name === via.name);
      c.spare = !c.used;
    }
  }
  return cables;
}

function cableCounts(l) {
  const cables = (l && l.cables) || [];
  const used = cables.filter((c) => c.used !== false);
  const short = !l.pipeline && cables.some((c) => c.used === false);
  return { cables, used, short };
}

function fmtCableRates(cables) {
  const rates = cables.map((c) => fmtSpeed(c.bps));
  if (!rates.length || rates.some((r) => !r)) return null;
  if (rates.every((r) => r === rates[0])) return rates[0] + (rates.length > 1 ? ' each' : '');
  const unit = (r) => r.slice(r.lastIndexOf(' ') + 1);
  if (rates.some((r) => unit(r) !== unit(rates[0]))) return rates.join(' + ');
  return rates.map((r) => r.slice(0, r.lastIndexOf(' '))).join(' + ') + ' ' + unit(rates[0]);
}

function cableKind(l, cables) {
  const kinds = cables.map((c) => ifaceKindName(c.a) || ifaceKindName(c.b)).filter(Boolean);
  return l.linkLayer || kinds[0] || 'Thunderbolt';
}

function topoLinkBetween(links, a, b) {
  const key = topoPairKey(a, b);
  return (links || []).find((l) => topoPairKey(l.a, l.b) === key) || null;
}

function ipv4Int(text) {
  const parts = String(text || '').split('.');
  if (parts.length !== 4) return null;
  let value = 0;
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < 0 || n > 255) return null;
    value = value * 256 + n;
  }
  return value >>> 0;
}

function subnetMask(prefix) {
  if (typeof prefix !== 'number' || prefix <= 0) return 0;
  if (prefix >= 32) return 0xffffffff;
  return (0xffffffff << (32 - prefix)) >>> 0;
}

function interfacesMeet(a, b) {
  if (!a || !b || a.loopback || b.loopback) return false;
  if (a.up === false || b.up === false) return false;
  const ai = ipv4Int(a.ipv4), bi = ipv4Int(b.ipv4);
  if (ai === null || bi === null) return false;
  if (typeof a.prefix !== 'number' || typeof b.prefix !== 'number') return false;
  return (ai & subnetMask(a.prefix)) === (bi & subnetMask(b.prefix));
}

function slowestRate(ifaces) {
  const rates = (ifaces || []).map((i) => i && i.speedBps)
    .filter((x) => typeof x === 'number' && x > 0);
  return rates.length ? Math.min(...rates) : null;
}

function ifaceForAddress(ifaces, ip) {
  const want = ipv4Int(ip);
  if (want === null) return null;
  for (const i of (ifaces || [])) {
    if (!i || i.loopback || i.up === false) continue;
    const mine = ipv4Int(i.ipv4);
    if (mine === null || typeof i.prefix !== 'number') continue;
    if ((mine & subnetMask(i.prefix)) === (want & subnetMask(i.prefix))) return i;
  }
  return null;
}

function topoLinkPath(aIfaces, bIfaces, peerIp) {
  if (peerIp) {
    const via = routeViaFor(peerIp);
    const near = (via && (aIfaces || []).find((i) => i && i.name === via && i.up !== false))
      || ifaceForAddress(aIfaces, peerIp);
    const far = (bIfaces || []).find((i) => i && i.up !== false && i.ipv4 === peerIp) || null;
    if (near && far) return { speedBps: slowestRate([near, far]), near, far };
  }
  let best = null;
  for (const a of (aIfaces || [])) {
    for (const b of (bIfaces || [])) {
      if (!interfacesMeet(a, b)) continue;
      const slow = slowestRate([a, b]);
      if (slow !== null && (best === null || slow > best.speedBps)) {
        best = { speedBps: slow, near: a, far: b };
      }
    }
  }
  return best || { speedBps: null, near: null, far: null };
}

function routeViaFor(ip) {
  const p = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .find((x) => !x.self && x.route && x.route.addr === ip);
  return (p && p.route.via) || null;
}

function peerAddress(id) {
  const self = selfId();
  if (!id || (self && id === self)) return null;
  const p = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .find((x) => !x.self && peerNodeId(x) === id);
  return (p && p.route && p.route.addr) || (p && p.ip) || null;
}

function linkPathFor(link, m, byId) {
  const self = selfId();
  const otherId = link.a === m.id ? link.b : link.a;
  const other = byId.get(otherId) || null;
  const otherIfaces = other ? other.interfaces : null;
  if (!self || m.id === self) {
    const path = topoLinkPath(m.interfaces, otherIfaces, peerAddress(otherId));
    return path;
  }
  if (otherId === self) {
    const path = topoLinkPath(otherIfaces, m.interfaces, peerAddress(m.id));
    return { speedBps: path.speedBps, near: path.far, far: path.near };
  }
  return topoLinkPath(m.interfaces, otherIfaces, null);
}

function ifaceKindName(iface) {
  if (!iface) return null;
  if (iface.kind === 'wifi') return 'Wi-Fi';
  if (iface.kind === 'ethernet') return 'Ethernet';
  if (iface.kind === 'thunderbolt') return 'Thunderbolt';
  return null;
}

function topoLinkSpeed(aIfaces, bIfaces, peerIp) {
  return topoLinkPath(aIfaces, bIfaces, peerIp).speedBps;
}

function fmtSpeed(bps) {
  if (typeof bps !== 'number' || bps <= 0) return null;
  const gb = bps / 1e9;
  if (gb >= 1) return (gb >= 10 ? Math.round(gb) : Math.round(gb * 10) / 10) + ' Gb/s';
  return Math.round(bps / 1e6) + ' Mb/s';
}

function fmtMs(ms) {
  if (typeof ms !== 'number' || !isFinite(ms) || ms < 0) return null;
  return (ms < 10 ? Math.round(ms * 10) / 10 : Math.round(ms)) + ' ms';
}

function topoMissLabel(link) {
  if (!link || link.answered) return 'no link';
  if (link.offline) return 'offline';
  if (link.pending) return '';
  return 'no link';
}

function topoEngineLinkLabel(l, opts = {}) {
  if (l.pipeline) return [l.port, l.transport === 'rdma' ? 'RDMA' : 'TCP'].filter(Boolean).join(' · ');
  const bits = [];
  const { cables, used, short } = cableCounts(l);
  if (cables.length > 1) {
    bits.push((short ? '' : used.length + ' \u00d7 ') + cableKind(l, used));
    bits.push(String(l.transport).toUpperCase());
    const rates = opts.rates === false ? null : fmtCableRates(used);
    if (rates) bits.push(rates);
    if (short) bits.push(used.length + ' of ' + cables.length + ' cables');
    return bits.join(' \u00b7 ');
  }
  if (l.linkLayer) bits.push(l.linkLayer);
  bits.push(String(l.transport).toUpperCase());
  const speed = fmtSpeed(l.linkBps);
  if (speed && opts.rates !== false) bits.push(speed);
  return bits.join(' \u00b7 ');
}

function topoLinkLabel(facts, opts = {}) {
  const bits = [];
  const cables = (facts && facts.cables) || [];
  if (cables.length > 1) {
    bits.push(cables.length + ' \u00d7 ' + cableKind(facts, cables));
    const rates = opts.rates === false ? null : fmtCableRates(cables);
    if (rates) bits.push(rates);
    const rtt = fmtMs(facts.rttMs);
    if (rtt) bits.push(rtt);
    return bits.join(' \u00b7 ');
  }
  const speed = fmtSpeed(facts.speedBps);
  if (speed) bits.push(speed);
  const rtt = fmtMs(facts.rttMs);
  if (rtt) bits.push(rtt);
  return bits.join(' \u00b7 ');
}

function topoCableWord(kind, bps) {
  if (kind === 'Thunderbolt') return typeof bps === 'number' && bps >= 80e9 ? 'TB5' : 'TB';
  return kind;
}

function topoPillText(source, speed, byId) {
  if (!source) return { text: '', plug: false };
  const { cables, used, short } = cableCounts(source);
  const rdma = source.engine && String(source.transport).toLowerCase() === 'rdma' ? ' \u00b7 RDMA' : '';
  if (cables.length > 1) {
    const rate = Math.max(0, ...cables.map((c) => c.bps || 0)) || speed;
    const word = topoCableWord(cableKind(source, cables), rate);
    const count = short ? used.length + ' of ' + cables.length : cables.length + ' \u00d7';
    return { text: count + ' ' + word + rdma, plug: true };
  }
  let kind = source.linkLayer || null;
  if (!kind && source.engine && source.pipeline && /^Thunderbolt/.test(source.port || '')) kind = 'Thunderbolt';
  if (!kind && byId) {
    const m = byId.get(source.a);
    const path = m ? linkPathFor(source, m, byId) : null;
    kind = (path && (ifaceKindName(path.near) || ifaceKindName(path.far))) || null;
  }
  if (kind) return { text: topoCableWord(kind, speed) + rdma, plug: kind !== 'Wi-Fi' };
  return { text: 'Network', plug: false };
}

function topoRoleFor(m, entry, plan) {
  if (!plan.model) return { main: 'No model selected', sub: '' };
  if (plan.leftOut && plan.leftOut.has(m.id)) {
    return { main: 'Left out', sub: memberHint('bring it back') };
  }
  if (plan.pending) return { main: 'Planning…', sub: '' };
  if (!entry) return { main: 'Not used for this model', sub: '' };
  if (plan.mode === 'tensor' && plan.nodes.length > 1) {
    return {
      main: entry.experts != null
        ? entry.experts + ' of ' + entry.expertTotal + ' experts'
        : '1/' + plan.nodes.length + ' of every layer',
      sub: fmtBytes(entry.weights) + (entry.over > 0 ? ', over by ' + fmtBytes(entry.over) : ''),
    };
  }
  if (plan.mode === 'single') {
    if (entry.over > 0) {
      return {
        main: 'Does not fit on this machine',
        sub: fmtBytes(entry.weights) + ' against ' + fmtBytes(entry.room)
          + ' it can hold',
      };
    }
    return {
      main: 'Runs the full model',
      sub: entry.weights > 0 ? fmtBytes(entry.weights) : '',
    };
  }
  if (plan.mode === 'helper' && entry.layers === '0:output') {
    return {
      main: 'Runs the full model',
      sub: entry.weights > 0 ? fmtBytes(entry.weights) : '',
    };
  }
  if (!entry.layers) return { main: 'No layers placed', sub: '' };
  const hit = /^(\d+):(output|\d+)$/.exec(String(entry.layers));
  const range = hit
    ? (hit[2] === 'output' ? (parseInt(hit[1], 10) === plan.blocks - 1
      ? 'layer ' + hit[1] : 'layers ' + hit[1] + '\u2013output') : (hit[1] === hit[2]
      ? 'layer ' + hit[1] : 'layers ' + hit[1] + '\u2013' + hit[2]))
    : String(entry.layers);
  return {
    main: 'Stage ' + entry.stage + ': ' + range,
    sub: fmtBytes(entry.weights) + (entry.over > 0 ? ', over by ' + fmtBytes(entry.over) : ''),
  };
}

function topoShortRole(m, entry, plan) {
  if (plan.leftOut && plan.leftOut.has(m.id)) return 'left out';
  if (m.status === 'offline') return 'offline';
  if (m.status === 'updating') return 'updating';
  if (m.status === 'down') return m.read.why || 'unreachable';
  if (m.status === 'pending') return 'not read yet';
  const taking = receivingRole(m);
  if (taking) return taking;
  if (plan.transition) return plan.transition;
  if (!plan.model) return m.model || m.role;
  if (plan.pending) return 'planning';
  if (!entry && plan.mode === 'helper' && plan.helper && plan.helper.helper === m.id) return 'helper';
  if (!entry) return 'not used';
  if (plan.mode === 'tensor' && plan.nodes.length > 1) {
    return entry.experts != null ? entry.experts + '/' + entry.expertTotal + ' experts'
      : '1/' + plan.nodes.length + ' layers';
  }
  if (plan.mode === 'helper' && entry.layers === '0:output')
    return entry.over > 0 ? 'main · does not fit' : 'main · full model';
  if (plan.mode === 'single')
    return entry.over > 0 ? 'does not fit' : 'full model';
  if (!entry.layers) return 'no layers';
  const hit = /^(\d+):(output|\d+)$/.exec(String(entry.layers));
  if (plan.mode === 'helper' && hit && hit[2] !== 'output') {
    if (hit[1] === '0') return 'helper \u00b7 first ' + (Number(hit[2]) + 1) + ' layers';
    return hit[1] === hit[2] ? 'helper \u00b7 layer ' + hit[1] : 'helper \u00b7 layers ' + hit[1] + '\u2013' + hit[2];
  }
  if (!hit) return String(entry.layers);
  if (hit[2] === 'output') return 'layers ' + hit[1] + '\u2013out';
  return 'layers ' + hit[1] + '\u2013' + hit[2];
}

const TOPO_RING = {
  3: { rx: 190, ry: 130, start: -90 },
  4: { rx: 200, ry: 136, start: -135 },
  5: { rx: 225, ry: 150, start: -90 },
  6: { rx: 235, ry: 148, start: -120 },
  7: { rx: 265, ry: 195, start: -90 },
  8: { rx: 270, ry: 205, start: -90 },
};
const TOPO_CX = 320, TOPO_CY = 222;
const TOPO_CARD_W = 164, TOPO_CARD_H = 104, TOPO_TAG_H = 18;
const TOPO_COL_STEP = 256, TOPO_ROW_STEP = 200, TOPO_LANE_GAP = 14;
const TOPO_CARD_ROWS = { 3: [1, 2], 4: [2, 2], 5: [2, 3], 6: [3, 3], 7: [3, 4], 8: [4, 4] };
function topoCardSize(m) {
  return { w: TOPO_CARD_W, h: TOPO_CARD_H + (m && m.self ? TOPO_TAG_H : 0) };
}
function topoCardReach(ux, uy, size, gap) {
  const tx = Math.abs(ux) < 1e-6 ? Infinity : (size.w / 2) / Math.abs(ux);
  const ty = Math.abs(uy) < 1e-6 ? Infinity : (size.h / 2) / Math.abs(uy);
  return Math.min(tx, ty) + gap;
}
const TOPO_FULL_MAX = 8;
const TOPO_MAP_MAX = 16;
const RING_SPIN_S = 12;
document.documentElement.style.setProperty('--ring-spin', RING_SPIN_S + 's');

function topoLayout(n) {
  const pos = [];
  if (n === 0) return { tier: 'empty', pos };
  if (n > TOPO_MAP_MAX) return { tier: 'list', pos };
  if (n <= TOPO_FULL_MAX) {
    if (n === 1) {
      pos.push({ x: TOPO_CX, y: TOPO_CY });
    } else if (n === 2) {
      pos.push({ x: TOPO_CX - 150, y: TOPO_CY }, { x: TOPO_CX + 150, y: TOPO_CY });
    } else {
      const rows = TOPO_CARD_ROWS[n];
      rows.forEach((count, r) => {
        const y = TOPO_CY + (r - (rows.length - 1) / 2) * TOPO_ROW_STEP;
        const xs = [];
        for (let c = 0; c < count; c++) xs.push(TOPO_CX + (c - (count - 1) / 2) * TOPO_COL_STEP);
        if (r % 2 === 1) xs.reverse();
        for (const x of xs) pos.push({ x, y });
      });
    }
    return { tier: 'full', pos, r: 40, fw: TOPO_CARD_W / 2, ftop: TOPO_CARD_H / 2 + TOPO_TAG_H,
             fbot: TOPO_CARD_H / 2 };
  }
  const cols = 4, colStep = 150, rowStep = 118;
  const x0 = TOPO_CX - (cols - 1) * colStep / 2;
  for (let i = 0; i < n; i++) {
    const row = Math.floor(i / cols);
    let c = i % cols;
    if (row % 2 === 1) c = cols - 1 - c;
    pos.push({ x: x0 + c * colStep, y: 56 + row * rowStep });
  }
  return { tier: 'compact', pos, r: 20, fw: 62, ftop: 32, fbot: 59 };
}

const TOPO_ELBOW_R = 20;
const TOPO_PORT_GAP = 22;

function topoRouteSides(kind, a, b) {
  const h = b.x >= a.x ? ['R', 'L'] : ['L', 'R'];
  const v = b.y >= a.y ? ['B', 'T'] : ['T', 'B'];
  if (kind === 'over') return ['T', 'T'];
  if (kind === 'h' || kind === 'hvh') return h;
  if (kind === 'v' || kind === 'vhv') return v;
  if (kind === 'hv') return [h[0], v[1]];
  return [v[0], h[1]];
}

function topoRoute(a, b, sa, sb, others, oa = 0, ob = 0, laneY = null) {
  const g = 3, R = TOPO_ELBOW_R;
  const dx = b.x - a.x, dy = b.y - a.y;
  const sx = dx < 0 ? -1 : 1, sy = dy < 0 ? -1 : 1;
  const ax = Math.abs(dx), ay = Math.abs(dy);
  const m = 12;
  const clear = (pts) => !others.some((r) => {
    for (let i = 0; i + 1 < pts.length; i++) {
      const x1 = Math.min(pts[i][0], pts[i + 1][0]), x2 = Math.max(pts[i][0], pts[i + 1][0]);
      const y1 = Math.min(pts[i][1], pts[i + 1][1]), y2 = Math.max(pts[i][1], pts[i + 1][1]);
      if (x2 > r.x1 - m && x1 < r.x2 + m && y2 > r.y1 - m && y1 < r.y2 + m) return true;
    }
    return false;
  });
  let kind = null, pts = null;
  const ex = [a.x + sx * (sa.w / 2 + g), b.x - sx * (sb.w / 2 + g)];
  const ey = [a.y + sy * (sa.h / 2 + g), b.y - sy * (sb.h / 2 + g)];
  if (ay < 6 && ax > (sa.w + sb.w) / 2 + 2 * g) {
    const y = (a.y + b.y) / 2;
    const t = oa === ob ? [[ex[0], y + oa], [ex[1], y + oa]]
      : [[ex[0], y + oa], [(ex[0] + ex[1]) / 2, y + oa], [(ex[0] + ex[1]) / 2, y + ob], [ex[1], y + ob]];
    if (clear(t)) { kind = t.length === 2 ? 'h' : 'hvh'; pts = t; }
    else {
      const topA = a.y - sa.h / 2 - g, topB = b.y - sb.h / 2 - g;
      const lane = laneY !== null ? laneY : Math.min(topA, topB) - 22 + Math.min(oa, ob, 0);
      const u = [[a.x + oa, topA], [a.x + oa, lane], [b.x + ob, lane], [b.x + ob, topB]];
      if (clear(u)) { kind = 'over'; pts = u; }
    }
  } else if (ax < 6 && ay > (sa.h + sb.h) / 2 + 2 * g) {
    const x = (a.x + b.x) / 2;
    const midY = (ey[0] + ey[1]) / 2;
    const t = oa === ob ? [[x + oa, ey[0]], [x + oa, ey[1]]]
      : [[x + oa, ey[0]], [x + oa, midY], [x + ob, midY], [x + ob, ey[1]]];
    if (clear(t)) { kind = t.length === 2 ? 'v' : 'vhv'; pts = t; }
  } else {
    if (ax > sa.w / 2 + R && ay > sb.h / 2 + R) {
      const t = [[ex[0], a.y + oa], [b.x + ob, a.y + oa], [b.x + ob, ey[1]]];
      if (clear(t)) { kind = 'hv'; pts = t; }
    }
    if (!pts && ay > sa.h / 2 + R && ax > sb.w / 2 + R) {
      const t = [[a.x + oa, ey[0]], [a.x + oa, b.y + ob], [ex[1], b.y + ob]];
      if (clear(t)) { kind = 'vh'; pts = t; }
    }
  }
  if (!pts && ax > (sa.w + sb.w) / 2 + 2 * g + 8) {
    const midX = (a.x + b.x) / 2 + (dx * dy > 0 ? -7 : 7);
    const t = [[ex[0], a.y + oa], [midX, a.y + oa], [midX, b.y + ob], [ex[1], b.y + ob]];
    if (clear(t)) { kind = 'hvh'; pts = t; }
  }
  if (!pts && ay > (sa.h + sb.h) / 2 + 2 * g + 8) {
    const mid = laneY !== null ? laneY : (a.y + b.y) / 2 + (sx > 0 ? -7 : 7);
    const t = [[a.x + oa, ey[0]], [a.x + oa, mid], [b.x + ob, mid], [b.x + ob, ey[1]]];
    if (clear(t)) { kind = 'vhv'; pts = t; }
  }
  if (!pts) return null;
  const shift = (o) => {
    if (kind === 'hvh') return [[pts[0][0], pts[0][1] + o], [pts[1][0] + o, pts[1][1] + o],
                                [pts[2][0] + o, pts[2][1] + o], [pts[3][0], pts[3][1] + o]];
    if (kind === 'vhv' || kind === 'over') return [[pts[0][0] + o, pts[0][1]], [pts[1][0] + o, pts[1][1] + o],
                                [pts[2][0] + o, pts[2][1] + o], [pts[3][0] + o, pts[3][1]]];
    if (kind === 'h') return pts.map((q) => [q[0], q[1] + o]);
    if (kind === 'v') return pts.map((q) => [q[0] + o, q[1]]);
    if (kind === 'hv') return [[pts[0][0], pts[0][1] + o], [pts[1][0] + o, pts[1][1] + o], [pts[2][0] + o, pts[2][1]]];
    return [[pts[0][0] + o, pts[0][1]], [pts[1][0] + o, pts[1][1] + o], [pts[2][0], pts[2][1] + o]];
  };
  let legIndex = 0, best = -1;
  for (let i = 0; i + 1 < pts.length; i++) {
    const len = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
    if (len > best) { best = len; legIndex = i; }
  }
  const leg = { x1: pts[legIndex][0], y1: pts[legIndex][1], x2: pts[legIndex + 1][0], y2: pts[legIndex + 1][1] };
  return { kind, pts, shift, leg, legIndex };
}

function topoRound(pts, r) {
  const f = (v) => v.toFixed(1);
  let d = 'M' + f(pts[0][0]) + ' ' + f(pts[0][1]);
  for (let i = 1; i + 1 < pts.length; i++) {
    const c = pts[i], p = pts[i - 1], n = pts[i + 1];
    const lp = Math.hypot(p[0] - c[0], p[1] - c[1]) || 1, ln = Math.hypot(n[0] - c[0], n[1] - c[1]) || 1;
    const rr = Math.min(r, lp / 2, ln / 2);
    d += 'L' + f(c[0] + (p[0] - c[0]) / lp * rr) + ' ' + f(c[1] + (p[1] - c[1]) / lp * rr)
      + 'Q' + f(c[0]) + ' ' + f(c[1])
      + ' ' + f(c[0] + (n[0] - c[0]) / ln * rr) + ' ' + f(c[1] + (n[1] - c[1]) / ln * rr);
  }
  const last = pts[pts.length - 1];
  return d + 'L' + f(last[0]) + ' ' + f(last[1]);
}

function topoSegment(a, b, padA, padB) {
  const dx = b.x - a.x, dy = b.y - a.y;
  const d = Math.hypot(dx, dy) || 1;
  const ux = dx / d, uy = dy / d;
  return { x1: a.x + ux * padA, y1: a.y + uy * padA, x2: b.x - ux * padB, y2: b.y - uy * padB };
}

const topoWidthMemo = new Map();
function topoTextWidth(text, cls) {
  const key = cls + '\u0000' + text;
  if (topoWidthMemo.has(key)) return topoWidthMemo.get(key);
  let w = 0;
  const svg = $('topo-graph');
  if (svg && typeof svg.getScreenCTM === 'function') {
    const probe = svgEl('text', { class: cls, visibility: 'hidden' }, text);
    svg.append(probe);
    try { w = probe.getComputedTextLength(); } catch (e) { w = 0; }
    probe.remove();
  }
  topoWidthMemo.set(key, w);
  return w;
}

function topoPlaceLabel(segment, boxes, labelW, taken, onWire = false) {
  const dx = segment.x2 - segment.x1, dy = segment.y2 - segment.y1;
  const d = Math.hypot(dx, dy) || 1, nx = -dy / d, ny = dx / d;
  const along = [0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.18, 0.82];
  const offs = onWire ? [0] : [0, 15, -15, 28, -28, 42, -42];
  const hw = labelW / 2 + 4, hh = 8;
  const hit = (x, y, list) => {
    let area = 0;
    for (const b of list) {
      const w = Math.min(x + hw, b.x2) - Math.max(x - hw, b.x1);
      const h = Math.min(y + hh, b.y2) - Math.max(y - hh, b.y1);
      if (w > 0 && h > 0) area += w * h;
    }
    return area;
  };
  let best = null;
  for (const t of along) {
    for (const o of offs) {
      const x = segment.x1 + dx * t + nx * o;
      const y = segment.y1 + dy * t + ny * o;
      const score = (hit(x, y, boxes) + hit(x, y, taken)) * 100
        + Math.abs(t - 0.5) * 20 + (o ? 4 : 0);
      if (!best || score < best.score) best = { x, y, o, score };
    }
  }
  return best;
}

function renderTopology(benchmark = null) {
  topoWidthMemo.clear();
  const ids = topoClusterIds();
  const machines = ids.map(topoMachine);
  const byId = new Map(machines.map((m) => [m.id, m]));
  const layout = topoLayout(machines.length);
  const links = topoLinks().filter((l) => byId.has(l.a) && byId.has(l.b));
  const runs = clusterRuns();
  const insts = clusterInstances();
  const onBench = !!benchmark;
  const answer = onBench ? benchmark.answer : mainAnswer();
  const plan = onBench ? benchmark.plan : (planOf(answer) || emptyPlan());
  const picked = answer ? answer.picked : ui.node;
  const benchNow = onBench ? benchmark.running : null;
  const benchId = benchNow && benchNow.brief ? benchNow.brief.id : null;
  const benchRun = benchId ? runs.find((r) => r.machines.some(
    (m) => m.inst && m.inst.benchmark === benchId)) : null;
  const shownRuns = onBench ? (benchRun ? [benchRun] : []) : runs;
  const ownRun = onBench ? benchRun
    : runs.find((r) => r.machines.some((m) => m.self)) || null;
  const sel = selectedRow();
  const selModel = (plan.model && plan.model.id) || (sel && (sel.blend || sel.id)) || ui.selected;
  const startingThis = !onBench && (
    (typeof ui.busyAction === 'string' && ui.busyAction.startsWith('run:'))
    || pendingRemoteStart(plan.model || sel, leaderNode())
    || shownRuns.some((r) => runPending(r) && (
      r.missing
      || r.machines.some((m) => m.inst && m.inst.awaited)
      || (selModel && r.model === selModel)
    ))
  );
  const peerStoppingThis = machines.some((m) => {
    const p = m.self ? null : topoPeer(m.id);
    const inst = m.self ? ((sup && sup.instance) || null) : (((p && peerPayload(p)) || {}).instance || null);
    return !!inst && inst.state === 'stopping' && (!selModel || !inst.modelId || inst.modelId === selModel);
  });
  const stoppingThis = !onBench && (
    ui.busyAction === 'stop'
    || peerStoppingThis
    || shownRuns.some((r) => runStopping(r) && (
      selModel && r.model === selModel
    ))
  );
  const transitionState = startingThis ? 'starting' : (stoppingThis ? 'stopping' : null);
  const activePlan = transitionState ? Object.assign(emptyPlan(), { transition: transitionState }) : plan;
  const drawn = ownRun
    ? Object.assign(runAsPlan(ownRun, machines), !onBench && !transitionState && launchBesideRuns() ? { beside: plan } : {})
    : activePlan;

  const hoverRow = ui.pickerOpen && !ownRun && !transitionState && !(onBench && (benchmark.active || benchBusy === 'run'))
    ? ui.modelHover : null;
  const previewAnswer = !hoverRow ? null : onBench ? benchPreviewAnswer(hoverRow.id, benchmark)
    : planAnswer('preview', { preview: hoverRow.id });
  const previewPlan = previewAnswer && previewAnswer.plan && previewAnswer.plan.model === hoverRow.id
    ? planOf(previewAnswer) : null;
  const nodePlan = previewPlan
    ? (onBench ? previewPlan : Object.assign({}, drawn, { per: previewPlan.per, mode: previewPlan.mode }))
    : drawn;

  if (!byId.has(ui.node)) ui.node = machines.length ? machines[0].id : null;
  const benchLeadId = onBench && benchRun
    ? ((benchRun.coordinator || benchRun.machines[0]) || {}).id || null : null;
  const shownId = (benchLeadId && !ui.leaderPicked && byId.has(benchLeadId))
    ? benchLeadId
    : ((!ownRun && !ui.leaderPicked && picked && byId.has(picked)) ? picked : ui.node);

  const isMap = layout.tier === 'full' || layout.tier === 'compact';
  const hasList = layout.tier === 'list';
  $('topo-layout').classList.toggle('is-solo', !isMap && !hasList);
  $('topo-graph').hidden = !isMap;
  renderTopoRun(onBench ? [] : shownRuns);
  renderTopoState(layout.tier, machines, links, onBench ? nodePlan : drawn, shownRuns, insts, picked);
  if (isMap) renderTopoGraph(machines, layout, links, nodePlan, byId, shownRuns, insts, picked, shownId);
  else clear($('topo-graph'));
  $('topo-legend-wrap').hidden = !isMap;
  if (isMap) renderTopoLegend(layout);
  const planShown = !transitionState && (!ownRun || onBench || launchBesideRuns());
  $('topo-plan').hidden = !planShown;
  if (planShown) renderTopoPlan(plan, byId, onBench ? [] : shownRuns, answer, !!(onBench && benchmark.active));
  else $('topo-save-blend').hidden = true;
  revealRestore();
  renderTopoSide((isMap || hasList) ? (byId.get(shownId) || null) : null,
                 activePlan, links, byId, runs);

  const note = $('topo-note');
  if (note && awaitingFirstAnswer()) {
    note.textContent = '';
  } else if (note) {
    const n = machines.length;
    const up = links.filter((l) => l.answered).length;
    const down = links.length - up;
    const tp = ((state && state.engine) || {}).tp || null;
    note.textContent = n + (n === 1 ? ' machine' : ' machines')
      + (links.length
        ? ' \u00b7 ' + up + ' link' + (up === 1 ? '' : 's')
          + (down ? ' \u00b7 ' + down + ' down' : '')
        : '')
      + (tp && tp.enabled ? ' \u00b7 ' + (tp.transport || 'tp') : '');
    note.title = note.textContent;
  }
}

function renderTopoState(tier, machines, links, plan, runs, insts, picked) {
  const box = $('topo-state');
  clear(box);
  if (tier !== 'empty' && tier !== 'list') { box.hidden = true; return; }
  if (tier === 'empty' && awaitingFirstAnswer()) {
    box.hidden = false;
    box.classList.remove('has-list');
    const waiting = el('div', 'topo-state-body');
    waiting.setAttribute('role', 'status');
    waiting.setAttribute('aria-label', 'Reading this machine');
    waiting.append(waitMark('topo-wait-mark'));
    box.append(waiting);
    return;
  }
  box.hidden = false;
  box.classList.toggle('has-list', tier === 'list');
  const inner = el('div', 'topo-state-body');
  if (tier === 'empty') {
    inner.append(el('h2', null, 'No cluster here'));
    inner.append(el('p', null, 'This server doesn\'t report the machines on your network. '
      + 'Machines running the cluster service will show up here, along with what each one is holding.'));
  } else {
    const free = machines.reduce((sum, m) => sum + (measured(m.memFree) || 0), 0);
    inner.append(el('h2', null, machines.length + ' machines is more than the map can show clearly'));
    inner.append(el('p', null, 'The map stops at ' + TOPO_MAP_MAX
      + ' machines so each ring stays big enough to read. Every machine is listed '
      + 'here, with what it\'s holding and what this plan gives it.'));
    const stats = el('div', 'topo-state-stats');
    for (const [value, label] of [[machines.length, 'machines'],
                                  [links.filter((l) => l.answered).length, 'links'],
                                  [Math.round(free / GIB), 'GiB free']]) {
      const cell = el('div');
      cell.append(el('b', null, value));
      cell.append(el('span', null, label));
      stats.append(cell);
    }
    inner.append(stats);

    const list = el('ul', 'topo-machines');
    for (const m of machines) {
      const entry = plan.per.get(m.id) || null;
      const avail = measured(m.memFree);
      const li = el('li');
      const inPlan = !(plan.leftOut && plan.leftOut.has(m.id));
      const leading = m.id === picked;
      const takesPart = inPlan && !leading && plan.mode !== 'single';
      const mine = runs.find((r) => r.machines.some((x) => x.id === m.id)) || null;
      const inRun = mine ? mine.machines.find((x) => x.id === m.id) || null : null;
      const btn = el('button', 'topo-machine' + (inPlan ? '' : ' is-out')
        + (takesPart ? ' is-member' : '')
        + (inRun ? ' is-running' : ''));
      btn.type = 'button';
      btn.style.setProperty('--nc', 'var(--node-' + m.colour + ')');
      btn.setAttribute('aria-pressed', String(inPlan));
      if (m.id === ui.node) btn.setAttribute('aria-current', 'true');
      btn.append(el('span', 'topo-machine-dot'));
      btn.append(el('span', 'topo-machine-name', m.label));
      btn.append(el('span', 'topo-machine-chip', m.chip || 'unknown chip'));
      btn.append(el('span', 'topo-machine-mem',
        avail === null ? DASH : fmtBytes(avail) + ' free'));
      const rowRole = (mine ? runShortRole(mine, m)
        : (insts && insts.get(m.id)) ? instShortRole(insts.get(m.id))
        : topoShortRole(m, entry, plan));
      const roleEl = el('span', 'topo-machine-role', rowRole);
      if (inRun || (insts && insts.get(m.id))) roleEl.classList.add('is-running');
      btn.append(roleEl);
      btn.title = [m.label, m.role, topoShortRole(m, entry, plan),
                   memberHint('take it out or put it back')]
        .filter(Boolean).join(' \u00b7 ');
      const hold = memberHold(() => {
        if (plan.run && runOf(runs, m.id)) { ui.node = m.id; if (ui.tab === 'bench') ui.leaderPicked = true; }
        else if (plan.run || (ui.tab === 'bench' && benchBusyNodeIds().has(m.id))) setLeader(m.id);
        else if (!mine) holdPress(m.id);
        renderAll();
      });
      hold.arm(btn);
      btn.addEventListener('click', (e) => {
        if (hold.swallowed()) return;
        if (plan.run && runOf(runs, m.id)) { ui.node = m.id; if (ui.tab === 'bench') ui.leaderPicked = true; }
        else if (plan.run || (ui.tab === 'bench' && benchBusyNodeIds().has(m.id))) setLeader(m.id);
        else if (shownPlacement() === 'helper' && !(e && (e.shiftKey || e.metaKey))) helperTap(m.id);
        else if ((e && (e.shiftKey || e.metaKey)) || tapToggles()) toggleMember(m.id);
        else setLeader(m.id);
        renderAll();
      });
      li.append(btn);
      list.append(li);
    }
    inner.append(list);
  }
  box.append(inner);
}

function topoTips(svg) {
  if (svg.dataset.tips) return;
  svg.dataset.tips = '1';
  const tip = el('div', 'topo-tip');
  tip.hidden = true;
  document.body.append(tip);
  svg.addEventListener('pointermove', (e) => {
    const host = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!host) { tip.hidden = true; return; }
    const text = host.getAttribute('data-tip');
    if (tip.textContent !== text) tip.textContent = text;
    tip.hidden = false;
    const left = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    const top = e.clientY + 16 + tip.offsetHeight > window.innerHeight
      ? e.clientY - tip.offsetHeight - 10 : e.clientY + 16;
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = top + 'px';
  });
  svg.addEventListener('pointerleave', () => { tip.hidden = true; });
}

function renderTopoGraph(machines, layout, links, plan, byId, runs, insts, picked, shownId) {
  const svg = $('topo-graph');
  clear(svg);
  topoTips(svg);
  const pos = layout.pos;
  const compact = layout.tier === 'compact';

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  pos.forEach((p) => {
    minX = Math.min(minX, p.x - layout.fw); maxX = Math.max(maxX, p.x + layout.fw);
    minY = Math.min(minY, p.y - layout.ftop); maxY = Math.max(maxY, p.y + layout.fbot);
  });
  const pad = 22;
  const vbW = Math.max(640, maxX - minX + 2 * pad);
  const vbH = Math.max(300, maxY - minY + 2 * pad);
  svg.setAttribute('viewBox', [
    (minX + maxX) / 2 - vbW / 2, (minY + maxY) / 2 - vbH / 2, vbW, vbH,
  ].map((n) => n.toFixed(1)).join(' '));

  const defs = svgEl('defs');
  const marker = svgEl('marker', {
    id: 'topo-arrow', viewBox: '0 0 10 10', refX: 8, refY: 5,
    markerUnits: 'userSpaceOnUse', markerWidth: 11, markerHeight: 11,
    orient: 'auto-start-reverse',
  });
  marker.append(svgEl('path', { d: 'M0 0L10 5L0 10z', class: 'topo-arrow-head' }));
  defs.append(marker);
  svg.append(defs);

  const active = new Map();
  const required = new Map();
  const markLinks = (p) => {
    const staged = machines
      .map((m) => ({ m, entry: p.per.get(m.id) }))
      .filter((x) => x.entry && x.entry.stage)
      .sort((a, b) => a.entry.stage - b.entry.stage);
    if (p.mode === 'tensor' && p.nodes.length > 1) {
      for (let i = 0; i < staged.length; i++) {
        for (let j = i + 1; j < staged.length; j++) {
          const key = topoPairKey(staged[i].m.id, staged[j].m.id);
          required.set(key, [staged[i].m.id, staged[j].m.id]);
          if (p.ok) active.set(key, true);
        }
      }
    } else if ((p.mode === 'pipeline' || p.mode === 'helper') && staged.length > 1) {
      for (let i = 0; i + 1 < staged.length; i++) {
        const key = topoPairKey(staged[i].m.id, staged[i + 1].m.id);
        required.set(key, [staged[i].m.id, staged[i + 1].m.id]);
        if (p.ok) active.set(key, true);
      }
    }
  };
  markLinks(plan);
  if (plan.beside) markLinks(plan.beside);

  const drawn = new Map();
  for (const l of links) {
    const key = topoPairKey(l.a, l.b);
    drawn.set(key, {
      a: l.a, b: l.b, answered: !!l.answered,
      kind: l.answered ? (active.has(key) ? 'act' : 'dim') : 'miss',
      transport: l.transport || null,
      failed: !!l.failed,
      required: required.has(key),
    });
  }
  for (const [key, pair] of required) {
    const existing = drawn.get(key);
    if (existing && existing.answered) continue;
    drawn.set(key, { a: pair[0], b: pair[1], answered: false, kind: 'miss' });
  }

  const order = { dim: 0, miss: 1, act: 2 };
  const list = [...drawn.values()].sort((x, y) => order[x.kind] - order[y.kind]);
  const boxes = [];
  machines.forEach((m, i) => {
    const p = pos[i];
    if (layout.tier === 'full') {
      const sz = topoCardSize(m);
      boxes.push({ x1: p.x - sz.w / 2 - 3, x2: p.x + sz.w / 2 + 3, y1: p.y - sz.h / 2 - 3, y2: p.y + sz.h / 2 + 3 });
      return;
    }
    boxes.push({ x1: p.x - layout.r - 3, x2: p.x + layout.r + 3, y1: p.y - layout.r - 3, y2: p.y + layout.r + 3 });
    const cap = topoCaptionLines(m, compact, plan, runs, insts);
    const half = Math.max(
      topoTextWidth(cap.name, 'topo-name'),
      compact ? 0 : topoTextWidth(cap.chip, 'topo-chip'),
      topoTextWidth(cap.role, 'topo-role'),
    ) / 2 + 6;
    boxes.push({ x1: p.x - half, x2: p.x + half, y1: p.y + layout.r + (compact ? 8 : 14), y2: p.y + layout.fbot });
  });

  const selected = plan.run ? plan.leaderId : picked;
  const index = new Map(machines.map((m, i) => [m.id, i]));
  const labels = svgEl('g');
  const placedLabels = [];
  const routeOf = new Map();
  if (layout.tier === 'full') {
    const others = (ia, ib) => boxes.filter((_, k) => k !== ia && k !== ib);
    const ports = new Map();
    const first = [];
    for (const l of list) {
      const ia = index.get(l.a), ib = index.get(l.b);
      if (ia === undefined || ib === undefined) continue;
      const sa = topoCardSize(byId.get(l.a)), sb = topoCardSize(byId.get(l.b));
      const r0 = topoRoute(pos[ia], pos[ib], sa, sb, others(ia, ib));
      if (!r0) continue;
      const key = topoPairKey(l.a, l.b);
      const sides = topoRouteSides(r0.kind, pos[ia], pos[ib]);
      first.push({ ia, ib, sa, sb, key });
      [[l.a, sides[0], pos[ib], 'a'], [l.b, sides[1], pos[ia], 'b']].forEach(([id, side, far, end]) => {
        const k = id + ':' + side;
        if (!ports.has(k)) ports.set(k, []);
        ports.get(k).push({ key, end, along: side === 'L' || side === 'R' ? far.y : far.x });
      });
    }
    const off = new Map();
    for (const used of ports.values()) {
      used.sort((x, y) => x.along - y.along);
      used.forEach((p, k) => off.set(p.key + ':' + p.end, (k - (used.length - 1) / 2) * TOPO_PORT_GAP));
    }
    const gaps = new Map();
    for (const f of first) {
      f.oa = off.get(f.key + ':a') || 0;
      f.ob = off.get(f.key + ':b') || 0;
      const r = topoRoute(pos[f.ia], pos[f.ib], f.sa, f.sb, others(f.ia, f.ib), f.oa, f.ob)
        || topoRoute(pos[f.ia], pos[f.ib], f.sa, f.sb, others(f.ia, f.ib));
      routeOf.set(f.key, r);
      if (r && (r.kind === 'vhv' || r.kind === 'over')) {
        const g = Math.round(r.pts[1][1] / 60);
        if (!gaps.has(g)) gaps.set(g, []);
        gaps.get(g).push({ f, y: r.pts[1][1], x: (r.pts[1][0] + r.pts[2][0]) / 2 });
      }
    }
    for (const lanes of gaps.values()) {
      if (lanes.length < 2) continue;
      const centre = lanes.reduce((t, l) => t + l.y, 0) / lanes.length;
      lanes.sort((p, q) => p.x - q.x);
      lanes.forEach((l, k) => {
        const y = centre + (k - (lanes.length - 1) / 2) * TOPO_LANE_GAP;
        const r = topoRoute(pos[l.f.ia], pos[l.f.ib], l.f.sa, l.f.sb, others(l.f.ia, l.f.ib), l.f.oa, l.f.ob, y);
        if (r && (r.kind === 'vhv' || r.kind === 'over')) routeOf.set(l.f.key, r);
      });
    }
  }
  for (const l of list) {
    const ia = index.get(l.a), ib = index.get(l.b);
    if (ia === undefined || ib === undefined) continue;
    const a = pos[ia], b = pos[ib];
    const focused = l.a === selected || l.b === selected;
    if (compact && !focused && l.kind !== 'act') continue;
    const isAct = l.kind === 'act';
    const isMiss = l.kind === 'miss';
    let segment;
    if (layout.tier === 'full') {
      const dx0 = b.x - a.x, dy0 = b.y - a.y, d0 = Math.hypot(dx0, dy0) || 1;
      const ux = dx0 / d0, uy = dy0 / d0;
      segment = topoSegment(a, b,
        topoCardReach(ux, uy, topoCardSize(byId.get(l.a)), 3),
        topoCardReach(ux, uy, topoCardSize(byId.get(l.b)), 3));
    } else {
      const linkPad = layout.r + 9;
      segment = topoSegment(a, b, linkPad, linkPad);
    }
    const route = layout.tier === 'full' ? (routeOf.get(topoPairKey(l.a, l.b)) || null) : null;
    const labelSeg = route ? route.leg : segment;
    const engineLink = links.find((x) => x.engine && topoPairKey(x.a, x.b) === topoPairKey(l.a, l.b));
    const speed = engineLink
      ? engineLink.linkBps
      : pairLinkRate(l.a, (byId.get(l.a) || {}).interfaces,
                     l.b, (byId.get(l.b) || {}).interfaces);
    const linkClass = 'topo-link is-' + l.kind + (focused ? ' is-foc' : '')
      + (l.failed ? ' is-failed' : '') + (route ? ' is-wire' : '');
    const source = links.find((x) => topoPairKey(x.a, x.b) === topoPairKey(l.a, l.b));
    const strands = !isMiss && source && source.cables && source.cables.length > 1 ? source.cables : null;
    const short = !!(source && cableCounts(source).short);
    const linkText = isMiss
      ? topoMissLabel(source)
      : (source && source.engine
        ? topoEngineLinkLabel(source)
        : topoLinkLabel({ speedBps: speed, rttMs: source ? source.rttMs : null,
                          cables: source ? source.cables : null }));
    if (route) {
      const failTitle = (host) => {
        if (!l.failed) return;
        host.append(svgEl('title', null, 'The link between the machines failed.'));
      };
      if (isMiss) {
        const L = route.leg, ll = Math.hypot(L.x2 - L.x1, L.y2 - L.y1) || 1;
        const ux = (L.x2 - L.x1) / ll, uy = (L.y2 - L.y1) / ll, nx = -uy, ny = ux;
        const mx = (L.x1 + L.x2) / 2, my = (L.y1 + L.y2) / 2;
        const half = 7, apart = 3, tilt = 0.55;
        const sl = Math.hypot(nx + ux * tilt, ny + uy * tilt) || 1;
        const kx = (nx + ux * tilt) / sl, ky = (ny + uy * tilt) / sl;
        const reach = apart + Math.abs(kx * ux + ky * uy) * half + 3;
        const pa = [mx - ux * reach, my - uy * reach], pb = [mx + ux * reach, my + uy * reach];
        const P = route.pts;
        const li = route.legIndex;
        const one = [P.slice(0, li + 1).concat([pa]), [pb].concat(P.slice(li + 1))];
        const halves = svgEl('path', { class: linkClass, 'stroke-width': '1.3',
          d: one.map((q) => topoRound(q, TOPO_ELBOW_R)).join('') });
        const stroke = (o) => {
          const cx = mx + ux * o, cy = my + uy * o;
          return 'M' + (cx - kx * half).toFixed(1) + ' ' + (cy - ky * half).toFixed(1)
            + 'L' + (cx + kx * half).toFixed(1) + ' ' + (cy + ky * half).toFixed(1);
        };
        svg.append(halves);
        svg.append(svgEl('path', { class: 'topo-link-break', d: stroke(-apart) + stroke(apart), 'stroke-width': '1.4' }));
      } else if (strands) {
        const g = svgEl('g', { class: 'topo-cables' });
        const gap = 6;
        strands.forEach((c, k) => {
          const left = c.used === false;
          g.append(svgEl('path', {
            class: 'topo-link is-wire is-' + (left ? 'dim' : l.kind) + (focused ? ' is-foc' : '')
              + (l.failed ? ' is-failed' : ''),
            d: topoRound(route.shift((k - (strands.length - 1) / 2) * gap), TOPO_ELBOW_R),
            'stroke-width': '1.75',
          }));
        });
        if (isAct) {
          g.append(svgEl('path', { class: 'topo-cables-axis', d: topoRound(route.pts, TOPO_ELBOW_R) }));
        }
        failTitle(g);
        svg.append(g);
      } else {
        const path = svgEl('path', {
          class: linkClass, d: topoRound(route.pts, TOPO_ELBOW_R),
          'stroke-width': '1.75',
        });
        failTitle(path);
        svg.append(path);
      }
      const tip = [l.failed ? 'The link between the machines failed' : null, linkText]
        .filter(Boolean).join(' \u00b7 ');
      if (tip) {
        svg.append(svgEl('path', { class: 'topo-wire-hit', d: topoRound(route.pts, TOPO_ELBOW_R),
          'data-tip': tip }));
      }
    } else {
    const line = svgEl('line', {
      class: linkClass,
      x1: segment.x1.toFixed(1), y1: segment.y1.toFixed(1),
      x2: segment.x2.toFixed(1), y2: segment.y2.toFixed(1),
      'stroke-width': isMiss ? 1.3 : (1.4 + (speed ? (speed / 1e9) / 80 * 2.8 : 0)).toFixed(1),
    });
    if (isAct) {
      line.setAttribute('marker-end', 'url(#topo-arrow)');
      if (plan.mode === 'tensor' && plan.nodes.length > 1) {
        line.setAttribute('marker-start', 'url(#topo-arrow)');
      }
    }
    if (l.failed) {
      const title = svgEl('title');
      title.textContent = 'The link between the machines failed.';
      line.append(title);
    }
    if (isMiss) {
      const dx = segment.x2 - segment.x1, dy = segment.y2 - segment.y1;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len, uy = dy / len;
      const nx = -uy, ny = ux;
      const mx = (segment.x1 + segment.x2) / 2, my = (segment.y1 + segment.y2) / 2;
      const half = Math.max(5, Math.round(layout.r * 0.11));
      const apart = Math.max(3, Math.round(half * 0.45));
      const tilt = 0.55;
      const ssx = nx + ux * tilt, ssy = ny + uy * tilt;
      const sl = Math.hypot(ssx, ssy) || 1;
      const kx = ssx / sl, ky = ssy / sl;
      const reach = apart + Math.abs(kx * ux + ky * uy) * half + 3;
      const ax = mx - ux * reach, ay = my - uy * reach;
      const bx = mx + ux * reach, by = my + uy * reach;
      const f = (v) => v.toFixed(1);
      const stroke = (o) => {
        const cx = mx + ux * o, cy = my + uy * o;
        return 'M' + f(cx - kx * half) + ' ' + f(cy - ky * half)
          + 'L' + f(cx + kx * half) + ' ' + f(cy + ky * half);
      };
      const halves = svgEl('path', {
        class: linkClass,
        d: 'M' + f(ax) + ' ' + f(ay) + 'L' + f(segment.x1) + ' ' + f(segment.y1)
          + 'M' + f(bx) + ' ' + f(by) + 'L' + f(segment.x2) + ' ' + f(segment.y2),
        'stroke-width': '1.3',
      });
      const cut = svgEl('path', {
        class: 'topo-link-break',
        d: stroke(-apart) + stroke(apart),
        'stroke-width': '1.4',
      });
      svg.append(halves);
      svg.append(cut);
    } else if (strands) {
      const g = svgEl('g', { class: 'topo-cables' });
      const dx = segment.x2 - segment.x1, dy = segment.y2 - segment.y1;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;
      const gap = compact ? 5 : 7;
      const f = (v) => v.toFixed(1);
      strands.forEach((c, k) => {
        const o = (k - (strands.length - 1) / 2) * gap;
        const left = c.used === false;
        g.append(svgEl('line', {
          class: 'topo-link is-' + (left ? 'dim' : l.kind) + (focused ? ' is-foc' : '')
            + (l.failed ? ' is-failed' : ''),
          x1: f(segment.x1 + nx * o), y1: f(segment.y1 + ny * o),
          x2: f(segment.x2 + nx * o), y2: f(segment.y2 + ny * o),
          'stroke-width': (left ? 1.4 : 1.4 + (c.bps ? (c.bps / 1e9) / 80 * 1.6 : 0)).toFixed(1),
        }));
      });
      if (isAct) {
        const id = 'topo-arrow-' + strands.length;
        if (!defs.querySelector('#' + id)) {
          const w = (strands.length - 1) * gap + 10;
          const head = svgEl('marker', {
            id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerUnits: 'userSpaceOnUse',
            markerWidth: f(w * 0.75), markerHeight: f(w), orient: 'auto-start-reverse',
            preserveAspectRatio: 'none',
          });
          head.append(svgEl('path', { d: 'M0 0L10 5L0 10z', class: 'topo-arrow-head' }));
          defs.append(head);
        }
        const axis = svgEl('line', {
          class: 'topo-cables-axis',
          x1: f(segment.x1), y1: f(segment.y1), x2: f(segment.x2), y2: f(segment.y2),
          'marker-end': 'url(#' + id + ')',
        });
        if (plan.mode === 'tensor' && plan.nodes.length > 1) axis.setAttribute('marker-start', 'url(#' + id + ')');
        g.append(axis);
      }
      if (l.failed) {
        const title = svgEl('title');
        title.textContent = 'The link between the machines failed.';
        g.append(title);
      }
      svg.append(g);
    } else {
      svg.append(line);
    }
    }
    const labelled = route
      ? true
      : (machines.length >= 3
        ? (focused || isMiss || l.failed || short)
        : (focused || isAct || isMiss || l.required));
    if (labelled && route) {
      const full = linkText;
      const short0 = isMiss ? { text: full, plug: false } : topoPillText(source, speed, byId);
      const pill = short0.text ? short0 : { text: full, plug: false };
      if (pill.text) {
        const cls = 'topo-link-label is-pill-text'
          + (isMiss ? ' is-miss' : (short ? ' is-warn' : (isAct ? '' : ' is-dim')));
        const w = topoTextWidth(pill.text, cls);
        const plugW = pill.plug ? 13 : 0;
        const pw = w + plugW + 18;
        const at = topoPlaceLabel(labelSeg, boxes, pw - 8, placedLabels, true);
        const g = svgEl('g', { class: 'topo-pill' });
        if (full && full !== pill.text) g.setAttribute('data-tip', full);
        g.append(svgEl('rect', {
          class: 'topo-link-label-bg is-pill' + (isMiss ? ' is-miss' : ''),
          x: (at.x - pw / 2).toFixed(1), y: (at.y - 10).toFixed(1),
          width: pw.toFixed(1), height: 20, rx: 10,
        }));
        const tx = at.x - plugW / 2;
        g.append(svgEl('text', {
          class: cls, x: tx.toFixed(1), y: (at.y + 4).toFixed(1), 'text-anchor': 'middle',
          'aria-label': full || pill.text,
        }, pill.text));
        if (pill.plug) {
          const px = tx + w / 2 + 4, py = at.y;
          g.append(svgEl('path', { class: 'topo-plug',
            d: 'M' + px.toFixed(1) + ' ' + py.toFixed(1) + 'h4.5'
              + 'M' + (px + 4.5).toFixed(1) + ' ' + (py - 3).toFixed(1) + 'h3.5a3 3 0 0 1 0 6h-3.5z' }));
        }
        placedLabels.push({ x1: at.x - pw / 2, x2: at.x + pw / 2, y1: at.y - 10, y2: at.y + 10 });
        labels.append(g);
      }
    } else if (labelled) {
      const text = isMiss
        ? topoMissLabel(source)
        : (source && source.engine
          ? topoEngineLinkLabel(source)
          : topoLinkLabel({ speedBps: speed, rttMs: source ? source.rttMs : null,
                            cables: source ? source.cables : null }));
      if (text) {
        const w = topoTextWidth(text, 'topo-link-label');
        const at = topoPlaceLabel(labelSeg, boxes, w, placedLabels);
        if (at.o === 0) {
          labels.append(svgEl('rect', {
            class: 'topo-link-label-bg',
            x: (at.x - w / 2 - 4).toFixed(1), y: (at.y - 8).toFixed(1),
            width: (w + 8).toFixed(1), height: 16, rx: 3,
          }));
        }
        const label = svgEl('text', {
          class: 'topo-link-label' + (isMiss ? ' is-miss' : (short ? ' is-warn' : (isAct ? '' : ' is-dim'))),
          x: at.x.toFixed(1), y: (at.y + 4).toFixed(1),
          'text-anchor': 'middle',
        }, text);
        placedLabels.push({
          x1: at.x - w / 2 - 4, x2: at.x + w / 2 + 4, y1: at.y - 8, y2: at.y + 8,
        });
        labels.append(label);
      }
    }
  }
  svg.append(labels);

  machines.forEach((m, i) =>
    svg.append(topoRing(m, pos[i], layout, plan, m.id === selected, runs, insts, shownId)));
}

function hottestTemp(m) {
  const values = [measured(m.cpuTempC), measured(m.gpuTempC)].filter((v) => v !== null);
  return values.length ? Math.max.apply(null, values) : null;
}

function topoCaptionLines(m, compact, plan, runs, insts) {
  const name = m.label.length > (compact ? 15 : 22)
    ? m.label.slice(0, compact ? 14 : 21) + '\u2026' : m.label;
  let chip = m.chip || '';
  if (!compact) {
    const heat = [
      measured(m.powerW) === null ? null : fmtWatts(m.powerW),
      hottestTemp(m) === null ? null : fmtCelsius(hottestTemp(m)),
    ].filter(Boolean).join(' \u00b7 ');
    chip = heat || m.chip || DASH;
  }
  const mine = runs ? runs.find((r) => r.machines.some((x) => x.id === m.id)) || null : null;
  const inRun = mine && mine.machines.some((x) => x.id === m.id);
  const ownInst = insts ? (insts.get(m.id) || null) : null;
  const entry = plan.per.get(m.id) || null;
  const role = inRun ? runShortRole(mine, m)
    : (ownInst ? instShortRole(ownInst)
      : (plan.run ? runShortRole(plan.run, m) : topoShortRole(m, entry, plan)));
  return { name, chip, role };
}

function macKind(product) {
  const p = String(product || '');
  if (/^MacBook/.test(p)) return 'laptop';
  if (/^Mac Studio/.test(p)) return 'studio';
  if (/^Mac mini/.test(p)) return 'mini';
  if (/^iMac/.test(p)) return 'imac';
  if (/^Mac Pro/.test(p)) return 'tower';
  return null;
}

const MAC_LINE = { fill: 'none', stroke: 'currentColor', 'stroke-width': 2.2, 'stroke-linejoin': 'round' };
const MAC_SHAPES = {
  studio: [['rect', Object.assign({ x: 7, y: 13, width: 34, height: 24, rx: 6 }, MAC_LINE)],
           ['rect', { x: 13, y: 29, width: 8, height: 2, rx: 1, fill: 'currentColor' }],
           ['circle', { cx: 34, cy: 30, r: 1.5, fill: 'currentColor' }]],
  laptop: [['rect', Object.assign({ x: 10, y: 12, width: 28, height: 19, rx: 2.5 }, MAC_LINE)],
           ['path', Object.assign({ d: 'M5 35 h38 l-2 3 h-34 z' }, MAC_LINE)]],
  mini: [['rect', Object.assign({ x: 7, y: 19, width: 34, height: 12, rx: 4 }, MAC_LINE)],
         ['circle', { cx: 35, cy: 25, r: 1.4, fill: 'currentColor' }]],
  imac: [['rect', Object.assign({ x: 7, y: 9, width: 34, height: 24, rx: 2.5 }, MAC_LINE)],
         ['path', Object.assign({ d: 'M20 33 l-2 6 h12 l-2 -6' }, MAC_LINE)]],
  tower: [['rect', Object.assign({ x: 14, y: 7, width: 20, height: 34, rx: 3 }, MAC_LINE)],
          ['path', Object.assign({ d: 'M19 14 h10 M19 19 h10 M19 24 h10' }, MAC_LINE)]],
};

function topoCardBody(group, m, size, f) {
  const left = -size.w / 2 + 12, right = size.w / 2 - 12;
  const top = -size.h / 2;
  const tag = !!m.self;
  group.append(svgEl('rect', { class: 'topo-card', x: -size.w / 2, y: top, width: size.w,
                               height: size.h, rx: 12 }));
  if (tag) {
    group.append(svgEl('path', { class: 'topo-card-tag',
      d: 'M' + (-size.w / 2) + ' ' + (top + TOPO_TAG_H) + 'V' + (top + 12)
        + 'a12 12 0 0 1 12 -12H' + (size.w / 2 - 12) + 'a12 12 0 0 1 12 12V' + (top + TOPO_TAG_H) + 'z' }));
    group.append(svgEl('text', { class: 'topo-card-tag-text', x: 0, y: top + 13 }, 'This machine'));
  }
  const y0 = top + (tag ? TOPO_TAG_H : 0);
  const kind = macKind(m.product);
  if (kind) {
    const icon = svgEl('svg', { class: 'topo-mac', viewBox: '0 0 48 48', width: 22, height: 22,
      x: left - 3, y: y0 + 8 });
    for (const [t, attrs] of MAC_SHAPES[kind]) icon.append(svgEl(t, attrs));
    group.append(icon);
  }
  const cap = topoCaptionLines(m, false, f.plan, f.runs, f.insts);
  const nameX = left + (kind ? 24 : 0);
  let name = cap.name;
  while (name.length > 4 && topoTextWidth(name, 'topo-name') > right - 20 - nameX) {
    name = name.replace(/\u2026$/, '').slice(0, -1) + '\u2026';
  }
  const nameEl = svgEl('text', { class: 'topo-name', x: nameX, y: y0 + 23 }, name);
  if (name !== m.label) nameEl.append(svgEl('title', null, m.label));
  group.append(nameEl);

  const row = (y, label, value, cls) => {
    group.append(svgEl('text', { class: 'topo-row-label', x: left, y }, label));
    group.append(svgEl('text', { class: cls, x: right, y }, value));
  };
  let y = y0 + 44;
  if (f.total !== null) {
    row(y, 'Memory', fmtInt(Math.round(f.total / GIB)) + ' GiB', 'topo-total');
    y += 15;
  }
  if (cap.chip && cap.chip !== DASH) {
    row(y, cap.chip === m.chip ? 'Chip' : 'Draw', cap.chip, 'topo-chip');
    y += 15;
  }
  if (f.total) {
    const bw = right - left;
    y += 2;
    group.append(svgEl('rect', { class: 'topo-ring-base', x: left, y: y - 6, width: bw, height: 4, rx: 2 }));
    if (f.usedF > 0) {
      group.append(svgEl('rect', { class: 'topo-ring-used', x: left, y: y - 6,
        width: (bw * f.usedF).toFixed(1), height: 4, rx: 2 }));
    }
    if (f.shareF > 0) {
      group.append(svgEl('rect', { class: 'topo-ring-share', x: (left + bw * f.usedF).toFixed(1),
        y: y - 6, width: Math.max(2, bw * f.shareF).toFixed(1), height: 4, rx: 2,
        style: 'fill:' + f.colour }));
    }
    y += 13;
  }
  if (!(tag && cap.role === 'This machine')) group.append(svgEl('text', {
    class: 'topo-role', x: left, y,
    style: 'fill:' + (f.activeNow ? 'var(--ok)' : f.colour),
  }, cap.role));
}

function topoRing(m, at, layout, drawnPlan, drawnSelected, runs, insts, shownId) {
  const r = layout.r;
  const compact = layout.tier === 'compact';
  const sw = compact ? 7 : 9;
  const mine = runs ? runs.find((r) => r.machines.some((x) => x.id === m.id)) || null : null;
  const besideRun = !!drawnPlan.beside && !mine;
  const plan = besideRun ? drawnPlan.beside : drawnPlan;
  const entry = plan.per.get(m.id) || null;
  const inPlan = !mine && !plan.run && ui.tab !== 'bench' && tapToggles() && planPending('main')
    ? planNodes().some((n) => n.id === m.id)
    : !(plan.leftOut && plan.leftOut.has(m.id));
  const selected = inPlan && (besideRun ? m.id === pickedLeaderId() : drawnSelected);
  const leadsLaunch = !!entry && (plan.mode === 'single' || selected);
  const runStage = mine ? mine.machines.findIndex((x) => x.id === m.id) : -1;
  const inRun = mine && runStage >= 0 ? mine.machines[runStage] : null;
  const ownInst = insts ? (insts.get(m.id) || null) : null;
  const activeNow = !!inRun || !!ownInst;
  const isLeader = !!(mine && (mine.coordinator ? mine.coordinator.id === m.id
    : !mine.tensor && inRun && !inRun.inst.role && !inRun.inst.layers));
  const takesPart = inPlan && !selected && plan.mode !== 'single';
  const total = measured(m.memTotal);
  const free = measured(m.memFree);
  const circumference = 2 * Math.PI * r;
  const used = measured(m.memUsed) !== null ? m.memUsed
    : (total !== null && free !== null ? Math.max(0, total - free) : null);
  const liveResident = activeNow ? measured((metricsFor(m.id) || {}).residentModelBytes) : null;
  const shareBytes = activeNow
    ? (liveResident !== null && liveResident > 0 ? liveResident : (entry ? Math.max(0, entry.weights) : 0))
    : (entry ? Math.max(0, entry.weights) : 0);
  const { usedF, shareF } = memBarFractions(total, used, free, shareBytes, activeNow);
  const over = !!(entry && entry.over > 0);
  const colour = over ? 'var(--err)' : (plan.transition ? 'var(--warn)' : 'var(--node-' + m.colour + ')');
  const liveRole = mine ? runShortRole(mine, m) : (ownInst ? instShortRole(ownInst) : null);
  const ariaRole = liveRole || (plan.run ? runShortRole(plan.run, m) : topoCaptionLines(m, compact, plan, runs, insts).role);
  const ariaRoleWord = liveRole && (m.role === 'Serving' || m.role === 'Loading') ? null : m.role;
  const ariaParts = [];
  const addAria = (part) => {
    if (!part) return;
    const low = String(part).toLowerCase();
    if (!ariaParts.some((x) => String(x).toLowerCase() === low)) ariaParts.push(part);
  };
  addAria(m.label);
  addAria(ariaRoleWord);
  addAria(ariaRole);
  if (plan.run) {
    if (selected) addAria('leads this run');
  } else {
    if (leadsLaunch) addAria('leads this launch');
    if (!mine) addAria(memberHint('take it out or put it back'));
  }

  const group = svgEl('g', {
    class: 'topo-node'
      + (compact ? ' is-compact' : '')
      + (entry || plan.transition ? '' : ' is-idle')
      + (over ? ' is-over' : '')
      + (inPlan ? '' : ' is-out')
      + (takesPart ? ' is-member' : '')
      + (inRun ? ' is-running' : '')
      + (activeNow ? ' is-active' : '')
      + (isLeader ? ' is-leader' : '')
      + (selected ? ' is-selected' : '')
      + (m.id === shownId ? ' is-shown' : '')
      + (m.status === 'down' || m.status === 'offline' ? ' is-down' : '')
      + (m.status === 'offline' ? ' is-offline' : '')
      + (m.status === 'updating' ? ' is-updating' : '')
      + (m.status === 'pending' ? ' is-pending' : ''),
    'data-node': m.id,
    tabindex: '0',
    role: 'button',
    'aria-pressed': String(inPlan),
    'aria-current': selected ? 'true' : null,
    'aria-label': ariaParts.join(', '),
    transform: 'translate(' + at.x.toFixed(1) + ' ' + at.y.toFixed(1) + ')',
  });
  group.append(svgEl('title', null, plan.run
    ? m.label + (inPlan ? ' \u00b7 in this run' : ' \u00b7 not in this run')
      + (selected ? ' \u00b7 leads it' : '')
    : m.label + ' \u00b7 ' + topoCaptionLines(m, compact, plan, runs, insts).role
      + (leadsLaunch ? ' \u00b7 leads this launch' : '')
      + (mine ? '' : ' \u00b7 ' + memberHint('take it out or put it back'))));
  const card = layout.tier === 'full';
  const size = topoCardSize(m);
  if (card) group.classList.add('topo-card-node');
  group.append(card
    ? svgEl('rect', { class: 'topo-hit', x: -size.w / 2 - 12, y: -size.h / 2 - 12,
                      width: size.w + 24, height: size.h + 24 })
    : svgEl('circle', { class: 'topo-hit', r: r + 16 }));
  const phase = (performance.now() / 1000) % RING_SPIN_S;
  const selRing = svgEl('circle', { class: 'topo-sel-ring', r: compact ? r + 11 : r + sw / 2 + 12 });
  const memberRing = svgEl('circle', { class: 'topo-member-ring', r: compact ? r + 7 : r + sw / 2 + 5 });
  if (activeNow) {
    memberRing.style.animationDelay = '-' + phase.toFixed(2) + 's';
    if (isLeader) selRing.style.animationDelay = '-' + phase.toFixed(2) + 's';
  }
  const around = (cls) => svgEl('rect', {
    class: cls, x: -size.w / 2, y: -size.h / 2, width: size.w, height: size.h, rx: 12,
  });
  const sel2 = card ? around('topo-sel-ring') : null, mem2 = card ? around('topo-member-ring') : null;
  if (card && activeNow) {
    mem2.style.animationDelay = '-' + phase.toFixed(2) + 's';
    if (isLeader) sel2.style.animationDelay = '-' + phase.toFixed(2) + 's';
  }
  if (!card) {
    group.append(selRing);
    group.append(memberRing);
  }

  if (card) {
    topoCardBody(group, m, size, { usedF, shareF, colour, activeNow, plan, runs, insts, total });
    group.append(sel2);
    group.append(mem2);
  } else {
  const arcs = svgEl('g', { transform: 'rotate(-90)' });
  arcs.append(svgEl('circle', { class: 'topo-ring-base', r, 'stroke-width': sw }));
  if (usedF > 0) {
    arcs.append(svgEl('circle', {
      class: 'topo-ring-used', r, 'stroke-width': sw,
      'stroke-dasharray': (usedF * circumference).toFixed(2) + ' ' + circumference.toFixed(2),
    }));
  }
  if (shareF > 0) {
    arcs.append(svgEl('circle', {
      class: 'topo-ring-share', r, 'stroke-width': sw,
      style: 'stroke:' + colour,
      'stroke-dasharray': (shareF * circumference).toFixed(2) + ' ' + circumference.toFixed(2),
      'stroke-dashoffset': (-usedF * circumference).toFixed(2),
    }));
  }
  group.append(arcs);

  const totalGiB = total === null ? DASH : fmtInt(Math.round(total / GIB));
  const kind = compact ? null : macKind(m.product);
  if (kind) {
    const s = Math.round(r * 0.8);
    const icon = svgEl('svg', { class: 'topo-mac', viewBox: '0 0 48 48', width: s, height: s,
      x: -s / 2, y: -Math.round(r * 0.66) });
    for (const [tag, attrs] of MAC_SHAPES[kind]) icon.append(svgEl(tag, attrs));
    group.append(icon);
    group.append(svgEl('text', { class: 'topo-total', y: Math.round(r * 0.45) }, totalGiB));
    group.append(svgEl('text', { class: 'topo-unit', y: Math.round(r * 0.45) + 11 }, 'GiB'));
  } else {
    group.append(svgEl('text', { class: 'topo-total', y: compact ? 4 : 3 }, totalGiB));
    if (!compact) group.append(svgEl('text', { class: 'topo-unit', y: 15 }, 'GiB'));
  }

  const cap = topoCaptionLines(m, compact, plan, runs, insts);
  const name = cap.name;
  const nameEl = svgEl('text', { class: 'topo-name', y: r + (compact ? 20 : 31) }, name);
  if (name !== m.label) nameEl.append(svgEl('title', null, m.label));
  group.append(nameEl);
  if (m.id === shownId) {
    group.append(svgEl('rect', {
      class: 'topo-shown-bar',
      x: -12, width: 24, height: 2.5, rx: 1.25,
      y: r + (compact ? 23.5 : 35),
    }));
  }
  if (!compact) {
    group.append(svgEl('text', { class: 'topo-chip', y: r + 48 }, cap.chip));
  }
  group.append(svgEl('text', {
    class: 'topo-role',
    y: r + (compact ? 35 : 62.5),
    style: 'fill:' + (activeNow ? 'var(--ok)' : colour),
  }, cap.role));

  }

  const runOrders = !!(inRun && mine.machines.length > 1);
  const stage = runOrders ? runStage + 1
    : (entry && entry.stage ? entry.stage : null);
  if (stage && (runOrders || plan.mode === 'pipeline' || plan.mode === 'helper')) {
    const badge = svgEl('g', {
      transform: card
        ? 'translate(' + (size.w / 2 - 18) + ' ' + (-size.h / 2 + (m.self ? TOPO_TAG_H : 0) + 19) + ')'
        : 'translate(' + (r * 0.85).toFixed(1) + ' ' + (-r * 0.85).toFixed(1) + ')',
    });
    badge.append(svgEl('circle', {
      class: 'topo-badge', r: compact || card ? 8 : 10,
      style: 'stroke:' + (inRun ? 'var(--ok)' : colour),
    }));
    badge.append(svgEl('text', { class: 'topo-badge-text', y: compact || card ? 3.5 : 4 }, stage));
    group.append(badge);
  }

  const hold = memberHold(() => {
    if (plan.run || mine) press();
    else holdPress(m.id);
    renderAll();
  });
  hold.arm(group);
  const press = (e) => {
    if (plan.run && mine) { ui.node = m.id; if (ui.tab === 'bench') ui.leaderPicked = true; }
    else if (plan.run || (ui.tab === 'bench' && benchBusyNodeIds().has(m.id))) setLeader(m.id);
    else if (shownPlacement() === 'helper' && !(e && (e.shiftKey || e.metaKey))) helperTap(m.id);
    else if ((e && (e.shiftKey || e.metaKey)) || tapToggles()) toggleMember(m.id);
    else setLeader(m.id);
  };
  group.addEventListener('click', (e) => {
    if (hold.swallowed()) return;
    press(e);
    renderAll();
  });
  group.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      press(e);
      renderAll();
      const again = document.querySelector('#topo-graph .topo-node[data-node="'
        + (typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(m.id) : m.id) + '"]');
      if (again) again.focus();
    }
  });
  return group;
}

function renderTopoRun(runs) {
  const box = $('topo-run');
  if (!box) return;
  clear(box);
  box.hidden = !runs.length;
  if (!runs.length) return;
  const stale = ui.live !== 'live' && ui.live !== 'noapi';
  box.dataset.stale = stale ? 'true' : 'false';
  let anyWarn = false;
  let anyPending = false;
  let anyStopping = false;
  for (const run of runs) {
    const pending = runPending(run);
    const stopping = runStopping(run);
    const strip = el('div', 'run-strip');
    strip.dataset.warn = run.orphaned ? 'true' : 'false';
    strip.dataset.pending = pending ? 'true' : 'false';
    strip.dataset.stopping = stopping ? 'true' : 'false';
    anyWarn = anyWarn || (run.orphaned && !stopping);
    anyPending = anyPending || (pending && !stopping);
    anyStopping = anyStopping || stopping;
    const head = el('div', 'run-head');
    head.append(el('span', 'run-dot'));
    head.append(el('span', 'run-word',
      stopping ? 'Stopping'
        : (run.orphaned ? 'Running · broken' : (pending ? 'Starting' : 'Running'))));
    const row = run.model ? modelRows().find((r) => r.id === run.model) || null : null;
    const label = row ? modelLabel(row) : '';
    head.append(el('span', 'run-model', label || run.model || 'a model'));
    if (label && run.model && label !== run.model) head.append(el('span', 'run-id', run.model));
    const count = run.machines.length + (run.missing ? 1 : 0);
    const ctx = (run.coordinator || run.machines[0] || { inst: {} }).inst.ctx;
    head.append(el('span', 'run-where', [
      (run.mode === 'helper' ? 'Co-Prefill' : run.mode) + (count > 1 ? ' over ' + count + ' machines'
        : (run.machines[0] ? ' on ' + (run.machines[0].self ? 'this machine' : runMachineName(run.machines[0])) : '')),
      ctx > 0 ? 'ctx ' + fmtInt(ctx) : null,
    ].filter(Boolean).join(' · ')));
    if (run.orphaned && !stopping) {
      head.append(el('span', 'run-bad',
        'Nothing leads this run, so it can\u2019t answer. Stop it and launch again.'));
    }
    if (!pending && !stopping) {
      const answers = run.coordinator || run.machines[0] || null;
      const m = answers ? metricsFor(answers.id) || {} : {};
      const decode = measured(m.currentTokensPerSecond) ?? measured(m.lastTokensPerSecond);
      const prefill = measured(m.currentPrefillTokensPerSecond) ?? measured(m.lastPrefillTokensPerSecond);
      const speeds = el('span', 'run-speeds');
      const speed = (value, word) => {
        const s = el('span', 'run-speed');
        s.append(el('b', null, value >= 100 ? fmtInt(Math.round(value)) : nfOne.format(value)),
          el('small', null, 'tok/s ' + word));
        speeds.append(s);
      };
      if (decode !== null && decode > 0) speed(decode, 'decode');
      if (prefill !== null && prefill > 0) speed(prefill, 'prefill');
      if (speeds.childElementCount) head.append(speeds);
    }
    if (!run.machines.some((m) => m.self) && run.uptimeSeconds > 0) {
      head.append(el('span', 'run-uptime', fmtDuration(run.uptimeSeconds) + ' up'));
    }
    strip.append(head);
    const stagesEl = el('div', 'run-stages');
    let offStage = !!run.missing || !!run.orphaned;
    const stageRow = (name, self, part, layers, doing, ok) => {
      if (!ok) offStage = true;
      const r = el('div', 'run-stage');
      const nameEl = el('span', 'run-stage-name', name);
      if (self) nameEl.append(el('small', null, 'this machine'));
      r.append(nameEl);
      r.append(el('span', 'run-stage-part', part));
      if (layers) r.append(el('span', 'run-stage-layers', layers));
      r.append(el('span', 'run-stage-state' + (ok ? ' is-ok' : ''), doing));
      stagesEl.append(r);
    };
    for (const m of run.machines) {
      const inst = m.inst;
      const part = inst.tensorParallel ? 'tensor'
        : (inst.role ? inst.role : 'full');
      const doing = machineStopping(m) ? 'stopping'
        : m.status === 'offline' ? 'offline'
          : inst.state === 'ready' ? 'serving'
            : inst.awaited ? (receivingRole(m) || 'not joined')
              : (inst.role === 'coordinator' && inst.loading && inst.loading.label
                ? 'loaded' : 'loading');
      stageRow(runMachineName(m), !!m.self, part, runLayersText(inst.layers), doing,
               doing === 'serving');
    }
    if (run.missing) {
      stageRow(run.missing.name, false, 'worker', runLayersText(run.missing.layers),
               'not joined', false);
    }
    if (offStage) strip.append(stagesEl);
    box.append(strip);
  }
  if (stale) {
    box.append(el('span', 'run-stale', ui.lastPollAt
      ? 'last reading ' + fmtClock(ui.lastPollAt / 1000)
      : 'not current'));
  }
  box.dataset.warn = anyWarn ? 'true' : 'false';
  box.dataset.pending = anyPending ? 'true' : 'false';
  box.dataset.stopping = anyStopping ? 'true' : 'false';
}

let revealKey = null;

function revealPop(host) {
  return host ? host.querySelector(':scope > .reveal-pop') : null;
}

function revealClose() {
  for (const extra of document.querySelectorAll('.reveal-pop .plan-mem-split')) extra.remove();
  for (const host of document.querySelectorAll('.reveal.is-open')) {
    host.classList.remove('is-open');
    const btn = host.querySelector(':scope > .reveal-btn') || host;
    btn.setAttribute('aria-expanded', 'false');
  }
}

function revealOpen(host) {
  const pop = revealPop(host);
  if (!pop) return;
  revealClose();
  revealKey = host.dataset.reveal || null;
  host.classList.add('is-open');
  const btn = host.querySelector(':scope > .reveal-btn') || host;
  btn.setAttribute('aria-expanded', 'true');
  const split = host.closest('.plan-mem');
  if (split && split.dataset.split) pop.append(el('span', 'plan-mem-split', split.dataset.split));
  const at = host.getBoundingClientRect();
  const w = pop.offsetWidth, h = pop.offsetHeight;
  pop.style.left = Math.max(8, Math.min(at.left, window.innerWidth - w - 8)) + 'px';
  pop.style.top = (at.bottom + 6 + h > window.innerHeight ? at.top - h - 6 : at.bottom + 6) + 'px';
}

function revealRestore() {
  if (!revealKey) return;
  const host = Array.from(document.querySelectorAll('.reveal[data-reveal]'))
    .find((x) => x.dataset.reveal === revealKey);
  if (host && host.offsetParent !== null) revealOpen(host);
}

function wireReveals() {
  let pressedAt = 0;
  document.addEventListener('pointerdown', () => { pressedAt = Date.now(); }, true);
  document.addEventListener('pointerover', (e) => {
    if (e.pointerType !== 'mouse') return;
    const host = e.target.closest ? e.target.closest('.reveal') : null;
    if (host && !host.classList.contains('is-open')) revealOpen(host);
    else if (!host && revealKey) { revealKey = null; revealClose(); }
  });
  document.addEventListener('click', (e) => {
    const host = e.target.closest ? e.target.closest('.reveal') : null;
    if (!host) { if (revealKey) { revealKey = null; revealClose(); } return; }
    if (e.target.closest('.reveal-pop')) return;
    if (host.classList.contains('is-open') && e.pointerType !== 'mouse') {
      revealKey = null;
      revealClose();
    } else {
      revealOpen(host);
    }
  });
  document.addEventListener('focusin', (e) => {
    if (Date.now() - pressedAt < 600) return;
    const host = e.target.closest ? e.target.closest('.reveal') : null;
    if (host && !host.classList.contains('is-open')) revealOpen(host);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && revealKey) { revealKey = null; revealClose(); }
  });
}

function renderTopoLegend(layout) {
  const box = $('topo-legend');
  if (!box) return;
  clear(box);
  const mem = el('div', 'leg');
  mem.append(legItem('mem-used', 'In use'));
  mem.append(legItem('mem-share', 'Model share',
    'The model\u2019s share of this machine\u2019s memory, drawn in the machine\u2019s own colour, '
    + 'the same colour as its name under the ring and its dot in the card.'));
  mem.append(legItem('mem-free', 'Free'));
  box.append(mem);
  const links = el('div', 'leg');
  if (layout.tier === 'compact') {
    links.append(el('span', 'leg-note', 'Showing the pipeline path and the selected machine\u2019s links'));
  }
  links.append(legLine('line-act', 'Carrying traffic'));
  links.append(legLine('line-dim', 'Idle link'));
  links.append(legLine('line-miss', 'No connection'));
  box.append(links);
  const press = shownPlacement() === 'helper' && freeNodes().length <= 2
    ? 'Tap: main, then helper \u00b7 tap a picked one to swap'
    : tapToggles() ? 'Tap: add or remove \u00b7 hold or right-click: lead from it'
      : 'Tap: run it here \u00b7 hold: add or remove';
  const how = el('div', 'leg');
  how.append(el('span', 'leg-note', press));
  box.append(how);
}

function legItem(cls, text, title) {
  const span = el('span');
  span.append(el('i', cls));
  span.append(document.createTextNode(text));
  if (title) span.title = title;
  return span;
}

function legLine(cls, text) {
  const span = el('span');
  if (cls === 'line-miss') {
    span.append(el('i', 'ln-cut', '--//--'));
  } else {
    span.append(el('i', 'ln ' + cls));
  }
  span.append(document.createTextNode(text));
  return span;
}

function planMemoryRow(plan, byId, leaderId) {
  if (plan.mode === 'single' || !plan.nodes || plan.nodes.length < 2 || !(plan.bytes > 0)) return null;
  const parts = plan.nodes.map((node) => ({
    node, room: plan.ceilings.get(node.id) || 0, entry: plan.per.get(node.id) || null,
  }));
  if (parts.some((x) => !(x.room > 0) || !x.entry || !(x.entry.cost > 0))) return null;
  const cacheBytes = leaderId ? (plan.kvCache || 0) : 0;
  const cacheOf = (x) => (cacheBytes > 0 && x.node.id === leaderId ? cacheBytes : 0);
  const need = (x) => x.entry.cost + cacheOf(x);
  const startOf = (x) => { const hit = /^(\d+):/.exec(String(x.entry.layers || '')); return hit ? +hit[1] : 0; };
  if (plan.mode === 'pipeline' || plan.mode === 'helper') parts.sort((a, b) => startOf(a) - startOf(b));
  const total = parts.reduce((t, x) => t + x.room, 0);
  const held = parts.reduce((t, x) => t + need(x), 0);
  const counted = parts.some((x) => cacheOf(x) > 0);
  const whose = counted ? '' : ' for the GPU';
  const free = el('span', 'plan-free' + (held > total ? ' is-short' : ''));
  if (held > total) {
    free.append(el('b', null, fmtBytes(held - total)), document.createTextNode(' short of '
      + fmtBytes(total) + whose));
  } else {
    free.append(el('b', null, fmtBytes(total - held)), document.createTextNode(' free of '
      + fmtBytes(total) + whose));
  }
  const wrap = el('div', 'plan-mem');
  const bar = el('div', 'plan-mem-bar');
  const legend = el('div', 'plan-mem-legend');
  const layerWords = (layers) => {
    const hit = /^(\d+):(output|\d+)$/.exec(String(layers || ''));
    if (!hit) return layers ? 'layers ' + layers : null;
    const last = hit[2] === 'output' && plan.blocks ? String(plan.blocks - 1) : hit[2];
    return 'layers ' + hit[1] + '–' + last;
  };
  for (const x of parts) {
    const m = byId.get(x.node.id);
    const over = need(x) > x.room;
    const colour = over ? 'var(--warn)' : 'var(--node-' + ((m && m.colour) || 0) + ')';
    const seg = el('i', 'plan-mem-seg');
    seg.style.flex = String(Math.min(x.entry.cost, x.room));
    seg.style.background = colour;
    bar.append(seg);
    const cache = cacheOf(x);
    if (cache > 0 && x.room > x.entry.cost) {
      const striped = el('i', 'plan-mem-seg plan-mem-cache');
      striped.style.flex = String(Math.min(cache, x.room - x.entry.cost));
      striped.style.setProperty('--seg', colour);
      bar.append(striped);
    }
    seg.classList.add('reveal');
    seg.dataset.reveal = 'seg:' + x.node.id;
    seg.tabIndex = 0;
    seg.setAttribute('role', 'button');
    seg.setAttribute('aria-expanded', 'false');
    const item = el('span', 'reveal-pop' + (over ? ' plan-mem-short' : ''));
    const dot = el('i', 'plan-mem-dot');
    dot.style.background = colour;
    const what = plan.mode === 'pipeline' || plan.mode === 'helper' ? layerWords(x.entry.layers)
      : (x.entry.experts !== null && x.entry.experts !== undefined && x.entry.expertTotal
        ? x.entry.experts + ' of ' + x.entry.expertTotal + ' experts' : null);
    item.append(dot, el('b', null, m ? m.label : (x.node.name || x.node.host || '')),
      document.createTextNode([null, what,
        fmtBytes(need(x)).replace(/ GiB$/, '') + ' / ' + fmtBytes(x.room) + (over ? ', short' : '')]
        .filter((v, i) => i === 0 || v).join(' · ')));
    seg.append(item);
  }
  if (counted) {
    const lead = parts.find((x) => cacheOf(x) > 0);
    const m = lead && byId.get(lead.node.id);
    const item = el('span');
    const swatch = el('i', 'plan-mem-dot plan-mem-cache');
    swatch.style.setProperty('--seg', 'var(--node-' + ((m && m.colour) || 0) + ')');
    item.append(swatch, el('b', null, 'KV cache in RAM'),
      document.createTextNode(' \u00b7 up to ' + fmtBytes(cacheBytes) + ', on the leader'));
    item.title = 'The leading machine keeps the run\u2019s saved conversations; this is its own setting.';
    legend.append(item);
  }
  const rest = Math.max(0, total - parts.reduce((t, x) => t + Math.min(need(x), x.room), 0));
  if (rest > 0) {
    const gap = el('i', 'plan-mem-rest');
    gap.style.flex = String(rest);
    bar.append(gap);
  }
  wrap.append(bar);
  if (legend.childElementCount) wrap.append(legend);
  return { free, wrap };
}

function helperPlanWords(plan, lead, byId) {
  const h = plan.helper || null;
  if (!h) return null;
  const leadId = h.leader || (lead && lead.id) || null;
  const leadNode = leadId ? byId.get(leadId) : null;
  const leadName = leadNode ? leadNode.label : leadId;
  const words = ['Co-Prefill'];
  if (leadName) words.push(leadName + ' runs the model and writes every answer');
  if (Array.isArray(h.helpers) && h.helpers.length > 1) {
    for (const item of h.helpers) {
      const hNode = item && item.node ? byId.get(item.node) : null;
      const hName = hNode ? hNode.label : (item && item.node);
      if (!hName) continue;
      if (item.start === 0) {
        words.push(hName + ' runs the first ' + (Number(item.end) + 1) + ' layers of each prompt');
      } else if (item.start === item.end) {
        words.push(hName + ' runs layer ' + item.start + ' of each prompt');
      } else {
        words.push(hName + ' runs layers ' + item.start + '\u2013' + item.end + ' of each prompt');
      }
    }
    return words.join(' \u00b7 ');
  }
  const helperId = h.helper || null;
  const helperNode = helperId ? byId.get(helperId) : null;
  const helperEntry = helperId ? plan.per.get(helperId) : null;
  const helperName = helperNode ? helperNode.label : helperId;
  const firstLayers = helperEntry && /^0:(\d+)$/.exec(helperEntry.layers || '');
  if (helperName) words.push(helperName + (firstLayers
    ? ' runs the first ' + (Number(firstLayers[1]) + 1) + ' layers of each prompt'
    : ' runs the first layers of each prompt'));
  if (h.source === 'helperBenchmark' && h.helperLayerMs > 0 && h.leaderLayerMs > 0)
    words.push('last Co-Prefill benchmark: ' + Math.round(h.helperLayerMs) + ' ms a layer on ' + helperName
      + ', ' + Math.round(h.leaderLayerMs) + ' ms on ' + leadName);
  else if (h.leaderRate > 0 && h.helperRate > 0)
    words.push('measured prompt speed ' + fmtRate(h.leaderRate) + ' on ' + leadName
      + ' and ' + fmtRate(h.helperRate) + ' on ' + helperName);
  else if (h.source === 'half')
    words.push('nothing measured yet: half the layers');
  return words.join(' \u00b7 ');
}

function topoPlanError(issue) {
  return issue.level === 'error' && !issue.busy;
}

function fmtCtxK(n) {
  const v = Math.round(Number(n));
  if (!Number.isFinite(v) || v <= 0) return '';
  return v % 1024 === 0 ? (v / 1024) + 'K' : fmtInt(v);
}

function parseCtxDraft(rawText, minCtx, maxCtx) {
  const text = String(rawText || '').trim();
  if (!text) return null;
  const kMatch = /^(\d+(?:\.\d+)?)\s*[kK]$/.exec(text);
  let raw = NaN;
  if (kMatch) raw = Math.floor(Number(kMatch[1]) * 1024);
  else if (/^\d{1,3}(?:,\d{3})+$/.test(text) || /^\d+$/.test(text)) raw = parseInt(text.replace(/,/g, ''), 10);
  if (!Number.isFinite(raw) || raw <= 0) return null;
  const lo = minCtx > 0 ? minCtx : 4096;
  if (raw < lo) return { ok: false, reason: 'min', ctx: raw, message: 'Minimum is ' + fmtCtxK(lo) };
  if (maxCtx > 0 && raw > maxCtx) return { ok: false, reason: 'max', ctx: raw, message: 'Max for this model is ' + fmtCtxK(maxCtx) };
  return { ok: true, ctx: raw };
}

function normalizeCtxOptions(answer) {
  const raw = Array.isArray(answer && answer.contextOptions) ? answer.contextOptions : [];
  const maxCtx = answer && answer.maxCtx > 0 ? answer.maxCtx : 0;
  const savedCtx = answer && answer.savedCtx > 0 ? answer.savedCtx : 0;
  const bestFitCtx = answer && answer.bestFitCtx > 0 ? answer.bestFitCtx : 0;
  const seen = new Map();
  const out = [];
  for (const item of raw) {
    if (!item || !(item.ctx > 0)) continue;
    if (item.fits !== true) continue;
    if (maxCtx > 0 && item.ctx > maxCtx) continue;
    const prev = seen.get(item.ctx);
    if (prev) {
      if (item.saved) prev.saved = true;
      if (item.bestFit) prev.bestFit = true;
      continue;
    }
    const opt = {
      ctx: item.ctx,
      fits: true,
      saved: item.saved === true || (savedCtx > 0 && item.ctx === savedCtx),
      bestFit: item.bestFit === true || (bestFitCtx > 0 && item.ctx === bestFitCtx),
    };
    seen.set(item.ctx, opt);
    out.push(opt);
  }
  out.sort((a, b) => a.ctx - b.ctx);
  return out;
}

const ctxCombo = {
  open: false,
  draft: '',
  dirty: false,
  activeIndex: -1,
  probeCtx: null,
  probeFits: null,
  probePending: false,
  probeKey: '',
  probeSeq: 0,
  probeTimer: 0,
  state: null,
};

function clearCtxProbe() {
  if (ctxCombo.probeTimer) {
    clearTimeout(ctxCombo.probeTimer);
    ctxCombo.probeTimer = 0;
  }
  ctxCombo.probeSeq++;
  ctxCombo.probeCtx = null;
  ctxCombo.probeFits = null;
  ctxCombo.probePending = false;
  ctxCombo.probeKey = '';
}

function closeCtxCombo() {
  ctxCombo.open = false;
  ctxCombo.draft = '';
  ctxCombo.dirty = false;
  ctxCombo.activeIndex = -1;
  clearCtxProbe();
  const input = $('plan-ctx-input');
  if (input && document.activeElement === input && input.blur) input.blur();
}

function ctxProbeKey(ctx) {
  const c = planChoice({ ctx });
  return JSON.stringify([c.model, c.blend, c.placement, c.mode, c.members, c.node, c.streamRun, c.ngramTables, c.ctx]);
}

function scheduleCtxProbe(ctx) {
  const cs = ctxCombo.state;
  const preset = cs && cs.options.find((o) => o.ctx === ctx);
  if (preset) {
    clearCtxProbe();
    return;
  }
  const key = ctxProbeKey(ctx);
  if (ctxCombo.probeKey === key && (ctxCombo.probePending || ctxCombo.probeFits !== null)) return;
  clearCtxProbe();
  ctxCombo.probeCtx = ctx;
  ctxCombo.probePending = true;
  ctxCombo.probeKey = key;
  const seq = ++ctxCombo.probeSeq;
  ctxCombo.probeTimer = window.setTimeout(() => {
    ctxCombo.probeTimer = 0;
    planNow({ ctx }).then((a) => {
      if (seq !== ctxCombo.probeSeq || !ctxCombo.open || ctxCombo.probeKey !== key) return;
      const issues = (a && a.plan && Array.isArray(a.plan.issues)) ? a.plan.issues : [];
      const fits = !!(a && !a.refusal && !issues.some((i) => topoPlanError(i)));
      ctxCombo.probePending = false;
      ctxCombo.probeFits = fits;
      const rowEl = $('plan-ctx');
      if (rowEl && ctxCombo.state) syncPlanCtxMenu(rowEl, ctxCombo.state);
    }).catch(() => {
      if (seq !== ctxCombo.probeSeq) return;
      ctxCombo.probePending = false;
      const rowEl = $('plan-ctx');
      if (rowEl && ctxCombo.state) syncPlanCtxMenu(rowEl, ctxCombo.state);
    });
  }, 400);
}

function ctxVisibleItems(cs) {
  const items = [];
  if (ctxCombo.dirty) {
    const parsed = parseCtxDraft(ctxCombo.draft, cs.minCtx, cs.maxCtx);
    if (parsed && parsed.ok) items.push({ custom: true, ctx: parsed.ctx });
  }
  for (const o of cs.options) items.push({ custom: false, ctx: o.ctx, fits: o.fits, saved: o.saved, bestFit: o.bestFit });
  return items;
}

function syncPlanCtxActive(rowEl) {
  const input = rowEl.querySelector('#plan-ctx-input');
  const menu = rowEl.querySelector('#plan-ctx-listbox');
  if (!input || !menu) return;
  const opts = Array.from(menu.querySelectorAll('[role="option"]'));
  if (!ctxCombo.open || !opts.length || ctxCombo.activeIndex < 0 || ctxCombo.activeIndex >= opts.length) {
    for (const o of opts) {
      o.classList.remove('is-active');
      o.setAttribute('aria-selected', 'false');
    }
    input.removeAttribute('aria-activedescendant');
    return;
  }
  opts.forEach((o, i) => {
    const on = i === ctxCombo.activeIndex;
    o.classList.toggle('is-active', on);
    o.setAttribute('aria-selected', String(on));
  });
  const activeEl = opts[ctxCombo.activeIndex];
  input.setAttribute('aria-activedescendant', activeEl.id);
  if (activeEl.scrollIntoView) activeEl.scrollIntoView({ block: 'nearest' });
}

function ctxCustomPill(item, cs) {
  const preset = cs.options.find((o) => o.ctx === item.ctx);
  if (preset) return { text: preset.fits ? 'fits' : 'too big', cls: preset.fits ? 'is-ok' : 'is-bad' };
  const key = ctxProbeKey(item.ctx);
  if (ctxCombo.probeKey !== key) return { text: '', cls: '' };
  if (ctxCombo.probePending) return { text: '\u2026', cls: 'is-wait' };
  if (ctxCombo.probeFits !== null) return { text: ctxCombo.probeFits ? 'fits' : 'too big', cls: ctxCombo.probeFits ? 'is-ok' : 'is-bad' };
  return { text: '', cls: '' };
}

function syncPlanCtxMenu(rowEl, cs) {
  const trigger = rowEl.querySelector('#plan-ctx-trigger');
  const pop = rowEl.querySelector('#plan-ctx-popover');
  const input = rowEl.querySelector('#plan-ctx-input');
  const menu = rowEl.querySelector('#plan-ctx-listbox');
  if (!trigger || !pop || !input || !menu) return;
  trigger.setAttribute('aria-expanded', String(ctxCombo.open));
  input.setAttribute('aria-expanded', String(ctxCombo.open));
  pop.hidden = !ctxCombo.open;
  if (!ctxCombo.open) {
    menu.dataset.sig = '';
    clear(menu);
    input.removeAttribute('aria-activedescendant');
    return;
  }
  const parsed = ctxCombo.dirty ? parseCtxDraft(ctxCombo.draft, cs.minCtx, cs.maxCtx) : null;
  const statusText = parsed && !parsed.ok ? parsed.message : '';
  const items = ctxVisibleItems(cs);
  if (ctxCombo.activeIndex >= items.length) ctxCombo.activeIndex = items.length - 1;
  const rows = items.map((item) => (item.custom
    ? { custom: true, ctx: item.ctx, pill: ctxCustomPill(item, cs) }
    : { custom: false, ctx: item.ctx, fits: item.fits, saved: item.saved, bestFit: item.bestFit }));
  const sig = JSON.stringify({ statusText, rows });
  if (menu.dataset.sig === sig && menu.childElementCount > 0) {
    syncPlanCtxActive(rowEl);
    return;
  }
  menu.dataset.sig = sig;
  clear(menu);
  if (statusText) {
    const st = el('div', 'plan-ctx-status', statusText);
    st.setAttribute('role', 'status');
    menu.append(st);
    if (cs.options.length) {
      const sep = el('div', 'plan-ctx-sep');
      sep.setAttribute('role', 'presentation');
      menu.append(sep);
    }
  }
  let presetIdx = 0;
  for (const item of rows) {
    if (item.custom) {
      const optEl = el('div', 'plan-ctx-opt plan-ctx-custom');
      optEl.id = 'plan-ctx-opt-custom';
      optEl.setAttribute('role', 'option');
      optEl.setAttribute('aria-selected', 'false');
      optEl.dataset.ctx = String(item.ctx);
      const lbl = el('span', 'plan-ctx-custom-label');
      lbl.append(el('span', 'plan-ctx-use', 'Use '), el('span', 'plan-ctx-val', fmtCtxK(item.ctx)));
      optEl.append(lbl);
      if (item.pill.text) optEl.append(' ', el('span', 'plan-ctx-pill ' + item.pill.cls, item.pill.text));
      menu.append(optEl);
      if (cs.options.length) {
        const sep = el('div', 'plan-ctx-sep');
        sep.setAttribute('role', 'presentation');
        menu.append(sep);
      }
    } else {
      const optEl = el('div', 'plan-ctx-opt');
      optEl.id = 'plan-ctx-opt-' + (presetIdx++);
      optEl.setAttribute('role', 'option');
      optEl.setAttribute('aria-selected', 'false');
      optEl.dataset.ctx = String(item.ctx);
      const left = el('span', 'plan-ctx-opt-main');
      const dot = el('span', 'plan-ctx-dot is-ok');
      dot.setAttribute('aria-hidden', 'true');
      left.append(dot, el('span', 'plan-ctx-val', fmtCtxK(item.ctx)));
      optEl.append(left);
      if (item.saved) optEl.append(' ', el('span', 'plan-ctx-tag', 'saved'));
      else if (item.bestFit) optEl.append(' ', el('span', 'plan-ctx-tag is-ok', 'best fit'));
      menu.append(optEl);
    }
  }
  syncPlanCtxActive(rowEl);
}

function syncPlanCtxRow(rowEl, cs) {
  ctxCombo.state = cs;
  const tip = rowEl.querySelector('.plan-ctx-tip');
  if (tip) {
    tip.textContent = cs.savedCtx > 0
      ? 'Only for this launch. Your saved Context (' + fmtCtxK(cs.savedCtx) + ') stays the same.'
      : 'Only for this launch. Your saved Context stays the same.';
  }
  const trigger = rowEl.querySelector('#plan-ctx-trigger');
  const valEl = rowEl.querySelector('.plan-ctx-trigger-val');
  if (valEl) valEl.textContent = fmtCtxK(cs.currentCtx);
  if (trigger) trigger.classList.toggle('is-err', !cs.currentFits);
  const input = rowEl.querySelector('#plan-ctx-input');
  if (input && !ctxCombo.open) input.value = '';
  syncPlanCtxMenu(rowEl, cs);
}

function openCtxCombo(rowEl, { focusInput = !touchLed() } = {}) {
  const cs = ctxCombo.state;
  if (!cs) return;
  ctxCombo.open = true;
  ctxCombo.dirty = false;
  ctxCombo.draft = '';
  ctxCombo.activeIndex = -1;
  clearCtxProbe();
  const input = rowEl.querySelector('#plan-ctx-input');
  if (input) input.value = '';
  syncPlanCtxRow(rowEl, cs);
  if (input && focusInput) input.focus();
}

function ctxInfoIconSvg() {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'reveal-icon');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('aria-hidden', 'true');
  const dot = document.createElementNS(NS, 'circle');
  dot.setAttribute('cx', '8');
  dot.setAttribute('cy', '4.75');
  dot.setAttribute('r', '1');
  dot.setAttribute('fill', 'currentColor');
  const stem = document.createElementNS(NS, 'path');
  stem.setAttribute('d', 'M8 7.5v4.25');
  stem.setAttribute('fill', 'none');
  stem.setAttribute('stroke', 'currentColor');
  stem.setAttribute('stroke-width', '1.6');
  stem.setAttribute('stroke-linecap', 'round');
  svg.append(dot, stem);
  return svg;
}

function buildPlanCtxRow(cs) {
  const rowEl = el('div', 'plan-control plan-ctx');
  rowEl.id = 'plan-ctx';
  const label = el('span', 'plan-control-label plan-ctx-label');
  label.append(document.createTextNode('Context'));
  const info = el('span', 'reveal plan-ctx-info');
  info.dataset.reveal = 'plan-ctx-info';
  const infoBtn = el('button', 'reveal-btn plan-ctx-info-btn');
  infoBtn.type = 'button';
  infoBtn.setAttribute('aria-label', 'Context for this launch');
  infoBtn.setAttribute('aria-expanded', 'false');
  infoBtn.append(ctxInfoIconSvg());
  const tip = el('span', 'reveal-pop plan-ctx-tip');
  tip.setAttribute('role', 'tooltip');
  info.append(infoBtn, tip);
  label.append(info);

  const box = el('div', 'plan-ctx-box');
  const trigger = el('button', 'plan-ctx-trigger');
  trigger.type = 'button';
  trigger.id = 'plan-ctx-trigger';
  trigger.setAttribute('aria-haspopup', 'dialog');
  trigger.setAttribute('aria-expanded', 'false');
  trigger.setAttribute('aria-controls', 'plan-ctx-popover');
  trigger.setAttribute('aria-label', 'Context for this launch');
  const trigVal = el('span', 'plan-ctx-trigger-val');
  const chev = el('span', 'plan-ctx-chevron');
  chev.setAttribute('aria-hidden', 'true');
  chev.append(svgIcon('chevron'));
  trigger.append(trigVal, chev);

  const pop = el('div', 'plan-ctx-menu');
  pop.id = 'plan-ctx-popover';
  pop.hidden = true;
  const inputWrap = el('div', 'plan-ctx-input-wrap');
  const input = document.createElement('input');
  input.className = 'plan-ctx-input';
  input.id = 'plan-ctx-input';
  input.type = 'text';
  input.setAttribute('role', 'combobox');
  input.setAttribute('aria-autocomplete', 'list');
  input.setAttribute('aria-expanded', 'false');
  input.setAttribute('aria-controls', 'plan-ctx-listbox');
  input.setAttribute('aria-label', 'Custom context size');
  input.placeholder = 'Type a size (e.g. 200K)';
  input.autocomplete = 'off';
  input.spellcheck = false;
  inputWrap.append(input);
  const topSep = el('div', 'plan-ctx-sep');
  topSep.setAttribute('role', 'presentation');
  const menu = el('div', 'plan-ctx-list');
  menu.id = 'plan-ctx-listbox';
  menu.setAttribute('role', 'listbox');
  menu.setAttribute('aria-label', 'Context options');
  pop.append(inputWrap, topSep, menu);
  box.append(trigger, pop);
  rowEl.append(label, box);

  const toggleMenu = () => {
    const cur = ctxCombo.state;
    if (!cur) return;
    if (ctxCombo.open) {
      closeCtxCombo();
      syncPlanCtxRow(rowEl, cur);
    } else {
      openCtxCombo(rowEl);
    }
  };
  trigger.addEventListener('mousedown', (e) => {
    if (ctxCombo.open) e.preventDefault();
  });
  trigger.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleMenu();
  });
  trigger.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!ctxCombo.open) openCtxCombo(rowEl, { focusInput: true });
      else input.focus();
    } else if (e.key === 'Escape' && ctxCombo.open) {
      e.preventDefault();
      e.stopPropagation();
      closeCtxCombo();
      if (ctxCombo.state) syncPlanCtxRow(rowEl, ctxCombo.state);
    }
  });
  input.addEventListener('input', () => {
    const cur = ctxCombo.state;
    if (!cur) return;
    ctxCombo.open = true;
    ctxCombo.draft = input.value;
    ctxCombo.dirty = input.value.length > 0;
    const parsed = ctxCombo.dirty ? parseCtxDraft(ctxCombo.draft, cur.minCtx, cur.maxCtx) : null;
    if (parsed && parsed.ok) {
      ctxCombo.activeIndex = 0;
      scheduleCtxProbe(parsed.ctx);
    } else {
      clearCtxProbe();
      ctxCombo.activeIndex = -1;
    }
    syncPlanCtxRow(rowEl, cur);
  });
  input.addEventListener('keydown', (e) => {
    const cur = ctxCombo.state;
    if (!cur) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const items = ctxVisibleItems(cur);
      if (!items.length) return;
      if (e.key === 'ArrowDown') {
        ctxCombo.activeIndex = ctxCombo.activeIndex < 0 ? 0 : (ctxCombo.activeIndex + 1) % items.length;
      } else {
        ctxCombo.activeIndex = ctxCombo.activeIndex <= 0 ? items.length - 1 : ctxCombo.activeIndex - 1;
      }
      syncPlanCtxActive(rowEl);
      return;
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      const items = ctxVisibleItems(cur);
      if (ctxCombo.activeIndex >= 0 && ctxCombo.activeIndex < items.length) {
        setRunCtx(items[ctxCombo.activeIndex].ctx, cur.savedCtx);
        trigger.focus();
        return;
      }
      if (ctxCombo.dirty) {
        const parsed = parseCtxDraft(ctxCombo.draft, cur.minCtx, cur.maxCtx);
        if (parsed && parsed.ok) {
          setRunCtx(parsed.ctx, cur.savedCtx);
          trigger.focus();
        }
      }
      return;
    }
    if (e.key === 'Escape' && ctxCombo.open) {
      e.preventDefault();
      e.stopPropagation();
      closeCtxCombo();
      syncPlanCtxRow(rowEl, cur);
      trigger.focus();
    }
  });
  menu.addEventListener('mousedown', (e) => { e.preventDefault(); });
  menu.addEventListener('click', (e) => {
    const opt = e.target.closest && e.target.closest('[role="option"]');
    if (!opt) return;
    const v = Number(opt.dataset.ctx);
    if (v > 0) {
      setRunCtx(v, ctxCombo.state ? ctxCombo.state.savedCtx : 0);
      trigger.focus();
    }
  });
  menu.addEventListener('mouseover', (e) => {
    const opt = e.target.closest && e.target.closest('[role="option"]');
    if (!opt) return;
    const idx = Array.from(menu.querySelectorAll('[role="option"]')).indexOf(opt);
    if (idx >= 0 && idx !== ctxCombo.activeIndex) {
      ctxCombo.activeIndex = idx;
      syncPlanCtxActive(rowEl);
    }
  });

  syncPlanCtxRow(rowEl, cs);
  return rowEl;
}

function renderTopoPlan(plan, byId, runs, answer, benchActive = false) {
  const box = $('topo-plan');
  if (!box) return;
  const selNode = ui.node ? byId.get(ui.node) : null;
  let offlineNode = null;
  if (selNode && (selNode.offline === true
      || selNode.status === 'offline' || selNode.status === 'down')) {
    const name = selNode.label || nodeLabel(selNode.id);
    const used = plan.per ? [...plan.per.keys()] : [];
    const host = used.length === 1 ? byId.get(used[0]) : null;
    const runsOn = host ? (host.self ? 'this Mac' : (host.label || nodeLabel(host.id)))
      : used.length > 1 ? used.length + ' Macs' : '';
    const model = plan.model ? modelLabelWithTier(plan.model) : '';
    offlineNode = el('div', 'plan-msg is-warn plan-offline', name + ' isn\u2019t responding'
      + (runsOn && model && !used.includes(selNode.id) ? ', so ' + model + ' runs on ' + runsOn : '') + '.');
  }
  if (plan.pending) {
    closeCtxCombo();
    clear(box);
    if (offlineNode) box.append(offlineNode);
    const waiting = el('div', 'plan-msg', 'Planning\u2026');
    waiting.setAttribute('role', 'status');
    box.append(waiting);
    $('topo-save-blend').hidden = true;
    return;
  }
  const streamed = !!(answer && answer.streams);
  const errors = plan.issues.filter((i) => topoPlanError(i));
  const warns = plan.issues.filter((i) => i.level === 'warn' && !(streamed && i.size));
  const infos = plan.issues.filter((i) => i.level === 'info');
  const busy = plan.issues.find((i) => i.busy) || null;
  const onBench = ui.tab === 'bench';
  const wrapCls = 'plan' + (errors.length ? ' is-bad'
    : busy ? ' is-busy' : (warns.length ? ' is-warn' : ' is-ok'));

  const row = plan.model;
  const beforeNodes = [];
  const afterNodes = [];
  const title = el('div', 'plan-title');
  const nameText = row ? modelLabelWithTier(row) : 'No model selected';
  const nameEl = el('span', 'plan-name', nameText);
  if (nameText.length > 48) nameEl.title = nameText;
  title.append(nameEl);
  const metaEl = el('small', 'plan-meta');
  title.append(metaEl);
  beforeNodes.push(title);
  const modeLine = metaEl;
  const count = plan.nodes.length;
  const out = plan.leftOut ? plan.leftOut.size : 0;
  const across = count
    ? ' across ' + (out ? count + ' of ' + (count + out) : count)
      + (count === 1 && !out ? ' machine' : ' machines')
    : '';
  const lead = answer ? clusterNodeById(answer.leader) : null;
  const leadMachine = lead ? byId.get(lead.id) : null;
  const leadLabel = leadMachine ? leadMachine.label : (lead && (lead.name || lead.host)) || null;
  const ledByThis = !leadMachine || leadMachine.self;
  const next = benchActive ? 'Next benchmark \u00b7 ' : (runs.length ? 'Next launch \u00b7 ' : '');
  const modeWords = next + (plan.mode === 'single'
    ? 'Single on ' + (ledByThis ? 'this machine' : leadLabel)
    : plan.mode === 'helper' ? (helperPlanWords(plan, lead, byId) || 'Co-Prefill' + across)
      : plan.mode.charAt(0).toUpperCase() + plan.mode.slice(1) + across
        + (!ledByThis && leadLabel ? ' \u00b7 led by ' + leadLabel : ''));
  const g = row && row.gguf;
  const weighs = g ? measured(g.residentBytes) || measured(g.fileBytes) : null;
  modeLine.textContent = [modeWords, weighs > 0 ? fmtBytes(weighs) : null,
    g && g.blockCount ? g.blockCount + ' layers' : null].filter(Boolean).join(' \u00b7 ');
  if (g) {
    const more = [modelSizeLine(g), g.arch].filter((b) => b && b !== DASH).join(' \u00b7 ');
    nameEl.title = (nameText.length > 48 ? nameText + '\n' : '') + more;
  }
  const memory = planMemoryRow(plan, byId, lead ? lead.id : null);
  if (memory) {
    title.append(memory.free);
    beforeNodes.push(memory.wrap);
  }
  const saidByBar = (issue) => !!memory && issue.split === true;
  if (memory) {
    const words = plan.issues.filter(saidByBar).map((i) => i.text).join(' ');
    if (words) {
      memory.wrap.append(el('span', 'sr-only', words));
      memory.wrap.dataset.split = words;
    }
  }
  const takePart = plan.leftOut && plan.leftOut.size && !ui.blend && $('topo-graph') && !$('topo-graph').hidden
    ? plan.nodes.length + ' of ' + (plan.nodes.length + plan.leftOut.size) + ' machines take part' : null;
  const notes = infos.filter((i) => !saidByBar(i));
  const shownNote = (i) => !(takePart && i.text.startsWith(takePart));
  if (!errors.length) {
    const okText = plan.ok && notes.length && shownNote(notes[notes.length - 1])
      ? notes[notes.length - 1].text : null;
    if (okText) beforeNodes.push(el('div', 'plan-msg', okText));
  }
  const verdictIssue = errors[0] || (busy && !onBench ? busy : null) || warns[0] || null;
  for (const issue of errors) if (issue !== verdictIssue) beforeNodes.push(el('div', 'plan-msg is-err', issue.text));
  for (const issue of warns) if (issue !== verdictIssue) beforeNodes.push(el('div', 'plan-msg is-warn', issue.text));
  for (const issue of notes) {
    if (errors.length === 0 && issue === notes[notes.length - 1]) continue;
    if (!shownNote(issue)) continue;
    beforeNodes.push(el('div', 'plan-msg', issue.text));
  }

  const ctxChoice = ui.selected && ui.ctxRunFor === ui.selected && ui.ctxRun > 0 ? ui.ctxRun : null;
  const ctxOptions = normalizeCtxOptions(answer);
  const ctxHasFit = !!(answer && answer.bestFitCtx > 0) || ctxOptions.some((o) => o.fits);
  const showCtx = !onBench && !benchActive && !!(registry && registry.canControl) && !!answer && !!row
    && (ctxChoice !== null || (answer.savedCtxFits === false && ctxHasFit));
  let ctxState = null;
  if (showCtx) {
    const savedCtx = (answer && answer.savedCtx > 0 ? answer.savedCtx : 0) || (row && row.ctx > 0 ? row.ctx : 0);
    const currentCtx = ctxChoice || (answer && answer.requestedCtx > 0 ? answer.requestedCtx : 0) || savedCtx;
    const sizeErr = plan.issues.some((i) => i.size === true && topoPlanError(i));
    const anyRefusal = !!(answer && answer.refusal && !plan.issues.some((i) => i.busy));
    const currentOpt = ctxOptions.find((o) => o.ctx === currentCtx) || null;
    const answerMatchesCtx = !!(answer && answer.requestedCtx === currentCtx);
    const currentFits = answerMatchesCtx
      ? (!sizeErr && !anyRefusal && !(currentOpt && !currentOpt.fits))
      : (currentOpt ? currentOpt.fits
        : (ctxCombo.probeCtx === currentCtx && ctxCombo.probeFits !== null ? ctxCombo.probeFits : (!sizeErr && !anyRefusal)));
    ctxState = {
      savedCtx,
      currentCtx,
      currentFits,
      minCtx: (answer && answer.minCtx > 0) ? answer.minCtx : 4096,
      maxCtx: (answer && answer.maxCtx > 0) ? answer.maxCtx : 0,
      options: ctxOptions,
    };
  } else if (ctxCombo.open) {
    closeCtxCombo();
  }

  const needed = plan.issues.some((i) => i.size === true
    && (i.level === 'error' || (plan.mode === 'pipeline' && i.level === 'warn')));
  const runChoice = ui.selected && ui.streamRunFor === ui.selected && ui.streamRun !== null
    ? ui.streamRun : null;
  const offered = runChoice !== null || (needed && !streamed);
  if (offered && answer && answer.launchStreamsOffered && plan.bytes > 0
      && registry && registry.canControl) {
    const ctl = el('div', 'plan-control');
    ctl.id = 'plan-stream';
    const label = el('span', 'plan-control-label');
    label.append(document.createTextNode('SSD streaming'));
    label.append(el('span', 'plan-control-state', streamed ? 'On' : 'Off'));
    ctl.title = streamed
      ? 'Streaming this launch. Turn it off to load the model into memory the ordinary way.'
      : (plan.nodes && plan.nodes.length > 1)
        ? 'Reads weights from disk on each Mac instead of holding them all in memory, '
          + 'letting a model larger than your Macs\u2019 combined memory run.'
        : 'Runs the weights from the file instead of holding them all in memory, which is what '
          + 'lets a model bigger than this machine run on it.';
    const sw = el('label', 'switch plan-switch');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = streamed;
    input.setAttribute('aria-label', 'SSD streaming for this launch');
    const track = el('span', 'switch-track');
    track.setAttribute('aria-hidden', 'true');
    sw.append(input, track);
    input.addEventListener('change', () => setRunStream(input.checked));
    ctl.append(label, sw);
    afterNodes.push(ctl);
  }
  const ngramChoice = ui.selected && ui.ngramRunFor === ui.selected ? ui.ngramRun : null;
  const ngramRefused = plan.issues.some((i) => i.ngrams && i.level === 'error');
  if ((ngramChoice || ngramRefused) && registry && registry.canControl) {
    const onSsd = ngramChoice === 'ssd';
    const ctl = el('div', 'plan-control');
    ctl.id = 'plan-ngrams';
    const label = el('span', 'plan-control-label');
    label.append(document.createTextNode('N-grams on SSD'));
    label.append(el('span', 'plan-control-state', onSsd ? 'On' : 'Off'));
    ctl.title = onSsd
      ? 'This launch reads the n-gram tables from the SSD. Turn it off to hold them in memory.'
      : 'Reads the n-gram tables from the SSD for this launch instead of holding them in memory.';
    const sw = el('label', 'switch plan-switch');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = onSsd;
    input.setAttribute('aria-label', 'N-grams on SSD for this launch');
    const track = el('span', 'switch-track');
    track.setAttribute('aria-hidden', 'true');
    sw.append(input, track);
    input.addEventListener('change', () => setRunNgrams(input.checked ? 'ssd' : 'ram'));
    ctl.append(label, sw);
    afterNodes.push(ctl);
  }

  let fullBand = null;
  if (row && !(busy && !errors.length && onBench)) {
    const sizeWarn = !errors.length && warns.some((w) => w.size);
    const state = errors.length ? 'is-bad' : busy ? 'is-busy' : warns.length ? 'is-warn' : 'is-ok';
    const full = errors.length || busy;
    const band = el(full ? 'div' : 'span', 'plan-band ' + state + (full ? '' : ' is-inline reveal'));
    if (!full) band.dataset.reveal = 'plan-flag';
    band.setAttribute('role', 'status');
    const headText = errors.length ? 'Won\u2019t run'
      : busy ? 'Benchmark running'
      : sizeWarn ? 'May not fit' : warns.length ? 'Ready, with a warning' : 'Ready to launch';
    const markText = errors.length ? '\u2715' : busy ? '\u2022' : warns.length ? '!' : '\u2713';
    const head = el('span', 'plan-band-head', headText);
    if (full) {
      const mark = el('span', 'plan-band-mark', markText);
      mark.setAttribute('aria-hidden', 'true');
      band.append(mark, head);
      if (verdictIssue) band.append(el('span', 'plan-band-why', verdictIssue.text));
      fullBand = band;
    } else {
      const mark = el('button', 'plan-band-mark reveal-btn', markText);
      mark.type = 'button';
      mark.setAttribute('aria-label', headText);
      mark.setAttribute('aria-expanded', 'false');
      const pop = el('span', 'reveal-pop');
      pop.append(head);
      if (verdictIssue) pop.append(el('span', 'plan-band-why', verdictIssue.text));
      band.append(mark, pop);
      title.append(band);
    }
  }

  const nodeSig = (n) => {
    if (!n) return '';
    let s = n.outerHTML;
    const boxes = n.querySelectorAll ? n.querySelectorAll('input[type="checkbox"]') : [];
    for (const cb of boxes) s += ':' + (cb.checked ? '1' : '0');
    return s;
  };
  const planSig = JSON.stringify([
    wrapCls,
    nodeSig(offlineNode),
    nodeSig(fullBand),
    beforeNodes.map(nodeSig),
    afterNodes.map(nodeSig),
  ]);
  const existingWrap = box.querySelector(':scope > .plan');
  const existingText = existingWrap && existingWrap.querySelector(':scope > .plan-main > .plan-text');
  const existingCtx = existingText && existingText.querySelector(':scope > #plan-ctx');
  const reuseCtx = !!(showCtx && existingCtx);
  if (reuseCtx) {
    if (existingWrap.dataset.planSig !== planSig) {
      for (const prev of Array.from(box.querySelectorAll(':scope > .plan-offline'))) prev.remove();
      if (offlineNode) existingWrap.before(offlineNode);
      existingWrap.className = wrapCls;
      for (const prev of Array.from(existingWrap.querySelectorAll(':scope > .plan-band'))) prev.remove();
      if (fullBand) existingWrap.prepend(fullBand);
      while (existingCtx.previousSibling) existingCtx.previousSibling.remove();
      while (existingCtx.nextSibling) existingCtx.nextSibling.remove();
      for (const node of beforeNodes) existingCtx.before(node);
      for (const node of afterNodes) existingText.append(node);
      existingWrap.dataset.planSig = planSig;
    } else {
      const streamCb = existingText.querySelector('#plan-stream input[type="checkbox"]');
      if (streamCb && streamCb.checked !== streamed) streamCb.checked = streamed;
      const ngramCb = existingText.querySelector('#plan-ngrams input[type="checkbox"]');
      if (ngramCb && ngramCb.checked !== (ngramChoice === 'ssd')) ngramCb.checked = ngramChoice === 'ssd';
    }
    syncPlanCtxRow(existingCtx, ctxState);
  } else {
    clear(box);
    if (offlineNode) box.append(offlineNode);
    const wrap = el('div', wrapCls);
    wrap.dataset.planSig = planSig;
    const main = el('div', 'plan-main');
    const text = el('div', 'plan-text');
    for (const node of beforeNodes) text.append(node);
    if (showCtx) text.append(buildPlanCtxRow(ctxState));
    for (const node of afterNodes) text.append(node);
    main.append(text);
    if (fullBand) wrap.append(fullBand);
    wrap.append(main);
    box.append(wrap);
  }

  const save = $('topo-save-blend');
  if (save) {
    const can = !errors.length && !!(registry && registry.canControl) && !!plan.model;
    save.hidden = !can;
    save.onclick = can ? () => openBlendDialog(plan) : null;
  }
}

let blendDialogPlan = null;
let blendSaving = false;

function openBlendDialog(plan) {
  const dlg = $('blend-dialog');
  const name = $('blend-dialog-name');
  if (!dlg || !name) return;
  blendDialogPlan = plan;
  blendSaving = false;
  name.value = '';
  syncBlendSave();
  openDialog(dlg);
  name.focus();
}

function syncBlendSave() {
  const name = $('blend-dialog-name');
  const save = $('blend-dialog-save');
  const state = $('blend-dialog-state');
  if (!name || !save) return;
  save.disabled = !name.value.trim() || blendSaving;
  if (state) state.textContent = blendSaving ? 'Saving\u2026' : '';
}

function closeBlendDialog() {
  closeDialog($('blend-dialog'));
  blendDialogPlan = null;
  blendSaving = false;
}

async function doBlendSave() {
  if (blendSaving) return;
  const name = $('blend-dialog-name');
  const plan = blendDialogPlan;
  if (!name || !plan) return;
  const id = name.value.trim();
  if (!id) return;
  blendSaving = true;
  syncBlendSave();
  const model = plan.model ? plan.model.id : '';
  const mode = plan.mode || 'single';
  const machines = plan.nodes
    .map((n) => n.name || n.label || n.id)
    .filter(Boolean).join(', ');
  try {
    await postJSON('blends', { id, blend: model, mode, machines });
    closeBlendDialog();
    renderModels();
  } catch (e) {
    blendSaving = false;
    syncBlendSave();
    const state = $('blend-dialog-state');
    if (state) state.textContent = String(e && e.message ? e.message : e);
  }
}

function benchExportPath(summary, action) {
  if (MOCK) return 'bench-' + action + '.json?id=' + encodeURIComponent(summary.id);
  const remote = summary.ranOnNode && summary.ranOnNode !== selfId();
  return 'bench/results/' + encodeURIComponent(summary.id) + '/' + action
    + (remote ? '?node=' + encodeURIComponent(summary.ranOnNode) : '');
}

function benchUploadOf(id) {
  const listed = (benchResults || []).find((r) => r.id === id);
  return (listed && listed.upload && listed.upload.state) ? listed.upload : null;
}

function benchUploading() {
  return (benchResults || []).some((r) => r.upload && r.upload.state === 'queued');
}

function benchUploadEl(up) {
  if (!up) return null;
  const line = el('span', 'bench-run-upload');
  const said = up.message ? up.message + ' ' : '';
  let words = null;
  if (up.state === 'queued') words = 'Uploading to Community Benchmarks…';
  else if (up.state === 'published') words = 'On Community Benchmarks.';
  else if (up.state === 'review') words = 'Sent to Community Benchmarks. It shows there after a quick review.';
  else if (up.state === 'retry') words = 'Not on Community Benchmarks yet. ' + said + 'Jucee tries again on its own.';
  else if (up.state === 'refused') words = 'Community Benchmarks refused this run: ' + (up.message || 'it gave no reason.');
  else if (up.state === 'skipped') words = 'Not uploaded. ' + (up.message || '');
  else if (up.state === 'gave_up') words = 'Not uploaded. ' + said + 'Jucee stopped trying. Share sends it by hand.';
  if (!words) return null;
  line.append(document.createTextNode(words.trim()));
  if (up.state === 'published' && up.link) {
    const a = el('a', null, 'Open');
    a.href = up.link;
    a.target = '_blank';
    a.rel = 'noopener';
    line.append(' ', a);
  }
  if (up.state === 'refused' || up.state === 'skipped' || up.state === 'gave_up') line.classList.add('is-off');
  return line;
}

function benchShareRefusal(summary) {
  if (!summary || summary.status !== 'done' || summary.error) return 'This run did not finish, so it cannot be shared.';
  if (!registry || !registry.canControl) return 'This Jucee is read-only.';
  return '';
}

async function benchSaveShareable(summary) {
  try {
    const doc = await getJSON(benchExportPath(summary, 'export'));
    const blob = new Blob([JSON.stringify(doc, null, 2) + '\n'], { type: 'application/json' });
    benchDownloadBlob(blob, 'benchmark-' + summary.id + '-shareable.json');
  } catch (e) {
    setActionError(e.message);
  }
}

async function benchSharePost(path, body) {
  let res;
  try {
    res = await fetch(urlFor(path), {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch (e) {
    return { status: 0, text: '', payload: null };
  }
  const text = await res.text().catch(() => '');
  let payload = null;
  try { payload = JSON.parse(text); } catch (e) { payload = null; }
  const code = payload && payload.error && payload.error.code;
  if (res.status === 401 && (code === 'login_required' || code === 'unsigned')) requireLogin();
  return { status: res.status, text, payload };
}

const shareDialog = { summary: null, asked: 0, opened: 0, timer: null, shown: '', body: null, ready: false,
                      waiting: false, sending: false, said: null };

function shareDialogInputs() {
  const body = {};
  const handle = $('share-dialog-handle').value.trim();
  const note = $('share-dialog-note').value;
  if (handle) body.handle = handle;
  if (note.trim()) body.note = note;
  return body;
}

function openShareDialog(summary, glyph) {
  const dlg = $('share-dialog');
  if (!dlg || !summary) return;
  clearTimeout(shareDialog.timer);
  Object.assign(shareDialog, { summary, timer: null, shown: '', body: null, ready: false,
                               waiting: true, sending: false, said: null });
  shareDialog.opened++;
  $('share-dialog-handle').value = '';
  $('share-dialog-note').value = '';
  syncShareDialog();
  openDialog(dlg, glyph || undefined);
  askShareExport();
}

function shareInputChanged() {
  if (!shareDialog.summary) return;
  shareDialog.ready = false;
  shareDialog.said = null;
  clearTimeout(shareDialog.timer);
  shareDialog.timer = setTimeout(askShareExport, 300);
  syncShareDialog();
}

async function askShareExport() {
  const summary = shareDialog.summary;
  if (!summary) return;
  const asked = ++shareDialog.asked;
  const body = shareDialogInputs();
  shareDialog.waiting = !shareDialog.shown;
  syncShareDialog();
  const ans = await benchSharePost(benchExportPath(summary, 'export'), body);
  if (asked !== shareDialog.asked || shareDialog.summary !== summary) return;
  shareDialog.waiting = false;
  if (ans.status === 200 && ans.payload) {
    shareDialog.shown = ans.text;
    shareDialog.body = body;
    shareDialog.ready = true;
    shareDialog.said = null;
  } else {
    shareDialog.ready = false;
    shareDialog.said = { text: (ans.payload && ans.payload.error && ans.payload.error.message)
      || 'Couldn’t load this benchmark.' };
  }
  syncShareDialog();
}

function shareAnswerWords(ans) {
  if (ans.status === 200 && ans.payload && typeof ans.payload.code === 'number') {
    const a = ans.payload;
    if (a.code === 201) return { text: 'Published.', link: a.link, done: true };
    if (a.code === 202) return { text: 'Waiting for a quick review.', done: true };
    if (a.code === 409) return { text: 'Already shared.', link: a.link, done: true };
    if (a.code === 429) {
      const minutes = Math.max(1, Math.ceil((a.retryAfter || 60) / 60));
      return { text: 'Too many uploads. Try again in ' + minutes
        + (minutes === 1 ? ' minute.' : ' minutes.') };
    }
    return { text: a.message || 'Couldn’t upload the benchmark (error ' + a.code + ').' };
  }
  const code = ans.payload && ans.payload.error && ans.payload.error.code;
  if (ans.status === 0) {
    return { text: 'Couldn’t confirm the upload. Try again.' };
  }
  return { text: (ans.payload && ans.payload.error && ans.payload.error.message)
    || 'Couldn’t upload the benchmark (error ' + ans.status + ').', stale: code === 'changed' };
}

async function doShareSend() {
  const summary = shareDialog.summary;
  if (!summary) return;
  if (shareDialog.said && shareDialog.said.done) { closeShareDialog(); return; }
  if (!shareDialog.ready || shareDialog.sending) return;
  shareDialog.sending = true;
  syncShareDialog();
  const opened = shareDialog.opened;
  const ans = await benchSharePost(benchExportPath(summary, 'share'),
    Object.assign({}, shareDialog.body, { shown: shareDialog.shown }));
  if (shareDialog.summary !== summary || shareDialog.opened !== opened) return;
  shareDialog.sending = false;
  shareDialog.said = shareAnswerWords(ans);
  if (shareDialog.said.stale) {
    shareDialog.ready = false;
    askShareExport();
  }
  syncShareDialog();
  const dlg = $('share-dialog');
  const send = $('share-dialog-send');
  if (dlg && send && !send.disabled && !dlg.contains(document.activeElement)) send.focus();
}

function syncShareDialog() {
  const pre = $('share-dialog-json');
  const wait = $('share-dialog-wait');
  const state = $('share-dialog-state');
  const send = $('share-dialog-send');
  if (!pre || !state || !send) return;
  let pretty = '';
  if (shareDialog.shown) {
    try { pretty = JSON.stringify(JSON.parse(shareDialog.shown), null, 2); } catch (e) { pretty = shareDialog.shown; }
  }
  if (pre.textContent !== pretty) pre.textContent = pretty;
  if (wait) {
    wait.hidden = !shareDialog.waiting;
    if (shareDialog.waiting && !wait.firstChild) wait.append(waitMark());
  }
  const said = shareDialog.said;
  const done = !!(said && said.done);
  clear(state);
  if (shareDialog.sending) state.append(document.createTextNode('Sending…'));
  else if (said) {
    state.append(document.createTextNode(said.text));
    if (said.link) {
      const a = el('a', null, 'Open on jucee.ai');
      a.href = said.link;
      a.target = '_blank';
      a.rel = 'noopener';
      state.append(a);
    }
  }
  send.textContent = done ? 'Done' : 'Share';
  send.disabled = !done && (!shareDialog.ready || shareDialog.sending);
  $('share-dialog-cancel').hidden = done;
  for (const id of ['share-dialog-handle', 'share-dialog-note']) $(id).disabled = done || shareDialog.sending;
}

function shareDialogClosing() {
  const dlg = $('share-dialog');
  const opened = dialogInvokers.get(dlg);
  const glyph = $('bench-report-share');
  if (opened && glyph && (!opened.control || !opened.control.isConnected)) opened.control = glyph;
  clearTimeout(shareDialog.timer);
  shareDialog.asked++;
  Object.assign(shareDialog, { summary: null, timer: null, shown: '', body: null, ready: false,
                               waiting: false, sending: false, said: null });
}

function closeShareDialog() {
  shareDialogClosing();
  closeDialog($('share-dialog'));
}

function renderTopoSide(m, plan, links, byId, runs) {
  const side = $('topo-side');
  if (!side) return;
  const prevBody = side.querySelector('.side-body');
  const scroll = prevBody ? prevBody.scrollTop : 0;
  clear(side);
  if (!m) return;
  const mine = runOf(runs, m.id);
  const inRun = mine ? mine.machines.find((x) => x.id === m.id) || null : null;
  const launchHere = !inRun && !plan.transition && launchBesideRuns() && ui.node === m.id;
  const liveResident = inRun ? measured((metricsFor(m.id) || {}).residentModelBytes) : null;
  const entry = inRun
    ? { layers: inRun.inst.layers || null,
        weights: liveResident !== null && liveResident > 0 ? liveResident : 0,
        over: 0, live: true }
    : (plan.per.get(m.id) || null);
  const starting = !!(inRun && inRun.inst.state === 'starting') || (!inRun && plan.transition === 'starting');
  const stopping = (!!inRun && machineStopping(inRun)) || (!inRun && plan.transition === 'stopping');
  const between = starting || stopping;
  const others = inRun ? mine.machines.filter((x) => x.id !== m.id).map(runMachineName) : [];
  const role = inRun
    ? {
      main: inRun.inst.tensorParallel ? 'Tensor parallel'
        : (inRun.inst.role
          ? (inRun.inst.layers ? sentenceCase(sliceLayerWords(inRun.inst.layers)) : 'Running')
          : (stopping ? 'Stopping' : (starting ? 'Starting' : 'Running the full model'))),
      sub: [
        others.length ? 'with ' + others.join(', ') : null,
        inRun && !inRun.self && mine.uptimeSeconds > 0
          ? 'up ' + fmtDuration(mine.uptimeSeconds) : null,
      ].filter(Boolean).join(' \u00b7 '),
    }
    : (plan.transition
      ? { main: plan.transition === 'stopping' ? 'Stopping' : 'Starting', sub: '' }
      : (runs.length && !launchHere
        ? { main: 'Idle',
            sub: (runs.length === 1 ? 'the run is on ' : 'the runs are on ')
              + runs.map((r) => r.machines.map(runMachineName).join(', ')).join(' and ') }
        : topoRoleFor(m, entry, plan)));

  const head = el('div', 'side-head');
  head.append(glyph(between ? 'warn'
    : m.status === 'down' || m.status === 'offline' ? 'error'
      : m.status === 'updating' ? 'warn'
        : m.status === 'pending' ? 'unknown' : 'ok'));
  head.append(el('h2', 'side-name', m.label));
  head.append(el('span', 'side-tag', m.role));
  if (m.peer && m.peer.host) {
    const open = el('a', 'btn btn-icon side-open');
    open.append(svgIcon('external'));
    open.href = 'http://' + m.peer.host + ':' + (m.peer.port || '') + '/?tab=' + ui.tab;
    open.target = '_blank';
    open.rel = 'noreferrer';
    open.title = 'Open the console on ' + m.label;
    open.setAttribute('aria-label', 'Open the console on ' + m.label);
    head.append(open);
  }
  side.append(head);

  const body = el('div', 'side-body');

  const idleBesideRuns = !inRun && !launchHere && !plan.transition && runs.length > 0;
  const roleBox = el('div', 'role'
    + (inRun ? (between ? (stopping ? ' is-stopping' : ' is-starting') : ' is-running')
      : (plan.transition ? (' is-' + plan.transition)
        : (!idleBesideRuns && entry && entry.over > 0 ? ' is-over' : '')))
    + (inRun || plan.transition || (entry && !idleBesideRuns) ? '' : ' is-idle'));
  roleBox.style.setProperty('--nc', 'var(--node-' + m.colour + ')');
  roleBox.append(el('span', 'role-dot'));
  const roleText = el('div', 'role-text');
  roleText.append(el('div', 'role-main', role.main));
  if (role.sub) roleText.append(el('div', 'role-sub', role.sub));
  roleBox.append(roleText);
  body.append(roleBox);
  const noteLine = (note, label, text) => {
    note.append(el('span', 'side-note-label', label));
    note.append(el('span', 'side-note-sep', '\u00b7'));
    note.append(el('span', 'side-note-body', text));
  };
  if (m.status === 'updating' && !m.reached) {
    const note = el('div', 'side-note');
    noteLine(note, 'updating', 'restarting into a newer build');
    body.append(note);
  } else if (!m.reached && m.status !== 'pending') {
    const note = el('div', 'side-note is-bad');
    noteLine(note, 'Not answering', 'Check it\u2019s on and on the same network.');
    note.title = [m.read.why, m.read.detail].filter(Boolean).join(' \u00b7 ');
    body.append(note);
  } else {
    body.append(usageBlock(m, entry));
    const facts = topoMachineRows(m);
    const list = (rows) => {
      const kv = el('dl', 'kv');
      for (const [k, v] of rows) {
        kv.append(el('dt', null, k));
        const dd = el('dd');
        dd.append(typeof v === 'string' ? document.createTextNode(v) : v);
        kv.append(dd);
      }
      return kv;
    };
    const hardware = el('div', 'side-sec');
    hardware.append(el('div', 'side-label', 'Hardware'), list(facts));
    body.append(hardware);
    if (facts.more.length) {
      const more = document.createElement('details');
      more.className = 'side-more';
      more.open = !!ui.sideMoreOpen;
      more.addEventListener('toggle', () => { ui.sideMoreOpen = more.open; });
      more.append(el('summary', null, 'Details'), list(facts.more));
      hardware.append(more);
    }
  }

  if (m.download) {
    const d = m.download;
    const dl = el('div', 'side-dl');
    const line = el('div', 'side-dl-line');
    line.append(el('span', 'side-note-label', 'download'));
    const shown = transferPercent(d);
    line.append(el('span', null, d.interrupted
      ? 'interrupted at ' + fmtBytes(d.have)
      : (shown !== null ? Math.floor(shown) + '%' : fmtBytes(d.have))));
    dl.append(line);
    if (d.file) {
      const file = el('div', 'side-dl-file', d.file + (d.steps ? ' \u00b7 file ' + d.step + ' of ' + d.steps : ''));
      file.title = d.file;
      dl.append(file);
    }
    const bar = el('div', 'side-dl-bar');
    const fill = el('div', 'side-dl-fill' + (d.interrupted ? ' is-interrupted' : ''));
    const pct = d.interrupted ? 100 : (shown !== null ? shown : 0);
    fill.style.transform = 'scaleX(' + (Math.max(2, Math.min(100, pct)) / 100) + ')';
    bar.append(fill);
    dl.append(bar);
    const figures = [];
    if (d.active && d.have > 0 && d.total > 0) figures.push(fmtBytesPair(d.have, d.total));
    if (d.active && d.rate !== null && d.rate > 0) figures.push(fmtBytes(d.rate) + '/s');
    const route = transferRoute(d);
    if (d.active && route) figures.push('over ' + route);
    if (figures.length) dl.append(el('div', 'side-dl-figures', figures.join(' \u00b7 ')));
    body.append(dl);
  }

  const touching = links.filter((l) => l.a === m.id || l.b === m.id);
  const sec = el('div', 'side-sec');
  sec.append(el('div', 'side-label', 'Connections'));
  if (!m.reached && m.status !== 'pending') {
    sec.append(el('div', 'lk-none', 'Its connections show once it answers.'));
  } else if (!touching.length) {
    sec.append(el('div', 'lk-none', 'No connection to another Mac measured yet'));
  } else {
    for (const l of touching) {
      const otherId = l.a === m.id ? l.b : l.a;
      const other = byId.get(otherId);
      const row = el('div', 'lk-item');
      const top = el('div', 'lk-top');
      const dot = el('span', 'lk-dot');
      dot.dataset.state = l.answered ? 'up' : (l.offline ? 'offline' : 'down');
      top.append(dot, el('span', 'lk-name', other ? other.label : String(otherId).slice(0, 8)));
      row.append(top);
      const path = linkPathFor(l, m, byId);
      const speed = path.speedBps;
      const bits = [];
      const several = l.answered && l.cables && l.cables.length > 1;
      if (several) {
        bits.push(l.engine ? topoEngineLinkLabel(l, { rates: false })
                           : topoLinkLabel({ rttMs: l.rttMs, cables: l.cables }, { rates: false }));
      } else if (l.answered && l.engine) {
        bits.push(topoEngineLinkLabel(l));
        if (l.pipeline && l.transport !== 'rdma') {
          const s = fmtSpeed(speed);
          if (s) bits.push(s);
          const ms = fmtMs(l.rttMs);
          if (ms) bits.push(ms);
        }
      } else if (l.answered) {
        const s = fmtSpeed(speed);
        if (s) bits.push(s);
        const ms = fmtMs(l.rttMs);
        if (ms) bits.push(ms);
        if (l.transport) bits.push(l.transport.toUpperCase());
        if (!bits.length) bits.push('up');
      } else {
        bits.push(l.offline ? 'offline' : (l.pending ? 'not read yet' : (l.why || 'no link')));
      }
      top.append(el('span', 'lk-meta' + (l.answered ? '' : ' is-bad'), bits.join(' \u00b7 ')));
      const nearKind = ifaceKindName(path.near);
      const farKind = ifaceKindName(path.far);
      if (several) {
        row.append(cableRows(l, m));
      } else if (nearKind && farKind && fmtSpeed(path.near.speedBps) && fmtSpeed(path.far.speedBps)) {
        row.append(el('div', 'lk-path', nearKind + ' ' + fmtSpeed(path.near.speedBps)
          + ' \u21c4 ' + farKind + ' ' + fmtSpeed(path.far.speedBps)));
      }
      sec.append(row);
    }
  }
  body.append(sec);

  if (m.ahead) {
    body.append(el('div', 'side-foot-note', 'A newer build is on '
      + (m.ahead.name || m.ahead.host || 'another machine')));
  }
  side.append(body);
  body.scrollTop = scroll;

}

function cableRows(l, m) {
  const box = el('div', 'lk-cables');
  const mineIsA = l.a === m.id;
  for (const c of l.cables) {
    const near = mineIsA ? c.a : c.b, far = mineIsA ? c.b : c.a;
    const left = c.used === false;
    box.append(el('span', 'lk-cable-mark' + (left ? ' is-left' : (l.engine ? ' is-on' : ''))));
    const ports = [near, far].filter(Boolean).map((i) => i.name).join(' \u21c4 ');
    box.append(el('span', 'lk-cable-ports' + (left ? ' is-left' : ''), ports));
    box.append(el('span', 'lk-cable-rate', left ? '' : (fmtSpeed(c.bps) || '')));
    if (left && c.why) box.append(el('span', 'lk-cable-why', c.why));
  }
  return box;
}

function usageBlock(m, entry) {
  const box = el('div', 'usage');
  box.append(el('div', 'side-label', 'Usage'));
  box.append(memBlock(m, entry));
  const rows = [
    ['cpu', 'CPU', m.cpuPct, 'This machine has not reported its processor load yet.'],
    ['gpu', 'GPU', m.gpuPct, 'This machine\u2019s GPU driver does not report utilisation.'],
  ];
  for (const [kind, label, value, why] of rows) {
    const item = el('div', 'usage-item');
    const row = el('div', 'usage-row');
    row.append(el('span', 'usage-name', label));
    const val = el('span', 'usage-value', value === null ? DASH : pctText(value));
    if (value === null) {
      val.classList.add('is-unknown');
      val.title = why;
    }
    row.append(val);
    item.append(row);

    const bar = el('div', 'usage-bar' + (value === null ? ' is-unknown' : ''));
    if (value !== null) {
      const fill = el('i', 'usage-' + kind);
      fill.style.width = Math.max(0, Math.min(100, value)).toFixed(1) + '%';
      bar.append(fill);
    }
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label',
      label + ' usage: ' + (value === null ? 'not reported' : pctText(value)));
    if (value === null) bar.title = why;
    item.append(bar);
    box.append(item);
  }
  return box;
}

function pctText(value) {
  return (value < 10 ? value.toFixed(1) : String(Math.round(value))) + '%';
}

function memBarFractions(total, used, free, share, live) {
  if (!total || total <= 0) return { usedF: 0, shareF: 0 };
  const u = used === null ? 0 : Math.min(total, Math.max(0, used));
  const s = Math.max(0, share || 0);
  if (live && s > 0) {
    if (u >= s) {
      const shareF = Math.max(0, Math.min(1, s / total));
      return { usedF: Math.max(0, Math.min(1 - shareF, (u - s) / total)), shareF };
    }
    const usedF = Math.max(0, Math.min(1, u / total));
    return { usedF, shareF: Math.max(0, Math.min(1 - usedF, s / total)) };
  }
  const usedF = Math.max(0, Math.min(1, u / total));
  const shareF = Math.max(0, Math.min(1 - usedF, (free === null ? s : Math.min(s, free)) / total));
  return { usedF, shareF };
}

function memBlock(m, entry) {
  const box = el('div', 'mem');
  const top = el('div', 'mem-top');
  top.append(el('span', null, 'Memory'));
  const free = measured(m.memFree);
  const total = measured(m.memTotal);
  const right = el('span');
  if (free !== null && total !== null) {
    right.append(el('b', null, fmtInt(Math.round(free / GIB))));
    right.append(document.createTextNode(' GiB free of ' + fmtInt(Math.round(total / GIB))));
  } else {
    right.textContent = DASH;
    right.title = 'This machine hasn\'t reported its memory.';
  }
  top.append(right);
  box.append(top);

  const bar = el('div', 'mem-bar');
  const used = measured(m.memUsed) !== null ? m.memUsed
    : (total !== null && free !== null ? Math.max(0, total - free) : null);
  if (total) {
    const share = entry ? Math.max(0, entry.weights) : 0;
    const { usedF: uf, shareF: sf } = memBarFractions(total, used, free, share, !!(entry && entry.live));
    const usedF = uf * 100;
    const shareF = sf * 100;
    const usedEl = el('i', 'mem-used');
    usedEl.style.width = usedF.toFixed(2) + '%';
    bar.append(usedEl);
    if (shareF > 0) {
      const shareEl = el('i', 'mem-share' + (entry && entry.over > 0 ? ' is-over' : ''));
      shareEl.style.width = shareF.toFixed(2) + '%';
      shareEl.style.background = entry && entry.over > 0 ? 'var(--err)' : 'var(--node-' + m.colour + ')';
      bar.append(shareEl);
    }
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', 'Memory: ' + (used === null ? 'in use not reported' : fmtBytes(used) + ' in use')
      + ', ' + (entry ? fmtBytes(entry.weights) : '0 B') + ' for the model');
  } else {
    bar.classList.add('is-unknown');
  }
  box.append(bar);
  return box;
}

function fmtDiskFree(host) {
  const free = measured(host && host.diskFreeBytes);
  if (free === null) return DASH;
  const total = measured(host && host.diskTotalBytes);
  return fmtBytes(free) + (total === null ? '' : ' of ' + fmtBytes(total));
}

function peerPayload(p) {
  const live = peerInfo[peerNodeId(p)] || null;
  if (live && live.reachable) return noteReplaced(p, live);
  const sup = p.probe && p.probe.supervisor;
  if (sup && isSupervisor(sup)) return noteReplaced(p, Object.assign({ reachable: true }, sup));
  return live;
}

function noteReplaced(p, info) {
  if (info && info.replaced === true) p.lastReplaced = Date.now();
  return info;
}

function peerUpdating(p) {
  const info = peerPayload(p);
  if (info && info.replaced === true) return true;
  if (!info && p.lastReplaced && (Date.now() - p.lastReplaced) < 120000) return true;
  return false;
}

function peerReadState(p) {
  const info = peerPayload(p);
  if (info && info.reachable) return { ok: true, why: '' };
  const pr = p.probe || null;
  if (!info && !pr) return { ok: false, pending: true, why: '' };
  if (p.offline) return { ok: false, why: 'last seen ' + fmtAgo(Math.max(0, p.seenSecondsAgo || 0)) };
  if (pr && pr.answered && !pr.cors) {
    const mine = (sup && sup.build && sup.build.git) || null;
    const theirs = pr.git || null;
    const which = theirs && mine
      ? 'this machine has ' + mine + ', it has ' + theirs
      : (theirs ? 'it is running ' + theirs : '');
    return { ok: false, why: 'older build',
             detail: 'It answers on the network, but its Jucee is too old to let this page read it. '
               + 'Update it and it will show here. Nothing is broken.'
               + (which ? '\n' + which : '') };
  }
  if (pr && !pr.answered) return { ok: false, why: 'not answering' };
  return { ok: false, why: 'unreachable' };
}

function fmtAgo(seconds) {
  if (seconds === null || seconds === undefined) return DASH;
  if (seconds < 90) return Math.round(seconds) + 's ago';
  if (seconds < 5400) return Math.round(seconds / 60) + 'm ago';
  if (seconds < 172800) return Math.round(seconds / 3600) + 'h ago';
  return Math.round(seconds / 86400) + 'd ago';
}

function peerNodeId(p) {
  if (!p) return null;
  if (p.nodeId) return p.nodeId;
  return (p.host || 'peer') + ':' + (p.port || 0);
}

function peerScore(p) {
  const read = peerReadState(p);
  return (read.ok ? 0 : (p.probe && p.probe.answered ? 1 : 2)) * 100000 + (p.port || 9999);
}

function peerForNode(id) {
  const list = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  let best = null;
  for (const p of list) {
    if (p.self || peerNodeId(p) !== id) continue;
    if (!best || peerScore(p) < peerScore(best)) best = p;
  }
  return best;
}

function downloadFrom(pull) {
  if (!pull) return null;
  const have = Number(pull.haveBytes) || 0;
  const total = Number(pull.totalBytes) || 0;
  const step = measured(pull.step), steps = measured(pull.steps);
  const facts = {
    app: pull.app === true,
    file: typeof pull.file === 'string' && pull.file ? pull.file : null,
    from: pull.over || pull.host || null,
    via: pull.via || null,
    viaPort: pull.viaPort || null,
    step: step !== null && steps !== null && steps > 1 ? step : null,
    steps: step !== null && steps !== null && steps > 1 ? steps : null,
    reconnecting: pull.stage === 'reconnecting',
    slice: pull.slice === true,
  };
  if (pull.active) {
    return Object.assign(facts, { active: true, have, total,
      percent: typeof pull.percent === 'number' && pull.percent >= 0 ? pull.percent : null,
      rate: measured(pull.bytesPerSecond) });
  }
  if (have > 0 && pull.error) return Object.assign(facts, { active: false, have, total, interrupted: true });
  return null;
}

function peerDownload(p) {
  const payload = peerPayload(p);
  return downloadFrom(payload && payload.pull);
}

function machineAt(addr) {
  if (!addr) return null;
  const holds = (ifs) => Array.isArray(ifs) && ifs.some((f) => f && f.ipv4 === addr);
  if (holds(sup && sup.host && sup.host.interfaces)) return 'this machine';
  for (const p of (peers && Array.isArray(peers.peers)) ? peers.peers : []) {
    if (p.self) continue;
    const payload = peerPayload(p) || {};
    if (p.ip === addr || (Array.isArray(p.addresses) && p.addresses.includes(addr))
        || holds(payload.host && payload.host.interfaces)) {
      return nodeLabel(peerNodeId(p));
    }
  }
  return addr;
}

function modelTransfers() {
  const out = [];
  const mine = downloadFrom(selfPull);
  if (mine && mine.active && !mine.app) {
    out.push({ id: selfId(), name: nodeLabel(selfId()), self: true, d: mine });
  }
  for (const p of (peers && Array.isArray(peers.peers)) ? peers.peers : []) {
    if (p.self || p.offline) continue;
    if (out.some((t) => t.id === peerNodeId(p))) continue;
    const d = peerDownload(p);
    if (d && d.active && !d.app) {
      out.push({ id: peerNodeId(p), name: nodeLabel(peerNodeId(p)), self: false, d,
                 host: peerAddress(peerNodeId(p)) || p.ip || p.host,
                 port: p.port || ((peerPayload(p) || {}).port) || 0 });
    }
  }
  return out;
}

function transferRoute(d) {
  if (!d || !d.via) return null;
  if (!d.viaPort) return d.via;
  return d.viaPort.includes('(' + d.via + ')') ? d.viaPort : d.viaPort + ' (' + d.via + ')';
}

function transferPercent(d) {
  if (d.total > 0) return Math.min(100, (d.have / d.total) * 100);
  return d.percent;
}

function peerUpdateAction(p, build) {
  const pr = p.probe;
  if (!pr || !pr.answered) return null;
  const theirs = pr.supervisor && pr.supervisor.build ? pr.supervisor.build : null;
  const mine = build !== undefined ? build : ((sup && sup.build) || null);
  const theirGit = (theirs && theirs.git) || pr.git || null;
  const myGit = (mine && mine.git) || null;
  if (theirGit && myGit && theirGit === myGit) return null;
  const theirEpoch = theirs && typeof theirs.epoch === 'number' ? theirs.epoch : null;
  const myEpoch = mine && typeof mine.epoch === 'number' ? mine.epoch : null;
  if (theirEpoch === null || myEpoch === null) return null;
  return theirEpoch < myEpoch ? 'peer' : 'self';
}

function svgIcon(name) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '14');
  svg.setAttribute('height', '14');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  const paths = {
    play: ['M8 5l11 7-11 7Z'],
    stop: ['M6 6h12v12H6Z'],
    external: ['M14 4h6v6', 'M20 4l-9 9', 'M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5'],
    copy: ['M9 9h10v11a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1V10a1 1 0 0 1 1-1Z',
           'M5 15V5a1 1 0 0 1 1-1h9'],
    check: ['M5 12.5l4.5 4.5L19 7'],
    export: ['M12 4v11', 'M8 11l4 4 4-4', 'M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4'],
    share: ['M12 3v12', 'M8 7l4-4 4 4', 'M7 10H6a1 1 0 0 0-1 1v9a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-9a1 1 0 0 0-1-1h-1'],
    trash: ['M4 7h16', 'M10 7V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v2',
            'M6.5 7l.9 12a1 1 0 0 0 1 1h7.2a1 1 0 0 0 1-1l.9-12'],
    info: ['M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18', 'M12 11v5', 'M12 7.5v.5'],
    close: ['M6 6l12 12', 'M18 6L6 18'],
    chevron: ['M6 9l6 6 6-6'],
    chevronRight: ['M9 6l6 6-6 6'],
    folder: ['M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z'],
    image: ['M3 5a1 1 0 0 1 1-1h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z',
            'M8.5 11a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3', 'M21 15l-5-5L5 21'],
  };
  if (name === 'play' || name === 'stop') {
    svg.setAttribute('fill', 'currentColor');
    svg.setAttribute('stroke-width', '1');
  }
  for (const d of (paths[name] || [])) {
    const path = document.createElementNS(NS, 'path');
    path.setAttribute('d', d);
    svg.append(path);
  }
  return svg;
}

function rdmaOffMachines() {
  const out = [];
  const say = (name, r) => { if (r && r.status && r.status !== 'enabled') out.push(name); };
  if (sup) say(nodeLabel(selfId()), sup.rdma);
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (p.self || p.offline || !p.probe || !p.probe.supervisor) continue;
    const ps = p.probe.supervisor;
    say((ps.node && ps.node.friendlyName) || p.name || p.host, ps.rdma);
  }
  return out;
}

function fmtUptime(seconds) {
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), sec = total % 60;
  return String(h).padStart(2, '0') + ':' + String(m).padStart(2, '0') + ':' + String(sec).padStart(2, '0');
}

const RDMA_SETTINGS_URL = 'x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_DevTools';

function rdmaValue(r, f) {
  if (r.status === 'enabled') return 'On';
  const major = parseInt(String(f.os || ''), 10);
  if (f.self && pageIsOwnWindow() && major >= 27) {
    const box = el('span', 'rdma-off');
    box.append(document.createTextNode('Off '));
    const go = el('a', 'rdma-enable', 'Enable in Privacy & Security\u2026');
    go.href = RDMA_SETTINGS_URL;
    go.title = 'Opens System Settings at Developer Tools, where RDMA over Thunderbolt is switched on. Restart after.';
    box.append(go);
    return box;
  }
  const where = f.self ? '' : ' on ' + f.label;
  return 'Off. ' + (major >= 27 || !major
    ? 'Turn it on in System Settings > Privacy & Security > Developer Tools' + where + ', then restart.'
    : 'Turn it on in macOS Recovery' + where + ' (Terminal: rdma_ctl enable), then restart.');
}

function machineRows(f) {
  const rows = [];
  const more = [];
  if (f.chipId) rows.push(['Chip', f.chipId]);
  if (f.modelId) more.push(['Hardware', f.modelId]);
  const uptime = measured(f.uptimeSeconds);
  if (uptime !== null && uptime > 0) rows.push(['Uptime', fmtUptime(uptime)]);
  const cpuTemp = measured(f.cpuTempC);
  const gpuTemp = measured(f.gpuTempC);
  const temps = [cpuTemp === null ? null : 'CPU ' + fmtCelsius(cpuTemp),
                 gpuTemp === null ? null : 'GPU ' + fmtCelsius(gpuTemp)].filter(Boolean);
  if (temps.length) rows.push(['Temperature', temps.join(', ')]);
  const power = measured(f.powerW);
  if (power !== null) rows.push(['Power', fmtWatts(power)]);
  const gpuPower = measured(f.gpuPowerW);
  if (gpuPower !== null) more.push(['GPU power', fmtWatts(gpuPower)]);
  if (f.rdma && f.rdma.status) rows.push(['RDMA', rdmaValue(f.rdma, f)]);
  const disk = fmtDiskFree(f.host);
  if (disk !== DASH) rows.push(['Disk free', disk]);
  const free = measured(f.memFree);
  const total = measured(f.memTotal);
  if (free !== null) {
    more.push(['Memory free', fmtBytes(free) + (total !== null ? ' of ' + fmtBytes(total) : '')]);
  }
  const load = measured(f.load1m);
  if (load !== null) more.push(['Load (1 min)', Number(load).toFixed(2)]);
  more.push(['Model', f.model || 'None loaded']);
  if (f.rank !== null && f.rank !== undefined) more.push(['Rank', String(f.rank)]);
  const gpu = measured(f.gpuLimit);
  if (gpu !== null) more.push(['GPU limit', fmtBytes(gpu)]);
  const ceiling = measured(f.memCeiling);
  if (ceiling !== null) more.push(['Memory ceiling', fmtBytes(ceiling) + (f.memGuard ? ', ' + f.memGuard : '')]);
  for (const i of ((f.host && f.host.interfaces) || [])) {
    if (!i || i.loopback || !i.ipv4) continue;
    more.push([(ifaceKindName(i) || 'Network') + ' (' + i.name + ')', i.ipv4 + (i.up === false ? ', down' : '')]);
  }
  if (f.nodeId) more.push(['Node id', String(f.nodeId)]);
  rows.more = more;
  return rows;
}

function newestPeerAhead() {
  let best = null;
  for (const p of ((peers && Array.isArray(peers.peers)) ? peers.peers : [])) {
    if (p.self || p.offline) continue;
    if (peerUpdateAction(p) !== 'self') continue;
    const theirs = (p.probe && p.probe.supervisor && p.probe.supervisor.build) || {};
    const epoch = typeof theirs.epoch === 'number' ? theirs.epoch : 0;
    if (!best || epoch > best.epoch) best = { peer: p, epoch };
  }
  return best ? best.peer : null;
}

function logNodes() {
  const out = [{ id: 'self', label: 'this machine', readable: true }];
  ((peers && peers.peers) || []).forEach((p) => {
    if (p.self) return;
    const same = (sup && sup.nodeId && p.nodeId === sup.nodeId);
    out.push({
      id: 'peer:' + (p.nodeId || p.host) + ':' + p.port,
      label: (p.name || p.host) + (same ? ' (this computer)' : ''),
      readable: false,
      host: p.host,
      port: p.port,
      href: 'http://' + (p.host || '') + ':' + (p.port || '') + '/?tab=logs',
    });
  });
  return out;
}

let logShownRaw = '', logRenderKey = '', logUnseen = 0;
function splitLogLine(raw) {
  const time = raw.match(/\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b/);
  const engine = /\b(jucee-engine|ds4-server|ds4):\s*/.exec(raw);
  const source = engine || /\b(jucee-supervisor|ds4-supervisor):\s*/.exec(raw);
  return { raw, time: time ? time[0] : '', source: source ? source[1] : '',
    voice: engine ? 'model' : source ? 'supervisor' : 'other',
    message: source ? raw.slice(source.index + source[0].length) : raw,
    kind: logKind(raw) };
}
function syncLogFollow() {
  if (ui.logsFollow) logUnseen = 0;
  $('logs-follow').textContent = ui.logsFollow ? 'Following' : 'Paused';
  $('logs-follow').setAttribute('aria-pressed', String(ui.logsFollow));
  $('logs-latest').hidden = ui.logsFollow;
  $('logs-latest').textContent = 'Jump to latest' + (logUnseen ? ' · ' + logUnseen + ' new' : '');
}
function renderLogContent(text) {
  const box = $('logs-text');
  const key = JSON.stringify([ui.logsNode, ui.logsAll, ui.logsVoice, ui.logsSearch, ui.logsLevel]);
  const query = ui.logsSearch.toLowerCase();
  const lines = String(text).split('\n').filter(l => l.trim()).map(splitLogLine).filter(l =>
    (ui.logsVoice === 'all' || l.voice === ui.logsVoice)
    && (!query || l.raw.toLowerCase().includes(query))
    && (ui.logsLevel === 'all' || (ui.logsLevel === 'error' ? l.kind === 'bad' : ['warn','bad'].includes(l.kind))));
  const raw = lines.map(l => l.raw).join('\n');
  if (key !== logRenderKey) logUnseen = 0;
  else if (!ui.logsFollow && logShownRaw && raw !== logShownRaw) {
    const tail = logShownRaw.split('\n').slice(-20).join('\n');
    const at = raw.indexOf(tail);
    if (at >= 0) logUnseen += raw.slice(at + tail.length).split('\n').filter(Boolean).length;
  }
  if (key !== logRenderKey || raw !== logShownRaw || !box.dataset.structured) {
    const top = box.scrollTop;
    clear(box);
    const fragment = document.createDocumentFragment();
    for (const line of lines) {
      const row = el('div', 'ln log-entry' + (line.kind ? ' k-' + line.kind : ''));
      row.append(el('span', 'log-time', line.time), el('span', 'log-source', line.source), el('span', 'log-message', line.message));
      fragment.append(row);
    }
    box.append(fragment);
    box.dataset.structured = 'true';
    box.scrollTop = ui.logsFollow ? box.scrollHeight : top;
  }
  logShownRaw = raw; logRenderKey = key;
  $('logs-count').textContent = lines.length ? lines.length + ' lines shown' : '';
  $('logs-copy').disabled = $('logs-export').disabled = !raw;
  if (ui.logsFollow) box.scrollTop = box.scrollHeight;
  syncLogFollow();
}
async function copyLogLines() {
  try { await navigator.clipboard.writeText(logShownRaw); $('logs-feedback').textContent = 'Filtered raw logs copied.'; }
  catch (_) { $('logs-feedback').textContent = 'Couldn\'t reach the clipboard. Use Export to save these lines instead.'; }
}
function exportLogLines() {
  if (!logShownRaw) return;
  const url = URL.createObjectURL(new Blob([logShownRaw], { type: 'text/plain;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url; link.download = 'jucee-logs-' + new Date().toISOString().replace(/[:.]/g, '-') + '.txt';
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  $('logs-feedback').textContent = 'Filtered raw logs exported.';
}
function renderLogs() {
  const box = $('logs-text');
  const note = $('logs-note');
  const picker = $('logs-node');
  if (!box || !picker) return;

  const nodes = logNodes();
  const wantSig = nodes.map((n) => n.id + n.label).join('|');
  if (picker.dataset.sig !== wantSig) {
    picker.dataset.sig = wantSig;
    clear(picker);
    nodes.forEach((n) => {
      const o = document.createElement('option');
      o.value = n.id;
      o.textContent = n.label;
      picker.append(o);
    });
    if (!nodes.some((n) => n.id === ui.logsNode)) ui.logsNode = 'self';
    picker.value = ui.logsNode;
  }

  const chosen = nodes.find((n) => n.id === ui.logsNode) || nodes[0];
  $('logs-scope').value = ui.logsAll ? 'all' : 'current';
  syncLogFollow();

  if (!chosen.readable) {
    note.textContent = 'another machine';
    const url = 'peer/log?host=' + encodeURIComponent(chosen.host || '')
      + '&port=' + encodeURIComponent(String(chosen.port || ''))
      + (ui.logsAll ? '&all=1' : '');
    const peerKey = chosen.id + ':' + ui.logsAll;
    peerLogFetch(peerKey, url);
    if (peerLog.id !== peerKey || (!peerLog.text && !peerLog.error)) {
      renderLogContent('');
      showWait(box, 'Reading the log');
      return;
    }
    if (peerLog.error) {
      renderLogContent('');
      showEmpty(box, peerLog.error === 'no-route' ? chosen.href : peerLog.error);
      return;
    }
    renderLogContent(peerLog.text);
    return;
  }

  const payload = logs;
  if (!payload) {
    renderLogContent('');
    if (sup && sup.instance) showWait(box, 'Reading the log');
    else showEmpty(box, 'No log to read.');
    note.textContent = '';
    return;
  }
  if (payload.supported === false) {
    renderLogContent('');
    showEmpty(box, payload.reason || 'This server has no log file.');
    note.textContent = 'no log file';
    return;
  }
  const text = payload.text || '';
  if (!text.trim()) {
    renderLogContent('');
    box.textContent = payload.bytes > 0 ? 'Nothing logged this run.' : 'No model has been started yet.';
    note.textContent = (ui.logsAll ? 'all runs' : 'this run') + ' \u00b7 empty';
    note.title = payload.path || '';
    return;
  }
  renderLogContent(text);
  note.textContent = [
    (ui.logsAll ? 'all runs' : 'this run'),
    payload.truncated ? 'the last part' : null,
    fmtBytes(measured(payload.bytes)),
  ].filter(Boolean).join(' \u00b7 ');
  note.title = payload.path || '';
  if (ui.logsFollow) box.scrollTop = box.scrollHeight;
}

function logKind(line) {
  const t = line.toLowerCase();
  if (/shutdown requested|aborting|cannot |refused|failed|error|out of memory|killed/.test(t)) return 'bad';
  if (/listening on|model views created|model ready|after the transfer|serving requests/.test(t)) return 'good';
  if (/thinking|dsml_start|dsml_end/.test(t)) return 'think';
  if (/decoding|prompt start|finish=|prompt done|prefill chunk|t\/s/.test(t)) return 'work';
  if (/launch:|app update:|registered .* settings|announcing|sending /.test(t)) return 'action';
  if (/waiting|retry|retrying|skipped|resumed|interrupted|gave up|killing a leftover|tight/.test(t)) return 'warn';
  if (/memory:|memory detail|context buffers|metal device|backend initialized|drift-patch|disk cache|kv cache/.test(t)) return 'info';
  return '';
}

let peerLog = { id: null, text: '', error: null, at: 0 };

function peerLogFetch(id, url) {
  const now = Date.now();
  if (peerLog.id === id && now - peerLog.at < 2000) return;
  peerLog = { id, text: peerLog.id === id ? peerLog.text : '', error: null, at: now };
  getJSON(url).then((payload) => {
    if (peerLog.id !== id) return;
    peerLog.text = (payload && payload.text) || '';
    peerLog.error = payload ? null : 'that machine didn\'t respond';
    peerLog.at = Date.now();
    renderLogs();
  }).catch((e) => {
    if (peerLog.id !== id) return;
    peerLog.error = (e && e.status === 404) ? 'no-route' : String((e && e.message) || e);
    peerLog.at = Date.now();
    renderLogs();
  });
}

function renderMetrics() {
  const d = (state && state.engine) || {};
  const node = metricsNode();
  const peer = peerFor(node);
  const m = metricsFor(node);
  const peerSup = (peer && peer.probe && peer.probe.supervisor) || null;
  const server = peer
    ? { model: (peerSup && peerSup.instance && peerSup.instance.modelId) || null,
        ctxSize: null, state: (peerSup && peerSup.instance && peerSup.instance.state) || null }
    : d.server || {};
  const instance = peer ? (peerSup && peerSup.instance) : (isSupervisor(sup) ? sup.instance : null);
  const instanceState = (instance && instance.state) || (server && server.state) || null;
  const running = instanceState === 'ready' || instanceState === 'starting';
  const measuredAny = (measured(m && m.requestsTotal) || 0) > 0
    || (m && Array.isArray(m.samples) && m.samples.length > 0)
    || (m && Array.isArray(m.memorySamples) && m.memorySamples.length > 0)
    || (m && Array.isArray(m.recent) && m.recent.length > 0);
  const engine = running || measuredAny;
  const tiles = $('tiles');
  clear(tiles);

  const status = $('metrics-status');
  status.hidden = !(instanceState === 'starting');
  if (!status.hidden) status.textContent = 'Model loading.';
  $('metrics-empty').hidden = engine;
  $('metrics-summary').classList.toggle('is-empty', !engine);
  $('metrics-body').hidden = !engine;

  if (engine) renderMetricTiles(tiles, m);
  tiles.classList.toggle('is-on', tiles.childElementCount > 0);

  renderMetricsChart(m, server);
  renderGpuTiles();

  $('metrics-actions').hidden = metricRows(m).length === 0;
  if (!engine) $('metrics-gpu-panel').hidden = true;
}

function renderMetricTiles(tiles, m) {
  const rows = metricRows(m);
  const last = rows.length ? rows[rows.length - 1] : null;
  const nowDecode = measured(m && m.currentTokensPerSecond);
  const nowPrefill = measured(m && m.currentPrefillTokensPerSecond);
  const nowPrompt = measured(m && m.currentPromptTokens);
  const decode = nowDecode !== null ? nowDecode : measured(m && m.lastTokensPerSecond);
  if (decode !== null) {
    const avg = measured(m.avgTokensPerSecond);
    const input = nowDecode !== null ? nowPrompt
      : (last && last.promptTokens !== null ? last.promptTokens : null);
    tiles.append(tile(nowDecode !== null ? 'Decode \u00b7 now' : 'Decode \u00b7 latest',
      nfOne.format(decode), 'tok/s',
      [input !== null ? fmtInt(input) + ' input tokens' : null,
       avg === null ? null : 'average ' + nfOne.format(avg)].filter(Boolean).join(' \u00b7 ')));
  }
  const prefill = nowPrefill !== null ? nowPrefill : measured(m && m.lastPrefillTokensPerSecond);
  if (prefill !== null) {
    const pAvg = measured(m.avgPrefillTokensPerSecond);
    tiles.append(tile(nowPrefill !== null ? 'Prefill \u00b7 now' : 'Prefill \u00b7 latest',
      nfOne.format(prefill), 'tok/s',
      pAvg === null ? 'prompt processing' : 'average ' + nfOne.format(pAvg)));
  }
  const specPrefill = measured(m && m.lastSpecPrefillTokensPerSecond);
  if (specPrefill !== null) {
    const sAvg = measured(m && m.avgSpecPrefillTokensPerSecond);
    tiles.append(tile('Spec prefill \u00b7 latest', nfOne.format(specPrefill), 'tok/s',
      sAvg === null ? 'prompt processing' : 'average ' + nfOne.format(sAvg)));
  }
  const peakBytes = measured(m && m.peakProcessMemoryBytes);
  if (peakBytes !== null && peakBytes > 0) {
    const peak = (m && m.peakProcessMemory) || {};
    const weights = measured(m && m.residentModelBytes);
    const holds = weights !== null && weights > 0 ? peakBytes + weights : peakBytes;
    const doing = { decode: 'decoding', prefill: 'reading the prompt' }[peak.phase] || peak.phase || null;
    const peakTok = measured(peak.tokens);
    const when = peakTok !== null && peakTok > 0
      ? ['at ' + fmtInt(peakTok) + ' tokens', doing ? 'while ' + doing : null].filter(Boolean).join(' ')
      : '';
    tiles.append(tile('Peak memory', nfOne.format(holds / GIB), 'GiB',
      [(weights !== null && weights > 0 ? nfOne.format(weights / GIB) + ' GiB model + ' : '')
         + nfOne.format(peakBytes / GIB) + ' GiB working',
       when || null].filter(Boolean).join(' \u00b7 ')));
  }
  const total = measured(m && m.requestsTotal);
  if (total !== null) {
    const errs = measured(m.requestsErrors);
    const active = measured(m.requestsActive);
    const foot = [errs === null ? null : fmtInt(errs) + ' errors',
                  active === null ? null : fmtInt(active) + ' active now']
      .filter(Boolean).join(' \u00b7 ');
    const t = tile('Requests', fmtInt(total), 'completed', foot);
    if (errs) {
      const line = t.querySelector('.tile-foot');
      clear(line);
      line.append(el('span', 'is-err', fmtInt(errs) + ' errors'));
      if (active !== null) line.append(document.createTextNode(' \u00b7 ' + fmtInt(active) + ' active now'));
    }
    tiles.append(t);
  }
}

function metricRows(m) {
  const out = [];
  const recent = (m && Array.isArray(m.recent)) ? m.recent : [];
  for (const r of recent) {
    const prompt = measured(r.promptTokens);
    const completion = measured(r.completionTokens);
    const decode = measured(r.tokensPerSecond);
    const prefill = measured(r.prefillTokensPerSecond);
    const prefillSeconds = prefill !== null && prefill > 0 && prompt !== null
      ? prompt / prefill : null;
    const decodeSeconds = decode !== null && decode > 0 && completion !== null
      ? completion / decode : null;
    const specSeconds = measured(r.specPrefillSeconds);
    out.push({
      at: measured(r.at), ok: r.ok !== false,
      promptTokens: prompt, completionTokens: completion,
      decode, prefill, ttft: measured(r.ttftSeconds),
      prefillSeconds, decodeSeconds,
      share: prefillSeconds !== null && decodeSeconds !== null && prefillSeconds + decodeSeconds > 0
        ? 100 * prefillSeconds / (prefillSeconds + decodeSeconds) : null,
      spec: r.specPrefill === true,
      specTps: measured(r.specPrefillTokensPerSecond),
      specSeconds,
      specShare: specSeconds !== null && decodeSeconds !== null && specSeconds + decodeSeconds > 0
        ? 100 * specSeconds / (specSeconds + decodeSeconds) : null,
    });
  }
  return out;
}

function chartRows(m) {
  if (m && Array.isArray(m.contexts) && m.contexts.length) return metricRows({ recent: m.contexts });
  return metricRows(m);
}

function specChartRows(m) {
  if (m && Array.isArray(m.specContexts) && m.specContexts.length) return metricRows({ recent: m.specContexts });
  return [];
}

function memoryPoints(m) {
  const out = [];
  const series = (m && Array.isArray(m.memorySamples)) ? m.memorySamples : [];
  const resident = measured(m && m.residentModelBytes);
  for (const s of series) {
    const bytes = measured(s.bytes);
    const tokens = measured(s.tokens);
    if (bytes === null || tokens === null) continue;
    out.push({ at: measured(s.at), bytes: bytes + (resident === null ? 0 : resident),
               tokens, phase: s.phase || '' });
  }
  return out;
}

let exportMenuGlobalWired = false;
function wireExportMenuGlobals() {
  if (exportMenuGlobalWired) return;
  exportMenuGlobalWired = true;
  document.addEventListener('click', (e) => {
    for (const m of document.querySelectorAll('.export-list:not([hidden])')) {
      const wrap = m.closest('.export-menu');
      if (wrap && wrap.contains(e.target)) continue;
      m.hidden = true;
      const t = wrap && wrap.querySelector('.export-toggle');
      if (t) t.setAttribute('aria-expanded', 'false');
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    for (const m of document.querySelectorAll('.export-list:not([hidden])')) {
      m.hidden = true;
      const wrap = m.closest('.export-menu');
      const t = wrap && wrap.querySelector('.export-toggle');
      if (t) t.setAttribute('aria-expanded', 'false');
    }
  });
}

function wireExportMenuEl(toggle, menu, onPick) {
  if (!toggle || !menu) return;
  wireExportMenuGlobals();
  const items = () => [...menu.querySelectorAll('[role="menuitem"]:not([disabled])')];
  const close = () => { menu.hidden = true; toggle.setAttribute('aria-expanded', 'false'); };
  toggle.addEventListener('click', (e) => {
    e.stopPropagation();
    const opening = menu.hidden;
    menu.hidden = !opening;
    toggle.setAttribute('aria-expanded', String(opening));
    if (opening && e.detail === 0 && items()[0]) items()[0].focus();
  });
  menu.addEventListener('click', (e) => {
    const item = e.target.closest('[data-format]');
    if (!item) return;
    e.stopPropagation();
    close();
    onPick(item.dataset.format);
  });
  menu.addEventListener('keydown', (e) => {
    const list = items();
    const at = list.indexOf(document.activeElement);
    if (e.key === 'Escape') { e.preventDefault(); close(); toggle.focus(); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      list[(at + (e.key === 'ArrowDown' ? 1 : list.length - 1)) % list.length].focus();
    }
  });
}

function wireExportMenu(toggleId, onPick) {
  wireExportMenuEl($(toggleId), $(toggleId + '-menu'), onPick);
}

function exportMetrics(format) {
  const node = metricsNode();
  const m = metricsFor(node);
  const run = chartRows(m);
  const runAt = new Set(run.map((r) => r.at));
  const rows = run.concat(specChartRows(m).filter((r) => !runAt.has(r.at)));
  if (!rows.length || typeof URL.createObjectURL !== 'function') return;
  const peer = peerFor(node);
  const model = (peer
    ? (peer.probe && peer.probe.supervisor && peer.probe.supervisor.instance
       && peer.probe.supervisor.instance.modelId)
    : (state && state.engine && state.engine.server && state.engine.server.model)) || '';
  const machine = peer ? (peer.name || peer.host || '') : ((sup && sup.node && sup.node.friendlyName) || '');
  const data = rows.map((r) => ({
    model,
    machine,
    timestamp_utc: r.at === null ? null : new Date(r.at * 1000).toISOString(),
    input_tokens: r.promptTokens,
    output_tokens: r.completionTokens,
    decode_tokens_per_second: r.decode,
    prefill_tokens_per_second: r.prefill,
    spec_prefill: r.spec,
    spec_prefill_tokens_per_second: r.specTps,
    spec_prefill_seconds: r.specSeconds,
    ttft_seconds: r.ttft,
    prefill_seconds: r.prefillSeconds,
    decode_seconds: r.decodeSeconds,
    prefill_share_percent: r.share,
  }));
  const cell = (v) => (v === null || v === undefined ? '' : String(v));
  const content = format === 'json'
    ? JSON.stringify({ samples: data }, null, 2)
    : [Object.keys(data[0]).join(','), ...data.map((row) => Object.values(row).map(cell).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([content], {
    type: format === 'json' ? 'application/json' : 'text/csv;charset=utf-8',
  }));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'jucee-metrics.' + format;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const CHART = { left: 70, right: 1140, top: 40, bottom: 260 };

function niceCeil(v) {
  if (!(v > 0)) return 1;
  const exp = Math.floor(Math.log10(v));
  const base = Math.pow(10, exp);
  for (const step of [1, 2, 2.5, 5, 10]) {
    if (v <= step * base) return step * base;
  }
  return 10 * base;
}

function nicePow2(v) {
  if (!(v > 1)) return 2;
  return Math.pow(2, Math.ceil(Math.log2(v)));
}

function chartValue(row) {
  if (ui.chartView === 'decode') return row.decode;
  if (ui.chartMeasure === 'speed') return row.prefill;
  if (ui.chartMeasure === 'duration') return row.prefillSeconds;
  return row.share;
}

function chartSpecValue(row) {
  if (ui.chartMeasure === 'speed') return row.specTps;
  if (ui.chartMeasure === 'duration') return row.specSeconds;
  return row.specShare;
}

function chartFallbackMax(memory, view, measure) {
  if (memory) return 128;
  if (view === 'decode') return 25;
  if (measure === 'speed') return 300;
  if (measure === 'duration') return 1000;
  return 100;
}

function setChartDetail(text) {
  $('chart-detail').textContent = text || '';
  $('chart-foot').hidden = !text;
}

function chartUnit() {
  if (ui.chartView === 'memory') return 'Run memory (GiB)';
  if (ui.chartView === 'decode') return 'Decode speed (tok/s)';
  if (ui.chartMeasure === 'speed') return 'Prefill speed (tok/s)';
  if (ui.chartMeasure === 'duration') return 'Prefill duration (s)';
  return 'Time in prefill (%)';
}

const metricPick = { kind: null, at: null, x: null };

function renderMetricsChart(m, server) {
  const panel = $('metrics-chart-panel');
  const rows = chartRows(m);
  const mem = memoryPoints(m);
  const memory = ui.chartView === 'memory';
  const points = (memory
    ? mem.map((p) => ({ x: p.tokens, y: p.bytes / GIB, phase: p.phase, at: p.at }))
    : rows.filter((r) => r.promptTokens !== null && chartValue(r) !== null)
          .map((r) => ({ x: r.promptTokens, y: chartValue(r), at: r.at, row: r })))
    .sort((a, b) => a.x - b.x);
  const specView = !memory && ui.chartView !== 'decode';
  const specRows = specView ? specChartRows(m) : [];
  const specPoints = specView ? (specRows.length
    ? specRows.filter((r) => r.promptTokens !== null && chartSpecValue(r) !== null)
        .map((r) => ({ x: r.promptTokens, y: chartSpecValue(r), at: r.at, row: r }))
        .sort((a, b) => a.x - b.x)
    : points.filter((p) => p.row && p.row.spec && chartSpecValue(p.row) !== null)
        .map((p) => ({ x: p.x, y: chartSpecValue(p.row), at: p.at, row: p.row })))
    : [];
  const specKeys = new Set(specPoints.map((p) => p.at + '|' + p.x));
  const runPoints = specView ? points.filter((p) => !specKeys.has(p.at + '|' + p.x)) : points;
  const axisPoints = points.concat(specPoints);
  if (!rows.length && !mem.length) {
    panel.hidden = true;
    setChartDetail('');
    return;
  }
  panel.hidden = false;
  for (const v of ['prefill', 'decode', 'memory']) {
    const b = $('view-' + v);
    b.setAttribute('aria-checked', String(v === ui.chartView));
    b.tabIndex = v === ui.chartView ? 0 : -1;
  }
  $('measure-label').hidden = ui.chartView !== 'prefill';
  $('measure').value = ui.chartMeasure;
  $('scale').checked = ui.chartScale !== 'linear';

  const svg = $('chart');
  clear(svg);
  {
    const box = svg.parentElement ? svg.parentElement.clientWidth : 0;
    const wide = box > 0 && box < 640 ? Math.max(320, Math.round(box)) : 1200;
    const high = svg.parentElement ? svg.parentElement.clientHeight : 0;
    const tall = high > 0 ? Math.max(240, Math.round(high)) : 320;
    svg.setAttribute('viewBox', '0 0 ' + wide + ' ' + tall);
    CHART.right = wide - 60;
    CHART.bottom = tall - 60;
  }
  const unit = chartUnit();
  const ns = 'http://www.w3.org/2000/svg';
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    svg.append(n);
    return n;
  };
  svg.setAttribute('aria-label', unit + 'compared with the context size each request was measured at');

  setChartDetail(points.length || specPoints.length
    ? 'Select a point or a request to see its measurements.' : '');

  const entry = registryEntry((server && server.model) || null);
  const configured = measured(server && server.ctxSize)
    || (entry ? measured(entry.ctx) : null);
  const dataMax = Math.max.apply(null, axisPoints.map((p) => p.x));
  const xMax = nicePow2(Math.max(dataMax, configured || 0, 2048));
  const yMaxRaw = Math.max.apply(null, axisPoints.map((p) => p.y).concat([0]));
  const share = !memory && ui.chartView === 'prefill' && ui.chartMeasure === 'share';
  const yMax = share ? 100
    : yMaxRaw > 0 ? niceCeil(yMaxRaw)
    : chartFallbackMax(memory, ui.chartView, ui.chartMeasure);
  const x = (v) => {
    if (ui.chartScale === 'log') {
      const lo = Math.log2(1024);
      const hi = Math.log2(Math.max(xMax, 2048));
      return CHART.left + (Math.log2(Math.max(v, 1024)) - lo) / (hi - lo) * (CHART.right - CHART.left);
    }
    return CHART.left + (v / xMax) * (CHART.right - CHART.left);
  };
  const y = (v) => CHART.bottom - (yMax > 0 ? Math.min(v, yMax) / yMax : 0) * (CHART.bottom - CHART.top);

  add('text', { x: CHART.left, y: 18, class: 'plot-title' }, unit);
  for (let i = 0; i <= 4; i++) {
    const v = yMax * i / 4;
    add('line', { x1: CHART.left, x2: CHART.right, y1: y(v), y2: y(v), class: 'gridline' });
    add('text', { x: CHART.left - 15, y: y(v) + 4, 'text-anchor': 'end' },
      nfOne.format(v) + (share ? '%' : ''));
  }
  const xTicks = [];
  if (ui.chartScale === 'log') {
    for (let v = 1024; v <= xMax; v *= 4) xTicks.push(v);
  } else {
    for (let i = 0; i <= 4; i++) xTicks.push((xMax * i) / 4);
  }
  for (const v of xTicks) {
    add('line', { x1: x(v), x2: x(v), y1: CHART.top, y2: CHART.bottom, class: 'gridline' });
    add('text', { x: x(v), y: CHART.bottom + 22, 'text-anchor': 'middle' },
      nfOne.format(v / 1024) + 'k');
  }
  add('text', { x: (CHART.left + CHART.right) / 2, y: CHART.bottom + 51, 'text-anchor': 'middle' },
    'Context tokens' + (ui.chartScale === 'log' ? ' \u00b7 log scale' : ''));

  const colour = memory ? 'var(--text-2)' : ui.chartView === 'prefill' ? 'var(--purple)' : 'var(--ok)';
  const specColour = 'var(--chart-spec)';
  if (runPoints.length) {
    add('polyline', {
      points: runPoints.map((p) => x(p.x) + ',' + y(p.y)).join(' '),
      fill: 'none', stroke: colour, 'stroke-width': 2,
    });
  }
  if (specPoints.length) {
    add('polyline', {
      points: specPoints.map((p) => x(p.x) + ',' + y(p.y)).join(' '),
      fill: 'none', stroke: specColour, 'stroke-width': 2,
    });
  }
  const keyEntries = (runPoints.length ? [{ label: 'Prefill', stroke: colour }] : [])
    .concat(specPoints.length ? [{ label: 'Spec prefill', stroke: specColour }] : []);
  if (keyEntries.length > 1) {
    const widthOf = (e) => e.label.length * 6.4 + 34;
    const keyWidth = keyEntries.reduce((t, e) => t + widthOf(e) + 16, -16);
    const titleEnd = CHART.left + unit.length * 7 + 12;
    const drop = CHART.right - keyWidth < titleEnd ? 16 : 0;
    let right = CHART.right;
    for (const e of keyEntries.slice().reverse()) {
      const width = widthOf(e);
      add('line', { x1: right - width + 2, x2: right - width + 22, y1: 15 + drop, y2: 15 + drop,
                    class: 'key-swatch', stroke: e.stroke });
      add('text', { x: right - width + 28, y: 18 + drop, class: 'key-label' }, e.label);
      right -= width + 16;
    }
  }
  const inspectText = (p) => memory
    ? fmtClock(p.at) + ' \u00b7 ' + nfOne.format(p.y) + ' GiB \u00b7 '
      + fmtInt(p.x) + ' context tokens' + (p.phase ? ' \u00b7 ' + p.phase : '')
    : fmtClock(p.at) + ' \u00b7 ' + fmtInt(p.x) + ' input tokens \u00b7 '
      + (p.row.decode === null ? '' : nfOne.format(p.row.decode) + ' decode tok/s \u00b7 ')
      + (p.row.prefill === null ? '' : nfOne.format(p.row.prefill) + ' prefill tok/s \u00b7 ')
      + (p.row.spec && p.row.specTps !== null
          ? nfOne.format(p.row.specTps) + ' spec prefill tok/s \u00b7 ' : '')
      + (p.row.spec && p.row.specSeconds !== null
          ? p.row.specSeconds.toFixed(2) + ' s in the draft \u00b7 ' : '')
      + (p.row.share === null ? 'share not measured' : nfOne.format(p.row.share) + '% time in prefill');
  const inspect = (p) => {
    metricPick.kind = 'chart'; metricPick.at = p.at; metricPick.x = p.x;
    setChartDetail(inspectText(p));
  };
  const tip = add('g', { class: 'chart-tip', visibility: 'hidden' });
  const tipBox = document.createElementNS(ns, 'rect');
  const tipText = document.createElementNS(ns, 'text');
  tip.append(tipBox, tipText);
  const showTip = (p) => {
    tipText.textContent = inspectText(p);
    const drawn = tip.getBBox();
    const w = drawn.width + 16, h = drawn.height + 12;
    let tx = x(p.x) - w / 2;
    tx = Math.max(CHART.left, Math.min(tx, CHART.right - w));
    let ty = y(p.y) - h - 10;
    if (ty < CHART.top + 4) ty = y(p.y) + 12;
    tipBox.setAttribute('x', tx); tipBox.setAttribute('y', ty);
    tipBox.setAttribute('width', w); tipBox.setAttribute('height', h);
    tipText.setAttribute('x', tx + 8); tipText.setAttribute('y', ty + 20);
    tip.setAttribute('visibility', 'visible');
  };
  const hideTip = () => tip.setAttribute('visibility', 'hidden');
  const probe = (dot, p) => {
    const hit = add('circle', {
      cx: x(p.x), cy: y(p.y), r: 14, fill: 'none', class: 'chart-hit',
      'pointer-events': 'all',
    });
    hit.addEventListener('mouseenter', () => showTip(p));
    hit.addEventListener('mouseleave', hideTip);
    hit.addEventListener('click', () => inspect(p));
    dot.addEventListener('focus', () => showTip(p));
    dot.addEventListener('blur', hideTip);
    dot.addEventListener('click', () => inspect(p));
    dot.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inspect(p); }
    });
  };
  for (const p of runPoints) {
    const dot = add('circle', {
      cx: x(p.x), cy: y(p.y), r: 4.5, fill: colour, class: 'sample', tabindex: 0,
      role: 'button',
      'aria-label': fmtInt(p.x) + ' context tokens, ' + unit + ' ' + nfOne.format(p.y),
    });
    probe(dot, p);
  }
  for (const p of specPoints) {
    const dot = add('circle', {
      cx: x(p.x), cy: y(p.y), r: 4.5, fill: specColour, class: 'sample spec', tabindex: 0,
      role: 'button',
      'aria-label': fmtInt(p.x) + ' context tokens, ' + unit + ' ' + nfOne.format(p.y)
        + ', spec prefill',
    });
    probe(dot, p);
  }
  if (metricPick.kind === 'chart') {
    const picked = axisPoints.find((p) => p.at === metricPick.at && p.x === metricPick.x);
    if (picked) inspect(picked);
    else metricPick.kind = null;
  }
  const peakBytes = measured(m && m.peakProcessMemoryBytes);
  if (memory && peakBytes !== null && peakBytes > 0) {
    const weights = measured(m && m.residentModelBytes);
    const peakTotal = (weights !== null && weights > 0 ? peakBytes + weights : peakBytes) / GIB;
    let best = null;
    for (const p of points) {
      if (best === null || Math.abs(p.y - peakTotal) < Math.abs(best.y - peakTotal)) best = p;
    }
    if (best && Math.abs(best.y - peakTotal) < 0.05) {
      add('circle', { cx: x(best.x), cy: y(best.y), r: 9, stroke: colour, class: 'mark-ring' });
      add('text', { x: x(best.x) + 13, y: y(best.y) - 9, class: 'mark-label' },
        'Peak \u00b7 ' + nfOne.format(best.y) + ' GiB');
    }
  }
  svg.append(tip);
}

function tile(label, value, unit, foot) {
  const t = el('div', 'tile');
  t.append(el('div', 'tile-label', label));
  const v = el('div', 'tile-value', value);
  if (value === DASH) v.classList.add('is-unknown');
  t.append(v);
  t.append(el('div', 'tile-unit', unit));
  if (foot) t.append(el('div', 'tile-foot', foot));
  return t;
}

function renderGpuTiles() {
  const panel = $('metrics-gpu-panel');
  const box = $('gpu-tiles');
  if (!panel || !box) return;
  clear(box);
  const id = metricsNode() || selfId();
  const perf = ((state && state.systemPerformanceProfile) || {})[id] || {};
  const fields = [['gpuUsage', 'GPU utilisation', '%'],
                  ['temp', 'Package temperature', '\u00b0C'],
                  ['sysPower', 'System power', 'W']];
  let shown = 0;
  for (const [key, label, unit] of fields) {
    const v = measured(perf[key]);
    if (v === null) continue;
    const t = el('div', 'tile');
    t.append(el('div', 'tile-label', label));
    t.append(el('div', 'tile-value', v.toFixed(1)));
    t.append(el('div', 'tile-unit', unit));
    box.append(t);
    shown += 1;
  }
  panel.hidden = shown === 0;
  const note = $('gpu-note');
  if (note) note.textContent = shown ? 'reported by the model server' : '';
}

const requestView = { sort: 'at', direction: -1, expanded: null, limit: 400 };
const requestColumns = [['at', 'Time'], ['client', 'Client'], ['promptSent', 'Prompt tokens'],
  ['ttftSeconds', 'First token'], ['prefillTokensPerSecond', 'Prefill'],
  ['tokensPerSecond', 'Decode'], ['completionTokens', 'Output tokens'], ['ok', 'Result']];
const REQUEST_NUMERIC = new Set(['promptSent', 'ttftSeconds', 'prefillTokensPerSecond',
  'tokensPerSecond', 'completionTokens']);
const REQUEST_SLOW_FIRST_TOKEN_S = 10;

function requestClient(r) {
  if (r.client === 'console') return 'Console chat';
  if (r.client === 'benchmark') return 'Benchmark';
  if (r.client) return String(r.client);
  const ua = String(r.userAgent || '').trim();
  if (!ua) return '';
  const sdk = /^OpenAI\/(\w+)/i.exec(ua);
  if (sdk) return 'OpenAI ' + sdk[1];
  if (/^Mozilla\//.test(ua)) return 'Browser';
  const word = /^([A-Za-z][\w.-]*)/.exec(ua);
  return word ? word[1] : ua;
}

function requestPromptSent(r) {
  const raw = measured(r.promptRawTokens);
  if (raw !== null && raw > 0) return raw;
  const pre = measured(r.promptTokens);
  if (pre === null) return null;
  return pre + (measured(r.cachedTokens) || 0);
}

function requestValue(r, key) {
  if (key === 'client') return requestClient(r) || null;
  if (key === 'promptSent') return requestPromptSent(r);
  return r[key];
}

function requestPromptCell(td, r) {
  const sent = requestPromptSent(r);
  if (sent === null) return;
  td.append(fmtInt(sent));
  const cached = measured(r.cachedTokens) || 0;
  const after = (measured(r.promptTokens) || 0) + cached;
  if (r.specPrefill === true && after > 0 && after < sent) {
    td.append(el('span', 'dim', ' \u2192 '), fmtInt(after), el('span', 'req-tag', 'spec'));
  }
  if (cached > 0) td.append(el('span', 'req-tag', fmtInt(cached) + ' cached'));
}

function renderRequestRun() {
  const box = $('req-run');
  if (!box) return;
  const node = metricsNode() || selfId();
  const run = clusterRuns().find((r) => r.machines.some((m) => m.id === node)) || null;
  const signature = run ? JSON.stringify([run.model, run.mode, run.machines.map((m) => m.id),
    run.coordinator && run.coordinator.id]) : '';
  box.hidden = !run;
  if (box.dataset.draw === signature) return;
  box.dataset.draw = signature;
  clear(box);
  if (!run) return;
  const lead = run.coordinator || run.machines[0];
  const rings = el('span', 'bench-rings');
  for (const m of run.machines) rings.append(benchRingIcon(m === lead ? 'lead' : 'part'));
  const entry = modelRows().find((r) => r.id === run.model) || null;
  const names = run.machines.map((m) => runMachineName(m));
  const where = run.machines.length > 1
    ? runMachineName(lead) + ' leads, ' + run.machines.filter((m) => m !== lead).map(runMachineName).join(', ')
    : names[0];
  const runLabel = entry ? modelLabelWithTier(entry) : (run.model || '');
  box.append(rings, el('b', null, runLabel),
    el('span', 'dim', ' \u00b7 ' + runsModeWord(run) + ' \u00b7 ' + where));
  box.title = runLabel + ' \u00b7 ' + runsModeWord(run) + ' \u00b7 ' + where;
}

function renderRequestClients(all) {
  const sel = $('req-client');
  if (!sel) return;
  const names = Array.from(new Set(all.map(requestClient).filter(Boolean))).sort((a, b) => a.localeCompare(b));
  if (ui.reqClient && !names.includes(ui.reqClient)) ui.reqClient = '';
  sel.hidden = names.length < 2;
  const signature = names.join('\n');
  if (sel.dataset.names !== signature) {
    sel.dataset.names = signature;
    clear(sel);
    const every = el('option', null, 'Every client');
    every.value = '';
    sel.append(every);
    for (const n of names) {
      const o = el('option', null, n);
      o.value = n;
      sel.append(o);
    }
  }
  sel.value = ui.reqClient;
}

function requestTimestamp(r) {
  const at = measured(r.at);
  if (at === null) return '';
  const date = new Date(at * 1000);
  return Number.isFinite(date.getTime()) ? date.toISOString() : '';
}

function requestKey(r, node) {
  return JSON.stringify([node, r.at, r.endpoint, r.model]);
}

function visibleRequests(source) {
  const q = ui.search.trim().toLowerCase();
  const node = metricsNode();
  const occurrences = new Map();
  return (source || requestSource()).map(r => {
    const identity = requestKey(r, node), occurrence = occurrences.get(identity) || 0;
    occurrences.set(identity, occurrence + 1);
    return { r, key: identity + ':' + occurrence };
  })
    .filter(({ r }) => (!ui.reqClient || requestClient(r) === ui.reqClient)
      && (!q || [r.endpoint, r.model, requestTimestamp(r), requestClient(r), r.userAgent,
        r.ok === false ? 'error failed' : r.ok === true ? 'ok' : '']
        .join(' ').toLowerCase().includes(q)))
    .sort((a, b) => {
      const key = requestView.sort;
      const av = requestValue(a.r, key), bv = requestValue(b.r, key);
      if (av == null) return bv == null ? 0 : 1;
      if (bv == null) return -1;
      return requestView.direction * (typeof av === 'string'
        ? av.localeCompare(String(bv)) : Number(av) - Number(bv));
    });
}

function exportRequests(format) {
  const rows = visibleRequests().map(({ r }) => ({
    timestamp_utc: requestTimestamp(r) || null, endpoint: r.endpoint || null,
    model: r.model || null, promptTokens: measured(r.promptTokens),
    completionTokens: measured(r.completionTokens), seconds: measured(r.seconds),
    tokensPerSecond: measured(r.tokensPerSecond),
    prefillTokensPerSecond: measured(r.prefillTokensPerSecond), ttftSeconds: measured(r.ttftSeconds),
    promptRawTokens: measured(r.promptRawTokens), cachedTokens: measured(r.cachedTokens),
    specPrefill: typeof r.specPrefill === 'boolean' ? r.specPrefill : null,
    client: requestClient(r) || null, userAgent: r.userAgent || null,
    stream: typeof r.stream === 'boolean' ? r.stream : null,
    ok: typeof r.ok === 'boolean' ? r.ok : null
  }));
  if (!rows.length) return;
  const csv = value => {
    let s = value == null ? '' : String(value);
    if (/^[\s]*[=+@\-\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replace(/"/g, '""') + '"';
  };
  const keys = Object.keys(rows[0]);
  const source = metricsNode() || selfId();
  const content = format === 'json' ? JSON.stringify({ source, requests: rows }, null, 2)
    : [['source', ...keys].map(csv).join(','), ...rows.map(r => [source, ...keys.map(k => r[k])].map(csv).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([content], { type: format === 'json' ? 'application/json' : 'text/csv;charset=utf-8' }));
  const a = el('a'); a.href = url; a.download = 'jucee-requests.' + format;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderRequests() {
  const tbody = $('req-table').querySelector('tbody');
  const empty = $('req-empty');
  const focusKey = tbody.contains(document.activeElement) ? document.activeElement.dataset.requestKey : null;
  const q = ui.search.trim().toLowerCase();
  renderRequestRun();
  const node = metricsNode();
  const id = node || selfId() || 'self';
  const hist = loadHistory(id);
  const m = metricsFor(node);
  const recent = Array.isArray(m.recent) ? m.recent : [];
  const errs = Array.isArray(m.errors) ? m.errors : [];
  const sourceKey = JSON.stringify([node, hist.session, hist.version, runSessionOf(nodeInstance(id)),
    measured(m.requestsTotal), measured(m.requestsErrors), recent.length, recent.length ? recent[0].at : '',
    recent.length ? recent[recent.length - 1].at : '', errs.length,
    errs.length ? errs[0].at : '', errs.length ? errs[errs.length - 1].at : '',
    requestView.expanded, requestView.sort, requestView.direction, requestView.limit,
    q, ui.errorsOnly, ui.reqClient]);
  if (tbody.dataset.sourceKey === sourceKey) return;
  tbody.dataset.sourceKey = sourceKey;
  const all = requestSource();
  const rows = visibleRequests(all);
  const drawn = rows.slice(0, requestView.limit);
  renderRequestClients(all);
  const signature = JSON.stringify([all.length, rows.length, drawn.length,
    drawn.length ? drawn[0].key : '', drawn.length ? drawn[drawn.length - 1].key : '',
    requestView.expanded, requestView.sort, requestView.direction, q, ui.errorsOnly,
    ui.reqClient, node]);
  if (tbody.dataset.draw === signature) return;
  tbody.dataset.draw = signature;
  clear(tbody);
  const cols = all.some((r) => requestClient(r)) ? requestColumns
    : requestColumns.filter(([key]) => key !== 'client');
  const head = $('req-head');
  const colsSig = cols.map(([key]) => key).join(',');
  if (head.dataset.cols !== colsSig) { head.dataset.cols = colsSig; clear(head); }
  if (!head.children.length) cols.forEach(([key, label]) => {
    const th = el('th', REQUEST_NUMERIC.has(key) ? 'num' : ''); th.scope = 'col';
    const button = el('button', 'req-sort', label); button.type = 'button';
    button.onclick = () => {
      requestView.direction = requestView.sort === key ? -requestView.direction : key === 'at' ? -1 : 1;
      requestView.sort = key; renderRequests();
    };
    th.append(button); head.append(th);
  });
  cols.forEach(([key, label], i) => {
    const active = requestView.sort === key;
    head.children[i].setAttribute('aria-sort', active ? requestView.direction === 1 ? 'ascending' : 'descending' : 'none');
    head.children[i].firstChild.textContent = label + (active ? requestView.direction === 1 ? ' ↑' : ' ↓' : '');
  });
  $('req-export').disabled = !rows.length;
  $('req-footer').hidden = !all.length;
  {
    const m = metricsFor(metricsNode()) || {};
    const shown = fmtInt(all.length);
    if (ui.errorsOnly) {
      const total = measured(m.requestsErrors);
      $('req-count').textContent = total === null || total <= all.length
        ? shown + (all.length === 1 ? ' error' : ' errors')
        : shown + ' of ' + fmtInt(total) + ' errors';
    } else {
      const total = measured(m.requestsTotal);
      $('req-count').textContent = total === null || total <= all.length
        ? shown + (all.length === 1 ? ' request' : ' requests')
        : shown + ' of ' + fmtInt(total) + ' requests';
    }
  }

  const note = $('req-note');
  if (note) {
    const filtered = rows.length !== all.length;
    const cut = rows.length > drawn.length;
    note.textContent = [filtered ? rows.length + ' of ' + all.length : '',
      cut ? 'showing ' + drawn.length : ''].filter(Boolean).join(' \u00b7 ');
    note.title = filtered
      ? 'Showing ' + rows.length + ' of ' + all.length + ' requests'
        + (ui.errorsOnly ? ' \u00b7 failures only' : '')
        + (q ? ' \u00b7 \u201c' + ui.search.trim() + '\u201d' : '')
      : '';
    if (cut) {
      const more = el('button', 'btn', 'Show more');
      more.type = 'button';
      more.addEventListener('click', () => { requestView.limit += 400; renderRequests(); });
      note.append(more);
    }
  }
  const err = $('filter-errors');
  if (err && err.checked !== ui.errorsOnly) err.checked = ui.errorsOnly;

  if (!rows.length) {
    $('req-table').hidden = true;
    empty.hidden = false;
    clear(empty);
    const answered = measured((metricsFor(metricsNode()) || {}).requestsTotal);
    if (answered === 0 || (answered === null && !requestRing().length)) {
      empty.className = 'req-empty-invite dot-field';
      const body = el('div', 'empty-state');
      body.append(el('h3', '', 'See your requests.'),
        el('p', '', 'Requests will appear here as the model answers them.'));
      empty.append(body);
    } else {
      empty.className = 'req-empty-invite dot-field';
      const body = el('div', 'empty-state');
      const reset = el('button', 'btn', 'Clear filters');
      reset.type = 'button';
      reset.onclick = () => {
        ui.search = ''; ui.errorsOnly = false; ui.reqClient = '';
        $('search').value = ''; $('filter-errors').checked = false;
        renderRequests();
      };
      body.append(
        el('h3', '', 'Nothing matches.'),
        el('p', '', 'No requests match the current filters.'),
        reset,
      );
      empty.append(body);
    }
    return;
  }
  $('req-table').hidden = false;
  empty.hidden = true;
  for (const { r, key } of drawn) {
    const open = requestView.expanded === key;
    const tr = el('tr', 'req-row' + (open ? ' is-expanded' : ''));
    tr.tabIndex = 0; tr.dataset.requestKey = key;
    tr.setAttribute('aria-expanded', String(open));
    const stamp = requestTimestamp(r);
    tr.setAttribute('aria-label', [r.model, stamp, open ? 'Collapse request details' : 'Expand request details'].filter(Boolean).join(', '));
    tr.onclick = () => { requestView.expanded = open ? null : key; renderRequests();
      Array.from(tbody.querySelectorAll('.req-row')).find(row => row.dataset.requestKey === key)?.focus({ preventScroll: true }); };
    tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); tr.click(); } };
    const local = measured(r.at) === null ? '' : new Date(r.at * 1000).toLocaleString(undefined,
      { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
    cols.forEach(([field]) => {
      const td = el('td', REQUEST_NUMERIC.has(field) ? 'num v' : 'v');
      if (field === 'at') {
        const arrow = el('span', 'req-chevron', open ? '⌄' : '›'); arrow.setAttribute('aria-hidden', 'true');
        td.append(arrow, document.createTextNode(measured(r.at) === null ? '' : fmtClock(r.at))); td.title = local;
      } else if (field === 'ok') {
        if (typeof r.ok === 'boolean') td.append(stateNode(r.ok ? 'ok' : 'error', r.ok ? 'Done' : 'Failed'));
      } else if (field === 'client') {
        const who = requestClient(r);
        if (who) { td.append(el('span', 'req-client', who)); td.title = r.userAgent || who; }
      } else if (field === 'promptSent') {
        requestPromptCell(td, r);
      } else {
        const value = measured(r[field]);
        if (value !== null) {
          td.textContent = field === 'ttftSeconds' ? fmtDec(value, 2) + ' s'
            : field === 'completionTokens' ? fmtInt(value)
            : fmtDec(value, value >= 100 ? 0 : 1) + ' tok/s';
          if (field === 'ttftSeconds' && value >= REQUEST_SLOW_FIRST_TOKEN_S) td.classList.add('req-slow');
        }
      }
      tr.append(td);
    });
    tbody.append(tr);
    if (open) {
      const detail = el('tr', 'req-detail'), cell = el('td'), dl = el('dl', 'req-details'); cell.colSpan = cols.length;
      const ttft = measured(r.ttftSeconds), prefill = measured(r.prefillTokensPerSecond);
      const decode = measured(r.tokensPerSecond), out = measured(r.completionTokens);
      const secs = measured(r.seconds), sent = requestPromptSent(r);
      const cached = measured(r.cachedTokens) || 0, prefilled = measured(r.promptTokens);
      const specRate = measured(r.specPrefillTokensPerSecond), specSecs = measured(r.specPrefillSeconds);
      const who = requestClient(r);
      const prompt = sent === null ? null : [fmtInt(sent) + ' sent',
        r.specPrefill === true && prefilled !== null && prefilled + cached < sent
          ? fmtInt(prefilled + cached) + ' after speculative prefill' : null,
        cached > 0 ? fmtInt(cached) + ' from the cache' : null,
        prefilled !== null && (cached > 0 || r.specPrefill === true) ? fmtInt(prefilled) + ' prefilled' : null]
        .filter(Boolean).join(' \u00b7 ');
      for (const [label, value] of [['Client', who ? (r.userAgent && r.userAgent !== who ? who + ' \u00b7 ' + r.userAgent : who) : null],
        ['Prompt', prompt],
        ['Speculative prefill', specRate === null ? null
          : fmtDec(specRate, specRate >= 100 ? 0 : 1) + ' tok/s' + (specSecs === null ? '' : ' \u00b7 ' + fmtDec(specSecs, 3) + ' s')],
        ['Time to first token', ttft === null ? null : fmtDec(ttft, 3) + ' s'],
        ['Prefill', prefill === null ? null : fmtDec(prefill, 1) + ' tok/s'],
        ['Decode', decode === null ? null : fmtDec(decode, 1) + ' tok/s' + (out === null ? '' : ' \u00b7 ' + fmtInt(out) + ' tokens')],
        ['Duration', secs === null ? null : fmtDec(secs, 2) + ' s'],
        ['Recorded at', local || null],
        ['Response', r.stream === true ? 'Streamed' : r.stream === false ? 'All at once' : null]]) {
        if (value === null) continue;
        const item = el('div'); item.append(el('dt', null, label), el('dd', 'v', value)); dl.append(item);
      }
      if (dl.children.length) { cell.append(dl); detail.append(cell); tbody.append(detail); }
    }
    if (focusKey === key) tr.focus({ preventScroll: true });
  }
}

const chat = { messages: [], sending: false, nodes: new WeakMap(), follow: true, image: null };
let chatAbort = null;
let chatStopReason = null;
const CHAT_IDLE_MS = 600000;

function chatRuns() {
  return clusterRuns().filter((r) => {
    const lead = r.coordinator || r.machines[0];
    return lead && runUp(lead.inst);
  });
}

function chatRunLabel(r) {
  const names = r.machines.map((m) => (m.self ? 'this Mac' : runMachineName(m)));
  return (modelNameById(r.model) || r.model || 'model') + ' on ' + names.join(' + ');
}

function chatTarget() {
  const serving = runUp;
  if (ui.chatRun && ui.chatRun.mapPick !== ui.node) ui.chatRun = null;
  if (ui.chatRun) {
    const chosen = chatRuns().find((r) => (r.coordinator || r.machines[0]).id === ui.chatRun.lead);
    const lead = chosen && (chosen.coordinator || chosen.machines[0]);
    if (lead && lead.self) return { node: null, inst: (sup && sup.instance) || null, name: null };
    if (lead) return { node: lead.id, inst: lead.inst, name: lead.name || lead.label || 'another machine' };
  }
  const leads = (inst) => !!inst && (!inst.role || inst.role === 'coordinator');
  const instanceOf = (p) => (peerPayload(p) || {}).instance || null;
  const asTarget = (p) => ({ node: peerNodeId(p), inst: instanceOf(p),
                             name: p.name || p.host || 'another machine' });
  const runs = clusterRuns();
  const pointed = peerFor(ui.node);
  const run = (pointed && runOf(runs, peerNodeId(pointed)))
    || runOf(runs, selfId()) || runs[0] || null;
  const coord = run && run.coordinator ? run.coordinator : null;
  const local = { node: null, inst: (sup && sup.instance) || null, name: null };
  if (pointed && !pointed.offline && serving(instanceOf(pointed))
      && leads(instanceOf(pointed)))
    return asTarget(pointed);
  if (serving(local.inst) && leads(local.inst)) return local;
  if (coord && serving(coord.inst)) {
    if (coord.self) return local;
    return { node: coord.id, inst: coord.inst,
             name: coord.name || coord.label || 'another machine' };
  }
  if (pointed && !pointed.offline) return asTarget(pointed);
  const others = ((peers && Array.isArray(peers.peers)) ? peers.peers : [])
    .filter((p) => !p.self && !p.offline && p.member !== false && serving(instanceOf(p)));
  const lead = others.find((p) => (instanceOf(p) || {}).role === 'coordinator') || others[0];
  if (lead) return asTarget(lead);
  return local;
}

function chatRun() {
  const target = chatTarget();
  const inst = target.inst;
  if (!inst || !['ready', 'starting', 'failed'].includes(inst.state)) return null;
  const local = { id: target.node || selfId(), name: target.name || nodeLabel(selfId()), inst };
  const parallel = !!(inst.tensorParallel || inst.role || inst.layers);
  const run = runOf(clusterRuns(), target.node || selfId());
  const candidates = parallel && run ? run.machines.filter(m =>
    m.inst.modelId === inst.modelId &&
    !!m.inst.tensorParallel === !!inst.tensorParallel &&
    !!(m.inst.role || m.inst.layers || m.inst.tensorParallel) &&
    !(topoPeer(m.id) || {}).offline) : [];
  const coordinators = candidates.filter(m => m.inst.role === 'coordinator').length;
  const ambiguous = coordinators > 1;
  const machines = ambiguous || !parallel ? [local] : candidates;
  if (!machines.some(m => m.id === local.id)) machines.unshift(local);
  return { model: inst.modelId, state: inst.state, machines, ambiguous, coordinators,
    mode: inst.tensorParallel ? 'Tensor parallel' : parallel ? 'Pipeline parallel' : 'Single machine' };
}

function chatIdle() {
  const run = chatRun();
  return !!sup && (!run || !runUp(run)) && !chatRuns().length;
}

function fillChatField(id, text) {
  const value = $(id);
  if (!value) return;
  const known = text !== null && text !== undefined && text !== '';
  value.textContent = known ? text : '';
  const pair = value.closest('.kv-pair') || value;
  pair.hidden = !known;
}

function renderChatRun() {
  const run = chatRun();
  const server = ((state || {}).engine || {}).server || {};
  const machines = run ? run.machines : [];
  const sending = !!chat.sending;

  $('chat-health-block').hidden = !run || machines.length < 2;
  const runs = chatRuns();
  const choose = $('chat-target');
  const lead = chatTarget();
  const current = lead.node || selfId();
  const reported = current === selfId()
    || !!(((peerFor(current) || {}).probe || {}).supervisor || {}).metrics;
  const requests = reported ? sessionRequests(current) : [];
  const latest = requests.length ? requests[0] : null;
  $('chat-target-wrap').hidden = runs.length < 2;
  $('chat-run-block').hidden = runs.length >= 2;
  const options = JSON.stringify(runs.map((r) => [(r.coordinator || r.machines[0]).id, chatRunLabel(r)]));
  if (choose.dataset.options !== options) {
    choose.dataset.options = options;
    clear(choose);
    for (const r of runs) {
      const o = el('option', null, chatRunLabel(r));
      o.value = (r.coordinator || r.machines[0]).id;
      choose.append(o);
    }
  }
  if (runs.length >= 2) choose.value = current;

  const status = sending ? 'decoding'
    : latest ? (latest.ok === false ? 'failed' : 'complete') : null;
  fillChatField('chat-request-status', status && sentenceCase(status));
  const promptTokens = latest ? measured(latest.promptTokens) : null;
  const completionTokens = latest ? measured(latest.completionTokens) : null;
  const seconds = latest ? measured(latest.seconds) : null;
  fillChatField('chat-request-prompt',
                promptTokens === null ? null : fmtInt(promptTokens) + ' tokens');
  fillChatField('chat-request-response',
                completionTokens === null ? null : fmtInt(completionTokens) + ' tokens');
  fillChatField('chat-request-speed',
                seconds > 0 && completionTokens !== null
                  ? (completionTokens / seconds).toFixed(1) + ' tok/s' : null);
  $('chat-request-block').hidden = !status || !run;

  const target = chatTarget();
  const context = target.node ? null
    : measured(server.ctxSize || server.contextLength || server.ctx
               || server.contextTokens);
  const used = promptTokens !== null && completionTokens !== null
    ? promptTokens + completionTokens : null;
  fillChatField('chat-context-used',
                used === null || context === null ? null : fmtInt(used) + ' of ' + fmtInt(context) + ' tokens');
  if (used !== null && context) $('chat-context-fill').style.width = Math.min(100, (used / context) * 100) + '%';
  $('chat-context-block').hidden = used === null || context === null || !run;

  const engineOnly = !sup;
  $('chat-run-model').textContent = modelNameById((run && run.model) || (engineOnly && server.model))
    || 'No model running';
  $('chat-run-state').textContent = run ? (run.state === 'ready' ? 'Running' : sentenceCase(run.state)) : '';
  const macs = run ? run.machines.length : 0;
  $('chat-run-mode').textContent = !run ? '' : macs < 2
    ? 'On ' + (machines[0] && machines[0].id !== selfId() ? runMachineName(machines[0]) : 'this Mac')
    : run.mode.replace(/ parallel$/, '') + ' across ' + macs + ' Macs';
  $('chat-run-mode').hidden = !run;
  $('chat-side').hidden = chatIdle();
  const note = run && run.coordinators > 1
    ? run.coordinators + ' coordinators are reporting this model' : '';
  $('chat-run-note').textContent = note;
  $('chat-run-note').hidden = !note;
  const list = $('chat-machines');
  const signature = JSON.stringify(run);
  if (list.dataset.run === signature) return;
  list.dataset.run = signature;
  const top = list.scrollTop;
  clear(list);
  for (const m of (run ? run.machines : [])) {
    const row = el('li', 'chat-machine');
    row.style.setProperty('--machine-color', nodeColour(m.id));
    row.append(el('i', 'chat-machine-dot'));
    row.append(el('span', 'chat-machine-name', runMachineName(m)));
    const status = el('span', 'chat-machine-state', m.inst.awaited ? 'not joined' : m.inst.state);
    status.dataset.state = m.inst.state;
    row.append(status);
    const role = m.inst.tensorParallel ? 'Tensor parallel'
      : m.inst.role ? (sentenceCase(sliceLayerWords(m.inst.layers)) || 'Running') : 'Full model';
    row.append(el('span', 'chat-machine-role', role));
    list.append(row);
  }
  list.scrollTop = top;
}

function renderChatMeta() {
  renderChatRun();
  $('chat-clear').disabled = chat.sending || !chat.messages.length;
  const stop = $('chat-stop');
  const send = $('chat-send');
  if (send) {
    actionFace(send, 'Send');
    send.hidden = chat.sending;
  }
  if (stop) {
    actionFace(stop, 'Stop');
    stop.hidden = !chat.sending;
    stop.disabled = !chat.sending;
  }
  const d = (state && state.engine) || {};
  const server = d.server || {};
  const input = $('chat-input');
  const idle = chatIdle();
  const target = chatTarget();
  const inst = target.inst;
  const st = inst ? inst.state : (isSupervisor(sup) ? 'off' : null);
  const where = target.node ? ' on ' + target.name : '';
  const loading = (isSupervisor(sup) || target.node) && st === 'starting';
  input.disabled = idle && !chat.sending && document.activeElement !== input && !input.value;
  const narrow = typeof matchMedia === 'function' && matchMedia('(max-width: 40rem)').matches;
  input.placeholder = idle ? (chat.messages.length ? 'Launch a model to chat' : '')
    : loading ? 'Loading model' + where + '\u2026'
      : (narrow ? 'Message\u2026' : 'Ask a question or paste something to work on\u2026');
  $('chat-keys').hidden = idle;
  if (MOCK) {
    send.disabled = true;
    send.title = 'Mock mode uses sample JSON data, so there\'s no /v1/chat/completions to send messages to.';
    $('chat-attach').disabled = true;
    $('chat-attach').title = send.title;
    $('chat-note').textContent = 'mock mode \u00b7 no inference endpoint';
    renderChatLog();
    return;
  }
  const live = (isSupervisor(sup) || target.node) ? st === 'ready' : !!server.model;
  send.disabled = chat.sending || !live;
  send.title = live ? 'Send this message to the model' + (target.node ? ' on ' + target.name : '') + '.'
    : (st === 'failed'
       ? 'The last model process failed. Check the Logs tab for its output.'
       : st === 'starting'
         ? 'The model is still loading.'
         : 'No model loaded.');
  const attach = $('chat-attach');
  const takesImages = inst ? inst.images : null;
  if (!live) {
    attach.disabled = true;
    attach.title = send.title;
  } else if (takesImages === false) {
    attach.disabled = true;
    const why = inst.imagesWhy
      ? inst.imagesWhy.charAt(0).toUpperCase() + inst.imagesWhy.slice(1)
      : 'This run takes no images';
    attach.title = why + '.';
  } else {
    attach.disabled = false;
    attach.title = 'Attach an image' + (target.node ? ' (it goes to ' + target.name + ')' : '') + '.';
  }
  $('chat-note').textContent = chat.sending ? 'streaming\u2026'
    : (isSupervisor(sup) || target.node
       ? (st === 'ready'
          ? (modelNameById(inst.modelId) || 'model') + ' \u00b7 running' + where
          : st === 'starting'
            ? 'loading\u2026' + where
            : st === 'failed'
              ? 'Last run failed' + where
              : '')
       : (server.model ? modelNameById(server.model) + ' \u00b7 ' + (server.backend || '') : ''));
  $('chat-status').hidden = !$('chat-note').textContent;
  renderChatLog();
}

const CHAT_KEY = 'ds4-chat-' + (typeof location !== 'undefined' ? location.origin : 'x');

function chatSave() {
  try {
    const keep = (chat.messages || []).slice(-200)
      .map((m) => ({ role: m.role, text: m.text, reasoning: m.reasoning, meta: m.meta,
        error: m.error, stopped: m.stopped || undefined,
        hasImage: (m.hasImage || !!(m.thumb || m.image)) || undefined,
        image: m.thumb || m.image || null }));
    localStorage.setItem(CHAT_KEY, JSON.stringify(keep));
  } catch (e) { }
}

function chatRestore() {
  try {
    const raw = localStorage.getItem(CHAT_KEY);
    if (!raw) return;
    const kept = JSON.parse(raw);
    if (Array.isArray(kept) && kept.length) chat.messages = kept;
  } catch (e) { }
}

function writeChatMessage(node, m) {
  const meta = node.querySelector('.msg-meta');
  if (meta && m.meta) setNodeText(meta, m.meta);
  const reason = node.querySelector('.msg-reasoning-body');
  if (reason) {
    const follow = reason.scrollHeight - reason.scrollTop - reason.clientHeight < 24;
    setNodeText(reason, m.reasoning);
    if (follow) reason.scrollTop = reason.scrollHeight;
  }
  const body = node.querySelector('.msg-body');
  if (body && m.role === 'assistant' && !m.error) writeReplyBody(body, m.text || '');
  else if (body) setNodeText(body, m.text);
}

const MATH_SYM = {
  iff: '\u27fa', Longleftrightarrow: '\u27fa', implies: '\u27f9', Longrightarrow: '\u27f9',
  impliedby: '\u27f8', Longleftarrow: '\u27f8', to: '\u2192', rightarrow: '\u2192',
  leftarrow: '\u2190', leftrightarrow: '\u2194', Rightarrow: '\u21d2', Leftarrow: '\u21d0',
  Leftrightarrow: '\u21d4', mapsto: '\u21a6', in: '\u2208', notin: '\u2209', ni: '\u220b',
  subset: '\u2282', subseteq: '\u2286', supset: '\u2283', supseteq: '\u2287',
  cup: '\u222a', cap: '\u2229', setminus: '\u2216', emptyset: '\u2205', varnothing: '\u2205',
  forall: '\u2200', exists: '\u2203', nexists: '\u2204', neg: '\u00ac', lnot: '\u00ac',
  land: '\u2227', wedge: '\u2227', lor: '\u2228', vee: '\u2228', top: '\u22a4', bot: '\u22a5',
  vdash: '\u22a2', models: '\u22a8', le: '\u2264', leq: '\u2264', ge: '\u2265', geq: '\u2265',
  ne: '\u2260', neq: '\u2260', approx: '\u2248', equiv: '\u2261', sim: '\u223c',
  simeq: '\u2243', cong: '\u2245', propto: '\u221d', ll: '\u226a', gg: '\u226b',
  pm: '\u00b1', mp: '\u2213', times: '\u00d7', cdot: '\u00b7', circ: '\u2218', bullet: '\u2022',
  div: '\u00f7', oplus: '\u2295', otimes: '\u2297', star: '\u22c6', infty: '\u221e',
  partial: '\u2202', nabla: '\u2207', sum: '\u2211', prod: '\u220f', int: '\u222b', oint: '\u222e',
  dots: '\u2026', ldots: '\u2026', cdots: '\u22ef', vdots: '\u22ee', ddots: '\u22f1',
  angle: '\u2220', perp: '\u22a5', parallel: '\u2225', therefore: '\u2234', because: '\u2235',
  langle: '\u27e8', rangle: '\u27e9', lfloor: '\u230a', rfloor: '\u230b', lceil: '\u2308', rceil: '\u2309',
  mid: '\u2223', quad: '\u2001', qquad: '\u2001\u2001',
  alpha: '\u03b1', beta: '\u03b2', gamma: '\u03b3', delta: '\u03b4', epsilon: '\u03f5',
  varepsilon: '\u03b5', zeta: '\u03b6', eta: '\u03b7', theta: '\u03b8', vartheta: '\u03d1',
  iota: '\u03b9', kappa: '\u03ba', lambda: '\u03bb', mu: '\u03bc', nu: '\u03bd', xi: '\u03be',
  pi: '\u03c0', rho: '\u03c1', varrho: '\u03f1', sigma: '\u03c3', tau: '\u03c4', upsilon: '\u03c5',
  phi: '\u03d5', varphi: '\u03c6', chi: '\u03c7', psi: '\u03c8', omega: '\u03c9',
  Gamma: '\u0393', Delta: '\u0394', Theta: '\u0398', Lambda: '\u039b', Xi: '\u039e',
  Pi: '\u03a0', Sigma: '\u03a3', Upsilon: '\u03a5', Phi: '\u03a6', Psi: '\u03a8', Omega: '\u03a9',
};

const MATH_BB = {
  N: '\u2115', Z: '\u2124', Q: '\u211a', R: '\u211d', C: '\u2102', P: '\u2119', E: '\ud835\udd3c', F: '\ud835\udd3d',
};

function readMathArg(s, pos) {
  let i = pos;
  while (i < s.length && (s[i] === ' ' || s[i] === '\t' || s[i] === '\n')) i++;
  if (i >= s.length) return { text: '', next: i };
  if (s[i] === '{') {
    let depth = 1;
    let j = i + 1;
    while (j < s.length && depth > 0) {
      if (s[j] === '\\' && j + 1 < s.length) { j += 2; continue; }
      if (s[j] === '{') depth++;
      else if (s[j] === '}') depth--;
      j++;
    }
    return { text: s.slice(i + 1, depth === 0 ? j - 1 : j), next: j };
  }
  if (s[i] === '\\' && i + 1 < s.length) {
    const m = /^\\([A-Za-z]+|.)/.exec(s.slice(i));
    if (m) return { text: m[0], next: i + m[0].length };
  }
  return { text: s[i], next: i + 1 };
}

function renderMathNodes(tex, depth) {
  const out = document.createDocumentFragment();
  const s = String(tex || '');
  if (depth > 12) { out.append(document.createTextNode(s)); return out; }
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (ch === '{') {
      const arg = readMathArg(s, i);
      out.append(renderMathNodes(arg.text, depth + 1));
      i = arg.next;
      continue;
    }
    if (ch === '^' || ch === '_') {
      const arg = readMathArg(s, i + 1);
      const tag = el(ch === '^' ? 'sup' : 'sub');
      tag.append(renderMathNodes(arg.text, depth + 1));
      out.append(tag);
      i = arg.next;
      continue;
    }
    if (ch === '&') {
      out.append(document.createTextNode(' '));
      i++;
      continue;
    }
    if (ch === '~') {
      out.append(document.createTextNode('\u00a0'));
      i++;
      continue;
    }
    if (ch === '\\') {
      if (s[i + 1] === '\\') {
        out.append(el('br'));
        i += 2;
        if (s[i] === '[') {
          const end = s.indexOf(']', i + 1);
          if (end > i) i = end + 1;
        }
        continue;
      }
      const m = /^\\([A-Za-z]+|.)/.exec(s.slice(i));
      if (!m) { out.append(document.createTextNode(ch)); i++; continue; }
      const cmd = m[1];
      i += m[0].length;
      if (cmd === 'begin' || cmd === 'end') {
        const arg = readMathArg(s, i);
        i = arg.next;
        if (cmd === 'begin' && arg.text === 'cases') out.append(document.createTextNode('{ '));
        continue;
      }
      if (cmd === 'left' || cmd === 'right' || cmd === 'big' || cmd === 'Big' || cmd === 'bigg' || cmd === 'Bigg') {
        while (i < s.length && s[i] === ' ') i++;
        if (s[i] === '.') i++;
        continue;
      }
      if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac') {
        const num = readMathArg(s, i);
        const den = readMathArg(s, num.next);
        const f = el('span', 'md-frac');
        const nEl = el('span', 'md-frac-num');
        nEl.append(renderMathNodes(num.text, depth + 1));
        const dEl = el('span', 'md-frac-den');
        dEl.append(renderMathNodes(den.text, depth + 1));
        f.append(nEl, dEl);
        out.append(f);
        i = den.next;
        continue;
      }
      if (cmd === 'sqrt') {
        if (s[i] === '[') {
          const end = s.indexOf(']', i + 1);
          if (end > i) {
            const idx = el('sup');
            idx.append(renderMathNodes(s.slice(i + 1, end), depth + 1));
            out.append(idx);
            i = end + 1;
          }
        }
        const arg = readMathArg(s, i);
        out.append(document.createTextNode('\u221a'));
        const body = el('span', 'md-sqrt');
        body.append(renderMathNodes(arg.text, depth + 1));
        out.append(body);
        i = arg.next;
        continue;
      }
      if (cmd === 'text' || cmd === 'mathrm' || cmd === 'operatorname' || cmd === 'mbox') {
        const arg = readMathArg(s, i);
        out.append(el('span', 'md-math-rm', arg.text));
        i = arg.next;
        continue;
      }
      if (cmd === 'mathbf' || cmd === 'boldsymbol' || cmd === 'textbf') {
        const arg = readMathArg(s, i);
        const b = el('strong', 'md-math-bf');
        b.append(renderMathNodes(arg.text, depth + 1));
        out.append(b);
        i = arg.next;
        continue;
      }
      if (cmd === 'mathit' || cmd === 'textit') {
        const arg = readMathArg(s, i);
        const em = el('em');
        em.append(renderMathNodes(arg.text, depth + 1));
        out.append(em);
        i = arg.next;
        continue;
      }
      if (cmd === 'mathbb') {
        const arg = readMathArg(s, i);
        const mapped = arg.text.split('').map((c) => MATH_BB[c] || c).join('');
        out.append(el('span', 'md-math-bf', mapped));
        i = arg.next;
        continue;
      }
      if (cmd === ',' || cmd === ';' || cmd === ':' || cmd === ' ') {
        out.append(document.createTextNode(cmd === ',' ? '\u2009' : ' '));
        continue;
      }
      if (cmd === '!') continue;
      if (cmd === '|') { out.append(document.createTextNode('\u2016')); continue; }
      if (cmd === '{' || cmd === '}' || cmd === '%' || cmd === '$' || cmd === '_' || cmd === '&' || cmd === '#') {
        out.append(document.createTextNode(cmd));
        continue;
      }
      if (Object.prototype.hasOwnProperty.call(MATH_SYM, cmd)) {
        out.append(document.createTextNode(MATH_SYM[cmd]));
        continue;
      }
      out.append(el('span', 'md-math-rm', cmd));
      continue;
    }
    out.append(document.createTextNode(ch));
    i++;
  }
  return out;
}

function mdMathBlock(tex) {
  const box = el('div', 'md-math-block');
  box.append(renderMathNodes(String(tex || '').trim(), 0));
  return box;
}

function mdMathInline(tex) {
  const span = el('span', 'md-math');
  span.append(renderMathNodes(String(tex || '').trim(), 0));
  return span;
}

function mdInline(text) {
  const out = document.createDocumentFragment();
  const re = /(`+)([\s\S]+?)\1|\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$([^$\n]+?)\$\$|\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?![0-9])|\*\*([^*]+)\*\*|__([^_]+)__|~~([^~]+)~~|\*([^*\s][^*]*)\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g;
  let at = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m[6] && m.index > 0 && text[m.index - 1] === '\\') {
      if (m.index - 1 > at) out.append(document.createTextNode(text.slice(at, m.index - 1)));
      out.append(document.createTextNode('$'));
      at = m.index + 1;
      re.lastIndex = at;
      continue;
    }
    if (m.index > at) out.append(document.createTextNode(text.slice(at, m.index)));
    if (m[1]) out.append(el('code', 'md-code', m[2]));
    else if (m[3] || m[4] || m[5] || m[6]) out.append(mdMathInline(m[3] || m[4] || m[5] || m[6]));
    else if (m[7] || m[8]) { const b = el('strong'); b.append(mdInline(m[7] || m[8])); out.append(b); }
    else if (m[9]) { const s = el('del'); s.append(mdInline(m[9])); out.append(s); }
    else if (m[10]) { const i = el('em'); i.append(mdInline(m[10])); out.append(i); }
    else {
      const a = el('a', 'md-link', m[11] || m[13]);
      a.href = m[12] || m[13];
      a.target = '_blank';
      a.rel = 'noreferrer noopener';
      out.append(a);
    }
    at = re.lastIndex;
  }
  if (at < text.length) out.append(document.createTextNode(text.slice(at)));
  return out;
}

function mdCodeBlock(lang, code) {
  const box = el('div', 'md-pre');
  const bar = el('div', 'md-pre-bar');
  bar.append(el('span', 'md-pre-lang', lang || 'code'));
  const copy = el('button', 'btn md-pre-copy', 'Copy');
  copy.type = 'button';
  copy.addEventListener('click', async () => {
    const done = await copyText(code);
    copy.textContent = done ? 'Copied' : 'Copy failed';
    copy.classList.toggle('is-done', done);
    setTimeout(() => { copy.textContent = 'Copy'; copy.classList.remove('is-done'); }, 2000);
  });
  bar.append(copy);
  const pre = el('pre');
  pre.append(el('code', null, code));
  box.append(bar, pre);
  return box;
}

function mdTableRow(line) {
  return line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
}

function renderMarkdown(text) {
  const out = document.createDocumentFragment();
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  let para = [];
  const flush = () => {
    if (!para.length) return;
    const p = el('p');
    para.forEach((line, k) => {
      if (k) p.append(el('br'));
      p.append(mdInline(line));
    });
    out.append(p);
    para = [];
  };
  const listItem = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
  while (i < lines.length) {
    const line = lines[i];
    const fence = /^\s*(```|~~~)\s*([\w+#.-]*)\s*$/.exec(line);
    if (fence) {
      flush();
      const body = [];
      i++;
      while (i < lines.length && lines[i].trim() !== fence[1]) body.push(lines[i++]);
      i++;
      out.append(mdCodeBlock(fence[2], body.join('\n')));
      continue;
    }
    const mathOne = /^\s*(?:\\\[((?:(?!\\\]).)+)\\\]|\$\$((?:(?!\$\$).)+)\$\$)\s*$/.exec(line);
    if (mathOne) {
      flush();
      out.append(mdMathBlock(mathOne[1] || mathOne[2]));
      i++;
      continue;
    }
    const mathOpen = /^\s*(\\\[|\$\$)\s*(.*)$/.exec(line);
    if (mathOpen && !mathOpen[2].includes(mathOpen[1] === '\\[' ? '\\]' : '$$')) {
      flush();
      const closeRe = mathOpen[1] === '\\[' ? /^(.*?)\\\]\s*$/ : /^(.*?)\$\$\s*$/;
      const body = [];
      if (mathOpen[2]) body.push(mathOpen[2]);
      i++;
      while (i < lines.length) {
        const hit = closeRe.exec(lines[i]);
        if (hit) {
          if (hit[1].trim()) body.push(hit[1]);
          i++;
          break;
        }
        body.push(lines[i++]);
      }
      out.append(mdMathBlock(body.join('\n')));
      continue;
    }
    const heading = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line);
    if (heading) {
      flush();
      const h = el('h' + Math.min(6, heading[1].length + 2), 'md-h');
      h.append(mdInline(heading[2]));
      out.append(h);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out.append(el('hr')); i++; continue; }
    if (/^\s*>/.test(line)) {
      flush();
      const quoted = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quoted.push(lines[i++].replace(/^\s*>\s?/, ''));
      const q = el('blockquote');
      q.append(renderMarkdown(quoted.join('\n')));
      out.append(q);
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) {
      flush();
      const wrap = el('div', 'md-table');
      const table = el('table');
      const head = el('tr');
      mdTableRow(line).forEach((c) => { const th = el('th'); th.append(mdInline(c)); head.append(th); });
      const thead = el('thead');
      thead.append(head);
      const tbody = el('tbody');
      i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        const tr = el('tr');
        mdTableRow(lines[i]).forEach((c) => { const td = el('td'); td.append(mdInline(c)); tr.append(td); });
        tbody.append(tr);
        i++;
      }
      table.append(thead, tbody);
      wrap.append(table);
      out.append(wrap);
      continue;
    }
    const item = listItem.exec(line);
    if (item) {
      flush();
      const ordered = /\d/.test(item[2]);
      const list = el(ordered ? 'ol' : 'ul');
      const depth = item[1].length;
      while (i < lines.length) {
        const it = listItem.exec(lines[i]);
        if (!it || it[1].length < depth || /\d/.test(it[2]) !== ordered) break;
        const li = el('li');
        const sub = [it[3]];
        i++;
        while (i < lines.length && lines[i].trim() && !listItem.exec(lines[i])
               && /^\s+/.test(lines[i])) sub.push(lines[i++].trim());
        li.append(mdInline(sub.join(' ')));
        const nested = [];
        while (i < lines.length && listItem.exec(lines[i]) && listItem.exec(lines[i])[1].length > depth) nested.push(lines[i++]);
        if (nested.length) li.append(renderMarkdown(nested.map((l) => l.slice(depth + 2)).join('\n')));
        list.append(li);
      }
      out.append(list);
      continue;
    }
    if (!line.trim()) { flush(); i++; continue; }
    para.push(line);
    i++;
  }
  flush();
  return out;
}

function writeReplyBody(body, text) {
  if (body.dataset.md === text) return;
  body.dataset.md = text;
  const keep = [...body.querySelectorAll('.md-pre pre')].map((p) => p.scrollLeft);
  clear(body);
  body.append(renderMarkdown(text));
  [...body.querySelectorAll('.md-pre pre')].forEach((p, k) => { if (keep[k]) p.scrollLeft = keep[k]; });
}

function setNodeText(node, text) {
  const first = node.firstChild;
  if (first && first.nodeType === 3 && node.childNodes.length === 1) {
    if (first.data !== text) first.data = text;
    return;
  }
  if (node.textContent !== text) node.textContent = text;
}

function renderChatLog() {
  const log = $('chat-log');
  const follow = chat.follow || log.scrollHeight - log.scrollTop - log.clientHeight < 64;
  chat.follow = false;
  const sent = chat.messages.length;
  $('chat-count').textContent = sent ? sent + (sent === 1 ? ' message' : ' messages') : '';
  const headOmp = $('chat-omp');
  if (headOmp) headOmp.hidden = !sent || !codingTerminalBridge();
  if (!chat.messages.length) {
    const kind = chatIdle() ? 'idle' : 'ready';
    const shown = log.querySelector('.chat-empty');
    if (shown && shown.dataset.kind === kind) return;
    clear(log);
    const empty = el('div', 'chat-empty empty-state');
    empty.dataset.kind = kind;
    const actions = el('div', 'chat-prompts');
    const terminal = codingTerminalBridge();
    if (terminal) {
      const openProject = el('button', 'btn btn-primary btn-omp', 'Open project in omp');
      openProject.type = 'button';
      openProject.addEventListener('click', () => terminal.postMessage('open'));
      actions.append(openProject);
    }
    if (kind === 'idle') {
      empty.append(el('h3', '', 'No model running'));
      empty.append(el('p', '', 'Pick a model and launch it to start chatting.'));
      const pick = el('button', 'btn btn-primary', 'Pick a model');
      pick.type = 'button';
      pick.addEventListener('click', (e) => { e.stopPropagation(); $('model-picker-toggle').click(); });
      actions.append(pick);
    } else {
      empty.append(el('h3', '', 'Ask your model anything.'));
      empty.append(el('p', '', 'Send a prompt to the loaded model.\nYour transcript stays in this browser.'));
      for (const text of ['Explain a concept', 'Review some code', 'Work through an idea']) {
        const button = el('button', 'btn', text);
        button.type = 'button';
        button.addEventListener('click', () => { $('chat-input').value = text + ': '; $('chat-input').focus(); });
        actions.append(button);
      }
    }
    empty.append(actions);
    log.append(empty);
    return;
  }
  if (log.querySelector('.chat-empty')) clear(log);
  let index = 0;
  for (const m of chat.messages) {
    const copy = m.role === 'assistant' && !!m.text && !chat.sending;
    const pic = m.thumb || m.image || null;
    const shape = [m.role, !!m.reasoning, !!m.error, !!m.meta, copy, !!m.pending, !!pic].join('|');
    const signature = JSON.stringify([m.text, m.reasoning, m.meta, m.pending, m.error, chat.sending, !!pic]);
    const cached = chat.nodes.get(m);
    if (cached && cached.signature === signature) { index++; continue; }
    if (cached && cached.shape === shape && cached.node.classList.contains('msg')) {
      writeChatMessage(cached.node, m);
      cached.signature = signature;
      index++;
      continue;
    }
    if (m.pending) {
      const waiting = el('div', 'msg-waiting');
      const dots = el('span', 'typing');
      dots.setAttribute('role', 'status');
      dots.setAttribute('aria-label', 'Waiting for the model');
      dots.append(waitMark('typing-mark'));
      waiting.append(dots);
      if (log.children[index]) log.children[index].replaceWith(waiting); else log.append(waiting);
      chat.nodes.set(m, { signature, shape, node: waiting });
      index++;
      continue;
    }
    const wrap = el('div', 'msg');
    wrap.dataset.role = m.role;
    const head = el('div', 'msg-head');
    head.append(el('span', 'msg-role', m.role));
    if (m.meta) head.append(el('span', 'msg-meta', m.meta));
    if (m.role === 'assistant' && m.text && !chat.sending) {
      const copy = el('button', 'btn btn-icon msg-copy');
      copy.type = 'button';
      copy.append(svgIcon('copy'));
      copy.title = 'Copy this response';
      copy.setAttribute('aria-label', 'Copy this response');
      copy.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(m.text);
          clear(copy);
          copy.append(svgIcon('check'));
          copy.classList.add('is-done');
          copy.title = 'Copied';
        } catch (_) {
          copy.title = 'Select the text to copy it';
        }
      });
      head.append(copy);
    }
    wrap.append(head);
    let thinkBody = null;
    if (m.reasoning) {
      const thinking = el('details', 'msg-reasoning');
      thinking.open = !!m.pending || !m.text;
      thinking.append(el('summary', null, 'Thinking'));
      thinkBody = el('div', 'msg-reasoning-body', m.reasoning);
      thinking.append(thinkBody);
      wrap.append(thinking);
    }
    if (m.role === 'user' && pic) {
      const img = el('img', 'msg-image');
      img.src = pic;
      img.alt = 'The image sent with this message';
      wrap.append(img);
    }
    const rich = m.role === 'assistant' && !m.error;
    const body = el('div', 'msg-body' + (m.error ? ' err' : '') + (rich ? ' md' : ''));
    if (rich) writeReplyBody(body, m.text || '');
    else body.textContent = m.text;
    wrap.append(body);
    if (log.children[index]) log.children[index].replaceWith(wrap); else log.append(wrap);
    if (thinkBody && m.pending) thinkBody.scrollTop = thinkBody.scrollHeight;
    chat.nodes.set(m, { signature, shape, node: wrap });
    index++;
  }
  while (log.children.length > index) log.lastElementChild.remove();
  if (follow) {
    scrollKept.delete(log);
    log.scrollTop = log.scrollHeight;
  }
}

function lastLogLine() {
  const inst = (sup && sup.instance) || null;
  const text = (inst && inst.log) || '';
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
  return lines.length ? lines[lines.length - 1].slice(0, 200) : '';
}

async function samplingAsk(modelId) {
  const machine = await getJSON(MOCK ? 'engine.json' : 'engine').catch(() => null);
  const row = ((registry || {}).models || []).find((m) => m.id === modelId) || {};
  const recommended = (row.gguf && row.gguf.recommended) || {};
  const ask = {};
  for (const key of ['temperature', 'top_p', 'top_k', 'min_p']) {
    const value = [row[key], machine ? machine[key] : undefined, recommended[key]]
      .find((v) => v !== undefined && v !== null && v !== '');
    const n = Number(value);
    if (value !== undefined && Number.isFinite(n)) ask[key] = n;
  }
  return ask;
}

const CHAT_IMAGE_LONG_EDGE = 1568;

function chatImageNormalize(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      try {
        const scale = Math.min(1, CHAT_IMAGE_LONG_EDGE
          / Math.max(img.naturalWidth, img.naturalHeight));
        const w = Math.max(1, Math.round(img.naturalWidth * scale));
        const h = Math.max(1, Math.round(img.naturalHeight * scale));
        const draw = (longEdge) => {
          const k = longEdge
            ? Math.min(1, longEdge / Math.max(w, h)) : 1;
          const c = document.createElement('canvas');
          c.width = Math.max(1, Math.round(w * k));
          c.height = Math.max(1, Math.round(h * k));
          c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
          return c;
        };
        let image = draw(0).toDataURL('image/png');
        if (image.length > 5.5e6) image = draw(0).toDataURL('image/jpeg', 0.92);
        const thumb = draw(256).toDataURL('image/jpeg', 0.7);
        resolve({ image, thumb, w, h,
          bytes: Math.round((image.length - image.indexOf(',') - 1) * 3 / 4) });
      } catch (err) { reject(err); }
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('not an image')); };
    img.src = url;
  });
}

async function chatImageAttach(file) {
  try {
    const made = await chatImageNormalize(file);
    chat.image = made.image;
    chat.thumb = made.thumb;
    chat.imageMeta = made.w + ' \u00d7 ' + made.h + ' \u00b7 ' + fmtBytes(made.bytes);
  } catch (e) {
    chat.image = null;
    chat.thumb = null;
    chat.imageMeta = '';
    $('chat-note').textContent = 'That image could not be read.';
    $('chat-status').hidden = false;
  }
  renderChatImage();
}

function renderChatImage() {
  const box = $('chat-image');
  box.hidden = !chat.image;
  if (!chat.image) return;
  $('chat-image-thumb').src = chat.thumb || chat.image;
  $('chat-image-meta').textContent = chat.imageMeta || '';
}

function chatContentParts(text, image) {
  return [{ type: 'text', text }]
    .concat(image ? [{ type: 'image_url', image_url: { url: image } }] : []);
}

function chatPayloadMessages(currentUser, image) {
  const out = [];
  for (const m of chat.messages) {
    if (m === currentUser) {
      const curText = typeof m.text === 'string' ? m.text : '';
      const last = out.length ? out[out.length - 1] : null;
      if (last && last.role === 'user') {
        const merged = curText ? last.content + '\n\n' + curText : last.content;
        last.content = image ? chatContentParts(merged, image) : merged;
      } else {
        out.push({
          role: 'user',
          content: image ? chatContentParts(curText, image) : curText,
        });
      }
      break;
    }
    if (!m || m.pending || m.error) continue;
    if (m.role === 'user') {
      const text = typeof m.text === 'string' ? m.text : '';
      const content = text.trim() ? text : ((m.hasImage || m.thumb || m.image) ? '[image]' : '');
      if (!content) continue;
      if (out.length && out[out.length - 1].role === 'user') {
        out[out.length - 1].content += '\n\n' + content;
      } else {
        out.push({ role: 'user', content });
      }
    } else if (m.role === 'assistant') {
      if (m.stopped || (m.meta === 'stopped' && m.text === 'Stopped.')) continue;
      const content = typeof m.text === 'string' ? m.text : '';
      if (!content.trim() || !out.length) continue;
      if (out[out.length - 1].role === 'assistant') {
        out[out.length - 1].content += '\n\n' + content;
      } else {
        out.push({ role: 'assistant', content });
      }
    }
  }
  return out;
}

async function sendChat(text, image, thumb) {
  const target = chatTarget();
  const inst0 = target.inst;
  const able = (isSupervisor(sup) || target.node)
    ? !!(inst0 && inst0.state === 'ready')
    : !!((state && state.engine && state.engine.server || {}).model);
  if (!able) {
    const where = target.node ? ' on ' + target.name : '';
    const note = runWaitNote(runOf(clusterRuns(), target.node || selfId()));
    const pending = note ? ' ' + sentenceCase(note) + '.' : '';
    const why = (isSupervisor(sup) || target.node)
      ? (inst0 && inst0.state === 'failed'
         ? 'No model is running' + where + ' because the last run failed. '
           + ((inst0 && inst0.lastError) || '') + ' Check Logs for details.'
         : inst0 && inst0.state === 'starting'
           ? 'Still loading' + where + '.' + pending
             + ' Chat will start as soon as the model is ready.'
           : 'No model is loaded' + where + '. Start one from Models.')
      : 'No model is loaded on this server.';
    chat.messages.push({ role: 'user', text });
    chat.messages.push({ role: 'assistant', text: why, error: true, meta: 'not sent' });
    chatSave();
    renderChatLog();
    renderChatMeta();
    return;
  }
  const startedAt = performance.now();
  const sentTo = (sup && sup.instance) || null;
  const wasReady = runUp(sentTo);
  const mine = { role: 'user', text, image: image || null, thumb: thumb || null, hasImage: !!image };
  chat.messages.push(mine);
  const reply = { role: 'assistant', text: '', reasoning: '', meta: 'streaming', pending: true };
  chat.messages.push(reply);
  chatSave();
  chat.sending = true;
  chatAbort = typeof AbortController === 'function' ? new AbortController() : null;
  chatStopReason = null;
  let idleTimer = 0;
  const armIdle = () => {
    if (!chatAbort) return;
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => { chatStopReason = 'idle'; chatAbort.abort(); }, CHAT_IDLE_MS);
  };
  armIdle();
  renderChatLog();
  renderChatMeta();
  $('chat-send').disabled = true;

  try {
    const target = chatTarget();
    const modelId = (target.inst && target.inst.modelId)
      || ((state || {}).engine || {}).server?.model || 'default';
    const ask = await samplingAsk(modelId);
    const res = await fetch(API_BASE + 'v1/chat/completions'
      + (target.node ? '?machine=' + encodeURIComponent(target.node) : ''), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      signal: chatAbort ? chatAbort.signal : undefined,
      body: JSON.stringify({
        model: modelId,
        messages: chatPayloadMessages(mine, image),
        stream: true,
        ...ask,
      }),
    });
    delete mine.image;
    if (!res.ok || !res.body) {
      const body = (await res.text()).slice(0, 400);
      reply.text = 'Rejected (HTTP ' + res.status + ').' + (body ? '\n\n' + body : '');
      reply.error = true;
      reply.meta = 'failed';
    } else {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let tokens = 0;
      let bytes = 0;
      for (;;) {
        const r = await reader.read();
        armIdle();
        if (r.done) break;
        bytes += r.value ? r.value.length : 0;
        buffer += decoder.decode(r.value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf('\n')) !== -1) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') continue;
          try {
            const obj = JSON.parse(payload);
            const choice = (obj.choices && obj.choices[0]) || null;
            const piece = (choice && (choice.delta || choice.message)) || {};
            const answer = typeof piece.content === 'string' ? piece.content : '';
            const thinking = typeof piece.reasoning_content === 'string'
              ? piece.reasoning_content : '';
            if (answer) { reply.text += answer; reply.pending = false; tokens += 1; }
            if (thinking) {
              reply.reasoning += thinking;
              reply.pending = false;
            }
            if (Array.isArray(piece.tool_calls) && piece.tool_calls.length) reply.pending = false;
            if (obj.usage && obj.usage.completion_tokens) {
              reply.meta = obj.usage.completion_tokens + ' tok';
            }
            if (obj.error && obj.error.message && !reply.error) {
              reply.error = true;
              reply.pending = false;
              reply.text += (reply.text ? '\n\n' : '')
                + 'The model stopped early: ' + obj.error.message;
            }
          } catch (e) { }
        }
        renderChatLog();
      }
      const secs = (performance.now() - startedAt) / 1000;
      if (!reply.meta || reply.meta === 'streaming') {
        const parts = [];
        if (reply.reasoning) parts.push(reply.reasoning.length + ' chars thinking');
        if (reply.text) parts.push(reply.text.length + ' chars');
        reply.meta = (parts.length ? parts.join(' \u00b7 ') : '0 chars')
          + ' in ' + secs.toFixed(1) + 's';
      }
      if (!reply.text && reply.reasoning) {
        reply.text = 'The model thought it over but didn\'t produce an answer.';
        reply.error = true;
      }
      if (!reply.text) {
        const why = lastLogLine();
        const now = (sup && sup.instance) || null;
        const stillUp = runUp(now);
        reply.text = (bytes === 0
          ? (stillUp ? 'The request was accepted, but no answer came back. The model is still running.' : 'The request was accepted, but no answer came back. The model has stopped.')
          : (stillUp ? 'The response couldn\'t be read. The model is still running.' : 'The response couldn\'t be read. The model has stopped.'))
          + (why ? '\n\n' + why : ' See Logs.');
        reply.error = true;
      }
    }
  } catch (err) {
    const raw = String(err && err.message ? err.message : err);
    if (err && err.name === 'AbortError') {
      if (chatStopReason === 'idle') {
        reply.text = 'No answer for ' + Math.round(CHAT_IDLE_MS / 1000) + ' seconds, so the request was stopped.';
        reply.error = true;
      } else if (!reply.error) {
        if (!reply.text || !reply.text.trim()) {
          reply.text = 'Stopped.';
          reply.stopped = true;
        }
        reply.error = false;
      }
      reply.meta = 'stopped';
    } else {
      const networkish = /fetch|network|load failed|aborted|terminated/i.test(raw);
      if (networkish) await tick().catch(() => {});
      const pollsFailing = ui.live === 'down';
      if (networkish && pollsFailing) {
        reply.text = 'Server unreachable: the status polls are failing too.';
      } else if (networkish) {
        const why2 = lastLogLine();
        const now2 = (sup && sup.instance) || null;
        const upNow = runUp(now2);
        reply.text = (wasReady && !upNow
            ? 'The model stopped partway through its answer (state: ' + (now2 ? now2.state : 'unknown') + ').'
            : wasReady
              ? 'The connection closed before the model answered. The model is still running.'
              : 'No model was loaded.')
          + (why2 ? '\n\n' + why2 : ' See Logs.');
      } else {
        reply.text = raw;
      }
      reply.error = true;
      reply.meta = 'failed';
    }
  } finally {
    clearTimeout(idleTimer);
    chatAbort = null;
    chat.sending = false;
    reply.pending = false;
    chatSave();
    $('chat-send').disabled = false;
    renderChatLog();
    renderChatMeta();
  }
}

const BENCH_LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
const BENCH_GENS = [64, 128, 256, 512];
const BENCH_REPEATS = [1, 2, 3];
const BENCH_AT_ONCE = [1, 2, 4, 8, 16];
const BENCH_COUNTS = [25, 50, 100, 250, 500];
const BENCH_TESTS_KEY = 'jucee-bench-tests';

let benchSets = null;
let benchLive = null;
const benchLiveByNode = new Map();
const benchActiveNodes = new Set();
let benchResults = null;
let benchResultsAt = 0;
let benchReport = null;
let benchBusy = null;
let benchWasActive = false;
let benchTicking = false;
let benchConfirm = null;

function benchTestsLoad() {
  const fallback = { lengths: [1024, 4096, 16384], gen: 128, repeats: 1, atOnce: 1,
                     sets: { mmlu: 100 }, thinking: false };
  try {
    const saved = JSON.parse(localStorage.getItem(BENCH_TESTS_KEY) || 'null');
    if (saved && Array.isArray(saved.lengths) && saved.sets && typeof saved.sets === 'object') {
      return Object.assign(fallback, saved);
    }
  } catch (e) { }
  return fallback;
}

function benchTestsSave() {
  try { localStorage.setItem(BENCH_TESTS_KEY, JSON.stringify(ui.benchTests)); }
  catch (e) { }
}

function benchIsScore(s) {
  return !!s && s.kind === 'score';
}

function benchSetsOffered(row = selectedRow()) {
  const arch = row && row.gguf && row.gguf.readable ? modelArchFamily(row.gguf.arch) : '';
  const trained = benchTrainedContext(row);
  return ((benchSets && benchSets.sets) || []).filter((s) => !benchIsScore(s)
    || (!!arch && modelArchFamily(s.arch) === arch && (measured(s.context) === null || s.context + 512 <= trained)));
}

function benchSetsById() {
  return new Map(((benchSets && benchSets.sets) || []).map((s) => [s.id, s]));
}

function benchContext(row) {
  return rowContext(row) || 131072;
}

function benchTrainedContext(row = selectedRow()) {
  const trained = row && row.gguf && row.gguf.contextLength;
  return measured(trained) || Math.max(benchContext(row), BENCH_LENGTHS[BENCH_LENGTHS.length - 1] + ui.benchTests.gen + 512);
}

function benchAtOnce() {
  return BENCH_AT_ONCE.includes(ui.benchTests.atOnce) ? ui.benchTests.atOnce : 1;
}

function benchSessions(tests) {
  const perf = tests.performance;
  return (perf && perf.atOnce) || 1;
}

function benchCrowdShort(answer, tests) {
  const perf = tests.performance;
  const n = (perf && perf.atOnce) || 1;
  if (n <= 1) return null;
  const s = answer && answer.plan.sessions;
  const fit = s ? measured(s.fit) : null;
  if (fit === null || fit >= n) return null;
  const where = s.byMode ? 'in ' + (answer.plan.mode === 'pipeline' ? 'a pipeline' : answer.plan.mode) : 'at this context';
  return { n, fit, where };
}

function benchLengthFits(length, trained = benchTrainedContext()) {
  return length + ui.benchTests.gen + 512 <= trained;
}

function benchLengths(lengths, row = selectedRow()) {
  const trained = benchTrainedContext(row);
  return lengths.filter((length) => benchLengthFits(length, trained));
}

const BENCH_MIN_CTX = 4096;
const BENCH_THINKING_CTX = 16384 + 2048;

function benchLaunchContext(row, tests) {
  const perf = tests.performance;
  const longest = perf && perf.promptLengths.length
    ? perf.promptLengths[perf.promptLengths.length - 1] : 0;
  const intel = tests.intelligence;
  const offered = intel ? benchSetsOffered(row) : [];
  const scored = intel ? offered
    .filter((s) => benchIsScore(s) && intel.sets[s.id] && measured(s.context) !== null)
    .map((s) => s.context + 512) : [];
  const asks = intel ? offered.some((s) => !benchIsScore(s) && intel.sets[s.id]) : false;
  const qaNeed = asks ? (intel.thinking ? BENCH_THINKING_CTX : BENCH_MIN_CTX) : 0;
  const perfNeed = longest ? longest + perf.generationTokens + 512 : 0;
  const need = Math.max(BENCH_MIN_CTX, perfNeed, qaNeed, ...scored);
  return Math.min(benchTrainedContext(row), need);
}

function benchTestsChosen(row = selectedRow()) {
  const t = ui.benchTests;
  const lengths = benchSets && benchSets.corpus
    ? benchLengths(t.lengths, row).sort((a, b) => a - b) : [];
  const sets = {};
  for (const s of benchSetsOffered(row)) {
    const n = t.sets[s.id];
    if (n === -1) sets[s.id] = s.questions;
    else if (n > 0) sets[s.id] = Math.min(n, s.questions);
  }
  return {
    performance: lengths.length
      ? Object.assign({ promptLengths: lengths, generationTokens: t.gen, repeats: t.repeats },
        benchAtOnce() > 1 ? { atOnce: benchAtOnce() } : {}) : null,
    intelligence: Object.keys(sets).length ? { sets, thinking: !!t.thinking } : null,
  };
}

function benchActivities(live = benchLivePeers()) {
  const active = [];
  const seen = new Set();
  if (sup && sup.benchmark) {
    const sid = selfId();
    seen.add(sid);
    active.push({ self: true, id: sid, name: 'this machine', brief: sup.benchmark });
  }
  for (const [id, peer] of live) {
    if (!peer) continue;
    const pay = benchPeerStatus(live, id);
    if (pay && pay.benchmark) {
      seen.add(id);
      active.push({ self: false, id, name: nodeLabel(id), ...benchEndpoint(peer), brief: pay.benchmark });
    }
  }
  for (const id of benchActiveNodes) {
    if (seen.has(id)) continue;
    const entry = benchLiveByNode.get(id);
    if (!entry || !entry.at) continue;
    if (entry.at.self && entry.status) continue;
    if (entry.status && entry.status.active !== true) continue;
    const base = (entry.at && entry.at.brief) || entry.brief
      || { id: null, modelId: null, machineIds: [id], machines: [entry.at.name] };
    const brief = entry.status
      ? Object.assign({}, base, entry.status, { machineIds: base.machineIds, machines: base.machines })
      : base;
    seen.add(id);
    active.push({
      self: !!entry.at.self, id, name: entry.at.name || nodeLabel(id),
      host: entry.at.host, port: entry.at.port, brief, optimistic: true,
    });
  }
  return active;
}

function benchOnMachine(run, id, live = benchLivePeers()) {
  if (!run) return false;
  if (run.id === id) return true;
  const brief = run.brief;
  if (!brief) return false;
  if ((brief.machineIds || []).includes(id)) return true;
  const server = benchPeerStatus(live, id);
  return !!(server && server.instance && server.instance.benchmark === brief.id);
}

function benchViewMachine() {
  return ui.tab === 'bench' && ui.leaderPicked ? ui.node : null;
}

function benchRunning() {
  const live = benchLivePeers();
  const active = benchActivities(live);
  const pick = benchViewMachine();
  return pick ? active.find((run) => benchOnMachine(run, pick, live)) || null : active[0] || null;
}

function benchBlocking(machines, live) {
  if (!machines.length) return null;
  return benchActivities(live).find((run) => machines.some((m) => benchOnMachine(run, m.nodeId, live)));
}

function benchViewStatus(running) {
  if (running) {
    const entry = benchLiveByNode.get(running.id);
    if (entry && entry.status && entry.status.id === running.brief.id) return entry.status;
    return benchLive && benchLive.at.id === running.id && benchLive.status?.id === running.brief.id
      ? benchLive.status : null;
  }
  const pick = benchViewMachine();
  if (pick) {
    let best = null;
    for (const entry of benchLiveByNode.values()) {
      if (!entry || !entry.status || entry.status.active) continue;
      if (entry.at.id !== pick && !benchOnMachine(entry.at, pick)) continue;
      if (!best || (entry.atTime || 0) >= (best.atTime || 0)) best = entry;
    }
    if (best) return best.status;
  }
  if (!benchLive) return null;
  return !pick || benchOnMachine(benchLive.at, pick) ? benchLive.status : null;
}

function benchPreviewAnswer(id, prepared) {
  if (prepared.row && id === prepared.row.id) return prepared.answer;
  const row = modelRows().find((m) => m.id === id && !m.blend);
  if (!row) return null;
  const tests = benchTestsChosen(row);
  return planAnswer('bench-preview', { model: row.id, ctx: benchLaunchContext(row, tests),
    sessions: benchSessions(tests), streamRun: null, ngramTables: null });
}

function benchPeerEligible(peer) {
  return !peer.self && !peer.offline && peer.member !== false && !!peer.host && peer.probe?.answered === true;
}

function benchLivePeers() {
  const live = new Map([[selfId() || 'self', null]]);
  for (const p of (Array.isArray(peers?.peers) ? peers.peers : [])) {
    if (!benchPeerEligible(p)) continue;
    const id = peerNodeId(p);
    if (!live.has(id)) live.set(id, p);
  }
  return live;
}

function benchPeerStatus(live, id) {
  const peer = live.get(id);
  if (peer === null) return sup;
  if (!peer) return null;
  const embedded = peer.probe.supervisor;
  if (peerSupervisorMatches(peer, embedded)) return embedded;
  return cluster.keyed ? null : peerInfoByEndpoint.get(peerSupervisorKey(peer)) || null;
}

function benchEndpoint(peer) {
  return { host: peer.route?.addr || peer.ip || peer.host, port: peer.port };
}

function benchPlanIsLive(answer, plan, live) {
  return plan.mode === 'single' ? !answer.leader || live.has(answer.leader)
    : plan.nodes.every((n) => live.has(n.id));
}

function benchCurrentPlan(running, active) {
  const row = selectedRow();
  const blend = ui.blend || null;
  const tests = benchTestsChosen(row);
  const ctx = benchLaunchContext(row, tests);
  const cached = planAnswer('bench', { ctx, sessions: benchSessions(tests) });
  const shaped = planOf(cached);
  const live = benchLivePeers();
  const answer = shaped && benchPlanIsLive(cached, shaped, live) ? cached : null;
  const plan = answer ? shaped : emptyPlan();
  const offered = answer ? plan.nodes : planNodes().filter((n) => live.has(n.id));
  if (!answer && row) {
    const included = new Set(offered.map((n) => n.id));
    plan.pending = true;
    plan.leftOut = new Set(topoClusterIds().filter((id) => !included.has(id)));
  }
  const lead = answer ? offered.find((n) => n.id === answer.leader) || null : null;
  const nodes = plan.mode === 'single' ? (lead ? [lead] : []) : offered;
  const machines = nodes.map((n) => ({
    nodeId: n.id,
    name: n.self ? nodeLabel(selfId()) : (n.name || nodeLabel(n.id)),
    ...(n.self ? { host: null, port: null } : benchEndpoint(live.get(n.id))),
    self: !!n.self,
  }));
  return { answer, plan, row, blend, tests, ctx, lead, machines, live, running, active };
}

function benchPlanRefusal(answer, plan) {
  return answer.refusalSized || plan.issues.find((issue) => topoPlanError(issue))?.text || '';
}

function benchHeldMachine(machines, live) {
  for (const machine of machines) {
    const payload = benchPeerStatus(live, machine.nodeId);
    if (payload && payload.loadHeldUntil * 1000 > Date.now()) {
      const until = new Date(payload.loadHeldUntil * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
      return { machine, by: payload.loadHeldBy || 'a queue job', until };
    }
  }
  return null;
}

function benchRefusal(prepared, live = prepared.live) {
  const { row, answer, plan, lead, machines, tests } = prepared;
  if (!row) return 'Select a model to benchmark.';
  if (row.unregistered) return 'Add this model to the registry before benchmarking it.';
  if (!(registry && registry.canControl)) return 'This supervisor is read-only, so it cannot run a benchmark.';
  const running = benchBlocking(machines, live);
  if (running) {
    return 'A benchmark is running on ' + running.name + '. The next one starts when it ends.';
  }
  const held = benchHeldMachine(machines, live);
  if (held) {
    return (held.machine.self ? 'This machine' : held.machine.name) + ' is reserved by ' + held.by
      + ' until ' + held.until + '. A benchmark can run there when that job ends.';
  }
  const serving = machines.filter((m) => runUp(benchPeerStatus(live, m.nodeId)?.instance));
  if (serving.length) {
    const first = benchPeerStatus(live, serving[0].nodeId).instance;
    return 'A benchmark needs every machine in it idle. '
      + (serving.length > 1
        ? serving.map((m, i) => (m.self ? (i ? 'this machine' : 'This machine') : m.name))
          .join(', ').replace(/, ([^,]*)$/, ' and $1') + ' are serving models.'
        : (serving[0].self ? 'This machine' : serving[0].name) + ' is serving '
          + ((first && first.modelId) || 'a model') + '.');
  }
  if (!answer) return 'Waiting for the benchmark plan.';
  const refusal = benchPlanRefusal(answer, plan);
  if (refusal) return refusal;
  const short = benchCrowdShort(answer, tests);
  if (short) {
    return short.n + ' concurrent requests need ' + short.n + ' batched sessions, and the plan fits '
      + short.fit + ' ' + short.where + '.';
  }
  if (!answer.body || !lead) return 'This plan cannot be spread across these machines.';
  const local = machines.some((m) => m.self);
  if (local && selfPull && selfPull.active) {
    return 'A benchmark needs this machine idle. It is receiving '
      + (selfPull.app ? 'an update.' : 'a model.');
  }
  if (local && selfPull && selfPull.staged) return 'A benchmark needs this machine idle. It is installing an update.';
  if (local && dl && dl.active) return 'A benchmark needs this machine idle. It is downloading a model.';
  if (!tests.performance && !tests.intelligence) return 'Choose a prompt length or a question set to run.';
  return '';
}

function benchPlanSnapshot({ plan, lead, ctx, machines }) {
  return {
    strategy: plan.mode,
    leader: lead ? (lead.self ? nodeLabel(selfId()) : (lead.name || nodeLabel(lead.id))) : null,
    context: ctx,
    layers: plan.blocks || null,
    modelBytes: plan.bytes || null,
    machines: machines.map((m) => {
      const entry = plan.per.get(m.nodeId) || null;
      const role = topoRoleFor(topoMachine(m.nodeId), entry, plan);
      return {
        nodeId: m.nodeId, name: m.name, leads: !!(lead && lead.id === m.nodeId),
        role: role.main || null, detail: role.sub || null,
        layers: (entry && entry.layers) || null,
        experts: entry && entry.experts != null ? entry.experts : null,
        expertTotal: entry && entry.expertTotal != null ? entry.expertTotal : null,
        weightsBytes: (entry && entry.weights) || null,
      };
    }),
  };
}

async function doBenchRun(prepared) {
  if (benchBusy) return;
  const live = benchLivePeers();
  if (prepared.answer && !benchPlanIsLive(prepared.answer, prepared.plan, live)) {
    renderBench();
    return;
  }
  const why = benchRefusal(prepared, live);
  if (why) { setActionError(why); return; }
  const { plan, row, blend, answer, lead, tests } = prepared;
  const machines = prepared.machines.map((m) => m.self ? m
    : { ...m, ...benchEndpoint(live.get(m.nodeId)) });
  const leader = machines.find((m) => m.nodeId === lead.id);
  const benchSender = answer.weightsSender || null;
  const senderPeer = benchSender && live.get(benchSender.id);
  const senderAt = senderPeer ? benchEndpoint(senderPeer) : benchSender;
  const launch = Object.assign({ modelId: row.id }, answer.body);
  if (launch.workers) {
    launch.workers = launch.workers.map((worker) => {
      const peer = live.get(worker.node);
      return peer ? { ...worker, ...benchEndpoint(peer) } : worker;
    });
  }
  if (senderAt) Object.assign(launch, { viaHost: senderAt.host, viaPort: senderAt.port });
  const body = {
    modelId: row.id,
    strategy: plan.mode,
    blend,
    launch,
    leader,
    machines,
    plan: benchPlanSnapshot(prepared),
    performance: tests.performance,
    intelligence: tests.intelligence,
  };
  benchBusy = 'run';
  setActionError(null);
  renderBench();
  try {
    const path = leader.self ? 'bench' : 'bench?node=' + encodeURIComponent(leader.nodeId);
    await postJSON(path, body);
    benchReport = null;
    benchWasActive = true;
    const brief = {
      id: null, modelId: row.id,
      machineIds: machines.map((m) => m.nodeId),
      machines: machines.map((m) => m.name),
    };
    const at = { self: !!leader.self, id: leader.nodeId, name: leader.name, host: leader.host, port: leader.port, brief };
    benchActiveNodes.add(leader.nodeId);
    benchLiveByNode.set(leader.nodeId, { status: null, brief, at, atTime: Date.now() });
    if (ui.leaderPicked || benchActivities(live).length > 0) setLeader(leader.nodeId, true);
    await refreshControlPlane();
  } catch (e) {
    setActionError(e.message);
  } finally {
    benchBusy = null;
    await benchTick();
  }
}

async function doBenchStop() {
  const where = benchRunning();
  if (!where) return;
  benchBusy = 'stop';
  setActionError(null);
  renderBench();
  try {
    if (where.self) await postJSON('bench', undefined, 'DELETE');
    else {
      await within(postJSON('cluster/bench', { host: where.host, port: where.port, action: 'stop' }),
                   15000, where.name + ' did not answer');
    }
  } catch (e) {
    setActionError(e.message);
  } finally {
    benchBusy = null;
    await benchTick();
  }
}

async function doBenchRemove(result) {
  benchBusy = 'remove';
  benchConfirm = null;
  setActionError(null);
  renderBench();
  try {
    if (!result.ranOnNode || result.ranOnNode === selfId()) {
      await postJSON('bench/results/' + encodeURIComponent(result.id), undefined, 'DELETE');
    } else {
      const n = clusterNodes().find((x) => x.id === result.ranOnNode);
      if (!n) throw new Error((result.ranOn || 'The machine that ran it') + ' is not answering');
      await postJSON('cluster/bench', { host: peerAddress(n.id) || n.host, port: n.port,
                                        action: 'remove', id: result.id });
    }
    if (benchReport && benchReport.ids.includes(result.id)) benchReport = null;
    ui.benchCompare = ui.benchCompare.filter((id) => id !== result.id);
    benchResultsAt = 0;
  } catch (e) {
    setActionError(e.message);
  } finally {
    benchBusy = null;
    await benchTick();
  }
}

function benchFetchResult(summary) {
  const remote = summary.ranOnNode && summary.ranOnNode !== selfId();
  return getJSON(MOCK ? 'bench-result.json?id=' + encodeURIComponent(summary.id)
    : 'bench/results/' + encodeURIComponent(summary.id)
      + (remote ? '?node=' + encodeURIComponent(summary.ranOnNode) : ''));
}

async function benchOpenReport(ids) {
  benchReport = { ids: ids.slice(0, 2), data: {}, error: null, showAll: false };
  $('bench-report').scrollTop = 0;
  benchConfirm = null;
  renderBench();
  for (const id of benchReport.ids) {
    const summary = (benchResults || []).find((r) => r.id === id);
    if (!summary) continue;
    try {
      const data = await benchFetchResult(summary);
      if (benchReport && benchReport.ids.includes(id)) benchReport.data[id] = data;
    } catch (e) {
      if (benchReport) benchReport.error = e.message;
    }
  }
  renderBench();
}

async function benchTick() {
  if (benchTicking) return;
  const live = isSupervisor(sup) ? benchLivePeers() : new Map();
  const activeRuns = isSupervisor(sup) ? benchActivities(live) : [];
  const running = isSupervisor(sup) ? benchRunning() : null;
  if (ui.tab !== 'bench' && !activeRuns.length && !benchWasActive) return;
  benchTicking = true;
  try {
    if (!benchSets && isSupervisor(sup)) {
      benchSets = await getJSON(MOCK ? 'bench-sets.json' : 'bench/sets').catch(() => null);
    }
    const targets = new Map();
    for (const r of activeRuns) targets.set(r.id, r);
    for (const id of [...benchActiveNodes]) {
      if (!targets.has(id)) {
        const prev = benchLiveByNode.get(id);
        if (prev && prev.at) targets.set(id, prev.at);
        else benchActiveNodes.delete(id);
      }
    }
    if (!targets.size && benchWasActive && benchLive && benchLive.at) {
      targets.set(benchLive.at.id, benchLive.at);
    }
    let anyActive = false;
    for (const [id, at] of targets) {
      const isRun = activeRuns.some((r) => r.id === id);
      const isLiveRun = activeRuns.some((r) => r.id === id && !r.optimistic);
      if (ui.tab !== 'bench' && isLiveRun && benchActiveNodes.has(id)) {
        anyActive = true;
        continue;
      }
      const path = at.self ? (MOCK ? 'bench.json' : 'bench') : 'bench?node=' + encodeURIComponent(at.id);
      const status = await getJSON(path).catch(() => null);
      const still = !!(status && status.active) || (!status && isRun);
      const prev = benchLiveByNode.get(id);
      const nextStatus = status || (prev && prev.status) || null;
      const nextBrief = (at && at.brief) || (prev && prev.brief) || null;
      benchLiveByNode.set(id, { status: nextStatus, brief: nextBrief, at, atTime: Date.now() });
      if (!running || running.id === id) benchLive = { status: nextStatus, at };
      if (benchActiveNodes.has(id) && !still) {
        benchActiveNodes.delete(id);
        benchResultsAt = 0;
      } else if (still) {
        benchActiveNodes.add(id);
        anyActive = true;
      }
    }
    if (benchWasActive && !anyActive) benchResultsAt = 0;
    benchWasActive = anyActive;
    if (ui.tab === 'bench' && isSupervisor(sup)
        && (!benchResultsAt || Date.now() - benchResultsAt > (benchUploading() ? 3000 : 30000))) {
      await loadBenchResults();
    }
  } finally {
    benchTicking = false;
    if (ui.tab === 'bench') renderBench();
  }
}

async function loadBenchResults() {
  const r = await getJSON(MOCK ? 'bench-results.json' : 'bench/results?all=1').catch(() => null);
  if (!r || !Array.isArray(r.results)) return;
  const seen = new Set();
  benchResults = r.results.filter((x) => x && x.id && !seen.has(x.id) && seen.add(x.id))
    .sort((a, b) => (b.startedAt || 0) - (a.startedAt || 0));
  benchResultsAt = Date.now();
  ui.benchCompare = ui.benchCompare.filter((id) => benchResults.some((x) => x.id === id));
}

function fmtTokens(n) {
  if (n >= 1024 && n % 1024 === 0) return (n / 1024) + 'k';
  if (n >= 1000 && n % 1000 === 0) return (n / 1000) + 'k';
  return fmtInt(n);
}

function fmtRate(v) {
  const n = measured(v);
  return n === null ? '' : fmtDec(n, n >= 100 ? 0 : 1) + ' tok/s';
}

function fmtSeconds(v) {
  const n = measured(v);
  if (n === null) return '';
  return n < 1 ? fmtInt(n * 1000) + ' ms' : fmtDec(n, n < 10 ? 2 : 1) + ' s';
}

function fmtAxis(v) {
  if (v >= 1000) return fmtDec(v / 1000, v % 1000 === 0 ? 0 : 1) + 'k';
  return fmtInt(v);
}

function benchConcurrentOf(s) {
  let max = 1;
  for (const p of (s && s.performance) || []) {
    const n = measured(p && p.requests);
    if (n !== null && n > max) max = n;
  }
  return max;
}

function benchSetupWords(s) {
  const n = (s.machines || []).length;
  const conc = benchConcurrentOf(s);
  const mode = s.strategy === 'single' ? 'Single'
    : s.strategy === 'pipeline' ? 'Pipeline' : s.strategy === 'tensor' ? 'Tensor'
      : s.strategy === 'helper' ? 'Co-Prefill' : s.strategy;
  return [mode, n > 1 ? n + ' machines' : null,
          s.leader ? s.leader + (n > 1 ? ' leads' : '') : null,
          conc > 1 ? fmtInt(conc) + ' concurrent' : null].filter(Boolean).join(' · ');
}

function benchSetupShort(s) {
  const n = (s.machines || []).length;
  const conc = benchConcurrentOf(s);
  const mode = benchSetupWords({ strategy: s.strategy, machines: [] });
  const base = n > 1 ? mode + ' on ' + n + ' Macs' : (s.leader ? mode + ' on ' + s.leader : mode);
  return conc > 1 ? base + ' · ' + fmtInt(conc) + ' concurrent' : base;
}

function benchModelInfo(r) {
  const id = String((r && r.modelId) || '');
  const blend = r && r.blend && r.blend !== 'null' ? String(r.blend) : '';
  const row = id ? (modelRows().find((m) => m.id === id) || findEntry(id)) : null;
  const item = row ? catalogItemForModel(row) : catalogItemForId(id);
  const tier = (item && tierForPackage(item))
    || (row && tierForModel(row))
    || (id && PACKAGE_TIERS[id] ? TIER_META[PACKAGE_TIERS[id]] : null);
  const rawTitle = (row && row.title) ? String(row.title).trim() : '';
  const pkgName = (item && item.packageName) ? String(item.packageName).trim() : '';
  const baseNameText = tier
    ? ((rawTitle ? cleanCatalogTitle(rawTitle, item) : '') || pkgName || (row && modelLabel(row)) || (id ? modelOwnName(id) : ''))
    : (rawTitle || id || (row && modelLabel(row)) || '');
  const name = blend || baseNameText;
  const quant = (item && item.quant) || '';
  const file = (item && item.path) ? baseName(item.path) : (row ? rowFile(row) : '');
  const full = tier
    ? (blend ? blend + ' (' + baseNameText + ' \u00b7 ' + tier.name + ')' : baseNameText + ' \u00b7 ' + tier.name)
    : (blend ? blend + ' (' + baseNameText + ')' : baseNameText);
  return { id, blend, row, item, tier, baseName: baseNameText, name, quant, file, full };
}

function benchTierMarkEl(info) {
  const key = info && info.tier ? info.tier.key : 'local';
  const box = el('span', 'bench-tier-mark');
  box.dataset.tier = key;
  box.append(tierIconSvg(key));
  box.title = info && info.tier
    ? info.tier.name + ' \u00b7 ' + info.tier.sub + (info.quant ? ' (' + info.quant + ')' : '')
    : 'Local model';
  return box;
}

function benchTierTagEl(info) {
  const key = info && info.tier ? info.tier.key : 'local';
  const tag = el('span', 'bench-tier-tag');
  tag.dataset.tier = key;
  tag.append(tierIconSvg(key), el('span', null, info && info.tier ? info.tier.name : 'Local'));
  tag.title = info && info.tier
    ? info.tier.name + ' \u00b7 ' + info.tier.sub + (info.quant ? ' (' + info.quant + ')' : '')
    : 'Local model';
  return tag;
}

function benchQuantFooter(runs) {
  const infos = runs.map((r) => benchModelInfo(r.summary));
  const multiModel = new Set(infos.map((x) => x.baseName)).size > 1;
  const parts = [];
  const seen = new Set();
  for (const info of infos) {
    let text = '';
    if (info.tier) {
      const head = (multiModel ? info.baseName + ' ' : '') + info.tier.name;
      const spec = info.quant
        ? info.quant + (info.file ? ' (' + info.file + ')' : '')
        : (info.file || info.id);
      text = spec ? head + ' = ' + spec : head;
    } else if (info.id || info.file) {
      text = 'Local = ' + (info.file || info.id);
    }
    if (text && !seen.has(text)) {
      seen.add(text);
      parts.push(text);
    }
  }
  return parts.length ? 'Quantization: ' + parts.join(' \u00b7 ') : '';
}

function benchRunLabels(runs) {
  const setups = runs.map((r) => benchSetupWords(r.summary));
  if (runs.length !== 2) return setups;
  const names = runs.map((r) => benchModelInfo(r.summary).full);
  if (setups[0] !== setups[1]) {
    return names[0] !== names[1] ? runs.map((r, i) => names[i] + ' \u00b7 ' + setups[i]) : setups;
  }
  if (names[0] !== names[1]) return names;
  const builds = runs.map((r) => benchBuilds(r.data || r.summary).join(', '));
  const when = runs.map((r) => fmtSecSince(r.summary.startedAt));
  return builds[0] && builds[1] && builds[0] !== builds[1]
    ? runs.map((r, i) => 'build ' + builds[i] + ' \u00b7 ' + when[i]) : when;
}

function benchRunWords(r) {
  return r.label || benchSetupWords(r.summary);
}

function benchSetupDetail(s) {
  const names = s.machines || [];
  if (names.length < 2) return names.join(', ');
  const rest = names.filter((nm) => nm !== s.leader);
  return s.leader ? s.leader + ' led, with ' + rest.join(', ') : names.join(', ');
}

function benchMachinesSummary(r) {
  const s = (r && r.summary) || {};
  const ms = ((r && r.data && Array.isArray(r.data.machines)) ? r.data.machines : [])
    .slice()
    .sort((a, b) => (b.leads ? 1 : 0) - (a.leads ? 1 : 0));
  if (ms.length) {
    return ms.map((m) => {
      const who = m.name || (m.node && m.node.friendlyName) || m.nodeId || '';
      const spec = [
        (m.node || {}).chipId,
        measured(m.memoryPhysicalBytes) !== null ? fmtBytes(m.memoryPhysicalBytes) : null,
      ].filter(Boolean).join(', ');
      return who && spec ? who + ' (' + spec + ')' : (who || spec);
    }).filter(Boolean);
  }
  const names = Array.isArray(s.machines) ? s.machines.slice() : [];
  if (s.leader && names.includes(s.leader)) {
    names.sort((a, b) => (a === s.leader ? -1 : b === s.leader ? 1 : 0));
  }
  return names.length ? names : (s.leader ? [s.leader] : []);
}

function benchModelName(r) {
  return benchModelInfo(r).full;
}

function benchStatusWord(status) {
  return status === 'done' ? 'Done' : status === 'stopped' ? 'Stopped' : status === 'failed' ? 'Failed' : status;
}

function benchSetCut(i, status) {
  const of = measured(i && i.of);
  return of !== null ? i.asked < of : status !== 'done';
}
function benchNllText(i) {
  return measured(i.meanNll) === null || measured(i.standardError) === null ? ''
    : fmtDec(i.meanNll, 4) + ' \u00b1 ' + fmtDec(i.standardError, 4);
}

function benchScoreText(i, status) {
  if (!i || !i.asked) return '';
  if (benchIsScore(i)) {
    return benchSetCut(i, status) ? fmtInt(i.asked) + ' of ' + fmtInt(i.of) + ' cases scored' : benchNllText(i);
  }
  if (benchSetCut(i, status)) {
    return fmtInt(i.correct) + ' of ' + fmtInt(i.asked) + ' right'
      + (measured(i.of) !== null ? ', ' + fmtInt(i.asked) + ' of ' + fmtInt(i.of) + ' asked' : '');
  }
  return fmtDec((100 * i.correct) / i.asked, 0) + '%';
}

const BENCH_TEXT_WORD = { prose: 'Prose', code: 'Code' };

function benchTextOf(p) {
  return (p && p.text) || 'prose';
}

function benchHasCode(perf) {
  return (perf || []).some((p) => p && p.text === 'code');
}

function benchCodeAt(perf, p) {
  return p ? (perf || []).find((r) => r && r.text === 'code' && r.target === p.target
    && (r.trial || 1) === (p.trial || 1)) || null : null;
}

function benchPairLine(kind, value, tail) {
  const line = el('div', 'bench-text-line');
  line.append(el('span', 'bench-dot is-' + kind), document.createTextNode(value + (tail ? ' ' : '')));
  if (tail) line.append(el('span', 'dim', tail));
  return line;
}

function benchHeadline(perf, text) {
  const rows = (perf || []).filter((p) => p && p.target && (!text || benchTextOf(p) === text));
  const best = rows.filter((p) => measured(p.tokensPerSecond) !== null)
    .sort((a, b) => b.tokensPerSecond - a.tokensPerSecond)[0] || null;
  const byLen = rows.slice().sort((a, b) => a.target - b.target);
  const longest = byLen.filter((p) => measured(p.prefillTokensPerSecond) !== null).pop() || null;
  const shortest = byLen.find((p) => measured(p.ttftSeconds) !== null) || null;
  return { best, longest, shortest };
}

function benchTable(head, rows, cls) {
  const text = (c) => (c && typeof c === 'object' && !(c instanceof Node) ? c.text : c);
  const keep = head.map((_, i) => i === 0 || rows.some((r) => {
    const t = text(r[i]);
    return t instanceof Node || (t !== '' && t != null);
  }));
  head = head.filter((_, i) => keep[i]);
  rows = rows.map((r) => r.filter((_, i) => keep[i]));
  const table = el('table', 'table wide' + (cls ? ' ' + cls : ''));
  const thead = el('thead');
  const tr = el('tr');
  for (const h of head) {
    const th = el('th', null, h);
    th.scope = 'col';
    tr.append(th);
  }
  thead.append(tr);
  const tbody = el('tbody');
  for (const r of rows) {
    const row = el('tr');
    for (const c of r) {
      const td = el('td', c && c.cls ? c.cls : null);
      const t = text(c);
      if (c && c.node) td.append(c.node);
      if (t instanceof Node) td.append(t);
      else if (t !== null && t !== undefined) td.append(document.createTextNode(String(t)));
      row.append(td);
    }
    tbody.append(row);
  }
  table.append(thead, tbody);
  const wrap = el('div', 'table-wrap');
  wrap.append(table);
  return wrap;
}

function benchRingIcon(kind) {
  const svg = svgEl('svg', { class: 'bm-icon', viewBox: '0 0 14 14', 'aria-hidden': 'true' });
  svg.append(svgEl('circle', { class: 'bm-ring is-' + kind, cx: 7, cy: 7, r: 5.2 }));
  return svg;
}

function benchBarsSvg(groups, unit, kinds) {
  const W = 420, H = 186, L = 40, R = 412, T = 22, B = 146;
  const vals = [];
  for (const g of groups) for (const v of g.values) if (measured(v) !== null) vals.push(v);
  const max = niceCeil(Math.max(1, ...vals) * 1.08);
  const series = Math.max(1, ...groups.map((g) => g.values.length));
  const svg = svgEl('svg', {
    class: 'bench-chart', viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'aria-label': groups.map((g) => g.label + ': ' + g.values.map((v) => (measured(v) === null
      ? 'not measured' : fmtDec(v, v >= 100 ? 0 : 1) + ' ' + unit)).join(' and ')).join('; '),
  });
  for (const f of [1, 0.5, 0]) {
    const yy = B - (B - T) * f;
    svg.append(svgEl('line', { class: 'bc-grid', x1: L, y1: yy, x2: R, y2: yy }));
    svg.append(svgEl('text', { class: 'bc-axis', x: L - 6, y: yy + 3.5, 'text-anchor': 'end' }, fmtAxis(max * f)));
  }
  const slot = (R - L) / Math.max(1, groups.length);
  const bw = Math.min(36, (slot - 24) / series);
  groups.forEach((g, gi) => {
    const mid = L + slot * (gi + 0.5);
    g.values.forEach((v, si) => {
      if (measured(v) === null) return;
      const x0 = mid - (series * bw + (series - 1) * 6) / 2 + si * (bw + 6);
      const h = (B - T) * (v / max);
      svg.append(svgEl('rect', { class: 'bc-bar is-' + ((kinds || ['a', 'b'])[si] || 'b'), x: x0, y: B - h, width: bw,
                                 height: h, rx: 3 }));
      svg.append(svgEl('text', { class: 'bc-value', x: x0 + bw / 2, y: B - h - 6, 'text-anchor': 'middle' },
        fmtDec(v, unit === 's' ? 2 : v >= 100 ? 0 : 1)));
    });
    svg.append(svgEl('text', { class: 'bc-axis', x: mid, y: B + 18, 'text-anchor': 'middle' }, g.label));
  });
  return svg;
}

const BENCH_PRESETS = [
  { id: 'speed', label: 'Speed only', lengths: [1024, 4096, 16384, 65536, 131072, 262144], sets: {} },
  { id: 'quick', label: 'Quick', lengths: [1024, 4096], sets: { mmlu: 25, gsm8k: 25 } },
  { id: 'standard', label: 'Standard', lengths: [1024, 4096, 16384],
    sets: { mmlu: 100, arc: 100, gsm8k: 100 } },
  { id: 'thorough', label: 'Thorough', lengths: [1024, 4096, 16384, 65536, 131072, 262144], sets: 'all' },
];

function benchPresetTests(p) {
  const sets = {};
  for (const s of benchSetsOffered()) {
    if (benchIsScore(s)) continue;
    if (p.sets === 'all') sets[s.id] = -1;
    else if (p.sets[s.id]) sets[s.id] = p.sets[s.id];
  }
  return { lengths: benchLengths(p.lengths), sets };
}

function benchPresetOn(p) {
  const want = benchPresetTests(p);
  const t = ui.benchTests;
  const have = benchLengths(t.lengths).sort((a, b) => a - b);
  if (JSON.stringify(have) !== JSON.stringify(want.lengths)) return false;
  const ids = benchSetsOffered().map((s) => s.id);
  return ids.every((id) => (t.sets[id] || 0) === (want.sets[id] || 0));
}

function benchTestsWords(tests) {
  const t = tests || benchTestsChosen();
  const bits = [];
  if (t.performance) {
    const n = t.performance.promptLengths.length * (t.performance.repeats || 1);
    bits.push(n + (n === 1 ? ' prompt' : ' prompts'));
  }
  if (t.intelligence) {
    const byId = benchSetsById();
    let questions = 0, cases = 0;
    for (const [id, n] of Object.entries(t.intelligence.sets)) {
      if (benchIsScore(byId.get(id))) cases += n;
      else questions += n;
    }
    if (questions) bits.push(fmtInt(questions) + (questions === 1 ? ' question' : ' questions'));
    if (cases) bits.push(fmtInt(cases) + (cases === 1 ? ' case' : ' cases'));
  }
  return bits.join(' · ');
}

function benchPresetWords(p) {
  const t = benchPresetTests(p);
  const prompts = t.lengths.length + (t.lengths.length === 1 ? ' prompt' : ' prompts');
  if (p.sets === 'all') return prompts + ' · every question';
  let q = 0;
  for (const s of benchSetsOffered()) if (t.sets[s.id]) q += Math.min(t.sets[s.id], s.questions);
  return q ? prompts + ' · ' + fmtInt(q) + ' questions' : prompts + ' · no questions';
}

function benchLendCluster() {
  const panel = $('topo-main');
  const here = ui.tab === 'bench';
  const slot = here ? $('bench-cluster-slot') : $('topo-layout');
  if (!panel || !slot || panel.parentNode === slot) return;
  if (here) slot.append(panel);
  else slot.prepend(panel);
}

function benchLatestForSetup({ row, blend, plan, lead, machines }) {
  const list = benchResults || [];
  if (!list.length || !row) return null;
  const leadName = lead ? (lead.self ? nodeLabel(selfId()) : (lead.name || nodeLabel(lead.id))) : null;
  const names = machines.map((m) => m.name)
    .sort().join('|');
  return list.find((r) => r.modelId === row.id
    && ((r.blend && r.blend !== 'null') || '') === (blend || '')
    && r.strategy === plan.mode
    && (!r.leader || !leadName || r.leader === leadName)
    && (!r.plan || !Array.isArray(r.plan.machines) || !r.plan.machines.length
      || r.plan.machines.map((x) => x.name).sort().join('|') === names)) || null;
}

function renderBenchSwitch(running, prepared) {
  const box = $('bench-switch');
  if (!box) return;
  const active = benchActivities(prepared.live);
  const free = freeNodes().sort((a, b) => (b.memFree || 0) - (a.memFree || 0));
  const show = active.length > 1 || (active.length === 1 && (free.length > 0 || !running
    || (ui.node && !benchOnMachine(active[0], ui.node, prepared.live))));
  box.hidden = !show;
  clear(box);
  if (!show) return;
  for (const run of active) {
    const on = !!(running && running.id === run.id);
    const b = el('button', 'bench-switch-btn' + (on ? ' is-on' : ''));
    b.type = 'button';
    b.dataset.benchNode = run.id;
    b.setAttribute('aria-pressed', String(on));
    const dot = el('span', 'bench-switch-dot');
    dot.setAttribute('aria-hidden', 'true');
    const who = run.self ? nodeLabel(selfId()) : run.name;
    const model = run.brief && run.brief.modelId
      ? benchModelInfo({ modelId: run.brief.modelId }).full : null;
    b.append(dot, el('span', null, who));
    if (model) b.append(el('span', 'bench-switch-sub', '\u00b7 ' + model));
    b.addEventListener('click', () => {
      setLeader(run.id, true);
      renderAll();
      benchTick();
    });
    box.append(b);
  }
  if (free.length > 0) {
    const on = !running;
    const label = free.length === 1
      ? '+ Run on ' + (free[0].self ? nodeLabel(selfId()) : (free[0].name || nodeLabel(free[0].id)))
      : '+ Benchmark another Mac';
    const b = el('button', 'bench-switch-btn' + (on ? ' is-on' : ''));
    b.type = 'button';
    b.dataset.benchNew = '1';
    b.setAttribute('aria-pressed', String(on));
    b.textContent = label;
    b.addEventListener('click', () => {
      const target = free.find((n) => n.id === ui.node) || free[0];
      setLeader(target.id, true);
      renderAll();
    });
    box.append(b);
  }
}

function renderBench() {
  benchSetupSave();
  const view = $('view-bench');
  if (!view || ui.tab !== 'bench') return;
  const home = $('bench-home');
  const savedHomeTop = home ? home.scrollTop : 0;
  const savedHomeLeft = home ? home.scrollLeft : 0;
  const reportOpen = !!benchReport;
  home.hidden = reportOpen;
  $('bench-report').hidden = !reportOpen;
  const running = benchRunning();
  const status = benchViewStatus(running);
  const active = !!running;
  if (reportOpen) { renderBenchReport(); return; }
  const prepared = benchCurrentPlan(running, active);
  renderBenchSwitch(running, prepared);
  renderTopology(prepared);
  renderBenchBar(active, status, prepared);
  const tests = (status && status.tests) || {};
  const editing = !active && !!ui.benchEditing;
  const latest = benchLatestForSetup(prepared) || (benchResults || [])[0] || null;
  $('bench-latest-open').onclick = latest ? () => benchOpenReport([latest.id]) : null;
  $('bench-tests').hidden = active;
  $('bench-progress').hidden = !active;
  $('bench-answers').hidden = !active || !tests.intelligence;
  $('bench-live-perf').hidden = !active || !tests.performance;
  $('bench-latest').hidden = active || editing || !latest;
  if (active) {
    renderBenchLive(status);
  } else {
    renderBenchTests(editing);
    if (latest && !editing) renderBenchLatest(latest);
  }
  renderBenchHistory();
  if (home) {
    if (home.scrollTop !== savedHomeTop) home.scrollTop = savedHomeTop;
    if (home.scrollLeft !== savedHomeLeft) home.scrollLeft = savedHomeLeft;
  }
}

function benchBarState({ row, answer, plan, lead, machines, tests, live }) {
  const wait = (head, detail) => ({ kind: 'warn', mark: '●', head, detail });
  const no = (head, detail, link) => ({ kind: 'err', mark: '✕', head, detail, link });
  if (!row) return no('Choose a model', 'from the picker at the top');
  if (row.unregistered) return no('Not in the registry', 'add it before benchmarking it');
  if (!(registry && registry.canControl)) return no('Read-only', 'this supervisor cannot run a benchmark');
  const running = benchBlocking(machines, live);
  if (running) return wait('Waiting for a benchmark', 'running on ' + running.name);
  const held = benchHeldMachine(machines, live);
  if (held) {
    return wait('Waiting for ' + (held.machine.self ? 'this machine' : held.machine.name),
      'it is reserved by ' + held.by + ' until ' + held.until);
  }
  const serving = machines.filter((m) => runUp(benchPeerStatus(live, m.nodeId)?.instance));
  const nameOf = (m) => (m.self ? 'this machine' : m.name);
  if (serving.length === 1) {
    const inst = benchPeerStatus(live, serving[0].nodeId).instance;
    return wait('Waiting for ' + nameOf(serving[0]),
      'it is serving ' + ((inst && inst.modelId) || 'a model'));
  }
  if (serving.length > 1) {
    return wait('Waiting for ' + serving.length + ' machines',
      serving.map(nameOf).join(', ').replace(/, ([^,]*)$/, ' and $1') + ' are serving models');
  }
  if (!answer) return wait('Planning…', null);
  const refusal = benchPlanRefusal(answer, plan);
  if (refusal) return no('Can’t run this way', refusal);
  if (!answer.body || !lead) return no('Can’t run this way', 'the plan has no launch for this setup');
  const local = machines.some((m) => m.self);
  if (local && selfPull && (selfPull.active || selfPull.staged)) {
    return wait('Waiting for this machine', selfPull.staged ? 'it is installing an update'
      : 'it is receiving ' + (selfPull.app ? 'an update' : 'a model'));
  }
  if (local && dl && dl.active) return wait('Waiting for this machine', 'it is downloading a model');
  if (!tests.performance && !tests.intelligence) return no('No tests chosen', 'choose a prompt length or a question set');
  const short = benchCrowdShort(answer, tests);
  if (short) {
    return no('Too many concurrent', 'the plan fits ' + short.fit + ' batched session' + (short.fit === 1 ? '' : 's')
      + ' ' + short.where + ', not ' + short.n);
  }
  if (plan.issues.some((x) => x.level === 'warn' && x.size)) {
    return { kind: 'warn', mark: '!', head: 'May not fit', link: 'The figures, in the plan ↑' };
  }
  const last = benchViewStatus(null);
  if (last && !last.active && last.state && last.state !== 'running') {
    if (last.state === 'failed' || last.state === 'stopped') {
      return { kind: 'err', mark: '✕', again: true,
               head: last.state === 'failed' ? 'The last run failed' : 'The last run was stopped',
               detail: last.error || null };
    }
    const result = last.id && (benchResults || []).find((r) => r.id === last.id);
    if (result) {
      const at = result.finishedAt || result.startedAt;
      const same = row && result.modelId === row.id;
      const up = (result.upload && result.upload.state) ? result.upload : benchUploadOf(result.id);
      return { kind: 'ok', mark: '✓', head: 'Finished ' + fmtAgo(Date.now() / 1000 - at),
               detail: same ? null : benchModelInfo(result).full,
               link: 'Open the report', open: result.id, upload: up };
    }
  }
  const names = machines.map((m) => m.name);
  return { kind: 'ok', mark: '✓', head: 'Ready',
           detail: names.length === 1 ? names[0] + ' is idle'
             : names.length <= 3 ? names.join(', ').replace(/, ([^,]*)$/, ' and $1') + ' are idle'
               : 'all ' + names.length + ' machines are idle' };
}

function renderBenchBar(active, status, prepared) {
  const { plan, row, lead, machines, tests, running } = prepared;
  $('bench-runbar').hidden = !!benchReport;
  const sum = $('bench-runbar-sum');
  clear(sum);
  const item = (k, v) => {
    if (!v) return;
    const d = el('div', 'bench-runbar-item');
    d.append(el('span', 'bench-runbar-k', k), el('span', 'bench-runbar-v', v));
    sum.append(d);
  };
  const box = $('bench-runbar-status');
  const detail = $('bench-runbar-detail');
  const edge = $('bench-runbar-edge');
  const say = (st) => {
    box.className = 'bench-runbar-status' + (st ? ' is-' + st.kind : '');
    $('bench-runbar-head').textContent = st ? st.head : '';
    $('bench-runbar-mark').textContent = st ? st.mark : '';
    const up = st && st.upload && st.upload.state ? st.upload : null;
    const upBar = up && (up.state === 'published' || up.state === 'queued' || up.state === 'review')
      ? [up.state, up.state === 'published' && up.link ? up.link : ''] : null;
    const detailKey = JSON.stringify([st && st.detail || '', st && st.link || '', st && st.open || '', upBar]);
    if (detail.dataset.detailKey !== detailKey) {
      detail.dataset.detailKey = detailKey;
      clear(detail);
      if (st && st.detail) detail.append(document.createTextNode(st.detail));
      if (st && st.link) {
        if (st.detail) detail.append(' \u00b7 ');
        const a = el('button', 'bench-runbar-link', st.link);
        a.type = 'button';
        a.addEventListener('click', st.open ? () => benchOpenReport([st.open]) : () => {
          const planBox = $('topo-plan');
          if (planBox) planBox.scrollIntoView({ block: 'center', behavior: 'smooth' });
        });
        detail.append(a);
      }
      if (upBar) {
        if (detail.childNodes.length) detail.append(' \u00b7 ');
        if (upBar[0] === 'published' && upBar[1]) {
          const link = el('a', 'bench-runbar-link', 'Published');
          link.href = upBar[1];
          link.target = '_blank';
          link.rel = 'noopener';
          link.title = 'Open on Community Benchmarks';
          detail.append(link);
        } else if (upBar[0] === 'published') {
          detail.append(document.createTextNode('Published'));
        } else if (upBar[0] === 'queued') {
          detail.append(document.createTextNode('Uploading\u2026'));
        } else if (upBar[0] === 'review') {
          detail.append(document.createTextNode('In review'));
        }
      }
    }
  };
  const run = $('bench-run');
  const stop = $('bench-stop');
  run.hidden = active;
  stop.hidden = !active;
  run.onclick = active ? null : () => doBenchRun(prepared);
  if (active) {
    const brief = (running && running.brief) || status || {};
    const names = (status && status.machines) || brief.machines || [];
    item('Model', brief.modelId || (status && status.modelId));
    item('Runs on', status && status.strategy
      ? benchSetupShort({ strategy: status.strategy, machines: names, leader: status.leader }) : null);
    if (status && status.tests) item('Tests', benchTestsWords(status.tests));
    const done = status && status.total ? Math.min(1, (status.done || 0) / status.total) : null;
    const started = status && measured(status.startedAt);
    say({ kind: 'run', mark: '●', head: (status && status.step) || 'Starting',
          detail: [status && status.total ? fmtInt(status.done || 0) + ' of ' + fmtInt(status.total) + ' requests' : null,
                   started ? fmtDuration(Date.now() / 1000 - started) : null].filter(Boolean).join(' · ') || null });
    edge.hidden = done === null;
    edge.firstElementChild.style.transform = 'scaleX(' + (done === null ? 0 : done.toFixed(3)) + ')';
    actionFace(stop, benchBusy === 'stop' ? 'Stopping\u2026' : 'Stop');
    const stopLabel = benchBusy === 'stop' ? 'Stopping benchmark\u2026' : 'Stop benchmark';
    stop.setAttribute('aria-label', stopLabel);
    stop.title = stopLabel;
    stop.disabled = !!benchBusy || !(registry && registry.canControl);
    return;
  }
  edge.hidden = true;
  const leadName = lead ? (lead.self ? 'This Mac' : (lead.name || nodeLabel(lead.id))) : null;
  if (row) item('Model', modelLabelWithTier(row));
  item('Runs on', !row ? null : plan.mode === 'single' ? (leadName || 'One Mac')
    : (plan.mode === 'helper' ? 'Co-Prefill' : plan.mode === 'pipeline' ? 'Pipeline' : 'Tensor')
      + ' across ' + machines.length + ' Macs');
  item('Tests', benchTestsWords(tests));
  const why = benchRefusal(prepared);
  const st = benchBarState(prepared);
  say(st);
  run.textContent = benchBusy === 'run' ? 'Starting…' : (st.again ? 'Run again' : 'Run benchmark');
  run.disabled = !!why || !!benchBusy;
}

function benchAskChips() {
  const t = benchTestsChosen();
  const out = [];
  if (t.performance) for (const L of t.performance.promptLengths) out.push({ text: fmtTokens(L), mono: true });
  if (t.performance && t.performance.atOnce > 1) out.push({ text: t.performance.atOnce + ' concurrent' });
  const labels = benchSetsById();
  if (t.intelligence) {
    let asks = false;
    for (const [id, n] of Object.entries(t.intelligence.sets)) {
      const s = labels.get(id);
      if (!benchIsScore(s)) asks = true;
      out.push({ text: (s ? s.label : id) + ' ' + (s && n >= s.questions ? 'all' : fmtInt(n)) });
    }
    if (asks) out.push({ text: t.intelligence.thinking ? 'thinking on' : 'thinking off' });
  }
  return out;
}

function renderBenchTests(editing) {
  const t = ui.benchTests;
  const corpus = !!(benchSets && benchSets.corpus);
  const list = (benchSets && benchSets.sets) || [];
  const edit = $('bench-edit');
  edit.textContent = editing ? 'Done' : 'Customize';
  edit.setAttribute('aria-expanded', String(editing));
  edit.classList.toggle('is-on', editing);
  $('bench-editor').hidden = !editing;
  $('bench-tests-note').textContent = BENCH_PRESETS.some(benchPresetOn) ? '' : 'custom';
  const asks = $('bench-asks');
  clear(asks);
  if (!editing) {
    for (const c of benchAskChips()) asks.append(el('span', 'bench-ask' + (c.mono ? ' mono' : ''), c.text));
  }
  asks.hidden = editing || !asks.childNodes.length;
  const presets = $('bench-presets');
  clear(presets);
  for (const p of BENCH_PRESETS) {
    const on = benchPresetOn(p);
    const b = el('button', 'bench-preset' + (on ? ' is-on' : ''));
    b.type = 'button';
    b.dataset.preset = p.id;
    b.setAttribute('aria-pressed', String(on));
    b.append(el('b', null, p.label), el('span', null, benchPresetWords(p)));
    b.addEventListener('click', () => {
      const want = benchPresetTests(p);
      t.lengths = want.lengths.slice();
      t.sets = Object.assign({}, want.sets);
      benchTestsSave();
      ui.benchEditing = false;
      renderBench();
    });
    presets.append(b);
  }
  presets.hidden = !corpus || !list.length;

  $('bench-perf').hidden = !corpus;
  const lengths = $('bench-lengths');
  clear(lengths);
  for (const L of BENCH_LENGTHS) {
    if (!benchLengthFits(L)) continue;
    const on = t.lengths.indexOf(L) >= 0;
    const b = el('button', 'bench-chip', fmtTokens(L));
    b.type = 'button';
    b.dataset.length = String(L);
    b.setAttribute('aria-pressed', String(on));
    b.addEventListener('click', () => {
      const at = t.lengths.indexOf(L);
      if (at >= 0) t.lengths.splice(at, 1); else t.lengths.push(L);
      benchTestsSave();
      renderBench();
    });
    lengths.append(b);
  }
  const gen = $('bench-gen');
  if (!gen.options.length) {
    for (const g of BENCH_GENS) gen.append(new Option(String(g), String(g)));
    for (const r of BENCH_REPEATS) $('bench-repeats').append(new Option(String(r), String(r)));
    for (const n of BENCH_AT_ONCE) $('bench-at-once').append(new Option(String(n), String(n)));
  }
  gen.value = String(t.gen);
  $('bench-repeats').value = String(t.repeats);
  $('bench-at-once').value = String(benchAtOnce());

  const offered = benchSetsOffered();
  const questions = offered.filter((s) => !benchIsScore(s));
  const scored = offered.filter(benchIsScore);
  $('bench-intel').hidden = !questions.length;
  $('bench-scoring').hidden = !scored.length;
  $('bench-thinking-row').hidden = !questions.length;
  benchSetRows($('bench-sets'), questions);
  benchSetRows($('bench-score-sets'), scored);
  $('bench-thinking').checked = !!t.thinking;
}

function benchSetRows(holder, list) {
  const t = ui.benchTests;
  const key = list.map((s) => s.id).join(',');
  if (holder.dataset.built !== key) {
    clear(holder);
    for (const s of list) {
      const row = el('div', 'bench-set');
      row.dataset.set = s.id;
      const sw = el('label', 'switch bench-set-on');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.id = 'bench-set-on-' + s.id;
      box.setAttribute('aria-label', (benchIsScore(s) ? 'Score ' : 'Ask ') + s.label);
      box.addEventListener('change', () => {
        t.sets[s.id] = !box.checked ? 0 : benchIsScore(s) ? -1 : Math.min(100, s.questions);
        benchTestsSave();
        renderBench();
      });
      const track = el('span', 'switch-track');
      track.setAttribute('aria-hidden', 'true');
      sw.append(box, track);
      const name = el('label', 'bench-set-name', s.label);
      name.htmlFor = 'bench-set-' + s.id;
      const sel = document.createElement('select');
      sel.id = 'bench-set-' + s.id;
      sel.dataset.set = s.id;
      sel.append(new Option('Off', '0'));
      for (const c of BENCH_COUNTS) if (c < s.questions) sel.append(new Option(c + ' of ' + fmtInt(s.questions), String(c)));
      sel.append(new Option('All ' + fmtInt(s.questions), '-1'));
      sel.addEventListener('change', () => {
        t.sets[s.id] = parseInt(sel.value, 10) || 0;
        benchTestsSave();
        renderBench();
      });
      row.append(sw, name, sel);
      holder.append(row);
    }
    holder.dataset.built = key;
  }
  for (const row of holder.querySelectorAll('.bench-set')) {
    const id = row.dataset.set;
    const v = t.sets[id] || 0;
    const sel = row.querySelector('select');
    const want = v === -1 || [...sel.options].some((o) => o.value === String(v)) ? String(v) : '0';
    if (sel.value !== want) sel.value = want;
    row.querySelector('input').checked = !!v;
    row.classList.toggle('is-off', !v);
  }
}

function benchSteps(status) {
  const tests = (status && status.tests) || {};
  const perf = tests.performance || null;
  const intel = tests.intelligence || null;
  const rows = (status && status.performance) || [];
  const answers = (status && status.answers) || {};
  const doneSets = ((status && status.intelligence) || []).map((i) => i.set);
  const state = status ? status.state : 'starting';
  const loaded = state !== 'starting' && state !== 'loading';
  const steps = [];
  steps.push({ label: 'Load', count: loaded ? 'done' : '', frac: loaded ? 1 : 0, now: !loaded });
  const warmed = rows.length > 0 || Object.keys(answers).length > 0
    || (loaded && !/Warming/.test((status && status.step) || ''));
  if (perf) {
    steps.push({ label: 'Warm-up', count: warmed ? 'done' : '', frac: warmed ? 1 : 0, now: loaded && !warmed });
    const waves = perf.promptLengths.length * (perf.repeats || 1) * ((perf.texts && perf.texts.length) || 1);
    const atOnce = perf.atOnce > 1 ? perf.atOnce : 1;
    const total = waves * atOnce;
    const done = rows.length >= waves
      ? total
      : atOnce > 1
        ? Math.min(total, Math.max(rows.length * atOnce, Number(status && status.done) || 0))
        : rows.length;
    steps.push({ label: atOnce > 1 ? 'Prompts (' + atOnce + ' concurrent)' : 'Prompts',
                 count: done + '/' + total, frac: total ? done / total : 1,
                 now: warmed && rows.length < waves && !Object.keys(answers).length });
  }
  const labels = new Map(((benchSets && benchSets.sets) || []).map((s) => [s.id, s.label]));
  for (const [id, asked] of Object.entries((intel && intel.sets) || {})) {
    const marks = answers[id] || '';
    const done = doneSets.includes(id);
    steps.push({ label: labels.get(id) || id, count: marks.length + '/' + asked,
                 frac: done ? 1 : asked ? marks.length / asked : 0,
                 now: !done && answers[id] !== undefined });
  }
  steps.push({ label: 'Save', count: '', frac: state === 'stopping' ? 0.5 : 0, now: state === 'stopping' });
  return steps;
}

function renderBenchLive(status) {
  const steps = $('bench-steps');
  clear(steps);
  for (const s of benchSteps(status)) {
    const step = el('div', 'bench-step' + (s.frac >= 1 ? ' is-done' : '') + (s.now ? ' is-now' : ''));
    const bar = el('span', 'bench-step-bar');
    const fill = el('span', 'bench-step-fill');
    fill.style.transform = 'scaleX(' + Math.max(0, Math.min(1, s.frac)).toFixed(4) + ')';
    bar.append(fill);
    step.append(el('span', 'bench-step-label', s.label), bar, el('span', 'bench-step-count', s.count));
    steps.append(step);
  }
  $('bench-progress-note').textContent = status && status.startedAt ? 'started ' + fmtSecSince(status.startedAt) : '';
  const thermals = $('bench-live-thermals');
  if (thermals) {
    clear(thermals);
    const list = (status && Array.isArray(status.telemetry)) ? status.telemetry : [];
    thermals.classList.toggle('is-multi', list.length > 1);
    const pairs = [];
    if (list.length === 1) {
      const m = list[0];
      const clk = benchLiveMetricText(m.gpuClockMHzRange, m.gpuClockMHz, fmtInt, 'MHz', true);
      const gpu = benchLiveMetricText(m.gpuTempCRange, m.gpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
      const cpu = benchLiveMetricText(m.cpuTempCRange, m.cpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
      if (clk) pairs.push(['GPU clock', [clk]]);
      if (gpu) pairs.push(['GPU temp', [gpu]]);
      if (cpu) pairs.push(['CPU temp', [cpu]]);
    } else if (list.length > 1) {
      for (const m of list) {
        const clk = benchLiveMetricText(m.gpuClockMHzRange, m.gpuClockMHz, fmtInt, 'MHz', true);
        const gpu = benchLiveMetricText(m.gpuTempCRange, m.gpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
        const cpu = benchLiveMetricText(m.cpuTempCRange, m.cpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
        const parts = [clk, gpu ? 'GPU ' + gpu : null, cpu ? 'CPU ' + cpu : null].filter(Boolean);
        if (parts.length) pairs.push([m.name || m.nodeId || 'Machine', parts]);
      }
    }
    thermals.hidden = !pairs.length;
    for (const [k, parts] of pairs) {
      const div = el('div', 'bench-fact');
      const dd = el('dd');
      parts.forEach((p, idx) => {
        if (idx > 0) dd.append(el('span', 'dim', '\u00b7'));
        dd.append(el('span', 'bench-therm-part', p));
      });
      div.append(el('dt', null, k), dd);
      thermals.append(div);
    }
  }

  const tests = (status && status.tests) || {};
  const perf = tests.performance || null;
  if (perf) {
    const rows = (status && status.performance) || [];
    const note = $('bench-live-perf-note');
    if (note) note.textContent = perf.atOnce > 1 ? fmtInt(perf.atOnce) + ' concurrent \u00b7 aggregate tok/s' : '';
    const table = $('bench-live-table');
    clear(table);
    const planned = [];
    const texts = perf.texts && perf.texts.length ? perf.texts : [null];
    for (const L of perf.promptLengths) {
      for (let t = 1; t <= (perf.repeats || 1); t++) for (const x of texts) planned.push({ L, t, x });
    }
    const body = planned.map(({ L, t, x }) => rows.find((r) => r.target === L && (r.trial || 1) === t
      && (x === null || benchTextOf(r) === x)) || Object.assign({ target: L, trial: t, pending: true }, x ? { text: x } : {}));
    const step = /^(?:(Prose|Code) prompts?|Prompts?) of (\d+) tokens(?:, \d+ (?:concurrent|at once))?(?:, run (\d+) of)?/.exec((status && status.step) || '');
    const now = step ? body.find((r) => r.pending && r.target === Number(step[2])
      && r.trial === Number(step[3] || 1) && (!step[1] || r.text === step[1].toLowerCase())) : null;
    if (now) now.now = true;
    table.append(benchTable(BENCH_PERF_HEAD, benchPerfRows(body)));
    const seenTurns = new Set();
    for (const r of rows) {
      const why = r && r.steps && r.steps.turns;
      if (why && !seenTurns.has(why)) {
        seenTurns.add(why);
        table.append(el('p', 'plan-msg', 'Took turns: ' + why));
      }
    }
  }

  const intel = tests.intelligence || null;
  if (intel) {
    const box = $('bench-live-sets');
    clear(box);
    const answers = (status && status.answers) || {};
    const byId = benchSetsById();
    const labels = new Map([...byId].map(([id, s]) => [id, s.label]));
    let asking = false, scoring = false;
    for (const [id, asked] of Object.entries(intel.sets || {})) {
      const marks = answers[id] || '';
      const scored = benchIsScore(byId.get(id));
      if (scored) scoring = true;
      else asking = true;
      const set = el('div', 'bench-qset');
      const head = el('div', 'bench-qset-head');
      head.append(el('span', null, labels.get(id) || id));
      const right = marks.split('').filter((c) => c === '1').length;
      const none = marks.split('').filter((c) => c === '-').length;
      head.append(el('span', 'mono', scored
        ? (marks.length ? fmtInt(marks.length) + ' of ' + fmtInt(asked) + ' scored' : fmtInt(asked) + ' to score')
        : marks.length
          ? fmtInt(right) + ' right of ' + fmtInt(marks.length) + (none ? ' · ' + none + ' no answer' : '')
            + (marks.length < asked ? ' · ' + fmtInt(asked - marks.length) + ' to ask' : '')
          : fmtInt(asked) + ' to ask'));
      set.append(head);
      const done = ((status && status.intelligence) || []).some((i) => i.set === id);
      if (answers[id] !== undefined && !done) {
        const grid = el('div', 'bench-qgrid');
        grid.setAttribute('aria-label', (labels.get(id) || id) + ' answers');
        const shown = Math.min(asked, 500);
        for (let i = 0; i < shown; i++) {
          const c = marks[i];
          grid.append(el('span', 'bench-q' + (c === '1' ? ' is-ok' : c === '0' ? ' is-no'
            : c === '-' ? ' is-none' : c === 's' ? ' is-scored' : i === marks.length ? ' is-now' : '')));
        }
        set.append(grid);
      }
      box.append(set);
    }
    $('bench-answers-note').textContent = asking && scoring ? 'one square a question or case'
      : scoring ? 'one square a case' : 'one square a question';
    const legend = $('bench-qlegend');
    clear(legend);
    const key = (cls, words) => {
      const item = el('span');
      item.append(el('i', 'bench-q ' + cls), words);
      legend.append(item);
    };
    if (asking) {
      key('is-ok', 'right');
      key('is-no', 'wrong');
      key('is-none', 'no answer read');
    }
    if (scoring) key('is-scored', 'scored');
    key('is-now', asking ? 'asking' : 'scoring');
  }
}

function benchPerfRows(perf) {
  return (perf || []).map((p) => {
    const word = p.text ? BENCH_TEXT_WORD[p.text] || p.text : '';
    if (p.pending) return [{ text: fmtTokens(p.target) + (p.trial > 1 ? ' · run ' + p.trial : ''), cls: p.now ? 'v' : 'v dim' },
                           { text: word, cls: p.now ? 'v' : 'v dim' },
                           p.now ? { text: 'running', cls: 'bench-now' } : { text: 'queued', cls: 'dim' },
                           '', '', '', '', '', '', '', ''];
    const perStream = measured(p.perStreamTokensPerSecond) !== null
      ? p.perStreamTokensPerSecond
      : (measured(p.requests) > 1 && measured(p.tokensPerSecond) !== null
        ? p.tokensPerSecond / p.requests : null);
    return [
      { text: fmtTokens(p.target) + (p.trial > 1 ? ' · run ' + p.trial : ''), cls: 'v' },
      { text: word, cls: 'v' },
      { text: measured(p.promptRawTokens) !== null ? fmtInt(p.promptRawTokens)
          : measured(p.promptTokens) === null ? '' : fmtInt(p.promptTokens), cls: 'v' },
      { text: p.specPrefill && measured(p.promptTokens) !== null
          ? fmtInt(p.promptTokens) + (measured(p.specPrefillTokensPerSecond) !== null
            ? ' · draft ' + fmtRate(p.specPrefillTokensPerSecond) : '') : '', cls: 'v' },
      { text: fmtSeconds(p.ttftSeconds), cls: 'v' },
      { text: fmtRate(p.prefillTokensPerSecond), cls: 'v' },
      { text: measured(p.diskRowsWaitSeconds) > 0 ? fmtSeconds(p.diskRowsWaitSeconds) : '', cls: 'v' },
      { text: fmtRate(p.tokensPerSecond), cls: 'v' },
      { text: perStream === null ? '' : fmtRate(perStream), cls: 'v' },
      { text: benchDraftsText(p.drafts), cls: 'v' },
      { text: measured(p.completionTokens) === null ? '' : fmtInt(p.completionTokens), cls: 'v' },
    ];
  });
}

function benchPrefillOffDisk(p) {
  const wait = p ? measured(p.diskRowsWaitSeconds) : null;
  const rate = p ? measured(p.prefillTokensPerSecond) : null;
  const tokens = p ? measured(p.promptTokens) : null;
  if (wait === null || rate === null || !tokens || rate <= 0) return null;
  const seconds = tokens / rate - wait;
  return seconds > 0 ? tokens / seconds : null;
}

function benchDraftsText(d) {
  if (!d || measured(d.accepted) === null) return '';
  const proposed = measured(d.proposed);
  const cycles = measured(d.cycles);
  const steps = measured(d.steps);
  const hasProposed = proposed !== null && proposed > 0;
  const shownCycles = cycles !== null && cycles > 0 ? cycles
    : (cycles === null && steps !== null && steps > 0 ? steps : null);
  if (d.accepted === 0 && !hasProposed && shownCycles === null) return '';
  const kept = hasProposed
    ? fmtInt(d.accepted) + ' of ' + fmtInt(proposed) + ' accepted'
    : fmtInt(d.accepted) + ' accepted';
  return shownCycles === null ? kept : kept + ' \u00b7 ' + fmtInt(shownCycles) + ' cycles';
}

function benchRanWith(data) {
  const machines = (data && data.machines) || [];
  const leader = machines.find((m) => m.leads) || machines[0];
  return (leader && leader.instance && leader.instance.ranWith) || null;
}

function benchRanWithFacts(r) {
  if (!r) return [];
  return [
    ['SSD streaming', r.ssdStreaming ? 'On' : 'Off'],
    ['Spec prefill', r.specPrefill ? 'On' : 'Off'],
    ['Spec decode', r.drafter ? r.drafter + (r.exactSampling ? ', exact sampling' : '') : 'Off'],
    ['Batched sessions', measured(r.batchedSessions) === null ? null
      : r.batchedSessions > 1 ? fmtInt(r.batchedSessions) + ' slots' : 'Off'],
    ['Max tokens', r.maxTokens > 0 ? fmtInt(r.maxTokens) : null],
  ].filter((f) => f[1]);
}

const BENCH_TABLE_READS = new Map([
  ['memory', 'kept warm in RAM (page cache)'],
  ['ssd', 'read from SSD on demand'],
  ['ssd uncached', 'read from SSD uncached'],
  ['leader', 'read from the lead Mac’s RAM over the link'],
  ['peer', 'read from another Mac’s RAM over the link'],
]);

function benchTableStorageFacts(data) {
  const groups = new Map();
  for (const m of (data && data.machines) || []) {
    const tables = m.instance && m.instance.diskTables;
    if (!Array.isArray(tables)) continue;
    const machine = m.name || (m.node || {}).friendlyName || m.nodeId || '';
    for (const t of tables) {
      const mode = t && BENCH_TABLE_READS.get(t.read);
      if (!mode || !t.table) continue;
      const name = /engram/i.test(t.table) ? 'Engram table' : /n-gram/i.test(t.table)
        ? 'N-gram table' : 'Lookup table';
      if (!groups.has(name)) groups.set(name, new Map());
      const reads = groups.get(name);
      if (!reads.has(machine)) reads.set(machine, new Set());
      reads.get(machine).add(mode);
    }
  }
  return [...groups].map(([name, reads]) => {
    const modes = [...reads].map(([machine, values]) => [machine, [...values].sort().join(' / ')]);
    return [name, new Set(modes.map(([, mode]) => mode)).size === 1 ? modes[0][1]
      : modes.map(([machine, mode]) => machine ? machine + ': ' + mode : mode).join(' · ')];
  });
}

function benchDecodeStorageFacts(data) {
  const machines = (data && data.machines) || [];
  if (!machines.length) return [];
  const nameOf = (m) => m.name || (m.node && m.node.friendlyName) || m.nodeId || 'machine';
  const known = [];
  for (const m of machines) {
    const rw = m && m.instance && m.instance.ranWith;
    if (rw && typeof rw.ssdStreaming === 'boolean') known.push([nameOf(m), rw.ssdStreaming]);
  }
  if (!known.length) return [];
  const allRam = known.every(([, streamed]) => !streamed);
  const allSsd = known.every(([, streamed]) => streamed);
  const storage = allRam
    ? 'held in RAM on every Mac (SSD streaming off)'
    : allSsd ? 'read from SSD on every Mac'
      : known.map(([who, streamed]) => who + ': ' + (streamed ? 'read from SSD' : 'held in RAM')).join(' · ');
  const facts = [['Decode weights', storage]];
  const resident = machines.map((m) => {
    const bytes = measured(m && m.residentModelBytes);
    return bytes === null ? null : nameOf(m) + ' ' + fmtBytes(bytes);
  }).filter(Boolean);
  if (resident.length === machines.length) facts.push(['Resident model', resident.join(' · ')]);
  if (data && data.summary && data.summary.strategy === 'tensor') {
    facts.push(['Decode work', data.summary.decodeLeader
      ? 'one Mac decodes for the whole run' : 'every Mac decodes the experts it holds']);
  }
  return facts;
}

function benchSettingsFacts(data) {
  const atOnce = data && data.tests && data.tests.performance && measured(data.tests.performance.atOnce);
  return benchRanWithFacts(benchRanWith(data))
    .concat(atOnce > 1 ? [['Concurrent requests', fmtInt(atOnce)]] : [],
      benchDecodeStorageFacts(data), benchTableStorageFacts(data));
}

function benchPromptScheme(summary) {
  return (summary && summary.promptScheme) || 'run-id';
}

const BENCH_PERF_HEAD = ['Prompt', 'Text', 'Prompt tokens', 'Spec prefill', 'First token', 'Prefill', 'Engram wait', 'Decode', 'Per stream', 'Drafts', 'Generated'];

function renderBenchLatest(r) {
  const builds = benchBuilds(r);
  $('bench-latest-when').textContent = [benchModelName(r), benchSetupShort(r),
    fmtSecSince(r.startedAt),
    builds.length ? (builds.length > 1 ? 'builds ' : 'build ') + builds.join(', ') : null,
    r.status !== 'done' ? benchStatusWord(r.status) : null].filter(Boolean).join(' · ');
  $('bench-latest-when').title = [r.modelId, benchSetupDetail(r), r.link].filter(Boolean).join(' · ');
  const tiles = $('bench-tiles');
  clear(tiles);
  const head = benchHeadline(r.performance, 'prose');
  $('bench-latest-key').hidden = !benchHasCode(r.performance);
  const tile = (k, p, key, split) => {
    const t = el('div', 'bench-tile');
    t.append(el('div', 'bench-tile-k', k));
    const c = benchCodeAt(r.performance, p);
    const pairs = [['prose', split(p[key])]].concat(c && split(c[key]) ? [['code', split(c[key])]] : []);
    for (const [kind, [num, unit]] of pairs) {
      const value = el('div', 'bench-tile-v' + (pairs.length > 1 ? ' is-pair' : ''));
      if (pairs.length > 1) value.append(el('span', 'bench-dot is-' + kind));
      value.append(document.createTextNode(num), el('small', null, unit));
      t.append(value);
    }
    t.append(el('div', 'bench-tile-f', 'at ' + fmtTokens(p.target)));
    tiles.append(t);
  };
  const rate = (dec) => (v) => (measured(v) !== null ? [dec ? fmtDec(v, 1) : fmtInt(v), 'tok/s'] : null);
  const seconds = (v) => {
    const s = fmtSeconds(v);
    return s ? [s.replace(/ (ms|s)$/, ''), /ms$/.test(s) ? 'ms' : 's'] : null;
  };
  if (head.best) tile('Decode', head.best, 'tokensPerSecond', rate(true));
  if (head.longest) tile('Prefill', head.longest, 'prefillTokensPerSecond', rate(false));
  if (head.shortest && seconds(head.shortest.ttftSeconds)) tile('First token', head.shortest, 'ttftSeconds', seconds);
  tiles.hidden = !tiles.childNodes.length;
  const bars = $('bench-latest-bars');
  clear(bars);
  for (const i of r.intelligence || []) {
    if (!i.asked) continue;
    const cut = benchSetCut(i, r.status);
    if (benchIsScore(i)) {
      const row = el('div', 'bench-bar is-score');
      const v = el('span', 'bench-bar-v mono');
      v.append(document.createTextNode(benchScoreText(i, r.status) + ' '));
      if (!cut && benchNllText(i)) v.append(el('span', 'dim', 'nats a token · ' + fmtInt(i.tokens) + ' tokens'));
      row.append(el('span', null, i.label || i.set), v);
      bars.append(row);
      continue;
    }
    const row = el('div', 'bench-bar');
    const track = el('span', 'bench-bar-track');
    const fill = el('span', 'bench-bar-fill');
    fill.style.transform = 'scaleX(' + (cut ? 0 : i.correct / i.asked).toFixed(4) + ')';
    track.append(fill);
    const v = el('span', 'bench-bar-v mono');
    v.append(document.createTextNode(benchScoreText(i, r.status) + ' '));
    if (!cut) v.append(el('span', 'dim', fmtInt(i.correct) + '/' + fmtInt(i.asked)));
    row.append(el('span', null, i.label || i.set), track, v);
    bars.append(row);
  }
  bars.hidden = !bars.childNodes.length;
  const uploadBox = $('bench-latest-upload');
  if (uploadBox) {
    const up = (r.upload && r.upload.state) ? r.upload : benchUploadOf(r.id);
    const upKey = up ? JSON.stringify([up.state, up.message || '', up.link || '']) : '';
    if (uploadBox.dataset.uploadKey !== upKey) {
      uploadBox.dataset.uploadKey = upKey;
      clear(uploadBox);
      const upload = benchUploadEl(up);
      if (upload) uploadBox.append(upload);
      uploadBox.hidden = !upload;
    }
  }
}

const BENCH_PAGE = 10;
const BENCH_SORTS = {
  started: { label: 'Started', first: -1, value: (r) => measured(r.startedAt) },
  model: { label: 'Model', first: 1, value: (r) => benchModelName(r).toLowerCase() },
  setup: { label: 'Setup', first: 1, value: (r) => benchSetupWords(r).toLowerCase() },
  build: { label: 'Build', first: 1, value: (r) => benchBuilds(r).join(' ') || null },
  decode: { label: 'Decode', first: -1, value: (r, h) => (h.best ? measured(h.best.tokensPerSecond) : null) },
  prefill: { label: 'Prefill', first: -1, value: (r, h) => (h.longest ? measured(h.longest.prefillTokensPerSecond) : null) },
  first: { label: 'First token', first: 1, value: (r, h) => (h.shortest ? measured(h.shortest.ttftSeconds) : null) },
  status: { label: 'Status', first: 1, value: (r) => benchStatusWord(r.status) },
};

function benchBuilds(r) {
  const raw = Array.isArray(r && r.builds) ? r.builds
    : ((r && r.machines) || []).map((m) => m && m.build && m.build.git);
  return [...new Set(raw.filter((g) => typeof g === 'string' && g)
    .map((g) => g.replace(/^jucee-supervisor-/, '')))];
}

function benchAtCtx(p) {
  return !!p && measured(p.target) !== null && fmtTokens(p.target) === ui.benchCtx;
}

function benchRowHead(r, text) {
  const perf = r.performance || [];
  return benchHeadline(ui.benchCtx ? perf.filter(benchAtCtx) : perf, text || 'prose');
}

function benchSearchWords() {
  return String(ui.benchQuery || '').toLowerCase().split(/\s+/).filter(Boolean);
}

function benchMatches(r, words) {
  if (ui.benchCtx && !(r.performance || []).some(benchAtCtx)) return false;
  if (!words.length) return true;
  const info = benchModelInfo(r);
  const hay = [info.full, info.name, info.baseName, info.tier ? info.tier.name + ' ' + info.tier.sub : 'local',
               info.quant, r.modelId, benchSetupWords(r), (r.machines || []).join(' '),
               r.leader, r.link, benchBuilds(r).join(' '), benchStatusWord(r.status)]
    .filter(Boolean).join(' ').toLowerCase();
  return words.every((w) => hay.includes(w));
}

function benchMarked(text, words) {
  const frag = document.createDocumentFragment();
  const s = String(text || '');
  if (!words.length) { frag.append(s); return frag; }
  const re = new RegExp('(' + words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi');
  let at = 0;
  for (const m of s.matchAll(re)) {
    if (m.index > at) frag.append(s.slice(at, m.index));
    frag.append(el('mark', null, m[0]));
    at = m.index + m[0].length;
  }
  if (at < s.length) frag.append(s.slice(at));
  return frag;
}

function benchHistoryList() {
  const words = benchSearchWords();
  const sort = BENCH_SORTS[ui.benchSort.key] || BENCH_SORTS.started;
  const dir = ui.benchSort.dir;
  return (benchResults || []).filter((r) => benchMatches(r, words))
    .map((r) => ({ r, v: sort.value(r, benchRowHead(r)) }))
    .sort((a, b) => {
      if (a.v === null || b.v === null) return (a.v === null) - (b.v === null);
      const c = a.v < b.v ? -1 : a.v > b.v ? 1 : 0;
      return c * dir || (b.r.startedAt || 0) - (a.r.startedAt || 0);
    })
    .map((x) => x.r);
}

function renderBenchHistoryTools() {
  const sel = $('bench-history-ctx');
  const offered = new Set([...BENCH_LENGTHS, 256000]);
  const targets = (benchResults || []).flatMap((r) => (r.performance || [])
    .map((p) => p && p.target).filter((t) => offered.has(t))).sort((a, b) => a - b);
  const sizes = Array.from(new Set(targets.map(fmtTokens)));
  if (ui.benchCtx && !sizes.includes(ui.benchCtx)) ui.benchCtx = '';
  const signature = sizes.join(',');
  if (sel.dataset.sizes !== signature) {
    sel.dataset.sizes = signature;
    clear(sel);
    const any = el('option', null, 'Any context');
    any.value = '';
    sel.append(any);
    for (const t of sizes) {
      const o = el('option', null, t);
      o.value = t;
      sel.append(o);
    }
  }
  sel.value = ui.benchCtx;
  sel.hidden = sizes.length < 2;
  const head = $('bench-history-head');
  clear(head);
  const th = (content, cls) => {
    const c = el('th', cls || null);
    c.scope = 'col';
    if (content) c.append(content);
    head.append(c);
    return c;
  };
  th(el('span', 'sr-only', 'Compare'));
  for (const [key, s] of Object.entries(BENCH_SORTS)) {
    if (key === 'status') th(null).append('Scores');
    const on = ui.benchSort.key === key;
    const b = el('button', 'bench-sort' + (on ? ' is-on' : ''), s.label);
    b.type = 'button';
    if (on) b.append(el('span', 'bench-sort-arrow', ui.benchSort.dir < 0 ? '\u25BC' : '\u25B2'));
    b.addEventListener('click', () => {
      ui.benchSort = on ? { key, dir: -ui.benchSort.dir } : { key, dir: s.first };
      ui.benchPage = 0;
      renderBench();
    });
    const c = th(b);
    if (on) c.setAttribute('aria-sort', ui.benchSort.dir < 0 ? 'descending' : 'ascending');
  }
  th(el('span', 'sr-only', 'Remove'));
}

function renderBenchPicks(list) {
  const box = $('bench-history-picks');
  clear(box);
  box.hidden = !ui.benchCompare.length;
  for (const id of ui.benchCompare) {
    const r = (benchResults || []).find((x) => x.id === id);
    if (!r) continue;
    const info = benchModelInfo(r);
    const at = list.findIndex((x) => x.id === id);
    const chip = el('span', 'bench-pick-chip');
    const ic = el('span', 'bench-pick-tier');
    ic.dataset.tier = info.tier ? info.tier.key : 'local';
    ic.append(tierIconSvg(info.tier ? info.tier.key : 'local'));
    chip.append(ic);
    if (info.blend) chip.append(blendMarkEl());
    chip.append(document.createTextNode(info.name + ' \u00b7 ' + fmtSecSince(r.startedAt)));
    const page = at < 0 ? -1 : Math.floor(at / BENCH_PAGE);
    if (at < 0) chip.append(el('span', 'dim', 'hidden by search'));
    else if (page !== ui.benchPage) chip.append(el('span', 'dim', 'page ' + (page + 1)));
    const x = el('button', 'btn-icon bench-pick-x', '\u00d7');
    x.type = 'button';
    x.setAttribute('aria-label', 'Untick ' + info.full + ' from ' + fmtSecSince(r.startedAt));
    x.addEventListener('click', () => {
      ui.benchCompare = ui.benchCompare.filter((y) => y !== id);
      renderBench();
    });
    chip.append(x);
    box.append(chip);
  }
}

function renderBenchPager(list) {
  const pages = Math.ceil(list.length / BENCH_PAGE);
  const pager = $('bench-history-pager');
  pager.hidden = pages < 2;
  if (pages < 2) return;
  const from = ui.benchPage * BENCH_PAGE;
  $('bench-history-range').textContent = fmtInt(from + 1) + '\u2013' + fmtInt(Math.min(list.length, from + BENCH_PAGE))
    + ' of ' + fmtInt(list.length);
  const nav = $('bench-history-pages');
  clear(nav);
  const picked = new Set(ui.benchCompare.map((id) => list.findIndex((x) => x.id === id))
    .filter((i) => i >= 0).map((i) => Math.floor(i / BENCH_PAGE)));
  const go = (label, page, aria) => {
    const b = el('button', 'btn bench-page' + (page === ui.benchPage && !aria ? ' is-on' : ''), label);
    b.type = 'button';
    if (aria) b.setAttribute('aria-label', aria);
    b.disabled = page < 0 || page >= pages || (!!aria && page === ui.benchPage);
    if (!aria && page === ui.benchPage) b.setAttribute('aria-current', 'page');
    if (!aria && page !== ui.benchPage && picked.has(page)) b.append(el('span', 'bench-page-dot'));
    b.addEventListener('click', () => { ui.benchPage = page; renderBench(); });
    nav.append(b);
  };
  go('\u2039', ui.benchPage - 1, 'Previous page');
  let last = -1;
  for (let i = 0; i < pages; i++) {
    if (i !== 0 && i !== pages - 1 && Math.abs(i - ui.benchPage) > 1) continue;
    if (last >= 0 && i - last > 1) nav.append(el('span', 'bench-page-gap', '\u2026'));
    go(String(i + 1), i);
    last = i;
  }
  go('\u203A', ui.benchPage + 1, 'Next page');
}

function renderBenchHistory() {
  const all = benchResults || [];
  const card = $('bench-history');
  card.hidden = !all.length;
  if (!all.length) { card.dataset.sig = ''; return; }
  const sig = JSON.stringify([
    all.length, all[0] && all[0].id, all[all.length - 1] && all[all.length - 1].id,
    benchResultsAt, ui.benchPage, ui.benchQuery, ui.benchCtx,
    ui.benchSort.key, ui.benchSort.dir, ui.benchCompare.join(','),
    benchConfirm || '', benchBusy || '', !!(registry && registry.canControl),
    catalog && Array.isArray(catalog.items) ? catalog.items.length : 0,
    Math.floor(Date.now() / 60000),
  ]);
  if (card.dataset.sig === sig) return;
  card.dataset.sig = sig;
  renderBenchHistoryTools();
  const words = benchSearchWords();
  const list = benchHistoryList();
  const pages = Math.max(1, Math.ceil(list.length / BENCH_PAGE));
  ui.benchPage = Math.min(Math.max(0, ui.benchPage), pages - 1);
  $('bench-history-key').hidden = !list.some((x) => benchHasCode(x.performance));
  const narrowed = !!(words.length || ui.benchCtx);
  $('bench-history-note').textContent = narrowed
    ? fmtInt(list.length) + ' of ' + fmtInt(all.length) + (all.length === 1 ? ' benchmark' : ' benchmarks')
    : fmtInt(all.length) + (all.length === 1 ? ' benchmark' : ' benchmarks') + (all.length > 1 ? ' · pick two to compare' : '');
  $('bench-history-search').closest('.filter-field').hidden = all.length < 2;
  const compare = $('bench-compare');
  compare.hidden = all.length < 2;
  compare.disabled = ui.benchCompare.length !== 2;
  compare.textContent = ui.benchCompare.length === 2 ? 'Compare 2' : 'Compare';
  renderBenchPicks(list);
  renderBenchPager(list);
  $('bench-history-wrap').hidden = !list.length;
  const none = $('bench-history-none');
  none.hidden = !!list.length;
  clear(none);
  if (!list.length) {
    const body = el('div', 'empty-state');
    const detail = 'No benchmarks match' + (words.length ? ' \u201c' + ui.benchQuery.trim() + '\u201d' : '')
      + (ui.benchCtx ? ' at ' + ui.benchCtx : '') + '.';
    const reset = el('button', 'btn', 'Clear search');
    reset.type = 'button';
    reset.addEventListener('click', () => {
      ui.benchQuery = '';
      ui.benchCtx = '';
      $('bench-history-search').value = '';
      renderBench();
    });
    body.append(el('h3', '', 'Nothing matches.'), el('p', '', detail), reset);
    none.append(body);
  }
  const body = $('bench-history-body');
  clear(body);
  for (const r of list.slice(ui.benchPage * BENCH_PAGE, (ui.benchPage + 1) * BENCH_PAGE)) {
    const tr = el('tr', 'bench-row' + (ui.benchCompare.includes(r.id) ? ' is-picked' : ''));
    tr.tabIndex = 0;
    tr.dataset.id = r.id;
    const pick = el('td', 'bench-pick');
    if (all.length > 1) {
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = ui.benchCompare.includes(r.id);
      cb.setAttribute('aria-label', 'Compare the benchmark of ' + r.modelId + ' from ' + fmtSecSince(r.startedAt));
      cb.disabled = !cb.checked && ui.benchCompare.length >= 2;
      cb.addEventListener('click', (e) => e.stopPropagation());
      cb.addEventListener('change', () => {
        ui.benchCompare = cb.checked ? ui.benchCompare.concat([r.id])
          : ui.benchCompare.filter((x) => x !== r.id);
        renderBench();
      });
      pick.append(cb);
      pick.title = cb.disabled ? 'Two results are already picked; unpick one to compare another'
        : 'Compare this result';
      pick.addEventListener('click', (e) => {
        e.stopPropagation();
        if (e.target === cb || cb.disabled) return;
        cb.click();
      });
    }
    tr.append(pick);
    const when = el('td', null, fmtSecSince(r.startedAt));
    when.title = new Date((r.startedAt || 0) * 1000).toISOString();
    tr.append(when);
    const info = benchModelInfo(r);
    const modelCell = el('td', 'bench-model');
    const wrap = el('span', 'bench-model-wrap' + (info.tier ? '' : ' is-local'));
    wrap.append(benchTierMarkEl(info));
    if (info.blend) wrap.append(blendMarkEl());
    const nameSpan = el('span', 'bench-model-text');
    nameSpan.append(benchMarked(info.name, words));
    wrap.append(nameSpan);
    modelCell.append(wrap);
    modelCell.title = [info.full, info.quant || null,
      info.id && info.id !== info.name ? info.id : null].filter(Boolean).join(' \u00b7 ');
    tr.append(modelCell);
    const setup = el('td', 'bench-setup');
    const rings = el('span', 'bench-rings');
    (r.machines || []).forEach((nm) => rings.append(benchRingIcon(nm === r.leader ? 'lead' : 'part')));
    const n = (r.machines || []).length;
    const mode = r.strategy === 'single' ? 'Single' : r.strategy === 'pipeline' ? 'Pipeline'
      : r.strategy === 'tensor' ? 'Tensor' : r.strategy === 'helper' ? 'Co-Prefill' : r.strategy;
    setup.append(rings, ' ', benchMarked([mode, r.leader ? r.leader + (n > 1 ? ' leads' : '') : null,
      r.link].filter(Boolean).join(' \u00b7 '), words));
    setup.title = benchSetupWords(r) + (r.link ? ' \u00b7 ' + r.link : '')
      + (n > 1 ? ': ' + (r.machines || []).join(', ') : '');
    tr.append(setup);
    const build = el('td', 'bench-build mono');
    build.append(benchMarked(benchBuilds(r).join(', '), words));
    tr.append(build);
    const head = benchRowHead(r, 'prose');
    const at = (p, key, fmt) => {
      const td = el('td', 'v');
      if (!p || !fmt(p[key])) return td;
      const c = benchCodeAt(r.performance, p);
      const cv = c ? fmt(c[key]) : '';
      if (!cv) {
        td.append(document.createTextNode(fmt(p[key]) + ' '), el('span', 'dim', 'at ' + fmtTokens(p.target)));
        return td;
      }
      td.append(benchPairLine('prose', fmt(p[key]), ''), benchPairLine('code', cv, 'at ' + fmtTokens(p.target)));
      return td;
    };
    tr.append(at(head.best, 'tokensPerSecond', fmtRate));
    tr.append(at(head.longest, 'prefillTokensPerSecond', fmtRate));
    tr.append(at(head.shortest, 'ttftSeconds', fmtSeconds));
    const scores = (r.intelligence || []).filter((i) => i.asked)
      .map((i) => (i.label || i.set) + ' ' + benchScoreText(i, r.status)).join(' · ');
    const scoreCell = el('td', 'v bench-scores', scores);
    if (scores) scoreCell.title = scores;
    tr.append(scoreCell);
    tr.append(el('td', 'bench-status is-' + r.status, benchStatusWord(r.status)));
    const act = el('td', 'bench-row-act');
    if (registry && registry.canControl) {
      if (benchConfirm === r.id) {
        const yes = el('button', 'btn btn-icon btn-danger');
        yes.type = 'button';
        yes.setAttribute('aria-label', 'Remove the benchmark of ' + benchModelName(r)
          + ' from ' + fmtSecSince(r.startedAt));
        yes.title = 'Remove this result';
        yes.disabled = !!benchBusy;
        yes.append(svgIcon('close'));
        yes.addEventListener('click', (e) => { e.stopPropagation(); doBenchRemove(r); });
        const no = el('button', 'btn btn-icon btn-ok');
        no.type = 'button';
        no.setAttribute('aria-label', 'Keep this result');
        no.title = 'Keep this result';
        no.append(svgIcon('check'));
        no.addEventListener('click', (e) => { e.stopPropagation(); benchConfirm = null; renderBench(); });
        act.append(yes, no);
      } else {
        const rm = el('button', 'btn btn-icon btn-danger');
        rm.type = 'button';
        rm.setAttribute('aria-label', 'Remove the benchmark of ' + benchModelName(r) + ' from ' + fmtSecSince(r.startedAt));
        rm.title = 'Remove this result';
        rm.disabled = !!benchBusy;
        rm.append(svgIcon('trash'));
        rm.addEventListener('click', (e) => { e.stopPropagation(); benchConfirm = r.id; renderBench(); });
        act.append(rm);
      }
    }
    tr.append(act);
    const open = () => benchOpenReport([r.id]);
    tr.addEventListener('click', open);
    tr.addEventListener('keydown', (e) => {
      if (e.target !== tr) return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
    });
    body.append(tr);
  }
}

function benchReportRow(r, L, x) {
  return (r.summary.performance || []).find((p) => p.target === L && (p.trial || 1) === 1
    && (x === null || benchTextOf(p) === x)) || null;
}

function benchRunSSDStreaming(r) {
  const machines = (r && r.data && r.data.machines) || [];
  if (!machines.length) return null;
  let known = true;
  let streamed = false;
  for (const m of machines) {
    const rw = m && m.instance && m.instance.ranWith;
    if (!rw || typeof rw.ssdStreaming !== 'boolean') { known = false; continue; }
    if (rw.ssdStreaming) streamed = true;
  }
  return streamed ? true : (known ? false : null);
}

function benchReportCards(runs) {
  const two = runs.length === 2;
  const runSSD = runs.map((r) => benchRunSSDStreaming(r));
  const ssdKnown = runSSD.every((x) => x !== null);
  const ssdStreamed = runSSD.some((x) => x === true);
  const targets = [...new Set(runs.flatMap((r) => (r.summary.performance || []).map((p) => p.target)))]
    .sort((a, b) => a - b);
  const mixedScheme = two && benchPromptScheme(runs[0].summary) !== benchPromptScheme(runs[1].summary);
  const coded = runs.some((r) => benchHasCode(r.summary.performance));
  const valueAt = (r, L, x, key) => {
    const p = benchReportRow(r, L, x);
    if (!p) return null;
    return key === 'prefillOffDisk' ? benchPrefillOffDisk(p) : measured(p[key]);
  };
  const waitedAt = (texts) => runs.some((r) => targets.some((L) => texts.some((k) => {
    const p = benchReportRow(r, L, k);
    return !!p && measured(p.diskRowsWaitSeconds) > 0 && benchPrefillOffDisk(p) !== null;
  })));
  const concs = [...new Set(runs.map((r) => benchConcurrentOf(r.summary)))];
  const sharedConc = concs.length === 1 && concs[0] > 1 ? concs[0] : 0;
  const cards = [];
  for (const [key, name] of [['tokensPerSecond', 'Decode'], ['prefillTokensPerSecond', 'Prefill'],
                             ['prefillOffDisk', 'Prefill (Engram wait excluded)'], ['ttftSeconds', 'First token']]) {
    if (key === 'tokensPerSecond' && mixedScheme) continue;
    const unit = key === 'ttftSeconds' ? 's' : 'tok/s';
    const note = key === 'ttftSeconds' ? 'seconds · lower is faster'
      : key === 'prefillOffDisk' ? 'tok/s · higher is faster · excludes Engram SSD wait'
      : (key === 'tokensPerSecond' || key === 'prefillTokensPerSecond') && sharedConc
        ? fmtInt(sharedConc) + ' concurrent · tok/s · higher is faster'
        : 'tok/s · higher is faster';
    const passes = !coded ? [[null, name, null]]
      : !two ? [[null, name, ['prose', 'code']]]
      : [['prose', name + ' · prose', null], ['code', name + ' · code', null]];
    for (const [x, title, kinds] of passes) {
      if (key === 'prefillOffDisk' && (!ssdKnown || ssdStreamed || !waitedAt(kinds || [x]))) continue;
      const groups = targets.map((L) => ({ label: fmtTokens(L), target: L, values: kinds
        ? kinds.map((k) => valueAt(runs[0], L, k, key)) : runs.map((r) => valueAt(r, L, x, key)) }));
      if (!groups.some((g) => g.values.some((v) => v !== null))) continue;
      cards.push({ key, name, title, unit, note, text: x, kinds, groups });
    }
  }
  return { targets, mixedScheme, cards };
}

async function benchShareCanvas(runs) {
  const two = runs.length === 2;
  const W = 1200, k = 2;
  const css = getComputedStyle(document.documentElement);
  const tok = (n, d) => (css.getPropertyValue(n) || '').trim() || d;
  const bg = tok('--bg', '#121212'), card = tok('--surface', '#1b1b1b'), line = tok('--border', '#2c2c2c');
  const ink = tok('--text', '#f2f2f2'), ink2 = tok('--text-2', '#a3a3a3'), ink3 = tok('--text-3', '#737373');
  const bar = tok('--node-0', '#a78bfa');
  const bar2 = tok('--node-2', '#0E8F84');
  const barB = tok('--warn', '#f59e0b');
  const sans = '-apple-system, "SF Pro Text", system-ui, sans-serif';
  const mono = '"SF Mono", ui-monospace, Menlo, monospace';
  const { cards } = benchReportCards(runs);
  const panels = cards.filter((m) => m.key === 'tokensPerSecond' || m.key === 'prefillTokensPerSecond'
    || m.key === 'ttftSeconds')
    .sort((a, b) => (a.text === 'code' ? 1 : 0) - (b.text === 'code' ? 1 : 0));
  const measures = new Set(panels.map((m) => m.key)).size;
  const decimals = { tokensPerSecond: 1, prefillTokensPerSecond: 0, ttftSeconds: 2 };
  const kinds = panels.some((m) => m.kinds) ? ['prose', 'code'] : null;
  const colourOf = (m, n) => (m.kinds ? (m.kinds[n] === 'code' ? bar2 : bar) : (two && n ? barB : bar));
  const date = (s) => new Date((s.startedAt || 0) * 1000)
    .toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' });
  const buildWords = (r) => {
    const builds = benchBuilds(r.data && r.data.machines ? r.data : r.summary);
    return builds.length ? (builds.length > 1 ? 'builds ' : 'build ') + builds.join(', ') : null;
  };
  const hardware = (r) => benchMachinesSummary(r).join(' + ');
  const settingsFacts = runs.map((r) => benchSettingsFacts(r.data || {})
    .map(([key, v]) => key + ' ' + (v === 'On' || v === 'Off' ? v.toLowerCase() : v)));
  const settings = settingsFacts.map((xs) => xs.join(' · '));
  const settingsOnce = !two || settings[0] === settings[1];

  const isLight = document.documentElement.dataset.theme === 'light';
  const tierPalette = isLight
    ? {
      pure: { fg: '#9a6700', bg: 'rgba(212,160,23,0.12)', bd: 'rgba(212,160,23,0.34)' },
      fresh: { fg: '#c24c00', bg: 'rgba(235,107,26,0.10)', bd: 'rgba(235,107,26,0.32)' },
      squeezed: { fg: '#0b6fa4', bg: 'rgba(14,145,210,0.10)', bd: 'rgba(14,145,210,0.32)' },
      local: { fg: ink3, bg: 'rgba(128,128,128,0.10)', bd: line },
    }
    : {
      pure: { fg: '#f6c95b', bg: 'rgba(246,201,91,0.10)', bd: 'rgba(246,201,91,0.30)' },
      fresh: { fg: '#ff964f', bg: 'rgba(255,138,61,0.10)', bd: 'rgba(255,138,61,0.30)' },
      squeezed: { fg: '#66d2f5', bg: 'rgba(86,204,242,0.10)', bd: 'rgba(86,204,242,0.30)' },
      local: { fg: ink3, bg: 'rgba(255,255,255,0.05)', bd: line },
    };
  const loadImg = (src) => new Promise((done) => {
    const im = new Image();
    im.onload = () => done(im);
    im.onerror = () => done(null);
    im.src = src;
  });

  const headItems = [];
  const seenHeads = new Set();
  for (const r of runs) {
    const info = benchModelInfo(r.summary);
    if (seenHeads.has(info.full)) continue;
    seenHeads.add(info.full);
    const titleText = info.blend ? info.blend + ' (' + info.baseName + ')' : info.baseName;
    const tierKey = info.tier ? info.tier.key : 'local';
    const tierLabel = info.tier ? info.tier.name : 'Local';
    headItems.push({ info, titleText, tierKey, tierLabel });
  }

  try { await document.fonts.load('650 64px Fredoka'); } catch (e) { }
  const mark = await loadImg('jucee-web-mark.svg');
  const tierImgs = {};
  for (const key of [...new Set(headItems.map((h) => h.tierKey))]) {
    const pal = tierPalette[key] || tierPalette.local;
    tierImgs[key] = await loadImg(tierIconDataUri(key, pal.fg));
  }

  const c = document.createElement('canvas');
  const g = c.getContext('2d');
  if (!g) return null;
  const wrapWords = (text, maxW) => {
    const clean = String(text || '').trim();
    if (!clean) return [];
    if (g.measureText(clean).width <= maxW) return [clean];
    const words = clean.split(/\s+/);
    const out = [];
    let cur = '';
    for (const w of words) {
      const next = cur ? cur + ' ' + w : w;
      if (cur && g.measureText(next).width > maxW) { out.push(cur); cur = w; }
      else cur = next;
    }
    if (cur) out.push(cur);
    return out;
  };
  const wrapItems = (parts, sep, maxW) => {
    const out = [];
    let cur = '';
    for (const raw of parts) {
      const p = String(raw || '').trim();
      if (!p) continue;
      const next = cur ? cur + sep + p : p;
      if (cur && g.measureText(next).width > maxW) {
        out.push(cur);
        if (g.measureText(p).width > maxW) {
          const split = wrapWords(p, maxW);
          out.push(...split.slice(0, -1));
          cur = split[split.length - 1] || '';
        } else {
          cur = p;
        }
      } else if (!cur && g.measureText(p).width > maxW) {
        const split = wrapWords(p, maxW);
        out.push(...split.slice(0, -1));
        cur = split[split.length - 1] || '';
      } else {
        cur = next;
      }
    }
    if (cur) out.push(cur);
    return out;
  };

  const pad = 56, gap = 24;
  const maxTitleW = W - 2 * pad;
  const byText = panels.some((m) => m.text);
  const keyOrder = ['tokensPerSecond', 'prefillTokensPerSecond', 'ttftSeconds'].filter((k) => panels.some((m) => m.key === k));
  const textOrder = ['prose', 'code'].filter((t) => panels.some((m) => m.text === t));
  const cols = Math.max(1, byText ? measures : Math.min(3, panels.length));
  const rows = Math.max(1, byText ? textOrder.length : Math.ceil(panels.length / cols));

  const s0 = runs[0].summary;
  const pillH = 36, pillPadX = 14, iconSize = 22, iconGap = 8, badgeGap = 14;
  const measureHead = (h) => {
    g.font = '600 34px ' + sans;
    const nameW = g.measureText(h.titleText).width;
    g.font = '600 22px ' + sans;
    const labelW = g.measureText(h.tierLabel).width;
    const hasIcon = !!tierImgs[h.tierKey];
    const pillW = pillPadX * 2 + (hasIcon ? iconSize + iconGap : 0) + labelW;
    return { ...h, nameW, labelW, hasIcon, pillW, totalW: nameW + badgeGap + pillW };
  };
  const measuredHeads = headItems.map(measureHead);
  g.font = '500 24px ' + sans;
  const vsW = g.measureText(' vs ').width;
  const vsLeadW = g.measureText('vs ').width;
  const titleY = 170;
  let titleLayout = [];
  const pushStackedHead = (h, startY, withVs) => {
    const leadW = withVs ? vsLeadW : 0;
    if (leadW + h.totalW <= maxTitleW) {
      titleLayout.push({ kind: withVs ? 'vsSingle' : 'single', item: h, y: startY });
      return startY + 46;
    }
    g.font = '600 34px ' + sans;
    const lines = wrapWords((withVs ? 'vs ' : '') + h.titleText, maxTitleW);
    lines.forEach((ln, idx) => titleLayout.push({ kind: 'text', text: ln, y: startY + idx * 42 }));
    const pillY = startY + lines.length * 42;
    titleLayout.push({ kind: 'pill', item: h, y: pillY });
    return pillY + 46;
  };
  if (measuredHeads.length === 1) {
    pushStackedHead(measuredHeads[0], titleY, false);
  } else if (measuredHeads.length >= 2) {
    const [a, b] = measuredHeads;
    if (a.totalW + vsW + b.totalW <= maxTitleW) {
      titleLayout = [{ kind: 'pair', a, b, y: titleY }];
    } else {
      const nextY = pushStackedHead(a, titleY, false);
      pushStackedHead(b, nextY, true);
    }
  }
  const titleEnd = titleLayout.length ? titleLayout[titleLayout.length - 1].y : titleY;
  let subLines = [];
  let compareHeads = [];
  let headerEnd = titleEnd;
  if (!two) {
    g.font = '400 20px ' + sans;
    const mode = benchSetupWords({ strategy: s0.strategy, machines: [] });
    const conc = benchConcurrentOf(s0);
    const prefix = [mode, conc > 1 ? fmtInt(conc) + ' concurrent' : null].filter(Boolean).join(' · ');
    const machs = benchMachinesSummary(runs[0]);
    if (machs.length) {
      const first = prefix ? prefix + ' · ' + machs[0] : machs[0];
      subLines = wrapItems([first, ...machs.slice(1)], ' + ', W - 2 * pad);
    } else {
      subLines = wrapItems([benchSetupWords(s0)], ' · ', W - 2 * pad);
    }
    if (subLines.length) headerEnd = titleEnd + 36 + (subLines.length - 1) * 28;
  } else {
    const colW = (W - 2 * pad - gap) / 2;
    compareHeads = runs.map((r) => {
      g.font = '600 20px ' + sans;
      const main = wrapItems(benchRunWords(r).split(' · '), ' · ', colW - 24);
      g.font = '400 15px ' + sans;
      const meta = wrapItems([hardware(r), date(r.summary), buildWords(r)].filter(Boolean), ' · ', colW - 24);
      return { main, meta };
    });
    const maxColH = Math.max(...compareHeads.map((h) => h.main.length * 26 + h.meta.length * 22));
    headerEnd = titleEnd + 26 + maxColH;
  }
  const legendY = headerEnd + 24;
  const top = two ? headerEnd + 26 : (kinds ? legendY + 32 : headerEnd + 34);
  const ph = rows > 1 ? 300 : (kinds && !two ? 324 : 340);
  const panelsEnd = top + rows * ph + (rows - 1) * gap;

  g.font = '400 16px ' + sans;
  const singleSettingsLines = settingsOnce && settingsFacts[0].length
    ? wrapItems(settingsFacts[0], ' · ', W - 2 * pad) : [];
  const multiSettingsLines = !settingsOnce
    ? settingsFacts.map((xs) => (xs.length ? wrapItems(xs, ' · ', W - 2 * pad - 24) : []))
    : [];
  const settingsLineCount = settingsOnce
    ? singleSettingsLines.length
    : multiSettingsLines.reduce((sum, ls) => sum + ls.length, 0);
  const settingsGapCount = !settingsOnce ? multiSettingsLines.filter((ls) => ls.length > 0).length : 0;
  g.font = '400 14px ' + sans;
  const quantNote = benchQuantFooter(runs);
  const quantLines = quantNote ? wrapItems(quantNote.split(' \u00b7 '), ' \u00b7 ', W - 2 * pad) : [];
  const quantBlockH = quantLines.length ? 12 + quantLines.length * 20 : 0;
  const footerHeight = (settingsLineCount ? 34 + settingsLineCount * 24 + Math.max(0, settingsGapCount - 1) * 6 : 16)
    + quantBlockH + (two ? 22 : 44);
  const H = two ? panelsEnd + footerHeight : Math.max(675, panelsEnd + footerHeight);

  c.width = W * k; c.height = H * k;
  g.scale(k, k);
  g.fillStyle = bg; g.fillRect(0, 0, W, H);
  const round = (px, py, w, h, r) => {
    g.beginPath(); g.moveTo(px + r, py); g.arcTo(px + w, py, px + w, py + h, r); g.arcTo(px + w, py + h, px, py + h, r);
    g.arcTo(px, py + h, px, py, r); g.arcTo(px, py, px + w, py, r); g.closePath();
  };
  g.font = '650 64px Fredoka, ' + sans;
  g.textBaseline = 'alphabetic';
  const word = 'jucee', wordW = g.measureText(word).width, dotW = g.measureText('.').width, markW = mark ? 64 : 0;
  let x = (W - (markW + (mark ? 16 : 0) + wordW + dotW)) / 2;
  if (mark) { g.drawImage(mark, x, 44, 64, 64); x += 80; }
  g.fillStyle = ink; g.fillText(word, x, 98);
  g.fillStyle = '#ff484f'; g.fillText('.', x + wordW - 2, 98);

  const drawTierPill = (h, px, baseY) => {
    const pal = tierPalette[h.tierKey] || tierPalette.local;
    const py = baseY - 30;
    round(px, py, h.pillW, pillH, pillH / 2);
    g.fillStyle = pal.bg; g.fill();
    g.strokeStyle = pal.bd; g.lineWidth = 1.25; g.stroke();
    let tx = px + pillPadX;
    const im = tierImgs[h.tierKey];
    if (im) {
      g.drawImage(im, tx, py + (pillH - iconSize) / 2, iconSize, iconSize);
      tx += iconSize + iconGap;
    }
    g.textAlign = 'left'; g.fillStyle = pal.fg; g.font = '600 22px ' + sans;
    g.fillText(h.tierLabel, tx, baseY - 4);
  };
  const drawHeadItem = (h, sx, baseY) => {
    g.textAlign = 'left'; g.fillStyle = ink; g.font = '600 34px ' + sans;
    g.fillText(h.titleText, sx, baseY);
    drawTierPill(h, sx + h.nameW + badgeGap, baseY);
  };
  for (const row of titleLayout) {
    if (row.kind === 'single') {
      drawHeadItem(row.item, (W - row.item.totalW) / 2, row.y);
    } else if (row.kind === 'pair') {
      let sx = (W - (row.a.totalW + vsW + row.b.totalW)) / 2;
      drawHeadItem(row.a, sx, row.y);
      sx += row.a.totalW;
      g.textAlign = 'left'; g.fillStyle = ink3; g.font = '500 24px ' + sans;
      g.fillText(' vs ', sx, row.y - 2);
      drawHeadItem(row.b, sx + vsW, row.y);
    } else if (row.kind === 'vsSingle') {
      g.font = '500 24px ' + sans;
      const vW = g.measureText('vs ').width;
      const sx = (W - (vW + row.item.totalW)) / 2;
      g.textAlign = 'left'; g.fillStyle = ink3;
      g.fillText('vs ', sx, row.y - 2);
      drawHeadItem(row.item, sx + vW, row.y);
    } else if (row.kind === 'text') {
      g.textAlign = 'center'; g.fillStyle = ink; g.font = '600 34px ' + sans;
      g.fillText(row.text, W / 2, row.y);
    } else if (row.kind === 'pill') {
      drawTierPill(row.item, (W - row.item.pillW) / 2, row.y);
    }
  }
  if (!two) {
    g.textAlign = 'center'; g.fillStyle = ink2; g.font = '400 20px ' + sans;
    subLines.forEach((ln, idx) => g.fillText(ln, W / 2, titleEnd + 36 + idx * 28));
  } else {
    const colW = (W - 2 * pad - gap) / 2;
    runs.forEach((r, i) => {
      const cx = pad + i * (colW + gap);
      let cy = titleEnd + 40;
      g.textAlign = 'left';
      g.fillStyle = i ? barB : bar; g.fillRect(cx, cy - 14, 14, 14);
      g.fillStyle = ink; g.font = '600 20px ' + sans;
      compareHeads[i].main.forEach((ln) => { g.fillText(ln, cx + 24, cy); cy += 26; });
      g.fillStyle = ink3; g.font = '400 15px ' + sans;
      compareHeads[i].meta.forEach((ln) => { g.fillText(ln, cx + 24, cy); cy += 22; });
    });
  }
  if (kinds && !two) {
    g.font = '400 16px ' + sans;
    const items = kinds.map((kind) => [kind, BENCH_TEXT_WORD[kind]]);
    const widths = items.map(([, w]) => 18 + g.measureText(w).width);
    let lx = W / 2 - (widths.reduce((a, b) => a + b, 0) + 24 * (items.length - 1)) / 2;
    items.forEach(([kind, w], i) => {
      g.fillStyle = kind === 'code' ? bar2 : bar; g.fillRect(lx, legendY, 12, 12);
      g.textAlign = 'left'; g.fillStyle = ink2; g.fillText(w, lx + 18, legendY + 11);
      lx += widths[i] + 24;
    });
  }
  const pw = (W - 2 * pad - gap * (cols - 1)) / cols;
  panels.forEach((m, i) => {
    const col = byText ? keyOrder.indexOf(m.key) : i % cols;
    const row = byText ? textOrder.indexOf(m.text) : Math.floor(i / cols);
    const px = pad + col * (pw + gap);
    const py = top + row * (ph + gap);
    const dec = decimals[m.key];
    round(px, py, pw, ph, 14); g.fillStyle = card; g.fill(); g.strokeStyle = line; g.lineWidth = 1; g.stroke();
    g.textAlign = 'left'; g.fillStyle = ink; g.font = '600 22px ' + sans; g.fillText(m.title, px + 22, py + 40);
    const nw = g.measureText(m.title).width;
    const note = m.note || (m.unit === 's' ? 'seconds · lower is faster' : 'tok/s · higher is faster');
    g.fillStyle = ink3; g.font = '400 15px ' + sans;
    const besideTitle = 22 + nw + 10 + g.measureText(note).width + 22 <= pw;
    g.fillText(note, besideTitle ? px + 22 + nw + 10 : px + 22, besideTitle ? py + 40 : py + 62);
    const series = m.groups[0] ? m.groups[0].values.length : 1;
    const vals = m.groups.flatMap((grp) => grp.values);
    const max = Math.max(...vals.filter((v) => v !== null), 0) || 1;
    const base = py + ph - 46, room = ph - 46 - (besideTitle ? 96 : 118);
    const slot = (pw - 44) / m.groups.length;
    const bw = Math.min(54 / series, (slot * 0.56) / series);
    const pairGap = series > 1 ? 10 : 0;
    const step = bw + pairGap;
    g.strokeStyle = line; g.beginPath(); g.moveTo(px + 22, base + 0.5); g.lineTo(px + pw - 22, base + 0.5); g.stroke();
    g.font = '400 14px ' + mono;
    const lengthFont = (m.groups.some((grp) => g.measureText(grp.label).width > slot - 4) ? '400 11px ' : '400 14px ') + mono;
    g.font = '600 15px ' + mono;
    const figureFont = (series > 1 || vals.some((v) => v !== null && g.measureText(v.toLocaleString(undefined,
      { minimumFractionDigits: dec, maximumFractionDigits: dec })).width > slot - 4) ? '600 11px ' : '600 15px ') + mono;
    m.groups.forEach((grp, j) => {
      const cx = px + 22 + slot * j + slot / 2;
      g.textAlign = 'center'; g.fillStyle = ink3; g.font = lengthFont; g.fillText(grp.label, cx, base + 26);
      g.font = figureFont;
      const words = grp.values.map((v) => (v === null ? ''
        : v.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec })));
      const beside = series === 1 || words.every((w) => g.measureText(w).width <= step - 2);
      const tops = grp.values.map((v) => (v === null ? base : base - Math.max(3, (v / max) * room)));
      grp.values.forEach((v, n) => {
        if (v === null) return;
        const bx = cx - (step * series - pairGap) / 2 + n * step;
        round(bx, tops[n], bw, base - tops[n], Math.min(4, (base - tops[n]) / 2, bw / 2)); g.fillStyle = colourOf(m, n); g.fill();
        if (beside) { g.fillStyle = ink; g.fillText(words[n], bx + bw / 2, tops[n] - 8); }
      });
      if (!beside) {
        const shown = grp.values.map((v, n) => n).filter((n) => grp.values[n] !== null);
        shown.forEach((n, k) => {
          g.fillStyle = colourOf(m, n);
          g.fillText(words[n], cx, Math.min(...tops) - 8 - (shown.length - 1 - k) * 13);
        });
      }
    });
  });
  let footerY = panelsEnd + 34;
  if (settingsOnce) {
    if (singleSettingsLines.length) {
      g.textAlign = 'center'; g.fillStyle = ink2; g.font = '400 16px ' + sans;
      singleSettingsLines.forEach((ln, idx) => g.fillText(ln, W / 2, footerY + idx * 24));
      footerY += singleSettingsLines.length * 24;
    } else {
      footerY = panelsEnd + 24;
    }
  } else {
    runs.forEach((r, i) => {
      const lines = multiSettingsLines[i] || [];
      if (!lines.length) return;
      g.textAlign = 'left'; g.font = '400 16px ' + sans;
      const maxW = Math.max(...lines.map((ln) => g.measureText(ln).width));
      const lx = (W - (24 + maxW)) / 2;
      g.fillStyle = i ? barB : bar; g.fillRect(lx, footerY - 12, 12, 12);
      g.fillStyle = ink2;
      lines.forEach((ln) => { g.fillText(ln, lx + 24, footerY); footerY += 24; });
      footerY += 6;
    });
  }
  if (quantLines.length) {
    g.textAlign = 'center'; g.fillStyle = ink3; g.font = '400 14px ' + sans;
    const qy = footerY + 8;
    quantLines.forEach((ln, idx) => g.fillText(ln, W / 2, qy + idx * 20));
  }
  if (!two) {
    g.textAlign = 'center'; g.fillStyle = ink3; g.font = '400 15px ' + sans;
    g.fillText([date(s0), buildWords(runs[0])].filter(Boolean).join(' · '), W / 2, H - 22);
  }
  return c;
}

async function benchPngFile(runs) {
  const c = await benchShareCanvas(runs);
  if (!c) return null;
  const blob = await new Promise((done) => c.toBlob(done, 'image/png'));
  if (!blob) return null;
  const s = runs[0].summary;
  const name = runs.length === 2
    ? 'jucee-compare-' + s.id + '-' + runs[1].summary.id + '.png'
    : 'jucee-' + (s.modelId || 'benchmark') + '-' + s.id + '.png';
  return { blob, name };
}

function benchDownloadBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function benchSavePng(runs) {
  const out = await benchPngFile(runs);
  if (out) benchDownloadBlob(out.blob, out.name);
}

async function benchShare(runs) {
  const out = await benchPngFile(runs);
  if (!out) return;
  const file = typeof File === 'function' ? new File([out.blob], out.name, { type: 'image/png' }) : null;
  if (file && navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file], title: 'jucee.' }); return; } catch (e) { if (e && e.name === 'AbortError') return; }
  }
  benchDownloadBlob(out.blob, out.name);
}

function benchPeakMemory(m) {
  const proc = measured(m.peakProcessMemoryBytes), weights = measured(m.residentModelBytes);
  if (proc === null && weights === null) return '';
  const total = (proc || 0) + (weights || 0);
  const cell = el('span', null, fmtBytes(total));
  cell.title = [weights !== null ? fmtBytes(weights) + ' weights' : null,
    proc !== null ? fmtBytes(proc) + ' process' : null].filter(Boolean).join(' + ');
  return { text: cell };
}

function renderBenchReport() {
  const box = $('bench-report-body');
  const scroller = $('bench-report');
  const top = scroller.scrollTop;
  box.style.minHeight = box.offsetHeight + 'px';
  const keepOpen = clearKeepingOpen(box);
  clear(box);
  drawBenchReport(box);
  keepOpen();
  box.style.minHeight = '';
  scroller.scrollTop = top;
}

function drawBenchReport(box) {
  const ids = benchReport.ids;
  const runs = ids.map((id) => {
    const summary = (benchResults || []).find((r) => r.id === id) || null;
    const data = benchReport.data[id] || null;
    return { id, summary: (data && data.summary) || summary, data };
  }).filter((r) => r.summary);
  const two = runs.length === 2;
  benchRunLabels(runs).forEach((label, i) => { runs[i].label = label; });
  const infos = runs.map((r) => benchModelInfo(r.summary));
  const names = infos.map((x) => x.full);
  const builds = runs.map((r) => benchBuilds(r.data || r.summary).join(', '));
  const sameSetup = two && benchSetupWords(runs[0].summary) === benchSetupWords(runs[1].summary);
  const versus = !two ? '' : sameSetup && builds[0] && builds[1] && builds[0] !== builds[1]
    ? 'build ' + builds[0] + ' vs ' + builds[1] : runs[0].label + ' vs ' + runs[1].label;
  const title = $('bench-report-title');
  clear(title);
  const appendHead = (info) => {
    if (info.blend) title.append(blendMarkEl());
    title.append(document.createTextNode(info.name + ' '));
    title.append(benchTierTagEl(info));
  };
  if (two) {
    if (names[0] === names[1]) {
      appendHead(infos[0]);
      title.append(el('span', 'bench-report-sep', ': ' + versus));
    } else {
      appendHead(infos[0]);
      title.append(el('span', 'bench-report-vs', ' vs '));
      appendHead(infos[1]);
    }
  } else if (runs[0]) {
    appendHead(infos[0]);
  }
  const actions = $('bench-report-actions');
  const expWasOpen = !!actions.querySelector('#bench-report-export-menu:not([hidden])');
  const shareWasOpen = !!actions.querySelector('#bench-report-share-menu:not([hidden])');
  clear(actions);
  if (!two && runs[0] && runs[0].data) {
    const s = runs[0].summary;
    if (registry && registry.canControl && s.modelId && !(s.blend && s.blend !== 'null')) {
      const keep = el('button', 'btn', 'Save as blend');
      keep.type = 'button';
      keep.addEventListener('click', () => {
        const ms = (runs[0].data.machines || []).slice()
          .sort((a, b) => (b.leads ? 1 : 0) - (a.leads ? 1 : 0));
        openBlendDialog({ model: { id: s.modelId }, mode: s.strategy || 'single',
                          nodes: ms.map((m) => ({ name: m.name || m.nodeId })) });
      });
      actions.append(keep);
    }
    const shareWrap = el('div', 'export-menu share-menu');
    const share = el('button', 'btn btn-icon export-toggle');
    share.type = 'button';
    share.id = 'bench-report-share';
    share.setAttribute('aria-haspopup', 'menu');
    share.setAttribute('aria-expanded', String(shareWasOpen));
    share.setAttribute('aria-controls', 'bench-report-share-menu');
    share.setAttribute('aria-label', 'Share this result');
    share.title = 'Share';
    const shareChev = svgEl('svg', { class: 'model-picker-chevron', viewBox: '0 0 24 24', 'aria-hidden': 'true' });
    shareChev.append(svgEl('path', { d: 'M6 9l6 6 6-6' }));
    share.append(svgIcon('share'), shareChev);
    const shareMenu = el('div', 'export-list');
    shareMenu.id = 'bench-report-share-menu';
    shareMenu.setAttribute('role', 'menu');
    shareMenu.hidden = !shareWasOpen;
    const refused = benchShareRefusal(s);
    const uploaded = benchUploadOf(s.id);
    const onBoard = uploaded && uploaded.state === 'published' && uploaded.link ? uploaded.link : '';
    for (const [fmt, label] of [['picture', 'PNG'],
                                ['community', onBoard ? 'Open on Community Benchmarks' : 'Community benchmarks']]) {
      const opt = el('button', null, label);
      opt.type = 'button';
      opt.setAttribute('role', 'menuitem');
      opt.dataset.format = fmt;
      if (fmt === 'community' && refused) {
        opt.disabled = true;
        opt.title = refused;
      }
      shareMenu.append(opt);
    }
    wireExportMenuEl(share, shareMenu, (fmt) => {
      if (fmt === 'picture') benchShare([runs[0]]);
      else if (fmt === 'community' && onBoard) window.open(onBoard, '_blank', 'noopener');
      else if (fmt === 'community') openShareDialog(s, $('bench-report-share'));
    });
    shareWrap.append(share, shareMenu);
    actions.append(shareWrap);
    const expWrap = el('div', 'export-menu');
    const exp = el('button', 'btn btn-icon export-toggle');
    exp.type = 'button';
    exp.id = 'bench-report-export';
    exp.setAttribute('aria-haspopup', 'menu');
    exp.setAttribute('aria-expanded', String(expWasOpen));
    exp.setAttribute('aria-controls', 'bench-report-export-menu');
    exp.setAttribute('aria-label', 'Export this result');
    exp.title = 'Export';
    const chev = svgEl('svg', { class: 'model-picker-chevron', viewBox: '0 0 24 24', 'aria-hidden': 'true' });
    chev.append(svgEl('path', { d: 'M6 9l6 6 6-6' }));
    exp.append(svgIcon('export'), chev);
    const expMenu = el('div', 'export-list');
    expMenu.id = 'bench-report-export-menu';
    expMenu.setAttribute('role', 'menu');
    expMenu.hidden = !expWasOpen;
    for (const [fmt, label] of [['png', 'PNG'], ['json', 'JSON'], ['shareable', 'Shareable JSON']]) {
      const opt = el('button', null, label);
      opt.type = 'button';
      opt.setAttribute('role', 'menuitem');
      opt.dataset.format = fmt;
      expMenu.append(opt);
    }
    wireExportMenuEl(exp, expMenu, (fmt) => {
      if (fmt === 'png') {
        benchSavePng([runs[0]]);
      } else if (fmt === 'json') {
        const blob = new Blob([JSON.stringify(runs[0].data, null, 2)], { type: 'application/json' });
        benchDownloadBlob(blob, 'benchmark-' + s.id + '.json');
      } else if (fmt === 'shareable') {
        benchSaveShareable(s);
      }
    });
    expWrap.append(exp, expMenu);
    actions.append(expWrap);
    if (registry && registry.canControl) {
      if (benchConfirm === s.id) {
        const yes = el('button', 'btn btn-icon btn-danger');
        yes.type = 'button';
        yes.setAttribute('aria-label', 'Remove result');
        yes.title = 'Remove this result';
        yes.disabled = !!benchBusy;
        yes.append(svgIcon('close'));
        yes.addEventListener('click', () => doBenchRemove(s));
        const no = el('button', 'btn btn-icon btn-ok');
        no.type = 'button';
        no.setAttribute('aria-label', 'Keep this result');
        no.title = 'Keep this result';
        no.append(svgIcon('check'));
        no.addEventListener('click', () => { benchConfirm = null; renderBench(); });
        actions.append(yes, no);
      } else {
        const rm = el('button', 'btn btn-icon');
        rm.type = 'button';
        rm.setAttribute('aria-label', 'Remove this result');
        rm.title = 'Remove';
        rm.append(svgIcon('trash'));
        rm.disabled = !!benchBusy;
        rm.addEventListener('click', () => { benchConfirm = s.id; renderBench(); });
        actions.append(rm);
      }
    }
  }
  if (two && runs.every((r) => r.data)
      && benchReportCards(runs).cards.some((m) => m.key !== 'prefillOffDisk')) {
    const share = el('button', 'btn btn-icon');
    share.type = 'button';
    share.setAttribute('aria-label', 'Share a picture of this comparison');
    share.title = 'Share';
    share.append(svgIcon('share'));
    share.addEventListener('click', () => { benchShare(runs); });
    const savePng = el('button', 'btn btn-icon');
    savePng.type = 'button';
    savePng.setAttribute('aria-label', 'Save a picture of this comparison as PNG');
    savePng.title = 'Save PNG';
    savePng.append(svgIcon('export'));
    savePng.addEventListener('click', () => { benchSavePng(runs); });
    actions.append(share, savePng);
  }
  if (benchReport.error) box.append(el('p', 'plan-msg is-err', benchReport.error));

  const chips = el('div', 'bench-runs');
  runs.forEach((r, i) => {
    const s = r.summary;
    const chip = el('div', 'bench-run-chip');
    chip.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')));
    const text = el('div');
    text.append(el('b', null, benchSetupWords(s)));
    const builds = benchBuilds(r.data || s);
    const machList = r.data && Array.isArray(r.data.machines) && r.data.machines.length
      ? benchMachinesSummary(r).join(' + ') : null;
    text.append(el('span', null, [machList, fmtSecSince(s.startedAt || 0),
      s.finishedAt && s.startedAt ? 'took ' + fmtDuration(s.finishedAt - s.startedAt) : null,
      builds.length ? (builds.length > 1 ? 'builds ' : 'build ') + builds.join(', ') : null,
      s.status !== 'done' ? benchStatusWord(s.status) : null]
      .filter(Boolean).join(' · ')));
    if (s.error) text.append(el('span', 'bench-run-error', s.error));
    const upload = benchUploadEl(benchUploadOf(r.id));
    if (upload) text.append(upload);
    chip.append(text);
    chips.append(chip);
  });
  box.append(chips);

  const ranOn = [];
  runs.forEach((r, i) => {
    if (r.data) ranOn.push(benchRanOnCard(r, two ? i : -1));
  });
  if (!two) ranOn.forEach((c) => box.append(c));

  const { targets, mixedScheme, cards: measures } = benchReportCards(runs);
  if (mixedScheme) {
    const older = runs.find((r) => benchPromptScheme(r.summary) === 'run-id');
    box.append(el('p', 'plan-msg', 'Decode is not compared: ' + benchRunWords(older)
      + ' opened each prompt with its run\'s id, so the two runs wrote different text.'));
  }
  if (targets.length) {
    const pair = el('div', 'bench-two');
    const rowAt = (r, L, x) => benchReportRow(r, L, x);
    const hashesAt = (x, same) => (two ? targets.filter((L) => {
      const a = rowAt(runs[0], L, x), b = rowAt(runs[1], L, x);
      return a && b && a.textHash && b.textHash && (a.textHash === b.textHash) === same;
    }) : []);
    const legendOf = (items) => {
      const legend = el('span', 'bench-legend');
      for (const [kind, words] of items) {
        const item = el('span');
        item.append(el('span', 'bench-swatch is-' + kind), document.createTextNode(words));
        legend.append(item);
      }
      return legend;
    };
    for (const m of measures) {
      const card = el('section', 'panel bench-card');
      const h = el('div', 'panel-head bench-card-head');
      const same = m.key === 'tokensPerSecond' ? hashesAt(m.text, true) : [];
      const other = m.key === 'tokensPerSecond' ? hashesAt(m.text, false) : [];
      const textWords = [same.length ? ' · the same text at ' + same.map(fmtTokens).join(', ') : '',
        other.length ? ' · other text at ' + other.map(fmtTokens).join(', ') : ''].join('');
      h.append(el('h2', null, m.title), el('span', 'bench-card-note', m.note + textWords));
      if (m.kinds) h.append(legendOf(m.kinds.map((k) => [k, BENCH_TEXT_WORD[k]])));
      else if (two) h.append(legendOf(runs.map((r, i) => [i ? 'b' : 'a', benchRunWords(r)])));
      card.append(h, benchBarsSvg(m.groups, m.unit, m.kinds || undefined));
      pair.append(card);
    }
    const perfTurns = [];
    const seenPerfTurns = new Set();
    runs.forEach((r, i) => {
      for (const p of r.summary.performance || []) {
        const why = p && p.steps && p.steps.turns;
        const k = (two ? i + ':' : '') + (why || '');
        if (why && !seenPerfTurns.has(k)) {
          seenPerfTurns.add(k);
          perfTurns.push([r, i, why]);
        }
      }
    });
    box.append(pair);
    for (const [r, i, why] of perfTurns) {
      const line = el('p', 'plan-msg');
      if (two) line.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')), document.createTextNode(' ' + benchRunWords(r) + ' \u2014 '));
      line.append(document.createTextNode('Took turns: ' + why));
      box.append(line);
    }
    const crowd = benchAtOnceCard(runs, two);
    if (crowd) box.append(crowd);
  }

  const pair = el('div', 'bench-two');
  const setIds = [...new Set(runs.flatMap((r) => (r.summary.intelligence || []).map((x) => x.set)))];
  if (setIds.length) {
    const card = el('section', 'panel bench-card');
    const h = el('div', 'panel-head bench-card-head');
    const sets = runs.flatMap((r) => r.summary.intelligence || []);
    const asked = sets.some((i) => !benchIsScore(i));
    const thinking = asked ? runs.map((r) => (r.data && r.data.tests && r.data.tests.intelligence
      ? (r.data.tests.intelligence.thinking ? 'thinking on' : 'thinking off') : null)).filter(Boolean) : [];
    h.append(el('h2', null, 'Scores'), el('span', 'bench-card-note', [
      asked ? 'correct of asked' : null,
      sets.some(benchIsScore) ? 'mean NLL \u00b1 its standard error, nats a token, lower is closer' : null,
    ].concat([...new Set(thinking)]).filter(Boolean).join(' · ')));
    card.append(h);
    const head = ['Set'].concat(runs.map((r) => (two ? benchRunWords(r) : 'Score')));
    const rows = setIds.map((id) => {
      const label = (runs.map((r) => (r.summary.intelligence || []).find((x) => x.set === id))
        .find(Boolean) || {}).label || id;
      return [label].concat(runs.map((r) => {
        const i = (r.summary.intelligence || []).find((x) => x.set === id);
        if (!i || !i.asked) return '';
        const n = el('span', 'mono');
        const status = r.summary.status;
        n.append(document.createTextNode(benchScoreText(i, status) + ' '));
        if (benchIsScore(i)) {
          if (!benchSetCut(i, status) && benchNllText(i)) n.append(el('span', 'dim', fmtInt(i.tokens) + ' tokens'));
        } else if (!benchSetCut(i, status)) {
          n.append(el('span', 'dim', fmtInt(i.correct) + ' of ' + fmtInt(i.asked)
            + (i.unanswered ? ' · ' + i.unanswered + ' no answer' : '')));
        }
        return { text: n };
      }));
    });
    card.append(benchTable(head, rows));
    pair.append(card);
  }
  if (two) {
    const card = benchShiftCard(runs);
    if (card) pair.append(card);
  }
  const last = runs[runs.length - 1];
  const wrong = [];
  if (last && last.data && last.data.items) {
    for (const [set, items] of Object.entries(last.data.items)) {
      for (const it of items || []) if (it.ok === false) wrong.push(Object.assign({ set }, it));
    }
  }
  if (wrong.length) {
    const card = el('section', 'panel bench-card');
    const h = el('div', 'panel-head bench-card-head');
    h.append(el('h2', null, 'What it got wrong'), el('span', 'bench-card-note',
      (two ? benchRunWords(last) + ' · ' : '') + 'the words each score was read from'));
    card.append(h);
    const list = el('div', 'bench-wrong-list');
    const shown = benchReport.showAll ? wrong : wrong.slice(0, 8);
    for (const it of shown) {
      const row = el('div', 'bench-wrong');
      row.append(el('span', 'mono', it.id));
      const ans = el('span', 'mono');
      ans.append(document.createTextNode(it.answer + ' → '), el('span', 'bench-got', it.got || 'no answer'));
      row.append(ans, el('span', 'bench-said', it.said || ''));
      list.append(row);
    }
    card.append(list);
    if (wrong.length > shown.length) {
      const more = el('button', 'btn bench-more', 'Show all ' + fmtInt(wrong.length));
      more.type = 'button';
      more.addEventListener('click', () => { benchReport.showAll = true; renderBench(); });
      card.append(more);
    }
    pair.append(card);
  }
  if (pair.childNodes.length) box.append(pair);
  if (two && ranOn.length) {
    const fold = el('details', 'bench-ran-fold');
    fold.append(el('summary', null, 'What each ran on'));
    ranOn.forEach((c) => fold.append(c));
    box.append(fold);
  }
}

function benchCrowdAlone(run, target, text) {
  const arm = run.summary.atOnce || [];
  if (!arm.length) return null;
  const match = arm.find((a) => a.target === target && (text === null || benchTextOf(a) === text)
    && measured(a.aloneMean) !== null);
  if (match) return measured(match.aloneMean);
  const p = benchReportRow(run, target, text);
  return p ? measured(p.tokensPerSecond) : null;
}

function benchAtOnceCard(runs, two) {
  const allRows = runs.flatMap((r) => r.summary.atOnce || []);
  if (!allRows.length) return null;
  const targets = [...new Set(allRows.map((a) => a.target).filter((t) => measured(t) !== null))].sort((a, b) => a - b);
  const multiTarget = targets.length > 1;
  const coded = allRows.some((a) => benchTextOf(a) === 'code');
  const head = [];
  if (multiTarget) head.push('Prompt');
  head.push('Streams');
  if (coded) head.push('Text');
  if (two) head.push('Run');
  head.push('Aggregate', 'Per stream', 'Scaling');
  const rows = [];
  const without = [];
  const turnsNotes = [];
  const seenTurns = new Set();
  runs.forEach((r, i) => {
    const arm = r.summary.atOnce || [];
    if (!arm.length) { without.push([r, i]); return; }
    const whoOf = () => {
      if (!two) return '';
      const s = el('span');
      s.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')), document.createTextNode(' ' + benchRunWords(r)));
      return s;
    };
    const groups = new Map();
    for (const g of arm) {
      const k = g.target + ':' + benchTextOf(g);
      if (!groups.has(k)) groups.set(k, { target: g.target, text: benchTextOf(g), items: [] });
      groups.get(k).items.push(g);
      const turnKey = (two ? i + ':' : '') + (g.steps && g.steps.turns ? g.steps.turns : '');
      if (g.steps && g.steps.turns && !seenTurns.has(turnKey)) {
        seenTurns.add(turnKey);
        turnsNotes.push([r, i, g.steps.turns]);
      }
    }
    const ordered = [...groups.values()].sort((a, b) => (a.target - b.target)
      || ((a.text === 'code' ? 1 : 0) - (b.text === 'code' ? 1 : 0)));
    for (const grp of ordered) {
      const alone = benchCrowdAlone(r, grp.target, grp.text);
      const pushRow = (streams, agg, per, ratio) => {
        const cells = [];
        if (multiTarget) cells.push({ text: fmtTokens(grp.target), cls: 'v' });
        cells.push({ text: fmtInt(streams), cls: 'v' });
        if (coded) cells.push({ text: BENCH_TEXT_WORD[grp.text] || grp.text, cls: 'v' });
        if (two) cells.push({ text: whoOf() });
        cells.push(
          { text: fmtRate(agg), cls: 'v' },
          { text: fmtRate(per), cls: 'v' },
          { text: measured(ratio) === null ? '' : '\u00d7' + fmtDec(ratio, 2), cls: 'v' },
        );
        rows.push(cells);
      };
      if (alone !== null) pushRow(1, alone, alone, 1);
      grp.items.slice().sort((a, b) => (a.requests || 0) - (b.requests || 0)).forEach((g) => {
        const agg = measured(g.totalTokensPerSecond);
        const per = measured(g.perStreamTokensPerSecond) !== null
          ? measured(g.perStreamTokensPerSecond)
          : (agg !== null && g.requests > 0 ? agg / g.requests : null);
        const ratio = measured(g.ratio) !== null ? measured(g.ratio)
          : (agg !== null && alone ? agg / alone : null);
        pushRow(g.requests, agg, per, ratio);
      });
    }
  });
  if (!rows.length) return null;
  const card = el('section', 'panel bench-card');
  const h = el('div', 'panel-head bench-card-head');
  const note = (!multiTarget && targets.length ? 'at ' + fmtTokens(targets[0]) + ' prompt · ' : '')
    + 'steady-state decode tok/s';
  h.append(el('h2', null, 'Concurrent decode'), el('span', 'bench-card-note', note));
  card.append(h, benchTable(head, rows, 'bench-at-once-table'));
  for (const [r, i, why] of turnsNotes) {
    const line = el('p', 'plan-msg');
    if (two) line.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')), document.createTextNode(' ' + benchRunWords(r) + ' \u2014 '));
    line.append(document.createTextNode('Took turns: ' + why));
    card.append(line);
  }
  for (const [r, i] of without) {
    const line = el('p', 'plan-msg');
    if (two) line.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')), document.createTextNode(' '));
    line.append(document.createTextNode(benchRunWords(r) + ' ran no concurrent requests.'));
    card.append(line);
  }
  return card;
}

function benchScoreShift(first, second) {
  const firstById = new Map((first || []).filter((x) => x && Array.isArray(x.lp)).map((x) => [x.id, x]));
  const shifts = [];
  let both = 0, compared = 0, firstNll = 0;
  for (const y of second || []) {
    const x = y && Array.isArray(y.lp) ? firstById.get(y.id) : null;
    if (!x) continue;
    both++;
    if (x.lp.length !== y.lp.length) continue;
    compared++;
    x.lp.forEach((v, k) => {
      shifts.push(v - y.lp[k]);
      firstNll -= v;
    });
  }
  const n = shifts.length;
  if (!n) return { both, compared };
  const mean = shifts.reduce((a, b) => a + b, 0) / n;
  const se = Math.sqrt(shifts.reduce((a, d) => a + (d - mean) * (d - mean), 0) / n) / Math.sqrt(n);
  return { both, compared, tokens: n, mean, se, relative: firstNll > 0 ? (100 * mean) / (firstNll / n) : null };
}

function benchSigned(v, d) {
  return (v < 0 ? '\u2212' : '+') + fmtDec(Math.abs(v), d);
}

function benchShiftCard(runs) {
  const [a, b] = runs;
  if (!a.data || !b.data) return null;
  const ids = (a.summary.intelligence || []).filter(benchIsScore).map((i) => i.set)
    .filter((id) => (b.summary.intelligence || []).some((i) => i.set === id && benchIsScore(i)));
  const rows = [], apart = [];
  for (const id of ids) {
    const label = ((a.summary.intelligence || []).find((i) => i.set === id) || {}).label || id;
    const shift = benchScoreShift((a.data.items || {})[id], (b.data.items || {})[id]);
    if (!shift.both) continue;
    if (!shift.tokens) {
      apart.push(label);
      continue;
    }
    const cases = el('span', 'mono');
    cases.append(document.createTextNode(fmtInt(shift.compared) + ' of ' + fmtInt(shift.both) + ' '),
      el('span', 'dim', fmtInt(shift.tokens) + ' tokens'));
    rows.push([label,
      { text: benchSigned(shift.mean, 5) + ' \u00b1 ' + fmtDec(shift.se, 5), cls: 'mono' },
      { text: shift.relative === null ? '' : benchSigned(shift.relative, 2) + '%', cls: 'mono' },
      { text: Math.abs(shift.mean) <= 2 * shift.se ? 'no change' : shift.mean > 0 ? 'worse' : 'better',
        cls: 'bench-shift-read' },
      { text: cases }]);
  }
  if (!rows.length && !apart.length) return null;
  const card = el('section', 'panel bench-card bench-shift');
  const h = el('div', 'panel-head bench-card-head');
  h.append(el('h2', null, 'Paired shift'), el('span', 'bench-card-note',
    'the second run\u2019s NLL less the first\u2019s, token by token, nats a token'));
  const legend = el('span', 'bench-legend');
  runs.forEach((r, i) => {
    const item = el('span');
    item.append(el('span', 'bench-swatch is-' + (i ? 'b' : 'a')),
      document.createTextNode((i ? 'second' : 'first') + ' \u00b7 ' + benchRunWords(r)));
    legend.append(item);
  });
  h.append(legend);
  card.append(h);
  if (rows.length) card.append(benchTable(['Set', 'Shift', 'Relative', 'Reads as', 'Cases compared'], rows));
  for (const label of apart) {
    card.append(el('p', 'plan-msg', label + ' is not compared: no case scored the same number of tokens in both runs.'));
  }
  return card;
}

function benchFormatRange(range, single, fmt, unit, positiveOnly = false) {
  const valid = (v) => v !== null && (!positiveOnly || v > 0);
  const lo = measured(range && range.min);
  const hi = measured(range && range.max);
  if (valid(lo) && valid(hi)) {
    const a = fmt(lo);
    const b = fmt(hi);
    return (a === b ? a : a + '\u2013' + b) + (unit ? ' ' + unit : '');
  }
  const v = measured(single);
  return valid(v) ? fmt(v) + (unit ? ' ' + unit : '') : null;
}

function benchLiveMetricText(range, current, fmt, unit, positiveOnly = false) {
  const valid = (v) => v !== null && (!positiveOnly || v > 0);
  const lo = measured(range && range.min);
  const hi = measured(range && range.max);
  const cur = measured(current);
  const suffix = unit ? ' ' + unit : '';
  if (valid(cur)) {
    const now = fmt(cur) + suffix;
    if (valid(lo) && valid(hi)) {
      const a = fmt(lo);
      const b = fmt(hi);
      if (a !== b) return now + ' (' + a + '\u2013' + b + ')';
    }
    return now;
  }
  return benchFormatRange(range, current, fmt, unit, positiveOnly);
}

function benchMachineClockText(m) {
  return benchFormatRange(m && m.gpuClockMHzRange, m && m.gpuClockMHz, fmtInt, 'MHz', true);
}

function benchMachineThermalsText(m) {
  const cpu = benchFormatRange(m && m.cpuTempCRange, m && m.cpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
  const gpu = benchFormatRange(m && m.gpuTempCRange, m && m.gpuTempC, (v) => fmtDec(v, 1), '\u00b0C');
  const parts = [cpu ? 'CPU ' + cpu : null, gpu ? 'GPU ' + gpu : null].filter(Boolean);
  return parts.length ? parts.join(' \u00b7 ') : null;
}

function benchClusterMetricText(machines, getter) {
  const list = Array.isArray(machines) ? machines : [];
  const items = [];
  for (const m of list) {
    const value = getter(m);
    if (!value) continue;
    items.push([m.name || (m.node && m.node.friendlyName) || m.nodeId || 'machine', value]);
  }
  if (!items.length) return null;
  if (list.length <= 1) return items[0][1];
  return items.map(([who, value]) => who + ': ' + value).join('; ');
}

function benchRanOnCard(r, index) {
  const d = r.data;
  const s = r.summary;
  const card = el('section', 'panel bench-card');
  const h = el('div', 'panel-head bench-card-head');
  if (index >= 0) h.append(el('span', 'bench-swatch is-' + (index ? 'b' : 'a')));
  h.append(el('h2', null, 'What it ran on'), el('span', 'bench-card-note',
    (index >= 0 ? benchRunWords(r) + ' · ' : '') + 'each machine as it reported itself while serving'));
  card.append(h);
  const leadMachine = (d.machines || []).find((m) => m.leads) || null;
  const ctx = leadMachine && leadMachine.instance && measured(leadMachine.instance.ctx);
  const specRows = [...new Set((s.performance || []).filter((p) => p.specPrefill).map((p) => fmtTokens(p.target)))];
  const facts = [
    ['Context', ctx ? fmtInt(ctx) + ' tokens' : null],
    ['Generated', d.tests && d.tests.performance ? fmtInt(d.tests.performance.generationTokens) + ' per prompt' : null],
    ['Thinking', d.tests && d.tests.intelligence ? (d.tests.intelligence.thinking ? 'On' : 'Off') : null],
    ['Spec prefill', specRows.length ? 'ran at ' + specRows.join(', ') : null],
    ...benchSettingsFacts(d).filter((f) => !(f[0] === 'Spec prefill' && specRows.length)),
    ['GPU clock', benchClusterMetricText(d.machines || [], benchMachineClockText)],
    ['Thermals', benchClusterMetricText(d.machines || [], benchMachineThermalsText)],
    ['Leader', s.leader],
    ['Ran from', s.ranOn],
  ].filter((f) => f[1]);
  const grid = el('dl', 'bench-facts');
  for (const [k, v] of facts) {
    const div = el('div', 'bench-fact');
    div.append(el('dt', null, k), el('dd', null, v));
    grid.append(div);
  }
  card.append(grid);
  const nameOf = (id) => {
    const m = (d.machines || []).find((x) => x.nodeId === id);
    return m ? m.name : null;
  };
  const linkWords = (m) => {
    const out = [];
    const cables = m.tp && Array.isArray(m.tp.cables) ? m.tp.cables : [];
    const unused = m.tp && Array.isArray(m.tp.cablesUnused) ? m.tp.cablesUnused : [];
    if (m.tp && (cables.length > 1 || unused.length)) {
      const links = new Map();
      const linkOf = (x) => {
        const key = x.rank + '>' + x.peerRank;
        if (!links.has(key)) links.set(key, { peerRank: x.peerRank, peer: null, on: [], left: 0, found: 0 });
        return links.get(key);
      };
      for (const c of cables) {
        const l = linkOf(c);
        l.on.push(c);
        if (!l.peer && c.peer) {
          const far = (d.machines || []).find((x) => x !== m && x.tp && Array.isArray(x.tp.cables)
            && x.tp.cables.some((y) => y.mine === c.peer));
          if (far) l.peer = far.name || (far.node || {}).friendlyName || null;
        }
      }
      for (const u of unused) {
        const l = linkOf(u);
        if (u.cable !== null && u.cable !== undefined) l.left++;
        if (measured(u.found) !== null) l.found = Math.max(l.found, u.found);
      }
      for (const l of links.values()) {
        const total = Math.max(l.on.length + l.left, l.found);
        const short = total > l.on.length;
        const rates = fmtCableRates(l.on.map((c) => ({
          bps: measured(c.linkGbps) !== null ? c.linkGbps * 1e9 : null })));
        const kind = (l.on[0] && l.on[0].linkLayer) || m.tp.linkLayer;
        out.push([links.size > 1 ? 'to ' + (l.peer || 'rank ' + l.peerRank) : null, m.tp.transport,
                  kind ? (short || l.on.length < 2 ? '' : l.on.length + ' \u00d7 ') + kind : null,
                  rates, short ? l.on.length + ' of ' + total + ' cables' : null]
          .filter(Boolean).join(' · '));
      }
    } else if (m.tp) {
      out.push([m.tp.transport, m.tp.rdmaDevice, m.tp.linkLayer,
                measured(m.tp.linkGbps) !== null ? m.tp.linkGbps + ' Gb/s' : null]
        .filter(Boolean).join(' · '));
    }
    for (const peersOf of Object.values(m.connections || {})) {
      for (const [peer, paths] of Object.entries(peersOf || {})) {
        const p = (paths || [])[0];
        if (!p || m.tp) continue;
        out.push([nameOf(peer) ? 'to ' + nameOf(peer) : null, p.transport, p.port || p.via]
          .filter(Boolean).join(' · '));
      }
    }
    return out.filter(Boolean).join('; ');
  };
  const rows = (d.machines || []).map((m) => {
    const inst = m.instance || {};
    const node = m.node || {};
    const name = el('span', 'bench-mname');
    name.append(benchRingIcon(m.leads ? 'lead' : 'part'), document.createTextNode(m.name || node.friendlyName || m.nodeId));
    return [
      { text: name },
      [node.chipId, measured(m.memoryPhysicalBytes) !== null ? fmtBytes(m.memoryPhysicalBytes) : null]
        .filter(Boolean).join(' · '),
      m.leads ? 'Leads' : (inst.role === 'worker' ? 'Worker' : (inst.role || '')),
      inst.layers || '',
      inst.tpExperts ? inst.tpExperts.count + ' of ' + inst.tpExperts.of : '',
      linkWords(m),
      benchPeakMemory(m),
      benchMachineClockText(m) || '',
      benchMachineThermalsText(m) || '',
      m.build && m.build.git ? String(m.build.git).replace(/^jucee-supervisor-/, '') : '',
    ];
  });
  if (rows.length) {
    card.append(benchTable(['Machine', 'Hardware', 'Role', 'Layers', 'Experts', 'Link', 'Peak memory',
                            'GPU clock', 'Temperatures', 'Build'],
                           rows, 'bench-machines-table'));
  }
  const launches = benchLaunches(d);
  if (launches.length) {
    const more = el('details', 'bench-entry');
    more.append(el('summary', null, 'Launch settings'));
    for (const [who, words] of launches) {
      if (launches.length > 1) more.append(el('h4', 'bench-entry-machine', who));
      more.append(el('pre', 'code', benchLaunchText(words)));
    }
    card.append(more);
  } else if (d.entry) {
    const more = el('details', 'bench-entry');
    more.append(el('summary', null, 'Saved model settings'));
    more.append(el('pre', 'code', d.entry));
    card.append(more);
  }
  return card;
}

function benchLaunches(d) {
  const out = [];
  for (const m of (d && d.machines) || []) {
    const inst = m.instance || {};
    const who = m.name || (m.node || {}).friendlyName || m.nodeId || '';
    if (Array.isArray(inst.launch) && inst.launch.length) out.push([who, inst.launch]);
    for (const r of inst.ranks || []) {
      if (Array.isArray(r.launch) && r.launch.length) out.push([who + ' \u00b7 rank ' + r.seat, r.launch]);
    }
  }
  return out;
}

function benchLaunchText(words) {
  const lines = [];
  for (const word of words) {
    const w = String(word);
    const shown = w.charAt(0) === '/' ? w.slice(w.lastIndexOf('/') + 1) : w;
    if (!lines.length || /^--?[A-Za-z]/.test(shown)) lines.push(shown);
    else lines[lines.length - 1] += ' ' + shown;
  }
  return lines.join('\n');
}

function wireBench() {
  $('bench-stop').addEventListener('click', () => doBenchStop());
  $('bench-compare').addEventListener('click', () => {
    if (ui.benchCompare.length === 2) benchOpenReport(ui.benchCompare);
  });
  $('bench-history-search').addEventListener('input', (e) => {
    ui.benchQuery = e.target.value;
    ui.benchPage = 0;
    renderBench();
  });
  $('bench-history-ctx').addEventListener('change', (e) => {
    ui.benchCtx = e.target.value;
    ui.benchPage = 0;
    renderBench();
  });
  $('bench-report-back').addEventListener('click', () => {
    benchReport = null;
    benchConfirm = null;
    renderBench();
  });
  $('bench-edit').addEventListener('click', () => {
    ui.benchEditing = !ui.benchEditing;
    renderBench();
  });
  $('bench-gen').addEventListener('change', (e) => {
    ui.benchTests.gen = parseInt(e.target.value, 10) || 128;
    benchTestsSave();
    renderBench();
  });
  $('bench-repeats').addEventListener('change', (e) => {
    ui.benchTests.repeats = parseInt(e.target.value, 10) || 1;
    benchTestsSave();
    renderBench();
  });
  $('bench-at-once').addEventListener('change', (e) => {
    ui.benchTests.atOnce = parseInt(e.target.value, 10) || 1;
    benchTestsSave();
    renderBench();
  });
  $('bench-thinking').addEventListener('change', (e) => {
    ui.benchTests.thinking = !!e.target.checked;
    benchTestsSave();
    renderBench();
  });
}

const BENCH_SETUP_KEY = 'ds4-console-bench-setup';
const SETUP_FIELDS = ['selected', 'blend', 'placement', 'node', 'members', 'leaderPicked'];
function setupNow() {
  const o = {};
  for (const k of SETUP_FIELDS) o[k] = Array.isArray(ui[k]) ? ui[k].slice() : ui[k];
  return o;
}
function benchSetupSave() {
  if (!ui.benchSetupOn) return;
  ui.benchSetup = setupNow();
  try { localStorage.setItem(BENCH_SETUP_KEY, JSON.stringify(ui.benchSetup)); } catch (e) { }
}
function benchSetupSwap(toBench) {
  if (toBench === !!ui.benchSetupOn) return;
  if (toBench) {
    ui.launchSetup = setupNow();
    let kept = ui.benchSetup || null;
    if (!kept) {
      try { kept = JSON.parse(localStorage.getItem(BENCH_SETUP_KEY) || 'null'); } catch (e) { kept = null; }
    }
    Object.assign(ui, ui.launchSetup, kept && typeof kept === 'object' ? kept : {});
    ui.benchSetupOn = true;
    benchSetupSave();
  } else {
    benchSetupSave();
    ui.benchSetupOn = false;
    if (ui.launchSetup) Object.assign(ui, ui.launchSetup);
  }
  syncPlacement();
}

function setTab(tab) {
  if (!TABS[tab]) return;
  if (tab === 'topology') peersAbsent = false;
  if (tab === 'logs') {
    ui.logsFollow = true;
    const box = $('logs-text');
    if (box) {
      const toEnd = () => { box.scrollTop = box.scrollHeight; };
      toEnd();
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(toEnd);
      setTimeout(toEnd, 60);
    }
  }
  ui.tab = tab;
  benchSetupSwap(tab === 'bench');
  benchLendCluster();
  if (tab === 'engine') {
    buildEngineSheet();
    if (!engineLoading && !engineIsDirty() && !engineSaving) openEngineSheet();
  }
  if (tab === 'bench') benchResultsAt = 0;
  if (tab === 'logs' || tab === 'metrics' || tab === 'requests' || tab === 'models'
      || tab === 'bench') tick();
  document.body.dataset.tab = tab;
  for (const btn of document.querySelectorAll('.rail-btn[role="tab"]')) {
    const on = btn.dataset.tab === tab;
    btn.setAttribute('aria-selected', String(on));
    btn.tabIndex = on ? 0 : -1;
  }
  writeUrlState(tab);
  renderAll();
}

const THEMES = [
  { id: 'citrus', name: 'Citrus', scheme: 'dark', sw: ['#4A4037', '#FF8A3D'] },
  { id: 'light', name: 'Coconut', scheme: 'light', sw: ['#F2F4F7', '#1A5FD0'] },
  { id: 'dark', name: 'Blueberry', scheme: 'dark', sw: ['#2A3A4C', '#3D8BFF'] },
  { id: 'grape', name: 'Grape', scheme: 'dark', sw: ['#3B2F52', '#8B5CF6'] },
  { id: 'raspberry', name: 'Raspberry', scheme: 'dark', sw: ['#3A3740', '#FF484F'] },
  { id: 'plum', name: 'Plum', scheme: 'dark', sw: ['#5A2E5E', '#FF484F'] },
  { id: 'watermelon', name: 'Watermelon', scheme: 'dark', sw: ['#2F6B45', '#FF5C7A'] },
  { id: 'strawberry', name: 'Strawberry', scheme: 'light', sw: ['#FFE0E5', '#E0365F'] },
];
const DEFAULT_THEME = THEMES.find((theme) => theme.id === 'citrus');

function themeById(id) { return THEMES.find((t) => t.id === id) || null; }

function currentTheme() {
  const root = document.documentElement;
  return themeById(root.dataset.palette || root.dataset.theme) || DEFAULT_THEME;
}

function applyTheme(id) {
  const t = themeById(id) || DEFAULT_THEME;
  const root = document.documentElement;
  root.dataset.theme = t.scheme;
  if (t.id === 'light' || t.id === 'dark') delete root.dataset.palette;
  else root.dataset.palette = t.id;
  const background = getComputedStyle(root).getPropertyValue('--bg').trim();
  if (background) document.querySelector('meta[name="theme-color"]').content = background;
}

function syncThemeToggle() {
  const btn = $('theme-toggle');
  const t = currentTheme();
  btn.title = 'Theme: ' + t.name;
  const pop = $('theme-pop');
  if (!pop.childElementCount) {
    for (const th of THEMES) {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'theme-row';
      row.setAttribute('role', 'menuitemradio');
      row.dataset.themeId = th.id;
      row.innerHTML = '<span class="theme-sw" aria-hidden="true"><i style="background:' + th.sw[0]
        + '"></i><i style="background:' + th.sw[1] + '"></i></span><span class="theme-name">'
        + th.name + '</span><span class="theme-check" aria-hidden="true">\u2713</span>';
      pop.appendChild(row);
    }
  }
  for (const row of pop.querySelectorAll('.theme-row')) {
    row.setAttribute('aria-checked', String(row.dataset.themeId === t.id));
  }
}

function setThemeOpen(open) {
  $('theme-pop').hidden = !open;
  $('theme-toggle').setAttribute('aria-expanded', String(open));
}

function initTheme() {
  const forced = params.get('theme');
  if (themeById(forced)) {
    applyTheme(forced);
    return;
  }
  let saved = null;
  try { saved = localStorage.getItem('ds4-console-theme'); } catch (e) { }
  applyTheme(saved);
}

function clusterNodes() {
  const selfMem = measured(sup && sup.host ? sup.host.memoryAvailableBytes : null);
  const selfGpu = measured(sup && sup.host ? sup.host.gpuBudgetBytes : null);
  const selfTotal = measured(sup && sup.host ? sup.host.memoryPhysicalBytes : null);
  const selfHostBody = (sup && sup.host) || {};
  const out = [{ id: selfId() || 'self', name: selfId() ? nodeLabel(selfId()) : 'this machine',
                 host: selfHost(), memFree: selfMem, gpu: selfGpu, memTotal: selfTotal,
                 ceiling: measured(selfHostBody.memoryCeilingBytes),
                 guardFree: measured(selfHostBody.memoryGuardAvailableBytes),
                 diskFree: measured(selfHostBody.modelsDiskFreeBytes ?? selfHostBody.diskFreeBytes),
                 diskFloor: nodeDiskFloor(selfHostBody),
                 reclaimable: measured(selfHostBody.modelsSliceCacheBytes) || 0, self: true }];
  const self = selfId();
  ((peers && Array.isArray(peers.peers)) ? peers.peers : []).forEach((p) => {
    if (p.self || p.offline || !p.host) return;
    if (self && peerNodeId(p) === self) return;
    if (out.some((n) => n.id === peerNodeId(p))) return;
    if (!p.probe || p.probe.answered !== true) return;
    const ph = (p.probe && p.probe.supervisor && p.probe.supervisor.host) || {};
    const pid = peerNodeId(p);
    const ident = nodeIdentity(pid);
    out.push({ id: pid, name: ident.friendlyName || p.name || nodeLabel(pid), host: p.host, port: p.port,
               memFree: measured(ph.memoryAvailableBytes),
               gpu: measured(ph.gpuBudgetBytes),
               memTotal: measured(ph.memoryPhysicalBytes),
               ceiling: measured(ph.memoryCeilingBytes),
               guardFree: measured(ph.memoryGuardAvailableBytes),
               diskFree: measured(ph.modelsDiskFreeBytes ?? ph.diskFreeBytes),
               diskFloor: nodeDiskFloor(ph),
               reclaimable: measured(ph.modelsSliceCacheBytes) || 0, self: false });
  });
  return out;
}

function selfHost() {
  const selfPeer = ((peers && peers.peers) || []).find((p) => p.self);
  return (selfPeer && selfPeer.host) || '127.0.0.1';
}

const API_HINT = 'This address lists the cluster’s models and routes requests to the Mac running them. Press to copy.';

function lanAddress(payload) {
  const interfaces = payload?.host?.interfaces;
  const usable = (Array.isArray(interfaces) ? interfaces : [])
    .filter((i) => i && i.up && !i.loopback && i.ipv4 && !/^169\.254\./.test(i.ipv4)
      && (i.kind === 'ethernet' || i.kind === 'wifi'));
  const pick = usable.find((i) => i.kind === 'ethernet') || usable[0];
  return pick ? pick.ipv4 : null;
}

function apiAddress() {
  const members = (peers?.peers || []).filter((p) => p.nodeId && (p.self || p.member === true))
    .sort((a, b) => a.nodeId < b.nodeId ? -1 : a.nodeId > b.nodeId ? 1 : a.port - b.port);
  for (const m of members) {
    const payload = m.self ? sup : m.probe?.supervisor;
    const chost = payload && typeof payload.clusterHost === 'string' ? payload.clusterHost.trim().toLowerCase() : '';
    if (chost && payload.clusterHostActive === true && m.port) {
      return 'http://' + chost + '.local:' + m.port + '/v1';
    }
  }
  if (sup && typeof sup.clusterHost === 'string' && sup.clusterHost.trim() && sup.clusterHostActive === true) {
    const port = location.port || (location.protocol === 'https:' ? '443' : '80');
    return 'http://' + sup.clusterHost.trim().toLowerCase() + '.local:' + port + '/v1';
  }
  const anchor = members[0];
  if (anchor) {
    const payload = anchor.self ? sup : anchor.probe?.supervisor;
    const host = payload?.apiHost || lanAddress(payload) || (anchor.self ? null : anchor.host);
    if (host && anchor.port) return 'http://' + host.replace(/\.$/, '').toLowerCase() + ':' + anchor.port + '/v1';
  }
  const loopback = /^(localhost|127\.0\.0\.1|\[::1\])$/i.test(location.hostname);
  const host = loopback ? (lanAddress(sup) || selfHost()) : location.hostname;
  const port = location.port || (location.protocol === 'https:' ? '443' : '80');
  return 'http://' + host + ':' + port + '/v1';
}

async function copyText(text, where) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try { await navigator.clipboard.writeText(text); return true; } catch (_) { }
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.opacity = '0';
  (where || document.body).append(area);
  area.select();
  area.setSelectionRange(0, text.length);
  let copied = false;
  try { copied = document.execCommand('copy'); } catch (_) { copied = false; }
  area.remove();
  return copied;
}

async function copyApiAddress(e) {
  const button = (e && e.currentTarget) || $('api-addr');
  const address = button.dataset.address || apiAddress();
  const copied = await copyText(address);
  button.classList.toggle('is-done', copied);
  button.classList.toggle('is-error', !copied);
  button.title = copied ? 'Copied' : 'This browser would not copy it. The address is ' + address;
  clearTimeout(ui.apiCopyTimer);
  ui.apiCopyTimer = setTimeout(() => {
    button.classList.remove('is-done', 'is-error');
    button.title = API_HINT;
  }, 2000);
}

function rowContext(row) {
  const entry = row || {};
  const ctx = entry.ctx || (row && row.gguf && row.gguf.contextLength) || 0;
  return measured(ctx) || 0;
}

function modelSizeLine(g) {
  const res = measured(g && g.residentBytes);
  const diskOnly = measured(g && g.diskOnlyBytes);
  const file = measured(g && g.fileBytes);
  if (diskOnly > 0 && res > 0) {
    return fmtBytes(res) + ' resident \u00b7 ' + fmtBytes(file) + ' on disk';
  }
  return file !== null && file > 0 ? fmtBytes(file) : null;
}

const GIB = 1024 * 1024 * 1024;

function blendEntry() {
  if (!ui.blend) return null;
  return modelRows().find((m) => m.blend && m.id === ui.blend) || null;
}

function blendMachineMatch(node, name) {
  if (!node || !name) return false;
  if (node.self) {
    return name === 'this machine' || name === node.name || name === node.id;
  }
  return name === node.name || name === node.id;
}

function blendSpread(m, mach) {
  const count = (mach || []).length || 1;
  const mode = m.mode === 'helper' ? 'Co-Prefill' : m.mode;
  return mode + ' across ' + count + (count === 1 ? ' machine' : ' machines');
}

function clearRunStream() {
  ui.streamRun = null;
  ui.streamRunFor = null;
}

function clearRunCtx() {
  ui.ctxRun = null;
  ui.ctxRunFor = null;
  closeCtxCombo();
}

function selectBlend(m) {
  if (!m || !m.blend) return;
  clearRunStream();
  clearRunCtx();
  setPlacement(m.mode === 'pipeline' || m.mode === 'tensor' || m.mode === 'helper' ? m.mode : 'single', true);
  setStrategyAuto(false);
  ui.blend = m.id;
  saveBlend(ui.blend);
  ui.selected = m.blend;
  saveSelected(ui.selected);
  ui.members = null;
  ui.node = null;
  ui.leaderPicked = false;
  ui.pickerOpen = false;
  invalidateRegistry();
  renderAll();
}

function dropBlend() {
  if (!ui.blend) return;
  ui.blend = null;
  saveBlend(null);
}

function syncBlendFromPayload() {
  if (!ui.blend) return;
  const b = blendEntry();
  if (!b) { dropBlend(); return; }
  const prevModel = ui.selected;
  ui.selected = b.blend;
  saveSelected(ui.selected);
  const mode = b.mode === 'pipeline' || b.mode === 'tensor' || b.mode === 'helper' ? b.mode : 'single';
  setStrategyAuto(false);
  if (ui.placement !== mode) {
    clearRunStream();
    clearRunCtx();
    ui.placement = mode;
    if (ui.benchSetupOn) benchSetupSave();
    else try { localStorage.setItem('ds4-console-placement', mode); }
    catch (e) { }
    syncPlacement();
  } else if (prevModel !== ui.selected) {
    clearRunStream();
    clearRunCtx();
  } else if (ui.streamRun !== null && ui.streamRunFor === ui.selected) {
    const last = planLast.get('main');
    if (last && last.launchStreamsOffered === false) clearRunStream();
  }
}

function syncSelectedFromPayload() {
  if (!ui.selected || ui.blend || !registry) return;
  if (modelRows().some((r) => r.configured && r.id === ui.selected)) return;
  if (selfRunningId() === ui.selected) return;
  clearRunCtx();
  ui.selected = null;
  saveSelected(null);
}

const planAsks = new Map();
const planLast = new Map();
let planWorldAt = 0;
const planBusy = new Map();
const planNext = new Map();
const planLatest = new Map();

function planChoice(extra) {
  const beside = launchBesideRuns();
  const forcedSingle = !ui.blend && beside && offeredNodes().length <= 1;
  return Object.assign({
    model: ui.selected || null,
    blend: ui.blend || null,
    placement: forcedSingle ? 'single' : ui.placement,
    mode: shownPlacement(),
    members: beside ? planNodes().map((n) => n.id) : (ui.members || null),
    node: ui.node || null,
    leaderPicked: !!ui.leaderPicked || beside,
    streamRun: ui.selected && ui.streamRunFor === ui.selected && ui.streamRun !== null
      ? ui.streamRun === true : null,
    ctx: ui.selected && ui.ctxRunFor === ui.selected && ui.ctxRun > 0 ? ui.ctxRun : null,
    ngramTables: ui.selected && ui.ngramRunFor === ui.selected && ui.ngramRun ? ui.ngramRun : null,
  }, extra || {});
}

function planBody(choice) {
  if (!MOCK) return choice;
  return Object.assign({ world: { sup, state, peers, registry, catalog, scan, benchResults, peerInfo } },
    choice);
}

function planFire(kind, key, choice, ask) {
  ask.pending = true;
  planBusy.set(kind, key);
  const asked = Date.now();
  let changed = false;
  postJSON('plan', planBody(choice))
    .then((a) => {
      if (!a || !a.plan) return;
      const text = JSON.stringify(a);
      if (text !== ask.text) { ask.text = text; ask.answer = a; changed = true; }
      if (kind !== 'bench' && planLatest.get(kind) === key) {
        planLast.set(kind, ask.answer);
        if (kind === 'main' && a.launchStreamsOffered === false
            && ui.streamRun !== null && ui.streamRunFor === ui.selected) {
          clearRunStream();
          changed = true;
        }
      }
    })
    .catch(() => { })
    .finally(() => {
      ask.at = asked;
      ask.pending = false;
      planBusy.delete(kind);
      const next = planNext.get(kind);
      planNext.delete(kind);
      if (next && next.key === planLatest.get(kind)) {
        const nask = planAsks.get(next.key);
        if (nask && !nask.pending && nask.at < planWorldAt) planFire(kind, next.key, next.choice, nask);
      }
      if (!changed || planLatest.get(kind) !== key) return;
      if (kind !== 'bench-preview') renderAll();
      else if (ui.tab === 'bench' && ui.pickerOpen && ui.modelHover) renderBench();
    });
}

function planPending(kind) {
  const ask = planAsks.get(planLatest.get(kind));
  return !!ask && !ask.answer;
}

function pickerRowsAuto() {
  const run = ui.tab === 'bench' || launchBesideRuns() || freeNodes().length ? null : liveRun();
  return !run && !ui.blend && (!selectedRow() || (ui.placementAuto && ui.tab !== 'bench'));
}

function planAnswer(kind, extra) {
  const choice = planChoice(kind === 'main'
    ? Object.assign({ rows: pickerRowIds(), rowsAuto: pickerRowsAuto() }, extra) : extra);
  const key = kind + '|' + JSON.stringify(choice);
  const used = Date.now();
  let ask = planAsks.get(key);
  planLatest.set(kind, key);
  if (!ask) {
    ask = { at: -1, answer: null, text: '', pending: false, used };
    planAsks.set(key, ask);
    if (planAsks.size > 64) {
      const latest = new Set(planLatest.values());
      let oldest = null;
      let oldestUsed = Infinity;
      for (const [k, v] of planAsks) {
        if (v.pending || latest.has(k) || v.used >= oldestUsed) continue;
        oldest = k;
        oldestUsed = v.used;
      }
      if (oldest) planAsks.delete(oldest);
    }
  }
  ask.used = used;
  if (!ask.pending && ask.at < planWorldAt) {
    if (planBusy.has(kind)) planNext.set(kind, { key, choice });
    else planFire(kind, key, choice, ask);
  }
  return ask.answer || (kind === 'bench' || kind === 'bench-preview' ? null : planLast.get(kind)) || null;
}

function planNow(extra) {
  return postJSON('plan', planBody(planChoice(extra)));
}

const planShapes = new WeakMap();
function planOf(answer) {
  if (!answer || !answer.plan) return null;
  let shaped = planShapes.get(answer);
  if (shaped) return shaped;
  const p = answer.plan;
  shaped = Object.assign({}, p, {
    per: new Map((p.per || []).map((e) => [e.id, e])),
    leftOut: new Set(p.leftOut || []),
    model: p.model ? (modelRows().find((r) => r.id === p.model) || null) : null,
    kvCache: answer.kvCache || 0,
    ceilings: new Map((answer.ceilings || []).map((c) => [c.id, c.ceiling])),
  });
  planShapes.set(answer, shaped);
  return shaped;
}

function planDrawn(kind, extra) {
  return planOf(planAnswer(kind, extra)) || emptyPlan(extra && extra.mode);
}

function emptyPlan(mode = shownPlacement()) {
  return {
    mode, per: new Map(), issues: [], nodes: [],
    blocks: 0, bytes: 0, model: selectedRow(), ok: true, leftOut: new Set(), kvCache: 0,
    ceilings: new Map(),
  };
}

function mainAnswer() {
  return planAnswer('main');
}

function clusterNodeById(id) {
  return id ? (clusterNodes().find((n) => n.id === id) || null) : null;
}

function leaderNode() {
  const a = mainAnswer();
  return a ? clusterNodeById(a.leader) : null;
}

function pickedLeaderId() {
  const a = mainAnswer();
  return a ? a.picked : (ui.node || null);
}

function blendNames() {
  const b = blendEntry();
  if (!b) return null;
  return (Array.isArray(b.machines) ? b.machines : []).map((n) => n.name)
    .filter((name) => name && name.length);
}

function planNodes() {
  if (ui.blend) {
    const names = blendNames();
    if (!names) return clusterNodes();
    const nodes = clusterNodes();
    const out = [];
    for (const name of names) {
      const n = nodes.find((m) => blendMachineMatch(m, name));
      if (n && !out.some((x) => x.id === n.id)) out.push(n);
    }
    return out;
  }
  const nodes = offeredNodes();
  if (!ui.members) return nodes;
  return nodes.filter((n) => ui.members.indexOf(n.id) >= 0);
}

function offeredNodes() {
  const busy = launchBesideRuns() ? runningNodeIds() : null;
  return clusterNodes().filter((n) => !busy || !busy.has(n.id));
}

function streamsOffered(row) {
  return !!row && row.streamsOffered !== false;
}

function entrySlicedHolders(m) {
  return (m && Array.isArray(m.slicedHolders)) ? m.slicedHolders.filter((h) => h && (h.nodeId || h.name)) : [];
}

function peerHasSliceOf(row) {
  if (!row || !row.id) return false;
  if (entrySlicedHolders(row).length > 0) return true;
  const list = (peers && Array.isArray(peers.peers)) ? peers.peers : [];
  for (const p of list) {
    if (!p || p.self || p.offline) continue;
    const pay = peerPayload(p);
    const sh = pay && pay.reachable ? pay.slicedHere : null;
    if (Array.isArray(sh) && sh.indexOf(row.id) >= 0) return true;
  }
  return false;
}

function isSlicedOnlyRow(row) {
  if (!row || row.onDisk) return false;
  if (Array.isArray(row.holders) && row.holders.length > 0) return false;
  return row.sliced === true || peerHasSliceOf(row);
}

function configStreamsOffered(row) {
  return streamsOffered(row) && (!isSlicedOnlyRow(row) || row.pipelineStreamsOffered !== false);
}

function placementRefusal() {
  const a = mainAnswer();
  return (a && a.refusal) || '';
}

async function preselectStrategy() {
  const pickedId = ui.selected;
  const presses = placementPresses;
  const led = [ui.node, ui.leaderPicked];
  if (!pickedId || ui.blend) return null;
  await loadBenchResults().catch(() => null);
  const a = await planNow({ auto: true }).catch(() => null);
  if (!a || ui.selected !== pickedId || placementPresses !== presses || ui.blend
      || ui.node !== led[0] || ui.leaderPicked !== led[1]) return null;
  if (!a.preselect) {
    setStrategyAuto(false);
    syncPlacement();
    renderAll();
    return null;
  }
  const { mode, leader } = a.preselect;
  if (mode === 'single' && leader && !(ui.tab === 'bench' && ui.leaderPicked)) setLeader(leader, false);
  setStrategyAuto(true);
  if (mode !== ui.placement) setPlacement(mode);
  renderAll();
  return mode;
}

function setLeader(id, picked = true) {
  const prev = ui.node;
  ui.leaderPicked = picked;
  if (ui.blend && !planNodes().some((n) => n.id === id)) dropBlend();
  ui.node = id;
  if (id !== prev) clearRunCtx();
  if (!ui.members) return;
  if (ui.members.indexOf(id) < 0) {
    ui.members = ui.members.concat([id]);
    clearRunStream();
    clearRunCtx();
  }
  const all = clusterNodes().map((n) => n.id);
  if (all.length && all.every((x) => ui.members.indexOf(x) >= 0)) ui.members = null;
}

function tapToggles() {
  return shownPlacement() !== 'single';
}

function memberHint(what) {
  if (shownPlacement() === 'helper' && freeNodes().length <= 2)
    return 'Tap to pick the main machine, then its helper; tap a picked one to swap them';
  if (tapToggles()) return 'Tap to ' + what + '; hold or right-click to lead from it';
  return 'Hold to ' + what;
}

function holdPress(id) {
  const mode = shownPlacement();
  if (mode === 'helper' && freeNodes().length <= 2) {
    const { main, helper } = helperPair();
    if (id === main) return;
    if (id === helper) { helperTap(id); return; }
    ui.node = id;
    ui.leaderPicked = true;
    ui.members = main ? [id, main] : [id];
    clearRunCtx();
    return;
  }
  if (tapToggles()) {
    if (ui.members && ui.members.indexOf(id) < 0) toggleMember(id);
    setLeader(id);
    return;
  }
  toggleMember(id);
}

function helperPair() {
  const offered = freeNodes().map((n) => n.id);
  const main = ui.node && offered.indexOf(ui.node) >= 0 ? ui.node : null;
  const ins = (ui.members || offered).filter((id) => offered.indexOf(id) >= 0 && id !== main);
  return { offered, main, helper: ins.length === 1 ? ins[0] : null };
}

function helperTap(id) {
  const { offered, main, helper } = helperPair();
  if (offered.indexOf(id) < 0) return;
  if (offered.length > 2) {
    toggleMember(id);
    return;
  }
  if (ui.blend) dropBlend();
  if ((id === main || id === helper) && main && helper) {
    ui.node = helper;
    ui.leaderPicked = true;
    ui.members = [helper, main];
    clearRunCtx();
    return;
  }
  if (!main || id === main) {
    ui.node = id;
    ui.leaderPicked = true;
    ui.members = [id];
    clearRunStream();
    clearRunCtx();
    return;
  }
  ui.members = [main, id];
  clearRunStream();
  clearRunCtx();
}

function helperSeed() {
  const { offered, main, helper } = helperPair();
  if (offered.length < 2) return;
  if (offered.length > 2) {
    if (main && (!ui.members || ui.members.length >= 2)) return;
    const lead = main || offered.slice().sort((a, b) => (nodeFree(b) - nodeFree(a)))[0];
    ui.node = lead;
    ui.leaderPicked = true;
    if (ui.members && ui.members.length < 2) ui.members = null;
    return;
  }
  if (main && helper) return;
  const lead = main || offered.slice().sort((a, b) => (nodeFree(b) - nodeFree(a)))[0];
  const rest = offered.filter((id) => id !== lead).sort((a, b) => nodeFree(b) - nodeFree(a));
  ui.node = lead;
  ui.leaderPicked = true;
  ui.members = [lead, rest[0]];
}

function nodeFree(id) {
  const n = clusterNodes().find((x) => x.id === id);
  return (n && n.memFree) || 0;
}

function toggleMember(id) {
  if (ui.blend) dropBlend();
  const all = clusterNodes();
  if (!all.some((n) => n.id === id)) return;
  const current = ui.members ? ui.members.slice() : all.map((n) => n.id);
  const at = current.indexOf(id);
  if (at >= 0) current.splice(at, 1);
  else current.push(id);
  clearRunStream();
  clearRunCtx();
  if (!current.length || current.length === all.length) {
    ui.members = null;
    return;
  }
  ui.members = current;
  if (!current.some((m) => m === ui.node)) {
    const rest = planNodes().slice().sort((a, b) => (b.memFree || 0) - (a.memFree || 0));
    ui.node = rest.length ? rest[0].id : null;
  }
}

function memberHold(fn) {
  let timer = 0, fired = false;
  let held = null;
  const begin = (e) => {
    if (e.touches && e.touches.length !== 1) return;
    fired = false;
    held = e.currentTarget;
    held.classList.add('is-holding');
    timer = setTimeout(() => {
      timer = 0; fired = true;
      if (held) held.classList.remove('is-holding');
      if (navigator.vibrate) navigator.vibrate(12);
      fn();
    }, 550);
  };
  const cancel = () => {
    if (timer) { clearTimeout(timer); timer = 0; }
    if (held) { held.classList.remove('is-holding'); held = null; }
  };
  return {
    arm: (el) => {
      el.addEventListener('touchstart', begin, { passive: true });
      el.addEventListener('touchmove', cancel, { passive: true });
      el.addEventListener('touchend', cancel, { passive: true });
      el.addEventListener('touchcancel', cancel, { passive: true });
      el.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        if (fired || timer) { cancel(); if (!fired) { fired = true; fn(); } return; }
        fn();
      });
    },
    swallowed: () => {
      if (!fired) return false;
      fired = false;
      return true;
    },
  };
}

function machineInterfaces(id) {
  const self = selfId();
  let host = null;
  if (self && id === self) {
    host = sup && sup.host;
  } else {
    const p = peerForNode(id);
    const info = p && peerReadState(p).ok ? peerPayload(p) : null;
    host = info && info.host;
  }
  return host && Array.isArray(host.interfaces) ? host.interfaces : null;
}

function pairLinkRate(aId, aIfaces, bId, bIfaces) {
  const self = selfId();
  if (self && bId === self && aId !== self) return pairLinkRate(bId, bIfaces, aId, aIfaces);
  return topoLinkSpeed(aIfaces, bIfaces, self && aId === self ? peerAddress(bId) : null);
}

function layerCount() {
  const row = selectedRow();
  const fromRow = row && row.gguf && row.gguf.blockCount;
  if (fromRow) return fromRow;
  const id = ui.selected;
  const entry = (registry && Array.isArray(registry.models) ? registry.models : [])
    .find((m) => m.id === id);
  return (entry && entry.gguf && entry.gguf.blockCount) || 0;
}

const MTP_ARCHS = ['glm5-next', 'glm-dsa', 'qwen4exp', 'mistral5'];
function mtpOfferedFor(row) {
  if (!row) return false;
  const arch = row.gguf && row.gguf.readable ? row.gguf.arch : '';
  return arch ? MTP_ARCHS.includes(arch) : row.mtp === true;
}

function supportLabel(id) {
  const s = String(id || '');
  return /dflash2/.test(s) ? 'DFlash 2 drafter' : /dfly2/.test(s) ? 'DFly2 drafter' : 'DSpark support';
}

function dsparkDraftFor(row) {
  return !!(row && row.mtpModel) && !dflashFamilyFor(row);
}

function dflashFamilyFor(row) {
  return !!(row && row.gguf &&
            ['deepseek41', 'glm5-next', 'glm-dsa', 'muse-spark', 'hy_v4_flash'].includes(modelArchFamily(row.gguf.arch)));
}

function dflashDraftFor(row) {
  return !!(row && row.mtpModel) && dflashFamilyFor(row);
}

function setRunNgrams(where) {
  ui.ngramRun = where === 'ssd' || where === 'ram' ? where : null;
  ui.ngramRunFor = ui.selected;
  renderPlanningTab();
  renderModelPicker();
}

function setRunStream(on) {
  ui.streamRun = on === true;
  ui.streamRunFor = ui.selected;
  clearCtxProbe();
  renderPlanningTab();
  renderModelPicker();
}

function setRunCtx(val, savedCtx) {
  const n = Math.round(Number(val));
  closeCtxCombo();
  if (!(n > 0) || (savedCtx > 0 && n === savedCtx)) {
    ui.ctxRun = null;
    ui.ctxRunFor = null;
  } else {
    ui.ctxRun = n;
    ui.ctxRunFor = ui.selected;
  }
  renderPlanningTab();
  renderModelPicker();
}

function shownPlacement() {
  if (ui.tab === 'bench' || launchBesideRuns()) {
    return (!ui.blend && offeredNodes().length <= 1) ? 'single' : ui.placement;
  }
  const run = liveRun();
  if (run) return run.mode;
  return (!ui.blend && offeredNodes().length <= 1) ? 'single' : ui.placement;
}

function syncPlacement() {
  const group = $('placement');
  if (!group) return;
  const run = ui.tab === 'bench' || launchBesideRuns() || freeNodes().length ? null : liveRun();
  const shared = (ui.blend ? planNodes() : offeredNodes()).length > 1 || !!(run && run.mode !== 'single');
  const shown = run ? run.mode : (shared ? ui.placement : 'single');
  group.hidden = !shared;
  for (const btn of group.querySelectorAll('[data-placement]')) {
    const kind = btn.dataset.placement;
    const offered = kind === 'single' || shared;
    btn.hidden = !offered;
    btn.disabled = !offered || !!run;
    btn.setAttribute('aria-checked', String(kind === shown));
    btn.tabIndex = (kind === shown && !btn.disabled) ? 0 : -1;
  }
  const picked = !!selectedRow();
  const auto = !run && !ui.blend && (ui.placementAuto || !picked) && ui.tab !== 'bench';
  $('strategy-label').textContent = auto ? 'Auto' : (STRATEGY_NAME[shown] || shown);
  $('strategy-auto').setAttribute('aria-pressed', String(auto));
  $('strategy-auto').disabled = !!run || !picked || !!ui.blend;
  const toggle = $('strategy-toggle');
  toggle.disabled = !!run || !picked;
  if ((run || !picked) && ui.strategyOpen) ui.strategyOpen = false;
  toggle.setAttribute('aria-expanded', String(!!ui.strategyOpen));
  $('strategy-menu').hidden = !ui.strategyOpen;
  toggle.title = run
    ? 'This run is ' + STRATEGY_NAME[run.mode] + '. Stop it to choose how the next launch is spread.'
    : !picked ? 'Pick a model first.'
    : auto ? 'Auto picked ' + (STRATEGY_NAME[shown] || shown) + ' for this model on these Macs.'
      : 'How this model is spread across your Macs, for the next launch only.';
  renderLaunchNote();
}

const STRATEGY_NAME = { single: 'Single', pipeline: 'Pipeline', tensor: 'Tensor', helper: 'Co-Prefill' };

function setStrategyAuto(on) {
  ui.placementAuto = on;
  try { localStorage.setItem('ds4-console-placement-auto', on ? '1' : '0'); } catch (e) { }
}

let placementPresses = 0;
function setPlacement(mode, persist, pressed) {
  if (mode !== 'single' && mode !== 'pipeline' && mode !== 'tensor' && mode !== 'helper') return;
  placementPresses++;
  dropBlend();
  if (mode !== ui.placement) {
    clearRunStream();
    clearRunCtx();
  }
  ui.placement = mode;
  if (pressed) setStrategyAuto(false);
  if (pressed && mode === 'helper') helperSeed();
  if (persist !== false) {
    if (ui.benchSetupOn) benchSetupSave();
    else try { localStorage.setItem('ds4-console-placement', mode); }
    catch (e) { }
  }
}

const RAIL_KEY = 'ds4-console-rail';

function setRailOpen(open) {
  document.body.classList.toggle('rail-closed', !open);
  const btn = $('rail-collapse');
  btn.setAttribute('aria-expanded', String(open));
  btn.setAttribute('aria-label', open ? 'Collapse sidebar' : 'Expand sidebar');
}

function wire() {
  wireCodingTerminal();
  wireReveals();
  for (const btn of document.querySelectorAll('.rail-btn[role="tab"]')) {
    btn.addEventListener('click', () => setTab(btn.dataset.tab));
  }
  let railSaved = null;
  try { railSaved = localStorage.getItem(RAIL_KEY); } catch (e) { }
  setRailOpen(railSaved !== 'closed');
  $('rail-update').addEventListener('click', doReleaseInstall);
  $('rail-notice-close').addEventListener('click', () => {
    const id = $('rail-notice') && $('rail-notice').dataset.noticeId;
    dismissRailNotice(id);
  });
  $('rail-notice-toggle').addEventListener('click', (e) => {
    e.stopPropagation();
    ui.noticePop = !ui.noticePop;
    renderNotice();
  });
  $('rail-notice-cta').addEventListener('click', (e) => {
    const href = $('rail-notice-cta').getAttribute('href') || '';
    if (href.startsWith('#') && RAIL_NOTICE_TABS.has(href.slice(1))) {
      e.preventDefault();
      setTab(href.slice(1));
      ui.noticePop = false;
      renderNotice();
    }
  });
  document.addEventListener('click', (e) => {
    if (!ui.noticePop) return;
    const wrap = $('rail-notice-wrap');
    if (wrap && !wrap.contains(e.target)) {
      ui.noticePop = false;
      renderNotice();
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ui.noticePop) {
      ui.noticePop = false;
      renderNotice();
    }
  });
  $('api-addr').addEventListener('click', copyApiAddress);
  $('rail-collapse').addEventListener('click', () => {
    const open = document.body.classList.contains('rail-closed');
    if (open) ui.noticePop = false;
    setRailOpen(open);
    renderNotice();
    try { localStorage.setItem(RAIL_KEY, open ? 'open' : 'closed'); } catch (e) { }
  });
  const chartViews = $('view-prefill').parentNode;
  for (const btn of chartViews.querySelectorAll('[role="radio"]')) {
    btn.addEventListener('click', () => {
      ui.chartView = btn.id.replace('view-', '');
      renderMetrics();
    });
  }
  chartViews.addEventListener('keydown', (e) => {
    const buttons = Array.from(chartViews.querySelectorAll('[role="radio"]'));
    const forward = e.key === 'ArrowRight' || e.key === 'ArrowDown';
    const back = e.key === 'ArrowLeft' || e.key === 'ArrowUp';
    if (!forward && !back && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    const current = Math.max(0, buttons.findIndex((b) => b.id === 'view-' + ui.chartView));
    const next = e.key === 'Home' ? 0
      : e.key === 'End' ? buttons.length - 1
      : (current + (forward ? 1 : -1) + buttons.length) % buttons.length;
    ui.chartView = buttons[next].id.replace('view-', '');
    renderMetrics();
    buttons[next].focus();
  });
  $('measure').addEventListener('change', (e) => { ui.chartMeasure = e.target.value; renderMetrics(); });
  $('scale').addEventListener('change', (e) => { ui.chartScale = e.target.checked ? 'log' : 'linear'; renderMetrics(); });
  wireExportMenu('export', exportMetrics);
  const tablist = document.querySelector('.rail-group[role="tablist"]');
  tablist.addEventListener('keydown', (e) => {
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]')).filter((b) => !b.hidden);
    const forward = e.key === 'ArrowDown' || e.key === 'ArrowRight';
    const back = e.key === 'ArrowUp' || e.key === 'ArrowLeft';
    if (!forward && !back && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    const current = Math.max(0, tabs.findIndex((b) => b.dataset.tab === ui.tab));
    const next = e.key === 'Home' ? 0
      : e.key === 'End' ? tabs.length - 1
      : (current + (forward ? 1 : -1) + tabs.length) % tabs.length;
    setTab(tabs[next].dataset.tab);
    tabs[next].focus();
  });
  $('theme-toggle').addEventListener('click', (e) => {
    e.stopPropagation();
    setThemeOpen($('theme-pop').hidden);
  });
  $('theme-pop').addEventListener('click', (e) => {
    const row = e.target.closest && e.target.closest('.theme-row');
    if (!row) return;
    applyTheme(row.dataset.themeId);
    syncThemeToggle();
    try { localStorage.setItem('ds4-console-theme', row.dataset.themeId); } catch (err) { }
    renderMachineChip();
    setThemeOpen(false);
  });
  document.addEventListener('click', (e) => {
    if ($('theme-pop').hidden) return;
    if (e.target.closest && e.target.closest('.theme-wrap')) return;
    setThemeOpen(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !$('theme-pop').hidden) setThemeOpen(false);
  });
  $('search').addEventListener('input', (e) => {
    ui.search = e.target.value;
    writeUrlState();
    renderRequests();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== $('search')
        && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) {
      e.preventDefault();
      if (ui.tab !== 'requests') setTab('requests');
      $('search').focus();
    }
  });
  ['touchstart', 'touchend', 'touchcancel'].forEach((type) =>
    document.addEventListener(type, () => { touchAt = Date.now(); }, { capture: true, passive: true }));
  document.addEventListener('mouseover', (e) => {
    const mark = tipMarkOf(e.target);
    if (mark) showTip(mark); else hideTip();
  });
  document.addEventListener('mouseout', (e) => {
    if (tipMarkOf(e.target) && !tipMarkOf(e.relatedTarget)) hideTip();
  });
  document.addEventListener('focusin', (e) => {
    const mark = tipMarkOf(e.target);
    if (mark) showTip(mark); else hideTip();
  });
  document.addEventListener('focusout', hideTip);
  document.addEventListener('scroll', hideTip, true);
  window.addEventListener('resize', hideTip);
  document.addEventListener('click', (e) => {
    if (tipMarkOf(e.target)) e.preventDefault();
  });
  $('filter-errors').addEventListener('change', (e) => {
    ui.errorsOnly = e.target.checked;
    writeUrlState();
    renderRequests();
  });
  $('req-client').addEventListener('change', (e) => {
    ui.reqClient = e.target.value;
    renderRequests();
  });
  wireExportMenu('req-export', exportRequests);
  {
    const group = $('placement');
    const buttons = () => Array.from(group.querySelectorAll('[data-placement]'));
    const items = () => [$('strategy-auto')].concat(buttons())
      .filter((b) => !b.hidden && !b.disabled);
    const openStrategy = (open) => {
      ui.strategyOpen = open;
      if (open && (ui.pickerOpen || ui.runsOpen)) {
        ui.pickerOpen = false;
        ui.runsOpen = false;
        renderModelPicker();
      }
      syncPlacement();
    };
    group.addEventListener('click', (e) => {
      const btn = e.target.closest ? e.target.closest('[data-placement]') : null;
      if (!btn) return;
      const before = ui.placement;
      ui.strategyOpen = false;
      leadFromFreeNode();
      setPlacement(btn.dataset.placement, undefined, true);
      if (ui.placement !== before && ui.tab !== 'topology' && ui.tab !== 'bench') setTab('topology');
      else {
        syncPlacement();
        renderModelPicker();
        if (ui.pickerOpen) renderPickerList();
        renderPlanningTab();
      }
      if (e.detail === 0 && !$('strategy-toggle').disabled) $('strategy-toggle').focus();
    });
    $('strategy-toggle').addEventListener('click', (e) => {
      openStrategy(!ui.strategyOpen);
      if (ui.strategyOpen && e.detail === 0) (items().find((b) => b.getAttribute('aria-checked') === 'true'
        || b.getAttribute('aria-pressed') === 'true') || items()[0])?.focus();
    });
    $('strategy-auto').addEventListener('click', (e) => {
      clearRunStream();
      clearRunCtx();
      setStrategyAuto(true);
      openStrategy(false);
      if (e.detail === 0) $('strategy-toggle').focus();
      preselectStrategy();
      if (ui.tab !== 'topology' && ui.tab !== 'bench') setTab('topology');
    });
    group.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && ui.strategyOpen) {
        e.preventDefault();
        openStrategy(false);
        $('strategy-toggle').focus();
        return;
      }
      const forward = e.key === 'ArrowDown';
      const back = e.key === 'ArrowUp';
      if (!forward && !back) return;
      e.preventDefault();
      if (!ui.strategyOpen) { $('strategy-toggle').click(); return; }
      const list = items();
      const at = list.indexOf(document.activeElement);
      list[(at + (forward ? 1 : -1) + list.length) % list.length]?.focus();
    });
    document.addEventListener('click', (e) => {
      if (!ui.strategyOpen) return;
      if (e.target.closest && e.target.closest('#placement')) return;
      openStrategy(false);
    });
  }
  $('logs-node').addEventListener('change', () => {
    ui.logsNode = $('logs-node').value;
    ui.logsFollow = true;
    renderLogs();
  });
  $('logs-voice').addEventListener('change', () => {
    ui.logsVoice = $('logs-voice').value;
    writeUrlState();
    ui.logsFollow = true;
    renderLogs();
  });
  $('logs-scope').addEventListener('change', () => {
    ui.logsAll = $('logs-scope').value === 'all';
    writeUrlState();
    logs = null;
    ui.logsFollow = true;
    renderLogs();
  });
  $('logs-follow').addEventListener('click', () => {
    ui.logsFollow = !ui.logsFollow;
    renderLogs();
  });
  $('logs-latest').addEventListener('click', () => {
    ui.logsFollow = true;
    renderLogs();
    $('logs-text').scrollTop = $('logs-text').scrollHeight;
  });
  $('logs-search').addEventListener('input', () => {
    ui.logsSearch = $('logs-search').value;
    writeUrlState();
    renderLogs();
  });
  $('logs-level').addEventListener('change', () => {
    ui.logsLevel = $('logs-level').value;
    writeUrlState();
    renderLogs();
  });
  $('logs-wrap').addEventListener('change', () => {
    $('logs-text').classList.toggle('logs-nowrap', !$('logs-wrap').checked);
    if (ui.logsFollow) $('logs-text').scrollTop = $('logs-text').scrollHeight;
  });
  $('logs-copy').addEventListener('click', copyLogLines);
  $('logs-export').addEventListener('click', exportLogLines);
  $('logs-text').addEventListener('scroll', () => {
    const box = $('logs-text');
    const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 24;
    if (!atEnd && ui.logsFollow) {
      ui.logsFollow = false;
      syncLogFollow();
    }
  });

  $('chat-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('chat-input');
    const text = input.value.trim();
    if ((!text && !chat.image) || chat.sending) return;
    const target = chatTarget();
    if ((isSupervisor(sup) || target.node) && target.inst && target.inst.state === 'starting') return;
    chat.follow = true;
    input.value = '';
    const image = chat.image;
    const thumb = chat.thumb;
    chat.image = null;
    chat.thumb = null;
    renderChatImage();
    sendChat(text, image, thumb);
  });
  $('chat-attach').append(svgIcon('image'));
  $('chat-image-clear').append(svgIcon('close'));
  actionFace($('chat-send'), 'Send');
  actionFace($('chat-stop'), 'Stop');
  actionFace($('bench-stop'), 'Stop');
  $('chat-attach').addEventListener('click', () => {
    if (!$('chat-attach').disabled) $('chat-image-file').click();
  });
  $('chat-image-file').addEventListener('change', async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (f) await chatImageAttach(f);
  });
  $('chat-input').addEventListener('paste', async (e) => {
    const files = Array.prototype.slice.call(((e.clipboardData || {}).files || []))
      .filter((f) => f.type && f.type.startsWith('image/'));
    if (!files.length) return;
    e.preventDefault();
    await chatImageAttach(files[0]);
  });
  $('chat-image-clear').addEventListener('click', () => {
    chat.image = null;
    chat.thumb = null;
    chat.imageMeta = '';
    renderChatImage();
  });
  $('chat-clear').append(svgIcon('trash'));
  $('chat-stop').addEventListener('click', () => {
    if (!chatAbort) return;
    chatStopReason = 'user';
    chatAbort.abort();
  });
  $('chat-target').addEventListener('change', () => {
    ui.chatRun = { lead: $('chat-target').value, mapPick: ui.node };
    renderChatMeta();
  });
  $('chat-omp').addEventListener('click', () => {
    const terminal = codingTerminalBridge();
    if (terminal) terminal.postMessage('open');
  });
  $('chat-clear').addEventListener('click', () => {
    if (chat.sending) return;
    chat.messages = [];
    chat.nodes = new WeakMap();
    chat.follow = true;
    try { localStorage.removeItem(CHAT_KEY); } catch (e) { }
    renderChatLog();
    renderChatMeta();
  });
  $('chat-input').addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
    e.preventDefault();
    if ($('chat-send').disabled) return;
    const form = $('chat-form');
    if (form.requestSubmit) form.requestSubmit();
    else form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  });

  const modelsClick = (event) => {
    const btn = event.target.closest ? event.target.closest('button[data-action]') : null;
    if (!btn) {
      const row = event.target.closest && event.target.closest('tr[data-model-id]');
      if (row) {
        const blend = modelRows().find((x) => x.blend && x.id === row.dataset.modelId);
        if (blend) { selectBlend(blend); return; }
        openConfig(row.dataset.modelId);
      }
      return;
    }
    if (btn.disabled) return;
    if (btn.dataset.action === 'run') {
      const blend = modelRows().find((x) => x.blend && x.id === btn.dataset.id);
      if (blend) selectBlend(blend);
      doRun(btn.dataset.id);
    }
    else if (btn.dataset.action === 'stop') doStop();
    else if (btn.dataset.action === 'remove-blend') askRemoveBlend(btn.dataset.id);
    else if (btn.dataset.action === 'remove-model') requestRemoveModel(btn.dataset.id);
    else if (btn.dataset.action === 'fetch') doFetch(btn.dataset.id);
    else if (btn.dataset.action === 'open-update') {
      openModelUpdateInDownloads(btn.dataset.target || btn.dataset.id);
    }
    else if (btn.dataset.action === 'update-fetch' || btn.dataset.action === 'switch-update') {
      const catItem = ((catalog && Array.isArray(catalog.items)) ? catalog.items : [])
        .find((i) => i.id === btn.dataset.id) || null;
      const upd = catItem && catItem.updateAvailable ? catItem.updateAvailable : null;
      const row = modelRows().find((r) => !r.blend && (r.id === btn.dataset.id
        || (upd && upd.currentFile && rowFile(r).toLowerCase() === upd.currentFile.toLowerCase()))) || null;
      if (upd) {
        askModelUpdate({
          id: (row && row.id) || btn.dataset.id,
          launchId: (row && row.id) || btn.dataset.id,
          targetId: upd.targetId || btn.dataset.id,
          row,
          upd,
          launchAfter: false,
        });
      } else {
        doFetch(btn.dataset.id);
      }
    }
    else if (btn.dataset.action === 'force-fetch') doFetch(btn.dataset.id, true);
    else if (btn.dataset.action === 'cancel-fetch') doCancelFetch();
    else if (btn.dataset.action === 'cancel-pull') doCancelPull(btn);
    else if (btn.dataset.action === 'drop-fetch') doDropFetch(btn.dataset.id);
    else if (btn.dataset.action === 'pause-fetch') doPauseFetch();
    else if (btn.dataset.action === 'config') openConfig(btn.dataset.id);
  };
  $('models-table').addEventListener('click', modelsClick);
  $('models-transfers-list').addEventListener('click', modelsClick);
  $('models-table').addEventListener('keydown', (event) => {
    if (!event.target.matches('tr[data-model-id]') || !['Enter', ' '].includes(event.key)) return;
    event.preventDefault();
    const id = event.target.dataset.modelId;
    const blend = modelRows().find((x) => x.blend && x.id === id);
    if (blend) {
      selectBlend(blend);
      Array.from($('models-table').rows).find((r) => r.dataset.modelId === id)?.focus();
      return;
    }
    openConfig(id);
    Array.from($('models-table').rows).find((r) => r.dataset.modelId === id)?.focus();
  });
  $('models-run').addEventListener('click', modelsClick);
  $('models-fetch-list').addEventListener('click', modelsClick);
  $('models-fetch-bar').addEventListener('click', modelsClick);

  const hfDialog = $('hf-token-dialog');
  const hfState = () => {
    const set = hfSaved !== null ? hfSaved : !!(catalog && catalog.hfToken === true);
    const state = $('hf-token-state');
    state.className = 'hf-token-state' + (set ? ' saved' : '');
    clear(state);
    state.append(set ? 'Token saved' : 'No token saved');
    if (set) {
      const remove = el('button', 'hf-token-remove', 'Remove');
      remove.type = 'button';
      remove.addEventListener('click', () => hfSave(''));
      state.append(remove);
    }
  };
  const hfSaveable = () => { $('hf-token-save').disabled = $('hf-token-value').value.trim() === ''; };
  $('hf-token-value').addEventListener('input', hfSaveable);
  const hfClose = () => closeDialog(hfDialog);
  $('models-token').addEventListener('click', () => {
    $('hf-token-value').value = '';
    hfSaveable();
    hfState();
    openDialog(hfDialog, $('models-token'));
    $('hf-token-value').focus();
  });
  const hfSave = async (token) => {
    $('hf-token-save').disabled = true;
    try {
      const answer = await postJSON('models/token', { token });
      hfSaved = !!(answer && answer.hfToken === true);
      hfWrote = true;
      if (catalog) catalog.hfToken = hfSaved;
      catalog = null;
      catalogPlan = null;
      catalogPlanKey = '';
      hfClose();
      invalidateFetch();
      renderModels();
    } catch (e) {
      $('hf-token-state').className = 'hf-token-state';
      $('hf-token-state').textContent = e.message;
    } finally {
      hfSaveable();
    }
  };
  $('hf-token-save').addEventListener('click', () => hfSave($('hf-token-value').value.trim()));
  $('hf-token-cancel').addEventListener('click', () => hfClose());
  $('blend-dialog-name').addEventListener('input', syncBlendSave);
  $('blend-dialog-save').addEventListener('click', () => doBlendSave());
  $('blend-dialog-cancel').addEventListener('click', closeBlendDialog);
  $('share-dialog-handle').addEventListener('input', shareInputChanged);
  $('share-dialog-note').addEventListener('input', shareInputChanged);
  $('share-dialog-send').addEventListener('click', () => doShareSend());
  $('share-dialog-cancel').addEventListener('click', closeShareDialog);
  $('share-dialog').addEventListener('close', shareDialogClosing);
  $('share-dialog').addEventListener('click', (e) => {
    if (e.target === $('share-dialog')) closeShareDialog();
  });
  $('remove-model-row').addEventListener('click', () => doRemoveModel(false));
  $('remove-model-files-go').addEventListener('click', () => doRemoveModel(true));
  $('remove-model-cancel').addEventListener('click', closeRemoveDialog);
  $('remove-model-dialog').addEventListener('click', (e) => {
    if (e.target === $('remove-model-dialog')) closeRemoveDialog();
  });
  $('remove-model-dialog').addEventListener('close', () => { ui.removeModel = null; });
  $('models-config').addEventListener('click', modelsClick);
  $('models-missing-clean').addEventListener('click', () => doCleanMissingModels());
  $('pull-weights-go').addEventListener('click', () => {
    const job = ui.pullWeights;
    closePullWeights();
    if (job) doRun(job.id, { pulled: true });
  });
  $('pull-weights-cancel').addEventListener('click', closePullWeights);
  $('pull-weights-dialog').addEventListener('click', (e) => {
    if (e.target === $('pull-weights-dialog')) closePullWeights();
  });
  $('pull-weights-dialog').addEventListener('close', () => { ui.pullWeights = null; });
  $('model-update-close').addEventListener('click', closeModelUpdate);
  $('model-update-go').addEventListener('click', () => { confirmModelUpdate(); });
  $('model-update-later').addEventListener('click', () => {
    if ($('model-update-later').disabled) return;
    const job = ui.modelUpdate;
    const skip = $('model-update-skip') && $('model-update-skip').checked;
    closeModelUpdate();
    if (!job || !job.launchAfter) return;
    if (skip) recordUpdateSkip(job.id, job.upd);
    else recordUpdateSnooze(job.id, job.upd);
    doRun(job.launchId || job.id, { skipUpdatePrompt: true });
  });
  $('model-update-keep').addEventListener('change', syncModelUpdateState);
  $('model-update-skip').addEventListener('change', syncModelUpdateState);
  $('model-update-dialog').addEventListener('click', (e) => {
    if (e.target === $('model-update-dialog')) closeModelUpdate();
  });
  $('model-update-dialog').addEventListener('close', () => { ui.modelUpdate = null; });
  $('topo-add-machines').hidden = !(MOCK || pageIsOwnWindow());
  $('topo-add-machines').addEventListener('click', () => { openAddMachines($('topo-add-machines')); });
  $('add-machines-close').addEventListener('click', closeAddMachines);
  $('add-machines-airdrop').addEventListener('click', sendByAirDrop);
  $('add-machines-go').addEventListener('click', () => { addMachine(); });
  $('add-machines-login').addEventListener('submit', (e) => { e.preventDefault(); addMachine(); });
  $('add-machines-back').addEventListener('click', addMachinesBack);
  $('add-machines-dialog').addEventListener('close', addMachinesClosed);
  $('add-machines-dialog').addEventListener('close', () => { renderSetup(); });
  $('setup-close').addEventListener('click', closeSetup);
  $('setup-dialog').addEventListener('close', () => {
    if ($('setup-dialog').open) return;
    setup.step = '';
    document.body.classList.remove('in-setup');
    setSetupWindow(false);
  });
  $('models-fetch-toggle').addEventListener('click', () => {
    ui.fetchOpen = true;
    ui.fetchTouched = true;
    ui.addOpen = false;
    invalidateFetch();
    renderModels();
  });
  $('models-installed-toggle').addEventListener('click', () => {
    ui.fetchOpen = false;
    ui.fetchTouched = true;
    if (ui.kind === 'blend') {
      ui.kind = 'configured';
      $('models-kind').value = 'configured';
      writeUrlState();
    }
    invalidateRegistry(); invalidateFetch(); renderModels();
  });
  $('models-blends-toggle').addEventListener('click', () => {
    ui.fetchOpen = false;
    ui.fetchTouched = true;
    ui.addOpen = false;
    lastAddSig = '';
    ui.kind = 'blend';
    writeUrlState();
    invalidateRegistry(); invalidateFetch(); renderModels();
  });

  $('models-add-toggle').addEventListener('click', () => {
    ui.addOpen = !ui.addOpen;
    invalidateRegistry();
    lastAddSig = '';
    if (ui.addOpen) doScan(); else renderModels();
  });
  $('models-empty-action').addEventListener('click', () => {
    if (!$('models-empty-action').hidden) setTab('topology');
  });
  $('add-cancel').addEventListener('click', () => {
    ui.addOpen = false;
    lastAddSig = '';
    renderModels();
    $('models-add-toggle').focus();
  });
  $('model-picker-toggle').addEventListener('click', (e) => {
    e.stopPropagation();
    ui.pickerOpen = !ui.pickerOpen;
    ui.pickerSearch = '';
    ui.pickerShowUnavailable = false;
    const search = $('model-picker-search');
    if (search) search.value = '';
    invalidateRegistry();
    if (ui.pickerOpen) {
      pollOnce().then((next) => {
        if (next.registry) {
          registry = next.registry;
          syncBlendFromPayload();
        }
        if (next.scan) scan = next.scan;
        if (next.catalog) catalog = next.catalog;
        if (ui.pickerOpen) renderPickerList();
        renderModelPicker();
      }).catch(() => {});
    }
    renderModelPicker();
    if (ui.pickerOpen) {
      renderPickerList();
      if (search && !touchLed()) search.focus();
    }
  });
  $('model-picker-search').addEventListener('input', () => {
    ui.pickerSearch = $('model-picker-search').value;
    renderPickerList();
  });
  $('model-picker-list').addEventListener('mouseleave', () => setModelHover(null));
  $('model-picker-list').addEventListener('click', (e) => {
    const more = e.target.closest ? e.target.closest('button[data-picker-more]') : null;
    if (more) {
      ui.pickerShowUnavailable = !ui.pickerShowUnavailable;
      renderPickerList();
      return;
    }
    const row = e.target.closest ? e.target.closest('button[data-id]') : null;
    if (!row) return;
    const blend = modelRows().find((x) => x.blend && x.id === row.dataset.id);
    if (blend) {
      selectBlend(blend);
      if (ui.tab !== 'topology' && ui.tab !== 'bench') setTab('topology');
      return;
    }
    dropBlend();
    clearRunCtx();
    ui.selected = row.dataset.id;
    saveSelected(ui.selected);
    const keepBenchNode = ui.tab === 'bench' && ui.leaderPicked && !!ui.node && !benchBusyNodeIds().has(ui.node);
    if (!keepBenchNode) {
      ui.leaderPicked = false;
      if (ui.tab === 'bench' && benchActivities().length > 0) {
        const free = freeNodes().sort((a, b) => (b.memFree || 0) - (a.memFree || 0));
        if (free.length) setLeader(free[0].id, true);
      } else if (!clusterRuns().some((r) => r.model === ui.selected)) {
        leadFromFreeNode();
      }
    }
    const picked = selectedRow();
    if (!keepBenchNode && picked && leaderLacksWeights(picked, leaderNode())) {
      const holder = (launchBesideRuns() ? freeNodes() : clusterNodes())
        .find((n) => !leaderLacksWeights(picked, n));
      if (holder) setLeader(holder.id, false);
    }
    preselectStrategy();
    ui.pickerOpen = false;
    invalidateRegistry();
    if (ui.tab !== 'topology' && ui.tab !== 'bench') setTab('topology');
    else renderAll();
  });
  $('model-launch').addEventListener('click', () => {
    const row = selectedRow();
    if (!row) {
      setActionError('No model selected');
      return;
    }
    if (ui.queuedLaunch) {
      ui.queuedLaunch = false;
      renderModelPicker();
      renderModels();
      return;
    }
    if (pressIsStop(row)) { doStop(); return; }
    if (stopIsPending()) { queueLaunch(); return; }
    doRun(row.id);
  });
  $('engine-save').addEventListener('click', (e) => {
    e.preventDefault();
    doEngineSave(e);
  });
  $('engine-form').addEventListener('submit', doEngineSave);
  const engineEdited = () => { engineSaved = ''; syncEngineActions(); };
  $('engine-form').addEventListener('input', engineEdited);
  $('engine-form').addEventListener('change', engineEdited);
  $('engine-retry').addEventListener('click', openEngineSheet);
  $('engine-folder-cancel').addEventListener('click', closeEngineFolderPicker);
  for (const dialog of document.querySelectorAll('dialog')) {
    dialog.addEventListener('close', () => giveFocusBack(dialog));
  }
  $('engine-folder-select').addEventListener('click', () => {
    const input = $('engine-kvDiskDir');
    if (input && engineFolderPath) { input.value = engineFolderPath; syncEngineActions(); }
    closeEngineFolderPicker();
  });
  $('engine-cancel').addEventListener('click', () => {
    if (!engineLoaded || engineSaving) return;
    fillEngineValues(Object.fromEntries(JSON.parse(engineBaseline)));
    engineError = ''; engineSaved = ''; syncEngineActions();
  });
  $('engine-reset').addEventListener('click', () => {
    if (!engineLoaded || engineLoading || engineSaving) return;
    for (const f of ENGINE_FIELDS) {
      const input = $('engine-' + f.key);
      if (!input || f.keepOnReset) continue;
      if (f.type === 'checkbox') input.checked = !!f.defaultOn;
      else input.value = '';
    }
    engineSaved = ''; syncEngineActions();
  });
  $('model-runs').addEventListener('click', (e) => {
    e.stopPropagation();
    ui.runsOpen = !ui.runsOpen;
    if (ui.runsOpen) ui.pickerOpen = false;
    renderModelPicker();
  });
  document.addEventListener('click', (e) => {
    if (!ui.runsOpen) return;
    if (e.target.closest && e.target.closest('#model-runs-pop')) return;
    ui.runsOpen = false;
    renderRunsMenu();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ui.runsOpen) { ui.runsOpen = false; renderRunsMenu(); }
  });
  document.addEventListener('click', (e) => {
    if (!ui.pickerOpen) return;
    if (e.target.closest && e.target.closest('.model-picker-wrap')) return;
    ui.pickerOpen = false;
    renderModelPicker();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ui.pickerOpen) {
      ui.pickerOpen = false;
      renderModelPicker();
    }
  });

  $('mach-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    ui.machOpen = !ui.machOpen;
    $('mach-pop').hidden = !ui.machOpen;
    $('mach-btn').setAttribute('aria-expanded', String(ui.machOpen));
  });
  document.addEventListener('click', (e) => {
    if (!ui.machOpen) return;
    if (e.target.closest && e.target.closest('.mach-wrap')) return;
    ui.machOpen = false;
    $('mach-pop').hidden = true;
    $('mach-btn').setAttribute('aria-expanded', 'false');
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ui.machOpen) {
      ui.machOpen = false;
      $('mach-pop').hidden = true;
      $('mach-btn').setAttribute('aria-expanded', 'false');
    }
    if (e.key === 'Escape' && ctxCombo.open) {
      closeCtxCombo();
      const r = $('plan-ctx');
      if (r && ctxCombo.state) syncPlanCtxRow(r, ctxCombo.state);
      const t = $('plan-ctx-trigger');
      if (t) t.focus();
    }
  });
  const closeCtxOutside = (e) => {
    if (!ctxCombo.open) return;
    if (e.target && e.target.closest && e.target.closest('#plan-ctx')) return;
    closeCtxCombo();
    const r = $('plan-ctx');
    if (r && ctxCombo.state) syncPlanCtxRow(r, ctxCombo.state);
  };
  document.addEventListener('pointerdown', closeCtxOutside);
  document.addEventListener('click', closeCtxOutside);
  document.addEventListener('focusin', closeCtxOutside);

  $('models-kind').addEventListener('change', () => {
    ui.kind = $('models-kind').value;
    writeUrlState();
    invalidateRegistry();
    renderModels();
  });
  $('banner').addEventListener('click', (e) => {
    const banner = $('banner');
    const shut = !!(e.target.closest && e.target.closest('#banner-close'));
    if (shut) {
      ui.bannerShut = banner.dataset.key || null;
      dismissPersistentBanner(ui.bannerShut);
    }
    else if (ui.staleBuild) { location.reload(); return; }
    const go = banner.dataset.go;
    if (go && !shut) {
      if (go.startsWith('sys:')) { sendSystemSettings(go.slice(4)); return; }
      setTab(go);
    }
    else if (banner.dataset.run) { ui.failoverSeen = banner.dataset.run; renderBanner(); }
    else if (actionErrorText()) setActionError(null);
    else renderBanner();
    if (shut) renderLaunchNote();
  });
  $('models-search').addEventListener('input', () => {
    ui.modelsSearch = $('models-search').value;
    writeUrlState();
    invalidateRegistry();
    renderModels();
  });
  window.addEventListener('beforeunload', (e) => {
    if (!configIsDirty() && !blendIsDirty() && !engineIsDirty()) return;
    e.preventDefault();
    e.returnValue = '';
  });
  $('models-config-form').addEventListener('submit', doConfigSave);
  $('models-config-form').addEventListener('input', syncConfigActions);
  $('models-config-form').addEventListener('change', syncConfigActions);
  $('config-rename').addEventListener('click', startRename);
  $('config-name-input').addEventListener('input', syncConfigActions);
  $('config-name-input').addEventListener('blur', () => leaveRename(false, false));
  $('config-name-input').addEventListener('keydown', (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Escape') { e.preventDefault(); leaveRename(true, true); }
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const save = $('config-save');
    if (configIsDirty() && !save.hidden && !save.disabled) save.click();
    else leaveRename(false, true);
  });
  $('blend-rename').addEventListener('click', startBlendRename);
  $('blend-save').addEventListener('click', doBlendRename);
  $('blend-cancel').addEventListener('click', () => leaveBlendRename(true, true));
  $('blend-name-input').addEventListener('input', () => {
    ui.blendRenameNote = '';
    ui.blendRenameTone = '';
    syncBlendRenameActions();
  });
  $('blend-name-input').addEventListener('blur', () => leaveBlendRename(false, false));
  $('blend-name-input').addEventListener('keydown', (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Escape') { e.preventDefault(); leaveBlendRename(true, true); }
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const save = $('blend-save');
    if (blendIsDirty() && !save.hidden && !save.disabled) save.click();
    else leaveBlendRename(false, true);
  });
  $('config-copy-path').addEventListener('click', async () => {
    const button = $('config-copy-path');
    let copied = false;
    try { await navigator.clipboard.writeText($('config-full-path').textContent); copied = true; }
    catch (_) { copied = false; }
    button.classList.toggle('is-done', copied);
    button.classList.toggle('is-error', !copied);
    showConfigCopy(button, copied ? 'Copied' : 'Copy failed', copied ? 'check' : 'close');
    clearTimeout(ui.configCopyTimer);
    ui.configCopyTimer = setTimeout(resetConfigCopyButton, 2000);
  });
  $('config-cancel').addEventListener('click', () => {
    ui.configBuiltFor = null;
    ui.configNote = '';
    invalidateRegistry();
    renderModels();
  });
  $('config-stream').addEventListener('change', () => {
    const on = $('config-stream').checked;
    const row = modelRows().find((r) => r.id === ui.configId && r.configured);
    const fullLayersOn = on && streamFullLayersOffered(row);
    $('config-stream-cache').disabled = !on;
    $('config-stream-cache').closest('label').hidden = !on;
    $('config-stream-layers').disabled = !fullLayersOn;
    $('config-stream-layers').closest('label').hidden = !fullLayersOn;
  });
  $('models-add-form').addEventListener('submit', doAdd);
  $('add-model').addEventListener('change', () => { syncAddHints(); });
  $('models-scan-list').addEventListener('change', (e) => {
    if (e.target && e.target.name === 'add-file') {
      $('add-model').value = e.target.value;
      syncAddHints();
      lastAddSig = '';
    }
  });

}

ui.selected = loadSelected();
ui.blend = loadBlend();
ui.benchTests = benchTestsLoad();
ui.benchCompare = [];
ui.benchQuery = '';
ui.benchCtx = '';
ui.benchSort = { key: 'started', dir: -1 };
ui.benchPage = 0;
try {
  const savedPlacement = localStorage.getItem('ds4-console-placement');
  if (savedPlacement) ui.placement = savedPlacement;
  ui.placementAuto = localStorage.getItem('ds4-console-placement-auto') === '1';
} catch (e) { }
initTheme();
syncThemeToggle();
syncPlacement();
seedControlsFromState();
wire();
wireBench();
wireLogin();
wireApiKey();
wirePortSection();
if ($('engine-apikey-value')) {
  $('engine-apikey-value').addEventListener('input', () => { apiKeyRemoving = false; apiKeySay(''); syncApiKeySetting(); });
  $('engine-apikey-save').addEventListener('click', () => { saveApiKey(false); });
  $('engine-apikey-new').addEventListener('click', () => {
    const b = $('engine-apikey-new');
    if (b.dataset.asking !== '1') {
      b.dataset.asking = '1';
      b.textContent = 'Log everyone out';
      b.classList.add('btn-stop');
      apiKeySay('A new key logs out every phone, browser and API client using this one, on every Mac of the cluster. '
        + 'Each logs in again with the new key.');
      return;
    }
    b.dataset.asking = '';
    b.textContent = 'New key';
    b.classList.remove('btn-stop');
    saveApiKey(true);
  });
  $('engine-apikey-toggle').addEventListener('click', () => {
    setApiKeyVisible($('engine-apikey-value').type === 'password');
  });
  $('engine-apikey-copy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('engine-apikey-value').value);
      $('engine-apikey-copy').classList.add('is-done');
    } catch (e) { }
  });
  $('engine-apikey-remove').addEventListener('click', () => { removeApiKey(); });
}
setTab(ui.tab);
chatRestore();
renderChatLog();
consumeLoginLink().finally(startPolling);
if (SETUP_ASKED) openSetup(null, true);
setInterval(checkConsoleVersion, 10000);
window.__ds4checkConsoleVersion = checkConsoleVersion;
window.__ds4peerUpdateAction = peerUpdateAction;
window.__ds4bytes = fmtBytes;
window.__ds4openSetup = openSetup;
window.__ds4portFollowCancel = () => { clearTimeout(portFollowTimer); portFollowTimer = null; };

})();
