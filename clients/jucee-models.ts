import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

function localPort(): number {
    try {
        const n = parseInt(readFileSync(join(homedir(), ".jucee", "port"), "utf8"), 10);
        return n > 0 && n < 65536 ? n : 47291;
    } catch {
        return [".jucee", ".ds4"].some((d) => existsSync(join(homedir(), d, "models.ini"))) ? 8000 : 47291;
    }
}

const PROVIDER = "jucee";
const LOG = join(homedir(), ".jucee", "agent-extension.log");
const ORIGIN = trimSlashes(
    process.env.JUCEE_ORIGIN || process.env.JUCEE_SUPERVISOR_URL || `http://127.0.0.1:${localPort()}`,
);
const REQUEST_TIMEOUT_MS = 8_000;
const PROBE_TIMEOUT_MS = 2_500;
const POLL_MS = Number(process.env.JUCEE_POLL_MS) || 5_000;
const MAX_OUTPUT_CEILING = 65_536;
const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

let servingUrl = normalizeBaseUrl(
    process.env.JUCEE_BASE_URL || process.env.JUCEE_SUPERVISOR_URL || ORIGIN,
);
let served: any[] = [];
let published = "";
let followed = "";
let polling = false;
let unreadable = false;
let timer: unknown;
let currentCtx: any;
let followedAgent: ExtensionAPI | undefined;
let testing = false;

function trimSlashes(value: string): string {
    return value.trim().replace(/\/+$/, "");
}

function normalizeBaseUrl(value: string): string {
    const trimmed = trimSlashes(value);
    return /\/v1$/i.test(trimmed) ? trimmed : `${trimmed}/v1`;
}

function log(message: string): void {
    try { appendFileSync(LOG, `${new Date().toISOString()} [${process.pid}] ${message}\n`); } catch { }
}

let apiKey = process.env.JUCEE_API_KEY || "";
async function refreshApiKey(): Promise<void> {
    if (process.env.JUCEE_API_KEY) { apiKey = process.env.JUCEE_API_KEY; return; }
    try {
        const response = await fetch(`${ORIGIN}/cluster/apikey`, {
            headers: { accept: "application/json" }, signal: AbortSignal.timeout(PROBE_TIMEOUT_MS),
        });
        if (response.status === 404) { apiKey = ""; return; }
        if (response.ok) apiKey = String((await response.json())?.apiKey || "");
    } catch { }
}
function keyMark(): string {
    let h = 0;
    for (const c of apiKey) h = (h * 31 + c.charCodeAt(0)) >>> 0;
    return apiKey ? `k${apiKey.length}.${h.toString(36)}` : "none";
}

async function getJson(url: string, timeoutMs: number): Promise<any> {
    const response = await fetch(url, {
        headers: apiKey
            ? { accept: "application/json", authorization: `Bearer ${apiKey}` }
            : { accept: "application/json" },
        signal: AbortSignal.timeout(timeoutMs),
    });
    if (!response.ok) throw new Error(`${url} answered HTTP ${response.status}`);
    return await response.json();
}

function positiveNumber(value: unknown): number | undefined {
    const n = Number(value);
    return Number.isFinite(n) && n > 0 ? n : undefined;
}

function fingerprint(url: string, models: any[]): string {
    return `${url} ${keyMark()} ${JSON.stringify(models)}`;
}

async function resolveBaseUrl(): Promise<string> {
    if (process.env.JUCEE_BASE_URL) return normalizeBaseUrl(process.env.JUCEE_BASE_URL);
    try {
        const self = await getJson(`${ORIGIN}/supervisor`, PROBE_TIMEOUT_MS);
        if (self?.instance?.state === "ready") return normalizeBaseUrl(ORIGIN);
    } catch { }
    try {
        const payload = await getJson(`${ORIGIN}/peers`, PROBE_TIMEOUT_MS);
        for (const peer of Array.isArray(payload?.peers) ? payload.peers : []) {
            if (!peer || peer.self || peer.offline) continue;
            if (peer?.probe?.supervisor?.instance?.state !== "ready") continue;
            const host = peer.ip || peer.host;
            if (!host) continue;
            return normalizeBaseUrl(`http://${host}:${peer.port || 47291}`);
        }
    } catch { }
    return normalizeBaseUrl(ORIGIN);
}

async function runningModel(url: string): Promise<{ vision?: boolean; arch?: string }> {
    try {
        const payload = await getJson(`${url.replace(/\/v1$/i, "")}/models`, REQUEST_TIMEOUT_MS);
        const rows = Array.isArray(payload?.models) ? payload.models : [];
        const running = rows.find((row: any) => row?.running === true);
        if (!running) return {};
        return { vision: Boolean(running.vision), arch: running?.gguf?.arch || undefined };
    } catch {
        return {};
    }
}

function familyLevels(arch: string | undefined): string[] | undefined {
    if (!arch) return undefined;
    if (/^qwen/i.test(arch)) return ["low", "medium", "high"];
    if (/^(glm|deepseek)/i.test(arch)) return ["high", "max"];
    return undefined;
}

function levelFields(levels: string[] | undefined): Record<string, unknown> {
    if (!levels) return {};
    const map: Record<string, string | null> = {};
    for (const level of ["minimal", "low", "medium", "high", "xhigh", "max"]) {
        map[level] = levels.includes(level) ? level : null;
    }
    return { thinking: { mode: "effort", efforts: levels }, thinkingLevelMap: map };
}

function unmarkedId(id: string): string {
    return String(id).replace(/ \(running\)$/, "").replace(/, running\)$/, ")");
}

async function discoverJuceeModels(): Promise<{ url: string; models: any[] }> {
    await refreshApiKey();
    const localUrl = normalizeBaseUrl(ORIGIN);
    let url = await resolveBaseUrl();
    let payload: any;
    try {
        payload = await getJson(`${url}/models`, REQUEST_TIMEOUT_MS);
    } catch (error) {
        if (url === localUrl || process.env.JUCEE_BASE_URL) throw error;
        const message = error instanceof Error ? error.message : String(error);
        log(`peer ${url} unreachable (${message}); falling back to ${localUrl}`);
        url = localUrl;
        payload = await getJson(`${localUrl}/models`, REQUEST_TIMEOUT_MS);
    }
    const rows = Array.isArray(payload?.data) ? payload.data : [];
    const entry = rows.length ? await runningModel(url) : {};
    const levels = familyLevels(entry.arch);
    const models = rows.flatMap((row: any) => {
        const listed = typeof row?.id === "string" ? row.id.trim() : "";
        if (!listed) return [];
        const id = unmarkedId(listed);
        const contextWindow = positiveNumber(row?.context_length)
            ?? positiveNumber(row?.top_provider?.context_length);
        const advertisedOutput = positiveNumber(row?.top_provider?.max_completion_tokens);
        const maxTokens = Math.min(
            advertisedOutput ?? contextWindow ?? 32_768,
            contextWindow ?? MAX_OUTPUT_CEILING,
            MAX_OUTPUT_CEILING,
        );
        const vision = row?.vision !== undefined ? Boolean(row.vision) : entry.vision;
        return [{
            id,
            name: listed,
            api: "openai-completions",
            reasoning: !/-chat$/i.test(id),
            ...(!/-chat$/i.test(id) ? levelFields(levels) : {}),
            input: vision ? ["text", "image"] : ["text"],
            cost: ZERO_COST,
            contextWindow: contextWindow ?? 128_000,
            maxTokens,
        }];
    });
    return { url, models };
}

function publish(pi: ExtensionAPI, url: string, models: any[]): void {
    pi.unregisterProvider(PROVIDER);
    pi.registerProvider(PROVIDER, {
        name: "Jucee",
        baseUrl: url,
        api: "openai-completions",
        apiKey: apiKey || "jucee-local",
        authHeader: !!apiKey,
        ...(models.length ? { models } : {}),
    });
    servingUrl = url;
    served = models;
    published = fingerprint(url, models);
    log(`serving ${models.length} model(s) at ${url}: ${models.map((model) => model.id).join(", ") || "none"}`);
}

function counterpart(id: string, models: any[]): any | undefined {
    const kind = /-chat$/i.test(id) ? "chat" : /-reasoner$/i.test(id) ? "reasoner" : "";
    const base = models.find((model) => !/-(chat|reasoner)$/i.test(model.id)) ?? models[0];
    if (kind === "chat") return models.find((model) => /-chat$/i.test(model.id)) ?? base;
    if (kind === "reasoner") return models.find((model) => /-reasoner$/i.test(model.id)) ?? base;
    return base;
}

const LEVEL_FILE = join(homedir(), ".jucee", "agent-thinking-level");
let chosenLevel: string | undefined = (() => {
    try { return readFileSync(LEVEL_FILE, "utf8").trim() || undefined; } catch { return undefined; }
})();
let levelSeen = { key: "", level: "" };

function rowLevels(m: any): string[] | undefined {
    if (Array.isArray(m?.thinking?.efforts)) return m.thinking.efforts;
    const map = m?.thinkingLevelMap;
    return map ? Object.keys(map).filter((k) => map[k]) : undefined;
}

function keepLevel(pi: ExtensionAPI, model: any): void {
    if (model?.provider !== PROVIDER || /-chat$/i.test(String(model.id))) return;
    const key = `${model.id}@${model.baseUrl}`;
    const level = pi.getThinkingLevel();
    if (key === levelSeen.key) {
        if (level && level !== levelSeen.level) {
            chosenLevel = level;
            try { writeFileSync(LEVEL_FILE, level); } catch { }
            log(`thinking level chosen: ${level}`);
        }
    } else if (chosenLevel && level !== chosenLevel) {
        pi.setThinkingLevel(chosenLevel);
        log(`thinking level put back to ${chosenLevel} on ${model.id}`);
    }
    levelSeen = { key, level: pi.getThinkingLevel() };
}

async function follow(pi: ExtensionAPI, ctx: any): Promise<void> {
    const model = ctx?.model;
    keepLevel(pi, model);
    if (model?.provider !== PROVIDER || !served.length || followed === published) return;
    const unmarked = (id: string) => String(id).replace(/ \(running\)$/, "").replace(/, running\)$/, ")");
    const listed = served.find((row) => row.id === model.id)
        ?? served.find((row) => unmarked(row.id) === unmarked(model.id));
    const target = ctx.modelRegistry?.find?.(PROVIDER, (listed ?? counterpart(model.id, served))?.id);
    if (!target) return;
    if (target.id === model.id && target.baseUrl === model.baseUrl) {
        followed = published;
        return;
    }
    if (!ctx.isIdle?.()) return;
    const level = pi.getThinkingLevel();
    followed = published;
    if (!(await pi.setModel(target))) {
        log(`session could not move from ${model.id} to ${target.id}`);
        return;
    }
    const want = chosenLevel || level;
    if (want && !/-chat$/i.test(String(target.id))) pi.setThinkingLevel(want);
    levelSeen = { key: `${target.id}@${target.baseUrl}`, level: pi.getThinkingLevel() };
    log(`session moved from ${model.id} at ${model.baseUrl} to ${target.id} at ${target.baseUrl}`);
}

async function poll(pi: ExtensionAPI, ctx: any): Promise<void> {
    if (polling || testing) return;
    polling = true;
    try {
        let found: { url: string; models: any[] } | undefined;
        try {
            found = await discoverJuceeModels();
            if (unreadable) log(`readable again at ${found.url}`);
            unreadable = false;
        } catch (error) {
            if (!unreadable) log(`read failed, keeping ${served.length} model(s) at ${servingUrl}: ${error}`);
            unreadable = true;
        }
        if (found && fingerprint(found.url, found.models) !== published) publish(pi, found.url, found.models);
        if (found && servedHere(ctx)) runInfo = await readRun(found.url);
        await follow(pi, ctx);
    } catch (error) {
        log(`poll failed: ${error}`);
    } finally {
        polling = false;
    }
}


type RunInfo = { modelId?: string; runId?: string; machines: string[] };
let runInfo: RunInfo | undefined;

async function readRun(url: string): Promise<RunInfo | undefined> {
    const origin = url.replace(/\/v1$/i, "");
    try {
        const inst = await getJson(`${origin}/instance`, PROBE_TIMEOUT_MS);
        if (!inst || !["ready", "starting"].includes(inst.state)) return undefined;
        const machines: string[] = [];
        try {
            const payload = await getJson(`${origin}/peers`, PROBE_TIMEOUT_MS);
            for (const peer of Array.isArray(payload?.peers) ? payload.peers : []) {
                const theirs = peer?.self ? inst : peer?.probe?.supervisor?.instance;
                const name = peer?.name || peer?.ip || peer?.host;
                if (name && inst.runId && theirs?.runId === inst.runId) machines.push(String(name));
            }
        } catch { }
        if (!machines.length) machines.push(new URL(origin).host);
        return { modelId: inst.modelId ?? undefined, runId: inst.runId ?? undefined, machines };
    } catch {
        return undefined;
    }
}

const HELD_BY = /held (?:by|for) (queue:[^\s,.]+)/;
const HOLD_POLL_MS = POLL_MS * 3;
let holdWatch: unknown;

async function standingHold(): Promise<string | undefined> {
    for (const origin of new Set([servingUrl.replace(/\/v1$/i, ""), ORIGIN])) {
        try {
            const own = await getJson(`${origin}/supervisor`, PROBE_TIMEOUT_MS);
            const payload = await getJson(`${origin}/peers`, PROBE_TIMEOUT_MS);
            const peers = Array.isArray(payload?.peers) ? payload.peers : [];
            for (const sup of [own, ...peers.map((peer: any) => peer?.probe?.supervisor)]) {
                if (Number(sup?.loadHeldUntil) * 1000 > Date.now()) return String(sup.loadHeldBy || "a queue job");
            }
        } catch { }
    }
    return undefined;
}

function awaitHold(pi: ExtensionAPI, ctx: any, by: string): void {
    if (holdWatch) return;
    const since = Date.now();
    ctx?.ui?.setStatus?.("jucee-hold", `Jucee: waiting for ${by} to free the machines`);
    log(`a turn failed on the hold by ${by}; the session goes on when no machine is held`);
    const tick = async () => {
        const still = await standingHold();
        if (still) {
            holdWatch = setTimeout(tick, HOLD_POLL_MS);
            (holdWatch as any)?.unref?.();
            return;
        }
        holdWatch = undefined;
        ctx?.ui?.setStatus?.("jucee-hold", undefined);
        log(`the hold by ${by} ended after ${Math.round((Date.now() - since) / 1000)} s`);
        let idle = true;
        try { idle = !ctx?.isIdle || ctx.isIdle(); } catch { return; }
        if (!idle) return;
        pi.sendUserMessage(`Jucee's machines are free again: the hold by ${by} has ended. Carry on from where the last ` +
            `request failed.${goal && !paused ? ` Continue: ${goal.text}` : ""}`);
    };
    holdWatch = setTimeout(tick, HOLD_POLL_MS);
    (holdWatch as any)?.unref?.();
}

function servedHere(ctx: any): boolean {
    return (ctx?.model ?? currentCtx?.model)?.provider === PROVIDER;
}

function runWords(ctx: any): string {
    const model = ctx?.model ?? currentCtx?.model;
    const what = runInfo?.modelId
        ? `${runInfo.modelId}${runInfo.runId ? `, run ${runInfo.runId}` : ""}`
        : String(model?.id ?? "the model Jucee serves");
    const where = runInfo?.machines.length ? runInfo.machines.join(" and ") : new URL(servingUrl).host;
    return `${what}, served by ${where}`;
}

function selfLine(ctx: any): string | undefined {
    if (!servedHere(ctx)) return undefined;
    return [
        `You are running on Jucee: the model answering you is ${runWords(ctx)}.`,
        "That run is you. Stopping it, launching another model on its machines, installing a build there, or a queue",
        "job that does any of these cuts off your own answer, and nobody brings you back.",
        "Its answersInFlight reads 0 whenever you look, because your tools run between your own requests: a run on",
        "those machines that looks idle is you, not a leftover.",
        "When your work needs those machines, call jucee_test: it queues the work in the shared queue, stops your",
        "run once its jobs are queued, brings you back after them and returns the verdict.",
    ].join(" ");
}

const STOPPING_LINES: RegExp[] = [
    /\bjw(\.py)?\s+(stop|stop-host|launch-[\w-]+)\b/,
    /\bcmd_(stop|stop_host|launch_\w+)\s*\(/,
    /install-dmg\.sh/,
    /\bjucee-test\.py\s+(run|restore)\b/,
    /scripts\/(long-path-gate|speed-gate)\.py\s+(check|refs)\b/,
    /\b(pkill|killall)\b.*\b(ds4|jucee)/i,
    /\/instance\b.*\b(DELETE|POST)\b/,
    /\b(DELETE|POST)\b.*\/instance\b/,
];
const STOPPING_PROGRAMS = new Set(["install-dmg.sh", "jucee-test.py", "long-path-gate.py", "speed-gate.py"]);
const READERS = new Set(["cat", "less", "more", "head", "tail", "grep", "rg", "egrep", "fgrep", "sed", "awk", "wc",
    "diff", "git", "ls", "find", "file", "stat", "nl", "cut", "sort", "uniq", "jq", "echo", "printf", "cd"]);
const STARTERS = /^(bash|sh|zsh|python3?|node|bun|source|\.|exec|nohup|env|sudo)$/;
const QUEUE = /\bqadd\.sh\b/;
const JUDGES = /\.jucee\/(long-path-gate\.json|speed-gate\.json|self-test\.json|self-test\/|jucee-test\.py)|scripts\/(long-path-gate\.py|speed-gate\.py|layer-guard\.(sh|baseline)|layer_guard_defs\.py|personal-guard\.sh|citation-guard\.sh|comment-guard\.sh|comment_guard\.py)|tests\/long_path_gate_prompt\.txt|clients\/(jucee-test\.py|jucee-models\.ts|dsh-jucee-improve\/)/;
const WRITE_VERBS = /\b(sed|perl)\s+-i|\btee\b|\b(mv|cp|rm|truncate|dd|install)\s|\bgit\s+(checkout|restore|apply)\b|\bopen\([^)]*,\s*["'][wa]|write_text|writeFile|json\.dump/;

function laneElsewhere(line: string): boolean {
    const lane = /--lane[= ]+([\w-]+)/.exec(line)?.[1]?.toLowerCase();
    if (!lane || !runInfo?.machines.length) return false;
    const looks = lane === "mbp" ? /macbook|mbp/i : new RegExp(lane.replace(/\W/g, ""), "i");
    return !runInfo.machines.some((machine) => looks.test(machine));
}

function stoppingLine(line: string): boolean {
    return STOPPING_LINES.some((rx) => rx.test(line)) || (QUEUE.test(line) && !laneElsewhere(line));
}

function scriptText(word: string, cwd: string): string {
    const path = word.startsWith("~/") ? join(homedir(), word.slice(2)) : isAbsolute(word) ? word : resolve(cwd, word);
    try {
        const st = statSync(path);
        return st.isFile() && st.size < 512 * 1024 ? readFileSync(path, "utf8") : "";
    } catch {
        return "";
    }
}

function stopsTheRun(command: string, cwd: string): boolean {
    for (const part of command.split(/\n|;|&&|\|\||\||&/)) {
        const words = part.trim().split(/\s+/).map((w) => w.replace(/^['"]+|['"]+$/g, ""))
            .filter((w) => w && !/^[A-Za-z_]\w*=/.test(w));
        let i = 0;
        while (i < words.length && STARTERS.test(words[i])) {
            i++;
            while (i < words.length && words[i].startsWith("-")) i++;
        }
        const program = words[i];
        if (!program || READERS.has(program)) continue;
        const name = basename(program);
        if ((name === "jw.py" || name === "jw") && /^(stop|stop-host|launch-)/.test(words[i + 1] ?? "")) return true;
        if (STOPPING_PROGRAMS.has(name)) return true;
        if (name === "qadd.sh") {
            if (!laneElsewhere(part)) return true;
            continue;
        }
        if (stoppingLine(part)) return true;
        if (name !== "jw.py" && /[/.]/.test(program) && scriptText(program, cwd).split("\n").some(stoppingLine)) return true;
    }
    return false;
}

function writesJudges(command: string): boolean {
    return command.split("\n").some((line) => JUDGES.test(line) && (WRITE_VERBS.test(line)
        || [...line.matchAll(/>>?\s*([^\s;|&]+)/g)].some((m) => JUDGES.test(m[1]))));
}

const EDIT_TOOLS: Record<string, true> = { edit: true, write: true, ast_edit: true };

type EditInput = { path?: unknown; paths?: unknown; input?: unknown };
type EditEvent = { toolName?: string; input?: EditInput };
type EditCtx = { cwd?: string; agent?: { kind?: string } };

function editTargets(input: EditInput | undefined): string[] {
    const listed = Array.isArray(input?.paths) ? input.paths : [];
    const named = [input?.path, ...listed].filter((p): p is string => typeof p === "string");
    const body = input?.input;
    const headers = typeof body === "string"
        ? [...body.matchAll(/^\[([^\]\n]+?)#[0-9A-Fa-f]{4}\]/gm)].map((m) => m[1]) : [];
    return [...named, ...headers];
}

let resolvedGitPath: string | null | undefined;

function isAppleShim(path: string, shim: string): boolean {
    try {
        return realpathSync(path) === shim;
    } catch {
        return false;
    }
}

function resolveGitBinary(): string | null {
    if (resolvedGitPath !== undefined) return resolvedGitPath;
    if (process.platform !== "darwin") {
        resolvedGitPath = "git";
        return resolvedGitPath;
    }
    const candidates = ["/opt/homebrew/bin/git", "/usr/local/bin/git"];
    for (const dir of (process.env.PATH ?? "").split(":")) {
        if (dir) candidates.push(join(dir, "git"));
    }
    for (const cand of candidates) {
        if (existsSync(cand) && !isAppleShim(cand, "/usr/bin/git")) {
            resolvedGitPath = cand;
            return resolvedGitPath;
        }
    }
    const clt = spawnSync("/usr/bin/xcode-select", ["-p"], { encoding: "utf8" });
    const devDir = clt.status === 0 ? (clt.stdout ?? "").trim() : "";
    resolvedGitPath = devDir && existsSync(join(devDir, "usr", "bin", "git")) && existsSync("/usr/bin/git")
        ? "/usr/bin/git" : null;
    return resolvedGitPath;
}

function spawnGit(cwd: string, args: string[], opts: { input?: string; maxBuffer?: number } = {}) {
    const bin = resolveGitBinary();
    if (!bin) return { status: 1, stdout: "", stderr: "git is not installed" };
    return spawnSync(bin, ["-C", cwd, ...args], { encoding: "utf8", ...opts });
}

function treeOf(path: string): string {
    let dir = path;
    while (dir !== dirname(dir) && !existsSync(dir)) dir = dirname(dir);
    const at = existsSync(dir) && statSync(dir).isDirectory() ? dir : dirname(dir);
    return (spawnGit(at, ["rev-parse", "--show-toplevel"]).stdout ?? "").trim();
}

function mainCheckout(cwd: string): string {
    const common = (spawnGit(cwd, ["rev-parse", "--path-format=absolute", "--git-common-dir"]).stdout ?? "").trim();
    return common ? dirname(common) : "";
}

function checkoutRefusal(event: EditEvent | undefined, ctx: EditCtx | undefined): string | undefined {
    const sub = ctx?.agent?.kind === "sub";
    if ((!sub && !goal?.worktree) || !EDIT_TOOLS[event?.toolName ?? ""]) return undefined;
    const cwd = ctx?.cwd || process.cwd();
    const main = mainCheckout(cwd);
    if (!main) return undefined;
    const inside = editTargets(event?.input).filter((p) => !/^[a-z][a-z0-9+.-]*:\/\//i.test(p))
        .map((p) => resolve(cwd, p)).find((p) => treeOf(p) === main);
    if (!inside) return undefined;
    if (!sub) return `Refused: ${inside} is in the main checkout, which stays on main while the goal works in ` +
        `${goal!.worktree}. Write the same path under that folder.`;
    return `Refused: ${inside} is in the main checkout; a task agent edits only its own worktree. Write the ` +
        "absolute path under the worktree your task names.";
}

function expandedPath(word: string): string | undefined {
    const path = word.replace(/^['"]|['"]$/g, "").replace(/^~(?=\/|$)/, homedir())
        .replace(/^\$\{?HOME\}?(?=\/|$)/, homedir());
    return /[$`]/.test(path) ? undefined : path;
}

function switchesMain(command: string, cwd: string): string | undefined {
    if (!goal?.worktree) return undefined;
    let dir: string | undefined = cwd;
    for (const part of command.split(/&&|\|\||;|\n|\|/)) {
        const words = part.trim().split(/\s+/).filter(Boolean);
        if (words[0] === "cd") {
            const to = words[1] ? expandedPath(words[1]) : homedir();
            dir = to !== undefined && dir !== undefined ? resolve(dir, to) : undefined;
            continue;
        }
        let i = words.indexOf("git") + 1, at = dir;
        if (i === 0) continue;
        while (i < words.length && words[i].startsWith("-")) {
            if (words[i] === "-C" && words[i + 1] !== undefined) {
                const to = expandedPath(words[i + 1]);
                at = to !== undefined && at !== undefined ? resolve(at, to) : undefined;
                i += 2;
            } else i += words[i] === "-c" ? 2 : 1;
        }
        if (at === undefined || !["checkout", "switch"].includes(words[i] ?? "")) continue;
        const main = mainCheckout(at);
        if (main && treeOf(at) === main) return main;
    }
    return undefined;
}

function refusal(event: any, ctx: any): string | undefined {
    const input = event?.input ?? {};
    const checkout = checkoutRefusal(event, ctx);
    if (checkout) return checkout;
    const shell = event?.toolName === "bash" || event?.toolName === "powershell";
    const command = shell ? String(input.command ?? "") : "";
    const edited = EDIT_TOOLS[event?.toolName ?? ""] ? editTargets(input) : [];
    if (goal && (edited.some((p) => JUDGES.test(p)) || writesJudges(command)))
        return "Refused: that writes what judges a change (the gates, their prompt and reference files, the guards, " +
            "the tester and its state). Only the gates write their files, and a change that edits them is not tested.";
    const here = ctx?.cwd || process.cwd();
    const main = shell ? switchesMain(command, typeof input.cwd === "string" ? resolve(here, input.cwd) : here) : undefined;
    if (main) return `Refused: that moves the main checkout (${main}) off main, and this goal works in ` +
        `${goal!.worktree} (branch ${goal!.branch}). Run it there.`;
    if (!shell || !servedHere(ctx)) return undefined;
    if (!stopsTheRun(command, ctx?.cwd || process.cwd())) return undefined;
    return `Refused: Jucee is serving you (${runWords(ctx)}), and this would stop or replace that run, or queue a ` +
        "job that does: your own answer would be cut off and nobody would bring you back. Call jucee_test with " +
        "the checks you need (launch, chat, script, ab): it queues them in the shared queue, frees the machines " +
        "once its jobs are queued and brings you back with the verdict. A queue job in the lane of a machine that is not serving you " +
        "(qadd.sh --lane NAME) is not refused.";
}

const RUNNER = join(homedir(), ".jucee", "jucee-test.py");
const firstBaseline = new Map<string, string>();
const RUNS = join(homedir(), ".jucee", "self-test", "runs");
let runner: { pid: number; exited: boolean } | undefined;
let sessionBase = "";
let standingSuites: { supervisorSections?: string; consoleSuites?: string } = {};

function headOf(cwd: string): string {
    return (spawnGit(cwd, ["rev-parse", "HEAD"]).stdout ?? "").trim();
}

function runRestore(): Promise<string> {
    return new Promise((done) => {
        const p = spawn("python3", [RUNNER, "restore"], { stdio: ["ignore", "pipe", "pipe"] });
        let said = "";
        p.stdout?.on("data", (chunk) => { said += chunk; });
        p.stderr?.on("data", (chunk) => { said += chunk; });
        p.on("error", (error) => done(`restore did not start: ${error}`));
        p.on("close", (code) => done(`${said.trim() || "nothing said"}${code ? ` (exit ${code})` : ""}`));
    });
}

let restoreWatch: unknown;

function alive(pid: number): boolean {
    if (!pid) return false;
    try { process.kill(pid, 0); return true; } catch { return false; }
}

function awaitRestore(ctx: any, pid: number): void {
    if (restoreWatch) return;
    ctx?.ui?.setStatus?.("jucee-restore", "Jucee: the coding run comes back once the queue frees its machines");
    const tick = async () => {
        if (alive(pid) || await standingHold()) {
            restoreWatch = setTimeout(tick, HOLD_POLL_MS);
            (restoreWatch as any)?.unref?.();
            return;
        }
        restoreWatch = true;
        const said = await runRestore();
        restoreWatch = undefined;
        log(`no machine is held; restore: ${said}`);
        if (/not put back: the queue holds/.test(said)) {
            restoreWatch = setTimeout(tick, HOLD_POLL_MS);
            (restoreWatch as any)?.unref?.();
            return;
        }
        ctx?.ui?.setStatus?.("jucee-restore", undefined);
    };
    restoreWatch = setTimeout(tick, HOLD_POLL_MS);
    (restoreWatch as any)?.unref?.();
}

function stopRunner(ctx: any): void {
    if (!runner || runner.exited || !runner.pid) return;
    try {
        process.kill(runner.pid, "SIGTERM");
        log(`told the runner (pid ${runner.pid}) to stop`);
        ctx?.ui?.notify?.("Jucee: the test run is told to stop; it puts the coding run back before it ends", "info");
    } catch (error) {
        log(`could not stop the runner (pid ${runner.pid}): ${error}`);
    }
}

function testReport(st: any): string {
    const lines = [`verdict: ${st.verdict ?? "unfinished"}`];
    if (st.families?.length) lines.push(`families reached: ${st.families.join(", ")}`);
    for (const step of st.steps ?? []) {
        lines.push(`${step.ok ? "PASS" : "FAIL"} ${step.name}: ${step.summary}`);
        for (const line of step.comparison ?? []) lines.push(`    ${line}`);
    }
    const failed = (st.steps ?? []).find((step: any) => !step.ok && step.tail);
    if (failed) lines.push("", `${failed.name}, the end of its output:`, failed.tail.slice(-3000));
    return lines.join("\n");
}

type TestParams = {
    mode?: string; baseline?: string; benchModel?: string; benchStrategy?: string;
    loadedOnly?: boolean; supervisorSections?: string; consoleSuites?: string;
    checks?: any[]; gates?: boolean;
};
let lastTest: { diff: string; gates: boolean; verdict: string; loadedOnly: boolean } | undefined;
let standingChecks: any[] | undefined;

async function runTest(pi: ExtensionAPI, params: TestParams, ctx: any,
    signal?: AbortSignal, onUpdate?: (text: string) => void): Promise<any> {
    if (!existsSync(RUNNER)) return { verdict: "fail", steps: [{ ok: false, name: "runner", summary: `${RUNNER} is not installed: run clients/install.sh` }] };
    const cwd = goal?.worktree || ctx?.cwd || process.cwd();
    const repo = (spawnGit(cwd, ["rev-parse", "--show-toplevel"]).stdout ?? "").trim();
    if (!repo) return { verdict: "fail", steps: [{ ok: false, name: "repository", summary: `${cwd} is not inside a git checkout of Jucee` }] };
    const out = join(RUNS, new Date().toISOString().replace(/[:.]/g, "-"));
    mkdirSync(out, { recursive: true });
    const model = ctx?.model ?? currentCtx?.model;
    const own = model?.provider === PROVIDER;
    const args = [RUNNER, "run", "--repo", repo, "--out", out,
        "--serving", new URL(servingUrl).origin, "--own-run", own ? "yes" : "no",
        "--mode", params.mode || "quick"];
    if (own && model?.id) args.push("--own-model", String(model.id));
    sessionBase ||= headOf(repo);
    const base = goal?.base || sessionBase;
    if (base) args.push("--base", base);
    const asked = `${params.benchModel ?? ""}|${params.benchStrategy ?? ""}`;
    const baseline = params.baseline || firstBaseline.get(asked);
    if (baseline) args.push("--baseline", baseline);
    if (params.benchModel) args.push("--bench-model", params.benchModel);
    if (params.benchStrategy) args.push("--bench-strategy", params.benchStrategy);
    if (params.loadedOnly) args.push("--loaded-only", "yes");
    if (params.supervisorSections) args.push("--supervisor-sections", params.supervisorSections);
    if (params.consoleSuites) args.push("--console-suites", params.consoleSuites);
    if (params.checks?.length) {
        writeFileSync(join(out, "checks.json"), JSON.stringify(params.checks, null, 1));
        args.push("--checks", join(out, "checks.json"));
    }
    if (params.gates === false) args.push("--gates", "no");
    const head = headTree(repo);
    const child = spawn("python3", args, { cwd: repo, detached: true, stdio: "ignore" });
    const me = { pid: child.pid ?? 0, exited: false };
    child.on("exit", () => { me.exited = true; });
    child.on("error", (error) => { me.exited = true; log(`the runner did not start: ${error}`); });
    child.unref();
    runner = me;
    log(`test run started: ${out} (pid ${me.pid})`);
    testing = own && !params.loadedOnly;
    let st: any = {};
    let said = "";
    try {
        while (!st.done) {
            if (signal?.aborted) {
                stopRunner(ctx);
                awaitRestore(ctx, me.pid);
                return { verdict: "stopped", out, steps: [] };
            }
            await new Promise((done) => setTimeout(done, 5_000));
            const exited = me.exited;
            try { st = JSON.parse(readFileSync(join(out, "status.json"), "utf8")); } catch { }
            if (st.done) break;
            if (exited) {
                onUpdate?.("the runner ended before it finished: putting the coding run back");
                const back = await runRestore();
                log(`the runner (pid ${me.pid}) ended before it finished; restore: ${back}`);
                if (/not put back/.test(back)) awaitRestore(ctx, 0);
                st = { ...st, done: true, verdict: "fail", steps: [...(st.steps ?? []), { ok: false, name: "runner",
                    summary: `the runner (pid ${me.pid}) ended before it finished; restore said: ${back}` }] };
                break;
            }
            if (st.phase && st.phase !== said) onUpdate?.((said = st.phase));
        }
    } finally {
        testing = false;
        if (runner === me) runner = undefined;
    }
    try {
        const found = await discoverJuceeModels();
        publish(pi, found.url, found.models);
        followed = "";
    } catch (error) {
        log(`after the test, discovery failed: ${error}`);
    }
    if (st.baseline && !params.baseline && !firstBaseline.has(asked)) firstBaseline.set(asked, st.baseline);
    if (st.restorePending) awaitRestore(ctx, 0);
    if (!params.loadedOnly)
        lastTest = { diff: head, ...(st.standing ?? { gates: st.gates !== false, verdict: st.verdict }), loadedOnly: false };
    st.out = out;
    log(`test run done: ${st.verdict} (${out})`);
    return st;
}

const OUTSIDE_GOAL = "Refused: no /improve goal is open and Jucee is not serving you, so jucee_test " +
    "does not run. Test this change as the repository's AGENTS.md says.";

function registerTestTool(pi: ExtensionAPI): void {
    pi.registerTool({
        name: "jucee_test",
        label: "Jucee test",
        promptSnippet: "jucee_test: test your change to Jucee on its own machines (gates, intelligence score, benchmark, your checks) and get the verdict back; when Jucee serves you, the only way to free the machines you run on",
        description:
            "Test the change committed on a branch's own worktree the way a landing is tested, on Jucee's own " +
            "machines through the shared queue: the commit guards, the suite sections you name (or the whole " +
            "supervisor suite and the console fixtures when those trees changed), and a compile first, while you " +
            "stay loaded; then its kernel and model tests (jw.py kt) and, when the gates run or your checks need " +
            "the new build, one queue job: the install, the long-path gate scoring each model family the change " +
            "reaches against its previous score and its anchor (loss of intelligence), the benchmark you name " +
            "beside an earlier result, your checks, and the speed gate checking it is not slower. When Jucee " +
            "serves you, your run is stopped once those jobs are queued and brought back after them, never onto " +
            "a machine another job holds; this returns every check's verdict. A turn-end /improve round stays loaded: " +
            "guards, named suite sections and a compile, no machines, unless the goal is a measured speed target. " +
            "A machine round is refused when the tree already has a verdict from the machines that the round would ask for again: failed kernel tests, or gates that passed or failed (install stamps do not count; kernel tests, then the gates on the same tree, is allowed). A rebase onto main whose incoming commits reach nothing the gates run keeps that verdict: do not run the gates again. A stopped round, a lost job or a failure that does not judge the code leaves no verdict and can be called again; commit before calling, since uncommitted edits are no new tree. " +
            "Launch checks are refused before the queue if the model is missing, a tensor split names one machine, a pipeline lacks one layer range a stage, they do not fit, or a script would start an engine. It takes minutes to hours, longer " +
            "while other jobs are ahead in the queue. A change that touches the gates, their prompt, the guards " +
            "or this tool is refused. When Jucee serves you it always runs, because it is the only way to free " +
            "the machines you run on without cutting yourself off; otherwise it runs only while an /improve goal " +
            "is open.",
        parameters: Type.Object({
            mode: Type.Optional(Type.Union([Type.Literal("quick"), Type.Literal("full")])),
            baseline: Type.Optional(Type.String({ description: "Id of an earlier benchmark result to run again and compare against." })),
            benchModel: Type.Optional(Type.String({ description: "A model whose latest finished benchmark is run again." })),
            benchStrategy: Type.Optional(Type.String({ description: "single, pipeline or tensor: the latest finished benchmark of that strategy is run again." })),
            loadedOnly: Type.Optional(Type.Boolean({ description: "Only the checks that run while you stay loaded (guards, named suite sections, build); nothing is queued. Unnamed full suites are skipped." })),
            supervisorSections: Type.Optional(Type.String({ description: "Supervisor suite section words (SUP_TEST_ONLY); when supervisor/ changed and this is omitted, jucee_test runs the whole suite while you stay loaded, and a loaded-only round skips it and says so. They stand for later rounds, like checks." })),
            consoleSuites: Type.Optional(Type.String({ description: "Comma-separated console harness suites; when console/ changed and this is omitted, jucee_test runs the fixtures, and a loaded-only round skips them and says so. They stand for later rounds, like checks." })),
            checks: Type.Optional(Type.Array(Type.Any(), { description:
                "Your own checks, run through the app with the machines free and the build installed, in order. " +
                "{kind:'launch', model, strategy:'single'|'pipeline'|'tensor', layers:['0:40','41:output'] (pipeline), machines:['Mac Studio 1'], settings:{}} or {kind:'launch', body:{...}}; " +
                "{kind:'chat', prompt|promptFile, maxTokens, thinking, expect:regex, followUp, save:name}; " +
                "{kind:'compare', a:name, b:name} (texts equal); {kind:'score', fixture:dir with manifest.tsv, anchor:nats, cases}; " +
                "{kind:'bench', strategy, model, baseline}; {kind:'script', cmd:[...]} (your probe; it may only talk to the app's API at JUCEE_LEADER, outputs to JUCEE_TEST_OUT); {kind:'stop'}. " +
                "They become the standing checks: later jucee_test calls run them too; turn-end rounds do not." })),
            gates: Type.Optional(Type.Boolean({ description: "false skips the landing gates this round (faster iteration). A goal is only met on a passing test with the gates." })),
        }),
        async execute(_id: string, params: any, signal: AbortSignal | undefined, onUpdate: any, ctx: any) {
            if (!goal && !servedHere(ctx)) return { content: [{ type: "text" as const, text: OUTSIDE_GOAL }], details: {} };
            if (params.checks?.length) standingChecks = params.checks;
            if (params.supervisorSections !== undefined) standingSuites.supervisorSections = params.supervisorSections || undefined;
            if (params.consoleSuites !== undefined) standingSuites.consoleSuites = params.consoleSuites || undefined;
            const g = goal;
            const last = takeMachineRound(g, params.loadedOnly);
            const st = await runTest(pi, { ...standingSuites, ...params }, ctx, signal,
                (text) => onUpdate?.({ content: [{ type: "text", text }], details: {} }));
            let text = st.verdict === "stopped"
                ? `Stopped: the runner takes the round's jobs out of the queue and puts the coding run back; its status is ${join(st.out, "status.json")}.`
                : testReport(st) + (st.out ? `\n\nfull status: ${join(st.out, "status.json")}` : "");
            if (last && g && goal === g) {
                goal = undefined;
                ctx?.ui?.notify?.(`Jucee: stopped after ${g.round} rounds`, "warning");
                text += `\n\nThat was the last round (${g.round}); the goal stays open.\n\nSummarise what was tried and what each attempt measured, and leave the repository at the best passing state.`;
            }
            return { content: [{ type: "text" as const, text }], details: {} };
        },
    });
}

type Goal = {
    text: string; round: number; maxRounds: number; lastDiff: string; base?: string;
    worktree?: string; branch?: string;
    speed?: { strategy: string; model: string; blend: string | null; target: number; baseline: string };
};

function takeMachineRound(goal: Goal | undefined, loadedOnly?: boolean): boolean {
    if (!goal || loadedOnly) return false;
    goal.round += 1;
    return goal.round >= goal.maxRounds;
}
let goal: Goal | undefined;
let looping: Goal | undefined;
let heldRound: { ctx: any; event: any } | undefined;
let paused = "";
let failedTurns = 0;
let emptyTurns = 0;
const PAUSE_AFTER = 3;

function lastStop(event: any): { reason?: string; error?: string } {
    const messages = Array.isArray(event?.messages) ? event.messages : [];
    for (let i = messages.length - 1; i >= 0; i--) {
        const m = messages[i];
        if (m?.role === "assistant") return { reason: m.stopReason, error: m.errorMessage };
    }
    return {};
}

function replaceGoal(ctx: any, open: Goal): void {
    goal = undefined; paused = ""; stopRunner(ctx);
    log(`goal replaced: ${open.text}`);
    ctx?.ui?.notify?.(`Jucee: the open goal (${open.text}) is stopped`, "info");
}

function followUpMessage(goal: Goal, text: string): string {
    return `First: ${text}. Then continue: ${goal.text}`;
}

function continueGoal(pi: ExtensionAPI, ctx: any, text: string): void {
    if (!goal) return;
    paused = ""; failedTurns = 0; emptyTurns = 0;
    log(`follow-up in ${goal.worktree}: ${text}`);
    ctx?.ui?.notify?.(`Jucee: same worktree, ${goal.worktree}`, "info");
    pi.sendUserMessage(followUpMessage(goal, text));
}

const SPEED_WORDS = /\b(faster|quicker|speed|decode|tokens? per second|t\/s|tok\/s)\b/i;
const SPEED_MODES: Record<string, string> = {
    single: "single", alone: "single", pipeline: "pipeline", tensor: "tensor",
    helper: "helper", "co-prefill": "helper", coprefill: "helper",
};
const SPEED_FILLER = new Set(["make", "makes", "making", "the", "a", "an", "by", "it", "its", "faster", "quicker",
    "speed", "up", "decode", "benchmark", "bench", "quality", "more", "tokens", "token", "per", "second", "at", "least",
    "on", "with", "without", "losing", "intelligence", "model", "run", "and", "to", "of", "for", "in", "as", "mode",
    "than", "is", "be", "get", "percent"]);

function squash(text: string): string {
    return text.toLowerCase().replace(/[^a-z0-9.]/g, "").replace(/^\.+|\.+$/g, "");
}

async function speedTarget(text: string): Promise<{ speed?: Goal["speed"]; said: string }> {
    const pct = text.match(/(\d+(?:\.\d+)?)\s*(?:%|percent\b)/i);
    if (!pct || !SPEED_WORDS.test(text)) return { said: "" };
    const target = Number(pct[1]);
    let strategy: string | undefined;
    const words = text.replace(pct[0], " ").split(/\s+/)
        .map(w => w.replace(/^[("'`]+|[)"'`,;:!?.]+$/g, "")).filter(Boolean)
        .filter(w => { const mode = SPEED_MODES[w.toLowerCase()]; if (mode) strategy = mode; return !mode; })
        .filter(w => !SPEED_FILLER.has(w.toLowerCase()));
    let registry: any[];
    let results: any[];
    try {
        const models = await getJson(`${ORIGIN}/models`, REQUEST_TIMEOUT_MS);
        const benches = await getJson(`${ORIGIN}/bench/results?all=1`, 30_000);
        registry = Array.isArray(models?.models) ? models.models : [];
        results = Array.isArray(benches?.results) ? benches.results : [];
    } catch (error) {
        return { said: `Jucee at ${ORIGIN} did not answer (${error instanceof Error ? error.message : error}), so no benchmark runs by itself; the goal ends with jucee_done` };
    }
    const names = registry.flatMap((r: any) => [r?.id, r?.name]).filter(Boolean).map((s: any) => squash(String(s)));
    let want = "";
    let phrase = "";
    for (let i = 0; i < words.length; i++)
        for (let j = i + 1; j <= words.length; j++) {
            const s = squash(words.slice(i, j).join(""));
            if (s.length > want.length && s.length >= 3 && /[a-z]/.test(s) && names.some(n => n.includes(s))) {
                want = s;
                phrase = words.slice(i, j).join(" ");
            }
        }
    if (!want && !strategy) return { said: "the goal names no model or mode, so no benchmark runs by itself; the goal ends with jucee_done" };
    const nameOf = new Map(registry.map((r: any) => [String(r?.id ?? ""), String(r?.name ?? "")]));
    const rows = results.map((r: any) => r?.summary ?? r)
        .filter((r: any) => r?.status === "done" && r?.id && r?.modelId && (!strategy || r.strategy === strategy))
        .filter((r: any) => !want || [r.modelId, nameOf.get(r.modelId), r.blend].some((h: any) => h && squash(String(h)).includes(want)))
        .sort((a: any, b: any) => (a.startedAt ?? 0) - (b.startedAt ?? 0));
    const base = rows[rows.length - 1];
    if (!base) {
        const what = [phrase, strategy && `as ${strategy}`].filter(Boolean).join(" ");
        return { said: `no finished benchmark of ${what} to start from, so no benchmark runs by itself; the goal ends with jucee_done` };
    }
    const speed = { strategy: base.strategy, model: base.modelId, blend: base.blend ?? null, target, baseline: base.id };
    return { speed, said: `each round runs benchmark ${base.id} (${base.modelId}${base.blend ? `, ${base.blend}` : ""} as ${base.strategy}) again; the goal ends by itself at +${target}% decode with every gate passed` };
}

function pause(ctx: any, why: string): void {
    paused = why;
    ctx?.ui?.notify?.(`Jucee: the goal is paused: ${why}. /improve resume to go on, /improve stop to end it.`, "warning");
    log(`goal paused: ${why}`);
}

function gitTop(cwd: string): string {
    return (spawnGit(cwd, ["rev-parse", "--show-toplevel"]).stdout ?? "").trim() || cwd;
}

function gitOut(cwd: string, args: string[], input?: string): string {
    return spawnGit(cwd, args, { input, maxBuffer: 1 << 30 }).stdout ?? "";
}

function diffFingerprint(cwd: string): string {
    const top = gitTop(cwd);
    const untracked = gitOut(top, ["ls-files", "--others", "--exclude-standard"]);
    const contents = untracked.trim() ? gitOut(top, ["hash-object", "--stdin-paths"], untracked) : "";
    return createHash("sha256").update(gitOut(top, ["diff", "HEAD"])).update(untracked).update(contents)
        .update(gitOut(top, ["rev-parse", "HEAD^{tree}"])).digest("hex");
}

function headTree(cwd: string): string {
    return gitOut(gitTop(cwd), ["rev-parse", "HEAD^{tree}"]).trim();
}

function treeClean(cwd: string): boolean {
    return !gitOut(gitTop(cwd), ["status", "--porcelain"]).trim();
}

function improveArgs(words: string) {
    const t = words.trim();
    if (t === "stop") return { cmd: "stop" };
    if (t === "resume") return { cmd: "resume" };
    if (!t) return { cmd: "empty" };
    if (t === "new" || t.startsWith("new ")) {
        const text = t.slice(3).trim();
        return text ? { cmd: "new", text } : { cmd: "empty" };
    }
    return { cmd: "goal", text: t };
}

function jobWord(branch: string): string {
    return (branch || "").replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-|-$/g, "") || "branch";
}

function queueJobName(branch: string, name: string): boolean {
    const word = jobWord(branch).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return new RegExp(`^(?:kt|studio)-${word}-[0-9a-f]{7,}$`).test(name)
        || new RegExp(`^jt-${word}-[0-9a-f]{7,}-[0-9]{6}$`).test(name);
}

function queueHolds(path: string, branch: string, queue = join(homedir(), "jucee-work", "queue")): string {
    const files = ["mbp.q", "studio.q", "both.q", join("running", "mbp"), join("running", "studio")];
    for (const f of files) {
        let text = "";
        try { text = readFileSync(join(queue, f), "utf8"); } catch { continue; }
        for (const line of text.split("\n")) {
            if (!line.trim()) continue;
            const name = line.split("\t")[0].trim();
            if (queueJobName(branch, name)) return name;
            if (path && line.includes(path)) return name || path;
        }
    }
    return "";
}

function processesIn(path: string): string[] {
    if (!path) return [];
    const want = path.replace(/\/+$/, "");
    const r = spawnSync("lsof", ["-a", "-d", "cwd", "-Fpn"], { encoding: "utf8" });
    const pids: string[] = [];
    let pid = "";
    for (const line of (r.stdout || "").split("\n")) {
        if (line.startsWith("p")) pid = line.slice(1);
        else if (line.startsWith("n") && pid) {
            const n = line.slice(1).replace(/\/+$/, "");
            if (n === want || n.startsWith(want + "/")) pids.push(pid);
        }
    }
    return pids;
}

function worktreeBusy(path: string, branch: string, runnerPid?: number): string {
    if (alive(runnerPid || 0)) return "a test run is still in it";
    const job = queueHolds(path, branch);
    if (job) return `queue job ${job} still names it`;
    const pids = processesIn(path);
    if (pids.length) return `processes still in it (${pids.join(", ")})`;
    return "";
}

const dropRetry = new Map<string, any>();

function scheduleDrop(open: Goal, runnerPid?: number, why?: string): void {
    const path = open.worktree;
    if (!path || dropRetry.has(path)) return;
    const wait = why && why.includes("queue job") ? 60_000 : 15_000;
    const t = setTimeout(() => {
        dropRetry.delete(path);
        if (!existsSync(path)) return;
        dropWorktree(open, alive(runnerPid || 0) ? runnerPid : 0);
    }, wait);
    t.unref?.();
    dropRetry.set(path, t);
}

function dropWorktree(open: Goal, runnerPid?: number): string {
    const path = open.worktree;
    if (!path || !existsSync(path)) return "";
    const branch = open.branch || "";
    if (!treeClean(path)) {
        const said = `left ${path}: uncommitted work (branch ${branch} kept)`;
        log(said);
        return said;
    }
    const why = worktreeBusy(path, branch, runnerPid);
    if (why) {
        scheduleDrop(open, runnerPid, why);
        const said = `left ${path}: ${why} (branch ${branch} kept)`;
        log(said);
        return said;
    }
    const main = mainCheckout(path);
    const r = spawnGit(main || path, ["worktree", "remove", path]);
    if (r.status !== 0) {
        scheduleDrop(open, runnerPid);
        const said = `left ${path}: ${(r.stderr || r.stdout || "git worktree remove failed").trim()} (branch ${branch} kept)`;
        log(said);
        return said;
    }
    const said = `removed ${path} (branch ${branch} kept)`;
    log(said);
    return said;
}

function orchestrateBrief(task: string): string {
    return [
        `Task: ${task}`,
        "If that names a file, read it: it is the task.",
        "",
        "You orchestrate this work on Jucee. The task agent writes the code: this agent's task tool, on whichever " +
        "model the jucee provider serves, and that model is the coding run on the machines. Read the repository's AGENTS.md first: every " +
        "rule in it holds for you and for the task agent's work. Before anything else, read the state yourself: the latest " +
        "commit on main, and /instance and /supervisor on every machine of the cluster (the leader's /peers lists them). Trust " +
        "no state written earlier.",
        "",
        "1. Brief the task agent: which files, what change, what done looks like. Every brief says: write the code and nothing " +
        "else; no builds, no tests, no /instance, no install, no gates, no queue jobs, no jw.py, no jucee_test; no comments in " +
        "code; report back when the change is written.",
        "2. Review what comes back: the whole diff against main and the code around each hunk. It does what the brief asked and " +
        "nothing else, and touches nothing that judges a change (the gates, their prompt and reference files, the guards, the " +
        "runner, clients/, scripts/). It keeps AGENTS.md's rules: no comments; an operation more than one family runs lives in " +
        "engine/core/, and a family's own kernel carries its layer: tag; every family gets the change or the commit says why not; " +
        "nothing assumes two machines; the batched path gets what one-request decode gets; nothing personal; a GPU or transport " +
        "change carries a Source: line. It is correct: buffers sized for every row count (1, 2-8, a full chunk, a chunk's " +
        "remainder), barriers on every split, no stale buffer read after an earlier request, error paths, overflow, races " +
        "between ranks. Say whether it is meant to be exact or allowed to alter output: that decides its tests. Build it " +
        "yourself, make in each folder it touches. Send every finding and every compile error back as file:line, what is " +
        "wrong and what fixed looks like, until the review is clean and it builds. You do not edit its code. Then commit it, " +
        "the message saying what was wrong, what it does now and why.",
        "3. Test in one window per phase, every edit of the phase written and reviewed first, because each window reloads the " +
        "coding model. Before you queue a window, know the next change, since you write it while the window runs. Check nothing else holds the machines (AGENTS.md's shared queue, /instance on every machine); save the " +
        "coding run's launch from GET /reload on its leader into your session folder; DELETE /instance on the leader and wait " +
        "until every machine of the run reads off (stopping is not off); queue the window's kernel-test job and its jw.py arms " +
        "job, saying their length first, and no gate job: the gate is step 5's, once a phase; when its notice comes, read its log, a failure from the engine's own lines first; " +
        "then POST /instance with the saved launch, wait for ready, and give the task agent its next piece. jucee_test is not " +
        "yours to call: outside an /improve goal it runs only for an agent Jucee serves. Whatever model is loaded on the machines is the coding run and " +
        "yours, however it got there: your launch, the operator's, or a request that loaded it on demand. Stop and relaunch it " +
        "whenever a test window needs the machines, and never ask the operator whether you may.",
        "4. Watch the coding run while the task agent works: its work is the long-context, tool-calling workload AGENTS.md tests " +
        "with. Each time the task agent hands back, read the leader's /logs from your last offset (decode t/s and the context it " +
        "ran at, prefill chunks, gate waits, drafting acceptance, warnings and errors) and /instance on every machine of the run. " +
        "Keep decode by context where AGENTS.md keeps results. Anything wrong there is a problem found: fix it through the task " +
        "agent now, or put it to the operator.",
        "5. Land as AGENTS.md says, and never push. Commit on the phase's branch as often as you like while the phase runs. " +
        "When the phase's last change is written: one install, one gate job and one Benchmark for the whole phase, run only for the models whose code the phase touched, then " +
        "land-squash.sh squashes the whole branch into one commit on main. A window before then measures (kernel tests, jw.py " +
        "arms) and neither gates nor lands. Work lands before its phase ends only when main is broken without it.",
        "",
        "When the task agent cannot write a change, you write it, and you do not ask the operator first: when it has failed " +
        "twice on the same piece, or when a fault in the engine or the harness ends its turns before it can finish (a server " +
        "bug that cuts its answers, a run that will not load). Your change takes the task agent's path: a scout reads the " +
        "whole diff as step 2 says, you build and commit it, and the phase's window tests it. Your next report says what you " +
        "wrote and why the task agent could not.",
        "",
        "While a test window holds the machines the task agent has no model to run on, so you write the next change yourself " +
        "and the work does not stop. Write it in a second worktree made at the branch's tip (git worktree add --detach), because " +
        "the files a run is testing are not edited while it is in flight. It takes the task agent's path: a scout on a model the " +
        "machines do not serve reads the whole diff as step 2 says, and the next window tests it. Build it only after the window's " +
        "job has ended, because a build takes CPU from a run on that machine, and commit it there. When the job's notice comes, " +
        "read it first. If the job failed, its fix goes on the branch first, and your change follows it or is dropped if it built " +
        "on what failed. Then cherry-pick your change onto the phase's branch, remove that worktree and brief the task agent on it. " +
        "Only the window's own time is yours.",
        "",
        "This runs as a goal, so you are woken less than a second after you go idle, whether a job has finished or not. Never use " +
        "the wait tool: each call rereads this whole session, and one orchestrator's 456 of them took 8.5 hours on 2026-11-08. " +
        "While a task agent or a queue job is out, write the next change if there is one. Otherwise start one background wait " +
        "on the job's end with a timeout (bash with async and timeout; a task agent's own completion is one), block the todo " +
        "step that waits on it (op block, task the step's exact text, a reason), and end the turn: OMP sends no goal wake while " +
        "a step is blocked, and the job's result starts your next turn. Then unblock the step and start it. Never block a step " +
        "with nothing out: that hangs until someone types. When this session starts or resumes, list the todos first: a blocked " +
        "step whose job has a done line in the queue's done.log is unblocked and read now, and a blocked step whose job is still " +
        "out gets its background wait again, because a wait dies with the session. A job goes in the queue only through qadd.sh: " +
        "a hand edit of a .q file can run a job twice. Jobs use the tools, never hand-written shell functions or inline scripts: " +
        "jw.py arms FILE for Benchmark arms with their settings, jw.py bench-body to build a Benchmark body, jw.py wait-build after " +
        "an install, jw.py profile for a kernel's GPU cost, and qadd.sh --needs NAME when a job depends on another having passed. " +
        "python3 clients/jw.py with no arguments describes each, and the tools document you read at the start has a job line to copy for every case. " +
        "The queue refuses a job line that is a hand-written script and says what to use; if no tool does what the job needs, ask for one. " +
        "Complete the goal " +
        "when its work has landed, or was rejected with its numbers kept and its branch removed. Pause it when the next step is " +
        "a decision only the operator can make, after asking it: accepting a figure under its bar is one; a choice your own " +
        "measurements can settle is not, so measure, do what the numbers support, and say what you did in your next report. You " +
        "never edit a gate or its stored readings, and never run its record. A failure you cannot fix is reported and the goal paused, not " +
        "retried on each wake.",
    ].join("\n");
}

const ROUNDS = Number(process.env.JUCEE_IMPROVE_ROUNDS) || 40;

function existingWorktree(cwd: string) {
    const top = gitTop(cwd);
    const main = mainCheckout(cwd);
    if (!top || !main) return { error: `${cwd} is not inside a git checkout of Jucee` };
    if (top === main) return undefined;
    const branch = gitOut(top, ["rev-parse", "--abbrev-ref", "HEAD"]).trim();
    if (!branch || branch === "HEAD")
        return { error: `${top} is on no branch; /improve new <goal> starts from main` };
    if (branch === "main") return undefined;
    return { worktree: top, branch };
}

function goalWorktree(cwd: string, text: string, keep?: boolean) {
    if (keep) {
        const have = existingWorktree(cwd);
        if (have && "error" in have) return have;
        if (have) return { ...have, kept: true };
    }
    const main = mainCheckout(cwd);
    if (!main) return { error: `${cwd} is not inside a git checkout of Jucee` };
    const slug = text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim().split(/\s+/).slice(0, 5).join("-")
        .slice(0, 40).replace(/-+$/, "") || "goal";
    const git = (...args: string[]) => spawnGit(main, args);
    git("worktree", "prune");
    for (let n = 1; n < 100; n++) {
        const branch = n === 1 ? slug : `${slug}-${n}`;
        const worktree = join(dirname(main), `${basename(main)}-${branch}`);
        if (existsSync(worktree) || git("rev-parse", "--verify", "-q", `refs/heads/${branch}`).status === 0) continue;
        const made = git("worktree", "add", "-b", branch, worktree, "main");
        if (made.status !== 0) return { error: (made.stderr || made.stdout || "git worktree add failed").trim() };
        return { worktree, branch };
    }
    return { error: `every worktree name for ${slug} is taken` };
}

function startGoal(pi: ExtensionAPI, ctx: any, g: Goal, keep?: boolean): void {
    const cwd = ctx?.cwd || process.cwd();
    const made = goalWorktree(cwd, g.text, keep);
    if ("error" in made) {
        log(`goal not set: ${made.error}`);
        ctx?.ui?.notify?.(`Jucee: the goal was not set: ${made.error}`, "warning");
        return;
    }
    g.worktree = made.worktree;
    g.branch = made.branch;
    goal = g;
    paused = ""; failedTurns = 0; emptyTurns = 0;
    g.lastDiff = diffFingerprint(g.worktree);
    g.base = gitOut(g.worktree, ["merge-base", "HEAD", "main"]).trim() || headOf(g.worktree);
    log(`goal set in ${g.worktree} (branch ${g.branch}): ${g.text}`);
    pi.sendUserMessage(
        `Goal: ${g.text}\n\n` +
        (g.speed ? `Every round also runs benchmark ${g.speed.baseline} (${g.speed.model} as ${g.speed.strategy}) again and ` +
            `compares decode tokens per second against it; the goal closes by itself once every gate passes and decode ` +
            `is ${g.speed.target}% above it. The gates keep the speed from costing intelligence.\n\n` : "") +
        `Work on it in its own worktree, ${g.worktree} (branch ${g.branch}${made.kept ? "" : ", made from main"}), following the ` +
        `repository's AGENTS.md, or its CONTRIBUTING.md where it has none. Every file you read, edit and build is under ` +
        `that folder; the main checkout stays on main, and edits there are refused while the goal is open. Commit ` +
        `on ${g.branch} as you go. You run on the machines this is tested on, so you cannot launch models yourself: ` +
        `the jucee_test tool queues the work that needs the machines in the shared queue (the kernel and model tests, ` +
        `then, when you ask for the gates or your checks need the new build, one job for the install, the landing ` +
        `gates (intelligence scores against their anchors, speed) and any checks you give it (launches alone, as a ` +
        `pipeline or tensor split, chats, text comparisons across splits, fixture scores against an anchor, ` +
        `benchmarks, your own probe scripts against the app's API)), unloads you once its jobs are queued, loads you ` +
        `again after them and returns the verdict. Every time you finish a turn with the code changed, local checks ` +
        `run by themselves: the guards, the named suite sections, and a compile, while you stay loaded. They skip ` +
        `the install, the gates, the kernel and model tests, and any standing checks. They do not unload you. A ` +
        `supervisor/ or console/ change that named no section skips that suite and the report says so: jucee_test ` +
        `still owes the full suite. Write every change of the phase, then call jucee_test with the gates on the code ` +
        `as it stands, then jucee_done with a summary. A goal that named a speed target still runs the benchmark and ` +
        `the gates each round, because that is how it closes.`);
}

async function goalRound(pi: ExtensionAPI, ctx: any, event?: any): Promise<void> {
    if (!goal || paused) return;
    if (looping) {
        if (looping !== goal) heldRound = { ctx, event };
        return;
    }
    looping = goal;
    try {
        const g = goal;
        const stop = lastStop(event);
        if (stop.reason === "aborted" || stop.reason === "cancelled") { pause(ctx, "the turn was interrupted"); return; }
        if (stop.reason === "error") {
            if (HELD_BY.test(stop.error ?? "")) return;
            failedTurns += 1;
            if (failedTurns >= PAUSE_AFTER) { pause(ctx, `${failedTurns} turns in a row failed (${(stop.error ?? "").split("\n")[0]})`); return; }
            const wait = 30_000 * failedTurns;
            ctx?.ui?.setStatus?.("jucee-goal", `turn failed; trying again in ${wait / 1000} s`);
            setTimeout(() => {
                if (goal !== g) return;
                ctx?.ui?.setStatus?.("jucee-goal", undefined);
                if (!paused) pi.sendUserMessage(`The last turn failed (${(stop.error ?? "error").split("\n")[0]}). Continue: ${g.text}`);
            }, wait);
            return;
        }
        failedTurns = 0;
        const cwd = g.worktree || ctx?.cwd || process.cwd();
        const diff = diffFingerprint(cwd);
        const head = headTree(cwd);
        if (diff === g.lastDiff) {
            emptyTurns += 1;
            if (emptyTurns >= PAUSE_AFTER) { pause(ctx, `${emptyTurns} turns in a row changed nothing`); return; }
            const tested = lastTest && lastTest.diff === head;
            pi.sendUserMessage(tested
                ? `The goal is still open: ${g.text}. ${lastTest!.verdict === "pass" && lastTest!.gates ? "The last test passed with the gates; if the goal is met, call jucee_done." : lastTest!.verdict === "pass" ? "The last test skipped the gates. Call jucee_test with the gates when the goal is met." : "The last test did not pass."} Otherwise make the next change.`
                : `Nothing in the repository changed this turn. Keep working on: ${g.text}`);
            return;
        }
        g.lastDiff = diff;
        emptyTurns = 0;
        if (g.speed && lastTest && lastTest.diff === head && !lastTest.loadedOnly) {
            pi.sendUserMessage(`You tested this commit already (${lastTest.verdict}). Continue: ${g.text}`);
            return;
        }
        const params: TestParams = { ...standingSuites };
        if (g.speed) {
            takeMachineRound(g, false);
            ctx?.ui?.notify?.(`Jucee: testing round ${g.round}`, "info");
            Object.assign(params, { baseline: g.speed.baseline, benchStrategy: g.speed.strategy, benchModel: g.speed.model });
        } else {
            ctx?.ui?.notify?.("Jucee: local checks", "info");
            params.gates = false;
            params.loadedOnly = true;
        }
        const st = await runTest(pi, params, ctx, undefined,
            (text) => { if (goal === g) ctx?.ui?.setStatus?.("jucee-goal", g.speed ? `round ${g.round}: ${text}` : `local: ${text}`); });
        if (goal !== g) {
            log(`${g.speed ? `round ${g.round}` : "local checks"} ended (${st.verdict}) after its goal was stopped or replaced`);
            return;
        }
        ctx?.ui?.setStatus?.("jucee-goal", undefined);
        const report = testReport(st);
        const decode = (st.steps ?? []).find((step: any) => step.name === "benchmark" && step.ok)?.change?.decode;
        if (g.speed && st.verdict === "pass" && decode != null && decode >= g.speed.target) {
            goal = undefined;
            ctx?.ui?.notify?.(`Jucee: decode +${decode}%: target met in ${g.round} round(s)`, "info");
            pi.sendUserMessage(`Target met: decode is +${decode}% against the starting result, every gate passed.\n\n${report}\n\nSummarise what you changed and why. Change nothing else.`);
            return;
        }
        if (g.speed && g.round >= g.maxRounds) {
            goal = undefined;
            ctx?.ui?.notify?.(`Jucee: stopped after ${g.round} rounds`, "warning");
            pi.sendUserMessage(`That was the last round (${g.round}); the goal stays open.\n\n${report}\n\nSummarise what was tried and what each attempt measured, and leave the repository at the best passing state.`);
            return;
        }
        const where = g.speed && decode != null ? ` Decode is ${decode >= 0 ? "+" : ""}${decode}% against the starting result; the target is +${g.speed.target}%.` : "";
        const why = st.verdict === "pass" ? "" : " A check failed: fix the cause, or revert the change.";
        pi.sendUserMessage(g.speed
            ? `Round ${g.round} results.${where}${why}\n\n${report}\n\nContinue: ${g.text}`
            : `Local checks.${why}\n\n${report}\n\nThis round did not run the machines. Finish the phase, then call jucee_test.\n\nContinue: ${g.text}`);
    } catch (error) {
        log(`goal round failed: ${error}`);
    } finally {
        looping = undefined;
        const held = heldRound;
        heldRound = undefined;
        if (held) void goalRound(pi, held.ctx, held.event);
    }
}

function registerGoals(pi: ExtensionAPI): void {
    pi.registerTool({
        name: "jucee_done",
        label: "Jucee goal done",
        description: "Say the goal you were given with /improve is met. Accepted only when the code as it stands passed a jucee_test run with the gates; otherwise refused with the reason.",
        parameters: Type.Object({ summary: Type.String({ description: "What changed, what the tests measured, and how the goal is met." }) }),
        async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
            const text = (t: string) => ({ content: [{ type: "text" as const, text: t }], details: {} });
            if (!goal) return text("No goal is open.");
            const cwd = goal.worktree || ctx?.cwd || process.cwd();
            if (!treeClean(cwd))
                return text("Refused: the worktree has uncommitted changes. Commit or discard them, then call jucee_test with the gates.");
            if (!lastTest || lastTest.diff !== headTree(cwd) || lastTest.loadedOnly)
                return text("Refused: the code as it stands has not been tested with the machines. Call jucee_test (with the gates) first.");
            if (!lastTest.gates) return text("Refused: the last test skipped the gates. Run jucee_test with the gates on the code as it stands.");
            if (lastTest.verdict !== "pass") return text("Refused: the last test of this code failed.");
            log(`goal met: ${goal.text} -- ${params.summary}`);
            ctx?.ui?.notify?.("Jucee: goal met", "info");
            goal = undefined;
            return text("Goal closed.");
        },
    });
    pi.registerCommand("improve", {
        description: "Work on any goal unattended: local checks after every turn, jucee_test for the machines: /improve add Muse Spark tensor support, /improve new <goal> from main, /improve stop",
        handler: async (args: string, ctx: any) => {
            const a = improveArgs(args);
            if (a.cmd === "stop") {
                const open = goal;
                const pid = runner && !runner.exited ? runner.pid : 0;
                goal = undefined; paused = ""; stopRunner(ctx);
                const dropped = open ? dropWorktree(open, pid) : "";
                ctx?.ui?.notify?.(`Jucee: goal stopped${dropped ? `. ${dropped}` : ""}`, "info");
                return;
            }
            if (a.cmd === "resume") {
                if (!goal) { ctx?.ui?.notify?.("No goal is open: /improve <what to improve>", "warning"); return; }
                paused = ""; failedTurns = 0; emptyTurns = 0;
                ctx?.ui?.notify?.("Jucee: goal resumed", "info");
                pi.sendUserMessage(`Continue: ${goal.text}`);
                return;
            }
            if (a.cmd === "empty") {
                ctx?.ui?.notify?.("Say the goal: /improve <what to improve>, /improve new <goal> for a fresh worktree from main", "warning");
                return;
            }
            if (a.cmd === "goal" && goal) {
                continueGoal(pi, ctx, a.text);
                return;
            }
            if (goal) {
                const open = goal;
                const pid = runner && !runner.exited ? runner.pid : 0;
                replaceGoal(ctx, open);
                const dropped = dropWorktree(open, pid);
                if (dropped) ctx?.ui?.notify?.(dropped, "info");
            }
            const { speed, said } = await speedTarget(a.text);
            if (said) ctx?.ui?.notify?.(`Jucee: ${said}`, speed ? "info" : "warning");
            startGoal(pi, ctx, { text: a.text, round: 0, maxRounds: ROUNDS, lastDiff: "", speed }, a.cmd === "goal");
        },
    });
    pi.registerCommand("jucee-orchestrate", {
        description: "Orchestrate work on Jucee as a goal: the task agent writes the code, you review and test it: /jucee-orchestrate <task, or a file that holds it>   (/jucee-orchestrate stop)",
        handler: async (args: string, ctx: any) => {
            const words = args.trim();
            const modes = ctx?.sessionModes;
            if (words === "stop") {
                const r = await modes?.set?.({ mode: "goal", action: "drop" });
                ctx?.ui?.notify?.(r?.ok ? "Jucee: orchestration stopped" : `Jucee: ${r?.message ?? "this agent has no goal mode"}`, r?.ok ? "info" : "warning");
                return;
            }
            if (!words) { ctx?.ui?.notify?.("Say the task: /jucee-orchestrate <task, or a file that holds it>", "warning"); return; }
            if (goal) { ctx?.ui?.notify?.("Jucee: an /improve goal is open: /improve stop first", "warning"); return; }
            if (typeof modes?.set !== "function") {
                log("orchestrate refused: this agent has no goal mode");
                ctx?.ui?.notify?.("Jucee: /jucee-orchestrate needs OMP's goal mode, in an interactive OMP session", "warning");
                return;
            }
            const set = await modes.set({ mode: "goal", action: "enter", objective: `Orchestrate this work on Jucee as the brief that opened the goal says: ${words}` });
            if (!set?.ok) {
                log(`orchestrate refused: ${set?.message ?? "no answer"}`);
                ctx?.ui?.notify?.(`Jucee: the goal was not set: ${set?.message ?? "no answer"}`, "warning");
                return;
            }
            log(`orchestrate goal set: ${words.slice(0, 160)}`);
            pi.sendUserMessage(orchestrateBrief(words));
        },
    });
    let settledSeen = false;
    pi.on("agent_settled" as any, (event: any, ctx: any) => { settledSeen = true; void goalRound(pi, ctx, event); });
    pi.on("agent_end", (event: any, ctx: any) => {
        if (settledSeen || !goal) return;
        setTimeout(() => {
            if (settledSeen || !goal) return;
            let idle = true;
            try { idle = !ctx?.isIdle || ctx.isIdle(); } catch { return; }
            if (idle) void goalRound(pi, ctx, event);
        }, 2_000);
    });
}

export default async function activate(pi: ExtensionAPI): Promise<void> {
    registerTestTool(pi);
    registerGoals(pi);
    try {
        const found = await discoverJuceeModels();
        publish(pi, found.url, found.models);
    } catch (error) {
        log(`startup discovery failed: ${error}`);
        publish(pi, servingUrl, []);
        published = "";
        unreadable = true;
    }
    const start = (_event: any, ctx: any) => {
        followedAgent ??= pi;
        if (pi !== followedAgent) return;
        currentCtx = ctx;
        if (!timer) {
            timer = setInterval(() => { if (currentCtx) void poll(pi, currentCtx); }, POLL_MS);
            (timer as any)?.unref?.();
        }
        followed = "";
        sessionBase = headOf(ctx?.cwd || process.cwd());
        void poll(pi, ctx);
    };
    pi.on("session_start", start);
    pi.on("session_switch", start);
    pi.on("before_agent_start" as any, async (event: any, ctx: any) => {
        if (servedHere(ctx) && (!runInfo || pi !== followedAgent)) runInfo = await readRun(servingUrl);
        const line = selfLine(ctx);
        if (!line) return undefined;
        const prompt = event?.systemPrompt;
        return { systemPrompt: Array.isArray(prompt) ? [...prompt, line] : `${prompt ?? ""}\n\n${line}` };
    });
    pi.on("tool_call" as any, async (event: any, ctx: any) => {
        const why = refusal(event, ctx);
        if (!why) return undefined;
        log(`refused ${event?.toolName}: ${String(event?.input?.command ?? event?.input?.path ?? "").slice(0, 160)}`);
        return { block: true, reason: why };
    });
    pi.on("agent_end", (event: any, ctx: any) => {
        if (pi !== followedAgent) return;
        const stop = lastStop(event);
        const by = stop.reason === "error" ? HELD_BY.exec(stop.error ?? "")?.[1] : undefined;
        if (by) awaitHold(pi, ctx, by);
    });
}
