import { spawn, spawnSync } from "node:child_process";
import { createServer } from "node:http";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, copyFileSync, realpathSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const EXT = resolve(process.argv[2] ?? join(homedir(), ".omp", "agent", "extensions", "jucee-models.ts"));
const HERE = dirname(fileURLToPath(import.meta.url));
const LOCAL = 18700, PEER = 18701, OTHER = 18702;
const POLL_MS = 500;
const SETTLE_MS = 2_500;

const glmFlash = ["glm-5.3-flash", "glm-5.3-flash-chat", "glm-5.3-flash-reasoner"];
const glm = ["glm-5.3", "glm-5.3-chat", "glm-5.3-reasoner"];
const deepseek = ["deepseek-v4.1-flash"];
const state = { local: glmFlash, peer: null, ctx: 262144, vision: false, rowVision: true, hold: null, childEdit: null };
const guard = { called: 0, tools: [], result: "" };

function models(ids) {
    return { object: "list", data: (ids ?? []).map((id) => ({ id, object: "model", ...(state.rowVision === false ? {} : { vision: Boolean(state.vision) }), context_length: state.ctx, top_provider: { context_length: state.ctx, max_completion_tokens: state.ctx } })) };
}

const STREAM_MS = 4_000;
const stream = { started: 0, ended: 0, model: "", asked: 0, active: 0, quietSince: Date.now(), lastUser: "" };
function streamReply(req, res) {
    let raw = "";
    req.on("data", (d) => { raw += d; });
    req.on("end", async () => {
        let editAt = null;
        try {
            const asked = JSON.parse(raw);
            stream.model = asked.model;
            const user = (asked.messages ?? []).filter((m) => m.role === "user").at(-1)?.content;
            stream.lastUser = typeof user === "string" ? user : JSON.stringify(user ?? "");
            const answered = (asked.messages ?? []).filter((m) => m.role === "tool");
            if (state.childEdit && answered.length)
                guard.result = answered.map((m) => typeof m.content === "string" ? m.content : JSON.stringify(m.content)).join("\n");
            if (state.childEdit && !answered.length) {
                guard.tools = (asked.tools ?? []).map((tool) => tool?.function?.name);
                if (guard.tools.includes("write")) editAt = state.childEdit;
            }
        } catch {}
        if (state.hold) {
            res.writeHead(503, { "content-type": "application/json" }).end(JSON.stringify({ error: { type: "model_not_loadable", code: "model_not_loadable",
                message: `The machines are held by ${state.hold} until its job ends. A queue job is running here, so no model can load until it is done.` } }));
            return;
        }
        const chunk = (delta, finish = null) => `data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 0, model: stream.model, choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        res.write(chunk({ role: "assistant", content: "" }));
        if (editAt) {
            guard.called++;
            const args = { path: editAt, content: "written by a task agent\n" };
            res.write(chunk({ tool_calls: [{ index: 0, id: "call_write", type: "function", function: { name: "write", arguments: JSON.stringify(args) } }] }));
            res.write(chunk({}, "tool_calls"));
            res.write("data: [DONE]\n\n");
            res.end();
            return;
        }
        stream.asked++;
        stream.active++;
        stream.started = Date.now();
        const words = ["Hello", " from", " the", " fake", " Jucee", "."];
        for (const word of words) {
            await new Promise((ok) => setTimeout(ok, STREAM_MS / words.length));
            res.write(chunk({ content: word }));
        }
        res.write(chunk({}, "stop"));
        res.write("data: [DONE]\n\n");
        stream.ended = Date.now();
        stream.active--;
        stream.quietSince = Date.now();
        res.end();
    });
}

const KEY = "e2e-Cluster-Key-7";
const peerAuth = { asked: 0, refused: 0 };
function serve(port, which) {
    const server = createServer((req, res) => {
        const ids = state[which];
        let body;
        if (which === "peer") {
            peerAuth.asked++;
            if (req.headers.authorization !== `Bearer ${KEY}`) { peerAuth.refused++; res.writeHead(401).end(); return; }
        }
        if (which === "local" && req.url === "/cluster/apikey") body = { apiKey: KEY, own: true };
        else if (req.url === "/supervisor") body = { instance: { state: ids ? "ready" : "idle" }, ...(state.hold ? { loadHeldUntil: Math.floor(Date.now() / 1000) + 600, loadHeldBy: state.hold } : {}) };
        else if (req.url === "/peers") body = { peers: [{ name: "Fake Studio", nodeId: "fake", ip: "127.0.0.1", port: PEER, probe: { supervisor: { instance: { state: state.peer ? "ready" : "idle" } } } }] };
        else if (req.url === "/v1/models") body = models(ids);
        else if (req.url === "/models") body = { models: ids ? [{ running: true, vision: state.vision }] : [] };
        else if (req.url === "/v1/chat/completions" && req.method === "POST") { streamReply(req, res); return; }
        else { res.writeHead(404).end(); return; }
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(body));
    });
    return new Promise((ok) => server.listen(port, "127.0.0.1", () => ok(server)));
}

const home = mkdtempSync(join(tmpdir(), "omp-jucee-e2e-"));
mkdirSync(join(home, ".jucee"), { recursive: true });
let local = await serve(LOCAL, "local");
const peer = await serve(PEER, "peer");

const delegator = { delegated: 0, answered: 0 };
function serveDelegator(port) {
    const server = createServer((req, res) => {
        if (req.url === "/v1/models") {
            res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ object: "list", data: [{ id: "delegator", object: "model" }] }));
            return;
        }
        if (req.url !== "/v1/chat/completions" || req.method !== "POST") { res.writeHead(404).end(); return; }
        let raw = "";
        req.on("data", (d) => { raw += d; });
        req.on("end", () => {
            let messages = [], tools = [];
            try { ({ messages = [], tools = [] } = JSON.parse(raw)); } catch {}
            const canDelegate = tools.some((tool) => tool?.function?.name === "task");
            const chunk = (delta, finish = null) => `data: ${JSON.stringify({ id: "d", object: "chat.completion.chunk", created: 0, model: "delegator", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            res.write(chunk({ role: "assistant", content: "" }));
            if (!canDelegate || messages.some((m) => m.role === "tool")) {
                if (canDelegate) delegator.answered++;
                res.write(chunk({ content: "Done." }));
                res.write(chunk({}, "stop"));
            } else {
                delegator.delegated++;
                const args = { context: "e2e", tasks: [{ name: "Child", solutionSpace: "e2e", task: "Say hello." }] };
                res.write(chunk({ tool_calls: [{ index: 0, id: "call_task", type: "function", function: { name: "task", arguments: JSON.stringify(args) } }] }));
                res.write(chunk({}, "tool_calls"));
            }
            res.write("data: [DONE]\n\n");
            res.end();
        });
    });
    return new Promise((ok) => server.listen(port, "127.0.0.1", () => ok(server)));
}
const other = await serveDelegator(OTHER);

function launchOmp(args, cwd) {
    const proc = spawn("omp", args, {
        cwd,
        env: { ...process.env, HOME: home, JUCEE_ORIGIN: `http://127.0.0.1:${LOCAL}`, JUCEE_POLL_MS: String(POLL_MS), HF_TOKEN: "" },
        stdio: ["pipe", "pipe", "pipe"],
    });
    let stderr = "";
    proc.stderr.on("data", (d) => { stderr += d; });
    const pending = new Map();
    let buffer = "";
    proc.stdout.on("data", (chunk) => {
        buffer += chunk;
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (!line) continue;
            let msg;
            try { msg = JSON.parse(line); } catch { continue; }
            if (msg.type === "response" && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
        }
    });
    let seq = 0;
    const rpc = (type, extra = {}) => {
        const id = `r${++seq}`;
        return new Promise((ok, fail) => {
            const t = setTimeout(() => fail(new Error(`${type} timed out; stderr: ${stderr.slice(-2000)}`)), 30_000);
            pending.set(id, (msg) => { clearTimeout(t); ok(msg); });
            proc.stdin.write(JSON.stringify({ id, type, ...extra }) + "\n");
        });
    };
    return { proc, rpc };
}

const first = launchOmp([
    "--mode", "rpc", "--no-ui", "--no-session", "--no-tools", "--no-title", "--no-extensions", "--no-skills", "--no-rules", "--no-lsp",
    "-e", EXT, "--model", "jucee/glm-5.3-flash", "--thinking", "max",
]);
let second, third;
const rpc = first.rpc;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

async function look(ask = rpc) {
    const s = await ask("get_state");
    const a = await ask("get_available_models");
    const list = (a.data?.models ?? []).filter((m) => m.provider === "jucee");
    return {
        session: s.data?.model ? { id: s.data.model.id, provider: s.data.model.provider, baseUrl: s.data.model.baseUrl, contextWindow: s.data.model.contextWindow } : null,
        thinking: s.data?.thinkingLevel,
        picker: list.map((m) => `${m.id} @ ${m.baseUrl}`).sort(),
        images: list.filter((m) => Array.isArray(m.input) && m.input.includes("image"))
                    .map((m) => m.id).sort(),
    };
}

const results = [];
let failed = 0;
function check(step, name, ok, seen) {
    results.push({ step, check: name, ok, seen });
    if (!ok) failed++;
    console.log(`${ok ? "PASS" : "FAIL"}  ${step}: ${name}${ok ? "" : `\n      saw ${JSON.stringify(seen)}`}`);
}
const at = (port) => `http://127.0.0.1:${port}/v1`;
const visible = (ids) => ids.filter((id) => !/-reasoner$/.test(id) || !ids.includes(id.replace(/-reasoner$/, "")));
const pick = (ids, port) => visible(ids).map((id) => `${id} @ ${at(port)}`).sort();

try {
    let v = await look();
    check("start", "picker lists what Jucee serves", JSON.stringify(v.picker) === JSON.stringify(pick(glmFlash, LOCAL)), v.picker);
    check("start", "session is on the served model", v.session?.id === "glm-5.3-flash" && v.session?.baseUrl === at(LOCAL), v.session);
    check("start", "thinking level is max", v.thinking === "max", v.thinking);

    state.vision = "/fake/vision.gguf";
    await sleep(SETTLE_MS);
    v = await look();
    const seenImages = (ids) => v.images.filter((id) => ids.includes(id)).sort();
    check("vision", "the picker carries the image input when the run has an encoder (11)",
          JSON.stringify(seenImages(glmFlash)) === JSON.stringify(visible(glmFlash).slice().sort()), v.images);
    state.vision = false;
    await sleep(SETTLE_MS);
    v = await look();
    check("vision", "and drops it when the next run has none, the ids unchanged (11)",
          v.images.length === 0, v.images);
    state.vision = "/fake/vision.gguf";
    await sleep(SETTLE_MS);
    v = await look();
    check("vision", "and takes it back on the run after that (11)",
          seenImages(glmFlash).length === visible(glmFlash).length, v.images);
    state.rowVision = false; state.vision = true;
    await sleep(SETTLE_MS);
    v = await look();
    check("vision", "a build whose rows say nothing keeps the registry's answer (11)",
          seenImages(glmFlash).length === visible(glmFlash).length, v.images);
    state.rowVision = true; state.vision = false;
    await sleep(SETTLE_MS);
    v = await look();
    check("vision", "and a run without an encoder is text-only again (11)",
          v.images.length === 0, v.images);

    state.local = deepseek; state.ctx = 393216;
    await sleep(SETTLE_MS);
    v = await look();
    check("switch model", "picker shows the new model and only it (1, 2)", JSON.stringify(v.picker) === JSON.stringify(pick(deepseek, LOCAL)), v.picker);
    check("switch model", "session moved to the new model (3)", v.session?.id === "deepseek-v4.1-flash" && v.session?.contextWindow === 393216, v.session);
    check("switch model", "thinking level kept (6)", v.thinking === "max", v.thinking);

    state.local = glm; state.ctx = 262144;
    await sleep(SETTLE_MS);
    await rpc("set_model", { provider: "jucee", modelId: "glm-5.3-chat" });
    state.local = glmFlash;
    await sleep(SETTLE_MS);
    v = await look();
    check("switch from -chat", "session moved to the -chat alias of the new model (4)", v.session?.id === "glm-5.3-flash-chat", v.session);

    state.local = null; state.peer = glm;
    await sleep(SETTLE_MS);
    v = await look();
    check("run led by peer", "picker lists the peer's models at the peer (5)", JSON.stringify(v.picker) === JSON.stringify(pick(glm, PEER)), v.picker);
    check("run led by peer", "session moved to the peer's -chat alias (4, 5)", v.session?.id === "glm-5.3-chat" && v.session?.baseUrl === at(PEER), v.session);
    check("run led by peer", "the peer was asked with this Mac's API key, never without it (12)",
        peerAuth.asked > 0 && peerAuth.refused === 0, peerAuth);

    state.peer = null; state.local = glm;
    await sleep(SETTLE_MS);
    v = await look();
    check("same model, moved here", "session keeps its id and moves machine (5)", v.session?.id === "glm-5.3-chat" && v.session?.baseUrl === at(LOCAL), v.session);

    await new Promise((ok) => local.close(ok)); local.closeAllConnections?.();
    await sleep(SETTLE_MS);
    v = await look();
    check("supervisor unreadable", "picker keeps its list (7)", JSON.stringify(v.picker) === JSON.stringify(pick(glm, LOCAL)), v.picker);

    local = await serve(LOCAL, "local");
    state.local = null;
    await sleep(SETTLE_MS);
    v = await look();
    check("run stopped", "picker lists no Jucee model (8)", v.picker.length === 0, v.picker);

    state.local = deepseek; state.ctx = 393216;
    await sleep(SETTLE_MS);
    v = await look();
    check("model loaded again", "picker and session follow (2, 3)", JSON.stringify(v.picker) === JSON.stringify(pick(deepseek, LOCAL)) && v.session?.id === "deepseek-v4.1-flash", { picker: v.picker, session: v.session });

    const before = (await look()).session?.id;
    const sent = Date.now();
    const prompt = rpc("prompt", { message: "Say hello." });
    for (let i = 0; i < 50 && !stream.started; i++) await sleep(100);
    state.local = glmFlash; state.ctx = 262144;
    await prompt;
    for (let i = 0; i < 100 && !stream.ended; i++) await sleep(100);
    await sleep(SETTLE_MS);
    v = await look();
    const moved = readFileSync(join(home, ".jucee", "agent-extension.log"), "utf8").trim().split("\n")
        .filter((line) => line.includes(`session moved from ${before} `)).map((line) => Date.parse(line.split(" ")[0])).filter((t) => t >= sent);
    check("switch mid-reply", "the reply streamed on the model it started with (10)", stream.started > 0 && stream.ended > stream.started && stream.model === before, { stream, before });
    check("switch mid-reply", "the session moved only after the reply ended (10)", moved.length === 1 && moved[0] >= stream.ended, { moved, ended: stream.ended });
    check("switch mid-reply", "the session is on the new model (3)", v.session?.id === "glm-5.3-flash", v.session);

    const asked = Date.now();
    await rpc("prompt", { message: "/jucee-orchestrate land the change" });
    await sleep(1_000);
    const orchestrate = readFileSync(join(home, ".jucee", "agent-extension.log"), "utf8").trim().split("\n")
        .filter((line) => line.includes(" orchestrate "));
    check("orchestrate", "/jucee-orchestrate is the extension's command: without goal mode it refuses and sends the model nothing",
        orchestrate.some((line) => line.includes("orchestrate refused")) && stream.started < asked, { orchestrate, started: stream.started, asked });

    state.hold = "queue:e2e-job";
    const heldFrom = Date.now();
    const askedBeforeHold = stream.asked;
    const extensionLines = () => readFileSync(join(home, ".jucee", "agent-extension.log"), "utf8").trim().split("\n");
    const waitLine = (line) => line.includes("a turn failed on the hold by queue:e2e-job");
    await rpc("set_auto_retry", { enabled: false });
    await rpc("prompt", { message: "Say hello again." });
    for (let i = 0; i < 300 && !extensionLines().some(waitLine); i++) await sleep(100);
    await sleep(SETTLE_MS);
    const askedUnderHold = stream.asked - askedBeforeHold;
    const waited = extensionLines().some(waitLine);
    state.hold = null;
    for (let i = 0; i < 300 && !(stream.asked > askedBeforeHold && stream.ended > heldFrom && !stream.active); i++) await sleep(100);
    check("hold", "a turn a queue job's hold refused goes on by itself once the hold ends, and not before",
        waited && askedUnderHold === 0 && stream.asked > askedBeforeHold && /free again/.test(stream.lastUser),
        { waited, askedUnderHold, asked: stream.asked - askedBeforeHold, lastUser: stream.lastUser.slice(0, 160) });
    await rpc("set_auto_retry", { enabled: true });

    first.proc.kill();
    state.local = glmFlash; state.ctx = 262144;
    await sleep(SETTLE_MS);
    const agentDir = join(home, ".omp", "agent");
    mkdirSync(join(agentDir, "extensions"), { recursive: true });
    copyFileSync(EXT, join(agentDir, "extensions", "jucee-models.ts"));
    writeFileSync(join(agentDir, "models.yml"), [
        "providers:", "  other:", `    baseUrl: http://127.0.0.1:${OTHER}/v1`, "    auth: none", "    api: openai-completions", "    models:",
        "      - id: delegator", "        name: Delegator", "        reasoning: false", "        input: [text]", "        contextWindow: 128000", "        maxTokens: 8192", "",
    ].join("\n"));
    writeFileSync(join(agentDir, "config.yml"), ["task:", "  agentModelOverrides:", "    task: jucee/glm-5.3-flash", "  agentAdvisor:", "    task: \"off\"", ""].join("\n"));
    const repos = join(realpathSync(home), "repos");
    const git = (...args) => spawnSync("git", args, { encoding: "utf8" });
    git("init", "-q", join(repos, "main"));
    git("-C", join(repos, "main"), "-c", "user.name=e2e", "-c", "user.email=e2e@e2e", "commit", "-q", "--allow-empty", "-m", "e2e");
    git("-C", join(repos, "main"), "worktree", "add", "-q", "--detach", join(repos, "task"));
    state.childEdit = join(repos, "main", "guarded.txt");
    second = launchOmp([
        "--mode", "rpc", "--no-ui", "--no-session", "--tools", "task", "--no-title", "--no-skills", "--no-rules", "--no-lsp", "--no-context-files",
        "--model", "other/delegator",
    ], join(repos, "task"));
    const childAskedBefore = stream.asked;
    await second.rpc("prompt", { message: "Delegate this." });
    for (let i = 0; i < 600 && !(delegator.answered && stream.asked > childAskedBefore && !stream.active && Date.now() - stream.quietSince > 3_000); i++) await sleep(100);
    state.local = deepseek; state.ctx = 393216;
    await sleep(SETTLE_MS);
    v = await look(second.rpc);
    check("task agent", "a task agent on Jucee never moves the session that started it onto Jucee",
        delegator.delegated >= 1 && delegator.answered >= 1 && stream.asked > childAskedBefore && v.session?.provider === "other" && v.session?.id === "delegator",
        { delegator, childRequests: stream.asked - childAskedBefore, session: v.session });
    check("task agent", "a task agent's edit in the main checkout is refused with the reason, and nothing is written",
        guard.called >= 1 && /main checkout/.test(guard.result) && !existsSync(state.childEdit),
        { guard, wrote: existsSync(state.childEdit) });

    second.proc.kill();
    state.local = glmFlash; state.ctx = 262144;
    await sleep(SETTLE_MS);
    const goalRepo = join(repos, "goal");
    git("init", "-q", "-b", "main", goalRepo);
    git("-C", goalRepo, "-c", "user.name=e2e", "-c", "user.email=e2e@e2e", "commit", "-q", "--allow-empty", "-m", "e2e");
    state.childEdit = join(goalRepo, "goal-edit.txt");
    guard.called = 0; guard.tools = []; guard.result = "";
    third = launchOmp([
        "--mode", "rpc", "--no-ui", "--no-session", "--tools", "write", "--no-title", "--no-extensions", "--no-skills", "--no-rules",
        "--no-lsp", "--no-context-files", "-e", EXT, "--model", "jucee/glm-5.3-flash",
    ], goalRepo);
    await third.rpc("prompt", { message: "/improve keep the e2e goal" });
    for (let i = 0; i < 600 && !(guard.called >= 1 && guard.result); i++) await sleep(100);
    const goalTree = join(repos, "goal-keep-the-e2e-goal");
    const goalBranch = git("-C", goalTree, "rev-parse", "--abbrev-ref", "HEAD").stdout?.trim();
    check("goal", "/improve works in its own worktree made from main, and its agent's edit in the main checkout is refused",
        existsSync(goalTree) && goalBranch === "keep-the-e2e-goal" && guard.called >= 1 && /stays on main/.test(guard.result)
            && !existsSync(state.childEdit),
        { goalTree: existsSync(goalTree), goalBranch, guard, wrote: existsSync(state.childEdit) });
} catch (error) {
    failed++;
    results.push({ step: "harness", check: String(error), ok: false });
    console.log(`FAIL  harness: ${error}`);
} finally {
    first.proc.kill(); second?.proc.kill(); third?.proc.kill();
    local.close(); peer.close(); other.close();
}

const logPath = join(home, ".jucee", "agent-extension.log");
const extensionLog = existsSync(logPath) ? readFileSync(logPath, "utf8").trim().split("\n") : [];
const outageLines = extensionLog.filter((line) => line.includes("read failed")).length;
check("log", "an outage is logged once, not once per poll", outageLines === 1, outageLines);
const artifact = {
    when: new Date().toISOString(),
    omp: "18.8.6",
    extension: EXT,
    passed: results.filter((r) => r.ok).length,
    failed,
    results,
    extensionLog,
};
writeFileSync(join(HERE, "jucee-models.e2e-result.json"), JSON.stringify(artifact, null, 2));
console.log(`\n${artifact.passed} passed, ${failed} failed — ${join(HERE, "jucee-models.e2e-result.json")}`);
process.exit(failed ? 1 : 0);
