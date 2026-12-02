# The control plane, outside the engine

> The file is named for the shape this work first took — a Python "proxy" beside
> the engine. That shape was rejected (see below) and the program is C now. This
> is the decision record: why the control plane lives in Jucee, what the engine
> keeps, and what it costs.

The app needs a process to own the model registry, start and stop the engine,
watch it, find the other machines, move model files between them, serve the
console, and update itself. That used to be `ds4-server --supervise`: the
*engine's* server file, grown into something the engine never needed to be.

This is the other shape: a supervisor in this repository, with the engine left to
run models.

## What was tried and rejected

1. **The control plane in the engine** (`ds4_server.c`, the console-era branch).
   It worked, and it put a dashboard, a model registry and a peer browser in the
   file that runs inference — including the request counters, which lived in the
   engine's slot workers.
2. **The same thing in Python** (`proxy.py`), beside an untouched engine. This
   was rejected outright: it made the product depend on an interpreter being
   installed and on a language nobody asked for. The C program replaced it.
3. **What shipped:** the supervisor, one C file at first and now a file per
   lane, built with `cc`, no interpreter in the path, nothing from the engine
   included or linked.

## What moved where

| | where |
| --- | --- |
| the console's files, the version it compares against | `supervisor/console.c` (`--dashboard-dir`) |
| registry (`~/.jucee/models.ini`), model list, scanning | `supervisor/status.c`, `registry.c` |
| GGUF headers: arch, name, blocks, context, family | `supervisor/gguf.c` |
| machine identity, host numbers | `supervisor/status.c` |
| peers: advertise, browse, probe, remember | `supervisor/cluster.c` |
| launches, stops, readiness, logs, transfers, the app update | `supervisor/launch.c`, `supervisor/update.c` |
| the menu bar, the launch argv, coming back on a new build | `launcher/` |
| every screen an operator uses | `console/` |

## What the engine keeps, and what it no longer has

Verified against upstream `main` (`8db1d1d`) and against the branch the app ships
(`ds4-spec`, `spec-prefill` = upstream plus speculative prefill):

```
has:   --model --ctx --port --role --layers --coordinator --listen --transport
       --tensor-parallel   (the engine checkout's own docs/DISTRIBUTED.md;
                            that file is the engine's, not this repository's)
has:   /v1/chat/completions  /v1/completions  /v1/messages  /v1/models  /v1/responses
lacks: /health  /state  /events  /metrics  --supervise  --allow-control  --models-dir
```

The removal happened in `ds4-spec` commit `4b27fbf` ("The dashboard leaves the
engine: this branch is upstream plus speculative prefill"). Upstream never had
those routes: `origin/main`'s `ds4_server.c` serves `/v1/*` and nothing else, and
there is no request counter anywhere in its tree.

**The consequence, and it is the one that keeps mattering:** with the console went
the counters. The Metrics and Requests screens had nothing to read, and for a
while they showed "No model running" over a machine that was answering at 24
tokens a second. They are read now from the engine's own output — the only place
it talks — line by line, each read by `engine_read_line()` in the adapter
(`supervisor/engine_ds4.c`) and counted by `metrics_note()`: prompt tokens from
`chat ctx=… prompt start`, generated tokens and latency from the `finish=` line,
resident weights from the `memory:` line, a worker's requests and steps from its
prefill and decode lines (`distributed worker: request N prefill T tokens at pos
0` begins a request; N moves with every chunk and step, so it is not one). A
number the engine has not printed is `null`, never a zero.

## The console's contract

The console is the client and is written against this shape. It reads
`/supervisor` with `instance`, `host`, `node`, `build`, `nodeId`, `replaced`,
`allowControl`, `readyTimeoutSeconds`, and the metrics; instance states
`off`/`starting`/`ready`/`stopping`/`failed`; and the routes `/instance`,
`/state`, `/events`, `/models`, `/models/scan`, `/models/catalog`,
`/models/download`, `/models/pull`, `/models/file`, `/peers`, `/logs`,
`/peer/log`, `/v1/feature-flags`, `/v1/*`, `/cluster/update`, `/app/bundle`,
`/app/pull`, plus the statics. [`CONSOLE.md`](CONSOLE.md) is what each screen
does with them.

Payloads are compact — no space after the colon — because a client may
string-match `"state":"ready"`, and the console suite does.

The reference for every payload was the emitter list in the engine's
`ds4_server.c`, compared field by field on the same fixtures. That comparison is
history now: the emitters are gone, so the console and this supervisor are each
other's reference.

## The engine is the authority

The split between the two programs is not "the engine runs models and Jucee
decides everything else". It is narrower than that: **Jucee owns the control
plane; the engine owns what the engine can do.** Where this repository has
crossed that line the product lost:

- the settings table named the engine's flags, and 33 of the engine's 37
  documented flags had no path through Jucee — so `extra_args` now appends the
  operator's own words to the engine's command line and the engine answers for
  them (`supervisor/README.md`);
- a request body was capped at 8 KiB, the configuration package at 2048 bytes,
  and the engine's command line at a fixed string that dropped flags when it
  filled: every one of them is a claim about the engine made by a program that
  does not contain it;
- a model's cost was read from its file size, disagreeing with the engine's own
  documented resident size.

The rule that follows: **a limit, a flag list or a capability judgement belongs
in the engine if the engine is what enforces it; Jucee passes things through and
reports what the engine says.** Jucee decides placement, the registry, readiness,
the console, the transfers and the update loop, and decides those outright.

## What it costs

- **The engine cannot be asked anything about a run.** Everything is learned from
  its stdout, which means a new engine line is a new number only once someone
  parses it.
- **The app update is two programs' work.** The supervisor stages (unpack, sign)
  and the launcher restarts, because the supervisor's parent is the thing holding
  the menu bar.
- **A machine can only update itself from a build that has the loop.** The first
  build with `autoupdate_loop` had to be installed by hand on every machine; from
  then on it is automatic.
- **A cluster's machines prove themselves to each other.** A Mac in a cluster
  answers another machine only with the cluster's signature or its API key
  (`SECURITY.md`). A Mac in no cluster trusts its network: there `--allow-control`
  means any machine on the network can start and stop models and claim a newer
  build.

## Things that bit us, kept because they will again

- **A signal handler runs in the main thread, and the main thread is inside
  `serve_forever()`.** Calling `server.shutdown()` there waits for `serve_forever`
  to return — it waits for itself. The process stayed alive holding its port, the
  kernel kept accepting into the backlog, nothing was answered, and the next run
  hung on it. (Python-era; the C program kills its children from the handler with
  `kill`, `unlink` and `_exit` and nothing else.)
- **Bind before announcing.** The address was logged before the socket was bound,
  so a port already held looked like a healthy start.
- **`ditto -x -k` merges.** It replaces the files the archive contains and leaves
  the rest. Unpack into the directory that *holds* the bundle, or the archive's
  `Jucee.app` lands inside `Jucee.app`.
- **Unpacking does not carry the signature.** A bundle whose seal no longer
  matches its contents is killed by macOS at launch with no output at all — which
  is why the update signs what it unpacked.
- **Never cache a failure.** The catalogue's rule was "keep the old list when the
  read is empty *and* has no error", so a read that failed *with* an error replaced
  a good list for ten seconds. Only a read with rows is remembered now.
- **Enough of a sample.** Two green runs were called proof of a fix and were luck;
  it took three runs to see the failure. For anything intermittent, three is the
  smallest sample worth believing.
- **A stray on the port looks like a broken suite.** A wedged supervisor on 8490
  hung every later run at its first `curl`; the wrapper refuses a held port by
  naming the pid and command line that holds it.

## Open

- **macOS grants local-network access per code identity, and every rebuild is a new
  identity.** The bundle is ad-hoc signed (`codesign -f -s -`), so the permission —
  and the firewall rule the operator granted — no longer matches the new bytes.
  Both directions can be refused, and the refusal looks exactly like a machine that
  is switched off. On this network it has been seen as: the mini unable to reach
  this Mac on 8000 while SSH and everything else still work, and as a supervisor
  started by hand from a shell failing with `No route to host (65)` while `curl`,
  from the same shell and the same second, reached the same port — that is the
  permission, not a port rule and not the network. What decides it is the code
  identity and what launched the process: a copy of the machine's *own approved*
  build in `/tmp` reaches the network where the bundle-path binary started from a
  shell does not, which is the only way a hand-run cross-machine test works:

  ```sh
  cp /Applications/Jucee.app/Contents/Resources/supervisor/jucee-supervisor /tmp/x
  ssh that-machine /tmp/x --port 9962 ...      # not .../Jucee.app/.../jucee-supervisor
  ```

  One-time, needs the operator (or sudo):

  ```sh
  sudo /usr/libexec/ApplicationFirewall/socketfilterfw \
    --add /Applications/Jucee.app/Contents/Resources/supervisor/jucee-supervisor
  sudo /usr/libexec/ApplicationFirewall/socketfilterfw --unblockapp \
    /Applications/Jucee.app/Contents/Resources/supervisor/jucee-supervisor
  ```

  or System Settings → Network → Firewall → Options → allow incoming connections
  for Jucee. It has to be done again after a rebuild until the app is signed with
  a stable identity (a Developer ID, not ad-hoc), which is the real fix.
- **The same symptom, a different cause, already fixed:** a peer whose DHCP lease
  changed kept being probed at its old address until the resolve interval came
  round, which is minutes of the cluster being one machine short. `peer_probe`
  clears the address on a failed probe, so the next probe re-resolves it.

- **Drop the launcher's `ds4-server` fallback** once every bundle is known to ship
  the supervisor (`LaunchContract.plan` still prefers `ds4-server` when a bundle
  carries no `supervisor/jucee-supervisor`).
- **A Mac in no cluster still trusts its network** (`SECURITY.md`); the cluster's
  key is what a network that is not trusted needs.
- **`ds4-serv` and its LaunchAgent are retired.** `~/Library/LaunchAgents/
  com.ds4.server.plist` was renamed `.disabled` on 15 Sep; what it started was the
  Python supervisor (`~/.local/bin/ds4/ds4-server-supervisor.py`), which this
  repository replaced. The file is kept; nothing loads it. The Jucee app is the
  way to run a model now.
- **One console-suite assertion once flickered** in the live fetch section (the
  page's own state when the suite sampled it: 160/62/122 instead of 160/62/123).
  It has not been seen since the page's waits were made deterministic; if it
  returns, the sample window is the place to look, not the server, which answered
  six rows and no error across every run then.
