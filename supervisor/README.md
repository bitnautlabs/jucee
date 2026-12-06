# The supervisor

The control plane, in C. `make` builds `jucee-supervisor` with `cc`; it
includes nothing from the engine and links nothing of it but `pthread`, IOKit and
CoreFoundation — the last two for the accelerator's own utilisation counter, and
for nothing else. The launcher
ships this binary in the app bundle, where five Python modules used to be, and
runs it directly — there is no interpreter between the app and it.

```sh
make            # cc -O2 -Wall -Wextra -Werror -std=c11
make test       # ../tests/supervisor_c_test.sh, then node_loss_e2e.sh and app_update_e2e.sh unless SUP_TEST_ONLY; no model
make test RERUN=failed  # only what the last run failed or never reached (tests/out/supervisor-failed.txt)
```

The suites give their supervisors a machine's memory in `JUCEE_TEST_HOST_MEMORY`
(five byte counts: physical, usable, the system's wired baseline, its other
processes' memory, the GPU budget), which the supervisor then reports and plans
with in place of what this Mac holds, so a model loaded on the machine does not
change what a suite's planner sees. Nothing else sets it; unset, every figure is
read from the machine. Trailing text after the five numbers, a wired baseline of
0, usable 0, usable greater than physical, fewer than five numbers, or a wired
plus app total greater than physical (including a wrap in unsigned arithmetic)
is refused: the log says why and this machine is read. When the five numbers
are taken, the log names them.

Only the owned restore fixture adds `JUCEE_TEST_RESTORE_THERMAL` to that
synthetic host profile. It applies only to a loopback supervisor started
with an explicit `--self` fixture engine. Without a valid explicit sample
the restore guard still reads the Mac's native thermal state.

The build bakes in the commit (`SUP_BUILD`) and the commit's own timestamp
(`SUP_BUILD_EPOCH`), and a `.head-<sha>` stamp makes a new commit rebuild the
binary instead of leaving a stale version string in it. The epoch is a feature,
not decoration: it is how two machines on different commits are ordered, so the
one that is behind knows it is behind. Building one commit twice gives one
binary.

The binary is built here and never committed: tracked, it showed as modified
after every build, and a copy git put back at the same commit (`git checkout
jucee-supervisor`, to drop a rebuilt one) looked newer than every stamp and
source while carrying an older commit.
`make` rebuilds any binary that does not carry this commit, and the suite
refuses to run one that does not, or one older than a source file, and says
which. Run against such a copy it failed the checks of every commit since the
copy was built and passed the ones they broke — a set that changed as the copy
was rebuilt or put back, and read as a flaky suite.

`supervisor.c` is the entry: the accept loop, reading a request and the router.
What it knows about DS4 — the programs, the environment, the command line and
its flags, and what each of the engine's sentences means — is `engine_ds4.c`,
behind `engine.h`; the supervisor never matches engine text and never spells an
engine flag.
[`../docs/ENGINE.md`](../docs/ENGINE.md) is where that line runs and what is
left on this side of it on purpose. `registry.c`, `gguf.c` and `argv.c` are the
registry, the GGUF header reader and a command line built as words.

## Which file owns what

One file a lane. A lane that can change what an engine is given, or that
produces what a gate reads, reaches both gates; a lane that only records,
refuses, measures or renders a page reaches none, and a change there is proven
by the suite and by using the app. `scripts/gate_reach.py` holds the lists.

| file | owns | reaches |
|---|---|---|
| `supervisor.c` | the entry, the accept loop, reading a request, the router | both gates |
| `util.c` | buffers, logging, JSON escaping, the `respond*` family, the HTTP client | both gates |
| `launch.c` | the engine's program, argv, environment, working folder, files, locks, start, stop, extra ranks, child pumps, watches, reload and TTL | both gates |
| `relay.c` | the `/v1` path: model resolution, load on request, sampling fill, the relay and streaming | both gates |
| `cluster.c` | cluster launch, worker and leader watch, failover, peers' routes and links, route and interface choice, cluster signing | both gates |
| `tensor.c` | tensor shares, balance and stage rates | both gates |
| `settings.c` | the settings table and catalogue, what travels into argv or environment, drafter defaults | both gates |
| `status.c` | the payloads a gate reads: `/instance`, `/logs`, `/models`, `/peers`, the engine status notes | both gates |
| `plan.c` | the supervisor's side of the planner: `plan_for`, `answer_plan`, the plan world, the setup pick | long-path only |
| `bench.c` | the benchmark runner through the HTTP API | none |
| `console.c` | status payloads no gate reads, the static page, the console's own pages | none |
| `setup.c` | the setup wizard, join, Thunderbolt, SSH keys, login | none |
| `update.c` | release, app pull, the update hold, the app bundle, slice file transfer | none |
| `metrics.c` | metrics records, the temperature, power and usage sensors | none |
| `access.c` | API keys, cookies, origin and CORS checks, the Host check | none |
| `pages.c` | the file picker and the disk space pages | none |

`shared.h` holds the macros and types more than one file needs; each file's
header declares what it shares. A seam file includes a spared header only for
the calls the map lists: the router's route handlers, and the recorders and
guards that cannot change what an engine is given.

## What it owns

One HTTP server, one port, compact JSON, `Cache-Control: no-store`,
`Access-Control-Allow-Origin: *`. The full table is in
[`../docs/APP_BUNDLE.md`](../docs/APP_BUNDLE.md); this is what each part is for.

**A page on another site cannot write here, or read the answers.** A cross-origin
POST with a plain content type needs no preflight, so a page the operator merely
visited could write the registry the engine's command line is built from. A browser states a request's
`Origin` and cannot forge it: a write (POST, PUT, PATCH, DELETE) carrying one that
is not this server's own host is refused `403 foreign_origin`, and so is one whose
origin is its host under a name this machine does not answer to (`403
foreign_host`) -- a page under a name its owner pointed at this machine's address
(DNS rebinding) sends an `Origin` equal to its `Host`, both that name. Under such
a name a read is refused as well (`403 foreign_host`): the page reads every
answer as its own origin's, and its same-origin GET carries no `Origin`, so the
name is all there is to check. The names this machine answers to are its
addresses, `localhost`, `.local` names (mDNS, which no other site's DNS serves),
and its own host name, alone or in a domain its own resolver searches
(`/etc/resolv.conf`'s `search`, which macOS keeps from what the network handed
it: `<host>.lan` from a router that hands out `lan`). A request with no `Host`
is no browser's and goes through. A script sends no `Origin` and is not affected. A read goes through, and its answer carries
`Access-Control-Allow-Origin` -- the request's own origin, sent back -- only for a
page on this network: an origin whose host is a loopback, private-network or
link-local address, `localhost`, a `.local` name, a name in a domain this
machine's resolver searches (another machine's `<host>.lan`) or this machine's
host name, which
is where another machine's console reads this one's `/supervisor` from. A site on
the internet gets no such header, so the browser keeps the answer from it (`*` had
let every site read every answer).

**A machine in a cluster takes writes only from the cluster.** With `cluster.key`
beside the registry (32 bytes as 64 hex digits, docs/CLUSTER.md), a write (POST,
PUT, PATCH, DELETE) from any address but this machine's own loopback must carry
`X-Jucee-Signature: v1 <time> <nonce> <mac>`: the HMAC-SHA256, under the key, of
`v1`, the method, the target as sent (its query in it), the time, the nonce and the
body's SHA-256, each on its own line. The key never travels -- these machines talk
plain HTTP. A missing or malformed signature, one made with another key or for
another body, one more than 60 s from this machine's clock, and one already used
are each refused `401 unsigned` in a sentence that says which, and the log says what
was refused. Every request this machine sends the others -- a write, a read, a relayed
chat, a transfer's ranges -- is signed the same way. Reads and chat (`/v1/`) from another
machine take the cluster's API key too (docs/CLUSTER.md, C2): as `Authorization:
Bearer <key>`, or as the `jucee_session` cookie that `POST /login` gives a browser for
`{"key"}` (24 hours, 30 days with `"remember": true`) or for `{"link"}`, the one-minute
login `/cluster/login-link` makes for the links to the other machines' consoles; `POST
/logout` ends it. Before a login a browser elsewhere gets the console's own files and
`/health`. `/cluster/apikey` gives the key to this machine's own window only. A machine
with no key is in no cluster and answers everyone as before.

**The port is the machine's, and a cluster moves together** (docs/APP_BUNDLE.md, "The port"): `GET
/cluster/port` says it; `POST /cluster/port {"port"}` checks the new one on this machine and every machine it sees
(`/cluster/port/check`: free, and no model running) and only then has each write `port` beside its registry and stop
(`/cluster/port/apply`), itself last, for the app to start it on the new port. A port another program listens on,
at any address, is taken, though `SO_REUSEADDR` would let both bind (docs/APP_BUNDLE.md, "The port"). A supervisor
that cannot have its port says who holds it on stderr (`ds4-server: port N is taken by NAME (pid P)`), which the
app's menu shows.

**Cluster hostname (`cluster-host`).** `GET /cluster/host` returns the cluster's
shared mDNS alias (default `jucee`, stored beside the registry in `cluster-host`
with a monotonic epoch, or blank to disable). `POST /cluster/host {"host"}`
normalizes the label (1 to 63 lowercase `[a-z0-9-]`, stripping any trailing
`.local`), saves it locally, and syncs online cluster members via
`/cluster/host/apply`; offline peers catch up on their next probe when their
`clusterHostEpoch` lags. When advertising on the LAN, online members elect a
single holder (preferring desktop Macs over MacBooks, then lowest `nodeId`) and
the holder registers `<name>.local` (`A` record, 20-second TTL) through
`DNSServiceRegisterRecord`, failing open and retrying if taken. `/supervisor`
publishes `clusterHost`, `clusterHostEpoch`, `clusterHostActive`, and
`clusterHostConflict`.

**A Mac is added to the cluster from this machine's own window** (docs/CLUSTER.md, the wizard):
`/cluster/candidates`, `/cluster/hostkey`, `/cluster/add` and `/cluster/askpass` answer only loopback. The add runs
ssh and scp (one login over a master connection, the password through this program run as ssh's askpass with a
one-time token, the host key shown and pinned in `~/.jucee/known_hosts`), copies this machine's app archive there
checked by its SHA-256, installs it, writes this machine's key there through ssh's input, runs the app's Thunderbolt
setup there as root (`sudo -S`, the password on sudo's input) and reads whether it lists an RDMA device
(`ibv_devices`), starts the app and waits for it to say `clusterKeyed`. `GET /cluster/add` carries `thunderbolt`, a
sentence, when something is left to do for RDMA there.
A Mac with Jucee open and in no cluster joins without Remote Login (docs/CLUSTER.md, the join): `/cluster/invite` and
`/cluster/invite/confirm` here (loopback), `/cluster/join`, `/cluster/join/reveal` and `/cluster/join/key` there
(answered only while that Mac is in no cluster), and `GET /cluster/join` and `/cluster/join/refuse` for its own window. `/supervisor` says `clusterKeyed` (never the key) on every machine, and `rdma`: `rdma_ctl status`'s word and the RDMA devices
`ibv_devices` lists, read once at start (absent where the Mac has no `rdma_ctl`).

**Its files live in `~/.jucee`.** The registry (`models.ini`), the rows removed
from it (`models-removed.ini`, so a machine that was off cannot bring one back),
the machine's own engine settings beside it (`engine.ini`), the peers written down last time
(`nodes.json`), the download token (`hf_token`), this log (`supervisor.log`), the
app builds pulled from another machine (`updates/`), the benchmarks it ran
(`benchmarks/`, one JSON file each) — and the directory is made
before any of them is opened, because until now the app was what made it, and a
supervisor started on a machine where the app had never run could not write a
single line down.

They were under `~/.ds4`, which is also where the engine keeps its own state —
the KV cache, the sessions, the browser profile — none of which this program
owns or reads. One directory, two owners, and no sentence anywhere saying which
files a run depends on. The first run copies the five files it reads
(`models.ini`, `engine.ini`, `nodes.json`, `node.json`, `hf_token`) out of
`~/.ds4` and leaves every original where it is: the engine installed on that
machine keeps writing there, and a directory this program has emptied is a
machine that cannot answer. A copy is a first run and not a sync — a registry
written since then is newer than the file it moved away from, and the next start
does not put the old one back. Nothing here writes to `~/.ds4`; deleting it is
the operator's call.

**`/supervisor`, `/state`, `/events`.** The identity (the `nodeId` in
`~/.jucee/node.json`: copied from the engine's file on a machine that had one,
and written by this program the first time on one that did not — nothing else
writes it, and a machine without it took a new id at every start; beside it
`productName`, the kind of Mac in Apple's words, read at every start from the
device tree's `IODeviceTree:/product` entry and never kept — `Mac Studio (M5
Ultra)`, which the Topology picture draws the Mac from; a Mac whose tree has no
such entry reports none and is drawn as no Mac), the host
numbers, the running instance,
build, the metrics — and, for `/state`, the child's own answer when it has one.
The build is this program's commit and build time, and `build.app`, the
version of the app bundle it was started from: the bundle's
`CFBundleShortVersionString`, read once at start through CoreFoundation from
the `.app` around this program's own path. A build run from a checkout is in no
bundle and reports no `app`. `kvMemCache` is this machine's own `KV cache in RAM` engine
setting, as written (`16GB`), absent when it is empty: the machine that leads a
run is the only one that keeps KV checkpoints, so a console planning a run this
machine would lead reads it here, through its probe, to count it on the memory
bar.

**What the machine is doing, beside how much it holds.** `host` carries
`cpuUsagePercent` — the share of this machine's processors in use, from the
kernel's own tick counters (`host_statistics(HOST_CPU_LOAD_INFO)`, differenced
against the previous sample, so the interval is the sample's own, and the first
sample of a run, with nothing to subtract from, is `null`) — and
`gpuUsagePercent`, read from the accelerator's `PerformanceStatistics` in the
I/O registry. Both are `null` when nobody measured them, and the GPU one really
can be: the counter belongs to the driver, several machines publish none, and a
zero standing in for that would be a claim about an idle GPU that nobody made.
There is no supported API for GPU utilisation on this platform, and IOReport, loaded for the power figures below, publishes no utilisation percentage. The registry counter
is what is left, and the driver has moved it between releases. Its service is
found once and the property read at most once a second, because a registry
read per poll is polling the driver to ask how busy it is. A failed
`host_statistics64` is no memory figure at all, not zero pages: `0 available`
is a machine with nothing left, and a kernel that would not answer is not that
machine.
Free memory comes from the same Mach call family
(`host_statistics64(HOST_VM_INFO64)`) rather than from `popen("vm_stat")`, which
was a fork, an exec and a page of text to parse on every poll of every console
and every probe of every peer. `memoryAvailableBytes` is the machine less what
is in use, as Activity Monitor counts it: app memory (anonymous pages less
purgeable), wired, and the pages the compressor holds. File-backed pages — a
model file the last run read — are cache the kernel reclaims for a launch, so
they count as available; summed as free, inactive, purgeable and speculative
pages, the figure had left them out and said 47% of an idle MacBook Pro was
available, against 87% (2026-10-13).

**What it draws, and how hot it runs.** `host` also carries `powerWatts`,
`cpuPowerWatts`, `gpuPowerWatts`, `cpuTempC`, `gpuTempC` and `gpuClockMHz`, from the machine's
own sensors and from no other source. The whole machine's draw and the die
temperatures come from the AppleSMC key protocol — `PSTR` (falling back to
`PD0R` on desktop Macs where `PSTR` reports zero) and the `Tp*`/`Te*`/
`Ts*` (processor) and `Tg*` (graphics) four-byte floats, the naming public
monitors use and the only one published; the keys are discovered once from the
key table and only the ones that answer as floats are averaged. The CPU and GPU
parts come from **IOReport's "Energy Model"** group — the same counters
`powermetrics` prints — sampled twice and divided by the interval.
The GPU clock is weighted by active residency in the `GPUPH` performance
states, using the frequency table from the I/O Registry. An idle sample or an
unavailable or unrecognized state table yields a null clock reading. `host`
also carries `gpuClamped`: `null` normally, or `{"clockMHz", "maxMHz", "tempC"}`
when `BSTGPUPH` asks for high clocks (at least 70% of peak) across three
consecutive active samples while `GPU_CLTM` pins `GPUPH` at or below 45% of peak
at a cool die temperature (under 80 °C, or unmeasured). The latch stays set
across idle intervals — because `GPU_CLTM` reads `NO_CLTM` at idle even when
stuck — and clears automatically after two consecutive active samples running at
least 70% of peak.

This is a deliberate exception to this program's rule against private APIs, and
it is written down here because it is a rule and not an accident. IOReport is
not in the SDK, so it is opened with `dlopen`/`dlsym` at runtime and never
linked; `powermetrics` itself is not used, because it refuses to run without
superuser and a monitor is not worth root. Every figure fails open: no library,
no channel group, no key, no number — `null`, never a zero, the same rule the
GPU percentage above follows. This was settled by macmon
(github.com/vladkens/macmon), which reads exactly this and is the reference the
naming and the unit handling were taken from.

**The inventory is measured at most every five seconds** (`INVENTORY_SECONDS`).
The host figures — three sysctls, `host_statistics64`, `getloadavg`, `statvfs` —
and the interfaces — `getifaddrs`, plus an ioctl and a sysctl for every
interface — were measured from scratch on every request, and the console polls
`/supervisor` every two seconds while every peer probes it every five, so the
same list was measured several times a second. A machine that gains or loses an
interface is up to five seconds behind, inside what a two-second poll sees
anyway. Nothing that acts on a number reads it from the inventory: a launch asks
the instance.

**The numbers are the engine's own lines.** The engine on the branch this app
ships serves inference and nothing else: no `/state`, no counters. So the
supervisor reads the child's output as it pumps it into the log — each line read
by the adapter into the facts it carries (`engine_ds4.c`), the table of which is
in `docs/ENGINE.md` — and derives
everything the console draws — prompt tokens from `chat ctx=… prompt start`,
generated tokens from `gen=…` on the `finish=` line, latency from the engine's own
total, resident weights from `memory: … resident model 87.34 GiB`, and a worker's
requests and steps from its own two lines (`distributed worker: request N prefill
T tokens at pos 0` begins a request — N is a frame id and moves with every chunk
and step, so it is not one — every chunk's `pos P` plus `T` is how far into the
prompt the request has reached, and `… decode step S` counts that request's
tokens). A worker's row carries the rate its own steps were sampled at, or none:
it used to borrow the newest sample of any request, so a prefill that never
decoded was listed at the previous answer's rate.
A worker
prints no port and serves none, so its readiness is the engine's own line
(`distributed worker: connected to coordinator`), not a port that will never
answer — that failure cost a 900-second bar over a machine that was decoding.

**A coordinator is ready when its route is, not when its port answers.** A
pipeline coordinator's API is up the moment it has loaded its own half, while it
is still waiting for the machines that hold the rest of the layers; a request
posted into that gap is refused by the engine as `distributed route incomplete:
missing layer 42`. So a launch that named workers is ready only when every one of
them says so — read from that machine's own supervisor, which is where the
engine's `connected to coordinator` line lives — and until then the instance
stays `starting` with `loading.label` naming the machine and the layer range it
is waiting for (`waiting for Mac mini (45:output)`), and `waiting` carrying the
same as data (`{name, layers}`) so the console can put that machine in the run
before it has an instance of its own. A stage connecting is not a stage in the
route: the coordinator takes it in or drops it after it connects, so a
coordinator whose engine reports its route (it does when it starts and at every
join and departure: `distributed coordinator: route incomplete; next needed
layer N`, `complete route ready: …`) is ready only when that report says
complete, and waits as `waiting for the route to complete` until then. A GLM-5.3
pipeline's leader read `ready` while it dropped its MacBook Pro stage every ten
seconds and refused every chat with `missing layer 54`. A worker that never joins
leaves the coordinator
`starting` rather than failed: the engine is alive and waiting, its exit is still
watched for, and the console shows what is missing. A single-machine launch and a
tensor-parallel pair are unaffected: their coordinator does not open its port
until the peer is bound, so the port answering is already the whole answer. A
tensor leader still says what it is waiting for: the first worker whose own
supervisor does not yet read `ready` is published in `waiting` and
`loading.label` (`waiting for Mac Studio 1`), so a worker receiving the weights
is drawn in the run rather than as not in it.

**A worker that refuses its part fails the launch.** When a worker's supervisor
answers the launch with anything but started and no model is on its way to it
(another process holds that machine's engine lock, it serves a run of its own,
it has no such model and is sent none), or a worker sent the model later refuses
it or the start, no join is coming. The leader then answers the launch `409` with
that machine's sentence (`Mac Studio 1 refused its part of the run: An earlier
model is still running on this machine (process 23764).`), asks no further
machine, writes `failed` with it, stops its own engine and asks the machines
whose `/instance` carries this run to stop: a machine serving a run of its own
keeps it. The refused launch is not remembered for a request to bring back. A
worker that does not answer the launch in time is not refused: it is watched
like one still starting. A leader left `starting` for a refusing worker held its
own machine until someone stopped it by hand.

**A machine that goes is noticed, and the run is handed on.** `docs/NODE_LOSS.md`
is the authority, case by case; in short: the leader asks each machine of its
run for `/instance` every two seconds, with five seconds for the answer (half
the window, when the window is shorter), from the launch to the run's end. A
machine that reads `failed` under this run's id on two polls running, or that
has not answered for `--lost-after` seconds (20 by default) over two polls — or
for two polls alone, when this machine's own engine saw its link to that
machine break (`coordinator disconnected`, `left the route`, a worker engine
gone) — is an accident; one that reads `off` with this run as its `stoppedRun`, or is running
another run, is a person's doing. Either way the leader writes `failed` with that
machine's sentence (`Mac Studio: The model stopped while serving; its engine last
said serving, and it exited 1.`, `Mac Studio stopped answering`, `Mac Studio
stopped answering while loading layers 21 to output` before the run was whole),
publishes the machine as `lostMachine`, stops its own engine and asks the rest to
stop. A tensor leader does not wait for the polls: its engine's `ds4-tp: the
tensor-parallel world failed` ends the run at once, naming the worker that is not
answering for it. An accident is then answered with the launch's `failover`
table — the console's plan, made at launch, for each machine going (by the
`node` id each worker entry carries): its body is launched on the machine it
names, marked `failoverFrom`, and that run's instance publishes `failover:
{lost, said}`; an entry that is only a `why` is added to the loss's sentence.
A failover run carries no table, so a second loss ends it.

Each worker watches its leader the same way (the leader hands it `leaderWatch`
— its supervisor's addresses and id — and the one entry it can need, the plan for
the leader going), and its `/instance` carries that watch as
`watches: {name, hosts, port}` for as long as the run holds the slice. A leader
that is silent, or whose own engine failed, is an accident: the worker gives
back its slice and, when the plan names it, leads the run without the leader. A
leader that ended the run over another machine, was stopped, or moved to
another run leaves the worker idle. A worker asked to join the failover of the
run it still holds a slice of gives that slice back first.
A streamed answer the run's end cuts short ends with an SSE `error` event
(`type: run_lost`) naming why and `[DONE]`; one cut before anything went out is
answered `502 run_lost`; a request reaching a failover run while it loads waits
for it. A request relayed to another machine runs over a socket with the
engine's keepalive, so a machine that goes mid-answer is found in seconds.

**Stop stops the transfer too.** A worker without the model is sent it by the
launch, and the leader hands the sending to a watcher that keeps asking until the
machine takes it. `DELETE /instance` cancels the model transfer the machine is
receiving — an app update is not this run's and is left alone — and sets the flag
the leader's watchers read, so the loop that would otherwise ask for the hundred
gigabytes again gives up with the run. Without both halves, stopping a pipeline
whose worker was mid-transfer looked like the press had been ignored.

**The idle TTL is this program's, and it is counted from what the engine
reports.** A model nobody is asking for holds tens of gigabytes it may never be
asked for again, and the engine has no flag for deciding that moment itself —
so this program owns it. Each machine's own tick reads what the engine reports:
a request opening or closing, a chunk, a decode step, a failure — any of it moving
means the model is in use, and a request still open holds the clock (the same
quiet the state payload treats as a worker's request being over: five seconds
once it is decoding, ten minutes while it is still taking its prompt — a chunk of
a long prompt arrives every fifteen to twenty seconds, and the leader can hold
the pipeline for minutes storing a KV checkpoint), so an unload never lands in
the middle of an answer. Open requests are kept one by one, by the id the
request was asked with: with batched sessions one request ending leaves
the others holding the clock, each request's record carries its own prompt,
answer and rates, and a request whose engine exits is closed on `/requests` as
an error. When the
engine has been quiet for the run's TTL the log says
`the model is unloading: <model> idle for N s` and the model is stopped
through the same stop a press of Stop takes.

**A run is in one of five states, and moves only as its table allows.** `off`,
`starting`, `ready`, `stopping` and `failed` are held in one value and changed in
one place, which refuses a move its table does not allow and logs `run state:
<from> to <to> refused` (`docs/STATES.md` has the table). A stop reads `stopping`
from the moment it is asked until the engine has exited, so every machine and
page sees a run going down as going down rather than as ready, and an engine that
exits while it is being stopped was stopped, not failed. A request that arrives
while the run is stopping waits for the stop to end and is then answered as one
for a stopped model, rather than relayed to an engine on its way out. Another
machine's state is read under the same five names.

**Every stop says why, on the line that says it stopped.** `stopping <model>
(pid N): <reason>` and `the model stopped: <reason>` carry the cause:
`idle for N s (ttl T s)` from the clock, `Stop was pressed in the console`
(the console's Stop sends `{"by":"console"}`), `stopped from <machine>` when
another machine's `/cluster/stop` asked (it names itself the same way), and
`a stop request from <address>` for anything else. A supervisor told to quit
— the app quitting, an update replacing it — takes its model with it and
writes `the model stopped: this supervisor was told to quit (signal N)`.
`the model stopped` alone had left the operator to find the cause somewhere
else in the log, or nowhere. The number is the model's own
`ttl` when its entry has one, else the machine's `ttl` from `/engine` — read
live, so changing it reaches the model that is running — else 1800 seconds,
thirty minutes of nobody asking. Zero, wherever it is set, pins the model:
the operator saying keep it. A run's clock is its leader's: a worker keeps none,
and when the leader's strikes it stops its own engine first — whatever the
engine does on the way out still reaches its workers — and then asks each
machine it launched to stop, as Stop in the console does (`stop: <host>:<port>
was asked to stop`, the line every stop of a leader writes). Each machine used to strike alone, and the two clocks raced:
the Mac Studio began writing its session at 1800 s and the MacBook Pro stopped
the worker it needed four seconds later (2026-10-09). Every stop of a leader ends its run the
same way — Stop in the console or the menu bar, the idle clock — because a Stop
pressed on the Mac Studio stopped its engine and nothing else, and the MacBook
Pro's worker sat reconnecting to a coordinator that was gone with its slice still
loaded. A worker whose leader went away without stopping gives back its slice
on its own, by its watch of the leader (above).

A stop gives the engine ten seconds to exit, and two minutes once it has said
it is writing its KV cache to disk (`persisting resident KV cache before
shutdown`); an engine still running then is killed, and the log says so. The
engine writes nothing on the way out when its cache is memory-only, since that
cache goes with the process.

**A request brings back the model the clock gave up or a person stopped.**
The unload is a machine handing memory back, not the deployment going away, and
whoever asks that model a question next is a harness with a question rather than
an operator with a mouse. So the launch that was running is kept — the body this
machine was asked to lead with, which is the split as well as the model — and the
next `POST /v1/…` naming that model replays it, waits for the engine to answer
within the machine's own readiness timeout, and is relayed. The log says
`reload: <model> is loading again because a request asked for it`. The name a
request may carry is either name for the model: the registry id the launch was
asked under, or any id the engine's own `/v1/models` answered with while it was
still up to answer — an OpenAI client picks its model id out of that list, and
the engine's name for a model is not the registry's. The names are read at the
moment the clock arms or the Stop lands, from the engine itself, so they are the
ones it served
under. Replaying the
launch instead of starting the model again is what keeps the checks: a machine
that has gone, a slice it cannot hold, a model no longer on its disk are refused
by the launch itself, and the request is answered with that sentence rather than
with `no model is running`. A machine the replayed launch names at an address
that no longer answers -- a cable pulled since takes its Thunderbolt address with
it -- is asked where the peer store finds it now, by the id the launch carries
for it (`launch: <address> does not answer; that machine answers at <address>
now`): a pipeline brought back after the cable came out waited on its stage at
the old address for good. A press of Stop keeps the record and arms it —
`Stop` means stop until somebody asks for the model again, and a request that
names it is somebody asking; before that, the request after a Stop was answered
`no model is running` with nothing in the log and no way back but the console.

If the main file is already here but the selected placement needs a missing
configured companion, the same verified file recovery used by Start can
prepare a local chat-triggered load, a remembered replay, or a local failover
launch. The launch is `starting` while the files arrive; no second launch is
needed. Stop cancels it. Before a deferred automatic load or replay resumes,
each selected worker must confirm it checks the queue's load hold, and each
machine checks its own hold again when starting the engine. An immediate
launch can still use an older worker after checking its advertised hold.
If that worker is on a loopback socket, its old responses may omit proof;
the launch stays on that loopback address and cannot start a transfer.
A delayed reply from another machine remembering the model cannot replace
a local replay that has already been claimed.

A model whose engine crashed while it was loading is not reloaded: the crash
is the answer, and a client that retries would otherwise load a model that cannot
load again and again. One whose engine died after its run was ready comes back on
the next request, as a stopped one does, because the run it served was real. Only the machine
that led a launch remembers it; a machine holding a slice remembers nothing,
because a slice brought back alone is a worker with nobody to answer through.
Two requests that arrive together start one engine: the first holds the reload
and the rest wait with it. A request answered `no model is running` says in the
log which refusal it was — nothing here was ever served, the name asked is not
the name remembered, or the model stopped on its own.

**A request loads the model it names.** A `POST /v1/…` naming a registry model
or blend that no machine is serving, and that no machine remembers a launch for,
loads it — whatever this machine serves now — where the plan says
(`POST /plan`, planner.c), in this order: the split the model last reached
`ready` on, when every machine of it is here and serving nothing; the best plan
over the machines serving nothing; and the best plan over every machine as if
the runs in its way were gone. Those runs are then stopped whole, through their
coordinator, once the answers they are giving have finished (`answersInFlight`
at zero); a benchmark's run is never in the way, and the machines the plan does
not need are not touched. On this path a plan's warning refuses as its facts
do — nobody is at a button to read it — and a plan that will not run answers
`503 model_not_loadable` with the plan's own sentence, stopping and starting
nothing. The load is started the way the console's press starts one: this
machine's `/instance` when it leads, `/cluster/launch` to the machine that does
(through the machine that holds the weights when the leader does not), and the
request waits for the leader's `ready` and is relayed there. Requests for the
same model that arrive while it loads wait for that load instead of planning a
second. The log says `load: a request naming <id> loads <model>, led by
<machine> (<strategy>)`, `load: stopping the run on <machine> so a request can
load <model>`, or `load: a request naming <id> does not load it: <sentence>`.
A name that is no model of the registry's loads nothing and goes where it always
went. The split each model last reached `ready` on is kept by the machine that
led it, beside the registry in `known-runs.json`, and published on
`/supervisor` as `knownRuns`, so a request made on any machine finds it. A
request naming a model that is still loading on this machine waits for it
rather than reaching an engine whose port is not open yet. The same weights
up or coming up anywhere, under another entry, are that answer too: two
entries may name one file under two settings, and a client names whichever id
the engine answered with, so a request under the other id waits for the run
already there and gets what it answers -- its loss as well, in its own words --
with nothing stopped or started for it (`load: a request naming <id> goes to
<model> on <machine>, which loads the same weights`). Read as a model nobody
served, a request under the other id stopped a pipeline that had just lost a
cable and started the same file as tensor, the next request brought the
pipeline back, and the two took turns, a 278 GiB load each (2026-10-28).

**The plan is answered here.** `POST /plan` takes the console's choice — the
model or blend, the strategy, the machines, who was picked to lead, the
streaming switch, a context to size at, a picker row to preview, rows to judge
(each under the shown strategy and the picked machines: red when they cannot hold it),
`auto` for the strategy a pick starts on, `failover` for the table a launch
carries — and answers the plan over the payloads the console reads (this
machine's `/supervisor`, `/state`, `/peers`, `/models`, `/models/catalog`,
`/models/scan`, and every machine's benchmarks for `auto`). A body may carry
its own `world` of those payloads, which is how the console's fixtures are
planned without a cluster. The request path asks it with `free` (only the
machines serving nothing), `displace` (as if the runs in its way were gone) and
`pick` (the strategy and leader adopted before the plan is made). A plan is
sized and refused under one strategy: the question's `mode` where it names one
(the page sends a live run's), the stored choice's otherwise. An explicit
context is used for both sizing and the launch body. `/instance` also checks
the effective HY4-Flash context before starting the engine or requesting
workers, even without a plan, and passes the same context to each worker.
Tensor sends a resident
override even when the model normally streams, while Pipeline sends its own
effective streaming choice. A streamed memory refusal returns no launch body
and counts against both the picker and `auto`. Where Single and
Tensor both fit, `auto` starts on Tensor only when every pair has a fast
Thunderbolt link (a direct cable, `thunderbolt`, or >=20 Gb/s bridge, or no
interface metadata in minimal fixtures) and a stored benchmark of a
tensor split over these machines beat one of the machine Single would use, at
the prompt sizes both measured (`bench_tensor_faster`). Over Wi-Fi, `auto`
keeps Single when a single machine fits (skipping stored Tensor and Co-Prefill
benchmarks) and prefers Pipeline over Tensor when no single machine holds the
model; without a fast Thunderbolt link, `auto` likewise prefers Pipeline over
Tensor when Single does not fit.

**The setup wizard's pick is answered here too.** `GET /setup/pick` reads the
same payloads and answers which release model suits the Macs this one plans
over (`planner_setup_pick`): the catalog's release packages carry a `rank` and
each file's `residentBytes`, `fileBytes` and `joinBytes` (`package_metadata`),
and the pick is the first, in rank order and the largest file of a model
first, that this Mac holds with a quarter of its memory spare, or else every
joined Mac together does; whose file fits the free disk of this Mac's models
folder with its joining room (none when the file is already there); and whose
share of the file fits each other Mac's (`modelsDiskFreeBytes` plus reclaimable
`modelsSliceCacheBytes` in each `/supervisor`, falling back to `diskFreeBytes`
where a machine does not send `modelsDiskFreeBytes`). A
package with no rank, a model outside the release, is never picked. The answer
lists the Macs, every ranked candidate with how many Macs it takes (0 where it
fits none) and what stopped it (`memory`, or `disk` and the Mac), and the pick
with the Macs it counted. The figures are fixed because the set is: a release
package's sizes are its header's where a Mac held the file, and the support
matrix's for the rest, so a model nobody has downloaded is still placed. Beside
`candidates` and `pick`, `GET /setup/pick` also answers `catalog`: one memory-fit
verdict (`fits`, `fitsSingle`, `mode`, `machines`, `minTotalGb`, `residentBytes`,
`text`) per runnable catalog package evaluated against every answering Mac's
ceiling, combined asymmetric cluster memory, and SSD streaming fallback so the
Downloads screen uses the same planner authority as the wizard. A `POST` with a
`world` is planned over that world instead, as `/plan` is.

**Your Apple Account's cluster key comes in from the app.** `POST
/cluster/account`, own window only, takes the account's state (`available`,
`noAccount`, `restricted`, `unavailable`), the cluster key it holds, if any,
and the proof of the account the app made for this Mac, if iCloud named the
account (64 hex digits; anything else is refused), from the app
(`docs/CLUSTER.md`, *Your Apple Account*). It answers only a
request carrying `X-Jucee-App` with the token the supervisor writes at start to
`app.token` beside the registry (0600), and takes a key only with `available`.
A Mac in no cluster writes that key as its cluster key, as a join does; a Mac
with a key keeps it, and removing the key here says `none` at once.
`/supervisor` then says `account: {status, cluster, proof}`, where `cluster` is
`same` (this Mac holds the account's key), `other` (it holds another), `mine`
(the account holds none yet and this Mac has one) or `none`, and `proof` is the
one the app last handed over, absent when it handed none: it is how a Mac on the
same account knows this one is. The body is wiped once
read, and the key is never logged.

**Thunderbolt is set up on the joined Macs with one login.** Every supervisor
says whether its own Thunderbolt ports are set up (`thunderbolt.ready`, from the
bundled `jucee-thunderbolt-setup.sh --check`, read once a minute). `POST
/cluster/thunderbolt`, from this machine's own window only, takes one login and
password and the Macs to set up, each by the host key `/cluster/hostkey` showed
for it, and sets them up one after another over SSH, each reached through a
known-hosts file holding only the key shown for it and by password alone: the
password answers ssh's prompt through a one-time token, spent or cleared with
each Mac, and sudo on its input, never a command line or a log, and is
forgotten when the last Mac is done; the system's own known hosts are not
read. `/cluster/hostkey` says `changed` when this Mac pinned keys for that host
before and the one it shows is none of them. `GET /cluster/thunderbolt`
says each Mac's state (`later`, `now`, `done`, `login` where the login was
refused, `failed` with the setup's own last line). It runs only while no Mac is
being added, an add waits for it the same way, and one runs at a time. A Mac's
own `thunderbolt.ready` is read from the script in its bundle, so a supervisor
run from a checkout says nothing about it.

**The record survives a restart.** It is written beside the registry, in
`reload.json`, every time it changes, and a boot that finds it there is holding
the same record the process before it held — the app update path ends in a
supervisor restart, and the app quits the supervisor when the machine has
nothing loaded, which is exactly the state a session the clock gave up is in;
before the file, the restart always fell between the give-up and the request
that would have brought the model back, and the session was gone for good. The
armed state the file carries is the one the old process left: a model the clock
gave up or a person stopped comes back on a request across the restart, and a
model that was running when the process went away does not — a restart is not a
crash, but it is not a press of Launch either. A record the process could not
finish writing is not loaded: half a launch is worse than none.

**Prefill and the first token.** `avgPrefillTokensPerSecond` and
`avgTtftSeconds` (with the last of each) come from the prefill chunks the engine
prints (`avg=N t/s`, the request's average, which its last chunk carries; that
chunk's own `chunk=N t/s` is near zero and is not read) and from its
`TTFT(first generated token)=N s` line. Null
when no request has been answered — a dashboard tile for a number nobody printed
is a tile this program does not draw. Each finished request in `recent` carries
its own `prefillTokensPerSecond`, `ttftSeconds` and `tokensPerSecond` too: a list
of requests whose every number is the run's average says nothing about which
request was slow. `diskRowsWaitSeconds` is how long that request's prefill waited
on rows read from the model file (V4.1's Engram tables, Qwen3.8's n-gram tables),
the `disk rows waited=` the engine prints on its first-token line, `0` for a family
with no such rows and `null` when the engine printed none; a Benchmark row copies
it, because the first run to read a prompt pays its rows' cold read and the next
does not. **It says who sent it and what the cache held.** `cachedTokens`
is the share of the prompt the engine's prompt cache already held, the first
figure of the `ctx=<cached>..<prompt>:<prefilled>` span on its `prompt start`
line, where it held any; `promptTokens` stays what it prefilled. `userAgent` is
the request's own `User-Agent` (`omp/18.8.6`, `pi (darwin …)`, `curl/8.7.1`),
and `client` the name the supervisor knows a sender by: `console` for a write
that passed the Origin check (this server's own page, whose browser agent names
only the browser), `benchmark` for a benchmark's requests, or what a client sent
as `X-Jucee-Client`. The relay records the sender as a request for the model goes
in and forgets it when its answer has been copied, and the engine's `prompt
start` claims the oldest one in flight not yet claimed — the engine takes its
requests in the order they came, and a request it refused before starting
leaves with its answer, so it never stands in for the next. A request routed to
the machine serving the model carries both headers on, because the machine that
answers is the one that records it. A worker's record never saw the request and
carries neither.

**The failures are kept beside the latest requests.** `recent` is a window of the
latest sixty-four, while `requestsErrors` counts the session, so a failure that
slid out of the window was still counted and could not be shown — the console's
failures switch answered "Nothing matches" over a tile reading `2 errors`. The
last sixteen failures are therefore kept in a ring of their own and published as
`errors`, in the same record shape, oldest first. The console draws the switch
from the two rings together and one row per request, and counts what it is
showing against `requestsErrors`, so a session whose older failures are no longer
kept says so instead of implying it only ever had two.

**The request being answered, as far as the engine has said.**
`currentTokensPerSecond` and `currentPrefillTokensPerSecond` are the running
request's own `avg=` on its latest decoding and prefill chunks, and
`currentPromptTokens` its prompt; all three are absent between requests and
before the engine's first chunk. The `last…` figures are the last request that
finished, and while a long one runs they are the previous request's.

**A run's figures stay until the next launch clears them.** The samples, the
request ring, the counters and the peak footprint are one run's
(`metrics_begin_session`). They are kept after the run stops — a screen that
emptied itself the moment the engine exited hid the run that had just happened
— and cleared by the launch that follows, before its first line can arrive, so
a second session's figures are not added to the first's. A request opens on its
first chunk, or on whatever line comes first when this machine never saw that
chunk (a one-token prompt prints no prefill line; a record closed by a long
silence is reopened by the chunk after it), and its step clock starts with it,
so its first sample is not measured across the idle time before it. There is no
`requestsQueued`: it was a constant 0 drawn as `0 queued`, and this server
queues nothing — every connection is answered on its own thread, and one past
what it will hold is refused with 503 rather than parked.

**Speculatively prefilled, as the engine said and not as the setting says.**
`avgSpecPrefillTokensPerSecond` and `lastSpecPrefillTokensPerSecond` are the
draft model's own prompt-processing rates — its `[sp-native] lifecycle: …
prefill=0.229s (12649.0 tok/s over 2901)` line — over the requests it actually
compressed; each record carries `specPrefillTokensPerSecond` and
`specPrefillSeconds` for the same figures and `specPrefill` for whether the
`speculative prefill scope=…` line named it. The target's rate on the shortened
prompt is a different number and is `lastPrefillTokensPerSecond`'s.
`specContexts` is those requests as their own per-context series, kept apart from
`contexts` because a bucket holds only the latest reading at its context: sharing
it, a later request at the same context replaced a spec-prefilled point and the
console's second line lost its data under a tile that still counted it. It is
the record's own `specPrefill.scope`, because the switch is not the fact: a
prompt under the draft's budget is served by the target's own prefill, and the
engine reports `none` for it, so a machine with speculative prefill on produces
records that carry `false`.

**The engine's memory is measured, not inferred.** `processMemoryBytes` and
`peakProcessMemoryBytes` are `proc_pid_rusage`'s `phys_footprint` for the child —
the figure macOS charges it — sampled whenever the engine reports progress. Those
lines carry the context length and the phase, so `peakProcessMemory` says not only
how large it got but at which context and whether that was prefill or decode;
`memorySamples` is the same reading as a series. One more sample is taken per read
of the payload so a quiet request still has a current figure.

**The weights are reported beside the footprint, not inside it.**
`residentModelBytes` is the model the engine says it holds, from its own
`resident model N GiB` line. It is not in `phys_footprint`: the GGUF is a clean,
file-backed mmap, and macOS does not charge a process for pages it has not
dirtied — so the footprint alone read a run holding a ninety-gigabyte model as
twenty-five, and the run's memory is the two together. They are reported
separately and summed where they are drawn, naming both parts, rather than folded
into `processMemoryBytes`: a figure that calls the weights the process, or the
process the weights, is a figure nobody can act on.

**A request body has a ceiling and a deadline.** Eight mebibytes, refused with
413 before anything is allocated: the length is a number the client chose, and
`Content-Length: 18446744073709551615` used to wrap the allocation to nothing and
then have the body written past it. Accepted sockets also carry a fifteen-second
receive deadline, so a client that declares a body and stops sending cannot park
a thread for the life of the process. A body that stops early is 400, not half a
request handed to a handler.

**A transfer is complete or it is not a transfer.** The bytes are counted against
the `Content-Length` the far end declared; a short one is reported as incomplete,
the `.part` file is removed, and nothing is registered. Both a receive error and
a connection closed early used to leave the loop as though the model had arrived.

**One model, and it is watched until it stops.** The launch takes the instance
before it does any work — build the command line, find a port, fork — so two
requests arriving together cannot both pass the check and overwrite one pid with
another; the loser is answered 409. A watcher thread outlives readiness and marks
a child that dies `failed` with its own exit code, because a model that crashed
after it was up used to leave `ready` behind for ever and every later launch was
refused as "already running".

**A run has a name.** `runId` on the instance is the launch this machine is
serving. The machine that leads makes one when it starts from nothing, and every
machine it starts is given it in its placement, so the machines of one launch
share it and a machine running its own Single model does not. Without it a
console had only "every machine whose instance is ready" to go on: two machines
each running their own model were drawn as one run, and one machine's Stop ended
both. It is a handle, not a secret, and not a hash of the model — two Single
launches of one file are two runs.

**A waiter reports on the run it was started for, and no other.** Two threads wait
on one engine — one for readiness, one for its exit — so only one of them reaps it,
and the other is told `ECHILD` and has nothing left to wait for. Left to spin, it
counted down to its own deadline and then wrote `failed` over whatever run was
current: a healthy model with a live chat in its log read `failed` in the console
exactly nine hundred seconds after a *previous* launch had died, and the child
pointer was cleared with it, so the console could not stop the engine either. Both
writers check that the pid they were started for is still the instance's, the
readiness waiter gives up when the exit has been collected elsewhere, and the exit
it does see is written only if the run is still its own.

**One way to register a model.** Whether the bytes arrived over the network or
were already on this disk, the entry is written by the same code: the file, the
context, and every setting the machine that asked for it sent. The already-here
path used to write the file name and the header's context, drop the settings, and
append a second section for an id that already existed.

**The app update is staged, not installed.** `/models/pull` asks another machine
for its app: the archive lands in `~/.jucee/updates/` with a manifest carrying its
SHA-256, and that is where this program's part ends. It used to unpack the new
build over `/Applications/Jucee.app` while that app was running — files replaced
under a live process, signature broken — so the install belongs to the installer
the app arms, which runs when nothing of ours is. `docs/APP_BUNDLE.md` has the
whole path.

**`/logs` and `/peer/log`.** The tail of this run (128 KB), `all=1` for the whole
file, `truncated`/`omittedBytes` reported, and the first partial line dropped.
`from=OFFSET` reads forward from a byte offset instead: up to 128 KB of whole lines
from there, with `next` the offset to ask for after them, so a reader that keeps
the `bytes` it saw before a run pages through all of that run. A tail is no use
to it: a pipeline worker logs a line for every decode step, and sixteen sampled
requests of 256 tokens put 4,000 of them through the tail (2026-11-02), so the
launch's own lines were gone before the run was read.
The log is renamed to `<log>.1` once it reaches 16 MiB (`--log-rotate-bytes`
sets another size) and a new file is started, so a byte offset alone points into
whichever file is current when it is read: after a rotation it reads nothing, or
the wrong lines once the new file has grown past it. Every answer names the file
it read as `gen`, its inode, which the rename keeps. `from=OFFSET&gen=GEN` reads
that file whether it is still current or is `<log>.1`, and says where to go on as
`nextGen` and `next`: past the end of `<log>.1` that is the current file at 0.
A `gen` that is neither file was rotated away twice and its lines are gone: the
answer says `lost: true` with no text. Without `gen`, `from` reads the current
file as it always has. `jw.py log-mark` prints `GEN:BYTES` and `log-since` follows
it across the rotation, or fails when the lines are lost.
`/peer/log` fetches another machine's log, because the browser cannot reach it and
cannot read its disk -- from a machine in the peer table under that host and port,
or from this one on its own port, and nowhere else (`404 not_a_peer`): an address
the caller names is not fetched for them, which made it a relay to any host and
port this machine reaches, its own loopback services among them.

**Peers.** The store is the `nodes.json` the engine also writes; each remembered
machine is probed with a GET of its own `/supervisor` every five seconds, in the
background — never on the request path. A machine that has stopped answering for
longer than an hour is dropped: nothing used to remove one that left, so a
computer somebody migrated away from kept its entry forever and the console kept
drawing its card until the store was deleted by hand. A machine that comes back
is added again by the browse that finds it, so the loss is only the stale row.

Discovery and advertising are the Bonjour C API (`dns_sd.h`) on this program's own
connection, processed by one thread. Nothing is forked for either. The version
that shelled out to `/usr/bin/dns-sd` and read its printed output left sixty-seven
helper processes running across the two machines, the oldest five days old, and
its registration was worse than the leak: a forked `dns-sd -R` keeps announcing
after the supervisor that forked it is gone, mDNS gives a name to whoever asks
first, and a machine dead since September went on holding its own — so every live
supervisor was renamed out of the way and published its addresses under a name
nothing resolved. A machine kept vanishing from the console. A registration made
through the API belongs to the process and goes when the process does.

The TXT record carries the addresses the machine answers on (`ip0=…`), read as the
length-prefixed strings a TXT record actually is. A peer that is this machine is
filtered by the name the responder gave us — which is not always the name we asked
for, because a name already taken is renamed rather than refused — and by its own
port: a service on our port that resolves to a local address is us, whatever it
calls itself, while another port on this machine is another server. Of the
addresses a peer publishes, the one it is reached at is the first where its own
supervisor answers: an answer without a node id (a router's page, a virtual
machine's bridge that a neighbour's network sends somewhere else) is not the peer,
nor is one with this machine's identity, and an address answering as another node
is taken only when no address answers as the one the peer last was. A Studio
running a virtual machine published that bridge's address (192.168.215.0) beside
its own, and after restarts the MacBook Pro's probe took it (2026-11-03 at 04:05 and 07:53, and earlier), so
clients that dialled the peer by its `ip` reached nothing (2026-11-03). `--service`
names the mDNS service, so two clusters can share a network without finding each
other's machines, and a test can run in a namespace of its own.

The store is written by this program and read back by it at startup, so it is a
file with two ends: the addresses array was added once without the brace that
closes each machine, and every store became unreadable while the browser was blind
for the same reason. A name that will not resolve gets a bounded
`dns-sd -G v4` with a deadline and a cached address, because one blocked lookup
used to stall the single probe thread for every machine behind it.

**What a probe measures.** Three facts, all measured and none inferred: the
interfaces this machine holds, each with the rate the kernel negotiated for it
(`getifaddrs` plus the ifmib's `ifi_baudrate`; a zero stays null, because an
interface that will not name its speed has not got one) and the *kind* of link it
came up as (`SIOCGIFMEDIA`'s active media: `wifi`, `ethernet`, or null for a
loopback, a tunnel, or anything else the kernel will not name — the names cannot
tell these apart, because a laptop's Wi-Fi and a desktop's wire are both `en0`).
The kernel fills `ifi_baudrate` from a 32-bit rate, so any link faster than
4.29 Gb/s reads exactly 4294967295; at that ceiling the rate is the driver's own
`IOLinkSpeed` from the I/O Registry instead, the same negotiated figure without
the clamp — an 80 Gb/s Thunderbolt Bridge was drawn as "4.3 Gb/s" (2026-10-09). The driver
also says which interfaces are Thunderbolt networking (`AppleThunderboltIPPort`,
"IP over Thunderbolt" in `ifconfig -v`), which report Ethernet media; those are
kind `thunderbolt`, not `ethernet`;
and the round trip of that `/supervisor` conversation — the supervisor's own, not an ICMP ping,
timed from the attempt that answered: timed across every address tried first, up to eight that
refused or timed out at two seconds each, a machine reached through a stale alternate address
drew a link of tens of seconds. The
same probe then asks the peer for its own `/peers/links`, the star it measured,
and `/peers` carries the union of this machine's star and every answered peer's,
so a link between two other machines can be drawn without inventing it: one entry a pair of
machines, this machine's own probe kept where a forwarded star reports the same pair, and `from`
naming the machine that measured the rest. A link nobody measured is absent, and with none the
union is an empty array, not a missing key. A peer
from before the route 404s, which leaves the forwarded star empty; that is not
the machine going away. The peer record also carries the address this machine
resolved that peer to (`ip`) — the one every request to it goes to — because a
machine can hold two addresses on one network, a wire and a radio, and only the
one being talked to is the link.

Peer `/supervisor` responses have a 128 KiB receive/storage budget, including
HTTP headers on receipt. This accommodates growing request and memory histories
without dropping the ready state used by LAN clients for model discovery.
Incomplete, oversized, or non-object responses are not embedded in `/peers`;
the peer remains reachable but its supervisor payload is null, and any older
ready payload is cleared.

On a machine in a cluster each `/peers` row says `member`: true only when the
peer's last `/supervisor` answer carried an `X-Jucee-Proof` that checks out
under the cluster key (docs/CLUSTER.md, "Peers prove membership"). Registry
and here pulls, relays, the planner's machines and the auto-update source take
members only. A machine in no cluster marks every peer a member.

**Models.** The registry, the folder (`/models/scan` reads GGUF headers and sets
`ds4Family` only for architectures the engine implements; `POST /models` refuses
unsupported architectures with `400 unsupported_model`), the
catalog, `/models/download` running the downloader script, and
`/models/file?name=<base>` handing a file to another machine — base names only,
`../` and non-models refused. **The catalog is read at most once until the
script changes.** It is the script's own output, and every read of it was a fork:
a console sitting on the Downloads panel asked for it on a timer, which is a
shell process per poll for a list that had not moved, and a machine busy with a
model made each fork slow enough to queue behind the one before it. Its size and
modification time are the key, with a one-minute cap — so a rebuilt app or an
edited script is read at once and nothing else is forked. A model's settings (context,
the encoder it was fetched with, the drafter its files carry — `mtp` for the
families whose own file holds the block, `dspark` or `dflash` where the entry
names that drafter's file, always on, never a switch —, speculative prefill and its draft,
prefill chunk, batched sessions,
threads, warm weights, SSD streaming and its expert cache and resident layers,
placement) are saved to the registry and passed to the engine as its own flags on
launch. One table in `settings.c` holds the two names a setting has on this
side — the console's and the registry's — because speculative prefill was saved
under one name, looked for under another, and silently dropped; the engine's
flag for each is the adapter's own table in `engine_ds4.c`, keyed by the
registry's name. Streaming
is a model's setting rather than a machine's or a strategy's, so unlike the
scoring settings it is passed to a worker too: a model too large for one machine
is too large for every machine holding a slice of it, and each reads its own
local copy of the file. Its expert cache and resident layers are not: they are
sized to the memory of the machine they were saved on, so each machine streams
with its own (below, "The registry is shared"). The draft switch goes to a **tensor** worker as well: a
tensor rank holds a share of every layer, so the target model's own MTP heads
and DSpark's verify run on every rank in step ("For GLM MTP and for Qwen 3.8's
native MTP, enable `--mtp` on both", the engine's `ds4/docs/DISTRIBUTED.md`).
Without it the worker refuses the first drafted step (`tp worker GLM MTP:
invalid GLM TP speculative command`) and exits. DSpark's drafter itself drafts
on the leader alone, so a worker leaves its weights off its GPU. Speculative
prefill is a separate draft model that shortens the prompt where it is scored,
so it stays on the leader. A pipeline stage takes two drafters and no others:
GLM-5.3's DFlash drafter (the coordinator drafts, and every stage captures the
rows the drafter reads and verifies the block as a span) and Qwen3.8's own
predictor (the stage with the head drafts and judges, the others verify).

**A row and the files it names.** Every file key a registry entry holds —
`model`, `vision`, `spec_prefill_model`, `mtp_model` — is a file on a disk, and
removing the row is not the same act as removing them. `/models` therefore
answers each entry with `files[]`: the base name, the bytes on disk, and
`removable`, which is a fact and not a preference. A file is this machine's to
delete when it resolves *inside* the models directory and no other entry names
it; both sides are compared by `realpath`, because a hand-written entry can hold
an absolute path, a bare name resolved against the folder, or a link to a file
another entry already holds, and a `..` in a path must not be able to talk its
way out of the guard. Anything that stays carries the reason in words — every
entry that still names the bytes, grouped by what it uses the file as (`the
vision encoder of <name>`, `the draft model of <name>`, `the prefill draft of
<name>`, `also the weight file of <name>`, `outside the models directory (<dir>)`)
— so the console can say what holds the file back and what would have to go
first, rather than the one claimant the file order happened to reach. `<name>`
is the name the entry was given, else its id: its `title`, else the `name` line
a peer sent with it, else the id. When the names do not all fit the sentence,
it counts every entry instead (`2 other entries name it`), and once the scan
reaches its cap of eight it always counts, as `at least 8 other entries name
it`, since a ninth may be past the cap. A models directory too long for the
sentence is left out of the outside one. The file stays held all the same:
only a file no other entry names is offered for deletion.

`DELETE /models/<id>` removes the row and touches nothing else — which is what
removing a row has always meant, and what a stray press must not be able to
turn into twenty gigabytes. The id arrives percent-encoded — a blend id may
hold a space (`GLM-5.3-Flash Tensor`) — and is decoded before the registry is
matched: undecoded, an entry that sat in the file was answered `no model by
that id`. `?file=` is the operator's answer to that question:
`file=1` takes the row and every file this machine owns with it, and
`file=a.gguf,b.gguf` takes the named ones — the console's checkboxes, made
into the request — while a file the list does not name stays, reported among
the kept as `the request did not name this file`. The reply is
`{removed, deleted:[{name,bytes}], kept:[{name,why}]}`, and `kept` is complete —
every named file that did not go, with the machine's own reason, including the
ones it could not unlink. A model this machine is serving (any state but `off`
and `failed`) is refused with `409 model_running` *before* anything is unlinked,
the row included: a machine left answering from a file that is no longer there
fails for a reason no line of its log tells anybody, and a row that will not go
is the smaller fault. The log line records what came back
(`registry: <id> removed, 2 files deleted (23622320128 bytes)`), and an ask that could
delete nothing says so too, because the operator asked.

**Blends.** A named launch somebody wrote by hand, in the registry file beside
the models it names: three lines under an id — `blend = <model id>`,
`mode = single|pipeline|tensor`, `machines = <names>` — and `/models` answers
with it as an entry of its own, first-class beside the models, carrying what
it names and what its machines are doing right now. An entry is a blend only
when all three lines are ones it accepts: a mode the engine does not spread
over machines or an empty `machines` list leaves the entry reading as a plain
one, so the registry never offers as a preset something a launch cannot run.
Each machine is resolved by the name it was written with — its own name, its
node id, or `this machine` for whoever's registry it is — against the machines
answering now, and the entry carries each as `{name, nodeId?, self, online,
busy, modelId, runId, state}`. A node id is how a blend written on another
machine names that machine, and `name` is then the machine's own name when it
answers: a sixteen-digit id is not what anybody calls it. The occupancy is
each machine's own instance, read here through the peers probe from that machine's `/supervisor` body —
the same answer the console's card for that machine is drawn from — so there
is no second list to go stale: a machine not answering is missing from the
deployment, and missing is unavailable, not slower. The entry's `status` is
the worst fact in it, in the order the operator has to act on: `absent` when
it names a model that is no longer an entry, `degraded` when a machine it
names is missing, `busy` while any machine it names is held by another run,
`ready` when every machine is free; `running` is the deployment it describes
actually being up — every machine it names running the model it names, which
is the same answer the run strips read. Every status is computed on the
request that asked for it, never from a snapshot taken when the entry was
written, and `POST /instance` with a blend's id as `modelId` is refused: the
console launches the model the blend names, and the blend is the plan, not a
model of its own.

`POST /blends {"id","blend","mode","machines"}` writes one of these entries: the
console offers it as `Save blend` over a plan that can launch, and the body is
that plan's three lines. `POST /blends {"from","id"}` renames an existing blend
in place, copying its three lines to the new section id, removing and tombstoning
the old id so peers drop it on sync, and answering `404 unknown_blend` when
`from` names no blend or `409 name_taken` when `id` already exists. `403` in a
read-only supervisor, `400 bad_blend` with no id or model, `400 bad_mode` for a
mode the engine does not spread, and `400 bad_machines` when `machines` names
nobody — an empty list is not "every machine", because every machine is the
plan's own default and nobody named it. A successful write answers with the
whole registry, the same shape `POST /models` gives, so the page re-reads it
rather than guessing what it saved.

**The registry is shared; the weights are not.** `models.ini` is the cluster's:
every model entry and every blend is the same on every machine that answers, and
`docs/TOPOLOGY.md` has why (`deepseek-32k` ran a pipeline with a drafter on two
machines and none on the third). Every entry a person writes carries `rev =
<ms>-<nodeId>`; `/supervisor` answers with `registry`, a digest of what this
machine shares, and the probe asks a peer whose digest moved for its
`GET /registry/sync` — the shared entries and the tombstones, in the registry's
own `[id]` / `key = value` text — and takes every entry whose `rev` is newer.
Kept out of it, both ways: `rev`'s own line aside, the four settings that are
about the machine (`threads`, `warm_weights`, `ssd_streaming_cache_experts`,
`ssd_streaming_full_layers`) and the placement keys. File settings travel as the
base name and are written as that name in this machine's models directory —
where a transfer would put it — unless this machine's copy already names a file
of that name somewhere else, which stays. A blend's `this machine` travels as the
sender's node id. The model's own name travels too: it is read from the file's
header, and a machine without the file has no header, so the machine that has it
sends `name = <general.name>` with the entry, `/models` answers it as `name`, and
a save keeps it while the entry names the same file. It is nobody's setting, so
two copies that differ only in it are not a question, and a copy of the same
`rev` that carries it gives it to one that does not. A read-only supervisor serves its copy and takes nobody's.

A name the operator gives a model is a setting, and travels as one. `POST
/models` takes it as `title` beside the other settings, and the entry keeps it
as its `title` line; `/models` answers it as `title`. An empty or `null` `title`
removes the line, and the model is called by its header's name again. A body
that carries no `title` keeps the one the entry has while the entry names the
same file, as `name` is kept: a different file is a different model, and a pull
that rewrites the entry keeps it on the same terms. Unlike `name`, two copies
that differ in it are a question like any setting's. `400 bad_title` refuses a
name that is not a string, is over 240 bytes once decoded, is not UTF-8, holds a
control character or NUL, or comes in a body the supervisor cannot parse, since
the registry holds one line a key.

Two copies with no `rev` and different contents were both written before the
registry was shared, and neither is taken: `/models` answers that entry with
`conflicts: [{nodeId, name, differs: [{key, here, there}]}]` — the setting under
the console's name, and each side's value, empty where that side has none — and
`POST /registry/keep {"id","nodeId"}` keeps one: this machine's own copy, or the
copy the named machine sent, written with a fresh `rev` so it reaches every
machine as a save would. `400` without an id or a node, `404 no_conflict` when
there is no such question to answer, `403` read-only. The answer is the whole
registry, as every other write's is. A switch saved `false` and one that is
absent are one value in `differs`, because neither passes the flag. Each machine
asks once, and only while it answers: one that came back under a new node id
asks under that id, and the old id's question is not drawn beside it.

**Which machine holds the weights is that machine's to say.** `GET /registry/here`
lists the entries whose file is on this disk, each with its header as `/models`
draws it, and `/supervisor` answers with `here`, a digest of that list; the probe
reads a peer's list again when the digest moves, accepting it in a keyed cluster
only with proof on the list response itself. `/models` answers every entry
with `holders: [{nodeId, name}]` — the machines answering now that hold it — and
an entry whose file is not here normally uses the first holder's header as its
`gguf`. For HY4-Flash, a holder that also has the configured DFly2 file reports
its `dflyDraft` with the entry revision and the two registry file names (not
machine-local paths). `/models` uses the local draft header when the file is
present; an unreadable or incompatible local file is not masked by a peer's.
Only a missing local file can use a responding member's matching capture from
the current `here` digest.
If the base is also remote, the capture and base header come from the same
holder. A missing or mismatched capture, including from an older peer, says
nothing about the draft; it does not remove that peer as a base holder. The
Studio held the GLM IQ2, and the MacBook could neither size a plan for it nor
start it there.

`POST /instance` on a worker takes the leader's copy as `entry` — the same text,
one section — before it reads the registry, by the same newer-wins rule. An
entry whose weight file is not on this machine answers `404` with `<file> is not
on this machine`: that is what the leader reads as "send the weights".

A launch body's own fields — `role`, `layers`, `listen`, `coordinator`,
`transport`, `tensorParallel` and every setting — are read from its top level,
in whatever order the client wrote them (a setting also from the `settings`
object a `/models/pull` request carries, and from nowhere deeper); each entry of
`workers` carries the same names for its own machine. They were read as the
first occurrence of the name anywhere, and a body that listed its workers before
its own `layers` (the test harness's order) gave the leader the worker's range:
a V4.1 MXFP4 pipeline's MacBook Pro, asked for `0:13`, led from `14:output` and
refused it for memory (2026-10-30). `/cluster/launch` reads its own `host`,
`port`, `viaHost` and `viaPort` the same way: a placement that names no leader
(a benchmark this machine leads with the weights elsewhere) took its first
worker's `host` and was relayed to that worker as the leader.

**A console without the weights launches through a machine that has them.**
`POST /cluster/launch` with `viaHost` and `viaPort` relays the placement to that
machine's own `/cluster/launch`, which forwards it to the leader, hears the
`404`, sends the weights and has the leader start when they land -- the path a
console on the holder already had. A placement with no `host` names this
machine as the leader, addressed for the holder by the route to it (`launch:
this machine leads without the model; <holder> holds it`). V4.1 MXFP4 sat on the
Studio alone and only the MacBook Pro could lead a split that fits; its console
could neither send the file nor ask the Studio to. A benchmark's launch that
names a holder goes the same way.

**A family may name its layer count either way.** Most files carry
`<arch>.block_count`; the families that came from Hugging Face transformers kept
`num_hidden_layers`, and the engine reads that name too. Both are read here,
because reading only the first left a V4.1 file with a layer count of zero and its
family flag false — a model the engine implements, drawn by the console as one it
does not, with no layers to plan a split over and no way to launch it.

**The count the registry reports is the layers a launch can address.** A file's
raw `block_count` can include MTP blocks the engine keeps out of the executable
range, and the engine refuses a slice boundary past them — `invalid model load
layer slice`, exit 1 on the worker handed it. So the file's own statements trim
the count before `/models` reports it: `<arch>.trunk_block_count` names the
executable layers outright (GLM 5.3), and `<arch>.nextn_predict_layers` says how
many MTP blocks sit past the trunk, so the trunk is the count less those
(glm-dsa, HY4-Flash, whose 43 blocks are 42 trunk layers and a draft block only a
whole-model load binds, and a Qwen3.8 file that carries one counts it in its
block count). A
Qwen3.8 file that carries no nextn statement is already the trunk — the engine
trims its own profile to what the file says — so nothing is subtracted from a
file that does not speak for itself. A GLM 5.3 file of 46 blocks and 45
executable layers was split `45:output` on the un-trimmed count, one layer into
the range the engine refuses.
The `hy4` and `hy_v4_flash` architectures select the same HY4-Flash family,
but `gguf.arch` still reports the file's `general.architecture`. For HY4-Flash
the counts and shape use each key's `hy4.*` value first and `hy_v4_flash.*`
otherwise, as the engine does, regardless of the architecture spelling.

**A model with no context of its own runs at 128k.** The engine refuses
`--ctx 0` outright — `invalid value for --ctx: 0`, and it exits — and a zero in the
registry is what "nobody set one" looks like: a download whose package named no
context, or an entry that predates the field. So the launch sends 128k unless the
entry names another number, a package registered with none is written with 128k,
and `/models` reports the number the launch will use rather than the zero that
means unset, because the page counts buffers and sizes a split from it.

**A header is read once per file, not once per request.** The header, the file's
size and its modification time are kept together, and a file that changes is read
again at once — a cap of a minute bounds the one case the key cannot see: a file
swapped for another of the same size with its modification time preserved. It was
five seconds, which is shorter than the console's own poll, so every third request
re-read every model's header and the screen paid a disk read for a fact that had
not moved.

**A launch may answer for streaming itself.** `POST /instance` takes an
`ssdStreaming` field, which is what the Topology screen's own switch sends: the
model's setting is the default, and a run that asks either way is obeyed both
ways — off for a run drops the model's flag and its two values with it, since a
cache target says nothing on its own. Nothing is written to the registry, and the
choice travels with the placement to every worker this launch starts.

**A gated repository needs a token, and the operator's is a file here.**
`POST /models/token {"token": "..."}` saves it beside the registry with mode 0600
(an empty one clears it), and the catalogue's answer carries `hfToken: true|false`
— never the value, here or in any payload. The fetch script reads `HF_TOKEN` from
its environment (`TOKEN=${HF_TOKEN:-}`), so the download child is given it there
rather than as an argument: a secret in argv is a secret in every `ps` on the
machine. A fetch started without one still runs; it is the repository's own
answer that says it needed one.

**A fetch outlives the server that started it, and a restarted server picks it
up.** The downloader runs in its own session, so an update — which stops the
supervisor and replaces the bundle under it — replaces the watcher and not the
transfer. `download.lock` beside `child.pid` is the record of that fetch. The
downloader takes an exclusive lock on it before it writes the record and holds it
for as long as it lives; the kernel releases the lock when the process dies,
whatever kills it, so a stale record cannot outlive its transfer. A downloader
that cannot take the lock does not start, and says why: a fetch without it is one
a restarted server cannot see. On startup the supervisor asks the kernel who
holds that lock (`fcntl(F_GETLK)`) and takes none of its own, so a probe is never
mistaken for a fetch and never makes a downloader's own take fail. Probed with an
exclusive lock, a supervisor started beside another took the other's probe for a
running fetch, adopted the record of one that had finished seven minutes before,
and for the two seconds it took to notice held its own update back as `a model
is downloading` (2026-11-10); probed with a shared one, a probe in the instant a
downloader started left that fetch unlocked and unseen. If
somebody holds it, the fetch is adopted — its id, its label, its start time and
its pid are read back from the record while the lock is still held — and the page
draws it, `409` refuses a second press, and `DELETE /models/download` still stops
it, because the recorded pid is what `cancel_download` kills. A fetch with no
record at all — one started before this file existed, or by hand from a terminal
— is found by its command line instead: the fetch script this machine is
configured with, a target, this machine's own models directory, and the kernel's
own start time for the age. Without either, a machine that updated itself
mid-fetch came back with a transfer nobody could see and started a second
download of the same file, which could only wait for the first one's lock:
`Still waiting to acquire lock on ...` for as long as the transfer took, while
the transfer itself was fine. The record is never unlinked — a second lock file
is a second lock, and the one a running downloader holds has to stay the one
everybody tests.

**A fetch that cannot finish on this machine is refused before anything is
fetched.** Before it queues or starts a fetch, the supervisor asks the download
program about each step of the package (the model, the encoder, the drafter)
with `TARGET --dir MODELS --check`. The program answers from this machine and
its disk: a file already present needs nothing; a file still to fetch needs curl,
or the Hugging Face CLI for the checkpoints only it fetches; a drafter still to
build needs a Python with numpy as well; a shard join needs `ds4-gguf-join` or,
without it, Python; an app bundle cannot build
the Qwen3.5 draft. When a step cannot finish, the program exits 3 with the reason
as its last line, and the fetch is refused with `422` and that reason. Nothing is
downloaded, because a package that failed at its drafter after its weights had
arrived was never registered and so never listed. A queued fetch is asked again
when its turn comes, and a refusal then is the download record's failure, with
the reason. Any other exit, or a check that takes more than 20 s, lets the fetch
run as before: the program the app ships answers, and a download program that
does not know the question is not stopped by it.

**One transfer at a time is on the wire; every press behind it is kept, in the
order it was made.** The queue is the supervisor's own state: a `POST` while a
fetch runs is accepted (`202`) and answered with the record, which carries the
queue behind the active fetch; the same id pressed twice is refused with `409`
— `that fetch is already running`, or `that fetch is already queued` — because
a second lock on the same file is the "still waiting to acquire lock" this
replaced. When the transfer in front ends, however it ends, the head of the
queue is started when the model-load guard below allows it. `DELETE /models/download?id=<target>` takes one
queued fetch back — nothing starts or stops because another was taken back —
and a plain `DELETE` still stops only the transfer in flight: the fetches
queued behind it still run. A restart loses the queue and keeps the transfer,
because the queue was this server's own intent and the transfer is the
downloader's own process.

**New large transfers wait while the local model is loaded or starting.**
At least 8 GiB in the catalogue, or an unknown size, means hold the FIFO queue
until unload or child exit, including gaps between requests. This is a policy
cutoff, not a measured safe-size threshold. `GET /models/download` reports
`state:"queued"`, `active:false`, the head id and queue, with no progress/rate.
`POST /models/download` with `{"id":"<target>","allowDuringInference":true}`
explicitly bypasses the model gate and removes that target from the queue.
Only a literal top-level boolean grants the override; it returns 409 while
another transfer is active. Small known-size jobs are exempt but do not jump
the queue. Already-running/adopted transfers are untouched, and loading a model
during a running download does not pause it. Queued intent remains in memory;
restart loses it, unlike an already-running transfer's adoption record.

**Unfinished downloads are listed and can be removed.** Each writer keeps its
unfinished file so it can carry on: the downloader writes `<file>.part` and the
size it expects in `<file>.part.total` and resumes with `curl -C -`; a package
arrives as `.part1`, `.part2` and `.assembling`; a transfer from another machine
writes `<file>.part`; a conversion script writes `<file>.partial` with
`.partial.resume.json` or `.partial.json` and resumes with `--resume`. Nothing
listed or removed them, so an abandoned one sat for days. `GET /models/partials`
lists each with its `kind` (`download`, `transfer` or `conversion`), `bytes`,
`totalBytes` where the downloader wrote one, `modifiedAt`, and the `catalogId`
that carries a download on (`POST /models/download` with that id resumes it).
The file being written is left out: the fetch or transfer in flight, and any file
changed in the last two minutes, since a conversion run from a terminal says
nothing else. `DELETE /models/partials?file=<name>` removes one with its
sidecars, said in the log; it takes only a plain name with an unfinished suffix
(`400` otherwise, `404` when absent) and refuses one still being written (`409`).

**A package's named half is a fetch of its own.** The gate on a target used to
be `runnable` — only models could be fetched — which left a DSpark head or a
vision encoder arriving with the whole bundle or not at all. Now a catalog row
that is not a runnable model but names a file of its own is fetchable as that
file alone: the weights already on disk are not fetched again for the head
that is missing beside them. A side file registers nothing — registration is
for runnable models, and the entry it belongs to is the one that names it —
and the catalog's `present` says the whole package is on disk, weights and
every named companion, while `weightsPresent` says the weights only, so a
half-fetched package is not called on disk and its missing half is what is
offered. A sidecar with no file of its own is still refused: `that target is
not a model`.

**A transfer reports its own bytes.** `/models/download` carries `have` and
`total` while a fetch is in flight: `have` is what the transfer has put on this
disk, read two ways, because neither alone is enough. The kernel is asked which
files the fetch's whole process group holds open for writing under the model
folder — the runner, every shell it spawned for a file of the package, and the
writer under each of them, however deep the script nests its shells (symlinks
resolved, because the kernel answers with the real path),
and the names the downloader uses are checked too (`<file>.part`, and the halves
a Q4 package is joined from), because a shell that reopens its file for every
chunk is not holding it open at the instant it is asked. The halves are summed,
never compared: while the second half of a package arrives, the first is already
on the disk, and the larger single file would hold a two-part fetch at half for
the whole second half — an hour of a bar that will not move on a large one.
`total` is the size the downloader itself quotes for the package in the
catalogue. `have` never goes
backwards within a fetch: a walk that finds nothing is a walk that failed, not a
partial that emptied. `bytesPerSecond` is this server's own measurement — the same
counter sampled twice, smoothed, and null while stopped or unmeasured — and
`paused` is read from the process's own state, so a pause survives an update that
replaces this program. `POST /models/download/pause {"paused":true|false}` stops
the transfer's process group with `SIGSTOP` and carries it on with `SIGCONT`: the
partial stays, the lock stays held, and `409` answers when there is nothing to
stop.

**A package is more than the target its id names.** The engine's own list says
which GGUFs a package is not complete without — the vision encoder and the DSpark
draft model — and a fetch asks for each of them after the weights, in its own
process group, so one cancel stops the whole package and each step's own exit
code is what the parent reads. The first of them is worth the most on its own, so
a fetch cancelled midway is the one that stopped before the small files. A file
the script already brings down among the target's own extras is not asked for a
second time. Which ids those are is the engine's table, never a guess from a file
name.

The catalogue's table in `settings.c` holds, a target each: `memory`, a
machine-memory figure in one shape (a size, sizes to choose between, or
machines of a size), empty where the downloader's help states none rather than
computed for it; `requirements`, the downloader's own sentence quoted, only
where it says what the figure cannot (a backend, two machines, SSD streaming, a
disk-space warning), because a paraphrase of the engine's help is a second
opinion that drifts; `companion` (the vision encoder) and `support` (the
drafter), by the engine's target ids, fetched with the package, named in the
entry the fetch registers and drawn as its components; and how the package
starts. A DSpark package never starts with `--mtp` beside its file, because the
engine's plan says the embedded MTP "conflicts with --mtp-model".

**A fetched model starts as its own package says.** The entry the install writes
carries the encoder the package arrived with and the draft that package ships:
`--mtp` for the families whose block is inside the main file (GLM, Qwen3.8),
and the drafter file named with `--mtp-model` for the ones fetched with it —
the DSpark support with `dspark` on, the DFlash 2 drafter with `dflash` on,
because where a drafter's file is the model drafts with it (with the exact
verifier DSpark wrote plain decode's text faster, measured on the M5 Ultra,
2026-10-10: 67.3 → 120.8 tokens/s on a coding prompt, and with the app's server
flags 66.7 → 107.2 greedy and 64.4 → 102.0 at the sampling defaults) and the console offers no switch for
either. DeepSeek V4 Flash ships no embedded draft (its GGUF declares one MTP
layer and carries no weights for it), so without the support file it has no
drafter to fall back to. Both GLM-5.3 drafters are DFlash 2 files built on the
machine from the published checkpoint (the full model's from
incoai/GLM-5.3-DFlash2), and each beat one row with the same text (measured on the
M5 Ultra, 2026-10-10: Flash 59.9 → 74.8 t/s against its own MTP block, 52.1 one row; the full model 27.6 → 37.7). The
engine's guide says the DSpark drafter replaces the one-stage drafter rather
than stacking on it. A switch with no file to run
is not written at all — an entry that asks the engine for a support model that
is not there is a model that fails to load — and a package the engine offers
neither for starts as it always did. The encoder is written whether the script
brought it down among the extras or this program fetched it beside them, which
is the case that used to install with no vision at all.

**A pipeline stage is not handed a flag its family refuses on a stage.** The
entry's settings are what a launch on one machine runs with, and some of them
the engine takes only with the whole model on one host. The image input rides on
the stage that embeds: a pipeline's coordinator, the stage from layer 0, which
is where the chat request lands and where the encoder's rows are written into
its own input. So `--vision` goes to the coordinator of a Qwen3.8, V4.1, Muse
Spark, DeepSeek V4 or GLM-5.3 Flash pipeline and stays home on every later
stage, which never embeds: the engine refuses the flag on a Qwen3.8, V4.1 or
Muse Spark stage, and a DeepSeek V4 or GLM-5.3 Flash stage would take the
encoder and read it for nothing, because its
share arrives as hidden states and never as tokens. A Qwen3.8 tensor split is
not a pipeline: every rank runs the whole graph and embeds the same prompt, so
every rank takes the encoder. A DeepSeek V4 or GLM-5.3 Flash tensor split keeps
the flag on every rank too (each GLM rank embeds its own rows), though whether a
V4 rank needs an encoder, and a GLM tensor run with an image input, have not
been measured. HY4-Flash hands `--vision` to every tensor rank, expert server
or not, because a rank takes an image prompt only with an encoder loaded (the
engine's sync refuses it otherwise: "vision encoder is not loaded"), and to the
pipeline stage from layer 0. Its Co-Prefill helper is sent the image rows
themselves and never encodes an image, so the flag stays home there. A V4.1 stage
leaves every `--ssd-streaming*` flag home, the run's own streaming choice
included: "V4.1 pipeline stages hold their layers resident; SSD streaming is
single-host". Neither V4.1 entry turns streaming on (the MXFP4 file runs only across
machines, as a pipeline or a tensor world: the planner refuses it on one machine). Each skip is a log line, and the entry keeps
the setting.

**A model registered by hand gets the encoder that is already on disk.** The
same defaults that give an entry its drafter also give it its encoder, once, and
only where the entry carries no `vision` key at all — `vision = false` is an
operator having moved the switch, and a default written here never outranks
that. The chain is the engine's own: a chat package that names a vision encoder
as its companion is a model whose encoder arrives with it, so the pass matches by
the chat GGUF's own file name (the target id in the registry is whatever the
fetch registered, and the file is what the engine keys on), reads the companion
the package names, checks that file is on disk in this machine's models folder,
and writes the bare name — the launch resolves it against the same folder, as it
does every file setting. A chain whose second half is missing writes nothing:
an entry naming an encoder that is not here is a model the engine is asked to
load with a projector it does not have. The packages include those the app no
longer offers: the downloader's parked targets (`--list-tsv-parked`, DeepSeek V4
Flash and its Vision Experimental among them) are read beside the offered ones,
for this pass only, so a parked model fetched by hand still gets its encoder;
nothing else that reads the catalog sees them, and Downloads never lists them.

A model file no package carries (converted, renamed, built on this machine) is
matched by its header instead, since the file name proves nothing: the encoder is
the `.gguf` in the models folder whose `general.architecture` is the model's with
`-vision` after it, and whose `general.name` is the model's name, a space, and
more (`GLM-5.3-Flash` and `GLM-5.3-Flash Vision Encoder`, `glm5-next` and
`glm5-next-vision`). Exactly one such file is attached; a name that only begins
another model's (`GLM-5.3` against `GLM-5.3-Flash`) is not that model, and two
encoders that both claim one model leave the entry for the operator.

**A model registered by hand gets the draft its files imply.** The same pass
that writes the encoder writes the drafter, once, where the entry carries no
draft key at all: a DSpark support GGUF beside a V4 Flash model names itself
as the `--mtp-model` file with `dspark` on, a DFlash 2 file beside a GLM-5.3
model with `dflash` on, and a family whose draft block rides in its own GGUF
starts with `mtp` set, the same default the fetch writes. A drafter whose file
the entry names is on unless the entry says otherwise: the pass writes its
switch on where the entry carries no key for it, and a `false` there holds
restart after restart, as `mtp = false` always has. That `false` is the Models
screen's switch, one per drafter the entry carries, on by default because every
drafter measured faster at the same text; it is an override, and the only thing
that turns a drafter off. It travels with the entry
to the other machines, and a launch with it off takes neither the drafter's flag
nor its file: `engine_ds4.c` keeps `--mtp-model` home and says so (`launch:
--mtp-model stays home: DSpark is switched off on this model`), which is what
the plan counts, since `planner.c` prices the drafter's file only while its
switch is on. A run that streams from SSD takes no drafter file where the
engine would open one. The engine refuses the file beside streaming
(`--ssd-streaming is not compatible with --mtp-model yet`), so the launch
strips `--mtp-model` and its DSpark or DFlash switch. Launch checks and
transfers the encoder and drafter only for roles that open those files.
The settings still travel, so a later launch can use them on the same
machine when it leads. The refusal is about the file: `--mtp`, the MTP
block in the family's own file, still travels. Until
2026-11-02 every such launch exited at once. Until then the pass also wrote the
switch on whatever the entry
said, so an off written through the API was undone at the next read while a
cleared `mtp_model` held. Both drafter files are paired by
the model GGUF's own `general.architecture`, not its name: DSpark drafts for
`deepseek4` (its `<family>-DSpark-support-*.gguf`), while DFly2 drafts for
`deepseek41` (`DeepSeek-V4.1-Flash-DFly2-*.gguf`) and `hy4`/`hy_v4_flash`
(`Hy4-flash-DFly2-<quant>.gguf`) under `--dflash`, so the vision encoder and the
drafter's own entry, which share the family's name and sit beside it, are given
nothing, and a support or a DFlash 2 file an earlier pass named over either is
taken out with its switches, DFlash's `mtp` among them. The DFlash file's tag is
the architecture's: `DFlash2` for `glm-dsa` and `muse-spark`,
`DFly2` for `glm5-next` (`GLM-5.3-Flash-DFly2-*.gguf`), `deepseek41` (`DeepSeek-V4.1-Flash-DFly2-*.gguf`),
`hy4` and `hy_v4_flash` (`Hy4-flash-DFly2-<quant>.gguf`, all using the same `--dflash` switch), so a
drafter file with the wrong tag or family, or a retired V4.1 DSpark entry, is replaced with the model's own when
present (or taken out otherwise), and the pass looks beside each model for its
own tag only (`engine_dflash_tag`). Until 2026-11-02 only a
support was taken out: the GLM-5.3 Flash encoder's entry had carried the Flash's
DFlash 2 file with `dflash` and `mtp` on since an earlier build wrote it, on
both machines, and every pass left it. Where several files carry the tag, the
longest family that matches is the model's own, because the engine refuses the
other ("the drafter was trained on a ... target"). Within a family, a quantized
drafter (`Q8_0` or `Q4_K`) beside a BF16 conversion wins, because a BF16 draft
reads more bytes. Otherwise the first found stands. An earlier version said V4.1 refused DSpark after the engine had stopped
saying it, and V4.1 ran undrafted through the app from 2026-10-26 until 10-27.

On a resident HY4-Flash or GLM-5.3 Flash Pipeline, the final stage must hold
both lists of layers in the configured DFly2 file. `/models` publishes the two
lists and the file size from its cached GGUF header in `dflyDraft`, including
for a file attached by absolute path outside `/models/scan`; the planner
constrains the tail using that record, not a filename or a fixed list of layers.

**What drafts by default.** `supervisor/defaults.tsv` is the table: one
row a family and launch mode, whether its drafter runs as the app ships it, the
engine's own line that says it did, and the measurement the row stands on. The
defaults above and the launch's flags are written to it, and the long-path gate
fails a launch whose engine lines disagree with its row: a `yes` row that printed
no drafter line or whose greedy request printed no `drafts steps=` line, or a
`no` row that drafted. Every family with a drafter drafts on one machine, and as
a pipeline every one but the full GLM-5.3. GLM-5.3 Flash drafts with DFly2
across standalone, tensor, and pipeline launches when its DFly2 file is attached
(falling back to its own MTP chain when `DS4_GLM_DFLY2=0` or no DFly2 file is
present). The full GLM-5.3
drafts with DFlash 2 on one machine; as a pipeline it does not: its verify there
wrote greedy texts that parted from drafting off (6 of 6 prompts, 2026-10-27)
while one machine's were equal, so its pipeline launch carries neither
`--dflash` nor its file nor `--mtp` until that verify is exact. V4 drafts as a pipeline with `--dspark` and V4.1 drafts as a pipeline with `--dflash` on every
stage and the drafter's file on the head stage alone, which drafts from its own
layers and so must hold the drafter's target layers (40-42 in V4's support
file, 28/32/36 in V4.1's DFly2 file); a stage that is not the head needs no copy of the file. On a tensor world V4 and Qwen3.8 draft on every rank,
GLM-5.3 Flash with DFly2 on every rank, and V4.1 with DFly2: its leader is
given `--dflash` and the drafter's file, a worker `--dflash` alone. Drafted, V4.1
decoded 66.96 t/s against plain decode's 54.66 on a pinned pair (2026-11-03); before
its verify was summed through the batched gate it had lost, 33.8-45.1 t/s against
50.3-54.9 (2026-10-26), and its tensor launch carried no drafter then. The full
GLM-5.3 does not draft there, because drafted on the planner's pair it parted from
drafting off in 6 of 6 prompts (2026-10-27), and drafting stays off there until it
is exact. Muse Spark has no drafter. The
speculative prefill is not a drafter of tokens but of the prompt: a small model
that shortens a long prompt to a quarter before the target reads it. It is off
by default and opt-in, model by model; every score
the project keeps was made with it off. Every launch with a drafter carries
`--mtp-exact-sampling` on the process that scores, so a sampled request is the
model's own sampling: without it a sampled request kept a cycle's drafts while
they were the target's greedy tokens, 6-14% greedier than drafting off on each
family's official set (2026-10-27); greedy requests are exact either way. The V4.1 miss is why
the table exists: test queues' restore steps wrote `dspark = false` into V4.1's
entries, nothing said what the entry should hold, and every gate passed on runs
that never drafted.

**Transfers, and what travels with a model.** `POST /models/pull {host, port,
file, id, ctx, settings}` fetches a model from another machine, streams it to disk
with a byte count, and registers it under the id the *caller* asked for — a split
asks for `deepseek-32k` while the file is `DeepSeek-V4-Flash.gguf`, and
registering the file's name left the launch waiting for a model that had arrived
under another name. A file already on disk is registered, not fetched again: a
hundred gigabytes is not sent twice to learn that it is here.
An automatic launch transfer sends a model or required companion only when its
configured file is the same file exposed by the sender's models folder. A
hard link to it is enough; a different file with the same name isn't. Put the
intended file in that folder and attach it, or install it under the expected
name in the destination's models folder. If the sender cannot export the main
model, the destination must already have it under the same model ID and base
name. A companion-only pull attaches the confirmed file to its own setting on
that entry and leaves the main path and other settings alone. A direct start
looks for a peer that can prove it has the configured attachment before using
an operator-installed file at the expected basename as a fallback. If an
exact peer source is available, a local namesake is not attached or
overwritten. A bound download starts from byte zero rather than resuming a
partial file of unknown origin, and uses exclusive publication so a file
that appears at the destination is never replaced. A file that appears at
the old attachment path does not take the place of the verified copy.
If the entry's main path or attachment changes while the bytes are arriving,
the transfer does not update the entry or resume the launch. The pending
launch also rechecks the expected paths and file identities before starting.

A launch refused because a required companion is missing returns
`missingCompanions`, a map from registry setting to basename, with the
existing 404 error. A worker whose slice already covers its placement keeps
that slice, even when it still lacks a companion. A truly missing main or
insufficient slice instead returns `missingMain: true`; an unreadable
registry or storage error is a refusal, not permission to replace the model.
The destination's placement and settings decide which companions it needs;
the sender checks those names against its own configured attachments. An
older receiver's inventory counts as evidence only if the response is
complete and, on a keyed cluster, authenticated.
Structured `/instance` refusals answer authenticated cluster requests with
response proof. In particular, `loadHeld: true` ends the pending rank's
launch even if another rank of that run has already joined on that worker.
A receiver advertising `fileOnlyPull` on its missing-main response accepts
`fileOnly: true` for the files that accompany the main. These pulls do not
register a model named after the file. Without that capability, a package
can send such a file only if the destination's inventory proves that the
legacy pull won't reuse an existing model ID.

A direct start with the main file already here checks only the companions its
role and streaming and draft settings will use. A missing companion can come
from any answering cluster member that registers that exact attachment, even
one without the main file. The launch is tried once after those files arrive
and are attached; the other ranks are not asked to start until then. For
remote promotions and workers the destination owns the pending launch. A
worker checks that its coordinator is still running the same run before
starting. Distinct ranks of that run on the same machine prepare in order
and can share an attachment only when its source proof and local file agree.
The `launchEpoch` in a transfer refusal makes an earlier handoff or retry
invalid after the destination's Stop. Stop also cancels an already pending
start. Stopping a particular inbound download cancels its pending start
without cancelling outbound workers for a different run. A cancelled worker
download or a refusal after an accepted transfer reports `failed` for that
run, so the coordinator can see why its worker did not join.
`GET /models/file/meta?name=<base>` is an authenticated, exact lookup of a
readable whole GGUF in the models folder, not a download or a scan. It returns
`fileBytes` and (for readable GGUFs) `headerBytes`. A source check also names
`id`, `main` and `companion` to require the registry attachment to match the
exported file, returning an opaque `identity` that the actual file request
presents again. A different file opened at the source after the check is not
sent. If no matching copy or source exists, the launch is refused rather than
retried.
An asynchronous companion-only pull returns a `ticket`, which can be checked
with `GET /models/pull?ticket=<ticket>`. Its JSON `status` reports pending
(`202`), attached (`200`), failed (`409`), or unknown (`404`) independently
of which transfer most recently updated the progress display.
A pull refused because another transfer is in progress reports
`transfer_busy`. The refusal remains retryable if the competing transfer
finishes before another progress request.

**A worker keeps only what it maps.** A pipeline stage reads its layers, and a
worker used to be sent the whole file anyway: 191 GiB of GLM-5.3 Flash Q4 to a
MacBook Pro whose share was under half of it (2026-10-17). When a launch finds a worker without the model, the leader's
pull body now carries that worker's launch (`slice`) and the file's size, header
length and identity (`fileBytes`, `headerBytes`, `identity`). Current peers
use the source file's opaque identity, checked on each range request; older
peers use its size and modification time.
A current receiver upgrades an older slice on expansion only after comparing
its stored ranges with the configured source. It does not rewrite those
bytes, and a mismatch leaves the older copy untouched.
The worker makes a sparse file of the full size, fetches the header, runs its
own engine with the launch's own command line and `--print-spans` on it (the
engine prints every range of the file that launch reads, by layer, without
touching the GPU), and fetches only the ranges it does not hold, one bounded
request a range (`Range: bytes=A-B`, answered `206` with exactly
`Content-Range: bytes A-B/SIZE`). `<file>.slice` beside it lists what is there
(`{"model","size","identity","ranges":[[off,end,"layer",lastUsed],...]}`),
rewritten as each range lands, so a cut-off pull resumes from the next range.

- A tensor rank is never sent a slice. It reads its share of every layer's
  experts, which is nearly the whole file: the engine's own `--print-spans` for
  rank 1 of a DeepSeek V4.1 Q2 pair said 164 ranges, 251.61 GiB of 340.60 GiB,
  against 44 ranges and the whole 340.60 GiB for Single (2026-10-24). A slice cut for it
  saves little, and it leaves the machine holding a file that is neither a
  whole copy nor a slice its own stage can use: sent one on 2026-10-24, the
  MacBook Pro could not lead the next launch and answered `This machine holds only part of <id>.`
  while the Studio held the whole file. A tensor worker is sent the whole file,
  as a machine asked to lead is, unless its disk cannot hold it (its own
  `/supervisor` answer's `diskFreeBytes` short of the file): then its share is
  the only copy it can take, and it is sent its slice, the leader's log saying so
  (`cannot hold the whole of <id>: its tensor share is sent as a slice`).
  glm53-full-q2's whole 211 GB had filled the MacBook Pro's disk, where its rank's
  weights in the planner's split are 86.4 GB (2026-10-27).
- The ranges stay after the run. The next split fetches only what it lacks
  (`slices: <file>: this launch reads N ranges; M of them (X GiB) are not here`).
  A pending companion launch pins its ranges until its engine takes over;
  an expansion of that file waits before taking the transfer slot. Unrelated
  transfers may continue but cannot evict those ranges. An expansion that
  cannot preserve the running slice or fit on disk is refused.
  A rank waiting for another expansion rechecks its own coverage afterward
  and may request its missing ranges once, within the original retry window.
- A launch whose ranges a slice here lacks is answered `404` naming the layers
  (`This machine's part of <id> is missing layers 6, 7.`), the
  answer a sender reads as "send the missing layers", and it sends only what is
  missing. A resident partial-layer pipeline coordinator (`role: "coordinator"`,
  not tensor-parallel, partial `--layers`, not SSD-streaming) can lead directly
  from a slice (including unioning spans across any local extra stages on the
  same machine), and when a remote pipeline worker in an N >= 3 cluster needs a
  slice that the sliced leader cannot export, the leader directs the worker to
  pull its slice from a whole-file holder peer via `/models/file/meta`. Single,
  Co-Prefill leader, Tensor leader, full-range `0:output` coordinator, and
  SSD-streaming placements still refuse a slice (`This machine holds only part
  of <id>.`, carrying `wholeMain: true`), and a launch routed through the holder
  sends the whole file (`cluster_launch_send`), which replaces the slice and its
  list.
- APFS writes out a hole under about 16 MiB between two written ranges
  (measured 2026-10-17: a 15 MiB hole allocated 15.9 MB, a 17 MiB one 229 KB), so what
  the disk holds is the ranges plus any such gap; a model's gaps are layers
  and expert windows, far larger. A file under 64 MiB is sent whole: a slice
  of it would save nothing.
- An effective SSD-streaming placement requests the whole model (`wholeMain`)
  instead of asking the engine for resident ranges. DeepSeek V4.1 non-tensor
  stages run resident and can still use a slice. Older engines or sources
  that cannot print spans or serve bounded ranges fall back to the whole file
  when it can safely replace the sparse copy. A span probe has 60 s.
- A machine holding a slice hands none of it on (`/models/file` answers `404`):
  its holes would reach the machine asking as zeros.
- A slice is not the model on disk, so both the registry row (`onDisk: false`,
  `sliced: true`) and `GET /registry/here` exclude slices. Peers therefore never
  list a sliced machine in `holders`, and the plan routes launches through a
  whole-file holder (`weightsSender`), which sends either the missing slice
  ranges (for a resident pipeline leader) or the whole file (for whole-file
  leader modes, replacing the slice and clearing its list).
- When any model pull (slice or whole-file) needs disk space, the layers used
  longest ago of unpinned slices here are given back first (`F_PUNCHHOLE`, on
  4 KiB block boundaries, fcntl(2); measured on APFS before slices were written:
  a sparse file of 500 GiB allocates nothing, an mmap across a hole reads zeros,
  and a punch off the block boundaries is `EINVAL`) down to the free-disk floor,
  never touching ranges the pull needs, a running model's slice, or user whole
  files; a slice left with only its header goes, with its list.
- The engine checks the list itself: started on a copy whose `<file>.slice`
  lacks any range it reads, it exits naming the layers, because a hole reads
  as zeros, not as a fault (`docs/ENGINE.md`).
- A streamed launch reads every routed expert from disk, so it is sent the
  whole file: the engine refuses `--print-spans` and a slice under
  `--ssd-streaming`.
- `GET /models/slices` lists them, one row a model: `modelId`, `model`, `layers`
  (the engine's `--layers` form, `token,0:13,20:output`), `bytes` (what the disk
  holds), `modifiedAt` (the layer used longest ago), `inUse` and, while in use,
  `inUseLayers`. `DELETE /models/slices?model=<file>[&layers=0:3,output]` gives
  the layers back, or the whole slice: `404` for no slice, `409` while it is in
  use, `400` for a name outside the models folder.
- Removing a model with its file on the leader (`DELETE /models/<id>?file=`)
  asks every machine it knows to give back its slice of that file.

**A transfer says how far it has got, while it is getting there.** `haveBytes`
and `totalBytes` move as the bytes land — they were the transfer's own locals
until it ended, so fifty gigabytes read `0 of 0` for the whole of it —
`bytesPerSecond` is this machine's measurement of that counter over the last two
seconds (null until a window has passed, and once the transfer ends), and `step`
and `steps` are the file's place in the package the sender numbered (`3` of `3`
for the weights after a projector and a draft; null when it was sent on its own).
The same object is `pull` on `/supervisor`, which is the body every peer probe
carries: the machine that sent the model sees the one taking it, on the console
the operator is watching, instead of a `pull: null` the probe wrote for everyone.

**Two machines talk over the fastest connection between them, whatever they
say.** A probe, a registry sync, a launch, a model file, the engine's control
channel: one rule for all of it (`peer_route_choose`). Every IPv4 address a peer
advertises in its own `/supervisor` (`host.interfaces`) is paired with each
interface here on the same subnet, a pair is rated by the slower of its two ends
(`speedBps` there, the same figure here), and the fastest pair that accepts a
connection held to its interface (`IP_BOUND_IF`) is the route. Equal rates go to
the pair both of whose ends gave one. The address the peer was found at is a
candidate too, so the route is never worse than talking to it there. An address
this machine also holds (two Macs give their VM bridges the same one) is not the
peer's. The probe chooses again every 30 seconds and publishes the result as
`route` (`addr`, `via`, `rttMs`) and the pair's `cables` (`via`, this machine's
Thunderbolt port; `addr`, the peer's Thunderbolt address the kernel's host route
reaches out of it — one entry per cable, `docs/TOPOLOGY.md`) in `/peers`, the
cables forwarded in `/peers/links` too — `rttMs` a connection opened on
`via` at every probe, the round trip a link is drawn with, since the probe's
own GET goes to the address the peer's name resolved to, which on a laptop is
its Wi-Fi; every request to a peer by any of its names
or addresses goes that way (`connect_on`) and falls back to the address asked
for when the route does not answer. A launch tells a worker to dial this
machine's end of the route first — a tensor worker too: its gates may ride RDMA,
but every decode token's eval frame goes over the control connection, and a
Qwen3.8 pair ran 37.9 t/s with it on Wi-Fi and 50–51 t/s on the Thunderbolt bridge (2026-10-09).
bridge. The rate a route is ranked by (the kernel's or the driver's figure for
the slower end) is a ranking, not a speed anything measured.

Two of the rule's parts are measurements. The tie goes to the pair both ends rated because a Studio's second address on the same Thunderbolt cable reports no
rate at all, so its pair took this end's 80 Gb/s and tied the bridge beside it;
measured on the pair (2026-10-09), it moved 22 MB/s to the bridge's 5.8 GB/s. And a Thunderbolt address
is on every Thunderbolt port's subnet (169.254/16 on each), so it pairs with
each port at the same rate, though only one port is its cable: bound to another,
the bytes cross from one cable to the other (the pair, 2026-10-17, 1 GiB bounded
reads under `IP_BOUND_IF`: one port to the address on the other port's cable 70.6 MB/s against 6,400 MB/s out of that port, and the reverse 237.6 against 6,184), and a
worker's slice crawled at 52-65 MB/s that way. So the kernel's resolved host
entry names the port (the cables table's rule, `peer_cables_refresh`), a pair
that contradicts it is not tried, and an address not resolved yet is poked and
keeps every pairing until it is.

Why it is one rule: each path used to choose for itself. A pull tried the
sender's cable addresses out of this machine's interfaces in the order the
system lists them, and a MacBook Pro's one Thunderbolt cable to a Studio carried
a Thunderbolt Bridge (`en1`, 5.9 GB/s measured) and an "Ethernet Adapter" (`en3`,
4–38 MB/s): `en3` came first and a 186 GB model started across at 6 MB/s (2026-10-09). A cable
is not fast because it is a cable — that adapter is slower than Wi-Fi — so cables
and networks are ranked together. And the pull named the Studio by its wired
address while the Studio's record was keyed by its name, so a peer is recognised
by any address it advertises.

**A pipeline's stages are timed, and the split follows them.** A pipeline
leader's engine prints each stage's own eval a layer every 64 one-row
decode or verify spans (`ds4: pipeline stages: layers 0:53 0.6120 ms a layer, layers
54:output 1.1830 ms a layer, 64 spans of 3.1 rows`, one figure a stage). The
leader's supervisor matches each figure to the machine whose stage starts at
that layer -- its own at layer 0, each worker's from the launch body -- keeps
the last per model and machine in `stage-rates.ini` beside the registry, and
serves them on the model's `/models` entry as `"stageRates":{"<node>":ms}`
and, every model it led, in `/supervisor` as `"stageRates":{"<model>":{"<node>":ms}}`,
so a console on any machine of the plan reads the leader's figures. The
console's split reads them (`docs/CONSOLE.md`): it puts more of a model on the
machine whose layers cost less where every stage still fits, for the families
the decode overlap does not reach (the full GLM-5.3 as a pipeline on the pair ran 28.74 t/s at 0:65, 2026-10-19,
against 27.48 at the memory-balanced 0:53).

**A tensor run splits its experts by what each machine measured.** Every
rank's engine says, at bind, its share of the routed experts, what one expert
costs in bytes a layer and how fast it reads its own experts (a read of them on
its GPU); every 64 passes its gate thread sends its GPU time per token between
gates as a `balance` event. The supervisor keeps the last of those per model
in `tp-balance.ini` beside the registry and publishes them as `tpBalance` in
`/supervisor`. Before a tensor launch the leader asks each worker's supervisor for
its own, models each machine's time per token as `F + C·k` — the work it repeats
whole, plus its `C` experts at `k` each; `k` from two of its runs at different
shares when there are two, from its read speed otherwise — and solves for the
shares that make every machine's time equal, capped by what each machine's
memory budget holds (`tp_balance_solve`). Every rank is given that one table on
its command line (`--tp-expert-shares`), and the hello refuses a pair that
disagrees. A machine that has not run the model yet has nothing measured, so the
run is even and is the measurement — unless a machine cannot hold an even
share: then the split is as even as each machine's memory allows, the expert
count and the experts' bytes read from the file (`expert_count`, the expert
tensors' spans), and the smaller machine holds what fits. A Mac mini with 24 GB
was otherwise handed 96 of GLM-5.3 Flash's 288 experts (2026-10-11). One rule caps both
splits: a machine's ceiling (its memory, or its GPU budget where that is less),
less 8%, less the cache and buffers, less what every rank maps whole
(`tp_room_bytes`). The cache and buffers are the engine's own plan for the
model (`memory: KV … + buffers …`, kept per model with its context from a run
that held every layer, published as `planBytes`/`planCtx`/`planKvBytes`), its
cache scaled up to the launch's context and its buffers as planned, and 8 GiB
where no machine of the world has one: a flat 8 GiB was 11.6 GiB short for
Qwen3.8 at 262,144 tokens (2026-10-11). Only the cache grows with the context (GLM-5.3
Flash's plan, 2026-10-26: KV 0.18 + buffers 5.74 GiB at 16,384 tokens, KV 2.92 + buffers 5.93 at
262,144); scaled whole, a plan kept at 16,384 asked 94.7 GiB of a launch at
262,144, where the engine planned 8.85, and refused the pair. A plan kept before
its cache's part was is taken as it is, unscaled. A machine that cannot hold one expert
beside that, or a world that cannot hold them all between them, gets no split:
the launch is refused with 409 and the plan's sentence (`Tensor needs 4.2 GiB on
Mac mini. Mac mini can hold 3.0 GiB.`), and a streamed run, which is not sized
by this count, is not. A split the launch body names (`tpShares`) is held to the
same rooms: a rank given more experts than its room holds beside what every rank
maps whole is refused the same way, in the same sentence, and the leader's log
says `tensor: the launch names the split …`. A named split went through
unchecked, and one wired a 128 GB machine past its GPU limit (2026-10-20); two ranks
on one machine split that machine's room, as the plan's own do. The leader says which in its log (`tensor: experts split
… by measured balance`, `… by what each machine's memory holds`, or `… has no
measured run …`). `GET /tensor/shares?model=<id>&ranks=self,host:port,…`
answers the same question without launching, for the console's plan, with the
refusal's figures as `short` when nothing fits. `/instance` carries the run's
own share as `tpExperts`. A machine asked about a model whose weights another
machine holds sizes it from that holder's header (its expert count and bytes,
read from the holder's registry answer): it used to size from its own file
alone, so the MacBook Pro without the full GLM-5.3 Q2 file gave no table, split
it evenly and refused a launch the Studio's plan fits (2026-10-27).

A machine's figure is a sample, not a constant, so the measured split moves
little on one. Decode's experts are solved on the FFN halves and damped halfway
from the split the record ran at. While the slowest and the fastest rank's FFN
halves are within 12% of their mean, the split the record ran at is kept, and
the leader says so (`tensor: the experts keep the last run's split: the
machines' FFN halves are within 12% of their mean`). Past that they move at
most a sixty-fourth of the experts a machine a launch, four at least (`tensor:
the experts moved at most 6 a machine from the last run's split`). One machine
at one split reads differently from launch to launch by more than the gap the
solve would close, and a rule that takes each reading as exact walks between
splits it cannot tell apart: on the V4.1 Q2 pair (2026-11-09) the MacBook Pro's
FFN half at 106 of 384 experts read 9,115 and then 11,086 µs a token, 21.6%
apart at one split, while the two machines' halves stood 9-13% apart; moved a
sixteenth a launch, the split went 278,106, 254,130, 278,106, 302,82 over three
launches.

**A tensor run's split can move inside the run, and the planner starts the
next launch where it ended.** A model's `tp_follow` (`tpFollow`; `on` or `off`,
off when empty) turns it on. With it on, every rank of a tensor launch whose
split the planner chose is started with `DS4_TP_PREFILL_FOLLOW=1` and
`DS4_TP_DECODE_FOLLOW=1` (`engine_launch_environment`; the leader tells each
worker's supervisor `tpFollow` in the launch it sends, because the engine's
hello refuses ranks that disagree). A launch whose body names any of its tables
(`tpShares`, `tpDenseShares`, `tpPrefillShares`, `tpPrefillDenseShares`,
`tpPrefillRowsShares`) never gets them, whatever the setting, and the leader
says so (`tensor: the launch names its split, so that stays the split`): a
pinned split is the split a score or a gate was taken at. The measured cause
is in `ds4/docs/DISTRIBUTED.md`: on 2026-11-09 one pinned ds41f-q2 pair read
27.22 ms a decode step and 30.03 seven minutes later, and prefilled 2,868 t/s
and then 1,940, because the MacBook Pro had slowed.

**The leader of a tensor run decodes alone unless this split measured faster
decoding by rank.** A model's `tp_decode_leader` (`tpDecodeLeader`; `on` or
`off`) asks for it or refuses it. Empty, the planner decides
(`tp_decode_leader_wanted`): the leader decodes alone unless a stored
benchmark of a tensor run over these same machines that decoded by rank
(`decodeLeader` false in its summary) beat a Single benchmark of the leader
alone on decode, the mean over the prompt sizes both measured
(`planner_decode_faster`, the comparison `auto` makes between Single and
Tensor); then the log says `tensor: every machine decodes ID: a stored
benchmark of this split decoding by rank beat the leader alone on decode`.
With no such pair of benchmarks the leader decodes alone. A benchmark keeps
whether its run decoded on the leader: the engine says so at load (`ds4: a
tensor world's decode and its short prefills run on the leader alone`), the
supervisor answers it as `decodeLeader` on `/instance`, and the benchmark
reads the leader's `/instance` once the run is ready. When decode on the
leader is on, every rank of a tensor launch whose split the planner chose is started with
`DS4_TP_DECODE_LEADER=1` and `DS4_TP_PREFILL_DROP=1`
(`engine_launch_environment`), the leader telling each worker's supervisor
`tpDecodeLeader` in the launch it sends, as `tpFollow` is sent: the ranks
share a prompt's prefill, the leader decodes, and the leader finishes a prompt
alone when a chunk by rank takes twice its own time (`ds4/docs/DISTRIBUTED.md`).
A leader can only run alone with every expert mapped, so the planner gives the
leader the window `0+N` when its room holds them all (the windows, below; a
model that does not also follow gets no bands on the other ranks) and the plan
charges it every expert. Where its room does not hold them the switches are
not passed and the log says `tensor: every machine decodes ID: this machine's
memory does not hold every expert, so it cannot decode alone`. The same holds
for a family whose engine has no decode on one machine
(`tp_arch_decodes_on_leader`: V4.1, GLM-5.3, Qwen3.8, HY4-Flash, Muse Spark and DeepSeek V4 have it), and a launch that
names its split keeps every machine decoding, with a line of its own.

**A Qwen3.8 tensor run keeps each machine's rows of a prompt home where every
machine holds every expert with room to spare.** A model's `tp_rows_home`
(`tpRowsHome`; `on` or `off`) asks for it or refuses it. Empty, the planner
decides (`tp_rows_home_plan`): for a family whose engine runs every expert for a
rank's own rows (`tp_arch_keeps_rows_home`: Qwen3.8, `qwen4exp`), every machine
of the split must keep 16 GiB of its room free with every expert mapped
(`TP_ROWS_HOME_SPARE_BYTES`); the least such figure decides, and the log says it
and on which machine either way (`tensor: ID keeps each machine's rows of a
prompt on that machine, ...` or `tensor: ID sends a prompt's rows to the
machines that hold their experts: MACHINE keeps N GiB with every expert mapped,
under the 16 GiB keeping its own rows needs`). With it every rank of a launch
whose split the planner chose is started with `DS4_TP_PREFILL_ROWS_HOME=1`, the
leader telling each worker's supervisor `tpRowsHome`; each rank's window is
`0+N`, the plan charges every rank every expert, and Qwen3.8's prefill table
that gives the leader every expert (below) is not made, since no rows go to an
owner. `/tensor/shares` answers `rowsHome` for such a family. The margin is
16 GiB of a machine's room kept free with every expert mapped; where a
machine would keep less than that free, its rows cross to the experts' owners as
before. A launch that names its split keeps that split, with a line of its own.

*The windows.* An engine can only move an expert onto a rank that mapped it at
launch. Without the setting a rank maps the union of its decode and prefill
ranges, as before. With it, for a family whose engine moves experts -- V4.1,
GLM-5.3, Qwen3.8 and DeepSeek V4 (`deepseek41`, `glm5-next`, `qwen4exp`,
`deepseek4`; `tp_arch_moves_experts`, the families
that set `tp.decode_follow_experts` in the engine) -- the planner gives every
rank its window as an item of the plan (`tp_windows_plan`). A family that
decodes on the leader but does not move experts (Muse Spark) is planned windows
only when decode on the leader is asked, with no bands, so its leader maps every
expert. Any other family
is started with the same two switches, and its engine says why it keeps the
launch's expert split; nothing would use a wider window there, so it is
planned none, maps the union as before and is charged the union. A family
that gets windows gives every rank the whole list
(`--tp-expert-windows 0+384,257+127`, first+count in rank order; `tpWindows`
in the launch a worker is sent): the leader maps every expert when its room
holds them all, so it can take a slowed worker's whole share, and as many from
the front as its room holds otherwise; a worker maps its two ranges and a band
beside them, an eighth of the experts toward each neighbour (`TP_WINDOW_BAND_DIV`),
cut to what its room holds past its ranges and shared between the two sides in
proportion when it is short. The room is the same count that caps a share
(`capx`: the ceiling less 8%, less the plan's cache and buffers, and less
what every rank maps whole). A world with no measured
run splits evenly and is given windows around the even shares. `/tensor/shares`
answers them as `windows` (counts), `windowStarts` and `experts`, and the plan
charges each machine its window, not its share (`tensor_node_bytes` in
planner.c): a leader that maps all 384 experts is drawn holding all 384
experts' bytes while its share reads 257.

*The events.* Each machine's engine sends what its ranks measured as `balance`
events on its status channel (`docs/ENGINE.md`): the bind (`shape: "holds"`,
with the window as `first`+`count`), a decode move (`shape: "move"`), the
windowed decode figure (`shape: "window"`), a prefill plan change
(`shape: "plan"`) and a prompt's own table (`shape: "prefillRows"`). Tables are
`first+count` a rank, in rank order.
`/instance` and `/supervisor` carry the split in force as `tpSplit`: this
rank's experts, heads, prefill experts and rows weight, its window, both
epochs, and how many times the split moved in this run (`decodeMoves`,
`prefillMoves`, `moves`); `tpExperts` is the count in force, not the launch's.

*The channel.* Beside those lines, every launch gets a socketpair on fd 3
(`DS4_STATUS_FD`; `DS4_ENGINE_STATUS=0` turns it off), and the engine reports
its own state there as length-framed JSON: its kind, one state value from the
kind's table, the peers it knows, a `work` counter, the rows and tokens it has
done, and a failure's code beside its sentence. `/instance` carries the latest
as `engine` (`kind`, `state`, `work`, `prefillRows`, `decodeTokens`, `dropped`,
`seconds` since the last event, and `failed` when one came), and `seconds`
growing is the engine being quiet. A reader that restarts asks for a snapshot
rather than depending on having seen every event.

The same channel carries a request's record: one `request` event when it opens
and one when it closes, the closing one with the id the request was asked with,
the prompt's tokens, the first token's time, the prefill and decode rates,
drafts, the batch path, the helper's share, the speculative prefill's scope and
the disk rows waited. Those are the figures `/requests` holds and
`/requests/<id>` serves, matched to the open event by its id; the open event
takes the next client and agent waiting for a record. An engine that speaks no
channel gives no record: nothing is read from its lines. A client that sends
`X-Jucee-Timings: 1` gets the record back as `timings` in the answer. What the run is doing while a request is open —
its `work`, the rows it has prefilled and the tokens it has decoded — comes from
the channel's progress, not from a line.

The channel's word decides: a worker, rank or helper is ready when its engine
says `serving` or `seated`, a coordinator when it says `serving`, a stop is
waited for on `stopping`, and a leader carrying on alone is `serving_alone`.
A child that speaks no channel stays where it is, and every disagreement
between the run and the engine's own state is logged.

*What is kept.* A figure is kept only with the tables it was measured at. The
engine prints the windowed line whether or not it follows (epoch 0 then), and a
table a run does not have as `-` (`heads -` for a family with no head cut,
`experts -` when the experts are not ranged): a `-` is no table, the rank's
launch range stays the one in force, and the other table on the line is still
read. In a run that follows -- the
launch said so, or a move or a line past epoch 0 has been seen -- a windowed
decode figure (32 passes or more) is kept at the experts and heads its line
names, and the engine's lifetime `balance:` line, a mean over the process's
life, is kept only until the first move or the first windowed line. A run that
does not follow keeps the lifetime line as it always did and ignores the
windowed one. A prompt's rows line is kept
only when the prefill plan stood still through the prompt (no plan-change line
and the same epoch as the prompt before); a prompt the plan moved in gives the
end state and no figure. Beside the measured point the record keeps where the
run ended (`end_share`, `end_dense_frac`, `end_pf_share`, `end_rows_frac`,
`end_world` in `tp-balance.ini`; `endShare` and the rest in `tpBalance`). The
first passes and the first chunk stay out as before: a lifetime line under 64
tokens, a window under 32 passes and a prompt under 2,048 rows are not kept,
and the engine's plan ignores a prompt's first chunk.
A run whose launch named its split is not kept at all. The leader marks the
run (`tpNamed` in the launch it sends each other rank, as `tpFollow` is sent)
and a machine of it says once `tensor: this run's split is the one its
launch named; what it measures is not kept as the planner's balance`. A
machine whose own ranks share a GPU, or of a run in which another machine
seats more than one rank (the leader reads that in its plan, a worker is
told), has said that instead. The run's bind and its
memory plan are still read, as they are for ranks that share a GPU. What a
run keeps is settled when its launch takes the machine: a launch refused
because a benchmark or a model is running changes nothing for the run that is
up, where it once rewrote that run's rules from its own body. A named
split is a caller's choice, an experiment, a score or a gate,
and the record is where the next plan starts: after launches that named
prefill experts 200,184, six launches of ds41f-q2 that named nothing got
212,172, 224,160, 236,148, 248,136, 328,56 and 331,53 where the balanced
split was near 331,53, and at 224,160 the pair prefilled a 128K prompt at
2,227 t/s against the leader alone's 2,722 (2026-11-09, two machines).

*The next launch.* The solve fits each machine's cost from its measured point
and steps from its end state: the 12% dead band keeps the split the run ended
on, the damped half-step and the bound of a sixty-fourth (decode) or a
thirty-second (prefill experts) are taken from it, the rows table averages
toward its fit from the rows weight the run ended on, and the heads' blocks
start from the heads it ended on. The one-block exploration step of the dense
table is skipped when the run ended on other heads than it measured, since the
figure that would justify it belongs to another table. The leader says when
the two differ (`tensor: the split steps from where the last run ended, not
from where it was launched (…)`). Every rule holds for two ranks up to eight:
the tables, the windows and the lines are per rank.

The file keeps 32 models. Full, a new model's run makes room by forgetting a
model the registry no longer lists (an experiment's copy, removed with its
row), and failing that the oldest; the log says which (`tensor: the kept
balance holds 32 models; ... make room by forgetting ...`). A full table once
dropped every new model's runs without a word, so GLM-5.3 Flash Q4 was split
evenly on the pair launch after launch, its prefill 2.5 times the Studio
alone's (2026-10-17).

Measured means measured by the halves: each rank's attention and FFN time
between the two gates that part a layer. A record from before the engine
reported them holds a pass's total only, in units the model no longer matches
(passes now count a drafted cycle's verify block, and the expert cost from read
speed is per token); solved on such a record (2026-10-12) the GLM-5.3 pair went 181,107 and
ran 36.2 t/s against 47.8 at 287,1, so it counts as unmeasured and the run
measures the halves. An attention half of 0 beside a measured FFN half is a
model that gates only its FFN (Qwen3.8 without its attention splits): the whole
pass is that half, and it is measured — read as missing, Qwen3.8 stayed
unmeasured after every run and ran even for good — and with no attention there
is no dense table to give. Each half costs its slower rank, so a split even over
the pass can leave both halves lopsided, opposite ways (GLM-5.3 on the pair at
287,1, 2026-10-11: the MacBook Pro 117 µs slower in attention, the Studio 266 µs slower in
FFN). So the dense table, which cuts the attention heads, goes by each machine's
speed at attention, and the experts are solved on the FFN half alone; through
the app the halves balanced by hand (2:1, 192,96) ran 8-10% faster than 287,1 (2026-10-12).

A record is read as long as it is: a 512-byte buffer once read a peer's whole
record as absent when a new field (`attnBlock`) took DeepSeek V4's past it, and
the leader split V4 evenly, 32 heads and 128 experts a machine, "MacBook Pro has
no measured run" (2026-10-14).

The feed counted decode alone until 2026-10-12, and prefill's balance is
another: the work both machines repeat per row costs the slower machine
several times what it costs the faster (GLM-5.3 at 9k on the pair, 2026-10-12: 126 ms a
layer against 32), so prefill wants the faster machine's share above
decode's, and decode was flat across that range (DeepSeek V4, the same day: 73.6 against 73.7
t/s at 181,75 and 200,56; prefill 1,085 against 1,233). So the gate thread
also says, during prefill, each rank's GPU time per row and layer before a
chunk's gates by the phase the gate ends (`ds4-tp: balance prefill:` lines,
every 94 attention gates), kept as `pf_*` beside the decode figures and
published as `pf*`; the solve water-fills a second split from them — the
attention phase as the work repeated per row, the FFN phase per expert, from
two runs whose shares differ by at least a thirty-second of the experts when
there are two, damped halfway from the share prefill ran at as decode's is, and
moved at most a thirty-second of the experts (four at least) a launch, which
the leader says (`tensor: a prompt's prefill moved its experts at most 12 a
machine from the last run's split`): a slope from two noisy runs once swung
V4.1's split 135, 60, 144, 108 of 384 to the MacBook Pro over four launches
(2026-11-08), each computing in its own order, and at a sixteenth a launch the
rows form's experts walked 302,82, 323,61, 338,46, 359,25 over three launches
while the layer went from 132.0 to 146.1 ms and every prompt length slowed
(2026-11-09) —
and gives it to a prompt's prefill as a
table of its own (`--tp-prefill-expert-shares`, the same on every rank),
saying so (`tensor: a prompt's prefill splits them 240,48 by each machine's
prefill cost (…)`); decode keeps the split balanced for decode. It once took
the prefill split for both phases whenever decode's time at it was within 3%
of decode's own, and for GLM-5.3 it never was, so prefill paid: the pair
prefilled 12.5k tokens at 582–618 t/s at decode's 186,102 and 889–908 at
240,48 (2026-10-13). Each rank maps the union of its decode and prefill
ranges, so the table is given only where every rank's union fits its memory,
and not at all when it is decode's. The engine's bind line names the range a
prompt's prefill holds (`; a prompt's prefill holds experts 0+240`), and the
prefill figures that follow are kept against that share. `/tensor/shares`
answers it as `prefillShares`. A GLM file's prefill also gets a dense
table of its own (`--tp-prefill-dense-shares`) in its experts' proportions:
the engine cuts the splits that keep no state between tokens by it (the
full-attention layers' query heads, the leading dense rows, the shared
expert), and on the pair 54,10 for prefill took the 12.5k-token prompt from
15.2 s to 12.3 s at prefill's experts 240,48 (2026-10-13). A
DeepSeek V4.1 file's prefill gets one for its query heads alone, the only
part of its layer the table cuts: each machine's heads in inverse proportion
to what one head of its prefill attention cost, on whole groups of eight,
every rank at least one. Its engine says at bind the heads a prompt's prefill
takes (`; its prefill attention takes heads 0+48`), and the record keeps the
prefill figures at that fraction (`pf_dense_frac`, published as
`pfDenseFrac`); the leader says the cut and each machine's cost a head ("a
prompt's prefill cuts V4.1's query heads 48,16 by what one head of each
machine's prefill attention cost"). On the pair the figures at decode's 40,24
gave 48,16, which prefilled 8K at 1,019 / 996 t/s against 848 / 863 and
32K at 1,298 / 1,260 against 1,094 / 1,163, V4.1's large set scoring the
same (2026-10-25: the pinned pair at experts 249,135, where at 40,24 the
Studio's attention ran 21.9 µs a row a layer and the MacBook Pro's 30.9, and at
48,16 the two met at 24.0 and 23.5; the large set scored 0.44031 against 0.44206, paired
standard error 0.20%). A
DeepSeek V4 or Qwen file gets none: V4 splits its prompt attention by rows,
Qwen3.8 its prefill by its rows table. GLM-5.3's KDA heads are the split that does
keep state (each rank holds its heads' recurrent state), so the engine cuts
them by decode's table in both phases, and where the KDA split runs -- a
pair, the model's `tp_kda_split` not `0` -- decode's table takes prefill's:
at experts 188,100 the heads at decode's 40,24 prefilled the ~11k-token
prompt at ~780 t/s and at prefill's 46,18 at 1,026-1,100, decode within noise
either way (2026-10-14). The leader says so ("the dense table
takes prefill's"). A launch whose body names the split
(`tpShares`) runs every phase at it unless it names `tpPrefillShares` (and
`tpPrefillDenseShares`, `tpPrefillRowsShares`) too.

A prompt cut by rows (V4.1's default form, GLM-5.3's and Qwen3.8's rows
split) is sized from its own figures. Each rank runs its share of a chunk's
rows through the whole layer and the experts are split by owner, so a layer
has two barriers: the all-gather of the experts' input rows and the
partials' return. At each prompt's end each rank says what came before its
hand-off gates, its per-row stages up to the input gate and its experts over
the other ranks' rows up to the partial gate, each a layer over the layers it
had part of the rows, with the waits at both gates and the floors its family
keeps for the tail rank and for every rank (`ds4-tp: balance prefill by rows:
rank 0 of 2 runs 4235 of 6604 rows, the tail at least 128, every rank at least
0; before the hand-offs 29.2 ms, per-row stages 33.8 ms, experts 21.4 ms a
layer; ... (80 layers)`), kept as `rows_*` with the layers the line covered
(`rows_layers`: a longer prompt has more chunks, so more layers) and published
as `rows*`. The last line of the run before is kept beside them only when it
is comparable: the chunk within a tenth of the same size, and as many layers
within a doubling (the same whole power of two). A long prompt's layer costs
more than a short one's at the same rows, so a line of another prompt length
is not a second point of the same line: read against a 32K line, a 128K line
gave the MacBook Pro a cost a row four times too steep (2026-11-09). The rule
applies only to a launch that will cut its
prompts by rows: the engine's bind line names the family's switch and its
default (`; a prompt's prefill runs by rows with DS4_GLM_TP_ROW_SPLIT on (off
by default)`, kept as `rows_switch` on this machine), and the leader reads that
switch in the entry's environment before the launch, its settings and
`extraEnv`, so a launch that flips the form is sized for the form it will run.
GLM-5.3 cuts by rows only when asked, and its halves given the rows rule's
experts prefilled 8K at 1,456 / 1,450 t/s against 2,343 / 2,367 at the old
table (2026-11-09). A layer costs
the slower rank's per-row stages plus the slower rank's experts, so the
planner balances the two apart. The rows
table (`--tp-prefill-rows-shares`, 64ths, at least 4 a rank) water-fills each
rank's time before the input gate as a fixed part and a cost a row: from two
comparable lines whose rows differ by at least eight sixty-fourths, the line
through them where its slope is between half and twice the one-line slope;
otherwise from one line,
the per-row stages a row with the time before the hand-offs fixed, since on
the V4.1 pair that part stayed 30-34 ms a layer on the MacBook Pro whatever
its rows or experts (2026-11-09). A worker's line is a noisy sample, and a
line through two points a sixty-fourth apart multiplies the noise by
sixty-four: the MacBook Pro's stages for the same rows read 24.8 and then
61.6 ms a layer inside one Benchmark, and fits from such moves took the rows
42,22, 49,15, 48,16, 51,13 over three launches (2026-11-09). Every rank is held at its family's floor for
every rank and the rank with the most rows at the tail floor, taken from the
rank with the most rows above its own; a table that cannot hold them is not
given. Muse Spark's floor for every rank is 544 rows, the row count above which
the core matmul sums K in one pass on all its projections, so a chunk by rows
gives the whole chunk's bits. The prefill expert table water-fills the experts' time
as a cost an expert per row of the other ranks, at the rows the new table
gives them: the cost from two comparable lines whose experts differ by at
least a sixteenth of them, where the line through them is between half and
twice the one-line cost, and from one line otherwise. Both are damped halfway
from where the run was, the experts moved
at most a thirty-second a launch. The leader says both ("a prompt's prefill cuts
its rows 43,21 by each machine's per-row stages (...)", "a prompt's prefill
splits them 318,66 by each machine's experts time over the other machines'
rows (...)"); `/tensor/shares` answers the rows table as `prefillRowsShares`.
On the V4.1 Q2 pair at a 32K prompt (2026-11-09) moving prefill's experts
from 276,108 to 318,66 took the layer from about 115 ms to about 94: the
MacBook Pro's experts over the Studio's rows fell from 37.2 to 24.9 ms and the
Studio's wait at the partial gate from 16.4 to near nothing, the rows table at
41,23 to 45,19 within noise of each other. The expert table is one for both
prefill forms, so a chunk that runs by heads takes the rows form's experts;
the heads cut of such a chunk keeps the prefill dense table. Qwen3.8 keeps its
own rule below: its rows table is its dense table, which also cuts its
decode's delta-net heads and shared expert, so it is sized from the old
per-row line and given no rows table of its own.
Qwen3.8 gets one by its own rule: when rank 0 holds three quarters of
decode's experts or more and can map every expert, a prompt's prefill runs
them all on rank 0 and the other ranks hold none (`512,0`), so they send
rank 0 their rows and get their partials back and nothing else crosses for
the experts ("a prompt's prefill runs every expert on this machine, which
holds 501 of 512 at decode; the other machines hold none and send it their
rows (512,0), the rows table 46,18"). On the pair (2026-11-03) at decode's
501,11, 444,68 and 384,128 a prompt prefilled 16-19% faster that way at the
rows table 42,22 (4,138-4,196 t/s against 3,484-3,600 at 8K and 32K), the long
fixture scoring the same (a paired shift of -0.42%, standard error 0.45%). No
wider split than 384,128 was measured, so below three quarters prefill keeps
decode's split. A pair's rows table is then 46,18: rank 0's cost a row carries
the experts over every row, which no row moves, so the table from each
machine's prefill cost a row gave it too few (36,28 and 38,26 at 3,519-3,854
t/s), and of 36,28, 42,22, 46,18 and 50,14 at 512,0 the pair prefilled fastest
at 46,18 (4,514-4,520 / 4,404-4,408 t/s at 8K / 32K, 0.93x the Studio alone).
Above two ranks the table stays each machine's prefill cost a row: no world of
three was measured. A world with no prefill
figures yet splits as before; its first pair run feeds them.

**A streamed launch is priced by what it keeps in memory, the same for every
family.** Each machine's stage is over by
`max(0, resident_non_expert(slice) + mapped_experts + stream_cache_bytes + buffers + table + sessions - room)`,
and a stage over its room refuses the plan (`Streaming from the SSD needs about …`).
A streamed launch used to be priced at 0 and never refused. The resident part is
the slice's weights less its routed experts. `stream_cache_bytes` is the engine's
own cache plan, from the header's `expertSlotBytes` (one routed expert's gate, up
and down bytes per layer, 0 for a layer missing one of them, the engine's
`streaming_layer_routed_expert_bytes`). The slot is the largest of the stage's
trunk layers for HY4 (the family's `streaming.largest_slot`) and the most common
size for the other families (`ds4_streaming_routed_expert_bytes`). Those
families map experts in layers off the slot size directly, so the plan charges
their weights in addition to the cache. The cacheable experts are the layers
that take that slot times `expertCount`: for HY4 every trunk layer with experts,
the draft layer left out. A set
`ssd_streaming_cache_experts` count is that many slots. A size (`NGB`), or the
automatic plan, is a total: the automatic plan takes 86% of the machine's
working set, 80% for GLM (`ds4_ssd_auto_cache_plan`). It is capped at 7/8 of the
working set less the run's session bytes, rounded down to whole GiB and at least
1 GiB. It keeps the resident part out, holds at least one slot, and holds at most
every cacheable expert. That total keeps two layers of experts for prefill and
fills the rest with whole slots (`ds4_engine_configure_streaming_cache_budget`).
A header with no `expertSlotBytes`, written before the field existed, is priced
only for the known session and table bytes.
A V4.1 pipeline, whose stages hold their layers resident, is priced as resident.

**An HY4-Flash tensor worker is priced at what its graph allocates.** By default
a worker serves experts only. It holds the experts' scratch, the gates' bounce
buffers and sums and both expert-input exchanges, and no caches: 151,257,088
bytes at 262,144 tokens on two ranks. Every further session it
takes costs the same again. With the model's `tp_attn_split` on, the supervisor
sets `DS4_HY4_TP_ATTN_SPLIT=1` before adding the entry's extra engine variables.
With the setting off or unset it sets `0`, and ignores that name in the
entry's extra variables. Each worker in the attention split holds the leader's
whole graph, so it is priced at the leader's sessions.
The launch reserves `DS4_HY4_KV_F32` the same way: the model's `hy4_kv_f32`
setting sets it to `1` when on and `0` when off or unset. The planner prices
that setting, so extra variables cannot change it even when they fill the
engine environment.

**A worker starts only with every file its entry names.** The weights missing is
a 404, which a leader reads as "send the package"; so is a file the entry's
travelling settings name — the draft model (`mtp_model`), a vision encoder, a
prefill drafter — missing beside weights that are there, naming that file. The
worker used to stat the weights alone and start, and the engine then exited on
the draft (`cannot open model '…DFlash2-Q8_0.gguf'`).

**A model transfer takes the fastest way at every start and resume.** The route
is chosen afresh (`pull_route`); a sender this machine does not probe still sends
`links`, its cable ends, which are rated the same way. A link this machine holds
is dropped like any other address of ours: one cable carries two links (the
Thunderbolt Bridge and the "Ethernet Adapter"), each end self-assigns an address
on each, an address is defended only on its own link, and the sender's adapter
address dialled out of this machine's bridge is this machine. Loopback is the one
exception, and pairs with a link: a sender lists only its 169.254 addresses, so
loopback there is a sender on this same machine, which is how the suite stands a
cable in. `over` is
the address the bytes come from, `via` the interface here, `viaPort` the
system's name for that port (`Thunderbolt 1`). A route that fails part way is
passed over and the next fastest takes the rest at once — when there is a next
one that answers. With none, the transfer is what it was before routes: a
sender that never answered fails in one connect's time, one that answers twice
and moves nothing is given up on, and one that stops part way is waited out
and asked for the rest. A route that comes up faster while the file is
moving — a cable plugged in — is taken: the probe says so, the transfer stops
where it is (`fetch_to_file` returns -10) and resumes over it. This is TCP over
the cable, not RDMA: RDMA is the engine's, for the tensor-parallel link while the
model runs. `tests/fastest_route_e2e.sh` checks all of it against speeds it
measures itself, one interface at a time.

**A transfer that is cut off is finished, not started again.** A Mac Studio
145 GB into a 177 GB model lost all of it when the machine sending it restarted
into an update (2026-10-07): the connection dropped, the partial was deleted, and the
relaunch sent everything from the first byte. Now:

- `/models/file` answers `Range: bytes=N-` with `206` and
  `Content-Range: bytes N-LAST/SIZE` (and `416` past the end), so a receiver can
  ask for the rest; `bytes=N-M` is answered with exactly that range, which is
  how a worker's slice is fetched.
- The receiver keeps its partial as `<file>.part`, with the size the sender
  declared written beside it in `<file>.part.total`. A resume is only a resume of
  the same file: a sender whose size is not that one, or a partial as long as
  the file, is another file, and it starts over. A sender that cannot resume
  (an older build answering `200`) sends the whole file and the whole file is
  written.
- A sender that goes away part way is waited for: the receiver asks for the rest
  every three seconds while it is still getting somewhere, and gives up after
  five minutes with no new bytes, or when a sender answers twice and moves
  nothing. `stage` reads `reconnecting` meanwhile. A transfer that never moved a
  byte fails at once, as before: there is nothing to resume.
- A partial that outlives the attempt — given up on, or the receiver itself
  restarted — is picked up by the next request for that file (`resuming <file>
  at N of SIZE bytes`). A cancel deletes it, because the operator said no.
- A file the package names that is already here — a projector, a draft, sent
  with no id — answers `200` and is not sent again. It needed an id to count as
  here, so every relaunch sent them again ahead of the model.

**A model is not just a file.** The transfer carries the *entry*: the context the
launch uses, and every setting (`vision`, speculative prefill and its draft, MTP,
dspark, prefill chunk, batched sessions, warm weights, SSD streaming), with file settings
by base name — the receiving machine has its own models directory. The files
those settings name are fetched first, one transfer at a time, because a worker
started without its draft or its projector is a machine that fails after a
hundred gigabytes have arrived. The entry the worker ends up with is the one the
sender held, so the two machines are running the same model and not two
configurations of it.

The id and the settings belong to the transfer they started, and are written with
it under the lock that decides whether it may start. A request that arrives while
one is running is refused with `409` and changes nothing: written when the request
arrived instead, a companion asked for without settings wiped the context and the
projector off the transfer in flight, and the worker was registered and launched
without them — silently, because the request that did it was the one that got the
error.

A worker is given the model, its placement, and the settings that shape what it
computes — and not the speculative families, which belong to the machine that
scores the prompt and drafts the tokens. It logs that line when it skips them.
Three a pipeline stage does take, because every stage verifies its slice of a
drafted block (`engine_command_line`): GLM's DFlash drafter, with its file;
Qwen3.8's MTP switch, its predictor riding in the main file; and V4.1's DSpark
switch on every stage, the drafter's file on the stage whose layers end at the
head alone — the coordinator among the others, though it keeps every other
speculative setting — since that stage drafts and a stage without the head
verifies without the file ("A pipeline stage without the head takes --dspark
alone", the engine).

**One launch starts the machines.** The console plans a split; the supervisor
starts this machine's half with `--role/--layers/--listen` (the engine's own
flags, verbatim) and asks every other machine in the plan server to server.

**A worker can be a Co-Prefill helper.** A workers entry with `"role": "helper"`,
its `layers` (`0:K-1`) and its `listen` starts that machine with
`--co-prefill-serve HOST:PORT:K` and this machine's engine with `--co-prefill
HELPER:PORT:K`; this machine maps the whole model and decodes alone, and the
helper runs the first K layers of each prompt chunk (`ds4/docs/DISTRIBUTED.md`,
Co-Prefill). The helper's slice stops with the run; a lost helper leaves the
leader running every layer. A helper is a slice of the leader's run as a pipeline
worker is: it answers no request itself (a request naming the blend on its
machine goes to the machine that leads), the idle clock does not unload it, and
it is not remembered as the launch its machine led. The planner offers Co-Prefill
(`helper` in the plan and the body) as a fourth strategy when two machines are
shared, and it uses only those two. K is sized from what was measured, in this
order: the latest finished
Co-Prefill benchmark of the selected model on these two machines, whose rows keep
the engine's co-prefill line (`helper`: each side's milliseconds a chunk and its
layer count), giving each machine's time a layer and K* = L * t_leader / (t_helper
+ t_leader); else the latest finished Single benchmark on each machine, prefill
tokens a second averaged over the prompt sizes both measured, K* = L * r_helper /
(r_helper + r_leader); else no rate at all, and K is half the layers, or the most the helper's
room holds when that is fewer, said as such. A machine too small to run the model alone never has a
Single rate (the MacBook Pro cannot hold V4.1: `V4.1 needs 164.44 GiB before the
expert cache; safe budget 120.00 GiB`, 2026-11-11), so its first Co-Prefill
benchmark is the measurement. K* is rounded to a layer (Qwen3.8, GLM-5.3 Flash
and Muse Spark cut anywhere; DeepSeek V4.1 Flash at any layer from 2 to 20,
balanced over its 20 encoder layers with one more on the main machine for the
decoder pass it runs after each pass's last piece), and when it does not fit the helper's room the largest K under it
that fits is taken. A model with no hand-back (V4) is refused in plain words:
`Co-Prefill works only with DeepSeek V4.1 Flash, Qwen3.8, GLM-5.3 Flash, Muse
Spark and HY4-Flash.` The console offers Co-Prefill as the
fourth segment, and picking a model starts on it when the pair's latest
Co-Prefill benchmark measured faster prefill than the leader's latest Single
benchmark (Tensor measured faster still wins first).

**A peer is reached at the address discovery last saw it answer on.** That is the
one address this machine has a route to, and both Macs on a desk own
`192.168.139.3` — macOS synthesizes a bridge per sharing interface and hands each
one an address out of the same little pool — so an address that came from
anywhere else, or a `.local` name resolved to it, can dial this machine's own
bridge and wait there. `peer_ip()` is the only way a peer is addressed: discovery
first, then a name only if its answer is not an address this machine holds.

**The coordinator is handed to workers by name.** `--coordinator` gets this
machine's Bonjour name — the computer name with its spaces hyphenated, the name a
peer on the network already knows it by — and only falls back to the address when
no name resolves to one of our own addresses. The engine resolves the coordinator
on **every** reconnect attempt and tries each address the name gives it, so a
machine that moves from Ethernet to Wi-Fi, or takes a new DHCP lease, reconnects
by itself. Handed an address it retries that one for ever: the log had a worker
dialling the coordinator's previous address every few seconds while the run was
still up, because the MacBook had switched from the wire to Wi-Fi. A machine that answers "No such model on this machine." is sent the weights and
started when they land, by a watcher; a machine that already had the file is
started straight away.

**One launch, one answer, one line per machine.** The other machines a launch
names are started after the leader, and their answers belong to the same reply:
each worker line says `ok` when that machine is running, and `downloading` when
it is in flight — fetching the weights, still busy with another transfer, or
already holding the file under another name and about to be asked again. A
console reads a line that is neither as a machine that refused, which is why
in-flight is a mark of its own: a machine that already had the file was once
answered neither, and a red failure banner was drawn over the words "starting
it".

**`POST /cluster/launch`** is the same placement sent the other way. The engine's
coordinator must own layer 0, and the machine that receives a launch is the
coordinator — so "lead from the Mac mini" means the *mini* has to be the one that
starts the run. A browser cannot post to another machine (the page was served by
this one), so the console sends the leader's address and the whole placement here,
and this supervisor forwards it to that machine's `/instance` with `peer_post`,
the same path the worker starts use. The leader's own answer, including its
refusal, is what the console is given to show — except the one refusal this
machine can answer itself. A leader without the weights answers `404` with
`<file> is not on this machine`, and when the file *is* on this machine it is
sent there the way a worker's is (`send_model_then_start`: companions first,
then the weights, the entry's settings with them), and the whole placement is
posted to the leader again when they land, so it starts and asks its workers for
their slices then. The answer is `202` with `leader: {downloading: true,
detail}`. It used to go back to the page as a red bar naming a file that sat on
the machine the press came from.

Before the hop, the entry in `workers` that names this machine — the console's
own machine is a worker in a launch it asks another to lead, and all it can call
itself is `localhost`, with no port — is rewritten with the name a peer reaches
this machine by (its Bonjour name, else the address the route to the leader
leaves from) and this supervisor's port (`body_with_self_worker`). Forwarded as
it was, the leader read it as no address, started nothing here, and waited for
`localhost` until somebody pressed Stop.

**`POST /cluster/pull-stop {host, port}`** is the cancel of a transfer on
another machine, the same one hop for the same reason: the receiving machine's
supervisor owns the pull, and only it can answer `DELETE /models/pull`. A
launch whose weights are still moving has no run to stop yet, so without this
route the only way out of a transfer nobody wanted was the machine that was
receiving it.

The instance reports `ctx`, the context this launch handed the engine as
`--ctx`, while anything is running: the run's own figure, which the registry's
may stop being the moment someone edits the model.

**The app update.** `GET /app/bundle` hands out this machine's build, or the zip
it was updated with when it has none of its own. `POST /app/pull {host, port}`
fetches another machine's app and stages it with its manifest for the installer,
which unpacks it, checks its seal and swaps it in after the app quits
(`docs/APP_BUNDLE.md`, "Updating"). Refused while a model is running, because installing stops this process and the
model with it, and while the update path is held (below). `/cluster/update` is the console's route for the same thing; the
loop below is the normal way it happens.

**Whether anything holds this machine is answered once.** `/instance` carries
`installHeldBy`: null when nothing does, else the reason — a benchmark, a model
loaded or its engine still exiting, an answer in flight through this machine, a
model or a build arriving, a download, or a transfer leaving for another machine.
The update loop, an app pull, the launcher's self-quit and `install-dmg.sh` all
read that one answer; each used to work it out for itself, and none of them saw a
transfer this machine was sending. The staged build is read from disk both ways:
a manifest that is gone is staged no longer, and one that is there is staged even
after a restart, and a staged release whose manifest is gone is checked again.

**Updating itself.** Every thirty seconds, a machine with nothing to interrupt
looks for a peer whose
build is newer — a newer commit, by epoch — and pulls it. Once per peer build that
*landed*, and never downward; a transfer that failed is tried again after ten
minutes, because a failure is not a build this machine has and it used to be
written down as one. A transfer that moved **no bytes at all** does not earn that
wait: it is the other end not answering, which is the ordinary case of the machine
that has the build restarting into its own update, so the next turn of the loop —
thirty seconds later — tries again. Restarting into the staged build is the
launcher's step: the supervisor's parent is the thing holding the menu bar.

**Holding the update path.** A job that has one machine to itself holds that
machine's update path, so that a newer build installed on another machine for
another job does not restart this machine's app between the steps of its own:
two Macs that share one queue each run a job, instead of both waiting on every
round's install. `PUT /update/hold {"seconds": N}`, N a whole number from 1 to
21600, holds it until N seconds from now, replacing any hold before it;
`DELETE /update/hold` releases it. Both are control requests like any other
write: refused without `--allow-control`, and from another machine in a
cluster they carry the cluster's signature or its API key. While the hold
stands, the loop names the newer build in the log once and takes none, `POST
/app/pull` is refused with the hold's end, and a build that was arriving when
the hold was given is stopped and not staged. Once the hold ends or is
released, the loop's next turn takes the newer build, so a client that is lost
holds a machine six hours at the most. A build already staged is not held
back: the app installs it as soon as nothing is loaded, so a hold asked for
then is refused (409) rather than promised. The hold is kept in
`~/.jucee/update-hold`, the end in Unix seconds, so it outlives a restart: the
job's own install of its build quits the app and starts it again inside the
hold. A file whose end is past, or more than six hours ahead, is removed at
start instead. `/supervisor` carries `updateHeldUntil`, the same Unix seconds,
while a hold stands.

**Holding the load path.** The queue holds the machines, and a chat request
that would load a model in a job's way breaks the job: its next request finds
its engine stopped. So the dispatcher holds the load path beside the update
path, on every machine its job uses. `PUT /load/hold {"seconds": N, "by":
"name"}`, N a whole number from 1 to 21600, holds until N seconds from now;
`DELETE /load/hold` releases it; both are control requests like
`/update/hold`'s. While the hold stands, a chat request naming a model nobody
serves is refused with 503 `model_not_loadable` and the holder's name — both
where it arrives and, if the plan it makes would seat or displace onto a held
machine, at the machine that arrived it — and a request for a model a machine
is already serving, on any machine of the cluster, is answered as always. A
refusal for a hold carries `Retry-After: 240`, which a client that honours it
waits before asking again: a job's end is not known, and four minutes stays
under the five-minute ceiling OMP's retry accepts from a server. A
Benchmark that would use a held machine is refused with 409 unless its body's
`holder` names the hold's `by`, so nothing but the job holding a machine can
measure on it, and the console disables its Benchmark with the holder's name. An
explicit launch (`POST /instance`) is never held: the job's own launches go
through it. The hold is kept in `~/.jucee/load-hold` — the end in Unix
seconds, the holder's name under it, a waiting hold's idle seconds under that —
so it outlives a restart, and a file whose end is past or more than six hours
ahead is removed at start. While a hold stands, `/supervisor` carries
`loadHeldUntil` and `loadHeldBy`. The by-hand ways are not held: a DMG
installed with `launcher/scripts/install-dmg.sh`, and a release a person
installs from the console.

The hold also covers the launch a machine remembers. A request naming the model
a machine stopped last would bring that launch back; while a hold stands it is
refused the same way, 503 `model_not_loadable` in the holder's words, and the
launch comes back with the first request after the hold ends. A launch, a stop
or a seat as another run's worker under the hold does not replace the launch
the machine remembers, so after the job its own run comes back as it was, not
as the job's last one.

A job waiting for a machine that still serves holds it with `"waiting": true`
and `"idleSeconds"` (1 to 21600; 300 when left out). `/supervisor` adds
`loadHeldWaiting`, a refusal says the machines are held for that job, which
waits for them, and the run that machine leads unloads once it has been idle
for `idleSeconds`, when that is shorter than its own TTL or it has none, logged
`the model is unloading: <model> idle for N s while <holder> waits for this
machine`. A running job's own hold is never a waiting one, so a job's own run
is never cut. A hold put again with the same holder and kind is logged once.

**Updating from a release.** A build made for release names its GitHub repository
in the bundle's `Info.plist` (`JuceeReleaseRepo`, from `RELEASE_REPO` on the
`make -C launcher dmg` line). Two minutes after it starts and every six hours
after, the supervisor reads `https://github.com/<repo>/releases/latest/download/Jucee.app.json`.
GitHub's "latest" is the newest published release that is neither a draft nor a
prerelease, and the link needs no token and no API call. The manifest carries
the tag, the build's commit time (`epoch`), the zip's SHA-256 and its size. A
release no newer than this build, by epoch, is not offered. A newer one is
downloaded from `releases/download/<tag>/Jucee.app.zip`, the tag the manifest
names, so a release published between the two reads cannot pair one release's
zip with another's manifest. The download is checked before anything is drawn:
- its SHA-256 and size are the manifest's;
- `ditto -x -k` unpacks it to a `Jucee.app`;
- `codesign --verify --deep --strict` passes against
  `anchor apple generic and certificate leaf[subject.OU] = "<team>"`, where the
  team is the one that signed the running app (`codesign -dv`'s `TeamIdentifier`);
- `spctl --assess --type execute` accepts it. A download through `curl` carries
  no quarantine, so Gatekeeper never looks at it otherwise.

Then `/supervisor` carries `release: {tag, state, code, said, checks, checkedAt}`.
`state` is `ready` with `notes`, the release's page, or `staged`; `code` is what
the last check made of the release — `hash_mismatch`, `not_newer`, `unsigned`,
`unpack_failed`, `not_notarized`, `download_failed`, `not_kept`,
`manifest_unreadable`, `manifest_incomplete`, or null when it is ready — with
`said` the sentence a person reads, `checks` how many checks have finished and
`checkedAt` when the last one did. `POST /app/release/install` stages it: it
writes the manifest the launcher watches, with the release's `requirement` in
it, which the installer checks again before the swap. From there it is the
install every update takes: at once when nothing is loaded, else when the model
stops. `state` reads `staged` until the new process answers.
`POST /app/release/check` runs a check now. A build that names no repository,
or whose app has no developer team (an ad hoc build: `TeamIdentifier=not set`),
does not check at all, and says why in the log once. `--release-base URL` (in
place of `https://github.com/<repo>/releases`) and `--release-requirement TEXT`
stand in for both in `tests/app_update_e2e.sh`. With the requirement given
there, Gatekeeper is not asked, because an ad hoc fixture is never notarized.

**`/engine`** is this machine's engine settings — the KV cache and the rest of
the group the engine's help names, and the one line that is not the engine's:
`ttl`, the machine's idle TTL, which this program reads for its own rule and
never passes to the engine. All of it is read by every launch and written from
the console's Engine settings view, and the TTL is read live by the idle tick
besides. They live in `engine.ini` beside the registry, one
`key = value` line per value that was set, so a value nobody asked for is not
written and the engine's own default stands. A launch passes the flagged lines
after the model's own settings: the cache is the machine's, so where a model
names the same flag the machine's answer is the one the engine reads last.
`batched_session` is the machine's too — the console offers it nowhere else —
and when it is passed, a model's own `batched_session` from a hand-edited
registry is left off the line rather than given twice. For `kv_mem_cache` and
`batched_session` a `0` is off, and off is no flag: the engine refuses
`--batched-session 0` and reads a bare `--kv-mem-cache 0` as a size with no unit.
Where neither the machine nor the model names `batched_session`, the launch
gives `--batched-session 2` (`launch: 2 sessions, the default: ...`) and the
plan asks for two: one session is the last speaker's, so two clients taking
turns on it each prefilled their whole conversation again on every request
(2026-11-10, two coding agents on DeepSeek V4.1: 590 live misses in 363
requests, 80,000-112,000 tokens each). A machine that says `0` or `1` keeps
one session.
One launch leaves `batched_session` home and says so in the launch log: a
pipeline's stage after its coordinator, in every family -- the coordinator
batches, its sessions sharing one route, and a stage makes a session for each of
the coordinator's as its id arrives, admitting each against its own device. A count that
does not fit refuses nothing: batched mode admits as many conversations as fit
and says how many. The plan sizes every machine for
one session, counts how many more each machine's part has room for beside it,
each priced as the engine's admission prices one, and answers `sessions`
(`{"asked": N, "fit": K}`); when fewer fit than the machine batches, its launch
body carries `sessionsFit`, and the coordinator is given that many. A plan
request may name `sessions` (the benchmark's batched arm): the plan sizes that
count instead of the machines' own, and its body carries `batchedSessions`,
which the launch passes in place of the model's and the machines' values, to
the coordinator and to every machine it asks to start, with `sessionsFit` beside
it
(`launch: batched sessions: N asked, K fit on every machine of this run (the
plan)`), so a pipeline's stage, which makes a session only when that session's
first request reaches it, never refuses one mid-request. A pipeline batches only
where the plan prices a stage's session as the engine does (DeepSeek V4.1 and Muse
Spark from their measured graphs, Qwen3.8 from its own buffer law); GLM-5.3 Flash
and DeepSeek V4 pipelines run one session, because the plan's general buffer law
priced a GLM stage's second session at 3.6 GiB where the engine needs 13 GiB (the
MacBook Pro's stage refused it mid-request in the long-path gate, 2026-11-11). DeepSeek V4.1 alone, as a tensor pair, or as a pipeline is held to the engine's own law on every rank and stage (`plan_v41_fit`): the weights the rank or stage maps (a tensor rank's expert window or a pipeline stage's layers), its vision file (single, every tensor rank, or pipeline layer 0), the DFly2 file and its one-time Q4 output-head and AC copies (`ds41_dfly_q4_bytes`) on the drafting rank or tail stage, its slice's E4M3 copies and a 2 GiB reserve, plus the first session's graph and verify/DFly2 state (`ds41_spec_session_bytes`) and each further session's graph less the prefill workspace the first holds for all of them (`ds41_shared_bytes`) plus its verify/DFly2 state, kept under the engine's budget: the wired limit (`iogpu.wired_limit_mb`), or where none is set the smaller of 7/8 of the RAM and `workingSetBytes`, capped by the machine's memory guard ceiling (`memoryCeilingBytes`, matching `ds4_gpu_memory_ceiling()` in `ds41_memory_law_for_host`); a peer on an older build that publishes neither is not held to the law, only to the ceiling. Every rank and stage runs `ds41_memory_admit` as each session is created, so the plan takes the law's count beside the ceiling's on every rank and stage (and refuses when one session does not fit on any rank or stage). The ceiling's count alone missed the drafter, the e4m3 rows and the reserve on a tensor leader: the MXFP4-experts pair asked 4 sessions on the Studio, and the engine refused 4 (254.41 GiB of a 248 GiB budget) and would refuse 3 once the drafter is loaded (252.56 GiB), where a ceiling of 245 GiB gave 3 (2026-11-16). Each engine then admits as many as fit on its own machine and says so (docs/ENGINE.md).

**The memory guard is the machine's, and the engine hears its ceiling, not its
tier.** `memory_guard_aggressive = true` in `engine.ini` (the console's
`Aggressive memory guard`) sets the tier; anything else is balanced. The
supervisor turns it into a ceiling. The plan used to size every machine to its
GPU wired limit, which on the MacBook Pro sat at 122 of 128 GiB: a pipeline
stage was offered 120 of 122 GiB there, and a tensor rank wired 123.7 GiB and the
machine panicked (2026-10-20). The limit is not the room: the kernel keeps its
own memory wired whatever runs (4.7 GiB on the MacBook Pro, 7.5 on the Studio,
both measured idle, 2026-10-20), and macOS needs some left that nothing has wired. So the
ceiling is the smaller of the wired limit — or
Metal's `recommendedMaxWorkingSetSize` where `iogpu.wired_limit_mb` is unset,
read once through the Objective-C runtime — and the memory macOS can use
(`hw.memsize_usable`, a little under what is installed) less what the system
keeps wired, less the share of its other processes' memory the tier does not
count as reclaimable, and less the tier's reserve (6 GiB balanced, 4
aggressive); a balanced guard takes away never less than 10 GiB for that share
and reserve together. The system's wired memory is measured,
not assumed: `vm.wire_count` from `host_statistics64`, read on every sample
taken while no engine of ours runs and not within thirty seconds of one ending,
since the kernel gives an exited process's wired pages back over a few seconds.
The other processes' memory is read at that same idle sample, and the ceiling
keeps half of it (aggressive, a fifth): the part the tier does not count as
compressible. It used to be a preference of the tensor split only, which
refused nothing: the MacBook Pro, about 34 GiB held by other processes, was
given 124 of V4.1 MXFP4's 384 experts (106.17 GiB planned of 128), paged 15 GiB
in and stalled command batches 1.6 s, where 122 had run clean (2026-11-09); and
the engine, held to the ceiling alone, admitted a second session on the Studio
at 241.98 GiB under a 242.5 GiB ceiling, wired 247.7 of 256 GiB and panicked
the machine (2026-11-14). `/supervisor` serves `memoryCeilingBytes` (null until
that reading exists), `memoryGuard`, `systemWiredBytes`, `systemAppBytes` (what
the machine's other processes held at that same idle reading: the apps' own
memory) and `memoryGuardAvailableBytes` (the available memory plus half —
aggressive, eight tenths — of the apps' own memory, which macOS can compress)
beside `gpuBudgetBytes` and `workingSetBytes` (Metal's recommended working set,
which bounds what the GPU may hold where no wired limit is set; the planner keeps
Qwen3.8's n-gram table only under it, or under the wired limit, less 2 GiB, as the
engine does, and under the ceiling alone on a peer on an older build that serves neither). The tensor planner budgets each rank by its machine's
ceiling, a peer's from its payload and its wired limit where it serves none;
the split, its refusal, a split the launch body names and every launch's
`--memory-ceiling-mb` are held to that one figure.

With Qwen3.8 wide batches opted in, the planner seats the ordered sessions
first. It counts the cold batch workspace once per participating engine and
MTP's retained predictor frontiers per member only where they fit beside those
sessions. The vocabulary shortlist is shared by the engine and is counted
once only if its peak upload fits. The engine checks live Metal headroom before
reserving new buffers; insufficient room leaves ordered decode usable without
cutting the session count.

**The sampling lines are the console's own ask, and no launch hears them.**
Four more lines of `engine.ini` — `temperature`, `top_p`, `top_k`, `min_p` —
and the same four keys on a registry entry are the engine's *request* knobs,
not its flags: the server has no `--temperature` and answers `unknown option`
to one, and its own served model list names these four among a request's
supported parameters. So nothing here reaches the command line: the numbers
go into the requests. The console carries them on every request it makes, and
this program writes them into any other request that leaves a knob out, as it
passes the request to the engine (`sampling_filled`): the model's own number
over the machine's, for each knob the endpoint's parser reads (all four for a
chat or a completion, temperature, top-p and top-k for an Anthropic message,
temperature and top-p for a response). A knob the request names is the
client's and stands. Before this, only the console's requests had them: OMP and
pi name no sampling, and their requests to Qwen3.8 ran at top-p 1 and top-k 0
while its entry held 0.95 and 20 (2026-10-27). Where neither the model nor the
machine says anything, nothing is added and the engine's own defaults apply
(temperature 1, top-p 1, min-p 0.05 and top-k 0, which samples the whole
vocabulary). Between the model and the machine stands the model's maker: the
sampling each family's card recommends, kept in `engine_ds4.c`
(`engine_recommended_sampling`) by the file's `general.architecture` and served
as `gguf.recommended` -- DeepSeek V4 Flash temperature 1.0 and top-p 1.0,
DeepSeek V4.1 Flash 1.0 and 0.95, GLM-5.3 Flash 1.0 and 0.95, Qwen3.8 1.0, 0.95,
top-k 20 and min-p 0 (its thinking mode, the default), Muse Spark 1.0, 1.0 and
top-k 0 (disabled), HY4-Flash 0.9, 1.0 and top-k 0 (off; its file says -1). A
knob its maker publishes nothing for is left to the
machine. `max_tokens`, on a model or in `engine.ini`, is not a request knob: it
is the engine's `--tokens`, the model's over the machine's, given to the process
that serves requests and to no worker.

**The instance says what its engine was given.** `/instance` carries `ranWith`
while a model runs, read off the command line the supervisor built (after the
mode dropped what it does not pass): `ssdStreaming`, `specPrefill`, `drafter`
(`MTP`, `DSpark` or `DFlash`) with `exactSampling`, `batchedSessions` (1 when
none) and `maxTokens` when set, and `launch`, that command line itself, a word
to an element (each second rank on the machine carries its own under `ranks`).
Nothing in it is a secret: the tensor world's token travels in the engine's
environment (`DS4_TP_TOKEN`), not its arguments. A benchmark records every
machine's `/instance`, so its report reads the settings the run had, not the
entry's.

**A sampling number is one spelling, and it is the one a reader agrees on.**
`engine.ini`, a registry entry and both payloads hold these four as bare
numbers, so the shape is a non-negative decimal or a count, with no leading zero
in the integer part: `0.95` and `40`, not `095`, not `.95`, not `1e-2`, not a
word. `095` is the one that did damage — an `<input type=number>` hands it out
for what a person typed as `095`, it used to be written into the file as typed,
and a payload carrying `"top_p":095` is not JSON, so the machine beside it could
not read the registry at all. So the shape is checked at every boundary rather
than at the one that was convenient: a value that is a number lands canonical
(`.95` as the `0.95` it means — dropping it was how a page came to answer
`Saved.` over a setting nobody had given), a value that is not one is dropped on
the way in and reads as absent on the way out, and a registry corrupted before
the rule was enforced is a missing setting rather than a response nobody can
parse. The count fields take the same rule: `095` there is `95`, and
`8192abc` is not a count, so the entry keeps the context its own file was
trained at instead of a number nobody asked for.

**`/engine/directories?path=`** is what the checkpoint-folder picker is drawn
from: the path named, or the operator's home when the query says nothing, and the
subdirectories in it. It is the one place this server answers with a path, so it
is also the one place that has to say what it will not answer about. The folders
it offers are the ones a checkpoint can go in — the home the engine writes as,
and anything mounted in `/Volumes` — because checkpoints do not belong among the
weights, and this page has no login: a browse control that walks the whole
filesystem is not a control this page needs. Everything is resolved first,
symlinks and `..` included, and then checked, so a link out of the home is refused
by where it lands. The answer carries the path it *resolved* — the picker draws
that, not what it asked for — and a path it will not offer comes back as
`{"path":null,"why":"…","roots":[…]}` with the server's own sentence in `why`,
which the page prints where the list would be. Outside the roots that sentence is
the same whatever is there — a file, a folder, nothing at all — because "no
folder by that name" against "that is a file" for any path on the machine told
the LAN what exists where; inside them the two still say which nothing it is (a
name that does not resolve is judged by the nearest folder above it). `/Volumes` is in the roots because
that is where a scratch disk mounts, so a checkpoint on an SSD can be chosen
without a path typed from memory.

**`/engine/space?path=`** is the same offer seen from the other end: what the
volume under that folder can still hold. A disk budget is a promise about space,
and the page cannot keep it honest by itself — it does not know which volume a
folder sits on, or how much of it is left. The answer is
`{"path":"…","volume":{"name":"…","freeBytes":n,"totalBytes":n},"why":null}`:
`freeBytes` is `f_bavail`, what a write can take now, not every free block on the
volume; the name is the one the machine's own filing surface prints, because
`/System/Volumes/Data` is where a folder lives and `Macintosh HD` is what the
operator read when they chose it. The path is resolved by the same rule as the
picker's — a folder that is not there yet is measured where it will sit, since a
budget is typed before the folder is made — and what it resolves to outside the
offered roots comes back `"path":null,"volume":null` with the sentence saying why:
the real place behind a name outside the roots is the machine's, not the LAN's. A page
draws no bar at all from a null: a slider with an end nobody measured is a value
nobody measured.

**`/v1/*`** is relayed to the child, and answers `502` when the child is not
answering — a different sentence from `503 no_model`, and the console draws them
differently. With `?machine=<nodeId>` it is relayed to that machine of the
cluster instead, and the answer is streamed back as it is written: a console
served by the mini can talk to a model running on the MacBook, which the operator
could not do before — the message went to the mini's own engine and came back "no
model loaded" about a run that was up and answering. The page cannot make that
hop itself (Safari gates a request to another host on the local network, which is
why a peer's log already goes through here), and a machine this one has never
heard of is refused with `404 unknown_machine`. `/v1/models` is the exception:
it is answered here, not relayed, and it is the cluster's list, not one
machine's — this machine's child's inventory first, then every answered
machine's, fetched live on the request because the engine is the authority on
the id a model answers to, and a list cached from the probe loop is one the
engine may have replaced since. Entries are the engines' own JSON, copied whole
and named once: a model two machines hold is one entry. A peer is asked with
`?own=1`, which answers that machine's list alone — two machines asking each
other for their inventories would otherwise ask each other again, and neither
answer would ever come. After the engines' rows come the registry's own, the
way the console's picker lists them: every model the registry offers to run and
every blend, each with the id a request names, the file's own name, the context
the launch would run at and whether it would take images. An entry that loads
beside a model (a vision encoder, a drafter, the prefill draft) is not listed,
and neither is one whose weights no machine holds. With nothing loaded anywhere
the list is the registry's: a client that discovers its models here used to get
an empty list and had no name to ask for. A client is shown the registry's rows alone, one per model the
console's picker offers to run (its `modelKind`, read by the planner: a file
another entry loads beside itself, the machine's prefill draft and the
catalogue's side files are not models) and one per blend, and each row's id is
the name the picker shows (`modelLabel`): the header's own name up to where a
quant recipe begins, then the catalogue's quant; a blend's id followed by
`(blend)`, `(blend, running)` while its model runs the blend's way; ` (running)`
while a machine serves it; and two entries named alike
carry their registry id beside the name. A client's picker shows a model's id
and nothing else (OMP's rows are `provider/id`), so the name has to be the id.
A request naming a row as it was shown, with or without the running mark, is
read as the registry id (`relay: a request naming "<id>" is read as <entry>`).
`?own=1` still answers the engine's own list, for a machine asking another
which names its engine answers to.

**What the list offers, a request reaches.** A client that discovers its models
picks an id out of that union and asks the machine it runs on, so a `POST /v1/…`
whose `model` this machine's engine does not answer to goes to the machine whose
engine does — the same `?own=1` lists, asked on the request. The list used to
offer what the relay would not reach: the model was up on the Mac Studio, the
client asked the MacBook, and every request came back `no model is running`. A
machine serving the model now is asked before this machine replays a launch it
remembers for the same name, because an answer already loaded beats a load. A
name this machine's engine answers to — the registry id, or an id its own
`/v1/models` gave when it came up, read once then rather than on every request —
stays here, and so does a name no machine lists: the engine decides what it
answers to, not this relay. When nobody is serving the name and this machine
remembers no launch under it, the machine that does is asked — `GET /reload`
answers the launch a machine would bring back (`launch`, the body itself),
whether it is armed, whether the machine may start things, and the names a
request may carry for it — and
the request goes there to bring the model back: the Studio's model went quiet,
the clock gave it up, and a request made on the MacBook was answered `no model
is running` with the one machine that would have loaded it never asked. When
this machine and another both remember a launch under the name, the one
launched last comes back: each record carries the time a person launched it
(`launchedAt`, in `reload.json` and on `GET /reload`; a replay keeps the time),
the other machines are asked before this one replays its own, and a machine
whose record is the older one forgets it (`reload: <model> was launched on
<machine> after it was launched here; that launch is the one that comes back,
and this machine's is forgotten`) and hands the request on. A pipeline led
from the MacBook was stopped, the same model was then launched alone on the
Studio and went quiet, and a request made on the MacBook replayed the pipeline
because a record held here was never compared with a newer one elsewhere. The
log says `relay: a request naming <id> goes to <machine>, which remembers it
and brings it back`. The log says `relay: a request naming <id> goes to
<machine>, which is serving it`. A routed request is handed on with
`?machine=<nodeId>` naming the machine it goes to, and a request carrying this
machine's own id routes nowhere else, so two machines can never hand one request
back and forth.

**A silent answer is not a dead engine, and the engine is what says which.** A
model prefilling a full context sends the client nothing for minutes; a model that
has died sends nothing for ever, and the wire does not tell them apart. The
engine's own state does, and this program already has it: the child's pid, and the
line it last printed — it prints one per prefill chunk and per decode chunk. The
relay waits while the child is alive and moving, and cuts when the child is gone,
or when nothing at all has moved for `--stream-idle` seconds (default 1800). That
flag is the last resort, not the rule; it used to *be* the rule, at two minutes,
which cut long prompts into broken streams.

**A client that hangs up stops the answer.** The relay watches the client as well
as the engine: when the client closes its connection (Escape in a coding agent)
or a write to it fails, the relay closes its connection to the engine, which the
engine reads as the request cancelled, and a machine relayed to does the same with
its own. The relay used to watch the engine alone, so an answer stopped in the
client ran to its end, the whole prefill and every token after it.

## The small endpoints

Seven routes the sections above do not reach, each answered by this program:

- **`/health`** and **`/healthz`** answer `{"ok":true,"state":"…"}`, the state
  this machine's instance is in, not a constant: the installer's readiness probe
  and anything else polling it can tell a machine serving a model from an idle
  one.
- **`/console-version`** answers `{"version":"…","git":"…"}`: a hash of the
  console's three files as this machine serves them (`index.html`, `app.js`,
  `styles.css`), and this program's build. The page compares the version with
  the one its own copy was served with and reloads once when they differ, so a
  console updated under an open tab is not left running the old page.
- **`/v1/feature-flags`** answers `{}`: this program sets no flags. The page
  reads it with the other pages it polls; a server from before the console
  contract answers it 404, and the page reads that as an old server that is
  alive, not a dead one (`tests/legacy_server.py`).
- **`/mock`** and **`/mock/<file>`** are the console's fixtures, served from its
  `mock/` folder by the same rule as the page's own files (no parent
  components): the console harness's fixture mode draws the page from them.
- **`/bench/sets`** lists the benchmark's sets: `{"sets":[{"id","label",
  "kind","questions"}]}`, the sets the Benchmark screen offers. A score set adds
  `arch`, the `general.architecture` it belongs to, and `context`, the tokens its
  longest case needs (`bench/sets.tsv`'s sixth and seventh columns; a set
  without them is offered for every model, as before).
- **`POST /plan/stage-bytes`** takes `{arch, shape, points}`, and a DFlash
  drafter's keys as `drafter`, and answers the
  planner's copy of a family's own stage arithmetic over that grid of points,
  sized by the file's `shape`: V4.1's and Muse Spark's graph laws (`graph`,
  V4.1's E4M3 copies, Muse Spark's sliding layers and the scratch its batched
  sessions share, `shared`), and for any other family,
  with the trunk's `blocks`, one session's cache (`kv`) and buffers
  (`buffers`) at each point, the part of those buffers its batched sessions
  share outside a pipeline (`shared`), GLM-5.3 Flash's MTP chain's buffers
  and prime rows on the whole model (`mtp`), and the drafter's buffers on a
  stage that ends at the trunk's last layer (`dflash`). On Qwen3.8 it also gives
  the cold native workspace (`wideBatch`), retained predictor frontier bytes per
  member (`wideFrontier`), and the default vocabulary shortlist's resident and
  peak upload sizes (`wideShortlist`). The console's suite holds the
  copy to the grid the engine prints for itself (`docs/ENGINE.md`); nothing on
  the page calls it.

## Private Muse disk-restore check

This is a private, two-Mac diagnostic. It shares ordinary launcher primitives
and an exclusive machine occupancy check with ordinary starts, but holds its
ranks outside the ordinary instance, reload, discovery and failover records.
It neither changes settings nor downloads weights. Control must be enabled;
use the app token on loopback (`X-Jucee-App`) or the cluster API bearer
credential. The supervisors authenticate each other's status with the existing
cluster key. There is no request-supplied path, argument, environment variable,
memory setting, worker endpoint, or stop-by-PID control.

Generate a random 32-lowercase-hex session ID and a distinct random
32-lowercase-hex `launchId` per phase **before** sending a start. Save the
destination and generation before each attempt. Use the same session on both
hosts for `fresh`, `dirty`, and `clean`; the topology, build, and local file
identities must not change. Every local or colocated rank carries its own PID
and the same `launchId` as the other ranks in that phase.

- `GET /restore-check/<session>` on each host reports `nodeId`, `idle`,
  `thermalState`, `diskFreeBytes` on the private app volume, SHA-256 `build`
  (`supervisorSha256`, `serverSha256`, `workerSha256`), `restoreCheck`, `runId`,
  `phase`, `state`, `coordinatorId`, `workerId`, `role`, and `localRanks`
  (`runId`, `role`, `layers`, `state`, and `processId` for each rank).
  Failed ranks may include a bounded structured `failure` with `code`,
  `message`, `exitCode` and `signal`. While a reaped rank's status channel
  drains, `state` is `starting`, `drainingStatus` is true, and the dead rank
  has no usable PID. The coordinator needs both signed worker receipts matching
  the exact local PIDs, spans and registration tags, and a current complete
  native route with those same spans and tags on its private HTTP listener.
  The coordinator rechecks that route before inference. It briefly rechecks a
  busy snapshot without interfering with the request in flight. An incomplete
  or different route cannot replace an already confirmed one within the launch.
  `sealed` additionally requires the terminal proof record for that launch and PID.
- `POST /restore-check/<session>/prepare` is read-only on each host and
  validates `{nodeId, coordinatorId, workerId, stages, modelId, build, phase,
  launchId}`. `stages:2` pins `0:59 | 60:output`; `stages:3` pins
  `0:59 | 60:60 | 61:output`. Both hosts require nominal thermals, complete
  local registered Muse and DFlash2 files, at least 3 GiB free on the app
  volume, and memory for the pinned local ranks' weights, graph, cache, and
  drafter. Owned preflight checks declared tensor extents and checks that
  the drafter matches the target's width, vocabulary size, layer count,
  and capture layers `3,19,31,47,59`.
- `POST /restore-check/<session>` takes that same body. Prepare both hosts,
  then start the coordinator. Wait for its authenticated generation and
  primary PID claim—not full readiness—before starting the worker directly.
  The worker checks the coordinator role and both intended node IDs before
  forking. The launch opens and measures the registered files read-only,
  and its ranks open those same objects via inherited Darwin descriptors,
  not through a second path lookup. This pins the inode, not its contents;
  no weights are hashed, copied or mapped in preflight. The coordinator
  uses one non-batched text session at context 8192. Its fresh cache is
  separate from the layout-bound private cache shared by dirty and clean
  after their predecessors are fenced.
- `POST /restore-check/<session>/tokenize?launchId=…` and
  `POST /restore-check/<session>/chat?launchId=…` accept only the text proof's
  bounded requests on the matching coordinator. Send
  `X-Request-Id: <launchId>-<name>`. These do not fall back to ordinary engine
  routing or apply the user's sampling defaults.
- `DELETE /restore-check/<session>` on every attempted host takes
  `{"nodeId":…,"launchId":…}`. `fenced:true` means that generation cannot
  start and all its local ranks are gone. A lost start reply is not proof of
  failure; fence that destination too. A fence never broadcasts or stops a
  different generation. A recovered supervisor can confirm exit using its
  stored rank birth receipts; it never signals reparented PIDs.
- `GET /restore-check/<session>/trace/<processId>?launchId=…` returns a frozen
  `{"trace":"…"}` only for a receipted rank of a stopped generation with an
  intact terminal seal. After fencing all attempted hosts and reading their
  traces, `DELETE /restore-check/<session>/files` on each attempted host takes
  `{"nodeId":…}` and returns `{"purged":true}`. This deletes only files under
  that session's private `.jucee/restore-check` directory and leaves a closed
  receipt against delayed starts.

A detected identity, size, or timestamp change invalidates that generation;
it cannot yield a valid seal or start a successor. Use the usual scoped
fence; it still releases occupancy once those ranks are gone. The API
retains scratch when a positive discard receipt cannot be recorded, including
after an invalidation, receipt-write failure, or interrupted supervisor.
To reclaim it, first confirm fences for every attempted
generation on every attempted host and retain any needed evidence, then
remove only that fenced session's scratch offline with the app stopped.
Do not remove the shared root, another session, or the active receipt.
If the supervisor was interrupted before the session's ownership receipt
was published, the API will neither fence nor purge that directory. An empty
directory alone does not prove ownership.

## Benchmarks

A benchmark is a launch, a list of requests and a stop, and this program runs
it, in a thread of its own: the console posts the launch it would have sent
(the same body `doRun` builds, the machines and the leader with it) and the
tests to run, and `POST /bench` answers with the benchmark's id. A page is
closed long before a thousand questions are answered, and a benchmark that died
with its tab would leave a model loaded that nobody was measuring.

- **The launch is the console's own.** It goes to this machine's `/instance`
  when this machine leads and through `/cluster/launch` when another does, with
  `benchmark` added, so the run carries the benchmark's id on every machine of it
  (`/instance` says `benchmark`). A failover table is not sent: a benchmark that
  lost a machine measured a configuration nobody asked for, so it ends.
- **A benchmark never waits on a silent engine.** An engine at work speaks: a
  line for every prefill chunk and one every fifty generated tokens. `/instance`
  says how long this machine's engine has said nothing (`engineQuietSeconds`,
  counted from its start until its first line). A benchmark reads its request's
  answer in slices of at most fifteen seconds and between them asks the leader:
  an engine that has said nothing for `--bench-quiet` seconds (default 600), a
  leader that has not answered for as long, or a leader with no engine for as
  long ends the benchmark `failed` with that sentence. A launch whose engine
  says nothing for as long while no machine of the run is pulling its weights
  ends the same way. Ending stops the run on every machine, and a stop kills an
  engine that has not exited ten seconds after it was asked. A long answer that
  keeps producing tokens is never cut: only silence is.
- **What was here before is not brought back after.** Stopping a model
  remembers its launch, so a request naming it reloads it (`reload.json`). A
  benchmark's launch reaching a machine forgets that record there
  (`reload: benchmark <id> takes this machine; a request for <model> will not
  bring it back`): a client still asking for GLM reloaded it on the Studio nine
  seconds after a benchmark had stopped its own run, and the machine read as a
  benchmark that never stopped its model. After a benchmark the machines stay
  empty until somebody launches.
- **Idle in, idle out.** `POST /bench` is refused, in a sentence the plan
  shows, while any machine of the plan is serving or this one is busy with a
  transfer or an update. While a benchmark runs, `launch()` refuses every
  launch here but the benchmark's own (`a benchmark is running on this
  machine`), `machine_is_idle()` is false so no update installs under it, and
  the run's `/v1/*` refuses every request that does not carry
  `?benchmark=<id>` (`benchmark_running`), because a request beside it would be
  measured as part of it — the run's own model only: a request naming another
  model was never going to touch this run, and it routes on to whoever serves
  that model. A request bound to another machine (`?machine=`) is
  not this machine's to refuse: it was never going to touch this run, and the
  machine it names applies the same rule to its own - without that, a benchmark
  here stopped every chat with every other machine's model, refused before it
  was routed anywhere.
- **Every machine's, from any machine.** `/bench/results?all=1` adds every
  answering peer's results to this machine's, asked server to server, and
  `/bench?node=<id>` and `/bench/results/<id>?node=<id>` read another
  machine's through this one: a browser cannot always reach a machine on the
  network itself (Safari asks first, and a refusal looks like a machine that is
  off). `POST /bench?node=<id>` forwards a start to the leader and resolves the
  originating machine's loopback worker address before forwarding. These
  reads and starts resolve the id to an answering cluster member, skipping
  offline or nonmember addresses for the same machine. Each leader
  owns one benchmark at a time. Plans using disjoint machines can run in
  parallel. `POST /cluster/bench` stops another machine's benchmark or removes
  one of its results. While a benchmark runs, the supervisor samples each
  participating machine's GPU clock and CPU/GPU temperatures, exposes current
  readings and min–max ranges on `GET /bench` (`telemetry`), and stores
  `gpuClockMHzRange`, `cpuTempCRange` and `gpuTempCRange` alongside the end-of-run
  readings in each saved result's `machines` entries.
- **The numbers are the engine's.** After each performance request the leader's
  own record of it is read off its `/requests` — the prompt tokens, the time to
  first token, the prefill and decode rates its supervisor took from the
  engine's lines. Two short warm-up prompts, cut from the book's prose and not
  its contents page (which comes to a third more tokens a character), give a
  first guess at how many characters of `corpus.txt` a length takes; the engine
  then counts the prompt as the chat request will render it (`POST
  /v1/tokenize`, which counts and generates nothing) and the cut moves until
  the prompt is exactly the length asked for, or the text runs out. A guess
  extrapolated from a few thousand characters missed a 131,072-token prompt by
  4,650 tokens, past the context the model was launched with. The model is
  launched with a context that holds the longest prompt and its answer, never
  less than its entry's, and a run whose longest prompt and answer pass the
  context its model was trained for is refused before anything loads. A blend's
  run is sized by the launch it was given: its prompts are counted, but neither
  its context nor the refusal is the supervisor's. Every length is measured on prose and on code
  (`text: "prose"` or `"code"` on each row, prose first). The code is `code.txt`,
  39 modules of the Python standard library, with its own two warm-ups, because
  code comes to another number of tokens a character. Its prompt reads `Read this
  Python source.` and asks the model to `Continue the code from where it stops.`
  A run whose prompts were cut by the guess alone (`promptScheme: "fixed"`, an
  engine with no count) sent prompts a little off its lengths, so beside an
  exact run its prefill pairs and its text does not. `tests.performance` carries
  `texts: ["prose","code"]`. A build missing either text refuses the run ("the
  code prompt text is not in this build"); the length reported is the engine's count of the
  prompt as sent (`prompt raw=`). A model whose speculative prefill compresses
  a long prompt prefills fewer tokens than it was sent, and the row says so:
  `promptTokens` is what was prefilled, `specPrefill` and the draft's rate are
  beside it, and the prefill rate and the first token are over that. Each prompt opens with the
  same words on every run of a model, a length and a trial (`Benchmark test 8192.1. Read this
  passage.`), and asks for `ignore_eos`, so the generation is the length asked for and, greedy,
  the same text on every run. That no cache serves a prompt the run repeats is the request's
  own `prompt_cache: false`: the engine reuses no prefix of it, loads no checkpoint for it and
  stores none of it, and says so (`prompt cache off for this request`), and its own `prompt
  raw=N evaluated=N` shows the whole prompt was prefilled. Until 2026-10-25 each prompt opened
  with the run's id instead, which kept the cache out but gave every run its own text; with a
  drafter the decode moved with it (GLM-5.3 Flash's MTP chain read 51.8 and 73.3 t/s at 2K on
  one build). A record says which it used: `promptScheme: "exact"` for prompts counted to their
  length, `"fixed"` for prompts cut by the guess alone, or no field for the run-id prompts,
  whose decode is not compared with a fixed run's.
- **The drafter is in each row.** Where a drafter served a prompt (GLM's MTP chain or DFlash,
  V4's DSpark, Qwen3.8's MTP), the row carries the engine's `drafts steps=S accepted=A`
  line as `drafts`: the decode steps the drafter served and the drafts the target kept, and
  where the family counts them its `cycles` and the drafts it `proposed`. Each row also carries
  `textHash`, a fingerprint of the answer's text, or of its reasoning when the answer is empty
  (Muse Spark's 64 generated tokens are all reasoning: its rows had no fingerprint, and a helped
  run could not be compared with one machine's, 2026-11-11). Two rows with the same counts and
  the same fingerprint wrote the same text, so a decode rate that differs between them differs by
  the build. A row with a `helper` field carries the engine's helper line: each side's
  milliseconds a chunk and the layers it ran.
- **Requests at once run directly at the chosen concurrency.** `performance.atOnce`, from 2
  to 16, runs every chosen prompt length (and repeat) on prose and on code at that exact
  concurrent count — with no extra 1-stream pass and no intermediate sweep. Each wave sends
  `atOnce` distinct prompts cut from different places in the text
  (`Benchmark test 1024 at once 2. Read this passage.`) concurrently from one thread each,
  greedy and `ignore_eos`. The launch carries `batchLog` and at least as many `batchedSessions`
  as `atOnce`; the adapter gives the leading machine's engine `DS4_SERVER_BATCH_LOG=2` and
  `DS4_METAL_SESSION_BATCH_LOG=1`, and that machine's `/requests` counts `decodeBatches`:
  completed scheduler steps, successful steps with at least two requests, those covered
  through a native plain-decode row path, per-concurrency step/token/elapsed totals
  (`byCount`), and the last `sessionTurns` reason. Steady-state aggregate decode
  (`tokensPerSecond`) is computed from `decodeBatches.byCount[count]` (tokens over
  decode-step time, excluding sequential prefill stalls), falling back to all `byCount`
  steps when the engine took turns or ran smaller batches, and to the request window when
  `byCount` is absent. Each wave lands directly in the summary's `performance` rows with
  `requests`, `tokensPerSecond` (aggregate), `perStreamTokensPerSecond`, mean `ttftSeconds`,
  aggregate `prefillTokensPerSecond`, and `steps` (`together`, `rows`, and `turns` when rows fell
  short of together). A figure the engine did not print is `null` or absent, never zero. A
  body whose launch the plan fits fewer sessions for than its `atOnce` (`sessionsFit` below
  `atOnce`) is refused before anything loads. The planner, and the decode leader's choice,
  pass over a concurrent result (`requests > 1` or legacy `atOnce`) when they read a
  strategy's single-stream speed. A run without `atOnce` sends, launches and keeps what it
  always did; older records
  still render cleanly.
- **The status is the run as it goes.** `GET /bench` carries the tests asked
  for, the performance rows measured so far, the rows at once (`atOnce`), each finished set's score, and
  `answers`: each question's outcome as a character — `1` right, `0` wrong,
  `-` no answer read, and `s` for a case of a score set scored — per set, the
  one being asked included, which the page draws as a square a question or case.
- **The scores are counts.** Each question is one chat request at temperature
  0, with thinking off unless asked; the answer is the letter or the number the
  reply gave (`bench_choice`, `bench_number`), and every question's answer is
  kept with it — the words of a wrong one too — so a score can be read back to
  what the model said.
- **A score set is scored by the engine, token by token.** Its kind is `score`
  and its data line is `{"id","prompt","continuation"}`, with a `request` object
  of the set's own request fields where it has them. Each case is one chat
  request through the run (`?benchmark=<id>`): the prompt as one user message,
  `score_continuation` the stored continuation, temperature 0, no stream,
  `prompt_cache: false`, and the line's `request` fields, or `thinking: false`
  when it has none; the benchmark's thinking switch does not reach it. Muse
  Spark's official set sends `reasoning_effort` high, no `thinking`, and
  `score_prompt_date: "2026-10-19"` for the collection's template. Each
  successful case stores the engine's `score.prompt_date` as `promptDate`;
  a missing or different date fails the case. No registry or launch override
  is needed. A case's item is its `id`, `tokens` (the engine's count),
  `meanNll` (the engine's `mean_nll`) and `lp`, the log probability of each
  token copied from the engine's reply as it printed it, so two results pair
  token by token. A data line may also carry `tokenWitness` with
  `promptIdsSha256`, `continuationIdsSha256` and a positive integer `tokens`.
  The two hashes are lowercase SHA-256 hex of the ordered prompt and canonical
  continuation token IDs respectively, each encoded as consecutive unsigned
  32-bit little-endian values with no count or prefix. The witness is not part
  of the request. For a witnessed case the reply's `score.prompt_ids_sha256`,
  `score.continuation_ids_sha256` and `score.tokens` must match before any token
  is kept. A scored item keeps the reply's actual hashes as `promptIdsSha256`
  and `continuationIdsSha256`. Older rows without a witness may use an engine
  that supplies neither hash, but incomplete or malformed hash evidence from
  an engine fails the case even on those rows.
  The set's summary carries `kind: "score"`, `asked` and `of`, `tokens`,
  `meanNll` (the mean NLL a token over every token scored),
  `standardError` (the population standard deviation of the per-token NLLs over
  the square root of their count) and `seconds`; with nothing scored the last
  two figures are absent, not zero. A case the engine refuses, or answers
  without a per-token list as long as its own count, fails the set in the
  engine's words, as a refused question does, and nothing of that case is kept.
  Each case scored is an `s` in `answers`.
- **The record is the run's.** Before the run is stopped, each machine's own
  `/supervisor` is read into the result: who it is, its build, and its
  `instance` — the role, the layers, the routed experts it held and the context
  — with its peak process memory and resident weights, and from its `/state`
  the link the run used in the engine's words (a tensor run's `tp`: transport,
  RDMA device, cable, rate; a pipeline's `connections`: the port each handoff
  went over). The launch body, the console's plan and the registry entry's text
  go in beside it. `/bench/results` lists a machine's newest 512 results, each
  one's summary with `builds` beside it: every machine's build, once each, read
  from the machines the record kept, so a result recorded before the list
  carried them has them too.
  A speed read without the build that made it is read against the wrong code:
  sixteen runs of one V4.1 split read 5 to 14 t/s across four builds (through 2026-10-19), and a
  later 20 t/s could be placed only by opening each record.
- **It stops what it started, and nothing else.** Each machine is asked to stop
  only while it is serving the benchmark's run, with `by` naming the benchmark.
  A benchmark's launch is never remembered for a request to bring back, and its
  stop arms nothing. `DELETE /bench` cuts every request in flight, all of the requests at once
  among them, and stops the
  run; a run stopped from anywhere else ends the benchmark as `stopped`, with
  the sentence that says so. Either way what was measured is written down.

## The rows table

A tensor run's dense table (`--tp-dense-shares`, one weight a rank) is made
by the planner from each machine's decode attention when the engine reports
it (GLM: the heads split and the dense FFN rows follow it). Where a family
cuts its attention coarser than the table, its engine says at bind the
heads it ran (`its attention takes heads 0+48 of 64 in blocks of 8`:
DeepSeek V4 cuts on whole groups of eight), and the record keeps the run at
that fraction and its block (`attn_block`, published as `attnBlock`) rather
than the table's share: V4's table of 44 and 46 ran 40 and 48 heads, and fit
as 44 and 46 the two points gave a slope four times too steep, so the fit was
dropped and the table never left 40 heads. Where every machine's record has
a block and the fit holds, the table is whole blocks, each to the machine
whose attention by its fit would then end soonest ("the dense table 48,16
on the attention's blocks of 8 of 64"). The table's continuous share had fallen
between two cuts and the engine's nearest block took the worse: V4 at 44,20 ran
the Studio at 40 heads of 64, where 48 decoded 2% faster through the app on nine
prompts (95.2 against 97.1 t/s, 2026-10-14). Without a fit the table is the
damped share where no machine's record has a block. Where every record has one
and no previous point exists at all, the table takes one block of exploration
from the machine whose attention is the slower to the faster, when the slower
one holds more than one block and its attention is more than 3% slower ("the
dense table 48,16 on the attention's blocks of 8 of 64 (no two points yet, one
block from the slower attention to the faster)"); the next run's fraction then
differs, the record keeps this run beside it, and the fit forms. A record with
a previous point that is not comparable, or a fit with no positive cost a head,
keeps the blocks the run had, and so do two machines whose attention is within
that 3% ("the dense table 56,8 on the attention's blocks of 8 of 64 (the blocks
the run had: no fit to move them by)"). A family whose
decode reports no attention half (Qwen3.8) gets the table from each
machine's own prefill cost a row (the engine's `balance prefill …
computes N us a row a layer`), weights proportional to the inverse of that
cost, because for it the table cuts a prefill chunk's rows between the
ranks (the rows split); the leader says so in its log ("the
rows table from each machine's prefill cost a row"). With no prefill record
on every machine the engine cuts even. The rows table balances that
prefill, so the experts stay at decode's split: a feed with no attention
phase on any machine is the rows split's, which repeats no per-row work on
every rank, and the prefill balance of the experts, which
weighs a split against that repeated work, is not solved on it. Qwen3.8's
own rule above moves them all to rank 0 instead.

## More than one rank on a machine

One supervisor runs one engine, the instance. A tensor world may seat more
than one of its ranks on a machine — a three-rank world on two Macs — and
every rank past the instance's is a worker child beside it (`extra_rank`,
`g_extra`, up to seven): started by the leader's own supervisor when a worker
entry of the launch names this machine at this supervisor's port, with
`--coordinator 127.0.0.1 <group port>` (two ranks on one machine keep a TCP
link), its seat from the plan's order; or started by a worker's supervisor when
the leader asks it for a second rank of the run it already holds (the same
`runId`, a body with `tpRank`), instead of answering `a model is already
running`. Each is the engine's worker program, pumped into the log as `rank
N: …`, ready when it says it joined, and failed when it exits — which ends this
machine's part of the run, as a lost worker does. `DELETE /instance` stops them
with the instance, and `/instance` lists them as `ranks`. The planner budgets
each rank on a machine the machine's share divided by its ranks there, a
machine being one address at one port. The leader's own extra ranks are not
polled over HTTP and are not peers of its links: its engine's port answering
is their readiness, as for any worker. A worker entry's `tensorParallel` is
read as JSON, not as the console's compact text, since 2026-10-13.

A pipeline may put more than one of its stages on a machine the same way —
three stages on two Macs — and the same slot carries a stage: started by the
leader's supervisor for a worker entry naming this machine, at the entry's
`layers`, listening on its own `listen` port for the stage before it and
dialling `127.0.0.1 <group port>`; or by a worker's supervisor for a second
worker body of the run it holds, at layers it does not run yet (the same body
again is the same stage, not a second one). A stage beside the instance has no
port to serve on, so it is the engine's worker program and takes none of the
server's flags (`runs_worker_program`); the drafter's file goes to the stage
with the head alone, as on any pipeline. Each stage is held to the machine's
memory guard ceiling divided by the stages it holds there (`ranksHere`, sent
to a machine given more than one), or to the share its launch body pins:
`ceilingPermille`, a whole number of thousandths of that machine's ceiling, at
the top for the coordinator's own rank and in a `workers` entry for that rank,
and passed on in that machine's body. Stages of one model are not equal -- a
V4.1 stage at 20:output carries 20 layers and the head, one at 14:19 six --
so an even split can refuse a split whose machine holds both stages. The pins
only divide a machine's ceiling: a body whose pins on one
machine add past 1000, or a pin outside 1 to 1000, is refused before anything
starts, in a sentence, and each engine's own admission still refuses a stage
its share cannot hold. `/instance` lists it in `ranks` with its
`layers`, and the log calls it `the stage at layers A:B`. Until 2026-10-25 only
tensor ranks were seated so, and a pipeline of more stages than machines could
not be launched at all.

What a run measures while this machine seats more than one of its ranks is
not kept in its balance record: each rank ran on a GPU it shared, and kept
as the machine's own those figures planned the next pair as if the machine
were half as fast (the MacBook Pro at 143,169 µs a token at one expert,
against 14,455 alone). The planner scales the machine's single-rank figures
by the ranks it seats instead; the leader says so in its log ("2 ranks of
this run share this machine's GPU"). Nor is anything kept on the other
machines of such a run: their ranks were paced by the shared GPU too, and
the Studio's figures from three-rank runs planned the next pair at 255,1
for DeepSeek V4 and 510,1 for Qwen3.8 (2026-10-13). The leader sees it in
its plan (a worker entry naming its own machine, or two entries naming one
machine) and tells every worker (`tpSharedWorld` in the worker's body);
each says so ("another machine of this run seats more than one rank").
A record also names the world its decode and prefill figures were measured
in (`world`, `pf_world` from the bind line's "rank r of W"), and a plan
reads only figures from its own world: a machine whose record is another
world's, or older than the tag, counts as unmeasured and the run measures
it; a second point from another world is dropped rather than fitted
against. Untagged records written before 2026-10-13 included three-rank
figures that planned the next pairs at 511,1 (Qwen3.8) and a prefill split
of 120,168 (GLM-5.3), the reverse of what measures best.

A decode point also carries the rows a pass ran (`rows a pass R` on the
balance line: one for one token a step, more for a speculative block), and
two points are one machine's line only when their passes carried as many rows,
within a tenth: a one-token run's point beside a DFlash run's had made a slope
of 94 µs an expert and planned GLM-5.3 at 143,145 against the 193,95 that
measures best (the 2026-10-14 change, 2026-10-14). A record keeps the point
before a launch from that launch's first balance line, whatever rows a pass the
two carried, and a fit reads two points only when their passes carried as many
rows, within a tenth -- the experts' and the dense table's alike. Because that
first line replaces the record's point, a run one token a step plans the next
speculative launch from one-token figures, and a fit waits for a second run of
that launch's pass size (a balance point prints every 64 passes -- 256
until 2026-10-17, which GLM-5.3's MTP chain, ~110 passes a 256-token answer,
never reached on a new entry -- and a DSpark reply of 128 tokens makes ~50). Through the app the speculative modes
are the default, and the Benchmark screen sends its requests to the entry as
the app launches it, so the records follow them; it took test runs forced to
one token a step to leave every entry at one-token points (2026-10-14), where
DeepSeek V4's plan, 142,114, ran DSpark's verify blocks ~0.6-2 ms slower a
block than the 167,89 its next DSpark runs planned (about 3% of its decode),
while GLM-5.3's and Qwen3.8's plans from their speculative points measured
within noise of their one-token ones.
The read speed a record keeps is the fastest its machine's bind has measured:
the probe read the Studio at 365 GB/s on most launches and 1,127 on some, the
MacBook Pro at 284-634, and the plan had moved with whichever the last launch
got (2026-10-14). Memory that read 1,127 once does not read a third as fast the
next launch, so a slow reading is the probe's state at load, and the plan
divides an expert's bytes by the figure kept.

The prefill figure is the GPU's own since the 2026-10-14 change (2026-10-14): the engine
takes a rank's time per row from its GPU's gate arrivals (a shared-event
listener on each big gate), not from its gate thread. With a chunk in halves
the early rank's gate thread waits through the other half's compute, so its
time between gates read 1.5-2 ms a big gate whatever the rank held, and the
prefill table swung side to side from run to run (GLM-5.3 at 287,1, then
142,146).

## The engine is the authority

This program starts the engine, hands it a request, and reads what it prints. It
is not the authority on what the engine can do, and every time it has behaved as
though it were, the product was worse for it:

- **The flag list.** A table here named the engine's flags. The engine documents
  37 and 33 of them had no path through this program at all — `--nothink`,
  `--mtp-exact-sampling`, the diagnostic flags, everything added to the engine
  since the table was written. A setting named `extra_args` is split into words
  the way a shell would have split them — `'`, `"` and `\` group and escape, and
  nothing else does — and the engine accepts or refuses them. Nothing here
  curates that list. The engine is asked before the launch, not by dying in it:
  the engine binary runs with only those words and `--help --help`, a word it
  answers `unknown option: X` to is left out of this launch and said in the log
  (`launch: this model's extra arguments name X, which this engine does not
  take`), and the question is asked again until it accepts the rest. The
  setting stays as written. An entry saved with a flag only a build from another
  branch knew (`--dist-decode-profile`) exited with code 2 at every launch while
  an agent's requests reloaded it.
- **The switches without flags.** The engine reads its tensor-parallel switches
  from its environment (`tp_split_switches`, ds4_tp.c). A model's `tp_kda_split`,
  `tp_dense_split`, `tp_vocab_split`, `tp_attn_split`, `tp_shared_split`,
  `tp_delta_split`, `tp_row_split` and `tp_reduced_merge` hold `on` or `off` (empty is
  the engine's default) and are set on its engine as 1 or 0 before exec
  (`engine_launch_environment`); they travel with the entry, so every rank of a
  world is given the same, which the engine's hello requires. A model's
  `extra_env` holds the engine's other variables as `NAME=VALUE` words -- its
  diagnostic switches, the gate profile and the pipeline's decode profile, have
  no flags either -- and every `DS4_` word of it is set the same way; any other
  name is left out.
- **No shell.** The engine's command line, the fetch's and the catalogue's are
  argv arrays now: `execv` with words, not a string handed to `/bin/sh -c`. The
  string was assembled by hand and quoted by hand, which was already wrong twice
  (`--ctx` was not quoted at all; a `'` in a value ended the word it was in), and
  the operator's own arguments were passed as written *because* in a shell a
  command line can run commands — so a write to the registry could run anything
  as this user, on every machine in a launch. A value is a word now, and a `;` in
  one is a character the engine reads. A program with no `#!` still runs through
  `/bin/sh`, the way the shell would have run it.
- **The limits.** A request body was copied into 8 KiB and cut off there, so a
  conversation with a system prompt and a tool list arrived as half a JSON object
  and the engine answered "invalid JSON request". The configuration package a
  worker is sent was kept in 2048 bytes, the engine's command line in a fixed
  string that dropped flags silently when it filled, and the fan-out bodies and
  peer replies in arrays. All of them grow now. Where the engine has a limit it
  answers for it in its own words; a second limit here is a guess about a program
  this module does not own.
- **The numbers.** A model's file size is not what it costs: a Qwen file carried
  a 95 GiB n-gram table that the engine keeps out of the weight mapping and reads
  from the SSD, and the console refused to launch a model the engine runs.
  Where those rows are read from is the model's `ngram_tables` (`ram` or `ssd`,
  empty for the engine's own rule), passed as the engine's
  `DS4_DISK_TABLE_CACHE` (`1` warms the whole table into the page cache,
  `touched` keeps only the rows prompts touch; an entry's own `extra_env` naming
  the variable wins). A launch body's `ngramTables` replaces the entry's for
  that run and is passed to every machine it starts; a plan request naming it
  puts it in the plan's body. With `ram`, the plan refuses a machine whose
  own share of the weights and the tables it opens pass 70% of its RAM, and
  marks the issue `ngrams`. The 70% is the engine's own budget for warming a
  table (`ds4_disk_table_mode_for`), but the engine's own sum for Default counts
  the whole file's resident weights on every rank and stage; the plan counts what
  each machine holds, so a split is not refused for weights a machine never maps. A machine opens every table in a tensor run and in a Qwen3.8
  pipeline stage; a V4.1 stage opens the table of layer 1 or 14 when it holds
  that layer, each sized from the file's `engram.rows` at 264 bytes a row.
  The engine's own line for each table (`... GiB through the page cache,
  warming in the background`, `... only the rows prompts touch`, `... read from
  the SSD uncached`, `... read from the leader`) is read off its output, and
  `/instance` carries `diskTables` (`table`, `gib`, `read`: `memory`, `ssd`,
  `ssd uncached` or `leader`) while the model runs; a benchmark keeps it with
  each machine's instance. The
  engine's own documents state the rule and the figure; this code mirrors them
  and says where they came from. The routed experts are the other number that
  matters: tensor parallelism maps every dense, attention and router tensor in
  full on every rank and splits only the expert blobs, so `/models` carries the
  experts' own bytes (`expertBytes`) beside the resident ones — summed from the
  tensor directory's offsets, since a GGUF entry names no size and the engine's
  type layouts belong to the engine — and zero for a dense model, which really
  does split everything. A pipeline stage is the third: the engine maps the
  token embedding on the stage that starts at layer 0, the tensors of the
  stage's own layers, and the output head on the stage that ends the model.
  A pipeline coordinator binds and maps the head from its full file even
  when another machine runs the output; a stage with both roles counts it only
  once. Intermediate workers and Co-Prefill helpers do not map a head.
  `gguf` carries `layerBytes` (one figure per trunk layer), `embedBytes` and
  `headBytes`, measured from the same offsets. `embedHeadOverlapBytes` measures
  the intersection of the embedding and projection payloads when their mapped
  spans can be merged. The engine keeps Q4_K and MXFP4 tensors of at least 2 GiB
  isolated (`model_map_span_vec_include_one`). An intervening isolated span can
  prevent a merge, so the overlap is not reported when the tensor directory
  cannot rule that out. For that case or an older peer's missing field, the
  estimate assumes no overlap but the mandatory lower bound allows for it.
  The planner reports insufficient memory only when the mapped payload lower
  bound (without directory padding) and the known Muse or V4.1 graph overhead
  prove a shortfall.
  Tight two- and three-machine plans check every worker order and supported
  cut if the usual split does not fit. For more machines the search is
  bounded: when it finds no safe split, the plan says that without claiming
  the machines lack enough memory.
  Where only the estimate is over, the plan warns and keeps a valid split.
  The engine's disk-only tables
  sit under a layer's name and are left out, and the MTP blocks past the trunk
  are bound only for a whole-model load. The fields are absent for a file with
  more than 256 trunk layers, or one whose directory could not be walked, and
  the console prices that file by its old estimate. A stage's cache and
  buffers are the fourth: `gguf` carries `shape`, the file's own keys under the
  names it gives them less its `<arch>.` -- every integer or boolean key, every
  integer array of at most 256 entries (`attention.compress_ratios`,
  `layer_types`, `attention.sliding_window_pattern`, V4.1's source-layer lists)
  and the token table's length as `tokens`. A vision sidecar's
  `<arch>-vision.` keys are not the model's and are left out. Each family's
  engine checks a file's keys against the shape it runs before it plans, so
  the planner sizes every stage from these and from no table typed for the
  models one desk holds (`stage_caches`, `stage_buffers`, V4.1's and Muse
  Spark's graph laws); the numbers it writes as numbers are the engine's own
  literals and format constants, named where they come from. GLM-5.3 Flash's
  cache was 2.92 GiB at 262,144 tokens, as the engine planned it (2026-10-27), where the KV law
  beside it had priced about 18, and its buffers 5.93 where the 8 KiB-a-token
  law said 2.00 (Qwen3.8's 11.24). A V4 or Qwen3.8 stage is priced at the whole
  model's cache and buffers, because the engine admits it so; GLM, Muse Spark,
  HY4-Flash, Ergo, and DeepSeek V4.1 give the engine each stage's own slice
  (`slice_context`). `POST /plan/stage-bytes`
  answers every family's for a grid the engine prints for itself from a header
  copy (`ds4/tests/family_graph_bytes`, `deepseek41_graph_bytes`,
  `muse_graph_bytes`, each printing the same `shape`), and the console's suite
  holds them to it to the byte. A file without `shape`, or whose keys name no
  family's shape, keeps the law. Beside them each stage carries the files its
  command line maps, as the engine counts them in its plan line's companions:
  the vision encoder with the server's 512 MiB image cache on the stage that
  embeds (a pipeline's coordinator, every tensor rank, a single machine), and
  the drafter where engine_ds4.c passes it (every stage of a GLM pipeline with
  DFlash, V4's and V4.1's head stage with DSpark, a single machine, every rank of a
  tensor world but a V4.1 worker), each at its file's bytes from the scan.
  Measured beside the engine's own lines (2026-10-27): V4 alone 5.58 GiB of
  DSpark and 0.87 of encoder with the 0.50 cache, 6.95 in all; Muse Spark 2.03
  and 0.50, 2.53; V4.1's coordinator 0.90 and 0.50, 1.40; each full GLM-5.3
  stage its drafter's 2.50. A file's bytes stand for its mapped span, which
  leaves out a header of a few MiB; a drafter the engine then drops (one that
  does not match its target) is priced anyway, which only makes the plan warn
  early; a file no listing names is priced at nothing. A further batched
  session is priced as the engine's admission prices one
  (`stage_more_session_bytes`, ds4.c's "+ N more sessions"): its cache and
  buffers less the prefill workspace the first session holds for all of them,
  which GLM-5.3 Flash, the full GLM-5.3, Qwen3.8, Muse Spark, DeepSeek V4.1,
  and HY4-Flash share across single-machine, tensor, and pipeline stages
  (`stage_shared_workspace`, `muse_shared_bytes`, `ds41_shared_bytes`, and
  HY4's workspace law; Co-Prefill helpers stay single-session); a V4 stage's buffers
  already leave its shared workspace out. DeepSeek V4.1 with DFly2 also counts its
  one-time Q4 draft-head and attentive-correction copies (`ds41_dfly_q4_bytes`) on
  the drafting rank or tail stage and its per-session verify and DFly2 state
  (`ds41_spec_session_bytes`) on every stage and session. Each GLM session, the first too,
  adds what the engine allocates for it beyond the grid
  (`stage_session_extra_bytes`): on a tensor world its rows' exchange
  buffers, the prefill rows' hidden state once for each rank, and where the
  entry drafts with GLM-5.3 Flash's own MTP chain outside a pipeline and SSD
  streaming, the drafter's own buffers (the draft layer's cache, three copies
  of the recurrent state a speculation keeps, the chain's verify rows, the
  prime's tokens), with the prime rows the sessions share on the first
  alone; where the entry drafts with DFlash and no MTP chain takes over (a
  GLM-5.3 Flash pipeline, the full GLM-5.3 alone), the drafter's buffers on
  the stage that holds the output (`glm_dflash_stage`, the drafter's keys
  from its file's header in the scan): its feature and context rows at the
  prefill chunk, its ring, its block rows, and the recurrent state and stash
  of that stage's own layers. A machine admits a second batched session at that price and every
  later one at what the second took, or at that price where it is larger. A further GLM-5.3 Flash session
  measured 8.44 GiB against its plan's KV 2.92 + buffers 5.93 when each
  session kept its own workspace (the Studio, 2026-10-27). Where a file's layers
  were not measured, the fallback prices a stage as the file's average layer,
  the last stage at 1.7 times that (`TAIL_LAYER_FACTOR`) and one more layer for
  the head: a rate measured on one mixed-quant V4 Flash file whose last layers
  carry Q4K experts, which priced a V4.1 tail, whose forty layers all weigh the
  same, 70% over what it holds.

- **The roles' own rules.** A tensor-parallel worker is dialed by nobody: the
  engine refuses a listening port on one outright — "--role worker
  --tensor-parallel must not use --listen", exit 2 before a single weight is
  read — so a port a worker's body carries is not passed on: the worker it
  would have killed at argument parsing is the one the leader was waiting for,
  and "tensor parallelism never starts" was a leader waiting at `waiting for
  worker on 0.0.0.0:9911 ..` for a worker that had already died. The world
  size is the leader's alone: `--tp-workers` is passed to the leader's engine
  and to nobody else's, because the leader counts its workers from it and
  every worker adopts the number from the leader's hello — and the engine's
  default is a world of two, so a plan of three machines that does not say
  three runs two of them. A pipeline worker is the opposite: it is the link
  the next rank dials, so its port is real and is passed. A coordinator is
  never told a coordinator — "--role coordinator must not use --coordinator" —
  and a field read off the wrong line of the body used to tell it one: the
  name of a key is now told apart from a value that spells the same word.

**The launch is passed through, not approved.** The console counts what a model
would take and what a split would need, and it *says* those numbers beside the
button; it does not refuse on them. Whether a run fits is the engine's answer,
and a page that blocks a launch on its own arithmetic is vetoing a program it
does not contain — which is how a model the engine runs came to be
un-launchable. The counts stay because they are useful before a long load; the
refusal is gone.

What this program *does* own — placement, the registry, readiness, the relay, the
update loop — it owns outright, and says so where it decides something.

## What it does not do

- **No authentication.** `--allow-control` is on, so anything on this network can
  start and stop models here, and a machine that advertises itself can claim a
  newer build and have this one install it. On a trusted LAN that is the trade;
  anywhere else it is the reason to add a token before shipping.
- **No engine.** It starts the engine as its child with the engine's own flags,
  and everything it knows about a run it learned from that child's output.
- **No page when nothing is loaded:** `/state` answers `503 no_model`, which is
  the contract the console is written against.

## Things that went wrong, and what they left behind

- **A launched engine inherited the socket of the request that launched it.** The
  reply had been sent, the connection never closed, and a peer waiting for the end
  of the reply waited the full receive timeout: a Launch answer took 36 seconds.
  Accepted sockets are `FD_CLOEXEC` now, and the client stops at `Content-Length`
  rather than at the far end hanging up.
- **A worker's readiness cannot be its port.** It never opens one. The state sat
  at `starting` until the 900-second budget ran out, over a machine that was
  decoding its slice, and then called it failed.
- **A coordinator's readiness cannot be its port either.** Its API answers before
  its route is complete, so a pipeline run read `ready` with a layer missing and
  every chat posted into the gap came back `distributed route incomplete`. The
  route decides now: every machine the launch named, as that machine's own
  supervisor reports it.
- **Ready was the end of the watch.** Nothing asked after a run's workers once
  it was ready: the Mac Studio's V4.1 worker was ended by a SIGTERM
  mid-answer, its supervisor wrote `failed`, and the MacBook Pro's coordinator
  went on reading `ready` while every chat was answered `distributed route
  incomplete: missing layer 14`, with the console naming no machine. The leader
  watches its workers for as long as the run lives now.
- **An engine an earlier run left behind held the machine, and nothing could
  start.** A tensor world that failed left its coordinator alive still holding
  `/tmp/ds4.lock`, and every launch after it was refused with "another ds4
  process is already running"; the bring-back that follows a test waited its
  half hour out and gave up, so the machine stayed idle until someone started
  the model by hand. A stop now waits for the engine to be reaped after the
  kill instead of leaving it to go on its own, and a launch clears an engine an
  earlier run left holding the machine before it forks.
- **A test supervisor killed the machine's live run.** The launch's clearing
  killed any `ds4` process holding the lock, so a supervisor the suites start,
  launching its fake engine, killed the real engine of a run another supervisor
  served: a tensor pair's worker died with code 137 18-23 s into every
  self-improve round's supervisor suite, and its leader reported the link to it
  failed. A launch now clears only an engine whose parent is this supervisor,
  one of its own earlier runs; an engine an earlier supervisor left behind is
  stopped at startup from the pid records, and any other holder is left alone
  and named in the log. The lock is the one the engine takes: `DS4_LOCK_FILE`
  when the supervisor's environment sets it, `/tmp/ds4.lock` otherwise.
- **A launch forked an engine that could only exit.** When a tensor run lost a
  worker, its supervisor answered `failed` while the killed engine was still
  unloading its map and holding the lock; a client that read `failed` as off
  launched again, the clearing's ten seconds ran out, and the new engine exited
  at once with "another ds4 process is already running", taking the whole run
  with it. A launch now waits up to 45 s for an engine of its own that it
  killed and up to 10 s for any other holder, and when the lock is still held it
  refuses with 409 naming the holder's pid instead of starting an engine the
  lock would refuse. A stop's wait for a killed engine to be reaped is 45 s too.
- **A launch that was refused had already changed the machine.** A launch took
  the instance before its later checks, and giving it back cleared less than it
  had written: the refused launch's run id and benchmark id stayed on
  `/instance`, a `failed` run became `off` with its error and its lost machine
  gone (which reads to the other machines as a person's stop, not an accident),
  and the run it stopped last was forgotten. A benchmark's launch forgot the
  model a request would bring back, and a launch set that record's context,
  before the engine was forked; a launch carrying `failoverFrom` stopped the run
  it named before its own model, split and slice were checked, so a refused one
  left nothing serving. A launch now keeps what the instance held and puts all
  of it back when it is refused after taking it; the run named in `failoverFrom`
  is stopped only once every check before the instance is taken has passed; the
  reload record and the idle limit are touched once the engine is forked (the
  slice check no longer sets the record's context); and the draft defaults are
  written after the busy refusal, not before it.
- **Stopping a fetch stopped the model.** The fetch's child kept the supervisor's
  own SIGTERM handler until it ran the fetch script, and a package that brings a
  companion (Qwen3.8 with its vision encoder) waits in that child while its first
  file comes down. `DELETE /models/download` sent it SIGTERM, and the handler did
  in the child what it does in the supervisor: it stopped the engine it had been
  forked beside, logged `the model stopped: this supervisor was told to quit`, and
  removed `child.pid`. The fetch's child takes the default action for SIGTERM and
  SIGINT before anything else now.
- **A check of the engine's lock could stop an engine.** A launch checked the lock
  by taking it for an instant; an engine starting in that instant on the same lock
  path found it held and exited 2, and two supervisors checking together each
  logged the other as its holder. The check asks the kernel who holds the lock
  (`fcntl(F_GETLK)`) and takes nothing.
- **Wall-clock build times made two installs of one build look ordered.** The same
  commit is now the same build, and the epoch is the commit's time, not the
  compiler's.
- **`make` compares whole seconds,** so an edit made in the same second as the
  last build is invisible to it. `make -B` when in doubt.
- **A registry held by value was 1.6 MB on a 512 KB thread stack** — a bus error
  on the first request, `/health` included. Entries and values are heap-allocated.
- **`json_field` wrote a non-string value without a terminator.** The string case
  ended the value; the number case only trimmed, so `"ctx":8192` read into a buffer
  that had held a longer value before it came back as `8192` followed by the old
  bytes — a context of `8192/tmp/…/model.gguf`. Any caller with a zeroed buffer
  never saw it. Every value is terminated now.
- **A refused transfer overwrote the settings of the one in flight.** The route
  wrote `g_pull.settings` before `start_pull` decided whether a transfer was
  already running, so the companion requests a leader sends first — which carry no
  settings — wiped the context, the projector and the draft off the model transfer
  they were queueing behind. The entry that landed was registered and launched
  without them, and the only error reported was to the request that had been
  refused. The id and the settings are written with the transfer now, under the
  lock that starts it. The suite sends a second request into a held transfer.
- **A pull from a machine named by its `.local` name took eighty seconds before its
  first byte.** `getaddrinfo` answers such a name with an IPv6 address first, and a
  blocking `connect` to one that does not answer sat on the kernel's minute-long
  patience before the IPv4 address was tried — the console read `starting`, zero
  bytes, for a transfer that had not begun. The pull uses `connect_within`, the
  same bounded IPv4 connection the rest of the supervisor makes, and `dns-sd`
  answers are read as they arrive instead of after the three-second deadline.
