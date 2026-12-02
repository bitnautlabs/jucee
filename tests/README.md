# Tests

The end-to-end suites for the supervisor and the console, and the stand-ins they
run against. None of them loads a real model or starts a real engine: the
engine is judged by runs through the installed app (`CONTRIBUTING.md`, "E2E is the
arbiter").

## Suites

### `supervisor_c_test.sh`

The C supervisor, checked from the outside: the numbers, the flags and the
routes, against the fake engine, with no real model. `make -C supervisor test`
runs it, then `node_loss_e2e.sh` and `app_update_e2e.sh`. Every run writes
`tests/out/supervisor-failed.txt`: the sections that failed, the sections a run
that ended early never reached, and either e2e script that failed or did not
run. `make -C supervisor test RERUN=failed` runs only those, and writes the file
again from what that run left.

### `c_supervisor.sh`

Runs the C supervisor where the checks expect a supervisor. The checks pass the
engine's own flags (`--supervise`, `--self`, `--dashboard-dir`, `--models-dir`,
`--registry`, `--host`, `--port`), and this binary accepts those names, so this
is the whole adapter. Running the checks through it is what "the console cannot
tell the difference" is measured against.

It builds first: a stale binary reporting a missing feature is a trap this
project has fallen into three times, because make compares timestamps in whole
seconds.

### `console_ui_test.sh`

Drives the console in a real DOM, against the real binary. The page is pointed
at whatever server happens to be running and has to be honest about each, so the
harness runs it in six modes (`console_ui_test.js --fixtures`, `--nomodel`,
`--live`, `--legacy`, `--plain`, `--readonly`): it must render from the fixtures
alone, so the design can be checked with no server; it must behave when the
writes really land on a supervisor; it must disappear entirely when the server
is not a supervisor; and it must call a server that predates the contract what
it is -- reachable, and silent -- rather than unreachable. The supervisor run
changes its registry, so it points at a copy in a temporary directory.

    tests/console_ui_test.sh [path-to-supervisor]   (default: tests/c_supervisor.sh)

It needs node and jsdom, installed once in the main checkout (`cd tests && npm
install`); a worktree uses that copy. Without either it exits 2 and says the
suite did not run, rather than passing a check that never ran.

Each run writes `tests/out/console-failed.txt`, one line a mode and suite that
failed (`fixtures topology`), and `MODE *` for a mode whose failure no suite
owns or that the run never reached. `RERUN=failed tests/console_ui_test.sh`
runs only those modes, each with `--only` its listed suites, and writes the
file again.

The test doubles' own step (`DS4_TEST_STEP`, 0.1 s) does not follow
`DS4_TEST_SPEED`: the progress bar is read on the page's own poll, a fetch that
finishes between two polls is a bar that never moved, and scaling the step with
the page's clock made the three live assertions that watch it climb fail. 0.1 s
a step is the shortest transfer the live suites can still see arrive.

### `node_loss_e2e.sh`

A machine that goes, checked from the outside: every row of `docs/NODE_LOSS.md`
that loopback can stand in for. A machine that is gone and a supervisor frozen
with SIGSTOP are the same thing from the network's side: nothing answers. So
each case runs two (or three) supervisors on this machine, each with its own
identity, launches a run across them with the failover table a console would
send, takes one of them away, and reads what the others did about it: the
sentence, the time it took, the run that carries on, and the answer that was cut
off.

    sh tests/node_loss_e2e.sh [supervisor-binary]

It ends by writing a report of every case -- what was expected, what was seen,
how long the loss took to notice -- to `$NODE_LOSS_REPORT`
(`tests/out/node_loss_report.md` by default), so a run can be compared with the
last one. `make -C supervisor test` runs it after the main suite.

### `app_update_e2e.sh`

The app update across the seam between its two owners, checked from the
outside: one supervisor stages the build another serves, and the installer the
app ships puts what it staged in place. The supervisor suite stages a build and
checks the manifest against the bytes it staged; the launcher's installer test
installs from a manifest it wrote itself. Neither hands one the other's work, so
a manifest the installer cannot use, or an archive that arrives as a bundle it
refuses, passes both. This runs the whole path once, with a sealed fixture, and
checks the rule the two share on the way in: a model that is running holds the
update back (`docs/APP_BUNDLE.md`).

    sh tests/app_update_e2e.sh [supervisor-binary]

No real model and nothing left running. Each supervisor and the installer get a
home of their own: the stage, the update log and the installer's unpacking
folder all live under `$HOME`, and an earlier version of this check ran the
installer in the operator's, writing its log and emptying its folder. `make -C
supervisor test` runs it after the main suite.

### `fastest_route_e2e.sh`

Two machines talk over the fastest connection between them, whatever they say.
Run on a machine with a cable to a peer, against that peer's running supervisor.
It starts a supervisor of this build beside the installed one (its own port,
home and models folder; it advertises nothing and starts no engine), lets it
find the peer, and checks what it chose against speeds it measures itself with
curl, one interface at a time.

    PEER=<peer address> FILE=<a model file the peer holds, ~1 GB> tests/fastest_route_e2e.sh

It leaves its measurements and the test supervisor's log in `$OUT`. The ways it
can be wrong, each one a check:

1. A slow interface on the same cable wins because the system lists it first. A
   MacBook Pro's one Thunderbolt cable to a Studio carries a Thunderbolt Bridge
   and an "Ethernet Adapter": a 186 GB model started across the adapter at 6
   MB/s while the bridge carries 6 GB/s (recorded by 2026-10-09). The route the supervisor publishes for
   the peer must be held to the interface the script measured fastest.
2. A cable wins because it is a cable. The adapter above is slower than Wi-Fi:
   the route is ranked against every way to the peer, network included, so the
   measured-fastest check covers this one too.
3. Requests keep going to the address the peer was found at. The route is
   published (`route` in `/peers`) and a model pull must come over it: the
   pull's own `via` must be the measured-fastest interface.
4. The pull is routed but slow anyway (the route is right in name and the bytes
   go elsewhere). The pull, timed from request to completion, must run at a
   quarter of the rate the script measured on that interface or better.

## Stand-ins

### `fake_model_server.py`

A model process that is only an HTTP server. `--supervise` treats the model as a
child process it launches, health-checks and relays to, and that control plane
is worth testing on a machine with no weights and no GPU, so this stands in for
the child: it takes the flags the supervisor assembles, answers `/health` so
readiness completes, and marks every payload it returns with
`"marker":"fake-child"`, which is how the tests prove a response travelled from
the child rather than being invented by the supervisor. It writes to stdout and
stderr as a real server would, because the supervisor captures that log and
shows it to the operator.

    fake_model_server.py --port 8123 --model /path/to/model.gguf [ignored flags]
    fake_model_server.py --port 8124 --dashboard-dir dashboard   # a plain server

### `v1m_server.py`

A child whose `/v1/models` is the whole point. The union test for `/v1/models`
needs a child that names ids the supervisor did not give it -- the engine's own
inventory is the authority on what a model is called, and a fixture that echoed
the registry would prove nothing about the union. `fake_model_server.py`
answers `/v1/models` with an empty list unless `FAKE_MODEL_IDS` names ids (its marker is what other tests assert on), so this one takes ids of its own and answers a chat request with them.

    v1m_server.py --ids a,b [--port N --model ... ignored]

It answers `/health` so readiness completes, and `/v1/models` with one entry per
id, shaped like the engine's own, so the union copying it verbatim is the union
copying the engine. A POST to `/v1/chat/completions` is answered with the ids
this child serves and the name it was asked for, so a test can tell which
machine's engine a request reached.

### `legacy_server.py`

A server that predates the console contract. Every engine server serves
`/v1/models`: it is the OpenAI-compatible surface and the engine's own
inventory. `/state`, `/supervisor`, `/events` and `/v1/feature-flags` came after.
A server built before them answers those with the same 404 body the real one
uses, and answers `/v1/models` as if nothing were wrong, because from its side
of the wire nothing is. The console is not looking at a dead process but at a
live one that has never heard of the page, and "unreachable" would send someone
to restart a working server; this file lets that be tested instead of asserted.

    python3 tests/legacy_server.py PORT
    python3 tests/legacy_server.py --model X --ctx N --port PORT   # under a supervisor

### `slow_file_server.py`

A machine that serves a model file slowly. The supervisor takes one transfer at
a time, and a request that arrives while another transfer runs must be answered
"not now", with the transfer in flight keeping the settings it started with. Two
megabytes over loopback finish before a shell can send the second request, so
this holds the first one open before its first byte (`--hold`), long enough for
the second to land in the middle of it. It can also hand the bytes over at a set
rate (`--rate`, bytes a second), so a transfer is caught half done: what a
machine says about a file that is half here is only testable while half of it
is.

    slow_file_server.py --port 8123 --dir /path/to/models [--hold 1.5] [--rate 1500000]

### `fake_downloader.sh`

A stand-in for `download_model.sh`, in the shape of its four contracts:
`--list-tsv`, `--list-tsv-parked`, `target --dir DIR`, and `target --dir DIR
--check`, which exits 3 with its reason when this machine cannot fetch the
target (the stand-in says so of a drafter that is not in DIR when DIR holds
`.no-numpy`) and 0 otherwise. Nothing here touches a network or a real
weight file. The download endpoints are about process control, progress and the
registry, and all three can be exercised by a script that writes a few hundred
bytes and prints a bar; the real one can only fetch 81 GiB, which no test may
start and no developer wait for. Matching `--list-tsv` field for field is the
point: the server parses the real script's output.

### `make_fake_gguf.py`

Writes GGUF files that are headers only, so a test can talk about a model
without owning one. The supervisor reads a GGUF header to fill in the registry
-- architecture, block count, trained context, size -- and refuses to launch
what it cannot read. Both halves need files: valid ones of several
architectures, a truncated download, a file that is not GGUF at all. Real
weights would make the same assertions and take a day to obtain, so the tests
write their own: a few hundred bytes of header, padded to a plausible size.

    make_fake_gguf.py <dir> --set smoke|console|trunk|exps|stages|cache

`console` is the set `console_ui_test.sh` uses. Padding is capped unless
`--full` is given; the size is displayed and compared against host memory,
never asserted to a specific number.

`trunk` also writes `Hy4-flash-Q4_K_M.gguf`, which is different: its header
carries the shape `hy4_graph_bytes.json` took from the real file, and its tensor
table carries the real file's offsets, one tensor for each block, the embedding,
the head and the Engram table. The file is sparse, with the real file's data size, so the
supervisor measures the same layer bytes it measures on the real file, and the
planner prices the same stages.
