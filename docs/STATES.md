# States

Every lifecycle the app keeps as an explicit state is listed here: its states,
the moves between them, which part owns it, the names it is sent under, and the
code that holds it. A lifecycle has one owner. The owner holds its state in one
value and changes it in one function, which refuses a move its table does not
allow and logs the refusal. The other parts read the owner's names and invent
none of their own. The supervisor suite's section "the states the code keeps
are the states this file lists" fails when a state or a move here differs from
the code.

## A run

Owner: the supervisor (`run_state`, `run_move` and `run_move_allowed` in
`supervisor/launch.c`). Sent as `state` on `/instance`, and read under the
same names from every other machine's `/instance` (`run_state_from_name`).

| State | Means |
|---|---|
| `off` | No engine, and none asked for. |
| `starting` | An engine is loading, or waiting for the rest of its run. |
| `ready` | The engine answers, and every machine of its run is joined. |
| `stopping` | A stop was asked; the engine has not exited yet. |
| `failed` | The engine exited, or the run lost a machine, without a stop. |

| To | Allowed from |
|---|---|
| `off` | `off`, `starting`, `stopping`, `failed` |
| `starting` | `off`, `starting`, `failed` |
| `ready` | `starting`, `ready` |
| `stopping` | `off`, `starting`, `ready`, `stopping`, `failed` |
| `failed` | `off`, `starting`, `ready`, `failed` |

A ready run reaches `off` only through `stopping`, and an engine that exits while
it is being stopped was stopped, not failed. A refused move is logged `run state:
<from> to <to> refused`. A request that arrives while the run is `stopping` waits
for the stop to end and is then answered as one for a stopped model.

The console labels exactly these five (`RUN_STATE_LABEL`). It asks one question
of them in one place each: `runUp` (`starting` or `ready`: the machines a run is
made of), `runHasEngine` (`runUp`, or `stopping`: an engine this machine still
holds), and `runStopping` (this page pressed Stop on a machine of the run and no
poll has dropped it yet). A machine a run waits for that has no instance of its
own is marked `awaited`, not given a state.

## An engine process

Owner: the engine (`ds4_status` in `engine/ds4_status.c`). It holds one kind and
one state, moves them in `ds4_status_move` against the table below, and reports
each move as one framed event on the private channel its supervisor hands it at
fd 3 (`DS4_STATUS_FD`). The supervisor publishes what it last heard on
`/instance.engine` (`kind`, `state`, `work`, `prefillRows`, `decodeTokens`,
`dropped`, `seconds`, and `failed` with the engine's `code` and `said`), and
logs each move `engine status: <kind> says <state>`. The channel is open for
every engine a supervisor starts (`DS4_ENGINE_STATUS=0` turns it off), and the
supervisor decides from it: a worker, rank or helper is ready when its engine
says `serving` or `seated`, a coordinator when it says `serving`, a stop is
waited for on `stopping`, and a leader carrying on alone is `serving_alone`.
A worker joining its coordinator and a coordinator's route completing are the
channel's alone: no line says either any more, so an engine that speaks no
channel stays `starting` there. Every disagreement between the run and the
engine's own state is logged.

| State | Means |
|---|---|
| `loading` | The process is up and has not begun to place itself. |
| `routing` | A coordinator is placing its workers. |
| `connecting` | A worker is reaching its coordinator. |
| `authenticating` | The link is up and the HELLO is being proved. |
| `awaiting_ranks` | A tensor leader is waiting for its ranks. |
| `binding` | The ranks are known and the engine is binding them. |
| `dialing` | A tensor rank is reaching its leader. |
| `linked` | The rank's link is up. |
| `bound` | The rank is bound to the leader's split. |
| `listening` | A helper is listening for its leader. |
| `seated` | A helper has matched its leader's fingerprint. |
| `serving` | The engine answers for its run. |
| `serving_alone` | A tensor or co-prefill leader carries on without a peer that went. |
| `leader_finished` | A rank's leader said it was done. |
| `stopping` | A stop reached it; it may be writing its cache. |
| `exited` | It left. |
| `failed` | It failed, with a code and what it said. |

The kinds: `single`, `coordinator`, `worker`, `stage`, `tp-leader`,
`tp-worker`, `tp-rank`, `helper-leader`, `helper`. Every kind may move to
`failed` from anywhere, and to `stopping` from any state it serves, is placing
itself in, or `leader_finished`; `stopping` goes to `exited` and nowhere else. A process
reports `stopping` and then `exited` on the way out, so a supervisor that
waits for it can tell a slow cache write from a hang.

| Kind | Its way to `serving` |
|---|---|
| `single` | `loading` → `serving` |
| `coordinator` | `loading` → `routing` → `serving`, and back to `routing` when a worker goes |
| `worker`, `stage` | `loading` → `connecting` → `authenticating` → `serving`, and back to `connecting` on a lost link |
| `tp-leader` | `loading` → `awaiting_ranks` → `binding` → `serving`, then `serving_alone` if a rank goes |
| `tp-worker`, `tp-rank` | `loading` → `dialing` → `linked` → `bound` → `serving`, then `leader_finished` → `exited` |
| `helper-leader` | `loading` → `connecting` → `serving` (or `connecting` → `serving_alone`), then `serving_alone` if the helper goes |
| `helper` | `loading` → `listening` → `seated`, and back to `listening` when the fingerprint no longer matches |

## The launcher's server

Owner: the launcher (`LauncherState`, `allows` and `move(to:)` in
`launcher/Sources/Jucee/Server/ServerLauncher.swift`). Shown on the menu's state
line.

| State | Means |
|---|---|
| `stopped` | No supervisor process of this app's. |
| `starting` | A supervisor was started and has not named its console. |
| `running` | The supervisor named its console, or an existing one was adopted. |
| `stopping` | A stop was asked; the process has not exited yet. |
| `crashed` | The process exited, or could not start, without a stop. |

| To | Allowed from |
|---|---|
| `stopped` | `stopped`, `starting`, `running`, `stopping`, `crashed` |
| `starting` | `stopped`, `crashed` |
| `running` | `stopped`, `starting`, `running`, `crashed` |
| `stopping` | `starting`, `running`, `crashed` |
| `crashed` | `stopped`, `starting`, `running`, `crashed` |

A refused move is logged `launcher state: <from> to <to> refused`.

## A request

Owner: the engine (`request_log` in `engine/ds4_server.c`). The supervisor keeps a
request from the `request` record the engine sends over the status channel
(`docs/ENGINE.md`, "Its records"): both the live figures and the finished one.

| State | Means | Line |
|---|---|---|
| `unopened` | The job has not reached its prompt. | |
| `open` | The prompt started. | `prompt start` |
| `closed` | The request ended, however it ended. | exactly one `finish=` |

`generate_job`, the one exit every request takes, closes a request still open
with `finish=cancelled` when the client went away and `finish=error error="…"`
when it failed. Each of a request's lines carries its number (`req=N`). The
supervisor keeps the open requests of the current run one by one under those
numbers (`requestsActive` is how many), each with its own figures; the idle TTL
holds while any is open, and an engine whose output ends with requests open has
each closed on `/requests` as an error.

A rewind says what it left: nothing to do, the state kept at the position, or
no state, so the next prompt is prefilled from position 0 — the engine logs
that last case (`rewind to position N kept no state`), which was silent before.
