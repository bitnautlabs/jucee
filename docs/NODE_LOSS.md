# When a machine goes

A run spread over machines is only as alive as its least alive machine. This
document is the authority on what happens when one of them goes — crashes,
loses power, loses its cable, sleeps, is quit — at every moment of a run, under
every strategy: what the engine does with the request in flight, what each
supervisor decides, what the console says, and how the model comes back.
`docs/TOPOLOGY.md` and `docs/CONSOLE.md` hold the drawing rules; this holds the
behaviour, and the E2E block `== a machine that goes ==` in
`tests/node_loss_e2e.sh` is where each row below is exercised (an unfiltered
`make -C supervisor test` runs it; `SUP_TEST_ONLY` leaves it out).

## The rules

**Every loss is noticed in bounded time, by two layers.** A machine that is
gone sends nothing — no FIN, no RST — and a socket that waits for it waits for
ever. So:

1. **The engine** keeps every connection between machines (pipeline control
   and data, tensor control and data) under TCP keepalive tuned for a LAN:
   first probe after 5 s of quiet, one every 2 s, dead after 3 unanswered
   (11 s), and a send whose bytes nobody acknowledges is dropped at 10 s
   (`TCP_RXT_CONNDROPTIME`). The kernel's default is two hours of quiet, which
   is how a request could hang on a machine that had lost power. Keepalive is
   answered by the far kernel, not its process, so it costs nothing on a
   healthy link and does not mistake a long prefill for a death.
2. **The supervisor** asks each machine of its run for `/instance` every two
   seconds, with five seconds for the answer, and calls the machine lost when
   it has not answered for `--lost-after` seconds (20 by default). One dropped
   poll is a busy link; ten in a row is a machine that is not there. When this
   machine's own engine has already reported the link to that machine broken —
   a tensor worker's engine reports `failed` the moment its leader's connection
   closes, a pipeline worker's engine reports `connecting`, a coordinator's
   reports `routing` — two silent polls are enough: two signals do not come from
   one busy link, and the window is for a machine that is only quiet. The
   engine's state usually arrives first, and the sentence shown quotes it. Each
   state comes on every path to it: a stage the coordinator drops because its
   part of the route failed reports `connecting` as much as one whose socket
   closed, and a tensor world failed by the GPU's gate wait reports `failed` on
   every rank, whether the request had failed already or not. A route reported
   complete again ends the two-poll rule: a link that broke and healed does not
   speed up the next silence's verdict for the rest of the run.

   **A machine that answers somewhere else is not lost.** Before a silence is
   counted, the watch looks for the machine at the address the peer store holds
   for its node id — the store's probe tries every address the machine
   advertises and adopts whichever answers, so within a round of the link
   changing it knows the way there that is up. The Thunderbolt address the
   launch used stops answering when the cable is pulled; the same supervisor
   answers at its Wi-Fi address, and the run keeps its stage there instead of
   being handed to a plan made for a machine that is truly gone — a plan that
   may not fit anywhere, which is how a pulled cable ended a run with
   `Single needs 278 GiB of weights` (2026-10-23). The watch polls the working address from
   then on, and a worker's watch of its leader asks the store the same way.
   A machine that answers nowhere is lost as before, and the window still
   bounds the looking.

**An accident hands the model to the machines that are left; a person ends
the run.** A machine whose engine *failed*, or that stopped answering, is an
accident, and the run continues on the survivors when they can hold it. A
machine that reads `off` (somebody stopped it there) or is running another run
(somebody launched something else there) is a person's doing, and the run ends
without a failover, because carrying on would overrule them. Stop pressed on
any machine of the run stops every machine of it, as it always has.

**The plan carries the failover; the supervisors carry it out.** The plan
(`POST /plan`, supervisor/planner.c) sizes every split, so the launch's plan
includes, for every machine of the run, the launch the others would run without
it — Single when one machine is left, the same strategy over the survivors when
several are — with the same arithmetic the launch itself uses. That table travels in the launch
body as `failover`; each entry is either a launch body for a named leader, or
the plan's own sentence for why nothing fits (`about 152 GiB to load; Mac mini
can hold 41 GiB of weights.`). That sentence is the count. It does not end with
the streaming way-out the plan draws next to its switch: streaming is how a
launch that does not fit runs from disk, not how a lost machine comes back.
A failover is armed only for a plan with no
error and no size warning: an estimate warns a person standing at the button,
and an unattended relaunch has nobody to warn.

**Losses cascade as long as the survivors can hold the model.** When a failover
run launches across two or more surviving machines (for example 4 → 3 → 2 → 1),
the new leader recomputes and installs a fresh failover table for the surviving
set (trying the same strategy first, then Pipeline, Tensor, or the largest
fitting subset down to Single) and ships the new leader-loss entry to its
surviving workers. A second or third loss recovers the same way until nothing
fits on what is left.

**Multi-cable links degrade in place; co-prefill helpers shed in place.**
When two or more Thunderbolt RDMA cables connect tensor ranks and one is
unplugged, the ranks retire the dead cable, re-stripe onto the surviving
cable(s) (and re-home control/data sockets onto a live interface if needed)
without reloading weights, and report the degraded cable count to the
supervisor. When the last Thunderbolt cable drops while another interface stays
up, tensor fails over to Single (or carries on alone with `DS4_TP_DECODE_LEADER=1`)
if a single surviving machine can hold the model; when no smaller placement
fits, the engine falls back in place to TCP over the surviving interface
(`DS4_TP_TCP_FALLBACK=1`). When a co-prefill helper or its link goes down, the
leader sheds the helper cleanly and runs every layer itself without reloading
weights; when a co-prefill leader goes down and the model fits on the helper,
the helper fails over to Single.

**The answer in flight ends with the reason, never mid-word.** The request
that was being answered cannot be finished — half its layers, or half of every
layer, were on the machine that went. A streamed answer ends with an SSE
`error` event naming the machine (`Mac Studio stopped answering; the answer
was cut off`) and `[DONE]`; the console's chat keeps the text that arrived and
adds `The model stopped early: …` under it, and the message can be sent again
once the run is back. The console sends the conversation's prior messages with
each request (leaving out errored replies), so there is no server-side session
to rebuild.

**Requests during the failover wait for it.** A request that reaches the new
leader while the failover run is loading waits for it the way a request waits
for a model the idle clock gave up, and is answered when the engine is ready.

**A machine that comes back does not take its place back.** The failover run
keeps serving; the machine that returned is idle, drawn in the plan for the
next launch, and the original split is one press away. Growing the run back
would cut off whatever it is answering.

## Who acts

| what was lost | who notices | who launches the failover |
| --- | --- | --- |
| a worker | the leader's watch (`watch_run_workers`) | the leader posts the entry's body to the entry's leader — itself, or another survivor |
| the leader | each worker's watch of its leader (`watch_run_leader`) | the survivor the entry names as leader, on its own; the others stop their slices and wait to be asked |

The leader passes each worker the address of its own supervisor (`leader`)
and the one entry a worker can need — the run without the leader. A worker
asked to take a slice of a failover run while it still holds a slice of the
run that lost a machine stops that slice first: the new leader is usually
faster to ask than the old worker is to notice.

## Every case

`T` is the time from the loss. Numbers are the defaults.

### Single

| case | engine | supervisor | console | recovery |
| --- | --- | --- | --- | --- |
| engine crashes | gone | `failed`, the engine's last sentence | the bar says why; Launch | launch again |
| machine goes | gone | gone | other consoles draw it `offline` | none — there is no other copy of the run |

### Pipeline (two or more stages)

| case | engine, in flight | supervisors | console | recovery |
| --- | --- | --- | --- | --- |
| worker's engine crashes | the coordinator's socket is reset at once; the request ends with the engine's error | worker `failed`; the leader reads it within two polls and ends the run under that machine's sentence | bar: `Mac Studio: The model stopped while serving. Running on MacBook Pro alone.` (the sentence names the engine's last state and its exit beside it) | the failover entry for that worker |
| worker's machine goes silent (power, panic, cable, sleep, app quit) | keepalive drops the socket at ≤ 11 s; the request ends with the engine's error | the leader calls it lost at 20 s: `Mac Studio stopped answering` | the machine reads `offline`; the bar as above | the failover entry for that worker |
| leader's engine crashes | each worker sees `coordinator disconnected` and retries, slice still loaded | leader `failed`; each worker's leader watch reads it within two polls and stops its slice | bar on survivors' consoles | the entry for the leader, launched by the survivor it names |
| leader's machine goes silent | workers retry at ≤ 11 s | each worker calls the leader lost at 20 s and stops its slice | the leader reads `offline` | the entry for the leader |
| link blip shorter than 10 s | TCP carries it; nothing fails | polls missed, fewer than 20 s of them | nothing | nothing to recover |
| link out between 10 s and 20 s | the in-flight request fails; the worker reconnects when the link returns and the route is whole again | under the 20 s window: the run stands | the failed answer says why | the next request is served |
| a machine goes while the run is starting (loading, receiving weights) | — | the leader's wait calls it lost at 20 s: `Mac Studio stopped answering while loading layers 21 to output` | bar | the failover entry |
| somebody stops a worker at its own machine | the route breaks | the leader reads `off` and ends the run: `Mac Studio was stopped there` | bar | none: a person ended it |

### Tensor (two to eight ranks)

| case | engine, in flight | supervisors | console | recovery |
| --- | --- | --- | --- | --- |
| worker's engine crashes | the next gate fails at once; the world is marked failed; the request ends `tp: gate transport failed` | the leader engine reports `failed`, and that ends the run at once, naming the worker that is down | bar | the failover entry for that worker |
| worker's machine goes silent, decoding | the gate times out at 750 ms; world failed; request ends | as above, at once | bar; machine `offline` | the failover entry |
| worker's machine goes silent, prefilling | a prompt's gate gives up at 8.75 s (the 750 ms and a grace of 8 s for a rank still in a cold kernel or reading its Engram rows from disk); world failed; request ends | as above, at once | bar; machine `offline` | the failover entry |
| worker's machine goes silent, idle | keepalive at ≤ 11 s, or the next request's first gate | the engine's `failed`, or 20 s of silence | bar | the failover entry |
| leader's engine crashes | each worker's control read fails at once and the worker exits | leader `failed`; each worker's leader watch reads it | bar on survivors | the entry for the leader |
| leader's machine goes silent | each worker's control read fails at ≤ 11 s and the worker exits | each worker calls the leader lost at 20 s | the leader reads `offline` | the entry for the leader |
| link blip over 750 ms while decoding | world failed | the run is lost | bar | the failover entry. Tensor needs a link that does not pause; Thunderbolt does not |

**A leader that decodes alone carries on alone.** With decode on the leader (`DS4_TP_DECODE_LEADER=1`) the
leader maps every expert, so a failed world does not end its run. Its engine says `ds4-tp: the tensor-parallel
world failed; the leader carries on alone as one machine` instead of the line above, leaves the world for good
(tensor off, expert sharding suspended), parks every session to one machine, and keeps the ones whose state it
holds whole; a session whose state lay partly on a worker starts at token 0. The prompt in flight when the
world failed, at a gate inside a chunk or at the copy before it, is prefilled again alone from token 0 and
answered: the client sees a slower answer, not an error. The leader's supervisor reads that line, asks the
other machines to stop their part, draws the run as one machine (`tensorParallel` false) and relaunches
nothing; the failover table is not used. Without decode on the leader the rows above hold.
`DS4_TP_TEST_STALL=RANK:CHUNK` freezes one rank at a prefill chunk to make this happen on demand
(`ds4/docs/DISTRIBUTED.md`).

**A rank's queued gate waits end with its world.** Every gate of a tensor rank
is a one-thread spin on a coherent word the host releases, bounded at 1<<26
spins, and a block's waits are already encoded when a peer dies: before, each
spun out its whole bound in turn, and killing the engine does not stop
submitted GPU work — on 2026-11-07 a pair's world failed at 33K and the
MacBook Pro's killed engine held its GPU at 100% and about 118 GB wired for 12
minutes. The host now sets a timed-out word (one compare-and-swap per gate
kind) where it marks the world failed and when the TP service shuts down, so
every queued wait returns at once and a stopping rank's GPU work drains with
it. Measured 2026-11-08 (V4.1 MXFP4 pair, the MacBook Pro's half stopped
mid-decode): its engine gone and its wired memory 34 GiB at 0.7 s and 4 GiB at
1.8 s, while the Studio printed `peer disconnected during verify-block gate`
and `the tensor-parallel world failed`, answered its request with the error
and stopped its half in the same second.

### Across strategies

| case | what happens |
| --- | --- |
| two machines go at once (a run of three or more) | the first is recovered by its entry; the failover launch cannot reach the second, the silence rule ends it, and the run is over under that machine's sentence |
| the link between two live machines goes, and both still answer somewhere else (a cable pulled while Wi-Fi is up) | no loss at all: each watch finds the other at the address it advertises now and the run keeps its stage and its split, over the slower link |
| the link between two live machines goes, and neither answers the other anywhere (a partition) | each side sees the other silent and runs its own entry if it fits: two Single runs of the same model. With two machines there is no third to tell a partition from a death. When the link returns the console shows both strips; Stop one |
| a machine goes while the run is stopping | the stop asks it and moves on: four seconds to connect, the console gives each machine fifteen |
| the lost machine comes back | nothing loaded (a power loss took the engine), or its supervisor already stopped the slice when it lost sight of the leader. It reads `idle`; the failover run keeps serving |
| a person's request reaches the old leader after the failover | it is relayed to the machine now serving the model, like any request for a model served elsewhere |
| no failover fits | the run ends; `lastError` is the loss and the plan's sentence: `Mac Studio stopped answering. about 152 GiB to load; Mac mini can hold 41 GiB of weights.` |

## What the console draws

- The bar (it is for things that happened) says the loss once, on the poll
  that first shows it, with the recovery in the same sentence: `Mac Studio
  stopped answering. Running on MacBook Pro alone.` A run that could not be
  recovered says the loss and the plan's reason.
- The lost machine reads `offline` (silence) or `failed` (crash). It is not in
  the run: its rings are grey.
- The failover run is an ordinary run: its strip, its rings, its Stop. The
  instance it reports carries `failover: {lost, said}`, which is where the bar's
  sentence comes from on every console that opens later.
- The plan banner says `Next launch` over the original machines, as it always
  does while something runs; the original split is one press away once the
  machine is back.

## Checking it by hand

The E2E block freezes a supervisor with `SIGSTOP` to stand in for a machine
that is gone: from the network's side the two are the same — nothing answers.
What only real hardware shows is the engine's keepalive, because loopback's
kernel always answers. The drill, on two machines running a pipeline or
tensor run of a model that fits on either alone:

1. Start a long answer in chat.
2. Pull the Thunderbolt cable, or turn Wi-Fi off on the worker.
3. Within 11 s the answer ends with the reason; within 20 s the leader's log
   says `stopped answering` and the bar says the model is running on the
   leader alone; once loaded, chat answers again.
4. Plug back in. The worker reads `idle`; nothing else changes.

Run on 2026-10-11, MacBook Pro leading the Mac Studio, tensor over RDMA on the
Thunderbolt cable, `qwen38-q4k`, the cable pulled mid-answer (both machines
stayed on the LAN): both engines said the world failed at the pull; the
streamed answer ended with the reason and `[DONE]` at once; the MacBook ended
the run 2 s later and started the model alone 5 s after that (its own half did
not exit on SIGTERM — a lost run's engine now gets one second, not five); the
model was ready alone 17 s after the pull. The Studio's engine exited at the
pull, and its watch reached the MacBook over the LAN 10 s later, saw it running
another run and stayed idle. The 10 s of loading alone is the half of the
experts the MacBook did not hold, read from disk: a survivor that takes over
the lost half in place is the engine's next step, not this one.

The leader's side, the same evening: the Mac Studio leading, the MacBook its
tensor worker, Jucee quit on the Studio mid-answer. The MacBook's engine exited
the same second, but its watch waited out the whole window — 26 s — before
calling the Studio lost, and the model was ready on the MacBook alone 3 s later
(it was still in memory). That wait is what the two-signal rule above removes:
with this machine's own link already broken, two silent polls decide it, which
the E2E measured at about 7 s with a 60 s window (2026-10-11).
