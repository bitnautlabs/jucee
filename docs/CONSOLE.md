# The console

One page, eight views, no build step. `console/index.html`, `styles.css` and
`app.js` are copied into the app bundle and served by the supervisor from the
same origin as the API. This file is the contract: what each view reads, and the
rules the page is held to. `tests/console_ui_test.js` and
`tests/console_ui_test.sh` assert it — the first against fixtures, the second
against a real supervisor. One `ok()` per rule here, not per wording of the
rule.

Chat opens as ordinary model chat. The desktop app puts **Open Project in omp**
first beside the starter prompts or **Pick a model** when nothing is serving,
and moves it into the **Chat** header once messages exist.
Choosing a project folder opens omp in place of the conversation until it
exits. It uses the installed omp and its normal profile when available — passing
the bundled `jucee-models.ts` extension automatically if the user's `omp`
profile does not already have one installed — with the bundled copy as the
fallback. When Jucee is running a model, the app passes it as the session's
initial model; OMP's picker can still select any other model, and its saved
default is unchanged. The terminal draws
its own prompts and handles its own keyboard shortcuts, commands, approvals,
and session history. Changing tabs, opening a console menu or dialog, or closing
the console hides the terminal. Returning to Chat shows the same running terminal. The app waits
for omp to exit before automatically restarting for a staged update.
Browser consoles continue to show model chat.

## The design rules

**No placeholders.** A value nobody measured is not drawn — not as a dash, not as
an empty row, not as an empty chip taking a row of the chrome. A label with `—`
beside it is the same placeholder in a smaller font, so an unknown figure takes
its whole row out; a block with nothing to report is absent with it. A sentence
standing where data would be ("No active participants.") is the same fault.

**A wait is the mascot.** While the page waits on something it has no figure for
yet, it shows the jelly mascot bouncing (`jucee-bounce.svg`): the first answer
on the Topology screen, the network scan in Add machines, a reply in the chat.
There is no spinner and no "Loading" sentence. A state that is not known yet
is not drawn as its answer either: "No cluster here" appears only once the
server has answered and named no machine, never in the second before the first
poll lands, and the Cluster panel's count of machines and links waits for that
answer too instead of saying 0.

**Say it once.** One fact, one place on a screen. A message header that says
`deepseek-32k` and its button that says the same thing, a card whose second line
repeats its first, a plan banner that repeats the strip above it — each is a row
arguing with itself. If two places need the same fact, one of them is redundant.

**No coloured bar down the side of anything.** The bare left-stripe callout bar
is the shape every generated page has, and it says nothing the glyph or the
heading beside it does not. State is carried by a mark (a glyph, a dot, a
colour) and by words (a full-height quality tier column carrying the tier's
citrus glyph is a mark, not a bare callout stripe).

**A placeholder is a value's shape.** The grey text in an empty field looks like
something already in it and disappears on the first keystroke, so a field either
holds a real value — the id registration will use, the context the file was
trained at — or says the format it wants on a line of its own that stays. The
Models screen has no `placeholder=` on it: a field there holds something the
engine will be given — except its filter, which is a prompt, and the model's
name field, whose grey text is the header's own name an emptied field gives
the model back. A prompt is a
different thing and is the only place grey text belongs — the picker's filter,
the Models filter, the log search, the Requests search, the benchmark history's
search and the chat composer ask for something to type at, and none of them is
saved anywhere. A search box carries a magnifier and its prompt (`Search
requests`), a label only a screen reader hears, and the `/` key's hint only while
it is empty: the Requests and history boxes drew the word `Search` as a label
inside the box, where it read as the start of the query (`Search jkjkjk`). The machine's engine settings are the one
other exception, and it is written down where the page's rules live: a field
there holds the engine's own default as its placeholder, and an empty field sends
no override, so the grey text is never what gets saved (`docs/CONSOLE.md`).

**An icon control has no box.** A glyph is already a shape; a border and a fill
around it make it read as a form field among words. Hover is what makes it
findable. This is one rule for every icon control — two of them had
been unboxed by hand, one at a time, and drifted apart.

**Every control is quiet, and they are all the same shape.** Menus, fields,
buttons, the segmented controls and the toggles share one look: 6px corners
(`--r-ctl`), a soft fill (`--surface-3`), no outline until the pointer is over it
or a field is being typed in. A toggle that is on (Wrap, a picked prompt length or
preset on Benchmark, `Done` while the tests are open, the page of results shown)
is an accent fill with accent text, never an accent outline, which read as a focus ring the page does
not draw. A primary press (Launch, Download) keeps its colour fill, and an icon
control keeps no box at all. It was chosen from four drawn side
by side — square and outlined, soft rounded, pill and quiet — after a toolbar was
given rounded pills of its own while every other control stayed square: a
control's shape is one decision for the whole page, never a screen's.

**Every fold opens on one mark.** A fold's line starts with a small chevron that
points right while it is closed and down while it is open: `Details` on the
machine panel, `Advanced settings` on a model and on Engine settings (whose
chevron had stood alone at the card's right edge), `N other sizes`, a package's files, `What each
ran on`, `Launch settings`, a reply's `Thinking`. The report's `Launch settings` kept the browser's
filled triangle while the fold above it had the chevron, two marks for one act on
one screen.

**The chrome acts on this machine; the strip acts on the run.** The header's
button is about the machine whose console this is: `Launch` when nothing here is
running, `Stop` when something is, and that press stops the whole run. A run that
is entirely on another machine is stopped from the arrow beside that button,
which opens every run with its own Stop — not by hijacking this machine's button
and not by making the operator walk to the other machine's console.

**The button says its action as an icon.** Play to launch, a paper plane to
send in Chat, a square to stop, a spinning ring while a start or stop lands, an
arrow while the weights arrive, a clock while a launch waits for an unload, and
a mark for a model that cannot start (a companion, an unreadable file). The word
stays as the button's accessible name and its tooltip, so the state is still
said; every Stop in the app — the header, the run list, a blend row, the Models
screen's running-instance panel, Chat's composer (replacing Send in place while
a reply streams), and Benchmark's run bar — wears the same square. The word took
the width the model's name needed, and the panel's `Stop model` read as a
different control from every other stop (2026-11-15).

**A control that cannot act is disabled; the plan says why.** A press that cannot
go is refused before any request is sent, not reported afterwards as a failure.
When what stops it is the plan — a machine that cannot hold its share, a strategy
the engine will not run, the machine to lead on not answering — the reason is a
message in the plan itself, in the block that sizes the split and holds the
numbers, and it leads with what the strategy needs and ends with what the machine
has: `Tensor needs 44.9 GiB on every machine. Mac mini can hold 19.8 GiB.` Not a
tooltip on the control, which has no press to explain. And not the bar across the
top, which is for notifications — a lost connection, a model that stopped, an
action that failed, or a machine whose `host.gpuClamped` reports macOS holding
the GPU at low clocks while cool (amber warning naming the affected Mac(s) and
advising a reboot, keyed by affected machine IDs so dismissal holds across minor
clock/temperature jitter) — because a plan that will not run has not happened to
anything. Nor a second sentence beside the button.

**The engine decides what runs; the page says it in plain words.** Strategy
support, model families, flags, the numbers: all of it comes from the engine's own
behaviour, found in the engine's source before it is written down anywhere, and
the GGUF's `general.architecture` is what the page keys on because it is what the
engine keys on. What the page *says* is written for the person at the screen, not
quoted from the engine: what cannot happen, in their words, and what they can do
about it (`Co-Prefill works only with DeepSeek V4.1 Flash, Qwen3.8, GLM-5.3 Flash, Muse Spark, HY4-Flash and Amazon Ergo.`). A
sentence the user reads names no flag, function, log line or engine term
(hand-back, world, rank, slice, coordinator, wired limit, prefill rows); a
command the user can run to fix it is the one exception, given whole. When the
engine fails in a way the page did not foresee, the page says what happened to
the run in a sentence that names the engine's last state and its exit
(`The model stopped while loading; its engine last said routing, and it exited 2.`,
and from another machine `Mac Studio: The model stopped while serving.`), and
the engine's own last line stays in Logs, where whoever wants it looks.

**With one machine, Pipeline, Tensor and Co-Prefill are not offered.** They are ways of
spreading a model across machines, so with one machine the segments that spread a model are
hidden and Single is what is left; the plan, the banner, the card and the launch
body are the single-machine ones. Nothing explains it: "Pipeline behaves like
Single" beside a refusal was the page arguing with itself, and a control offering
a press it will not honour is the same fault in a smaller font. The control
follows the **plan** on every repaint — the machines this launch would use, not
every machine that answers — because a plan of one has nothing to spread, and
offered over one they took the press and the launch ran Single. A machine taken
out of the plan and put back by leading it leaves the plan as it was: a list that
happens to name every machine is no choice at all, and a list is matched against
the machines there are *now*, so one that joined later would be outside the plan
without anybody having said so.

**An estimate warns; a fact refuses.** A stage's weights are the file's own
layers when the registry measured them, and its cache and buffers the engine's
own arithmetic from the file's header (each family's, term for term), but that
arithmetic is the engine's own estimate of what it maps (a further V4 session
measured 6.43 GiB against its plan's 4.36), a file whose header names no shape
is priced by a law measured on one model, and the heavy-tail rate that stands in
for a file whose layers were not measured has been wrong — so a split the plan
calls short is a warning and the button stays live. A
machine missing, a shard that cannot fit, a strategy the engine does not support:
those are facts, and they turn the button off. So is a V4.1 stage that cannot
fit, because the plan counts it with the engine's own admission arithmetic.
A streamed footprint over the machine's ceiling also refuses, as does an
HY4-Flash context above 1,048,576 tokens. HY4-Flash's per-row expert mode is
available for Single and Pipeline, not for Tensor across machines. The picker
marks refused plans as unrunnable, and Benchmark uses its own planned context
and sessions, not the chat launch's verdict. A request that loads a model has
nobody at a button to read a warning, so on that path a warning refuses as a
fact does (`supervisor/README.md`).

HY4-Flash's sparse pool selection is priced once per process that runs sparse
attention, not once per session. The shared sort handles at most 32 score rows
at a time when the radix kernel cannot run. That reserve uses the full
configured pool width, including when a short suffix follows a long cached
prefix. The plan bounds two work planes independently of the GPU's threadgroup
limit and includes old buffers awaiting command completion. An expert-only
worker or a slice without sparse attention does not need this reserve.

An SSD streaming plan uses the selected files' tensor pages, derived weights,
and session workspace on each participating machine. Draft weights are charged
only where they stay resident. Pipeline capture followers are charged only for
their own captured layers; a Co-Prefill helper does not draft. The plan shows
how many sessions fit and refuses a known shortfall or missing required file
measurements. The engine checks the allocation at startup; the plan is not a
measurement of how much of the expert cache the running engine will retain.

**Pick the best, do not gate.** When the plan can see a choice that works, it
makes it rather than refusing the one the operator happened to be standing on:
a pipeline leads from the machine whose split fits, whichever console the press
came from.

**Numbers come from the engine's own record, or they are absent.** Tokens per
second from the record's decode rate, the prefill rate from its prefill rate,
the first token from its own `ttftSeconds`. A dashboard that invents a figure,
or divides two of them into a third nobody measured, is worse than one that
shows nothing.

**Words.** Labels are two to four words. A machine is `offline`, not `absent`.
The word for a thing is the word people use for it. Nothing is SHOUTED in
uppercase to compensate for being unclear. A mode is not spelled out twice.

**One vocabulary of marks.** The rings mean: blue dashed = leads this launch,
amber dotted = takes part without leading, grey = not used, green = is
serving now. A link that is not there is drawn broken (`--//--`). The key draws
the same marks in the same colours as the canvas, or it is a key to something
else.

**The picture is the run; the banner is the plan.** While anything is running the
rings, the rows and the card describe the run, and the banner says `Next launch`.
A machine that is serving must never read `idle` or `does not fit`.

**A launch elsewhere uses up the selection.** When the supervisor accepts a
launch whose run leaves this machine out — read from the plan that was launched,
not from the next poll, because a launch on this machine still fetching its
weights reads `off` — the picker goes back to no model: the
run is on the map, serving, and nothing plans the same model again on the
machines that are left. Before, the picker kept the model, and the next launch it
planned on what was left drew a red `Won't run` and `does not fit` over a launch
that had just worked. A run that includes this machine
keeps the picker on its model, as the poll picks it anyway. Picking a model again
plans the next launch as before. A machine a run leaves out reads `Idle` in the
side card, in the neutral style: red is for a plan the person picked, not for
sitting out someone else's run.

**A model can start beside a run.** While a run serves, a click on a machine
inside it shows that machine; a click on a machine outside every run picks it to
launch on, as it would with nothing running. The plan is then asked over the
machines no run holds, led from the one picked, so Single runs there and
Pipeline, Tensor and Co-Prefill spread only over free machines; the plan's panel shows under
the map, and the picker's red judges that plan. The main button reads `Launch`
for it and `Stop` again once a machine in a run is picked; every run is stopped
from the list beside it. A different model on each Mac is that, once per
machine: pick the machine, pick the model, Launch, then the next. There is no
second button for it: one way to pick a machine and a model is the picker's.

## The views

| tab | the question it answers | where its data comes from |
|---|---|---|
| **Topology** | which machines are running this, and what is each doing | `/peers` (this machine, each peer's own `/supervisor`, and the `/peers/links` stars this one forwards), `/state`, a peer's `host.interfaces` |
| **Models** | what could run here, and the one control that starts it | `/models`, `/models/scan`, `/models/catalog`, `/supervisor` |
| **Chat** | ask the loaded model | `/v1/chat/completions`, relayed by the supervisor |
| **Benchmark** | how fast and how well a configuration answers, and what each past run ran on | `/bench`, `/bench/sets`, `/bench/results?all=1`, and the plan the chrome already holds |
| **Metrics** | how fast, how much, how many | `/state`'s `engine.metrics` (its `samples`, `memorySamples` and `recent`), the host block of `/supervisor`, or a peer's `/supervisor` when that machine is selected |
| **Requests** | what has been asked and how it went | the same metrics, `recent` |
| **Logs** | what just happened | `/logs`, or `/peer/log` for another machine |

The rail lists them in this order, the order of the work: what runs and where
(Topology, the screen the page opens on and launches from, then Models), what is
done with it (Chat, Benchmark), then what is watched (Metrics, Requests, Logs);
the theme and the machine's Engine settings stand at its foot. Chat and
Benchmark sat below the three that watch, so the two things done with a running
model were the furthest down.

On a window wider than a phone the rail is a sidebar that names each screen
beside its icon: an icon alone had to be hovered before it could be read.
The button at its top folds it to the icons, whose names
come back as hover labels, and opens it again. The choice belongs to this
browser (`localStorage`, `ds4-console-rail`), and a sidebar nobody folded stands
open. On a phone the rail is the tab bar described below, and the button is not
drawn.

The model picker's button says the model's name beside its quality-tier icon
strip (and an inline Blend glyph for blends) and nothing under it: its size,
status, and remote storage location (`on <Mac>` for one remote holder, `on N
Macs` for two or more) are in the list it opens, and its launch progress
(starting, running, fetching) is the Launch button's icon and title. Only
offered runnable catalog packages carry a Pure, Fresh, or Squeezed tier badge;
parked or custom GGUFs use the neutral Local mark. The second
line it carried is kept for screen readers, not drawn.

The header holds the model picker, the strategy for the **next** launch, and the
one button that acts on the selection (Launch / Stop / Fetch), then the clock and
this machine's name. It names no screen — the rail
says which one is open — and carries no engine facts: the backend is always
Metal, the context is the run's and is said on its line, and the transport is
said only when a run is off Thunderbolt (`Not on Thunderbolt`, its title naming
the Macs whose RDMA is off), because that is the one case with something to do.
A machine dropdown beside the brand picked the leader a second way, against the
rule that the map picks it, and is gone. It is on every view, so an action's answer is
drawn where the action was taken. The strategy is one selection, asked once:
it is the `placement` the launch body is built from, so moving it moves the plan
on the Topology screen with it. It is not a field on a model — how a model is
spread is a fact about the launch, and a copy of it in a settings form was two
answers to one question with no way to tell which one a launch used.

**The strategy is one button that says `Auto`.** Picking a model already picks
its strategy (below), so the button names that pick `Auto`, and its menu lists
`Auto` first, then the strategies the plan offers, each its name and one line of
what it does (`One Mac runs it`, `Each Mac runs some of the layers`, `Every Mac
shares every layer`, `A second Mac reads long prompts`). The strategy Auto chose
wears a grey tick under Auto's; pressing a strategy makes the button say it, and
picking a model, or pressing `Auto`, goes back to the plan's pick. `Auto` is said
only when the plan made the pick: a pick the plan could not make (nothing fits)
leaves the strategy as it was and the button says its name. With no model picked
the whole button is off and reads `Auto`, as Launch is off: the strategy is
picked with the model, so a choice made before it would be thrown away. The button
never counts machines: how many Macs a plan spreads over is the plan line's
(`Tensor across 4 machines`), and `Tensor on 2 Macs` on the button was wrong the
day a third Mac joined. It was four named segments in a row: four words of the
engine's vocabulary in the chrome for a choice the page had already made. A
blend and a live run show their own strategy on the button, never `Auto`.

**The chrome is one row, or two rows that share their edges.** When the header
is too narrow for everything on one line (a container query on the main column,
so the rail's width counts; under 600 pixels), the model picker stretches so the first row runs edge to
edge — the brand, the model, the strategy, Launch — and the second row is the
status: the clock and the machine at the right. Wide, it is one row: the run
controls on the left, the clock and the machine on the right. On a phone the
clock and the machine share the brand's row. It wrapped wherever the flex line broke, the first row ragged on the
left and the second pushed to the right, and nothing lined up. Wider than that it is one row that never breaks. One chevron marks every control that opens a list — the model
picker, the strategy, the machine, the run list — because a text `▾` beside an
SVG chevron sat lower and smaller and read as a different control.

**The cluster's API address is on the Cluster panel, and one press copies it.** The
cluster API lists the models across the machines and directs requests to the
engine serving each model. When an answering cluster member holds the cluster's
shared mDNS name (`clusterHostActive: true`, default `jucee` -> `jucee.local`,
editable under Engine settings' Network card as **Cluster name**), every console
displays `http://<clusterHost>.local:<port>/v1`, which follows whichever online
Mac holds the name (preferring desktop Macs over laptops). Otherwise every
console falls back to the answering member with the lowest node ID, using its
Bonjour name and API port. When the set of answering members changes, every
console can pick a new endpoint. It is `http://<host>:<port>/v1` with no label — the `/v1` and the copy
glyph say what it is, and its hover says it is the whole cluster's — in the Cluster
panel's head, right after its title, because it is the cluster's address: beside
the machine's name in the header it read as that machine's own, as if each Mac
had an API of its own, and beside Launch it pushed the header onto two rows. The copy glyph
follows it; a press copies it and the
glyph turns green for two seconds, or red with the reason when the browser
refuses the clipboard. The network address from the selected member's interfaces
is the fallback when its supervisor has no Bonjour name. A page served over plain http on the network is not a secure
context and has no clipboard API, so the copy falls back to selecting a hidden
copy of the text, and when even that is refused the hover says the address. It was
nowhere on the page: the key was in Engine settings and the address was left to
the reader to assemble.

**Whether the next launch will run is said once, where it matters.** A refusal
is the plan block's first row: a band across the block's width, tinted red,
holds `Won't run` and the refusal's own sentence, because the Launch button is
off for it; a benchmark in progress is the same band in grey. Anything that does
not stop the launch is a mark at the end of the plan's line: `!` (amber) for
`May not fit` or `Ready, with a warning`, `✓` (green) for `Ready to launch`, and a
hover or a tap opens the word and the reason. A banner for advice took a full row
over every warning and pushed the picture down for something that changes
nothing. The reason is not drawn again under the bar; any further refusals and
warnings follow there. No model selected, no band and no mark.

**The panel says only what the picture does not.** The key (`In use`, `Model
share`, `Free`, and the three kinds of wire) is behind the info icon beside the
cluster's count, opened by a hover or a tap. The running line is one line: the
model, how it runs and on what, and its speeds; the machines' rows under it come
back only while one of them is not serving (loading, not joined, offline, or a
worker that is missing), because a serving machine's card already says so. The
plan's memory bar carries each machine's figures on its own segment, opened by a
hover or a tap, with the split's sentence; the line of machines under the bar
said the cards' bars again. The plan's `N of M machines take part` is left out
while the map is drawn, since the cards show who takes part, and kept when a
blend adds its own words or there is no map. Every one of these opens on a tap
as well as a hover, stays open across a repaint, and closes on a tap elsewhere
or Escape.

**The plan block says each fact once.** One line for the model: its name, then
how it runs and what it weighs (`Pipeline across 2 machines · 294 GiB · 40
layers`), the resident size the plan counts from; the file's size on disk and the
architecture are on the name's hover. The strategy is no longer a line of its own
in capitals. A Pipeline, Tensor or Co-Prefill plan puts its memory on the same line,
`50 GiB free of 368 GiB for the GPU` (or `… short of …` in amber), and under it
**one bar** as long as what the GPU may hold on every machine of the plan added
up: each machine's share end to end in its own colour, what is left grey. Under
the bar a line a machine — its name, its layers (a pipeline, in stage order) or its
experts (a measured tensor split), and its share of its own limit
(`MacBook Pro · layers 0–13 · 116 / 120 GiB`). That bar says the split, so the
sentence that used to say it (`Splits 40 layers into 2 stages (14 / 26)…`) is the
bar's text for a screen reader and its hover, and is not drawn a second time.
A Co-Prefill plan's line says which machine runs the model and writes every
answer, how many of the first layers of each prompt the other machine runs, and
what that count was sized from: the two machines' times a layer from the last
Co-Prefill benchmark, the two measured prompt speeds, or, with neither, that it
is half the layers, or fewer when the other machine cannot hold half.
It is the machine's memory guard ceiling and not the RAM because that is what
the plan sizes against (below); the rings keep the RAM. **The leader's KV cache in RAM is on the bar too.** Only the
machine that leads a run keeps its KV checkpoints — a pipeline's leader pulls
every stage's KV into one, a tensor leader saves its own session — at the size
of its own Conversation cache `In memory` engine setting, which each supervisor reports as
`kvMemCache`. It is drawn striped in the leader's colour right after the
leader's segment, counted inside the leader's share, and named once under the
bar (`KV cache in RAM · up to 16 GiB, on the leader`); the free figure then
drops `for the GPU`, because the cache is ordinary memory rather than wired.
Counting it inside the share overstates how tight the leader is, which is the
side to err on for memory it gives up. It is drawn only where the engine keeps
a checkpoint, which is every split of every family: a pipeline's stages each
write their part with the family's stage save (V4.1's `V4.1 pipeline stages do
not save session snapshots yet` is the single-session save, which a pipeline's
coordinator never calls; a Qwen3.8 pipeline stored 432.64 MiB for 9,803 tokens
in a run on 2026-10-18, once that day's change stopped the stop-token rewind that broke its save), and a
tensor leader writes one whole checkpoint, GLM-5.3's from every rank's heads
and a Qwen3.8 with its delta-net split on from every rank's v heads, Muse Spark's
from every rank's KV heads. A cache on
disk takes no memory and is not drawn. A Single plan has one machine and no bar, and a
machine that has not said what it can wire takes the bar out — the sentence is
then drawn as before. Notes that change the run (the image encoder) and every
warning and refusal stay, in full (`planMemoryRow`).

**Every run is stopped from the button, and only there.** Launch/Stop keeps its
one job: Launch, or Stop for this machine's run. While anything runs on the
network an arrow beside it, in its colour, carries the count (`Stop | 2 ▾`,
`Launch | 1 ▾`) and opens every run: its model, its machines (`this machine`,
`Mac Studio 1`, `MacBook Pro + Mac Studio 1`) and how it runs, each with its own
**Stop**, and **Stop all** under them when there are two or more. A run's Stop
reads `Stopping…` and is off while its press lands. With nothing running there is
no arrow, and the button is the button it was. The Topology strips report runs and
carry no Stop of their own: a run on another machine was stoppable only from its
strip and only on that screen, and two Stops for one run is the page saying it
twice. The list is rebuilt only when what it says changes, so a poll never moves a
row under the pointer.

**Picking a model picks its strategy.** A press on a plain row of the picker
asks each strategy of the plan itself, the way the launch would size it
(`preselectStrategy`): **Single** when the model fits on one machine of the
plan — leading from the roomiest machine that holds the weights when the one
leading now cannot hold it — unless a fast Thunderbolt link joins the machines
and a benchmark measured the tensor split over these same machines faster for
this model than Single on that machine, and the split fits; then **Tensor** (or
**Co-Prefill** off Wi-Fi when a helper benchmark beat Single). When no one
machine holds the model: **Tensor** when a fast Thunderbolt link joins the
machines and a tensor split fits, **Pipeline** over Wi-Fi or plain Ethernet (or
when only a pipeline fits), falling back to **Tensor** if only a tensor split
fits. "Fits" is the plan's own answer: no refusal, no
size advisory, and every machine's share inside its room — a model saved to
stream counts as not fitting one machine, because streaming is how a model that
does not fit runs. "Faster" is the latest finished benchmark of each
(`/bench/results`), decode tokens a second averaged over the prompt sizes both
measured; the planner's tensor-balance records are per-rank compute times and
carry no Single figure to compare against, so they are not read for it. With no
such pair of benchmarks the fit decides alone, and when nothing fits the choice
stays as it was, for the plan to say why. A blend names its own strategy and is
not second-guessed; with one machine there is nothing to choose. The operator
can switch before Launch: the pick is made once, when the model is picked, and
never on a repaint.

**Co-Prefill is picked where it measured faster.** It is offered only when two
machines are shared, and it uses only those two. Picking a model starts on
Co-Prefill when Single fits, no faster Tensor was measured, and the latest
finished Co-Prefill benchmark of the model on these two machines measured faster
prefill than the latest Single benchmark on the leader; otherwise the pick is as
above. A press on it asks the plan for the helper strategy (`helper` in the
plan and the launch body): the leader maps the whole model, the other machine
holds layers 0..K-1. The plan sizes K from the latest finished Co-Prefill
benchmark of the selected model on these two machines (each machine's time a
layer, from the engine's co-prefill line), else from the latest finished Single
benchmark on each machine (prefill tokens a second averaged over the prompt sizes
both measured), else half the layers, capped by the helper's room: K* = L * t_leader / (t_helper +
t_leader) or L * r_helper / (r_helper + r_leader), rounded to a layer (for
DeepSeek V4.1 Flash, any layer from 2 to 20, L its 20 encoder layers plus one for
the main machine's decoder pass, since alone V4.1 already trims its decoder), and never
above K* when K* does not fit. Co-Prefill is offered for DeepSeek V4.1 Flash,
Qwen3.8, GLM-5.3 Flash, Muse Spark, HY4-Flash and Amazon Ergo, the families whose engine hands back its
first layers; another model's plan refuses it in one plain sentence that names
those six (`Co-Prefill works only with DeepSeek V4.1 Flash, Qwen3.8, GLM-5.3
Flash, Muse Spark, HY4-Flash and Amazon Ergo.`). A machine
too small to run the model alone has no Single rate, so its first Co-Prefill
benchmark is what measures it.

**The picker's red is the verdict on the selection.** A row wears the red the
Won't-run card wears when the strategy that is lit, on the machines that are
picked, cannot hold the model: the plan judges each row (`rows` on `POST /plan`)
under the shown strategy and the picked leader and members, that model selected,
no blend, and a size refusal marks it. Single on a machine too small for the
model is red even when a pipeline would place it; switching to Pipeline clears
the mark if the pipeline holds it. A row is judged under the strategy shown, not
a stored one, so under a live tensor run a model that run could hold is not red
for a Single kept for later. Hovering a row paints the same refusal over the
picture. The rows ride the plan the page already asks for on every poll, so the
picker opens with its red already drawn. Asked only when the picker opened, the
rows came back after it, and every open drew each row plain and then turned
some red; under Tensor the wait was a third of a second on a Mac Studio
(2026-11-15), because each row's split read the cluster's whole benchmark
history again. One `POST /plan` now reads that history and each peer's state
once, whatever rows it judges.

**A tap's hover changes nothing.** A phone sends a tap as touches and then as a
mouse: mouseover, mousemove, mousedown, mouseup, click. Safari on iOS sends none
of the last three when the page changes on the first two (`Source:
safari-ios-tap-events`), so a hover that redraws anything eats the tap. The
picker's rows previewed on hover by redrawing the picture, and from the
operator's phone no row could be picked (2026-10-27). A mouse event within a
second of a touch is a tap's (`touchLed`), and a hover or focus handler that
changes the page does nothing for it; a mouse still previews.

**A tap keeps the page at its scale.** Safari on iOS zooms into a text box whose
rendered text is under 16 pixels when it takes focus (`Source:
safari-ios-focus-zoom`), and stays zoomed after. Every box rendered at about
12, and the picker focused its filter as it opened, so on the operator's phone
each open of the picker zoomed the page past its edges (2026-11-15). On a
touch screen every text box and list renders at 16 pixels, and a tap that
opens the picker leaves its filter, and the keyboard, alone; a click or a key
still puts the cursor in it.

**On a phone every control fits the screen, in even rows.**
A menu that opens from the right half of the header opens leftward on a phone:
the strategy menu opened rightward from its button and ran past the screen,
and the page scrolled sideways. Controls that wrap sit in even columns, and
the last row holds a pair: the logs' filters wrapped wherever they broke and
left Following on a line of its own. A panel's head keeps its title and its
actions on one line, and the Cluster panel's address takes the line under
them, where it is read whole; wrapping, the address pushed the panel's help
and Save as blend onto a second line of their own (2026-11-15).

**A run says `running` on one row.** When a blend is running, its row is the one
that says so: the blend is the launch, and the model it carries is the launch's
payload. The model's own row — which the instance's `modelId` names, because the
instance runs the blend's target — keeps the state of a file that is here and
launchable, or the picker read as two runs where there was one, the blend's row
and the model's each wearing a green dot for the same fact.

**The chrome carries the session's elapsed time.** The engine's own
`uptimeSeconds` is the session's length, and the page adds the seconds since the
last accepted poll so the figure does not stall between polls; the clock is
blank when no engine is running, because an elapsed time beside no run is a
number about nothing. It reads the way a stopwatch reads — `00:00:00`, in
tabular numerals — because a session that has started is a clock that counts
up from it, and a fixed width keeps the header from shifting as the seconds
roll.

**The chrome names the machine this console is.** At the far right sits the
supervisor's own identity — the name it reports; the address a peer would reach
it at is the cluster's API address, said once on the Cluster panel's head — and the dot beside it says whether this machine is serving now,
the same green the canvas uses for one that is, and it blinks: the page's
serving mark is the machine's own, and a machine in the chip's list that is
serving carries the same green blink on its row. It is a control, not a status
chip: pressing it opens every machine the network knows, one row each. A row
for a machine that answers is a link to that console; a row for one that does
not is disabled and says `offline`, because a machine that cannot be pressed
to is not offered as a press. A second server on this computer is a process,
not a machine, and gets no row of its own. The chip is hidden until a peers
poll answers: a machine nobody has seen is not a name to print.

**While this machine is in a run the control is the run's, and disabled.** The
button beside it is Stop, so nothing the segments could offer would be sent; a
control that cannot act is disabled, and what it shows is the run's own strategy
(`shownPlacement`). The plan banner reads the same strategy while the run lasts,
so the header cannot draw `Pipeline` over a live `Single`. The saved choice is
untouched and is back the moment the run stops. A run that is entirely on other
machines does not freeze this one: it is the Topology strip's to report and
stop, and this machine's chrome is free to plan the next launch over the
machines it leaves alone.

**Pipeline, Tensor and Co-Prefill are offered only when the launch would have more than one
machine, and with one the control is gone.** A lone `Single` segment was a
choice of one: it would always be Single until another machine answered, so the
header shows the model and its Launch and nothing in between. They spread a model across machines, and the machines they spread it
across are the ones taking part — not every machine that answers. Offered over a
plan of one (two machines connected, one taken out) they took the press and the
launch ran Single, with the plan underneath saying `Single on this machine`. The
control follows the plan on every repaint, and a machine taken out and put back
leaves the plan as it was: a list of machines that happens to name all of them is
no choice at all, so it is cleared, which is also what a joining machine needs —
otherwise it would be outside the plan without anybody having said so. A run of
two keeps its strategy legible even if one of those machines has since gone
quiet: the picture is the run while it lasts.

**The page runs one engine a machine; how many is not a choice it offers.** A
tensor world may seat more ranks than the cluster has machines, and a pipeline
more stages — the supervisor starts a further rank or stage on a machine a
launch body names again (`supervisor/README.md`) — but that is a way of testing
a bigger world on fewer Macs, and a test sends its own body. The plan block once offered `Ranks on this
machine`, one to four: a word nobody choosing a model knew, for a number whose
only right answer is one, and it does not come back. The page sizes and
launches one rank a machine.

Where the run starts is the **machine selected on the Topology picture**. The
engine's coordinator owns layer 0 and answers the requests, so leading is not a
label: it is the machine the placement is delivered to. Selecting a ring is
already how the column beside the picture is filled, so it is already the answer
to "which machine am I dealing with" when Launch is pressed — and a second
control in the chrome would be a second answer to the same question. Two words
beside the button say where the press would start it when that is not this
machine (`on Mac mini`), since the button is on every tab and the picture is one
tab away.

Except that a pipeline leads from wherever its split fits. When the selected
machine's split leaves a machine short and another machine's would not, that one
leads — this machine first, then the plan's roomiest — and the rings, the plan
and the words beside the button say so (`docs/TOPOLOGY.md`). A V4.1 run pressed
from a Mac Studio's console led from the Studio and handed a 128 GB MacBook Pro
layers it could not hold, while the MacBook leading fits.

A selected machine whose supervisor is not answering is not quietly swapped for
this one — that is a launch that starts here and looks like it started there. The
plan reports it and the press is refused, in the same sentence. When the leader
is another machine, this console's own supervisor forwards the placement to it
over `POST /cluster/launch`, because a page can post only to the server that
served it, and that machine's answer is what the bar shows — including its own
refusal when it does not have the model and nothing here can send it. When this
machine has the file, Launch downloads: the supervisor sends the weights to the
leader and starts it when they land, and the bar says so in amber
(`that machine is downloading the model — it will start when it arrives`) until
the transfer is reporting and says it with its figures. A red bar naming a file
that sits on the machine the press came from was the console reporting a failure
it could have fixed.

The Topology screen itself — the rings, the link labels, the detail column and
the layout by machine count — is [`TOPOLOGY.md`](TOPOLOGY.md). Its two rules are
worth repeating here because they are this file's rules:

- **A link label is a measurement.** A rate is the kernel's `ifi_baudrate` for
  the two interfaces the link runs over, the slower of the two — and the machine
  detail column names both (`Ethernet 1 Gb/s ⇄ Wi-Fi 1 Gb/s`), so the number can
  be read without guessing which end is the limit. Past 4.29 Gb/s that field is
  clamped, and the supervisor reports the driver's own rate instead, so a
  Thunderbolt Bridge reads `Thunderbolt 80 Gb/s`, not `Ethernet 4.3 Gb/s`. A round trip is the
  route's: a connection the supervisor opens on the interface its route goes
  out of, or, with no route, its own GET of the peer's `/supervisor`. A pair nobody measured is
  drawn as a pair with no connection, not with a plausible number.
- **The picture holds no prose.** What a machine is, what the plan gives it and
  what it can reach are in the column beside the picture, for the machine that is
  selected.

There is **no context column**. There was: a filter box, a machine list and an
events list, in a third of the window, hidden by default behind a rail button.
Two of the three were duplicates and the third was a box that never filled — the
engine this app ships reports no events at all, so `/events` answers with an
empty list and a reason and the pane was empty by construction. The parts with a
job moved to the views they act on, which is the rule that removed it:

| was in the panel | where it is now |
|---|---|
| search by endpoint or model | the Requests view's own head — it filters that table |
| Errors only | the same head, beside the search it belongs with |
| Show loopback | gone with the Metrics Interfaces table: a machine's addresses are in its panel's `Details` on Topology (`Wi-Fi (en0) 192.168.1.20`), loopback left out, because an interface is a fact of the machine, not a measurement |
| the machine list | the Topology view, where the map gives up past 16 machines |
| Needs attention | gone: it filtered the machine list the picture already draws |
| Events | gone, and the console no longer reads `/events` at all: it is empty until an engine reports events, and the log has the same facts in text. The route stays in the supervisor's contract for an engine that does |

The `/` key still means the filter. It is on the Requests view now, so the key
takes you there and puts the cursor in the box.

## How often the page updates

Every two seconds (`?poll=` in the URL overrides it for a test), paused while the
tab is hidden, and it reloads itself when the served build changes. A poll whose
`/state` sequence has not moved skips the redraw — but only on the screens that
are not drawn from `/state`: the Logs and the Chat. Models, Topology, **Metrics
and Requests always redraw**, because their content moves without the engine's
sequence — the supervisor samples the decode rate and the engine's resident
memory on every line the engine prints, counts a request the moment it lands, and
none of that touches the sequence. A screen gated on it sat frozen while the log
scrolled.

**A redraw never undoes what the reader did.** A screen redraws by emptying a
box and drawing it again, so every element in it is new, and a new element
starts unscrolled, with its folds as written and nothing focused or selected.
Every two seconds, the Benchmark report's tables jumped back to their left edge
while someone scrolled them, and every other screen did the same. So `clear()`, the one way a box is emptied, keeps what the
reader changed inside it and puts it back on the element in the same place once
the box is drawn again. It keeps:
- the scroll of anything they scrolled;
- each fold they opened or closed;
- the field that had focus, with its cursor;
- the text they had selected.

The page notes the scrolls and folds as they happen (`scroll` and `toggle`, read
as they bubble down to the document), so a redraw reads only what the reader
touched and measures nothing else. The state is put back before the browser
paints, so nothing is seen to jump. A position the screen sets itself is left
alone: the log that follows its end, a list scrolled to a new row.

**The scroll around the box is kept too.** Emptying a box shrinks everything
around it until it is drawn again, and when the browser lays the page out in that
moment — a chart measuring its width does it — it pulls every scroller holding
the box back inside its shorter content. Chromium's scroll anchoring then puts
the place back; WebKit, which the app's window is, leaves it at the top, so on a
poll that redrew the Benchmark screen's newest result the whole screen jumped
back to its start. `clear()` notes, before it empties a box, the scroll of the
box itself and of every element around it that the reader scrolled, up to the
page, each read once a turn, and once the box is drawn again in the same turn,
after the folds the reader opened are open again, puts back any that dropped. It only ever
puts a position back up: a screen that moves its own scroll down (a log
following its end) is untouched, and one that sends itself to the top on
purpose does so before it redraws (a report just opened), so the position noted
is the top.

`?poll=` has a floor of 50 ms (`POLL_MS`). The harness drives a whole console
faster than a person reads it and needs the page's own clock to keep up, and the
floor is small enough for that and no smaller: a page that polls itself to death
is a page that reports its own CPU use.

**A poll that lands late is dropped, and a read that never answers has
failed.** Every read gives up after twenty seconds, and the polls are numbered:
one that lands after a later one has landed is thrown away. A read with no limit
held its whole poll open, and when it finally landed it put the figures it had
been sent minutes earlier back on the screen. **A page whose timer was held back
asks at once**: a window that regains focus, a page restored from the back list,
and any second in which no poll has started or landed for three intervals all
poll then, because the app's window could come back to the front still showing
the figures of an hour before. **While a machine is between states** — loading,
stopping, waiting for its weights, or a press queued behind one — the page polls
every half second, and right after a Launch or a Stop returns it polls at once,
so the picture, the strip and the button change when the machine does rather
than on the next two-second tick.

**The first tick asks for what the open screen needs.** The page identifies the
server from `/supervisor`, and on the tick after that it knows whether it is a
supervisor and what to ask it for — which meant a refresh on Models waited a whole
poll interval, two seconds, on `Reading the registry…`, for an answer the first
tick could have had. So the registry and the folder are asked for once, before the
server has been identified, and the identity arrives with them. A plain server
pays one 404 for it and is never asked again: once there is an answer, `knownSup`
is false from then on, and a server that says it has no contract at all sets
`quiet`, which stops the asking entirely.

**An answer that did not change is not drawn again.** The page reads the same
paths every tick and most of them have not moved; an answer that is byte for byte
the one before it is handed back as the same object rather than parsed and
rebuilt, and the renders that compare their payloads compare them by identity.
The Models table used to stringify the whole registry, the whole folder scan and
the whole catalogue on every tick to decide the same thing — and rebuilding the
table drops focus out of a button somebody is in the middle of pressing twice.

**The view's own state is in the URL.** `?tab=` was there and nothing else was,
so a reload — including the one this page makes for itself when the server starts
serving a new build — lost the search being read, the failures-only switch, which
log was chosen and how it was filtered. Those choices are written to the URL as
they are made and read back at boot, into the controls as well as the state: a
filter that is in the URL but not in the box beside the table is a filter nobody
can see or clear.

**Nothing is animated by its width.** A width transition relays the layout of
everything beside it, on every frame of a transfer that updates twice a second.
The progress bars are `transform: scaleX` from their left edge; the indeterminate
state carries a full transform as well as its narrow width, so it is still a bar
when the animation is off.

## Where the numbers come from

The engine this app ships serves inference and nothing else: no `/state`, no
counters. Every number on the Metrics and Requests screens comes from the
engine's own record of each request, which it sends over its status channel
when the request closes (`docs/ENGINE.md`, "Its records"):

| number | the record's field |
|---|---|
| prompt tokens | `prompt.evaluated` — what the target prefilled |
| prompt as sent | `prompt.raw`, as `promptRawTokens`; fewer were prefilled when speculative prefill compressed it |
| completion tokens | `decode.tokens` |
| requests, errors | one record per request (`finish` of `error` is an error) |
| latency | `ttftSeconds` plus `decode.seconds` |
| decode tokens/sec | `decode.tps` — the engine's own rate for that request, never generated tokens over its total seconds |
| prefill rate | `prefill.tps` |
| time to first token | `ttftSeconds` |
| disk wait | `diskRowsWaitSeconds`: how long the prefill waited on rows read from the model file |
| drafts | `drafts`: `steps`, `accepted`, `cycles`, `proposed` |
| the Co-Prefill helper's share | `helper`: `layers`, `msPerChunk`, `leaderLayers`, `leaderMs` |
| process memory | this supervisor's own `proc_pid_rusage` sample of the engine, taken while a request is open |
| model bytes, ctx | the `memory` event's `residentGiB` and `ctx`, and the file itself |
| a worker's numbers | the same records: a worker's engine sends them for the requests it runs |

A number nobody has printed remains `null`. Requests leaves that cell blank and
omits its detail, without a dash or an invented rate: the decode column is the
engine's own `avg=` for that request, carried through as `tokensPerSecond`, and
never generated tokens over the request's total seconds — that division counts
the prompt's processing too, and on a long prompt it reads an order of magnitude
under what the decoder ran at. A request that printed no decoding chunk carries
no rate. When no requests are available, the table and its footer are absent.

**A number is written in the reader's locale; the clock is a 24-hour clock.**
Grouping and the decimal mark come from the browser (`Intl.NumberFormat` with no
locale named), because the console is read by people whose browsers disagree
about `1,024` against `1.024`. The clock is the one exception: a 24-hour wall
clock is the right instrument here, so only its hour cycle is pinned (`h23`).
Power and temperature are drawn in the units they are measured in, whole watts
and whole degrees Celsius (`fmtWatts`, `fmtCelsius`): the machine reports
Celsius, and a conversion would be a second number nobody measured.

### Requests

Requests are sorted newest first by their recorded timestamp, shown in this
machine's local time with the full date on hover and in expanded details.
**A row is who sent the request and the figures that say why it was fast or
slow:** Time, Client, Prompt, First token, Prefill, Decode, Output, Result. The
model and where it ran are the run's, the same on every row of it, so they are
said once beside the heading, with the run's rings (`glm-5.3-flash · Tensor ·
Mac Studio 1 leads, MacBook Pro`), and absent when the machine is not serving;
the endpoint was `chat` on every row there has been, and the duration is in the
details. **Client** is the first word of the request's User-Agent — `omp/18.8.6`
is omp, `pi (darwin …)` is pi, `curl/8.7.1` is curl, the OpenAI SDKs by their
language — and the console's own chat is `Console chat`, a benchmark's requests
`Benchmark`, by the name the supervisor gives them; a menu beside the search
narrows the table to one client when there are two or more. **Prompt** is what
was sent; `→ 3,240 spec` when the speculative prefill shortened it, and `39,904
cached` when the prompt cache held part of it — the engine's own `prompt.raw`
and `prompt.cached` on the request's record. A first token of ten seconds or more is amber: that
stall is the one people notice. Column headings sort the visible rows; unknown
values sort last. Search, the client menu and Errors only filter the same rows.
Activating a row with a click, Enter or Space toggles inline details: the client
with its whole User-Agent, the prompt as sent, after speculative prefill, from
the cache and prefilled, the draft's own rate, the first token, prefill, decode
with its output, the duration, the recorded time and the response transport,
each only when present. The headings say what a count counts (`Prompt tokens`,
`Output tokens`), a row's result is `Done` or `Failed` as the benchmark's history
says it, the recorded time is the page's short date (`Feb 1, 8:40 PM`, not the
browser's `2/1/2026, 8:40:00 PM`), and the transport is `Streamed` or `All at
once` rather than `Streaming (SSE)` and `JSON`: each says what the reply was,
not what it was not. The export carries the same figures. Polling preserves selection and keyboard focus;
selection belongs to the source machine, not to the row's screen position.
**A row is what a request is, not what it measured** (`requestKey`): the machine
it came from, its time, its endpoint and its model. The key once carried the
figures — `seconds`, `completionTokens`, `ok` — which the engine writes as it
answers, so every poll of a request still being answered gave it a new identity,
and the details the reader had opened closed under them every two seconds until
the model stopped talking. The machine is in the key because identical
timestamps from two machines are not one selection.

**The table is a window, and its footer says how much of the session it is.**
The supervisor keeps the latest sixty-four requests — what a session of three
hundred slides past — so the footer reads `64 of 330 requests`, against the
Metrics tile's own count. `64 requests` beside `330 completed` was two numbers
for one run and no way to tell which was wrong; the head's `12 of 64` then says
what the filters kept of the list, and the two ratios each answer their own
question.

**The failures switch reads the failures, not the window.** The tile counts the
session's errors, so the supervisor keeps the latest sixteen failures in a ring
of their own — beside the latest requests, not inside them — and the console
draws the switch from the two together, one row per request. Before that, a
failure that had aged out of the sixty-four was still counted and could not be
shown: the filter answered `Nothing matches` over a tile reading `2 errors`. The
footer counts what the switch is showing against the session's own count —
`2 of 3 errors` — so a run whose older failures are no longer kept says so
rather than implying it only ever had two. A run that has answered nothing is
the invitation; a session with answers and no failures is `Nothing matches` with
the way back to the filters.

The export is one press, `Export`, that opens its two formats, `CSV` and `JSON`,
on Requests and on Metrics alike: a format menu beside a download icon was two
controls for one act, and the icon alone said nothing. Requests exports the
filtered, sorted request snapshot in CSV or JSON, including the source machine and measured details. It never exports
fabricated decode rates; CSV quotes fields and guards against spreadsheet formulas.
The Metrics export (`exportMetrics`) names the model and the machine on every
row, because a file of numbers with no idea which run they belong to is a file
nobody can use. A browser that cannot make the download gets nothing rather than
a pretence of one: this console is also opened in jsdom by its own harness.

## The Metrics view

The page's own block is a panel whose head says `Metrics`, with the export at its
right — the same component every other view's first block wears, and the same one
the Requests table wears. It is not a head on a strip of its own: the figures
under it are that panel's content, divided by the same hairline as its edges,
because four cards inside a panel that already has a frame is that frame drawn
twice. With nothing loaded the same block holds the invitation, on the dotted
field the topology's canvas and the requests table use, so the empty page is one
panel with a name on it rather than a bar and a box.

Under that block, the rest of the page is one region that scrolls when the stack
is taller than the window: a flex column used to shrink every block instead, and
the last one — then the interfaces table — was cut off by its own `overflow:
hidden` with no scrollbar anywhere to reach it.

Four figures, one graph, the requests under it and the host's memory beside it.

- **The view follows the run, not the plan.** The figures, the graph, the
  requests, the interfaces and the accelerator are one machine's, and that
  machine is the head of the run being served (`metricsNode`): the run of the
  machine the operator is pointing at, else this machine's own run, else the
  only one there is — the coordinator, which answers the run's requests. With
  nothing serving it is the machine that answered last. It used to be the
  machine chosen to lead the *next* launch, so a run led from the Studio, with
  this machine still chosen, drew this machine's last request from an hour
  before beside a log full of the Studio's.
- **While a request is being answered the figures are its own.** The supervisor
  reports the running request's `avg=` from the engine's latest decoding and
  prefill chunks (`currentTokensPerSecond`, `currentPrefillTokensPerSecond`), and
  the tiles read **Decode · now** and **Prefill · now** until it finishes. The
  last finished request's figure stood there through a long one, beside a log
  already printing the next.
- **The figures** are Decode · latest, Prefill · latest, Peak memory and
  Requests, with **Spec prefill · latest** beside Prefill once the engine has
  speculatively prefilled a request. The peak carries the context and the phase
  it was taken in, because a peak with no context under it is a number nobody can
  compare to anything. **Peak memory is what the run holds**, and it is two
  figures: the process's own measured footprint — KV, buffers, the runtime — plus
  the weights the engine reports resident on its `resident model N GiB` line,
  because macOS does not charge a process for a clean, file-backed mmap and the
  footprint alone read a run holding a ninety-gigabyte model as twenty-five. The
  parts are named under the total as a sum, then when it was taken: `89.9 GiB
  model + 62 GiB working · at 65,536 tokens while decoding`. The line had read
  `62 GiB process · 89.9 GiB weights · 65,536 context tokens · decode`. Requests
  draws its count in the tile's own colour and only its errors in red (`3 errors`):
  a red `42` over `completed` read as forty-two failures. The chart's measure is
  `Show`, and its context axis is a `Log scale` switch, on by default, where it was
  a `Context scale` menu of two words. A speed reads `tok/s` on every screen —
  Metrics, the conversation, the requests, the benchmark and its reports — where
  the benchmark alone said `t/s`. Spec prefill is the **draft model's own** prompt-processing
  rate, the one the engine prints as `[sp-native] lifecycle: … prefill=0.229s
  (12649.0 tok/s over 2901)`, over the requests the draft actually compressed.
  It is not the target's prefill of the shortened prompt: that is Prefill beside
  it, a smaller number on the other line. And it is not the setting the machine
  was launched with, so a machine with the switch on that has only been asked
  prompts under the draft's minimum has no figure here rather than a zero.
- **The graph takes the height the screen leaves.** The panel grows into the
  view's spare height, with a floor so a short window scrolls rather than
  shrinking the plot to nothing, and the chart is drawn in the plot box's own
  pixel height — the y scale, the axis text and the margins are the box's, not
  a fixed 320 units stretched into it. A fixed height ended the Metrics view
  half way down a tall window with an empty field under the plot.
- **The graph** draws one series at a time: Prefill and Decode are one completed
  request per point, against the context that request started with, and Memory is
  the supervisor's own sampled series — drawn, like the peak, as the run's own
  memory: every reading carries the weights the engine holds. **On the Prefill
  view, when the engine has speculatively prefilled requests, the series is
  drawn as two disjoint lines** — `Prefill` in the view's colour and
  `Spec prefill` in the spec colour, with a key that draws the same marks in
  the same colours — because whether the compression helped is a question only
  the two lines at the same context answer. The lines are **disjoint**: the
  run's line gives up every request the draft compressed, so each request is
  drawn once, under the mark for the figure it carries. A `Prefill` line that
  kept the compressed requests would measure the target's rate on some points
  and the draft's on others under one name — the same fault as a wrong label,
  in a shorter font. The run's line is the target's figures;
  the spec-prefilled line is the draft's — its rate against speed, its own
  seconds against duration and its share of the request's measured work
  against time in prefill. **The Decode view has no such subset**: the
  engine's spec-prefill line measures the draft's
  prefill, and it prints one decode rate per request, so a second line there
  could only replot the run's own decode rate for a subset of requests under
  a mark that names a different measure — a key whose colour says one thing
  while its line measures another. The subset is the server's own series for
  it, not a filter of the run's: the run's series keeps one record per context
  — the latest reading there — so filtering it lost a spec-prefilled point the
  moment anything else landed at that context, and the chart drew one line
  under a tile that still counted the request. The key is drawn only when
  there is a second series: one line is not two colours to tell apart, and
  Memory has no such subset either, since which prompt was compressed is not
  a fact about a footprint. The points are drawn in context order,
  which is the axis they are measured against — in arrival order the line doubles
  back on itself and reads as noise instead of a trend. Memory is a series and not a per-request
  peak because a peak that exists *between* two requests is a peak a per-request
  snapshot cannot see — that is the whole reason the supervisor samples. **Every
  series draws its line**, the memory one included: it was left out on the
  reasoning that a footprint rises and falls and a line implies a shape, so the
  memory chart drew loose dots — readings that plainly belong in order, drawn as a
  scatter that had failed to draw. **And every series is kept per context**, one
  record per context bucket with the latest reading at each, because the context a
  request started with is what the charts are drawn against: kept as a queue of the
  last sixty events, a burst of short requests pushed a session's large-context
  points out of it and the graph looked as though it had reset. The queue behind it
  still holds the latest requests, which is what the table and the Requests view
  want, and the count beside the table is the session's own — `5 of 412 completed` —
  not the length of the queue it is drawn from.
- **The graph does not narrate itself.** Its axes say what it is — the figure on
  the y axis, the context and the scale on the x — and the line under the plot is
  the sample the reader clicked, or the instruction while there is nothing
  clicked; that row takes no space while it is empty. A view with nothing measured
  against it draws the same chart with the design's own scale for that figure and
  no points, rather than a sentence saying it has none. It wore a sentence per
  view over the plot (`Prompt processing against the whole request`, `Decode speed
  against the context it started with`, `Process memory while the engine worked`),
  a second line under it (`Each point is one completed request`, `Prefill ÷
  (prefill + decode) · queue time excluded`) and a third at the other end (`one
  point per completed request · log context scale`): three rows of prose around a
  chart, saying what the chart and its own axes already said.
- **The measure and the scale** belong to the graph, not to the page: the measure
  (time in prefill, speed, duration) is offered for Prefill only, and the context
  axis is logarithmic by default because a run's contexts span two orders of
  magnitude. The y axis is scaled to the data, so a run of small requests is not
  a flat line at the bottom of a chart drawn for a 300 tok/s one. **The context
  axis is the room there is**, not the biggest sample: it reaches the context the
  engine was told (the server's `ctxSize`, else the entry's `ctx`) when that is
  larger than every point. Scaled to the data alone, one request of sixteen
  tokens gave a 1k axis with one tick, the sample pinned to the left edge and the
  rest of the plot an empty field.
- **Hovering a point says its figures at the point.** A tooltip stands beside
  the dot with the same sentence a click puts in the line under the graph —
  the clock, the input tokens, the tok/s the view is about — because hover read
  a line a plot away from where the pointer stood. The line under the graph
  stays the reader's selection: hover borrows the words, the click keeps them.
- **The table** under the graph is the same samples as the points, one row each:
  time, input tokens, decode rate, prefill rate, and the first token the engine
  timed. Reading a row or a point says what that sample measured, in the line
  under the graph. It is the **latest five** and it says how many there are —
  `5 of 12 completed` — because a session of three hundred requests left three
  hundred rows in a panel read for the shape of the last few, and the count is what
  keeps the cap from hiding anything.
- **The samples table has the screen's width.** The host memory card used to sit
  beside it, and it is gone: the machine's memory is Topology's figure, said once
  on the machine's own card, and a second card on the screen about the run is a
  second place to keep one fact. What is left of the machine here — the
  interfaces and the accelerator — is drawn with a run and not without one, for
  the same reason: they are the machine's figures, and this screen is about the
  run.
  The **export** is the same kind of thing — a control over the samples — so it
  is offered when there are samples and not before, in the page's own head
  beside the format, which is where the design keeps it and where Requests'
  export sits.

**When nothing is loaded, the view invites.** Nothing measured means the graph
and the table are absent rather than empty, and a chosen view with no samples
draws its axes with no points in them — but with no run at all the
Metrics view says `See your metrics. Your metrics will appear once a model is
loaded.` inside the same container, on the same dotted field, as the
conversation's own empty state: a panel whose middle holds the words, taking the
whole canvas so a model arriving fills the space rather than pushing the page
around. The words alone on the plain canvas were the one screen that looked
unfinished. A run whose numbers are in the record keeps showing them after it
stops: the invitation is for a machine that has measured nothing, not for one
that is merely idle. Two things make that true rather than intended. The figures
are read from **the supervisor's own record** when `/state` has none to give —
the record is the supervisor's either way, and an engine that does not serve
`/state` (every `ds4-server` of this build) left the page holding nothing the
moment the run ended. And **a launch clears it**: the samples, the request ring and
the counters are one session's, so the run that follows a stopped one starts from
nothing instead of adding its figures to the session before it.

**One dotted field.** The surface a screen draws where it has a space and nothing
to put in it yet: `.dot-field`, carried by the topology's canvas, the Metrics
invitation and the Requests invitation. The conversation does not carry it: its
log is where text is read, and the grid sat behind every message. The pattern is
declared once, for whoever carries the class, so a new field cannot come out a
slightly different grid.

**An empty screen says what will fill it.** The shape: a container with the words
in the middle of it, on the dotted field where the screen carries one. The
Metrics view says `See your metrics. Your metrics will appear once a model is
loaded.`; the Requests view says `See your requests. Requests will appear here as
the model answers them.` and hides the table, the footer and offers no export.
The models workspace joins it when the registry holds nothing the screen lists:
the Blends view with no blends says `No blends yet. A blend is a few lines in
the registry: an id, a model, a mode, and the machines it runs on.` and the
library with nothing in the folder says `No models yet.` with the folder's own
line under it — the same centred heading and muted line, spanning the workspace
instead of one grey row in a table, because a list with one row of small grey
text in its corner reads as a screen that broke, not a screen that is empty.
A panel head full of controls over a blank box is not a state the operator can
read. A filter that matched nothing is a different fact — the rows exist and the
controls above hid them — so that state is a line and the control that clears
the filters, which is the way back rather than a reload.

**A staged build is an update, not a lost connection.** The supervisor publishes
`app` and `staged` on `/models/pull` while a newer build is downloaded and
waiting for the app to quit, which is the one thing that tells a silence for an
install apart from a cable out. The page keeps what it read, so the seconds while
the installer works read `Updating` rather than `Reconnecting` — the operator is
not sent to look for a network while the machine is doing what it was told. When
the new process answers and says nothing is staged, the banner is a connection
again, and the page reloads into the console that process serves.

**A newer release is a button at the sidebar's foot.** When this machine's
supervisor has downloaded and checked a newer GitHub release
(`release.state` `ready` on `/supervisor`), the foot of the sidebar shows
`Update to <tag>` in the accent colour, above the theme. On a desktop window a
`Release notes` link to the release's page sits under it. The press posts
`/app/release/install`, and the button then reads `Installs when idle`,
disabled: the install takes the machine at once when nothing is loaded, and
otherwise when the model stops, and the banner says `Updating` while it does. A
console that cannot write shows no button, because its press would be refused.
With nothing newer there is no button at all, never a line saying the app is
current.

**A setting about the machine is the machine's.** The engine's KV cache, the
disk it may use for checkpoints, how many tokens a checkpoint is worth keeping —
none of that is a fact about one model, and saved on one it would be lost the
moment another was picked. It is asked for in the chrome, stored for the machine
by the supervisor, and passed on every launch, after the model's own settings so
the machine's answer is the one the engine reads last. What belongs on a model is
what changes what that model runs: its context, the draft it speculates with,
the encoder it sees with, its own engine arguments.

**A label is the page's; the explanation is the line under it.** An option this
page draws for an engine flag is named in two to four words — `In memory`,
`On disk`, `Unload when idle` — with the page's own line under that name saying what the setting
does to this machine, and nothing else on the row. The row once wore an
`info-mark` whose hover tip was the engine's own sentence about the flag; the
inline tips said the same thing already drawn on the row, so the mark and the
sentence it carried are gone — one sentence per field, said once, where the eye
is. The engine is still the authority on its own behaviour: what it does with
the field empty sits in the field as its placeholder, read from the engine's own
source. The
word `Default` was there once, and it told the operator nothing: the point of the
hint is to say what the default is. An empty field sends no override, so the grey
text is never what gets saved. A model's Settings carry no marks at all, and the line under each name is one
sentence — what the setting does, one line, always drawn (the mock they were
drawn from is not in the repository). The shape is the shared row and card (Rules).

**A model is named by its own name; an entry by its id.** The registry id is what
somebody typed, what the settings hang off, and what tells two entries over one
file apart — `glm` and `glm-spec` are the same weights with different flags — while
the model's own name comes from the catalogue package (or GGUF header for local
models) and its quality tier (`Pure`, `Fresh`, `Squeezed`, or `Local`) carries
the distinction instead of raw quant suffixes. Wherever the subject is the
model — the plan's title, the Installed row's first line, the picker's name line,
the Settings heading, Benchmark history and reports, the chat's own status line
and its run title — the clean model name is drawn beside its tier mark or label
(with exact quantization details preserved in tooltips, JSON, and the footer of
exported benchmark PNGs), and the entry's id stays beside it in the facts, so a list of
entries is still a list of entries. The Remove dialog's line for another entry
that holds a file names that entry by the name it was given, else its id: its
name, else the header name a peer sent with it, else the id, and counts the
entries when their names do not fit the line or eight or more hold the file. The page used to
draw `ds41f-q2` where a name belongs, which reads as a machine's shorthand for a
thing nobody has heard of; the id is the fetch script's word for the job. A file
in the folder that no entry names yet has no id to be labelled with, so it is
labelled with the name it has in the folder — the one thing that tells two quants
of a model apart before either of them is configured.

**A model can be given a name.** The Settings heading is the model's name, and a
click or a tap on it makes it a field in the same place and the same type, with
the header's name as its placeholder. The name is a setting like the others: a
changed one brings up the panel's `Save settings` and `Discard changes`, which
save or drop it with every other edit, and Enter in the field is `Save
settings`; Escape puts the saved name back. The name has no Save of its own:
two Saves in one panel would each save a different part of it. The two presses
stay pinned at the foot of the panel while there is something to save, so an
edit at its head is saved without scrolling to its end. The name is the
entry's, travels with the registry, and is
drawn wherever the model's own name is, exactly as typed: no quantization after
it and no recipe words cut from it, because the operator chose every word. An
empty field, or the header's own name typed back, takes it away, and the
header's name returns. A header can name the tool that wrote the file rather
than the model — an HY4-Flash file says `Huggingface` — and the page drew that
word with no way to call the model anything else.

**A tip is drawn in a layer, not by the mark.** The words belong to the mark; the
box that shows them is one fixed element the page positions against it, below by
default and above when there is no room below. It was the mark's own `::after`,
and the first scrolling ancestor clipped it — an engine setting at the bottom of
its panel lost the end of its sentence at the panel's edge, and a mark in a
panel that clipped its own overflow carried a rule undoing that clipping.
A scroller cannot be told not to clip, so the tip stopped being
a child of the thing that clips. It is `pointer-events: none`, or the tip would be
what the pointer is over and the mark would never learn that the pointer left.

**Nothing spends a row on the absence of a thing.** The Metrics view had a strip
saying `No model running.` above that empty view, and the conversation had one
saying `no model running` above its empty state; both are gone, and the
conversation's strip now takes no row at all when it has nothing to say. A model
that is loading, answering, or whose run failed is something that happened, and
those stay stated. The same rule is why the conversation's head carries no
`No messages yet`: the count is a fact about the transcript, and the invitation
below it already says what will fill the screen, so the note is empty until there
is a count to put in it — and one message is a message.

## The Benchmark view

A benchmark is the launch the chrome would send, run by the supervisor with a
list of requests behind it, and written down with the configuration it ran on
(`supervisor/README.md`, "Benchmarks"). The page posts it and reads it back;
the supervisor runs it, so it carries on when the page is closed.

The view is the Topology screen's own Cluster panel with the tests beside it
where Topology keeps a machine's detail, the newest result under the tests,
every result below, and the run bar along the foot; a result opens into its
report in place of all of it.

**The setup is the Cluster panel itself.** Not a copy and not a summary: the
element (`#topo-main`) is lent to this view while it is open
(`benchLendCluster`) and handed back to the Topology screen the moment that
screen is, and `renderTopology` draws it in either place. The key, the plan
banner, the rings and the wires are Topology's, and so are the presses: a click
in Single leads, in Pipeline and Tensor takes a machine in or out and a hold leads, the plan
banner says what the split does and what it refuses. A copy drawn for this view
was a second plan that said the same things in other words and could disagree
with the first. A model, a blend or a strategy chosen in the chrome on this view
stays on this view, because the panel here is the plan the press changes.

**What is running is not on this view.** A benchmark has its own setup — its
model, strategy, leader and machines — swapped in when the view opens and out
when it closes (`benchSetupSwap`), kept in this browser apart from the
chrome's next launch, and changed only by presses on this view. The panel
draws that setup alone: no run strip, no run's rings or roles, no `Next
launch`, and the chrome's `Launch` is not offered here, because the view's
press is `Run benchmark`. Drawn here, another session's launch read as the
benchmark changing under the operator, and a model picked on Topology to
launch became the model this view measured. What is in use only holds the
press back: `Run benchmark` stays off and the run bar names the machines that
are serving, until they are idle.
A machine a queue job has reserved counts the same way: the press stays off and the bar names the job and when its
reservation ends, and the supervisor refuses a Benchmark there that does not come from that job.

The Cluster banner, node map and split use the same benchmark-sized plan
the run bar and its press use. While a change is being planned, they do
not show the verdict for the chat context or the previous test selection.
While the picker previews another row, only the map changes, sized for that
row with the chosen benchmark tests.

**The side is one panel, as Topology's is.** It runs the full height of the
Cluster panel, and its sections are ruled off inside it: `Tests` and `Latest
result` while nothing runs, `Progress` and `Answers` while a benchmark does. The
row takes the window's spare height and the Cluster picture takes the row's, as
on the Topology screen, so a tall window is the picture growing and not empty
space; neither column is a card stretched over nothing.

**The tests are presets, or the operator's own.** Speed only, Quick, Standard and Thorough
are named sets of prompt lengths and questions, each saying what it asks
(`3 prompts · 300 questions`; Speed only is `6 prompts · no questions`, up to 256k where the model's window holds it, for the
many who want the numbers and nothing else); the one the tests match stands pressed, and what
the tests ask is drawn under them in chips (`1k`, `4k`, `MMLU 100`,
`thinking off`). `Customize` opens the editor in the latest result's place, so
the row keeps its height and the Cluster panel does not move: prompt lengths
as chips (only those the model's **trained window** holds with the generation
and the template beside them), tokens generated, runs per length, each question
set as a switch and a count from 25 to All, and thinking. The window is the
file's own `general.context_length` — the engine's fact — and not the chat
setting saved beside it: **a benchmark sizes its own run**. Its launch body
carries `ctx`, the larger of that chat setting and the longest chosen length
with the generation and the template beside it -- or a chosen score set's
longest case with the template beside it -- never past the trained window,
and the supervisor starts every rank of the run at it. A file that states no window offers every length, and the engine is the authority on what it holds. Offering only what a 32k
chat setting held hid a 64k prompt the file was trained for, and launching at
32k would have refused the request the chips had just offered. A length or a set changed by
hand presses no preset and the head says `custom`; `Done`, or a preset, brings
the result back. The sets are the ones this build carries (`/bench/sets`). The
choices are kept in this browser.

**A score set is the model's family's own.** Under the question sets the
editor offers `Score sets`: each family's large official set, a prompt and a
stored continuation a case, scored token by token by the engine
(`supervisor/README.md`, "Benchmarks"). One is offered only when the chosen
model's `general.architecture` (the registry's `gguf.arch`, the key the engine
picks a family by) is the set's, and only when the model's trained window holds
the set's longest case (`context` in `/bench/sets`, the collecting endpoint's
own count of prompt and continuation): a set for another family scores text
through a tokenizer that never made it, and a count saved for one never reaches
the launch body. Switched on, it asks every case it holds, because the quality
budget reads the whole set. The presets name question sets alone, so a score
set is a choice of its own (`custom`) and Thorough's every question is still
every question. A chosen score set sizes the run as a prompt length does: V4.1's
set holds a prompt of 98,309 tokens by the collecting endpoint's count (its
2026-09-11 extended collection), and a run started at a 32k chat setting would
have refused that case and failed the set with it.
Its chip names it (`V4 Flash official all`), the bar counts its cases apart from
the questions (`3 prompts · 100 cases`), and no `thinking` chip is drawn unless
a question set is chosen: a score set's request is its data line's, and the
thinking switch does not reach it.

**The question sets travel inside the app** (`Resources/bench/`), because a LAN
may have no internet. `python3 bench/make-data.py` is how they were made, and
makes them again (`--cache D` keeps the downloads in D between runs): it reads
six public sets, puts each set's rows in a seeded order, so the first N of a set
are the same N questions on every machine and every build, renders each row into
the one prompt the supervisor sends, and writes one flat JSON line a question
(`{"id":"mmlu-0001","category":"anatomy","kind":"choice","choices":"ABCD","answer":"B","prompt":"..."}`).
Nothing is nested because the supervisor reads those lines with its own flat
field reader: the choices are already in the prompt, and `choices` is only the
letters an answer may be. The supervisor scores the letter or the number the
model answers with. The same script writes `corpus.txt` and `code.txt`, the
prose and the code the performance prompts are cut from (`--code-only` writes
the code alone), and `bench/ATTRIBUTION.md`, which names each
set's source and licence. It writes each family's score set too, from the
repository's own quality fixtures (`ds4/gguf-tools/quality-testing/`, each set's
`manifest.tsv`), one JSON line a case
(`{"id":"case_000","prompt":"...","continuation":"..."}`; V4.1's six collections
are one set, so its ids carry their collection, `20260911-long/case_003`), with
a `request` object where a set's cases carry fields of their own (Muse Spark's
`reasoning_effort` high, as its README scores it); `--scores-only` writes those
alone and keeps the question sets as they are, because the public sets are a
download and the fixtures are not. The supervisor reads a score line with its
top-level reader, since a prompt is long free text.

**The run bar is always on the screen.** After the content, and pinned to the
foot of the view while it scrolls: the next run in a line — the model, where it
runs (`Single · MacBook Pro`, `Tensor across 2 · Mac Studio leads`), what it
will ask, counted — then its status and `Run benchmark`. Where it runs is the
benchmark's own setup, the one the Cluster panel draws.

**The status stands beside the press** (E2 of the mockups). A state in a few
words over one line of detail, right-aligned against the button it explains,
with a mark between them, in the state's colour: `Ready` (`MacBook Pro and Mac
Studio 1 are idle`) in green; `Waiting for Mac Studio 1` (`it is serving
GLM-5.3-Flash`) in amber, the press off; while a benchmark runs, its step
(`MMLU: question 3 of 100`) over its requests and time (`7 of 154 requests ·
3m 12s`) in blue, a line along the bar's foot filling as it goes and the press
`Stop benchmark`; how the last run ended until the next press — `The last run
failed` over the supervisor's own sentence, with `Run again`, or `Finished 2m
ago` with `Open the report`. A plan that refuses is said in the bar in the
plan's own sentence, under `Can’t run this way`: the bar said `The plan can’t
run` and sent the reader up to the plan for why (`Why, in the plan ↑`), a
sentence that explained nothing beside the press it disabled. While the plan is
still being asked the bar says `Planning…`, not that it cannot run. A plan that
only warns says `May not fit` and links up to its figures in the plan banner,
which holds them. `Runs on` names the Mac (`This Mac`, `Mac Studio`) for one Mac
and the way and the count for more (`Pipeline across 2 Macs`); it read `Single ·
null` before the plan had named the Mac that leads. The bar used to put one unlabelled sentence between the fields
and the button — `All 2 machines idle · 110 GiB free on MacBook Pro` — with a
problem in red in the same place, and a figure nobody asked for beside it.

**The press is refused before it is sent.** `Run benchmark` is disabled — with
the reason in the plan banner when it is the plan's, in the bar when it is the
benchmark's — while a plan matching this selection, context and session count
is pending, while that plan would not launch, while any machine the
benchmark would use is serving, benchmarking, or busy with a transfer or an
update (`Waiting for Mac Studio`, `it is serving deepseek-32k`), and
while no test is chosen. Single uses the leader alone, so a serving machine
outside it does not hold a Single benchmark back.

**While it runs, Launch is not offered.** A machine running a benchmark, or
serving its run, is busy from the benchmark's first request to its last write.
`placementRefusal` leads with it (`A benchmark is running on this machine.
Launch is back when it ends.`), so the chrome's Launch is disabled with that
sentence on its tooltip. It is not a fault, so the plan does not say it as
one: Topology's band reads `Benchmark running` with the sentence, in grey
rather than the red `Won't run`, and the Benchmark screen's own plan says
nothing about it while it runs — the benchmark is that screen's subject, and
its run bar says what it is doing. The supervisor
refuses the launch either way, and holds back an update. A machine whose own
run is the benchmark's has Stop in the chrome, as for any run it is in: a
press of it ends the run, and the benchmark records itself stopped with the
reason.

**The run is drawn as it goes.** The run is the one the benchmark's own id
names, found through the `benchmark` every instance of it carries — not this
machine's run, which is nothing when the benchmark was dispatched elsewhere
(`docs/TOPOLOGY.md`). The Cluster panel draws it as the
Topology screen does — its run strip, the serving rings, the wire carrying
traffic in the engine's own words. Beside it, `Progress`: a row a step (load,
warm-up, the prompts, each set, save) with its bar and its count; and
`Answers`: a square for each question of the set being asked, coloured by its
outcome as the supervisor scored it (`answers` in `/bench`: right, wrong, no
answer read, the one being asked), and for a score set a square a case, scored
or still to score (`12 of 100 scored`), each finished set by its count; the
card's note and its key name only the marks the run draws. Under them
the performance rows the engine has printed (with the drafter's counts, `288 of
461 accepted · 233 cycles`, in a `Drafts` column that is there only when a
drafter served a row), the prompt being measured marked
`running` and the ones after it `queued` — the prompts go in order, so the first
with no figures is the one under way. The cards under the top row are as tall as
what they hold and the view scrolls past them: allowed to shrink, a short window
squeezed this card to its head and only the first prompt length showed. **While
a benchmark runs, the picture is its run**: the rings turn and the links carry,
as on the Topology screen; the plan under it stays the next benchmark's, and the
run's Stop stays in the run bar. Every console that can see a machine running a benchmark reads that
machine's `/bench` (through this supervisor, `?node=`, when it is another
machine). A start goes through the same address to the selected leader, which
owns the run. Selecting a machine follows its benchmark or shows its setup when
idle. Disjoint plans can run independently. Stop goes through `/cluster/bench`
for another machine, and what was measured is kept.

**A benchmark's launch carries no plan for a machine going.** It is the launch
the Launch button would send without the `failover` plans: a benchmark that lost
a machine would measure something nobody asked for, so it ends rather than
carrying on over fewer. A leader the weights are sent to first is reached
through the machine that holds them, as Launch reaches it (`launchOnLeader`).

**A prompt row says what was sent and what was prefilled.** The prompt is the
engine's count of what was sent (`prompt raw=`), and when the model's
speculative prefill compressed it, what the target prefilled of it is a column
of its own (`benchPerfRows`): the prefill rate and the first token are over that
shorter prompt, and a row that did not say so would read as a prefill four times
faster than the machine ran.

**A prefill that waited on rows read from disk says so, and is drawn again
without the wait.** V4.1's Engram tables and Qwen3.8's n-gram tables are read
from the model file while a prompt prefills, and the first run to read a prompt
pays the cold read of its rows (1.6 to 3.3 s at 32k on one Mac Studio,
2026-11-10): of two stored runs of one prompt, whichever came first read slower
for a reason that was not the build. Each row carries the engine's own wait
(`diskRowsWaitSeconds`); the live table's `Disk wait` column shows it where it is
above zero, and a report, of one run or two compared, draws `Prefill (GPU only)`
beside `Prefill` whenever a prompt waited: each prompt's tokens over
its prefill time less that wait. A run recorded before the wait was kept has no
bar on that card, since its wait is not known.

The results are read into the page (`loadBenchResults`) every half minute while
the Benchmark view is open and when a model is picked, because they are the one record of what each
strategy measured for it and the picker's choice of strategy reads them.

**The newest result, and every one.** `Latest result` leads with the best
decode, the prefill at the longest prompt and the first token at the shortest,
each with the prompt it was measured at, and each set's score as a bar of
correct of asked -- a score set as its mean NLL a token with its standard error
and its token count (`0.3404 ± 0.0094 nats a token · 6,400 tokens`) and no bar,
because a mean NLL has no whole for a bar to fill. A score set a stop cut short
says how far it got (`V4 Flash official 1 of 100 cases scored`) with no figure,
as a question set does. `History` is each machine's newest 512 results
(`/bench/results?all=1`), newest first, each row with its setup in rings and words,
the build it ran on,
its decode, prefill and first token with their prompts, each set's own score,
and its status. **A speed is read beside its build.** Each machine's own,
once each (`the 2026-10-19 change`), on the row, on the newest result's line and on the
report: on 2026-10-19, sixteen V4.1 runs of one split had read 5 to 14 t/s across four builds,
and a later 20 t/s was placed only by opening each record. A run whose record
names no build shows none. A result names its model as the rest of the page does
(`DeepSeek V4 Flash`, its file id on hover), and the newest result's line is the
model, the way and where (`Pipeline on 2 Macs`, `Single on Mac Studio`), when and
the build; which Mac led and the others it ran with are on hover. The line had
read `deepseek-v4-flash · Pipeline · 2 machines · Studio-Machine leads` before
its date. A row's remove press shows on the row under the pointer, as the
library's does, not on every row at once. Sets
are not added into one percentage. A row opens its report; ticking two opens
them compared. **The box's cell is the box's target**: the compare box is a few
pixels wide, so a press anywhere on its cell ticks the run and opens nothing —
the press beside the box used to open the result — and the box itself toggles
once, not twice. **A set a stop cut short is not scored.** The supervisor records how many
questions a set was to ask (`of`) beside how many it asked; a set that asked
fewer says how far it got (`MMLU 4 of 5 right, 5 of 100 asked`) with no
percentage and no bar — 4 right of 5 read `80%` for a set of a hundred. A
record from before `of` was kept is scored only in a run that finished.
**A request the engine errored is not a measurement.** A prompt test whose
record says `finish: "error"` refuses the test with the engine's own sentence —
the run fails with it, and nothing of it is recorded. Two tokens
out of a request that then gave up read as a third of a token a second, and a
table that held that figure beside real ones was worse than a failed run: the
failure is the fact, and the engine's sentence is the run's own why.
**History is read ten a page, searched, narrowed and sorted.** A pager under the
table says where the page is (`11–20 of 23`). `Search` keeps the runs whose words
match — the model, the strategy, the machines, who led, the build, how it ended — every word
having to, with the match marked; it is a prompt, like the picker's filter, and
says so in grey (`Search results`). The context menu offers the prompt lengths the
tests offer (`1k` to `256k`) that a result measured, keeps the runs that measured
the one picked and reads their figures at it. A run measured at another length (a
gate's 48 tokens, an old run's 1,280) is kept under `Any context` and is not a
size of its own: the menu listed every length any run had ever been measured at,
twenty of them from 48 up. Every header but the scores sorts its column, pressed again the other way,
with an arrow on the one in use; a run without the figure goes last either way.
Each of them starts again at page one. The two runs ticked to compare are kept by
their ids, so a page, a search or a sort never unticks one: each is a chip above
the table that names its page or says the search hides it, its cross unticks it,
and a page holding one carries a dot in the pager. A search nothing matches says
so with `Clear search` beside it. **History is one line a row.** The model, the setup and the scores are cut with
an ellipsis and whole on the hover; the setup says the strategy and who led
(`Pipeline · Mac Studio 1 leads`, `Co-Prefill · Mac Studio 1 leads`) and leaves the count to its rings, and the
link the run went over when the record holds one (`rdma · 2 × Thunderbolt ·
80 Gb/s each`), the report's Link column quoted in the row; the build is
never cut; a round thousand of tokens is `1k`, as a multiple of 1,024 always
was. Wrapped, a row
was three lines tall and a MacBook's window showed one result above the run
bar. **A row is removed from its own row**: an unboxed trash at its
end asks once, in the row, with two marks — a red cross for the result that
goes, a green check for the one that stays — it was offered only inside an
opened report. The cells wrap, so the table fits a MacBook's window: on one line
it was 1,050 pixels wide and its scores, status and Remove were off its edge.

**A report is the run's own record.** `What it ran on`: the context, the
generation, thinking, where speculative prefill ran, the leader and the machine
it ran from, the GPU clock and thermal ranges across the run (in the summary
grid and per machine, falling back to single point readings on older results),
and each machine as it reported itself while it served the run —
hardware, role, layers, the routed experts it held, the link in the engine's
words (a link over several cables says the count once and each rate once,
never their sum -- `rdma · 2 × Thunderbolt · 80 Gb/s each`, and `1 of 2 cables`
when the run left one, as the Cluster picture does; a record from before the
cables were kept, or a link of one cable, reads as it always did), its peak
memory, GPU clock in MHz, CPU and GPU temperatures across the run,
and its build. While a benchmark is running, `Progress` shows each machine's
live GPU clock and thermal readings alongside their min–max ranges so far. Under them, folded, are `Launch settings`: each machine's
engine command line as its supervisor built it (`launch` on its `/instance`; a
second rank on one machine under its own heading), one flag to a line, a file
named without its folder. They are what ran, which the registry entry is not: a
V4.1 pipeline stage that does not hold the output layer is given no DFly2
file while its entry names one. A record
from before `launch` existed folds the entry instead, named `Saved model
settings`, because it is what the model held, not what its engine was given. The settings its engine was started with
follow, read off the leader's command line (`ranWith` on its `/instance`, never
the registry entry, which a mode may not pass on): SSD streaming, spec prefill,
spec decode (the drafter, and exact sampling when the coordinator scored with
it), batched sessions, and max tokens when one was set; a record from before
`ranWith` existed has none of these lines. Table storage says where the engine
reported reading each kind of table (`RAM`, `SSD`, `SSD (uncached)`,
`From the leader`). If machines use different storage, each reading names its
machine. The benchmark's `Concurrent requests`
(1, 2, 4, 8 or 16, beside the tokens generated and the runs per length) sizes
batched sessions automatically in the plan so there is no separate
`Batched sessions` picker in the benchmark editor. When `Concurrent requests` is
above `1`, every chosen prompt length runs at that exact concurrent count (no
extra solo pass or intermediate sweep), and its steady-state aggregate decode,
prefill, and first-token figures appear directly in the main `Decode`, `Prefill`,
and `First token` charts, History, Latest result, and exported PNG (labeled with
the concurrent count, and with any `Took turns:` note from the engine underneath).
A report dates its run as the history does (`Oct 12, 4:45 PM`), not the browser's
long form with seconds.

**Two runs compared are told apart by what differs.** Each run's colour carries,
in every legend and column head, its setup when the two setups differ, its build
and date when the setups match and the builds do not, and its date when both
match; the title says the same (`DeepSeek V4 Flash: build 2458914 vs 1f0c2a7`).
Comparing builds is what a comparison is mostly for, and two runs of one setup
both read `Pipeline · 2 machines · Studio-Machine leads` in every legend, the
title spelling both out after the model's file id. Each run's card at the top
still says its whole setup, when and its build. The charts come first; the two
`What it ran on` cards close the page in one fold, `What each ran on`, after the
scores: drawn first, the two filled the screen before a chart did, and a fold
with the scores after it read, closed, as if it held them. One run's report keeps its card
above the charts, where it is the record of that run. A report redraws with every
poll and keeps its height and where it was scrolled while it does: emptied and
drawn again, it was a few lines tall for a moment, and the page snapped back to
its top under the reader every two seconds. Opening a report starts it at the top. The `Latest result` card
carries `Report` on its title's row, at the right, as `Tests` carries
`Customize`; it had wrapped under the result's line, between it and the tiles.

**Concurrent requests are measured directly at the chosen concurrency, not inferred.** The editor offers
`Concurrent requests`: 1, 2, 4, 8 or 16. One, the preset, is the run as it
always was, in every byte it sends and keeps. With more, every chosen prompt
length (and repeat) runs directly at that exact concurrent count on prose and on
code (no extra solo pass and no intermediate sweep): that many distinct prompts
cut from different places in the text, sent together, greedy as every prompt row
is. Steady-state aggregate decode comes from the engine's `decodeBatch` step
timings at that concurrency (so sequential prefills never dilute the decode
figure), falling back to the engine's request window when step timings are
absent; aggregate prefill divides total prompt tokens by the wave's maximum
time-to-first-token. The run's batched sessions are sized to the concurrent
count, so `What it ran on` says so once beside `Batched sessions`, and the
planner, which reads a strategy's one-request speed from the prompt rows, passes
over a run that carries concurrent requests (`requests > 1` or legacy `atOnce`).
A count the plan fits fewer sessions for is not offered: the planner makes as
many sessions as fit rather than refusing, so the refusal is the benchmark's,
and the bar says it with `Run benchmark` off, naming what caps it: `the plan
fits 3 batched sessions at this context, not 8`, or, where the mode fits one
whatever the context (a pipeline of a family whose stages keep no room a
session), `the plan fits 1 batched session in a pipeline, not 8`. Naming the
context there sent the operator to lower a context that was never the cap. The
report plots those concurrent figures directly in the main `Decode`, `Prefill`,
`Prefill (GPU only)`, and `First token` charts (with the concurrent count in the
setup and chart notes, `Per stream` in the performance table, and any `Took
turns:` note under `Decode`). Older stored runs that recorded a separate
`atOnce` scaling table still render their `Concurrent decode` table cleanly.

**Every length is measured on prose and on code.** People comparing machines
measure both, and the two decode differently: code is the more predictable
text, so a drafter's guesses are kept more often and decode reads faster on it.
A run measures each length twice, prose first and
then code (`text` on each performance row). The live table has a `Text`
column. Each card in the report draws two bars a length, `Prose` and `Code`,
in colours and a key of their own, so they are never mistaken for Compare's two
runs. Two runs compared draw each measure once per text (`Decode · prose`,
`Decode · code`), each card with the runs' two bars. In the history, each figure is two short lines, prose over
code, each behind the report's coloured dot, both at the prose figure's length
with the length said once (`● 54.0 tok/s`, `● 90.0 tok/s at 8k`). Each text picking
its own best length paired 71.7 at 32k with 85.8 at 8k, two figures that do not
compare, and as one line it pushed Prefill off a phone's row.
The latest result's tiles read the same way: the prose figure
over the code figure, a dot each, and the length once under them. A tile that
put the dot beside its length read as though the length were the prose figure.
A result that measured prose alone keeps one large
figure. Both cards carry the key to the dots
(`● Prose ● Code`) whenever they show a code figure, the same marks as the rows.
The list once drew the dots with nothing to say which was which. The share picture draws both bars and the
key. A record from before 2026-11-03 measured prose alone, so it draws as it
always did: one bar a length, no key, no `Text`, and no code figure. A drawn
key to a mark nobody measured would be a key to something else. Then the scores; and `What it got wrong`, each wrong answer with the words it
was read from, and `no answer` where the reply held no answer to read (it was
`none read`, which said what the scorer did and not what the model did). Two runs are drawn side by side, each in its own colour, each
number beside the other's: a report never divides one run's figure by the
other's into a percentage nobody printed. A column nothing filled is not drawn.
**Two runs of one score set are paired token by token** (`Paired shift`): over
the cases both scored with the same number of tokens, each token's NLL in the
second run less its NLL in the first, the mean of those shifts, its paired
standard error (their population standard deviation over the square root of
their count), and the mean shift relative to the first run's mean NLL over the
same tokens, in percent. That percentage is the one the report draws, and it is
not one run's figure divided by the other's: it is the quality budget's own
measure (`CONTRIBUTING.md`, "The quality budget"), made of per-token values both
engines printed. A shift inside two standard errors reads `no change`, past
them `worse` (a higher NLL) or `better`. The cases scored to a different number
of tokens in the two runs are left out and the count compared is drawn beside
the shift (`98 of 100`), and a set with no case to pair says so in a line.
`What it got wrong` lists wrong answers only: a scored case is never one.
**Two runs' decode is set side by side only when they wrote comparable text.**
The fingerprints are compared for the same length and the same text, prose
with prose and code with code. The Decode card's note names the lengths where both runs' answers carry the
same fingerprint (`the same text at 2k, 8k`) and those where they do not, so a
decode that moved with the text is not read as one that moved with the build.
A run whose prompts opened with its own id (a record without `promptScheme`)
wrote its own text, so beside a `fixed` run its decode card is left out and
one line says why (`Decode is not compared: … opened each prompt with its
run's id`); its prefill and first token are still drawn, which the answer's
text does not move.
The head's actions: `Save as blend` in words, then three unboxed glyphs, each
named for a reader -- share, export, and a trash. Export saves the whole record as
JSON, every answer included; the trash asks once more. Share draws a picture of
the result, 1200 x 675 at twice that: the jelly mark and `jucee.` centred at its
head, the clean model name (without quant suffixes) beside its quality tier icon
and label, what it ran on (the mode and every participating machine with its
chip and memory), the three speeds as the report draws them, the engine's
settings as `What it ran on` lists them on one line, the exact quantization
footnote for apples-to-apples comparisons, and the date and build -- drawn on a
canvas from the bundle's own mark, tier icons, and Fredoka, in the theme's
colours; the system's share sheet takes it where the browser offers one with
files, and otherwise it is saved.
Two runs compared are shared the same way, from the same glyph at the head of the
comparison: both runs side by side under the swatches their bars are drawn in,
each with its setup, every participating machine with its chip and memory, its
date and build; then each
speed as the comparison draws it, a card per text when code was measured --
prose on one row, code on the next, each measure in its column -- the
note under a title too long to share its line, and a length's two figures over
it in their runs' colours when they do not fit side by side over their bars (six
lengths drew `31.831.8`); then the settings, once when the
two ran with the same and a line each under its swatch when not. The picture and
the report read their bars from one function (`benchReportCards`), so the picture
draws no figure the report does not, and divides neither run into the other.
**What it ran on**'s `Peak memory` is what each machine held: its process's
footprint plus the weights its engine said were resident, both named on the
cell's title -- the footprint alone left out the file-backed weights and read a
278 GiB model across two Macs as ten-odd GiB on each (2026-10-28). Back is the
way out.

## The conversation

**The message goes to the machine that owns the model.** A model is on one
machine of a run and this page may be served by another — the operator loads it
on the MacBook, opens the mini's console, and the run is right there in the panel
beside the conversation. The message went to the *serving page's* own engine,
which had no model, and the answer was `No model loaded. Start one on Models.`
about a run that was up and answering. It goes to the machine this page is
pointed at when that machine is serving, else to this machine, else to the one
machine of the cluster that is serving; the server this page was served by hands
it over, which is the road a peer's log already takes. The line beside Send names
the machine when it is not this one, and a machine with nothing loaded refuses in
its own name — `No model loaded on Mac mini.`

The engine streams two kinds of delta: the model's thinking as
`reasoning_content` and its answer as `content`. Both are read, and the thinking
is drawn as its own block above the answer — open while it streams, and open
still when no answer followed, because a model that spends ten minutes thinking
has produced ten minutes of text and the screen should show it rather than a
waiting dot. The line above the message counts each: `4 120 chars thinking ·
2 chars · in 590.4s`. A stream that carries neither is the only one that is
unreadable, and it says which of the two things happened — the model stopped, or
the model is still running and sent something this page could not use.

**The panel beside the conversation says what it is talking to, and lets you
choose.** Its title is `Talking to`; under it the model's name and where it runs
(`On Mac Studio`, `Tensor across 2 Macs`), the Macs of a split each with its
state, the last request (status, prompt and answer tokens, speed) and the context
as a bar (`4,401 of 32,768 tokens`), each a grey label at the left and its value
at the right, as the machine panel draws them. When two or more models are
serving — one Mac each, or a split and a single — a menu at its head lists each
(`DeepSeek V4 Flash on this Mac`, `GLM 4.7 Air on Mac Studio`) in place of the
name, and the next message goes to the one picked; it starts on the rule above
(the machine picked on the map, else this machine, else the one serving), and a
later press on the map wins over it. The menu follows the cluster on every poll,
so a model another Mac starts while the conversation is open joins it. The only
way to talk to the second model was to go to Topology, press its Mac and come
back, and the panel was titled `Active run`, as if there were one. The last
request is the one the machine it talks to reported, read from that machine's own
figures, and a machine that has reported none draws none: the panel showed this
Mac's last request under the other Mac's model. The context bar is drawn only for
a model on this Mac, the one whose context the page reads.

**With nothing serving, the conversation says so once and the panel is not
drawn.** The conversation takes the whole width and its middle says `No model
running`, one line under it, and `Pick a model`, which opens the picker — both
when the machine is idle and after a failed run. The greyed-out composer leaves
its placeholder blank while that empty state is on screen so it does not repeat
it, reads `Launch a model to chat` when an earlier transcript is still shown,
and uses the full composer width on phones. The send shortcut hint is hidden. A
poll that finds no model
leaves a focused composer or a draft editable and
only Send waits, because a run a peer reports late used to grey the box mid
sentence and take the typing away. The panel beside it said `No model running` with its own button
above an empty column, while the conversation still offered `Ask your model
anything` and three prompts to start: two empty states that disagreed. The panel
comes back with the first model that serves, and draws no numbers before it: the
last request's figures stayed on screen after its model was gone. The
conversation has no dot field behind it, and the box to type in carries no label
of its own.

**An answer is drawn as the markdown it is written in.** Models answer in
markdown, and the reply was its raw text: `**`, `#` and three backticks around
code a person had to read past. The page draws it with a renderer of its own, in
`app.js`, because the console takes no library and no CDN: fenced code as a block
in the monospaced face that scrolls sideways rather than wrapping, with its
language and a `Copy` press over it; display and inline LaTeX math (`\[…\]`,
`$$…$$`, `\(…\)`, `$…$`) formatted offline into symbols, fractions, roots,
superscripts and subscripts while leaving currency amounts (`$5 to $10`) as
plain text; inline code, bold, italic and struck text; headings, lists (nested),
quotes, rules and pipe tables; links only to `http` and `https`, opening in a
new tab. It builds elements, never HTML from the reply, so markup a model writes
is shown as text. It draws as the answer streams: a block of code or display
math not closed yet renders as a block until its closing delimiter arrives. The
thinking block and the person's own messages stay plain text, and the message's
copy press copies the markdown as written.

**Every message carries the conversation so far.** Each request sends the prior
user and assistant turns in the transcript — including across a stop, a model
switch, or a page reload — until the person clears it. Stopping an answer
mid-stream keeps the text that already arrived in the transcript and in later
requests; stopping before any answer text arrived shows `Stopped.` and leaves
that placeholder out of later requests, as are error messages and prior
thinking blocks. Prior turns go as text so switching from a vision model to a
text-only one stays valid.

**An answer a lost machine cut off says so under what arrived.** When a machine
of the run goes mid-answer, the supervisor ends the stream with an `error` event
of its own (`Mac Studio stopped answering; the answer was cut off`) and
`[DONE]`, and the reply keeps the text that came and adds `The model stopped
early: …` beneath it, as for any error the engine sends. The errored reply is
left out of later requests, so asking again once the run is back picks up from
the conversation so far (`docs/NODE_LOSS.md`).

**A run that carries on without a machine is said once, in the bar.** The bar is
for things that happened, and a machine going is one: `Mac Studio stopped
answering. Running on this machine alone.` — the loss in the supervisor's own
sentence, then where the model is running now (`alone` for one machine, the
machines' names for several). It is read from the `failover: {lost, said}` the
replacement run's instance carries, so every console of the cluster says it,
including the one whose run ended for that loss: that machine would otherwise
read that its model stopped over a model answering one machine away. It is amber,
because nothing is broken, and a press puts it away for that run; the strip goes
on reporting the run. A loss nothing could carry on is the ordinary bar that says
the model stopped, in the supervisor's own sentence (`The model stopped while
serving; its engine last said serving, and it exited 1.`, or for a worker
`Mac Studio: The model stopped while serving.`), shown as it is; the engine's
last line is in Logs.

**A failed launch is put away once.** The bar's model-stopped sentence and the
`Launch failed` beside Launch are one failure said in two places, and the
supervisor keeps reporting the instance as failed until the next launch. A press
on the bar's close puts both away for that failure (the same key, the bar's
severity and sentence), so the strip does not go on saying what the person has
dismissed; the next launch's failure, with its own sentence, brings both back.

**The launch carries the plan for each machine going.** The plan the press asks
for (`POST /plan` with `failover`) runs the same arithmetic the banner draws over
the machines that would be left — Single
for one, the same strategy for several, led as `leaderNode` would lead it — and
puts each in the launch body's `failover`, last, keyed by the machine's node id
(each worker entry carries `node`). A plan with an error, or one the size count
calls short, goes as its own sentence instead: an estimate warns a person at the
button, and a relaunch nobody pressed has nobody to warn.

**A message that is already on screen is written into, not replaced.** The block
is rebuilt when its shape changes — the waiting dots become a bubble, the copy
control arrives with the finished answer, an error appears — and what is only
written in a box that has not changed shape is written into the node that is
already there. Replacing an element is replacing a reader's place in it: the
thinking block is 320px tall and scrolls, and a fresh node starts at its first
line, so a model that talked for ten minutes scrolled its own text back to the top
with every delta and nothing past the first screenful could be read. The same
replacement takes a selection and a fold the reader made. Measured: a replaced
node reads 0 where the node it replaced read 300; the same text written into the
node it is in keeps the 300.

**The thinking block follows its own stream.** It is a scroller inside the
conversation, and the conversation's follow is not enough for it: the newest
reasoning sat below its 320px cap while the log underneath was already at its
bottom, so the reader chased the text by hand. A live think opens at its latest
line and stays there while the reader is at the bottom of it; once they scroll up
to read, it is left where they put it — the same rule the conversation and the
Logs tab follow, applied to the box it is about.

## Settings live on the machine

The gear at the bottom of the sidebar opens the Engine settings view. Its outer
panel fills the canvas: a fixed bar across the top carries the title and the one
sentence about when changes land, a nav on the left lists the sections — one
link per section, in the order they are built, the link whose section is on the
screen lit while it is — and the sheet scrolls beside it. Each section is a card
of rows with hairlines between them: the section's own heading at the top, a
sub-heading where its rows divide (`Disk storage`, `Boundary saves`), the name
and its words on the left and the control across from it, the unit inside the
field at its right end. The nav gives its column back on a narrow screen, where
the sections follow each other. It uses the same fields, colors and themes as
the other views.

The first card is `Network`, above the cache, because every other setting depends
on reaching the machine: two rows, `Port` (said once -- the card is not named for
it) and `API key` (below, with the login), its words under the name, and the field with `Move the cluster` beside it in
the control column, as every other row is drawn. The port is not one of the
engine's fields: the footer's reset and the save leave it alone, and a move goes
through `POST /cluster/port` (docs/APP_BUNDLE.md, "The port"). A machine that
takes no control writes shows no Network card, its link in the nav goes with it,
and its field is off. A loose heading, a paragraph and a field under the last
card was another form inside the sheet.

These settings are the machine's
and not a model's — the KV cache is the engine's memory of the requests it has
answered, and how much of this machine it may take is a fact about the machine —
so a field on a model would save them onto one entry and lose them with the next,
and would be wrong for the other machine in a run.

The view holds the group the engine's own help calls **KV Cache**: `In memory`,
`Cache folder` and `On disk` in the Conversation cache card, and `Minimum
tokens`, `Cold prompt limit`, `Continued prompt interval`, `Trim tokens`,
`Alignment tokens` and `Reject other quantizations` under Advanced settings. The two options that heading also covers but which are not cache —
`--disable-exact-dsml-tool-replay` and `--tool-memory-max-ids` — are not here:
they are about tool calls, not checkpoints, and belong in a model's Engine args
like any other flag this page does not name.

The cards run in the order a person reaches for them: Network, then **Model
sampling**, then **Model lifetime**, then the **Conversation cache** (what the
engine calls its KV cache: conversations kept in RAM and on disk), then the
folded advanced settings and About. The cache card stood first, so the sheet
opened on the engine's vocabulary instead of on what a person changes.

The **Model lifetime** card holds the one setting in this view that is
not the engine's: `Unload when idle` (the engine's TTL), this machine's rule for when a model nobody is
asking for is no longer worth the memory it holds. The engine has no flag for
that, so the supervisor owns it — the number here is read by this machine's own
supervisor, and it applies to the model that is running too, not only to the
next launch. `0` keeps the model loaded however long it sits.

The next section, **Model sampling**, holds the four knobs the engine takes per
request rather than per launch: `Temperature`, `Top-p`, `Top-k` and `Min-p`,
and `Max tokens`, which is a launch flag (`--tokens`, the longest answer when a
request names no limit; the engine's own default, 393216, is its placeholder,
and the context's room cuts it shorter).
These are not the engine's flags — it has none for sampling, and its own served
model list names the four among a request's supported parameters — so a field
here holds what this console asks for on every request it makes, and what the
supervisor writes into any other client's request that leaves the knob out
(`supervisor/README.md`); no launch is started with them. The panel is named for what it samples — the model's
output, not the machine's — and its head says nothing else. The engine's own
sentence about its default thinking mode used to be carried there, which was
the page arguing with itself: the words for it live on the model form, where
the per-model override is made. A model's own sampling (the Models view's
Settings panel) overrides the machine's for that model, and empty hands the
decision back -- to the model's maker first. DeepSeek, Z.ai, Qwen and Meta each
publish the sampling they recommend on the model's card, and the supervisor
keeps those numbers by the file's `general.architecture` (`row.gguf.recommended`):
the model form shows them in its fields where the entry has none, so what the
form holds is what a request gets, and they stand before the machine's. A knob
a maker publishes nothing for (min-p but Qwen's, top-k but Qwen's and Muse
Spark's) falls to the machine and then the engine.

**Defaults belong inside these inputs.** This view uses the confirmed numeric
defaults as placeholders: 4 GB, 512, 30000, 10000, 32 and 2048 tokens, and
1800 seconds for Unload when idle — that one is this program's own default rather
than the engine's, thirty minutes of nobody asking before the model is
unloaded — and the engine's own sampling numbers beside them: `1` for
Temperature, `1` for Top-p, `0.05` for Min-p and `0` for Top-k, which every
request starts with and which samples the whole vocabulary. In memory says `0`:
without `--kv-mem-cache` the engine opens no RAM tier, a typed `0` is off, and
off is passed as no flag at all, since the engine reads a bare
`--kv-mem-cache 0` as a size with no unit. Batched sessions says `2`, which is
what an empty field runs: a launch is given `--batched-session 2` when neither
the machine nor the model names a count, so a second conversation keeps its own
live state beside the first, and two clients taking turns do not each prefill
their whole history again on every request (one session belongs to whoever
spoke last, and a conversation that carries an image is in no cache to come
back from). The plan counts the second session's memory and gives the engine
one where two do not fit. A typed `0` or `1` is one session and no batch
scheduler; `0` is passed as no flag, since the engine refuses
`--batched-session 0`. Batched sessions is the machine's own: a model's registry entry may still
carry `batched_session` from a hand edit, and the machine's value, when it
passes, takes its place. The cache folder's placeholder is
the machine's own default folder, `~/Library/Caches/ds4` — the folder the cache
would sit in when the field is empty, which is also the volume the On disk
row is measured against until another folder is named; a leading `~/` is the
supervisor's to resolve. `On disk` is typed and drawn in GB, as `In memory` is, and
the page sends the engine its megabytes (`4` is `--kv-disk-space-mb 4096`): the
row read `4096 MB` beside a memory row in GB. The Port's line says what to do
before moving the cluster — `Stop any running model first` — rather than what may
not happen. `About` names the build once, `Version 9f2c41a07` (the supervisor's
own `jucee-supervisor-` name on hover), and the day it was built, `Feb 6, 2026`:
it had drawn one build twice, as an engine version and an app version.
Placeholders aren't values: an empty input sends an empty override. This is
the approved exception to the no-placeholder rule for saved settings.

**The line and the mark say different things.** The line under a name is the
page's plain-language account of what the setting does to this machine. The mark
beside the name is the authority's own sentence, verbatim: the engine's, from
its help, for its flags — and this program's for Unload when idle, which the
engine has no flag for — as the rule above requires: a field reads with no
hover, and the authority is one hover away.

**A path is the server's answer, not the page's question.** The cache
folder's picker asks this machine what is in a folder and draws what comes back:
the path it *resolved* — a symlinked folder appears as its target — and, for a
folder this machine will not offer, the sentence saying so, in the place the list
would be. It used to start from the model folder and keep printing the path it had
asked for, so a symlinked model folder came out as "no subfolders here" — a
refusal wearing the words for a folder that is empty — and the model folder itself
offered nothing, because checkpoints do not go among the weights. The places the
machine offers to start from (`roots`: its home and `/Volumes`) are buttons at
the picker's head, `Home` and `Drives`, the one the open folder sits under
pressed: the picker had opened at home with a breadcrumb that only walked down
from it, so a drive the machine offered was out of reach unless its path was
typed into the field first. Each folder is a row with a folder mark and a chevron,
and the open folder's path is written as the field writes it (`~/Models`). Inside
the app, Browse is the Finder's own panel (`window.pickFolder`), and this picker
is what a browser elsewhere gets. The Browse
button is a control that writes a setting, so it is off with the fields when the
supervisor is read-only.

**A size is drawn against the machine that has to hold it.** `In memory` and
`On disk` are set on the machine's own bar: under the row, one bar whose far end
is the machine's own measurement, the cache in blue from the left and, on the
memory row, the serving model in grey after it, with what is left after both
named beside it (`KV cache 35 GiB (36%) · Model 22 GiB · 39 GiB left of 96 GiB
RAM`). Dragging or pressing anywhere on the bar sets the size, and the arrow
keys move it a gibibyte at a time: the bar carries a range input across its whole
width, drawn invisible, so the keyboard and a screen reader still have a slider.
The rows had a native slider beside the field and a second bar under it saying
the same thing, and a box reading `35GB GB`. **A cache in memory larger than the GPU's
wired limit is refused**, in the sheet's note and with Save off
(`Conversations in memory need 200 GiB. This machine wires 120 GiB for the GPU.`): a
cache that cannot fit with no model loaded is a fact, not an estimate. The
model's share beside it stays a warning, because what it weighs depends on the
model launched next. The RAM row is drawn against the wired limit
(`iogpu.wired_limit_mb`, which the supervisor reports as `gpuBudgetBytes`)
where the machine has one — the model and its cache live inside what the GPU
may hold, not inside the whole memory — and against the memory itself when it
has none. The disk row is drawn against the space the cache folder's volume
still has, which `/engine/space?path=` answers for the folder the field holds —
its name as the Finder would print it, its free space, and a sentence when this
machine will not say. A leading `~/` is that machine's to resolve: the console
cannot spell the home directory itself, so the supervisor expands it before the
walk, and the folder the empty field's grey default names —
`~/Library/Caches/ds4`, the folder the cache would sit in anyway — is measured
from the moment the sheet is filled. An empty field still sends no override;
the default is measured so the budget row has an end to reach, never sent to
the engine. Where nothing has been measured — a machine that refuses to answer
about the folder — the slider and the bar are absent rather than empty, and the
field stands on its own: a control with an end nobody measured is a value
nobody measured.

The RAM row's legend carries the model that is already serving here, from the
same resident figure the chrome's model card uses, and the figure `left` is what
the limit still has after the model and the cache. An empty disk field is the
engine's own 4 GB, drawn and named as `the default`; an empty memory field is no
cache at all, `Cache off`. The bar's sentence warns and never refuses. A
cache bigger than what the limit still has — `Over by 16 GiB. The model and
cache need more than the 96 GiB wired for the GPU.` — and a budget bigger than
the volume's free space — `Only 1.8 TiB free on Macintosh HD.` — are said in
the block under the field, and the press stays live, because the free figure is
a measurement of this moment and the engine is the authority on what it will
accept.

The field takes a number of gigabytes on both rows, and the page sends the engine
its own spelling: `35` is `35GB` to `--kv-mem-cache`, a fraction is whole
megabytes (`1.5` is `1536MB`, which a saved value reads back as `1.5`), and `4` is
`4096` to `--kv-disk-space-mb`; a memory size typed with another unit (`512MB`) is
sent as typed. A disk size of 0, or one past the engine's integer of megabytes
(2,097,151 GB), is refused in the sheet's note with Save off, since the engine
exits on either. The bar writes into the field and is never sent anywhere. The engine's own parser reads those
units binary — `5GB` of memory is 5 × 1024³ to it — so the GiB and TiB beside the
bar are the same number the field holds, in the units the rest of the page uses.
A value that is not a whole notch, `512MB` on a slider that moves a gibibyte at a
time, leaves the slider disabled: it cannot sit at half a notch, and the number
says what is there.

The notch at the left end leaves the field **empty** rather than writing `0`,
because the two rows do not mean the same thing there: a RAM size of nothing
opens no tier at all, while a disk budget of nothing is the engine's own default
(`--kv-disk-space-mb N … Default when enabled: 4096`), and a default is a budget,
not an absence. An empty field sends no override, which is what both ends mean.

The sections are KV cache (RAM and disk), Model lifetime, Model sampling and
**Advanced settings**. Advanced settings is closed until it is pressed open, and
holds the checkpoint policy, its boundary saves and Compatibility: when a
conversation is saved to disk and whether a checkpoint from another quantization
is reused. The engine's defaults for them are what a machine wants, and an
operator who has not read the engine's help has no reason to change them, so
they do not stand open beside the settings people do change.
Its link in the nav opens it as it scrolls to it. The last panel,
**About**, shows two mono rows from the supervisor's `build` payload:
**Version** and **Updated** (its build time). The **Version** row combines
the bundle's `CFBundleShortVersionString` (`build.app`, read by the supervisor
from the bundle it was started from) and the supervisor's commit (`build.git`
with `jucee-supervisor-` stripped). When both match (a local build from one
checkout) or when the supervisor is run from a checkout with no bundle
(`build.app` absent), **Version** shows the commit once; when they differ (a
tagged release such as `v0.1.0` or an A/B bundle carrying `<engine>-<app>`), it
shows both separated by `·`. A version answers
"which build is this", not "what is happening now", so it lives with the other
facts about the machine rather than in the chrome, which spends its rows on
what changes; no build payload, no panel. The console's own build rides the
version row's tooltip, where it answers "is this page older than the server
serving it" without taking a row. The foot of the view is its one bar of
actions: the one rule a reset depends on — empty fields keep the engine's
default — beside **Reset to defaults**, which empties every field so the next
launch starts from the engine's own defaults, an edit like any other for the
operator to save. Every field already empty is the defaults themselves, so the
button is off when there is nothing to undo. An edit turns the bar's words to
Unsaved changes and puts Discard changes and Save settings beside the reset,
Save last. On a phone the bar then rides the bottom of the screen, so Save is
in reach from the field just changed. The save actions were a card of their
own under About, with the reset in a second bar below it, and on a phone Save
wrapped to a line of its own (2026-11-15). Saving keeps the view open;
Discard restores the last loaded or saved values. Polling and switching views
preserve unsaved edits. A failed load blocks editing and offers Try again; a
failed save preserves the edit. Read-only supervisors show values with
disabled controls.
Settings always address the supervisor serving this page, regardless of the
selected model or peer.

They are stored by the supervisor in `engine.ini` beside the registry, one
`key = value` line for each value that was set, and read by every launch on that
machine: `GET /engine` what it holds, `POST /engine` to write it, with an empty
value meaning the engine's own default. A launch passes them **after** the
model's own settings, so where a model names the same flag the machine's answer
is the one the engine reads last.

The four sampling lines are stored in the same file and carried by the same
payload, but no launch is started with them and no launch could be: the engine
has no flags for sampling, and the numbers go into the requests instead: the
console carries them on every request it makes, and the supervisor writes them
into another client's request that leaves a knob out.

## The model library

The Models view is two libraries behind one switch. **Installed** is the
registry's rows — which are the cluster's, the same on every machine
(`docs/TOPOLOGY.md`) — the files in this machine's folder that are not registered
yet, and the Settings panel for the selected one. **Downloads** is what can be
fetched: the packages the engine's fetch script lists.

**Unfinished downloads are listed with a way to finish or clear them.** A
stopped fetch, transfer or conversion leaves its unfinished file in the models
folder (`supervisor/README.md`), and nothing showed it: a 21 GiB
`GLM-5.3-Flash-Q8_0.gguf.partial` sat there for a week (2026-10-17). The Models screen lists
each on this machine, under Transfers, with what it is (a download, a transfer
from another machine, a conversion), how much is there of how much where that is
known, and how long ago it was last written. **Resume** carries a download on
from where it stopped, through the catalogue entry it belongs to; a conversion
resumes from its own script and a transfer from the machine that sent it, so
those offer no Resume and say so. **Delete** asks once, in the row, and removes
the file with its sidecars. The one being written is not listed.

**Cached slices are listed under the library.** A worker is sent only the layers its
engine reads and keeps them for the next run (`supervisor/README.md`, "A worker
keeps only what it maps"); `/models/slices` names them, one row a model, each
machine answering for its own. The Models screen draws each: the model by its
name, its layers in words (`token embeddings, layers 0–13, layers 20–output`),
what the disk holds, when it was last used. **Delete** gives the whole slice back,
asked once in the row; while a model runs on it the press is off and the row says
which layers it is using. The panel sits after the library, not above it: the
library is what the screen is for, and three rows of the engine's own leftovers
opened every visit to Models. Unfinished downloads and transfers stay above,
because each asks for a decision and one sat unseen for a week.

**Downloads is one card a model, and one press.** A **package** is a model, and
its **variants** are the sizes of it — Q2, Q4, MXFP4. Above the grid sits a
memory bar showing each answering Mac's RAM (and combined cluster RAM when two
or more Macs answer). Each package is a card: its name and parameter count at
the top, stacked Pure / Fresh / Squeezed rows showing the RAM tier, resident
RAM vs. download size, and the planner's fit verdict, then shared companions in
the footer. While a download is running, progress ticks update only the
progress bar in place without rebuilding the catalog grid or its controls.
The files, the launch configuration
and the requirements sentence are behind each row's fold (`11 files`, or
`Details` when the package is one file), and so is `Download again` for a size
already on disk.

**Where a size runs comes from the planner (`GET /setup/pick`).** The planner
evaluates every runnable catalog package against every answering Mac's ceiling
(90% of `memoryCeilingBytes` when measured, else 85% of physical memory):
checking single-Mac fit first (`Runs on this Mac`, `Runs on Mac Studio`, `Runs
on either Mac`), then combined asymmetric cluster memory (`Runs across your 2
Macs`, so a 256 GB Studio + 128 GB MacBook Pro runs a 278 GiB model without
demanding identical Macs), then SSD streaming fallback when the target supports
it (`Runs on this Mac (SSD stream)`), and otherwise naming the minimum memory
needed (`Needs 384 GB+ total RAM`). For legacy or fixture catalog items without
`residentBytes`, `N GB` and `N × M GB` memory figures are evaluated the same
way. A figure of any other shape, or none, draws no verdict at all — never
`Needs` — and a machine that has not reported its memory takes every verdict
out. The verdict is an estimate from the catalog's figures, not a launch plan,
so it never turns a press off: Topology's plan judges the launch. A size larger
than this Mac's free disk says so under its row (`This Mac has 24.1 GiB free.`),
and its press stays live, because a download can be queued before the space is
made.

Each size's facts come from three different places, which is the point of the
row:

- the **quant** and the **download size** are the fetch script's own words for
  that target (`--list-tsv`); the page does not convert bytes or guess a size;
- the **machine memory** (`96 / 128 GB`, `128 GB`, `256 GB or more`, `2 × 128 GB`,
  `256 GB, or 128 GB + SSD streaming`, `128 GB + n-grams on SSD`) is the
  settings table's figure in `supervisor/settings.c` for the engine's target
  id, read from the downloader help that ships with the engine and put in the
  page's own words for SSD streaming and n-grams. **It is a memory figure and
  nothing else** — a size,
  sizes to choose between, or machines of a size. The help's sentence about what
  a target is *intended* for (a backend, two machines, SSD streaming, a
  disk-space warning) is not a size and does not go here: it is quoted in the
  target's requirements, behind the row's fold. So a target the
  help gives no figure for — `glm53-q4` is two Macs or one Mac streaming — shows
  no memory and no verdict, and `Two Macs or SSD streaming` never sits beside `2 × 128 GB`
  as if the two were the same kind of answer. The table never adds a target: an
  id it does not know is still listed, with its label and size and no memory,
  because a target the script offers is a target this machine can
  fetch;
- nothing else. A guidance the help does not state stays empty rather than being
  computed from the download size, which is disk and not memory. Both the figure
  and the sentence are the help's own words: a paraphrase here is a second
  opinion about somebody else's program, and it drifted — a target intended for
  two-Mac tensor parallelism was reading as a memory requirement.

**Two things live on a disk, and the page never calls them the same.** Qwen3.8's
SSD is its **n-gram table**: a disk-only region at the end of the same file,
which the engine unmaps and reads a row at a time (V4.1's two Engram tables are
the same kind of region). It is always on, the guidance says `64 GB + n-grams
on SSD`, a V4.1 size says `N-grams on SSD` on a line of its own under its memory,
and SSD streaming, the engine reading a model's weights from the file, is named
only where the engine streams that model: V4.1 Q2 says `256 GB, or 128 GB + SSD
streaming`, its streaming half for one 128 GB Mac, and Qwen3.8, which the engine
never streams, said `+ local SSD` and read as streaming (2026-11-15). What the
tables cost is the `resident · on disk` figure the banner prints (`93.2 GiB
resident · 189 GiB on disk`). What can be chosen is where its rows are read
from, and that is the model's `N-grams` (Default, RAM or SSD, shown only for a
file that has such a region): Default leaves it to the engine, which holds the
tables in memory when the weights and the tables fit in 70% of the machine's
RAM and otherwise reads from the SSD, keeping only the rows prompts touch; RAM
and SSD force one or the other. **N-grams held in RAM that a machine cannot hold
turn the button off**: the plan counts each machine's own share of the weights
and every table it opens -- every machine of a tensor run, every stage of a Qwen3.8
pipeline, and the stage holding layer 1 or 14 for each of V4.1's tables --
against the engine's own 70%, and says `N-grams in RAM need 188 GiB on MacBook
Pro. It can hold 89.6 GiB.` as the plan's refusal, beside an `N-grams on SSD`
switch that changes this launch only, the way the `SSD streaming` switch does.
The switch stays while the launch carries a choice, so it can be put back, and
the choice ends when that launch is sent: the next launch reads the model's own
setting again. **A Qwen3.8 launch on one machine also counts the table as memory
the GPU holds, but never at the cost of a session** -- run alone or as Co-Prefill's
leader, with its drafter on, where the engine holds the tables in memory -- because
the engine's GPU round keeps the table resident beside the weights. The table is
counted only when every batched session the launch asks for fits beside it under
the machine's memory guard ceiling; where they do not all fit, the plan counts no
table and offers the sessions it would without the round, because a second
conversation's live state is worth more than the round's few percent, and the
engine follows the same rule and says that the round declined. Developer switches
in the entry's environment that turn the round off (`DS4_QWEN4_ROUND=0` and the
rest the engine reads) leave the table uncounted too. **SSD streaming** is a different thing — the routed experts staying in the
file and being read as the tokens need them — and it is the flag the engine
refuses for that family outright ("Qwen3.8 requires Metal (or --cpu
--first-token-test); SSD streaming, DSpark, external MTP models and power
throttling are not supported" — the engine's own sentence), which is why a Qwen
model is offered no streaming switch at all. A
Qwen row never says `SSD streaming`; that phrase is the switch, and the n-gram
region is a size. Streaming is never a default: an entry that does not say
`ssd_streaming = true`, and a launch that does not choose it, runs resident —
the topology screen's streaming toggle is how a model that does not fit gets
it, and an entry's saved `true` is the only other way it comes on.

**A blend is a row; a model is a row and its files.** Removing a blend — a row
and nothing else — asks twice in the row itself: the first press arms it, the
glyph becomes the tick, which is the page's mark for "yes, that one", and the
arming lapses after eight seconds, because a tick on an icon control also reads
as "done" to anybody who has not hovered it. Removing a model opens a dialog,
because the row's two presses could only ever answer one of its two questions:
the entry goes, and what happens to the weights is a choice the operator makes
with their eyes open. The dialog lists every file the machine named beside that
row — the name it gave and the space it takes — and a file that stays says in
words why it stays (`also the weight file of deepseek-v4-flash`, `outside the
models directory (…)`) rather than being left out of the list, because a row
that quietly did not appear reads like a file the page forgot. When the entry
names more than one file, each file this machine owns is a checked box and the
operator's unchecking is the request: the press names the space that comes back
and moves as the boxes move. One file asks with no box — a question with one
answer needs no checkbox beside it. Two presses answer: `Remove`, and
`Delete 54.0 GiB`, the second one absent when nothing this machine owns would
go, and when some boxes are cleared the request carries the operator's own list
(`file=a.gguf,b.gguf`), with every cleared file named among the kept and saying
so. Closing it decides nothing. The files and their reasons are the
machine's own (`files[]` on `/models`), never the page's guess about which path
looks like a model; what the machine will delete and why it will not is
`supervisor/README.md`.

**A press answers with the page's mark, then asks again.** The copy press beside
a model's file is the chat's copy control: the same paper glyph, the same unboxed
shape, and the same answer — the tick in the colour of a thing that worked. It
carries no words because two of them wrapped onto two lines inside the header,
which is a narrower box than the one that made the rule; the words ride on the
accessible name, which a screen reader reads and a hover repeats. A refusal is
the same vocabulary: the paper glyph in the danger colour, because a console
reached over the network is not a secure context and the clipboard is routinely
refused there — and the name says what to do instead, since the whole path stays
selectable in the disclosure under it. Both answers lapse after two seconds: a
control that stays answered has stopped being a press, and the header is reused
for the next entry. The two state colours are `.is-done` and `.is-error` on any
button, repeated with `:hover` because the answer is drawn under the pointer that
asked for it and the icon control's hover colour is the heavier rule.

**A row is two lines and its actions.** The model's name, with its size at the
right; under it where the file is and what it is doing (`Running` in green, or
`on this machine, Mac Studio 1`), with the run button beside it and the remove
button shown on hover, on the selected row and on a touch screen. The registry
id, the architecture and the switches the entry runs with are not on the row: the
Settings panel beside it names the id and the architecture, and the switches are
settings; three lines of `deepseek-v4.1-flash · 467 GiB · deepseek41` under every
name were the engine's own words, said for every model. What is wrong is said on
the second line, in plain words and the warning colour, only when it is: `Can't
run: unsupported model type` for an architecture the engine does not know,
`Settings differ on Mac mini`, a file whose header could not be read with the
reason. A companion or a projector says so in the same place (`vision encoder`).
The whole of the id and the file it names are on the row's tooltip and in the
Settings panel. Over the list one line counts the models shown (`10 models`); the
other counts and the registry's path are its hover, not a sentence across the
screen, and the menu and filter beside it carry no labels of their own. The
menu says which files it lists in the words a person uses: `Ready to run` (the
registered models), `Not set up yet` (files in the folder with no entry), `All
files` and `Add-on files` (encoders, projectors and drafts that load beside a
model); it said `Configured`, `In the folder`, `Everything on disk` and
`Companions`, the registry's own terms.

**An entry whose weights are elsewhere says where, and is run there.** The
registry is shared and the GGUFs are not, so a row can name a file this disk does
not hold. Where its state goes it names the machines that hold the weights — `on
Mac Studio` — and its size, architecture and layers are what that machine read
from their header, because a figure the holder measured is a measurement and a
`0 B` standing for one this machine could not take is a placeholder. A file no
answering machine holds says `not on any machine`, and its size is absent —
there is no measurement to draw, and the entry is one to fetch again or remove.
Its name is
the model's own for the same reason: a row called `glm53-q4` here and
`GLM-5.3-Flash Q4_K` on the next machine was one entry with two names. The same
words stand in the picker, beside the chrome's model name and in the Settings
panel's state.

**Every console proposes the same leader.** Until the operator picks one — a
click on a ring, or the header's machine menu — the leader is the plan's best
machine (`bestLeaderNode`): one that holds the weights, then the one the GPU may
give the most memory, then the machine id, which reads the same on every
console. Each console used to propose its own machine, so one launch pressed from
the Studio's console led from the Studio and from the MacBook's app led from the
MacBook: a different split and a different speed, decided by where the operator
sat. Requests are relayed to whichever machine serves, so the machine at hand has
no claim on the lead. A pick stands until another model is picked; a pipeline
whose split does not fit under the leader still moves the lead to one where it
does. When no machine holds the weights the console's own machine stays, and
the refusal names it.

The leader is the operator's, and the weights ride to it. A chosen leader
without them keeps the lead in Single, Pipeline, Tensor and Co-Prefill alike, the blue ring
on it, and its press asks first: `Copy and launch?`, saying what moves, how
large, and from where to where (`… is currently on Mac Studio. It will be copied
to this machine and launch automatically once the transfer is complete.`, or for
a resident Pipeline leader, naming its layers and stage slice size);
Cancel launches nothing. A machine that held them used to take the lead in the
same press (`holdingLeader`), so on a cluster whose file sat on the Studio no
click could lead from the MacBook (2026-10-21). **A pipeline whose split fits
only under a machine without them is led from it all the same** (`fittingLeader`
orders the holders first, then the rest): the machine of the plan that holds
them sends the leader's stage layers as a slice (or the full model when SSD
streaming is on) before the leader starts, and the plan says so once — `Mac
Studio 1 sends this machine its layers, 193 GiB, before the run starts.` The press goes
through that machine (`/cluster/launch` with `viaHost`), and a benchmark's does
too. V4.1 MXFP4 sat on the Studio alone, only the MacBook Pro's split fitted, and
the plan refused a launch the app could run. The plan used to refuse a
leader without them, naming the machine that would work: a choice the page could
see, made the operator's to make. It refuses now only when no machine of the
plan can send them, in a sentence that names the machines that hold them
(`Pipeline needs the model's weights on the machine it starts on. They are on Mac
Studio 1. This machine doesn't have them.`). For a holder left out of the plan
the refusal names it (`Single needs the model's weights on the machine it starts
on. They are on Mac Studio. This machine doesn’t have them.`), and when no
machine that answers holds them, `<file> isn't on this machine, and no machine
that answers has it.`
A selected machine that is not answering keeps its
ring; what it holds is not known, and the plan says it is not responding. The row's
own Run starts a model on this machine, so it stays off for these, and its hover
says where they are. Its settings are still the entry's and are saved from here
like any other's — the save reaches every machine, the file stays where it is. It
is never `unreadable`: that is a file that is here and could not be read, and an
operator reading it goes looking for a broken file.

**An entry two machines wrote differently is a question on the Models screen.**
Before the registry was shared every machine kept its own, and two of them can
hold one id with different settings; neither is the later one, so neither is
taken (`docs/TOPOLOGY.md`). The row says `differs on Mac Studio` beside the
warning mark, and the Settings panel opens on what differs — one line per setting,
named as the panel names it, with each machine's value (`Default` where one has
none, `On` and `Off` for a switch, as the switch reads) — and one press per
machine, each machine named once: `Keep this machine's`, `Keep Mac Studio's`.
The press is the answer and is written as a save, so it reaches every machine;
the question is gone on the next poll everywhere. There is no "keep all": each
entry is a model somebody tuned, and each one is read before it is chosen.

**Four settings are this machine's.** Threads, warm weights and SSD streaming's
expert cache and resident layers are about the memory and cores of the machine
they are saved on, and the registry keeps them out of what it shares. They are
in the same panel as the rest, and a save writes them here alone.

**Companions are not chat models, and the default view is chat models.** The
filter's first view is what somebody opening the tab is looking for — the models
this machine is set up to run — so a vision encoder, a projector, or a side file
the engine's own fetch script says is not runnable on its own (`LINK_MODEL=0`,
the draft and its reference model) is out of that view and into the **Companion**
one, where the row stands with its kind named. The catalog's own answer about
which targets are runnable is the fact: a file the catalog never spoke about — a
model installed by hand — stays a chat model, because an entry the script never
offered is not one it refused. A companion row whose file some entry already
names as its vision, draft or MTP model says `attached to <that model>` instead
of `attach to a model`, because the model's row is where the attachment lives and
a row asking for an attachment that exists is arguing with itself.

**Blends are launches somebody named, and they live in a view of their own.** A
blend is a registry entry that names a model, a way of spreading it and the
machines it runs on — one unit the whole deployment is launched through in one
press — and it is not a model of its own, so it is out of the default view and
into the **Blends** one, where its row is the same two lines as a model's: the
entry's id, and under it the model it names, the way it spreads (`pipeline
across 2 machines`), and the state its machines are in right now. The state is
the server's own live answer — `ready`, `busy`, `degraded`, `absent`, or
`running` when the deployment it describes is up — read on the request that
carried it and never from a snapshot taken when the entry was written, because
a preset that names machines is a selection made now: the machines are
re-resolved against the cluster on every poll, and a machine that is not there
is simply not in the plan. The row's Run press is refused before anything is
sent while the unit cannot run — absent, degraded, or busy — and the state
column says which of those it is; Remove is the registry entry's own, and the
machines it names are never touched.

**The Blends view is a view of the list, not a kind of file.** The answers to
"which models does this list show" are **Installed**, **Downloads** and
**Blends**, and they are one control: a saved deployment is an entry in the
registry beside the models, and the list the operator already reads is the one
that shows it. The **Show** menu names kinds of *file* — configured, in the
folder, on the disk, companions — so it leaves the screen while the blends are on
it rather than offering a choice about a list with no files in it, and pressing
**Installed** brings it back with an answer it can honour. The three radios are
written on every draw of the Models screen, not inside the panel each one opens:
a panel whose redraw is skipped when nothing it reads has changed would leave a
radio holding the answer it had, which is a control lying about the screen.

**A chosen blend's facts take the column the model's settings use.** A blend is
three lines in the registry — a model, a strategy, the machines it names — and a
row carries the first two. The panel wears the model's own measurements — the
head with the entry's id and its facts, the type, the spacing — so a blend and a
model read as one screen with a different subject, and the model's settings stand
down while it draws: the screen is answering about a plan, and a second subject
stacked under it is two panels arguing. It carries no presses of its own: the run
is the chrome's press and the row's, and the entry's removal is the row's, so the
screen keeps one control for each action and this column reports.

**A tensor plan shows the split the launch will use.** The supervisor sizes each
machine's share of the routed experts from what it measured the last time it ran
the model (`supervisor/README.md`), so the faster machine holds more and both
finish every layer together. The plan asks it the same question without
launching (`/tensor/shares`, ranks in launch order: the leader, then the plan's
other machines) and draws the answer: each machine's card and ring say its
experts (`215 of 256 experts`, `215/256 experts`) and its card the bytes that
share costs, and the banner names every machine's experts once. When the
supervisor gives a prompt's prefill a split of its own (`prefillShares`), the
banner's sentence names it after decode's (`…, and Mac Studio 240, MacBook Pro
48 when reading a prompt`), and each machine's bytes are the union of its two
ranges, which is what its engine maps. Until every
machine in the plan has run the model once the split is even, the plan draws
`1/N` as before, and that run is the measurement — unless a machine cannot hold
an even share, and then the supervisor answers with a split as even as each
machine's memory allows, and the plan draws it like a measured one (`239/256`,
`17/256`). When no split fits, the supervisor answers with the figures its
launch would refuse by (`short`), and the plan's sentence is made of those, so
the plan and the launch refuse together: `Tensor needs 4.2 GiB on Mac mini. Mac
mini can hold 3.0 GiB.` — one expert beside the weights every rank maps whole,
against what the machine can give; when the other machines together leave at
most an even share for the tightest machine (with at least one other machine
holding an even share when equal), that remaining share on that machine; or
otherwise the even share `on every machine`.

**A running tensor split is drawn as it stands, not as it was launched.** A
model whose split follows the machines (`tpFollow`, `supervisor/README.md`)
moves its experts between the ranks while it runs, so the share a launch began
with stops being true. A machine serving a tensor run reads `tensor · 236/512
experts` on its ring and its row, the count its engine holds now (`tpExperts`
on `/instance`), and `· moved 3×` after it once the split has moved in this run
(`tpSplit.moves`); the running blend's Share column draws the same count. The
plan for the next launch stays the supervisor's answer to `/tensor/shares`,
which starts from where the last run ended. When the supervisor plans windows
(`windows` beside `shares`), each machine's bytes are its window's, since that
is what its engine maps: a leader that maps every expert is charged every
expert while its card reads its share. The setting is one of the model's
tensor switches (`Split follows the machines`: Default, On, Off), offered to
every family that runs as tensor, and a launch that names its split keeps it
whatever the switch says.

**The leader of a tensor run writes the answer alone unless the split measured
faster.** `Decode on the leader` (`tpDecodeLeader`: Default, On, Off) is a tensor
switch of the families whose engine can decode on one machine of a split,
DeepSeek V4.1, GLM-5.3, Qwen3.8, Muse Spark and DeepSeek V4. Default is on
unless a stored benchmark of this split decoding by rank beat the leader alone
on decode (`supervisor/README.md`). With it on the machines share a prompt's prefill
and the leader decodes; the leader's card then holds every expert, because it
must map them all to run alone, and a leader whose memory does not hold them
keeps every machine decoding, which the log says
(`supervisor/README.md`). A launch that names its split keeps every machine
decoding whatever the switch says.

**A Qwen3.8 tensor run keeps each machine's rows home where every machine has
room.** `Own rows in prefill` (`tpRowsHome`: Default, On, Off) is a tensor switch
of Qwen3.8 alone, the family whose engine runs every expert for a machine's own
rows of a prompt. With it on no rows cross the cable in prefill and every
machine's card holds every expert, because each must map them all. Default is
on where every machine of the split keeps 16 GiB free beside every expert, and
the log names the machine that decided it either way (`supervisor/README.md`).
A launch that names its split keeps it whatever the switch says.

**The plan if launched now is the Topology screen's own, asked for the blend.**
Under the facts, the panel draws what the launch request would carry: the
supervisor's plan over the blend's own machines — the same planner, the same
ceilings, the same slices — and not a second arithmetic that could drift from the
one the launch uses. A tensor plan is one row per machine with its share —
`1/2` when the experts split evenly, `215/256` when the supervisor has a
measured split for these machines (below); a pipeline plan is the whole model as one bar split by stage, the layer
range each stage holds, and the wire the layers travel next, drawn broken (`—`)
at the end of the chain; and each row carries what the plan charges the machine
against what the machine measures free, a meter that goes amber past nine parts
in ten and red past all of it, and what the machine is doing now (`serving
<model>`, `holding <model>`, `free`, `offline`). The swatches and the segments
take the machine's own colour — the same hash the rings on the canvas paint, so
a row, a segment and a ring are one mark. The plan's own sentences — a machine
left out, a split that runs short, a link nobody has measured — are the notes
under the rows, the same list the banner on Topology draws, and the State fact
agrees with them: a plan the plan itself calls short reads `Won't fit` in amber,
because the estimate has been wrong before and a guess refuses nothing. The
section is drawn when the model the blend names is in the registry — a plan with
no model behind it has no numbers to draw, and the refusal speaks alone. A
machine the entry names that the plan cannot question still gets its row —
dimmed, `offline`, and no numbers, because what the plan would charge a machine
that is not answering is nobody's guess to draw — and the bar and the plan's own
notes stand down while it is gone: a split of whoever happens to answer is not
this blend's split, and the refusal below says what the absence means.

**Saved in the registry is the three lines the entry is.** Under the plan, a
monospace block quotes the file's own shape — `blend`, `mode`, `machines` —
wrapping long names cleanly on narrow screens, and one hint says why everything
above it is not stored: the layers, the sizes and the fit are worked out again
every time the blend launches, so they follow the machines as they answer now,
not as they answered when this was saved. On narrow screens and narrow detail
panes, each machine row in `Plan if launched now` stacks its name, share,
memory bar and link cleanly instead of clipping horizontally.

**A blend is renamed in place, like a model.** Pressing the blend's title turns
it into the same inline name field as Model settings, revealing the panel's
bottom `Save` and `Discard changes` bar (and supporting Enter / Escape). Saving
posts `POST /blends {"from","id"}`, keeps the renamed blend selected across the
Blends list and the model picker, and reports collisions or invalid names in
place without losing the typed text.

**The reason the row's press cannot go is drawn in the refusal's own voice.** A
fact that stops it (`A machine this blend names is offline: studio-display. A
deployment that cannot count a machine is unavailable, not slower.`), and the one
sentence that is not a refusal — the plan is up, so it must not be taken out from
here — drawn plain, because a serving plan coloured as a fault is the page
calling a run an error. Not in the bar across the top, which is for things that
have happened to the machine.

**A browser on another machine of a cluster logs in with the API key.** When a
machine answers `login_required` (docs/CLUSTER.md, C2), the page stops asking and
shows a login: one labelled field, `API key`, no grey text in it, and `Remember
this browser`, ticked. A wrong key is said in the supervisor's own sentence; the
right one closes the login and the page reads again. A machine's own window is
never asked -- the supervisor answers loopback without one -- so the page decides
by the answer it got, not by its own address. The key itself is set in Engine
settings, in the Network card under Port, in this machine's own window only (it
shows the key): the key in use in its field, left-aligned and monospaced, a copy
icon beside it that turns green once copied, and under it `Save` (live once the
field holds a new key of 8 to 128 characters), `New key` and `Remove`. New key
and Remove each say first what they do -- every phone, browser and client is
logged out; every Mac is unlocked and trusts its network again -- with the press
turned to `Log everyone out` or `Unlock every Mac`, and only the second press
acts. Saving says which Macs it secured with the key and which are left to secure
from Add machines. The Cluster panel carries no API key press: the key is said
once, where it is set. Behind the login the page draws only the brand and
the login card, and no connection bar. Closing a dialog lets go of the focus it
hands back, so nothing is ringed that no key moved to. A link to another
machine's console carries a one-minute login for it.

**Another Mac is added from this machine's own window.** The Cluster panel's
header offers `Add machines`, a glyph and words, unboxed, beside `Save as blend`,
and only in this machine's own window (the page served from this machine itself):
the wizard's routes answer nothing else (docs/CLUSTER.md, the wizard), so a page on
another machine showing the press would be a control that cannot act. Its dialog
lists the Macs that have Remote Login on, by name; with none, one sentence says
where to turn it on. Choosing one offers its host key's fingerprint under a collapsible `SSH host key` disclosure before anything
is typed, then labelled Mac login and Mac login password fields (centred when only the password is needed) -- labels, not grey text, because the
fields hold what the add will use. `Add` sends them once and empties the password
field at once; the add's six steps are drawn as the supervisor reports them, each
by a mark and the colour of its words (done, in progress, failed, not yet), never
a bar down their side, and a refusal or a failed step is the supervisor's own
sentence. A finished add says the Mac is in this cluster, and in the same note what
Thunderbolt still needs there -- the supervisor's sentence, beside the fact it qualifies,
not a seventh step that cannot be done from here.

**RDMA is a machine's fact, said where the machine is.** Each machine's card has
an `RDMA` row when its supervisor says, and none when it does not: `On`, or `Off`
and how to switch it on. On this machine's own window and macOS 27, `Off` is
followed by `Enable in Privacy & Security…`, a link that opens System Settings at
Developer Tools, where the switch is
(`x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_DevTools`:
the pane's identifier and its `Privacy_DevTools` anchor are the ones the system's
own Privacy & Security extension carries, read on macOS 27.0.1, 2026-11-14). For
another Mac, or a browser that is not on this Mac, it says where on that Mac:
System Settings > Privacy & Security > Developer Tools on macOS 27, macOS Recovery
(`rdma_ctl enable`) on macOS 26, then a restart. A run over TCP names, in the
chip's title, the Macs whose RDMA is off and where it is switched on, instead of
saying it "couldn't be set up"; the wizard says the same of a Mac it adds or joins.
Switching RDMA on is the one step no program can take, so it is the one the page
spells out, for both versions of macOS.

**Every kind of Mac has one way in, and Remote Login wins.** The list groups the
Macs it can act on: `Running Jucee` -- each with its chip and memory as its own
supervisor reports them -- and `Without Jucee`, each with its model. A Mac running
Jucee in no cluster offers `Secure`; with Remote Login on, that is the login screen
and its password, over SSH, because nobody may be sitting at it (a headless Studio
has no screen to read a code off); only a Mac without Remote Login -- one someone
opened Jucee on by hand -- gets the code, with the sentence `Check that <Mac>'s
screen shows this code.`, six white boxes and `Codes match`. A Mac with Remote
Login and no Jucee offers `Install`, the same login. Only Macs there is something to
do on are listed: a Mac already keyed is left out, because one in this cluster needs
nothing and one in another answers this Mac nothing to tell it by; so are this Mac,
an offline Mac and a device that is not a Mac. The sign-in screen asks only what the sign-in still needs: when
this Mac already signs in there with its own SSH key (the supervisor tries it,
against the host key it shows), nothing -- `This Mac signs in to <Mac> as <login>
with its SSH key. There's nothing to type.` -- or only the password, when that
Mac's Thunderbolt setup still has to run under sudo, and it says so; without a
key, `Sign in with an administrator account on <Mac>.`, Login holding this Mac's
own login name, a real value, and Password; the steps drawn are the supervisor's own `steps`, so a Mac
that already runs Jucee never shows a copy or an install. On the joining Mac its own
window opens the dialog by itself, `Join <Mac>'s cluster?`, the code and `Refuse`,
and stays until the key arrives and it says whose cluster it is in. The foot says
`Mac not listed?` and, in the app's own window, offers `Send Jucee by AirDrop`; a
browser cannot send, so it is told about Remote Login instead.

**The wizard is one of the console's dialogs.** It is the pull dialog's card, in
the console's tokens and type, light and dark alike, with the console's buttons
and fields, its title and its sentence centred at its head. The project's jelly
mark and `jucee.` wordmark (Fredoka, its dot `#ff484f`) are drawn once, at the start
of the header on every screen behind a divider, so no dialog and no rail draws them
again. It closes by an unboxed X in its top-right corner, as far from the top as
from the side, and Esc; it opens with the focus on the card itself, so no control
is focused until a key moves there. Its presses are in the theme's colour -- each Mac's `Secure` or `Install`, `Send Jucee by AirDrop`, and the screen's own (`Secure`, `Codes match`, `Done`) -- and `Back` is plain; while the supervisor looks something up (the Macs on the network, how this Mac signs in there) a turning ring says what it is looking for. The sign-in screen says what the press does (`<Mac> will share this Mac's cluster key, so only your Macs can use them.`) and, in a smaller line under it, how this Mac gets in. Each Mac is
a row: the topology's Mac shape, its name and what it is, and its one button or a
status word at the right, every row button one width. The code is six white boxes,
centred. A dialog of its own palette, typefaces, 14px
corners and a picture read as another product inside the app, and was replaced.
Fredoka is a file in the bundle with its license, never
a font service: the LAN may have no internet.

**A new install starts in the setup wizard.** The page opens the setup dialog
when its address carries `?setup=1`, which the app adds the first time it runs
on a new install (`launcher/README.md`), and takes the parameter off the address
once the dialog is open, so a reload is the console. It is an install wizard:
while it is open the dialog stands alone on the page's background, the rail,
the header and every view hidden behind it, and the console appears when it is
finished or closed. In the desktop app's own window (`juceeSetupWindow`), the
window opens directly at the compact wizard size with the dialog filling it
edge-to-edge (no empty console frame around it), and expands to the full
console window when setup finishes or closes. It is the console's dialog, in its tokens and buttons, with
a row of dots for the steps and an unboxed X: welcome, with the jelly mark and
the `jucee.` wordmark, because it is the first thing a new owner sees; this
Mac, its macOS, the free disk of its models folder and its RDMA row as its
machine card says them; Thunderbolt, only in the app's own window, where the app
says whether this Mac's ports are set up and runs the setup its menu runs; your
Macs, every Mac the planner counts, each with its memory, whether its
Thunderbolt is set up and its RDMA, and `Add a Mac`, which opens Add machines,
because a Mac has one way in; the model; the download; and the start. Where
this Mac's app reports an Apple Account, `Your Macs` carries a row for it: the
Macs on it join on their own (the sentence under the title says so too), or will
once a Mac is added, or this Mac is in another cluster than the account's, or
iCloud is signed out or unavailable here. Where joined Macs say their
Thunderbolt is not set up, `Your Macs` counts them and,
in this machine's own window, offers `Set up all from here`: one screen lists
those Macs with each host key's fingerprint, asks one administrator login and
password, and sets them up one after another, each Mac's result drawn as it
lands. A Mac whose host key changed since this Mac last signed in there says so
beside its fingerprint, and a Mac whose key cannot be read is said and left out
while the rest go ahead. One press sends the login once; `Back` leaves the run
going on the supervisor. A Mac that refused the login, or whose setup failed,
offers `Sign in to <Mac>` for a login of its own, and a Mac set up here counts
as set up at once. The model screen draws what
`GET /setup/pick` answers and never fits or ranks a model itself: the pick
first, with its memory, the memory it leaves and its download, then one row for
each other release model the Macs hold, the largest of its files. A pick on disk
is `Use`; otherwise `Download` starts the catalog's own fetch and the wizard
follows it, and `Finish later` closes the dialog with the fetch still running on
Models. On disk, the wizard selects the model, makes this Mac the leader, waits
for Auto to choose the split and then launches it through the press every run
takes, and says it is ready, with the API address to copy, once every machine of
the run is. A launch the supervisor refuses, or an engine that stops while it
loads, is said in its own sentence, with `Try again`. When no release model
fits, the screen says what stopped the nearest one: the memory of these Macs,
or the free disk of the Mac it names.

**A plan that can run is worth keeping, and one press keeps it.** The Cluster
panel's header offers `Save as blend`, a glyph and words beside what the panel
counts, unboxed (F2 of the mockups), on Topology and on the Benchmark view that
borrows the panel, and only over a plan the launch button would honour, because a
deployment that cannot launch is a draft and the page has no drafts. It was a
boxed `Save blend` against the plan banner's right edge, heavier than anything
the plan said. A benchmark's report offers the same press for what that run ran
on — its model, strategy and machines, the leader first — because a result that
looks good is the moment a setup is worth keeping; a run of a blend is one
already, and its report does not offer it. The dialog
asks for the name and nothing else: the model, the strategy and the machines are
already in the block above it, and repeating them there is a row arguing with
itself. `Save` is off until the name is not empty, and the name is the id the
registry gets. The saved blend is the Blends view's row from the next read of the
registry on. The machines line stores each machine's own name — the one discovery
advertises — not the literal `this machine`: an entry that means whoever's file it
sits in is a name only one machine can read. The page still shows `this machine`
where it answers which one is yours, and the supervisor resolves the older
literal, so blends written before this still load.

**Busy is the banner over the plan, and the way out of busy is the run's own
strip.** A blend whose machines are held keeps its plan — the rows, the bar, the
presses — and above it the banner says the machine, what it serves and what that
is worth back: `Busy. Mac mini is holding qwen3.8 (90.9 GiB). A launch is refused
while a machine it names is held; stop the run from the list beside Launch.` The held bytes
are the engine's own resident figure, and the rows give them back to the machine
— `of 11.7 GiB available once stopped` — because the plan answers what the blend
would cost if the run were stopped, not what the machine has left while it is
not. A run that is entirely on other machines is stopped from the list the
arrow beside Launch opens, and one this machine is in from the chrome's own
button or that list — the same
rules every run follows, because a preset does not get a second stop for the same
run. A machine that is held by a run *outside* the blend is not this blend's
busy: the blend's own machines are what its banner reads, and another machine's
run is nobody's refusal to draw here.

**The blend that is the live run answers with the run.** When every machine the
entry names is serving the model the entry names, the section stops being a plan
— there is nothing to plan, the run is up — and becomes the run's own report: the
banner green, `Running now · 13s up · serving on 2 machines`, the rows drawn from
the stages the engine reported (`0–28`, `28–60`, `serving stage 2`), the memory
each machine measures resident, and the notes saying the figures are the engine's
own for the live run. The row's press is disabled with the same why, because a
launch over a serving blend is a request the machine will refuse.

**What kind of file it is was never a fact about its header.** A draft
registered by hand is a draft still, and an encoder that cannot be read is an
encoder still: the kind comes from the registry's own facts — the name of the
file, the entry that names it as its vision, its drafter, its MTP model — and
a file that cannot be read is unreadable, which is a state on the row, not a
chat model that happens to be broken. An unreadable companion gets no Run
button and no place in the launch picker: a press the engine would refuse is
not drawn because the file is broken, and a companion with a Run button is
the installed list offering a launch that cannot happen.

**Support files are not rows of their own.** A vision encoder, a DSpark draft and
the halves of a split quant belong to the package that needs them: they are named
under Included, counted in the package's file list, and fetched with it. A split
package names every part it will land. A target the engine cannot start — the FP8
build, a sidecar with no model file — is not offered for launch at all.

**A package's missing half can be fetched without the whole bundle.** A
package whose weights are on disk and whose named half is not — a DSpark head
the registry entry wants, a vision encoder the package ships with — offers
that half its own `Download` press on the Included line that names it, and the
press fetches only that file, because the base weights are already here. With
no weights on disk the package fetch is the honest offer and no component
press is drawn: the weights are the thing that is missing. A side file that
arrives is not a model: the note says it is on disk and says no more than
that, and it is never added to the registry as a model of its own.

**The package's own figure is its weights.** The encoder and the draft model are
drawn beside it, each with the script's own size, because the download the
operator starts is the whole of them and one number for the lot hides what the
two GGUFs cost. Which GGUFs those are is the script's list, never a guess from a
file name: the pane names what the script brings down, and a package that ships
no encoder says nothing about encoders. What is fetched is also what the entry is
written with, so a downloaded model starts with its drafter and its encoder
without anybody opening the registry afterwards.

The switch is the machine's: Installed is what is here, Downloads is what could
be, and the two share one Filter and one Add model. **The switch and Add model are
there on a screen that has not heard from the server yet**; they go when a payload
says the machine cannot fetch or cannot take a write, not while the first poll is
in flight — a control missing from a screen somebody just opened reads as a page
that broke. Until the registry answers, the head says `Reading the registry…`,
the same words the Downloads panel uses for the same wait. Fetch is off while
its own fetch is running or standing in the queue behind one, and on a
read-only supervisor, and a package already on disk
says so and offers "Download again" rather than hiding.

**Add model offers what can be registered, and nothing else.** The scan list is
the registration form's choices: a readable, supported GGUF that is not in the
registry. A file already registered has an entry — its row is the Installed
table and the Settings panel, not a second offer to register it — and a
component (a vision projector, a vision encoder) is not a model that runs, so
both are absent from the list rather than shown disabled. An unreadable file or
a file whose architecture the engine does not support stays listed disabled,
because its reason is the answer to why it is not offered; a draft is a
runnable file, and one not yet registered stays offerable.

**A press behind a running fetch is a job taken, not a refusal to wait.** One
transfer at a time is on the wire; every press is kept in the order it was
made, and the one behind goes when the transfer ahead finishes and the
model-load guard below allows it. The
press says so (`Starts behind the fetch already running, in the order
pressed`), and a fetch already queued is not taken twice — its own press is
dead with the reason, and the press itself wears the state it cannot take:
`Queued` standing behind the fetch in flight, `Fetching` on the one in flight —
the word on the control, not only under the pointer. The bar carries the queue
below the fetch in flight, one
line for each standing fetch in the order pressed (`Next`, `Then`), each with a
take-back of its own; nothing starts or stops when one is taken back, and
Cancelling stops only the fetch in flight — the fetches queued behind it still
run. A paused transfer holds its place and holds the queue behind it.

**The fetch bar is the Models screen's, not the Downloads half's.** It stands
above both halves of the switch, drawn whenever a transfer is in flight or the
queue holds one: a download queued from the package detail is still in view
when the operator goes back to Installed — a button reading `Queued` with no
word anywhere of what it waits behind was the state said once, in a half of the
screen that was closed. It has a row of its own in the Models panel's grid,
under the switch and across both columns, and the halves sit in the row below
it. Given no row, the grid set it in its first free cell: the bottom-left
corner, a third of the width, the model's name cut to its first letter
(2026-11-16).

**A fetch outlives the update that replaces the server, and the panel keeps
showing it.** The downloader is not stopped by an install — it runs in its own
session — so a machine that updates itself mid-transfer comes back with the
transfer still going, and the server adopts it on startup: its id, its label and
the moment it started are read back from the lock the downloader holds, or, for a
transfer with no record at all, from its own command line. The panel then reads
`Fetching <id>`, and Fetch stays off: a second press is a second `hf download` of
the same file waiting on the first one's lock, which is exactly the "Still
waiting to acquire lock on ..." this replaced. Cancel still stops it, because the
record carries the pid to stop.

**The bar is drawn from bytes, because nothing prints a percentage.** `hf` draws
its progress bar only on a terminal, so a large download through it reports no
percentage at all, and an adopted fetch has no output to read — which left the
panel with a spinner and a clock where the progress should be. The server
measures instead: what the transfer has put on this disk — the files it holds
open for writing, found by walking the downloader and the child it waits on,
and the named partials of a package that arrives in parts, both halves counted
together because the first is already on the disk while the second arrives —
against the size the downloader itself quotes for that package in the catalogue.
The copy line is `257 / 341 GiB` and the bar is that proportion. The script's
own percentage is used only when there is no byte figure: a downloader that
prints per-file percentages reports a figure that falls back to the start of
each file, so the script's number walks backwards while the bytes on disk only
grow, and a bar that followed it drew a fetch as undone work it had already
done. When neither figure exists the bar stays indeterminate and the line says
`still downloading` rather than claiming zero.

**The container names what is downloading, and shows only figures it has.** A
fetch is one card: the model's own name and its quantization from the catalogue
(`DeepSeek V4.1 Flash` · `Q2`) rather than the target id the script fetches by
(`ds41f-q2`), which is the machine's word for the job; the percentage; one line
of figures; and the controls. The figures are `Downloaded` — the bytes written of
the size the downloader quotes, in the mockup's one-unit pair — `Speed`, which is
the server's own measurement of that same counter over time, and `Time left`,
which is that measured rate carried to the end of the file and is therefore the
one figure on the page that is a projection. **A figure nobody measured is not
drawn**: a target with no quoted size has no percentage and no time left, and a
transfer whose bytes this machine cannot see (the fake downloader in the test
suite) shows no figures at all rather than a dash where one belongs.

**The script's own line is carried under the bar, verbatim.** While a fetch
runs, the last line its script printed is the sentence that names what is
coming — `Downloading DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` — and it is drawn as
the script said it, never paraphrased, because the script's vocabulary is the
operator's already. For a fetch through `hf` this is the one sentence the
transfer ever says: its bar is a terminal's and prints no percentage, so
without this line the card holds a name and a shimmer and nothing that says the
transfer began — which is exactly what the report said it read as.

**A model on its way to another machine is drawn where the operator is looking.**
A launch sends a worker without the model its weights — the projector and the
draft first, then the model — and waits for them. That wait was a line in the
log (`pulling Qwen3.8-Flash-Next-Q4.gguf from 192.168.16.22:8000`) and nothing on
any screen, because the probe that reads a peer wrote `pull: null` for every
machine and the receiving machine's own byte counts were zero until the file
landed. Every machine now publishes its transfer as `pull` on `/supervisor`, the
body the probe carries, so the machine that sent the model sees the one taking
it, and the figures are the receiving machine's own:

- **The bar** says it on every screen but Models, in the colour of something
  happening: `Mac mini is receiving Qwen3.8-Flash-Next-Q4.gguf · 42%`, and its
  press goes to Models. More than one machine receiving is said as a count.
- **The Models screen** draws a card per transfer, in the shape a fetch has: the
  machine and the file, `slice` when the bytes are a worker's slice — the ranges
  this launch reads, not the file, so the total is the ranges' own and the card
  does not read like a whole-file copy — `file 3 of 3` when the file is one of a
  package, the percentage and the bar, and the figures — `Downloaded`, `Speed`
  (measured on the receiving machine), `Time left`, `From` (the machine holding
  the address the bytes come from, by name, or the address when no machine here
  holds it) and `Over` (the cable, below). On that screen the bar says nothing,
  because the card says it. The card carries one control, **Cancel**
  (`renderTransfers`), because a transfer the run asked for outlives the press
  that started it: the launch's answer came back while the weights were still
  moving, the chrome went back to Launch, and there was no run to stop. Stopping the run is still
  what ends a transfer a serving run is drawing beside it; Cancel is for the one
  that arrived with no run at all.
- **The ring** says `receiving 42%` under that machine in the plan and in the
  run — a worker the run is waiting on has no instance yet, and its slice is
  what it will run, not what it is doing — and the column adds the file, the
  figures and the cable.

A transfer whose sender went away part way — restarting into an update is
enough — is waited for, and the card says `Reconnecting to <machine> — what has
arrived is kept` in amber, the way a paused fetch is drawn, with no `Speed`
because nothing is arriving. The bytes stay, and the rest is asked for when the
sender answers (`supervisor/README.md`).

A figure the receiving machine did not report is not drawn: no rate before the
first two seconds of bytes, no `Over` for a transfer that came the way it was
asked, no place in a package for a file sent on its own. An app update is the
machine's own build and is not a model on its way; it keeps its own words.

**The cable is named in the system's own word for the port.** A machine sending
a model offers the addresses at its ends of its Thunderbolt cables, and the one
taking it fetches over a cable when one reaches the sender (`supervisor/README.md`
has how). The card says `Over Thunderbolt 1 (en3)` — the name `networksetup`
and the Network settings give the port, and the interface beside it — and just
the interface when the system names no port. Not `Thunderbolt 5`: the system
does not say which generation, and the page does not guess.

**Large downloads wait for model unload.** A catalogue target of at least 8 GiB,
or an unknown size, is queued while the local model is starting or loaded,
including between requests. The queued card shows no transfer figures and offers
`Drop` and `Download anyway`. The latter explicitly permits contention; it never
starts a parallel downloader. Unloading or a model process exiting releases the
FIFO queue automatically. Small known-size downloads are exempt unless already
behind a queued job. Already-running or adopted transfers are not interrupted;
loading a model during an existing transfer does not pause it. Queues are local
in-memory state and do not survive supervisor restart. The 8 GiB cutoff is a
conservative scheduling policy, not a benchmark-derived safe-size guarantee.

**Pause stops the transfer; it does not redraw a state.** The control sends
`SIGSTOP` to the transfer's process group — the kernel's own pause, so the
partial stays and the downloader's lock stays held — and `Resume` sends
`SIGCONT`. A stopped transfer draws an amber dot, `Paused`, a `Resume` button, and
no `Speed`, because it is measuring nothing while stopped. `Cancel` is beside
them and is unchanged: it ends the fetch for good.

**A machine with nothing on it opens on Downloads.** Installed is what is here;
when the answer is nothing and the machine can fetch, the useful half of the screen
is the other one, so that is where a visit starts. It is a default and not a
control: one press on either half — or on either half of the switch at any time
before — settles it for the rest of the session, and it is only decided once the
answer is in, because a machine whose folder has files in it has something
installed too.

**A gated repository needs a token, and the panel that fetches asks for it.** The
`HF token` control is drawn in the Downloads view only, and it opens a dialog that
says in one sentence what a token is for and where it is kept, and takes one. **The
dialog has two buttons, and the third gesture belongs to the sentence it undoes**:
`Cancel` and `Save token`, with Save live only while the field holds something —
with Clear gone from the row, a live Save over an empty field would be a button
that silently removes the token — and `Remove`, a quiet link beside `Token saved`
that appears only when there is a token to remove. The value goes to
the supervisor, which keeps it beside the registry with mode 0600 and hands it to
the fetch script as `HF_TOKEN` in its environment — the page is told whether one
is saved and never the value, and the dialog's field is empty every time it opens,
because a secret that can be read back is a secret in every screenshot.

**A dialog lets go of focus the same way every time.** Every dialog opens and
closes through one path (`openDialog`, `closeDialog`, and each dialog's `close`
event, which Escape and the browser's own close reach): one opened from the
keyboard gives focus back to the control that opened it, so the keyboard carries
on where it was; one opened by a click or a tap, or by the page itself (the
sign-in), leaves nothing focused but a text field outside the dialog the browser gave
focus back to, so the chat box someone was typing in when the sign-in came up
is theirs again. Whatever else the browser gave focus back to wore the
keyboard's ring, because the last key pressed was the one that closed the
dialog and keyboard use turns `:focus-visible` on (`css-focus-visible-keyboard`
in `SOURCES.md`). In WebKit -- the app's own window and every iPhone -- that was
the canvas: Safari does not focus a button a click lands on
(`html-button-click-focus`), the focus stayed on the box around it, and the ring
went round the whole screen when the Save-blend dialog closed on Enter. The
control is the one pressed, not `document.activeElement`, for the same reason.
The folder picker and the token dialog had given focus back and Add machines had
let it go, each by hand, and they had drifted apart.

**No control wears a focus ring.** A ring round a control after a click or a tap
read as a box left highlighted — the blend's Save, the sidebar's API row, a fold
in the machine panel — and some browsers focus a tapped button and draw it, so the
page draws none, for any control, by pointer or by key. A control a pointer
focused also carries `focus-by-pointer`; the dialog code gives focus back only
where a key opened the dialog, from the last press it saw (`lastPressByKey`).

**A dialog lives where it can be seen.** `showModal()` on a `<dialog>` inside a
`hidden` view is not an error: the dialog goes into the top layer, reports
`open === true`, and renders at nothing, because an ancestor is still
`display: none`. What the operator gets is no dialog at all and the modal
backdrop — a full-viewport, invisible layer that eats every click — so the page
looks locked and there is nothing on it to press. A dialog is therefore a page
overlay, outside every `.view`, unless the control that opens it is in the same
view and that view is the visible one: the token dialog and the folder picker are,
so they stay put; the Save-blend dialog is opened from the topology plan and had
been left in the Models view, which is why the press did nothing. The E2E suite
refuses it by watching the `open` attribute and walking the ancestors, because
jsdom has no layout and reports such a dialog as open and fine.

**A package that is already here says so where it would be fetched.** Its row
reads `On disk` in place of its Download press — the size is a hover away and the
Installed table carries it too — and a card with a size on disk leads with that
size, so a model somebody already has is not offered as though it were missing.
`Download again` is behind the row's fold: fetching again is allowed, and says
what it will do.

**The catalogue is read once and kept.** It is the engine's own fetch script on
the server, so reading it forks a shell there — and the panel used to drop it
every time it opened and then read it again on every tick while it was open,
which is a process per switch and per poll for a list that only moves when the
script moves. Opening the panel asks for nothing; the page reads it once per
visit and again where the world really does change — **when a fetch finishes**,
because that is what changes which packages are already on disk. Not when one is
asked for, and not when one is cancelled: starting a transfer changes nothing
about the list, and a cancel leaves a partial rather than a model, so re-reading
there and then blanked the panel to `Reading available models…` and forked the
script again for an answer that had not moved. The registry and the folder scan
are dropped with it on the same rule: a completion adds a file and an entry, a
cancel adds neither. **A server that comes back as a different build counts as the world
changing**: the folder, the registry and the catalogue in hand were all read by the
process that has just been replaced, and a build that learns a family's layer count
or sees a file that landed while the page was open has to be able to say so. The
console's own tag moves the page for a page change; this is what moves it for a
server change. Without it a fixed reader still read as the old one until somebody
reloaded by hand.

**Every pane in the workspace rolls its own length.** The workspace is two panes
under one head, and the row holding them is `minmax(0, 1fr)`: with a plain `1fr`
the row's automatic minimum is the pane's content height, so a list longer than
the window made the workspace taller than its own box — and the workspace clips,
which left the bottom of the list reachable by no scroll at all. The Downloads
list carried a `min-height: 65vh` as well, a height chosen for a tall window, so
on a short one its eighth package sat below the fold of a panel that could not
scroll. Each pane scrolls instead (the installed table, the Settings form, the
Downloads cards), stacked or side by side, and the workspace's
own scroll takes what the stacked column still leaves over. Each pane contains its
wheel (`overscroll-behavior: contain`) like every other scroller in the page, so a
pane scrolled to its end spends nothing on the page around the workspace.

## Settings live on the model

The Models view's Settings panel edits what the registry holds for one model:
context, the draft switch, prefill chunk,
batched sessions, threads, warm weights, SSD streaming (its expert cache and
resident layers), the model's own idle TTL, the model's own sampling
(temperature, top-p, top-k, min-p) and the engine's extra arguments.
Save posts them to `POST /models`; the panel reads them back out of
`GET /models`. The engine's extra arguments are the one free-text field: it
carries nothing under it and nothing inside it, because there is no format to
state and the field holds flags that are saved — a grey `--threads 8` in it
would read as flags already set.

**Two cards are drawn; the rest is under `Advanced settings`.** `Memory` (context,
and SSD streaming with its cache and layers, because streaming is how a model
that does not fit runs) and `Sampling` are what a person sets. Warm weights,
n-grams, the speculation switches (hidden as a card when a model offers no
drafter), the idle TTL, the tensor splits, the
engine's arguments and its variables are under the fold, which the page never
opens by itself and which counts in its title the saved ones held away from their default
(`Advanced settings (1 changed)`), so a value that changes the run is never
hidden and the panel never opens by itself: opening it whenever one was set
unfolded it on every visit for a model whose idle TTL was 0. Thirty controls of one weight in one column read as a
form to fill in before a model would run.

**A model setting with no value says `Default`.** `Idle TTL`, the four
sampling fields and `Max tokens` are the model's answers to this machine's Engine settings, so an
empty one carries the grey word `Default`: the machine's number rules the model
until the model says otherwise, and past that the engine's own default does. It
is never what gets saved — an empty field sends no override, the rule the Engine
settings view already keeps for its own defaults. What has no Engine setting
behind it says nothing: the two fields under the streaming switch are engine
flags whose defaults this page cannot read, and an empty engine args field holds
no arguments, which is not a default.

**A model's tensor splits are rows of its Runtime card.** The engine's
tensor-parallel switches have no flags; it reads them from its environment, so
until they were model settings the app could use none of them. Each is a row
with `Default`, `On` and `Off` — off is a value, because the KDA split is on by
default over RDMA and V4's reduced merge is on by default — and the rows offered
are the ones the file's family reads, by its `general.architecture`: GLM's KDA
attention, dense FFN and vocabulary splits; Qwen3.8's attention, shared expert,
delta-net and vocabulary splits; and DeepSeek V4's reduced logits merge. A row
the panel does not offer for this family travels as the entry holds it. The
supervisor sets them on every rank's engine, so a split set here is a split of
the whole world. Under them, beside `Engine
args`, `Engine variables` takes the engine's other variables as `NAME=VALUE`
words, its diagnostic switches among them; the supervisor passes the `DS4_`
ones.

**A drafter is on where its file is; its switch is an override.** The
embedded block is a fact of the family's own file: the engine's own `--mtp` —
*"Enable model-embedded MTP speculation"* — is the draft the family's own file
carries, offered for the families whose documents say they ship one (the plan's
GLM scheduler is *automatic once the user selects `--mtp`*, and the fetch script
ends each Qwen3.8 target with *Add `--mtp` for speculation*; matched on the
entry's name, because `glm4moe` names an architecture and says nothing about the
family's weights), so the entry starts with it and no switch offers to turn a
fact about the package off. The two drafters that ride in a file of their own
are the same kind of fact. DeepSeek V4 Flash's is the engine's own `--dspark`
given `--mtp-model FILE` — *Enable DSpark using the support GGUF passed with
`--mtp-model`* — fetched with the package or found beside a manually installed
model; GLM-5.3's, Flash and full, and Muse Spark's are `--dflash` — *Draft with
the DFlash 2 support GGUF passed with `--mtp-model` (GLM-5.3, GLM-5.3 Flash and
Muse Spark, Metal)* — a `<family>-DFlash2-<quant>.gguf` beside the model, the
family the GGUF's own `general.architecture` says (`glm5-next` for Flash,
`glm-dsa` for the full model, `muse-spark` for Muse Spark, which is what the
engine keys on). HY4-Flash's drafter is DFly2, taken the same way with
`--dflash`: a `Hy4-flash-DFly2-<quant>.gguf` beside a `hy4` or `hy_v4_flash`
model, and a `DeepSeek-V4.1-Flash-DFly2-<quant>.gguf` beside a `deepseek41`
model. The drafter's own architecture is `dfly2`; a DFly2 file is never paired
with a GLM or Muse Spark model, nor a DFlash 2 file with HY4-Flash or V4.1. On a resident
HY4-Flash or V4.1 Pipeline, the plan reads the drafter's target layers from that file and keeps
them on the final machine. If the file's target layers aren't known or there
are too many machines for that split, the plan says why it can't run with
DFly2. Streaming from the SSD instead runs without the drafter and says so.
Which drafter a draft file is for is the family's, and each family has its own DFlash file, so the supervisor picks
the one whose family name matches the model's for longest, because the engine
refuses the other. Each wrote plain decode's text faster when measured — DSpark 67.3 → 120.8
tokens/s on a coding prompt with the exact verifier, DFlash 59.9 → 74.8 for GLM-5.3 Flash and
27.6 → 37.7 for the full model (the M5 Ultra, 2026-10-10), and Muse Spark's 27.6 → 29.3 over
the speed gate's texts and 16.7 → 18.4 at 110K tokens (the Mac Studio, 2026-11-15) — so the supervisor
writes the switch on wherever the entry names the file and says nothing about
it, and the Speculation card draws one switch per drafter the entry carries
(`MTP` for the block in the family's own file, `DSpark speculation`, `DFlash
speculation`), each on unless the entry says `false`. Off is an override and
the only thing that turns a drafter off (on by
default, since it is faster at the same text): a save writes what the switch
says, the supervisor keeps an off through every read and restart, and the
launch then takes neither the drafter's flag nor its file. A switch for a
drafter the entry does not carry is not drawn, and a save sends no key for it.
Given both, the engine says
*DFlash replaces the built-in MTP for this run*, so the family's own `--mtp`
travels with DFlash unchanged. DeepSeek V4 Flash carries no embedded draft (its
GGUF declares one MTP layer and holds no weights for it), so without the
support file it has no drafter to fall back to.

Those defaults are for resident targets. For an SSD-streamed target, external
drafting is diagnostic: set the model's **Engine variables** to
`DS4_STREAMED_DRAFTERS=1`, keep its existing drafter switch on and select SSD
streaming for the launch or benchmark. Without the variable, existing resident
preferences are left unchanged and the streamed launch keeps external drafting
off. The variable does not affect GLM-5.3 Flash's embedded one-step MTP on a
streamed target. Its resident verifier chain remains resident-only.

| Target | External draft with SSD streaming |
|---|---|
| Muse Spark | DFlash in Single, Co-Prefill, Tensor and Pipeline. Only the leader keeps the file resident; Pipeline followers read the file's metadata for their own captured layers. |
| GLM-5.3 Flash | DFlash in Single, Co-Prefill, Tensor and Pipeline. Pipeline followers hold only their local capture state. |
| GLM-5.3 full | DFlash in Single; distributed launches do not enable that model's parked draft path. |
| DeepSeek V4 shared family | DSpark in Single, Tensor and Pipeline. The last Pipeline machine must own all layers DSpark reads. Legacy external MTP needs a resident target. This family does not offer Co-Prefill. |
| DeepSeek V4.1 Flash | DFly2 in Single and Tensor, and in Co-Prefill with a streamed leader and a resident prompt helper. SSD streaming is not supported when the target is split by Pipeline layers. |
| Qwen3.8 | Its target does not support SSD streaming. Its resident embedded MTP behavior is unchanged. |

**The idle TTL is the model's own answer to the machine's.** `Idle TTL` is
seconds: how long the model may sit with nobody asking before it is unloaded.
Empty is not a value here but the absence of one — the machine's Engine
settings rule this model, which is what an entry that says nothing means —
and `0` is a value: the model is pinned, and the supervisor never unloads
it. The rule is the supervisor's, not the engine's, and it is not this
machine's alone: the setting travels with the entry, so every machine that
holds the model unloads it by its own copy of the same number. A request
always starts the clock again, so an answer in progress is never unloaded
from under its asker.

A model's `Max tokens` is its own `--tokens`, over the machine's; empty hands
it back to the machine and then to the engine.

**The sampling knobs are the model's own ask, carried per request.**
`Temperature`, `Top-p`, `Top-k` and `Min-p` are the four the engine names in
its own served list of request parameters — not flags, so nothing here
reaches a launch, and the engine answers `unknown option` to one given as a
flag. The console carries the model's numbers on every request it makes for
it, over this machine's Engine settings; empty is the machine's own showing
through, and where neither says anything the request says nothing and the
engine's own defaults apply. The setting travels with the entry like the TTL,
so every registry that holds the model says the same thing and every console
resolves the same ask. What each knob does to an answer is the engine's to
say, and it says it on the Engine settings view's marks, one screen away.

**A sampling field holds the number the registry can keep.** `0.95` and `40` are
numbers. `095` is not one any reader agrees on: TOML refuses it, and written
bare into the model payload it is not valid JSON either — so the one machine
that had it in its registry made every other machine's read of `/models` fail to
parse, and that machine reported a registry it could not read. So the page sends
the well-formed number for whatever was typed: `.95` goes as the `0.95` it
means, because the value was being dropped instead, and a page answering `Saved.`
over a setting that never arrived is how a night of runs goes out with the wrong
top-p. A field holding anything else — `095`, `1e-2`, a word — turns the save
press off and says which field it is and what the field takes, in the note
beside the fields, before any request is made; the operator's own text stays in
the field to be fixed. One rule, checked the same way on the Engine settings
sheet, where the same four numbers sit in text fields instead of number boxes.
And it is the supervisor's rule too, because a page is not the only thing that
posts: a number box hands out `095`, a hand-typed line holds what a person
typed, and what cannot be written back as a number is refused on the way in and
reads as absent on the way out.

**An answer under the fields belongs to the values it was given.** `Saved.` is the
reply to the press that just happened. The moment the panel holds an edit nobody
has saved, that word is a sentence about a previous edit, and it reads as though
the number now in the box were in the registry — the same fault as the `Saved.`
that used to follow a value the supervisor had dropped. So the note goes away with
the one condition that brings the Save press back: the panel is dirty. A refusal
lapses the same way, because it is the answer to what was refused, and the fields
no longer hold it once the operator starts changing them. The live validation
error is not an answer to a press and is drawn whenever a field holds what it
refuses, saved or not.

**A number the file cannot hold is a setting nobody gave.** That is also what
keeps a registry corrupted before the rule was enforced from breaking the
machine beside you: `top_p = 095` in the file is a missing top-p on this machine
rather than a response nobody can parse, and the operator fixes the line from a
console that still works.

**What is not offered is hidden, not disabled, and what is hidden is not sent.**
A switch for a flag the engine would refuse is a press whose only outcome is
that refusal, so it is not drawn; and a switch that is not drawn sends
nothing at all — a save writes the entry from what the panel sent, and a key
nobody was asked about is not in it. A drafter's switch is drawn only for a
drafter the entry carries, so a save sends a key only for a switch that was on
the screen, and the entry keeps the rest.

**The encoder is not a field.** It used to be a menu of projectors to choose
between, matched by the GGUF's own architecture, and it was a question nobody
could answer: the encoder is part of the package the engine's script fetches, so
choosing a file there was choosing between a model that works and one that does
not. It now arrives with the package, is written into the entry when the package
is installed, and travels through every save the panel does not show — a save
that changed the context alone must not drop the file the model sees with. What
the panel does not draw, the entry keeps.

**What a switch does is drawn under its name.** Every switch says what it does on
the line under its name, where it is simply read rather than hunted for, and that
line is the whole of it: no switch in the model settings wears a mark to hover,
and none explains itself in a `title`. A mark hides behind a hover the words the
line can simply carry, and a `title` arrives late if at all and never reaches the
keyboard. The engine's flag is not quoted on the page either: which flag a switch
becomes is the launch's business (`supervisor/README.md`), and a page that quotes
it is a second account of the launch that drifts. The harness holds the panel to
this: every switch's hint is the words the page gives it, the panel holds no mark,
and no switch or its row carries a `title`.

**Speculative prefill is hidden from the Settings panel for now.** Because
speculative prefill is not shipping yet, its toggle (`#config-spec`) is hidden
in the panel and any `spec_prefill*` values already set in `~/.jucee/models.ini`
travel untouched when other settings are saved.

**Hand-editing speculative prefill in the registry** remains possible for local
testing: the registry is `~/.jucee/models.ini` (`GET /supervisor` reports the
path as `registryPath`); the supervisor reloads it when its mtime changes, so
the edit takes effect without a restart and without the page. One model's keys:

```ini
[some-model]
model = /path/to/the/model.gguf
ctx = 32768
spec_prefill = true
spec_prefill_model = Qwen3.5-0.8B-Q4_K_M.gguf
spec_prefill_draft_ctx = 32768
spec_prefill_min_bytes = 8192
```

`spec_prefill_model` is a file name resolved against the models directory, or an
absolute path; `spec_prefill_draft_ctx` and `spec_prefill_min_bytes` are the
engine's own `--spec-prefill-draft-ctx` and `--spec-prefill-min-bytes`, and the
settings table in `supervisor/settings.c` is the one place the registry's name,
the console's name and the engine's flag for each are written down. Clearing a
number or a file (`0`, empty) removes the key, so the engine's own default
applies again; clearing a switch writes `false`, which launches without the flag
and counts as a setting somebody spoke about — the draft defaults write what the
engine's documents already say about a model only where no draft key is written
at all, never over a `false`.


**SSD streaming follows the target on placements that can stream it.** It is how
the engine runs a model larger than the machine — the experts stay in the file
and are read as the tokens need them — so it is turned on for the model rather
than for the machine or for a strategy, and a launch that puts that model on
several machines streams on each of them, off each one's own copy of the file.
Its two values are text: the engine's expert cache is a count or a size with a
unit (`4000`, `8GB`), and the resident layer count is one the engine also accepts
as `0`, which the number fields in this form would drop as an unfilled one. Both
follow the switch, and neither states a format on the page: a value the engine cannot read is
refused by the engine.
**A family that refuses the flag is not offered the switch at all** — the engine
closes a Qwen3.8 model that is given `--ssd-streaming` and exits 1, so the field
is absent there rather than drawn as a control whose one outcome is that
failure, and a save from that panel sends no streaming setting. The families and
what they refuse are in the console's `FAMILY_STRATEGY`, keyed by the GGUF's own
architecture, which is what the engine keys on. V4.1's pipeline stages hold
their layers in memory; with Co-Prefill its decoding machine can stream while
the prompt helper holds its layers in memory. An explicit API request to
stream a V4.1 slice or any Qwen3.8 target is refused rather than run resident.
An explicit request to stream DeepSeek V4 with legacy external MTP is also
refused; DSpark is the streamed drafter for that family.
DeepSeek V4 does not offer Co-Prefill.

**Streaming the target does not stream its drafter.** External drafting with
SSD streaming is a diagnostic opt-in: add `DS4_STREAMED_DRAFTERS=1` to Engine
variables as well as enabling its drafter. Saved resident drafter switches
alone do not enable it on a streamed run. The drafter stays in memory on the
rank that drafts, and the plan counts its weights and the state each session
needs. The prompt helper never drafts. In Pipeline, Muse and GLM Flash
followers hold only the features their own layers produce; shared V4 keeps
DSpark on the output machine. In Tensor, only the leader keeps the external
drafter resident; streamed Muse does not use its resident Tensor row-split
path. GLM-5.3 Flash still supports embedded one-step MTP while streaming; only
its multi-step verifier chain needs a resident target. The planner checks each
rank's Metal working set and known minimum cache, then sizes the context and a
single session count for all ranks. The engine checks the actual allocation at
startup, including the target's expert cache. A one-launch streaming choice is
also used by Benchmark with the context and session count sized for that run.

Every streaming rank must admit the same planned number of sessions before
serving. Aliases and recovered addresses for the same machine share its byte
ceiling, including when one rank pins a share. Only ranks that need a companion
file check for it or receive it when their weights are sent. See `docs/TOPOLOGY.md`.

**A routed-expert quant without a tensor kernel is the same fact, read from the
file.** The engine's tensor-parallel routed MoE runs only the fused
pair+sum6 kernels, and the core has one for every expert quant the engine
loads today: IQ2_XXS, Q4_K, MXFP4, and Q2_K, whose pair
(`kernel_mul_mv_id_q2_K_pair_swiglu_f32`) was scored on the pair on
2026-10-22 — tensor 0.37059 against the pipeline's 0.36955, the gate's four
first lines, a difference of 0.0010 against the 0.03 budget. So no expert
quant turns a Tensor plan off now. One that appears without a pair is read
from the file's GGUF header (`expertType`) and refused in the plan before a
launch is made, as the engine refuses it at load, so an old page cannot send
what it cannot place.

**Streaming is also a choice for one launch, and the Topology plan is where it is
offered.** The switch on the model is the default; the plan's own row — a labelled
switch in a row of its own, in the same place whether it is on or off — sets it
for the next launch only. The row is the control and the block above it is what
the plan has to say, so working the switch changes the message without moving the
control. It is a flag on the launch
body (`ssdStreaming`), the way `role` and `layers` are, and it is never written
back to the model: pressing it changes nothing in the registry. The run carries
it to every machine of a split, where it wins over what each one's registry says,
both on and off. `docs/TOPOLOGY.md` has the plan's half of that rule.

How the model is spread across machines is deliberately not one of them. The
header's four choices and the launch body are the only place it is said, for the
next launch; the registry's own `role`/`layers`/`coordinator`/`listen`/`transport`
fields predate that and are not sent by this panel, so a save drops them. The
launch reads its placement from the launch body (`placement_read`), which is why
a stale registry field could not have decided anything anyway.

What it sends is what the machine will run: the supervisor stores each setting
under the registry's own name and passes the engine's flag for it on launch, in
the engine's order — `--spec-prefill` leads its own options, because a draft model
without the switch is a file argument the engine never reads. Clearing a field
(`false`, `0`, empty) removes it, so an empty setting is not passed at all. The one
place the console's name, the registry's name and the engine's flag for a setting
are written down is the settings table in `supervisor/settings.c`.

## Themes

The theme button at the foot of the sidebar opens eight themes by name, each with
a swatch of its hue and its accent — the hue is its ground lifted until it
shows, because three near-black grounds with red accents read as one swatch: **Coconut** (the light sheet),
**Blueberry** (the dark one the page always had), **Citrus** (warm graphite,
orange accent), **Grape** (violet), **Raspberry** (near-neutral dark with the
landing page's raspberry accent, cream text, green and yellow) and **Plum** (the
landing page as it is, plum surfaces included), **Watermelon** (rind-green
dark, flesh-pink accent) and **Strawberry** (a cream-pink light sheet with a
strawberry accent and a dark berry sidebar). The choice is kept in the
browser (`ds4-console-theme`). Citrus is the default until someone chooses a
theme. `?theme=<id>` wears one for a review without saving it. A
machine's console is one origin and the storage is per origin, so the
machines-menu link carries the saved choice as `?theme=<id>` — the theme a
person chose crosses to the console they open from it, and is not written to
that machine's storage: a review link never rewrites a machine's own choice.

Coconut and Blueberry are `data-theme="light"` and `"dark"`, ids `light` and
`dark`, so a choice saved before the names existed still loads. The others
ride on one of those two schemes — Strawberry on the light, the rest on the
dark — as `data-theme` plus `data-palette="<id>"`, and each restates only the
tokens it changes, so every rule written for a scheme holds for its themes. A theme changes colour tokens and nothing else — no layout, no
type — and the sidebar's glyphs are tokens too (`--rail-fg`, `--rail-fg-hi`), so
a theme's sidebar matches its surfaces. In every theme the marks keep their
meaning: the ok, warn and err tokens stay green, yellow or amber, and red or
pink, and no machine colour is one of them.

## Rules

**The plan is the supervisor's.** How the selected model would be spread — who
leads, each machine's share, every sentence of refusal, the launch body and the
failover table — is `POST /plan` (supervisor/planner.c), asked with the choice
the page holds: the model or the blend, the strategy, the machines taking part,
who was picked to lead, the streaming switch for this launch. The page kept that
arithmetic itself until a request naming a model with no page open needed the
same answer; two copies of one arithmetic are two answers. Which machines take
part is the page's own choice and stays here (`planNodes`), because the presses
that change it read it straight back. Each question's answer is kept and asked
again when a poll lands, and a render draws the answer in hand; a question asked
for the first time draws the last answer of its kind for the round trip, except
a picker row's preview, which is that row's own answer or none. A press asks
afresh (`planNow`). In mock mode the page sends its payloads with the question
to `mock/plan`, which the supervisor answers like `/plan`: the suite runs one of
its own, and a supervisor serving the mock folder plans it the same way.

The helper's K and the two measured rates it reads are the supervisor's, not the
page's; the page prints the layers and rates the plan reports.

- **The page's size is one dial.** Every font size, padding, margin, gap, control
  height and column width in the sheet is a rem, and the whole console's density
  is `html { font-size: 82.5% }` — the browser's 16px root turned down to
  13.2px. Borders,
  radii and shadows stay in px, because a hairline thinned by the dial is not
  denser, it is fainter; runtime geometry from `getBoundingClientRect` stays in
  px, because it measures a rendered edge. The dial is the only place the scale
  is set: a px value beside the rem ones is a row that ignores the dial, and a
  second root font-size is two dials arguing.
- **A field is one control, wherever it is.** One height for every field, menu and
  button (`--ctl-h`), one border and radius, one type size: a text field sits on
  the panel and a menu is one step lighter than it, because a menu is something
  that opens. A field's frame is stated once, in the `:where(...)` rule that every
  field, menu and box answers to; another rule may say how wide one is and nothing
  more. A menu's mark is a stroked chevron drawn as an image — a `⌄` character is a
  different size in every font and sits on the baseline rather than in the middle
  of the control — and a number field has no browser up/down ticker, because a
  widget drawn inside the field reads as one this page placed.
- **A switch is one control, wherever it is.** A hidden checkbox, the
  `.switch-track` after it, and a holder that keeps the checkbox inside itself.
  The holders are the `.switch` label and the settings row (`.field-row.toggle`);
  each says how it lays out and nothing more. The track's size, the knob, the
  knob's travel are written once, beside `.switch`, keyed on
  `input:checked ~ .switch-track`. There was a third holder, the Models settings
  card, and each holder had carried its own copy; the card's drifted twice: a bigger track with a bare
  16px of travel, which at the 13.2px root ran the knob out of the pill, and no
  `position: relative`, so its hidden checkbox belonged to the document. That box
  landed past the fold on a short window, stretched the page around the pane, and
  a click on the switch focused it — which scrolled every ancestor, chrome and
  all, to show a box nobody can see. A new holder joins the list of positioned
  holders, or its switch does the same.
- **A labelled setting is one row, on every screen.** `label.field-row` holds the
  name and the page's line under it in `.field-copy`, and the control in
  `.field-control`; the mark belongs to the name and sits inside `.field-head`, so
  it cannot drift under the field. The Engine settings sheet, a model's Settings
  and Add model build that same row — the first from the `ENGINE_FIELDS` table,
  the others from the markup — because two shapes that both hold a labelled input
  are two shapes to keep in step, and they had drifted twice: once with one
  explanation behind a hover and the other under the name, and again when a
  model's Settings were redrawn from a mock as a two-column grid of boxed
  switches while Add model drew fields over their labels and Warm weights as a
  bare checkbox — the same setting a switch on one pane and a checkbox on the
  next. A switch is the same row with the track in the control's place. The list is one column: two columns left the last field of
  an odd group — Memory's Context, Runtime's Idle TTL — in the left one with the
  container's divider colour showing for the whole right half of its row, which is
  a block as wide as a field with nothing in it. A field holding a path or a string
  of flags gets a wider control and reads from the left, because the end of a path
  is not what tells two of them apart.
- **A block of settings is a section card, on every screen.** `.sec-card` is a
  panel with its heading (`h2`) and its rows under it, hairlines between them; a
  block that is not rows — a blend's plan table, a
  disclosure — sits in `.sec-card-body` under the heading. The Engine settings
  sheet, a model's Settings, Add model and a blend's blocks (`Plan if launched now`,
  `What the plan says`, `Saved in the registry`) are all that card; a Downloads
  package is a card of its own, named by the model. A card whose
  pane already names it carries no heading — Add model's sits under `Register
  model`, and a size's files are named by their own disclosure — because a
  heading over a heading is one fact said twice. The Models screen had grown
  three looks of its own for this — the boxed grid, the form of fields over
  labels, and small uppercase labels over blocks with no card — and a pane's own
  name is said at a heading's weight rather than shouted in small capitals.
- **No invented numbers, ever.** The progress bar under a starting model is the
  startup budget being spent against the supervisor's own timeout, and it says
  that; it is not a percentage of a load nobody measured. The same rule runs
  through the chrome: a chip with nothing to report is not drawn rather than
  drawn as a dash, because a dash is a value's shape and this one has no value
  behind it. The figure under a blend's row is what its weights would measure
  *here*, and weights that live on another machine have no such figure: the row
  keeps the state word and loses the number.
- **A placeholder is a value's shape.** The grey text in an empty field looks like
  something already in it and goes on the first keystroke, so a field either holds
  a real value — the id registration will use, the context the file was trained at
  — or says the format it wants on a line of its own that stays. Two kinds of grey
  are allowed, and they are different things. A prompt is one: the picker's filter
  and the chat composer ask for something to type at, and neither is saved
  anywhere. The other is a default that is never what gets saved: an Engine
  setting's grey figure is the engine's own default, and a Model setting that an
  Engine setting answers for carries the grey word `Default` — the state of
  following, not a number. An empty field sends no override in both, so the grey
  text is never what gets saved. What has no Engine setting behind it — the
  streaming fields, engine args — carries no grey at all.
- **The chrome's figure is the run's session, not the wall clock.** Beside the
  live dot is how long this machine's engine has been serving: the supervisor's
  own reading plus the time since the poll that carried it, so it moves with the
  second without the page assuming its clock and the machine's agree. A wall
  clock stood there, which answers a question nobody asks of a run, and nothing
  is drawn when nothing is running. Because the chrome says it on every view, the
  Topology strip and the machine cards say it only for what the chrome cannot
  speak for — a run that is entirely on other machines, and the machines in a run
  that are not this one — rather than the same seconds three times on one screen.
- **An edit nobody saved is not thrown away in silence.** The config panel's
  fields are not in any payload the server sends, so a reload would take them
  without a word: the page asks the browser to confirm before it goes, while
  there is an edit in the panel. In the app's window the app asks the same
  question, by firing the page's `beforeunload` itself (below).
- **Every press answers where it was pressed.** The button a person pressed
  changes state (and is disabled) before the request is sent, and a failure
  arrives in the bar across the top without waiting for the next poll.
- **Labels are two to four words.** A sentence in a row a person scans is a row
  arguing with itself.
- **The row is the selection.** A list row that opens a detail panel is selected by
  pressing it, and the panel beside it is that row's. A second `Settings` button
  in the row is the same question answered twice, and the two answers drift.
- **A name too long for its box is cut, not wrapped, and the whole of it is on the
  tooltip.** A registry id runs to seventy characters; the model picker shows as
  much as it has room for, gives the room to the name before the figure beside it,
  and keeps the rest one hover away.
- **A control that cannot act is not offered.** It is disabled, and the reason is
  said where the numbers are: in the plan, in the block that sizes the split —
  never a tooltip on the control, which has no press to explain, and never a
  second sentence beside the button.
- **The bar is notifications.** What the bar says has happened to the page: the
  connection was lost, the model stopped, an action failed, the app was updated, a
  download is running. A plan that will not run has not happened to anything, so
  the bar is not where it goes; the plan says it, with its own numbers, and leads
  with what the strategy needs before what the machine has.
- **A dropdown is the model picker.** The picker is the one an operator reads
  most, so it is the reference: a menu is that surface, that border and radius,
  that 550 weight, and that chevron in that place, on the one control height
  (`--ctl-h`). Every menu in the page is a `select` styled once, and no other rule
  styles a `select` at all. There were four of these and no two agreed — the
  picker's stroked chevron, the native arrow on the panel menus, a triangle drawn
  out of two gradients on the node menu, and a rule written to match the picker
  that nothing ever used — and the page read as three products. A field and the
  menu beside it in the same row are one control too: the same box, the same
  fill, the same height.
- **Chat waits for the model.** `ready` only. A model that is still loading takes
  a message nowhere: the send control is off, the transcript says "Still loading
  — chat will start as soon as the model is ready", and nothing is posted. A
  distributed run that is up but not complete names what it is waiting for, by
  machine and slice (`Waiting for Mac mini (45:output).`), because "still
  loading" with no subject is a wait the reader cannot act on — the
  coordinator's own API answers before its route is complete, and the engine
  refuses a request posted into that gap in its own words. The machine named is
  the one holding the missing slice, never the coordinator doing the waiting.
- **A reply that has not started shows three moving dots** where the answer will
  be — no assistant box until there is a message in it, and no "streaming" label
  over an empty bubble.
- **A reply the engine cut short ends saying why.** The engine can stop a run
  before the model finished — a repetition loop it will not carry to the end of
  the context — and its stream carries its own words for that as an `error`
  event before the finish. The reply ends with them (`The model stopped early:
  repetitive generation detected after 832 tokens`) and is drawn as a failed
  turn, not as an answer that merely stopped: the words are the engine's, not a
  guess by the page about the network, and a reply that stopped without saying
  why was indistinguishable from one that had finished.
- **Clearing the chat clears the copy that is kept.** The transcript lives in
  `localStorage` per origin; Clear removes it.
- **No Update button for another machine's build.** A machine that is behind
  brings itself up to the newest build on the network while it has nothing to
  interrupt. A card says when a machine is out of step; the work is not the
  reader's. A newer GitHub release is the one exception, offered at the
  sidebar's foot (*A newer release is a button at the sidebar's foot*, above).
- **A dashboard says what the engine measured.** The metric tiles are readings
  from the requests' records — the decode rate, the prefill rate, the time to
  the first token — and a reading a record does not carry is a tile that is not
  drawn.
- **The run is the present tense and the plan is the future.** While any machine
  is serving, a strip across the top of the cluster panel is that run's whole
  configuration: the model by name and id, the strategy, how many machines, the
  context the leader gave the engine, and one row per machine — its name, its
  part, its slice, and what it is doing (`serving`, `loading`, `loaded`,
  `not joined`, `receiving 42%`). While *this* machine is in a run, the picture
  is that run and nothing else: machines outside it read `idle` with no slice,
  no stage number and no plan ring, the wires are the run's own, the blue ring is
  its coordinator, and the plan banner is not drawn — the header's only press is
  Stop, so a next launch is nothing anybody could send, and drawn beside the run
  it was a second configuration on one screen. A press on a ring then only fills
  the column. A run entirely on other machines leaves the plan beside it, and
  there the banner calls itself `Next launch`. A machine cannot read `idle` while
  it is working. A run whose machines have not all joined is `Starting`, not
  `Running`: the row of the machine it is waiting for says so — a stage whose
  machine answers to no ring keeps its row under the name the coordinator gave
  it — the chrome's load bar carries the supervisor's own
  `waiting for Mac mini (45:output)`, and every machine in the run has turning rings — green
  clockwise, the leader's blue counter-clockwise — in the colour of something
  working. A run that has been asked to stop is `Stopping` until it has gone, in
  the strip and in the column alike, because a worker whose coordinator has just
  stopped answers nobody for a moment and that is not a run that broke. A machine
  with nothing running does not turn, whatever the plan gives it.
- **The picture reports; the chrome acts.** The plan under the cluster graph
  says what the chosen strategy would do, including what it cannot do. Launch is
  in the header on every view, and the plan is not a second button for it.
- **The selected machine is where the run starts.** One selection, one meaning:
  the ring the column follows is the machine the placement goes to, and the
  button beside it says so in two words when that is not this machine.
- **Every machine takes part until you say otherwise.** In Pipeline and Tensor a
  tap on a ring takes a machine out of the plan or puts it back, and the planner
  picks the lead until the operator holds a ring (or right-clicks it), which makes
  that machine the lead and puts it in; the card fills with the accent while it is
  held, so the hold is seen before it lands, and the map's key says both presses,
  because a phone has no hover to read a tooltip from. Tapping the lead out hands
  the lead to the machine with the most free memory. In Single a tap moves the pick.
  Co-Prefill is two roles, not a
  set: pressing it picks the free machine with the most memory as the main and the
  next as its helper -- before the press paints or asks its plan, since picked
  after, the first paint and plan were the unpicked pair's and the pair appeared
  only on the next poll -- a tap on a third free machine makes it the helper, and a tap
  on either of the two swaps them, because which one holds the whole model and
  writes every answer is the choice that matters. The cards name the roles
  (`main · full model`, `helper · first 20 layers`). A tap takes a machine in or
  out on Pipeline and Tensor, and a hold does on Single. A hidden gesture was the only
  way out of a plan, and nobody was told it. The strategies stay offered while
  fewer than two machines are in, because they are counted over the machines that
  could take part, not the ones tapped in: counting the tapped ones hid the switch
  the moment a split was narrowed to one machine, and with it the way back. A machine
  left out is never drawn as the pick, and the planner never names one as its pick.
  The plan, the picture and the arithmetic over them all narrow to the machines that
  are in. That is how a
  mixed cluster is used — three large machines and one small one run three-way
  tensor, not four-way — and it is a choice on the screen, never something the
  launch decides quietly.
- **A selected blend is the plan's own answer.** One press in the picker or in
  the Blends view takes the whole unit — the model it names becomes the
  selected model, its way of spreading becomes the strategy, and its machines
  are the plan, re-resolved against the cluster on every poll by the names the
  entry was written with (the machine's own name, its node id, or `this
  machine`). A machine it names that is not there is simply not in the plan,
  and the plan says so in the block that sizes the split (`Mac mini is missing,
  so this blend cannot run`) — missing is unavailable, not slower, and the
  Launch button is off over it. The presses that would change the plan leave
  the blend: a strategy segment it did not name, a machine taken in or out —
  each takes the plan back to the plain kind over the machines the operator
  chooses, and the picker's selected row falls back to the model. Leading from
  a machine the blend names is the one press that keeps it: the leader is the
  machine it names first, or one it names that has been asked to lead from
  within it — never a machine outside its plan.
- **The picker names the blend as the unit it picked.** With one selected, the
  chrome's label is the blend's own id and the line under it is the unit's
  facts — the model it names, the way it spreads, the live state — and the
  button's tooltip says what the press starts in the operator's words (`Start
  the duo blend (qwen3.8) on this machine`). The launch is of the model the
  blend names — the id the engine gets is the target's, never the blend's own —
  and availability is checked at the press, on the payload the page holds now,
  because a harness that caches lists is exactly where a stale answer would be
  read as a live one.
- **The chrome acts on the run this machine is in.** While *this* machine is
  serving, the header button is **Stop** and it stops every machine in that run —
  this one directly, a peer through `/cluster/stop`, the one hop a console can
  make. It used to stop this machine's child only, which left a worker on the
  other machine holding its slice and waiting for a coordinator that had just been
  killed while the header still offered `Launch`. It goes no further than that: a
  run entirely on another machine leaves this page's button reading **Launch**,
  because a console whose own machine is idle offering "Stop — on Mac mini" is a
  control acting on somebody else's process — and that run is stopped from the
  **strip that reports it** on the Topology screen, not by opening the other
  machine's console. The two words beside the button name the machine that
  **leads** the run (`on MacBook Pro`, or `on this machine` when layer 0 is
  here) and no others: the strip above the picture already lists every machine
  and its slice, and a list of two locations beside Stop on a machine that is
  only a worker read as if this machine led too. The chip beside the button still
  says where the selected model is running (`running on Mac mini`).

  **The button says the run's state, and the press is still the stop.** A run on
  this machine that has not answered yet reads `Starting` here, the strip's own
  word for it, rather than `Stop`: the chrome is where the state of this machine's
  model is looked for, and a button reading `Stop` over a strip reading `Starting`
  never said a load was in progress — the word for it was the one thing the
  operator had to guess. The press is unchanged, and the tooltip spells it out
  (`Stop <model> while it starts`), because that press is how a load nobody wants
  is cancelled: the model transfer and the engine both go with it.

  **Stop reaches a machine that has no instance yet.** A launch whose worker has
  no model sends it there, and while it is in flight the worker's own supervisor
  has nothing to report — it is receiving a file. The coordinator names it in
  `waiting` (`{name, layers}`), and the console puts that machine in the run with
  the slice it was given, so it is drawn, its stage is counted, its rings turn,
  and Stop asks it to stop. `DELETE /instance` on a machine cancels the model
  transfer it is receiving as well as the model it is running, and the leader's
  own watcher — the loop that keeps asking for the transfer — gives up with the
  run; without that half, Stop looked ignored and the hundred gigabytes came
  anyway. An app update is not this run's and is left alone.

  **A stop that has not landed is not a run.** The engine is killed and the
  machine answers `off` when it is gone, and a worker on another machine a little
  later; until then the supervisors still report the old run. The machine that
  was asked to stop leaves `liveRun` — the run the chrome plans against — as soon
  as the press is made, so the strategy and the model picker are the *next*
  launch's and work immediately. Without this the operator pressed Stop to switch
  models and could not move the strategy or the picker until every machine had
  finished reporting the model they were leaving. The strip on the cluster screen
  says `Stopping` for that same window rather than calling the run broken — the
  coordinator is off and a worker is briefly answering nobody, which is the
  orphaned run the strip warns about — and it does not offer a second Stop for a
  run already on its way out.

  **A Co-Prefill run's lead has no role.** Its leader reports the helper it holds
  (`helper: true`) and no `coordinator` role, and the helper reports
  `role: helper` with its slice. The strip takes its lead from the helper flag,
  so a run that is answering is not called broken for the machine that runs its
  first layers.

  **A launch pressed in that window is kept, not refused.** The press is an
  instruction about the next run, and the machine cannot take it yet — the
  supervisor would answer "a model is already running" — so it is queued: the
  button reads `Queued`, the row says what it is waiting for, and pressing again
  cancels it. The queue holds the intent and nothing else, so the model and the
  strategy are read when it fires: change either while it waits and the latest is
  what goes, with no second press. The leader is read then too: a model picked
  while it waits whose weights only another machine holds leads from that
  machine, as any pick of it does, so the queued press starts it there. It fires
  on the first tick where nothing is stopping and nothing else is in flight.
  **A machine unloading is unloading whoever asked**: the run a benchmark
  started is stopped by the benchmark as it ends, and a Launch pressed in those
  seconds went out, was refused, and had to be pressed again. Any instance in
  `stopping` holds the press the same way.
- **A run's state is the supervisor's word for it.** The page labels the five
  states the supervisor sends and invents none. A run is the machines that are up
  (`starting` or `ready`); a machine its supervisor says is `stopping` leaves its
  run, and the run bar says Stopping until it is off, whoever asked. A machine a
  run waits for that has no instance of its own is drawn not joined.
- **A machine running a benchmark takes no launch.** Its plan says so first
  (`A benchmark is running on this machine. Launch is back when it ends.`), so
  the chrome's Launch is not offered; the supervisor refuses it anyway, and no
  update installs under it.
- **A press that cannot work is not offered.** A model, a slice or a tensor
  share larger than the machine it would run on turns the Launch button off.
  (A strategy the engine does not run for a model's architecture would too, in
  the engine's own sentence, since the architecture is in the GGUF; no family
  has one now — Qwen3.8 runs tensor — and the page refuses none, because a
  refusal the engine has stopped saying keeps the button off over a launch that
  would run.) A pipeline split is sized to the machines: a stage that
  cannot hold its even share gives the excess back to the machines before it;
  when no sizing covers the model the shares follow the caps — each machine in
  proportion to what it can hold — and the estimate warns, because the caps are
  the same guess the warning is made of. Where every machine of the plan has
  a measured time a layer for the model (the entry's `stageRates`, which the
  leader's supervisor keeps from the engine's `ds4: pipeline stages:` line
  and also publishes in its `/supervisor`, so a press from another machine's
  console of the plan reads the same figures),
  a family the decode overlap does not reach takes, among the splits that
  fit with room for the leader's KV cache in RAM (as the plan's row counts
  it), the one with the least of the stages' times summed, because its token
  is that sum; with none that roomy, the least loaded split stands. Without
  the cache the full GLM-5.3 took 0:73 on the Studio, 248 GiB of stage and
  268 with the cache against 256 GiB of RAM. The sum is the token: measured on
  the pair on 2026-10-19, the full GLM-5.3 ran 28.74 t/s at 0:65 against 27.48 at the
  memory-balanced 0:53. Muse Spark and V4.1 keep the balanced split, which
  measured best once the overlap ran (Muse 20.79 t/s at 0:40 against 19.28
  at 0:36 and 17.89 at 0:48, the same day). The numbers that
  refused it are the plan's, already drawn on
  the Topology screen;
  the button's tooltip carries the plan's sentence — the count for a model that
  does not fit, and for a machine a run that failed here is still holding, the
  sentence that says so with the press that frees it (stop that run from its
  strip) — and the row beside the button stays empty
  because one problem is reported once. The engine is still the authority on
  what it can allocate, and a machine that reports no memory is not judged.
  **The wired limit is a setting, and the refusal says so when it is the cap.**
  A machine's ceiling is the smaller of its RAM and its GPU budget, and the
  budget is the wired limit the kernel allows — a number the operator can move.
  A machine migrated from a smaller one carried its budget with it (20 GiB out
  of 256 GiB of RAM), and models it could hold were refused by a figure the
  reader had no way to see. When the budget is what makes the machine short and
  raising it would actually fit the share, the refusal says the ceiling is the
  limit and not the RAM, and names the command with the value the machine's RAM
  less 16 GiB for the system — the room the machine this one was migrated from
  left itself, and the unit the kernel's key takes (`sudo sysctl
  iogpu.wired_limit_mb=245760`). When raising would not fit the share either,
  the plain count stands, because the machine genuinely cannot hold it.
  **A machine holds its memory guard's ceiling, not its wired limit.** The
  limit is not the room: the kernel keeps its own memory wired whatever runs
  (4.7 GiB on the MacBook Pro, 7.5 on the Studio, measured idle on 2026-10-20), and macOS
  needs some left that nothing has wired. Sized to the limit, the plan offered
  the MacBook Pro a stage at 120 of its 122 GiB, the day a tensor rank wired
  123.7 GiB and panicked it (2026-10-20). Each supervisor serves
  `memoryCeilingBytes`: the smaller of the wired limit (or Metal's recommended
  working set where none is set) and the memory macOS can use
  (`hw.memsize_usable`, served as `memoryUsableBytes`) less what the system
  keeps wired, less the part of its other processes' memory the guard does not
  count as reclaimable (half balanced, a fifth aggressive, of what they held at
  the same idle reading), and less the guard's reserve — 6 GiB balanced, 4
  aggressive, set by the machine's `Aggressive memory guard` engine setting; a
  balanced guard takes away never less than 10 GiB for that share and reserve
  together.
  The other processes' share is in the ceiling because a plan held to the
  ceiling alone ran the machine out: the Studio planned a V4.1 MXFP4 tensor rank
  with a second session at 241.98 GiB under a 242.5 GiB ceiling, wired 247.7 of
  its 256 GiB, and panicked when its watchdog and 126 other threads waited on a
  free page; the MacBook Pro across the cable panicked in its Thunderbolt
  firmware as the Studio went (2026-11-14). Counted from the 256 GiB installed,
  less a 6 GiB reserve, the Studio's ceiling was then 244.30 GiB, and the same
  rank with a second session planned 242.68 GiB under it, wired 247.5 of the
  254.84 GiB macOS can use, and panicked the Studio again with its watchdog
  among 93 threads waiting on a free page (2026-11-16). The largest plan the
  Studio had run was Muse Spark alone, 235.88 GiB. Both panics came with little
  held by other apps, when their share takes almost nothing away, and left about
  7 GiB unwired; Muse Spark alone left 13.6 GiB and ran. So a balanced ceiling
  keeps at least 10 GiB unwired beside what the system wires, whatever the apps
  hold: about 239.5 GiB on the Studio with its apps quiet, under both plans that
  panicked it, and 237.9 GiB with 11.5 GiB held after a restart, over Muse
  Spark alone. Where the apps hold 8 GiB or more, the share and the 6 GiB
  already take more than 10, and nothing changes: the MacBook Pro with 34 GiB
  held is refused the share that paged and stalled it, and with its usual apps
  it keeps room for the MXFP4 pipeline stage it runs, 109.42 GiB. Every plan, every tensor split and
  every share a launch body names is sized to the ceiling; a machine on an
  older build serves none and its wired limit stands in. Raising the wired
  limit is not offered where the ceiling is below it, because the limit is not
  what caps the machine then. The engine is handed the same ceiling and refuses
  a launch planned past it before mapping the model (`docs/ENGINE.md`), so a
  launch body built by hand meets the same limit. When a resident plan does not
  fit under a balanced guard, and switching one or more participating machines
  to `Aggressive memory guard` (computed from each machine's `memoryUsableBytes`,
  `systemWiredBytes`, `systemAppBytes`, and wired limit) would let the launch
  fit in RAM, the plan adds a note naming the minimal set of machines right
  beside the SSD streaming switch; when Aggressive would still fall short, no
  note is shown.
  **What macOS could give now is a warning.** A machine whose share is more
  than it has available now — its free memory and the part of other apps'
  memory the guard counts as reclaimable (half balanced, eight tenths
  aggressive; `memoryGuardAvailableBytes`), plus what the model it runs holds,
  since a launch replaces it — gets `This launch needs about 75.8 GiB on MacBook
  Pro. It has 31.2 GiB available now.` and the button stays live: the figure
  moves with every other app, macOS compresses their memory to make room, and
  this page once refused launches on free memory that the engine then ran.
- **One problem is reported once**: a failure belongs to the bar across the top,
  a passing state to the row beside the button.
- **The bar closes.** A cross at its right end puts the notice away until the
  bar has something else to say; a notice that could not be put away (`Model
  stopped`, which pointed at the logs) sat over every view until the next launch.
  The rest of the bar still goes where it points.
- **A phone keeps its screens for the data.** Under 40rem the log's filters are a
  two-column grid of their selects (each names itself: `this machine`, `All
  sources`, `Current run`, `All levels`) with the search across it, whose grey
  `Search` shows only there, where its label is hidden; stacked one per row they
  filled the screen and left two log lines. The metrics chart takes a fixed
  18rem instead of what the summary leaves, which was a strip a hundred pixels
  tall. The port's row stacks its words above its field, as the wide rows do.
- **The bar is written in the case of what it quotes.** It was set in capitals,
  which is shouting, and it quotes file names: `DEEPSEEK-…-0731.GGUF` is not the
  file on the disk, and on a case-sensitive volume it is not a file at all.
- **A page older than the served files reloads itself**, and says so if reloading
  stops helping.

## The page in the app's window

The menu's **Open Console** shows this page in a window of the app's own, in the
system's WebKit, and **Open in Browser** in a tab; the files and the address are
the same. The window gives the page what the page uses, and nothing it does not:
`launcher/README.md` (*The console window*) has the app's half. What the page
keeps to so the window keeps working:

- **Another machine's console is an `http://<host>:<port>/` link with
  `target="_blank"`** (the machine menu's rows, the side panel's open button).
  The window keys on exactly that shape: an http address with its port written
  out replaces the page in the window (Back returns), and anything else — an
  https site, an address with no port — goes to the default browser. A link to
  some other http service with a port would be held in the window as if it were
  a console.
- **An export is an `<a download>` on a blob URL** (logs, metrics, requests, a
  benchmark). The window saves it where its save panel says.
- **An unsaved edit is declared with `beforeunload`.** WebKit gives an app no
  public way to answer that prompt, so before a reload, a close or a move to
  another page the app fires the event itself and asks when a listener cancels it.
- **There is no file input.** A window without an open panel cannot upload, and
  macOS's WebKit refuses uploads unless the app supplies one: a file input added
  to the page needs that panel added to the app in the same change.
- `alert`, `confirm` and `prompt` are not used. The window answers them anyway,
  because it also shows other machines' consoles, which can be other builds.
- **A change to a screen is looked at in the sizes it is used at**, with real
  data: the MacBook 14" window (about 1024 × 660 CSS pixels once the zoom has
  fitted it), the 16" (about 1150 × 740) and a large display (1600 × 1000). At
  each: no table wider than its card, no row that wraps where one line was
  meant, and nothing the operator watches pushed out of view. A check that
  only looked for clipped boxes passed a History whose rows were three lines
  tall; a list that scrolls is not a list that fits.
- **The window's zoom follows its width**, as large as keeps the page at its
  1,024-pixel wide layout, from 100% up to 150% — the size the operator's
  browser shows it at; the dial above is unchanged. A MacBook's window at a
  fixed 150% was 907 CSS pixels, the narrow layout. Zoom In and Zoom Out pick
  a size that is kept; Actual Size hands it back to the window. The page measures the same in both
  engines at 100% (a 13.2px root), so a difference in size between the window
  and a tab is the zoom of one of them, never the page.

## The page on a phone

A phone is a window under 640 CSS pixels (`@media (max-width: 40rem)`), held in
one hand with the browser's own bar over its foot. The page was the desktop
layout narrowed until the operator opened it on an iPhone: the rail took a
seventh of the width and its hover labels stuck open after a tap, the chrome cut
the model to `Qwen3.`, the Topology screen kept a window-high box in which the
plan pushed the picture out, the chart's text came out at three pixels, the run
bar sat over the tests and the chat's box to type in fell under the bar. What it
does instead, all of it under that one query and `(hover: none)`, so a desktop
window draws exactly what it drew before:

- **The rail is a tab bar along the foot**, above the home indicator
  (`viewport-fit=cover` and `env(safe-area-inset-bottom)`), the current screen
  marked by a line over its icon. A label only a hover shows is not drawn, and a
  tapped tab does not keep the hover's fill.
- **The chrome is rows:** the model across the width, its strategy and Launch
  under it, then the machine and the status. A narrow window's rule that seats
  the picker beside the strategy outranked the phone's: the picker and the
  strategy shared the top row and Stop, its count and its arrow fell alone to
  the next.
- **A screen is a page that scrolls**, not a window-high box with panels
  scrolling inside it: Topology's picture is a fixed 22rem and the machine card
  follows it; the benchmark's run bar is in the flow after the tests, not
  pinned over them; Engine settings is the canvas's page, its footer at the
  end and Save pinned while there is something to save, where its sections had
  scrolled inside the panel between its head and its foot, in a third of the
  screen. Chat is the exception, as it is on a desktop: the
  conversation is the canvas's height, so the box to type in is always on
  screen.
- **The chart is drawn as wide as its panel** when that is under 640 pixels, so
  one unit is one pixel and the axis text is the size the stylesheet gives it;
  its key takes the line under the title when the two would meet. A desktop
  panel keeps the 1,200-unit canvas.
- **The chart's controls are label and control pairs**, a row each, in two
  columns that line up; the Models toolbar's Show and Filter carry labels a screen
  reader hears and take the row's width. The log filters are the search across
  the width and their pills wrapping under it.
- **The strategy and Launch are one row of one height**; what Launch will do
  (`on MacBook Pro`) is a line under them, not squeezed beside the button.
  When both launch controls are hidden, the strategy picker spans the row and
  aligns with the model picker above it. A standalone running-model menu aligns
  to the right and has rounded corners on both sides.
- **A benchmark report puts the back button and the report actions on one row.** The
  report title starts at the left edge of the full row below and can wrap there.
- **A panel's head is its title, then its controls:** search across the width
  and the rest on one row under it (Requests, the benchmark's History), never
  a title on the left with controls wrapped beside it. A key hint (`/`) is not
  drawn on a phone.
- **A log line is two lines:** time and source, then the message at the full
  width. Three columns put `jucee-supervisor` over the message beside it.
- **The benchmark's run bar is a stack:** what will run, the state with its
  mark at the left, then the press across the width.
- **Chat's Send is the press**, at the right and a thumb's size; the Enter and
  Shift+Enter hint is not drawn.
- **The Models screen is one page that scrolls.** The list and the settings
  were two panes each scrolling inside its box, two scrolls in one screen; on a
  phone they are one column of the page, and the settings' nested padding is
  trimmed so a field starts near the edge.
- **Components, not screens.** A phone rule is written for the component, so
  one rule settles every screen that uses it, and a screen is never fixed by a
  rule of its own:
  - a **segmented control**: the chosen segment fills its part of the box to
    the edges, with a line between segments; in a panel's head it spans the
    width in equal segments (Metrics' Prefill / Decode / Memory, Models'
    Installed / Downloads / Blends);
  - **label and control pairs** share one label column (`--pair-label`) on
    every screen where the label is drawn (Metrics' Show),
    and a lone action under them spans the width;
  - a panel head takes a row for its controls only when they are a search or
    labelled fields; a couple of buttons (Metrics' Export) stay beside
    the title;
  - the **split button** (Launch or Stop and its arrow) is one height;
  - a **field with a unit** keeps the number clear of it by the unit's own
    width and a gap (`30000 tokens`, not `30000tokens`), on a desktop too;
  - a **field row** stacks its label and sentence over its control, the
    control across the width, and a switch stays beside its label; side by
    side, Engine settings' sentences had a third of the phone and a control a
    fixed column it did not fit;
  - a **press beside a field** keeps its words on one line, on a desktop too:
    squeezed into the field's column, `Move the cluster` wrapped to three lines
    and ran out of its box.
- **The run strip is rows:** what is running and its model on the first
  line, the model's id under it, how it runs, then the speeds on a row of
  their own, and, while a machine is not serving, the machines in columns that
  line up (`this machine` under its name), rather than words wrapping where they
  fall.
- **Chat's box and Send are one row**, the way a message is written on a
  phone.
- **Nothing is wider than the screen.** A table's wrapper scrolls it sideways
  and is `position: relative`, so the visually hidden labels in its header
  cells are placed inside it. They were placed against the page, at the far end
  of the History table, and the Benchmark page measured 753 pixels on a
  402-pixel iPhone, which drew it shrunk to the left. Every screen is measured
  at the phone's width with `scrollWidth` before a change lands.

A change to a screen is looked at at 375 × 812 as well as the desktop sizes
above.

## Files

- `index.html` — the markup, one `data-tab` per view.
- `styles.css` — every colour is a variable defined at the top of this file. A
  `var(--x)` with no definition is an invalid declaration (an invisible element),
  so `tests/console_ui_test.js` checks that every variable the sheet asks for is
  one it defines.
- `app.js` — the whole page: polling, the eight views, the picker, the chat.
- `favicon.png`, `apple-touch-icon.png` — the app icon at tab and home-screen
  sizes, made from the same file the bundle's own icon is: a console tab with no
  icon is the browser's default, which says nothing about what is behind it. The
  first icon the link carried was the app icon itself, and a browser that still
  holds it keeps it until the link's URL changes, so the link names a version
  (`?v=2`); bump the number whenever the file it names changes.
- `jucee-bounce.svg`: the static jelly mascot artwork, the one mark for a wait (below).
  Its bounce runs in GPU-composited CSS layers in `styles.css` (avoiding WebKit's
  `SVGImage` dirty-rect seam tear on macOS 15) and holds still for a reader who
  asks the system for reduced motion.
- `mock/` — fixtures for the jsdom suite (`?mock=1`), not part of the product.

The Topology screen's own contract — what a ring is, what a link label may say,
where each machine count's layout comes from — is [`TOPOLOGY.md`](TOPOLOGY.md).

## Logs controls

Logs opens on **Current run**; **All runs** remains available for older runs and
supervisor activity outside a model run. Machine, source, severity and literal
text search compose: the visible rows, copy and export all use the same filters.
Source means the originating process, not the forwarding prefix. A line wrapped
by `jucee-supervisor:` (or `ds4-supervisor:`, in lines a build before the rename wrote) but containing the engine's `ds4-server:` or `ds4:` prefix
belongs to the model. Peer logs use the same parsing, filters and colors.

Time, source and message occupy separate columns. The phase/error color rules
are unchanged. Copy and export preserve the original matching lines, including
their timestamps and prefixes, rather than reconstructing text from the columns.
Exports contain the fetched log window, not a promise of the entire on-disk file;
the header reports when the server truncated that window.

Wrap lines is on by default. Scrolling upward pauses following; Jump to latest
resumes it. While paused, matching appended lines are counted when the retained
tail can be matched across polls. The count resets when filters or scope change.
The filters are one row of the page's own controls — the same menus, field and
buttons as every other screen, corners and height alike: the search first, taking
the room that is left, then a menu a filter — the machine, the source, the run,
the level — that shows only its value (`this machine`, `All sources`, `Current
run`, `All levels`), its name in its label for a screen reader and in its hover,
then `Wrap` and `Following` as buttons that say their state (`Wrap` in the theme's
colour while on; `Following` with a green dot, `Paused` with a grey one). Rounded
pills here were a shape nothing else on the page uses. A label beside every control put
`Machine`, `Source`, `Run`, `Level`, `Search` and `Wrap lines` in the row and
pushed `Following` onto a line of its own. Copy and export are borderless icon
controls with accessible labels. While the log is read, the area is the
mascot, and a log with nothing to show is one centred sentence, as every
other screen's wait and empty state; it was the word `Reading…` at its corner.

The head's first line is the file's own figures — the scope, the window and its
size — with copy and export beside them, because those two act on the whole
window; the filters take a line of their own underneath, because they are about
what is shown. Copy and export used to sit at the end of the filter row, one line
below the figures they are the actions for.

## Mock mode

`?mock=1` makes the page read its payloads from `mock/*.json` instead of the
network, and `?poll=` sets the poll interval. It exists so the page's states —
including the failures — are testable without a server; it is not served by the
product.

Those files are not a copy of any one machine. They describe **a richer machine
than this one**: three models, five peers, a transfer in flight, a metrics
history, and two variants of a machine that has measured nothing
(`state.solo.json`) or is alone (`state.degraded.json`). A dump from a live
supervisor cannot produce them — a real single machine has one model and no
peers — so they are kept by hand, and what keeps them honest is
`tests/refresh_fixtures.sh`: it runs a supervisor on this machine's own
fixtures, reads every payload the mock mode reads, and prints the fields the
fixtures are missing and the fields their answers do not have. It writes nothing
over `console/mock/` unless told to with `--out`. Run it after a payload
changes; it is how the supervisor's `/supervisor` came to be carrying five
fields the fixture had never heard of, including the build the About section
of Engine settings is drawn from.
