# The topology screen

One picture of the cluster and one column of detail. The screen answers three
questions and no more: which machines are here, how they are joined, and what the
chosen strategy would do with them.

The design began as an artifact mock kept outside the repository, brought onto the
console's own tokens and onto numbers this machine actually measured. Where the
artifact mocked a figure — link speeds, round-trip latency, machine counts — this
document says where the real one comes from, and a figure nobody measured is
absent rather than plausible.

**The Cluster panel is lent to the Benchmark view.** While that view is open the
panel — its head and key, the plan, the picture — stands in its slot there, drawn
by the same `renderTopology`, with the same presses; it comes back here the
moment this screen is. One panel on two screens, never a copy of it
(`docs/CONSOLE.md`, "The Benchmark view"). There it draws the benchmark's own
setup, and no run strip — except while a benchmark is running, when the picture
is the run it started (rings turning, links carrying), drawn as this screen draws
a run, and the plan banner beside it still the next benchmark's.

**A benchmark's run is found by the benchmark's own id.** The brief the
supervisor publishes carries it (`benchmark.id` in `/supervisor`), and every
instance of the run carries it too (`benchmark` in `/instance`), so the picture
is the run those two share. Asking for this machine's run instead found none
when the benchmark was dispatched to another machine — this one was serving
nothing — and the picture fell back to the next launch: a red `Won't run` for a
model this machine could not hold, over a benchmark measuring happily on the
Studio. The leader picked on the view is part of the benchmark's own setup, not
of the chrome's next launch, so it is saved and restored with that setup
(`docs/CONSOLE.md`, "The Benchmark view"); without it a walk to another view and
back came home led by the machine that holds the weights.

## Machines

**Up to eight machines are cards; nine to sixteen stay rings.** A card is the
Mac's glyph beside its name, its `Memory` in GiB, one row under it, the memory
bar (in use, then the model's share in the machine's colour), and the plan's or
run's one line for what it is doing. The row is `Draw` (`97 W · 75 °C`) when the
machine publishes a sensor and `Chip` when it publishes neither, so a card never
carries an empty row. The machine whose console this is wears a `This machine`
strip, and its role line does not say it again. A card has one border, and the
border is the mark: solid in the accent colour leads, dashed amber takes part,
and green dashes march round a card that is serving. A card never turns: the
ring's rotation is for rings. A pipeline stage's number is badged inside the
card's top-right corner, and a name too long for the room left beside it is
cut with an ellipsis, whole on hover.

**Cards stand in rows**: three is one over two, four is two over two, then two
over three, three over three, three over four and four over four, the second
row taken right to left so consecutive pipeline stages stay neighbours.

**Cards are joined by elbows with a rounded corner**: out of the side of one card
and into the top or bottom of the other, straight when they share a row or a
column, over the top of the row when a straight run would cross a card between
them, and through the gap between rows otherwise. No wire passes within a
margin of a card it does not join. Wires leaving one side of a card leave it at
points spread along that side, and wires crossing one gap between rows run in
lanes of their own, so no two wires run on top of each other. When no route
fits, the line is straight. Every wire has the same weight whatever its rate. A
wire carrying a run is solid green, with no arrowhead: the stage badges inside
the cards give the order. Several cables between a pair are one strand each,
side by side, in their own state. A link that is not there is drawn broken,
`--//--`, on its longest leg.

**A cable's pill says the connection type and nothing else**: `TB5` (Thunderbolt
at 80 Gb/s; `TB` below it), `Ethernet`, `Wi-Fi`, `3 × TB5` for three cables,
`1 of 2 TB5` for a run that left one, `· RDMA` when the run's transport is RDMA,
and `Network` when no port says its kind. The rate and the round trip are on the
pill's hover and in the column beside the picture. A sentence on a wire between
two cards ran under both of them.

The rest of this section describes the ring, which is still what nine or more
machines are drawn as.

A machine is a ring. The centre is its physical memory in GiB; the arc is in use
(dark), the model's share under the current strategy (the machine's colour), and
the rest free. The name and the plan's assignment for it sit under the ring, and
a pipeline stage number is badged onto it.

**Inside the ring is the Mac itself, in line, over its memory.** A Mac Studio,
a MacBook, a Mac mini, an iMac or a Mac Pro, drawn from the product name the
machine reports (`Mac Studio (M5 Ultra)`, read from the device tree's `product`
entry), with the GiB figure and its unit under it. The name the operator gave
the machine can say anything and the hardware id (`Mac17,7`) does not say the
kind, so neither is guessed from; a machine that reports no product name draws
its figure alone, and a compact ring (nine machines or more) has no room for the
drawing. The marks around the ring stand apart from it: the serving or
taking-part ring a gap outside the memory ring, the leader's a wider gap outside
that, so the three read as three rings and not one thick one; the captions sit
below the leader's ring.

**The machine whose column the page shows is named in the accent colour, with a
bar under its name — never a ring.** The rings are the run's and the plan's
roles: leads, takes part, serving. While a run is up the machine being shown is
usually not the one wearing the leader's ring, and a selection ring around it
read as a fourth role before it disappeared under the serving machine's own
rings — which is exactly when the picture was asked which machine the column
beside it was describing. The accent name and the bar say that, in no colour or
shape any ring uses; the fault colour outranks it, so a machine the plan refuses
keeps its name in the fault colour.

**The line under the name is what the machine draws and how hot it runs** —
`97 W · 75 °C` — where the chip used to be named a second time: the name above it
already says which Mac this is, and `MacBook Pro` over `Apple M5 Max` said it
twice, while the figure that moves while a model works is the power and the heat.
Both come from the machine's own sensors, so a machine that publishes neither
keeps its chip on that line rather than an empty one, and the chip itself is in
the column beside the picture with the rest of the machine's facts. The whole
machine's draw and the hottest die are on the ring; the CPU and GPU parts of the
draw and the two die temperatures separately are in the column, under `power`,
`gpu power` and `temperature`.

The machines drawn are the ones this console knows about, in the order it knows
them: the engine's own topology nodes when a model is loaded, then every machine
discovery has found, this machine first. `nodeIdentity` names them, which is why
a machine is named before its first `/state` answer.

## Links, and what a link label is allowed to say

A run — pipeline or tensor — dials the fastest cable between the leader and
each worker, not whichever of the leader's addresses answered first. A tensor
run's gates may ride RDMA, but every decode token's eval frame goes over the
worker's connection to this address: a Qwen3.8 pair ran 37.9 t/s with it on
Wi-Fi and 50–51 t/s on the Thunderbolt bridge (2026-10-09). The worker is told the
leader's end of that cable, then the leader's name: `169.254.x.x,leader.local
9911`. A cable is one the leader proved — the worker's self-assigned address
answered a connection held to one of the leader's ports — and several are ranked
by the kernel's rate for the leader's port; that rate orders cables and is never
drawn as a speed. The launch log names the port (`launch: MacBook-Pro.local is
cabled to this machine on en3 (Thunderbolt 3); it dials 169.254.x.x first`).
Given the name alone, a MacBook Pro cabled to its leader by Thunderbolt connected
over a USB network adapter and moved every prefill chunk and KV shard at 43 MB/s (2026-10-09).

A link is drawn once per pair of machines that have evidence of a connection.
The evidence is one of:

- **this machine's own probe** of a peer (`/peers` → `probe`), which carries a
  measured round-trip time;
- **another machine's probe**, forwarded by this machine's supervisor as
  `/peers` → `links`, so a pair that does not include this machine is still a
  measured fact rather than a guess;
- the engine's own `topology.connections` from `/state`, which is what a running
  tensor-parallel group reports, including a failed link.

A link is *carrying traffic* when the current strategy routes over it (a pipeline
handoff, or every link under tensor), *idle* when it is a measured connection the
strategy does not use, and *no connection* — the fault colour, labelled `offline`
or `no link` — when there is no working link between the pair at all. That last
one is a property of the cluster, not of the strategy: a machine that has gone is
drawn as a hole in the picture whatever is selected, because a hole that is only
visible under Tensor is a hole two of the three strategies hide. It used to be
grey unless the chosen strategy happened to need it, which is how a cluster with
a hole in it looked like a cluster with an idle link. The label comes from the
evidence, not the strategy (`topoMissLabel`): a machine that has gone says
`offline`, a pair nobody has measured says `no link`, and a machine nobody has
asked yet says nothing at all, because the first second after a reload is not a
fault.

The key is above the picture, where the reference design puts it. Its "Model
share" swatch is a gradient of the machine colours rather than one colour,
because that arc is the one segment drawn in each machine's own colour — the same
one as its name under the ring, its badge number and its dot in the card. A fixed
blue square in the key read as a definition ("model share is blue") beside a ring
whose share was pink, which is the question the key exists to stop being asked.

The two figures a label may carry are:

| label | where it comes from |
|---|---|
| `1 Gb/s` | the negotiated rate of the two interfaces that *carry* the link (`host.interfaces[].speedBps`, from the kernel's own `if_data`), the slower of the two |
| `12 ms` | the round trip on the route: the supervisor times a connection opened on the route's own interface (`route.rttMs`); with no route, its own GET of the peer's `/supervisor` |

"Carry the link" is not "share a network": a machine can hold a wire and a radio
on one network — this laptop's Wi-Fi and the mini's Ethernet are both `en0` on
192.168.16/24, plus the mini's radio at a third address — so the pair is the
peer's interface that owns the address this machine talks to it at, and this
machine's interface on that network — the one the supervisor's route goes out
of (`route.via`) when it proved one, because a link-local address is on every
cable's network at once: 169.254/16 is a Thunderbolt port's and an "Ethernet
Adapter"'s alike, and matched by subnet a Studio and a MacBook Pro on one cable
read `100 Mb/s · ~50 ms, Ethernet 100 Mb/s ⇄ Thunderbolt 80 Gb/s` while every
byte went out of the Studio's Thunderbolt port (2026-10-11). The 50 ms was the probe's GET
over the MacBook Pro's Wi-Fi, the address its name resolves to; the round trip
drawn is the route's. Picking the best-looking meeting pair
printed 1 Gb/s for traffic that could be crossing a 460 Mb/s radio
(2026-09-22). When that
address is not known (a link between two other machines, or a supervisor from
before it published one) the best meeting pair is used and the column names no
interfaces, because it cannot.

Which end is the slow one is the column's to say: under the rate, `Ethernet
1 Gb/s ⇄ Wi-Fi 1 Gb/s`, near end first, drawn only when both ends reported both
a kind (`wifi`/`ethernet`, from `SIOCGIFMEDIA`) and a rate.

Neither is invented. An interface that does not report a rate, a link nobody has
probed, and a machine that has not answered all render as no label at all. The
artifact's "Thunderbolt 5" is not drawn: the kernel does not say that, and the
interface's own name (`bridge0`, `en0`) is what it does say.

**A running tensor link is labelled by the engine, not by the probe.** While a
tensor run is up, the pair it runs between carries the engine's own link
(`/state` → `topology.connections`, `engine.tp`) and reads
`Thunderbolt · RDMA · 80 Gb/s`:

| part | where it comes from |
|---|---|
| `Thunderbolt` | the cable, in the engine's own words (`rdma link rdma_en1: Thunderbolt, …`) |
| `RDMA` / `TCP` | the engine's `… connected, transport=rdma` line |
| `80 Gb/s` | the RDMA port's own negotiated link, from the engine's `rdma link rdma_en1: Thunderbolt, 8 lanes at 10 Gb/s (80 Gb/s)` — the verbs port's `active_width` × `active_speed`. One physical link negotiates one rate at both ends, so one end's word is the link's |

The probe's round trip and the interfaces' rates are dropped from that link:
they are the supervisors' conversation over the home network, and the run is
not on it. The MacBook Pro and the Mac Studio ran over RDMA on a Thunderbolt
cable while the line between them read `1.5 Gb/s · 82 ms` from Wi-Fi
(2026-10-07). The
kernel's own rate for a Thunderbolt interface is no help: it is the 32-bit
ceiling (`4294967295`), not a figure. A run that fell back to TCP reads
`TCP` and no rate, because nothing measured one.

**A machine is one ring however many ranks it runs.** A tensor world's extra
ranks on the leading machine are its supervisor's children beside its leader,
and `/instance` lists them as `ranks` (seat, state, process id); the picture
draws the machine once, and what it says under the ring is the plan's word for
the machine, not a ring a rank. A rank that fails there ends the machine's part
of the run, as a lost worker does.

**A line says the connection; the strategy is under the rings.** A link's
label is the cable and whether the run's traffic is RDMA or TCP on it.
`tensor` or `pipeline` is the machines' to say, once, in the caption under each
ring: `tensor` on the line as well read twice, and `pipeline · Thunderbolt 3`
put a way of splitting the model where the cable belongs.

**A running pipeline link is labelled by its cable, not by the probe.** While a
pipeline run is up, the pair a handoff runs between reads `Thunderbolt ·
RDMA` or `Thunderbolt · TCP`: the port the handoff goes over, by the system's
own name for it, and how a prompt's handoff travels there, which the engine
says once a hop (`ds4: pipeline link from layers ... : rdma, N cable(s)`, or
`tcp` with its reason); a token's single row is TCP on either
(`/state` → `topology.connections`, a path with `pipeline: true`, `transport`,
`via`, `port` and, over RDMA, `cables`). The leader names the cable it proved to each worker at launch; a worker
names the port it reached its leader out of. The system numbers Thunderbolt
ports by socket (`Thunderbolt 3` is the third socket of a Thunderbolt 5 Mac),
and a number beside the word reads as the version, so the label says the kind
and leaves the socket to the data and the launch log. No rate is drawn — the kernel's
figure for a Thunderbolt port is its 32-bit ceiling — and no round trip, which
is the supervisors' own over another network: the line between the Mac Studio
and the MacBook Pro read the Wi-Fi's `1.5 Gb/s · 62 ms` while the run went over
Thunderbolt (2026-10-09). A leader that found no cable to a worker publishes none, and that
line keeps the probe's figures, which are then the network the run is on.

**A pair joined by several cables is a strand per cable.** A link runs over
every cable between its two machines (the engine stripes its large transfers
across all of them), and people join two Macs with two, three or four
cables. The picture draws one line per cable, side by side, each in the marks
the key already has: carrying traffic, idle, or broken. The label says the count
once and each rate once, never their sum, because nothing measured a sum:

| state | label |
|---|---|
| idle, every cable found | `2 × Thunderbolt · 80 Gb/s each · 0.4 ms` |
| a tensor run on every cable | `2 × Thunderbolt · RDMA · 80 Gb/s each` |
| a run that left a cable | `Thunderbolt · RDMA · 80 Gb/s · 1 of 2 cables`, in amber |
| cables at different rates | `80 + 40 Gb/s` in place of `80 Gb/s each` |
| a pipeline over TCP | `Thunderbolt · TCP`, its other cables idle |
| a pipeline over RDMA | `Thunderbolt · RDMA`, on every cable the engine striped |

A pair with one cable keeps the label it always had, with no `1 ×`. A run that
left a cable is a warning on that link, not a notification: a cable that
carries nothing is a defect, and nothing has happened to the run. A pipeline's
TCP handoff goes over the one port the leader proved, by design, so its other
cables are drawn idle and nothing warns; over RDMA its prompt chunks are
striped as a tensor run's are, and the cables the engine counted are drawn
carrying. With several strands, one arrowhead at
each end spans the bundle; a head on every strand was a comb at each ring. The
details card lists a pair's cables a row each: the strand's mark, this
machine's port and the other one's by the names the system gives them (`en1 ⇄
en5`, not `Thunderbolt 1`, whose number reads as the version), and that
cable's rate. A cable the run left gives the engine's reason in its own words
(`port 169.254.68.241 has no open device`, `1 cable by DS4_TP_CABLES`), and a
port nobody named is left out of its row rather than drawn as a dash.

The cables come from two places. While idle, a cable is a Thunderbolt port of
the peer's (its own interface list) whose address this machine's kernel reaches
out of a Thunderbolt port here: the supervisor asks the routing table for each
of the peer's Thunderbolt addresses (route(4), `RTM_GET`) and takes only a host
entry made by resolving the address (`RTF_HOST`, `RTF_LLINFO`), and publishes
them as `/peers` → `cables` (`via`, its own port; `addr`, the peer's), and in
`/peers/links` for a third machine to draw. That is the engine's own pairing
rule (the destination's address picks the cable), so the strands drawn idle are
the cables a launch opens. Measured on the pair on 2026-10-13 (`netstat -rn`,
the MacBook Pro, two cables to the Mac Studio): the host entries sent the
Studio's en5 address out of en1 and its en6 address out of en2, while the
169.254/16 network entry, the one an unresolved address falls to, named the
Wi-Fi first — so a network entry names no cable. Each cable also carried a
second, slow link, the "Ethernet Adapter" each end self-assigns beside the
Thunderbolt port (en3 ⇄ en16, en5 ⇄ en17, 100 Mb/s), which is why both ends
must be Thunderbolt for a pair of addresses to count as a cable. While a run
is up, the engine reports each cable it opened (`link`, `shape: "cable"`: its
device and both ends) and each it found and left, and `/state` →
`engine.tp.cables` and `cablesUnused` carry them; the page finds the machine at
the far end by the peer's address. A rank's waits at the gates for one prompt
arrive as `link`, `shape: "gates"` and are `engine.tp.gates` there: the prompt's
tokens, its gates, the longest wait and where, the time at the gates of the
prefill's span, and a gate's bound.

**With three machines or more, words are on the selected machine's links.**
And on a link that differs — missing, failed, short of a cable. The rest are
wires without words: at four machines six labels said the same `Thunderbolt ·
RDMA · 80 Gb/s` five times, which is the "say it once" fault, and the card says
every link of the selected machine in full. With two machines the one link
always touches the selected machine, so nothing changes there.

A label also never rests on words. Where it sits is chosen per repaint: candidates
run along the link and out to either side, and the winner is the first spot that
overlaps nothing — measured, not guessed. The caption under a ring is wider than
the ring (`coordinator · 0:38` runs past both edges of it), so the placement
measures every caption and every label at the width the canvas will actually draw
them, and counts every label placed before it as an obstacle too — two labels
reading through each other is the same fault as a label on a caption. The first
placement picked with a guessed width set a link label down on
`coordinator · 0:38` and left it there; the width was guessed at half of what the
canvas drew. A picture packed so tight that nowhere is free takes the least
overlap, because a wire without its figure cannot be read; every real cluster
leaves room.

A label placed on its wire carries a plate behind the words, in the halo's own
colour (`topo-link-label-bg`): the halo is painted per glyph and a space is not
one, so the wire showed through the gaps between the words. The plate is the
shape the placement measured, so nothing the no-overlap placement knows about is
wider than what is drawn.

## Layout tiers

| machines | layout |
|---|---|
| 0 | empty state: nothing on this network is running the cluster service |
| 1 | one ring, centred and larger |
| 2 | two larger rings, side by side |
| 3–8 | rings on an ellipse, three text lines each |
| 9–16 | smaller rings on a four-column snake grid, two text lines each, so consecutive pipeline stages are neighbours |
| 17+ | the map is replaced by a summary and a pointer at the list view |

The tiers, the ellipse radii and the snake grid are the artifact's; the viewBox is
computed from the node footprints so any count fits without a hand-tuned constant.

## The detail column

Everything the old on-canvas machine card held is here, for the machine that is
selected: what it is, what the plan gives it, how much memory that costs, and what
it can reach. The canvas holds no prose at all.

The rows are the ones `machineRows()` produces, under a `Hardware` heading, in
two groups. Drawn: Chip, Uptime (how long its model has served, while one does),
Temperature, Power, RDMA and Disk free — what a person reads off a machine. Under
a `Details` fold, open while the reader keeps it open: Hardware, GPU power, Memory
free, Load, Model, Rank, GPU limit, Memory ceiling, each network interface with its
address (`Wi-Fi (en0)` `192.168.1.20`, loopback left out, as Metrics drew them in a
table of their own) and Node id, which the bars and the plan already say or only a
person debugging the engine reads. Fifteen rows of
the same weight put the node id level with the temperature. Every row is a label
in grey at the left and its value at the right edge, in the page's own type, and
the headings (`Usage`, `Hardware`, `Connections`) are words, not capitals: the column
was a monospaced dump of lowercase engine names, and beside the other app it read
as a terminal. `Connections` is this machine's network connections to the other
Macs, one row each with a line between them: a dot (green when it answers, red
when it does not), the Mac's name, its measured speed and round trip at the right,
and the cables or interfaces under it; it was `Links`, a word that did not say
what it lists, with nothing to show where one Mac ended and the next began. Then the plan's assignment (`Stage 2:
layers 18–35 · 21.4 GiB`) and the links, each with its measured speed and round
trip. The sensor rows are absent, not dashed, on a machine that publishes none:
the chip stays, because it is identity rather than a measurement.

Above them, under one `Usage` heading, the three bars that answer "how much of
this machine is spoken for": memory, then the share of its processors in use
(`host.cpuUsagePercent`, the supervisor's own sample over the interval since the
last one), then what its GPU says it is doing (`host.gpuUsagePercent`, the
accelerator's counter read through IOKit). One group rather than a memory panel
and a usage panel, because they are the same question about three resources, and
the same bar answers it. The key for those bars is the one above the picture; the
card does not carry a second copy of it. All three are read from the machine's
own supervisor — a
peer's numbers travel in its `/supervisor` payload, like the rest of its host
facts — and any of them is a dash with the reason when nobody measured it. The
GPU one genuinely can be absent: the counter belongs to the driver, and a driver
that publishes none has not said the GPU is idle.

Nothing is written twice. A machine that cannot be read says so once, in the
column, in plain words (`Not answering · Check it's on and on the same
network.`), with the supervisor's own reason on hover, and its ring is outlined in
the fault colour; the diagram carries no sentence. The note had read `cannot read ·
unreachable` in red code type, the supervisor's words, not a person's. Its
Connections say `Its connections show once it answers.`: listing the links of a
machine nobody can reach drew every healthy Mac beside it as `offline`. When the
machine picked to lead is the one not answering, the plan's head says so once, in
amber and in line with the plan, and where the model runs instead (`studio-display
(8010) isn't responding, so DeepSeek V4 Flash runs on this Mac.`); a red line
flush against the panel's edge had said only the first half. A machine's hover
title repeats its card's own words, the same caption for a machine in a run as
for one in the plan (`not used`, `full model`, `layers 0–21`, `offline`) and names `leads this launch` only on the machine that does: the
title had read `used` on every machine a Single plan was not using, and `leads
this launch` on an offline machine the plan had moved away from.

A peer's one control — open its console — is the last thing in the row that names
it, to the right of its tag. It was a footer of its own at the bottom of the
column: a strip holding one icon, a long scroll away from the name it acts on, and
before that it sat below the links and off the bottom of the panel — rendered, and
not there. This machine has no such control, because it has no console to open and
the tag beside its name already says which machine it is. That tag is the mockup's: `This machine` in the header,
a value beside the name rather than an uppercase label, and never replaced by
`Serving` — the one place that answers "which one am I on" must not stop
answering it while a cluster is running.

The plan's word for one machine holding everything is `full` on the ring and
`Runs the full model` in the column: a ring has room for a word, not a sentence.
It is `full` everywhere a machine's share is named — the plan banner, the run
strip, a blend's layers column — never `whole model` or `all`, which the page
once said in three places for the same share.
A single-machine plan is counted against the machine that would lead it — the
meta line reads `Single on this machine` or `Single on Mac mini` — because the
memory that has to hold the weights is that machine's, not the page's.

## The run and the plan

The screen has two states and they are never the same thing.

**The run** is the present tense: every machine's own `/supervisor` says the role
it is playing and the slice it holds, and while any instance is `ready` the panel
says so in a strip across its top — a live dot, the model, the strategy, which
machine holds which layers, and how long it has been up. Two machines each
running their own model are two runs, so what runs is said one strip per run:
this machine's own first, because the chrome above reports it, then every run
that is entirely elsewhere, each strip the whole of its own run. The rings, the
rows in the list and the machine's card all describe *that*: `coordinator ·
0:41` in the colour of something working, `worker · 42:output`, `idle` for a
machine that is in no run, green membership rings, the stage badges in the run's
own order. It lasts until the instances stop, and then it is gone.

**A run ends when its machines stop, and they stop with the leader.** Whatever
stops the leader — Stop, the menu bar, nobody asking for a while — it stops its
own engine and then asks each machine it launched to stop, and the rings turn
grey as the run's machines go. A worker keeps no clock of its own: two clocks raced, and the Mac
Studio was writing its session's KV cache — which needs the worker's shard —
when the MacBook Pro's struck four seconds later and stopped the worker under
it. A run that keeps being asked keeps every machine it has; what is counted is
the engine's own output, so an answer in progress never leaves the machine that
is giving it.

**A machine that goes ends its run, and the machines that are left carry it
on.** A machine whose engine fails, or that stops answering for twenty seconds,
is lost to the run: the run ends under its sentence, and the launch the console
planned for exactly that machine going — Single on the survivor when one is
left — starts on the machines that remain. A machine somebody stopped ends the
run and starts nothing. `docs/NODE_LOSS.md` has every case.

**What the clock gave up, a request can ask back.** The unload hands memory
back; it does not retire the launch. The machine that led it keeps the body it
was asked to lead with, and the next request naming that model replays that
body — so the run comes back through the same checks, with the same machines
and the same split, and a machine that has gone or a slice it can no longer
hold is refused by the launch itself rather than by `no model is running`. A
press of Stop is a person, not a clock: it clears the record, and the run stays
ended until somebody launches it again.

**A run whose machines have not all joined says `Starting`, not `Running`.** An
instance is `starting` until its own engine is in the route — a pipeline
coordinator's API answers before its route is complete, and a worker is
`starting` until its engine has joined — and the strip shows what is missing,
from the coordinator's own supervisor: `loading.label`, which names the machine
that holds the missing slice and that slice (`waiting for Mac mini (45:output)`).
The coordinator is the machine that *waits*, so it is never named as the thing
waited for; when the machine holding the slice is not in the run at all — its
instance is `off` while it fetches the weights — the run list holds only the
coordinator, and naming *that* is how the strip came to read `waiting for this
machine` over a run waiting on the Mac mini. The chrome's load bar carries the
same label, and chat refuses a message with it rather than posting into an engine
that will answer `distributed route incomplete`. The chrome's one button carries
the same word: while the run on this machine has not answered it reads `Starting`,
and its press is the stop that cancels it. The column says it too — `Starting` in
amber, with the warn mark, in place of `Running the full model` — because a green
check over a model that was still loading was the one place on the screen that
said the run was fine.

**A machine in the run has turning rings.** The green membership ring turns
clockwise on every machine in the run, and the leader's blue ring turns
counter-clockwise: green is "this machine is in the run", and the direction is
which end of the route it is. A machine the coordinator is waiting for is in the
run even before it has an instance of its own — a worker receiving the weights
has none — because the coordinator publishes it in `waiting` with the slice it
was given; it is drawn with that slice, its rings turn, and Stop reaches it.
Being in the run is the test, not being `ready`: a pipeline coordinator is
`starting` for the whole of a worker's load, and that is exactly when the picture
has something to say. A machine with nothing running does not turn, whatever the
plan gives it. The turn is the one mark on this canvas that says "working now"
without a word, and it is off under `prefers-reduced-motion`. The picture is
rebuilt on every poll, so the phase is written back as a negative animation
delay; a turn that restarted with the redraw would jump every two seconds.

**A machine a model is on its way to says `receiving 42%`.** Under its ring in
the plan and in the run alike, because a worker the run is waiting on while its
weights arrive is doing that and nothing else: its slice is what it will run.
The percentage is the receiving machine's own bytes over the size the sender
declared, read from the `pull` its `/supervisor` publishes. Its column adds the
file and its place in the package (`file 3 of 3`), the bytes, the measured rate,
and the cable it comes over by the system's own name for the port
(`over Thunderbolt 1 (en3)`); a figure it did not report is not there.

While the picture is the run, the **blue ring is the run's leader** — the machine
holding layer 0, or the one machine answering a Single run, which has no
coordinator and leads it all the same (it drew no blue ring at all, only the
green every machine in a run carries) — rather than the plan's selection. There is no next launch to
place while one is on screen, so the two meanings cannot share the ring; the
selection's own ring comes back with the plan, and focus still draws it for
anyone tabbing through the picture.

**A running strip says how fast the run is going.** At its right end, the
decode and prefill rates (`14.4 tok/s decode · 380 tok/s prefill`) from the
machine that answers the run's requests: the request being answered while one
is in flight, the last one finished otherwise — the engine's own `avg=`, as the
Metrics tiles read it. A rate nobody measured is not drawn, and a run still
starting or stopping shows none.

A run is stopped from the arrow beside the header's button, not from its strip.
The header's button is about this machine — Launch when nothing here is running,
Stop when something is — and while anything runs on the network an arrow beside it
carries the count and opens every run, one row each (its model, its machines, how
it runs) with its own **Stop**, and **Stop all** under them when there are two or
more (`renderRunsMenu`). A press asks every machine in that run and no other to
stop, through the same one hop the header uses. The strips report runs and carry
no Stop: a run on another machine was stoppable only from its strip, and only on
this screen, and the strip of this machine's run would have been a second control
for one action. One place, on every screen, for every run.

A run whose coordinator is not in the cluster is not drawn as working: the strip
goes amber and says `no coordinator — nothing is answering these workers`. That is
what a killed coordinator leaves behind — a worker holding a slice nobody owns —
and calling it "single", or leaving it green, would say a broken run was fine.

**A run that has been asked to stop says `Stopping` until it has gone.** The press
goes out to every machine at once and their engines take a moment to go: for that
moment the coordinator is already off and a worker is still serving a slice nobody
owns, which is exactly the broken run above. The strip said so under the finger
that had just pressed Stop, and offered a second **Stop** for a run already on its
way out. Ending is its own state: the word is `Stopping`, the dot stops pulsing,
the wait note goes with it, and the run's own control is not offered again — one
press was the whole of what there was to do. The column beside the picture says
`Stopping` for the same machine in the same amber, so the strip and the column
cannot be read as two answers to one question.

**The plan** is the future tense: what the chrome's controls would send next. It
is the banner under the key, and while a run elsewhere is on screen it says
`Next launch · …` so the two cannot be read as one. **While this machine is in a
run, there is no plan on screen.** The header's only press is Stop, so the next
launch is nothing anybody can send — and it was drawn anyway: a two-machine run
of one file in a one-line strip, and beside it rings reading `layers 17–43` and
`layers 44–out` for a three-machine split of another, with stage numbers and
amber rings, so the reader could not tell which of the two was on. Now the
picture is drawn from the run alone (`runAsPlan`): each machine at its stage with
its slice, every other machine `idle` with no share, no stage and no plan ring,
the run's own wires, and its coordinator in blue. A press on a ring fills the
column and leaves the next launch as it was. The plan comes back the moment the
run ends.

**The strip is the run's configuration.** One line was not enough to say what was
on: `pipeline · 0:57 on this machine` over a run whose second stage had never
started read as a run on one machine. The strip's first line is the state, the
model by its name with the registry id beside it, the strategy and the number of
machines, and the context the leader handed the engine as `--ctx` (the instance's
`ctx`, the launch's own figure). Under it is one row per machine: its name (this
machine marked), its part, its slice as `layers 0–57`, and what it is doing —
`serving`, `loading`, `loaded` for a coordinator whose engine is up and whose
route is short, `not joined` or `receiving 42%` for the machine it is waiting on.
The wait is said in that row and not a second time beside the model. A stage the
coordinator is waiting on whose machine answers to no ring by that name keeps its
row under the name the coordinator gave it, rather than vanishing from the run.

**A console's own machine is addressed before the hop.** A console that asks
another machine to lead puts its own machine in the worker list, and the only
name it has for it is the one its supervisor publishes for itself — `localhost`,
no port. Forwarded as it was, the leader logged `a machine was named with no
address — nothing was started there` and waited on `localhost (58:output)` for as
long as anyone let it. `/cluster/launch` now rewrites the entry naming this
machine with the name a peer reaches it by (its Bonjour name, or the address the
route to the leader leaves from) and its own port, before it forwards.

**A run is named, and that is what the picture draws.** Two machines can each run
their own model in Single, and they are two runs rather than one: the leader of a
launch makes the name and every machine it starts is given it, so a run is the
machines sharing one name — and the panel reports every one of them, not just
the one this machine is in. Before that it had only "every machine whose
instance is ready" to go on, and the two models were drawn as one run with one
Stop between them — the press on machine 1 ended machine 2's model. A machine
serving a run of its own is not in this machine's run and is still serving, so
its rings turn and its line says what it is doing; `idle` under a machine that is
answering is the one thing this canvas cannot say. A machine serving with no
name at all — a supervisor older than this one — cannot be told from a second
one either, so the unnamed machines are read together as one run, and never into
a named run they were not started in.

**One machine, one instance, and the plan refuses over it.** A machine already
serving cannot be started on: its supervisor answers `a model is already running`
to anything sent to it. So a leader that is already serving is refused with the
machine and the model it is serving — *Mac mini is already serving
Qwen3.8-Flash-Next, so nothing can be started on it* — and a split, which uses
every machine in the plan, refuses over a serving machine the same way it refuses
over one that cannot hold its share: *Mac mini is already serving, so it cannot
take a slice of this launch*. Taking that machine out of the plan is how the
launch goes ahead without it — except when the plan is a named blend, whose
machines are the ones its entry was written with and cannot be taken out on
the picture: the way to free a busy one is to stop the run that holds it, from
the strip that reports it. The refusal is in the plan, where the numbers that
sized it are, and not a press that fails.

They used to be the same thing on this screen — the picture drew the plan and
nothing drew the run — and the cost was a machine serving a slice with `idle` or
`does not fit` written under it, and a page whose only sign of a live run was a
chip in the header. The plan is not a report of the run, and the run is not a
preview of the plan: they can be different models, different strategies, and
different machines, and both have to be legible at once.

While the model picker is open with a row under it, the picture previews that
row: the same sizing arithmetic over the model under the cursor, so a machine
that could not hold it wears the fault colour — its share arc, its name and
`does not fit` under the ring — before anybody commits to the pick. The banner
and the detail column keep describing the model selected: a preview is not a
plan, and the bar is where the plan's own sentence lives. Nothing previews while
the picture is a run, and a blend previews the model it names. The picker's
list says the refusal too: a row the plan cannot place wears the same red, so
browsing the list is enough to see which models would run.

## The strategy, and where it runs

`Single | Pipeline | Tensor` is a segmented control in the header, where the
placement select was. It is the same `ui.placement` the launch body is built
from, so moving it moves the plan above the picture and the flags of the next
launch together — and it keeps the choice it was given. With one machine the
last two segments are hidden, and with two they are back — the control is read
from the cluster, not remembered, so a machine joining or leaving moves it too.

**While this machine is in a run the control is that run's, and it is disabled.**
With a model loaded here the only press the chrome has is Stop, so nothing the
segments could offer would be sent; a control that cannot act is disabled, and one
that is disabled has to show the truth. The strategy lit is the run's own
(`shownPlacement`), and the plan banner above the picture reads that same
strategy, so the two cannot disagree about what is on screen. The stored
`ui.placement` is untouched: it was the choice before the run and it is the
choice again the moment the run stops. It used to be reset to whatever was
running on every poll, which meant a different next launch could not be planned
at all while anything was loaded; that was replaced with a control that ignored
the run — a page drawing `Pipeline` over a live `Single` — and this is the
middle: the run while it lasts, the saved choice when it ends. A run entirely on
other machines never reaches this control: it is the strip's to report and the
arrow's list to stop,
and the chrome here plans the next launch over the machines it leaves alone —
two machines running Tensor elsewhere and this one idle is still this one's
Single to choose.

**The selected machine is where the run starts.** The engine's coordinator owns
layer 0 and answers the requests, so leading is not a label on the picture: it is
the machine the placement is delivered to. Selecting a ring is already how the
column beside the picture is filled, so it is already the answer to "which
machine am I dealing with" when Launch is pressed — there is no second control
for it. Choosing another machine moves layer 0 to it, puts this machine in its
worker list and sends the whole placement to that machine's supervisor over
`POST /cluster/launch`; two words beside the Launch button say `on Mac mini`, and
the plan's meta line says `pipeline across 2 machines · led by Mac mini`, because
the banner is the plan this console would send. That body names each machine by
**the address the supervisor last reached it at** — discovery asked it and got an
answer, and that answer is the address every request to it goes to. A name can
resolve onto an address that reaches nobody: both of these Macs own
`192.168.139.3`, their own macOS bridges, and the second machine's `MacBook-Pro`
name answers with it as readily as with the address the wire uses.

## Whose settings a run uses

**A launch body carries the split and nothing else.** The press sends `modelId`
plus what `placementBody` builds — the role, the layers, the
`listen`/`coordinator`/`transport` of the group, `tensorParallel`, `tpWorkers` for
the leader, and this run's `ssdStreaming` — and `start_workers` forwards each
worker that short list plus the run id and the entry it was planned from (below).
No engine setting is in it. Every machine builds its own engine command line in
its own `launch()` — the model's settings out of **its own** `models.ini` entry
for that id, which the registry keeps the same on every machine, then this
machine's Engine settings last, "so a model that names the same flag is
overruled by the machine", both written by the engine adapter's
`engine_command_line` (`supervisor/engine_ds4.c`) — and logs the whole of it as
`launch: the engine is given: …`.

**Engine settings stick with the machine that owns them.** The KV cache family,
the machine's idle TTL and the machine's sampling ask are this machine's, read
from its own `engine.ini` on every launch it serves (single or coordinator), and
never inherited from another machine. Because only the single host or the run's
coordinator opens the KV checkpoint store (`ds4-server --role worker` and
`--co-prefill-serve` return before opening it, and `ds4` CLI workers take no KV
flags), `engine_command_line` leaves the `kv_*` flags home on workers and
co-prefill helpers and logs that only the coordinator keeps checkpoints.

**The leader decides two things about the others.** The run's streaming choice
travels — `start_workers` puts `ssdStreaming` in every worker body and
`engine_command_line` lets it win over the model's saved value in both
directions, because half a cluster streaming is not streaming. And a pipeline
worker is given only the drafters its stage runs: `engine_command_line` drops
`spec_prefill*` for any role that is not the coordinator, and `mtp*` and
`dspark` too unless the family drafts on its stages (below), and
logs `worker: the speculative settings stay on the coordinator` (with DFlash on,
`worker: speculative prefill, MTP and DSpark stay on the coordinator; DFlash runs
on every stage`), because a worker
scores nothing, and it is the machine with the least memory in
the cluster. A tensor worker is the exception for `mtp*` and `dspark`: it holds
half of every layer, so the target's own drafting runs on both ranks in step, and
only speculative prefill stays home (`worker: speculative prefill stays on the
coordinator; MTP and DSpark run on both ranks`). A pipeline stage does take the
DFlash drafter, with the file it names: the
coordinator drafts the block, every stage runs it as a span with its own state
saved and hands back the rows the drafter reads from its layers, and the stage
with the head picks what is kept and rolls itself back before it answers, so a
block costs the pipeline one hand-off instead of one per token. The engine
refuses the drafter on a stage that cannot hold it (`a pipeline stage takes the
drafter with the head on this machine, and from layer 0 with the embedding`)
and that stage decodes without it. Muse Spark holds the drafter on every
stage (`spec.dflash_every_stage`), so on a route of more than one remote stage
each stage between the coordinator and the head adds its own captures to the
head's answer as it passes back (`dist_relay_merge_captures`) and the
coordinator gets every target layer's rows in one answer. A GLM stage between
them loads no drafter, so a GLM route of more than one remote stage takes plain
steps. A DeepSeek V4 pipeline takes DSpark (`--dspark`) and a DeepSeek V4.1
pipeline takes DFly2 (`--dflash`), with the drafter
file on the head stage alone: every stage gets the flag and verifies the
block's rows on its own layers, the head stage holds the drafter, judges and
drafts the next block (`worker: speculative prefill stays on the coordinator;
DSpark runs on every stage, its file on the head` for V4, and `--dflash` with
the file on the head for V4.1), and a machine whose stage
is not the head needs no copy of the file. `--tp-workers` goes to the leader
alone for the same kind of reason: a worker is asked to know a world it can only
learn from the leader's hello.

**The registry is the cluster's, and the weights are each machine's.** Every
model entry and every blend in `models.ini` is shared: an entry saved, written by
a download or removed on one machine is the same entry on every machine that
answers. They used to be each machine's own, and they drifted: `deepseek-32k`
carried `specPrefill` and `temperature 1.0` on this machine, `specPrefill` and
no temperature on the Studio, and neither on the mini — so a pipeline of that id
started two machines with a drafter and one without, because every machine
builds its engine line out of its own entry. The GGUFs are not shared. An entry
whose weights are not on this disk is still this machine's entry — listed,
edited, saved — and its row says where they are (`on Mac Studio`); the leader of
a run sends the weights to a machine that lacks them, which is the transfer it
always made. **The leader is a machine that holds them.** Each machine says which
weights it holds and what their headers say (`/registry/here`), so a model held
only on the Studio is planned from the MacBook against the Studio's measurement
and launched there: the Studio leads, whichever machine is selected, and its ring
is the blue one (`docs/CONSOLE.md`).

Four settings in an entry are about the machine, not the model, and stay with
the machine: `threads`, `warm_weights`, `ssd_streaming_cache_experts` and
`ssd_streaming_full_layers`. An expert cache sized to the Studio's memory is the
wrong size on the mini, and a thread count is a count of this machine's cores.
They are written into each machine's own copy of the entry and never sent; a
copy arriving from another machine keeps the four this machine had. Placement
(`role`, `layers`, `listen`, `coordinator`, `transport`, `tensor_parallel`) is a
launch's and is never sent either.

**The newest write wins, entry by entry.** Every entry carries `rev =
<ms>-<nodeId>`: the time it was last written by a person — a save, a blend, a
download that made it — and the machine that wrote it. Each supervisor puts a
digest of what it shares in its `/supervisor` answer as `registry`; when a peer's
digest is not the one this machine last merged from it, this machine asks for the
peer's `GET /registry/sync` and takes every entry whose `rev` is newer than its
own. The clock is ordered by the time and then by the node id, so two machines
never disagree about which of two writes was the later one. A defaults pass that
fills in a draft model this machine's folder happens to hold is not a person's
write and does not move the `rev`: what this machine found on its own disk is
not news for the others. A removal is a write like any other: `DELETE
/models/<id>` leaves a tombstone with its own `rev` in `models-removed.ini`, so a
machine that was off when the row went cannot bring it back by answering with
its old copy. Deleting the files with it (`?file=`) is this machine's alone — a
row removed here takes the row everywhere and the weights nowhere else.

**Two entries written before the registry was shared are a question, not a
winner.** An entry with no `rev` reads as `0-<this machine>`, and two of those
with one id and different settings are a conflict: neither is the later one,
because nobody wrote either since the machines started agreeing. Neither is
taken. The Models screen names each one with what differs and each machine's
value, and keeping one version is a write — it gets a fresh `rev` and goes to
every machine as any save would (`POST /registry/keep {"id","nodeId"}`). An
entry no other machine holds is not a conflict; it is copied as it stands, with
the `rev` of the machine it came from.

**A blend's machines are names every machine can read.** `this machine` means
whoever's registry it is in, so a blend copied to the Studio as written would
name the Studio. A blend is sent with `this machine` replaced by the sender's node
id, and the receiving machine draws that node id as the machine's own name.

**A launch carries the entry it was planned from.** Syncing is a poll, and a
setting saved a second before Launch is pressed may not have reached every
machine yet. `start_workers` puts the leader's shared copy of the entry in each
worker's body as `entry`, and the worker takes it by the same rule before it
builds its line: newer wins, older is ignored, and a conflict is left for the
operator. A worker whose entry is there and whose weights are not answers
`404` — `<file> is not on this machine` — which is what sends the leader into
the transfer; the `409` it used to answer was read as `that machine did not
start it`, and with every entry everywhere it would have been every machine's
answer.

**Sampling is a client's ask, so it follows the page.** The engine has no flag for
temperature, top_p, top_k or min_p; `samplingAsk` reads the model's numbers, falls
back to the machine's Engine settings, and puts them in the request. The machine
whose console sends the request is the machine whose settings apply — a chat typed
on the mini at a model served by the Studio is asked with the mini's numbers. A
model's own numbers beat the machine's on every request for that model, and a
model's idle TTL beats the machine's on every machine that holds it.

**A blend saves three lines, and re-derives the rest.** `POST /blends` writes
`blend` (the model id), `mode` and `machines` — nothing else. Launching a blend
launches that model id, so the settings are whatever the entry says at that
moment — one entry, the same on every machine; `syncBlendFromPayload` re-reads
the entry every poll and moves the strategy control to the mode the entry holds
now, so a blend rewritten underneath
an open page is honoured as it stands and a blend whose model has gone has no
launch to offer. A blend is a deployment — the model, the way it is spread, and
the machines — and the settings belong to the model entry, which is where the
Models screen already edits them.

## Which machines take part

Every machine that answered takes part until somebody says otherwise — that is
the default, and for a cluster of two it is the only sensible one. What a press
on a ring (or on a row in the list past sixteen machines) does follows the
strategy. On **Pipeline** and **Tensor** a **tap** takes the machine in or out of
the plan, and a **hold** — or a right-click where there is a mouse — makes it lead,
putting it back in first if it was out, because a machine cannot lead a plan it
is not part of. On **Single** a tap runs the model on that machine, and a hold
takes it in or out. On **Co-Prefill** a tap picks the main machine and then its
helper, and a tap on either swaps them. Taking the last one out puts every
machine back in.

Two marks say who is who, because a plan has two kinds of machine in it and one
ring cannot say both. The **dashed blue circle** is the machine that leads — where
the placement is delivered and where layer 0 lives. The **dotted amber circle** is
a machine the chosen strategy will actually use without leading, and it is on
every one of them, not only after machines have been left out: every machine is in
the plan until somebody says otherwise, so that mark is what says which ones are.
On **Single** there are none, because Single uses one machine — the leader — and
the others' own line already says they stay idle. In the list past sixteen
machines the same two states are the rows' leading edge — amber for takes part,
accent for leads. These are the **plan's** marks; while a run is on screen the
blue ring is the run's leader and the green membership ring is "serving now", as
the run section above says.

A machine that is out keeps its ring, goes hollow and grey, and says
`left out` under it (and one the plan does not need says `not used`); the detail column says the same with the way back,
in the strategy's own press (`Tap to bring it back` on a split, `Hold to bring it back` on Single). Its links dim, because a link to a
machine that is not in the plan is not carrying anything. The plan's meta line
counts both numbers — `tensor across 3 of 4 machines` — and a line under it names
what was left out, because "across 3 machines" over a four-machine cluster reads
as a cluster that lost one.

This is what makes a mixed cluster usable. What a rank holds is not the resident
bytes over the machines: the engine maps a tensor world by the layer — every
dense, attention and router tensor in full on every rank, and only the routed
experts split — so the share is the dense weights once plus the experts divided
by the machines (`weights_model_map_sharded_spans` in ds4.c, and the registry
carries the experts' own bytes beside the resident ones). A dense model splits
everything, and the arithmetic is the plain one: three 128 GiB machines and one
24 GiB machine cannot run a 90 GiB model as four-way tensor — every rank holds
a shard of every layer, so each would need 22.5 GiB and the small one can hold
about 19 — but the same model as *three*-way tensor is 30 GiB a machine and
every one of them fits. A MoE model's share is bigger than that division, by the
dense weights the plan had already handed away, and a split that counted them as
handed away sold every machine short. Taking the small machine out of the plan
is how that is said, and it is a choice on the screen rather than something the
launch decides quietly.

What is *not* choosable is the order: the leader owns layer 0, and the rest follow
in the order whose handoffs are fastest. A pipeline's activations cross every
handoff in turn and the answer comes back the same way, relayed stage by stage to
the leader — the engine's route ends `RETURN_UPSTREAM`, and nothing crosses from
the last stage to the first — so the order of the stages *is* the route, and the
green lines on the picture are that route. Room ascending alone sent a Studio's
first stage to a 24 GiB mini over 1 Gb/s while a 4.3 Gb/s wire to the MacBook Pro
sat idle on the picture (2026-10-07).

An order is judged on, in turn: whether it splits at all; how many handoffs have
no measured link (each is a refusal); whether every stage is sized to its machine
rather than the shares by cap the plan warns about; how many handoffs have no rate;
and the sum over the handoffs of one over each link's rate — the time a bit takes
to cross them all, where the slowest link counts most and every hop counts. The
rate is the one the link's label shows, the slower of the two interfaces that
carry it. The round trip is not judged: the probe's figure moves from poll to
poll, and a plan that reshuffled its stages every two seconds is a plan nobody can
launch. Where the links say nothing — no rates, or one rate everywhere — the order
is room ascending, so the machine with the most memory takes the output slice and
the head that comes with it, which is what makes the tail fit. Every order of up
to seven workers is tried; past that the route is built greedily, fastest next hop
first, and kept only if it beats room ascending. Ordering stages by hand would be
a different feature, and the picture would have to draw the reader's order rather
than the one the plan actually sends.

What a stage takes is not choosable either, and it is not what the lead machine
can hold: every machine in the plan takes an even share of the layers that
remain, capped at what it can hold, and the last one takes what is left — a
remainder beyond its cap comes back to the machines before it, up to their caps,
so every stage fits the machine that holds it. The first version filled the lead
with everything it could hold and handed the rest on, which degenerated to 44/1
whenever the lead was the smallest machine — and the lead is the machine somebody
pressed Launch on, so that is most of the time. The second split evenly and let
the last machine keep a remainder it could not hold: 21/22 with the small machine
handed 82.5 GiB against its 20, warned about in amber and sent anyway
(2026-10-05). A split
that hands the tail to the roomiest machine gives a 45-layer model over a laptop,
a mini and a Studio 10/17/18, not 44/1/1; and when the tail cannot hold its even
remainder the spare room before it takes the excess, not a warning. When no
sizing covers the model — the caps together hold fewer layers than it has — the
shares follow the caps, every machine a part of the model in proportion to what
it can hold and at least one layer, and the estimate warns, because the caps are
the same estimate the warning is made of, and an estimate refuses nothing.
That fallback used to be an even split, which put the whole shortfall on the
machine with the least room: a V4.1 split over a MacBook Pro, a Studio and a
24 GiB mini handed the mini 14 tail layers, "about 186 GiB against 20 GiB" (2026-10-07). The
sentence above the shortfall says which kind of split it is — `each stage sized
to what its machine can hold` only when that is true, `in proportion to what
each machine can hold` when the line under it names machines it calls short.

A selected machine that is not answering is a **measured absence and an error**,
not arithmetic: it keeps its ring, the plan says so, and the press is refused
rather than quietly starting the run on this machine.

A model whose file is not its weights says so in both figures: a qwen4 file
carries its n-gram tables in a disk-only region at the end, so the banner reads
`93.2 GiB resident · 189 GiB on disk`, and the chrome's own one-figure chip
shows the resident size, because that is what decides whether it runs. The
arithmetic under it counts the resident bytes; the file size printed alone read
as a contradiction next to a warning about 174 GiB (2026-09-22).

The plan itself is the block between the panel's head and the picture — above the
machines it is about, because a plan read after the picture is a caption for a
decision already made. The rules it draws:

- **Arithmetic that cannot work turns the button off.** A whole model or a
  tensor share that is larger than the machine it would run on is counted here,
  and the press is refused: the button is off, so an operator cannot spend
  fifteen minutes finding out what the page already knew. The numbers are the
  plan's own, already on screen in this banner and repeated nowhere else — the
  button's tooltip says which count stopped it, because that is what a disabled
  control owes a reader. What is counted is the machine's *ceiling* for weights
  and the model's *resident* bytes — never the memory free right now and never
  the file on disk, both of which have refused launches the engine performs
  (`ds4/docs/QWEN38_FLASH_NEXT.md`). A machine that reports no memory is not judged,
  which is the difference between arithmetic and a guess. A stage is priced as
  what the engine maps for it (`weights_model_map_spans`): the token embedding
  on the stage that starts at layer 0, its own layers, and the output head on
  the stage that ends the model — each measured from the file's tensor directory
  (`layerBytes`, `embedBytes`, `headBytes` on `/models`), because a V4 Flash
  file whose last layers carry Q4K experts is heavier at the tail than at the
  front. A file whose layers were not measured is priced by the old estimate:
  the average layer, the tail at 1.7 times it and one more for the head — the
  figure that V4 Flash file's five-layer tail came to, and one that priced a
  V4.1 tail 70% over what it holds (2026-10-07). A stage's cache is the
  engine's own arithmetic, each family's term for term, from the shapes the
  file's header names (`shape` on `/models`): GLM-5.3 Flash's attention layers
  alone, the full GLM-5.3's every layer and its indexer's keys, V4's raw window
  and its compressed rows, Qwen3.8's full-attention layers, and a V4 or
  Qwen3.8 stage at the whole model's, as the engine admits it (only GLM sizes
  a stage by its own layers) — the old law, which
  stays for a file whose header names none, priced GLM-5.3 Flash's at about
  18 GiB where the engine planned 2.92 (2026-10-27). A stage, a single machine and a tensor
  rank are each sized for one session, its cache and its buffers as the
  engine's admission counts them; batched sessions past it refuse nothing --
  the plan counts how many fit beside it on every machine and the launch makes
  that many. Each stage also carries the files its command line maps, the vision
  encoder with its image cache and the drafter, as the engine's companions.
  The buffers beside the cache are the engine's arithmetic too, each family's
  from the shape its header names (on 2026-10-27, GLM-5.3 Flash's came to 5.93 GiB
  at 262,144 tokens where the old 8 KiB-a-token law said 2.00); a file whose
  header names none keeps the law. An estimate never refuses and a fact always
  does: the engine's plan is itself an estimate of what it maps (a further V4
  session measured 6.43 GiB against its plan's 4.36, 2026-10-27), so a stage the plan calls
  short is warned about —
  while a machine that cannot hold even
  one layer of this model, or a plan holding more machines than the model has
  layers, is a fact the button is off over, named in the plan that sizes the
  split.

- **A tensor world is the machines in the plan, and eight is the most.** The
  engine makes worlds of two to eight machines and refuses the ninth ("invalid
  --tp-workers 9 (expected 2..8)"), so a plan that big is refused here, where
  the reader is counting machines, rather than sent to die. The leader names
  the world: it counts its workers from the number, every worker adopts the
  number from the leader's hello, and the engine's own default is a world of
  two however many machines the plan named — so a plan of three says three,
  or the third machine waits forever for a world that already has everyone
  it expected.
  Each HY4 tensor rank holds one link slab and one zero row for the process
  across sessions. Its graph and exchange workspace are separate. Single,
  Tensor, and Pipeline stages reuse their prefill workspace for later sessions
  (while Co-Prefill helpers keep a single session), and share the process's
  expert scratch and one half-precision activation buffer across ordinary and
  head matmuls.
  When prefill can use a padded matmul tail, its float input, float output,
  and half input remain allocated beside that buffer. The input and output
  each use the widest eligible projection in the slice, even if they occur
  in different layers or shorter prompts.
- **A model set to stream is priced by what it keeps resident.**
  Pipeline uses the same costs to choose its cuts and draw the memory bar:
  non-streamed weights, the expert cache and session memory for each selected
  layer slice. Companion files and their buffers count only where the engine
  loads them; the HY4 Co-Prefill leader keeps the encoder and drafter, not the
  helper, and streamed HY4 does not load the drafter.
  In a resident DFly2 Pipeline, every stage keeps the drafter file and
  per-session verifier buffers; only the output stage proposes tokens.
  Routed layers that cannot use the dynamic cache's slot stay mapped and still
  cost memory. HY4 uses the largest page-rounded slot in the slice; the other
  families use the most common size. HY4 keeps either the cache with its
  address and prefill metadata or one expert's mapped triplet and exact
  partial row for direct reads. The plan charges the larger peak, not both,
  and no resident expert tile scratch on a streamed stage.
  The opt-in HY4 per-row comparison instead holds only one packed row of
  selected experts and does not use the cache budget.
  GLM's explicitly requested resident layers are the first contiguous
  eligible run in the slice, excluding the draft. A
  slot-count budget adds that run separately; a byte budget reserves room for
  it within the total. Metal caps a requested byte budget using the recommended
  working set and the whole graph's memory, before converting it to slots.
  A slot count is limited by the cacheable experts in the slice instead.
  Already mapped layers are not charged twice. Without expert sizes, the plan
  counts the modeled weights without assuming savings from streaming. The
  engine makes the final admission decision.
- **Streaming is a switch in a row of its own, and it never moves.** It is a flag
  over the next launch, not a setting on the model — the model's own switch
  (`docs/CONSOLE.md`) is where it starts, and choosing another model goes back to
  that model's answer. The row is the control: `SSD streaming` and its state on
  the left, the switch on the right, in the same place whether it is on or off.
  It was a button drawn under the count when the model did not fit and a sentence
  when it did, so the control moved with the message and the message moved with
  the state — the one thing on this screen an operator changes was the one thing
  that would not sit still. The row spans the block for the same reason: sized to
  its own message, the switch sat at the end of *that* and slid left and right as
  the message came and went, which is the same movement in a smaller font. The block above the row is what the plan has to say,
  and the switch changes it without moving: with the switch off and the model not
  fitting, that is the count; with it on, the count is not drawn (the fit is the
  engine's in that mode) and what is left is the split's own figures. **The row is
  drawn where the plan needs it** — the count above it says the model does not fit —
  or where this run has been given a choice of its own, so that the choice can be
  undone. **A model that streams as its own setting gets no row**: the plan has
  nothing to decide, because it is how the model runs, and the place to change that
  is the model's own settings (`docs/CONSOLE.md`). A model that fits and does not
  stream gets no row either — drawn for every streamable model it meant nothing, and
  an operator reading it as advice could not tell a switch with nothing to do from
  the one thing that makes a model too big for this machine run on it. Where it is
  drawn, its presence is the recommendation and its own tip says what the flag does.
  Pressing the switch writes nothing: it is a field on the launch body, like the
  strategy, and the supervisor passes it to every machine of the split, where it
  wins over what each one's registry holds — on and off both, or a run could
  neither stream a model that doesn't carry it nor stop streaming one that does.
  A family the engine refuses the flag for gets no row at all.
- **Every family runs every strategy, so none is refused for its family.**
  Qwen3.8 refused tensor parallelism once, and the page refused the strategy in
  the engine's sentence; the engine now runs it, each rank mapping its share of
  the experts, and the page sizes a Qwen3.8
  tensor plan as it sizes any other — the dense weights once and the experts
  shared, refused only when a machine cannot hold its share. A refusal the
  engine has stopped saying is a plan arguing with the program: the button
  stayed off over a launch that would have run. What a family gives up on a
  split is a switch the supervisor leaves home, and the plan says so (below).
- **The full GLM-5.3 splits only where a layer chooses its own index.** It
  chooses its attention index on layers 0-2 and every fourth layer from 6, and
  each layer between reuses the last one's, so a stage that starts between
  them has no index to reuse. One that began at layer 60 failed its first
  prompt as "GLM layer-slice evaluation failed at pos 0"; the engine now
  refuses it at load ("a GLM stage cannot start at layer 60: it reuses the
  attention index chosen at layer 58, on the stage before"). The `glm-dsa`
  rule carries those layers as its cuts and the split is dealt over them the
  way V4.1's is; the plan says once that the model splits only at layers 1, 2
  and every fourth layer from 6. Flash (`glm5-next`) has no such rule.
- **V4.1 splits only where its caches are owned.** Its attention layers share
  compressed caches (layer 2 writes the one layers 2-7 read, 8 for 8-13, 14 for
  14-19, 20 for 20-39), so the engine runs a stage only from layer 1, 2, 8, 14
  or 20 — "V4.1 pipeline stages begin and end at layers 1, 2, 8, 14 or 20,
  where the attention caches are owned". The family's rule carries those cuts
  and the split is dealt over them alone (`sliceSplitAtCuts`): every choice of
  cuts is tried, the one kept fits every machine with the most room left on
  the fullest, and when none fits the least overloaded stands and the estimate
  warns. The plan says once that the model splits only at those layers, since
  the stages can look lopsided — 14 / 26 over a MacBook Pro and a Studio — and
  more machines than six is refused. A stage holds its layers resident ("V4.1
  pipeline stages hold their layers resident; SSD streaming is single-host"), so
  a V4.1 split is sized resident, draws no streaming switch, is launched with
  `ssdStreaming: false`, and the supervisor leaves `--ssd-streaming` home on
  every stage. The image input rides on the coordinator, the stage from layer 0
  that embeds: the supervisor hands it `--vision` and leaves the flag home on
  every later stage ("a V4.1 pipeline stage never embeds: the run's coordinator
  takes the vision encoder").
- **A V4.1 stage is sized the way the engine admits it.** The engine admits a
  stage when its mapped spans, its graph's own buffers, its narrow E4M3 weight
  copies, any DFly2 Q4 draft/AC copies and verify/DFly2 session state, and 2 GiB
  of slack fit the machine's budget (`ds41_memory_admit`, capped by the memory
  guard ceiling); the buffers are mostly the prefill batch, which does not
  shrink with the slice, except the block mask, one column for a stage that ends before layer 20 and a
  column for every 8 positions of context from layer 20 on. The plan counts the same: the file's own layers, the embedding on the leader and the DFly2 tail stage, the
  head on the leader and the last stage (the engine binds it on the
  coordinator too), the DFly2 file and Q4 copies on the tail stage, per-session
  verify/DFly2 state on every stage, and a port of the engine's buffer arithmetic
  (`ds41GraphBytes`, checked to the byte against 168 contexts and slices the
  engine printed for itself, both sides of layer 20 among them, `ds4/tests/deepseek41_graph_bytes.c`),
  checking both the machine's memory guard ceiling and V4.1's own wired/working-set
  budget on every stage for one session and for batched `sessionsFit`. The general
  law the other families are sized by priced a V4.1 stage some 6 GiB short, and
  the plan said "fits" over a launch the engine refused (2026-10-09). Because that count is the engine's own, a V4.1
  split that does not fit under any leader is a fact and turns the button off,
  in the engine's figures: "Pipeline needs 114 GiB on this machine for its 14
  layers. This machine can hold 112 GiB."
- **The split leads from wherever it fits.** The leader owns layer 0, so who
  leads moves every cut, and nobody should have to know that to launch. The
  chosen machine — the one selected on the picture, or this machine — leads
  when its split fits; when it does not and another machine's would, that one
  leads instead, this machine first and then the plan's roomiest, on the rings,
  in the plan and in the launch (`fittingLeader`). A V4.1 run pressed from a
  Mac Studio's console led from the Studio, which keeps layers 0-19 — V4.1 cuts
  no later than 20 — and handed a 128 GB MacBook Pro layers 20-39 it could not
  hold; the MacBook's engine refused it twice, while the same two machines run
  with the MacBook leading (14 / 26). A pipeline only; a blend's leader is the
  one its entry names.
- **A Qwen3.8 split keeps the family's own drafter.** A tensor run runs it
  on every rank, the predictor split like the trunk and the cycle mirrored;
  a pipeline runs it on every stage, the stage with the head drafting and
  judging and the others saving their state over the verify. So `--mtp`
  goes to the leader and the workers alike and the plan says nothing about
  it. (It used to stay home while the engine refused it — "native MTP needs
  the whole model on one host; pipeline stages cannot run it" — and the
  plan said `Runs without MTP`; neither sentence is said any more.)
  The image input goes to every rank of a tensor run, each of which embeds
  the same prompt, and to a pipeline's coordinator, the stage from layer 0;
  a later stage never embeds, and the engine refuses `--vision` there
  ("Qwen3.8 image input rides on the pipeline's coordinator (the stage from
  layer 0); a later stage never embeds and takes no vision encoder"), so the
  supervisor leaves it home on that stage and the plan says nothing. A
  tensor run takes the machine's batched sessions as every family's does,
  and the engine decodes them in its native batch, each layer's FFN gate
  carrying every session's row.
- **A plan that will not run does not also say what it would have done.** The
  sentence describing a strategy is drawn only where there is a plan to describe:
  `Runs the full model on MacBook Pro. The other machines sit idle.` under
  `Single needs 152 GiB of weights. This machine can hold 122 GiB.` is one screen
  arguing with itself, and the reader has to decide which of the two to believe.
  The count is the whole of what a refused plan says; the way out — the streaming
  switch in the row above it — is the other half, and it is a control rather than
  a sentence. Pipeline and Tensor have always guarded their own descriptions this
  way; Single did not, and a machine that had just been told the model does not fit
  was told in the next line that it runs there.
- **And where the plan is offering streaming, the count says what will run it.**
  `Single needs 152 GiB of weights. This machine can hold 122 GiB. Turn on SSD
  streaming to run it from disk.` — the reason, the machine, and the way out, in the
  block that holds the numbers. The switch is one row under the sentence, and an
  operator who has just been told the model does not fit should not have to work out
  from a control labelled `Off` that turning it on is the answer. The clause is
  drawn exactly where the switch is: a family the engine will not stream gets
  neither, and with streaming already on there is no refusal left for it to end.
  A failover that cannot hold the file says the count without this clause.
  There is no switch on a run that has already ended.
- **With one machine, only Single is offered.** Pipeline and Tensor are ways of
  spreading a model across machines; with one machine there is nothing to spread,
  so the two segments are hidden and Single is what is left — the plan, the
  banner, the card and the launch body are the single-machine ones. Nothing is
  explained on screen for it: the page used to warn that Pipeline "behaves like
  Single" and then refuse it, with the tail-rate estimate for a split that was
  never going to happen, which left the reader asking why Single ran the model and
  Pipeline did not. Hiding the press says it without the sentence, and it is the
  same rule as any other control that cannot act. The two come back the moment a
  second machine appears, because the control is read from the cluster on every
  repaint; it used to be re-read only when somebody moved it, so a machine joining
  left them hidden until the page was reloaded. A single-stage plan is also no
  longer charged the tail rate anywhere (the estimate for a remainder after
  another stage), because with one stage there is no remainder.
- **A link that is not there is drawn broken.** The line stops short of the
  middle, two strokes lean across the gap, and it resumes — `--//--`, the mark a
  schematic uses for a wire that was cut and one everybody reads without the key.
  The first attempt jogged the line *along* itself instead, which reads as a bump
  in a wire that is still whole. The key draws the same two strokes in the same
  colour; a dashed red line alone means "not working" only to somebody who has
  learned this page's convention.
- **A measured absence is an error.** A pair of machines with no link between
  them, where the strategy needs one, is a fact about the cluster and not a
  prediction, and the plan says so. This one does *not* turn the button off: a
  pair nobody has measured yet may be joined perfectly well — the engine is the
  authority on its own transport — so the plan carries the warning and the press
  is still allowed.

Launch stays in the header, where it is on every screen; the banner reports and
does not act, so one action has one button.

## More machines than the map can show

A ring per machine stops being a picture somewhere around sixteen of them, so
past `TOPO_MAP_MAX` the map is not drawn and the machines are listed **in its
place** — same panel, same position, `#topo-state` with a row per machine
instead of an SVG. The rows carry what the rings carry: the name, the chip, the
memory free, the plan's word for that machine, and the colour it has everywhere
else. A row selects exactly as a ring does, so the detail column beside the list
and the launch that follows the selection behave the same at any machine count.

This list is the only list of machines in the product. There used to be a second
one in the context column, behind a button, and a list that has to be asked for
is not a description of a cluster — it is a place the description might be. The
summary above the rows says what it is standing in for: how many machines, how
many links answered, and how much memory they hold between them.
