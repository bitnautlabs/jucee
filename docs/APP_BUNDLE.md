# The app bundle

The contract between the launcher and the supervisor: what is in `Jucee.app`,
what argv the launcher runs, which line of output it waits for, and which
programs it may adopt. `launcher/scripts/test-launch-contract.swift` asserts
every clause here, so a change to one without the other fails `make -C launcher
test`.

## The bundle

`make -C launcher app` assembles exactly this:

The engine is the in-tree `ds4/` directory of this repository. Override
`DS4_ENGINE=/path/to/engine` to package a different checkout (for example a
worktree at another commit for an A/B bundle). The macOS bundle contains the
Metal engine and its shaders, not model weights. This is
a build-time choice; an installed app changes engines only when a newly
built bundle is installed.

By default, the bundle's version is the engine's commit (`CFBundleShortVersionString`,
and the supervisor's own build string), so a local copy on any disk can be named
without opening it. A checkout with tracked changes carries a `+` after the
commit in both places: the app and the server it runs have to name one
build, or an update that installed a dirty build reads as one that did not.
Tagged release builds pass `APP_VERSION=<tag>` so `CFBundleShortVersionString`
carries the release tag (for example `v0.1.0`), while `JuceeBuildCommit` in
`Info.plist` always keeps the commit stamp (`<engine>[+][-<app>]`) that
`LaunchContract.bundleBuildCommit` reads when matching the running supervisor.

The Chat terminal prefers an existing `omp` on the app's `PATH` or in the
usual user and Homebrew binary directories. That executable opens the selected
folder with its normal profile, including its own settings, sign-ins,
extensions and session history. OMP manages that installation and profile.
With no executable found, Jucee runs its bundled OMP with session data under
`~/.jucee/omp` and the Jucee provider extension inside the bundle.

```
Jucee.app/Contents/
  Info.plist                    CFBundleIdentifier com.jucee.launcher;
                                NSAllowsLocalNetworking, for the console
                                window (launcher/README.md)
  MacOS/Jucee                   the launcher (Swift)
  embedded.provisionprofile     only in a build signed with the iCloud
                                entitlement (PROVISION_PROFILE, TEAM_ID;
                                launcher/README.md)
  Resources/
    supervisor/jucee-supervisor the control plane (C, built in this repository)
    ds4-server                  the engine (built in the engine checkout)
    ds4                         the engine's other program — tensor-parallel
                                workers are started with it, because the
                                server refuses that role ("--role worker is a
                                serving mode; start tensor-parallel workers
                                with ./ds4")
    omp/omp                     the pinned upstream OMP v19.0.1 Apple Silicon
                                executable; the launcher runs it in the
                                Chat tab's native pseudo-terminal
    metal/                      the engine's shader sources
    console/                    index.html, styles.css, app.js; the wizard's mark,
                                picture and its WOFF2 typeface (Fredoka) with its license;
                                the bouncing mascot every wait shows (jucee-bounce.svg)
    bench/                      the benchmark's question sets (data/*.jsonl,
                                sets.tsv), the text its prompts are cut from
                                (corpus.txt) and where both came from
                                (ATTRIBUTION.md); the supervisor finds it
                                beside console/, and bench/make-data.py in
                                the repository makes it again
    ds4-gguf-join               the native C split GGUF joiner; download_model.sh
                                runs it directly with no Python dependency
    download_model.sh           the catalogue and the fetcher; run from
                                here it links no model beside itself, since
                                a file added to the bundle breaks its seal
    gguf-tools/                 optional Python tools beside the fetcher
                                (fallback gguf_join_split.py and validators
                                when Python 3 is installed); the fetcher
                                keeps Python from writing bytecode into the
                                sealed bundle
    installer/                  jucee-install-update.sh (the update path) and
                                jucee-thunderbolt-setup.sh (below)
    licenses/                   LICENSE (Apache 2.0), NOTICE, ds4-LICENSE,
                                IRIS-LICENSE, OMP-LICENSE, SwiftTerm-LICENSE,
                                OFL-Fredoka.txt, CPython-PSF-LICENSE, and
                                THIRD_PARTY_NOTICES.md:
                                the terms the app's code and assets ship under
    app/Jucee.app.zip           a zip of this app, for another machine
    jucee.png, jucee-outline.png, AppIcon.icns
```

Two of those exist for the app update, and the launcher passes both to the
supervisor:

- `Resources/app/Jucee.app.zip` is what this machine **hands out** to a machine
  that is behind (`GET /app/bundle`). The archive's top level is `Jucee.app`, so
  it is unpacked into the directory that *holds* the bundle — `--install-root`,
  which is `/Applications` for an app that was dragged there.
- A machine that has no zip of its own (it was updated by another one, so its
  app came from a download) serves the zip it downloaded instead.

## The launch argv

The launcher runs `Resources/supervisor/jucee-supervisor` with:

```
--supervise --allow-control --host 0.0.0.0 --cors
--models-dir <home>/Models
[--chdir <Resources>]                 only when Resources/metal holds the engine's .metal sources
[--dashboard-dir <Resources/console>] only when there is a Resources directory
[--downloader <Resources/download_model.sh>]
[--app-bundle <Resources/app/Jucee.app.zip>]  only when the zip exists
[--install-root <the directory holding the bundle>]  only for a real bundle
--port <the machine's port>            ~/.jucee/port (PortSetting; below, "The port")
```

**The port.** The machine's port is `~/.jucee/port`, one number, and the app
starts its supervisor on it (`PortSetting`). A new install's is 47291 (IANA lists
nothing on 47290-47299); a Mac installed before the default moved keeps 8000,
because the update installer waits for the new build's `/health` on the port the
old one ran on, and a build that came up elsewhere would read as dead and be put
back. So the app writes the file the first time it reads it -- 8000 when a
registry is already there -- and the installer reads it again when it installs,
so a port moved after the install was armed is the one it waits on. A cluster's
Macs move together from the Engine settings' Port (`POST /cluster/port`): the
machine asked checks the port on itself and every machine it sees -- free, and
nothing running -- and only then has each write its file and stop, itself last;
the app starts each again on the new port, Bonjour says where it is, and the page
follows. A port another program listens on, at any address, is taken: the
supervisor binds with `SO_REUSEADDR` so that its own closed connections do not
hold off a restart, and with it macOS lets a program on `127.0.0.1:N` and the
supervisor on `0.0.0.0:N` both bind, with loopback reaching the other program --
this machine's own window and the app's wait for its health among it. So before it
binds, the supervisor tries the port without the option, and when that is refused
asks `lsof` whether a listener is the reason. A supervisor that cannot have its
port says who holds it (`ds4-server: port N is taken by NAME (pid P)`), the menu
says it in those words, and `Change Port…` writes another one and starts on it.

`--host 0.0.0.0` rather than loopback, because a cluster is the point: another
machine has to be able to open this console. That is also why `--allow-control`
is there. A machine in no cluster is open to its network, which on a trusted LAN
is the trade; a machine in a cluster answers another machine only with a proof --
its signature, or the cluster's API key a browser logs in with (docs/CLUSTER.md,
SECURITY.md).

`--chdir` is not decoration: the engine loads `metal/*.metal` relative to its
working directory, and the launcher's own working directory is the home
directory. Without it the child dies with `Metal source ... not found`. The
launcher knows the sources by their extension, not by one file's name: it named
`metal/flash_attn.metal` until the shared GPU layer renamed that file.

## The console line

The launcher reads the supervisor's **stderr**, one line at a time, and waits for
this one, bare (no timestamp, no prefix):

```
ds4-server: console http://<host>:<port>/  (<console dir>)
```

Everything else the supervisor prints is either its own log or the engine's
output. A line with a prefix is not the line — the engine's logger prefixes its
own lines with a timestamp, which is why the match is a prefix match on the bare
line and why the supervisor prints this one without its own timestamp.

Two related lines:

- `ds4-server: no console found` — the supervisor was given no console directory
  and could not find one. Worth recognizing so a mis-built bundle says why
  instead of only "crashed".
- Anything else the server says, for the menu's failure line, is read from the
  last line containing `ds4-server: `.

The wait is bounded: with no console line inside the launcher's patience, the
launcher stops waiting and opens the address it predicted from `--port` — which
is what an adopted server needs (nothing prints a console line at adoption).

## Adoption

Reopening the app must not start a second server on a port that is already
served. Before starting anything the launcher looks for a process holding the
port and adopts it if `ps` shows a command line that

- names `ds4-server` as a whole argument (any path), or
- ends with `supervisor/jucee-supervisor`, or with `supervisor/ds4-supervisor`,
  the name every build before the rename shipped it under.

The old name is still ours because the supervisor outlives the app: after an
update the process holding the port is the previous build's, under the name it
was built with. A launcher that knew only the new name would call it somebody
else's, refuse to start, and the installer would put the old app back. Adopted,
it reports a build that is not this bundle's, and is replaced (below). The
quit-time sweep of leftovers likewise stops a supervisor running from the old
path, which no longer exists in the bundle.

A substring match is not enough: `my-jucee-supervisor-old` is somebody else's
program. On adoption the launcher does not treat the server as its own child —
and only an explicit user launch (Finder, Spotlight, or Gatekeeper) opens a
window (the setup wizard on a fresh install, or the Console window afterwards);
login-item starts and `--background` relaunches stay silent in the menu bar,
leaving Open Console (the app's window) and Open in Browser (a tab) for when
they are asked.

## Updating: one owner, and a way back

A machine can bring another up to its build, and neither of them replaces a
running app.

1. **The supervisor stages.** It fetches the other machine's app over
   `/app/bundle`, writes it to `~/.jucee/updates/Jucee.app.zip`, and records a
   manifest beside it (`Jucee.app.json`) with the archive's SHA-256 and the folder
   it belongs in. It never writes to the applications folder. A staged build
   marks the machine busy, so the supervisor reads it from the disk each time it
   asks: once the manifest is gone, nothing is staged, and the log says so. A
   staged flag kept only in memory could outlive its files, and then every
   install that needed it would time out. The update loop keeps running after it stages a
   build, for the same reason.
2. **The app arms an agent.** When the launcher sees a staged manifest it copies
   the installer out of its own bundle to `~/.jucee/install-update.sh` — an agent
   must not run a file the install replaces. The LaunchAgent itself is written
   only when the app hands over, as it quits, so a crash leaves no agent to run at
   the next login. The menu says `update staged — it installs when nothing is
   loaded`. The manifest is read again before the app quits into the install:
   one that is gone disarms the update instead of quitting for nothing.
3. **The quit is the install.** As the app terminates it boots that agent, which
   waits for the app's pid to disappear and then: verifies the archive against the
   manifest's hash (and refuses anything else), refuses any link in the unpacked
   tree that points outside the bundle, checks it has an executable and that its
   seal verifies, moves the installed app aside *keeping it*, puts the new one in
   place, starts it and waits for its port to answer.

   **The app makes that quit itself once the machine is idle.** Nothing was
   quitting it: this is a menu bar item that stays up for days, so a staged build
   would wait for somebody to walk to the machine. Every three seconds the launcher asks its supervisor for
   `/instance` and hands over when its `installHeldBy` is null: the supervisor's
   one answer to whether anything holds the machine (a model loaded or exiting, an
   answer in flight, a transfer either way, a download, a benchmark), because
   installing quits the app, and quitting stops all of it. A supervisor that does
   not answer, or sends no `installHeldBy`, is not idle either — its state is
   unknown, and the installer needs it to come back up. An operator who does not want to wait
   still quits the app, and that quits and installs as it always did. The
   by-hand install of a DMG (`launcher/scripts/install-dmg.sh`) reads the same
   `installHeldBy` and holds the install while anything holds the machine,
   because it quits the same app; it waits out an answer in flight rather than
   refusing, since an answer ends by itself where a loaded model waits for
   somebody to stop it.

   **Nothing the app shows may stop that watch.** A node is a machine nobody is
   sitting at, and the update installer is what starts the app there. If a new
   build opened a modal window at launch (the Thunderbolt setup, say), the run
   loop would leave its default mode for as long as nobody answered, and a
   three-second watch running as a timer in that mode would never fire again:
   the staged build would sit, and the supervisor, holding it, would fetch
   nothing newer. So the app's own timers run in the common modes (`Watch.every`), which
   a modal window or an open menu does not stop, and the app opens no modal
   window at all: the Thunderbolt setup and its "not set up yet" alert are
   windows like any other, answered when somebody gets to them.
   `make -C launcher test` checks both.
4. **If it does not answer, the previous build goes back** and the manifest is set
   aside as `.rejected` so that build is not tried again. **Every other way the
   installer ends leaves an app running.** The app quit itself for this install, so
   a refusal (a hash, a seal, a requirement, a link out of the bundle), a failure
   (an archive that will not unpack, a bundle that will not move) and "nothing is
   staged" each start the installed build again, and each failure sets the
   manifest aside as well: left in place it would arm the update again, and the
   app would quit into the same failure every few minutes. Only an app that is
   still running when the installer gives up keeps its build staged. Every step is
   written to `~/.jucee/update.log`.

**The update path waits while a job holds the machine.** A client that runs a
job on one machine holds its update path (`PUT /update/hold {"seconds": N}`, six
hours at most; `DELETE /update/hold` lets it go), and until the hold ends the
supervisor neither pulls nor stages a peer's newer build, so a build another job
installed on another machine does not restart this one's app under its job. The
hold outlives the app's restarts, the job's own install of its build among them.
A build already staged when a hold is asked for refuses the hold, because the
app installs that build whatever the supervisor says. `supervisor/README.md`,
"Holding the update path", has the rest.

A build comes from a peer, as above, or from the repository's latest GitHub
release (`supervisor/README.md`, "Updating from a release"). A release is only
offered after it has been checked: its hash, the signature of the team that
signed the running app, and Gatekeeper's notarization check. The console's
sidebar then shows `Update to <tag>`, and the press stages it the same way a
peer's build is staged. The installer checks that team's signature again from
the manifest's `requirement` before it moves anything. One Mac fetches from
GitHub and the others take the build from it over the LAN, so a cluster with one
Mac on the internet still updates. GitHub's "latest" and the app's own comparison
both go by the commit's date, so a release cut from a commit older than one
already published is never offered.

The release workflow uploads two files beside the disk image for this:
`Jucee.app.zip`, the notarized and stapled app (`ditto -c -k --keepParent`), and
`Jucee.app.json` with its tag, commit, commit time, SHA-256 and size. It builds
with `RELEASE_REPO` set to the workflow's own repository and `APP_VERSION` set
to the release tag. A build made without
`RELEASE_REPO` names no repository, and an ad-hoc-signed build has no developer
team to check a release against; neither checks GitHub Releases.

A bundle whose seal does not verify is refused, never repaired. The installer used
to re-sign one and install it anyway, which made the check mean nothing: the hash
in the manifest only proves the bytes are the ones this machine staged, and this
machine staged them from a peer's supervisor — re-signing turned "a peer chose
these bytes" into "this machine vouches for them". So the build seals the bundle
**before** it archives it, and again after the archive is put inside it, because a
file added to a sealed bundle invalidates its seal. An archive made from an
unsigned bundle is one no machine can install.

A release is signed with a Developer ID and notarized, from the same `make -C
launcher dmg` with two settings: `SIGN_ID`, the identity's name in the building
Mac's keychain, and `NOTARY_PROFILE`, a notarytool profile its owner stores there
once (`xcrun notarytool store-credentials`); the build never sees the account's
password. Every executable in the bundle is then signed in its own right, with the
hardened runtime and a secure timestamp, as the notary service requires. The app is
notarized and its ticket stapled before it is archived into its own
`Resources/app/Jucee.app.zip`, so a copy a peer installs from that archive carries the
ticket too; the outer app is then sealed again, notarized and stapled before it goes in
the disk image, and the disk image is signed, notarized and stapled after. A stapled ticket is what lets Gatekeeper pass
the app on a Mac with no network, which a LAN of Macs may be. Without the two
settings every build is signed ad hoc, as before, and a Mac that downloads one asks
for Privacy & Security's "Open Anyway" once. The update path and the cluster wizard
copy builds without the quarantine a download carries (measured 2026-10-27: an app the
update path installed carries no `com.apple.quarantine`, nor does a file `scp`
copies), so Gatekeeper does not stand between a machine and a build its peer serves
either way.

A published release is built by `.github/workflows/release.yml` on a GitHub-hosted
Apple Silicon runner (macOS 26: the engine's Metal 4 calls need its SDK) when a `v*`
tag is pushed. The project owner keeps the Developer ID certificates (Application,
and Installer for a package) and an App Store Connect API key in the repository's
encrypted secrets, and the workflow names each one in its header; the job imports
them into a keychain of its own in the runner's temporary folder, stores the notary
key there as a notarytool profile, runs the same `make -C launcher dmg` with
`SIGN_KEYCHAIN` naming that keychain, checks the result with `spctl` and `stapler
validate`, uploads the disk image and its SHA-256 to the tag's release, and deletes
the keychain whatever happened. When the secrets also hold a Developer ID
provisioning profile with iCloud (`DEVELOPER_ID_PROVISION_PROFILE`, base64) and
the team's identifier (`APPLE_TEAM_ID`), the job hands both to the build as
`PROVISION_PROFILE` and `TEAM_ID`, and the release carries the Apple Account
path (docs/CLUSTER.md, *Your Apple Account*); without them it is built as before.
`launcher/Makefile` builds the engine with
`NATIVE_CPU_FLAG=-mcpu=apple-m1`, not the engine's own `-mcpu=native`, in every app
it builds, the runner's included: a release runs on every Apple Silicon Mac, a peer
may pull a local build made on a newer chip, and a binary tuned for the chip that
built it may use an instruction an older chip does not have. The release job passes
no CPU flag of its own, so a release ships the code generation the gates measured.

Why not let the app install itself: replacing a running bundle's files in place
breaks its code signature and leaves the app unable to relaunch cleanly. A
separate LaunchAgent replaces the bundle only after the app exits.

The two owners each have their own checks, and neither hands one the other's
work. `tests/app_update_e2e.sh`, which `make -C supervisor test` runs, crosses the
seam once with a sealed build: a supervisor with a model running refuses to stage
it, stages it once the model stops, and the installer puts it in place from the
manifest that supervisor wrote.

## Thunderbolt for RDMA

Tensor parallelism between Macs goes over RDMA on the Thunderbolt cable, and
Apple's driver reaches the other Mac only through the IPv4-mapped GID of the
**port's own** address. macOS ships every Thunderbolt port inside Thunderbolt
Bridge, where the bridge holds the address and the ports hold none. On such a
Mac the worker dies with `tp rdma: no IPv4-mapped GID on the active port`.

RDMA itself is switched on once per Mac, in System Settings on macOS 27 or in
macOS Recovery on macOS 26 (docs/CLUSTER.md), which no program can do; every supervisor says whether its own is (`/supervisor`'s `rdma`), and the
console shows it on each machine's card (docs/CLUSTER.md).

The app sets this up itself, the way other RDMA apps do:

- **When:** the ports are not set up (`--check`), once per run, cable or not. It
  used to wait for a cable to be up, and a port with no network service and no
  bridge is never brought up, so it never reports its link: the Mac that most
  needed the setup was never asked. After **Not Now** the menu keeps a **Set Up
  Thunderbolt…** row until it is done.
- **What:** each `Thunderbolt N` hardware port with no network service of its
  own gets `Jucee Thunderbolt N`, DHCP (with no DHCP server on a cable it
  self-assigns a 169.254 address, which is all RDMA needs). A port that already
  has a service is left alone. Thunderbolt Bridge is switched off and `bridge0`
  is removed, live and in the saved preferences. Three machines in a ring would
  also make the bridge a loop. The network location is **not** changed; Wi-Fi
  and Ethernet stay as they were.
- **How:** an explanation with **Set Up** / **Not Now**, then macOS's own
  password prompt (`do shell script … with administrator privileges`). The script
  copies itself to `/Library/Application Support/Jucee/` (root-owned, never the
  copy inside a bundle the user can replace) and installs the system service
  `com.jucee.thunderbolt` (`/Library/LaunchDaemons`), which runs `--scheduled`
  at boot, whenever `/Applications` changes (`WatchPaths`), and every 60
  seconds (re-checking ports at most every 30 minutes while installed). macOS puts Thunderbolt Bridge back after some updates, and a new port
  appears with no service. If `Jucee.app` is no longer installed (neither
  `/Applications/Jucee.app`, `~/Applications/Jucee.app`, nor an in-flight
  `.prev` / `.Jucee.app.*` swap exists after a brief grace wait),
  `--scheduled` removes the `Jucee Thunderbolt *` network services via
  SystemConfiguration, restores the backed-up `bridge0` definition in
  `preferences.plist` (falling back to `networksetup -detectnewhardware` when
  `Thunderbolt Bridge` is not recognized) and re-enables `Thunderbolt Bridge`
  unless it was disabled beforehand, deletes the plist, log, and
  `/Library/Application Support/Jucee`, and unloads itself; `--uninstall`
  performs the same cleanup immediately.

Every Mac in a tensor run needs it. A Mac the setup wizard adds gets it over the
wizard's SSH login, as root with `sudo -S` and that login's password, before the
app starts there, so no window waits on a screen nobody watches (docs/CLUSTER.md,
the wizard's `thunderbolt` step). A Mac set up any other way -- dragged from the
disk image, or a login that is not an administrator's -- asks its own operator
for a password when the app starts; an update pulled from another machine
installs the script with the app, and that prompt appears there in the same way.
RDMA itself is switched on once per Mac, in System Settings on macOS 27 or in
macOS Recovery on macOS 26, which no program can do (docs/CLUSTER.md).

The ways it can fail, each with what the operator sees:

- the password prompt is cancelled: nothing changes, and the menu row stays;
- another program holds the network settings (System Settings' Network pane
  open): each change waits up to ten seconds for it, and the app judges the
  run by `--check` afterwards, never by what `networksetup` printed. A first
  run that printed `Unable to access the System Configuration database` six
  times had in fact finished, and the error box said otherwise;
- `networksetup` refuses to create a service: `--apply` ends in `--check`, which
  names the port still without one, and the app shows that sentence;
- macOS restores the bridge later: the service puts it back within 30 minutes,
  and until then the engine's `auto` transport says `rdma cannot connect from
  here: … the gates go over tcp` and runs over TCP instead of dying;
- an address added by hand to a bridge member (`ifconfig en3 inet … alias`) is
  not a fix: macOS routes that range out of another interface, and the replies
  never reach the cable.

## The HTTP surface

One server, one port, two audiences: the console (in the app's window or a
browser) and the other machines' supervisors. Everything is compact JSON and `Cache-Control: no-store`;
a page on this network gets its own origin back in `Access-Control-Allow-Origin` (the console on one
machine reads another machine's `/supervisor`), and any other site gets none (supervisor/README.md, "A
page on another site cannot write here, or read the answers").

| route | who uses it | what it answers |
|---|---|---|
| `/` and the console's files | the browser | `index.html`, `styles.css`, `app.js` |
| `/console-version` | the console | the version tag the page compares itself against |
| `/health` | anything | `{"ok":true,"state":"off\|starting\|ready\|stopping\|failed"}` |
| `/supervisor` | peers, the launcher | this machine's identity, host numbers, the instance, the build, the app-update record, the digests of the registry it shares and of the weights it holds, and the counters (see below) |
| `/state` | the console | the child's answer when it has one, otherwise the supervisor's own: identity, topology, memory, the instance, metrics. 503 with `no_model` when nothing is loaded |
| `/events` | the console | the child's events, or an empty list with a reason |
| `/logs` | the console, scripts | the tail of this run's log (128 KB), `?all=1` for the whole file, `truncated`/`omittedBytes` reported; `?from=&gen=` pages forward from a mark through a rotation (`supervisor/README.md`) |
| `/peer/log?host=&port=&all=1` | the console | another machine's log, fetched by this supervisor |
| `/peers` | the console | this machine plus every machine found, each with what its own `/supervisor` said |
| `/models`, `/models/scan`, `/models/catalog` | the console | the registry, the folder, the download catalogue |
| `/registry/sync`, `/registry/keep` | peers, the console | the registry this machine shares, as the registry's own text; keep one machine's copy of an entry two machines wrote differently |
| `/registry/here` | peers | the entries whose weights are on this disk, each with its header |
| `/engine` | the console | this machine's engine settings, and the write that saves them |
| `/engine/directories?path=` | the console | the subfolders of a folder a checkpoint can go in — the home, or under `/Volumes` — for the checkpoint-folder picker; the path it resolved, or none and the sentence saying why |
| `/models/download`, `/models/pull`, `/models/file`, `/instance` | the console, peers | start a fetch, take a model from a peer, hand one out, start or stop the model |
| `/cluster/update` | the console (a retry; normally automatic) | ask the machine at `{host,port}` to pull this machine's build |
| `/update/hold` | a client running a job here | `PUT {seconds}` holds this machine's update path that long; `DELETE` lets it go |
| `/bench` | the console, peers | the benchmark this machine is running and what it has measured so far; `POST` starts one, `DELETE` stops it |
| `/bench/sets`, `/bench/results`, `/bench/results/<id>` | the console | the question sets this build carries; the benchmarks this machine ran, newest first; one of them whole, or `DELETE` to remove it |
| `/cluster/bench` | the console | stop the benchmark another machine is running, or remove one of its results (`{host,port,action,id}`) |
| `/v1/*` | clients | relayed to the engine, `502` when the engine is not answering |
| `/app/bundle`, `/app/pull` | peers | hand out this app, or take another machine's |

`/state` and `/events` are the supervisor's own when the child has no such page
— which is every engine built on the branch this app ships, because the console
left the engine. The supervisor answers with what it owns and with numbers the
engine reported; a number no record carries is `null`, never a zero.

## Quit

Quitting stops the server. It used to leave it running, on the reasoning that the
console is still open in a browser — which produced a background process serving
on port 8000 after the app was gone, and meant an install that replaced the app
never replaced the engine, because the new app adopted the old server. Quit means
quit; the supervisor stops its model with it.
