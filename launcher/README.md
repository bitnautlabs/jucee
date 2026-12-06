# Jucee — the launcher

The product is a DMG: drag `Jucee.app` to Applications, open it, the console
appears. This repository builds that launcher.

The launcher is deliberately almost nothing: a menu bar mark, a state line,
and its controls (Start, Stop, Open Console, Open in Browser, Setup Wizard…, Quit), plus **Set Up Thunderbolt…**
while the Thunderbolt ports have no address of their own
(see `../docs/APP_BUNDLE.md`, *Thunderbolt for RDMA*). **The web console the
bundled server serves is the only UI** — shown in a window of the app's own, or
in a browser tab. Everything that used to duplicate it
in Swift — the stats dashboard, the log viewer, the settings form, the git
updater, the sidecar observer — is gone, and the app no longer knows where
any repository lives. The contract for the bundle, the launch argv, and the
HTTP surface is [`../docs/APP_BUNDLE.md`](../docs/APP_BUNDLE.md); `make test`
asserts the launcher's half of it, clause by clause.

**A new install opens the setup wizard.** The first time the app runs on a Mac
with no registry (`~/.jucee/models.ini`, or the older `~/.ds4/models.ini`) and
no `~/.jucee/.setup-shown` marker, it opens its window at the console's address
with `?setup=1` as soon as the server prints it, and writes
`~/.jucee/.setup-shown` only when the wizard is finished or dismissed — never
using `UserDefaults`, so quitting mid-wizard resumes it cleanly and deleting
`~/.jucee` resets it cleanly for a fresh install. **Setup Wizard…** in the menu
bar also opens the wizard at any time. A Mac that already has a registry or
marker opens the Console window on an explicit user launch (Finder, Spotlight,
or Gatekeeper **Open**), while login-item (`SMAppService`) and `--background`
launches (updates and remote setup) stay silent in the menu bar. The wizard is
then the Thunderbolt offer: the app's own startup prompt is held back for that
run. In its own window the page reads `window.juceeThunderbolt` (`needed`,
`checked`, `applying`, `error`) and sends `setup` to the `juceeThunderbolt`
handler, which runs the same setup as **Set Up Thunderbolt…**; the app calls
`window.juceeThunderboltChanged(state)` when the check completes, while setup is
applying, when the password prompt is cancelled, and when a setup ends. The
handler answers only this Mac's own console, at the address and port the server
printed, so no other page in the window can raise the administrator prompt.

**Your Apple Account carries the cluster key.** In a build signed with the
iCloud entitlement the app keeps the cluster key in the account's private iCloud
database and gives it to every Mac on that account (`AppleAccountTrust`;
`docs/CLUSTER.md`, *Your Apple Account*). The entitlement is granted only to a
Developer ID signature with a provisioning profile, so it is a build option:
`make app SIGN_ID="Developer ID Application: …" TEAM_ID=… PROVISION_PROFILE=path`
embeds the profile as `Contents/embedded.provisionprofile` and signs the app with
`Resources/Jucee-iCloud.entitlements` for that team. The app reads its own
signature first (`SecTaskCopyValueForEntitlement`) and, without CloudKit in it,
never opens iCloud: every other build runs as before. The container is the one
the signature names. It reports to the supervisor with the token the supervisor
wrote to `~/.jucee/app.token`, with the proof of the account it made for this
Mac from the account's user record name, so a Mac on the same account knows this
one. The rules for taking, keeping, saving and making the key, and for which Mac
on the network proves it is on the account, are `AccountDecision`, apart from
iCloud.

## The bundle

The engine source is the in-tree `../ds4` directory — one repository with
this launcher, its `main` carrying the engine the benchmarks record. Set
`DS4_ENGINE=/path/to/engine` to package another checkout instead (an A/B
worktree at a different commit). The engine is Metal-only, and the app packages
that one build. Changing the default does not update an already installed app.

`make app` assembles exactly the layout the contract defines:

```
Jucee.app/Contents/
  Info.plist
  MacOS/Jucee                   the launcher
  Resources/
    supervisor/jucee-supervisor the control plane, built in this repository
    ds4-server                  the engine, built in the engine checkout
    ds4                         the engine's other program: a tensor-parallel worker
    metal/                      the engine's shader sources (--chdir points here)
    console/                    index.html, styles.css, app.js (this repository), with
                                the wizard's mark, picture and typeface
    installer/                  jucee-install-update.sh (the update's installer) and
                                jucee-thunderbolt-setup.sh (each port its own address)
    bench/                      the benchmark's question sets and prompt text
    download_model.sh, gguf-tools/  the model catalog, fetcher and its Python
    app/Jucee.app.zip           a zip of this app, for another machine to install
    jucee.png, jucee-outline.png, AppIcon.icns
```

Everything the product needs is inside the bundle. No repository has to
exist for the installed app to work, and deleting the app removes the
product.

## What the app launches

The program is `Bundle.main.resourceURL/supervisor/jucee-supervisor` — there is
no other rule in a packaged app, and it starts the engine as its child. The app
spawns the supervisor with exactly:

```
jucee-supervisor --supervise --allow-control --host 0.0.0.0 --cors \
               --models-dir ~/Models \
               --chdir <Resources> \
               --dashboard-dir <Resources>/console \
               --downloader <Resources>/download_model.sh \
               --app-bundle <Resources>/app/Jucee.app.zip \
               --install-root /Applications \
               --port <N>
```

`--app-bundle` is what this machine hands to one that is behind, and
`--install-root` is the folder that holds this app: where the update's installer
puts a newer build once the app has quit (the supervisor only stages it;
`../docs/APP_BUNDLE.md`, *Updating: one owner, and a way back*). Both are omitted when the bundle has no zip to give, or when there is no
bundle at all (a dev run).

and the supervisor starts the engine with only `--model <path> [--ctx N]
--port <N>`: the engine is the inference surface, and the console, the registry
and the machine list are the supervisor's.

(verified against a fake server — the argv above is the argv the launcher
actually passes, printed by the launched binary itself).

The app reads the line

```
ds4-server: console http://127.0.0.1:<port>/  (<dir>)
```

from the server's stderr to learn the address, and keeps it so the menu's **Open
Console** has somewhere to point. Explicit user launches (opening the app from
Finder, Spotlight, or Gatekeeper) show the setup wizard on a fresh install or
the Console window once setup has completed; login-item starts and
`--background` relaunches (updates, remote setup, background restarts) stay
silent in the menu bar. A server the app finds already running at startup is
adopted, not restarted.

**Unless the adopted server is older than the app.** An install that replaced
the app on disk while a supervisor kept running leaves the new app adopting the
old binary: the bundle's new console files served by a supervisor that is not
them. The supervisor reports it (`replaced`, comparing its own executable with
the moment it started), and the app stops it and starts the fresh one instead of
adopting it.

The first console line is the one that counts. The supervisor names its console
before it starts anything, and every model process it starts prints a console
line of its own on its own loopback port, serving the same page; taking the
latest one pointed the menu at the child instead of the server.

Server output is written to `~/Library/Logs/Jucee/ds4-server.log`; when the
server dies before the console exists, its complaint is also printed in the
menu, under the state line.

## The menu

```
Inactive / Starting… / Running — 127.0.0.1:<port> / Stopping… / Crashed
Start            (only when there is nothing to stop)
Stop             (only when there is)
Open Console     (only when something is listening)
Open in Browser  (the same)
Setup Wizard…    (the same)
Start at Login   (check mark when macOS will launch the app at login)
Quit Jucee
```

The state line is the launcher's own five states (`docs/STATES.md`). A move its
table does not allow is refused and logged, so a console line that arrives while
the server is stopping does not call it running.

The menu offers the rows that apply and no others. A row for an action that
cannot be taken — "Stop — not running", "Open Console — not running" — states
the obvious in the one place a person looks to act, and a menu of greyed-out
rows reads as an application that is broken rather than one that is idle.
An inactive server has one thing to do, so it has one row. The words and the
rows are both decided in `MenuBarTextPolicy`, and `make test` asserts which rows
each state offers: the words are a design choice that a reworded menu changes, and
a string equality over them is edited in lockstep with the wording rather than
catching anything. A failure gets its own line, in the server's own words.

**Start at Login is macOS's record, not the app's.** The row is a check item
over `SMAppService.mainApp`, and the check is read back from the service on
every refresh — the login item outlives the process and can be switched in
System Settings while the app runs, so a flag kept here said "on" across a
reboot that launched nothing. A registration waiting for the operator's
approval in System Settings does not draw the check (it has not been granted),
and the press in that state takes the request back. The mapping from the
service's states to the row is `StartAtLoginPolicy`, and `make test` pins the
one that lies.

**Quit means quit — with a background guard.** Quitting Jucee stops the server
and any loaded model with it (it used to leave an orphaned background server on
port 8000 that blocked upgrades). Because pressing Command-Q or choosing Dock →
Quit while the console window is open is often meant to close the console rather
than stop the background service, `QuitPolicy` prompts with **Keep Running in
Background** (default — closes the console window and stays in the menu bar),
**Quit Jucee** (stops the server and unloads any loaded model, naming it when
one is active), and **Cancel**. Choosing **Quit Jucee** from the menu bar icon
quits immediately when idle, or confirms before unloading an active model.
Programmatic quits (auto-updates, a trashed or replaced bundle, `install-dmg.sh`
AppleScript quits, and macOS logout/restart/shutdown) never prompt.

## The console window

**Open Console** shows the page in a window of the app's own (`ConsoleWindow`),
hosted in the system's WebKit — a `WKWebView`, nothing bundled. **Open in
Browser** hands the same address to the default browser, for anyone who keeps
their consoles in tabs. The page and the supervisor are the same either way.

- **One window.** A second Open Console brings the window forward (out of the
  Dock if it was minimized) and leaves it on the page it is showing, which may be
  another machine's console. Closing it lets the page go: a closed window that
  kept its page would be a tab nobody can see, still polling the supervisor every
  second. What the page keeps for itself (`localStorage`) is in WebKit's
  persistent store and survives that; where the window was is saved by AppKit
  under the autosave name `Console Window`, so it opens there again, across
  launches too. The first window takes most of the screen (up to 1,600 by 1,050
  points), because at 150% (below) a smaller one is the page's narrow layout.
- **A click on the Dock icon always brings the window up** — opened if it is
  closed, out of the Dock if it is minimized, shown if the app is hidden. With
  the window closed the app is a menu bar item, and the click reaches it as a
  reopen event (so does opening the app again from Applications, or an icon kept
  in the Dock). AppKit's default answer to a reopen with no visible window is to
  make an untitled document, which this app has none of, and the handler used to
  show the window only when it was already open — so the click did nothing
  exactly when the window was closed. Measured with LaunchServices' reopen (what
  `open` on the running bundle sends): before, the window stayed closed; now it
  opens, comes back from the Dock and shows a hidden app.
- **In the Dock only while it is open.** The app starts as an accessory (no Dock
  tile, no menu bar, `LSUIElement`), the window switches it to a regular app, and
  closing the window switches it back. The main menu that appears with it is what
  makes the page behave like a Mac window: Command-W closes (Close Window),
  Command-R reloads, Command-C, -X, -V, -A, -Z reach the page through the Edit
  menu, Command-+ (or =), Command-hyphen and Command-0 zoom the page (the zoom
  is kept, and Actual Size hands the size back to the window), Command-[ and Command-] go back
  and forward. Command-Q asks whether to keep Jucee running in the background
  (closing just the console window) or quit the background service too, while
  red-close / Command-W closes the console window straight to the menu bar.
- **The page opens at 150%**, the size the operator's browser shows it at. The
  console's own 100% is dense (`html { font-size: 82.5% }`, `docs/CONSOLE.md`),
  and the window at 1.0 drew it at exactly the browser's 100%: the same 13.2px
  root, 10.725px body text and 9.9px buttons in WebKit and Chromium, at
  devicePixelRatio 2. The operator's Safari draws it 1.5 times larger — on
  screenshots at two pixels a point, the side panel 393 points wide against 263,
  the nav icons 52 points apart against 35, the Topology heading 31 pixels tall
  against 21 — which is Safari's 150% step. That is the most the window zooms
  by itself, not its one size: the zoom follows the window's width
  (`applyZoom`, on every resize), as large as keeps the page at its 1,024 CSS
  pixels — the wide layout — from 100% up to 150%. A MacBook's window, about
  1,360 points, at a fixed 150% was 907 CSS pixels and drew the narrow layout.
  A size chosen with Zoom In or Zoom Out is kept until Actual Size.
- **A page whose process ended is loaded again.** WebKit runs the page in a
  process of its own and ends it for any reason it has (Apple: "WebKit calls
  this method when the process for the specified web view terminates"); the
  window reloads it (`webViewWebContentProcessDidTerminate`) rather than keep the
  last frame it drew.
- **Coming forward is a request.** The window asks to activate the app, and
  macOS decides (Apple: "calling this method doesn't guarantee app activation").
  Measured: a press of Open Console made by a script, with no click behind it,
  left the window behind the active app; a reopen from LaunchServices — what a
  click on the Dock tile sends — brought it forward, and the app's reopen
  handler shows the window for it.
- **Where an address goes** (`ConsoleOpenPolicy.destination`). The page links to
  another machine's console as `http://<host>:<port>/` with `target="_blank"`,
  and that is the shape the window keeps: an http address with its port written
  out replaces the page in the window, and Back returns. Anything else — an https
  site, an address with no port, another scheme — opens in the default browser,
  and the window stays where it was.
- **AirDrop, for the wizard.** The page's `Send Jucee by AirDrop` posts one message to
  the window (`juceeAirDrop`), which the window answers only from the main frame of
  a page this machine serves itself: it opens the system's AirDrop sharing window on
  `Resources/app/Jucee.app.zip`, where the person picks the Mac. A dev run has no
  archive, so the handler is not installed and the page offers nothing
  (`docs/CLUSTER.md`, the join).
- **What the page uses, answered** (`console/app.js`, read for each; the page's
  side is `docs/CONSOLE.md`, *The page in the app's window*). The four exports
  are `<a download>` on a blob: they arrive as downloads, and a save panel asks
  where, starting in Downloads (a file being replaced goes to the Trash; WebKit
  only writes a file that does not exist). An unsaved edit is guarded by the
  page's `beforeunload`, and WebKit gives an app no public way to answer that
  prompt, so before a reload, a close or a move to another page the app fires
  the event itself and asks **Leave Page** / **Stay** when a listener cancels it.
  The page calls no `alert`, `confirm` or `prompt`; the window answers them as
  sheets anyway, naming the site that asks, because it also shows other
  machines' consoles, which can be other builds. There is no file input, so
  there is no open panel, and macOS's WebKit refuses uploads without one.
- **Every panel is a sheet**, never an app-modal window, for the reason in
  `docs/APP_BUNDLE.md`: a modal run loop is what once stopped the update watch.
- **Local network.** The window loads other machines over plain http, often by IP
  address, and Apple's documentation says App Transport Security stops allowing
  IP addresses by default from macOS 14. Measured on this machine, with no
  exception, the window loaded `http://192.168.16.x:8000/` anyway; the
  `NSAllowsLocalNetworking` key is in `Info.plist` as the declaration of intent
  that page asks for, so a stricter release does not take the peers away.
  What does take them away is macOS's **Local Network** permission, which is the
  app's and not the window's: a test copy of the app under another identity,
  never granted it, timed out on `http://leader.local:8000/` after 20 seconds —
  `URLSession` and the window alike — while the Studio's IP address answered at
  once. A machine whose console window cannot reach a `.local` peer that its
  browser can is missing that grant (System Settings, Privacy & Security, Local
  Network).
- **A page that does not load says so**, in a sheet naming the address, when the
  network fails it (no answer, no such name, a timeout). A browser would draw an
  error page; without one the window stayed on the page it was on, as if the
  press had done nothing.

## The update it finishes

A machine takes a newer build from another machine by itself, while there is
nothing to interrupt (see [`../docs/APP_BUNDLE.md`](../docs/APP_BUNDLE.md)). The
supervisor's half is the transfer: it writes the archive and a manifest with its
SHA-256 into `~/.jucee/updates/` and never touches the applications folder. The
install is a LaunchAgent's, because replacing a running bundle's files breaks its
signature — so the app is what hands over, and it is the supervisor's parent.

It polls `/models/pull` every three seconds, and when the answer says `app` and
`staged` it arms the update: the installer copied out, the agent written only as
the app quits. That was the end of it, and it is where the
updating stalled: the install ran when the app quit, and this app is a menu bar
item that stays up for days, so a machine that had already taken the new build
kept serving the old one until somebody walked to it. The same timer now asks
`/instance`: an `installHeldBy` of null and the app quits into its own install.
Anything the supervisor names there holds that back — the quit stops it — and so
does a supervisor that does not answer, whose state is unknown. The manifest is
read again first: one that is gone disarms the update, so the app does not quit
into an installer with nothing to install. Quitting by hand still
works, and installs on the way out exactly as it did.

The agent runs the bundle's `installer/jucee-install-update.sh`, the only thing
that writes to the applications folder, and it runs when the app is gone:

```
jucee-install-update.sh --manifest <Jucee.app.json> --manifest-old <path>
                        --install-root <dir> --pid <launcher pid>
                        [--port <port>] [--health-cmd <command>]
                        [--plist <launch agent plist>] [--label <label>]
```

It verifies the archive against the hash recorded when it was staged, installs
only if that matches, starts the new app and waits for it to answer. If it does
not answer, the old bundle is put back and started, and the manifest is set
aside so the same build is not tried again.

`installer/jucee-thunderbolt-setup.sh` is the setup *Thunderbolt for RDMA* in
[`../docs/APP_BUNDLE.md`](../docs/APP_BUNDLE.md) describes:

```
jucee-thunderbolt-setup.sh --check          exit 0 when set up, 1 when not, and say why; needs no privileges
jucee-thunderbolt-setup.sh --active         exit 0 when a Thunderbolt cable is up
jucee-thunderbolt-setup.sh --apply          do it (root); run by the app once, then by the system service
jucee-thunderbolt-setup.sh --install <dir>  (root) copy the script to <dir>, install the system service, run it
```

## Memory, measured on this machine

| What | RSS |
| --- | --- |
| bare AppKit status item (control program) | 43.8 MB |
| `Jucee.app` launcher, running against a fake `ds4-server` | 57.8 MB |

The floor is AppKit's own ~44 MB; the launcher's mark, menu, and process
handling add ~14 MB on top. That number is the price of the menu bar item
itself — which is why the app contains nothing else.

The console window, measured on 2026-10-14 (macOS 27, a test copy of this
build against a fake server, the console on `127.0.0.1:8000`):

| What | RSS |
| --- | --- |
| launcher, before the window has opened | 81.8 MB |
| launcher, with the console window open | 110.1 MB |
| WebKit's WebContent process for the page, while it is open | 62.0 MB |
| launcher, after the window closed | 110.4 MB; the WebContent process is gone |

The page's own cost is the WebContent process, and closing the window ends it.
What the launcher keeps afterwards (about 28 MB over its start) is WebKit and the
window's AppKit, loaded once and not given back.

## Building

```bash
make build          # swift build -c release
make test           # launch, restart and update-policy checks (no app, no server)
make app            # assemble Jucee.app  (builds the engine in ../ds4 first)
make dmg            # Jucee.dmg: drag-to-Applications
make install        # dev convenience: copy Jucee.app to ~/Applications
make run            # dev: run without a bundle
```

`make app` takes `ds4-server`, `metal/` and `download_model.sh` from the
in-tree `../ds4` engine and the console and the supervisor from **this**
repository:

```bash
make app DS4_ENGINE=/path/to/ds4-worktree   # package a different engine checkout
make dmg DS4_ENGINE=/path/to/ds4-worktree
# or point at the inputs individually:
make app DS4_SERVER=/path/to/ds4-server DS4_CONSOLE=/path/to/console \
         DS4_DOWNLOADER=/path/to/download_model.sh
```

The console is not taken from the engine: the engine's dashboard was removed with
the rest of its control plane.

Building the product needs the engine tree; the installed product never sees
it. `make app` requires an existing `ds4-server`, then rebuilds it in the
selected engine tree unless `DS4_SKIP_ENGINE=1` is set. It also checks
that the binary accepts the launch contract's flags before packaging it.

`scripts/install-dmg.sh` puts the built app into `/Applications`, but never over
a running model:

```bash
scripts/install-dmg.sh [path.dmg]   # install
scripts/install-dmg.sh --check      # say whether it is safe, and change nothing
```

The update path refuses to stage a build while a model runs, because installing
quits the app, quitting stops the supervisor and its engine, and a model that
took minutes to load is gone with it. That guard lives in the supervisor, so it
protects the staged path and nothing else: a hand-install of the DMG walked
straight past it every time and ended whatever was running. This script asks the
same questions first: the model, and the answers still being copied through this
machine on their way to another machine's model, which quitting cuts too.
`FORCE=1` skips the questions. `SUP_URL` overrides where the machine is asked
(by default `http://127.0.0.1:` and this Mac's port from `~/.jucee/port`; with
no file, the app's own rule: 8000 where a registry is already there, 47291 for a
new install).

`scripts/test-update-install.sh`, which `make test` runs, is the test of the seam
the update path never had one for. Replacing the app on disk is the one operation
that can leave a machine with no app at all, and the failure it caused was found
by a person rather than by this repository. It asserts that a verified archive
is installed and the new app started; that an archive whose bytes do not match
the manifest is refused and the installed app left alone; and that a new app
that does not come up is put back with the previous one, the manifest set aside
so it is not tried again.

## Dev overrides (a dev run has no bundle)

| Variable | Effect |
| --- | --- |
| `DS4_SERVER` | launch this binary instead of the bundle's; the menu prints the path it launched |
| `DS4_PORT` | override the port (default: `~/.jucee/port`, which the app writes the first time -- 47291 for a new install, 8000 for a Mac installed before) |

```bash
DS4_SERVER=$PWD/../supervisor/jucee-supervisor make run
```

Without `DS4_SERVER` a dev run has no server to launch and says so in the
menu; it never guesses at a repository path.

## What is not in the product

No standing LaunchAgent (the only one is the installer the app writes for a
staged update, above), no `/usr/local` writes, no git updater, no settings window,
no sidecar observer, no repository path in the config (that single field is
why the old app needed a checkout on disk). LAN discovery is not here either:
the supervisor advertises and browses with `dns-sd`, and the app does not
duplicate any of it.

## Requirements

- macOS 15.0+ (Sequoia), Swift 5.9+ to build
- The engine repo checked out to build the product (not to run it)
