# The console

The operator page: three static files (`index.html`, `styles.css`, `app.js`)
and their images, no build step, no framework, no bundler, no CDN. The supervisor serves it from the same origin as the API
(`--dashboard-dir`), and sends the page with a `Content-Security-Policy`
(`CONSOLE_CSP` in `supervisor/console.c`): scripts, requests, fonts and
everything else from this origin only; images also from `data:` and `blob:` (a
download, an image attached in the chat); inline style attributes allowed,
because the map's colours are set as `style` attributes; no plugins, no
`<base>`, and the page in no frame. Same origin is what makes that policy
possible rather than decorative. Only the page carries it: an image the page
loads, like the bouncing mascot, keeps the animation inside it.

What each view reads, and the rules the page is held to, are
[`../docs/CONSOLE.md`](../docs/CONSOLE.md). This file is about running it.

```sh
make -C ../launcher dmg          # the product: the app carries this page
open /Applications/Jucee.app     # then "Open Console" from the menu bar
```

A dev run with no bundle is `DS4_SERVER=$PWD/../supervisor/jucee-supervisor make -C
../launcher run`; a supervisor started by hand prints the address to open as its
first stderr line:

```sh
./supervisor/jucee-supervisor --supervise --allow-control --models-dir ~/Models \
  --dashboard-dir console --port 47291
# ds4-server: console http://127.0.0.1:47291/   <- open that
```

The page is found next to the supervisor when `--dashboard-dir` is not given, and
the registry defaults to `~/.jucee/models.ini`.

Without `--allow-control` the Models tab still renders — the registry, the scan,
what a launch would cost — and every write answers `403` with the flag it needs.
The registry is a plain file; the console's Add model and Remove edit it through
`POST /models` and `DELETE /models/<id>`, and a running supervisor picks the file
up when it changes.

## Run it against fixtures

The layout is reviewable with no weights and no server:

```sh
cd console && python3 -m http.server 8090
open http://127.0.0.1:8090/?mock=1
```

| Flag | Effect |
| --- | --- |
| `?mock=1` | Read `./mock/*.json` instead of the network. |
| `?mock=1&variant=degraded` | The failed, empty and mismatched states. |
| `?mock=1&tab=models` | Open on a given view (`topology`, `models`, `chat`, `bench`, `metrics`, `requests`, `logs`, `engine`). |
| `?api=http://host:port` | Poll another server instead of this origin. Needs that server's `--cors`, and a page that is not the supervisor's: the supervisor's page may only reach its own origin. |
| `?poll=1000` | Poll interval in ms. Default 2000, floor 50. |
| `?theme=light` / `?theme=dark` | Override the saved and system theme, so both palettes are reviewable on a machine that prefers one. |

The fixtures are the review reference: every empty, unknown and failed state is
reachable without breaking a real machine.

## Keyboard

`/` focuses the filter. `↑`/`↓` (or `←`/`→`, `Home`, `End`) move between views in
the rail. `Enter` sends a chat message, `Shift+Enter` adds a line. Everything else
is reachable with `Tab`; the request table and the peer command scroll with the
arrow keys once focused.

## What is deliberately not here

- **No fabricated numbers.** A value the server did not measure reads
  *unavailable*, and a count nobody has printed is `null`, not `0`. CPU, GPU
  utilisation, temperature, power, and clock throttling telemetry are drawn only
  when the machine reports them.
- **No controls that cannot act.** A read-only supervisor shows every control
  disabled with the reason on it, rather than a button that will be refused.
- **No second answer to a question already answered.** The log lives on the Logs
  tab and is not repeated under the Models table; one failure is reported once, in
  the bar across the top.
- **No theme editor and no help pages served from the bundle.**
  The server reads one directory and refuses any path with `..`, so documentation
  stays in the repository rather than inside the static console bundle.

## Files

```
index.html          markup, all static
styles.css          the colour variables, layout and components
app.js              polling, rendering, the eight views, the chat
mock/               fixtures for ?mock=1, not part of the product
```

Keeping the page in this repository rather than its own is deliberate: it renders
*this* supervisor's fields, so it lives beside them and the UI suites boot the
real page against the real binary in the same checkout.
