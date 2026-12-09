# The Console

Zero-build, zero-dependency, offline-LAN static web UI (`console/index.html`, `console/styles.css`, `console/app.js` plus icons/fonts) served same-origin by the supervisor under `CONSOLE_CSP` (`supervisor/console.c`). UX, layout, and planner rules live in [`docs/CONSOLE.md`](../docs/CONSOLE.md) and [`docs/TOPOLOGY.md`](../docs/TOPOLOGY.md).

## Running & Testing

- **Production:** Open `http://127.0.0.1:<port>/` from the running Jucee app (`~/.jucee/port`, `47291` on new installs, `8000` on older ones). When `--dashboard-dir` is omitted, `jucee-supervisor` defaults to `~/console` (`supervisor/supervisor.c`).
- **Fixtures (no supervisor needed):** Serve `console/` statically and open `/?mock=1` (supports `?variant=`, `?tab=`, `?api=`, `?poll=`, `?theme=`, `?setup=1`, `?login=`).
- **Automated suites:**
  - `node tests/console_ui_test.js --fixtures` (jsdom, fast iteration; `--only <suite>`)
  - `tests/console_ui_test.sh` (live supervisor E2E)
  - Offline-LAN zero-CDN and file-input constraints are enforced by `scripts/repo-lint.py`; CSP and `..` traversal refusal are asserted in `tests/supervisor_c_test.sh`; CSS tokens, reduced-motion, and rail arrow/Home/End keyboard navigation are asserted in `tests/console_ui_test.js`.

## Deliberate Non-Goals

- Same-origin static assets only (no CDN links, no bundler, no external fonts or scripts) so `CONSOLE_CSP` stays meaningful on an offline LAN.
- No separate help or theme-editor pages; no fabricated/derived numbers or controls that cannot act (`docs/CONSOLE.md`).
- Lives in the same repository as `supervisor/` so UI changes and API contract changes land atomically.
