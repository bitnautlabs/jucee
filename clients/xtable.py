#!/usr/bin/env python3
"""xtable.py EXPORT.xml [GROUP_COL SUM_COL [FILTER_COL=VALUE]]: an xctrace table export, decoded (id/ref values resolved).
Without columns: the schema's columns and the first rows. With them: SUM_COL (a duration, ns) summed per GROUP_COL value,
largest first, with counts and the share of the total.

xtable.py EXPORT.xml --timeline BUCKET_MS [--window FROM_MS TO_MS] [--exclude TEXT] [--toc TOC.xml]: the GPU's busy
share in each BUCKET_MS of the trace (overlapping intervals merged), from the start and duration columns, with the
interval name that took most of the bucket. --exclude drops every row with TEXT in any column (a keep-alive kernel);
--window keeps FROM_MS..TO_MS of the trace; --toc prints wall-clock times from that trace's start-date, so two
machines' timelines line up."""
import sys, collections, datetime, re, xml.etree.ElementTree as ET


def take(flag, n):
    if flag not in sys.argv: return None
    i = sys.argv.index(flag)
    got = sys.argv[i + 1:i + 1 + n]
    del sys.argv[i:i + 1 + n]
    return got


timeline = take("--timeline", 1)
window = take("--window", 2)
exclude = take("--exclude", 1)
toc = take("--toc", 1)
if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)
path = sys.argv[1]
vals = {}


def val(e):
    r = e.get("ref")
    if r is not None: return vals.get(r, ("", ""))
    v = ((e.text or "").strip(), e.get("fmt") or (e.text or "").strip())
    if not v[0] and len(e):
        v = ("", " / ".join(val(c)[1] for c in e))
    if e.get("id") is not None: vals[e.get("id")] = v
    return v


cols = []; rows = []
for ev, e in ET.iterparse(path, events=("end",)):
    if e.tag == "mnemonic": cols.append(e.text)
    elif e.tag == "row":
        rows.append([val(c) for c in e]); e.clear()
print("columns:", cols, "rows:", len(rows), file=sys.stderr)


def start_date(toc_path):
    m = re.search(r"<start-date>([^<]+)</start-date>", open(toc_path).read())
    return datetime.datetime.fromisoformat(m.group(1)) if m else None


def show_timeline():
    b = int(float(timeline[0]) * 1e6)
    si, di = cols.index("start"), cols.index("duration")
    ni = next((cols.index(c) for c in ("name", "event-label", "label") if c in cols), None)
    lo, hi = (int(float(window[0]) * 1e6), int(float(window[1]) * 1e6)) if window else (None, None)
    spans = []
    for r in rows:
        if len(r) <= max(si, di): continue
        if exclude and any(exclude[0] in v[1] for v in r): continue
        try: s, d = int(r[si][0]), int(r[di][0])
        except ValueError: continue
        e = s + d
        if lo is not None and (e <= lo or s >= hi): continue
        if lo is not None: s, e = max(s, lo), min(e, hi)
        spans.append((s, e, r[ni][1] if ni is not None and ni < len(r) else ""))
    if not spans:
        print("no intervals"); return
    spans.sort()
    first = lo if lo is not None else spans[0][0] // b * b
    last = hi if hi is not None else max(e for _, e, _ in spans)
    n = (last - first + b - 1) // b
    busy = [0] * n
    names = [collections.Counter() for _ in range(n)]
    cur_s, cur_e = spans[0][0], spans[0][1]

    def add(s, e, into, key=None):
        k = (s - first) // b
        while s < e and k < n:
            edge = first + (k + 1) * b
            part = min(e, edge) - s
            if key is None: into[k] += part
            else: into[k][key] += part
            s = edge; k += 1

    for s, e, name in spans:
        add(s, e, names, name)
        if s > cur_e:
            add(cur_s, cur_e, busy); cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    add(cur_s, cur_e, busy)
    t0 = start_date(toc[0]) if toc else None
    total = sum(busy)
    print(f"span {(last - first) / 1e6:.1f} ms, busy {total / 1e6:.1f} ms ({100 * total / max(1, last - first):.1f}%), "
          f"{len(spans)} intervals")
    for k in range(n):
        at = first + k * b
        when = (t0 + datetime.timedelta(microseconds=at / 1e3)).strftime("%H:%M:%S.%f")[:-3] if t0 else f"{at / 1e6:10.1f}"
        top = names[k].most_common(1)
        what = f"{top[0][0][:70]} {100 * top[0][1] / b:.0f}%" if top else ""
        print(f"{when} {100 * busy[k] / b:5.1f}%  {what}")


if timeline:
    show_timeline()
    sys.exit()
if len(sys.argv) < 4:
    for r in rows[:6]: print([v[1][:80] for v in r])
    sys.exit()
g, s = cols.index(sys.argv[2]), cols.index(sys.argv[3])
flt = None
if len(sys.argv) > 4:
    k, v = sys.argv[4].split("=", 1); flt = (cols.index(k), v)
tot = collections.Counter(); cnt = collections.Counter()
for r in rows:
    if len(r) <= max(g, s): continue
    if flt and flt[1] not in r[flt[0]][1]: continue
    try: d = int(r[s][0])
    except ValueError: continue
    tot[r[g][1]] += d; cnt[r[g][1]] += 1
T = sum(tot.values()) or 1
print(f"total {T/1e6:.2f} ms over {sum(cnt.values())} intervals")
for k, d in tot.most_common(60):
    print(f"{d/1e6:10.2f} ms {100*d/T:5.1f}% {cnt[k]:7d}  {k[:110]}")
