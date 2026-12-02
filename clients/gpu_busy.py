#!/usr/bin/env python3
"""gpu_busy.py EXPORT.xml: from a metal-gpu-intervals export, the request's window (intervals closer than 50 ms to each
other, the longest such run): its span, the GPU's busy time inside it (overlaps merged), the interval count, and the
largest intervals."""
import sys, xml.etree.ElementTree as ET
if len(sys.argv) != 2:
    print(__doc__)
    sys.exit(2)
vals = {}; cols = []; rows = []
def val(e):
    r = e.get("ref")
    if r is not None: return vals.get(r, ("", ""))
    v = ((e.text or "").strip(), e.get("fmt") or "")
    if e.get("id") is not None: vals[e.get("id")] = v
    for c in e: val(c)
    return v
for ev, e in ET.iterparse(sys.argv[1], events=("end",)):
    if e.tag == "mnemonic": cols.append(e.text)
    elif e.tag == "row": rows.append([val(c) for c in e]); e.clear()
S, D, L = cols.index("start"), cols.index("duration"), cols.index("event-label")
iv = sorted((int(r[S][0]), int(r[S][0]) + int(r[D][0]), r[L][1]) for r in rows if r[S][0].isdigit() and r[D][0].isdigit())
runs = []; cur = [iv[0]]
for a in iv[1:]:
    if a[0] - max(x[1] for x in cur[-3:]) < 50_000_000: cur.append(a)
    else: runs.append(cur); cur = [a]
runs.append(cur)
run = max(runs, key=lambda r: sum(x[1] - x[0] for x in r))
t0, t1 = run[0][0], max(x[1] for x in run)
busy = 0; end = 0
for a, b, _ in run:
    if b <= end: continue
    busy += b - max(a, end); end = b
print(f"intervals {len(iv)} total; request window {len(run)} intervals, span {(t1-t0)/1e6:.1f} ms, GPU busy {busy/1e6:.1f} ms "
      f"({100*busy/(t1-t0):.1f}%), mean interval {sum(b-a for a,b,_ in run)/len(run)/1e3:.1f} us")
for a, b, l in sorted(run, key=lambda x: x[0] - x[1])[:5]: print(f"   {(b-a)/1e6:8.2f} ms at {(a-t0)/1e6:8.1f}  {l[:90]}")
