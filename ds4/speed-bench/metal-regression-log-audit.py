import re
import statistics
import sys

build = "unknown"
runs = []
run = None
bands = [(0, 8192), (8192, 12288), (12288, 16384), (16384, 20480),
         (20480, 24576), (24576, 32768), (32768, 65536),
         (65536, 102400), (102400, 10**9)]
with open(sys.argv[1], encoding="utf-8", errors="replace") as log:
    for line_no, line in enumerate(log, 1):
        match = re.search(r"===== Jucee (\S+) started", line)
        if match:
            build = match[1]
            run = None
        match = re.search(r"ds4-supervisor: starting (\S+) on port", line)
        if match:
            run = dict(model=match[1], build=build, line=line_no, chunks=[])
            runs.append(run)
        if run is None:
            continue
        match = re.search(r"ctx=(\d+)\.\.(\d+):(\d+) gen=\d+ .*?decoding chunk=([\d.]+) t/s", line)
        if match:
            start, end, count = map(int, match.group(1, 2, 3))
            rate = float(match[4])
            if count == 50 and end - start == 50 and rate > 0:
                run["chunks"].append((start, end, rate))

for run in runs:
    if run["line"] < 101606 or run["model"] not in ("glm-spec", "qwen38-mixed"):
        continue
    print(f"\n{run['model']} build={run['build']} log_line={run['line']}")
    print("context\tchunks\tp50_tok_s\tpooled_tok_s")
    for low, high in bands:
        rates = [r for start, end, r in run["chunks"] if low <= start and end <= high]
        if rates:
            pooled = len(rates) / sum(1 / rate for rate in rates)
            print(f"{low}-{high}\t{len(rates)}\t{statistics.median(rates):.2f}\t{pooled:.2f}")
