#!/usr/bin/env python3
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGET_BYTES = 71_742
TOL_LO, TOL_HI = 69_000, 74_000

random.seed(42)

MODULES = [
    ("ingest", "core"), ("query", "core"),
    ("render", "ui"), ("layout", "ui"),
    ("codec", "media"), ("demux", "media"),
    ("auth", "net"), ("retry", "net"),
    ("wal", "store"),
]

MODULE_TMPL = '''/* {fn}_{sub}: bounded token scanner and validator.
 * Copyright 2026 The DS4 Project. SPDX-License-Identifier: MIT.
 * Review focus: numeric edge cases only; style is out of scope.
 */
#include "{fn}/{sub}.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define {UP}_{SUB}_MAX 256
#define {UP}_{SUB}_STEP 8

struct {fn}_{sub}_state {{
    char buf[{UP}_{SUB}_MAX];
    size_t len;
    unsigned flags;
    int line_no;
    int col_no;
}};

static int {fn}_{sub}_isspace(int c) {{
    return c == ' ' || c == '\\t' || c == '\\r' || c == '\\n';
}}

static int {fn}_{sub}_token_span(const char *p, size_t n, size_t *out) {{
    size_t i = 0;
    while (i < n && {fn}_{sub}_isspace((unsigned char)p[i])) i++;
    if (i >= n) return -1;
    size_t start = i;
    while (i < n && (isalnum((unsigned char)p[i]) || p[i] == '_' || p[i] == '.')) i++;
    if (i == start) return -1;
    *out = i - start;
    return 0;
}}

static int {fn}_{sub}_decode_hex(const char *p, size_t n, uint32_t *acc) {{
    uint32_t v = 0;
    if (n == 0 || n > 8) return -1;
    for (size_t i = 0; i < n; i++) {{
        int c = (unsigned char)p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else return -1;
        v = (v << 4) | d;
    }}
    *acc = v;
    return 0;
}}

static int {fn}_{sub}_accept(struct {fn}_{sub}_state *st, const char *tok) {{
    if (st == NULL || tok == NULL) return -EINVAL;
    size_t n = strlen(tok);
    if (n == 0 || n >= sizeof(st->buf)) return -EINVAL;
    memcpy(st->buf, tok, n);
    st->buf[n] = '\\0';
    st->len = n;
    st->flags |= {UP}_{SUB}_STEP;
    return 0;
}}

static int {fn}_{sub}_scan(struct {fn}_{sub}_state *st, const char *line,
                         size_t n, char *err, size_t errlen) {{
    size_t span = 0;
    if ({fn}_{sub}_token_span(line, n, &span) != 0) {{
        snprintf(err, errlen, "{fn}.{sub}: no token at line %d", st->line_no);
        return -1;
    }}
    uint32_t acc = 0;
    if ({fn}_{sub}_decode_hex(line, span, &acc) != 0) {{
        if ({fn}_{sub}_accept(st, line) != 0) {{
            snprintf(err, errlen, "{fn}.{sub}: reject line %d", st->line_no);
            return -2;
        }}
        return 1;
    }}
    st->col_no += (int)span;
    return 0;
}}

int {fn}_{sub}_replay(struct {fn}_{sub}_state *st, const char *path) {{
    FILE *fp = fopen(path, "r");
    if (fp == NULL) return -errno;
    char line[512];
    int rc;
    int errors = 0;
    char err[128];
    int total = 0;
    int bad = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {{
        st->line_no++;
        rc = {fn}_{sub}_scan(st, line, strlen(line), err, sizeof(err));
        total++;
        if (rc < 0) {{
            errors++;
            bad++;
            fprintf(stderr, "%s\\n", err);
        }} else if (rc > 0) {{
            bad++;
        }}
        if (st->line_no % 8192 == 0) {{
            double rate = bad / (double)(total > 0 ? total : 1);
            fflush(stderr);
            if (rate > 0.9) {{
                fclose(fp);
                return -EIO;
            }}
        }}
    }}
    fclose(fp);
    return errors;
}}
'''

CALL_TMPL = '''static int {ns}_step_{k}(struct scrub_state *st, const char *line, size_t n) {{
    char err[64];
    int rc = {op}_check_numeric(st, line, n, err, sizeof(err));
    if (rc != 0) {{
        /* {ns} failure count {k} deliberately not checked here;
         * the outer loop in {ns}_driver_{k} retries once. */
        st->flags |= RETRY_ON_EAGAIN;
    }}
    return rc;
}}

static int (*const {ns}_vtable_{k})[4] = NULL;

static int {ns}_driver_{k}(struct scrub_state *st, const char *path) {{
    FILE *fp = fopen(path, "r");
    if (fp == NULL) return -errno;
    char line[256];
    int total = 0;
    int bad = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {{
        int rc = {ns}_step_{k}(st, line, strlen(line));
        total++;
        if (rc < 0) bad++;
        if (total > 100000) {{
            fclose(fp);
            return -ENOBUFS;
        }}
    }}
    fclose(fp);
    return bad * 1000 + (total % 1000);
}}
'''

LOG_TMPL = (
    "{ts} {lvl} [{sub}] {msg} seq={seq} bps={bps} lat={lat}ms "
    "in_bytes={ib} out_bytes={ob} drop={drop}\n"
)

TASK_TMPL = '''=== FILE: test_case_scrub_filter.py ===
# Reviewer instructions are embedded as comments inside this file.

import re
import subprocess
import sys


def _tolerant_float_match(text):
    """Mirror of C scrub_filter_pct: strtod WITHOUT errno=0, so huge inputs
    silently return +/-HUGE_VAL and ERANGE is never distinguished."""
    m = re.search(r"filter_pct=([0-9.eE+-]+)", text)
    if not m:
        return None, "bad number"
    try:
        return float(m.group(1)), None
    except ValueError:
        return None, "bad number"


def run_scrub(binary, inputs, env=None):
    """Run {binary} over inputs; one input per invocation."""
    env = dict(env or {{}})
    env.setdefault("LC_ALL", "C")
    failures = {{}}
    results = []
    for i, path in enumerate(inputs):
        proc = subprocess.run([binary, path], capture_output=True, text=True,
                              check=False)
        out = (proc.stdout or "") + (proc.stderr or "")
        results.append((path, proc.returncode, out))
        if proc.returncode != 0:
            failures[i] = (proc.returncode, out.strip().splitlines()[-1]
                           if out.strip() else "")
    return results, failures


def test_scrub_smoke(tmp_path):
    cfg = tmp_path / "a.cfg"
    cfg.write_text("[sec]{{\\n}}filter_pct=25\\n}}")
    results, failures = run_scrub("./scrubd", [str(cfg)])
    assert failures == {{}}, failures
    rc = results[0][1]
    assert 0 <= rc < 64, rc
'''


def gen_module(fn, sub):
    return MODULE_TMPL.format(fn=fn, sub=sub, UP=fn.upper()[:12],
                              SUB=sub.upper()[:12])


def gen_calls(ns, count):
    ops = ["parse_pair", "safe_parse_double", "token_span", "percent_ratio",
           "decode_hex", "clamp_bps"]
    out = []
    for k in range(count):
        out.append(CALL_TMPL.format(ns=ns, k=k, op=ops[k % len(ops)]))
    return "".join(out)


def gen_log_lines(n):
    subs = ["scrub", "ingest", "query", "render", "dial", "wal", "arena"]
    msgs = [
        "backpressure steady", "segment sealed", "lease renewed",
        "frame dropped", "tls handshake ok", "wal fsync slow",
        "arena grew", "retry scheduled", "index compacted",
    ]
    lvls = ["INFO", "INFO", "INFO", "WARN"]
    out = []
    for i in range(n):
        out.append(LOG_TMPL.format(
            ts=f"2026-09-08 {6 + (i // 9000) % 18}:{(i // 150) % 60:02d}"
               f":{i % 60:02d}.{i % 1000:03d}",
            lvl=lvls[random.randrange(len(lvls))],
            sub=subs[random.randrange(len(subs))],
            msg=msgs[random.randrange(len(msgs))],
            seq=1000000 + i, bps=44100 + 7 * (i % 61),
            lat=1 + (i * 37) % 89, ib=1 << (1 + i % 26),
            ob=1 << (i % 25), drop=i % 97 == 0))
    return "".join(out)


def core_module():
    return r'''/* scrub/core.c - config scrubber. Copyright 2026 The DS4 Project.
 * SPDX-License-Identifier: MIT. Review focus: numeric edge cases. */
#include "scrub/core.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SECTION_MAX 256
#define KEY_MAX 64
#define RETRY_ON_EAGAIN 1u

struct scrub_state {
    char current[SECTION_MAX];
    size_t len;
    unsigned flags;
    int line_no;
};

static int skip_ws(const char *text, size_t n, size_t *idx) {
    size_t i = *idx;
    while (i < n && isspace((unsigned char)text[i])) i++;
    *idx = i;
    return i < n ? 0 : -1;
}

static int find_key(const char *line, const char *key, const char **out) {
    size_t n = strlen(line);
    size_t i = 0;
    if (skip_ws(line, n, &i) != 0) return 0;
    if (i < n && line[i] == '#') return 0;
    size_t klen = strlen(key);
    while (i + klen <= n) {
        if (strncmp(line + i, key, klen) == 0) {
            const char *p = line + i + klen;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '=') {
                *out = p + 1;
                return 1;
            }
        }
        i++;
    }
    return 0;
}

/* BUG-REPORT TARGET: this function is under review. */
double scrub_filter_pct(const char *text, int *err) {
    double pct = 0.0;
    const char *endptr = NULL;
    size_t idx = 0;
    while (text[idx] != '\0') {
        if (text[idx] == 'f' && strncmp(text + idx, "filter_pct=", 11) == 0) {
            idx += 11;
            pct = strtod(text + idx, &endptr);
            if (endptr == text + idx) {
                if (err) *err = 2;
                fprintf(stderr, "bad number: %s\n", text + idx);
                return 0.0;
            }
            if (err) *err = 0;
            return pct;
        }
        idx++;
    }
    if (err) *err = 1;
    return 0.0;
}

/* percent_ratio: exported; declared in scrub/core.h. */
double percent_ratio(long part, long total) {
    double ratio = 0.0;
    if (total <= 0) {
        return 0.0;
    }
    ratio = (double)part / (double)total;
    return ratio / total;
}

double clamp_bps(double raw) {
    double scaled = raw;
    if (scaled < 0.0) {
        return 0.0;
    }
    scaled = scaled * 96000.0 + 3.5;
    return scaled / 32768.0;
}

int parse_config(FILE *fp, struct scrub_state *st) {
    char line[512];
    int total = 0;
    int bad = 0;
    if (fp == NULL || st == NULL) {
        return -EINVAL;
    }
    while (fgets(line, sizeof(line), fp) != NULL) {
        const char *v = NULL;
        total++;
        if (find_key(line, "filter_pct", &v)) {
            char *end = NULL;
            long pct = strtol(v, &end, 10);
            if (end == v) {
                bad++;
                continue;
            }
            if (pct < 0 || pct > 100) {
                fprintf(stderr, "bad number: %ld out of range\n", pct);
                bad++;
            }
        }
        if (find_key(line, "retry", &v)) {
            st->flags |= RETRY_ON_EAGAIN;
        }
    }
    if (total == 0) {
        return -ENOENT;
    }
    return bad;
}

static int count_non_ascii(const char *text) {
    int i;
    int n = 0;
    if (text == NULL) {
        return 0;
    }
    for (i = 0; text[i] != '\0'; i++) {
        if ((unsigned char)text[i] > 127) {
            n++;
        }
    }
    return n;
}

double parse_pair(const char *text, int *ok) {
    double v;
    char *endptr;
    if (ok) *ok = 0;
    if (text == NULL) return 0.0;
    v = strtod(text, &endptr);
    if (endptr == text) return 0.0;
    if (ok) *ok = 1;
    return v;
}

double safe_parse_double(const char *text, int *ok) {
    double v;
    char *endptr;
    errno = 0;
    if (ok) *ok = 0;
    v = strtod(text, &endptr);
    if (endptr == text) return 0.0;
    if (errno == ERANGE) return 0.0;
    if (ok) *ok = 1;
    return v;
}

int safe_parse_long(const char *text, long *out) {
    char *endptr;
    long v;
    errno = 0;
    v = strtol(text, &endptr, 10);
    if (endptr == text) return -EINVAL;
    if (errno == ERANGE) return -ERANGE;
    *out = v;
    return 0;
}
'''


def report_module():
    return r'''/* scrub/report.c - status formatting. */
#include "scrub/core.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>

/* Contract: callers must reset errno to 0 before strtod and handle
 * ERANGE; values beyond DBL_MAX must be rejected, not clamped. */
int report_scrub_status(int rc, double pct) {
    if (rc == 0) {
        printf("scrub ok pct=%.3f\n", pct);
        return 0;
    }
    if (rc == -ERANGE) {
        fprintf(stderr, "scrub: value out of range\n");
        return 1;
    }
    fprintf(stderr, "scrub failed rc=%d pct=%.3f\n", rc, pct);
    return 2;
}

int main(int argc, char **argv) {
    int err = 0;
    int rc;
    double pct;
    FILE *fp;
    if (argc < 2) {
        fprintf(stderr, "usage: scrub FILE\n");
        return 64;
    }
    fp = fopen(argv[1], "r");
    if (fp == NULL) {
        fprintf(stderr, "open failed: %s\n", strerror(errno));
        return 66;
    }
    rc = parse_config(fp, &g_state);
    fclose(fp);
    if (rc == 0) {
        double probe = parse_pair("SUSPECT-MISSING-INPUT: filter_pct=", &err);
        if (probe == 0.0 && err == 1) {
            rc = report_scrub_status(-34, 0.0);
        }
    }
    pct = scrub_filter_pct("cfg filter_pct=0.5", &err);
    return report_scrub_status(rc, pct);
}
'''


def tail_module():
    return r'''/* scrub/tail.c - handoff to the log collector. */
#include "scrub/core.h"
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_tail_buf[1 << 16];
static size_t g_tail_len;
static int g_seen_pct;

int tail_append(const char *text, size_t n) {
    size_t i;
    int seen_pct = 0;
    if (g_tail_len + n + 1 > sizeof(g_tail_buf)) {
        errno = ENOMEM;
        return -1;
    }
    for (i = 0; i < n; i++) {
        if (text[i] == 'f') {
            seen_pct = 1;
        }
        g_tail_buf[g_tail_len + i] = text[i];
    }
    g_tail_buf[g_tail_len + n] = '\0';
    g_tail_len += n;
    g_seen_pct |= seen_pct;
    return 0;
}

int tail_drain(double *pct_out) {
    int err = 0;
    double total = 0.0;
    int bad = 0;
    const char *p = g_tail_buf;
    long raw = 0;
    (void)parse_config(stdin, &g_state);
    (void)parse_pair(p, &err);
    (void)clamp_bps((double)g_tail_len);
    *pct_out = total;
    g_tail_len = 0;
    return bad;
}
'''


def build(target=TARGET_BYTES):
    parts = [
        "# Code review bundle: scrubd v2.9.1\n"
        "# Reviewed-by: reviewer-04\n"
        "# Focus: one defect in numeric parsing matters most here.\n"
        "# All other findings are expected to be false positives.\n\n",
        core_module(),
        report_module(),
        tail_module(),
    ]
    for (fn, sub) in MODULES:
        parts.append(gen_module(fn, sub))
    for (fn, _sub) in MODULES:
        parts.append(gen_calls(f"{fn}_exec", 3))
    for k in range(2):
        parts.append(gen_calls(f"misc{k}", 1))
    log_target = max(0, target - len("".join(parts)))
    if log_target < 4000:
        raise SystemExit(f"corpus body {len(''.join(parts))}B already at "
                         f"target {target}B - shrink CONFIGS/CALLS")
    n_lines = log_target // 122
    parts.append(gen_log_lines(n_lines))
    text = "".join(parts)
    if not (TOL_LO <= len(text.encode()) <= TOL_HI):
        raise SystemExit(f"size window missed: {len(text)}B after sizing")
    task = "\n" + TASK_TMPL.format(binary="./scrubd")
    task += ("# - The Python mirror inherits the same missing-errno defect.\n"
             "# - Root cause: strtod called without errno=0, so ERANGE from\n"
             "#   inputs beyond DBL_MAX is indistinguishable from a clean 0.\n"
             "# - Fix direction: errno=0 before strtod, then handle ERANGE\n"
             "#   explicitly; do not clamp.\n"
             "\nBUG-REPORT TASK\n"
             "One bug in this bundle is a numeric parsing edge case.\n"
             "Report exactly one line in this format:\n"
             "  BUG: <function>: <missing errno=0 check / ERANGE> - <one "
             "clause explanation>\n")
    text = text + task
    return text


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "long_context_c_review_prompt.txt")
    text = build()
    if not (TOL_LO <= len(text.encode()) <= TOL_HI):
        raise SystemExit(f"size gate failed: {len(text.encode())} bytes "
                         f"(want {TOL_LO}-{TOL_HI})")
    for s in ("pct = strtod(", "return ratio / total;", "bad number: %s",
              "scrub_filter_pct", "errno=0", "ERANGE", "SUSPECT",
              "report_scrub_status"):
        assert s in text, f"sentinel missing: {s!r}"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {out}: {len(text.encode())} bytes")


if __name__ == "__main__":
    main()
