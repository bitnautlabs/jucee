#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_qwen_lifecycle.h"

#define USER_MARKER "<｜User｜>"

typedef struct {
    const char *model;
    const char *fixture;
    int reuse;
    int json;
} options;

static int parse_args(int argc, char **argv, options *o) {
    if (argc < 2) return -1;
    o->model = argv[1];
    o->fixture = "tests/tmp_long_multi.txt";
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--reuse")) o->reuse = 1;
        else if (!strcmp(argv[i], "--json")) o->json = 1;
        else if (!strcmp(argv[i], "--fixture") && i + 1 < argc)
            o->fixture = argv[++i];
        else return -1;
    }
    return 0;
}

static char *read_file(const char *path, size_t *length) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;
    *length = n;
    return buf;
}

typedef struct {
    char *compressed;
    size_t compressed_len;
    int reuse_hit;
    size_t stable_tokens;
    double prefill_ms;
} outcome;

static int run(ds4_qwen_lifecycle *lc, const char *prompt, size_t len,
               outcome *out) {
    ds4_qwen_request req;
    (void)len;
    memset(out, 0, sizeof(*out));
    memset(&req, 0, sizeof(req));
    int rc = ds4_qwen_lifecycle_request(lc, prompt, NULL, DS4_QWEN_SYNTAX_AUTO,
                                        0, NULL, NULL, 0,
                                        NULL, NULL, &req);
    if (rc != DS4_QWEN_LIFECYCLE_OK) {
        fprintf(stderr, "test_qwen_lifecycle: request failed rc=%d\n", rc);
        ds4_qwen_request_free(&req);
        return -1;
    }
    out->compressed = malloc(req.selection.compressed_len + 1);
    if (!out->compressed) { ds4_qwen_request_free(&req); return -1; }
    memcpy(out->compressed, req.selection.compressed,
           req.selection.compressed_len);
    out->compressed[req.selection.compressed_len] = 0;
    out->compressed_len = req.selection.compressed_len;
    out->reuse_hit = req.reuse_hit;
    out->stable_tokens = req.stable_tokens;
    out->prefill_ms = req.prefill_seconds * 1000.0;
    if (getenv("DS4_LC_HASH")) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < out->compressed_len; i++) {
            h ^= (unsigned char)out->compressed[i];
            h *= 1099511628211ull;
        }
        fprintf(stderr, "LCHASH len=%zu stable=%zu fnv=%016llx\n",
                out->compressed_len, out->stable_tokens,
                (unsigned long long)h);
    }
    ds4_qwen_request_free(&req);
    return 0;
}

static void outcome_free(outcome *o) {
    free(o->compressed);
    o->compressed = NULL;
}

static int same(const outcome *a, const outcome *b) {
    return a->compressed && b->compressed &&
           a->compressed_len == b->compressed_len &&
           memcmp(a->compressed, b->compressed, a->compressed_len) == 0;
}

int main(int argc, char **argv) {
    options o;
    memset(&o, 0, sizeof(o));
    if (parse_args(argc, argv, &o) != 0) {
        fprintf(stderr, "usage: %s MODEL_PATH [--fixture FILE] [--reuse] "
                        "[--json]\n", argv[0]);
        return 2;
    }
    size_t flen = 0;
    char *full = read_file(o.fixture, &flen);
    if (!full) {
        fprintf(stderr, "test_qwen_lifecycle: cannot read %s: %s\n",
                o.fixture, strerror(errno));
        return 1;
    }
    char *last_user = NULL;
    for (char *p = strstr(full, USER_MARKER); p;
         p = strstr(p + strlen(USER_MARKER), USER_MARKER))
        last_user = p;
    if (!last_user || last_user == full) {
        fprintf(stderr, "test_qwen_lifecycle: fixture needs >=2 user turns\n");
        return 1;
    }
    const size_t short_len = (size_t)(last_user - full);
    char *shorter = malloc(short_len + 1);
    if (!shorter) return 1;
    memcpy(shorter, full, short_len);
    shorter[short_len] = 0;

    ds4_qwen_lifecycle_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = o.model;
    opt.prefill_chunk = 2048;
    opt.lookahead = 4;
    opt.pool = 3;
    opt.chunk_size = 32;
    opt.keep = 0.25f;
    opt.delimiter = "[...]";
    opt.reuse = o.reuse;

    int fails = 0;
    outcome r[8];
    memset(r, 0, sizeof(r));
    outcome cold3;
    memset(&cold3, 0, sizeof(cold3));

    ds4_qwen_lifecycle *lc = ds4_qwen_lifecycle_open(&opt);
    if (!lc) { fprintf(stderr, "test_qwen_lifecycle: open failed\n"); return 1; }

    fails |= run(lc, full, flen, &r[1]);
    fails |= run(lc, full, flen, &r[2]);
    fails |= run(lc, shorter, short_len, &r[3]);
    fails |= run(lc, shorter, short_len, &r[4]);
    fails |= run(lc, full, flen, &r[5]);
    fails |= run(lc, shorter, short_len, &r[6]);
    fails |= run(lc, shorter, short_len, &r[7]);

    ds4_qwen_lifecycle *fresh = ds4_qwen_lifecycle_open(&opt);
    if (fresh) {
        fails |= run(fresh, shorter, short_len, &cold3);
        ds4_qwen_lifecycle_close(fresh);
    } else fails++;

    if (fails) {
        fprintf(stderr, "test_qwen_lifecycle: request phase failed\n");
        return 1;
    }

    if (!same(&r[3], &cold3)) {
        fprintf(stderr, "test_qwen_lifecycle: reused R3 != cold R3 (%zu vs %zu)\n",
                r[3].compressed_len, cold3.compressed_len);
        fails++;
    }
    if (!same(&r[1], &r[2])) {
        fprintf(stderr, "test_qwen_lifecycle: warm R2 != cold R1\n");
        fails++;
    }
    if (!same(&r[3], &r[4]) || !same(&r[3], &r[6]) || !same(&r[3], &r[7])) {
        fprintf(stderr, "test_qwen_lifecycle: short outputs diverge\n");
        fails++;
    }
    if (!same(&r[1], &r[5])) {
        fprintf(stderr, "test_qwen_lifecycle: R5 (warm-small full) != R1\n");
        fails++;
    }
    if (o.reuse) {
        struct { int idx; int want; const char *name; } exp[] = {
            {1, 0, "R1 cold"}, {2, 1, "R2 warm"}, {3, 0, "R3 miss"},
            {4, 1, "R4 warm"}, {5, 1, "R5 warm-small"},
            {6, 0, "R6 shrink-miss"}, {7, 1, "R7 warm-recommit"},
        };
        for (unsigned k = 0; k < sizeof(exp) / sizeof(exp[0]); k++) {
            if (r[exp[k].idx].reuse_hit != exp[k].want) {
                fprintf(stderr,
                        "test_qwen_lifecycle: %s expected reuse=%d got %d\n",
                        exp[k].name, exp[k].want, r[exp[k].idx].reuse_hit);
                fails++;
            }
        }
        if (r[3].stable_tokens == 0 ||
            r[3].stable_tokens >= r[1].stable_tokens) {
            fprintf(stderr, "test_qwen_lifecycle: drift must shrink stable "
                    "%zu -> %zu\n", r[1].stable_tokens, r[3].stable_tokens);
            fails++;
        }
        if (r[4].stable_tokens != r[3].stable_tokens ||
            r[6].stable_tokens != r[3].stable_tokens ||
            r[7].stable_tokens != r[3].stable_tokens) {
            fprintf(stderr, "test_qwen_lifecycle: short stable unstable\n");
            fails++;
        }
        if (r[5].stable_tokens != r[1].stable_tokens) {
            fprintf(stderr, "test_qwen_lifecycle: R5 stable %zu != %zu\n",
                    r[5].stable_tokens, r[1].stable_tokens);
            fails++;
        }
    }

    ds4_qwen_lifecycle_close(lc);

    if (o.json) {
        printf("{\n  \"fixture\": \"%s\",\n  \"reuse\": %s,\n", o.fixture,
               o.reuse ? "true" : "false");
        printf("  \"stable\": [%zu,%zu],\n", r[1].stable_tokens,
               r[3].stable_tokens);
        printf("  \"reuse_flags\": [%d,%d,%d,%d,%d,%d,%d],\n",
               r[1].reuse_hit, r[2].reuse_hit, r[3].reuse_hit, r[4].reuse_hit,
               r[5].reuse_hit, r[6].reuse_hit, r[7].reuse_hit);
        printf("  \"prefill_ms\": [%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f],\n",
               r[1].prefill_ms, r[2].prefill_ms, r[3].prefill_ms,
               r[4].prefill_ms, r[5].prefill_ms, r[6].prefill_ms,
               r[7].prefill_ms);
        printf("  \"selection_bytes\": %zu, \"byte_equal\": %s\n}\n",
               r[3].compressed_len, same(&r[3], &cold3) ? "true" : "false");
    } else {
        printf("stable full=%zu short=%zu\n", r[1].stable_tokens,
               r[3].stable_tokens);
        printf("reuse R1=%d R2=%d R3=%d R4=%d R5=%d R6=%d R7=%d\n",
               r[1].reuse_hit, r[2].reuse_hit, r[3].reuse_hit, r[4].reuse_hit,
               r[5].reuse_hit, r[6].reuse_hit, r[7].reuse_hit);
        printf("prefill ms %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
               r[1].prefill_ms, r[2].prefill_ms, r[3].prefill_ms,
               r[4].prefill_ms, r[5].prefill_ms, r[6].prefill_ms,
               r[7].prefill_ms);
    }

    for (int i = 1; i <= 7; i++) outcome_free(&r[i]);
    outcome_free(&cold3);
    free(shorter);
    free(full);

    if (fails) { fprintf(stderr, "test_qwen_lifecycle: FAIL\n"); return 1; }
    printf("test_qwen_lifecycle: PASS\n");
    return 0;
}
