#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_spec_prefill.h"
#include "ds4_qwen_lifecycle.h"
#include "ds4_qwen_scorer.h"

static int failures;

static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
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

static ds4_spec_prefill_cli_result feed(ds4_spec_prefill_options *o,
                                        const char *a1, const char *a2,
                                        char *err, size_t errlen) {
    char *argv[2];
    argv[0] = (char *)a1;
    argv[1] = (char *)(a2 ? a2 : "");
    int index = 0;
    return ds4_spec_prefill_parse_cli_arg(a1, &index, a2 ? 2 : 1, argv,
                                          o, err, errlen);
}

static int write_uint_gguf(const char *path, const char *key,
                           uint32_t gguf_type, uint64_t value) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    const char magic[4] = { 'G', 'G', 'U', 'F' };
    const uint32_t version = 3;
    const uint64_t n_tensors = 0, n_kv = 1, klen = (uint64_t)strlen(key);
    int wrote =
        fwrite(magic, 1, 4, f) == 4 &&
        fwrite(&version, 4, 1, f) == 1 &&
        fwrite(&n_tensors, 8, 1, f) == 1 &&
        fwrite(&n_kv, 8, 1, f) == 1 &&
        fwrite(&klen, 8, 1, f) == 1 &&
        fwrite(key, 1, (size_t)klen, f) == (size_t)klen &&
        fwrite(&gguf_type, 4, 1, f) == 1;
    if (wrote)
        wrote = gguf_type == 4 ? fwrite(&value, 4, 1, f) == 1
                               : fwrite(&value, 8, 1, f) == 1;
    fclose(f);
    return wrote;
}

static void part1_cli(void) {
    char err[256] = "";
    ds4_spec_prefill_options o;

    ds4_spec_prefill_options_init(&o);
    ok(!o.draft_model[0], "init leaves the draft model unset");
    ok(o.enabled == false, "init defaults disabled");

    ok(feed(&o, "--spec-prefill-mlx", NULL, err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_NO_MATCH,
       "--spec-prefill-mlx is gone (Phase 6)");
    ok(feed(&o, "--spec-prefill-native", NULL, err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_NO_MATCH,
       "--spec-prefill-native is gone (Phase 6)");
    ok(feed(&o, "--spec-prefill-scorer", "native", err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_NO_MATCH,
       "--spec-prefill-scorer is gone (Phase 6)");
    ok(feed(&o, "--spec-prefill-python", "/bin/sh", err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_NO_MATCH,
       "--spec-prefill-python is gone (Phase 6)");

    ds4_spec_prefill_options_init(&o);
    const char *argv3[3] = { "--spec-prefill", "--spec-prefill-chunk", "0" };
    int idx = 1;
    ok(ds4_spec_prefill_parse_cli_arg(argv3[1], &idx, 3, (char **)argv3,
                                      &o, err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_ERROR,
       "bad chunk still errors");

    ds4_spec_prefill_options_init(&o);
    ds4_spec_prefill_resolve_paths(&o);
    ok(strstr(o.draft_model, "Qwen3.5-0.8B-Q4_K_M.gguf") != NULL,
       "default draft model is the GGUF");

    ds4_spec_prefill_options_init(&o);
    snprintf(o.draft_model, sizeof o.draft_model, "/tmp/custom-model.gguf");
    ds4_spec_prefill_resolve_paths(&o);
    ok(!strcmp(o.draft_model, "/private/tmp/custom-model.gguf") ||
       !strcmp(o.draft_model, "/tmp/custom-model.gguf"),
       "explicit model survives resolve");

    char ctx_gguf[128], ctx_gguf32[128];
    snprintf(ctx_gguf, sizeof ctx_gguf, "/tmp/ds4-draft-ctx-%d.gguf",
             (int)getpid());
    snprintf(ctx_gguf32, sizeof ctx_gguf32, "/tmp/ds4-draft-ctx32-%d.gguf",
             (int)getpid());
    ok(write_uint_gguf(ctx_gguf, "qwen35.context_length", 10, 393216),
       "wrote a draft GGUF declaring a 393216 context (UINT64)");
    ok(write_uint_gguf(ctx_gguf32, "qwen35.context_length", 4, 458752),
       "wrote a draft GGUF declaring a 458752 context (UINT32)");

    ds4_spec_prefill_options_init(&o);
    ok(o.draft_context == 262144 && !o.draft_context_set,
       "init keeps the compiled-in draft context fallback");
    snprintf(o.draft_model, sizeof o.draft_model, "%s", ctx_gguf);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 393216,
       "resolve_paths takes a UINT64 draft context from the file");

    ds4_spec_prefill_options_init(&o);
    snprintf(o.draft_model, sizeof o.draft_model, "%s", ctx_gguf32);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 458752,
       "resolve_paths takes a UINT32 draft context from the file");

    ds4_spec_prefill_options_init(&o);
    ok(feed(&o, "--spec-prefill-draft-ctx", "524288", err, sizeof err)
           == DS4_SPEC_PREFILL_CLI_MATCHED && o.draft_context_set,
       "--spec-prefill-draft-ctx records an explicit choice");
    snprintf(o.draft_model, sizeof o.draft_model, "%s", ctx_gguf);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 524288,
       "an explicit draft context survives resolve");

    ds4_spec_prefill_options_init(&o);
    snprintf(o.draft_model, sizeof o.draft_model, "/no/such/draft.gguf");
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 262144, "an unreadable draft keeps the fallback");

    const char *nokey = "/tmp/ds4-draft-nokey.gguf";
    ok(write_uint_gguf(nokey, "qwen35.block_count", 4, 24),
       "wrote a draft GGUF without a context length");
    ds4_spec_prefill_options_init(&o);
    snprintf(o.draft_model, sizeof o.draft_model, "%s", nokey);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 262144, "a draft without the key keeps the fallback");
    unlink(nokey);
    unlink(ctx_gguf32);
    unlink(ctx_gguf);

    ds4_spec_prefill_options_init(&o);
    o.enabled = true;
    snprintf(o.draft_model, sizeof o.draft_model, "/no/such/model.gguf");
    char *cp0 = NULL;
    ds4_spec_prefill_stats st0;
    char err0[256] = "";
    ok(ds4_spec_prefill_compress(&o, "x", NULL, &cp0, &st0, err0, sizeof err0)
           == DS4_SPEC_PREFILL_OK && !cp0 && st0.skipped &&
           st0.backend_unavailable,
       "unavailable backend fails open as a skip");
}

static void test_commit_boundary(void) {
    ds4_qwen_message msgs[3];
    memset(msgs, 0, sizeof(msgs));
    const size_t tstart[3] = {0, 100, 200};
    const size_t tend[3] = {100, 200, 300};
    const size_t dstart[3] = {0, 120, 260};
    const size_t dend[3] = {120, 260, 420};
    for (int i = 0; i < 3; i++) {
        msgs[i].role = DS4_QWEN_ROLE_USER;
        msgs[i].target_start = tstart[i];
        msgs[i].target_end = tend[i];
        msgs[i].draft_start = dstart[i];
        msgs[i].draft_end = dend[i];
    }
    ds4_qwen_parsed parsed;
    memset(&parsed, 0, sizeof(parsed));
    parsed.messages = msgs;
    parsed.n_messages = 3;
    const uint64_t ends[8] = {30, 60, 90, 120, 150, 210, 260, 380};

    ok(ds4_qwen_commit_boundary(&parsed, ends, 8, 0) == 8,
       "commit boundary: no protected prefix caps nothing");
    ok(ds4_qwen_commit_boundary(&parsed, ends, 8, 50) == 0,
       "commit boundary: a prefix inside no message commits nothing");
    ok(ds4_qwen_commit_boundary(&parsed, ends, 8, 100) == 4,
       "commit boundary: stops at the last protected message");
    ok(ds4_qwen_commit_boundary(&parsed, ends, 8, 200) == 7,
       "commit boundary: a longer prefix commits more messages");
    ok(ds4_qwen_commit_boundary(&parsed, ends, 8, 4096) == 8,
       "commit boundary: a prefix past the transcript commits everything");
}

static ds4_qwen_lifecycle *open_direct(const ds4_spec_prefill_options *o) {
    ds4_qwen_lifecycle_options lo;
    memset(&lo, 0, sizeof lo);
    lo.model_path = o->draft_model;
    lo.prefill_chunk = (uint32_t)o->draft_batch;
    lo.lookahead = (uint32_t)o->lookahead;
    lo.context_limit = (uint32_t)o->draft_context;
    lo.pool = o->pool;
    lo.chunk_size = o->chunk;
    lo.keep = (float)o->keep;
    lo.delimiter = o->delimiter;
    lo.reuse = false;
    return ds4_qwen_lifecycle_open(&lo);
}

static char *run_direct(const ds4_spec_prefill_options *o,
                        const char *prompt) {
    char *out = NULL;
    ds4_qwen_lifecycle *lc = open_direct(o);
    if (!lc) return NULL;
    ds4_qwen_request req;
    memset(&req, 0, sizeof req);
    if (ds4_qwen_lifecycle_request(lc, prompt, NULL,
                                   (ds4_qwen_syntax)o->syntax, 0,
                                   NULL, NULL, 0,
                                   NULL, NULL, &req) == DS4_QWEN_LIFECYCLE_OK &&
        req.selection.compressed)
        out = strdup(req.selection.compressed);
    ds4_qwen_request_free(&req);
    ds4_qwen_lifecycle_close(lc);
    return out;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model = argc > 1 ? argv[1] : "gguf/Qwen3.5-0.8B-Q4_K_M.gguf";
    const char *fixture = "tests/tmp_long_multi.txt";
    ds4_spec_prefill_syntax syntax = DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--fixture") && i + 1 < argc) {
            fixture = argv[++i];
        } else if (!strcmp(argv[i], "--syntax") && i + 1 < argc) {
            const char *name = argv[++i];
            if (!strcmp(name, "deepseek"))
                syntax = DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK;
            else if (!strcmp(name, "glm"))
                syntax = DS4_SPEC_PREFILL_SYNTAX_GLM;
            else if (!strcmp(name, "qwen"))
                syntax = DS4_SPEC_PREFILL_SYNTAX_QWEN;
            else if (!strcmp(name, "hy4"))
                syntax = DS4_SPEC_PREFILL_SYNTAX_HY4;
            else { fprintf(stderr, "unknown syntax %s\n", name); return 2; }
        } else {
            fprintf(stderr, "unknown arg %s\n", argv[i]);
            return 2;
        }
    }

    part1_cli();
    test_commit_boundary();
    printf("\n");

    size_t plen = 0;
    char *prompt = read_file(fixture, &plen);
    if (!prompt) {
        fprintf(stderr, "fixture unavailable: %s\n", fixture);
        return failures ? 1 : 2;
    }

    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.enabled = true;
    snprintf(o.draft_model, sizeof o.draft_model, "%s", model);
    o.syntax = syntax;
    o.min_bytes = 1024;
    ds4_spec_prefill_resolve_paths(&o);

    ds4_spec_prefill_options bad = o;
    snprintf(bad.draft_model, sizeof bad.draft_model, "/no/such/model.gguf");
    char *cp = NULL;
    ds4_spec_prefill_stats st;
    char err[512] = "";
    ok(ds4_spec_prefill_compress(&bad, prompt, NULL, &cp, &st,
                                err, sizeof err)
           == DS4_SPEC_PREFILL_OK && !cp && st.skipped &&
           st.backend_unavailable,
       "missing GGUF fails open as a clean skip");

    double t0;
    (void)t0;
    char *via_front = NULL;
    ds4_spec_prefill_result rc = ds4_spec_prefill_compress(
        &o, prompt, NULL, &via_front, &st, err, sizeof err);
    ok(rc == DS4_SPEC_PREFILL_OK && via_front && !st.skipped &&
       st.seconds > 0.0, "native compress through front end succeeds");
    printf("  front end: out=%zu bytes in %.3fs\n", st.output_bytes,
           st.seconds);

    char *again = NULL;
    ds4_spec_prefill_stats st2;
    rc = ds4_spec_prefill_compress(&o, prompt, NULL, &again, &st2,
                                  err, sizeof err);
    ok(rc == DS4_SPEC_PREFILL_OK && again &&
       !strcmp(again, via_front),
       "resident second request is byte-identical");

    char *direct = run_direct(&o, prompt);
    ok(direct && !strcmp(direct, via_front),
       "front-end output matches direct lifecycle byte-for-byte");

    ds4_spec_prefill_options lm = o;
    lm.last_message_only = true;
    char *lm_out = NULL;
    ds4_spec_prefill_stats lm_st;
    rc = ds4_spec_prefill_compress(&lm, prompt, NULL, &lm_out, &lm_st,
                                  err, sizeof err);
    int policy_ok = rc == DS4_SPEC_PREFILL_OK &&
        (lm_out ? strcmp(lm_out, via_front) != 0 : lm_st.skipped);
    ok(policy_ok, "last_message_only policy is honored end-to-end");
    printf("  last_message_only: out=%s bytes=%zu skipped=%d\n",
           lm_out ? "trimmed" : "unchanged(skip)", lm_st.output_bytes,
           (int)lm_st.skipped);

    free(via_front); free(again); free(direct); free(lm_out); free(prompt);
    ds4_spec_prefill_shutdown();

    printf("\n%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
