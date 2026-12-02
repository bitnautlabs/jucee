#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_spec_prefill.h"

static int failures;

static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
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

static void part1_offline(void) {
    char err[256] = "";
    ds4_spec_prefill_options o;

    ds4_spec_prefill_options_init(&o);
    ok(o.max_bytes == 2400000, "init gives the ceiling a protective default");
    ok(o.max_bytes > o.min_bytes, "the ceiling sits above the floor");

    ok(ds4_spec_prefill_parse_cli_arg("--spec-prefill-max-bytes", &(int){0}, 2,
                                      (char *[]){ "--spec-prefill-max-bytes",
                                                  "5000" }, &o, err,
                                      sizeof err) == DS4_SPEC_PREFILL_CLI_MATCHED &&
       o.max_bytes == 5000, "--spec-prefill-max-bytes parses");

    ds4_spec_prefill_options_init(&o);
    ok(ds4_spec_prefill_parse_cli_arg("--spec-prefill-max-bytes", &(int){0}, 2,
                                      (char *[]){ "--spec-prefill-max-bytes",
                                                  "0" }, &o, err,
                                      sizeof err) == DS4_SPEC_PREFILL_CLI_MATCHED &&
       o.max_bytes == 0, "0 is accepted and disables the ceiling");

    ds4_spec_prefill_options_init(&o);
    o.target_context = 393216;
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 393216,
       "the draft window follows a 393216-token target");

    ds4_spec_prefill_options_init(&o);
    o.target_context = 1048576;
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 1048576, "the draft window follows a 1M target");

    char gguf[128];
    snprintf(gguf, sizeof gguf, "/tmp/ds4-limits-%d.gguf", (int)getpid());
    ok(write_uint_gguf(gguf, "qwen35.context_length", 10, 458752),
       "wrote a draft declaring a 458752 window");
    ds4_spec_prefill_options_init(&o);
    snprintf(o.draft_model, sizeof o.draft_model, "%s", gguf);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 458752,
       "with no served context the draft's own window is used");

    ds4_spec_prefill_options_init(&o);
    o.target_context = 1048576;
    o.draft_context = 262144;
    o.draft_context_set = true;
    snprintf(o.draft_model, sizeof o.draft_model, "%s", gguf);
    ds4_spec_prefill_resolve_paths(&o);
    ok(o.draft_context == 262144,
       "an explicit --spec-prefill-draft-ctx beats the served context");

    unlink(gguf);
}

static void part2_ceiling(const char *model) {
    static char prompt[8192];
    size_t n = 0;
    n += (size_t)snprintf(prompt + n, sizeof prompt - n,
        "<|im_start|>system\nYou are helpful.\n<|im_end|>\n");
    for (int i = 0; i < 20 && n < sizeof prompt - 512; i++)
        n += (size_t)snprintf(prompt + n, sizeof prompt - n,
            "<|im_start|>user\nMessage %d: %s\n<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nok\n</think>\n<|im_end|>\n",
            i, "the quick brown fox jumps over the lazy dog at length");
    n += (size_t)snprintf(prompt + n, sizeof prompt - n,
        "<|im_start|>user\nSummarise.\n<|im_end|>\n<|im_start|>assistant\n<think>\n");

    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.enabled = true;
    snprintf(o.draft_model, sizeof o.draft_model, "%s", model);
    o.syntax = DS4_SPEC_PREFILL_SYNTAX_QWEN;
    o.min_bytes = 1;
    o.max_bytes = 1024;

    char err[256] = "";
    char *out = NULL;
    ds4_spec_prefill_stats st;
    memset(&st, 0, sizeof st);
    ds4_spec_prefill_result rc = ds4_spec_prefill_compress(
        &o, prompt, NULL, &out, &st, err, sizeof err);
    ok(rc == DS4_SPEC_PREFILL_OK && st.skipped && st.over_max && !out,
       "over the ceiling: skipped, marked, prompt unchanged");
    free(out);
    out = NULL;

    o.max_bytes = 0;
    memset(&st, 0, sizeof st);
    err[0] = '\0';
    rc = ds4_spec_prefill_compress(&o, prompt, NULL, &out, &st, err, sizeof err);
    ok(!st.over_max, "with the ceiling disabled nothing is marked over_max");
    free(out);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    part1_offline();

    if (argc > 1) {
        printf("\n");
        part2_ceiling(argv[1]);
    } else {
        printf("\n(no draft model given; the ceiling itself was not exercised)\n");
    }

    if (failures) {
        printf("\n%d failure(s)\n", failures);
        return 1;
    }
    printf("\nPASS\n");
    return 0;
}
