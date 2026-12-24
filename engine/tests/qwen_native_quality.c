#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4.h"
#include "ds4_qwen_runtime.h"
#include "ds4_qwen_scorer.h"

typedef struct {
    const char *model;
    const char *prompt_file;
    const char *out_file;
    const char *scores_file;
    ds4_qwen_syntax syntax;
    uint32_t lookahead;
    uint32_t prefill_chunk;
    uint32_t repeat_score;
    int corrupt_reuse;
    int pool;
    int chunk;
    float keep;
    size_t protect_prefix;
    bool last_message_only;
    const char *delimiter;
} options;

static void usage(const char *program) {
    fprintf(stderr,
        "usage: %s --model GGUF --prompt-file FILE --out FILE --scores FILE "
        "[--target-syntax auto|deepseek|glm] [--lookahead N] "
        "[--prefill-chunk N] [--repeat-score N] [--pool N] [--chunk N] [--keep F] "
        "[--protect-prefix-bytes N] [--last-message-only] "
        "[--delimiter TEXT]\n", program);
}

static int parse_u32(const char *text, uint32_t *out) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || !end || *end || value > UINT32_MAX) return -1;
    *out = (uint32_t)value;
    return 0;
}

static int parse_size(const char *text, size_t *out) {
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno || !end || *end || value > SIZE_MAX) return -1;
    *out = (size_t)value;
    return 0;
}

static int parse_args(int argc, char **argv, options *o) {
    memset(o, 0, sizeof(*o));
    o->syntax = DS4_QWEN_SYNTAX_AUTO;
    o->lookahead = 8;
    o->prefill_chunk = 2048;
    o->pool = 13;
    o->chunk = 32;
    o->keep = 0.25f;
    o->delimiter = "[...]";
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
#define VALUE() ((i + 1 < argc) ? argv[++i] : NULL)
        const char *value = NULL;
        if (!strcmp(arg, "--model")) o->model = VALUE();
        else if (!strcmp(arg, "--prompt-file")) o->prompt_file = VALUE();
        else if (!strcmp(arg, "--out")) o->out_file = VALUE();
        else if (!strcmp(arg, "--scores")) o->scores_file = VALUE();
        else if (!strcmp(arg, "--delimiter")) o->delimiter = VALUE();
        else if (!strcmp(arg, "--last-message-only")) o->last_message_only = true;
        else if (!strcmp(arg, "--target-syntax")) {
            value = VALUE();
            if (!value) return -1;
            if (!strcmp(value, "auto")) o->syntax = DS4_QWEN_SYNTAX_AUTO;
            else if (!strcmp(value, "deepseek"))
                o->syntax = DS4_QWEN_SYNTAX_DEEPSEEK;
            else if (!strcmp(value, "glm")) o->syntax = DS4_QWEN_SYNTAX_GLM;
            else return -1;
        } else if (!strcmp(arg, "--repeat-score")) {
            value = VALUE(); if (!value || parse_u32(value, &o->repeat_score)) return -1;
        } else if (!strcmp(arg, "--corrupt-reuse")) {
            o->corrupt_reuse = 1;
        } else if (!strcmp(arg, "--lookahead")) {
            value = VALUE(); if (!value || parse_u32(value, &o->lookahead)) return -1;
        } else if (!strcmp(arg, "--prefill-chunk")) {
            value = VALUE(); if (!value || parse_u32(value, &o->prefill_chunk)) return -1;
        } else if (!strcmp(arg, "--pool")) {
            uint32_t v; value = VALUE(); if (!value || parse_u32(value, &v)) return -1;
            o->pool = (int)v;
        } else if (!strcmp(arg, "--chunk")) {
            uint32_t v; value = VALUE(); if (!value || parse_u32(value, &v)) return -1;
            o->chunk = (int)v;
        } else if (!strcmp(arg, "--keep")) {
            char *end = NULL; value = VALUE(); if (!value) return -1;
            o->keep = strtof(value, &end); if (!end || *end) return -1;
        } else if (!strcmp(arg, "--protect-prefix-bytes")) {
            value = VALUE(); if (!value || parse_size(value, &o->protect_prefix)) return -1;
        } else return -1;
#undef VALUE
    }
    return (!o->model || !o->prompt_file || !o->out_file || !o->scores_file ||
            !o->delimiter || o->lookahead == 0 || o->prefill_chunk == 0 ||
            o->pool < 1 || !(o->pool & 1) || o->chunk < 1 ||
            !(o->keep > 0.0f && o->keep <= 1.0f)) ? -1 : 0;
}

static char *read_file(const char *path, size_t *length) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long end = ftell(fp);
    if (end < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *data = (char *)malloc((size_t)end + 1);
    if (!data) { fclose(fp); return NULL; }
    size_t n = fread(data, 1, (size_t)end, fp);
    if (n != (size_t)end || ferror(fp)) { free(data); fclose(fp); return NULL; }
    fclose(fp);
    data[n] = '\0';
    *length = n;
    return data;
}

static int write_file(const char *path, const void *data, size_t length) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    int ok = fwrite(data, 1, length, fp) == length && fclose(fp) == 0;
    return ok ? 0 : -1;
}

static void json_string(FILE *fp, const char *text) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        switch (*p) {
        case '"': fputs("\\\"", fp); break;
        case '\\': fputs("\\\\", fp); break;
        case '\b': fputs("\\b", fp); break;
        case '\f': fputs("\\f", fp); break;
        case '\n': fputs("\\n", fp); break;
        case '\r': fputs("\\r", fp); break;
        case '\t': fputs("\\t", fp); break;
        default:
            if (*p < 0x20) fprintf(fp, "\\u%04x", *p);
            else fputc(*p, fp);
        }
    }
    fputc('"', fp);
}

static void json_ints(FILE *fp, const int *values, int count) {
    fputc('[', fp);
    for (int i = 0; i < count; i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "%d", values[i]);
    }
    fputc(']', fp);
}

static int write_importance(const char *scores_file,
                           const ds4_qwen_score_result *score) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s.importance.txt", scores_file) >=
        (int)sizeof(path)) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    for (uint32_t i = 0; i < score->prompt_tokens; i++)
        fprintf(fp, "%.9g\n", score->importance[i]);
    return fclose(fp) == 0 ? 0 : -1;
}

static int write_scores(const options *o, const ds4_qwen_parsed *parsed,
                        const ds4_qwen_score_result *score,
                        const ds4_qwen_selection *selection,
                        const char *lookahead_text) {
    FILE *fp = fopen(o->scores_file, "wb");
    if (!fp) return -1;
    fputs("{\n  \"model\": ", fp); json_string(fp, o->model);
    fprintf(fp,
        ",\n  \"backend\": \"native-metal\",\n"
        "  \"offset_units\": \"utf8-bytes\",\n"
        "  \"draft_prompt_tokens\": %u,\n"
        "  \"source_tokens\": %d,\n"
        "  \"prompt_format\": ",
        score->prompt_tokens, selection->source_tokens);
    json_string(fp, parsed->format);
    fprintf(fp, ",\n  \"scope\": \"%s\",\n  \"protect_prefix_bytes\": %zu,\n",
            o->last_message_only ? "last-message" : "all-content",
            o->protect_prefix);
    fputs("  \"lookahead_ids\": ", fp);
    json_ints(fp, score->lookahead_ids, (int)score->n_lookahead);
    fputs(",\n  \"lookahead_text\": ", fp); json_string(fp, lookahead_text);
    fprintf(fp,
        ",\n  \"pool\": %d,\n  \"chunk_size\": %d,\n"
        "  \"chunks\": %d,\n  \"selected_chunks\": ",
        o->pool, o->chunk, selection->n_chunks);
    json_ints(fp, selection->selected_chunks, selection->n_selected);
    fputs(",\n  \"forced_chunks\": ", fp);
    json_ints(fp, selection->forced_chunks, selection->n_forced);
    fputs(",\n  \"chunks_detail\": [", fp);
    for (int i = 0; i < selection->n_chunks; i++) {
        const ds4_qwen_chunk *c = &selection->chunks[i];
        if (i) fputc(',', fp);
        fprintf(fp,
            "\n    {\"message\":%d,\"token_start\":%d,\"token_end\":%d,"
            "\"text_start\":%zu,\"text_end\":%zu,\"score\":%.9g,"
            "\"forced\":%s}",
            c->message, c->token_start, c->token_end,
            c->text_start, c->text_end, c->score,
            c->forced ? "true" : "false");
    }
    fputs("\n  ],\n  \"structural_spans\": [],\n  \"output_spans\": [", fp);
    for (int i = 0; i < selection->n_spans; i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "[%zu,%zu]", selection->span_starts[i],
                selection->span_ends[i]);
    }
    fprintf(fp,
        "],\n  \"timing\": {\"prefill_seconds\":%.6f,"
        "\"lookahead_seconds\":%.6f},\n"
        "  \"memory\": {\"mapped_weight_bytes\":%llu,\"kv_bytes\":%llu,"
        "\"recurrent_bytes\":%llu,\"workspace_bytes\":%llu}\n}\n",
        score->prefill_seconds, score->lookahead_seconds,
        (unsigned long long)score->mapped_weight_bytes,
        (unsigned long long)score->kv_bytes,
        (unsigned long long)score->recurrent_bytes,
        (unsigned long long)score->workspace_bytes);
    return fclose(fp) == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    options o;
    if (parse_args(argc, argv, &o) != 0) { usage(argv[0]); return 2; }
    size_t prompt_len = 0;
    char *prompt = read_file(o.prompt_file, &prompt_len);
    if (!prompt) { perror(o.prompt_file); return 1; }

    ds4_qwen_parsed parsed = {0};
    int *ids = NULL;
    int n_ids = 0;
    size_t stable = 0;
    char *rendered = NULL;
    uint64_t *starts = NULL, *ends = NULL;
    ds4_qwen_runtime *runtime = NULL;
    ds4_qwen_score_result score = {0};
    ds4_qwen_selection selection = {0};
    char *lookahead_text = NULL;
    int result = 1;

    if (ds4_qwen_parse_target(prompt, NULL, o.syntax, &parsed) != 0) {
        fprintf(stderr, "qwen-native-quality: unsupported target transcript\n");
        goto done;
    }
    if (ds4_qwen_draft_map(o.model, prompt, &parsed, &ids, &n_ids, &stable,
                           &rendered, &starts, &ends) != 0) {
        fprintf(stderr, "qwen-native-quality: draft token mapping failed\n");
        goto done;
    }
    if ((uint64_t)n_ids + o.lookahead > UINT32_MAX) goto done;
    ds4_qwen_runtime_options runtime_options = {
        .prefill_chunk = o.prefill_chunk,
        .context_capacity = (uint32_t)n_ids + o.lookahead,
        .stable_tokens = (uint32_t)stable,
    };
    runtime = ds4_qwen_runtime_open(o.model, &runtime_options);
    if (!runtime) goto done;
    if (o.repeat_score < 1) o.repeat_score = 1;
    int rc = DS4_QWEN_RUN_ERROR;
    for (uint32_t rep = 0; rep < o.repeat_score; rep++) {
        ds4_qwen_score_result_free(&score);
        int saved = -1;
        if (o.corrupt_reuse && rep == 1 && stable > 1 &&
            (size_t)stable < (size_t)n_ids) {
            saved = ids[stable / 2];
            ids[stable / 2] = saved + 7;
        }
        rc = ds4_qwen_runtime_score(runtime, ids, (uint32_t)n_ids,
                                    o.lookahead, &score);
        if (saved >= 0) ids[stable / 2] = saved;
        if (rc != DS4_QWEN_RUN_OK) break;
        if (o.repeat_score > 1)
            fprintf(stderr,
                "[sp-native] score-call %u/%u prefill=%.4fs lookahead=%.4fs\n",
                rep + 1u, o.repeat_score,
                score.prefill_seconds, score.lookahead_seconds);
    }
    if (rc != DS4_QWEN_RUN_OK) {
        fprintf(stderr, "qwen-native-quality: scoring failed (%d)\n", rc);
        goto done;
    }
    if (ds4_qwen_select(prompt, &parsed, starts, ends, score.importance, n_ids,
                        o.protect_prefix, NULL, NULL, 0,
                        o.last_message_only, o.pool, o.chunk,
                        o.keep, o.delimiter, &selection) != 0) {
        fprintf(stderr, "qwen-native-quality: selection failed\n");
        goto done;
    }
    if (ds4_decode_text_file(o.model, score.lookahead_ids,
                             (int)score.n_lookahead, &lookahead_text) != 0)
        goto done;
    if (write_file(o.out_file, selection.compressed,
                   selection.compressed_len) != 0 ||
        write_scores(&o, &parsed, &score, &selection, lookahead_text) != 0 ||
        write_importance(o.scores_file, &score) != 0) {
        perror("qwen-native-quality output");
        goto done;
    }
    fprintf(stderr,
        "[sp-native] quality result: %d tokens, %d/%d selected, %d forced, "
        "%zu -> %zu bytes\n",
        n_ids, selection.n_selected, selection.n_chunks,
        selection.n_forced, prompt_len, selection.compressed_len);
    result = 0;

done:
    free(lookahead_text);
    ds4_qwen_selection_free(&selection);
    ds4_qwen_score_result_free(&score);
    ds4_qwen_runtime_close(runtime);
    free(starts); free(ends);
    ds4_qwen_draft_map_free(ids, rendered);
    ds4_qwen_parsed_free(&parsed);
    free(prompt);
    return result;
}
