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

enum { G_EOT, G_IM_START, G_IM_END, G_CALL_OPEN, G_CALL_CLOSE,
       G_RESP_OPEN, G_RESP_CLOSE, G_THINK_OPEN, G_THINK_CLOSE, G_N };

static const char *const grammar[G_N] = {
    "<" "\x7c" "endoftext" "\x7c" ">",
    "<" "\x7c" "im_start" "\x7c" ">",
    "<" "\x7c" "im_end" "\x7c" ">",
    "<" "tool_call" ">", "</" "tool_call" ">",
    "<" "tool_response" ">", "</" "tool_response" ">",
    "<" "think" ">", "</" "think" ">",
};

typedef struct { char *p; size_t len, cap; } sink;

static void put(sink *s, const void *p, size_t n) {
    if (s->len + n > s->cap) {
        s->cap = (s->len + n) * 2 + 4096;
        s->p = realloc(s->p, s->cap);
    }
    memcpy(s->p + s->len, p, n);
    s->len += n;
}

static void put_u32(sink *s, uint32_t v) { put(s, &v, 4); }
static void put_u64(sink *s, uint64_t v) { put(s, &v, 8); }

static void put_str(sink *s, const char *v) {
    put_u64(s, (uint64_t)strlen(v));
    put(s, v, strlen(v));
}

static void put_key(sink *s, const char *key, uint32_t type) {
    put_str(s, key);
    put_u32(s, type);
}

#define TYPE_UINT32 4
#define TYPE_STRING 8
#define TYPE_ARRAY  9

static void write_gguf(const char *path, const char *pre,
                       const char *const *tokens, size_t n_named,
                       size_t n_tokens,
                       const char *const *merges, size_t n_merges,
                       int grammar_at[G_N]) {
    sink s = {0};
    put(&s, "GGUF", 4);
    put_u32(&s, 3);
    put_u64(&s, 0);
    put_u64(&s, 5);

    put_key(&s, "general.architecture", TYPE_STRING);
    put_str(&s, "testarch");

    put_key(&s, "general.alignment", TYPE_UINT32);
    put_u32(&s, 32);

    put_key(&s, "tokenizer.ggml.pre", TYPE_STRING);
    put_str(&s, pre);

    put_key(&s, "tokenizer.ggml.tokens", TYPE_ARRAY);
    put_u32(&s, TYPE_STRING);
    put_u64(&s, (uint64_t)n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        const char *forced = NULL;
        for (int g = 0; g < G_N; g++)
            if (grammar_at[g] == (int)i) forced = grammar[g];
        const char *named = i < n_named && tokens ? tokens[i] : NULL;
        put_str(&s, forced ? forced : (named ? named : "x"));
    }

    put_key(&s, "tokenizer.ggml.merges", TYPE_ARRAY);
    put_u32(&s, TYPE_STRING);
    put_u64(&s, (uint64_t)n_merges);
    for (size_t i = 0; i < n_merges; i++) {
        char buf[32];
        snprintf(buf, sizeof buf, "%s%d",
                 i < n_merges && merges ? merges[i] : "a", (int)i);
        put_str(&s, buf);
    }

    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); failures++; return; }
    if (s.len && fwrite(s.p, 1, s.len, f) != s.len) failures++;
    fclose(f);
    free(s.p);
}

static const char *const kTokensA[] = { "hello", "world", " ", "the", "cat" };
static const char *const kTokensB[] = { "hello", "world", " ", "the", "dog" };
static const char *const kMerges[]  = { "a b", "c d", "e f" };

static ds4_spec_tokenizer_check verdict(const char *a, const char *b,
                                        char *msg, size_t msglen) {
    return ds4_spec_prefill_check_tokenizers(a, b, msg, msglen);
}

static void part1_synthetic(void) {
    char dir[] = "/tmp/ds4_toktest_XXXXXX";
    char *base = mkdtemp(dir);
    if (!base) { printf("mkdtemp failed\n"); failures++; return; }
    char a[512], b[512], msg[1024];
    int grammar_ids[G_N];
    const size_t n = 256;
    for (int g = 0; g < G_N; g++) grammar_ids[g] = (int)(n - G_N + g);

    snprintf(a, sizeof a, "%s/a.gguf", base);
    snprintf(b, sizeof b, "%s/b.gguf", base);

    write_gguf(a, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    write_gguf(b, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MATCH &&
       strstr(msg, "share one tokenizer"),
       "identical tokenizers match");

    write_gguf(b, "qwen35", kTokensB, 5, n, kMerges, 3, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MATCH &&
       strstr(msg, "1 non-grammar slots differ"),
       "a non-grammar id difference is tolerated and reported");

    write_gguf(b, "qwen35", kTokensA, 5, n, kMerges, 2, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MISMATCH &&
       strstr(msg, "merge tables differ"),
       "different merge tables refuse");

    grammar_ids[G_IM_START] = 7;
    write_gguf(b, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    grammar_ids[G_IM_START] = (int)(n - G_N + G_IM_START);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MISMATCH &&
       strstr(msg, "turn opener"),
       "a moved chat grammar id refuses and names it");

    for (int g = 0; g < G_N; g++) grammar_ids[g] = -1;
    write_gguf(b, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MISMATCH,
       "a vocabulary without the chat grammar refuses");
    for (int g = 0; g < G_N; g++) grammar_ids[g] = (int)(n - G_N + g);

    write_gguf(b, "deepseek-v3", kTokensA, 5, n, kMerges, 3, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_CROSS_FAMILY &&
       strstr(msg, "compresses bytes only"),
       "a different pre-tokenizer family is allowed");

    write_gguf(b, "qwen35", kTokensA, 5, n - 1, kMerges, 3, grammar_ids);
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_MISMATCH &&
       strstr(msg, "vocabularies differ in size"),
       "a different vocabulary size refuses");

    msg[0] = 0;
    ok(verdict("/no/such/draft.gguf", a, msg, sizeof msg)
           == DS4_SPEC_TOKENIZERS_UNKNOWN && msg[0],
       "a missing draft warns without refusing");
    snprintf(a, sizeof a, "%s/junk.gguf", base);
    FILE *junk = fopen(a, "wb");
    if (junk) { fputs("not a gguf file at all", junk); fclose(junk); }
    msg[0] = 0;
    ok(verdict(a, b, msg, sizeof msg) == DS4_SPEC_TOKENIZERS_UNKNOWN,
       "a file that is not GGUF warns without refusing");
    msg[0] = 0;
    ok(ds4_spec_prefill_check_tokenizers(NULL, b, msg, sizeof msg)
           == DS4_SPEC_TOKENIZERS_UNKNOWN,
       "a null path is unknown, not a crash");
    msg[0] = 0;
    verdict(a, b, msg, sizeof msg);
    write_gguf(b, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    grammar_ids[G_IM_END] = 3;
    write_gguf(a, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    msg[0] = 0;
    verdict(a, b, msg, sizeof msg);
    ok(!strstr(msg, "\x7c"), "the refusal message carries no control token");

    ds4_spec_prefill_options o;
    ds4_spec_prefill_options_init(&o);
    o.enabled = true;
    char gate[512];
    char good[512], bad[512];
    snprintf(good, sizeof good, "%s/good.gguf", base);
    snprintf(bad, sizeof bad, "%s/bad.gguf", base);
    for (int g = 0; g < G_N; g++) grammar_ids[g] = (int)(n - G_N + g);
    write_gguf(good, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    grammar_ids[G_RESP_OPEN] = 11;
    write_gguf(bad, "qwen35", kTokensA, 5, n, kMerges, 3, grammar_ids);
    grammar_ids[G_RESP_OPEN] = (int)(n - G_N + G_RESP_OPEN);

    snprintf(o.draft_model, sizeof o.draft_model, "%s", good);
    gate[0] = 0;
    ok(!ds4_spec_prefill_tokenizer_gate(&o, bad, gate, sizeof gate) && gate[0],
       "the front-end gate refuses a mismatched pairing");
    gate[0] = 0;
    ok(ds4_spec_prefill_tokenizer_gate(&o, good, gate, sizeof gate) && gate[0],
       "the front-end gate lets a matching pairing start with a note");
    o.enabled = false;
    gate[0] = 0;
    ok(ds4_spec_prefill_tokenizer_gate(&o, "/no/such/model.gguf",
                                       gate, sizeof gate) && !gate[0],
       "a disabled feature is never judged");

    char orig_a[512];
    snprintf(orig_a, sizeof orig_a, "%s/a.gguf", base);
    unlink(orig_a);
    unlink(b);
    unlink(a);
    unlink(good);
    unlink(bad);
    ok(rmdir(base) == 0, "temporary tokenizer test directory cleaned up");
}

static int part2_real(const char *draft, const char *target,
                      const char *expect) {
    char msg[1024] = "";
    ds4_spec_tokenizer_check rc = verdict(draft, target, msg, sizeof msg);
    const char *label =
        rc == DS4_SPEC_TOKENIZERS_MATCH ? "match" :
        rc == DS4_SPEC_TOKENIZERS_CROSS_FAMILY ? "cross" :
        rc == DS4_SPEC_TOKENIZERS_MISMATCH ? "mismatch" : "unknown";
    printf("  real pair: %s\n", msg);
    ok(!strcmp(label, expect), "real pair has the expected verdict");
    return rc == DS4_SPEC_TOKENIZERS_MISMATCH;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *draft = NULL, *target = NULL, *expect = "match";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft = argv[++i];
        else if (!strcmp(argv[i], "--target") && i + 1 < argc) target = argv[++i];
        else if (!strcmp(argv[i], "--expect") && i + 1 < argc) expect = argv[++i];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }

    part1_synthetic();
    if (draft && target) {
        printf("\n");
        part2_real(draft, target, expect);
    }
    printf("\n%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
