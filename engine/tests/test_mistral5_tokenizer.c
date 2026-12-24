#include "../ds4_unity.c"
#include "../models/mistral5/mistral5_text.h"

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void unescape(char *s) {
    char *out = s;
    for (const char *p = s; *p; p++) {
        if (p[0] == '\\' && p[1] == 'x' && hex_digit(p[2]) >= 0 && hex_digit(p[3]) >= 0) {
            *out++ = (char)(hex_digit(p[2]) * 16 + hex_digit(p[3]));
            p += 3;
        } else if (*p == '\\' && p[1]) {
            p++;
            *out++ = *p == 'n' ? '\n' : *p == 't' ? '\t' : *p == 'r' ? '\r' : *p;
        } else {
            *out++ = *p;
        }
    }
    *out = '\0';
}

static int split_tabs(char *line, char **field, int cap) {
    int n = 0;
    char *p = line;
    while (n < cap) {
        field[n++] = p;
        char *tab = strchr(p, '\t');
        if (!tab) break;
        *tab = '\0';
        p = tab + 1;
    }
    return n;
}

static int parse_ids(const char *s, int *out, int cap) {
    int n = 0;
    while (*s) {
        while (*s == ',' || *s == ' ') s++;
        if (!*s) break;
        char *end = NULL;
        long v = strtol(s, &end, 10);
        if (end == s) return -1;
        if (n >= cap) return -1;
        out[n++] = (int)v;
        s = end;
    }
    return n;
}

static int compare_ids(const char *what, const token_vec *got, const int *want, int nwant) {
    if (got->len != nwant) {
        printf("FAIL %s: got %d tokens, want %d\n", what, got->len, nwant);
        return 1;
    }
    for (int i = 0; i < nwant; i++) {
        if (got->v[i] != want[i]) {
            printf("FAIL %s: token %d is %d, want %d\n", what, i, got->v[i], want[i]);
            return 1;
        }
    }
    return 0;
}

static int pretokenizer_cases(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("FAIL cannot open %s\n", path);
        return 1;
    }
    char line[65536];
    int cases = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\n")] = '\0';
        line[strcspn(line, "\r")] = '\0';
        char *tab = strrchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char *want = tab + 1;
        unescape(line);
        cases++;
        const size_t len = strlen(line);
        size_t pos = 0;
        char got[8192];
        size_t gl = 0;
        got[0] = '\0';
        while (pos < len) {
            size_t end = mistral5_piece_end(line, len, pos);
            if (end <= pos) end = pos + 1;
            gl += (size_t)snprintf(got + gl, sizeof(got) - gl, "%s%llu", gl ? " " : "",
                                   (unsigned long long)(end - pos));
            pos = end;
        }
        if (strcmp(got, want) != 0) {
            failed++;
            printf("FAIL pretokenizer %d: %s\n  regex: %s\n  ours:  %s\n", cases, line, want, got);
        }
    }
    fclose(fp);
    printf("%d pretokenizer cases, %d failed\n", cases, failed);
    return failed;
}

static int tokenizer_cases(const ds4_vocab *vocab, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("FAIL cannot open %s\n", path);
        return 1;
    }
    char line[65536];
    int cases = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\n")] = '\0';
        line[strcspn(line, "\r")] = '\0';
        char *tab = strrchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char *want = tab + 1;
        unescape(line);
        int ids[8192];
        const int nwant = parse_ids(want, ids, (int)(sizeof(ids) / sizeof(ids[0])));
        if (nwant < 0) {
            printf("FAIL tokenizer case %d has malformed ids\n", cases + 1);
            failed++;
            continue;
        }
        token_vec out = {0};
        out.has_offsets = true;
        mistral5_tokenize_text(vocab, line, 0, &out);
        cases++;
        if (compare_ids("tokenizer", &out, ids, nwant)) {
            printf("  text: %s\n", line);
            failed++;
        } else {
            size_t at = 0;
            for (int i = 0; i < out.len; i++) {
                if (out.starts[i] != at) {
                    printf("FAIL tokenizer offsets: case %d token %d starts at %llu, want %llu\n",
                           cases, i, (unsigned long long)out.starts[i], (unsigned long long)at);
                    failed++;
                    break;
                }
                at = out.ends[i];
            }
            if (at != strlen(line)) {
                printf("FAIL tokenizer offsets: case %d ends at %llu, want %llu\n",
                       cases, (unsigned long long)at, (unsigned long long)strlen(line));
                failed++;
            }
        }
        token_vec_free(&out);
    }
    fclose(fp);
    printf("%d tokenizer cases, %d failed\n", cases, failed);
    return failed;
}

static bool parse_think_mode(const char *s, ds4_think_mode *out) {
    if (!strcmp(s, "none")) *out = DS4_THINK_NONE;
    else if (!strcmp(s, "low")) *out = DS4_THINK_LOW;
    else if (!strcmp(s, "medium")) *out = DS4_THINK_MEDIUM;
    else if (!strcmp(s, "high")) *out = DS4_THINK_HIGH;
    else if (!strcmp(s, "max")) *out = DS4_THINK_MAX;
    else return false;
    return true;
}

static int chat_cases(ds4_vocab *vocab, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("FAIL cannot open %s\n", path);
        return 1;
    }
    char line[65536];
    int cases = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\n")] = '\0';
        line[strcspn(line, "\r")] = '\0';
        char *field[8] = {0};
        const int nf = split_tabs(line, field, 8);
        if (nf < 3) continue;
        int ids[8192];
        int nwant = -1;
        token_vec out = {0};
        int failed_here = 0;
        if (!strcmp(field[0], "prompt") && nf >= 5) {
            ds4_think_mode mode;
            if (!parse_think_mode(field[1], &mode)) continue;
            unescape(field[2]);
            unescape(field[3]);
            nwant = parse_ids(field[4], ids, (int)(sizeof(ids) / sizeof(ids[0])));
            if (nwant >= 0) {
                mistral5_encode_chat_prompt(vocab, field[2], field[3], mode, &out);
                failed_here = compare_ids("prompt", &out, ids, nwant);
            }
        } else if (!strcmp(field[0], "conversation") && nf >= 4) {
            ds4_think_mode mode;
            if (!parse_think_mode(field[1], &mode)) continue;
            unescape(field[2]);
            nwant = parse_ids(field[3], ids, (int)(sizeof(ids) / sizeof(ids[0])));
            if (nwant >= 0) {
                chat_push_bos_sequence(vocab, &out);
                mistral5_chat_think_prefix(vocab, mode, &out);
                char *rec = field[2];
                while (rec) {
                    char *sep = strchr(rec, '\x1e');
                    if (sep) *sep = '\0';
                    char *tab = strchr(rec, '\t');
                    if (tab) {
                        *tab = '\0';
                        mistral5_chat_append_message(vocab, &out, rec, tab + 1);
                    }
                    rec = sep ? sep + 1 : NULL;
                }
                mistral5_chat_append_assistant_prefix(vocab, mode, &out);
                failed_here = compare_ids("conversation", &out, ids, nwant);
            }
        } else if (!strcmp(field[0], "rendered") && nf >= 3) {
            unescape(field[1]);
            nwant = parse_ids(field[2], ids, (int)(sizeof(ids) / sizeof(ids[0])));
            if (nwant >= 0) {
                out.has_offsets = true;
                mistral5_tokenize_rendered(vocab, field[1], strlen(field[1]), 0, &out);
                failed_here = compare_ids("rendered", &out, ids, nwant);
                if (!failed_here) {
                    size_t at = 0;
                    for (int i = 0; i < out.len; i++) {
                        if (out.starts[i] != at) {
                            failed_here = 1;
                            printf("FAIL rendered offsets at token %d\n", i);
                            break;
                        }
                        at = out.ends[i];
                    }
                    if (!failed_here && at != strlen(field[1])) {
                        failed_here = 1;
                        printf("FAIL rendered offsets do not reach the text end\n");
                    }
                }
            }
        } else if (!strcmp(field[0], "sysrendered") && nf >= 4) {
            ds4_think_mode mode;
            if (!parse_think_mode(field[1], &mode)) continue;
            unescape(field[2]);
            nwant = parse_ids(field[3], ids, (int)(sizeof(ids) / sizeof(ids[0])));
            if (nwant >= 0) {
                chat_push_bos_sequence(vocab, &out);
                mistral5_chat_think_prefix(vocab, mode, &out);
                mistral5_chat_append_system_rendered(vocab, &out, field[2], true, mode);
                mistral5_chat_append_message(vocab, &out, "user", "Hi");
                mistral5_chat_append_assistant_prefix(vocab, mode, &out);
                failed_here = compare_ids("sysrendered", &out, ids, nwant);
            }
        } else {
            token_vec_free(&out);
            continue;
        }
        if (nwant < 0) {
            printf("FAIL chat case %d has malformed ids\n", cases + 1);
            failed_here = 1;
        }
        cases++;
        if (failed_here) failed++;
        token_vec_free(&out);
    }
    fclose(fp);
    printf("%d chat cases, %d failed\n", cases, failed);
    return failed;
}

static int effort_cases(void) {
    struct { ds4_think_mode mode; const char *want; } cases[] = {
        {DS4_THINK_NONE, "low"}, {DS4_THINK_LOW, "low"}, {DS4_THINK_MEDIUM, "high"},
        {DS4_THINK_HIGH, "high"}, {DS4_THINK_MAX, "max"},
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const char *got = mistral5_reasoning_effort_text(cases[i].mode);
        if (strcmp(got, cases[i].want) != 0) {
            printf("FAIL effort %d: got %s, want %s\n", (int)cases[i].mode, got, cases[i].want);
            failed++;
        }
    }
    printf("%zu effort cases, %d failed\n", sizeof(cases) / sizeof(cases[0]), failed);
    return failed;
}

int main(void) {
    const char *pre = getenv("DS4_MISTRAL5_CASES");
    int failed = pretokenizer_cases(pre && pre[0] ? pre : "tests/mistral5_pretokenizer_cases.txt");
    failed += effort_cases();
    const char *model_path = getenv("DS4_TEST_MODEL");
    if (!model_path || !model_path[0]) {
        printf("tokenizer and chat golden cases: skip (DS4_TEST_MODEL is not set)\n");
        printf("%d failed\n", failed);
        return failed ? 1 : 0;
    }
    ds4_model model;
    model_open(&model, model_path, false, false);
    g_ds4_family = ds4_family_for_architecture(&model);
    if (g_ds4_family != &ds4_family_mistral5) {
        fprintf(stderr, "FAIL %s is not a Mistral 5 model\n", model_path);
        return 2;
    }
    ds4_vocab vocab;
    vocab_load(&vocab, &model);
    const char *tok = getenv("DS4_MISTRAL5_TOKENIZER_CASES");
    failed += tokenizer_cases(&vocab, tok && tok[0] ? tok : "tests/mistral5_tokenizer_cases.txt");
    const char *chat = getenv("DS4_MISTRAL5_CHAT_CASES");
    failed += chat_cases(&vocab, chat && chat[0] ? chat : "tests/mistral5_chat_cases.txt");
    printf("%d failed\n", failed);
    return failed ? 1 : 0;
}
