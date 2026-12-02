#include "../ds4_unity.c"

typedef void (*split_fn)(const ds4_vocab *vocab, const char *text, uint64_t base, token_vec *out);

typedef struct {
    char **ptr;
    int len;
    int cap;
} owned_keys;

static void keep(owned_keys *k, char *p) {
    if (k->len == k->cap) {
        k->cap = k->cap ? k->cap * 2 : 256;
        k->ptr = xrealloc(k->ptr, (size_t)k->cap * sizeof(k->ptr[0]));
    }
    k->ptr[k->len++] = p;
}

static void piece_vocab(ds4_vocab *v, const char *text, uint64_t n, int spare, owned_keys *keys) {
    memset(v, 0, sizeof(*v));
    table_init(&v->token_to_id, n * (n + 1) / 2);
    table_init(&v->merge_rank, n * n * n / 6 + n);
    v->token = xcalloc((size_t)(n * (n + 1) / 2 + (uint64_t)spare), sizeof(v->token[0]));
    char **enc = xcalloc((size_t)((n + 1) * (n + 1)), sizeof(enc[0]));
    uint64_t *enc_len = xcalloc((size_t)((n + 1) * (n + 1)), sizeof(enc_len[0]));
    int next_rank = 0;
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t k = i + 1; k <= n; k++) {
            uint64_t len = 0;
            char *e = byte_encode((ds4_str){ text + i, k - i }, &len);
            enc[i * (n + 1) + k] = e;
            enc_len[i * (n + 1) + k] = len;
            int id = -1;
            if (!table_get(&v->token_to_id, e, len, &id)) {
                char *owned = xmalloc((size_t)len + 1);
                memcpy(owned, e, (size_t)len + 1);
                keep(keys, owned);
                v->token[v->n_vocab] = (ds4_str){ owned, len };
                table_put(&v->token_to_id, v->token[v->n_vocab], v->n_vocab);
                v->n_vocab++;
            }
        }
    }
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t j = i + 1; j < n; j++) {
            for (uint64_t k = j + 1; k <= n; k++) {
                const char *a = enc[i * (n + 1) + j], *b = enc[j * (n + 1) + k];
                const uint64_t al = enc_len[i * (n + 1) + j], bl = enc_len[j * (n + 1) + k];
                char *key = xmalloc((size_t)(al + 1 + bl));
                memcpy(key, a, (size_t)al);
                key[al] = ' ';
                memcpy(key + al + 1, b, (size_t)bl);
                int rank = -1;
                if (table_get(&v->merge_rank, key, al + 1 + bl, &rank)) {
                    free(key);
                    continue;
                }
                keep(keys, key);
                table_put(&v->merge_rank, (ds4_str){ key, al + 1 + bl }, next_rank++);
            }
        }
    }
    for (uint64_t i = 0; i < (n + 1) * (n + 1); i++) free(enc[i]);
    free(enc);
    free(enc_len);
    v->bos_id = v->eos_id = v->system_id = v->user_id = v->assistant_id = -1;
    v->observation_id = v->sop_id = v->think_start_id = v->think_end_id = -1;
    v->tool_call_start_id = v->tool_call_end_id = -1;
    v->tool_response_start_id = v->tool_response_end_id = -1;
    v->arg_key_start_id = v->arg_key_end_id = v->arg_value_start_id = v->arg_value_end_id = -1;
    v->dsml_id = v->im_start_id = v->im_end_id = v->endoftext_id = -1;
    v->start_id = v->message_id = v->eom_id = v->eot_id = -1;
}

static void free_vocab(ds4_vocab *v, owned_keys *keys) {
    table_free(&v->token_to_id);
    table_free(&v->merge_rank);
    free(v->token);
    free(v->extra_special_len);
    for (int i = 0; i < keys->len; i++) free(keys->ptr[i]);
    free(keys->ptr);
    memset(keys, 0, sizeof(*keys));
}

static int split(split_fn fn, const char *text, uint64_t *lengths, int cap) {
    const uint64_t n = strlen(text);
    ds4_vocab v;
    owned_keys keys = {0};
    piece_vocab(&v, text, n, 0, &keys);
    token_vec out = {0};
    out.has_offsets = true;
    fn(&v, text, 0, &out);
    int count = 0;
    uint64_t at = 0;
    for (int i = 0; i < out.len; i++) {
        if (out.starts[i] != at || count == cap) {
            count = -1;
            break;
        }
        lengths[count++] = out.ends[i] - out.starts[i];
        at = out.ends[i];
    }
    if (count >= 0 && at != n) count = -1;
    token_vec_free(&out);
    free_vocab(&v, &keys);
    return count;
}

static void format_lengths(char *buf, size_t cap, const uint64_t *lengths, int count) {
    size_t at = 0;
    buf[0] = '\0';
    if (count < 0) {
        snprintf(buf, cap, "(pieces do not tile the input)");
        return;
    }
    for (int i = 0; i < count && at < cap; i++)
        at += (size_t)snprintf(buf + at, cap - at, "%s%llu", i ? " " : "", (unsigned long long)lengths[i]);
}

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

static int regex_cases(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("FAIL cannot open %s\n", path);
        return 1;
    }
    char line[8192];
    int cases = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char *tab = strrchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        char *want = tab + 1;
        want[strcspn(want, "\n")] = '\0';
        unescape(line);
        cases++;
        uint64_t lengths[512];
        char got[4096];
        format_lengths(got, sizeof(got), lengths, split(bpe_tokenize_text_joyai, line, lengths, 512));
        if (strcmp(got, want) != 0) {
            failed++;
            printf("FAIL regex split of \"%s\"\n  regex: %s\n  exact: %s\n", line, want, got);
        }
    }
    fclose(fp);
    printf("%d regex cases, %d failed\n", cases, failed);
    return failed;
}

static bool same_pieces(split_fn a, split_fn b, const char *text) {
    uint64_t la[256], lb[256];
    const int na = split(a, text, la, 256), nb = split(b, text, lb, 256);
    return na > 0 && na == nb && !memcmp(la, lb, (size_t)na * sizeof(la[0]));
}

static void v41_split(const ds4_vocab *vocab, const char *text, uint64_t base, token_vec *out) {
    ds4_family_tokenize(&ds4_family_deepseek41, vocab, text, base, out);
}

static int switch_cases(void) {
    static const char *const inputs[] = { "abc你好", "你好，世界", "Hello—world", "２０２６年", "a  你" };
    int failed = 0;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++) {
        if (same_pieces(bpe_tokenize_text_joyai, bpe_tokenize_text_deepseek4, inputs[i])) {
            printf("FAIL \"%s\" splits the same both ways, so it cannot show the switch\n", inputs[i]);
            failed++;
        }
        if (!same_pieces(v41_split, bpe_tokenize_text_deepseek4, inputs[i])) {
            printf("FAIL V4.1's default split of \"%s\" is not the DeepSeek V4 one\n", inputs[i]);
            failed++;
        }
        if (ds4_family_tokenizer_split(&ds4_family_deepseek41) != NULL) {
            printf("FAIL V4.1 names a split by default\n");
            failed++;
        }
        setenv("DS4_JOYAI_EXACT_SPLIT", "1", 1);
        const char *split_name = ds4_family_tokenizer_split(&ds4_family_deepseek41);
        if (!split_name || strcmp(split_name, "joyai") != 0) {
            printf("FAIL V4.1 does not name the joyai split with DS4_JOYAI_EXACT_SPLIT set\n");
            failed++;
        }
        if (!same_pieces(v41_split, bpe_tokenize_text_joyai, inputs[i])) {
            printf("FAIL DS4_JOYAI_EXACT_SPLIT does not give V4.1 the exact split of \"%s\"\n", inputs[i]);
            failed++;
        }
        unsetenv("DS4_JOYAI_EXACT_SPLIT");
    }
    const char *hy4_split = ds4_family_tokenizer_split(&ds4_family_hy4);
    if (!hy4_split || strcmp(hy4_split, "joyai") != 0) {
        printf("FAIL HY4 does not name the joyai split\n");
        failed++;
    }
    return failed;
}

static int own_text_specials(void) {
    static const char *const markers[] = {
        HY4_START,
        HY4_THINK_START,
        HY4_THINK_END,
        HY4_THINK_START ">",
    };
    const char *text =
        "pre" HY4_START "user" HY4_THINK_START "<think>" HY4_THINK_END
        "a<think:6124c78ez" HY4_START "q" HY4_THINK_START ">";
    const uint64_t n = strlen(text);
    struct { int marker; uint64_t start; } want[] = {
        { 0, 3 }, { 1, 0 }, { 2, 0 }, { 0, 0 }, { 3, 0 },
    };
    const size_t n_want = sizeof(want) / sizeof(want[0]);
    want[1].start = want[0].start + strlen(markers[0]) + strlen("user");
    want[2].start = want[1].start + strlen(markers[1]) + strlen("<think>");
    want[4].start = n - strlen(markers[3]);
    want[3].start = want[4].start - strlen("q") - strlen(markers[0]);

    ds4_vocab v;
    owned_keys keys = {0};
    piece_vocab(&v, text, n, 4, &keys);
    const int first_marker = v.n_vocab;
    int extra[4];
    v.extra_special_id = extra;
    for (int i = 0; i < 4; i++) {
        v.token[v.n_vocab] = (ds4_str){ markers[i], strlen(markers[i]) };
        table_put(&v.token_to_id, v.token[v.n_vocab], v.n_vocab);
        v.extra_special_id[i] = v.n_vocab++;
    }
    v.n_extra_special = 4;
    vocab_index_extra_specials(&v);
    v.start_id = first_marker;
    v.think_start_id = first_marker + 1;
    v.think_end_id = first_marker + 2;

    const ds4_family_ops *saved = g_ds4_family;
    g_ds4_family = &ds4_family_hy4;
    token_vec out = {0};
    out.has_offsets = true;
    tokenize_rendered_chat_vocab(&v, text, &out);
    g_ds4_family = saved;

    int failed = 0;
    size_t next = 0;
    uint64_t at = 0;
    for (int i = 0; i < out.len && !failed; i++) {
        if (out.starts[i] != at) {
            printf("FAIL rendered tokens do not tile the text at byte %llu\n", (unsigned long long)at);
            failed++;
            break;
        }
        const bool marker = out.v[i] >= first_marker;
        const bool expected = next < n_want && out.starts[i] == want[next].start;
        if (marker != expected ||
            (marker && (out.v[i] != first_marker + want[next].marker ||
                        out.ends[i] != want[next].start + strlen(markers[want[next].marker])))) {
            printf("FAIL token %d (id %d, bytes %llu-%llu) is %s a marker where the text says otherwise\n",
                   i, out.v[i], (unsigned long long)out.starts[i], (unsigned long long)out.ends[i],
                   marker ? "" : "not");
            failed++;
            break;
        }
        if (marker) next++;
        at = out.ends[i];
    }
    if (!failed && (next != n_want || at != n)) {
        printf("FAIL rendered text gave %zu of %zu markers\n", next, n_want);
        failed++;
    }
    token_vec_free(&out);
    free_vocab(&v, &keys);
    printf("own-text specials: %s\n", failed ? "failed" : "ok");
    return failed;
}

int main(void) {
    const char *cases = getenv("DS4_JOYAI_CASES");
    int failed = regex_cases(cases && cases[0] ? cases : "tests/joyai_pretokenizer_cases.txt");
    failed += switch_cases();
    failed += own_text_specials();
    printf("%d failed\n", failed);
    return failed ? 1 : 0;
}
