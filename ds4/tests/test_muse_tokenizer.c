#include "../ds4_unity.c"

static char *read_all(FILE *fp) {
    size_t cap = 1 << 16, len = 0;
    char *buf = xmalloc(cap);
    for (;;) {
        if (len + 4096 > cap) {
            cap *= 2;
            buf = xrealloc(buf, cap);
        }
        const size_t n = fread(buf + len, 1, cap - len - 1, fp);
        if (!n) break;
        len += n;
    }
    buf[len] = '\0';
    return buf;
}

static size_t unescape(char *s) {
    char *out = s;
    for (const char *p = s; *p; p++) {
        if (*p == '\\' && p[1]) {
            p++;
            *out++ = *p == 'n' ? '\n' : *p == 't' ? '\t' : *p == 'r' ? '\r' : *p;
        } else {
            *out++ = *p;
        }
    }
    *out = '\0';
    return (size_t)(out - s);
}

static int run_cases(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    char line[8192];
    int cases = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        char *lengths = tab + 1;
        lengths[strcspn(lengths, "\n")] = '\0';
        const size_t len = unescape(line);
        cases++;
        char got[4096] = "";
        size_t gl = 0;
        uint64_t pos = 0;
        while (pos < len) {
            uint64_t end = muse_piece_end(line, len, pos);
            if (end <= pos) end = next_utf8_char(line, len, pos);
            gl += (size_t)snprintf(got + gl, sizeof(got) - gl, "%s%llu", gl ? " " : "",
                                   (unsigned long long)(end - pos));
            pos = end;
        }
        if (strcmp(got, lengths) != 0) {
            failed++;
            printf("FAIL: %s\n  regex: %s\n  ours:  %s\n", line, lengths, got);
        }
    }
    fclose(fp);
    printf("%d cases, %d failed\n", cases, failed);
    return failed ? 1 : 0;
}

static void print_tokens(const token_vec *v) {
    for (int i = 0; i < v->len; i++) printf("%d\n", v->v[i]);
}

int main(int argc, char **argv) {
    const char *shard = NULL, *mode = NULL;
    const char *system = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shard") && i + 1 < argc) shard = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else system = argv[i];
    }
    if (!shard) {
        const char *cases = getenv("DS4_MUSE_CASES");
        return run_cases(cases && cases[0] ? cases : "tests/muse_pretokenizer_cases.txt");
    }
    if (!mode) {
        fprintf(stderr, "--mode text|rendered|prompt|conversation\n");
        return 2;
    }
    ds4_model m;
    model_open(&m, shard, false, false);
    g_ds4_family = ds4_family_for_architecture(&m);
    if (g_ds4_family != &ds4_family_muse) {
        fprintf(stderr, "%s is not a Muse Spark file\n", shard);
        return 2;
    }
    ds4_vocab vocab;
    vocab_load(&vocab, &m);
    char *input = read_all(stdin);
    token_vec out = {0};
    if (!strcmp(mode, "text")) {
        bpe_tokenize_text(&vocab, input, &out);
    } else if (!strcmp(mode, "rendered")) {
        tokenize_rendered_chat_vocab(&vocab, input, &out);
    } else if (!strcmp(mode, "prompt")) {
        g_ds4_family->chat.encode_prompt(&vocab, system, input, DS4_THINK_MAX, &out);
    } else if (!strcmp(mode, "conversation")) {
        chat_push_bos_sequence(&vocab, &out);
        chat_push_think_prefix(&vocab, DS4_THINK_MAX, &out);
        char *save = NULL;
        for (char *line = strtok_r(input, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            char *text = tab + 1;
            for (char *p = text, *q = text; ; p++) {
                if (p[0] == '\\' && p[1] == 'n') { *q++ = '\n'; p++; }
                else if (!(*q++ = *p)) break;
            }
            g_ds4_family->chat.append_message(&vocab, &out, line, text);
        }
        g_ds4_family->chat.append_assistant_prefix(&vocab, DS4_THINK_MAX, &out);
    } else {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    print_tokens(&out);
    free(input);
    return 0;
}
