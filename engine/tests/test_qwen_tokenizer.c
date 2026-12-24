#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds4.h"

static void print_u64_arr(const char *name, const uint64_t *v, int n) {
    printf("\"%s\": [", name);
    for (int i = 0; i < n; i++) {
        if (i) printf(", ");
        printf("%llu", (unsigned long long)v[i]);
    }
    printf("]");
}

static void print_ids(const char *name, const int *v, int n) {
    printf("\"%s\": [", name);
    for (int i = 0; i < n; i++) {
        if (i) printf(", ");
        printf("%d", v[i]);
    }
    printf("]");
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL [--rendered] TEXT...\n", argv[0]);
        return 2;
    }
    const char *model = argv[1];
    int rendered = 0;
    int i = 2;
    if (strcmp(argv[i], "--rendered") == 0) { rendered = 1; i++; }

    size_t total = 1;
    for (int j = i; j < argc; j++) total += strlen(argv[j]);
    char *text = malloc(total);
    text[0] = '\0';
    for (int j = i; j < argc; j++) {
        strcat(text, argv[j]);
        if (j + 1 < argc) strcat(text, " ");
    }

    ds4_tokens toks = {0};
    int rc = rendered ? ds4_tokenize_rendered_chat_file(model, text, &toks)
                      : ds4_tokenize_text_file(model, text, &toks);
    if (rc) {
        fprintf(stderr, "tokenize failed rc=%d\n", rc);
        return 1;
    }

    char *decoded = NULL;
    if (ds4_decode_text_file(model, toks.v, toks.len, &decoded)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    bool contig = ds4_token_span_contiguous(&toks, 0, toks.len, 0, strlen(text));
    printf("{\n");
    print_ids("ids", toks.v, toks.len);
    printf(",\n");
    print_u64_arr("starts", toks.starts, toks.len);
    printf(",\n");
    print_u64_arr("ends", toks.ends, toks.len);
    printf(",\n\"contiguous\": %s", contig ? "true" : "false");
    printf(",\n\"decoded\": \"");
    for (char *p = decoded; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '\\' || c == '"') putchar('\\');
        if (c == '\n') { putchar('\\'); putchar('n'); continue; }
        if (c == '\r') { putchar('\\'); putchar('r'); continue; }
        if (c == '\t') { putchar('\\'); putchar('t'); continue; }
        if (c < 0x20) { printf("\\u%04x", c); continue; }
        putchar(*p);
    }
    printf("\"\n}\n");

    free(decoded);
    ds4_tokens_free(&toks);
    free(text);
    return 0;
}
