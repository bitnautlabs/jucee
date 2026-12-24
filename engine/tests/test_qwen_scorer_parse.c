#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds4_qwen_scorer.h"

static void print_str(const char *s) {
    putchar('"');
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else putchar(c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL PROMPT_FILE [--plain-system SYS] "
                        "[--syntax auto|deepseek|glm|qwen|hy4]\n", argv[0]);
        return 2;
    }
    const char *model = argv[1];
    const char *prompt_file = argv[2];
    const char *plain_system = NULL;
    const char *syntax = "auto";
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--plain-system") && i + 1 < argc) plain_system = argv[++i];
        else if (!strcmp(argv[i], "--syntax") && i + 1 < argc) syntax = argv[++i];
    }

    FILE *f = fopen(prompt_file, "rb");
    if (!f) { perror(prompt_file); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return 2; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = '\0';

    ds4_qwen_syntax s = DS4_QWEN_SYNTAX_AUTO;
    if (!strcmp(syntax, "deepseek")) s = DS4_QWEN_SYNTAX_DEEPSEEK;
    else if (!strcmp(syntax, "glm")) s = DS4_QWEN_SYNTAX_GLM;
    else if (!strcmp(syntax, "qwen")) s = DS4_QWEN_SYNTAX_QWEN;
    else if (!strcmp(syntax, "hy4")) s = DS4_QWEN_SYNTAX_HY4;

    ds4_qwen_parsed parsed;
    if (ds4_qwen_parse_target(buf, plain_system, s, &parsed) != 0) {
        fprintf(stderr, "parse error\n");
        free(buf);
        return 3;
    }

    int *ids = NULL; int n_ids = 0;
    size_t stable = 0; char *rendered = NULL;
    int rc = ds4_qwen_draft_map(model, buf, &parsed, &ids, &n_ids, &stable,
                                &rendered, NULL, NULL);
    if (rc != 0) {
        fprintf(stderr, "draft map error\n");
        ds4_qwen_parsed_free(&parsed);
        free(buf);
        return 4;
    }

    printf("{\n  \"format\": ");
    print_str(parsed.format);
    printf(",\n  \"system\": ");
    print_str(parsed.system ? parsed.system : "");
    printf(",\n  \"messages\": [\n");
    for (int i = 0; i < parsed.n_messages; i++) {
        ds4_qwen_message *m = &parsed.messages[i];
        printf("    {\"role\": %d, \"target_start\": %zu, \"target_end\": %zu, "
               "\"draft_start\": %zu, \"draft_end\": %zu, \"pinned\": %s, "
               "\"draft_token_indices\": [",
               (int)m->role, m->target_start, m->target_end,
               m->draft_start, m->draft_end, m->pinned ? "true" : "false");
        for (int j = 0; j < m->n_draft_tokens; j++)
            printf("%s%d", j ? ", " : "", m->draft_token_indices[j]);
        printf("]}%s\n", i + 1 < parsed.n_messages ? "," : "");
    }
    printf("  ],\n  \"ids\": [");
    for (int i = 0; i < n_ids; i++) printf("%s%d", i ? ", " : "", ids[i]);
    printf("],\n  \"stable_tokens\": %zu,\n  \"rendered\": ", stable);
    print_str(rendered ? rendered : "");
    printf("\n}\n");

    ds4_qwen_draft_map_free(ids, rendered);
    ds4_qwen_parsed_free(&parsed);
    free(buf);
    return 0;
}
