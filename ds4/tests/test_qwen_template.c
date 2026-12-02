#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds4.h"

static void print_value(const char *s) {
    putchar('"');
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '\\' || c == '"') putchar('\\');
        if (c == '\n') { putchar('\\'); putchar('n'); continue; }
        if (c == '\r') { putchar('\\'); putchar('r'); continue; }
        if (c == '\t') { putchar('\\'); putchar('t'); continue; }
        if (c < 0x20) { printf("\\u%04x", c); continue; }
        putchar(*p);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL [--system SYS] [--content CONTENT | TEXT]\n", argv[0]);
        return 2;
    }
    const char *model = argv[1];
    const char *system = NULL;
    const char *content = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system = argv[++i];
        } else if (strcmp(argv[i], "--content") == 0 && i + 1 < argc) {
            content = argv[++i];
        } else if (!content) {
            content = argv[i];
        } else {
            size_t n = strlen(content) + strlen(argv[i]) + 1;
            char *joined = malloc(n);
            snprintf(joined, n, "%s%s", content, argv[i]);
            content = joined;
        }
    }

    char *tmpl = ds4_chat_template(model);
    printf("{\"template\": ");
    if (tmpl) {
        print_value(tmpl);
        free(tmpl);
    } else {
        printf("null");
    }
    printf(", \"one_shot\": ");
    char *r1 = ds4_render_qwen_one_shot(system, content);
    print_value(r1);
    free(r1);
    printf(", \"serialized\": ");
    char *r2 = ds4_render_qwen_serialized(system, content);
    print_value(r2);
    free(r2);
    printf("}\n");
    return 0;
}
