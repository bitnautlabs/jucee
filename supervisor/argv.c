#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool argv_add(argv_list *v, const char *word) {
    if (v->count >= ARGV_MAX - 1) return false;
    v->word[v->count] = strdup(word ? word : "");
    if (!v->word[v->count]) return false;
    v->count++;
    return true;
}

void argv_add_pair(argv_list *v, const char *flag, const char *value) {
    argv_add(v, flag);
    argv_add(v, value);
}

void argv_free(argv_list *v) {
    for (int i = 0; i < v->count; i++) free(v->word[i]);
    v->count = 0;
}

bool argv_remove_last(argv_list *v, const char *word) {
    for (int i = v->count - 1; i >= 0; i--) {
        if (strcmp(v->word[i], word) != 0) continue;
        free(v->word[i]);
        memmove(&v->word[i], &v->word[i + 1], (size_t)(v->count - 1 - i) * sizeof(v->word[0]));
        v->count--;
        return true;
    }
    return false;
}

void argv_add_words(argv_list *v, const char *text) {
    char word[4096];
    size_t n = 0;
    bool started = false;
    char quote = 0;
    for (const char *p = text; p && *p; p++) {
        const char c = *p;
        if (quote) {
            if (c == quote) { quote = 0; continue; }
            if (quote == '"' && c == '\\' && (p[1] == '"' || p[1] == '\\')) p++;
            else if (quote == '"' && c == '\\') { }
            if (n + 1 < sizeof(word)) word[n++] = c;
            continue;
        }
        if (c == '\'' || c == '"') { quote = c; started = true; continue; }
        if (c == '\\' && p[1]) { p++; if (n + 1 < sizeof(word)) word[n++] = *p; started = true; continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (n || started) {
                word[n] = '\0';
                argv_add(v, word);
                n = 0;
                started = false;
            }
            continue;
        }
        if (n + 1 < sizeof(word)) word[n++] = c;
    }
    if (quote) log_line("engine args: unclosed %c quote; treating the rest as one argument", quote);
    if (n || started) { word[n] = '\0'; argv_add(v, word); }
}

void argv_add_host_port(argv_list *v, const char *flag, const char *value) {
    char host[256] = "", port[16] = "";
    const char *sp = value ? strrchr(value, ' ') : NULL;
    if (sp) {
        snprintf(host, sizeof(host), "%.*s", (int)(sp - value), value);
        snprintf(port, sizeof(port), "%s", sp + 1);
    } else if (value) {
        snprintf(host, sizeof(host), "%s", value);
    }
    if (!host[0] || !port[0]) return;
    argv_add(v, flag);
    argv_add(v, host);
    argv_add(v, port);
}
