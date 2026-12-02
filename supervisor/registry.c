#include "registry.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t g_write_mu = PTHREAD_MUTEX_INITIALIZER;

static void tmp_path(char *out, size_t cap, const char *path) {
    snprintf(out, cap, "%s.tmp.%d", path, (int)getpid());
}

static char *dup_trim(const char *s, size_t n) {
    while (n > 0 && (*s == ' ' || *s == '\t')) { s++; n--; }
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' ||
                     s[n - 1] == '\n'))
        n--;
    char *out = malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static void put_escaped(FILE *w, const char *s) {
    for (; s && *s; s++) {
        if (*s == '\\') fputs("\\\\", w);
        else if (*s == '\n') fputs("\\n", w);
        else if (*s == '\r') fputs("\\r", w);
        else if (*s == ']') fputs("\\]", w);
        else fputc(*s, w);
    }
}

static void unescape(char *s) {
    if (!s) return;
    char *w = s;
    for (char *r = s; *r; r++) {
        if (*r == '\\' && (r[1] == '\\' || r[1] == 'n' || r[1] == 'r' || r[1] == ']')) {
            *w++ = r[1] == 'n' ? '\n' : (r[1] == 'r' ? '\r' : r[1]);
            r++;
        } else {
            *w++ = *r;
        }
    }
    *w = '\0';
}

static bool header_is(const char *s, const char *id) {
    while (*s == ' ' || *s == '\t') s++;
    if (*s != '[') return false;
    const char *close = strrchr(s, ']');
    if (!close) return false;
    char *head = dup_trim(s + 1, (size_t)(close - s - 1));
    if (!head) return false;
    unescape(head);
    const bool same = strcmp(head, id) == 0;
    free(head);
    return same;
}

static char *read_line(FILE *f, char **buf, size_t *cap, bool *ok) {
    if (!*buf) {
        *cap = 4096;
        *buf = malloc(*cap);
        if (!*buf) { *ok = false; return NULL; }
    }
    size_t used = 0;
    for (;;) {
        if (used + 2 > *cap) {
            char *bigger = realloc(*buf, *cap * 2);
            if (!bigger) { *ok = false; return NULL; }
            *buf = bigger;
            *cap *= 2;
        }
        int c = fgetc(f);
        if (c == EOF) {
            if (ferror(f)) { *ok = false; return NULL; }
            if (used == 0) return NULL;
            (*buf)[used] = '\0';
            return *buf;
        }
        (*buf)[used++] = (char)c;
        if (c == '\n') {
            (*buf)[used] = '\0';
            return *buf;
        }
    }
}

static bool registry_read(registry *r, FILE *f);

bool registry_load(registry *r, const char *path) {
    memset(r, 0, sizeof(*r));
    FILE *f = fopen(path, "r");
    if (!f) return errno == ENOENT;
    const bool ok = registry_read(r, f);
    if (fclose(f) == 0 && ok) return true;
    registry_free(r);
    return false;
}

bool registry_load_text(registry *r, const char *text) {
    memset(r, 0, sizeof(*r));
    if (!text || !text[0]) return true;
    FILE *f = fmemopen((void *)text, strlen(text), "r");
    if (!f) return false;
    const bool ok = registry_read(r, f);
    if (fclose(f) == 0 && ok) return true;
    registry_free(r);
    return false;
}

static bool registry_read(registry *r, FILE *f) {
    char *line = NULL;
    size_t line_cap = 0;
    reg_entry *current = NULL;
    bool ok = true;
    while (read_line(f, &line, &line_cap, &ok)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (!*s || *s == '#' || *s == ';') continue;

        if (*s == '[') {
            char *close = strrchr(s, ']');
            if (!close) continue;
            reg_entry *grown = realloc(r->entries, sizeof(reg_entry) * (size_t)(r->count + 1));
            if (!grown) { ok = false; break; }
            r->entries = grown;
            current = &r->entries[r->count++];
            current->id = dup_trim(s + 1, (size_t)(close - s - 1));
            if (!current->id) { current->pairs = NULL; ok = false; break; }
            unescape(current->id);
            current->pairs = NULL;
            continue;
        }
        if (!current) continue;
        char *eq = strchr(s, '=');
        if (!eq) continue;
        reg_pair *p = calloc(1, sizeof(*p));
        if (!p) { ok = false; break; }
        p->key = dup_trim(s, (size_t)(eq - s));
        p->value = dup_trim(eq + 1, strlen(eq + 1));
        if (!p->key || !p->value) {
            free(p->key);
            free(p->value);
            free(p);
            ok = false;
            break;
        }
        unescape(p->key);
        unescape(p->value);
        p->next = current->pairs;
        current->pairs = p;
    }
    free(line);
    return ok;
}

void registry_free(registry *r) {
    for (int i = 0; i < r->count; i++) {
        free(r->entries[i].id);
        for (reg_pair *p = r->entries[i].pairs; p;) {
            reg_pair *next = p->next;
            free(p->key);
            free(p->value);
            free(p);
            p = next;
        }
    }
    free(r->entries);
    r->entries = NULL;
    r->count = 0;
}

const reg_entry *registry_get(const registry *r, const char *id) {
    for (int i = 0; i < r->count; i++)
        if (r->entries[i].id && strcmp(r->entries[i].id, id) == 0) return &r->entries[i];
    return NULL;
}

const char *registry_value(const reg_entry *e, const char *key) {
    if (!e) return "";
    for (const reg_pair *p = e->pairs; p; p = p->next)
        if (p->key && strcmp(p->key, key) == 0) return p->value ? p->value : "";
    return "";
}

bool registry_append(const char *path, const char *id, const char *model, int ctx) {
    pthread_mutex_lock(&g_write_mu);
    FILE *f = fopen(path, "a");
    if (!f) {
        pthread_mutex_unlock(&g_write_mu);
        return false;
    }
    fputc('\n', f);
    fputc('[', f); put_escaped(f, id); fputs("]\n", f);
    fputs("model = ", f); put_escaped(f, model); fputc('\n', f);
    if (ctx > 0) fprintf(f, "ctx = %d\n", ctx);
    fclose(f);
    pthread_mutex_unlock(&g_write_mu);
    return true;
}

bool registry_remove(const char *path, const char *id) {
    pthread_mutex_lock(&g_write_mu);
    FILE *f = fopen(path, "r");
    if (!f) {
        pthread_mutex_unlock(&g_write_mu);
        return false;
    }
    char *line = NULL;
    size_t line_cap = 0;
    bool removed = false, in_section = false, complete = true;
    char **out = NULL;
    int out_cap = 0, out_count = 0;
    while (read_line(f, &line, &line_cap, &complete)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '[') {
            in_section = header_is(s, id);
            if (in_section) removed = true;
        }
        if (in_section) continue;
        if (out_count == out_cap) {
            int grown = out_cap ? out_cap * 2 : 256;
            char **bigger = realloc(out, sizeof(char *) * (size_t)grown);
            if (!bigger) { complete = false; break; }
            out = bigger;
            out_cap = grown;
        }
        char *copy = strdup(line);
        if (!copy) { complete = false; break; }
        out[out_count++] = copy;
    }
    free(line);
    if (fclose(f) != 0) complete = false;
    if (removed && complete) {
        char tmp[4096];
        tmp_path(tmp, sizeof(tmp), path);
        FILE *w = fopen(tmp, "w");
        bool ok = w != NULL;
        if (w) {
            for (int i = 0; i < out_count && ok; i++)
                if (fputs(out[i], w) == EOF) ok = false;
            if (ferror(w)) ok = false;
            if (fclose(w) != 0) ok = false;
        }
        if (ok && rename(tmp, path) == 0) {
            removed = true;
        } else {
            unlink(tmp);
            removed = false;
        }
    } else if (removed) {
        removed = false;
    }
    for (int i = 0; i < out_count; i++) free(out[i]);
    free(out);
    pthread_mutex_unlock(&g_write_mu);
    return removed;
}

static bool registry_put_locked(const char *path, const char *id, const reg_pair *pairs) {
    FILE *f = fopen(path, "r");
    if (!f && errno != ENOENT) return false;
    char tmp[4096];
    tmp_path(tmp, sizeof(tmp), path);
    FILE *w = fopen(tmp, "w");
    if (!w) {
        if (f) fclose(f);
        return false;
    }

    bool ok = true;
    if (f) {
        char line[4096];
        bool in_section = false;
        while (fgets(line, sizeof(line), f)) {
            char *s = line;
            while (*s == ' ' || *s == '\t') s++;
            if (*s == '[') in_section = header_is(s, id);
            if (in_section) continue;
            if (fputs(line, w) == EOF) { ok = false; break; }
        }
        if (ferror(f)) ok = false;
        fclose(f);
    }

    if (ok) {
        fputc('\n', w);
        fputc('[', w); put_escaped(w, id); fputs("]\n", w);
        for (const reg_pair *p = pairs; p; p = p->next) {
            if (!p->key || !p->key[0]) continue;
            const bool is_model = strcmp(p->key, "model") == 0;
            if ((!p->value || !p->value[0]) && !is_model) continue;
            put_escaped(w, p->key);
            fputs(" = ", w);
            put_escaped(w, p->value ? p->value : "");
            fputc('\n', w);
        }
        if (ferror(w)) ok = false;
    }
    if (fclose(w) != 0) ok = false;
    if (ok && rename(tmp, path) == 0) return true;
    unlink(tmp);
    return false;
}

bool registry_put(const char *path, const char *id, const reg_pair *pairs) {
    pthread_mutex_lock(&g_write_mu);
    const bool ok = registry_put_locked(path, id, pairs);
    pthread_mutex_unlock(&g_write_mu);
    return ok;
}

registry_file_result registry_rebind_file(const char *path, const char *id, const char *model,
                                         const char *key, const char *expected, const char *replacement) {
    pthread_mutex_lock(&g_write_mu);
    registry r;
    registry_file_result result = REGISTRY_FILE_ERROR;
    if (registry_load(&r, path)) {
        const reg_entry *e = registry_get(&r, id);
        reg_pair *field = e ? e->pairs : NULL;
        while (field && strcmp(field->key, key) != 0) field = field->next;
        if (!field || strcmp(field->value, expected) != 0 ||
            strcmp(registry_value(e, "model"), model) != 0) {
            result = REGISTRY_FILE_CHANGED;
        } else if (!replacement || strcmp(field->value, replacement) == 0) {
            result = REGISTRY_FILE_OK;
        } else {
            char *was = field->value;
            field->value = (char *)replacement;
            reg_pair *pairs = NULL;
            for (reg_pair *p = e->pairs, *next; p; p = next) {
                next = p->next;
                p->next = pairs;
                pairs = p;
            }
            if (registry_put_locked(path, id, pairs)) result = REGISTRY_FILE_OK;
            field->value = was;
            r.entries[e - r.entries].pairs = pairs;
        }
    }
    registry_free(&r);
    pthread_mutex_unlock(&g_write_mu);
    return result;
}
