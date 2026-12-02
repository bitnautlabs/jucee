#ifndef DS4_TOOL_TEXT_H
#define DS4_TOOL_TEXT_H

#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static inline bool ds4_tool_text_escaped_close(const char *s, const char *end) {
    if (*s != '&') return false;
    s++;
    while (!strncmp(s, "amp;", 4)) s += 4;
    return !strncmp(s, "lt;", 3) && !strncmp(s + 3, end + 1, strlen(end + 1));
}

static inline bool ds4_tool_text_needs_escape(const char *s, const char *end) {
    return !strncmp(s, end, strlen(end)) || ds4_tool_text_escaped_close(s, end);
}

static inline bool ds4_tool_text_partial_escape(const char *s, size_t n,
                                                const char *end) {
    if (!n || *s != '&') return false;
    s++;
    n--;
    while (n >= 4 && !memcmp(s, "amp;", 4)) {
        s += 4;
        n -= 4;
    }
    if (n < 4 && !memcmp(s, "amp;", n)) return true;
    if (n < 3) return !memcmp(s, "lt;", n);
    if (memcmp(s, "lt;", 3)) return false;
    s += 3;
    n -= 3;
    size_t tail = strlen(end + 1);
    return n < tail && !memcmp(s, end + 1, n);
}

typedef struct ds4_marker_list {
    const char *const *v;
    size_t len;
} ds4_marker_list;

static inline int ds4_marker_text_order(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static inline const char *ds4_marker_list_set(ds4_marker_list *out, char **texts, size_t len) {
    for (size_t i = 0; i < len; i++)
        if (texts[i][0] != '<') return "marker text is empty or does not start with '<'";
    qsort(texts, len, sizeof(texts[0]), ds4_marker_text_order);
    for (size_t i = 1; i < len; i++)
        if (!strncmp(texts[i], texts[i - 1], strlen(texts[i - 1])))
            return "marker text is a prefix of another marker";
    out->v = (const char *const *)texts;
    out->len = len;
    return NULL;
}

static inline void ds4_marker_list_free(ds4_marker_list *list) {
    for (size_t i = 0; i < list->len; i++) free((char *)list->v[i]);
    free((void *)list->v);
    list->v = NULL;
    list->len = 0;
}

static inline int ds4_marker_prefix_order(const void *key, const void *elem) {
    const char *marker = *(const char *const *)elem;
    return strncmp((const char *)key, marker, strlen(marker));
}

static inline int ds4_marker_tail_order(const void *key, const void *elem) {
    const char *tail = *(const char *const *)elem + 1;
    return strncmp((const char *)key, tail, strlen(tail));
}

static inline const char *ds4_marker_at(const char *s, const ds4_marker_list *markers) {
    if (!markers || *s != '<') return NULL;
    const char *const *hit = bsearch(s, markers->v, markers->len, sizeof(markers->v[0]),
                                     ds4_marker_prefix_order);
    return hit ? *hit : NULL;
}

static inline bool ds4_marker_escaped_at(const char *s, const ds4_marker_list *markers) {
    if (!markers || *s != '&') return false;
    s++;
    while (!strncmp(s, "amp;", 4)) s += 4;
    if (strncmp(s, "lt;", 3) != 0) return false;
    return bsearch(s + 3, markers->v, markers->len, sizeof(markers->v[0]),
                   ds4_marker_tail_order) != NULL;
}

static inline bool ds4_marker_text_needs_escape(const char *s, const ds4_marker_list *markers,
                                                const char *end) {
    if (end && ds4_tool_text_needs_escape(s, end)) return true;
    return ds4_marker_at(s, markers) || ds4_marker_escaped_at(s, markers);
}

static inline bool ds4_marker_text_escaped(const char *s, const ds4_marker_list *markers,
                                           const char *end) {
    if (end && ds4_tool_text_escaped_close(s, end)) return true;
    return ds4_marker_escaped_at(s, markers);
}

static inline const char *ds4_marker_text_next(const char *s, const ds4_marker_list *markers,
                                               const char *end, const char **repl, size_t *keep) {
    for (s = s ? s : ""; *s; s++) {
        const char *marker = ds4_marker_at(s, markers);
        if (marker) {
            *repl = "&lt;";
            *keep = strlen(marker) - 1;
            return s;
        }
        if (end && ds4_tool_text_needs_escape(s, end)) {
            *repl = *s == '<' ? "&lt;" : "&amp;";
            *keep = 0;
            return s;
        }
    }
    return s;
}

static inline size_t ds4_marker_text_escape(char *out, const char *s,
                                            const ds4_marker_list *markers, const char *end) {
    size_t n = 0;
    const char *repl = NULL;
    size_t keep = 0;
    for (s = s ? s : ""; *s;) {
        const char *p = ds4_marker_text_next(s, markers, end, &repl, &keep);
        const size_t plain = (size_t)(p - s);
        if (out) memcpy(out + n, s, plain);
        n += plain;
        if (!*p) break;
        const size_t r = strlen(repl);
        if (out) {
            memcpy(out + n, repl, r);
            memcpy(out + n + r, p + 1, keep);
        }
        n += r + keep;
        s = p + 1 + keep;
    }
    if (out) out[n] = '\0';
    return n;
}

static inline size_t ds4_marker_text_escape_reversible(char *out, const char *s,
                                                       const ds4_marker_list *markers,
                                                       const char *end) {
    size_t n = 0;
    for (s = s ? s : ""; *s; s++) {
        if (ds4_marker_text_needs_escape(s, markers, end)) {
            if (out) memcpy(out + n, *s == '<' ? "&lt;" : "&amp;", *s == '<' ? 4 : 5);
            n += *s == '<' ? 4 : 5;
        } else {
            if (out) out[n] = *s;
            n++;
        }
    }
    if (out) out[n] = '\0';
    return n;
}

static inline void ds4_marker_text_unescape(char *s, const ds4_marker_list *markers,
                                            const char *end) {
    char *out = s;
    while (*s) {
        if (!ds4_marker_text_escaped(s, markers, end)) {
            *out++ = *s++;
        } else if (!strncmp(s, "&amp;", 5)) {
            *out++ = '&';
            s += 5;
        } else {
            *out++ = '<';
            s += 4;
        }
    }
    *out = '\0';
}

typedef size_t (*ds4_json_string_fn)(char *out, const char **p, void *ud);

static inline size_t ds4_json_respace(char *out, const char *raw, bool keep_newlines,
                                      ds4_json_string_fn string, void *ud) {
    size_t n = 0, w = 0;
    const char *p = raw ? raw : "";
    while (*p) {
        if (*p == '\n' && keep_newlines) {
            if (out) out[n] = '\n';
            n++;
            p++;
        } else if (isspace((unsigned char)*p)) {
            p++;
        } else if (*p == '"' && string && (w = string(out ? out + n : NULL, &p, ud)) > 0) {
            n += w;
        } else if (*p == '"') {
            const char *q = p + 1;
            while (*q && *q != '"') q += *q == '\\' && q[1] ? 2 : 1;
            if (*q) q++;
            if (out) memcpy(out + n, p, (size_t)(q - p));
            n += (size_t)(q - p);
            p = q;
        } else if (*p == ',' || *p == ':') {
            if (out) {
                out[n] = *p;
                out[n + 1] = ' ';
            }
            n += 2;
            p++;
        } else {
            if (out) out[n] = *p;
            n++;
            p++;
        }
    }
    if (out) out[n] = '\0';
    return n;
}

#endif
