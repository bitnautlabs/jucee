#include "json.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JV_DEPTH 64

typedef struct {
    const char *at;
    int depth;
} jp;

static void skip_ws(jp *p) {
    while (*p->at == ' ' || *p->at == '\t' || *p->at == '\n' || *p->at == '\r') p->at++;
}

static bool parse_value(jp *p, jv *out);

static void put_utf8(char *dst, size_t *n, uint32_t cp) {
    if (cp < 0x80) {
        dst[(*n)++] = (char)cp;
    } else if (cp < 0x800) {
        dst[(*n)++] = (char)(0xC0 | (cp >> 6));
        dst[(*n)++] = (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        dst[(*n)++] = (char)(0xE0 | (cp >> 12));
        dst[(*n)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[(*n)++] = (char)(0x80 | (cp & 0x3F));
    } else {
        dst[(*n)++] = (char)(0xF0 | (cp >> 18));
        dst[(*n)++] = (char)(0x80 | ((cp >> 12) & 0x3F));
        dst[(*n)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[(*n)++] = (char)(0x80 | (cp & 0x3F));
    }
}

static bool hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        const char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return false;
    }
    *out = v;
    return true;
}

static char *parse_string(jp *p, int *len) {
    if (*p->at != '"') return NULL;
    const char *start = ++p->at;
    const char *end = start;
    while (*end && *end != '"') {
        if (*end == '\\') {
            if (!end[1]) return NULL;
            end++;
        }
        end++;
    }
    if (*end != '"') return NULL;
    char *out = malloc((size_t)(end - start) + 1);
    if (!out) return NULL;
    size_t n = 0;
    for (const char *s = start; s < end; s++) {
        if (*s != '\\') { out[n++] = *s; continue; }
        s++;
        switch (*s) {
            case '"': out[n++] = '"'; break;
            case '\\': out[n++] = '\\'; break;
            case '/': out[n++] = '/'; break;
            case 'b': out[n++] = '\b'; break;
            case 'f': out[n++] = '\f'; break;
            case 'n': out[n++] = '\n'; break;
            case 'r': out[n++] = '\r'; break;
            case 't': out[n++] = '\t'; break;
            case 'u': {
                uint32_t cp = 0;
                if (end - s < 5 || !hex4(s + 1, &cp)) { free(out); return NULL; }
                s += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && end - s >= 7 && s[1] == '\\' && s[2] == 'u') {
                    uint32_t lo = 0;
                    if (hex4(s + 3, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        s += 6;
                    }
                }
                put_utf8(out, &n, cp);
                break;
            }
            default: free(out); return NULL;
        }
    }
    out[n] = '\0';
    if (len) *len = (int)n;
    p->at = end + 1;
    return out;
}

static bool grow(jv *o, int *cap, bool keyed) {
    if (o->len < *cap) return true;
    const int next = *cap ? *cap * 2 : 8;
    jv *kids = realloc(o->kids, sizeof(jv) * (size_t)next);
    if (!kids) return false;
    o->kids = kids;
    if (keyed) {
        char **keys = realloc(o->keys, sizeof(char *) * (size_t)next);
        if (!keys) return false;
        o->keys = keys;
    }
    *cap = next;
    return true;
}

static bool parse_container(jp *p, jv *out, bool object) {
    const char close = object ? '}' : ']';
    out->t = object ? JV_OBJ : JV_ARR;
    p->at++;
    if (++p->depth > JV_DEPTH) return false;
    int cap = 0;
    skip_ws(p);
    if (*p->at == close) { p->at++; p->depth--; return true; }
    for (;;) {
        skip_ws(p);
        if (!grow(out, &cap, object)) return false;
        char *key = NULL;
        if (object) {
            key = parse_string(p, NULL);
            if (!key) return false;
            skip_ws(p);
            if (*p->at != ':') { free(key); return false; }
            p->at++;
        }
        jv *kid = &out->kids[out->len];
        memset(kid, 0, sizeof(*kid));
        if (object) out->keys[out->len] = key;
        out->len++;
        if (!parse_value(p, kid)) return false;
        skip_ws(p);
        if (*p->at == ',') { p->at++; continue; }
        if (*p->at == close) { p->at++; p->depth--; return true; }
        return false;
    }
}

static bool parse_value(jp *p, jv *out) {
    skip_ws(p);
    const char c = *p->at;
    if (c == '{' || c == '[') return parse_container(p, out, c == '{');
    if (c == '"') {
        out->t = JV_STR;
        out->s = parse_string(p, &out->len);
        return out->s != NULL;
    }
    if (strncmp(p->at, "true", 4) == 0) { out->t = JV_TRUE; p->at += 4; return true; }
    if (strncmp(p->at, "false", 5) == 0) { out->t = JV_FALSE; p->at += 5; return true; }
    if (strncmp(p->at, "null", 4) == 0) { out->t = JV_NULL; p->at += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *end = NULL;
        out->t = JV_NUM;
        out->n = strtod(p->at, &end);
        if (!end || end == p->at) return false;
        p->at = end;
        return true;
    }
    return false;
}

static void free_kids(jv *v) {
    if (!v) return;
    if (v->t == JV_STR) { free(v->s); return; }
    for (int i = 0; i < v->len; i++) {
        free_kids(&v->kids[i]);
        if (v->t == JV_OBJ && v->keys) free(v->keys[i]);
    }
    free(v->kids);
    free(v->keys);
}

jv *jv_parse(const char *text) {
    if (!text) return NULL;
    jv *v = calloc(1, sizeof(*v));
    if (!v) return NULL;
    jp p = { text, 0 };
    if (!parse_value(&p, v)) { jv_free(v); return NULL; }
    skip_ws(&p);
    if (*p.at) { jv_free(v); return NULL; }
    return v;
}

void jv_free(jv *v) {
    if (!v) return;
    free_kids(v);
    free(v);
}

const jv *jv_get(const jv *o, const char *key) {
    if (!o || o->t != JV_OBJ || !key) return NULL;
    for (int i = o->len - 1; i >= 0; i--)
        if (strcmp(o->keys[i], key) == 0) return &o->kids[i];
    return NULL;
}

const jv *jv_path(const jv *v, const char *path) {
    char part[128];
    const char *at = path;
    while (v && at && *at) {
        const char *dot = strchr(at, '.');
        const size_t n = dot ? (size_t)(dot - at) : strlen(at);
        if (n >= sizeof(part)) return NULL;
        memcpy(part, at, n);
        part[n] = '\0';
        v = jv_get(v, part);
        at = dot ? dot + 1 : NULL;
    }
    return v;
}

const jv *jv_at(const jv *a, int i) {
    if (!a || a->t != JV_ARR || i < 0 || i >= a->len) return NULL;
    return &a->kids[i];
}

int jv_len(const jv *v) {
    return v && (v->t == JV_ARR || v->t == JV_OBJ) ? v->len : 0;
}

bool jv_is_arr(const jv *v) { return v && v->t == JV_ARR; }
bool jv_is_obj(const jv *v) { return v && v->t == JV_OBJ; }
bool jv_is_num(const jv *v) { return v && v->t == JV_NUM && isfinite(v->n); }
bool jv_is_str(const jv *v) { return v && v->t == JV_STR; }
bool jv_is_true(const jv *v) { return v && v->t == JV_TRUE; }
bool jv_is_false(const jv *v) { return v && v->t == JV_FALSE; }

bool jv_truthy(const jv *v) {
    if (!v) return false;
    switch (v->t) {
        case JV_NULL: case JV_FALSE: return false;
        case JV_NUM: return v->n != 0 && !isnan(v->n);
        case JV_STR: return v->s && v->s[0];
        default: return true;
    }
}

double jv_num(const jv *v, double dflt) {
    return jv_is_num(v) ? v->n : dflt;
}

const char *jv_str(const jv *v) {
    return v && v->t == JV_STR ? v->s : NULL;
}

const char *jv_s(const jv *v) {
    const char *s = jv_str(v);
    return s ? s : "";
}

static bool jb_reserve(jb *b, size_t extra) {
    if (b->failed) return false;
    if (b->len + extra + 1 <= b->cap) return true;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    char *p = realloc(b->p, cap);
    if (!p) { b->failed = true; return false; }
    b->p = p;
    b->cap = cap;
    return true;
}

void jb_puts(jb *b, const char *s) {
    const size_t n = strlen(s ? s : "");
    if (!jb_reserve(b, n)) return;
    memcpy(b->p + b->len, s ? s : "", n);
    b->len += n;
    b->p[b->len] = '\0';
}

void jb_putc(jb *b, char c) {
    if (!jb_reserve(b, 1)) return;
    b->p[b->len++] = c;
    b->p[b->len] = '\0';
}

void jb_printf(jb *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char small[256];
    const int n = vsnprintf(small, sizeof(small), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(small)) { jb_puts(b, small); return; }
    if (!jb_reserve(b, (size_t)n)) return;
    va_start(ap, fmt);
    vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap);
    va_end(ap);
    b->len += (size_t)n;
}

void jb_str(jb *b, const char *s) {
    if (!s) { jb_puts(b, "null"); return; }
    jb_putc(b, '"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"': jb_puts(b, "\\\""); break;
            case '\\': jb_puts(b, "\\\\"); break;
            case '\n': jb_puts(b, "\\n"); break;
            case '\r': jb_puts(b, "\\r"); break;
            case '\t': jb_puts(b, "\\t"); break;
            default:
                if (*p < 0x20) jb_printf(b, "\\u%04x", *p);
                else jb_putc(b, (char)*p);
        }
    }
    jb_putc(b, '"');
}

void jb_num(jb *b, double v) {
    if (!isfinite(v)) { jb_puts(b, "null"); return; }
    if (v == floor(v) && fabs(v) < 9007199254740992.0) { jb_printf(b, "%.0f", v); return; }
    jb_printf(b, "%.17g", v);
}

void jb_value(jb *b, const jv *v) {
    if (!v) { jb_puts(b, "null"); return; }
    switch (v->t) {
        case JV_NULL: jb_puts(b, "null"); break;
        case JV_TRUE: jb_puts(b, "true"); break;
        case JV_FALSE: jb_puts(b, "false"); break;
        case JV_NUM: jb_num(b, v->n); break;
        case JV_STR: jb_str(b, v->s); break;
        case JV_ARR:
            jb_putc(b, '[');
            for (int i = 0; i < v->len; i++) {
                if (i) jb_putc(b, ',');
                jb_value(b, &v->kids[i]);
            }
            jb_putc(b, ']');
            break;
        case JV_OBJ:
            jb_putc(b, '{');
            for (int i = 0; i < v->len; i++) {
                if (i) jb_putc(b, ',');
                jb_str(b, v->keys[i]);
                jb_putc(b, ':');
                jb_value(b, &v->kids[i]);
            }
            jb_putc(b, '}');
            break;
    }
}

void jb_free(jb *b) {
    free(b->p);
    b->p = NULL;
    b->len = b->cap = 0;
    b->failed = false;
}
