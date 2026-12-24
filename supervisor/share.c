#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <regex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>
#include <sys/file.h>

#include "common.h"
#include "json.h"
#include "bench.h"
#include "cluster.h"
#include "settings.h"
#include "setup.h"
#include "share.h"
#include "supervisor.h"
#include "update.h"
#include "util.h"

#define SHARE_URL "https://bench.jucee.ai/api/v1/submissions"
#define SHARE_LINK "https://jucee.ai/benchmarks/#run="
#define SHARE_TEAM "4NM5W66BSE"
#define SHARE_SIGNER "anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists" \
    " and certificate leaf[field.1.2.840.113635.100.6.1.13] exists" \
    " and certificate leaf[subject.OU] = \"" SHARE_TEAM "\""
#define SHARE_SECONDS 20

typedef struct {
    char **v;
    int n, cap;
} share_list;

typedef struct {
    const jv *m;
    const char *product;
    char chip[16];
    double memory_gb;
    bool leads;
    const char *share;
    int index;
} share_machine;

typedef struct {
    jb *b;
    bool first;
} share_obj;

typedef struct {
    int status;
    const char *type;
    const char *why;
} share_refusal;

static const char *const share_products[] = {
    "Mac Studio", "Mac mini", "Mac Pro", "MacBook Pro", "MacBook Air", "iMac", "Mac",
};

static const char *const share_common_words[] = {
    "m1", "m2", "m3", "m4", "m5", "pro", "max", "ultra",
    "instruct", "chat", "base", "coder", "code", "thinking", "reasoning", "vision", "flash", "next",
    "open", "spark", "turbo", "lite", "mini", "nano", "small", "medium", "large", "preview",
    "distill", "moe", "gguf",
};

static const char *const share_model_ids[][2] = {
    {"Mac13,1", "Mac Studio"}, {"Mac13,2", "Mac Studio"}, {"Mac14,13", "Mac Studio"},
    {"Mac14,14", "Mac Studio"}, {"Mac15,14", "Mac Studio"}, {"Mac16,9", "Mac Studio"},
    {"Mac14,8", "Mac Pro"}, {"Mac14,3", "Mac mini"}, {"Mac14,12", "Mac mini"},
    {"Mac16,10", "Mac mini"}, {"Mac16,11", "Mac mini"}, {"Mac14,5", "MacBook Pro"},
    {"Mac14,6", "MacBook Pro"}, {"Mac14,9", "MacBook Pro"}, {"Mac14,10", "MacBook Pro"},
    {"Mac15,3", "MacBook Pro"}, {"Mac15,6", "MacBook Pro"}, {"Mac15,7", "MacBook Pro"},
    {"Mac15,8", "MacBook Pro"}, {"Mac15,9", "MacBook Pro"}, {"Mac15,10", "MacBook Pro"},
    {"Mac15,11", "MacBook Pro"}, {"Mac16,1", "MacBook Pro"}, {"Mac16,5", "MacBook Pro"},
    {"Mac16,6", "MacBook Pro"}, {"Mac16,7", "MacBook Pro"}, {"Mac16,8", "MacBook Pro"},
    {"Mac14,2", "MacBook Air"}, {"Mac14,15", "MacBook Air"}, {"Mac15,12", "MacBook Air"},
    {"Mac15,13", "MacBook Air"}, {"Mac16,12", "MacBook Air"}, {"Mac16,13", "MacBook Air"},
    {"Mac15,4", "iMac"}, {"Mac15,5", "iMac"}, {"Mac16,2", "iMac"}, {"Mac16,3", "iMac"},
};

static const char *const share_pattern_src[] = {
    "[[:<:]](25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])(\\.(25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])){3}[[:>:]]",
    "[[:<:]]([0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}[[:>:]]",
    "(^|[^0-9a-z:])[0-9a-f]{0,4}::([0-9a-f]{1,4}(:[0-9a-f]{1,4})*)?",
    "[[:<:]][0-9a-f]{2}(:[0-9a-f]{2}){5}[[:>:]]",
    "[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}",
    "[[:<:]][a-z0-9][a-z0-9-]*(\\.[a-z0-9-]+)*\\.(local|lan|home|internal|localdomain|arpa)[[:>:]]",
    "(^|[[:space:]\"'(=:])(/(users|volumes|home|private|var|tmp|opt|applications|library|system)/[^[:space:]\"')]*|~/[^[:space:]\"')]*)",
    "[[:<:]][0-9a-f]{16}[[:>:]]",
};

#define SHARE_PATTERNS ((int)(sizeof(share_pattern_src) / sizeof(share_pattern_src[0])))

static regex_t share_patterns[SHARE_PATTERNS];
static bool share_patterns_ok;
static pthread_once_t share_patterns_once = PTHREAD_ONCE_INIT;

static void share_patterns_compile(void) {
    share_patterns_ok = true;
    for (int i = 0; i < SHARE_PATTERNS; i++)
        if (regcomp(&share_patterns[i], share_pattern_src[i], REG_EXTENDED | REG_ICASE) != 0)
            share_patterns_ok = false;
}

static bool share_alnum(int c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static bool share_word(int c) {
    return share_alnum(c) || c == '_';
}

static bool share_space(int c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

static void share_list_add(share_list *l, const char *s, size_t len) {
    for (int i = 0; i < l->n; i++)
        if (strlen(l->v[i]) == len && memcmp(l->v[i], s, len) == 0) return;
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 16;
        char **next = realloc(l->v, (size_t)cap * sizeof(char *));
        if (!next) abort();
        l->v = next;
        l->cap = cap;
    }
    char *copy = strndup(s, len);
    if (!copy) abort();
    l->v[l->n++] = copy;
}

static void share_list_free(share_list *l) {
    for (int i = 0; i < l->n; i++) free(l->v[i]);
    free(l->v);
    memset(l, 0, sizeof(*l));
}

static bool share_num(const jv *v, double *out) {
    if (!jv_is_num(v)) return false;
    if (out) *out = v->n;
    return true;
}

static bool share_int(const jv *v, double *out) {
    double d;
    if (!share_num(v, &d) || d != floor(d)) return false;
    if (out) *out = d;
    return true;
}

static const jv *share_get(const jv *o, const char *key) {
    return jv_is_obj(o) ? jv_get(o, key) : NULL;
}

static bool share_bool(const jv *v) {
    return v && (v->t == JV_TRUE || v->t == JV_FALSE);
}

static double share_round(double v, int digits) {
    const double scale = digits == 0 ? 1.0 : pow(10.0, digits);
    return round(v * scale) / scale;
}

static void share_put_num(jb *b, double v) {
    if (v == floor(v) && fabs(v) < 9007199254740992.0) {
        jb_printf(b, "%.0f", v == 0 ? 0.0 : v);
        return;
    }
    char text[40] = "";
    for (int digits = 15; digits <= 17; digits++) {
        snprintf(text, sizeof(text), "%.*g", digits, v);
        if (strtod(text, NULL) == v) break;
    }
    jb_puts(b, text);
}

static void share_open(share_obj *o, jb *b) {
    o->b = b;
    o->first = true;
    jb_putc(b, '{');
}

static void share_key(share_obj *o, const char *key) {
    if (!o->first) jb_putc(o->b, ',');
    o->first = false;
    jb_str(o->b, key);
    jb_putc(o->b, ':');
}

static void share_close(share_obj *o) {
    jb_putc(o->b, '}');
}

static void share_put_key_num(share_obj *o, const char *key, double v) {
    share_key(o, key);
    share_put_num(o->b, v);
}

static void share_put_key_str(share_obj *o, const char *key, const char *v) {
    share_key(o, key);
    jb_str(o->b, v);
}

static void share_put_key_bool(share_obj *o, const char *key, bool v) {
    share_key(o, key);
    jb_puts(o->b, v ? "true" : "false");
}

static bool share_in_words(const char *text, const char *w, size_t n) {
    for (const char *p = text; *p;) {
        while (*p && !share_alnum((unsigned char)*p)) p++;
        const char *start = p;
        while (*p && share_alnum((unsigned char)*p)) p++;
        if ((size_t)(p - start) == n && n && strncasecmp(start, w, n) == 0) return true;
    }
    return false;
}

static bool share_model_word(const char *w, size_t n) {
    bool letter = false;
    for (size_t i = 0; i < n; i++)
        if (isalpha((unsigned char)w[i])) letter = true;
    if (!letter) return false;
    for (size_t i = 0; i < sizeof(share_common_words) / sizeof(share_common_words[0]); i++)
        if (strlen(share_common_words[i]) == n && strncasecmp(share_common_words[i], w, n) == 0) return true;
    for (size_t i = 0; i < sizeof(share_products) / sizeof(share_products[0]); i++)
        if (share_in_words(share_products[i], w, n)) return true;
    for (size_t i = 0;; i++) {
        const package_meta *pm = package_at(i);
        if (!pm) break;
        if (share_in_words(pm->name, w, n) || share_in_words(pm->quant, w, n)) return true;
    }
    return false;
}

static bool share_only_model_words(const char *s) {
    if (strpbrk(s, "/@:")) return false;
    int words = 0;
    for (const char *p = s; *p;) {
        while (*p && !share_alnum((unsigned char)*p)) p++;
        const char *start = p;
        while (*p && share_alnum((unsigned char)*p)) p++;
        if (p == start) continue;
        words++;
        if (!share_model_word(start, (size_t)(p - start))) return false;
    }
    return words > 0;
}

static const char *share_find_name(const char *text, const char *from, const char *name) {
    const size_t n = strlen(name);
    if (!n) return NULL;
    for (const char *p = from; *p; p++) {
        if (strncasecmp(p, name, n) != 0) continue;
        if (p > text && share_alnum((unsigned char)p[-1])) continue;
        if (share_alnum((unsigned char)p[n])) continue;
        return p;
    }
    return NULL;
}

static bool share_has_name(const char *text, const char *name) {
    return share_find_name(text, text, name) != NULL;
}

static char *share_cut_name(const char *text, const char *name, const char *by) {
    jb out = {0};
    const char *p = text;
    const char *hit;
    while ((hit = share_find_name(text, p, name)) != NULL) {
        jb_printf(&out, "%.*s", (int)(hit - p), p);
        jb_puts(&out, by);
        p = hit + strlen(name);
    }
    jb_puts(&out, p);
    if (out.failed || !out.p) {
        jb_free(&out);
        return strdup("");
    }
    return out.p;
}

static bool share_trimmed(const char *s, const char **start, size_t *len) {
    const char *a = s;
    while (*a && share_space((unsigned char)*a)) a++;
    size_t n = strlen(a);
    while (n && share_space((unsigned char)a[n - 1])) n--;
    *start = a;
    *len = n;
    return true;
}

static bool share_host_like(const char *s, size_t n) {
    if (!n || !share_alnum((unsigned char)s[0])) return false;
    bool dot = false;
    size_t i = 1;
    while (i < n && (share_alnum((unsigned char)s[i]) || s[i] == '-')) i++;
    while (i < n) {
        if (s[i] != '.') return false;
        i++;
        const size_t start = i;
        while (i < n && (share_alnum((unsigned char)s[i]) || s[i] == '-')) i++;
        if (i == start) return false;
        dot = true;
    }
    return dot;
}

static void share_add_text(share_list *l, const char *s, size_t n) {
    bool digits = n > 0;
    for (size_t i = 0; i < n; i++)
        if (!isdigit((unsigned char)s[i])) digits = false;
    bool product = false;
    for (size_t i = 0; i < sizeof(share_products) / sizeof(share_products[0]); i++)
        if (strlen(share_products[i]) == n && memcmp(share_products[i], s, n) == 0) product = true;
    if (n >= 3 && !product && !digits) share_list_add(l, s, n);
    if (share_host_like(s, n)) {
        const char *dot = memchr(s, '.', n);
        share_add_text(l, s, (size_t)(dot - s));
    }
}

static void share_add(share_list *l, const jv *v) {
    const char *s = jv_str(v);
    if (!s) return;
    const char *start;
    size_t n;
    share_trimmed(s, &start, &n);
    share_add_text(l, start, n);
}

static void share_add_entry(share_list *l, const char *entry) {
    for (const char *line = entry; line && *line;) {
        const char *end = strchr(line, '\n');
        const size_t len = end ? (size_t)(end - line) : strlen(line);
        char *copy = strndup(line, len);
        if (!copy) abort();
        char *eq = strstr(copy, " = ");
        if (eq) {
            *eq = '\0';
            char *v = eq + 3;
            char *next = strstr(v, " = ");
            if (next) *next = '\0';
            if (v[0] && (strcmp(copy, "rev") == 0 || strchr(v, '/'))) {
                const char *start;
                size_t n;
                share_trimmed(v, &start, &n);
                share_add_text(l, start, n);
            }
        }
        free(copy);
        line = end ? end + 1 : NULL;
    }
}

static void share_sensitive(const jv *rec, share_list *out) {
    const jv *s = share_get(rec, "summary");
    share_add(out, share_get(s, "leader"));
    share_add(out, share_get(s, "ranOn"));
    share_add(out, share_get(s, "ranOnNode"));
    const jv *names = share_get(s, "machines");
    for (int i = 0; jv_is_arr(names) && i < names->len; i++) share_add(out, jv_at(names, i));
    const jv *machines = share_get(rec, "machines");
    for (int i = 0; jv_is_arr(machines) && i < machines->len; i++) {
        const jv *m = jv_at(machines, i);
        if (!jv_is_obj(m)) continue;
        share_add(out, share_get(m, "nodeId"));
        share_add(out, share_get(m, "name"));
        share_add(out, share_get(m, "host"));
        const jv *node = share_get(m, "node");
        if (jv_is_obj(node)) {
            share_add(out, share_get(node, "nodeId"));
            share_add(out, share_get(node, "friendlyName"));
        }
        const jv *inst = share_get(m, "instance");
        if (jv_is_obj(inst)) {
            share_add(out, share_get(inst, "runId"));
            const jv *argv = share_get(inst, "launch");
            for (int k = 0; jv_is_arr(argv) && k < argv->len; k++) {
                const char *a = jv_str(jv_at(argv, k));
                if (a && strchr(a, '/')) share_add(out, jv_at(argv, k));
            }
        }
        const jv *tp = share_get(m, "tp");
        const jv *cables = share_get(tp, "cables");
        for (int k = 0; jv_is_arr(cables) && k < cables->len; k++) {
            const jv *c = jv_at(cables, k);
            if (!jv_is_obj(c)) continue;
            share_add(out, share_get(c, "mine"));
            share_add(out, share_get(c, "peer"));
        }
        const jv *conn = share_get(m, "connections");
        for (int k = 0; jv_is_obj(conn) && k < conn->len; k++) {
            jv as_str = {.t = JV_STR, .s = conn->keys[k]};
            share_add(out, &as_str);
            const jv *peers = &conn->kids[k];
            for (int j = 0; jv_is_obj(peers) && j < peers->len; j++) {
                jv peer = {.t = JV_STR, .s = peers->keys[j]};
                share_add(out, &peer);
            }
        }
    }
    const jv *launch = share_get(rec, "launch");
    share_add(out, share_get(launch, "coordinator"));
    const jv *workers = share_get(launch, "workers");
    for (int i = 0; jv_is_arr(workers) && i < workers->len; i++) {
        const jv *w = jv_at(workers, i);
        if (!jv_is_obj(w)) continue;
        share_add(out, share_get(w, "host"));
        share_add(out, share_get(w, "node"));
    }
    const jv *plan_machines = share_get(share_get(rec, "plan"), "machines");
    for (int i = 0; jv_is_arr(plan_machines) && i < plan_machines->len; i++) {
        const jv *m = jv_at(plan_machines, i);
        if (!jv_is_obj(m)) continue;
        share_add(out, share_get(m, "nodeId"));
        share_add(out, share_get(m, "name"));
    }
    const char *entry = jv_str(share_get(rec, "entry"));
    if (entry) share_add_entry(out, entry);
}

static void share_identifying(const jv *rec, share_list *out) {
    share_list all = {0};
    share_sensitive(rec, &all);
    for (int i = 0; i < all.n; i++)
        if (!share_only_model_words(all.v[i])) share_list_add(out, all.v[i], strlen(all.v[i]));
    share_list_free(&all);
}

static bool share_pii(const char *s) {
    for (int i = 0; i < SHARE_PATTERNS; i++)
        if (regexec(&share_patterns[i], s, 0, NULL, 0) == 0) return true;
    return false;
}

static char *share_replace_pattern(const char *text, const regex_t *re) {
    jb out = {0};
    const char *p = text;
    int flags = 0;
    regmatch_t m[1];
    while (*p && regexec(re, p, 1, m, flags) == 0) {
        if (m[0].rm_eo <= m[0].rm_so) {
            jb_printf(&out, "%.*s", (int)(m[0].rm_so + 1), p);
            p += m[0].rm_so + 1;
            flags = REG_NOTBOL;
            continue;
        }
        jb_printf(&out, "%.*s", (int)m[0].rm_so, p);
        const char lead = p[m[0].rm_so];
        if (share_space((unsigned char)lead) || lead == '"' || lead == '\'' || lead == '(' || lead == '=' || lead == ':')
            jb_putc(&out, lead);
        jb_puts(&out, "[removed]");
        p += m[0].rm_eo;
        flags = REG_NOTBOL;
    }
    jb_puts(&out, p);
    if (out.failed || !out.p) {
        jb_free(&out);
        return strdup("");
    }
    return out.p;
}

static char *share_scrub_note(const char *text, const share_list *names) {
    char *cur = strdup(text);
    if (!cur) abort();
    for (int i = 0; i < names->n; i++) {
        if (strlen(names->v[i]) < 3 || !share_has_name(cur, names->v[i])) continue;
        char *next = share_cut_name(cur, names->v[i], "[removed]");
        free(cur);
        cur = next;
    }
    for (int i = 0; i < SHARE_PATTERNS; i++) {
        char *next = share_replace_pattern(cur, &share_patterns[i]);
        free(cur);
        cur = next;
    }
    jb out = {0};
    bool gap = false;
    for (const unsigned char *p = (const unsigned char *)cur; *p; p++) {
        if (*p < 0x20 || *p == 0x7f || share_space(*p)) {
            gap = true;
            continue;
        }
        if (gap && out.len) jb_putc(&out, ' ');
        gap = false;
        jb_putc(&out, (char)*p);
    }
    free(cur);
    if (!out.p) return strdup("");
    size_t points = 0, cut = out.len;
    for (size_t i = 0; i < out.len; i++) {
        if (((unsigned char)out.p[i] & 0xC0) == 0x80) continue;
        if (points == 280) {
            cut = i;
            break;
        }
        points++;
    }
    out.p[cut] = '\0';
    return out.p;
}

static bool share_chip(const char *raw, char *out, size_t cap) {
    if (!raw) return false;
    static const char *const tiers[] = {"Pro", "Max", "Ultra"};
    for (const char *p = raw; *p; p++) {
        if (*p != 'M' || (p > raw && share_word((unsigned char)p[-1]))) continue;
        if (p[1] < '1' || p[1] > '9') continue;
        const char *after = p + 2;
        const char *q = after;
        while (*q && share_space((unsigned char)*q)) q++;
        if (q > after) {
            for (size_t t = 0; t < 3; t++) {
                const size_t n = strlen(tiers[t]);
                if (strncmp(q, tiers[t], n) == 0 && !share_word((unsigned char)q[n])) {
                    snprintf(out, cap, "M%c %s", p[1], tiers[t]);
                    return true;
                }
            }
        }
        if (!share_word((unsigned char)*after)) {
            snprintf(out, cap, "M%c", p[1]);
            return true;
        }
    }
    return false;
}

static const char *share_product(const jv *node) {
    const char *named = jv_str(share_get(node, "productName"));
    for (size_t i = 0; named && i + 1 < sizeof(share_products) / sizeof(share_products[0]); i++)
        if (strncmp(named, share_products[i], strlen(share_products[i])) == 0) return share_products[i];
    const char *model = jv_str(share_get(node, "modelId"));
    for (size_t i = 0; model && i < sizeof(share_model_ids) / sizeof(share_model_ids[0]); i++)
        if (strcmp(model, share_model_ids[i][0]) == 0) return share_model_ids[i][1];
    return "Mac";
}

static bool share_layers_ok(const char *s) {
    int digits = 0;
    while (isdigit((unsigned char)*s) && digits < 4) s++, digits++;
    if (digits < 1 || digits > 3 || *s != ':') return false;
    s++;
    if (strcmp(s, "output") == 0) return true;
    digits = 0;
    while (isdigit((unsigned char)*s) && digits < 4) s++, digits++;
    return digits >= 1 && digits <= 3 && !*s;
}

static bool share_range(const jv *r, int digits, double *lo, double *hi) {
    double min, max;
    if (!jv_is_obj(r) || !share_num(share_get(r, "min"), &min) || !share_num(share_get(r, "max"), &max)) return false;
    if (min < 0 || max < min) return false;
    *lo = share_round(min, digits);
    *hi = share_round(max, digits);
    return true;
}

static void share_put_range(share_obj *o, const char *key, const jv *r, int digits) {
    double lo, hi;
    if (!share_range(r, digits, &lo, &hi)) return;
    share_key(o, key);
    share_obj in;
    share_open(&in, o->b);
    share_put_key_num(&in, "min", lo);
    share_put_key_num(&in, "max", hi);
    share_close(&in);
}

static int share_machine_order(const void *a, const void *b) {
    const share_machine *x = a, *y = b;
    if (x->leads != y->leads) return x->leads ? -1 : 1;
    if (x->memory_gb != y->memory_gb) return x->memory_gb > y->memory_gb ? -1 : 1;
    return x->index - y->index;
}

static void share_put_machine(jb *b, const share_machine *sm) {
    share_obj o;
    share_open(&o, b);
    share_put_key_str(&o, "product", sm->product);
    share_put_key_str(&o, "chip", sm->chip);
    share_put_key_num(&o, "memoryGB", sm->memory_gb);
    if (sm->leads) share_put_key_bool(&o, "leads", true);
    if (sm->share) share_put_key_str(&o, "share", sm->share);
    double proc = 0, weights = 0;
    const bool has_proc = share_num(share_get(sm->m, "peakProcessMemoryBytes"), &proc);
    const bool has_weights = share_num(share_get(sm->m, "residentModelBytes"), &weights);
    if (has_proc || has_weights)
        share_put_key_num(&o, "peakMemoryGiB", share_round(((has_proc ? proc : 0) + (has_weights ? weights : 0)) / 1073741824.0, 1));
    share_put_range(&o, "gpuClockMHz", share_get(sm->m, "gpuClockMHzRange"), 0);
    share_put_range(&o, "gpuTempC", share_get(sm->m, "gpuTempCRange"), 1);
    share_put_range(&o, "cpuTempC", share_get(sm->m, "cpuTempCRange"), 1);
    share_close(&o);
}

static bool share_ci_has(const char *hay, const char *needle) {
    return strcasestr(hay, needle) != NULL;
}

static bool share_en_digit(const char *words) {
    for (const char *p = words; *p; p++)
        if ((p == words || !share_word((unsigned char)p[-1])) && strncasecmp(p, "en", 2) == 0 && isdigit((unsigned char)p[2]))
            return true;
    return false;
}

static void share_put_interconnect(share_obj *setup, share_machine *used, int count) {
    share_key(setup, "interconnect");
    share_obj o;
    share_open(&o, setup->b);
    if (count < 2) {
        share_put_key_str(&o, "kind", "none");
        share_close(&o);
        return;
    }
    for (int i = 0; i < count; i++) {
        const jv *tp = share_get(used[i].m, "tp");
        if (!jv_is_obj(tp)) continue;
        if (jv_is_false(share_get(tp, "enabled")) || jv_is_true(share_get(tp, "failed"))) continue;
        const char *transport = jv_str(share_get(tp, "transport"));
        if (!transport || strcmp(transport, "rdma") != 0) continue;
        share_put_key_str(&o, "kind", "thunderbolt-rdma");
        const jv *cables = share_get(tp, "cables");
        const int n = jv_is_arr(cables) ? cables->len : 0;
        if (n >= 1 && n <= 8) share_put_key_num(&o, "cables", n);
        double gbps;
        if (share_num(share_get(tp, "linkGbps"), &gbps) && gbps != 0 && gbps <= 400) share_put_key_num(&o, "linkGbps", gbps);
        share_close(&o);
        return;
    }
    jb words = {0};
    for (int i = 0; i < count; i++) {
        const jv *conn = share_get(used[i].m, "connections");
        for (int k = 0; jv_is_obj(conn) && k < conn->len; k++) {
            const jv *peers = &conn->kids[k];
            for (int j = 0; jv_is_obj(peers) && j < peers->len; j++) {
                const jv *paths = &peers->kids[j];
                for (int q = 0; jv_is_arr(paths) && q < paths->len; q++) {
                    const jv *p = jv_at(paths, q);
                    if (!jv_is_obj(p)) continue;
                    jb_printf(&words, "%s %s ", jv_s(share_get(p, "port")), jv_s(share_get(p, "via")));
                }
            }
        }
    }
    const char *w = words.p ? words.p : "";
    const char *kind = "unknown";
    if (share_ci_has(w, "thunderbolt") || share_ci_has(w, "bridge")) kind = "thunderbolt-tcp";
    else if (share_ci_has(w, "wifi") || share_ci_has(w, "wi-fi") || share_ci_has(w, "airport")) kind = "wifi";
    else if (share_ci_has(w, "ethernet") || share_en_digit(w)) kind = "ethernet";
    share_put_key_str(&o, "kind", kind);
    jb_free(&words);
    share_close(&o);
}

static bool share_flag(const jv *argv, const char *flag) {
    const size_t n = strlen(flag);
    for (int i = 0; jv_is_arr(argv) && i < argv->len; i++) {
        const char *a = jv_str(jv_at(argv, i));
        if (a && strncmp(a, "--", 2) == 0 && strncmp(a, flag, n) == 0 && (a[n] == '\0' || a[n] == '=')) return true;
    }
    return false;
}

static bool share_entry_key(const char *entry, const char *key) {
    bool found = false;
    for (const char *line = entry; line && *line && !found;) {
        const char *end = strchr(line, '\n');
        const size_t len = end ? (size_t)(end - line) : strlen(line);
        char *copy = strndup(line, len);
        if (!copy) abort();
        char *eq = strstr(copy, " = ");
        if (eq) {
            *eq = '\0';
            char *v = eq + 3;
            char *next = strstr(v, " = ");
            if (next) *next = '\0';
            if (v[0] && strcmp(v, "false") != 0 && strcmp(v, "0") != 0 && strcmp(copy, key) == 0) found = true;
        }
        free(copy);
        line = end ? end + 1 : NULL;
    }
    return found;
}

static const char *share_drafter(const jv *leader, const jv *rec, const jv *rows) {
    const jv *argv = share_get(share_get(leader, "instance"), "launch");
    const char *entry = jv_str(share_get(rec, "entry"));
    const char *e = entry ? entry : "";
    if (share_flag(argv, "--dflash") || share_entry_key(e, "dflash")) return "dflash";
    if (share_flag(argv, "--dspark") || share_entry_key(e, "dspark")) return "dspark";
    if (share_flag(argv, "--mtp") || share_flag(argv, "--mtp-model") || share_flag(argv, "--mtp-draft")
        || share_entry_key(e, "mtp") || share_entry_key(e, "mtp_model")) return "mtp";
    for (int i = 0; jv_is_arr(rows) && i < rows->len; i++) {
        double steps;
        if (share_int(share_get(share_get(jv_at(rows, i), "drafts"), "steps"), &steps) && steps > 0) return "other";
    }
    return "none";
}

static void share_model_base(const jv *rec, const jv *leader, char *out, size_t cap) {
    out[0] = '\0';
    const char *entry = jv_str(share_get(rec, "entry"));
    for (const char *line = entry; line && *line;) {
        const char *end = strchr(line, '\n');
        const size_t len = end ? (size_t)(end - line) : strlen(line);
        if (len >= 8 && strncmp(line, "model = ", 8) == 0) {
            const char *v = line + 8;
            const size_t vlen = len - 8;
            const char *slash = NULL;
            for (size_t i = 0; i < vlen; i++)
                if (v[i] == '/') slash = v + i;
            const char *base = slash ? slash + 1 : v;
            snprintf(out, cap, "%.*s", (int)(vlen - (size_t)(base - v)), base);
            break;
        }
        line = end ? end + 1 : NULL;
    }
    if (!out[0]) {
        const jv *argv = share_get(share_get(leader, "instance"), "launch");
        for (int i = 0; jv_is_arr(argv) && i < argv->len; i++) {
            const char *a = jv_str(jv_at(argv, i));
            if (!a || strcmp(a, "--model") != 0) continue;
            const char *path = jv_str(jv_at(argv, i + 1));
            if (path) {
                const char *slash = strrchr(path, '/');
                snprintf(out, cap, "%s", slash ? slash + 1 : path);
            }
            break;
        }
    }
}

static bool share_file_ok(char *out) {
    const size_t n = strlen(out);
    bool ok = n >= 6 && n <= 124 && share_alnum((unsigned char)out[0]) && strcmp(out + n - 5, ".gguf") == 0;
    for (size_t i = 1; ok && i + 5 < n; i++) {
        const char c = out[i];
        if (!share_alnum((unsigned char)c) && c != '.' && c != '_' && c != '+' && c != '-') ok = false;
    }
    if (!ok) out[0] = '\0';
    return ok;
}

static bool share_quant_sep(char c) {
    return share_space((unsigned char)c) || c == '_' || c == '.' || c == '-';
}

static bool share_quant_end(const char *s, size_t at, size_t n) {
    return at == n || share_quant_sep(s[at]);
}

static size_t share_quant_body(const char *s, size_t at, size_t n) {
    size_t i = at;
    if (i < n && (s[i] == 'i' || s[i] == 'I')) i++;
    if (i < n && (s[i] == 'q' || s[i] == 'Q') && i + 1 < n && isdigit((unsigned char)s[i + 1])) {
        i += 2;
        size_t best = share_quant_end(s, i, n) ? i : 0;
        while (i < n && s[i] == '_' && i + 1 < n && share_alnum((unsigned char)s[i + 1])) {
            i++;
            while (i < n && share_alnum((unsigned char)s[i])) i++;
            if (share_quant_end(s, i, n)) best = i;
        }
        if (best) return best - at;
    }
    i = at;
    if (n - i >= 5 && strncasecmp(s + i, "mxfp", 4) == 0 && isdigit((unsigned char)s[i + 4]) && share_quant_end(s, i + 5, n)) return 5;
    if (n - i >= 4 && strncasecmp(s + i, "bf16", 4) == 0 && share_quant_end(s, i + 4, n)) return 4;
    if (n - i >= 3 && strncasecmp(s + i, "f16", 3) == 0 && share_quant_end(s, i + 3, n)) return 3;
    return 0;
}

static size_t share_quant_at(const char *s, size_t at, size_t n, size_t *qstart) {
    if (n - at >= 3 && strncasecmp(s + at, "ud-", 3) == 0) {
        const size_t len = share_quant_body(s, at + 3, n);
        if (len) {
            *qstart = at + 3;
            return len;
        }
    }
    const size_t len = share_quant_body(s, at, n);
    if (len) *qstart = at;
    return len;
}

static bool share_quant(const char *s, size_t *match_at, size_t *q, size_t *qlen) {
    const size_t n = strlen(s);
    for (size_t p = 0; p <= n; p++) {
        if (p == 0) {
            const size_t len = share_quant_at(s, 0, n, q);
            if (len) {
                *match_at = 0;
                *qlen = len;
                return true;
            }
        }
        if (p < n && share_quant_sep(s[p])) {
            const size_t len = share_quant_at(s, p + 1, n, q);
            if (len) {
                *match_at = p;
                *qlen = len;
                return true;
            }
        }
    }
    return false;
}

static const char *share_family(const char *text) {
    if (share_ci_has(text, "deepseek") || share_ci_has(text, "ds4")) return "deepseek";
    if (share_ci_has(text, "glm")) return "glm";
    if (share_ci_has(text, "qwen")) return "qwen";
    if (share_ci_has(text, "muse")) return "muse";
    if (share_ci_has(text, "hy4") || share_ci_has(text, "hy_v4") || share_ci_has(text, "hunyuan")) return "hy4";
    if (share_ci_has(text, "ergo")) return "ergo";
    if (share_ci_has(text, "mistral")) return "mistral";
    return "other";
}

static bool share_file_named(const char *file, const share_list *names) {
    for (int i = 0; file[0] && i < names->n; i++)
        if (share_has_name(file, names->v[i])) return true;
    return false;
}

static int share_catalog_file(const char *id, char *out, size_t cap) {
    out[0] = '\0';
    int count = 0;
    const catalog_item *items = catalog_lock_with_parked(&count);
    const catalog_item *it = count > 0 ? catalog_find(items, count, id) : NULL;
    if (it) {
        const char *slash = strrchr(it->model, '/');
        snprintf(out, cap, "%s", slash ? slash + 1 : it->model);
    }
    catalog_unlock();
    return count <= 0 ? -1 : out[0] ? 1 : 0;
}

static const char *share_catalog_id(const char *model_id) {
    if (model_id && strcmp(model_id, "glm-5.3-flash-q4_k-attnq8") == 0) return "glm53-q4";
    return model_id;
}

static bool share_put_model(jb *b, const jv *rec, const jv *leader, const share_list *names,
                            jb *free_text, bool automatic, share_refusal *no) {
    const char *model_id = jv_str(share_get(share_get(rec, "summary"), "modelId"));
    const char *catalog_id = share_catalog_id(model_id);
    const package_meta *pm = catalog_id ? package_for(catalog_id) : NULL;
    if (automatic && !pm) {
        no->why = "Only models from Jucee's catalog upload by themselves. Share this one by hand to check it first.";
        return false;
    }
    char file[160];
    share_model_base(rec, leader, file, sizeof(file));
    if (automatic) {
        char want[160];
        const int known = share_catalog_file(pm->id, want, sizeof(want));
        if (known < 0) {
            no->status = 500;
            no->type = "catalog";
            no->why = "Couldn't read Jucee's model catalog.";
            return false;
        }
        if (known == 0 || !file[0] || strcmp(file, want) != 0) {
            no->why = "This run's model file isn't the catalog's file for its model. Share it by hand to check it first.";
            return false;
        }
    }
    share_file_ok(file);
    const bool cut = share_file_named(file, names);
    share_obj o;
    if (pm) {
        share_open(&o, b);
        share_put_key_str(&o, "catalogId", pm->id);
        share_put_key_str(&o, "name", pm->name);
        share_put_key_str(&o, "quant", pm->quant);
        share_put_key_str(&o, "family", share_family(pm->name));
    } else {
        if (!file[0]) {
            no->why = "This result does not say which model file it ran, so it cannot be shared.";
            return false;
        }
        char *stem = strndup(file, strlen(file) - 5);
        if (!stem) abort();
        for (int i = 0; cut && i < names->n; i++) {
            char *next = share_cut_name(stem, names->v[i], "-");
            free(stem);
            stem = next;
        }
        size_t at = 0, q = 0, qlen = 0;
        const bool found = share_quant(stem, &at, &q, &qlen);
        char name[128] = "";
        size_t nlen = 0;
        bool gap = false;
        const size_t head = found ? at : strlen(stem);
        for (size_t i = 0; i < head; i++) {
            char c = stem[i];
            if (c == '-' || c == '_') c = ' ';
            if (!(share_alnum((unsigned char)c) || c == ' ' || c == '.' || c == '(' || c == ')' || c == '+')) continue;
            if (c == ' ') {
                gap = true;
                continue;
            }
            if (gap && nlen && nlen + 1 < sizeof(name)) name[nlen++] = ' ';
            gap = false;
            if (nlen + 1 < sizeof(name)) name[nlen++] = c;
        }
        name[nlen > 80 ? 80 : nlen] = '\0';
        char quant[40] = "";
        if (found) {
            snprintf(quant, sizeof(quant), "%.*s", (int)(qlen > 32 ? 32 : qlen), stem + q);
            for (char *c = quant; *c; c++) *c = (char)toupper((unsigned char)*c);
        } else {
            snprintf(quant, sizeof(quant), "UNKNOWN");
        }
        share_open(&o, b);
        share_put_key_str(&o, "name", name[0] ? name : "Custom model");
        share_put_key_str(&o, "quant", quant);
        share_put_key_str(&o, "family", share_family(stem));
        jb_printf(free_text, "%s\n%s\n", name[0] ? name : "Custom model", quant);
        free(stem);
    }
    if (file[0] && !cut && !automatic) {
        share_put_key_str(&o, "file", file);
        jb_printf(free_text, "%s\n", file);
    }
    share_close(&o);
    return true;
}

static bool share_perf_row(jb *b, const jv *r) {
    double tps, prefill, ttft;
    if (!jv_is_obj(r) || !share_num(share_get(r, "tokensPerSecond"), &tps) || !(tps > 0)
        || !share_num(share_get(r, "prefillTokensPerSecond"), &prefill) || !(prefill > 0)
        || !share_num(share_get(r, "ttftSeconds"), &ttft) || !(ttft > 0))
        return false;
    static const char *const required[] = {"target", "trial", "promptTokens", "completionTokens"};
    for (size_t i = 0; i < 4; i++)
        if (!share_int(share_get(r, required[i]), NULL)) return false;
    static const struct { const char *key; bool integer; } keys[] = {
        {"target", true}, {"trial", true}, {"promptTokens", true}, {"promptRawTokens", true},
        {"completionTokens", true}, {"ttftSeconds", false}, {"prefillTokensPerSecond", false},
        {"tokensPerSecond", false}, {"seconds", false},
    };
    share_obj o;
    share_open(&o, b);
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        double v;
        if (keys[i].integer ? share_int(share_get(r, keys[i].key), &v) : share_num(share_get(r, keys[i].key), &v))
            share_put_key_num(&o, keys[i].key, v);
    }
    if (jv_is_true(share_get(r, "specPrefill"))) {
        share_put_key_bool(&o, "specPrefill", true);
        double v;
        if (share_num(share_get(r, "specPrefillTokensPerSecond"), &v)) share_put_key_num(&o, "specPrefillTokensPerSecond", v);
    }
    double wait;
    if (share_num(share_get(r, "diskRowsWaitSeconds"), &wait)) share_put_key_num(&o, "diskRowsWaitSeconds", wait);
    const char *text = jv_str(share_get(r, "text"));
    if (text && (strcmp(text, "prose") == 0 || strcmp(text, "code") == 0)) share_put_key_str(&o, "text", text);
    const jv *drafts = share_get(r, "drafts");
    double steps, accepted;
    if (share_int(share_get(drafts, "steps"), &steps) && steps > 0 && share_int(share_get(drafts, "accepted"), &accepted)) {
        share_key(&o, "drafts");
        share_obj d;
        share_open(&d, b);
        share_put_key_num(&d, "steps", steps);
        share_put_key_num(&d, "accepted", accepted);
        share_close(&d);
    }
    share_close(&o);
    return true;
}

static bool share_at_once_row(jb *b, const jv *r) {
    if (!jv_is_obj(r)) return false;
    if (!share_int(share_get(r, "target"), NULL) || !share_int(share_get(r, "requests"), NULL)
        || !share_num(share_get(r, "aloneMean"), NULL) || !share_num(share_get(r, "totalTokensPerSecond"), NULL))
        return false;
    share_obj o;
    share_open(&o, b);
    static const struct { const char *key; bool integer; } keys[] = {
        {"target", true}, {"requests", true}, {"aloneMean", false}, {"totalTokensPerSecond", false}, {"ratio", false},
    };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        double v;
        if (keys[i].integer ? share_int(share_get(r, keys[i].key), &v) : share_num(share_get(r, keys[i].key), &v))
            share_put_key_num(&o, keys[i].key, v);
    }
    const char *text = jv_str(share_get(r, "text"));
    if (text && (strcmp(text, "prose") == 0 || strcmp(text, "code") == 0)) share_put_key_str(&o, "text", text);
    share_close(&o);
    return true;
}

static bool share_intel_row(jb *b, const jv *r, const jv *thinking, const bench_set *sets, int nsets) {
    const char *set = jv_str(share_get(r, "set"));
    if (!jv_is_obj(r) || !set) return false;
    const bench_set *known = NULL;
    for (int i = 0; i < nsets && !known; i++)
        if (strcmp(sets[i].id, set) == 0) known = &sets[i];
    if (!known) return false;
    double asked;
    if (!share_int(share_get(r, "asked"), &asked) || !(asked > 0)) return false;
    const bool score = strcmp(known->kind, "score") == 0;
    if (score && (!share_num(share_get(r, "meanNll"), NULL) || !share_num(share_get(r, "standardError"), NULL))) return false;
    if (!score && !share_int(share_get(r, "correct"), NULL)) return false;
    share_obj o;
    share_open(&o, b);
    share_put_key_str(&o, "set", known->id);
    share_put_key_str(&o, "label", known->label);
    share_put_key_str(&o, "kind", known->kind);
    static const struct { const char *key; bool integer; bool score_only; } keys[] = {
        {"asked", true, false}, {"of", true, false}, {"correct", true, false}, {"unanswered", true, false},
        {"meanNll", false, true}, {"standardError", false, true}, {"tokens", true, true}, {"seconds", false, false},
    };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        if (keys[i].score_only && !score) continue;
        double v;
        if (keys[i].integer ? share_int(share_get(r, keys[i].key), &v) : share_num(share_get(r, keys[i].key), &v))
            share_put_key_num(&o, keys[i].key, v);
    }
    const jv *t = share_get(r, "thinking");
    if (!share_bool(t)) t = thinking;
    if (share_bool(t)) share_put_key_bool(&o, "thinking", jv_is_true(t));
    share_close(&o);
    return true;
}

static bool share_handle_ok(const char *handle) {
    const size_t n = strlen(handle);
    if (n < 2 || n > 32) return false;
    for (size_t i = 0; i < n; i++)
        if (!share_alnum((unsigned char)handle[i]) && handle[i] != '_' && handle[i] != '.' && handle[i] != '-') return false;
    return true;
}

static bool share_handle_private(const char *handle, const share_list *names) {
    if (share_pii(handle)) return true;
    for (int i = 0; i < names->n; i++)
        if (share_ci_has(handle, names->v[i])) return true;
    return false;
}

static bool share_walk_pii(const jv *v, bool in_client) {
    if (!v) return false;
    if (v->t == JV_STR) return share_pii(v->s);
    if (v->t == JV_ARR) {
        for (int i = 0; i < v->len; i++)
            if (share_walk_pii(&v->kids[i], false)) return true;
        return false;
    }
    if (v->t != JV_OBJ) return false;
    for (int i = 0; i < v->len; i++) {
        if (share_pii(v->keys[i])) return true;
        if (in_client && strcmp(v->keys[i], "build") == 0) continue;
        if (share_walk_pii(&v->kids[i], false)) return true;
    }
    return false;
}

static bool share_self_check(const char *payload, const char *free_text, const share_list *names) {
    for (int i = 0; i < names->n; i++)
        if (share_has_name(free_text, names->v[i])) return false;
    jv *parsed = jv_parse(payload);
    if (!jv_is_obj(parsed)) {
        jv_free(parsed);
        return false;
    }
    bool dirty = false;
    for (int i = 0; i < parsed->len && !dirty; i++) {
        if (share_pii(parsed->keys[i])) dirty = true;
        else dirty = share_walk_pii(&parsed->kids[i], strcmp(parsed->keys[i], "client") == 0);
    }
    jv_free(parsed);
    return !dirty;
}

static pthread_mutex_t share_mac_mu = PTHREAD_MUTEX_INITIALIZER;

static int share_mac_read(const char *path, char *out) {
    out[0] = '\0';
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return errno == ENOENT ? 0 : -2;
    char text[40];
    const ssize_t n = read(fd, text, sizeof(text));
    close(fd);
    if (n < 0) return -2;
    if (n != 32 && !(n == 33 && text[32] == '\n')) return -1;
    for (int i = 0; i < 32; i++)
        if (!isdigit((unsigned char)text[i]) && (text[i] < 'a' || text[i] > 'f')) return -1;
    memcpy(out, text, 32);
    out[32] = '\0';
    return 1;
}

static void share_mac_sweep(const char *dir) {
    static const char prefix[] = "community-mac-id.tmp.";
    DIR *d = opendir(dir);
    if (!d) return;
    const struct dirent *e;
    while ((e = readdir(d)) != NULL)
        if (strncmp(e->d_name, prefix, sizeof(prefix) - 1) == 0) unlinkat(dirfd(d), e->d_name, 0);
    closedir(d);
}

static bool share_mac_id(char *out) {
    char dir[MAX_PATH_LEN], path[MAX_PATH_LEN], lock[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 48];
    state_dir(dir, sizeof(dir));
    state_file(dir, "community-mac-id", path, sizeof(path));
    state_file(dir, "community-mac-id.lock", lock, sizeof(lock));
    const int first = share_mac_read(path, out);
    if (first != 0 && first != -1) return first == 1;
    pthread_mutex_lock(&share_mac_mu);
    const int held = open(lock, O_RDONLY | O_CREAT | O_CLOEXEC, 0600);
    const bool locked = held >= 0 && flock(held, LOCK_EX) == 0;
    const bool unlockable = held < 0 ? errno == EACCES : !locked && (errno == ENOTSUP || errno == EOPNOTSUPP);
    const int found = share_mac_read(path, out);
    if ((locked || unlockable) && (found == 0 || found == -1) && tmp_path_for(path, tmp, sizeof(tmp))) {
        if (locked) share_mac_sweep(dir);
        unsigned char bytes[16];
        char id[33];
        arc4random_buf(bytes, sizeof(bytes));
        for (size_t i = 0; i < sizeof(bytes); i++)
            snprintf(id + i * 2, 3, "%02x", bytes[i]);
        id[32] = '\n';
        const int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        bool wrote = fd >= 0 && write(fd, id, sizeof(id)) == (ssize_t)sizeof(id) && fsync(fd) == 0;
        if (fd >= 0 && close(fd) != 0) wrote = false;
        if (wrote && rename(tmp, path) == 0) share_mac_read(path, out);
        else if (fd >= 0) unlink(tmp);
    }
    if (held >= 0) close(held);
    pthread_mutex_unlock(&share_mac_mu);
    return out[0] != '\0';
}

static bool share_build_ok(const char *git) {
    static const char prefix[] = "jucee-supervisor-";
    if (!git || strncmp(git, prefix, sizeof(prefix) - 1) != 0) return false;
    const char *hex = git + sizeof(prefix) - 1;
    const size_t n = strlen(hex);
    if (n < 7 || n > 40) return false;
    for (size_t i = 0; i < n; i++)
        if (!isdigit((unsigned char)hex[i]) && (hex[i] < 'a' || hex[i] > 'f')) return false;
    return true;
}

static bool share_payload(const jv *rec, const jv *opts, bool automatic, bool with_mac, jb *out, share_refusal *no) {
    no->status = 409;
    no->type = "not_shareable";
    const jv *s = share_get(rec, "summary");
    if (!jv_is_obj(s)) {
        no->why = "This is not a Jucee benchmark result.";
        return false;
    }
    const char *status = jv_str(share_get(s, "status"));
    if (!status || strcmp(status, "done") != 0 || jv_truthy(share_get(s, "error"))) {
        no->why = "This run did not finish, so it cannot be shared.";
        return false;
    }
    const char *strategy = jv_str(share_get(s, "strategy"));
    if (!strategy || (strcmp(strategy, "single") && strcmp(strategy, "pipeline") && strcmp(strategy, "tensor")
                      && strcmp(strategy, "helper"))) {
        no->why = "This result does not say how the model was spread across machines, so it cannot be shared.";
        return false;
    }
    const jv *all = share_get(rec, "machines");
    const int total = jv_is_arr(all) ? all->len : 0;
    share_machine *used = calloc((size_t)(total ? total : 1), sizeof(*used));
    if (!used) abort();
    int count = 0;
    const bool single = strcmp(strategy, "single") == 0;
    for (int i = 0; i < total; i++) {
        const jv *m = jv_at(all, i);
        if (!jv_is_obj(m)) continue;
        used[count].m = m;
        used[count].leads = jv_is_true(share_get(m, "leads"));
        used[count].index = count;
        count++;
    }
    if (!count) {
        free(used);
        no->why = "This result has no hardware snapshot, so it cannot be shared.";
        return false;
    }
    if (single) {
        int pick = 0;
        for (int i = 0; i < count; i++)
            if (used[i].leads) {
                pick = i;
                break;
            }
        used[0] = used[pick];
        used[0].index = 0;
        count = 1;
    }
    const jv *leader = used[0].m;
    for (int i = 0; i < count; i++)
        if (used[i].leads) {
            leader = used[i].m;
            break;
        }
    const jv *plan = share_get(share_get(rec, "plan"), "machines");
    for (int i = 0; i < count; i++) {
        share_machine *sm = &used[i];
        const jv *node = share_get(sm->m, "node");
        double bytes = 0;
        if (!share_chip(jv_str(share_get(node, "chipId")), sm->chip, sizeof(sm->chip))) {
            free(used);
            no->why = "A machine in this result does not say which chip it has, so it cannot be shared.";
            return false;
        }
        if (!share_num(share_get(sm->m, "memoryPhysicalBytes"), &bytes) || bytes == 0) {
            free(used);
            no->why = "A machine in this result does not say how much memory it has, so it cannot be shared.";
            return false;
        }
        sm->product = share_product(node);
        sm->memory_gb = round(bytes / 1073741824.0);
        const char *node_id = jv_str(share_get(sm->m, "nodeId"));
        for (int k = 0; !single && node_id && node_id[0] && jv_is_arr(plan) && k < plan->len; k++) {
            const jv *p = jv_at(plan, k);
            const char *pid = jv_str(share_get(p, "nodeId"));
            if (!jv_is_obj(p) || !pid || strcmp(pid, node_id) != 0) continue;
            const char *layers = jv_str(share_get(p, "layers"));
            if (layers && share_layers_ok(layers)) sm->share = layers;
            break;
        }
    }
    const char *build = jv_str(share_get(share_get(leader, "build"), "git"));
    if (!share_build_ok(build)) {
        free(used);
        no->why = "This result was not made by a clean Jucee build, so it cannot be shared.";
        return false;
    }
    int builds = 0;
    const char *first_build = NULL;
    for (int i = 0; i < count; i++) {
        const char *g = jv_str(share_get(share_get(used[i].m, "build"), "git"));
        if (!g) continue;
        if (!first_build) {
            first_build = g;
            builds = 1;
        } else if (strcmp(first_build, g) != 0) {
            builds = 2;
        }
    }
    share_machine *order = calloc((size_t)count, sizeof(*order));
    if (!order) abort();
    memcpy(order, used, (size_t)count * sizeof(*order));
    qsort(order, (size_t)count, sizeof(*order), share_machine_order);

    double finished = 0, started = 0, ended = 0;
    const bool has_started = share_num(share_get(s, "startedAt"), &started) && started != 0;
    const bool has_ended = share_num(share_get(s, "finishedAt"), &ended) && ended != 0;
    finished = has_ended ? ended : has_started ? started : 0;
    if (!finished) {
        free(used);
        free(order);
        no->why = "This result does not say when it ran, so it cannot be shared.";
        return false;
    }

    share_list names = {0};
    share_identifying(rec, &names);
    jb free_text = {0};
    jb model = {0};
    if (!share_put_model(&model, rec, leader, &names, &free_text, automatic, no)) {
        free(used);
        free(order);
        share_list_free(&names);
        jb_free(&free_text);
        jb_free(&model);
        return false;
    }

    const jv *tests = share_get(rec, "tests");
    const jv *tperf = share_get(tests, "performance");
    const jv *tintel = share_get(tests, "intelligence");
    const jv *perf_raw = share_get(s, "performance");
    jb rows = {0};
    int row_count = 0;
    for (int i = 0; jv_is_arr(perf_raw) && i < perf_raw->len; i++) {
        jb row = {0};
        if (share_perf_row(&row, jv_at(perf_raw, i))) {
            if (row_count++) jb_putc(&rows, ',');
            jb_puts(&rows, row.p);
        }
        jb_free(&row);
    }
    const jv *at_once = share_get(s, "atOnce");
    jb crowd = {0};
    int crowd_count = 0;
    for (int i = 0; jv_is_arr(at_once) && i < at_once->len; i++) {
        jb row = {0};
        if (share_at_once_row(&row, jv_at(at_once, i))) {
            if (crowd_count++) jb_putc(&crowd, ',');
            jb_puts(&crowd, row.p);
        }
        jb_free(&row);
    }
    bench_set sets[64];
    const int nsets = bench_sets_known(sets, 64);
    const jv *thinking = share_get(tintel, "thinking");
    if (!share_bool(thinking)) thinking = NULL;
    const jv *intel_raw = share_get(s, "intelligence");
    jb intel = {0};
    int intel_count = 0;
    for (int i = 0; jv_is_arr(intel_raw) && i < intel_raw->len; i++) {
        jb row = {0};
        if (share_intel_row(&row, jv_at(intel_raw, i), thinking, sets, nsets)) {
            if (intel_count++) jb_putc(&intel, ',');
            jb_puts(&intel, row.p);
        }
        jb_free(&row);
    }

    bool ok = true;
    if (!row_count && !intel_count) {
        ok = false;
        no->why = "This result has no measured speed or score, so it cannot be shared.";
    }

    const char *handle = NULL;
    char handle_buf[64] = "";
    char *note = NULL;
    if (ok) {
        const char *h = jv_str(share_get(opts, "handle"));
        if (h) {
            const char *start;
            size_t n;
            share_trimmed(h, &start, &n);
            snprintf(handle_buf, sizeof(handle_buf), "%.*s", (int)(n < 60 ? n : 60), start);
            if (n && (n > 32 || !share_handle_ok(handle_buf))) {
                ok = false;
                no->status = 400;
                no->type = "bad_handle";
                no->why = "A public name is 2 to 32 letters, digits, dots, dashes or underscores.";
            } else if (n && share_handle_private(handle_buf, &names)) {
                ok = false;
                no->status = 400;
                no->type = "bad_handle";
                no->why = "That public name looks like a machine name or an address. Pick another.";
            } else if (n) {
                handle = handle_buf;
            }
        }
        const char *raw_note = jv_str(share_get(opts, "note"));
        if (ok && raw_note) {
            note = share_scrub_note(raw_note, &names);
            if (!note[0]) {
                free(note);
                note = NULL;
            }
        }
    }

    if (ok) {
        share_obj root;
        share_open(&root, out);
        share_put_key_str(&root, "schema", "jucee.bench.v1");
        share_key(&root, "client");
        share_obj client;
        share_open(&client, out);
        share_put_key_str(&client, "build", build);
        share_put_key_bool(&client, "buildsMatch", builds <= 1);
        share_put_key_str(&client, "source", "console");
        share_put_key_str(&client, "scrubber", SHARE_SCRUBBER);
        char mac[33];
        if (with_mac && share_mac_id(mac)) share_put_key_str(&client, "macId", mac);
        share_close(&client);

        share_key(&root, "run");
        share_obj run;
        share_open(&run, out);
        const time_t when = (time_t)floor(finished);
        struct tm tm;
        char day[16] = "";
        if (gmtime_r(&when, &tm)) strftime(day, sizeof(day), "%Y-%m-%d", &tm);
        share_put_key_str(&run, "date", day);
        if (has_started && has_ended && ended > started) share_put_key_num(&run, "durationSeconds", round(ended - started));
        const char *scheme = jv_str(share_get(s, "promptScheme"));
        if (scheme && (strcmp(scheme, "exact") == 0 || strcmp(scheme, "fixed") == 0)) share_put_key_str(&run, "promptScheme", scheme);
        share_close(&run);

        share_key(&root, "model");
        jb_puts(out, model.p);

        share_key(&root, "setup");
        share_obj setup;
        share_open(&setup, out);
        share_put_key_str(&setup, "strategy", strategy);
        const jv *decode_leader = share_get(s, "decodeLeader");
        if (share_bool(decode_leader)) share_put_key_bool(&setup, "decodeLeader", jv_is_true(decode_leader));
        if (jv_truthy(share_get(s, "blend"))) share_put_key_bool(&setup, "blend", true);
        double ctx = 0;
        const jv *ctx_from[] = {
            share_get(share_get(leader, "instance"), "ctx"),
            share_get(share_get(rec, "launch"), "ctx"),
            share_get(share_get(rec, "plan"), "context"),
        };
        for (int i = 0; i < 3 && !ctx; i++)
            if (!share_int(ctx_from[i], &ctx)) ctx = 0;
        if (ctx) share_put_key_num(&setup, "ctx", ctx);
        const jv *ssd = share_get(share_get(rec, "launch"), "ssdStreaming");
        if (share_bool(ssd)) share_put_key_bool(&setup, "ssdStreaming", jv_is_true(ssd));
        share_put_key_str(&setup, "drafter", share_drafter(leader, rec, perf_raw));
        share_put_interconnect(&setup, used, count);
        share_key(&setup, "machines");
        jb_putc(out, '[');
        for (int i = 0; i < count; i++) {
            if (i) jb_putc(out, ',');
            share_put_machine(out, &order[i]);
        }
        jb_putc(out, ']');
        share_close(&setup);

        if (row_count) {
            share_key(&root, "performance");
            share_obj perf;
            share_open(&perf, out);
            double v;
            if (share_int(share_get(tperf, "generationTokens"), &v) && v > 0) share_put_key_num(&perf, "generationTokens", v);
            if (share_int(share_get(tperf, "repeats"), &v) && v > 0) share_put_key_num(&perf, "repeats", v);
            share_key(&perf, "rows");
            jb_putc(out, '[');
            jb_puts(out, rows.p);
            jb_putc(out, ']');
            if (crowd_count) {
                share_key(&perf, "atOnce");
                jb_putc(out, '[');
                jb_puts(out, crowd.p);
                jb_putc(out, ']');
            }
            share_close(&perf);
        }
        if (intel_count) {
            share_key(&root, "intelligence");
            jb_putc(out, '[');
            jb_puts(out, intel.p);
            jb_putc(out, ']');
        }
        if (handle) {
            share_put_key_str(&root, "handle", handle);
            jb_printf(&free_text, "%s\n", handle);
        }
        if (note) {
            share_put_key_str(&root, "note", note);
            jb_printf(&free_text, "%s\n", note);
        }
        share_close(&root);
        if (out->failed || !out->p
            || !share_self_check(out->p, free_text.p ? free_text.p : "", &names)) {
            ok = false;
            no->status = 409;
            no->type = "privacy_check";
            no->why = "Couldn't upload the benchmark. It contains personal info.";
        }
    }

    free(note);
    free(used);
    free(order);
    share_list_free(&names);
    jb_free(&free_text);
    jb_free(&model);
    jb_free(&rows);
    jb_free(&crowd);
    jb_free(&intel);
    return ok;
}

static bool share_record(const char *id, const jv *opts, bool automatic, bool with_mac, jb *out, share_refusal *no) {
    pthread_once(&share_patterns_once, share_patterns_compile);
    if (!share_patterns_ok) {
        *no = (share_refusal){500, "privacy_check", "Couldn't upload the benchmark. The privacy check didn't run."};
        return false;
    }
    char dir[MAX_PATH_LEN], file[64], full[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    snprintf(file, sizeof(file), "%s.json", id);
    path_join(full, sizeof(full), dir, file);
    buf text = {0};
    if (!read_file(full, &text) || !text.ptr) {
        buf_free(&text);
        *no = (share_refusal){404, "not_found", "No such benchmark."};
        return false;
    }
    jv *rec = jv_parse(text.ptr);
    buf_free(&text);
    *no = (share_refusal){409, "not_shareable", "This is not a Jucee benchmark result."};
    const bool ok = jv_is_obj(rec) && share_payload(rec, opts, automatic, with_mac, out, no);
    jv_free(rec);
    if (!ok && strcmp(no->type, "privacy_check") == 0)
        log_line("benchmark %s: export blocked by privacy check", id);
    return ok;
}

static bool share_build(int fd, const char *id, const jv *opts, bool with_mac, jb *out) {
    share_refusal no;
    if (share_record(id, opts, false, with_mac, out, &no)) return true;
    respond_error(fd, no.status, no.type, no.why);
    return false;
}

static bool share_vouched(int fd) {
    if (peer_is_loopback(fd)) return true;
    uint8_t key[32];
    const bool clustered = cluster_key(key);
    memset(key, 0, sizeof(key));
    return clustered;
}

void share_export(int fd, const char *method, const char *id, const char *body) {
    const bool post = strcmp(method, "POST") == 0;
    if (!post && strcmp(method, "GET") != 0) {
        respond_error(fd, 405, "method", "GET or POST");
        return;
    }
    jv *opts = NULL;
    if (post && body && body[0]) {
        opts = jv_parse(body);
        if (!jv_is_obj(opts)) {
            jv_free(opts);
            respond_error(fd, 400, "bad_request", "Send a public name and a note as JSON, or nothing.");
            return;
        }
    }
    jb out = {0};
    if (share_build(fd, id, opts, post && share_vouched(fd), &out)) respond(fd, 200, "application/json", out.p, out.len);
    jv_free(opts);
    jb_free(&out);
}

static const char *share_url(void) {
    const char *test = getenv("JUCEE_TEST_COMMUNITY_URL");
    if (test) return strncmp(test, "http://127.0.0.1:", 17) == 0 ? test : NULL;
    return SHARE_URL;
}

static bool share_run_id(const char *s) {
    if (!s || strlen(s) != 10) return false;
    for (const char *p = s; *p; p++)
        if (!((*p >= 'a' && *p <= 'z') || (*p >= '2' && *p <= '9'))) return false;
    return true;
}

static bool share_error_is(const jv *ans, const char *word) {
    const char *said = jv_str(share_get(ans, "error"));
    return said && strcmp(said, word) == 0;
}

static bool share_error_word(const char *s) {
    const size_t n = s ? strlen(s) : 0;
    if (!n || n > 40) return false;
    for (size_t i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || s[i] == '_')) return false;
    return true;
}

static void share_reply(jb *b, int code, const jv *ans) {
    share_obj o;
    share_open(&o, b);
    share_put_key_num(&o, "code", code);
    const char *run = jv_str(share_get(ans, "id"));
    if (share_run_id(run)) {
        share_put_key_str(&o, "id", run);
        if (code == 201 || code == 409) {
            char link[64];
            snprintf(link, sizeof(link), SHARE_LINK "%s", run);
            share_put_key_str(&o, "link", link);
        }
    }
    const char *error = jv_str(share_get(ans, "error"));
    if (share_error_word(error)) share_put_key_str(&o, "error", error);
    const char *message = jv_str(share_get(ans, "message"));
    if (message && message[0]) {
        size_t n = strlen(message);
        if (n > 300) {
            n = 300;
            while (n && ((unsigned char)message[n] & 0xC0) == 0x80) n--;
        }
        char *cut = strndup(message, n);
        if (!cut) abort();
        share_put_key_str(&o, "message", cut);
        free(cut);
    }
    double wait;
    if (share_num(share_get(ans, "retryAfter"), &wait) && wait > 0 && wait <= 604800)
        share_put_key_num(&o, "retryAfter", ceil(wait));
    share_close(&o);
}

typedef enum { SHARE_ANSWERED, SHARE_UNSENT, SHARE_NO_REPLY, SHARE_NO_URL } share_outcome;

typedef struct {
    share_outcome how;
    int code;
    jv *ans;
} share_answer;

static share_answer share_post(const char *id, const char *payload) {
    share_answer a = {SHARE_NO_URL, 0, NULL};
    const char *url = share_url();
    if (!url) {
        log_line("benchmark %s: skipped upload (test server URL must be localhost)", id);
        return a;
    }
    char seconds[8];
    snprintf(seconds, sizeof(seconds), "%d", SHARE_SECONDS);
    char *argv[32];
    int n = 0;
    argv[n++] = "/usr/bin/curl";
    argv[n++] = "-sS";
    argv[n++] = "--max-time";
    argv[n++] = seconds;
    argv[n++] = "--max-filesize";
    argv[n++] = "65536";
    if (strncmp(url, "https://", 8) == 0) {
        argv[n++] = "--proto";
        argv[n++] = "=https";
    }
    argv[n++] = "-A";
    argv[n++] = "jucee-supervisor";
    argv[n++] = "-H";
    argv[n++] = "Content-Type: application/json";
    argv[n++] = "-H";
    argv[n++] = "Accept: application/json";
    argv[n++] = "-H";
    argv[n++] = "Expect:";
    argv[n++] = "--data-binary";
    argv[n++] = "@-";
    argv[n++] = "-w";
    argv[n++] = "\n%{size_upload} %{http_code}";
    argv[n++] = (char *)url;
    argv[n] = NULL;
    buf said = {0};
    const int rc = wizard_run(argv, NULL, payload, &said, SHARE_SECONDS + 5);
    char *text = said.ptr ? said.ptr : "";
    char *last = strrchr(text, '\n');
    long sent = -1;
    int code = 0;
    if (!last || sscanf(last + 1, "%ld %d", &sent, &code) != 2) sent = -1;
    if (rc != 0 || code < 100 || code > 599) {
        const char *why = strstr(text, "curl: ");
        const int len = why ? (int)strcspn(why, "\r\n") : 0;
        const bool unsent = sent == 0;
        log_line("benchmark %s: %s%s%.*s", id,
                 unsent ? "upload failed (couldn't reach Community Benchmarks)"
                        : "upload unconfirmed (no response from Community Benchmarks)",
                 why ? ": " : "", len > 200 ? 200 : len, why ? why : "");
        buf_free(&said);
        a.how = unsent ? SHARE_UNSENT : SHARE_NO_REPLY;
        return a;
    }
    *last = '\0';
    a.how = SHARE_ANSWERED;
    a.code = code;
    a.ans = jv_parse(text);
    buf_free(&said);
    log_line("benchmark %s: uploaded to Community Benchmarks (HTTP %d)", id, code);
    return a;
}

#define SHARE_TRIES 12
#define SHARE_GIVE_UP_SECONDS (7 * 86400.0)
#define SHARE_SWEEP_SECONDS 60
#define SHARE_SWEEP_MAX 3

typedef struct {
    char state[12];
    int code;
    char run[12];
    char message[304];
    int tries;
    double first, next;
} share_upload;

static pthread_mutex_t share_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t share_turn = PTHREAD_COND_INITIALIZER;
static char share_claimed[16][48];
static bool share_claimed_hand[16];

static bool share_claim_as(const char *id, bool hand) {
    bool got = false;
    pthread_mutex_lock(&share_mu);
    for (;;) {
        int open = -1;
        bool busy = false, by_hand = false;
        for (int i = 0; i < (int)(sizeof(share_claimed) / sizeof(share_claimed[0])); i++) {
            if (!share_claimed[i][0]) {
                if (open < 0) open = i;
            } else if (strcmp(share_claimed[i], id) == 0) {
                busy = true;
                by_hand = share_claimed_hand[i];
            }
        }
        if (hand && by_hand) break;
        if (!busy && open >= 0) {
            snprintf(share_claimed[open], sizeof(share_claimed[open]), "%s", id);
            share_claimed_hand[open] = hand;
            got = true;
            break;
        }
        pthread_cond_wait(&share_turn, &share_mu);
    }
    pthread_mutex_unlock(&share_mu);
    return got;
}

static void share_claim(const char *id) {
    share_claim_as(id, false);
}

static void share_release(const char *id) {
    pthread_mutex_lock(&share_mu);
    for (int i = 0; i < (int)(sizeof(share_claimed) / sizeof(share_claimed[0])); i++)
        if (strcmp(share_claimed[i], id) == 0) {
            share_claimed[i][0] = '\0';
            break;
        }
    pthread_cond_broadcast(&share_turn);
    pthread_mutex_unlock(&share_mu);
}
static const double share_waits[] = {60, 300, 1800, 7200, 21600, 86400};

static bool share_fast(void) {
    return getenv("JUCEE_TEST_COMMUNITY_URL") && getenv("JUCEE_TEST_SHARE_FAST");
}

static pthread_once_t share_official_once = PTHREAD_ONCE_INIT;
static bool share_official_yes;
static char share_official_why[160];

static bool share_release_tag(const char *v) {
    if (!v || v[0] != 'v' || !isdigit((unsigned char)v[1]) || strlen(v) > 32) return false;
    for (const char *p = v + 1; *p; p++)
        if (!isalnum((unsigned char)*p) && *p != '.' && *p != '-') return false;
    return true;
}

static void share_official_check(void) {
    SecCodeRef self = NULL;
    SecRequirementRef signer = NULL;
    bool signed_ok = false;
    if (SecCodeCopySelf(kSecCSDefaultFlags, &self) == errSecSuccess
        && SecRequirementCreateWithString(CFSTR(SHARE_SIGNER), kSecCSDefaultFlags, &signer) == errSecSuccess)
        signed_ok = SecCodeCheckValidity(self, kSecCSDefaultFlags, signer) == errSecSuccess;
    if (signer) CFRelease(signer);
    if (self) CFRelease(self);
    const bool release = share_release_tag(g_app_version);
    if (!signed_ok)
        snprintf(share_official_why, sizeof(share_official_why),
                 "this Jucee build is not signed by the Jucee team");
    else if (!release)
        snprintf(share_official_why, sizeof(share_official_why),
                 "this Jucee build is not a release (version %s)", g_app_version[0] ? g_app_version : "unknown");
    share_official_yes = signed_ok && release;
}

static bool share_official(void) {
    pthread_once(&share_official_once, share_official_check);
    return share_official_yes;
}

static void share_cut(const char *text, char *out, size_t cap) {
    size_t n = text ? strlen(text) : 0;
    if (n >= cap) {
        n = cap - 1;
        while (n && ((unsigned char)text[n] & 0xC0) == 0x80) n--;
    }
    memcpy(out, text ? text : "", n);
    out[n] = '\0';
}

static void share_upload_path(const char *id, char *out, size_t cap) {
    char dir[MAX_PATH_LEN], file[64];
    bench_results_dir(dir, sizeof(dir));
    snprintf(file, sizeof(file), "%s.upload", id);
    path_join(out, cap, dir, file);
}

static bool share_upload_read(const char *id, share_upload *u) {
    memset(u, 0, sizeof(*u));
    char path[MAX_PATH_LEN];
    share_upload_path(id, path, sizeof(path));
    buf text = {0};
    if (!read_file(path, &text) || !text.ptr) {
        buf_free(&text);
        return false;
    }
    jv *v = jv_parse(text.ptr);
    buf_free(&text);
    const char *state = jv_str(share_get(v, "state"));
    const bool ok = jv_is_obj(v) && state && state[0] && strlen(state) < sizeof(u->state);
    if (ok) {
        snprintf(u->state, sizeof(u->state), "%s", state);
        double d;
        if (share_int(share_get(v, "code"), &d)) u->code = (int)d;
        const char *run = jv_str(share_get(v, "run"));
        if (share_run_id(run)) snprintf(u->run, sizeof(u->run), "%s", run);
        share_cut(jv_str(share_get(v, "message")), u->message, sizeof(u->message));
        if (share_int(share_get(v, "tries"), &d)) u->tries = (int)d;
        if (share_num(share_get(v, "first"), &d)) u->first = d;
        if (share_num(share_get(v, "next"), &d)) u->next = d;
    }
    jv_free(v);
    return ok;
}

static void share_upload_write(const char *id, const share_upload *u) {
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN];
    share_upload_path(id, path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.part", path);
    jb b = {0};
    share_obj o;
    share_open(&o, &b);
    share_put_key_str(&o, "state", u->state);
    if (u->code) share_put_key_num(&o, "code", u->code);
    if (u->run[0]) share_put_key_str(&o, "run", u->run);
    if (u->message[0]) share_put_key_str(&o, "message", u->message);
    share_put_key_num(&o, "tries", u->tries);
    share_put_key_num(&o, "first", floor(u->first));
    share_put_key_num(&o, "next", ceil(u->next));
    share_close(&o);
    jb_putc(&b, '\n');
    FILE *f = b.failed ? NULL : fopen(tmp, "w");
    if (f) {
        const bool written = fwrite(b.p, 1, b.len, f) == b.len;
        if (fclose(f) == 0 && written && rename(tmp, path) == 0) {
            jb_free(&b);
            return;
        }
        unlink(tmp);
    }
    log_line("benchmark %s: failed to save upload status", id);
    jb_free(&b);
}

static void share_set_state(share_upload *u, const char *state, const char *message) {
    snprintf(u->state, sizeof(u->state), "%s", state);
    share_cut(message, u->message, sizeof(u->message));
}

static void share_wait(share_upload *u, double now, double at_least, const char *why) {
    const int last = (int)(sizeof(share_waits) / sizeof(share_waits[0])) - 1;
    const int i = u->tries < 1 ? 0 : u->tries - 1;
    double wait = share_fast() ? 1 : share_waits[i > last ? last : i];
    if (at_least > wait) wait = at_least;
    if (u->tries >= SHARE_TRIES || now + wait - u->first > SHARE_GIVE_UP_SECONDS) {
        share_set_state(u, "gave_up", why);
        u->next = 0;
        return;
    }
    share_set_state(u, "retry", why);
    u->next = now + wait;
}

static void share_mark(share_upload *u, const share_answer *a, double now) {
    u->code = a->code;
    const char *run = jv_str(share_get(a->ans, "id"));
    const bool named = share_run_id(run);
    if (named) snprintf(u->run, sizeof(u->run), "%s", run);
    const char *said = jv_str(share_get(a->ans, "message"));
    if (a->code == 201 || (a->code == 409 && named)) share_set_state(u, "published", "");
    else if (a->code == 202 || a->code == 409) share_set_state(u, "review", "");
    else if (a->code == 429) {
        double wait = 0;
        share_num(share_get(a->ans, "retryAfter"), &wait);
        share_wait(u, now, wait > 0 && wait <= 604800 ? wait : 0, "Community Benchmarks asked Jucee to wait.");
        return;
    } else if (a->code == 408 || a->code >= 500) {
        share_wait(u, now, 0, "Community Benchmarks had a problem on its side.");
        return;
    } else if (a->code == 400 && share_error_is(a->ans, "schema_invalid")) {
        share_wait(u, now, 0, "Community Benchmarks doesn't take this Jucee's format yet.");
        return;
    } else if (a->code < 400 || a->code > 499 || !share_error_word(jv_str(share_get(a->ans, "error")))) {
        share_wait(u, now, 0, "Community Benchmarks gave an answer Jucee didn't expect.");
        return;
    } else {
        char words[96];
        snprintf(words, sizeof(words), "Community Benchmarks refused this run (error %d).", a->code);
        share_set_state(u, "refused", said && said[0] ? said : words);
    }
    u->next = 0;
}

static void share_forget_locked(const char *id) {
    char path[MAX_PATH_LEN];
    share_upload_path(id, path, sizeof(path));
    unlink(path);
}

static void share_try(const char *id, share_upload *u) {
    const double now = now_sec();
    if (!u->first) u->first = now;
    jb out = {0};
    share_refusal no;
    if (!share_record(id, NULL, true, true, &out, &no)) {
        jb_free(&out);
        if (no.status == 404) {
            share_forget_locked(id);
            return;
        }
        u->code = 0;
        if (no.status == 500) {
            u->tries++;
            share_wait(u, now, 0, no.why);
        } else {
            share_set_state(u, "skipped", no.why);
            u->next = 0;
            log_line("benchmark %s: not uploaded to Community Benchmarks: %s", id, no.why);
        }
        share_upload_write(id, u);
        return;
    }
    u->tries++;
    share_answer a = share_post(id, out.p);
    jb_free(&out);
    if (a.how == SHARE_ANSWERED) share_mark(u, &a, now);
    else if (a.how == SHARE_NO_URL) {
        u->code = 0;
        share_set_state(u, "skipped", "There is no Community Benchmarks server to send to.");
        u->next = 0;
    } else {
        u->code = 0;
        share_wait(u, now, 0, a.how == SHARE_UNSENT ? "Couldn't reach Community Benchmarks."
                                                     : "Community Benchmarks didn't answer.");
    }
    jv_free(a.ans);
    if (strcmp(u->state, "retry") == 0)
        log_line("benchmark %s: retrying upload in %.0f s", id, ceil(u->next - now));
    else if (strcmp(u->state, "gave_up") == 0)
        log_line("benchmark %s: gave up uploading after %d tries", id, u->tries);
    share_upload_write(id, u);
}

static bool share_due(const share_upload *u, double now) {
    return (strcmp(u->state, "queued") == 0 || strcmp(u->state, "retry") == 0) && u->next <= now;
}

static bool share_upload_wanted(void) {
    char v[16];
    engine_setting_copy("community_upload", v, sizeof(v));
    return !community_upload_off(v);
}

static bool share_auto_on(void) {
    if (!g_cfg.allow_control || !share_upload_wanted()) return false;
    if (getenv("JUCEE_TEST_COMMUNITY_URL") && getenv("JUCEE_TEST_SHARE_AUTO")) return true;
    return share_official();
}

static void *share_auto_main(void *arg) {
    char *id = arg;
    share_claim(id);
    share_upload u;
    if (share_auto_on() && share_upload_read(id, &u) && strcmp(u.state, "queued") == 0) share_try(id, &u);
    share_release(id);
    free(id);
    return NULL;
}

void share_auto(const char *id) {
    if (!bench_id_ok(id) || !share_auto_on()) return;
    share_upload u;
    memset(&u, 0, sizeof(u));
    snprintf(u.state, sizeof(u.state), "queued");
    u.first = u.next = now_sec();
    share_claim(id);
    share_upload_write(id, &u);
    share_release(id);
    char *copy = strdup(id);
    if (!copy) abort();
    pthread_t t;
    if (pthread_create(&t, NULL, share_auto_main, copy) == 0) pthread_detach(t);
    else free(copy);
}

static void share_sweep_once(void) {
    char dir[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    DIR *d = opendir(dir);
    if (!d) return;
    char ids[SHARE_SWEEP_MAX][48];
    int n = 0;
    const double now = now_sec();
    struct dirent *e;
    while (n < SHARE_SWEEP_MAX && (e = readdir(d)) != NULL) {
        const size_t len = strlen(e->d_name);
        if (len < 8 || len > 47 || strcmp(e->d_name + len - 7, ".upload") != 0) continue;
        char id[48];
        snprintf(id, sizeof(id), "%.*s", (int)(len - 7), e->d_name);
        share_upload u;
        if (bench_id_ok(id) && share_upload_read(id, &u) && share_due(&u, now)) memcpy(ids[n++], id, sizeof(id));
    }
    closedir(d);
    for (int i = 0; i < n; i++) {
        share_claim(ids[i]);
        share_upload u;
        if (share_auto_on() && share_upload_read(ids[i], &u) && share_due(&u, now_sec())) share_try(ids[i], &u);
        share_release(ids[i]);
    }
}

static void *share_sweep_main(void *arg) {
    (void)arg;
    const unsigned pause = share_fast() ? 1 : SHARE_SWEEP_SECONDS;
    if (!g_cfg.allow_control) log_line("benchmark uploads: off, this Jucee is read-only");
    else if (!share_upload_wanted()) log_line("benchmark uploads: off, turned off in Engine settings");
    else if (share_auto_on()) log_line("benchmark uploads: on, finished runs upload automatically");
    else log_line("benchmark uploads: off, %s", share_official_why);
    sleep(share_fast() ? 1 : 30);
    for (;;) {
        if (share_auto_on()) share_sweep_once();
        sleep(pause);
    }
    return NULL;
}

void share_sweep_start(void) {
    pthread_t t;
    if (pthread_create(&t, NULL, share_sweep_main, NULL) == 0) pthread_detach(t);
}

void share_forget(const char *id) {
    share_claim(id);
    share_forget_locked(id);
    share_release(id);
}

void share_upload_json(const char *id, buf *b) {
    share_upload u;
    if (!share_upload_read(id, &u)) return;
    if ((strcmp(u.state, "queued") == 0 || strcmp(u.state, "retry") == 0) && !share_auto_on()) return;
    buf_puts(b, ",\"upload\":{\"state\":");
    json_escape(b, u.state);
    if (u.run[0]) buf_printf(b, ",\"link\":\"" SHARE_LINK "%s\"", u.run);
    if (u.message[0]) {
        buf_puts(b, ",\"message\":");
        json_escape(b, u.message);
    }
    if (strcmp(u.state, "retry") == 0) buf_printf(b, ",\"next\":%.0f", ceil(u.next));
    buf_putc_write(b, '}');
}

static bool share_record_kept(const char *id) {
    char dir[MAX_PATH_LEN], file[64], full[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    snprintf(file, sizeof(file), "%s.json", id);
    path_join(full, sizeof(full), dir, file);
    return access(full, F_OK) == 0;
}

void share_send(int fd, const char *method, const char *id, const char *body) {
    if (strcmp(method, "POST") != 0) {
        respond_error(fd, 405, "method", "POST");
        return;
    }
    if (!g_cfg.allow_control) {
        respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        return;
    }
    jv *opts = body && body[0] ? jv_parse(body) : NULL;
    const char *shown = jv_str(share_get(opts, "shown"));
    if (!jv_is_obj(opts) || !shown) {
        jv_free(opts);
        respond_error(fd, 400, "bad_request", "Send the result as it was shown, with its public name and note.");
        return;
    }
    jb out = {0};
    if (!share_build(fd, id, opts, share_vouched(fd), &out)) {
        jv_free(opts);
        jb_free(&out);
        return;
    }
    const bool same = strcmp(out.p, shown) == 0;
    jv_free(opts);
    if (!same) {
        jb_free(&out);
        respond_error(fd, 409, "changed", "This benchmark changed. Check it and try again.");
        return;
    }
    if (!share_claim_as(id, true)) {
        jb_free(&out);
        respond_error(fd, 409, "sending", "This benchmark is already being shared. Wait a moment and try again.");
        return;
    }
    if (!share_record_kept(id)) {
        share_release(id);
        jb_free(&out);
        respond_error(fd, 404, "not_found", "No such benchmark.");
        return;
    }
    share_answer a = share_post(id, out.p);
    jb_free(&out);
    if (a.how == SHARE_ANSWERED && (a.code == 201 || a.code == 202 || a.code == 409)) {
        share_upload u;
        if (!share_upload_read(id, &u)) memset(&u, 0, sizeof(u));
        const double now = now_sec();
        if (!u.first) u.first = now;
        u.tries++;
        share_mark(&u, &a, now);
        share_upload_write(id, &u);
    }
    share_release(id);
    if (a.how == SHARE_NO_URL || a.how == SHARE_UNSENT)
        respond_error(fd, 502, "unreachable", "Couldn't upload the benchmark. Check your internet connection and try again.");
    else if (a.how == SHARE_NO_REPLY)
        respond_error(fd, 504, "no_reply", "Couldn't confirm the upload. Try again.");
    else {
        jb reply = {0};
        share_reply(&reply, a.code, a.ans);
        respond(fd, 200, "application/json", reply.p, reply.len);
        jb_free(&reply);
    }
    jv_free(a.ans);
}
