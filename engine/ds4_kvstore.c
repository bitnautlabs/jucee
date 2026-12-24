#include "ds4_kvstore.h"
#include "ds4_dflash_proof.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define KV_CACHE_MAGIC0 'K'
#define KV_CACHE_MAGIC1 'V'
#define KV_CACHE_MAGIC2 'C'
#define KV_CACHE_VERSION 1u
#define KV_CACHE_PAYLOAD_ABI 2u
#define KV_CACHE_DEFAULT_MIN_TOKENS 512
#define KV_CACHE_DEFAULT_COLD_MAX_TOKENS 30000
#define KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS 32
#define KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS 2048
#define KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS
#define KV_CACHE_MIN_EFFECTIVE_HITS 0.01
#define KV_CACHE_CONTINUED_PREFIX_MIN_FACTOR 0.05
#define KV_CACHE_CONTINUED_PREFIX_HIT_FACTOR 0.45
#define KV_CACHE_ANCHOR_REASON_SCORE_FACTOR 2.0

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} kv_buf;

static void kv_die(const char *msg) {
    fprintf(stderr, "ds4-kvstore: %s\n", msg);
    exit(1);
}

static void *kv_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static void *kv_xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static char *kv_xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = kv_xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void kv_buf_reserve(kv_buf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1) kv_die("buffer overflow");
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap * 2 : 256;
    while (cap < need) cap *= 2;
    b->ptr = kv_xrealloc(b->ptr, cap);
    b->cap = cap;
}

static void kv_buf_append(kv_buf *b, const void *p, size_t n) {
    kv_buf_reserve(b, n);
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void kv_buf_putc(kv_buf *b, char c) {
    kv_buf_append(b, &c, 1);
}

static void kv_buf_puts(kv_buf *b, const char *s) {
    kv_buf_append(b, s, strlen(s));
}

static void kv_buf_printf(kv_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) kv_die("vsnprintf failed");
    kv_buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static char *kv_buf_take(kv_buf *b) {
    if (!b->ptr) return kv_xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static double kv_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static const char *kv_log_name(const ds4_kvstore *kc) {
    return kc && kc->log_name ? kc->log_name : "ds4";
}

static void kv_logf(ds4_kvstore *kc, ds4_kvstore_log_type type,
                    const char *fmt, ...) {
    if (!kc || !kc->log) return;
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return;
    }
    char *msg = kv_xmalloc((size_t)n + 1);
    vsnprintf(msg, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    kc->log(kc->log_ud, type, msg);
    free(msg);
}

ds4_kvstore_options ds4_kvstore_default_options(void) {
    return (ds4_kvstore_options){
        .min_tokens = KV_CACHE_DEFAULT_MIN_TOKENS,
        .cold_max_tokens = KV_CACHE_DEFAULT_COLD_MAX_TOKENS,
        .continued_interval_tokens = KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS,
        .boundary_trim_tokens = KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS,
        .boundary_align_tokens = KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS,
    };
}

uint8_t ds4_kvstore_reason_code(const char *reason) {
    if (!reason) return DS4_KVSTORE_REASON_UNKNOWN;
    if (!strcmp(reason, "cold")) return DS4_KVSTORE_REASON_COLD;
    if (!strcmp(reason, "continued")) return DS4_KVSTORE_REASON_CONTINUED;
    if (!strcmp(reason, "evict")) return DS4_KVSTORE_REASON_EVICT;
    if (!strcmp(reason, "shutdown")) return DS4_KVSTORE_REASON_SHUTDOWN;
    if (!strcmp(reason, "agent-system")) return DS4_KVSTORE_REASON_AGENT_SYSTEM;
    if (!strcmp(reason, "agent-session")) return DS4_KVSTORE_REASON_AGENT_SESSION;
    return DS4_KVSTORE_REASON_UNKNOWN;
}

const char *ds4_kvstore_key_kind(uint8_t ext_flags) {
    if (ext_flags & DS4_KVSTORE_EXT_RESPONSES_VISIBLE) return "responses-visible";
    if (ext_flags & DS4_KVSTORE_EXT_THINKING_VISIBLE) return "thinking-visible";
    if (ext_flags & DS4_KVSTORE_EXT_SPEC_VISIBLE) return "spec-visible";
    return "token-text";
}

void ds4_kvstore_le_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void kv_le_put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint32_t ds4_kvstore_le_get32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t kv_le_get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

typedef struct {
    uint32_t h[5];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} sha1_ctx;

static uint32_t rol32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void sha1_transform(sha1_ctx *c, const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 80; i++)
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

    uint32_t a = c->h[0], b = c->h[1], d = c->h[3], e = c->h[4];
    uint32_t cc = c->h[2];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & cc) | ((~b) & d);
            k = 0x5a827999u;
        } else if (i < 40) {
            f = b ^ cc ^ d;
            k = 0x6ed9eba1u;
        } else if (i < 60) {
            f = (b & cc) | (b & d) | (cc & d);
            k = 0x8f1bbcdcu;
        } else {
            f = b ^ cc ^ d;
            k = 0xca62c1d6u;
        }
        uint32_t tmp = rol32(a, 5) + f + e + k + w[i];
        e = d;
        d = cc;
        cc = rol32(b, 30);
        b = a;
        a = tmp;
    }
    c->h[0] += a;
    c->h[1] += b;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
}

static void sha1_init(sha1_ctx *c) {
    c->h[0] = 0x67452301u;
    c->h[1] = 0xefcdab89u;
    c->h[2] = 0x98badcfeu;
    c->h[3] = 0x10325476u;
    c->h[4] = 0xc3d2e1f0u;
    c->bytes = 0;
    c->used = 0;
}

static void sha1_update(sha1_ctx *c, const void *ptr, size_t len) {
    const uint8_t *p = ptr;
    c->bytes += len;
    while (len != 0) {
        size_t n = 64 - c->used;
        if (n > len) n = len;
        memcpy(c->block + c->used, p, n);
        c->used += n;
        p += n;
        len -= n;
        if (c->used == 64) {
            sha1_transform(c, c->block);
            c->used = 0;
        }
    }
}

static void sha1_final(sha1_ctx *c, uint8_t out[20]) {
    uint64_t bits = c->bytes * 8;
    uint8_t one = 0x80;
    uint8_t zero = 0;
    sha1_update(c, &one, 1);
    while (c->used != 56) sha1_update(c, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[7 - i] = (uint8_t)(bits >> (8 * i));
    sha1_update(c, len, sizeof(len));
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

static void hex20(const uint8_t in[20], char out[41]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 20; i++) {
        out[i * 2] = hex[in[i] >> 4];
        out[i * 2 + 1] = hex[in[i] & 15];
    }
    out[40] = '\0';
}

void ds4_kvstore_sha1_bytes_hex(const void *ptr, size_t len, char out[41]) {
    sha1_ctx c;
    sha1_init(&c);
    sha1_update(&c, ptr, len);
    uint8_t digest[20];
    sha1_final(&c, digest);
    hex20(digest, out);
}

bool ds4_kvstore_sha_hex_name(const char *name, char sha[41]) {
    if (strlen(name) != 43 || strcmp(name + 40, ".kv")) return false;
    for (int i = 0; i < 40; i++) {
        if (!isxdigit((unsigned char)name[i])) return false;
        sha[i] = (char)tolower((unsigned char)name[i]);
    }
    sha[40] = '\0';
    return true;
}

static bool kv_cache_hex40(const char *s, char out[41]) {
    for (int i = 0; i < 40; i++) {
        if (!isxdigit((unsigned char)s[i])) return false;
        out[i] = (char)tolower((unsigned char)s[i]);
    }
    out[40] = '\0';
    return true;
}

bool ds4_kvstore_cache_file_name(const char *name, char namespace_sha[41],
                                 char prompt_sha[41]) {
    const size_t len = strlen(name);
    if (len == 43) {
        namespace_sha[0] = '\0';
        return ds4_kvstore_sha_hex_name(name, prompt_sha);
    }
    if (len != 84 || name[40] != '-' || strcmp(name + 81, ".kv"))
        return false;
    return kv_cache_hex40(name, namespace_sha) &&
           kv_cache_hex40(name + 41, prompt_sha);
}

char *ds4_kvstore_path_join(const char *dir, const char *name) {
    kv_buf b = {0};
    kv_buf_puts(&b, dir);
    if (b.len == 0 || b.ptr[b.len - 1] != '/') kv_buf_putc(&b, '/');
    kv_buf_puts(&b, name);
    return kv_buf_take(&b);
}

char *ds4_kvstore_path_for_sha(ds4_kvstore *kc, const char sha[41]) {
    char name[85];
    if (kc && kc->namespace_sha[0]) {
        memcpy(name, kc->namespace_sha, 40);
        name[40] = '-';
        memcpy(name + 41, sha, 40);
        memcpy(name + 81, ".kv", 4);
    } else {
        memcpy(name, sha, 40);
        memcpy(name + 40, ".kv", 4);
    }
    return ds4_kvstore_path_join(kc->dir, name);
}

static char *kv_expand_home(const char *path) {
    if (!path) return NULL;
    if (path[0] == '~' && (path[1] == '\0' || path[1] == '/')) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            kv_buf b = {0};
            if (path[1] == '/') {
                size_t hlen = strlen(home);
                while (hlen > 0 && home[hlen - 1] == '/') hlen--;
                kv_buf_append(&b, home, hlen);
                kv_buf_puts(&b, path + 1);
            } else {
                kv_buf_puts(&b, home);
            }
            return kv_buf_take(&b);
        }
    }
    return kv_xstrdup(path);
}

static bool kv_mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char *tmp = kv_xstrdup(path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
            free(tmp);
            return false;
        }
        *p = '/';
    }
    bool ok = mkdir(tmp, 0700) == 0 || errno == EEXIST;
    free(tmp);
    return ok;
}

void ds4_kvstore_entry_free(ds4_kvstore_entry *e) {
    free(e->path);
    free(e->record);
    memset(e, 0, sizeof(*e));
}

void ds4_kvstore_clear(ds4_kvstore *kc) {
    for (int i = 0; i < kc->len; i++) ds4_kvstore_entry_free(&kc->entry[i]);
    free(kc->entry);
    kc->entry = NULL;
    kc->len = 0;
    kc->cap = 0;
}

static void kv_cache_push(ds4_kvstore *kc, ds4_kvstore_entry e) {
    if (kc->len == kc->cap) {
        kc->cap = kc->cap ? kc->cap * 2 : 16;
        kc->entry = kv_xrealloc(kc->entry, (size_t)kc->cap * sizeof(kc->entry[0]));
    }
    kc->entry[kc->len++] = e;
}

static void kv_cache_drop_entry(ds4_kvstore *kc, int idx) {
    if (idx < 0 || idx >= kc->len) return;
    ds4_kvstore_entry_free(&kc->entry[idx]);
    memmove(kc->entry + idx, kc->entry + idx + 1,
            (size_t)(kc->len - idx - 1) * sizeof(kc->entry[0]));
    kc->len--;
}

void ds4_kvstore_fill_header(uint8_t h[DS4_KVSTORE_FIXED_HEADER],
                             uint8_t model_id, uint8_t quant_bits,
                             uint8_t reason, uint8_t ext_flags,
                             uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                             uint64_t created_at, uint64_t last_used,
                             uint64_t payload_bytes) {
    memset(h, 0, DS4_KVSTORE_FIXED_HEADER);
    h[0] = KV_CACHE_MAGIC0;
    h[1] = KV_CACHE_MAGIC1;
    h[2] = KV_CACHE_MAGIC2;
    h[3] = KV_CACHE_VERSION;
    h[4] = quant_bits;
    h[5] = reason;
    h[6] = ext_flags;
    h[7] = model_id;
    ds4_kvstore_le_put32(h + 8, tokens);
    ds4_kvstore_le_put32(h + 12, hits);
    ds4_kvstore_le_put32(h + 16, ctx_size);
    h[20] = KV_CACHE_PAYLOAD_ABI;
    kv_le_put64(h + 24, created_at);
    kv_le_put64(h + 32, last_used);
    kv_le_put64(h + 40, payload_bytes);
}

bool ds4_kvstore_quant_bits_supported(int quant_bits) {
    return quant_bits == 2 || quant_bits == 4 || quant_bits == 5 ||
           quant_bits == 6 || quant_bits == 8;
}

bool ds4_kvstore_read_header(FILE *fp, ds4_kvstore_entry *e,
                             uint32_t *text_bytes) {
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h)) return false;
    if (h[0] != KV_CACHE_MAGIC0 || h[1] != KV_CACHE_MAGIC1 ||
        h[2] != KV_CACHE_MAGIC2 || h[3] != KV_CACHE_VERSION) return false;
    if (h[20] != KV_CACHE_PAYLOAD_ABI) return false;
    e->quant_bits = h[4];
    e->reason = h[5] <= DS4_KVSTORE_REASON_AGENT_SESSION ? h[5] :
                DS4_KVSTORE_REASON_UNKNOWN;
    e->ext_flags = h[6];
    e->model_id = h[7];
    e->tokens = ds4_kvstore_le_get32(h + 8);
    e->hits = ds4_kvstore_le_get32(h + 12);
    e->ctx_size = ds4_kvstore_le_get32(h + 16);
    e->created_at = kv_le_get64(h + 24);
    e->last_used = kv_le_get64(h + 32);
    e->payload_bytes = kv_le_get64(h + 40);
    uint8_t tb[4];
    if (fread(tb, 1, sizeof(tb), fp) != sizeof(tb)) return false;
    *text_bytes = ds4_kvstore_le_get32(tb);
    e->text_bytes = *text_bytes;
    return e->tokens != 0 && ds4_kvstore_quant_bits_supported(e->quant_bits);
}

bool ds4_kvstore_read_entry_file(const char *path, const char sha[41],
                                 ds4_kvstore_entry *out) {
    struct stat st;
    if (stat(path, &st) != 0 ||
        st.st_size < (off_t)(DS4_KVSTORE_FIXED_HEADER + 4))
        return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    fclose(fp);
    if (!ok) return false;
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < (uint64_t)text_bytes ||
        UINT64_MAX - fixed - (uint64_t)text_bytes < e.payload_bytes)
        return false;
    const uint64_t expected = fixed + (uint64_t)text_bytes + e.payload_bytes;
    if ((uint64_t)st.st_size < expected) return false;
    memcpy(e.sha, sha, 41);
    e.path = kv_xstrdup(path);
    e.file_size = (uint64_t)st.st_size;
    *out = e;
    return true;
}

static void kv_cache_refresh(ds4_kvstore *kc) {
    if (!kc->enabled) return;
    if (kc->in_memory) return;
    ds4_kvstore_clear(kc);
    DIR *d = opendir(kc->dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char namespace_sha[41], sha[41];
        if (!ds4_kvstore_cache_file_name(de->d_name, namespace_sha, sha)) continue;
        char *path = ds4_kvstore_path_join(kc->dir, de->d_name);
        ds4_kvstore_entry e = {0};
        if (ds4_kvstore_read_entry_file(path, sha, &e)) {
            memcpy(e.namespace_sha, namespace_sha, sizeof(e.namespace_sha));
            kv_cache_push(kc, e);
        }
        free(path);
    }
    closedir(d);
}

static bool kv_same_file(FILE *a, FILE *b) {
    struct stat sa, sb;
    return fstat(fileno(a), &sa) == 0 && fstat(fileno(b), &sb) == 0 &&
           sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static bool kv_cache_touch_file(const char *path, uint32_t hits, FILE *loaded) {
    FILE *fp = fopen(path, "r+b");
    if (!fp) return false;
    if (loaded && !kv_same_file(fp, loaded)) {
        fclose(fp);
        return false;
    }
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    if (ok) {
        if (loaded) hits = e.hits + 1;
        uint8_t h[DS4_KVSTORE_FIXED_HEADER];
        uint64_t now = (uint64_t)time(NULL);
        ds4_kvstore_fill_header(h, e.model_id, e.quant_bits, e.reason, e.ext_flags,
                                e.tokens, hits, e.ctx_size,
                                e.created_at, now, e.payload_bytes);
        ok = fseek(fp, 0, SEEK_SET) == 0 &&
             fwrite(h, 1, sizeof(h), fp) == sizeof(h);
    }
    fclose(fp);
    return ok;
}

bool ds4_kvstore_touch_file(const char *path, uint32_t hits) {
    return kv_cache_touch_file(path, hits, NULL);
}

static bool kv_cache_incoming_supersedes_continued(
        const ds4_kvstore_entry *e,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || !incoming || !incoming->text) return false;
    if (e->reason != DS4_KVSTORE_REASON_CONTINUED) return false;
    if (e->text_bytes == 0 || e->text_bytes > SIZE_MAX) return false;
    if ((size_t)e->text_bytes >= incoming->text_len) return false;
    if (e->model_id != incoming->model_id) return false;
    const char *incoming_namespace = incoming->namespace_sha ?
        incoming->namespace_sha : "";
    if (strcmp(e->namespace_sha, incoming_namespace)) return false;
    if (incoming->reject_different_quant &&
        e->quant_bits != incoming->quant_bits)
        return false;
    if (incoming->ctx_size > e->ctx_size) return false;

    char prefix_sha[41];
    ds4_kvstore_sha1_bytes_hex(incoming->text, (size_t)e->text_bytes,
                               prefix_sha);
    return !strcmp(prefix_sha, e->sha);
}

static bool kv_cache_reason_is_anchor(uint8_t reason) {
    return reason == DS4_KVSTORE_REASON_COLD ||
           reason == DS4_KVSTORE_REASON_EVICT ||
           reason == DS4_KVSTORE_REASON_SHUTDOWN;
}

double ds4_kvstore_entry_eviction_score(
        const ds4_kvstore_entry *e,
        const ds4_tokens *live,
        uint64_t now,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || e->file_size == 0) return 0.0;
    (void)live;
    double effective_hits = (double)e->hits;
    uint64_t used_at = e->last_used ? e->last_used : e->created_at;
    if (used_at == 0) {
        effective_hits = 0.0;
    } else if (now > used_at) {
        double elapsed = (double)(now - used_at);
        effective_hits *= exp2(-elapsed / (double)DS4_KVSTORE_HIT_HALF_LIFE_SECONDS);
        if (effective_hits < KV_CACHE_MIN_EFFECTIVE_HITS) effective_hits = 0.0;
    }
    double score = (effective_hits + 1.0) *
                   (double)e->tokens / (double)e->file_size;
    if (kv_cache_reason_is_anchor(e->reason))
        score *= KV_CACHE_ANCHOR_REASON_SCORE_FACTOR;
    if (kv_cache_incoming_supersedes_continued(e, incoming)) {
        double h = effective_hits > 0.0 ?
            effective_hits / (effective_hits + 1.0) : 0.0;
        score *= KV_CACHE_CONTINUED_PREFIX_MIN_FACTOR +
                 KV_CACHE_CONTINUED_PREFIX_HIT_FACTOR * h;
    }
    return score;
}

void ds4_kvstore_evict(ds4_kvstore *kc, const ds4_tokens *live,
                       uint64_t extra_bytes,
                       const ds4_kvstore_eviction_context *incoming) {
    if (!kc->enabled || kc->budget_bytes == 0) return;
    if (extra_bytes > kc->budget_bytes) return;
    kv_cache_refresh(kc);
    const uint64_t now = (uint64_t)time(NULL);
    uint64_t total = 0;
    for (int i = 0; i < kc->len; i++) total += kc->entry[i].file_size;
    const uint64_t target = kc->budget_bytes - extra_bytes;
    while (total > target && kc->len > 0) {
        int victim = 0;
        double victim_score =
            ds4_kvstore_entry_eviction_score(&kc->entry[0], live, now,
                                             incoming);
        for (int i = 1; i < kc->len; i++) {
            double score =
                ds4_kvstore_entry_eviction_score(&kc->entry[i], live, now,
                                                 incoming);
            if (score < victim_score ||
                (score == victim_score &&
                 kc->entry[i].last_used < kc->entry[victim].last_used))
            {
                victim = i;
                victim_score = score;
            }
        }
        ds4_kvstore_entry e = kc->entry[victim];
        if (kc->in_memory) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv mem cache evicted reason=memory-cache-full tokens=%u hits=%u size=%.2f MiB",
                    kv_log_name(kc),
                    e.tokens,
                    e.hits,
                    (double)e.file_size / (1024.0 * 1024.0));
            if (e.file_size > 0 && total >= e.file_size) total -= e.file_size;
            else total = 0;
        } else if (unlink(e.path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache evicted reason=disk-cache-full tokens=%u hits=%u size=%.2f MiB file=%s",
                    kv_log_name(kc),
                    e.tokens,
                    e.hits,
                    (double)e.file_size / (1024.0 * 1024.0),
                    e.path ? e.path : "?");
            if (total >= e.file_size) total -= e.file_size;
            else total = 0;
        } else {
            total = 0;
        }
        ds4_kvstore_entry_free(&e);
        memmove(kc->entry + victim, kc->entry + victim + 1,
                (size_t)(kc->len - victim - 1) * sizeof(kc->entry[0]));
        kc->len--;
    }
}

bool ds4_kvstore_open_namespaced(
                      ds4_kvstore *kc, const char *dir, uint64_t budget_mb,
                      const char *cache_namespace,
                      bool reject_different_quant, ds4_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg),
                      void *log_ud) {
    memset(kc, 0, sizeof(*kc));
    if (!dir) return false;
    kc->log_name = log_name;
    kc->log = log;
    kc->log_ud = log_ud;
    char *expanded = kv_expand_home(dir);
    if (!kv_mkdir_p(expanded)) {
        kv_logf(kc, DS4_KVSTORE_LOG_DEFAULT,
                "%s: failed to create KV cache directory %s: %s",
                kv_log_name(kc), expanded, strerror(errno));
        free(expanded);
        return false;
    }
    kc->enabled = true;
    kc->dir = expanded;
    if (cache_namespace && cache_namespace[0]) {
        ds4_kvstore_sha1_bytes_hex(cache_namespace, strlen(cache_namespace),
                                   kc->namespace_sha);
    }
    if (budget_mb == 0) budget_mb = DS4_KVSTORE_DEFAULT_MB;
    kc->budget_bytes = budget_mb * 1024ull * 1024ull;
    kc->reject_different_quant = reject_different_quant;
    kc->opt = opt;
    ds4_kvstore_evict(kc, NULL, 0, NULL);
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: KV disk cache %s (budget=%llu MiB, namespace=%s, cross-quant=%s, min=%d, cold_max=%d, continued=%d, trim=%d, align=%d, hit_half_life=%llus)",
            kv_log_name(kc),
            kc->dir,
            (unsigned long long)(kc->budget_bytes / (1024ull * 1024ull)),
            kc->namespace_sha[0] ? kc->namespace_sha : "legacy",
            reject_different_quant ? "reject" : "accept",
            kc->opt.min_tokens,
            kc->opt.cold_max_tokens,
            kc->opt.continued_interval_tokens,
            kc->opt.boundary_trim_tokens,
            kc->opt.boundary_align_tokens,
            (unsigned long long)DS4_KVSTORE_HIT_HALF_LIFE_SECONDS);
    return true;
}

bool ds4_kvstore_open(ds4_kvstore *kc, const char *dir, uint64_t budget_mb,
                      bool reject_different_quant, ds4_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, ds4_kvstore_log_type type,
                                  const char *msg),
                      void *log_ud) {
    return ds4_kvstore_open_namespaced(kc, dir, budget_mb, NULL,
                                       reject_different_quant, opt, log_name,
                                       log, log_ud);
}

bool ds4_kvstore_open_memory(ds4_kvstore *kc, uint64_t budget_bytes,
                             bool reject_different_quant, ds4_kvstore_options opt,
                             const char *log_name,
                             void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg),
                             void *log_ud) {
    memset(kc, 0, sizeof(*kc));
    if (budget_bytes == 0) return false;
    kc->log_name = log_name;
    kc->log = log;
    kc->log_ud = log_ud;
    kc->enabled = true;
    kc->in_memory = true;
    kc->dir = NULL;
    kc->budget_bytes = budget_bytes;
    kc->reject_different_quant = reject_different_quant;
    kc->opt = opt;
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: KV memory cache (budget=%llu MiB, cross-quant=%s, min=%d, cold_max=%d, continued=%d, trim=%d, align=%d, hit_half_life=%llus)",
            kv_log_name(kc),
            (unsigned long long)(kc->budget_bytes / (1024ull * 1024ull)),
            reject_different_quant ? "reject" : "accept",
            kc->opt.min_tokens,
            kc->opt.cold_max_tokens,
            kc->opt.continued_interval_tokens,
            kc->opt.boundary_trim_tokens,
            kc->opt.boundary_align_tokens,
            (unsigned long long)DS4_KVSTORE_HIT_HALF_LIFE_SECONDS);
    return true;
}

void ds4_kvstore_close(ds4_kvstore *kc) {
    ds4_kvstore_clear(kc);
    free(kc->dir);
    memset(kc, 0, sizeof(*kc));
}

char *ds4_kvstore_render_tokens_text(ds4_engine *engine,
                                     const ds4_tokens *tokens,
                                     size_t *out_len) {
    kv_buf b = {0};
    for (int i = 0; i < tokens->len; i++) {
        size_t len = 0;
        char *piece = ds4_token_text(engine, tokens->v[i], &len);
        kv_buf_append(&b, piece, len);
        free(piece);
    }
    if (out_len) *out_len = b.len;
    return kv_buf_take(&b);
}

void ds4_kvstore_vision_tag(const uint8_t fingerprint[32], char *out, size_t len) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        const size_t digit = i - 1;
        if (i == 0 || digit >= 64) out[i] = '\036';
        else out[i] = hex[(fingerprint[digit / 2] >> (digit % 2 ? 0 : 4)) & 15];
    }
}

char *ds4_kvstore_render_tokens_vision_text(const ds4_kvstore *kc,
                                            ds4_engine *engine,
                                            const ds4_tokens *tokens,
                                            const ds4_vision_identity *images,
                                            size_t image_count,
                                            size_t *image_offsets,
                                            size_t *out_len) {
    const uint64_t wrapper = kc->vision_wrapper_tokens > 0 ? (uint64_t)kc->vision_wrapper_tokens : 0u;
    const size_t tag_bytes = kc->vision_tag_bytes > 0 ? (size_t)kc->vision_tag_bytes : 0u;
    const uint64_t end = (uint64_t)tokens->len;
    kv_buf b = {0};
    size_t next = 0;
    for (uint64_t i = 0; i < end; ) {
        const bool image_here = next < image_count &&
                                (uint64_t)images[next].token_start <= i + wrapper;
        if (!image_here) {
            size_t len = 0;
            char *piece = ds4_token_text(engine, tokens->v[i], &len);
            kv_buf_append(&b, piece, len);
            free(piece);
            i++;
            continue;
        }
        const uint64_t region_end =
            (uint64_t)images[next].token_start + images[next].token_count + wrapper;
        if ((uint64_t)images[next].token_start != i + wrapper || region_end > end || tag_bytes == 0) {
            free(b.ptr);
            return NULL;
        }
        if (image_offsets) image_offsets[next] = b.len;
        kv_buf_reserve(&b, tag_bytes);
        ds4_kvstore_vision_tag(images[next].fingerprint, b.ptr + b.len, tag_bytes);
        b.len += tag_bytes;
        b.ptr[b.len] = '\0';
        i = region_end;
        next++;
    }
    if (image_offsets && next != image_count) {
        free(b.ptr);
        return NULL;
    }
    if (out_len) *out_len = b.len;
    return kv_buf_take(&b);
}

bool ds4_kvstore_byte_prefix_match(const char *text, size_t text_len,
                                   const char *prefix, size_t prefix_len) {
    return prefix_len <= text_len &&
           (prefix_len == 0 || memcmp(text, prefix, prefix_len) == 0);
}

void ds4_kvstore_tokens_copy_prefix(ds4_tokens *dst, const ds4_tokens *src, int n) {
    dst->len = 0;
    if (!src) return;
    if (n > src->len) n = src->len;
    for (int i = 0; i < n; i++) ds4_tokens_push(dst, src->v[i]);
}

static void tokens_append(ds4_tokens *dst, const ds4_tokens *src) {
    if (!dst || !src) return;
    for (int i = 0; i < src->len; i++) ds4_tokens_push(dst, src->v[i]);
}

void ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
        ds4_engine *engine,
        const ds4_tokens *exact_prefix,
        const char *suffix_text,
        ds4_tokens *out) {
    ds4_tokens_copy(out, exact_prefix);

    ds4_tokens suffix = {0};
    ds4_tokenize_rendered_chat(engine, suffix_text ? suffix_text : "", &suffix);
    tokens_append(out, &suffix);
    ds4_tokens_free(&suffix);
}

int ds4_kvstore_store_len(const ds4_kvstore *kc, int tokens) {
    const int trim = kc->opt.boundary_trim_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (tokens > kc->opt.min_tokens + trim) {
        int stable = tokens - trim;
        if (align > 0) stable -= stable % align;
        if (stable >= kc->opt.min_tokens) return stable;
    }
    return tokens;
}

int ds4_kvstore_chat_anchor_pos(const ds4_kvstore *kc,
                                const ds4_tokens *prompt,
                                int user_token_id,
                                int assistant_token_id) {
    if (!prompt || user_token_id < 0 || assistant_token_id < 0) return -1;

    int last_user = -1;
    for (int i = 0; i < prompt->len; i++) {
        const int token = prompt->v[i];
        if (token == assistant_token_id) break;
        if (token == user_token_id) last_user = i;
    }
    return last_user >= kc->opt.min_tokens ? last_user : -1;
}

static int kv_cache_continued_step(const ds4_kvstore *kc) {
    if (!kc->enabled || kc->opt.continued_interval_tokens <= 0) return 0;
    int step = kc->opt.continued_interval_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (align > 0) {
        step = ((step + align - 1) / align) * align;
        if (step <= 0) step = align;
    }
    return step;
}
int ds4_kvstore_continued_step(const ds4_kvstore *kc) {
    return kv_cache_continued_step(kc);
}


int ds4_kvstore_continued_store_target(const ds4_kvstore *kc, int live_tokens) {
    const int step = kv_cache_continued_step(kc);
    if (step <= 0) return 0;
    if (live_tokens < kc->opt.min_tokens) return 0;
    if (live_tokens % step != 0) return 0;
    if (live_tokens <= kc->continued_last_store_tokens) return 0;
    return live_tokens;
}

void ds4_kvstore_note_store(ds4_kvstore *kc, int tokens) {
    if (tokens > kc->continued_last_store_tokens) {
        kc->continued_last_store_tokens = tokens;
    }
}

int ds4_kvstore_suppress_continued_store(ds4_kvstore *kc, int tokens) {
    if (tokens < kc->opt.min_tokens || tokens <= kc->continued_last_store_tokens) return -1;
    int old = kc->continued_last_store_tokens;
    ds4_kvstore_note_store(kc, tokens);
    return old;
}

void ds4_kvstore_restore_suppressed_continued(ds4_kvstore *kc,
                                              int old_tokens,
                                              int suppressed_tokens) {
    if (old_tokens >= 0 && kc->continued_last_store_tokens == suppressed_tokens) {
        kc->continued_last_store_tokens = old_tokens;
    }
}

static bool kv_cache_file_size_bytes(uint64_t text_bytes,
                                     uint64_t payload_bytes,
                                     uint64_t trailer_bytes,
                                     uint64_t *file_bytes) {
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < text_bytes ||
        UINT64_MAX - fixed - text_bytes < payload_bytes ||
        UINT64_MAX - fixed - text_bytes - payload_bytes < trailer_bytes)
        return false;
    if (file_bytes) *file_bytes = fixed + text_bytes + payload_bytes + trailer_bytes;
    return true;
}

static bool kv_cache_budget_required(uint64_t file_bytes,
                                     uint64_t *required_bytes) {
    uint64_t slack = file_bytes / 100u;
    if (file_bytes % 100u) slack++;
    if (UINT64_MAX - file_bytes < slack) return false;
    if (required_bytes) *required_bytes = file_bytes + slack;
    return true;
}

bool ds4_kvstore_file_size_fits(const ds4_kvstore *kc,
                                uint64_t text_bytes,
                                uint64_t payload_bytes,
                                uint64_t trailer_bytes,
                                uint64_t *file_bytes_out,
                                uint64_t *required_bytes_out) {
    uint64_t file_bytes = 0;
    if (!kv_cache_file_size_bytes(text_bytes, payload_bytes, trailer_bytes,
                                  &file_bytes))
        return false;
    if (file_bytes_out) *file_bytes_out = file_bytes;
    if (!kc || kc->budget_bytes == 0) return true;
    uint64_t required = 0;
    if (!kv_cache_budget_required(file_bytes, &required)) return false;
    if (required_bytes_out) *required_bytes_out = required;
    return required <= kc->budget_bytes;
}

static uint64_t kv_budget_payload_cap(const ds4_kvstore *kc,
                                      uint64_t text_bytes,
                                      uint64_t trailer_bytes) {
    if (!kc || kc->budget_bytes == 0) return 0;
    if (!ds4_kvstore_file_size_fits(kc, text_bytes, 1, trailer_bytes, NULL, NULL))
        return 1;
    uint64_t lo = 1, hi = kc->budget_bytes;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2u;
        if (ds4_kvstore_file_size_fits(kc, text_bytes, mid, trailer_bytes, NULL, NULL))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

uint64_t ds4_kvstore_effective_payload_bound(uint64_t cached_bound,
                                             uint64_t known_payload) {
    return known_payload > cached_bound ? known_payload : cached_bound;
}

bool ds4_kvstore_payload_bound_wastes_serialization(const ds4_kvstore *kc,
                                                     uint64_t text_bytes,
                                                     uint64_t payload_bound,
                                                     uint64_t trailer_bytes) {
    if (!kc || payload_bound == 0) return false;
    return !ds4_kvstore_file_size_fits(kc, text_bytes, payload_bound,
                                       trailer_bytes, NULL, NULL);
}
static bool kv_cache_file_text_matches(const char *path, const char sha[41],
                                       const char *text, size_t text_len) {
    if (text_len > UINT32_MAX) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes) &&
              text_bytes == (uint32_t)text_len;
    char *stored = NULL;
    if (ok) {
        stored = kv_xmalloc((size_t)text_bytes + 1);
        ok = fread(stored, 1, text_bytes, fp) == text_bytes;
    }
    fclose(fp);
    if (!ok) {
        free(stored);
        return false;
    }

    char stored_sha[41];
    ds4_kvstore_sha1_bytes_hex(stored, text_bytes, stored_sha);
    ok = !strcmp(stored_sha, sha) &&
         (text_len == 0 || memcmp(stored, text, text_len) == 0);
    free(stored);
    return ok;
}

static bool kv_cache_existing_compatible(ds4_kvstore *kc, const char *path,
                                         const char sha[41],
                                         const char *text, size_t text_len,
                                         int model_id, int quant_bits, int ctx_size,
                                         uint8_t cache_text_ext, uint32_t *record_rows) {
    if (access(path, F_OK) != 0) return false;
    ds4_kvstore_entry e = {0};
    if (!ds4_kvstore_read_entry_file(path, sha, &e)) return false;
    const uint8_t visible_key_mask =
        DS4_KVSTORE_EXT_RESPONSES_VISIBLE |
        DS4_KVSTORE_EXT_THINKING_VISIBLE |
        DS4_KVSTORE_EXT_SPEC_VISIBLE;
    bool compatible = e.model_id == (uint8_t)model_id &&
                      (!kc->reject_different_quant ||
                       e.quant_bits == (uint8_t)quant_bits) &&
                      e.ctx_size <= (uint32_t)ctx_size &&
                      (e.ext_flags & visible_key_mask) ==
                          (cache_text_ext & visible_key_mask) &&
                      kv_cache_file_text_matches(path, sha, text, text_len);
    if (record_rows) *record_rows = e.tokens;
    ds4_kvstore_entry_free(&e);
    if (!compatible) {
        if (unlink(path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache replaced incompatible file %s",
                    kv_log_name(kc), path);
        }
        return false;
    }
    return true;
}

static uint8_t kv_trailer_ext(const ds4_kvstore_trailer_hooks *hooks) {
    return hooks ? hooks->ext_flag & ~DS4_KVSTORE_EXT_VISION_TOKEN_TEXT : 0;
}

static bool kv_trailer_serialized_size(const ds4_kvstore_trailer_hooks *hooks,
                                       const char *text,
                                       uint64_t *bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!hooks || !hooks->serialized_size) return true;
    return hooks->serialized_size(hooks->ud, text, bytes_out);
}

static bool kv_trailer_write(const ds4_kvstore_trailer_hooks *hooks,
                             FILE *fp, const char *text,
                             uint64_t *written_bytes) {
    if (written_bytes) *written_bytes = 0;
    if (!hooks || !hooks->write) return true;
    return hooks->write(hooks->ud, fp, text, written_bytes);
}

static void kv_cache_rewrite_trailer(ds4_kvstore *kc, const char *path,
                                     const char *text,
                                     const ds4_kvstore_trailer_hooks *hooks) {
    uint64_t trailer_est = 0;
    if (!hooks || !hooks->write || !hooks->serialized_size ||
        !kv_trailer_serialized_size(hooks, text, &trailer_est) ||
        trailer_est == 0)
    {
        return;
    }
    FILE *fp = fopen(path, "r+b");
    if (!fp) return;
    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes);
    uint64_t end = DS4_KVSTORE_FIXED_HEADER + 4ull +
                   (uint64_t)text_bytes + hdr.payload_bytes;
    if (ok && end <= (uint64_t)INT64_MAX &&
        fseeko(fp, (off_t)end, SEEK_SET) == 0 &&
        ftruncate(fileno(fp), (off_t)end) == 0)
    {
        uint64_t ignored = 0;
        ok = kv_trailer_write(hooks, fp, text, &ignored) && fflush(fp) == 0;
        if (ok && ignored > 0) {
            uint8_t h[DS4_KVSTORE_FIXED_HEADER];
            uint64_t now = (uint64_t)time(NULL);
            ds4_kvstore_fill_header(h, hdr.model_id, hdr.quant_bits, hdr.reason,
                                    (uint8_t)(hdr.ext_flags | kv_trailer_ext(hooks)),
                                    hdr.tokens, hdr.hits, hdr.ctx_size,
                                    hdr.created_at, now, hdr.payload_bytes);
            ok = fseeko(fp, 0, SEEK_SET) == 0 &&
                 fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
                 fflush(fp) == 0;
        }
    }
    fclose(fp);
    (void)kc;
    (void)ok;
}

static void kv_set_err(char *err, size_t err_len, const char *msg) {
    if (err && err_len) snprintf(err, err_len, "%s", msg);
}

typedef struct {
    char  *buf;
    size_t len, cap;
} kv_record_sink;

static int kv_record_sink_write(void *cookie, const char *data, int n) {
    kv_record_sink *sink = cookie;
    if (n <= 0) return 0;
    if (sink->len + (size_t)n + 1u > sink->cap) {
        size_t cap = sink->cap ? sink->cap : (size_t)1 << 20;
        while (sink->len + (size_t)n + 1u > cap) cap *= 2u;
        char *grown = realloc(sink->buf, cap);
        if (!grown) {
            errno = ENOMEM;
            return -1;
        }
        sink->buf = grown;
        sink->cap = cap;
    }
    memcpy(sink->buf + sink->len, data, (size_t)n);
    sink->len += (size_t)n;
    sink->buf[sink->len] = '\0';
    return n;
}

static bool kv_ram_store_record(ds4_kvstore *kc,
                                ds4_session *session,
                                const ds4_tokens *live_tokens,
                                const char *text, size_t text_len,
                                const char *sha, uint8_t reason_code,
                                const char *reason,
                                int model_id, int quant_bits,
                                uint64_t trailer_est_bytes,
                                bool text_override, uint8_t cache_text_ext,
                                const char *cache_text_key,
                                int store_tokens_len, int original_len,
                                const ds4_kvstore_trailer_hooks *hooks,
                                char *err, size_t err_len,
                                uint64_t *payload_bound,
                                ds4_session_payload_pending **pending) {
    uint8_t tb[4];
    ds4_kvstore_le_put32(tb, (uint32_t)text_len);
    const uint64_t known_payload = *pending ? ds4_session_payload_pending_bytes(*pending) :
                                              ds4_session_payload_bytes(session);
    kv_record_sink sink = {0};
    sink.cap = (size_t)DS4_KVSTORE_FIXED_HEADER + sizeof(tb) + text_len +
               (size_t)known_payload + (size_t)trailer_est_bytes + 4096u;
    sink.buf = malloc(sink.cap);
    FILE *rf = sink.buf ? funopen(&sink, NULL, kv_record_sink_write, NULL, NULL) : NULL;
    if (!rf) {
        free(sink.buf);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache store failed (%s): cannot open the record buffer",
                kv_log_name(kc), reason);
        kv_set_err(err, err_len, "failed to open checkpoint memory stream");
        return false;
    }
    setvbuf(rf, NULL, _IONBF, 0);
    uint8_t h[DS4_KVSTORE_FIXED_HEADER] = {0};
    bool ok = fwrite(h, 1, sizeof(h), rf) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), rf) == sizeof(tb) &&
              fwrite(text, 1, text_len, rf) == text_len;
    const size_t payload_at = sink.len;
    uint64_t at_least = 0;
    const double serialize_t0 = kv_now_sec();
    char save_err[160] = {0};
    ds4_session_payload_pending *deferred = ok ? *pending : NULL;
    if (deferred) *pending = NULL;
    int saved = !ok ? 1 : deferred ?
        ds4_session_payload_finish(deferred, rf, kv_budget_payload_cap(kc, (uint64_t)text_len, trailer_est_bytes),
                                   &at_least, save_err, sizeof(save_err)) :
        ds4_session_save_payload_within(
            session, rf, kv_budget_payload_cap(kc, (uint64_t)text_len, trailer_est_bytes),
            &at_least, save_err, sizeof(save_err));
    if (saved == 0 && fflush(rf) != 0) saved = 1;
    const double serialize_ms = (kv_now_sec() - serialize_t0) * 1000.0;
    if (saved != 0) {
        fclose(rf);
        free(sink.buf);
        kv_set_err(err, err_len, save_err[0] ? save_err :
                   saved == 2 ? "KV payload is over the budget" : "failed to serialize KV payload");
    }
    if (saved == 2) {
        if (payload_bound) *payload_bound = at_least;
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache skipped tokens=%d reason=%s because the KV payload is at least %.2f MiB, more than budget %.2f MiB leaves for it",
                kv_log_name(kc), store_tokens_len, reason,
                (double)at_least / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        return false;
    }
    if (saved != 0) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache skipped tokens=%d reason=%s because KV payload serialization failed: %s",
                kv_log_name(kc), store_tokens_len, reason,
                err && err_len && err[0] ? err : "unknown error");
        return false;
    }
    const size_t payload_len = sink.len - payload_at;
    if (payload_bound) *payload_bound = (uint64_t)payload_len;
    const uint64_t payload_bytes = (uint64_t)payload_len;

    uint64_t est_file_bytes = 0, est_required_bytes = 0;
    if (!ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                    trailer_est_bytes,
                                    &est_file_bytes, &est_required_bytes)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache skipped tokens=%d reason=%s because estimated record size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB",
                kv_log_name(kc), store_tokens_len, reason,
                (double)est_file_bytes / (1024.0 * 1024.0),
                (double)est_required_bytes / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        fclose(rf);
        free(sink.buf);
        return false;
    }

    ds4_kvstore_eviction_context incoming = {
        .text = text,
        .text_len = text_len,
        .model_id = (uint8_t)model_id,
        .quant_bits = (uint8_t)quant_bits,
        .ctx_size = (uint32_t)ds4_session_ctx(session),
        .reject_different_quant = kc->reject_different_quant,
    };
    const double evict_t0 = kv_now_sec();
    ds4_kvstore_evict(kc, live_tokens, est_file_bytes, &incoming);
    const double evict_ms = (kv_now_sec() - evict_t0) * 1000.0;

    const uint64_t now = (uint64_t)time(NULL);
    const uint8_t ext_flags = cache_text_ext |
        (trailer_est_bytes > 0 ? kv_trailer_ext(hooks) : 0);
    ds4_kvstore_fill_header(h, (uint8_t)model_id, (uint8_t)quant_bits,
                            reason_code, ext_flags,
                            (uint32_t)store_tokens_len, 0,
                            (uint32_t)ds4_session_ctx(session),
                            now, now, payload_bytes);

    const double save_t0 = kv_now_sec();
    uint64_t trailer_bytes = 0;
    ok = kv_trailer_write(hooks, rf, text, &trailer_bytes) && fflush(rf) == 0;
    if (fclose(rf) != 0) ok = false;
    char *rec = sink.buf;
    const size_t rec_len = sink.len;
    if (ok) memcpy(rec, h, sizeof(h));

    uint64_t final_file_bytes = 0, final_required_bytes = 0;
    if (ok && !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                          trailer_bytes,
                                          &final_file_bytes,
                                          &final_required_bytes))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache skipped tokens=%d reason=%s because final record size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB",
                kv_log_name(kc), store_tokens_len, reason,
                (double)final_file_bytes / (1024.0 * 1024.0),
                (double)final_required_bytes / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        ok = false;
    }
    if (!ok) {
        const double save_ms = (kv_now_sec() - save_t0) * 1000.0;
        free(rec);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv mem cache store failed (%s) save=%.1f ms",
                kv_log_name(kc), reason, save_ms);
        kv_set_err(err, err_len, "failed to build in-memory checkpoint record");
        return false;
    }

    ds4_kvstore_entry e = {0};
    memcpy(e.sha, sha, 41);
    e.path = NULL;
    e.record = (unsigned char *)rec;
    e.record_len = (uint64_t)rec_len;
    e.record_id = ++kc->next_record_id;
    e.quant_bits = (uint8_t)quant_bits;
    e.model_id = (uint8_t)model_id;
    e.reason = reason_code;
    e.tokens = (uint32_t)store_tokens_len;
    e.hits = 0;
    e.ctx_size = (uint32_t)ds4_session_ctx(session);
    e.ext_flags = ext_flags;
    e.created_at = now;
    e.last_used = now;
    e.payload_bytes = payload_bytes;
    e.text_bytes = (uint64_t)text_len;
    e.file_size = (uint64_t)rec_len;

    int existing = -1;
    for (int i = 0; i < kc->len; i++) {
        if (!strcmp(kc->entry[i].sha, sha)) {
            existing = i;
            break;
        }
    }
    if (existing >= 0) {
        ds4_kvstore_entry_free(&kc->entry[existing]);
        kc->entry[existing] = e;
    } else {
        kv_cache_push(kc, e);
    }

    const double save_ms = (kv_now_sec() - save_t0) * 1000.0;
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: kv mem cache stored tokens=%d trimmed=%d reason=%s key=%s size=%.2f MiB save=%.1f ms serialize=%.1f ms evict=%.1f ms",
            kv_log_name(kc),
            store_tokens_len,
            original_len - store_tokens_len,
            reason,
            text_override ? (cache_text_key ? cache_text_key : "visible-transcript") : "token-text",
            (double)rec_len / (1024.0 * 1024.0),
            save_ms, serialize_ms, evict_ms);
    return true;
}

static void kv_note_disk_publication(const char *path, const ds4_tokens *written,
                                     uint32_t rows, const char *reason, uint8_t reason_code,
                                     bool deferred, uint64_t deferred_hash) {
    if (!ds4_restore_diag_request_active() || !ds4_restore_diag_admit()) return;
    const char *name = strrchr(path, '/');
    char hash[19] = "null";
    if (written)
        snprintf(hash, sizeof(hash), "\"%016llx\"",
                 (unsigned long long)(deferred ? deferred_hash : ds4_restore_diag_token_hash(written->v, rows)));
    ds4_restore_diag_emit("\"kind\":\"store\",\"rows\":%u,\"key\":\"%s\","
                          "\"hash\":%s,\"reason\":\"%s\",\"outcome\":\"%s\",\"deferred\":%s",
                          rows, name ? name + 1 : path, hash,
                          reason_code == DS4_KVSTORE_REASON_UNKNOWN ? "unknown" : reason,
                          written ? "written" : "reused", deferred ? "true" : "false");
}

static bool kv_store_prefix_text(ds4_kvstore *kc,
                                 ds4_engine *engine,
                                 ds4_session *session,
                                 const ds4_tokens *tokens,
                                 int store_len,
                                 const char *reason,
                                 const char *cache_text_override,
                                 uint8_t cache_text_ext,
                                 const char *cache_text_key,
                                 const ds4_kvstore_trailer_hooks *hooks,
                                 char *err,
                                 size_t err_len,
                                 uint64_t *payload_bound,
                                 ds4_session_payload_pending **pending) {
    if (!kc->enabled) return false;
    if (!tokens || store_len < kc->opt.min_tokens) return false;
    const int original_len = tokens->len;

    ds4_tokens store_tokens = {0};
    ds4_kvstore_tokens_copy_prefix(&store_tokens, tokens, store_len);

    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) {
        ds4_tokens_free(&store_tokens);
        return false;
    }
    const int model_id = ds4_engine_model_id(engine);

    char save_err[160] = {0};
    const ds4_tokens *live_tokens = ds4_session_tokens(session);
    if (*pending ? ds4_session_payload_pending_tokens(*pending) != store_tokens.len :
        (!live_tokens ||
         live_tokens->len != store_tokens.len ||
         !ds4_tokens_starts_with(live_tokens, &store_tokens)))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because live checkpoint is at %d",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                live_tokens ? live_tokens->len : -1);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    size_t text_len = 0;
    char *text = NULL;
    const bool text_override = cache_text_override && cache_text_override[0];
    cache_text_ext = text_override ?
        cache_text_ext & ~DS4_KVSTORE_EXT_VISION_TOKEN_TEXT : 0;
    if (text_override) {
        text = kv_xstrdup(cache_text_override);
        text_len = strlen(text);
    } else {
        ds4_vision_identity *images = NULL;
        size_t image_count = 0;
        if (*pending) {
            const ds4_vision_identity *held = ds4_session_payload_pending_images(*pending, &image_count);
            text = ds4_kvstore_render_tokens_vision_text(kc, engine, &store_tokens,
                                                         held, image_count, NULL, &text_len);
        } else if (ds4_session_vision_saved_identities(session, &images, &image_count)) {
            text = ds4_kvstore_render_tokens_vision_text(kc, engine, &store_tokens,
                                                         images, image_count, NULL, &text_len);
        }
        if (image_count) cache_text_ext |= DS4_KVSTORE_EXT_VISION_TOKEN_TEXT;
        free(images);
        if (!text) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s because an image lies across the stored length",
                    kv_log_name(kc), store_tokens.len, reason);
            ds4_tokens_free(&store_tokens);
            return false;
        }
    }
    if (text_len > UINT32_MAX) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d because rendered text is too large",
                kv_log_name(kc), store_tokens.len);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    uint64_t trailer_est_bytes = 0;
    if (!kv_trailer_serialized_size(hooks, text, &trailer_est_bytes)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because tool map size overflowed",
                kv_log_name(kc), store_tokens.len, reason);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    char sha[41];
    ds4_kvstore_sha1_bytes_hex(text, text_len, sha);
    const uint8_t reason_code = ds4_kvstore_reason_code(reason);
    if (payload_bound && *payload_bound > 0) {
        const uint64_t known_payload = *pending ?
            ds4_session_payload_pending_bytes(*pending) :
            ds4_session_payload_bytes(session);
        *payload_bound = ds4_kvstore_effective_payload_bound(*payload_bound,
                                                             known_payload);
    }
    if (payload_bound &&
        ds4_kvstore_payload_bound_wastes_serialization(
                kc, (uint64_t)text_len, *payload_bound, trailer_est_bytes))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because payload bound %.2f MiB exceeds budget %.2f MiB",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)*payload_bound / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    if (kc->in_memory) {
        bool stored = kv_ram_store_record(kc, session, live_tokens,
                                          text, text_len, sha, reason_code,
                                          reason, model_id, quant_bits,
                                          trailer_est_bytes,
                                          text_override, cache_text_ext,
                                          cache_text_key,
                                          store_tokens.len, original_len,
                                          hooks, err, err_len,
                                          payload_bound, pending);
        free(text);
        ds4_tokens_free(&store_tokens);
        return stored;
    }

    char *path = ds4_kvstore_path_for_sha(kc, sha);
    uint32_t record_rows;
    const bool prove = ds4_restore_diag_request_active();

    if (kv_cache_existing_compatible(kc, path, sha, text, text_len,
                                     model_id,
                                     quant_bits, ds4_session_ctx(session),
                                     cache_text_ext, prove ? &record_rows : NULL)) {
        kv_cache_rewrite_trailer(kc, path, text, hooks);
        if (prove) kv_note_disk_publication(path, NULL, record_rows, reason, reason_code, *pending != NULL, 0);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return true;
    }

    ds4_session_payload_file staged = {0};
    uint64_t at_least = 0;
    ds4_session_payload_pending *deferred = *pending;
    const bool was_deferred = deferred != NULL;
    const uint64_t deferred_hash = prove && was_deferred ? ds4_session_payload_pending_token_hash(deferred) : 0;
    *pending = NULL;
    const int staged_rc = deferred ?
        ds4_session_stage_payload_finish(deferred, &staged,
            kv_budget_payload_cap(kc, (uint64_t)text_len, trailer_est_bytes),
            &at_least, save_err, sizeof(save_err)) :
        ds4_session_stage_payload_within(
            session, &staged,
            kv_budget_payload_cap(kc, (uint64_t)text_len, trailer_est_bytes),
            &at_least, save_err, sizeof(save_err));
    if (staged_rc == 2) {
        if (payload_bound) *payload_bound = at_least;
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because the KV payload is at least %.2f MiB, more than budget %.2f MiB leaves for it",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)at_least / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    if (staged_rc != 0) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because KV payload staging failed: %s",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                save_err[0] ? save_err : "unknown error");
        if (err && err_len) snprintf(err, err_len, "%s",
                                     save_err[0] ? save_err : "unknown error");
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    if (payload_bound) *payload_bound = staged.bytes;
    uint64_t payload_bytes = staged.bytes;

    uint64_t est_file_bytes = 0, est_required_bytes = 0;
    if (!ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                    trailer_est_bytes,
                                    &est_file_bytes, &est_required_bytes)) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because estimated file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)est_file_bytes / (1024.0 * 1024.0),
                (double)est_required_bytes / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        ds4_session_payload_file_free(&staged);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    ds4_kvstore_eviction_context incoming = {
        .text = text,
        .text_len = text_len,
        .model_id = (uint8_t)model_id,
        .quant_bits = (uint8_t)quant_bits,
        .ctx_size = (uint32_t)ds4_session_ctx(session),
        .reject_different_quant = kc->reject_different_quant,
        .namespace_sha = kc->namespace_sha,
    };
    ds4_kvstore_evict(kc, live_tokens, est_file_bytes, &incoming);

    kv_buf tmpb = {0};
    kv_buf_printf(&tmpb, "%s.tmp.%ld", path, (long)getpid());
    char *tmp = kv_buf_take(&tmpb);
    const double save_t0 = kv_now_sec();
    FILE *fp = fopen(tmp, "wb");
    if (!fp) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache failed to create %s: %s save=%.1f ms",
                kv_log_name(kc), tmp, strerror(errno),
                (kv_now_sec() - save_t0) * 1000.0);
        ds4_session_payload_file_free(&staged);
        free(tmp);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    const uint64_t now = (uint64_t)time(NULL);
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    const uint8_t ext_flags = cache_text_ext |
        (trailer_est_bytes > 0 ? kv_trailer_ext(hooks) : 0);
    ds4_kvstore_fill_header(h, (uint8_t)model_id, (uint8_t)quant_bits,
                            reason_code, ext_flags,
                            (uint32_t)store_tokens.len, 0,
                            (uint32_t)ds4_session_ctx(session),
                            now, now, payload_bytes);
    uint8_t tb[4];
    ds4_kvstore_le_put32(tb, (uint32_t)text_len);
    uint64_t trailer_bytes = 0;
    errno = 0;
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
              fwrite(text, 1, text_len, fp) == text_len &&
              ds4_session_write_staged_payload(&staged, fp,
                                               save_err, sizeof(save_err)) == 0 &&
              kv_trailer_write(hooks, fp, text, &trailer_bytes) &&
              fflush(fp) == 0;
    int saved_errno = errno;
    if (fclose(fp) != 0) {
        if (!saved_errno) saved_errno = errno;
        ok = false;
    }
    uint64_t final_file_bytes = 0, final_required_bytes = 0;
    bool final_size_over_budget = false;
    if (ok && !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                          trailer_bytes,
                                          &final_file_bytes,
                                          &final_required_bytes))
    {
        final_size_over_budget = true;
        ok = false;
    }
    if (ok && rename(tmp, path) != 0) {
        saved_errno = errno;
        ok = false;
    }
    const double save_ms = (kv_now_sec() - save_t0) * 1000.0;
    if (!ok) {
        if (final_size_over_budget) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s because final file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB save=%.1f ms",
                    kv_log_name(kc),
                    store_tokens.len,
                    reason,
                    (double)final_file_bytes / (1024.0 * 1024.0),
                    (double)final_required_bytes / (1024.0 * 1024.0),
                    (double)kc->budget_bytes / (1024.0 * 1024.0),
                    save_ms);
        } else {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache store failed (%s): %s save=%.1f ms",
                    kv_log_name(kc),
                    reason,
                    saved_errno ? strerror(saved_errno) :
                    (save_err[0] ? save_err : "unknown error"),
                    save_ms);
        }
        if (err && err_len) {
            snprintf(err, err_len, "%s",
                     saved_errno ? strerror(saved_errno) :
                     (save_err[0] ? save_err : "unknown error"));
        }
        unlink(tmp);
    } else {
        if (prove) kv_note_disk_publication(path, &store_tokens, (uint32_t)store_tokens.len, reason, reason_code,
                                           was_deferred, deferred_hash);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache stored tokens=%d trimmed=%d reason=%s key=%s size=%.2f MiB save=%.1f ms",
                kv_log_name(kc),
                store_tokens.len,
                original_len - store_tokens.len,
                reason,
                text_override ? (cache_text_key ? cache_text_key : "visible-transcript") : "token-text",
                (double)(DS4_KVSTORE_FIXED_HEADER + 4ull + text_len + payload_bytes + trailer_bytes) / (1024.0 * 1024.0),
                save_ms);
    }
    ds4_session_payload_file_free(&staged);
    free(tmp);
    free(text);
    free(path);
    ds4_tokens_free(&store_tokens);
    return ok;
}

bool ds4_kvstore_store_live_prefix(ds4_kvstore *kc,
                                   ds4_engine *engine,
                                   ds4_session *session,
                                   const ds4_tokens *tokens,
                                   int store_len,
                                   const char *reason,
                                   const ds4_kvstore_trailer_hooks *hooks,
                                   char *err,
                                   size_t err_len) {
    return ds4_kvstore_store_live_prefix_text(kc, engine, session, tokens,
                                              store_len, reason, NULL, 0, NULL,
                                              hooks, err, err_len, NULL);
}

bool ds4_kvstore_maybe_store_continued(ds4_kvstore *kc,
                                       ds4_engine *engine,
                                       ds4_session *session,
                                       const ds4_kvstore_trailer_hooks *hooks,
                                       char *err,
                                       size_t err_len) {
    const ds4_tokens *tokens = ds4_session_tokens(session);
    if (!tokens) return false;
    const int target = ds4_kvstore_continued_store_target(kc, tokens->len);
    if (target == 0) return false;
    if (ds4_kvstore_store_live_prefix(kc, engine, session, tokens, target,
                                      "continued", hooks, err, err_len))
    {
        ds4_kvstore_note_store(kc, target);
        return true;
    }
    return false;
}

typedef struct {
    const char *text;
    size_t bytes;
    int model_id;
    int quant_bits;
    int ctx_size;
} kv_text_lookup;

typedef struct {
    uint64_t bytes;
    uint32_t tokens;
    char *path;
} kv_prefix_rank;

static bool kv_prefix_longer(uint64_t a_bytes, uint32_t a_tokens, const char *a_path,
                             uint64_t b_bytes, uint32_t b_tokens, const char *b_path) {
    if (a_bytes != b_bytes) return a_bytes > b_bytes;
    if (a_tokens != b_tokens) return a_tokens > b_tokens;
    return a_path && b_path && strcmp(a_path, b_path) < 0;
}

static int kv_find_text_prefix(const ds4_kvstore *kc, const kv_text_lookup *q,
                               const kv_prefix_rank *before) {
    int best = -1;
    for (int i = 0; i < kc->len; i++) {
        const ds4_kvstore_entry *e = &kc->entry[i];
        if (e->text_bytes > q->bytes) continue;
        if ((int)e->tokens < kc->opt.min_tokens) continue;
        if (strcmp(e->namespace_sha, kc->namespace_sha)) continue;
        if (e->model_id != (uint8_t)q->model_id) continue;
        if ((uint32_t)q->ctx_size < e->ctx_size) continue;
        if (kc->reject_different_quant && e->quant_bits != (uint8_t)q->quant_bits) continue;
        if (before && !kv_prefix_longer(before->bytes, before->tokens, before->path,
                                        e->text_bytes, e->tokens, e->path)) continue;
        if (best >= 0) {
            const ds4_kvstore_entry *b = &kc->entry[best];
            if (!kv_prefix_longer(e->text_bytes, e->tokens, e->path,
                                  b->text_bytes, b->tokens, b->path)) continue;
        }
        char sha[41];
        ds4_kvstore_sha1_bytes_hex(q->text, (size_t)e->text_bytes, sha);
        if (!strcmp(sha, e->sha)) best = i;
    }
    return best;
}

int ds4_kvstore_find_text_prefix(ds4_kvstore *kc, const char *prompt_text,
                                 int model_id, int quant_bits, int ctx_size) {
    if (!prompt_text) return -1;
    const kv_text_lookup q = {prompt_text, strlen(prompt_text), model_id, quant_bits, ctx_size};
    kv_cache_refresh(kc);
    return kv_find_text_prefix(kc, &q, NULL);
}

static bool kv_match_token_interval(ds4_engine *engine, const ds4_tokens *tokens,
                                    uint64_t begin, uint64_t end, const char *text,
                                    size_t text_bytes, size_t *offset) {
    for (uint64_t i = begin; i < end; i++) {
        size_t len = 0;
        if (!ds4_token_text_matches_prefix(engine, tokens->v[i], text + *offset,
                                            text_bytes - *offset, &len)) return false;
        *offset += len;
    }
    return true;
}

static bool kv_loaded_vision_valid(const ds4_kvstore *kc, ds4_engine *engine,
                                   const ds4_session *session, const ds4_tokens *tokens,
                                   const char *text, size_t text_bytes, uint8_t ext_flags) {
    const size_t count = ds4_session_vision_identity_count(session);
    const uint64_t wrapper = kc->vision_wrapper_tokens > 0 ? (uint64_t)kc->vision_wrapper_tokens : 0;
    const bool canonical = (ext_flags & DS4_KVSTORE_EXT_VISION_TOKEN_TEXT) != 0;
    if (canonical && !count) return false;
    const size_t tag_bytes = canonical ? (size_t)kc->vision_tag_bytes : 0;
    uint64_t previous_end = 0;
    size_t offset = 0;
    for (size_t n = 0; n < count; n++) {
        ds4_vision_identity image;
        if (!ds4_session_vision_identity_at(session, n, &image) ||
            !image.token_count || image.token_start < previous_end + wrapper)
            return false;
        const uint64_t start = (uint64_t)image.token_start - wrapper;
        const uint64_t end = (uint64_t)image.token_start + image.token_count + wrapper;
        if (end > (uint64_t)tokens->len) return false;
        if (tag_bytes) {
            if (!kv_match_token_interval(engine, tokens, previous_end, start,
                                          text, text_bytes, &offset)) return false;
            if (tag_bytes > text_bytes - offset) return false;
            char tag[65];
            const size_t fingerprint_bytes = tag_bytes < sizeof(tag) ? tag_bytes : sizeof(tag);
            ds4_kvstore_vision_tag(image.fingerprint, tag, fingerprint_bytes);
            if (memcmp(text + offset, tag, fingerprint_bytes) != 0) return false;
            for (size_t i = fingerprint_bytes; i < tag_bytes; i++)
                if (text[offset + i] != '\036') return false;
            offset += tag_bytes;
        }
        previous_end = end;
    }
    return !canonical ||
           (kv_match_token_interval(engine, tokens, previous_end, (uint64_t)tokens->len,
                                    text, text_bytes, &offset) && offset == text_bytes);
}

static void kv_ram_touch(ds4_kvstore_entry *e) {
    e->hits++;
    e->last_used = (uint64_t)time(NULL);
    ds4_kvstore_fill_header(e->record, e->model_id, e->quant_bits, e->reason,
                            e->ext_flags, e->tokens, e->hits, e->ctx_size,
                            e->created_at, e->last_used, e->payload_bytes);
}

static const char *kv_check_cached_text(FILE *fp, const char *expected, size_t bytes) {
    char buf[8192];
    while (bytes) {
        const size_t n = bytes < sizeof(buf) ? bytes : sizeof(buf);
        if (fread(buf, 1, n, fp) != n) return "truncated cached text";
        if (memcmp(expected, buf, n) != 0) return "cached text prefix mismatch";
        expected += n;
        bytes -= n;
    }
    return NULL;
}

static size_t kv_snapshot_trailer(FILE *fp, const ds4_kvstore_entry *e, char **out) {
    const off_t offset = ftello(fp);
    if (offset < 0) return 0;
    uint64_t end = e->record_len;
    if (!e->record) {
        struct stat st;
        if (fstat(fileno(fp), &st) != 0 || st.st_size < 0) return 0;
        end = (uint64_t)st.st_size;
    }
    if (end <= (uint64_t)offset || end - (uint64_t)offset > SIZE_MAX) return 0;
    const size_t bytes = (size_t)(end - (uint64_t)offset);
    char *copy = kv_xmalloc(bytes);
    if (e->record) {
        memcpy(copy, e->record + (size_t)offset, bytes);
    } else if (fread(copy, 1, bytes, fp) != bytes) {
        free(copy);
        return 0;
    }
    *out = copy;
    return bytes;
}

static int kv_try_load_candidate(ds4_kvstore *kc, ds4_engine *engine,
                                 ds4_session *session, const kv_text_lookup *q,
                                 int idx, ds4_tokens *effective_prompt,
                                 ds4_kvstore_load_result *result, bool *invalidated,
                                 const ds4_kvstore_trailer_hooks *hooks,
                                 bool responses_protocol, kv_prefix_rank *rank) {
    const ds4_kvstore_entry *e = &kc->entry[idx];
    const char *path = e->path;
    const char *source = path ? path : "memory";
    const double load_t0 = kv_now_sec();
    FILE *fp = kc->in_memory ?
        (e->record && e->record_len <= SIZE_MAX ?
         fmemopen(e->record, (size_t)e->record_len, "rb") : NULL) :
        fopen(path, "rb");
    if (!fp) {
        if (path) rank->path = kv_xstrdup(path);
        return 0;
    }

    uint32_t text_bytes = 0;
    ds4_kvstore_entry hdr = {0};
    const char *fail_reason = NULL;
    char *owned_path = NULL, *owned_trailer = NULL;
    size_t trailer_bytes = 0;
    bool aborted = false;
    char err[160] = {0};
    int loaded = 0;
    bool attempted_restore = false;
    if (!ds4_kvstore_read_header(fp, &hdr, &text_bytes)) {
        fail_reason = "invalid header";
    } else if (hdr.model_id != (uint8_t)q->model_id ||
               hdr.ctx_size > (uint32_t)q->ctx_size ||
               (kc->reject_different_quant && hdr.quant_bits != (uint8_t)q->quant_bits)) {
        fail_reason = "cached checkpoint is incompatible with this session";
    } else if ((hdr.ext_flags & DS4_KVSTORE_EXT_VISION_TOKEN_TEXT) && kc->vision_tag_bytes <= 0) {
        fail_reason = "cached image key format is not configured";
    } else if (text_bytes != e->text_bytes || hdr.tokens != e->tokens) {
        fail_reason = "cache record changed during lookup";
    } else {
        fail_reason = kv_check_cached_text(fp, q->text, text_bytes);
    }
    if (!fail_reason) {
        if (hooks && hooks->cancelled && hooks->cancelled(hooks->accept_ud)) {
            aborted = true;
            goto done;
        }
        attempted_restore = true;
        if (ds4_session_load_payload(session, fp, hdr.payload_bytes, err, sizeof(err)) != 0)
            fail_reason = err;
    }
    if (fail_reason) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache load failed%s %s: %s load=%.1f ms",
                kv_log_name(kc), responses_protocol ? " RESPPROTO" : "", source,
                fail_reason, (kv_now_sec() - load_t0) * 1000.0);
        goto done;
    }

    const ds4_tokens *tokens = ds4_session_tokens(session);
    if (!tokens || tokens->len != (int)hdr.tokens ||
        !kv_loaded_vision_valid(kc, engine, session, tokens, q->text, text_bytes,
                                hdr.ext_flags)) goto corrupt;

    if ((size_t)text_bytes == q->bytes) {
        const int vocab = ds4_engine_vocab_size(engine);
        float *lg = vocab > 0 ? malloc((size_t)vocab * sizeof(float)) : NULL;
        uint32_t bits = 0;
        bool logits_ok = lg && ds4_session_copy_logits(session, lg, vocab) == vocab;
        if (logits_ok) memcpy(&bits, lg, sizeof(bits));
        logits_ok = logits_ok && (bits & 0x7f800000u) != 0x7f800000u;
        free(lg);
        if (!logits_ok) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%u: the record holds no logits of its frontier, and the prompt ends "
                    "there %s", kv_log_name(kc), (unsigned)hdr.tokens, source);
            goto done;
        }
    }

    const bool has_trailer = hooks && hooks->load && (hdr.ext_flags & kv_trailer_ext(hooks));
    const ds4_kvstore_acceptance acceptance = hooks && hooks->accept ?
        hooks->accept(hooks->accept_ud, text_bytes, hdr.ext_flags) : DS4_KVSTORE_ACCEPT;
    if (acceptance == DS4_KVSTORE_ABORT) {
        aborted = true;
        goto done;
    }
    bool accepted = acceptance == DS4_KVSTORE_ACCEPT;
    const bool provisional = acceptance == DS4_KVSTORE_PROVISIONAL && hooks && hooks->confirm;
    if (provisional) {
        if (has_trailer) trailer_bytes = kv_snapshot_trailer(fp, e, &owned_trailer);
        const uint64_t record_id = e->record_id;
        if (kc->in_memory) {
            fclose(fp);
            fp = NULL;
        } else {
            source = path = owned_path = kv_xstrdup(path);
        }
        const ds4_kvstore_acceptance confirmation = hooks->confirm(hooks->accept_ud);
        if (confirmation == DS4_KVSTORE_ABORT) {
            aborted = true;
            goto done;
        }
        accepted = confirmation == DS4_KVSTORE_ACCEPT;
        if (kc->in_memory) {
            idx = -1;
            if (accepted) {
                for (int i = 0; i < kc->len; i++) {
                    if (kc->entry[i].record_id != record_id) continue;
                    idx = i;
                    break;
                }
            }
        }
    }
    if (!accepted) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%u: the checkpoint cannot serve this request %s",
                kv_log_name(kc), (unsigned)hdr.tokens, source);
        goto done;
    }

    loaded = (int)hdr.tokens;
    if (effective_prompt)
        ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
            engine, tokens, q->text + text_bytes, effective_prompt);
    if (has_trailer) {
        FILE *trailer = provisional ?
            (trailer_bytes ? fmemopen(owned_trailer, trailer_bytes, "rb") : NULL) : fp;
        if (trailer) {
            hooks->load(hooks->ud, trailer, hooks->load_wanted);
            if (provisional) fclose(trailer);
        }
    }
    kc->continued_last_store_tokens = loaded;
    if (kc->in_memory) {
        if (idx >= 0) kv_ram_touch(&kc->entry[idx]);
    } else {
        kv_cache_touch_file(path, hdr.hits + 1, owned_path ? fp : NULL);
    }
    const double load_ms = (kv_now_sec() - load_t0) * 1000.0;
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: kv cache hit text%s tokens=%d text=%u quant=%u key=%s load=%.1f ms source=%s",
            kv_log_name(kc), responses_protocol ? " RESPPROTO" : "",
            loaded, text_bytes, hdr.quant_bits, ds4_kvstore_key_kind(hdr.ext_flags),
            load_ms, source);
    if (result) {
        result->tokens = loaded;
        result->text_bytes = text_bytes;
        result->quant_bits = hdr.quant_bits;
        result->ext_flags = hdr.ext_flags;
        result->load_ms = load_ms;
        result->path = owned_path ? owned_path : path ? kv_xstrdup(path) : NULL;
        owned_path = NULL;
    }
    goto done;

corrupt:
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: kv cache discarded corrupt text-prefix payload%s %s",
            kv_log_name(kc), responses_protocol ? " RESPPROTO" : "", source);
    if (kc->in_memory) {
        fclose(fp);
        fp = NULL;
        kv_cache_drop_entry(kc, idx);
    } else {
        unlink(path);
    }

done:
    if (attempted_restore && !loaded) {
        ds4_session_invalidate(session);
        *invalidated = true;
    }
    if (!loaded && !aborted && path) {
        rank->path = owned_path ? owned_path : kv_xstrdup(path);
        owned_path = NULL;
    }
    if (fp) fclose(fp);
    free(owned_trailer);
    free(owned_path);
    return aborted ? -1 : loaded;
}

int ds4_kvstore_try_load_text(ds4_kvstore *kc,
                              ds4_engine *engine,
                              ds4_session *session,
                              const char *prompt_text,
                              ds4_tokens *effective_prompt,
                              ds4_kvstore_load_result *result,
                              const ds4_kvstore_trailer_hooks *hooks,
                              bool responses_protocol) {
    if (result) memset(result, 0, sizeof(*result));
    if (effective_prompt) effective_prompt->len = 0;
    if (!kc->enabled || !prompt_text) return 0;
    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) return 0;
    const kv_text_lookup q = {
        prompt_text, strlen(prompt_text), ds4_engine_model_id(engine),
        quant_bits, ds4_session_ctx(session),
    };
    kv_cache_refresh(kc);
    kv_prefix_rank before = {UINT64_MAX, UINT32_MAX, NULL};
    bool invalidated = false;
    for (int remaining = kc->len; remaining > 0; remaining--) {
        const int idx = kv_find_text_prefix(kc, &q, &before);
        if (idx < 0) break;
        free(before.path);
        before = (kv_prefix_rank){kc->entry[idx].text_bytes, kc->entry[idx].tokens, NULL};
        const int loaded = kv_try_load_candidate(kc, engine, session, &q, idx,
                                                 effective_prompt, result, &invalidated,
                                                 hooks, responses_protocol, &before);
        if (loaded > 0) return loaded;
        if (loaded < 0) break;
    }
    free(before.path);
    if (result) result->session_invalidated = invalidated;
    return 0;
}

void ds4_kvstore_load_result_free(ds4_kvstore_load_result *result) {
    if (!result) return;
    free(result->path);
    memset(result, 0, sizeof(*result));
}

bool ds4_kvstore_store_live_prefix_text(ds4_kvstore *kc, ds4_engine *engine, ds4_session *session,
                                        const ds4_tokens *tokens, int store_len, const char *reason,
                                        const char *cache_text_override, uint8_t cache_text_ext,
                                        const char *cache_text_key, const ds4_kvstore_trailer_hooks *hooks,
                                        char *err, size_t err_len, uint64_t *payload_bound) {
    ds4_session_payload_pending *none = NULL;
    return kv_store_prefix_text(kc, engine, session, tokens, store_len, reason, cache_text_override,
                                cache_text_ext, cache_text_key, hooks, err, err_len, payload_bound, &none);
}

bool ds4_kvstore_store_pending_prefix(ds4_kvstore *kc, ds4_engine *engine, ds4_session *session,
                                      const ds4_tokens *tokens, const char *reason,
                                      ds4_session_payload_pending *pending,
                                      const ds4_kvstore_trailer_hooks *hooks,
                                      char *err, size_t err_len, uint64_t *payload_bound) {
    const bool stored = pending && tokens &&
        kv_store_prefix_text(kc, engine, session, tokens, tokens->len, reason, NULL, 0, NULL, hooks,
                             err, err_len, payload_bound, &pending);
    ds4_session_payload_pending_free(pending);
    return stored;
}
