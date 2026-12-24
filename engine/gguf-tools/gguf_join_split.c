#define _DARWIN_C_SOURCE 1
#define _XOPEN_SOURCE 700
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#define JOIN_CHUNK (16u << 20)
#define JOIN_EDGE 4096u
#define JOIN_MAX_DIMS 8u

typedef struct {
    char *key;
    uint32_t type;
    int64_t ival;
    bool has_ival;
    uint8_t *raw;
    size_t raw_len;
} kv_item;

typedef struct {
    char *name;
    uint32_t ndims;
    uint64_t dims[JOIN_MAX_DIMS];
    uint32_t type;
    uint64_t offset;
    uint64_t bytes;
} tensor_item;

typedef struct {
    char *path;
    uint32_t version;
    uint64_t alignment;
    kv_item *kvs;
    uint64_t n_kv;
    tensor_item *tensors;
    uint64_t n_tensors;
    uint64_t data_start;
    uint64_t size;
    uint64_t block_bytes;
} shard_info;

typedef struct {
    char *path;
    uint64_t size;
    uint64_t data_start;
    uint64_t base;
    uint64_t block_bytes;
} block_plan;

typedef struct {
    uint32_t version;
    uint64_t alignment;
    kv_item *kvs;
    uint64_t n_kv;
    tensor_item *tensors;
    uint64_t n_tensors;
    block_plan *blocks;
    uint32_t n_blocks;
    uint64_t data_start;
    uint64_t total;
    uint8_t *header;
    size_t header_len;
} join_plan;

static void die(const char *msg) {
    fprintf(stderr, "jucee-gguf-join: %s\n", msg);
    exit(1);
}

static void die_errno(const char *msg) {
    fprintf(stderr, "jucee-gguf-join: %s: %s\n", msg, strerror(errno));
    exit(1);
}

static int sync_fd(int fd) {
#ifdef F_FULLFSYNC
    if (fcntl(fd, F_FULLFSYNC) == 0) return 0;
#endif
    return fsync(fd);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t a, size_t b) {
    void *p = calloc(a ? a : 1, b ? b : 1);
    if (!p) die("out of memory");
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static uint64_t align_up(uint64_t x, uint64_t a) {
    if (a == 0 || x > UINT64_MAX - (a - 1)) die("alignment overflow");
    return ((x + a - 1) / a) * a;
}

static bool gguf_type_layout(uint32_t t, uint64_t *elems, uint64_t *bsize) {
    switch (t) {
        case 0:  *elems = 1;   *bsize = 4;   return true;
        case 1:  *elems = 1;   *bsize = 2;   return true;
        case 30: *elems = 1;   *bsize = 2;   return true;
        case 2:  *elems = 32;  *bsize = 18;  return true;
        case 3:  *elems = 32;  *bsize = 20;  return true;
        case 6:  *elems = 32;  *bsize = 22;  return true;
        case 7:  *elems = 32;  *bsize = 24;  return true;
        case 8:  *elems = 32;  *bsize = 34;  return true;
        case 10: *elems = 256; *bsize = 84;  return true;
        case 11: *elems = 256; *bsize = 110; return true;
        case 12: *elems = 256; *bsize = 144; return true;
        case 13: *elems = 256; *bsize = 176; return true;
        case 14: *elems = 256; *bsize = 210; return true;
        case 15: *elems = 256; *bsize = 292; return true;
        case 16: *elems = 256; *bsize = 66;  return true;
        case 17: *elems = 256; *bsize = 74;  return true;
        case 18: *elems = 256; *bsize = 98;  return true;
        case 19: *elems = 256; *bsize = 50;  return true;
        case 20: *elems = 32;  *bsize = 18;  return true;
        case 21: *elems = 256; *bsize = 110; return true;
        case 22: *elems = 256; *bsize = 82;  return true;
        case 23: *elems = 256; *bsize = 136; return true;
        case 24: *elems = 1;   *bsize = 1;   return true;
        case 25: *elems = 1;   *bsize = 2;   return true;
        case 26: *elems = 1;   *bsize = 4;   return true;
        case 27: *elems = 1;   *bsize = 8;   return true;
        case 28: *elems = 1;   *bsize = 8;   return true;
        case 29: *elems = 256; *bsize = 56;  return true;
        case 39: *elems = 32;  *bsize = 17;  return true;
        case 43: *elems = 1;   *bsize = 1;   return true;
        default: return false;
    }
}

static uint64_t calc_tensor_bytes(uint32_t ttype, uint32_t ndims, const uint64_t *dims, const char *name) {
    uint64_t elems = 0, bsize = 0;
    if (!gguf_type_layout(ttype, &elems, &bsize)) {
        fprintf(stderr, "jucee-gguf-join: %s: tensor type %u has no known size; refusing to guess\n", name, ttype);
        exit(1);
    }
    uint64_t n = 1;
    for (uint32_t i = 0; i < ndims; i++) {
        if (__builtin_mul_overflow(n, dims[i], &n)) die("tensor element count overflow");
    }
    if (n % elems != 0) {
        fprintf(stderr, "jucee-gguf-join: %s: %" PRIu64 " values do not fill whole blocks of type %u\n", name, n, ttype);
        exit(1);
    }
    uint64_t bytes = 0;
    if (__builtin_mul_overflow(n / elems, bsize, &bytes)) die("tensor byte size overflow");
    return bytes;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void read_exact(FILE *f, void *buf, size_t n, const char *path) {
    if (n == 0) return;
    if (fread(buf, 1, n, f) != n) {
        fprintf(stderr, "jucee-gguf-join: %s: the header ends early\n", path);
        exit(1);
    }
}

static uint32_t read_u32(FILE *f, const char *path) {
    uint8_t b[4];
    read_exact(f, b, 4, path);
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t read_u64(FILE *f, const char *path) {
    uint8_t b[8];
    read_exact(f, b, 8, path);
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)b[i] << (8 * i));
    return v;
}

static char *read_str(FILE *f, const char *path) {
    uint64_t len = read_u64(f, path);
    if (len > (64u << 20)) die("string too long in GGUF header");
    char *s = xmalloc((size_t)len + 1);
    read_exact(f, s, (size_t)len, path);
    if (memchr(s, 0, (size_t)len)) die("a GGUF key or tensor name holds a NUL byte");
    s[len] = '\0';
    return s;
}

enum { GGUF_MAX_ARRAY_NESTING = 64 };

static void skip_gguf_value(FILE *f, uint32_t t, const char *path, int depth) {
    if (depth > GGUF_MAX_ARRAY_NESTING) die("GGUF arrays nested too deeply");
    if (t == 8) {
        uint64_t len = read_u64(f, path);
        if (len > (uint64_t)INT64_MAX) die("string skip overflow");
        if (fseeko(f, (off_t)len, SEEK_CUR) != 0) die("seek failed in GGUF string");
        return;
    }
    if (t == 9) {
        uint32_t et = read_u32(f, path);
        uint64_t count = read_u64(f, path);
        size_t sz = gguf_scalar_size(et);
        if (sz > 0) {
            if (count > (uint64_t)(INT64_MAX / sz)) die("array skip overflow");
            if (fseeko(f, (off_t)(count * sz), SEEK_CUR) != 0) die("seek failed in GGUF array");
        } else {
            for (uint64_t i = 0; i < count; i++) skip_gguf_value(f, et, path, depth + 1);
        }
        return;
    }
    size_t sz = gguf_scalar_size(t);
    if (sz == 0) die("unknown GGUF value type");
    if (fseeko(f, (off_t)sz, SEEK_CUR) != 0) die("seek failed in GGUF value");
}

static bool read_gguf_int_or_skip(FILE *f, uint32_t t, int64_t *out, const char *path) {
    uint8_t b[8];
    switch (t) {
        case 0: read_exact(f, b, 1, path); *out = (int64_t)b[0]; return true;
        case 1: read_exact(f, b, 1, path); *out = (int64_t)(int8_t)b[0]; return true;
        case 2: read_exact(f, b, 2, path); *out = (int64_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8)); return true;
        case 3: read_exact(f, b, 2, path); *out = (int64_t)(int16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8)); return true;
        case 4: *out = (int64_t)read_u32(f, path); return true;
        case 5: *out = (int64_t)(int32_t)read_u32(f, path); return true;
        case 10: *out = (int64_t)read_u64(f, path); return true;
        case 11: *out = (int64_t)read_u64(f, path); return true;
        default: skip_gguf_value(f, t, path, 0); return false;
    }
}

static uint64_t file_size_or_die(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "jucee-gguf-join: cannot stat %s: %s\n", path, strerror(errno));
        exit(1);
    }
    return (uint64_t)st.st_size;
}

static bool path_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static bool is_split_key(const char *key) {
    return strcmp(key, "split.no") == 0 ||
           strcmp(key, "split.count") == 0 ||
           strcmp(key, "split.tensors.count") == 0;
}

static void read_shard(const char *path, shard_info *s, bool capture_raw_kv, bool check_bounds) {
    memset(s, 0, sizeof(*s));
    s->path = xstrdup(path);
    s->size = file_size_or_die(path);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "jucee-gguf-join: cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char magic[4];
    read_exact(f, magic, 4, path);
    if (memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "jucee-gguf-join: %s: not a GGUF file\n", path);
        exit(1);
    }
    s->version = read_u32(f, path);
    s->n_tensors = read_u64(f, path);
    s->n_kv = read_u64(f, path);
    s->alignment = 32;
    s->kvs = xcalloc((size_t)s->n_kv, sizeof(kv_item));
    for (uint64_t i = 0; i < s->n_kv; i++) {
        off_t start = ftello(f);
        s->kvs[i].key = read_str(f, path);
        s->kvs[i].type = read_u32(f, path);
        s->kvs[i].has_ival = read_gguf_int_or_skip(f, s->kvs[i].type, &s->kvs[i].ival, path);
        off_t end = ftello(f);
        if (end < start || (uint64_t)end > s->size) {
            fprintf(stderr, "jucee-gguf-join: %s: the header ends early\n", path);
            exit(1);
        }
        if (strcmp(s->kvs[i].key, "general.alignment") == 0 && s->kvs[i].has_ival && s->kvs[i].ival > 0) {
            s->alignment = (uint64_t)s->kvs[i].ival;
        }
        if (capture_raw_kv && !is_split_key(s->kvs[i].key)) {
            size_t rlen = (size_t)(end - start);
            s->kvs[i].raw = xmalloc(rlen);
            s->kvs[i].raw_len = rlen;
            if (fseeko(f, start, SEEK_SET) != 0) die_errno("seek failed reading raw kv");
            read_exact(f, s->kvs[i].raw, rlen, path);
        }
    }
    s->tensors = xcalloc((size_t)s->n_tensors, sizeof(tensor_item));
    for (uint64_t i = 0; i < s->n_tensors; i++) {
        s->tensors[i].name = read_str(f, path);
        s->tensors[i].ndims = read_u32(f, path);
        if (s->tensors[i].ndims > JOIN_MAX_DIMS) die("tensor rank exceeds maximum");
        for (uint32_t d = 0; d < s->tensors[i].ndims; d++) {
            s->tensors[i].dims[d] = read_u64(f, path);
        }
        s->tensors[i].type = read_u32(f, path);
        s->tensors[i].offset = read_u64(f, path);
        s->tensors[i].bytes = calc_tensor_bytes(s->tensors[i].type, s->tensors[i].ndims,
                                                s->tensors[i].dims, s->tensors[i].name);
    }
    off_t info_pos = ftello(f);
    fclose(f);
    if (info_pos < 0) die_errno("ftello failed on GGUF header");
    uint64_t info_end = (uint64_t)info_pos;
    uint64_t ds = align_up(info_end, s->alignment);
    if (s->size < ds) {
        if (s->n_tensors > 0 || s->size < info_end) {
            fprintf(stderr, "jucee-gguf-join: %s: shorter than its own header\n", path);
            exit(1);
        }
        ds = s->size;
    }
    s->data_start = ds;
    s->block_bytes = s->size - ds;
    if (check_bounds) {
        for (uint64_t i = 0; i < s->n_tensors; i++) {
            uint64_t t_end = 0;
            if (__builtin_add_overflow(s->tensors[i].offset, s->tensors[i].bytes, &t_end) || t_end > s->block_bytes) {
                fprintf(stderr, "jucee-gguf-join: %s: tensor %s runs past end of shard\n", path, s->tensors[i].name);
                exit(1);
            }
        }
    }
}

static bool shard_kv_int(const shard_info *s, const char *key, int64_t *out) {
    for (uint64_t i = 0; i < s->n_kv; i++) {
        if (strcmp(s->kvs[i].key, key) == 0 && s->kvs[i].has_ival) {
            *out = s->kvs[i].ival;
            return true;
        }
    }
    return false;
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} byte_buf;

static void bb_append(byte_buf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t next = b->cap ? b->cap * 2 : 4096;
        while (next < b->len + n) next *= 2;
        b->buf = realloc(b->buf, next);
        if (!b->buf) die("out of memory");
        b->cap = next;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
}

static void bb_u32(byte_buf *b, uint32_t v) {
    uint8_t x[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    bb_append(b, x, 4);
}

static void bb_u64(byte_buf *b, uint64_t v) {
    uint8_t x[8];
    for (int i = 0; i < 8; i++) x[i] = (uint8_t)(v >> (8 * i));
    bb_append(b, x, 8);
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static char *abspath_norm(const char *p) {
    char *joined = NULL;
    if (p[0] == '/') {
        joined = xstrdup(p);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof(cwd))) die("getcwd failed");
        size_t need = strlen(cwd) + 1 + strlen(p) + 1;
        joined = xmalloc(need);
        snprintf(joined, need, "%s/%s", cwd, p);
    }
    char **parts = xcalloc(strlen(joined) / 2 + 2, sizeof(char *));
    size_t nparts = 0;
    char *s = joined;
    while (*s) {
        while (*s == '/') s++;
        if (!*s) break;
        char *start = s;
        while (*s && *s != '/') s++;
        if (*s) *s++ = '\0';
        if (strcmp(start, ".") == 0) continue;
        if (strcmp(start, "..") == 0) {
            if (nparts > 0) nparts--;
            continue;
        }
        parts[nparts++] = start;
    }
    size_t out_len = 2;
    for (size_t i = 0; i < nparts; i++) out_len += 1 + strlen(parts[i]);
    char *res = xmalloc(out_len);
    if (nparts == 0) {
        strcpy(res, "/");
    } else {
        char *w = res;
        for (size_t i = 0; i < nparts; i++) {
            *w++ = '/';
            size_t len = strlen(parts[i]);
            memcpy(w, parts[i], len);
            w += len;
        }
        *w = '\0';
    }
    free(parts);
    free(joined);
    return res;
}

static char **expand_shard_paths(const char *first_abs, uint32_t *count_out) {
    const char *slash = strrchr(first_abs, '/');
    const char *base_name = slash ? slash + 1 : first_abs;
    size_t blen = strlen(base_name);
    if (blen < 20 || strcmp(base_name + blen - 5, ".gguf") != 0) {
        fprintf(stderr, "jucee-gguf-join: %s: not named NAME-00001-of-0000N.gguf\n", first_abs);
        exit(1);
    }
    const char *tail = base_name + blen - 20;
    if (tail[0] != '-' || strncmp(tail + 6, "-of-", 4) != 0) {
        fprintf(stderr, "jucee-gguf-join: %s: not named NAME-00001-of-0000N.gguf\n", first_abs);
        exit(1);
    }
    for (int i = 1; i <= 5; i++) {
        if (tail[i] < '0' || tail[i] > '9' || tail[9 + i] < '0' || tail[9 + i] > '9') {
            fprintf(stderr, "jucee-gguf-join: %s: not named NAME-00001-of-0000N.gguf\n", first_abs);
            exit(1);
        }
    }
    int no = atoi(tail + 1);
    int count = atoi(tail + 10);
    if (count < 1 || count > 99999) {
        fprintf(stderr, "jucee-gguf-join: %s: invalid shard count %d\n", first_abs, count);
        exit(1);
    }
    if (no != 1) {
        fprintf(stderr, "jucee-gguf-join: %s: give the first shard (00001), this is shard %d\n", first_abs, no);
        exit(1);
    }
    size_t prefix_len = (size_t)(tail - first_abs);
    char **paths = xcalloc((size_t)count, sizeof(char *));
    for (int i = 0; i < count; i++) {
        size_t need = prefix_len + 24;
        paths[i] = xmalloc(need);
        snprintf(paths[i], need, "%.*s-%05d-of-%05d.gguf", (int)prefix_len, first_abs, i + 1, count);
    }
    *count_out = (uint32_t)count;
    return paths;
}

static void build_plan(char **paths, uint32_t count, join_plan *plan) {
    memset(plan, 0, sizeof(*plan));
    shard_info *shards = xcalloc(count, sizeof(shard_info));
    uint64_t total_tensors = 0;
    for (uint32_t i = 0; i < count; i++) {
        read_shard(paths[i], &shards[i], i == 0, true);
        int64_t no = -1, n = -1;
        if (!shard_kv_int(&shards[i], "split.no", &no) || !shard_kv_int(&shards[i], "split.count", &n)) {
            fprintf(stderr, "jucee-gguf-join: %s: no split.no / split.count; is this a split?\n", paths[i]);
            exit(1);
        }
        if (no != (int64_t)i || n != (int64_t)count) {
            fprintf(stderr, "jucee-gguf-join: %s: says it is shard %" PRId64 " of %" PRId64 ", expected %u of %u\n",
                    paths[i], no, n, i, count);
            exit(1);
        }
        if (shards[i].alignment != shards[0].alignment || shards[i].version != shards[0].version) {
            fprintf(stderr, "jucee-gguf-join: %s: alignment or version differs from the first shard's\n", paths[i]);
            exit(1);
        }
        if (__builtin_add_overflow(total_tensors, shards[i].n_tensors, &total_tensors)) die("tensor count overflow");
    }
    int64_t declared = -1;
    if (shard_kv_int(&shards[0], "split.tensors.count", &declared) && (declared < 0 || (uint64_t)declared != total_tensors)) {
        fprintf(stderr, "jucee-gguf-join: the shards hold %" PRIu64 " tensors, the first says %" PRId64 "\n",
                total_tensors, declared);
        exit(1);
    }
    plan->version = shards[0].version;
    plan->alignment = shards[0].alignment;
    plan->n_blocks = count;
    plan->blocks = xcalloc(count, sizeof(block_plan));
    plan->n_tensors = total_tensors;
    plan->tensors = xcalloc((size_t)total_tensors, sizeof(tensor_item));
    uint64_t tidx = 0;
    uint64_t base = 0;
    for (uint32_t i = 0; i < count; i++) {
        for (uint64_t t = 0; t < shards[i].n_tensors; t++) {
            plan->tensors[tidx] = shards[i].tensors[t];
            if (__builtin_add_overflow(base, shards[i].tensors[t].offset, &plan->tensors[tidx].offset)) {
                die("tensor offset overflow");
            }
            tidx++;
        }
        plan->blocks[i].path = xstrdup(shards[i].path);
        plan->blocks[i].size = shards[i].size;
        plan->blocks[i].data_start = shards[i].data_start;
        plan->blocks[i].base = base;
        plan->blocks[i].block_bytes = shards[i].block_bytes;
        uint64_t next_base = 0;
        if (__builtin_add_overflow(base, shards[i].block_bytes, &next_base)) die("block size overflow");
        base = align_up(next_base, plan->alignment);
    }
    const char **names = xcalloc((size_t)total_tensors, sizeof(char *));
    for (uint64_t i = 0; i < total_tensors; i++) names[i] = plan->tensors[i].name;
    qsort(names, (size_t)total_tensors, sizeof(char *), cmp_str_ptr);
    for (uint64_t i = 1; i < total_tensors; i++) {
        if (strcmp(names[i - 1], names[i]) == 0) die("a tensor name appears in more than one shard");
    }
    free(names);

    uint64_t kept_kv = 0;
    for (uint64_t i = 0; i < shards[0].n_kv; i++) {
        if (!is_split_key(shards[0].kvs[i].key)) kept_kv++;
    }
    byte_buf hb = {0};
    bb_append(&hb, "GGUF", 4);
    bb_u32(&hb, plan->version);
    bb_u64(&hb, plan->n_tensors);
    bb_u64(&hb, kept_kv);
    for (uint64_t i = 0; i < shards[0].n_kv; i++) {
        if (!is_split_key(shards[0].kvs[i].key)) {
            bb_append(&hb, shards[0].kvs[i].raw, shards[0].kvs[i].raw_len);
        }
    }
    for (uint64_t i = 0; i < plan->n_tensors; i++) {
        size_t nlen = strlen(plan->tensors[i].name);
        bb_u64(&hb, nlen);
        bb_append(&hb, plan->tensors[i].name, nlen);
        bb_u32(&hb, plan->tensors[i].ndims);
        for (uint32_t d = 0; d < plan->tensors[i].ndims; d++) bb_u64(&hb, plan->tensors[i].dims[d]);
        bb_u32(&hb, plan->tensors[i].type);
        bb_u64(&hb, plan->tensors[i].offset);
    }
    plan->header = hb.buf;
    plan->header_len = hb.len;
    plan->data_start = align_up(hb.len, plan->alignment);
    if (__builtin_add_overflow(plan->data_start, base, &plan->total)) die("joined file size overflow");
    free(shards);
}

static void json_write_escaped(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

static void write_sidecar(const char *sidecar, const char *out, const join_plan *plan, uint32_t done) {
    size_t tmp_cap = strlen(sidecar) + 8;
    char *tmp = xmalloc(tmp_cap);
    snprintf(tmp, tmp_cap, "%s.tmp", sidecar);
    FILE *f = fopen(tmp, "wb");
    if (!f) die_errno("cannot write sidecar");
    fputs("{\"out\":", f);
    json_write_escaped(f, out);
    fprintf(f, ",\"done\":%u,\"data_start\":%" PRIu64 ",\"total\":%" PRIu64 ",\"shards\":[",
            done, plan->data_start, plan->total);
    for (uint32_t i = 0; i < plan->n_blocks; i++) {
        if (i) fputc(',', f);
        fputs("{\"path\":", f);
        json_write_escaped(f, plan->blocks[i].path);
        fprintf(f, ",\"size\":%" PRIu64 ",\"data_start\":%" PRIu64 ",\"base\":%" PRIu64 ",\"block_bytes\":%" PRIu64 "}",
                plan->blocks[i].size, plan->blocks[i].data_start, plan->blocks[i].base, plan->blocks[i].block_bytes);
    }
    fputs("],\"tensors\":[", f);
    for (uint64_t i = 0; i < plan->n_tensors; i++) {
        if (i) fputc(',', f);
        fputc('[', f);
        json_write_escaped(f, plan->tensors[i].name);
        fputs(",[", f);
        for (uint32_t d = 0; d < plan->tensors[i].ndims; d++) {
            if (d) fputc(',', f);
            fprintf(f, "%" PRIu64, plan->tensors[i].dims[d]);
        }
        fprintf(f, "],%u,%" PRIu64 "]", plan->tensors[i].type, plan->tensors[i].offset);
    }
    fputs("]}", f);
    if (fflush(f) != 0 || sync_fd(fileno(f)) != 0 || fclose(f) != 0) die_errno("sidecar sync failed");
    if (rename(tmp, sidecar) != 0) die_errno("sidecar rename failed");
    free(tmp);
}

static char *read_whole_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    off_t sz = ftello(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = xmalloc((size_t)sz + 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    return buf;
}

typedef struct {
    const char *p;
} jcur;

static void jskip(jcur *c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n') c->p++;
}

static void jexpect(jcur *c, char ch) {
    jskip(c);
    if (*c->p != ch) die("malformed partial.json");
    c->p++;
}

static unsigned jhex4(jcur *c) {
    unsigned code = 0;
    for (int i = 0; i < 4; i++) {
        char h = *c->p++;
        code <<= 4;
        if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
        else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
        else die("bad unicode escape in partial.json");
    }
    return code;
}

static void bb_utf8(byte_buf *b, uint32_t cp) {
    uint8_t u[4];
    if (cp < 0x80) {
        u[0] = (uint8_t)cp;
        bb_append(b, u, 1);
    } else if (cp < 0x800) {
        u[0] = (uint8_t)(0xC0 | (cp >> 6));
        u[1] = (uint8_t)(0x80 | (cp & 0x3F));
        bb_append(b, u, 2);
    } else if (cp < 0x10000) {
        u[0] = (uint8_t)(0xE0 | (cp >> 12));
        u[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (uint8_t)(0x80 | (cp & 0x3F));
        bb_append(b, u, 3);
    } else {
        u[0] = (uint8_t)(0xF0 | (cp >> 18));
        u[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (uint8_t)(0x80 | (cp & 0x3F));
        bb_append(b, u, 4);
    }
}

static char *jstr(jcur *c) {
    jexpect(c, '"');
    byte_buf b = {0};
    while (*c->p && *c->p != '"') {
        char ch = *c->p++;
        if (ch == '\\') {
            if (!*c->p) die("unterminated escape in partial.json");
            char esc = *c->p++;
            if (esc == 'n') ch = '\n';
            else if (esc == 'r') ch = '\r';
            else if (esc == 't') ch = '\t';
            else if (esc == 'b') ch = '\b';
            else if (esc == 'f') ch = '\f';
            else if (esc == 'u') {
                uint32_t cp = jhex4(c);
                if (cp >= 0xD800 && cp <= 0xDBFF && c->p[0] == '\\' && c->p[1] == 'u') {
                    c->p += 2;
                    uint32_t low = jhex4(c);
                    if (low >= 0xDC00 && low <= 0xDFFF) {
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    }
                }
                bb_utf8(&b, cp);
                continue;
            } else {
                ch = esc;
            }
        }
        bb_append(&b, &ch, 1);
    }
    if (*c->p != '"') die("unterminated string in partial.json");
    c->p++;
    char z = '\0';
    bb_append(&b, &z, 1);
    return (char *)b.buf;
}

static uint64_t ju64(jcur *c) {
    jskip(c);
    if (*c->p < '0' || *c->p > '9') die("expected integer in partial.json");
    uint64_t v = 0;
    while (*c->p >= '0' && *c->p <= '9') {
        const uint64_t digit = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - digit) / 10) die("integer too large in partial.json");
        v = v * 10 + digit;
        c->p++;
    }
    return v;
}

static uint32_t ju32(jcur *c) {
    const uint64_t v = ju64(c);
    if (v > UINT32_MAX) die("integer too large in partial.json");
    return (uint32_t)v;
}

static void jskip_any(jcur *c);

static void jskip_any(jcur *c) {
    jskip(c);
    if (*c->p == '"') { free(jstr(c)); return; }
    if (*c->p == '[') {
        c->p++;
        jskip(c);
        if (*c->p == ']') { c->p++; return; }
        for (;;) {
            jskip_any(c);
            jskip(c);
            if (*c->p == ',') { c->p++; continue; }
            jexpect(c, ']');
            return;
        }
    }
    if (*c->p == '{') {
        c->p++;
        jskip(c);
        if (*c->p == '}') { c->p++; return; }
        for (;;) {
            free(jstr(c));
            jexpect(c, ':');
            jskip_any(c);
            jskip(c);
            if (*c->p == ',') { c->p++; continue; }
            jexpect(c, '}');
            return;
        }
    }
    while (*c->p && *c->p != ',' && *c->p != '}' && *c->p != ']' && *c->p != ' ' && *c->p != '\n') c->p++;
}

static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static char *parent_dir(const char *path) {
    char *dir = xstrdup(path);
    char *slash = strrchr(dir, '/');
    if (!slash) {
        free(dir);
        return xstrdup(".");
    }
    if (slash == dir) dir[1] = '\0';
    else *slash = '\0';
    return dir;
}

static void sync_folder_of(const char *path) {
    char *dir = parent_dir(path);
    int fd = open(dir, O_RDONLY);
    if (fd < 0 || sync_fd(fd) != 0) {
        fprintf(stderr, "jucee-gguf-join: could not sync %s: %s\n", dir, strerror(errno));
    }
    if (fd >= 0) close(fd);
    free(dir);
}

static void load_sidecar(const char *sidecar, const char *partial, const char *out,
                         char **paths, uint32_t count, join_plan *plan, uint32_t *done_out) {
    char *text = read_whole_file(sidecar);
    if (!text) die("cannot read partial.json");
    memset(plan, 0, sizeof(*plan));
    jcur c = { text };
    char *rec_out = NULL;
    uint32_t done = 0;
    size_t bcap = 0, tcap = 0;

    jexpect(&c, '{');
    jskip(&c);
    while (*c.p != '}') {
        char *k = jstr(&c);
        jexpect(&c, ':');
        if (strcmp(k, "out") == 0) {
            rec_out = jstr(&c);
        } else if (strcmp(k, "done") == 0) {
            done = ju32(&c);
        } else if (strcmp(k, "data_start") == 0) {
            plan->data_start = ju64(&c);
        } else if (strcmp(k, "total") == 0) {
            plan->total = ju64(&c);
        } else if (strcmp(k, "shards") == 0) {
            jexpect(&c, '[');
            jskip(&c);
            while (*c.p != ']') {
                if (plan->n_blocks >= bcap) {
                    bcap = bcap ? bcap * 2 : 16;
                    plan->blocks = realloc(plan->blocks, bcap * sizeof(block_plan));
                    if (!plan->blocks) die("out of memory");
                }
                block_plan *bp = &plan->blocks[plan->n_blocks++];
                memset(bp, 0, sizeof(*bp));
                jexpect(&c, '{');
                jskip(&c);
                while (*c.p != '}') {
                    char *sk = jstr(&c);
                    jexpect(&c, ':');
                    if (strcmp(sk, "path") == 0) bp->path = jstr(&c);
                    else if (strcmp(sk, "size") == 0) bp->size = ju64(&c);
                    else if (strcmp(sk, "data_start") == 0) bp->data_start = ju64(&c);
                    else if (strcmp(sk, "base") == 0) bp->base = ju64(&c);
                    else if (strcmp(sk, "block_bytes") == 0) bp->block_bytes = ju64(&c);
                    else jskip_any(&c);
                    free(sk);
                    jskip(&c);
                    if (*c.p == ',') { c.p++; jskip(&c); }
                }
                jexpect(&c, '}');
                jskip(&c);
                if (*c.p == ',') { c.p++; jskip(&c); }
            }
            jexpect(&c, ']');
        } else if (strcmp(k, "tensors") == 0) {
            jexpect(&c, '[');
            jskip(&c);
            while (*c.p != ']') {
                if (plan->n_tensors >= tcap) {
                    tcap = tcap ? tcap * 2 : 256;
                    plan->tensors = realloc(plan->tensors, tcap * sizeof(tensor_item));
                    if (!plan->tensors) die("out of memory");
                }
                tensor_item *ti = &plan->tensors[plan->n_tensors++];
                memset(ti, 0, sizeof(*ti));
                jexpect(&c, '[');
                ti->name = jstr(&c);
                jexpect(&c, ',');
                jexpect(&c, '[');
                jskip(&c);
                while (*c.p != ']') {
                    if (ti->ndims >= JOIN_MAX_DIMS) die("tensor rank too large in partial.json");
                    ti->dims[ti->ndims++] = ju64(&c);
                    jskip(&c);
                    if (*c.p == ',') { c.p++; jskip(&c); }
                }
                jexpect(&c, ']');
                jexpect(&c, ',');
                ti->type = ju32(&c);
                jexpect(&c, ',');
                ti->offset = ju64(&c);
                jexpect(&c, ']');
                ti->bytes = calc_tensor_bytes(ti->type, ti->ndims, ti->dims, ti->name);
                jskip(&c);
                if (*c.p == ',') { c.p++; jskip(&c); }
            }
            jexpect(&c, ']');
        } else {
            jskip_any(&c);
        }
        free(k);
        jskip(&c);
        if (*c.p == ',') { c.p++; jskip(&c); }
    }
    free(text);

    if (!rec_out || strcmp(base_name(rec_out), base_name(out)) != 0 || plan->n_blocks != count || done > count) {
        fprintf(stderr, "jucee-gguf-join: %s is for another join; move %s and it aside\n", sidecar, partial);
        exit(1);
    }
    bool moved = strcmp(rec_out, out) != 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!plan->blocks[i].path || strcmp(base_name(plan->blocks[i].path), base_name(paths[i])) != 0) {
            fprintf(stderr, "jucee-gguf-join: %s is for another join; move %s and it aside\n", sidecar, partial);
            exit(1);
        }
        if (strcmp(plan->blocks[i].path, paths[i]) != 0) moved = true;
    }
    if (moved) {
        printf("the folder moved since this join started; carrying on at %s\n", out);
        fflush(stdout);
        for (uint32_t i = 0; i < count; i++) {
            free(plan->blocks[i].path);
            plan->blocks[i].path = xstrdup(paths[i]);
        }
    }
    free(rec_out);
    for (uint32_t i = done; i < count; i++) {
        if (!path_exists(paths[i])) {
            fprintf(stderr, "jucee-gguf-join: shard %s is needed to carry on and is missing; move %s aside to start over\n",
                    paths[i], partial);
            exit(1);
        }
        if (file_size_or_die(paths[i]) != plan->blocks[i].size) {
            fprintf(stderr, "jucee-gguf-join: %s is not the size the join started with\n", paths[i]);
            exit(1);
        }
    }
    if (!path_exists(partial)) {
        fprintf(stderr, "jucee-gguf-join: %s without %s; remove it to start over\n", sidecar, partial);
        exit(1);
    }
    shard_info head;
    read_shard(partial, &head, false, false);
    plan->alignment = head.alignment;
    plan->version = head.version;
    uint64_t rel = done < count ? plan->blocks[done].base : (plan->total >= plan->data_start ? plan->total - plan->data_start : 0);
    uint64_t next_rel = done + 1 < count ? plan->blocks[done + 1].base : (plan->total >= plan->data_start ? plan->total - plan->data_start : 0);
    uint64_t expect = 0, max_expect = 0;
    if (plan->total < plan->data_start ||
        __builtin_add_overflow(plan->data_start, rel, &expect) ||
        __builtin_add_overflow(plan->data_start, next_rel, &max_expect) ||
        max_expect < expect || max_expect > plan->total) {
        die("invalid sizes in partial.json");
    }
    uint64_t psize = file_size_or_die(partial);
    if (psize < expect || psize > max_expect) {
        fprintf(stderr, "jucee-gguf-join: %s is %" PRIu64 " bytes; %" PRIu64 " would be %u complete blocks. Move it and its .json aside to start over\n",
                partial, psize, expect, done);
        exit(1);
    }
    if (psize > expect) {
        printf("truncating partial from %" PRIu64 " to %" PRIu64 " bytes to resume from block %u\n",
               psize, expect, done + 1);
        fflush(stdout);
        int tfd = open(partial, O_RDWR);
        if (tfd < 0) die_errno("cannot open partial output for truncate");
        if (ftruncate(tfd, (off_t)expect) != 0) die_errno("failed truncating partial output");
        if (sync_fd(tfd) != 0 || close(tfd) != 0) die_errno("failed syncing truncated partial output");
    }
    *done_out = done;
}

static void copy_block(const join_plan *plan, uint32_t bi, FILE *out_f, uint8_t *buf) {
    const block_plan *b = &plan->blocks[bi];
    uint64_t dst_off = 0;
    if (__builtin_add_overflow(plan->data_start, b->base, &dst_off)) die("output offset overflow");
    if (fseeko(out_f, (off_t)dst_off, SEEK_SET) != 0) die_errno("seek failed on partial output");
    FILE *s = fopen(b->path, "rb");
    if (!s) {
        fprintf(stderr, "jucee-gguf-join: cannot open shard %s: %s\n", b->path, strerror(errno));
        exit(1);
    }
    if (fseeko(s, (off_t)b->data_start, SEEK_SET) != 0) die_errno("seek failed on shard");
    uint64_t rem = b->block_bytes;
    while (rem > 0) {
        size_t take = rem > JOIN_CHUNK ? JOIN_CHUNK : (size_t)rem;
        if (fread(buf, 1, take, s) != take) {
            if (ferror(s)) die_errno("read failed on shard");
            fprintf(stderr, "jucee-gguf-join: %s: ended early; was it changed while joining?\n", b->path);
            exit(1);
        }
        if (fwrite(buf, 1, take, out_f) != take) die_errno("write failed on partial output");
        rem -= take;
    }
    fclose(s);
    uint64_t end = 0;
    if (__builtin_add_overflow(dst_off, b->block_bytes, &end)) die("output end overflow");
    uint64_t pad = align_up(end, plan->alignment) - end;
    if (pad > 0) {
        uint8_t *z = xcalloc(1, (size_t)pad);
        if (fwrite(z, 1, (size_t)pad, out_f) != (size_t)pad) die_errno("pad write failed");
        free(z);
    }
    if (fflush(out_f) != 0 || sync_fd(fileno(out_f)) != 0) die_errno("sync failed on partial output");
}

static void check_block(const join_plan *plan, uint32_t bi, FILE *out_f) {
    const block_plan *b = &plan->blocks[bi];
    FILE *s = fopen(b->path, "rb");
    if (!s) die_errno("cannot reopen shard for verification");
    uint8_t want[JOIN_EDGE], got[JOIN_EDGE];
    uint64_t b_end = 0;
    if (__builtin_add_overflow(b->base, b->block_bytes, &b_end)) die("block end overflow");
    for (uint64_t i = 0; i < plan->n_tensors; i++) {
        const tensor_item *t = &plan->tensors[i];
        if (t->offset < b->base || t->offset >= b_end) continue;
        uint64_t local = t->offset - b->base;
        uint64_t n = t->bytes < JOIN_EDGE ? t->bytes : JOIN_EDGE;
        uint64_t ats[2] = { 0, t->bytes > JOIN_EDGE ? t->bytes - JOIN_EDGE : 0 };
        for (int k = 0; k < 2; k++) {
            if (n == 0) continue;
            if (fseeko(s, (off_t)(b->data_start + local + ats[k]), SEEK_SET) != 0) die_errno("seek failed verifying shard");
            read_exact(s, want, (size_t)n, b->path);
            if (fseeko(out_f, (off_t)(plan->data_start + t->offset + ats[k]), SEEK_SET) != 0) die_errno("seek failed verifying output");
            read_exact(out_f, got, (size_t)n, "partial");
            if (memcmp(want, got, (size_t)n) != 0) {
                fprintf(stderr, "jucee-gguf-join: %s: the copied bytes differ from %s at %" PRIu64 "\n",
                        t->name, b->path, ats[k]);
                exit(1);
            }
        }
    }
    fclose(s);
}

static void verify_output(const char *path, const join_plan *plan) {
    shard_info got;
    read_shard(path, &got, false, true);
    if (got.alignment != plan->alignment || got.data_start != plan->data_start) {
        fprintf(stderr, "jucee-gguf-join: %s: alignment or data start differ from the plan\n", path);
        exit(1);
    }
    if (got.n_tensors != plan->n_tensors) {
        fprintf(stderr, "jucee-gguf-join: %s: %" PRIu64 " tensors, planned %" PRIu64 "\n",
                path, got.n_tensors, plan->n_tensors);
        exit(1);
    }
    uint64_t fsz = file_size_or_die(path);
    for (uint64_t i = 0; i < plan->n_tensors; i++) {
        const tensor_item *a = &got.tensors[i];
        const tensor_item *b = &plan->tensors[i];
        bool same = strcmp(a->name, b->name) == 0 && a->ndims == b->ndims &&
                    a->type == b->type && a->offset == b->offset;
        for (uint32_t d = 0; same && d < a->ndims; d++) same = a->dims[d] == b->dims[d];
        if (!same) {
            fprintf(stderr, "jucee-gguf-join: %s: tensor %s is not as planned\n", path, a->name);
            exit(1);
        }
        if (a->offset % plan->alignment != 0) {
            fprintf(stderr, "jucee-gguf-join: %s: %s at %" PRIu64 " is off the alignment\n", path, a->name, a->offset);
            exit(1);
        }
        uint64_t t_end = 0, f_end = 0;
        if (__builtin_add_overflow(a->offset, a->bytes, &t_end) ||
            __builtin_add_overflow(got.data_start, t_end, &f_end) || f_end > fsz) {
            fprintf(stderr, "jucee-gguf-join: %s: %s runs past the end of the file\n", path, a->name);
            exit(1);
        }
    }
    for (uint64_t i = 0; i < got.n_kv; i++) {
        if (is_split_key(got.kvs[i].key)) {
            fprintf(stderr, "jucee-gguf-join: %s: %s is still in the header\n", path, got.kvs[i].key);
            exit(1);
        }
    }
    if (fsz != plan->total) {
        fprintf(stderr, "jucee-gguf-join: %s: %" PRIu64 " bytes, planned %" PRIu64 "\n", path, fsz, plan->total);
        exit(1);
    }
}

static uint64_t free_disk_bytes(const char *out_path) {
    const char *override = getenv("DS4_JOIN_FREE_BYTES");
    if (override && override[0]) {
        return strtoull(override, NULL, 10);
    }
    char *dir = parent_dir(out_path);
    struct statvfs vfs;
    if (statvfs(dir, &vfs) != 0) {
        free(dir);
        return UINT64_MAX;
    }
    free(dir);
    return (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
}

static int print_done_only(const char *sidecar, const char *expected_out_arg) {
    char *text = read_whole_file(sidecar);
    if (!text) {
        printf("0\n");
        return 0;
    }
    jcur c = { text };
    uint32_t done = 0;
    char *rec_out = NULL;
    jexpect(&c, '{');
    jskip(&c);
    while (*c.p != '}') {
        char *k = jstr(&c);
        jexpect(&c, ':');
        if (strcmp(k, "done") == 0) done = ju32(&c);
        else if (strcmp(k, "out") == 0) { free(rec_out); rec_out = jstr(&c); }
        else jskip_any(&c);
        free(k);
        jskip(&c);
        if (*c.p == ',') { c.p++; jskip(&c); }
    }
    free(text);
    if (expected_out_arg && expected_out_arg[0]) {
        if (!rec_out || strcmp(base_name(rec_out), base_name(expected_out_arg)) != 0) done = 0;
    }
    free(rec_out);
    printf("%u\n", done);
    return 0;
}

int main(int argc, char **argv) {
    if ((argc == 3 || argc == 4) && strcmp(argv[1], "--done") == 0) {
        return print_done_only(argv[2], argc == 4 ? argv[3] : NULL);
    }
    const char *first_arg = NULL;
    const char *out_arg = NULL;
    bool delete_shards = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--delete-shards") == 0) {
            delete_shards = true;
        } else if (!first_arg) {
            first_arg = argv[i];
        } else if (!out_arg) {
            out_arg = argv[i];
        } else {
            die("usage: jucee-gguf-join FIRST-00001-of-0000N.gguf OUT.gguf [--delete-shards]");
        }
    }
    if (!first_arg || !out_arg) {
        die("usage: jucee-gguf-join FIRST-00001-of-0000N.gguf OUT.gguf [--delete-shards]");
    }
    char *first = abspath_norm(first_arg);
    char *out = abspath_norm(out_arg);
    if (path_exists(out)) {
        fprintf(stderr, "jucee-gguf-join: %s exists; move it aside first\n", out);
        exit(1);
    }
    size_t p_cap = strlen(out) + 16;
    size_t s_cap = strlen(out) + 20;
    char *partial = xmalloc(p_cap);
    char *sidecar = xmalloc(s_cap);
    snprintf(partial, p_cap, "%s.partial", out);
    snprintf(sidecar, s_cap, "%s.partial.json", out);

    uint32_t count = 0;
    char **paths = expand_shard_paths(first, &count);
    join_plan plan;
    uint32_t done = 0;

    if (path_exists(sidecar)) {
        load_sidecar(sidecar, partial, out, paths, count, &plan, &done);
        if (delete_shards) {
            for (uint32_t i = 0; i < done; i++) {
                if (path_exists(plan.blocks[i].path)) unlink(plan.blocks[i].path);
            }
        }
    } else {
        for (uint32_t i = 0; i < count; i++) {
            if (!path_exists(paths[i])) {
                fprintf(stderr, "jucee-gguf-join: missing shard %s\n", paths[i]);
                exit(1);
            }
        }
        build_plan(paths, count, &plan);
        if (path_exists(partial)) {
            printf("removing %s: a join stopped before it recorded any progress\n", partial);
            fflush(stdout);
            if (unlink(partial) != 0) die_errno("cannot remove the partial output");
        }
        uint64_t max_blk = 0;
        for (uint32_t i = 0; i < count; i++) {
            if (plan.blocks[i].block_bytes > max_blk) max_blk = plan.blocks[i].block_bytes;
        }
        uint64_t need = (delete_shards ? max_blk : plan.total) + (1ULL << 30);
        uint64_t avail = free_disk_bytes(out);
        if (avail < need) {
            fprintf(stderr, "jucee-gguf-join: not enough free space for the join (%" PRIu64 " GiB needed); the shards are kept\n",
                    need >> 30);
            exit(1);
        }
        FILE *f = fopen(partial, "wb");
        if (!f) die_errno("cannot create partial output");
        if (fwrite(plan.header, 1, plan.header_len, f) != plan.header_len) die_errno("failed writing header");
        uint64_t pad = plan.data_start - plan.header_len;
        if (pad > 0) {
            uint8_t *z = xcalloc(1, (size_t)pad);
            if (fwrite(z, 1, (size_t)pad, f) != (size_t)pad) die_errno("failed padding header");
            free(z);
        }
        if (fflush(f) != 0 || sync_fd(fileno(f)) != 0 || fclose(f) != 0) die_errno("failed syncing header");
        write_sidecar(sidecar, out, &plan, 0);
    }

    FILE *out_f = fopen(partial, "r+b");
    if (!out_f) die_errno("cannot open partial output for writing");
    uint8_t *copy_buf = xmalloc(JOIN_CHUNK);
    for (uint32_t i = done; i < count; i++) {
        const char *bname = strrchr(plan.blocks[i].path, '/');
        bname = bname ? bname + 1 : plan.blocks[i].path;
        printf("copying block %u of %u: %s (%" PRIu64 " MiB)\n",
               i + 1, count, bname, plan.blocks[i].block_bytes >> 20);
        fflush(stdout);
        copy_block(&plan, i, out_f, copy_buf);
        check_block(&plan, i, out_f);
        write_sidecar(sidecar, out, &plan, i + 1);
        if (delete_shards) unlink(plan.blocks[i].path);
    }
    free(copy_buf);
    if (fclose(out_f) != 0) die_errno("failed closing partial output");

    verify_output(partial, &plan);
    if (rename(partial, out) != 0) die_errno("failed renaming joined GGUF");
    unlink(sidecar);
    sync_folder_of(out);
    printf("joined %u shards into %s: %" PRIu64 " tensors, %.2f GiB\n",
           count, out, plan.n_tensors, (double)plan.total / (double)(1ULL << 30));
    fflush(stdout);
    return 0;
}
