static void model_open_header(ds4_model *m, const char *path, uint64_t file_size) {
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    m->ngram_fd = -1;
    const int fd = open(path, O_RDONLY);
    if (fd == -1) ds4_die_errno("cannot open model", path);
    struct stat st;
    if (fstat(fd, &st) == -1) ds4_die_errno("cannot stat model", path);
    const uint64_t cap = UINT64_C(256) << 20;
    const uint64_t want = (uint64_t)st.st_size < cap ? (uint64_t)st.st_size : cap;
    uint8_t *buf = malloc((size_t)want);
    if (!buf) ds4_die("out of memory for the model's header");
    for (uint64_t got = 0; got < want;) {
        const ssize_t r = pread(fd, buf + got, (size_t)(want - got), (off_t)got);
        if (r <= 0) ds4_die_errno("cannot read the model's header", path);
        got += (uint64_t)r;
    }
    close(fd);
    m->map = buf;
    m->size = want;
    ds4_cursor c = cursor_at(m, 0);
    uint32_t magic;
    if (!cursor_u32(&c, &magic)) ds4_die(c.error);
    if (magic != DS4_GGUF_MAGIC) ds4_die("model is not a GGUF file");
    if (!cursor_u32(&c, &m->version)) ds4_die(c.error);
    if (!cursor_u64(&c, &m->n_tensors)) ds4_die(c.error);
    if (!cursor_u64(&c, &m->n_kv)) ds4_die(c.error);
    if (m->version != 3) ds4_die("only GGUF v3 is supported");
    parse_metadata(m, &c);
    m->size = m->file_size = file_size ? file_size : (uint64_t)st.st_size;
    parse_tensors(m, &c);
    if (m->tensor_data_pos > want) ds4_die("the model's header is longer than the bytes read");
    ds4_str arch = {0};
    if (model_get_string(m, "general.architecture", &arch) && ds4_streq(arch, "deepseek41")) {
        for (uint64_t i = 0; i < m->n_tensors; i++) {
            const ds4_tensor *t = &m->tensors[i];
            if ((ds4_streq(t->name, "blk.1.engram_embd.weight") || ds4_streq(t->name, "blk.14.engram_embd.weight")) &&
                t->abs_offset < m->size)
                m->size = t->abs_offset;
        }
    }
}

static int shape_int_type(uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; }
static bool shape_read_int(ds4_cursor *c, uint32_t t, long long *out) {
    uint8_t b[8] = {0};
    const size_t n = t == 2 || t == 3 ? 2 : t == 4 || t == 5 ? 4 : t == 10 || t == 11 ? 8 : 1;
    if (!cursor_read(c, b, n)) return false;
    uint64_t u = 0;
    for (size_t i = 0; i < n; i++) u |= (uint64_t)b[i] << (8 * i);
    if (t == 1) *out = (int8_t)u;
    else if (t == 3) *out = (int16_t)u;
    else if (t == 5) *out = (int32_t)u;
    else if (t == 11 || (t == 10 && u <= INT64_MAX)) *out = (long long)u;
    else *out = t == 10 ? INT64_MAX : (long long)u;
    return true;
}
static void print_shape(const ds4_model *m) {
    ds4_str as = {0};
    char arch[64] = "";
    if (model_get_string(m, "general.architecture", &as)) snprintf(arch, sizeof(arch), "%.*s", (int)as.len, as.ptr);
    const size_t al = strlen(arch);
    unsigned long long tokens = 0;
    int first = 1;
    printf("\"shape\":{");
    for (uint64_t i = 0; i < m->n_kv; i++) {
        const ds4_kv *kv = &m->kv[i];
        ds4_cursor c = cursor_at(m, kv->value_pos);
        if (kv->type == GGUF_VALUE_ARRAY && ds4_streq(kv->key, "tokenizer.ggml.tokens")) {
            uint32_t item = 0;
            uint64_t len = 0;
            if (cursor_u32(&c, &item) && cursor_u64(&c, &len)) tokens = len;
            continue;
        }
        if (!al || kv->key.len <= al + 1 || memcmp(kv->key.ptr, arch, al) != 0 || kv->key.ptr[al] != '.') continue;
        const int klen = (int)(kv->key.len - al - 1);
        const char *k = kv->key.ptr + al + 1;
        if (shape_int_type(kv->type)) {
            long long v = 0;
            if (!shape_read_int(&c, kv->type, &v)) continue;
            printf("%s\"%.*s\":%lld", first ? "" : ",", klen, k, v);
            first = 0;
        } else if (kv->type == GGUF_VALUE_ARRAY) {
            uint32_t item = 0;
            uint64_t len = 0;
            if (!cursor_u32(&c, &item) || !cursor_u64(&c, &len) || !shape_int_type(item) || len > 256) continue;
            printf("%s\"%.*s\":[", first ? "" : ",", klen, k);
            first = 0;
            for (uint64_t j = 0; j < len; j++) {
                long long v = 0;
                if (!shape_read_int(&c, item, &v)) break;
                printf(j ? ",%lld" : "%lld", v);
            }
            printf("]");
        }
    }
    printf("%s\"tokens\":%llu}", first ? "" : ",", tokens);
}

