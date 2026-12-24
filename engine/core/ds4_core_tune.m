typedef enum {
    DS4_CORE_TUNE_RULE_MM_KERNEL,
    DS4_CORE_TUNE_RULE_COUNT,
} ds4_core_tune_rule;

typedef enum {
    DS4_CORE_TUNE_MM_RHS    = DS4_CORE_KERNEL_RHS,
    DS4_CORE_TUNE_MM_TILE   = DS4_CORE_KERNEL_TILE,
    DS4_CORE_TUNE_MM_STAGED = DS4_CORE_KERNEL_STAGED,
    DS4_CORE_TUNE_MM_VARIANT_COUNT = DS4_CORE_KERNEL_STAGED + 1,
} ds4_core_tune_mm_variant;

typedef struct {
    uint32_t format;
    uint64_t k;
    uint64_t n;
    uint64_t rows;
} ds4_core_tune_shape;

typedef struct {
    uint32_t block_values;
    uint32_t block_bytes;
    uint32_t scale_offset;
    uint32_t scale_bytes;
} ds4_core_tune_format_info;

typedef struct {
    uint32_t rule;
    uint32_t format;
    uint64_t k;
    uint64_t n;
    uint64_t rows;
    uint32_t variant;
    double   us[DS4_CORE_TUNE_MM_VARIANT_COUNT];
} ds4_core_tune_entry;

#define DS4_CORE_TUNE_ENTRIES         1024u
#define DS4_CORE_TUNE_SHAPES          64u
#define DS4_CORE_TUNE_ROW_BUCKETS     4u
#define DS4_CORE_TUNE_BUDGET_BYTES    (1024ull * 1024ull * 1024ull)
#define DS4_CORE_TUNE_MARGIN          0.90
#define DS4_CORE_TUNE_SELF_MARGIN     0.03
#define DS4_CORE_TUNE_TIME_BUDGET_US  (2.5e6)

static const char *const g_core_tune_rule_names[DS4_CORE_TUNE_RULE_COUNT] = {"mm"};

static const char *const g_core_tune_mm_names[DS4_CORE_TUNE_MM_VARIANT_COUNT] = {
    "none", "rhs", "tile", "staged",
};

static const uint64_t g_core_tune_rows[DS4_CORE_TUNE_ROW_BUCKETS] = {512u, 1024u, 2048u, 8192u};

static const ds4_core_tune_format_info g_core_tune_formats[] = {
    [DS4_CORE_MM_Q8_0]    = {32u, 34u, 0u, 2u},
    [DS4_CORE_MM_Q4_0]    = {32u, 18u, 0u, 2u},
    [DS4_CORE_MM_Q4_K]    = {256u, 144u, 0u, 4u},
    [DS4_CORE_MM_Q5_K]    = {256u, 176u, 0u, 4u},
    [DS4_CORE_MM_Q6_K]    = {256u, 210u, 208u, 2u},
    [DS4_CORE_MM_Q2_K]    = {256u, 84u, 80u, 4u},
    [DS4_CORE_MM_IQ2_XXS] = {256u, 66u, 0u, 2u},
    [DS4_CORE_MM_MXFP4]   = {32u, 17u, 0u, 1u},
    [DS4_CORE_MM_F16]     = {1u, 2u, 0u, 2u},
    [DS4_CORE_MM_BF16]    = {1u, 2u, 0u, 2u},
    [DS4_CORE_MM_F32]     = {1u, 4u, 0u, 0u},
};

static ds4_core_tune_entry g_core_tune_entries[DS4_CORE_TUNE_ENTRIES];
static uint32_t g_core_tune_entry_count;
static pthread_mutex_t g_core_tune_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_core_tune_measured;
static double g_core_tune_spent_us;
static double g_core_tune_last_bucket_us;

static int ds4_core_tune_variant_of_name(uint32_t rule, const char *name) {
    if (rule != DS4_CORE_TUNE_RULE_MM_KERNEL) return -1;
    for (uint32_t variant = DS4_CORE_TUNE_MM_RHS; variant < DS4_CORE_TUNE_MM_VARIANT_COUNT; variant++)
        if (strcmp(g_core_tune_mm_names[variant], name) == 0) return (int)variant;
    return -1;
}

static uint64_t ds4_core_tune_row_bucket(uint64_t rows) {
    for (uint32_t i = 0; i < DS4_CORE_TUNE_ROW_BUCKETS; i++)
        if (rows <= g_core_tune_rows[i]) return g_core_tune_rows[i];
    return g_core_tune_rows[DS4_CORE_TUNE_ROW_BUCKETS - 1u];
}

static int ds4_core_tune_find_entry(uint32_t rule, uint32_t format, uint64_t k, uint64_t n, uint64_t rows) {
    for (uint32_t i = 0; i < g_core_tune_entry_count; i++) {
        const ds4_core_tune_entry *entry = &g_core_tune_entries[i];
        if (entry->rule == rule && entry->format == format &&
            entry->k == k && entry->n == n && entry->rows == rows)
            return (int)i;
    }
    return -1;
}

static int ds4_core_tune_pick(ds4_core_tune_rule rule, const ds4_core_tune_shape *shape,
                              int default_variant) {
    if (!shape || rule >= DS4_CORE_TUNE_RULE_COUNT) return default_variant;
    if (shape->rows < g_core_tune_rows[0]) return default_variant;
    const uint64_t bucket = ds4_core_tune_row_bucket(shape->rows);
    pthread_mutex_lock(&g_core_tune_mu);
    const int at = ds4_core_tune_find_entry((uint32_t)rule, shape->format, shape->k, shape->n, bucket);
    const int variant = at >= 0 ? (int)g_core_tune_entries[at].variant : default_variant;
    pthread_mutex_unlock(&g_core_tune_mu);
    return variant;
}

static int ds4_core_tune_pick_mm(uint32_t format, uint64_t k, uint64_t n, uint64_t rows,
                                 int default_variant) {
    const ds4_core_tune_shape shape = {format, k, n, rows};
    return ds4_core_tune_pick(DS4_CORE_TUNE_RULE_MM_KERNEL, &shape, default_variant);
}

static void ds4_core_tune_cache_path(char *out, size_t cap) {
    out[0] = '\0';
    const char *home = getenv("HOME");
    if (!home || !home[0]) return;
    snprintf(out, cap, "%s/.jucee/kernel-tune.ini", home);
}

static void ds4_core_tune_cache_dir(const char *path) {
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (!slash) return;
    *slash = '\0';
    (void)mkdir(dir, 0700);
}

static int ds4_core_tune_lock(const char *path) {
    char lock_path[1088];
    snprintf(lock_path, sizeof(lock_path), "%s.lock", path);
    const int fd = open(lock_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void ds4_core_tune_machine_key(char *out, size_t cap) {
    char macos[64] = "unknown";
    size_t len = sizeof(macos);
    if (sysctlbyname("kern.osversion", macos, &len, NULL, 0) != 0)
        snprintf(macos, sizeof(macos), "unknown");
    int apple10 = 0;
    int metal4 = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        apple10 = [g_device supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
        metal4 = [g_device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
    }
#endif
    snprintf(out, cap,
             "apple7=%d apple8=%d apple9=%d apple10=%d metal4=%d tgmem=%llu working=%llu macos=%s build=%s %s",
             [g_device supportsFamily:MTLGPUFamilyApple7] ? 1 : 0,
             [g_device supportsFamily:MTLGPUFamilyApple8] ? 1 : 0,
             [g_device supportsFamily:MTLGPUFamilyApple9] ? 1 : 0,
             apple10,
             metal4,
             (unsigned long long)[g_device maxThreadgroupMemoryLength],
             (unsigned long long)[g_device recommendedMaxWorkingSetSize],
             macos, __DATE__, __TIME__);
}

static int ds4_core_tune_cache_load(void) {
    char path[1024];
    ds4_core_tune_cache_path(path, sizeof(path));
    if (!path[0]) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    ds4_core_tune_entry *parsed = calloc(DS4_CORE_TUNE_ENTRIES, sizeof(*parsed));
    if (!parsed) {
        fclose(f);
        return 0;
    }
    uint32_t parsed_count = 0;
    char key[512];
    ds4_core_tune_machine_key(key, sizeof(key));
    char line[512];
    int key_ok = 0;
    uint32_t slot = DS4_CORE_TUNE_ENTRIES;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '[') {
            slot = DS4_CORE_TUNE_ENTRIES;
            if (strcmp(line, "[gpu]") == 0) continue;
            if (!key_ok || strncmp(line, "[mm ", 4) != 0) continue;
            char format_name[16] = "";
            unsigned long long k = 0, n = 0, rows = 0;
            if (sscanf(line + 4, "%15s %llux%llu rows %llu]", format_name, &k, &n, &rows) != 4) continue;
            int format = -1;
            for (uint32_t i = 0; i < DS4_CORE_MM_FORMAT_COUNT; i++)
                if (ds4_core_mm_format_name((ds4_core_mm_format)i) &&
                    strcmp(ds4_core_mm_format_name((ds4_core_mm_format)i), format_name) == 0) {
                    format = (int)i;
                    break;
                }
            if (format < 0 || parsed_count >= DS4_CORE_TUNE_ENTRIES) continue;
            slot = parsed_count++;
            ds4_core_tune_entry *entry = &parsed[slot];
            memset(entry, 0, sizeof(*entry));
            entry->rule = DS4_CORE_TUNE_RULE_MM_KERNEL;
            entry->format = (uint32_t)format;
            entry->k = k;
            entry->n = n;
            entry->rows = rows;
            entry->variant = UINT32_MAX;
            for (uint32_t v = 0; v < DS4_CORE_TUNE_MM_VARIANT_COUNT; v++) entry->us[v] = -1.0;
            continue;
        }
        if (strncmp(line, "key = ", 6) == 0) {
            key_ok = strcmp(line + 6, key) == 0;
            continue;
        }
        if (slot >= parsed_count) continue;
        if (strncmp(line, "pick = ", 7) == 0) {
            const int variant = ds4_core_tune_variant_of_name(parsed[slot].rule, line + 7);
            if (variant >= 0) parsed[slot].variant = (uint32_t)variant;
        } else {
            for (uint32_t v = DS4_CORE_TUNE_MM_RHS; v < DS4_CORE_TUNE_MM_VARIANT_COUNT; v++) {
                char prefix[24];
                snprintf(prefix, sizeof(prefix), "%s_us = ", g_core_tune_mm_names[v]);
                const size_t plen = strlen(prefix);
                if (strncmp(line, prefix, plen) == 0) {
                    char *end = NULL;
                    const double val = strtod(line + plen, &end);
                    if (end && end != line + plen && isfinite(val) && val > 0.0)
                        parsed[slot].us[v] = val;
                    break;
                }
            }
        }
    }
    fclose(f);
    if (!key_ok) {
        free(parsed);
        return 0;
    }
    int merged = 0;
    pthread_mutex_lock(&g_core_tune_mu);
    for (uint32_t i = 0; i < parsed_count; i++) {
        if (parsed[i].variant == UINT32_MAX) continue;
        const int existing = ds4_core_tune_find_entry(parsed[i].rule, parsed[i].format,
                                                      parsed[i].k, parsed[i].n, parsed[i].rows);
        if (existing >= 0) {
            g_core_tune_entries[existing] = parsed[i];
            merged++;
        } else if (g_core_tune_entry_count < DS4_CORE_TUNE_ENTRIES) {
            g_core_tune_entries[g_core_tune_entry_count++] = parsed[i];
            merged++;
        }
    }
    pthread_mutex_unlock(&g_core_tune_mu);
    free(parsed);
    return merged;
}

static void ds4_core_tune_cache_save(void) {
    char path[1024];
    ds4_core_tune_cache_path(path, sizeof(path));
    if (!path[0]) return;
    ds4_core_tune_cache_dir(path);
    char tmp[1088];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    char key[512];
    ds4_core_tune_machine_key(key, sizeof(key));
    fprintf(f, "# Measured on this machine by the engine at load; read back so no kernel choice is measured twice.\n");
    fprintf(f, "[gpu]\nname = %s\nkey = %s\n", g_metal_device_name, key);
    pthread_mutex_lock(&g_core_tune_mu);
    for (uint32_t i = 0; i < g_core_tune_entry_count; i++) {
        const ds4_core_tune_entry *entry = &g_core_tune_entries[i];
        fprintf(f, "\n[%s %s %llux%llu rows %llu]\n",
                g_core_tune_rule_names[entry->rule],
                ds4_core_mm_format_name((ds4_core_mm_format)entry->format),
                (unsigned long long)entry->k, (unsigned long long)entry->n,
                (unsigned long long)entry->rows);
        for (uint32_t v = DS4_CORE_TUNE_MM_RHS; v < DS4_CORE_TUNE_MM_VARIANT_COUNT; v++)
            if (entry->us[v] > 0.0)
                fprintf(f, "%s_us = %.3f\n", g_core_tune_mm_names[v], entry->us[v]);
        fprintf(f, "pick = %s\n", g_core_tune_mm_names[entry->variant]);
    }
    pthread_mutex_unlock(&g_core_tune_mu);
    if (fclose(f) == 0) rename(tmp, path);
    else unlink(tmp);
}

static uint16_t ds4_core_tune_f16_bits(float v) {
    __fp16 h = (__fp16)v;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static uint16_t ds4_core_tune_bf16_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void ds4_core_tune_fill_weights(uint32_t format, id<MTLBuffer> w, uint64_t k, uint64_t n) {
    const ds4_core_tune_format_info *info = &g_core_tune_formats[format];
    uint8_t *base = (uint8_t *)[w contents];
    const uint64_t row_bytes = k / info->block_values * info->block_bytes;
    const uint64_t bytes = row_bytes * n;
    memset(base, 0x11, (size_t)bytes);
    const float scale = 1.0f / sqrtf((float)k);
    if (format == DS4_CORE_MM_F32) {
        float *v = (float *)base;
        for (uint64_t i = 0; i < bytes / sizeof(float); i++)
            v[i] = scale * 0.05f * (float)((int)(i % 17u) - 8);
        return;
    }
    if (format == DS4_CORE_MM_F16 || format == DS4_CORE_MM_BF16) {
        uint16_t *v = (uint16_t *)base;
        for (uint64_t i = 0; i < bytes / sizeof(uint16_t); i++) {
            const float x = scale * 0.05f * (float)((int)(i % 13u) - 6);
            v[i] = format == DS4_CORE_MM_F16 ? ds4_core_tune_f16_bits(x) : ds4_core_tune_bf16_bits(x);
        }
        return;
    }
    for (uint64_t at = 0; at + info->block_bytes <= bytes; at += info->block_bytes) {
        if (info->scale_bytes == 1u) {
            base[at + info->scale_offset] = 120u;
            continue;
        }
        const uint16_t d = ds4_core_tune_f16_bits(scale * (0.02f + 0.01f * (float)(at % 8u)));
        memcpy(base + at + info->scale_offset, &d, sizeof(d));
        if (info->scale_bytes > 2u)
            memcpy(base + at + info->scale_offset + 2u, &d, sizeof(d));
    }
}

static int ds4_core_tune_mm_time(uint32_t format, uint64_t k, uint64_t n, uint64_t rows,
                                 uint64_t row_bytes, id<MTLBuffer> w, id<MTLBuffer> x,
                                 id<MTLBuffer> out, int variant, double *us) {
    double best = 0.0;
    const int held = g_core_mm_tune_variant;
    g_core_mm_tune_variant = variant;
    for (int pass = 0; pass < 3; pass++) {
        id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
        if (!cb) {
            g_core_mm_tune_variant = held;
            return 0;
        }
        const int encoded = ds4_core_mm_encode(cb, (ds4_core_mm_format)format,
                                               ds4_gpu_make_mm_args(k, n, rows, row_bytes), 1u,
                                               w, 0, x, 0, out, 0, NULL);
        [cb commit];
        ds4_gpu_note_commit(cb, "kernel tune");
        [cb waitUntilCompleted];
        if (!encoded || cb.status != MTLCommandBufferStatusCompleted) {
            g_core_mm_tune_variant = held;
            return 0;
        }
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (pass > 0 && ms > 0.0 && (best == 0.0 || ms < best)) best = ms;
    }
    g_core_mm_tune_variant = held;
    if (best <= 0.0) return 0;
    *us = best * 1000.0;
    return 1;
}

static void ds4_core_tune_us_said(char *out, size_t cap, double us) {
    if (us > 0.0) snprintf(out, cap, "%.1f us", us);
    else snprintf(out, cap, "n/a");
}

static void ds4_core_tune_mm_warmup(uint32_t format, uint64_t k, uint64_t n, uint64_t rows,
                                    uint64_t row_bytes, id<MTLBuffer> w) {
    const uint64_t x_bytes = rows * k * sizeof(float);
    const uint64_t out_bytes = rows * n * sizeof(float);
    id<MTLBuffer> x = [g_device newBufferWithLength:(NSUInteger)x_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                              options:MTLResourceStorageModeShared];
    if (!x || !out) return;
    memset([x contents], 0, (size_t)x_bytes);
    memset([out contents], 0, (size_t)out_bytes);
    const ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(k, n, rows, row_bytes);
    const int held = g_core_mm_tune_variant;
    g_core_mm_tune_variant = ds4_core_mm_staged_fits(&args, 0) ?
        DS4_CORE_TUNE_MM_STAGED : DS4_CORE_TUNE_MM_RHS;
    double gpu_ms = 0.0;
    for (int pass = 0; pass < 32 && gpu_ms < 80.0; pass++) {
        id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
        if (!cb) break;
        const int encoded = ds4_core_mm_encode(cb, (ds4_core_mm_format)format,
                                               args, 1u, w, 0, x, 0, out, 0, NULL);
        [cb commit];
        ds4_gpu_note_commit(cb, "kernel tune warmup");
        [cb waitUntilCompleted];
        if (!encoded || cb.status != MTLCommandBufferStatusCompleted) break;
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (ms > 0.0) gpu_ms += ms;
    }
    g_core_mm_tune_variant = held;
}

static void ds4_core_tune_mm_bucket(uint32_t format, uint64_t k, uint64_t n, uint64_t rows,
                                    uint64_t row_bytes, id<MTLBuffer> w) {
    g_core_tune_last_bucket_us = 0.0;
    const uint64_t x_bytes = rows * k * sizeof(float);
    const uint64_t out_bytes = rows * n * sizeof(float);
    id<MTLBuffer> x = [g_device newBufferWithLength:(NSUInteger)x_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [g_device newBufferWithLength:(NSUInteger)out_bytes
                                              options:MTLResourceStorageModeShared];
    if (!x || !out) return;
    memset([x contents], 0, (size_t)x_bytes);
    memset([out contents], 0, (size_t)out_bytes);
    const ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(k, n, rows, row_bytes);
    const bool staged_ok = ds4_core_mm_staged_fits(&args, 0);
    const bool tile_ok = (rows % 64u) == 0 && (k % 64u) == 0;
    int arms[3];
    uint32_t arm_count = 0;
    if (staged_ok) arms[arm_count++] = DS4_CORE_TUNE_MM_STAGED;
    if (tile_ok) arms[arm_count++] = DS4_CORE_TUNE_MM_TILE;
    arms[arm_count++] = DS4_CORE_TUNE_MM_RHS;
    if (arm_count < 2u) return;
    double us[DS4_CORE_TUNE_MM_VARIANT_COUNT];
    for (uint32_t v = 0; v < DS4_CORE_TUNE_MM_VARIANT_COUNT; v++) us[v] = -1.0;
    for (uint32_t a = 0; a < arm_count; a++)
        if (!ds4_core_tune_mm_time(format, k, n, rows, row_bytes, w, x, out, arms[a], &us[arms[a]]))
            return;
    double again = -1.0;
    if (!ds4_core_tune_mm_time(format, k, n, rows, row_bytes, w, x, out, arms[0], &again)) return;
    const double default_us = us[arms[0]] < again ? us[arms[0]] : again;
    const double spread = us[arms[0]] > again ? us[arms[0]] : again;
    double spent = 0.0;
    for (uint32_t a = 0; a < arm_count; a++) spent += us[arms[a]] * 3.0;
    g_core_tune_spent_us += spent + default_us;
    g_core_tune_last_bucket_us = spent + default_us;
    int pick = arms[0];
    if (spread <= default_us * (1.0 + DS4_CORE_TUNE_SELF_MARGIN)) {
        for (uint32_t a = 1; a < arm_count; a++)
            if (us[arms[a]] > 0.0 && us[arms[a]] <= default_us * DS4_CORE_TUNE_MARGIN) {
                pick = arms[a];
                break;
            }
    }
    pthread_mutex_lock(&g_core_tune_mu);
    if (g_core_tune_entry_count >= DS4_CORE_TUNE_ENTRIES) {
        pthread_mutex_unlock(&g_core_tune_mu);
        return;
    }
    ds4_core_tune_entry *entry = &g_core_tune_entries[g_core_tune_entry_count++];
    memset(entry, 0, sizeof(*entry));
    entry->rule = DS4_CORE_TUNE_RULE_MM_KERNEL;
    entry->format = format;
    entry->k = k;
    entry->n = n;
    entry->rows = rows;
    entry->variant = (uint32_t)pick;
    for (uint32_t v = 0; v < DS4_CORE_TUNE_MM_VARIANT_COUNT; v++) entry->us[v] = us[v];
    pthread_mutex_unlock(&g_core_tune_mu);
    char staged_said[24], tile_said[24], rhs_said[24];
    ds4_core_tune_us_said(staged_said, sizeof(staged_said), us[DS4_CORE_TUNE_MM_STAGED]);
    ds4_core_tune_us_said(tile_said, sizeof(tile_said), us[DS4_CORE_TUNE_MM_TILE]);
    ds4_core_tune_us_said(rhs_said, sizeof(rhs_said), us[DS4_CORE_TUNE_MM_RHS]);
    fprintf(stderr, "ds4: kernel tune: mm %s %llux%llu rows %llu: staged %s, tile %s, rhs %s -> %s\n",
            ds4_core_mm_format_name((ds4_core_mm_format)format),
            (unsigned long long)k, (unsigned long long)n, (unsigned long long)rows,
            staged_said, tile_said, rhs_said, g_core_tune_mm_names[entry->variant]);
}

static int ds4_core_tune_format_of_type(uint32_t weight_type) {
    if (weight_type == DS4_METAL_TENSOR_F16) return DS4_CORE_MM_F16;
    if (weight_type == DS4_METAL_TENSOR_BF16) return DS4_CORE_MM_BF16;
    if (weight_type == DS4_METAL_TENSOR_F32) return DS4_CORE_MM_F32;
    return ds4_core_mm_format_of_tensor(weight_type);
}

static int ds4_core_tune_shape_ready(const ds4_gpu_core_tune_shape *shape, uint32_t *format,
                                     uint64_t *row_bytes, uint64_t *weight_bytes) {
    const int fmt = ds4_core_tune_format_of_type(shape->weight_type);
    if (fmt < 0) return 0;
    const ds4_core_tune_format_info *info = &g_core_tune_formats[fmt];
    if (!info->block_values || !info->block_bytes) return 0;
    if ((shape->in_dim % 32u) != 0 || (shape->out_dim % 64u) != 0) return 0;
    if ((shape->in_dim % info->block_values) != 0) return 0;
    const uint64_t rb = shape->in_dim / info->block_values * info->block_bytes;
    if (rb > UINT32_MAX) return 0;
    const uint64_t wb = rb * shape->out_dim;
    if (wb > DS4_CORE_TUNE_BUDGET_BYTES) return 0;
    *format = (uint32_t)fmt;
    *row_bytes = rb;
    *weight_bytes = wb;
    return 1;
}

static int ds4_core_tune_bucket_eligible(uint64_t k, uint64_t n, uint64_t rows,
                                         uint64_t row_bytes, uint64_t weight_bytes) {
    const uint64_t x_bytes = rows * k * sizeof(float);
    const uint64_t out_bytes = rows * n * sizeof(float);
    if (weight_bytes + x_bytes + out_bytes > DS4_CORE_TUNE_BUDGET_BYTES) return 0;
    const ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(k, n, rows, row_bytes);
    const bool staged_ok = ds4_core_mm_staged_fits(&args, 0);
    const bool tile_ok = (rows % 64u) == 0 && (k % 64u) == 0;
    return (staged_ok || tile_ok) ? 1 : 0;
}

static uint32_t ds4_core_tune_missing_mm(const ds4_gpu_core_tune_shape *distinct, uint32_t count) {
    uint32_t missing = 0;
    pthread_mutex_lock(&g_core_tune_mu);
    if (g_core_tune_entry_count >= DS4_CORE_TUNE_ENTRIES) {
        pthread_mutex_unlock(&g_core_tune_mu);
        return 0;
    }
    for (uint32_t b = 0; b < DS4_CORE_TUNE_ROW_BUCKETS; b++) {
        const uint64_t rows = g_core_tune_rows[b];
        for (uint32_t i = 0; i < count; i++) {
            uint32_t format = 0;
            uint64_t row_bytes = 0, weight_bytes = 0;
            if (!ds4_core_tune_shape_ready(&distinct[i], &format, &row_bytes, &weight_bytes)) continue;
            if (!ds4_core_tune_bucket_eligible(distinct[i].in_dim, distinct[i].out_dim, rows,
                                               row_bytes, weight_bytes)) continue;
            if (ds4_core_tune_find_entry(DS4_CORE_TUNE_RULE_MM_KERNEL, format,
                                         distinct[i].in_dim, distinct[i].out_dim, rows) < 0)
                missing++;
        }
    }
    pthread_mutex_unlock(&g_core_tune_mu);
    return missing;
}

static void ds4_core_tune_measure_mm(const ds4_gpu_core_tune_shape *distinct, uint32_t count) {
    double est[DS4_CORE_TUNE_SHAPES];
    int said[DS4_CORE_TUNE_SHAPES];
    int warmed = 0;
    for (uint32_t i = 0; i < count; i++) {
        est[i] = 0.0;
        said[i] = 0;
    }
    for (uint32_t b = 0; b < DS4_CORE_TUNE_ROW_BUCKETS; b++) {
        const uint64_t rows = g_core_tune_rows[b];
        const uint64_t next_rows = b + 1u < DS4_CORE_TUNE_ROW_BUCKETS ?
                                   g_core_tune_rows[b + 1u] : rows;
        for (uint32_t i = 0; i < count; i++) {
            if (est[i] < 0.0) continue;
            uint32_t format = 0;
            uint64_t row_bytes = 0, weight_bytes = 0;
            if (!ds4_core_tune_shape_ready(&distinct[i], &format, &row_bytes, &weight_bytes)) continue;
            if (!ds4_core_tune_bucket_eligible(distinct[i].in_dim, distinct[i].out_dim, rows,
                                               row_bytes, weight_bytes)) continue;
            pthread_mutex_lock(&g_core_tune_mu);
            const bool full = g_core_tune_entry_count >= DS4_CORE_TUNE_ENTRIES;
            const bool have = ds4_core_tune_find_entry(DS4_CORE_TUNE_RULE_MM_KERNEL, format,
                                                       distinct[i].in_dim, distinct[i].out_dim, rows) >= 0;
            pthread_mutex_unlock(&g_core_tune_mu);
            if (full) return;
            if (have) continue;
            if (g_core_tune_spent_us >= DS4_CORE_TUNE_TIME_BUDGET_US ||
                (est[i] > 0.0 && g_core_tune_spent_us + est[i] > DS4_CORE_TUNE_TIME_BUDGET_US)) {
                if (!said[i]) {
                    fprintf(stderr,
                            "ds4: kernel tune: mm %s %llux%llu rows %llu skipped, the load's measuring budget is spent\n",
                            ds4_core_mm_format_name((ds4_core_mm_format)format),
                            (unsigned long long)distinct[i].in_dim,
                            (unsigned long long)distinct[i].out_dim, (unsigned long long)rows);
                    said[i] = 1;
                }
                continue;
            }
            @autoreleasepool {
                id<MTLBuffer> w = [g_device newBufferWithLength:(NSUInteger)weight_bytes
                                                        options:MTLResourceStorageModeShared];
                if (!w) continue;
                ds4_core_tune_fill_weights(format, w, distinct[i].in_dim, distinct[i].out_dim);
                if (!warmed) {
                    ds4_core_tune_mm_warmup(format, distinct[i].in_dim, distinct[i].out_dim, rows,
                                            row_bytes, w);
                    warmed = 1;
                }
                ds4_core_tune_mm_bucket(format, distinct[i].in_dim, distinct[i].out_dim, rows,
                                        row_bytes, w);
            }
            est[i] = g_core_tune_last_bucket_us > 0.0 ?
                     g_core_tune_last_bucket_us * (double)next_rows / (double)rows : -1.0;
        }
    }
}

static void ds4_core_tune_measure(const ds4_gpu_core_tune_shape *shapes, uint32_t count) {
    if (!shapes || count == 0) return;
    if (!g_initialized || !g_device || !ds4_gpu_mpp_available()) return;
    const char *force = getenv("DS4_CORE_MM_KERNEL");
    if (force && force[0]) {
        if (!g_core_tune_measured) {
            g_core_tune_measured = 1;
            fprintf(stderr, "ds4: kernel tune: DS4_CORE_MM_KERNEL=%s forces the dense matmul's kernel, nothing measured\n",
                    force);
        }
        return;
    }
    ds4_gpu_core_tune_shape distinct[DS4_CORE_TUNE_SHAPES];
    uint32_t distinct_count = 0;
    for (uint32_t i = 0; i < count && distinct_count < DS4_CORE_TUNE_SHAPES; i++) {
        int seen = 0;
        for (uint32_t j = 0; j < distinct_count && !seen; j++)
            seen = distinct[j].weight_type == shapes[i].weight_type &&
                   distinct[j].in_dim == shapes[i].in_dim &&
                   distinct[j].out_dim == shapes[i].out_dim;
        if (!seen) distinct[distinct_count++] = shapes[i];
    }
    char path[1024];
    ds4_core_tune_cache_path(path, sizeof(path));
    if (path[0]) ds4_core_tune_cache_dir(path);
    const int lock = path[0] ? ds4_core_tune_lock(path) : -1;
    const int cached = ds4_core_tune_cache_load();
    const uint32_t missing = ds4_core_tune_missing_mm(distinct, distinct_count);
    if (missing == 0) {
        if (cached > 0) {
            fprintf(stderr, "ds4: kernel tune: %d mm shapes read from ~/.jucee/kernel-tune.ini for this GPU and build\n",
                    cached);
        }
        g_core_tune_measured = 1;
        if (lock >= 0) close(lock);
        return;
    }
    if (cached > 0) {
        fprintf(stderr, "ds4: kernel tune: %d mm shapes read from ~/.jucee/kernel-tune.ini; measuring %u missing\n",
                cached, missing);
    }
    ds4_gpu_progress_begin("measuring the dense matmul's kernel on this GPU");
    g_core_tune_spent_us = 0.0;
    pthread_mutex_lock(&g_core_tune_mu);
    const uint32_t before = g_core_tune_entry_count;
    pthread_mutex_unlock(&g_core_tune_mu);
    ds4_core_tune_measure_mm(distinct, distinct_count);
    pthread_mutex_lock(&g_core_tune_mu);
    const uint32_t after = g_core_tune_entry_count;
    pthread_mutex_unlock(&g_core_tune_mu);
    if (after > before) ds4_core_tune_cache_save();
    ds4_gpu_progress_done();
    g_core_tune_measured = 1;
    if (lock >= 0) close(lock);
}

void ds4_gpu_core_tune_measure(const ds4_gpu_core_tune_shape *shapes, uint32_t count) {
    if (!g_initialized && !ds4_gpu_init()) return;
    ds4_core_tune_measure(shapes, count);
}
