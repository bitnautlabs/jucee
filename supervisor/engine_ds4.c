#include "engine.h"
#include "gguf.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char engine_name[] = "ds4";
const char engine_server_program[] = "jucee-engine";
const char engine_worker_program[] = "ds4";

int engine_child_environment(const char **names, const char **values, int cap) {
    static const char *const n[] = { "DS4_QWEN35_KV_REUSE", "DS4_DSPARK_STATS" };
    int k = 0;
    for (int i = 0; i < 2 && k < cap; i++, k++) { names[k] = n[i]; values[k] = "1"; }
    return k;
}

typedef enum { TAKES_VALUE, TAKES_FILE, TAKES_SWITCH, TAKES_WORDS } flag_shape;

typedef struct {
    const char *key;
    const char *flag;
    flag_shape shape;
} engine_flag;

static const engine_flag g_model_flags[] = {
    { "vision",                      "--vision",                      TAKES_FILE },
    { "spec_prefill",                "--spec-prefill",                TAKES_SWITCH },
    { "spec_prefill_model",          "--spec-prefill-model",          TAKES_FILE },
    { "spec_prefill_draft_ctx",      "--spec-prefill-draft-ctx",      TAKES_VALUE },
    { "spec_prefill_min_bytes",      "--spec-prefill-min-bytes",      TAKES_VALUE },
    { "mtp",                         "--mtp",                         TAKES_SWITCH },
    { "mtp_model",                   "--mtp-model",                   TAKES_FILE },
    { "mtp_draft",                   "--mtp-draft",                   TAKES_VALUE },
    { "dspark",                      "--dspark",                      TAKES_SWITCH },
    { "dflash",                      "--dflash",                      TAKES_SWITCH },
    { "prefill_chunk",               "--prefill-chunk",               TAKES_VALUE },
    { "batched_session",             "--batched-session",             TAKES_VALUE },
    { "batch_plain_from",            "--batch-plain-from",            TAKES_VALUE },
    { "max_tokens",                  "--tokens",                      TAKES_VALUE },
    { "threads",                     "--threads",                     TAKES_VALUE },
    { "warm_weights",                "--warm-weights",                TAKES_SWITCH },
    { "ssd_streaming",               "--ssd-streaming",               TAKES_SWITCH },
    { "ssd_streaming_cache_experts", "--ssd-streaming-cache-experts", TAKES_VALUE },
    { "ssd_streaming_full_layers",   "--ssd-streaming-full-layers",   TAKES_VALUE },
    { "extra_args",                  NULL,                            TAKES_WORDS },
};

static const engine_flag g_machine_flags[] = {
    { "kv_mem_cache",                       "--kv-mem-cache",                       TAKES_VALUE },
    { "batched_session",                    "--batched-session",                    TAKES_VALUE },
    { "max_tokens",                         "--tokens",                             TAKES_VALUE },
    { "kv_disk_dir",                        "--kv-disk-dir",                        TAKES_VALUE },
    { "kv_disk_space_mb",                   "--kv-disk-space-mb",                   TAKES_VALUE },
    { "kv_cache_min_tokens",                "--kv-cache-min-tokens",                TAKES_VALUE },
    { "kv_cache_cold_max_tokens",           "--kv-cache-cold-max-tokens",           TAKES_VALUE },
    { "kv_cache_continued_interval_tokens", "--kv-cache-continued-interval-tokens", TAKES_VALUE },
    { "kv_cache_boundary_trim_tokens",      "--kv-cache-boundary-trim-tokens",      TAKES_VALUE },
    { "kv_cache_boundary_align_tokens",     "--kv-cache-boundary-align-tokens",     TAKES_VALUE },
    { "kv_cache_reject_different_quant",    "--kv-cache-reject-different-quant",    TAKES_SWITCH },
};

#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))

static bool is_tensor_worker(const engine_launch *l) {
    return l->tensor && strcmp(l->role, "worker") == 0;
}

static bool runs_worker_program(const engine_launch *l) {
    return strcmp(l->role, "worker") == 0 && (l->tensor || l->beside);
}

bool engine_uses_worker_program(const engine_launch *l) {
    return runs_worker_program(l);
}

static bool is_zero(const char *v) {
    const char *p = v;
    bool digit = false;
    for (; *p == '0' || *p == '.'; p++) digit |= *p == '0';
    while (*p && strchr("KMGTkmgtIiBb", *p)) p++;
    return digit && !*p;
}

static const char *batched_sessions_value(const engine_launch *l, const char *v, char *out, size_t cap) {
    const int asked = atoi(v);
    if (l->sessions_cap <= 0 || asked <= l->sessions_cap) return v;
    snprintf(out, cap, "%d", l->sessions_cap);
    if (!l->quiet)
        log_line("launch: batched sessions capped to %d (requested %d, limited by cluster memory)",
                 l->sessions_cap, asked);
    return out;
}

static bool machine_passes(const engine_launch *l, const char *key) {
    const char *v = l->machine_value(l->machine_ctx, key);
    if (!v || !v[0]) return false;
    if ((strcmp(key, "kv_mem_cache") == 0 || strcmp(key, "batched_session") == 0 ||
         strcmp(key, "max_tokens") == 0 || strcmp(key, "kv_disk_space_mb") == 0 ||
         strcmp(key, "kv_cache_min_tokens") == 0)
        && is_zero(v))
        return false;
    return true;
}

typedef struct {
    const char *key;
    const char *env[5];
} engine_env_switch;

static const char g_hy4_attn_split_env[] = "DS4_HY4_TP_ATTN_SPLIT";
static const char g_hy4_kv_f32_env[] = "DS4_HY4_KV_F32";
static const engine_env_switch g_model_env[] = {
    { "tp_kda_split",     { "DS4_GLM_TP_KDA_SPLIT", NULL } },
    { "tp_dense_split",   { "DS4_GLM_TP_DENSE_SPLIT", NULL } },
    { "tp_vocab_split",   { "DS4_GLM_TP_VOCAB_SPLIT", "DS4_QWEN4_TP_VOCAB_SPLIT",
                            "DS4_MUSE_TP_VOCAB_SPLIT", "DS4_ERGO_TP_VOCAB_SPLIT",
                            "DS4_M5_TP_VOCAB_SPLIT" } },
    { "tp_attn_split",    { "DS4_QWEN4_TP_ATTN_SPLIT", "DS4_MUSE_TP_ATTN_SPLIT",
                            g_hy4_attn_split_env, "DS4_ERGO_TP_ATTN_SPLIT",
                            "DS4_M5_TP_ATTN_SPLIT" } },
    { "hy4_kv_f32",       { g_hy4_kv_f32_env, NULL } },
    { "tp_shared_split",  { "DS4_QWEN4_TP_SHARED_SPLIT", NULL } },
    { "tp_delta_split",   { "DS4_QWEN4_TP_DELTA_SPLIT", NULL } },
    { "tp_row_split",     { "DS4_QWEN4_TP_ROW_SPLIT", NULL } },
    { "tp_reduced_merge", { "DS4_V4_TP_REDUCED_MERGE", NULL } },
};

const char engine_follow_setting[] = "tp_follow";
static const char *const g_follow_env[] = { "DS4_TP_PREFILL_FOLLOW", "DS4_TP_DECODE_FOLLOW" };
const char engine_decode_leader_setting[] = "tp_decode_leader";
static const char *const g_decode_leader_env[] = { "DS4_TP_DECODE_LEADER", "DS4_TP_PREFILL_DROP" };
const char engine_rows_home_setting[] = "tp_rows_home";
static const char *const g_rows_home_env[] = { "DS4_TP_PREFILL_ROWS_HOME" };
static const char *const g_batch_log_env[] = { "DS4_SERVER_BATCH_LOG", "DS4_METAL_SESSION_BATCH_LOG" };

static bool engine_env_named(const char *w, size_t len, const char *name) {
    return strlen(name) == len && !strncmp(w, name, len);
}

bool engine_setting_on(const char *v) {
    return v && (!strcmp(v, "on") || !strcmp(v, "true") || !strcmp(v, "1"));
}

static const char *disk_table_cache_value(const engine_launch *l) {
    const char *v = l->ngram_tables && l->ngram_tables[0] ? l->ngram_tables
                  : l->model_value(l->model_ctx, "ngram_tables");
    if (!v) return NULL;
    if (!strcmp(v, "ram")) return "1";
    if (!strcmp(v, "ssd")) return "touched";
    return NULL;
}

bool engine_takes_setting(const char *key) {
    if (strcmp(key, "ngram_tables") == 0) return true;
    for (int i = 0; i < COUNT(g_model_flags); i++)
        if (g_model_flags[i].flag && strcmp(g_model_flags[i].key, key) == 0) return true;
    for (int i = 0; i < COUNT(g_model_env); i++)
        if (strcmp(g_model_env[i].key, key) == 0) return true;
    if (strcmp(key, engine_follow_setting) == 0) return true;
    if (strcmp(key, engine_decode_leader_setting) == 0) return true;
    if (strcmp(key, engine_rows_home_setting) == 0) return true;
    return strcmp(key, "extra_env") == 0;
}

static bool engine_env_word_ok(const char *w, size_t eq) {
    if (eq < 5 || strncmp(w, "DS4_", 4) != 0) return false;
    for (size_t i = 4; i < eq; i++) {
        const char c = w[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
    }
    return true;
}

static size_t engine_extra_env_word(const char **next, bool hy4, size_t cap, const char **word, const char **eq) {
    const char *p = *next;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        const char *w = p;
        while (*p && *p != ' ' && *p != '\t') p++;
        const size_t len = (size_t)(p - w);
        const char *split = len ? memchr(w, '=', len) : NULL;
        if (!split || len + 1 > cap || !engine_env_word_ok(w, (size_t)(split - w)) ||
            engine_env_named(w, (size_t)(split - w), "DS4_RESTORE_DIAG_RUN_ID") ||
            engine_env_named(w, (size_t)(split - w), "DS4_RESTORE_DIAG_DIR") ||
            engine_env_named(w, (size_t)(split - w), "DS4_RESTORE_DIAG_PARENT_PID") ||
            (hy4 && (engine_env_named(w, (size_t)(split - w), g_hy4_attn_split_env) ||
                     engine_env_named(w, (size_t)(split - w), g_hy4_kv_f32_env)))) continue;
        *word = w;
        *eq = split;
        *next = p;
        return len;
    }
    *next = p;
    return 0;
}

bool engine_hy4_per_row_experts(const char *extra) {
    const char *name = "DS4_HY4_MOE_PER_ROW";
    const char *p = extra ? extra : "";
    size_t left = ENGINE_LAUNCH_ENV_BYTES;
    for (int n = 2; n < ENGINE_LAUNCH_ENV_CAP; n++) {
        const char *w, *eq;
        const size_t len = engine_extra_env_word(&p, true, left, &w, &eq);
        if (!len) break;
        if (engine_env_named(w, (size_t)(eq - w), name))
            return eq + 1 < p && !(eq + 2 == p && eq[1] == '0');
        left -= len + 1;
    }
    const char *value = getenv(name);
    return value && value[0] && strcmp(value, "0") != 0;
}

int engine_launch_environment(const engine_launch *l, char *buf, size_t buf_cap,
                              const char **names, const char **values, int cap) {
    int n = 0;
    size_t used = 0;
    if (!l || !l->model_value || l->restore_check) return 0;
    const bool hy4 = gguf_arch_is_hy4(l->arch);
    if (hy4 && cap > 0) {
        names[n] = g_hy4_attn_split_env;
        values[n++] = engine_setting_on(l->model_value(l->model_ctx, "tp_attn_split")) ? "1" : "0";
    }
    if (hy4 && n < cap) {
        names[n] = g_hy4_kv_f32_env;
        values[n++] = engine_setting_on(l->model_value(l->model_ctx, "hy4_kv_f32")) ? "1" : "0";
    }
    const char *extra = l->model_value(l->model_ctx, "extra_env");
    for (const char *p = extra ? extra : ""; *p && n < cap; ) {
        const char *w, *eq;
        const size_t len = engine_extra_env_word(&p, hy4, buf_cap - used, &w, &eq);
        if (!len) break;
        memcpy(buf + used, w, len);
        buf[used + (size_t)(eq - w)] = '\0';
        buf[used + len] = '\0';
        names[n] = buf + used;
        values[n++] = buf + used + (size_t)(eq - w) + 1;
        used += len + 1;
    }
    for (int i = 0; i < COUNT(g_model_env); i++) {
        const char *v = l->model_value(l->model_ctx, g_model_env[i].key);
        const char *to = !v ? NULL
            : (!strcmp(v, "on") || !strcmp(v, "true") || !strcmp(v, "1")) ? "1"
            : (!strcmp(v, "off") || !strcmp(v, "false") || !strcmp(v, "0")) ? "0" : NULL;
        if (!to) continue;
        for (int k = 0; k < 5 && g_model_env[i].env[k] && n < cap; k++) {
            if (hy4 && (g_model_env[i].env[k] == g_hy4_attn_split_env ||
                        g_model_env[i].env[k] == g_hy4_kv_f32_env)) continue;
            names[n] = g_model_env[i].env[k];
            values[n++] = to;
        }
    }
    for (int k = 0; l->tensor && l->tp_follow && k < COUNT(g_follow_env) && n < cap; k++) {
        bool named = false;
        for (int i = 0; i < n; i++) named |= strcmp(names[i], g_follow_env[k]) == 0;
        if (named) continue;
        names[n] = g_follow_env[k];
        values[n++] = "1";
    }
    for (int k = 0; l->tensor && l->tp_decode_leader && k < COUNT(g_decode_leader_env) && n < cap; k++) {
        bool named = false;
        for (int i = 0; i < n; i++) named |= strcmp(names[i], g_decode_leader_env[k]) == 0;
        if (named) continue;
        names[n] = g_decode_leader_env[k];
        values[n++] = "1";
    }
    for (int k = 0; l->tensor && l->tp_rows_home && k < COUNT(g_rows_home_env) && n < cap; k++) {
        bool named = false;
        for (int i = 0; i < n; i++) named |= strcmp(names[i], g_rows_home_env[k]) == 0;
        if (named) continue;
        names[n] = g_rows_home_env[k];
        values[n++] = "1";
    }
    if (l->tensor && l->tp_tcp_fallback && n < cap) {
        bool named = false;
        for (int i = 0; i < n; i++) named |= strcmp(names[i], "DS4_TP_TCP_FALLBACK") == 0;
        if (!named) {
            names[n] = "DS4_TP_TCP_FALLBACK";
            values[n++] = "1";
        }
    }
    const char *tables = disk_table_cache_value(l);
    bool named = false;
    for (int i = 0; i < n; i++) named |= strcmp(names[i], "DS4_DISK_TABLE_CACHE") == 0;
    if (tables && !named && n < cap) {
        names[n] = "DS4_DISK_TABLE_CACHE";
        values[n++] = tables;
    }
    for (int k = 0; l->batch_log && !runs_worker_program(l) && k < COUNT(g_batch_log_env) && n < cap; k++) {
        bool given = false;
        for (int i = 0; i < n; i++) given |= strcmp(names[i], g_batch_log_env[k]) == 0;
        if (given) continue;
        names[n] = g_batch_log_env[k];
        values[n++] = strcmp(g_batch_log_env[k], "DS4_SERVER_BATCH_LOG") == 0 ? "2" : "1";
    }
    return n;
}

bool engine_batch_log_quiet(const engine_launch *l) {
    if (!l || !l->batch_log || runs_worker_program(l) || !l->model_value) return false;
    const char *extra = l->model_value(l->model_ctx, "extra_env");
    for (int k = 0; extra && k < COUNT(g_batch_log_env); k++) {
        const size_t len = strlen(g_batch_log_env[k]);
        for (const char *p = strstr(extra, g_batch_log_env[k]); p; p = strstr(p + 1, g_batch_log_env[k]))
            if ((p == extra || p[-1] == ' ' || p[-1] == '\t') && p[len] == '=') return false;
    }
    return true;
}

static bool switched_on(const char *v) {
    return v[0] && strcmp(v, "false") != 0 && strcmp(v, "null") != 0 && strcmp(v, "0") != 0;
}

bool engine_names_dspark_file(const char *path) {
    const char *self = strrchr(path, '/');
    self = self ? self + 1 : path;
    return strstr(self, "DSpark-support") != NULL || strstr(self, "Ergo-DSpark") != NULL ||
           strstr(self, "ergo-dspark") != NULL || strncmp(self, "dspark-", 7) == 0;
}

static bool file_tagged(const char *path, const char *tag) {
    const char *self = strrchr(path, '/');
    return strstr(self ? self + 1 : path, tag) != NULL;
}

const char *engine_dflash_tag(const char *arch) {
    return gguf_arch_is_hy4(arch) || strcmp(arch, "glm5-next") == 0 ||
           strcmp(arch, "deepseek41") == 0 ? "DFly2" : "DFlash2";
}

bool engine_names_dflash_file(const char *path) {
    return file_tagged(path, "DFlash2") || file_tagged(path, "DFly2");
}

bool engine_dflash_file_fits(const char *path, const char *arch) {
    if (strcmp(arch, "glm5-next") == 0)
        return file_tagged(path, "DFly2") && file_tagged(path, "GLM-5.3-Flash");
    if (strcmp(arch, "deepseek41") == 0)
        return file_tagged(path, "DFly2") && file_tagged(path, "DeepSeek-V4.1-Flash");
    if (gguf_arch_is_hy4(arch))
        return file_tagged(path, "DFly2") && !file_tagged(path, "GLM-5.3-Flash") &&
               !file_tagged(path, "DeepSeek-V4.1-Flash");
    return file_tagged(path, engine_dflash_tag(arch));
}

static const char *drafter_switch_of(const char *mtp_model) {
    return engine_names_dflash_file(mtp_model) ? "dflash"
         : engine_names_dspark_file(mtp_model) ? "dspark" : "mtp";
}

static bool is_v41_stage(const engine_launch *l) {
    return l->role[0] && !l->tensor && strcmp(l->arch, "deepseek41") == 0;
}

bool engine_streams(const engine_launch *l) {
    return !l->restore_check && !is_v41_stage(l) &&
        (l->stream_set ? l->stream : engine_setting_on(l->model_value(l->model_ctx, "ssd_streaming")));
}

bool engine_streams_from_ssd(const engine_launch *l) {
    return engine_streams(l);
}

bool engine_streamed_drafters(const engine_launch *l) {
    static const char key[] = "DS4_STREAMED_DRAFTERS=";
    bool on = false, given = false;
    for (const char *p = l->model_value(l->model_ctx, "extra_env"); *p; ) {
        p += strspn(p, " \t");
        const size_t len = strcspn(p, " \t");
        if (len >= sizeof(key) - 1 && strncmp(p, key, sizeof(key) - 1) == 0) {
            on = len == sizeof(key) && p[sizeof(key) - 1] == '1';
            given = true;
        }
        p += len;
    }
    if (given) return on;
    const char *arch = l->arch ? l->arch : "";
    return !strcmp(arch, "muse-spark") ||
           !strcmp(arch, "glm-dsa") || !strcmp(arch, "ergo");
}

static const char *streamed_external_switch(const engine_launch *l) {
    if (!engine_streamed_drafters(l)) return "";
    const char *key;
    if (!strcmp(l->arch, "deepseek4") || !strcmp(l->arch, "ergo")) key = "dspark";
    else if (!strcmp(l->arch, "deepseek41") || !strcmp(l->arch, "glm5-next") ||
             !strcmp(l->arch, "muse-spark") || (!l->role[0] && !strcmp(l->arch, "glm-dsa"))) key = "dflash";
    else return "";
    return switched_on(l->model_value(l->model_ctx, key)) ? key : "";
}

static bool streamed_tensor_without_drafter(const engine_launch *l) {
    return is_tensor_worker(l) && engine_streams(l) &&
        (!strcmp(l->arch, "glm5-next") || !strcmp(l->arch, "deepseek4") ||
         !strcmp(l->arch, "muse-spark") || !strcmp(l->arch, "ergo"));
}

static const char *drafter_off(const engine_launch *l, const char *path) {
    const char *drafter = drafter_switch_of(path);
    const char *toggle = l->model_value(l->model_ctx, drafter);
    return toggle[0] && !switched_on(toggle) ? drafter : NULL;
}

static bool drafter_file_role(const engine_launch *l) {
    if (!l->role[0]) return true;
    if (strcmp(l->role, "helper") == 0 || strcmp(l->arch, "glm-dsa") == 0) return false;
    const bool head = strstr(l->layers, "output") != NULL;
    const bool v4_stage = !l->tensor && strcmp(l->arch, "deepseek4") == 0;
    const bool ergo_stage = !l->tensor && strcmp(l->arch, "ergo") == 0;
    const bool head_only_stage = is_v41_stage(l) || v4_stage;
    if (head_only_stage && !head) return false;
    if (is_tensor_worker(l) && (strcmp(l->arch, "deepseek41") == 0 || strcmp(l->arch, "ergo") == 0)) return false;
    if (streamed_tensor_without_drafter(l)) return false;
    return l->tensor || strcmp(l->role, "coordinator") == 0 ||
           switched_on(l->model_value(l->model_ctx, "dflash")) ||
           ((v4_stage || ergo_stage) && switched_on(l->model_value(l->model_ctx, "dspark")));
}

static bool drafter_file_switch_on(const engine_launch *l, const char *drafter) {
    const char *sw = l->model_value(l->model_ctx, drafter);
    return !sw[0] || switched_on(sw);
}

static bool scores_here(const engine_launch *l) {
    return !l->role[0] || strcmp(l->role, "coordinator") == 0;
}

static bool vision_file_role(const engine_launch *l) {
    if (!l->role[0]) return true;
    if (strcmp(l->role, "helper") == 0) return false;
    const bool from_layer0 = !l->layers[0] || strncmp(l->layers, "0:", 2) == 0;
    if (gguf_arch_is_hy4(l->arch))
        return l->tensor || from_layer0;
    if (!scores_here(l) && engine_streams(l)) return false;
    if (l->tensor) return true;
    if (strcmp(l->arch, "qwen4exp") == 0 || strcmp(l->arch, "muse-spark") == 0 ||
        strcmp(l->arch, "deepseek41") == 0 || strcmp(l->arch, "deepseek4") == 0 ||
        strcmp(l->arch, "glm5-next") == 0)
        return strcmp(l->role, "coordinator") == 0 && from_layer0;
    return true;
}

unsigned engine_companion_files(const engine_launch *l, const char *drafter) {
    unsigned files = vision_file_role(l) ? ENGINE_COMPANION_VISION : 0;
    if (drafter[0] && drafter_file_role(l)) {
        const bool ok = engine_streams(l)
            ? streamed_external_switch(l)[0] != '\0'
            : drafter_file_switch_on(l, drafter_switch_of(drafter));
        if (ok) files |= ENGINE_COMPANION_DRAFTER;
    }
    if (scores_here(l) && switched_on(l->model_value(l->model_ctx, "spec_prefill")))
        files |= ENGINE_COMPANION_PREFILL;
    return files;
}

bool engine_opens_companion(unsigned files, const char *key) {
    if (strcmp(key, "vision") == 0) return (files & ENGINE_COMPANION_VISION) != 0;
    if (strcmp(key, "mtp_model") == 0) return (files & ENGINE_COMPANION_DRAFTER) != 0;
    if (strcmp(key, "spec_prefill_model") == 0) return (files & ENGINE_COMPANION_PREFILL) != 0;
    return true;
}

bool engine_uses_companion(const engine_launch *l, const char *key, const char *path) {
    return engine_opens_companion(engine_companion_files(l, strcmp(key, "mtp_model") == 0 ? path : ""), key);
}

static bool helper_serve_arg(const engine_launch *l, char *out, size_t cap) {
    unsigned start = 0, end = 0;
    char host[128] = "";
    int port = 0;
    if (sscanf(l->layers, "%u:%u", &start, &end) != 2 || start > end ||
        sscanf(l->listen, "%127s %d", host, &port) != 2 || port <= 0)
        return false;
    if (start > 0u) snprintf(out, cap, "%s:%d:%u:%u", host, port, start, end + 1u);
    else snprintf(out, cap, "%s:%d:%u", host, port, end + 1u);
    return true;
}

static void add_placement(argv_list *v, const engine_launch *l, bool streamed) {
    char serve[192];
    if (strcmp(l->role, "helper") == 0) {
        if (helper_serve_arg(l, serve, sizeof(serve))) argv_add_pair(v, "--co-prefill-serve", serve);
    } else {
        if (l->role[0]) argv_add_pair(v, "--role", l->role);
        if (l->layers[0]) argv_add_pair(v, "--layers", l->layers);
        if (l->listen[0] && !is_tensor_worker(l)) argv_add_host_port(v, "--listen", l->listen);
        if (l->coordinator[0]) argv_add_host_port(v, "--coordinator", l->coordinator);
    }
    if (l->helper && l->helper[0]) {
        char list[2048];
        snprintf(list, sizeof(list), "%s", l->helper);
        char *save = NULL;
        for (char *item = strtok_r(list, ";", &save); item; item = strtok_r(NULL, ";", &save))
            if (item[0]) argv_add_pair(v, "--co-prefill", item);
    }
    if (l->transport[0]) argv_add_pair(v, "--transport", l->transport);
    if (l->tensor) {
        argv_add(v, "--tensor-parallel");
        if (strcmp(l->role, "coordinator") == 0 && l->tp_workers[0])
            argv_add_pair(v, "--tp-workers", l->tp_workers);
        if (is_tensor_worker(l) && l->tp_rank && l->tp_rank[0]) {
            argv_add_pair(v, "--tp-workers", l->tp_workers[0] ? l->tp_workers : "2");
            argv_add_pair(v, "--tp-rank", l->tp_rank);
        }
        if (l->tp_shares && l->tp_shares[0]) argv_add_pair(v, "--tp-expert-shares", l->tp_shares);
        if (l->tp_windows && l->tp_windows[0]) argv_add_pair(v, "--tp-expert-windows", l->tp_windows);
        if (l->tp_engram_mask && l->tp_engram_mask[0]) argv_add_pair(v, "--tp-engram-local-mask", l->tp_engram_mask);
        if (l->tp_dense && l->tp_dense[0]) argv_add_pair(v, "--tp-dense-shares", l->tp_dense);
        if (l->tp_pf && l->tp_pf[0]) argv_add_pair(v, "--tp-prefill-expert-shares", l->tp_pf);
        if (l->tp_pf_dense && l->tp_pf_dense[0]) argv_add_pair(v, "--tp-prefill-dense-shares", l->tp_pf_dense);
        if (l->tp_pf_rows && l->tp_pf_rows[0]) argv_add_pair(v, "--tp-prefill-rows-shares", l->tp_pf_rows);
    }
    if (streamed) argv_add(v, "--ssd-streaming");
    if (l->memory_ceiling_bytes) {
        char cap[32];
        const uint64_t units = streamed ? l->memory_ceiling_bytes : l->memory_ceiling_bytes / (1024ull * 1024ull);
        snprintf(cap, sizeof(cap), "%llu", (unsigned long long)units);
        argv_add_pair(v, streamed ? "--memory-ceiling-bytes" : "--memory-ceiling-mb", cap);
    }
    if (scores_here(l) && !runs_worker_program(l) && !l->restore_check && l->kv_memory_ceiling_bytes) {
        const uint64_t units = streamed
            ? l->kv_memory_ceiling_bytes
            : l->kv_memory_ceiling_bytes / (1024ull * 1024ull);
        if (units) {
            char cap[32];
            snprintf(cap, sizeof(cap), "%llu", (unsigned long long)units);
            argv_add_pair(v, streamed ? "--kv-mem-ceiling-bytes" : "--kv-mem-ceiling-mb", cap);
        }
    } else if (!l->restore_check && l->kv_memory_ceiling_bytes &&
               l->kv_memory_ceiling_bytes > l->memory_ceiling_bytes) {
        const uint64_t units = streamed
            ? l->kv_memory_ceiling_bytes
            : l->kv_memory_ceiling_bytes / (1024ull * 1024ull);
        if (units) {
            char cap[32];
            snprintf(cap, sizeof(cap), "%llu", (unsigned long long)units);
            argv_add_pair(v, streamed ? "--ram-ceiling-bytes" : "--ram-ceiling-mb", cap);
        }
    }
}

void engine_command_line(argv_list *cmd, engine_launch *l) {
    l->vision = false;
    l->vision_why[0] = '\0';
    const bool cli_worker = runs_worker_program(l);
    const bool streamed = engine_streams(l);
    argv_add_pair(cmd, "--model", l->model_path);
    argv_add_pair(cmd, "--ctx", l->ctx);
    if (!cli_worker) argv_add_pair(cmd, "--port", l->port);
    add_placement(cmd, l, streamed);

    if (l->restore_check) {
        argv_add(cmd, "--dflash");
        argv_add_pair(cmd, "--mtp-model", l->restore_draft);
        if (!cli_worker && strcmp(l->role, "coordinator") == 0) {
            argv_add_pair(cmd, "--mtp-draft", "4");
            argv_add(cmd, "--mtp-exact-sampling");
            argv_add_pair(cmd, "--kv-disk-dir", l->restore_cache);
            argv_add_pair(cmd, "--kv-disk-space-mb", "2048");
            argv_add_pair(cmd, "--kv-cache-min-tokens", "2048");
            argv_add_pair(cmd, "--kv-cache-cold-max-tokens", "2048");
            argv_add_pair(cmd, "--kv-cache-continued-interval-tokens", "4096");
            argv_add_pair(cmd, "--kv-cache-boundary-trim-tokens", "0");
            argv_add_pair(cmd, "--kv-cache-boundary-align-tokens", "2048");
            argv_add(cmd, "--kv-cache-reject-different-quant");
        }
        return;
    }
    if (streamed) {
        char sessions[16];
        snprintf(sessions, sizeof(sessions), "%d", l->sessions_asked > 0 ? l->sessions_asked : 1);
        argv_add_pair(cmd, "--batched-session", sessions);
    }
    const bool scoring_here = scores_here(l);
    const bool hy4_arch = gguf_arch_is_hy4(l->arch);
    const bool embedded_mtp = (strcmp(l->arch, "glm5-next") == 0 || strcmp(l->arch, "glm-dsa") == 0 ||
                               strcmp(l->arch, "mistral5") == 0) &&
        (!l->role[0] || l->tensor);
    const char *external_drafter = streamed ? streamed_external_switch(l) : "";
    const bool use_embedded_mtp = embedded_mtp && !external_drafter[0];
    const bool tensor_worker = l->tensor && !scoring_here;
    const bool streamed_target_only_worker = streamed_tensor_without_drafter(l);
    const bool one_session_only = !streamed && l->role[0] && !l->tensor && strcmp(l->role, "worker") == 0;
    const char *one_session_why = "a pipeline's stage makes a session for each of its coordinator's";
    const bool v41_stage = is_v41_stage(l);
    const bool dspark_stage = l->role[0] && !l->tensor &&
        (strcmp(l->arch, "deepseek4") == 0 || strcmp(l->arch, "ergo") == 0);
    const bool spec_prefill_on = switched_on(l->model_value(l->model_ctx, "spec_prefill"));
    bool skipped_speculative = false;
    bool full_glm_strip = false;
    bool drafter_on = false;
    for (int k = 0; k < COUNT(g_model_flags); k++) {
        const engine_flag *f = &g_model_flags[k];
        if (f->shape == TAKES_FILE) {
            const char *path = l->model_value(l->model_ctx, f->key);
            if (!path[0]) continue;
            if (engine_uses_companion(l, f->key, path)) {
                argv_add_pair(cmd, f->flag, path);
                if (strcmp(f->key, "vision") == 0) l->vision = true;
            } else if (strcmp(f->key, "vision") == 0) {
                if (hy4_arch && strcmp(l->role, "helper") == 0) {
                    snprintf(l->vision_why, sizeof(l->vision_why),
                             "This machine helps read the prompt's first part. "
                             "The machine that starts the run reads the images.");
                } else {
                    snprintf(l->vision_why, sizeof(l->vision_why), "%s",
                             scoring_here ? "This machine starts the model at a later part, so the run takes no images."
                             : "This machine holds a later part of the model, so the run takes no images. "
                               "The machine that starts the run reads them.");
                }
                if (!l->quiet) log_line("launch: skipping --vision: %s", l->vision_why);
            } else if (scoring_here && strcmp(f->key, "mtp_model") == 0) {
                const char *drafter = drafter_off(l, path);
                if (!l->quiet && streamed && !external_drafter[0])
                    log_line("launch: skipping --mtp-model: incompatible with SSD streaming");
                else if (!l->quiet && drafter)
                    log_line("launch: skipping --mtp-model: %s is turned off for this model",
                             strcmp(drafter, "dflash") == 0 ? "DFlash" :
                             strcmp(drafter, "dspark") == 0 ? "DSpark" : "MTP");
            } else if (!scoring_here) {
                skipped_speculative = true;
            }
            continue;
        }
        if (strcmp(l->role, "helper") == 0 &&
            (strncmp(f->key, "mtp", 3) == 0 || strcmp(f->key, "dspark") == 0 || strcmp(f->key, "dflash") == 0 ||
             strncmp(f->key, "spec_prefill", 12) == 0)) {
            skipped_speculative = true;
            continue;
        }
        const bool dflash_travels = strcmp(f->key, "dflash") == 0;
        if (streamed && (dflash_travels || strcmp(f->key, "dspark") == 0) &&
            strcmp(f->key, external_drafter) != 0) continue;
        if (streamed && ((strcmp(f->key, "mtp") == 0 && !use_embedded_mtp) ||
                         (strcmp(f->key, "mtp_draft") == 0 && !use_embedded_mtp && !external_drafter[0])))
            continue;
        const bool mtp_travels = strcmp(f->key, "mtp") == 0 &&
                                 (strcmp(l->arch, "qwen4exp") == 0 ||
                                  strcmp(l->arch, "glm5-next") == 0 ||
                                  strcmp(l->arch, "mistral5") == 0);
        const bool dspark_travels = dspark_stage && strcmp(f->key, "dspark") == 0;
        if (l->role[0] && strcmp(l->arch, "glm-dsa") == 0 &&
            (dflash_travels || strcmp(f->key, "mtp") == 0)) {
            if (!full_glm_strip && !l->quiet)
                log_line("launch: skipping drafter on full GLM-5.3 split run (verify rows not yet exact)");
            full_glm_strip = true;
            skipped_speculative = true;
            continue;
        }
        if (streamed_target_only_worker && (dflash_travels || strcmp(f->key, "dspark") == 0)) {
            skipped_speculative = true;
            continue;
        }
        if (!scoring_here && (strncmp(f->key, "spec_prefill", 12) == 0 ||
                              (!tensor_worker && !dflash_travels && !mtp_travels && !dspark_travels &&
                               (strncmp(f->key, "mtp", 3) == 0 ||
                                strcmp(f->key, "dspark") == 0 ||
                                strcmp(f->key, "dflash") == 0)))) {
            skipped_speculative = true;
            continue;
        }
        if (strcmp(f->key, "ssd_streaming") == 0) continue;
        if (l->stream_set && !l->stream && strncmp(f->key, "ssd_streaming_", 14) == 0) continue;
        const char *v = l->model_value(l->model_ctx, f->key);
        if (!v[0]) continue;
        if (!spec_prefill_on && strncmp(f->key, "spec_prefill_", 13) == 0) continue;
        if ((cli_worker || streamed) && strcmp(f->key, "batched_session") == 0) continue;
        if (strcmp(f->key, "batched_session") == 0 &&
            (l->sessions_asked > 0 || machine_passes(l, "batched_session")))
            continue;
        if (strcmp(f->key, "max_tokens") == 0 && !scoring_here) continue;
        if (one_session_only && strcmp(f->key, "batched_session") == 0) {
            if (!l->quiet) log_line("launch: skipping --batched-session: %s", one_session_why);
            continue;
        }
        if (v41_stage && strncmp(f->key, "ssd_streaming", 13) == 0) {
            if (!l->quiet)
                log_line("launch: skipping --%s: V4.1 pipeline stages keep layers resident",
                         f->flag + 2);
            continue;
        }
        if (f->shape == TAKES_WORDS) {
            const int first = cmd->count;
            argv_add_words(cmd, v);
            if (streamed || strcmp(l->role, "helper") == 0 || (l->stream_set && !l->stream) || v41_stage) {
                int kept = first;
                for (int i = first; i < cmd->count; i++) {
                    const char *word = cmd->word[i];
                    const bool helper = strcmp(l->role, "helper") == 0;
                    if ((streamed && strcmp(word, "--batched-session") == 0) ||
                        ((streamed || helper) && strcmp(word, "--mtp-model") == 0) ||
                        (helper && (strcmp(word, "--spec-prefill-model") == 0 || strcmp(word, "--vision") == 0))) {
                        free(cmd->word[i]);
                        if (i + 1 < cmd->count) free(cmd->word[++i]);
                    } else if (strcmp(word, "--ssd-streaming") == 0 ||
                               ((streamed || helper) &&
                                (strcmp(word, "--dflash") == 0 || strcmp(word, "--dspark") == 0 ||
                                 strcmp(word, "--mtp") == 0)) ||
                               (helper && strcmp(word, "--spec-prefill") == 0)) {
                        free(cmd->word[i]);
                    } else cmd->word[kept++] = cmd->word[i];
                }
                cmd->count = kept;
            }
            continue;
        }
        if (f->shape == TAKES_SWITCH) {
            if (switched_on(v)) {
                argv_add(cmd, f->flag);
                if (strcmp(f->key, "mtp") == 0 || strcmp(f->key, "dspark") == 0 || strcmp(f->key, "dflash") == 0)
                    drafter_on = true;
            }
            continue;
        }
        char capped[16];
        if (strcmp(f->key, "batched_session") == 0) v = batched_sessions_value(l, v, capped, sizeof(capped));
        argv_add_pair(cmd, f->flag, v);
    }
    if (drafter_on && scoring_here && !cli_worker) argv_add(cmd, "--mtp-exact-sampling");
    if (skipped_speculative && !full_glm_strip && !l->quiet)
        log_line(strcmp(l->role, "helper") == 0
                 ? "helper: skipping drafters and speculative prefill (helper only runs its layers)"
                 : streamed_target_only_worker
                 ? "worker: drafter runs on the leader; this worker verifies target tokens"
                 : tensor_worker
                 ? "worker: skipping speculative prefill (leader only); MTP and DSpark run on all ranks"
                 : switched_on(l->model_value(l->model_ctx, "dflash"))
                 ? "worker: skipping speculative prefill, MTP, and DSpark (leader only); DFlash runs on every stage"
                 : strcmp(l->arch, "qwen4exp") == 0 ||
                   strcmp(l->arch, "mistral5") == 0 ||
                   (strcmp(l->arch, "glm5-next") == 0 && switched_on(l->model_value(l->model_ctx, "mtp")))
                 ? "worker: skipping speculative prefill (leader only); predictor runs on every stage"
                 : dspark_stage && switched_on(l->model_value(l->model_ctx, "dspark"))
                 ? "worker: skipping speculative prefill (leader only); DSpark runs on every stage (model file stays on leader)"
                 : "worker: skipping speculative settings (leader only)");

    if (cli_worker) {
        if (!l->quiet)
            log_line("worker: skipping KV cache settings (leader only)");
        return;
    }
    if (!streamed && l->sessions_asked > 1) {
        if (one_session_only) {
            if (!l->quiet) log_line("launch: skipping --batched-session: %s", one_session_why);
        } else {
            char asked[16], capped[16];
            snprintf(asked, sizeof(asked), "%d", l->sessions_asked);
            argv_add_pair(cmd, "--batched-session", batched_sessions_value(l, asked, capped, sizeof(capped)));
        }
    }
    bool skipped_kv = false;
    for (int i = 0; i < COUNT(g_machine_flags); i++) {
        const engine_flag *f = &g_machine_flags[i];
        if (!machine_passes(l, f->key)) continue;
        if (!scoring_here && strncmp(f->key, "kv_", 3) == 0) {
            skipped_kv = true;
            continue;
        }
        if (strcmp(f->key, "batched_session") == 0 && (streamed || l->sessions_asked > 0)) continue;
        if (strcmp(f->key, "max_tokens") == 0 &&
            (!scoring_here || l->model_value(l->model_ctx, "max_tokens")[0]))
            continue;
        if (one_session_only && strcmp(f->key, "batched_session") == 0) {
            if (!l->quiet) log_line("launch: skipping --batched-session: %s", one_session_why);
            continue;
        }
        const char *v = l->machine_value(l->machine_ctx, f->key);
        if (f->shape == TAKES_SWITCH) {
            argv_add(cmd, f->flag);
            continue;
        }
        char capped[16];
        char expanded_dir[1024];
        if (strcmp(f->key, "batched_session") == 0) v = batched_sessions_value(l, v, capped, sizeof(capped));
        else if (strcmp(f->key, "kv_disk_dir") == 0 && v[0] == '~' && (v[1] == '/' || v[1] == '\0')) {
            const char *home = getenv("HOME");
            if (home && home[0]) {
                snprintf(expanded_dir, sizeof(expanded_dir), "%s%s", home, v + 1);
                v = expanded_dir;
            }
        }
        argv_add_pair(cmd, f->flag, v);
    }
    if (skipped_kv && !l->quiet)
        log_line("%s: skipping KV cache settings (only the leader saves checkpoints)",
                 strcmp(l->role, "helper") == 0 ? "helper" : "worker");
    if (scoring_here && l->kv_mem_cache_fallback && l->kv_mem_cache_fallback[0] &&
        !is_zero(l->kv_mem_cache_fallback)) {
        const char *local_kv = l->machine_value(l->machine_ctx, "kv_mem_cache");
        const char *local_disk = l->machine_value(l->machine_ctx, "kv_disk_dir");
        if ((!local_kv || !local_kv[0]) && (!local_disk || !local_disk[0])) {
            argv_add_pair(cmd, "--kv-mem-cache", l->kv_mem_cache_fallback);
            if (!l->quiet)
                log_line("launch: --kv-mem-cache %s inherited for pipeline coordinator (local kv_mem_cache is unset)",
                         l->kv_mem_cache_fallback);
        }
    }
    const char *machine_sessions = l->machine_value(l->machine_ctx, "batched_session");
    const char *model_sessions = l->model_value(l->model_ctx, "batched_session");
    if (!streamed && !one_session_only && l->sessions_asked == 0 && (!machine_sessions || !machine_sessions[0]) &&
        (!model_sessions || !model_sessions[0] || is_zero(model_sessions))) {
        char asked[16], capped[16];
        snprintf(asked, sizeof(asked), "%d", SESSIONS_BY_DEFAULT);
        const char *given = batched_sessions_value(l, asked, capped, sizeof(capped));
        if (atoi(given) > 1) {
            argv_add_pair(cmd, "--batched-session", given);
            if (!l->quiet)
                log_line("launch: defaulting to %s batched sessions (not set in machine settings)", given);
        }
    }
}

static const char *given_value(const argv_list *cmd, const char *flag) {
    const char *v = NULL;
    for (int i = 1; i + 1 < cmd->count; i++)
        if (strcmp(cmd->word[i], flag) == 0) v = cmd->word[i + 1];
    return v;
}

static bool given_switch(const argv_list *cmd, const char *flag) {
    for (int i = 1; i < cmd->count; i++)
        if (strcmp(cmd->word[i], flag) == 0) return true;
    return false;
}

void engine_settings_given(const argv_list *cmd, char *out, size_t cap) {
    static const struct { const char *flag, *name; } drafters[] = {
        { "--mtp", "MTP" }, { "--dspark", "DSpark" }, { "--dflash", "DFlash" },
    };
    const bool streamed = given_switch(cmd, "--ssd-streaming");
    size_t n = (size_t)snprintf(out, cap, "{\"ssdStreaming\":%s,\"specPrefill\":%s",
                                streamed ? "true" : "false",
                                given_switch(cmd, "--spec-prefill") ? "true" : "false");
    const char *drafter = NULL;
    for (int i = 0; i < COUNT(drafters) && !drafter; i++) {
        if (given_switch(cmd, drafters[i].flag)) drafter = drafters[i].name;
    }
    if (n < cap && drafter)
        n += (size_t)snprintf(out + n, cap - n, ",\"drafter\":\"%s\",\"exactSampling\":%s", drafter,
                              given_switch(cmd, "--mtp-exact-sampling") ? "true" : "false");
    const char *sessions = given_value(cmd, "--batched-session");
    if (n < cap)
        n += (size_t)snprintf(out + n, cap - n, ",\"batchedSessions\":%d",
                              sessions && atoi(sessions) > 1 ? atoi(sessions) : 1);
    const char *tokens = given_value(cmd, "--tokens");
    if (n < cap && tokens && atoi(tokens) > 0)
        n += (size_t)snprintf(out + n, cap - n, ",\"maxTokens\":%d", atoi(tokens));
    if (n < cap) snprintf(out + n, cap - n, "}");
    if (n + 1 >= cap) out[0] = '\0';
}

typedef struct {
    const char *arch;
    const char *temperature, *top_p, *top_k, *min_p;
} maker_sampling;

static const maker_sampling g_maker_sampling[] = {
    { "deepseek4",  "1.0", "1.0",  NULL, NULL },
    { "deepseek41", "1.0", "0.95", NULL, NULL },
    { "glm5-next",  "1.0", "0.95", NULL, NULL },
    { "qwen4exp",   "1.0", "0.95", "20", "0" },
    { "muse-spark", "1.0", "1.0",  "0",  NULL },
    { "ergo",       "1.0", "1.0",  NULL, NULL },
    { "mistral5",   "1.0", "1.0",  "0",  "0.005" },
    { GGUF_HY4_LEGACY_ARCH, "0.9", "1.0", "0", NULL },
};

const char *engine_recommended_sampling(const char *arch, const char *key) {
    if (!arch || !key) return NULL;
    arch = gguf_arch_family(arch);
    for (int i = 0; i < COUNT(g_maker_sampling); i++) {
        const maker_sampling *m = &g_maker_sampling[i];
        if (strcmp(m->arch, arch) != 0) continue;
        if (strcmp(key, "temperature") == 0) return m->temperature;
        if (strcmp(key, "top_p") == 0) return m->top_p;
        if (strcmp(key, "top_k") == 0) return m->top_k;
        if (strcmp(key, "min_p") == 0) return m->min_p;
        return NULL;
    }
    return NULL;
}
