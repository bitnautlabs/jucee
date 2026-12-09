#define _DARWIN_C_SOURCE

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <libproc.h>
#include <dns_sd.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <SystemConfiguration/SystemConfiguration.h>
#include <netinet/in.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <net/if_media.h>
#include <CommonCrypto/CommonDigest.h>
#include <CommonCrypto/CommonHMAC.h>
#include <Security/Security.h>
#include <pwd.h>
#include <net/if_mib.h>
#include <net/route.h>
#include <net/if_dl.h>
#include <net/if_var.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <limits.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "common.h"
#include "engine.h"
#include "gguf.h"
#include "registry.h"
#include "json.h"
#include "planner.h"

#include "settings.h"

#include "cluster.h"

#include "launch.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

const setting_def g_settings[] = {
    { "model",                 "model", SET_FILE },
    { "ctx",                   "ctx", SET_NUM },
    { "vision",                "vision", SET_FILE },
    { "spec_prefill",          "specPrefill", SET_BOOL },
    { "spec_prefill_model",    "specPrefillModel", SET_FILE },
    { "spec_prefill_draft_ctx","specPrefillDraftCtx", SET_NUM },
    { "spec_prefill_min_bytes","specPrefillMinBytes", SET_NUM },
    { "mtp",                   "mtp", SET_BOOL },
    { "mtp_model",             "mtpModel", SET_FILE },
    { "mtp_draft",             "mtpDraft", SET_NUM },
    { "dspark",                "dspark", SET_BOOL },
    { "dflash",                "dflash", SET_BOOL },
    { "prefill_chunk",         "prefillChunk", SET_NUM },
    { "batched_session",       "batchedSession", SET_NUM },
    { "batch_plain_from",      "batchPlainFrom", SET_NUM },
    { "max_tokens",            "maxTokens", SET_NUM },
    { "ngram_tables",          "ngramTables", SET_TEXT },
    { "threads",               "threads", SET_NUM },
    { "warm_weights",          "warmWeights", SET_BOOL },
    { "ssd_streaming",              "ssdStreaming", SET_BOOL },
    { "ssd_streaming_cache_experts","ssdStreamingCacheExperts", SET_TEXT },
    { "ssd_streaming_full_layers",  "ssdStreamingFullLayers", SET_TEXT },
    { "extra_args",            "extraArgs", SET_ARGS },
    { "tp_kda_split",          "tpKdaSplit", SET_TEXT },
    { "tp_dense_split",        "tpDenseSplit", SET_TEXT },
    { "tp_vocab_split",        "tpVocabSplit", SET_TEXT },
    { "tp_attn_split",         "tpAttnSplit", SET_TEXT },
    { "hy4_kv_f32",            "hy4KvF32", SET_TEXT },
    { "tp_shared_split",       "tpSharedSplit", SET_TEXT },
    { "tp_delta_split",        "tpDeltaSplit", SET_TEXT },
    { "tp_row_split",          "tpRowSplit", SET_TEXT },
    { "tp_reduced_merge",      "tpReducedMerge", SET_TEXT },
    { "tp_follow",             "tpFollow", SET_TEXT },
    { "tp_decode_leader",      "tpDecodeLeader", SET_TEXT },
    { "tp_rows_home",          "tpRowsHome", SET_TEXT },
    { "extra_env",             "extraEnv", SET_TEXT },
    { "role",                  "role", SET_TEXT },
    { "layers",                "layers", SET_TEXT },
    { "coordinator",           "coordinator", SET_TEXT },
    { "listen",                "listen", SET_TEXT },
    { "transport",             "transport", SET_TEXT },
    { "tensor_parallel",       "tensorParallel", SET_BOOL },
    { "ttl",                   "ttl", SET_TTL },
    { "temperature", "temperature", SET_SAMPLING },
    { "top_p",       "top_p", SET_SAMPLING },
    { "top_k",       "top_k", SET_SAMPLING_COUNT },
    { "min_p",       "min_p", SET_SAMPLING },
};

const engine_setting g_engine_settings[] = {
    { "kv_mem_cache",                       "kvMemCache", 0 },
    { "kv_disk_dir",                        "kvDiskDir", 0 },
    { "kv_disk_space_mb",                   "kvDiskSpaceMb", 0 },
    { "kv_cache_min_tokens",                "kvCacheMinTokens", 0 },
    { "kv_cache_cold_max_tokens",           "kvCacheColdMaxTokens", 0 },
    { "kv_cache_continued_interval_tokens", "kvCacheContinuedIntervalTokens", 0 },
    { "kv_cache_boundary_trim_tokens",      "kvCacheBoundaryTrimTokens", 0 },
    { "kv_cache_boundary_align_tokens",     "kvCacheBoundaryAlignTokens", 0 },
    { "kv_cache_reject_different_quant",    "kvCacheRejectDifferentQuant", 0 },
    { "batched_session",                    "batchedSession", 2 },
    { "max_tokens",                         "maxTokens", 2 },
    { "ttl",                                "ttl", 0 },
    { "memory_guard_aggressive",            "memoryGuardAggressive", 0 },
    { "temperature",                        "temperature", 1 },
    { "top_p",                              "top_p", 1 },
    { "top_k",                              "top_k", 2 },
    { "min_p",                              "min_p", 1 },
};

char g_engine_values[ENGINE_SETTING_COUNT][256];

pthread_mutex_t g_engine_mu = PTHREAD_MUTEX_INITIALIZER;

static const package_meta package_metadata[] = {
    {"ds4f-q2", "DeepSeek V4 Flash", "Q2", "96 / 128 GB", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-q2-q4", "DeepSeek V4 Flash", "Q2 / Q4", "128 GB", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-q4", "DeepSeek V4 Flash", "Q4", "256 GB or more", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-mxfp4", "DeepSeek V4 Flash", "MXFP4", "", "", "ds4f-dspark",
     "The released MXFP4 experts are kept as they are, not requantized.", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-q2", "DeepSeek V4 Flash Vision", "Q2", "96 / 128 GB", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-q2-q4", "DeepSeek V4 Flash Vision", "Q2 / Q4", "", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-mxfp4", "DeepSeek V4 Flash Vision", "MXFP4", "2 \u00d7 128 GB", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "Intended for two 128 GB Macs using tensor parallelism, or a larger Mac.", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds41f-q2", "DeepSeek V4.1 Flash", "Q2", "256 GB, or 128 GB + SSD streaming", "ds41f-vision", "ds41f-dfly2",
     "Use SSD streaming on one 128 GB Mac, tensor parallelism on two, "
     "or a larger resident Mac.", 0, 0, 0, "", 4, 151.76, 340.60, 0, "N-grams on SSD", "755B \u00b7 16.8B active"},
    {"ds41f-mxfp4", "DeepSeek V4.1 Flash", "MXFP4", "384 GB+ total, or 512 GB Mac", "ds41f-vision", "ds41f-dfly2",
     "The released MXFP4 experts are kept as they are, not requantized. Runs on a 256 GB + 128 GB "
     "pair with tensor parallelism or as a pipeline, or resident on a 512 GB Mac. Downloads nine "
     "shards and joins them into one GGUF; "
     "allow another 95 GiB of free disk space while joining.", 0, 0, 0, "", 2, 278.32, 467.15, 95, "N-grams on SSD", "755B \u00b7 16.8B active"},
    {"pro-q2-imatrix", "DeepSeek V4 Pro", "Q2 imatrix", "512 GB", "", "", "", 0, 0, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-unsloth-q4", "GLM 5.2", "UD-Q4_K_XL", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-iq2xxs", "GLM 5.2", "IQ2_XXS", "", "", "",
     "Includes Q2_K block 78 and is intended for reduced-memory testing.", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-q2", "GLM 5.2", "Q2_K", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-q4", "GLM 5.2", "Q4_K", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-full-q2", "GLM 5.3", "IQ2_XXS / Q2_K", "256 GB or SSD streaming", "", "glm53full-dflash2", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-full-q2-q4", "GLM 5.3", "Q2_K / Q4_K", "", "", "glm53full-dflash2",
     "Intended for a resident two-machine pipeline, for example 256 GB + 128 GB Macs; "
     "too large for one machine to hold resident.", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-q2", "GLM 5.3 Flash", "Q2", "128 GB", "glm53-vision", "glm53-dfly2", "", 0, 1, 0, "", 5, 89.88, 89.88, 0, "", "313B \u00b7 17.4B active"},
    {"glm53-q4", "GLM 5.3 Flash", "Q4_K", "256 GB, or 128 GB + SSD streaming", "glm53-vision", "glm53-dfly2",
     "Intended for two-Mac tensor parallelism or single-Mac SSD streaming.", 0, 1, 0, "", 5, 173.2, 173.2, 0, "", "313B \u00b7 17.4B active"},
    {"qwen38-q2", "Qwen3.8 Flash Next", "Q2", "64 GB + n-grams on SSD", "qwen38-vision", "",
     "Smaller option for 64 GB Macs: start with --ctx 8192 and --prefill-chunk 1024. "
     "Context buffers need additional RAM. Keep the file on a local SSD. "
     "Main/MTP weights occupy 41.73 GiB; original BF16 n-grams stay on disk.",
     8192, 1, 0, "--prefill-chunk 1024", 7, 41.73, 137.10, 0, "", "177B \u00b7 7.3B active"},
    {"qwen38-q4k", "Qwen3.8 Flash Next", "Q4", "128 GB + n-grams on SSD", "qwen38-vision", "",
     "Fits 128 GB Macs with room for context buffers. "
     "Main/MTP weights occupy 69.74 GiB; original BF16 n-grams stay on disk.", 0, 1, 0, "", 7, 69.74, 165.11, 0, "", "177B \u00b7 7.3B active"},
    {"muse-spark-iq2xxs", "Muse Spark Open", "UD-IQ2_XXS", "256 GB", "muse-spark-vision", "muse-spark-dflash2",
     "Fits a 256 GB Mac resident with room for its caches, runs on 128 GB with SSD "
     "streaming, or runs across two Macs as a pipeline or tensor world. Downloads six "
     "shards and joins them into one GGUF; "
     "allow another 47 GiB of free disk space while joining.", 0, 0, 0, "", 8, 210.08, 210.08, 47, "", "816B \u00b7 42B active"},
    {"hy4-flash-q4km", "HY4-Flash", "Q4_K_M", "128 / 256 GB", "hy4-vision", "hy4-dfly2",
     "Fits a 256 GB Mac resident. On a 128 GB Mac, check whether the model and caches fit "
     "before choosing one machine, a pipeline or tensor parallelism. Its Engram tables stay "
     "on disk. Downloads two shards and joins them; allow another 98 GiB of free disk space.",
     0, 0, 0, "", 6, 97.78, 156.8, 98, "Engram tables on SSD", "219B \u00b7 11.6B active"},
    {"hy4-flash-q8", "HY4-Flash", "Q8_0", "256 GB", "hy4-vision", "hy4-dfly2",
     "Fits a 256 GB Mac resident or two 128 GB Macs as a pipeline or tensor world. "
     "Its Engram tables stay on disk. Downloads two shards and joins them; allow "
     "another 155 GiB of free disk space.",
     0, 0, 0, "", 6, 154.13, 213.14, 155, "Engram tables on SSD", "219B \u00b7 11.6B active"},
    {"ergo-q2", "Amazon Ergo", "IQ2_XXS / Q2_K", "512 GB, or 64 GB + SSD streaming", "", "ergo-dspark",
     "Amazon Ergo with IQ2_XXS up and Q2_K down routed experts. Token embeddings stay on disk. "
     "Runs resident on a 512 GB Mac, across Macs with tensor parallelism or as a pipeline, "
     "or on 64 GB+ Macs with SSD streaming.",
     0, 0, 1, "", 3, 334.83, 342.83, 0, "Token embeddings on SSD", "1.1T \u00b7 55B active"},
    {"ergo-mxfp4", "Amazon Ergo", "MXFP4", "768 GB+ total, or 128 GB + SSD streaming", "", "ergo-dspark",
     "Amazon Ergo native MXFP4 experts losslessly repacked from Amazon-FMR/Ergo. Token embeddings stay on disk. "
     "Runs resident across 768 GB+ of Macs with tensor parallelism or as a pipeline, "
     "or on 128 GB+ Macs with SSD streaming. Downloads fifteen shards and joins them into one GGUF; "
     "allow another 43 GiB of free disk space while joining.",
     0, 0, 1, "", 1, 575.00, 583.00, 43, "Token embeddings on SSD", "1.1T \u00b7 55B active"}
};

typedef struct { const char *id; int macs; int gb; } sup_package_memory;

static const sup_package_memory package_memory[] = {
    {"ds4f-q2", 1, 96},
    {"ds4f-q2-q4", 1, 128},
    {"ds4f-q4", 1, 256},
    {"ds4f-vision-q2", 1, 96},
    {"ds4f-vision-mxfp4", 2, 128},
    {"ds41f-q2", 1, 128},
    {"pro-q2-imatrix", 1, 512},
    {"glm53-full-q2", 1, 256},
    {"glm53-q2", 1, 128},
    {"qwen38-q2", 1, 64},
    {"qwen38-q4k", 1, 128},
    {"muse-spark-iq2xxs", 1, 256},
    {"hy4-flash-q4km", 1, 128},
    {"hy4-flash-q8", 1, 256},
    {"ergo-q2", 1, 512},
};

#define CATALOG_LIMIT 256

#define CATALOG_CACHE_SECONDS 60.0

static pthread_mutex_t g_catalog_mu = PTHREAD_MUTEX_INITIALIZER;

static catalog_item * g_catalog_items = NULL;

static int g_catalog_offered = 0;

static int g_catalog_count = 0;

static long long g_catalog_size = 0;

static long long g_catalog_mtime_sec = 0;

static long g_catalog_mtime_nsec = 0;

static double g_catalog_read_at = 0.0;

static bool g_catalog_loaded = false;

#define BLEND_UP 4

const char *kv(const reg_entry *e, const char *key);
static void hf_token_path(char *out, size_t cap);
bool hf_token_read(char *out, size_t cap);
bool hf_token_write(const char *token);
static void engine_settings_path(char *out, size_t cap);
static int engine_setting_index(const char *key);
static bool sampling_shape_ok(const char *v, bool count_only);
void sampling_canonical(const char *in, bool count_only, char *out, size_t cap);
static bool count_canonical(const char *in, char *out, size_t cap);
void engine_settings_load(void);
static void engine_setting_escape(buf *b, const char *s);
static void engine_setting_unescape(char *s);
void engine_settings_save(void);
const char *machine_setting_locked(void *ctx, const char *key);
void engine_setting_copy(const char *key, char *out, size_t cap);
void payload_engine_settings(buf *b);
bool setting_travels(const setting_def *d);
bool register_model(const char *id, const char *path, const char *settings);
static char *setting_value_alloc(const char *body, const setting_def *d);
bool setting_is_off(const char *v);
static void setting_top(const char *obj, const setting_def *d, char *out, size_t cap);
void setting_value(const char *body, const setting_def *d, char *out, size_t cap);
static char *support_beside_tagged(const char *model_path, const char *tag_word);
char *support_beside(const char *model_path);
char *dflash_beside(const char *model_path, const char *arch);
bool blend_mode_ok(const char *v);
bool blend_entry_p(const reg_entry *e);
void entry_file_path(const char *value, char *out, size_t cap);
int entry_files(const registry *reg, const reg_entry *e, entry_file *out,
                       int cap);
static int split_tabs(char *line, char **out, int max);
bool package_memory_for(const char *id, int *macs, int *gb);
const package_meta *package_for(const char *id);
static void catalog_read_rows(const char *flag, catalog_item *items, int *count);
static catalog_item *catalog_read(int *offered, int *count);
const catalog_item *catalog_find(const catalog_item *items, int count, const char *id);
const catalog_item *catalog_lock(int *count);
const catalog_item *catalog_lock_with_parked(int *count);
void catalog_unlock(void);
bool catalog_has_extra(const catalog_item *it, const char *file);
int vision_candidates_read(vision_candidate **out);
char *vision_by_header(const char *model_value,
                              const vision_candidate *list, int count);
bool header_admits_vision(const char *model_value);
static bool blend_way_matches(const char *mode, bool tensor, const char *role, bool helper);
static int blend_node_json(buf *b, const char *name, const char *target, const char *mode,
                            const peer *peers, int peerc);
void blend_entry_json(buf *b, const reg_entry *e, registry *reg);
bool entry_missing_companions(const reg_entry *e, unsigned files, buf *out, char *first, size_t cap);
const char *model_setting(void *ctx, const char *key);
int ttl_effective_seconds(const char *model_ttl);
static bool sampling_number(const char *v);
char *sampling_filled(const char *method, const char *path, const char *body,
                             size_t blen, size_t *out_len);
bool flag_is_known(const char *a);

const char *kv(const reg_entry *e, const char *key) {
    return registry_value(e, key);
}

static void hf_token_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "hf_token"); return; }
    snprintf(out, cap, "%.*s/hf_token", (int)(at - g_cfg.registry), g_cfg.registry);
}

bool hf_token_read(char *out, size_t cap) {
    out[0] = '\0';
    char path[MAX_PATH_LEN];
    hf_token_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return false;
    size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = '\0';
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r'
                     || out[n - 1] == ' ' || out[n - 1] == '\t'))
        out[--n] = '\0';
    return n > 0;
}

bool hf_token_write(const char *token) {
    char path[MAX_PATH_LEN];
    hf_token_path(path, sizeof(path));
    if (!token || !token[0]) { unlink(path); return true; }
    return write_file_atomic_mode(path, token, strlen(token), 0600);
}

static void engine_settings_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (!at) { snprintf(out, cap, "engine.ini"); return; }
    snprintf(out, cap, "%.*s/engine.ini", (int)(at - g_cfg.registry), g_cfg.registry);
}

static int engine_setting_index(const char *key) {
    for (int i = 0; i < ENGINE_SETTING_COUNT; i++)
        if (strcmp(g_engine_settings[i].key, key) == 0) return i;
    return -1;
}

static bool sampling_shape_ok(const char *v, bool count_only) {
    if (!v || !v[0]) return false;
    bool digits_before = false, period_seen = false, digits_after = false;
    bool int_leading_zero = false;
    for (const char *p = v; *p; p++) {
        if (*p >= '0' && *p <= '9') {
            if (period_seen) { digits_after = true; continue; }
            if (int_leading_zero) return false;
            if (!digits_before && *p == '0') int_leading_zero = true;
            digits_before = true;
            continue;
        }
        if (*p == '.' && !count_only) {
            if (period_seen || !digits_before) return false;
            period_seen = true;
            int_leading_zero = false;
            continue;
        }
        return false;
    }
    if (count_only) return digits_before;
    return period_seen ? (digits_before && digits_after) : digits_before;
}

void sampling_canonical(const char *in, bool count_only, char *out, size_t cap) {
    char buf[64];
    if (out) out[0] = '\0';
    if (!in || !in[0] || !out || cap <= 0) return;
    while (*in == ' ' || *in == '\t' || *in == '\n' || *in == '\r') in++;
    size_t len = strlen(in);
    while (len > 0 && (in[len - 1] == ' ' || in[len - 1] == '\t' ||
                       in[len - 1] == '\n' || in[len - 1] == '\r')) len--;
    if (len == 0 || len + 2 > sizeof(buf)) return;
    char *w = buf;
    if (*in == '.') { *w++ = '0'; }
    memcpy(w, in, len);
    w[len] = '\0';
    if (!sampling_shape_ok(buf, count_only)) return;
    if (strlen(buf) >= cap) return;
    snprintf(out, cap, "%s", buf);
}

static bool count_canonical(const char *in, char *out, size_t cap) {
    if (out) out[0] = '\0';
    if (!in || !in[0] || !out || cap <= 0) return false;
    while (*in == ' ' || *in == '\t' || *in == '\n' || *in == '\r') in++;
    size_t len = strlen(in);
    while (len > 0 && (in[len - 1] == ' ' || in[len - 1] == '\t' ||
                       in[len - 1] == '\n' || in[len - 1] == '\r')) len--;
    if (len == 0 || len > 9) return false;
    for (size_t i = 0; i < len; i++)
        if (in[i] < '0' || in[i] > '9') return false;
    const char *p = in;
    while (*p == '0' && p[1] >= '0' && p[1] <= '9') p++;
    if (strlen(p) >= cap) return false;
    snprintf(out, cap, "%s", p);
    return true;
}

void engine_settings_load(void) {
    char path[MAX_PATH_LEN];
    engine_settings_path(path, sizeof(path));
    pthread_mutex_lock(&g_engine_mu);
    for (int i = 0; i < ENGINE_SETTING_COUNT; i++) g_engine_values[i][0] = '\0';
    FILE *f = fopen(path, "r");
    if (!f) { pthread_mutex_unlock(&g_engine_mu); return; }
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char *key = line;
        while (*key == ' ' || *key == '\t') key++;
        char *end = key + strlen(key);
        while (end > key && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        char *value = eq + 1;
        while (*value == ' ' || *value == '\t') value++;
        end = value + strlen(value);
        while (end > value && (end[-1] == '\n' || end[-1] == '\r' ||
                               end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        const int i = engine_setting_index(key);
        if (i >= 0) {
            engine_setting_unescape(value);
            if (g_engine_settings[i].shape == 1 || g_engine_settings[i].shape == 2) {
                sampling_canonical(value, g_engine_settings[i].shape == 2,
                                   g_engine_values[i], sizeof(g_engine_values[i]));
            } else if (strcmp(g_engine_settings[i].key, "kv_disk_dir") == 0 &&
                       value[0] == '~' && (value[1] == '/' || value[1] == '\0')) {
                snprintf(g_engine_values[i], sizeof(g_engine_values[i]), "%s%s",
                         home_dir(), value + 1);
            } else {
                snprintf(g_engine_values[i], sizeof(g_engine_values[i]), "%s", value);
            }
        }
    }
    fclose(f);
    pthread_mutex_unlock(&g_engine_mu);
}

static void engine_setting_escape(buf *b, const char *s) {
    for (; s && *s; s++) {
        if (*s == '\\') buf_puts(b, "\\\\");
        else if (*s == '\n') buf_puts(b, "\\n");
        else if (*s == '\r') buf_puts(b, "\\r");
        else buf_putc_write(b, *s);
    }
}

static void engine_setting_unescape(char *s) {
    if (!s) return;
    char *w = s;
    for (char *r = s; *r; r++) {
        if (*r == '\\' && (r[1] == '\\' || r[1] == 'n' || r[1] == 'r')) {
            *w++ = r[1] == 'n' ? '\n' : (r[1] == 'r' ? '\r' : '\\');
            r++;
        } else {
            *w++ = *r;
        }
    }
    *w = '\0';
}

static pthread_mutex_t g_engine_save_mu = PTHREAD_MUTEX_INITIALIZER;

void engine_settings_save(void) {
    char path[MAX_PATH_LEN];
    engine_settings_path(path, sizeof(path));
    pthread_mutex_lock(&g_engine_save_mu);
    buf out = {0};
    buf_puts(&out,
             "# The engine's own settings for this machine, not for a model.\n"
             "# Written by the console's Engine settings view. The flagged lines\n"
             "# become the engine flag of the same name on every launch; the TTL\n"
             "# line is this program's own rule and never reaches the engine, and\n"
             "# the sampling lines go into the requests, not the launch: the\n"
             "# console's carry them, and a request that leaves a knob out is\n"
             "# given it — the engine has no flags for them.\n");
    pthread_mutex_lock(&g_engine_mu);
    for (int i = 0; i < ENGINE_SETTING_COUNT; i++) {
        if (!g_engine_values[i][0]) continue;
        buf_puts(&out, g_engine_settings[i].key);
        buf_puts(&out, " = ");
        engine_setting_escape(&out, g_engine_values[i]);
        buf_putc_write(&out, '\n');
    }
    pthread_mutex_unlock(&g_engine_mu);
    if (!write_file_atomic(path, out.ptr ? out.ptr : "", out.len))
        log_line("engine: settings could not be written to %s: %s", path, strerror(errno));
    buf_free(&out);
    pthread_mutex_unlock(&g_engine_save_mu);
}

const char *machine_setting_locked(void *ctx, const char *key) {
    (void)ctx;
    for (int i = 0; i < ENGINE_SETTING_COUNT; i++)
        if (strcmp(g_engine_settings[i].key, key) == 0) return g_engine_values[i];
    return "";
}

void engine_setting_copy(const char *key, char *out, size_t cap) {
    pthread_mutex_lock(&g_engine_mu);
    snprintf(out, cap, "%s", machine_setting_locked(NULL, key));
    pthread_mutex_unlock(&g_engine_mu);
}

void payload_engine_settings(buf *b) {
    buf_putc_write(b, '{');
    pthread_mutex_lock(&g_engine_mu);
    for (int i = 0; i < ENGINE_SETTING_COUNT; i++) {
        if (i) buf_putc_write(b, ',');
        buf_putc_write(b, '"');
        buf_puts(b, g_engine_settings[i].body);
        buf_puts(b, "\":");
        json_escape(b, g_engine_values[i]);
    }
    pthread_mutex_unlock(&g_engine_mu);
    buf_putc_write(b, '}');
}

bool setting_travels(const setting_def *d) {
    return engine_takes_setting(d->key) || d->kind == SET_ARGS || d->kind == SET_TTL ||
        d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT;
}

bool register_model(const char *id, const char *path, const char *settings) {
    registry known;
    registry_load(&known, g_cfg.registry);
    const reg_entry *was = registry_get(&known, id);
    char **vals = calloc(SETTING_COUNT + 2, sizeof(char *));
    reg_pair *pairs = calloc(SETTING_COUNT + 2, sizeof(reg_pair));
    bool registered = false;
    if (vals && pairs) {
        int n = 0;
        for (int k = 0; k < SETTING_COUNT; k++) {
            const setting_def *d = &g_settings[k];
            if (k > 1 && !setting_travels(d)) continue;
            char *v = NULL;
            if (k == 0) v = strdup(path);
            else if (sync_key_local(d->key)) v = strdup(registry_value(was, d->key));
            else v = setting_value_alloc(settings ? settings : "", d);
            if (!v) continue;
            if (!v[0] && k != 0) { free(v); continue; }
            vals[n] = v;
            pairs[n].key = (char *)d->key;
            pairs[n].value = vals[n];
            pairs[n].next = NULL;
            if (n > 0) pairs[n - 1].next = &pairs[n];
            n++;
        }
        const bool same_file = strcmp(base_name(registry_value(was, "model")), base_name(path)) == 0;
        const char *const carried[][2] = {
            { "title", same_file ? registry_value(was, "title") : "" },
            { "rev", registry_value(was, "rev") },
        };
        for (size_t c = 0; c < sizeof(carried) / sizeof(carried[0]); c++) {
            if (!carried[c][1][0]) continue;
            vals[n] = strdup(carried[c][1]);
            if (!vals[n]) continue;
            pairs[n].key = (char *)carried[c][0];
            pairs[n].value = vals[n];
            pairs[n].next = NULL;
            if (n > 0) pairs[n - 1].next = &pairs[n];
            n++;
        }
        registered = registry_put(g_cfg.registry, id, pairs);
    }
    for (int k = 0; vals && k < SETTING_COUNT + 2; k++) free(vals[k]);
    free(vals);
    free(pairs);
    registry_free(&known);
    return registered;
}

static char *setting_value_alloc(const char *body, const setting_def *d) {
    size_t cap = MAX_PATH_LEN;
    char *out = malloc(cap);
    if (!out) return NULL;
    for (;;) {
        setting_value(body, d, out, cap);
        size_t len = strlen(out);
        if (len + 1 < cap || cap >= (16u << 20)) return out;
        char *bigger = realloc(out, cap * 2);
        if (!bigger) return out;
        out = bigger;
        cap *= 2;
    }
}

bool setting_is_off(const char *v) {
    return !v[0] || strcmp(v, "false") == 0 || strcmp(v, "null") == 0 ||
        strcmp(v, "0") == 0;
}

static void setting_top(const char *obj, const setting_def *d, char *out, size_t cap) {
    json_top_field(obj, d->body, out, cap);
    if (!out[0]) json_top_field(obj, d->key, out, cap);
}

void setting_value(const char *body, const setting_def *d, char *out, size_t cap) {
    out[0] = '\0';
    setting_top(body, d, out, cap);
    if (!out[0]) {
        const char *nested = body ? json_top_value(body, "settings", NULL) : NULL;
        if (nested && *nested == '{') setting_top(nested, d, out, cap);
    }
    if (!out[0]) return;
    if (strcmp(out, "null") == 0) { out[0] = '\0'; return; }
    if (d->kind == SET_BOOL) {
        snprintf(out, cap, "%s", setting_is_off(out) ? "false" : "true");
        return;
    }
    if (d->kind == SET_NUM) {
        char num[16];
        if (!count_canonical(out, num, sizeof(num)) || strcmp(num, "0") == 0) {
            out[0] = '\0';
            return;
        }
        snprintf(out, cap, "%s", num);
        return;
    }
    if (d->kind == SET_TTL) {
        char num[16];
        if (!count_canonical(out, num, sizeof(num))) { out[0] = '\0'; return; }
        snprintf(out, cap, "%s", num);
        return;
    }
    if (d->kind == SET_SAMPLING || d->kind == SET_SAMPLING_COUNT) {
        char num[64];
        sampling_canonical(out, d->kind == SET_SAMPLING_COUNT, num, sizeof(num));
        snprintf(out, cap, "%s", num);
        return;
    }
    if (d->kind == SET_FILE) {
        if (file_value_escapes(out)) { out[0] = '\0'; return; }
        if (out[0] != '/') {
            char joined[MAX_PATH_LEN];
            path_join(joined, sizeof(joined), g_cfg.models_dir, out);
            if (file_value_escapes(joined)) { out[0] = '\0'; return; }
            snprintf(out, cap, "%s", joined);
        }
    }
}

static char *support_beside_tagged(const char *model_path, const char *tag_word) {
    if (!model_path || !model_path[0]) return NULL;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return NULL;
    char dir[MAX_PATH_LEN];
    size_t dlen = (size_t)(slash - model_path);
    if (dlen >= sizeof(dir)) return NULL;
    memcpy(dir, model_path, dlen);
    dir[dlen] = '\0';
    const char *self = slash + 1;
    DIR *d = opendir(dir);
    if (!d) return NULL;
    char *found = NULL;
    size_t found_fam = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        const char *tag = strstr(name, tag_word);
        if (!tag || tag == name) continue;
        size_t fam = (size_t)(tag - name);
        if (fam > 0 && name[fam - 1] == '-') fam--;
        if (fam == 0) continue;
        if (strncmp(self, name, fam) != 0) continue;
        char path[MAX_PATH_LEN];
        path_join(path, sizeof(path), dir, name);
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        const bool quantized = strstr(name, "Q8") != NULL || strstr(name, "Q4_K") != NULL;
        if (!found || fam > found_fam ||
            (fam == found_fam && quantized && !strstr(found, "Q8") && !strstr(found, "Q4_K"))) {
            free(found);
            found = strdup(path);
            found_fam = fam;
        }
    }
    closedir(d);
    return found;
}

char *support_beside(const char *model_path) {
    return support_beside_tagged(model_path, "DSpark-support");
}

char *dspark_beside(const char *model_path, const char *arch) {
    if (arch && strcmp(arch, "ergo") == 0)
        return support_beside_tagged(model_path, "DSpark");
    return support_beside(model_path);
}

char *dflash_beside(const char *model_path, const char *arch) {
    return support_beside_tagged(model_path, engine_dflash_tag(arch));
}

bool blend_mode_ok(const char *v) {
    return v && v[0]
        && (strcmp(v, "single") == 0 || strcmp(v, "pipeline") == 0
            || strcmp(v, "tensor") == 0 || strcmp(v, "helper") == 0);
}

bool blend_entry_p(const reg_entry *e) {
    if (!e) return false;
    if (!registry_value(e, "blend")[0]) return false;
    if (!blend_mode_ok(registry_value(e, "mode"))) return false;
    const char *machines = registry_value(e, "machines");
    for (const char *at = machines; at && *at; ) {
        while (*at == ' ' || *at == ',') at++;
        if (*at) return true;
        while (*at && *at != ',') at++;
    }
    return false;
}

void entry_file_path(const char *value, char *out, size_t cap) {
    if (value[0] == '/') snprintf(out, cap, "%s", value);
    else path_join(out, cap, g_cfg.models_dir, value);
}

static bool why_add(char *why, size_t cap, size_t *at, const char *s) {
    const size_t n = strlen(s);
    if (*at >= cap || n >= cap - *at) return false;
    memcpy(why + *at, s, n + 1);
    *at += n;
    return true;
}

int entry_files(const registry *reg, const reg_entry *e, entry_file *out,
                       int cap) {
    char dir[MAX_PATH_LEN];
    if (!realpath(g_cfg.models_dir, dir)) dir[0] = '\0';
    int n = 0;
    for (int k = 0; k < SETTING_COUNT && n < cap; k++) {
        if (g_settings[k].kind != SET_FILE) continue;
        const char *v = registry_value(e, g_settings[k].key);
        if (!v || !v[0]) continue;
        char path[MAX_PATH_LEN], real[MAX_PATH_LEN];
        entry_file_path(v, path, sizeof(path));
        struct stat st;
        if (!realpath(path, real) || stat(path, &st) != 0 || !S_ISREG(st.st_mode))
            continue;
        bool same = false;
        for (int p = 0; p < n; p++)
            if (strcmp(out[p].real, real) == 0) same = true;
        if (same) continue;
        entry_file *f = &out[n];
        snprintf(f->real, sizeof(f->real), "%s", real);
        const char *base = strrchr(path, '/');
        snprintf(f->name, sizeof(f->name), "%s", base && base[1] ? base + 1 : path);
        f->bytes = (long long)st.st_size;
        f->removable = false;
        f->why[0] = '\0';
        struct { const char *label; int role; bool spoken; } claim[8];
        int claims = 0;
        const bool companion_file = strcmp(g_settings[k].key, "model") != 0;
        for (int j = 0; j < reg->count && claims < 8; j++) {
            const reg_entry *o = &reg->entries[j];
            if (o == e || blend_entry_p(o)) continue;
            for (int k2 = 0; k2 < SETTING_COUNT; k2++) {
                if (g_settings[k2].kind != SET_FILE) continue;
                const char *w = registry_value(o, g_settings[k2].key);
                if (!w || !w[0]) continue;
                char other[MAX_PATH_LEN], ores[MAX_PATH_LEN];
                entry_file_path(w, other, sizeof(other));
                if (realpath(other, ores) && strcmp(ores, real) == 0) {
                    const char *key = g_settings[k2].key;
                    int role = 0;
                    if (strcmp(key, "vision") == 0) role = 1;
                    else if (strcmp(key, "mtp_model") == 0) role = 2;
                    else if (strcmp(key, "spec_prefill_model") == 0) role = 3;
                    bool spoken = true;
                    if (companion_file) {
                        const char *m = registry_value(o, "model");
                        if (m && m[0]) {
                            char mp[MAX_PATH_LEN], mres[MAX_PATH_LEN];
                            entry_file_path(m, mp, sizeof(mp));
                            if (realpath(mp, mres)) {
                                const char *mbase = strrchr(mres, '/');
                                mbase = mbase ? mbase + 1 : mres;
                                const size_t blen = strlen(mbase);
                                if (blen > 5 && strcasecmp(mbase + blen - 5, ".gguf") == 0) {
                                    char stem[MAX_PATH_LEN];
                                    snprintf(stem, sizeof(stem), "%.*s",
                                             (int)(blen - 5), mbase);
                                    if (strcmp(o->id, stem) == 0) spoken = false;
                                }
                            }
                        }
                    }
                    const char *title = registry_value(o, "title");
                    const char *name = registry_value(o, "name");
                    claim[claims].label = title[0] ? title : name[0] ? name : o->id;
                    claim[claims].role = role;
                    claim[claims].spoken = spoken;
                    claims++;
                    break;
                }
            }
        }
        {
            static const char *role_word[4] = { "also the weight file of",
                "the vision encoder of", "the draft model of", "the prefill draft of" };
            size_t at = 0;
            const bool capped = claims == 8;
            bool full = capped;
            int spoken = 0;
            for (int role = 1; role <= 4; role++) {
                const int r = role % 4;
                int n = 0;
                for (int c = 0; c < claims; c++)
                    n += claim[c].role == r && claim[c].spoken;
                spoken += n;
                if (!n || full) continue;
                bool fits = (!at || why_add(f->why, sizeof(f->why), &at, "; ")) &&
                    why_add(f->why, sizeof(f->why), &at, role_word[r]) &&
                    why_add(f->why, sizeof(f->why), &at, " ");
                const char *uniq[8];
                int ucount[8], u = 0;
                for (int c = 0; c < claims; c++) {
                    if (claim[c].role != r || !claim[c].spoken) continue;
                    int d = 0;
                    for (int k = 0; k < u; k++)
                        if (strcmp(uniq[k], claim[c].label) == 0) { ucount[k]++; d = 1; break; }
                    if (!d && u < 8) { uniq[u] = claim[c].label; ucount[u] = 1; u++; }
                }
                for (int k = 0; k < u && fits; k++) {
                    char many[24] = "";
                    if (ucount[k] > 1) snprintf(many, sizeof(many), " (%d entries)", ucount[k]);
                    fits = why_add(f->why, sizeof(f->why), &at, k ? (k == u - 1 ? " and " : ", ") : "") &&
                        why_add(f->why, sizeof(f->why), &at, uniq[k]) &&
                        why_add(f->why, sizeof(f->why), &at, many);
                }
                if (!fits) {
                    at = 0;
                    f->why[0] = '\0';
                    full = true;
                }
            }
            if (!f->why[0] && spoken)
                snprintf(f->why, sizeof(f->why), "%s%d other %s", capped ? "at least " : "", claims,
                         claims == 1 ? "entry names it" : "entries name it");
            if (!f->why[0] && claims) {
                const char *uniq[8];
                int u = 0;
                for (int c = 0; c < claims; c++) {
                    if (claim[c].spoken) continue;
                    int d = 0;
                    for (int k2 = 0; k2 < u; k2++)
                        if (strcmp(uniq[k2], claim[c].label) == 0) { d = 1; break; }
                    if (!d && u < 8) uniq[u++] = claim[c].label;
                }
                at = 0;
                bool fits = !capped && why_add(f->why, sizeof(f->why), &at,
                                               "No model still uses it. These companion files ");
                for (int k2 = 0; k2 < u && fits; k2++)
                    fits = why_add(f->why, sizeof(f->why), &at, k2 ? (k2 == u - 1 ? " and " : ", ") : "") &&
                        why_add(f->why, sizeof(f->why), &at, uniq[k2]);
                if (!fits || !why_add(f->why, sizeof(f->why), &at, " still name it."))
                    snprintf(f->why, sizeof(f->why), "No model still uses it. %s%d companion %s",
                             capped ? "At least " : "", claims,
                             claims == 1 ? "file still names it." : "files still name it.");
            }
        }
        if (!claims && path_under(real, dir)) {
            f->removable = true;
        } else if (!claims) {
            size_t at = 0;
            if (!(why_add(f->why, sizeof(f->why), &at, "That file is outside the models directory (") &&
                  why_add(f->why, sizeof(f->why), &at, dir) && why_add(f->why, sizeof(f->why), &at, ").")))
                snprintf(f->why, sizeof(f->why), "That file is outside the models directory.");
        }
        n++;
    }
    return n;
}

static int split_tabs(char *line, char **out, int max) {
    int n = 0;
    char *p = line;
    while (n < max) {
        out[n++] = p;
        char *tab = strchr(p, '\t');
        if (!tab) break;
        *tab = '\0';
        p = tab + 1;
    }
    char *last = out[n - 1];
    size_t len = strlen(last);
    while (len > 0 && (last[len - 1] == '\n' || last[len - 1] == '\r')) last[--len] = '\0';
    return n;
}

bool package_memory_for(const char *id, int *macs, int *gb) {
    for (size_t i = 0; i < sizeof(package_memory) / sizeof(package_memory[0]); i++) {
        if (strcmp(id, package_memory[i].id) != 0) continue;
        *macs = package_memory[i].macs;
        *gb = package_memory[i].gb;
        return true;
    }
    return false;
}

const package_meta *package_for(const char *id) {
    for (size_t i = 0; i < sizeof(package_metadata) / sizeof(package_metadata[0]); i++)
        if (!strcmp(id, package_metadata[i].id)) return &package_metadata[i];
    return NULL;
}

static void catalog_read_rows(const char *flag, catalog_item *items, int *count) {
    char *args[] = {"/bin/sh", g_cfg.downloader, (char *)flag, NULL};
    pid_t pid = 0;
    FILE *p = spawn_reader(args, &pid);
    if (!p) return;
    char line[12288];
    while (fgets(line, sizeof(line), p)) {
        char *c[8] = {0};
        int n = split_tabs(line, c, 8);
        if (n < 5 || !c[0][0] || *count == CATALOG_LIMIT) continue;
        catalog_item *it = &items[(*count)++];
        snprintf(it->id, sizeof(it->id), "%s", c[0]);
        snprintf(it->label, sizeof(it->label), "%s", c[1]);
        snprintf(it->size, sizeof(it->size), "%s", c[2]);
        snprintf(it->repo, sizeof(it->repo), "%s", c[3]);
        snprintf(it->model, sizeof(it->model), "%s", c[4]);
        snprintf(it->extras, sizeof(it->extras), "%s", n > 5 ? c[5] : "");
        it->runnable = n > 6 && (!strcmp(c[6], "1") || !strcmp(c[6], "true") || !strcmp(c[6], "yes"));
    }
    reader_close(p, pid);
}

static catalog_item *catalog_read(int *offered, int *count) {
    *offered = *count = 0;
    catalog_item *items = calloc(CATALOG_LIMIT, sizeof(*items));
    if (!items) return NULL;
    catalog_read_rows("--list-tsv", items, count);
    *offered = *count;
    catalog_read_rows("--list-tsv-parked", items, count);
    return items;
}

const catalog_item *catalog_find(const catalog_item *items, int count, const char *id) {
    for (int i = 0; items && i < count; i++) if (!strcmp(items[i].id, id)) return &items[i];
    return NULL;
}

const catalog_item *catalog_lock(int *count) {
    struct stat st;
    const bool have_stat = g_cfg.downloader[0] && stat(g_cfg.downloader, &st) == 0;
#if defined(__APPLE__)
    const long nsec = have_stat ? st.st_mtimespec.tv_nsec : 0;
#else
    const long nsec = have_stat ? st.st_mtim.tv_nsec : 0;
#endif
    const long long size = have_stat ? (long long)st.st_size : 0;
    const long long mtime_sec = have_stat ? (long long)st.st_mtime : 0;
    const double at = now_sec();
    pthread_mutex_lock(&g_catalog_mu);
    const bool stale = !g_catalog_loaded || size != g_catalog_size
        || mtime_sec != g_catalog_mtime_sec || nsec != g_catalog_mtime_nsec
        || at - g_catalog_read_at >= CATALOG_CACHE_SECONDS;
    if (stale) {
        free(g_catalog_items);
        g_catalog_items = catalog_read(&g_catalog_offered, &g_catalog_count);
        g_catalog_size = size;
        g_catalog_mtime_sec = mtime_sec;
        g_catalog_mtime_nsec = nsec;
        g_catalog_read_at = at;
        g_catalog_loaded = true;
    }
    *count = g_catalog_offered;
    return g_catalog_items;
}

const catalog_item *catalog_lock_with_parked(int *count) {
    const catalog_item *items = catalog_lock(count);
    *count = g_catalog_count;
    return items;
}

void catalog_unlock(void) { pthread_mutex_unlock(&g_catalog_mu); }

bool catalog_has_extra(const catalog_item *it, const char *file) {
    char copy[8192]; snprintf(copy, sizeof(copy), "%s", it->extras);
    char *save = NULL;
    for (char *p = strtok_r(copy, " ", &save); p; p = strtok_r(NULL, " ", &save))
        if (!strcmp(p, file)) return true;
    return false;
}

int vision_candidates_read(vision_candidate **out) {
    *out = NULL;
    DIR *d = opendir(g_cfg.models_dir);
    if (!d) return 0;
    gguf_header *h = calloc(1, sizeof(*h));
    vision_candidate *list = NULL;
    int count = 0, cap = 0;
    struct dirent *de;
    while (h && (de = readdir(d)) != NULL) {
        const size_t len = strlen(de->d_name);
        if (len < 6 || strcmp(de->d_name + len - 5, ".gguf") != 0 || len >= sizeof(list[0].file)) continue;
        char path[MAX_PATH_LEN];
        path_join(path, sizeof(path), g_cfg.models_dir, de->d_name);
        memset(h, 0, sizeof(*h));
        gguf_read_cached(path, h);
        const size_t alen = strlen(h->arch);
        if (!h->readable || alen < 8 || strcmp(h->arch + alen - 7, "-vision") != 0 || !h->name[0]) continue;
        if (count == cap) {
            cap = cap ? cap * 2 : 8;
            vision_candidate *grown = realloc(list, (size_t)cap * sizeof(*list));
            if (!grown) break;
            list = grown;
        }
        snprintf(list[count].file, sizeof(list[count].file), "%s", de->d_name);
        snprintf(list[count].arch, sizeof(list[count].arch), "%s", h->arch);
        snprintf(list[count].name, sizeof(list[count].name), "%s", h->name);
        count++;
    }
    free(h);
    closedir(d);
    *out = list;
    return count;
}

char *vision_by_header(const char *model_value,
                              const vision_candidate *list, int count) {
    char path[MAX_PATH_LEN];
    entry_file_path(model_value, path, sizeof(path));
    gguf_header *h = calloc(1, sizeof(*h));
    if (!h) return NULL;
    gguf_read_cached(path, h);
    char *found = NULL;
    int matches = 0;
    const size_t nlen = strlen(h->name);
    if (h->readable && h->arch[0] && nlen) {
        char want[80];
        snprintf(want, sizeof(want), "%s-vision", h->arch);
        for (int i = 0; i < count; i++) {
            if (strcmp(list[i].arch, want) != 0) continue;
            if (strncmp(list[i].name, h->name, nlen) != 0 || list[i].name[nlen] != ' ') continue;
            if (++matches == 1) found = strdup(list[i].file);
        }
    }
    free(h);
    if (matches != 1) { free(found); found = NULL; }
    return found;
}

bool header_admits_vision(const char *model_value) {
    char path[MAX_PATH_LEN];
    entry_file_path(model_value, path, sizeof(path));
    gguf_header h;
    gguf_read_cached(path, &h);
    if (!h.readable) return true;
    if (strcmp(h.arch, "deepseek4") == 0) return h.vision_sidecar == 1;
    return h.vision_sidecar == 0 || h.vision_sidecar == -1;
}

static bool blend_way_matches(const char *mode, bool tensor, const char *role, bool helper) {
    if (!mode || !mode[0]) return true;
    const char *way = tensor ? "tensor" : helper ? "helper" : (role && role[0]) ? "pipeline" : "single";
    return strcmp(mode, way) == 0;
}

static int blend_node_json(buf *b, const char *name, const char *target, const char *mode,
                            const peer *peers, int peerc) {
    const char *shown = name;
    if (g_node.node_id[0] && strcmp(name, g_node.node_id) == 0 && g_node.friendly_name[0])
        shown = g_node.friendly_name;
    for (int i = 0; shown == name && i < peerc; i++)
        if (peers[i].node_id[0] && strcmp(peers[i].node_id, name) == 0 && peers[i].name[0])
            shown = peers[i].name;
    buf_puts(b, "{\"name\":");
    json_escape(b, shown);
    if (strcmp(name, "this machine") == 0
        || (g_node.friendly_name[0] && strcmp(name, g_node.friendly_name) == 0)
        || (g_node.node_id[0] && strcmp(name, g_node.node_id) == 0)) {
        pthread_mutex_lock(&g_instance_mu);
        const bool busy = g_instance.state != RUN_OFF &&
                          g_instance.state != RUN_FAILED;
        const bool up = busy && target[0] && g_instance.model_id[0]
                        && strcmp(g_instance.model_id, target) == 0
                        && g_instance.state == RUN_READY
                        && blend_way_matches(mode, g_instance.tensor_parallel, g_instance.role, g_instance.helper);
        buf_puts(b, ",\"nodeId\":");
        json_escape(b, g_node.node_id);
        buf_printf(b, ",\"self\":true,\"online\":true,\"busy\":%s", busy ? "true" : "false");
        buf_puts(b, ",\"modelId\":");
        if (g_instance.model_id[0]) json_escape(b, g_instance.model_id);
        else buf_puts(b, "null");
        buf_puts(b, ",\"runId\":");
        if (g_instance.run_id[0]) json_escape(b, g_instance.run_id);
        else buf_puts(b, "null");
        buf_printf(b, ",\"state\":\"%s\"", run_state_name(g_instance.state));
        pthread_mutex_unlock(&g_instance_mu);
        buf_puts(b, "}");
        return (busy ? 1 : 0) | (up ? BLEND_UP : 0);
    }
    for (int i = 0; i < peerc; i++) {
        const peer *p = &peers[i];
        const bool by_name = p->name[0] && strcmp(p->name, name) == 0;
        const bool by_node = p->node_id[0] && strcmp(p->node_id, name) == 0;
        if (!by_name && !by_node) continue;
        if (!p->answered || p->offline) {
            buf_puts(b, ",\"self\":false,\"online\":false,\"busy\":false"
                       ",\"modelId\":null,\"runId\":null,\"state\":\"off\"}");
            return 2;
        }
        char state[32] = "", model[128] = "", run[128] = "", role[32] = "";
        bool tensor = false, helper = false;
        const char *inst_at = p->supervisor[0] ? strstr(p->supervisor, "\"instance\"") : NULL;
        if (inst_at) {
            json_field(inst_at, "role", role, sizeof(role));
            if (strcmp(role, "null") == 0) role[0] = '\0';
            tensor = json_bool(inst_at, "tensorParallel") == 1;
            helper = json_bool(inst_at, "helper") == 1;
            json_field(inst_at, "state", state, sizeof(state));
            json_field(inst_at, "modelId", model, sizeof(model));
            json_field(inst_at, "runId", run, sizeof(run));
            if (strcmp(model, "null") == 0) model[0] = '\0';
            if (strcmp(run, "null") == 0) run[0] = '\0';
        }
        const run_state theirs = run_state_from_name(state);
        const bool busy = theirs != RUN_OFF && theirs != RUN_FAILED;
        const bool up = busy && target[0] && model[0] && strcmp(model, target) == 0
                        && theirs == RUN_READY && blend_way_matches(mode, tensor, role, helper);
        buf_puts(b, ",\"nodeId\":");
        json_escape(b, p->node_id[0] ? p->node_id : "");
        buf_printf(b, ",\"self\":false,\"online\":true,\"busy\":%s", busy ? "true" : "false");
        buf_puts(b, ",\"modelId\":");
        if (model[0]) json_escape(b, model); else buf_puts(b, "null");
        buf_puts(b, ",\"runId\":");
        if (run[0]) json_escape(b, run); else buf_puts(b, "null");
        buf_printf(b, ",\"state\":\"%s\"", state[0] ? state : "off");
        buf_puts(b, "}");
        return (busy ? 1 : 0) | (up ? BLEND_UP : 0);
    }
    buf_puts(b, ",\"self\":false,\"online\":false,\"busy\":false"
               ",\"modelId\":null,\"runId\":null,\"state\":\"off\"}");
    return 2;
}

void blend_entry_json(buf *b, const reg_entry *e, registry *reg) {
    const char *target = registry_value(e, "blend");
    const char *mode = registry_value(e, "mode");
    const reg_entry *model = target[0] ? registry_get(reg, target) : NULL;
    buf_puts(b, "{\"id\":");
    json_escape(b, e->id ? e->id : "");
    buf_puts(b, ",\"blend\":");
    json_escape(b, target);
    buf_puts(b, ",\"mode\":");
    json_escape(b, mode);
    buf_puts(b, ",\"machines\":[");
    int peerc = 0;
    peer *peers = peers_snapshot(&peerc);
    int named = 0, missing = 0, held = 0;
    bool up_all = true;
    const char *at = registry_value(e, "machines");
    while (at && *at) {
        while (*at == ' ' || *at == ',') at++;
        const char *begin = at;
        while (*at && *at != ',') at++;
        const char *end = at;
        while (end > begin && end[-1] == ' ') end--;
        if (end > begin) {
            char name[128];
            size_t j = 0;
            for (const char *c = begin; c < end && j + 1 < sizeof(name); c++) name[j++] = *c;
            name[j] = '\0';
            if (named) buf_puts(b, ",");
            const int what = blend_node_json(b, name, target, mode, peers, peerc);
            named++;
            if (what == 2) missing++;
            else if (what & 1) held++;
            if (!(what & BLEND_UP)) up_all = false;
        }
        if (*at == ',') at++;
    }
    buf_puts(b, "],\"status\":");
    if (!model)
        buf_puts(b, "\"absent\"");
    else if (missing)
        buf_puts(b, "\"degraded\"");
    else if (held)
        buf_puts(b, "\"busy\"");
    else
        buf_puts(b, "\"ready\"");
    buf_printf(b, ",\"running\":%s",
               named > 0 && up_all && model ? "true" : "false");
    buf_puts(b, "}");
    free(peers);
}

bool entry_companion_key(const char *key) {
    if (strcmp(key, "model") == 0) return false;
    for (int k = 0; k < SETTING_COUNT; k++) {
        const setting_def *d = &g_settings[k];
        if (d->kind == SET_FILE && strcmp(d->key, key) == 0) return setting_travels(d);
    }
    return false;
}

bool entry_companion_here(const char *value) {
    char path[MAX_PATH_LEN];
    struct stat st;
    entry_file_path(value, path, sizeof(path));
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, R_OK) == 0;
}

int companion_target(const char *id, const char *main, const char *key, const char *file,
                     companion_binding *binding, char *why, size_t why_cap) {
    registry reg;
    const bool loaded = registry_load(&reg, g_cfg.registry);
    const reg_entry *entry = registry_get(&reg, id);
    const char *model = registry_value(entry, "model");
    const char *value = registry_value(entry, key);
    int status = 200;
    if (!loaded) {
        snprintf(why, why_cap, "The model settings on this machine could not be read.");
        status = 500;
    } else if (strcmp(main, base_name(model)) != 0 || strcmp(file, base_name(value)) != 0 ||
               !entry_companion_here(model) || strlen(model) >= sizeof(binding->model) ||
               strlen(value) >= sizeof(binding->attachment)) {
        snprintf(why, why_cap, "The local model %s no longer has these file settings.", id);
        status = 404;
    } else {
        strcpy(binding->model, model);
        strcpy(binding->attachment, value);
    }
    registry_free(&reg);
    return status;
}

int companion_bind(const char *id, const char *key, const char *landed,
                   const companion_binding *binding, const struct stat *confirmed, char *why, size_t why_cap) {
    struct stat here;
    if (stat(landed, &here) != 0 || here.st_dev != confirmed->st_dev || here.st_ino != confirmed->st_ino) {
        snprintf(why, why_cap, "The confirmed copy of %s changed before it could be attached.", base_name(landed));
        return 422;
    }
    char configured[MAX_PATH_LEN];
    entry_file_path(binding->attachment, configured, sizeof(configured));
    const bool same_path = strcmp(configured, landed) == 0;
    if (!same_path) {
        if (lstat(configured, &here) == 0) {
            snprintf(why, why_cap, "An unverified copy appeared at the configured path for %s; the setting was not changed.",
                     base_name(landed));
            return 422;
        }
        if (errno != ENOENT && errno != ENOTDIR) {
            snprintf(why, why_cap, "The configured path for %s could not be checked.", base_name(landed));
            return 500;
        }
    }
    const char *replacement = same_path ? NULL : landed;
    const registry_file_result result = registry_rebind_file(g_cfg.registry, id, binding->model,
                                                            key, binding->attachment, replacement);
    if (result == REGISTRY_FILE_OK) return 200;
    if (result == REGISTRY_FILE_CHANGED) {
        snprintf(why, why_cap, "The local model %s no longer has these file settings.", id);
        return 404;
    }
    snprintf(why, why_cap, "The local model %s could not be attached to %s.", id, base_name(landed));
    return 500;
}

bool entry_missing_companions(const reg_entry *e, unsigned files, buf *out, char *first, size_t cap) {
    if (!e) return false;
    bool missing = false;
    for (int k = 0; k < SETTING_COUNT; k++) {
        const setting_def *d = &g_settings[k];
        if (d->kind != SET_FILE || !entry_companion_key(d->key) || !engine_opens_companion(files, d->key)) continue;
        const char *v = registry_value(e, d->key);
        if (!v[0] || entry_companion_here(v)) continue;
        const char *name = base_name(v);
        if (!missing) snprintf(first, cap, "%s", name);
        buf_puts(out, missing ? "," : "{");
        json_escape(out, d->key);
        buf_puts(out, ":");
        json_escape(out, name);
        missing = true;
    }
    if (missing) buf_puts(out, "}");
    return missing;
}
const char *model_setting(void *ctx, const char *key) {
    const char *v = registry_value((const reg_entry *)ctx, key);
    if (!v[0] || v[0] == '/') return v;
    for (int k = 0; k < SETTING_COUNT; k++) {
        if (g_settings[k].kind != SET_FILE || strcmp(g_settings[k].key, key) != 0) continue;
        static char resolved[8][MAX_PATH_LEN];
        static int next;
        char *out = resolved[next++ % 8];
        entry_file_path(v, out, MAX_PATH_LEN);
        return out;
    }
    return v;
}

int ttl_effective_seconds(const char *model_ttl) {
    if (ttl_digits(model_ttl)) return atoi(model_ttl);
    char machine_ttl[256] = "";
    const int i = engine_setting_index("ttl");
    if (i >= 0) {
        pthread_mutex_lock(&g_engine_mu);
        snprintf(machine_ttl, sizeof(machine_ttl), "%s", g_engine_values[i]);
        pthread_mutex_unlock(&g_engine_mu);
    }
    if (ttl_digits(machine_ttl)) return atoi(machine_ttl);
    return SUP_TTL_DEFAULT_SECONDS;
}

static bool sampling_number(const char *v) {
    if (!v || !v[0]) return false;
    char *end = NULL;
    const double d = strtod(v, &end);
    return end && *end == '\0' && isfinite(d) && d >= 0.0;
}

char *sampling_filled(const char *method, const char *path, const char *body,
                             size_t blen, size_t *out_len) {
    static const char *const all[] = { "temperature", "top_p", "top_k", "min_p", NULL };
    static const char *const msgs[] = { "temperature", "top_p", "top_k", NULL };
    static const char *const resp[] = { "temperature", "top_p", NULL };
    if (!body || !blen || strcmp(method, "POST") != 0) return NULL;
    const size_t plen = strcspn(path, "?");
    const char *const *keys =
        plen == 20 && !strncmp(path, "/v1/chat/completions", plen) ? all :
        plen == 15 && !strncmp(path, "/v1/completions", plen) ? all :
        plen == 12 && !strncmp(path, "/v1/messages", plen) ? msgs :
        plen == 13 && !strncmp(path, "/v1/responses", plen) ? resp : NULL;
    if (!keys) return NULL;
    size_t open = 0;
    while (open < blen && isspace((unsigned char)body[open])) open++;
    if (open >= blen || body[open] != '{') return NULL;
    char model[128], arch[32];
    pthread_mutex_lock(&g_instance_mu);
    snprintf(model, sizeof(model), "%s", g_instance.model_id);
    snprintf(arch, sizeof(arch), "%s", g_instance.arch);
    pthread_mutex_unlock(&g_instance_mu);
    registry reg = {0};
    const reg_entry *e = model[0] && registry_load(&reg, g_cfg.registry) ? registry_get(&reg, model) : NULL;
    buf add = {0};
    for (int k = 0; keys[k]; k++) {
        if (json_top_has(body, blen, keys[k])) continue;
        char v[64] = "";
        if (e) snprintf(v, sizeof(v), "%s", registry_value(e, keys[k]));
        if (!v[0]) engine_setting_copy(keys[k], v, sizeof(v));
        if (!v[0]) {
            const char *maker = engine_recommended_sampling(arch, keys[k]);
            if (maker) snprintf(v, sizeof(v), "%s", maker);
        }
        if (!sampling_number(v)) continue;
        buf_printf(&add, "\"%s\":%s,", keys[k], v);
    }
    registry_free(&reg);
    if (!add.len) { buf_free(&add); return NULL; }
    size_t after = open + 1;
    while (after < blen && isspace((unsigned char)body[after])) after++;
    if (after < blen && body[after] == '}') add.len--;
    buf out = {0};
    buf_append(&out, body, open + 1);
    buf_append(&out, add.ptr, add.len);
    buf_append(&out, body + open + 1, blen - open - 1);
    buf_free(&add);
    *out_len = out.len;
    return out.ptr;
}

bool flag_is_known(const char *a) {
    static const char *const known[] = {
        "--host", "--port", "--dashboard-dir", "--console-dir", "--models-dir",
        "--registry", "--log", "--self", "--chdir", "--downloader", "--app-bundle",
        "--install-root", "--service", "--nodes-file", "--ready-timeout",
        "--stream-idle", "--bench-quiet", "--allow-control", "--advertise", "--no-advertise",
        "--no-peers", "--supervise", "--cors", "--child-arg", "--child-log",
        "--child-timeout", "--lost-after", "--release-base", "--release-requirement", "--log-rotate-bytes",
    };
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++)
        if (strcmp(a, known[i]) == 0) return true;
    return false;
}
