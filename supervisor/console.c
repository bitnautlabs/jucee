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

#include "console.h"

#include "access.h"

#include "bench.h"

#include "cluster.h"

#include "launch.h"

#include "metrics.h"

#include "relay.h"

#include "settings.h"
#include "share.h"

#include "setup.h"

#include "status.h"

#include "supervisor.h"

#include "tensor.h"

#include "update.h"

#include "util.h"

static long g_state_seq = 0;

static pthread_once_t g_rdma_once = PTHREAD_ONCE_INIT;

sup_g_account g_account;

sup_g_release g_release = {.mu = PTHREAD_MUTEX_INITIALIZER};

#define CONSOLE_CSP "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; " \
                    "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; object-src 'none'; " \
                    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"

static void payload_replaced_fields(buf *b);
void payload_supervisor(buf *b);
void payload_partials(buf *b);
void payload_peer_links(buf *b);
void payload_download(buf *b);
void payload_pull(buf *b);
void payload_state_fallback(buf *b);
static void payload_events_fallback(buf *b);
void relay_or_own_page(int cfd, const char *method, const char *path,
                              int no_model_status);
static void payload_pull_json(buf *b);
void payload_slices(buf *b);
void payload_release_fields(buf *b);
static void inject_version(buf *page, const char *version);
void serve_static(int fd, const char *rel);
void payload_bench_sets(buf *b);
static void payload_bench_brief(buf *b);
void payload_bench_results(buf *b, bool all, int limit);

static void payload_replaced_fields(buf *b) {
    bool replaced = false;
    const char *self = _dyld_get_image_name(0);
    if (self && self[0] && g_proc_started > 0) {
        struct stat st;
        if (stat(self, &st) == 0 && (double)st.st_mtime > g_proc_started + 2.0)
            replaced = true;
    }
    bool app_bundle = false;
    if (g_cfg.app_bundle[0]) {
        struct stat st;
        app_bundle = stat(g_cfg.app_bundle, &st) == 0 && S_ISREG(st.st_mode)
                     && st.st_size > 0;
    }
    buf_puts(b, ",\"replaced\":");
    buf_puts(b, replaced ? "true" : "false");
    buf_puts(b, ",\"appBundle\":");
    buf_puts(b, app_bundle ? "true" : "false");
}

static uint64_t fnv1a_mix(uint64_t h, const void *data, size_t len) {
    const unsigned char *p = data;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t models_slice_cache_bytes(const char *dir) {
    if (!dir || !dir[0]) return 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    uint64_t fp_sum = 0, fp_xor = 0;
    size_t count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const size_t len = strlen(de->d_name);
        if (len < 7 || strcmp(de->d_name + len - 6, ".slice") != 0) continue;
        char path[MAX_PATH_LEN], mpath[MAX_PATH_LEN];
        const int n = snprintf(path, sizeof(path), "%s/%.*s", dir, (int)(len - 6), de->d_name);
        const int mn = snprintf(mpath, sizeof(mpath), "%s/%s", dir, de->d_name);
        if (n <= 0 || (size_t)n + 6 >= sizeof(path) || mn <= 0 || (size_t)mn >= sizeof(mpath)) continue;
        struct stat st, mst;
        if (stat(mpath, &mst) != 0 || stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_blocks <= 0) continue;
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_mix(h, de->d_name, len);
        h = fnv1a_mix(h, &mst.st_ino, sizeof(mst.st_ino));
        h = fnv1a_mix(h, &mst.st_mtimespec, sizeof(mst.st_mtimespec));
        h = fnv1a_mix(h, &mst.st_size, sizeof(mst.st_size));
        h = fnv1a_mix(h, &st.st_ino, sizeof(st.st_ino));
        h = fnv1a_mix(h, &st.st_mtimespec, sizeof(st.st_mtimespec));
        h = fnv1a_mix(h, &st.st_blocks, sizeof(st.st_blocks));
        fp_sum += h;
        fp_xor ^= h;
        count++;
    }
    closedir(d);
    if (count == 0) return 0;

    static pthread_mutex_t cache_mu = PTHREAD_MUTEX_INITIALIZER;
    static char cache_dir[MAX_PATH_LEN];
    static uint64_t cache_sum = 0, cache_xor = 0, cache_total = 0;
    static size_t cache_count = 0;
    static bool cache_valid = false;

    pthread_mutex_lock(&cache_mu);
    if (cache_valid && cache_count == count && cache_sum == fp_sum && cache_xor == fp_xor &&
        strcmp(cache_dir, dir) == 0) {
        const uint64_t hit = cache_total;
        pthread_mutex_unlock(&cache_mu);
        return hit;
    }
    pthread_mutex_unlock(&cache_mu);

    d = opendir(dir);
    if (!d) return 0;
    slice_manifest *m = calloc(1, sizeof(*m));
    uint64_t total = 0;
    while (m && (de = readdir(d)) != NULL) {
        const size_t len = strlen(de->d_name);
        if (len < 7 || strcmp(de->d_name + len - 6, ".slice") != 0) continue;
        char path[MAX_PATH_LEN];
        const int n = snprintf(path, sizeof(path), "%s/%.*s", dir, (int)(len - 6), de->d_name);
        if (n <= 0 || (size_t)n + 6 >= sizeof(path)) continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_blocks <= 0) continue;
        if (!slice_load(path, m)) continue;
        if (slice_identity_is_content(m->identity)) continue;
        bool has_layer = false;
        for (int i = 0; i < m->count && !has_layer; i++)
            if (strcmp(m->r[i].label, "header") != 0) has_layer = true;
        if (has_layer) total += (uint64_t)st.st_blocks * 512ULL;
    }
    free(m);
    closedir(d);

    pthread_mutex_lock(&cache_mu);
    snprintf(cache_dir, sizeof(cache_dir), "%s", dir);
    cache_sum = fp_sum;
    cache_xor = fp_xor;
    cache_count = count;
    cache_total = total;
    cache_valid = true;
    pthread_mutex_unlock(&cache_mu);
    return total;
}

void payload_supervisor(buf *b) {
    host_metrics m;
    host_read_cached(&m);
    buf_puts(b, "{\"role\":\"supervisor\",\"loaded\":false,\"nodeId\":");
    json_escape(b, g_node.node_id);
    CFStringRef local_name = SCDynamicStoreCopyLocalHostName(NULL);
    if (local_name) {
        char host[256];
        if (CFStringGetCString(local_name, host, sizeof(host) - sizeof(".local"), kCFStringEncodingUTF8)
            && host[0]) {
            strlcat(host, ".local", sizeof(host));
            buf_puts(b, ",\"apiHost\":");
            json_escape(b, host);
        }
        CFRelease(local_name);
    }
    {
        char chost[64] = "";
        long cepoch = 0;
        bool cactive = false, cconflict = false;
        cluster_host_status(chost, sizeof(chost), &cepoch, &cactive, &cconflict);
        buf_puts(b, ",\"clusterHost\":");
        json_escape(b, chost);
        buf_printf(b, ",\"clusterHostEpoch\":%ld,\"clusterHostActive\":%s",
                   cepoch, cactive ? "true" : "false");
        if (cconflict) buf_puts(b, ",\"clusterHostConflict\":true");
    }
    buf_printf(b, ",\"communityUploadEpoch\":%ld", community_upload_policy_epoch());
    {
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        buf_puts(b, keyed ? ",\"clusterKeyed\":true" : ",\"clusterKeyed\":false");
        if (keyed) buf_printf(b, ",\"apiKeyEpoch\":%ld", cluster_epoch());
    }
    pthread_once(&g_rdma_once, rdma_read);
    if (g_rdma_status[0]) {
        buf_puts(b, ",\"rdma\":{\"status\":");
        json_escape(b, g_rdma_status);
        if (g_rdma_devices >= 0) buf_printf(b, ",\"devices\":%d", g_rdma_devices);
        buf_puts(b, "}");
    }
    {
        const int tb = __atomic_load_n(&g_tb_ready, __ATOMIC_RELAXED);
        if (tb >= 0) buf_printf(b, ",\"thunderbolt\":{\"ready\":%s}", tb ? "true" : "false");
    }
    if (__atomic_load_n(&g_local_net_blocked, __ATOMIC_RELAXED))
        buf_puts(b, ",\"localNetworkBlocked\":true");
    if (__atomic_load_n(&g_firewall_blocked, __ATOMIC_RELAXED)) {
        buf_puts(b, ",\"firewallBlocked\":true");
        if (g_engine[0]) {
            buf_puts(b, ",\"firewallEnginePath\":");
            json_escape(b, g_engine);
        }
    }
    pthread_mutex_lock(&g_account_mu);
    if (g_account.status[0]) {
        buf_puts(b, ",\"account\":{\"status\":");
        json_escape(b, g_account.status);
        buf_puts(b, ",\"cluster\":");
        json_escape(b, g_account.cluster);
        if (g_account.proof[0]) {
            buf_puts(b, ",\"proof\":");
            json_escape(b, g_account.proof);
        }
        buf_puts(b, "}");
    }
    pthread_mutex_unlock(&g_account_mu);
    buf_puts(b, ",\"node\":");
    payload_node(b);
    payload_tp_balance(b);
    {
        char run_model[128] = "";
        pthread_mutex_lock(&g_instance_mu);
        if (g_instance.tensor_parallel && g_instance.state != RUN_OFF)
            snprintf(run_model, sizeof(run_model), "%s", g_instance.model_id);
        pthread_mutex_unlock(&g_instance_mu);
        tp_split_json(b, run_model);
    }
    payload_stage_rates(b);
    buf_puts(b, ",\"self\":");
    json_escape(b, g_cfg.self_cmd);
    buf_puts(b, ",\"registryPath\":");
    json_escape(b, g_cfg.registry);
    buf_puts(b, ",\"modelsDir\":");
    json_escape(b, g_cfg.models_dir);
    buf_puts(b, ",\"logPath\":");
    json_escape(b, g_cfg.log_path);
    {
        char digest[32];
        registry_digest(digest, sizeof(digest));
        buf_puts(b, ",\"registry\":");
        json_escape(b, digest);
        buf_puts(b, ",\"knownRuns\":");
        known_runs_json(b);
        here_digest(digest, sizeof(digest));
        buf_puts(b, ",\"here\":");
        json_escape(b, digest);
        buf_puts(b, ",\"slicedHere\":");
        sliced_here_json(b);
    }
    payload_replaced_fields(b);
    buf_puts(b, ",\"build\":{\"git\":");
    json_escape(b, SUP_NAME "-" SUP_VERSION);
    buf_puts(b, ",\"time\":");
    time_t built = (time_t)SUP_BUILD_EPOCH;
    char stamp[64];
    struct tm tm;
    localtime_r(&built, &tm);
    strftime(stamp, sizeof(stamp), "%b %d %Y %H:%M:%S", &tm);
    json_escape(b, stamp);
    buf_printf(b, ",\"epoch\":%lld", (long long)built);
    if (g_app_version[0]) {
        buf_puts(b, ",\"app\":");
        json_escape(b, g_app_version);
    }
    buf_puts(b, "}");
    payload_release_fields(b);
    payload_notice_fields(b);
    {
        const time_t held = update_hold_until();
        if (held) buf_printf(b, ",\"updateHeldUntil\":%lld", (long long)held);
    }
    {
        char by[128] = "";
        const time_t held = load_hold_until(by, sizeof(by));
        if (held) {
            buf_printf(b, ",\"loadHeldUntil\":%lld", (long long)held);
            buf_puts(b, ",\"loadHeldBy\":");
            json_escape(b, by);
            if (load_hold_waiting_idle()) buf_puts(b, ",\"loadHeldWaiting\":true");
        }
    }
    {
        char kv[64];
        engine_setting_copy("kv_mem_cache", kv, sizeof(kv));
        if (kv[0]) {
            buf_puts(b, ",\"kvMemCache\":");
            json_escape(b, kv);
        }
    }
    {
        char bs[32];
        engine_setting_copy("batched_session", bs, sizeof(bs));
        const long n = bs[0] ? strtol(bs, NULL, 10) : 0;
        if (bs[0]) buf_printf(b, ",\"batchedSession\":%ld", n > 0 ? n : 0);
    }
    buf_puts(b, ",\"metrics\":");
    metrics_json(b);
    payload_bench_brief(b);
    buf_puts(b, ",\"childArgs\":[],\"allowControl\":");
    buf_puts(b, g_cfg.allow_control ? "true" : "false");
    buf_printf(b, ",\"childPort\":%d,\"readyTimeoutSeconds\":%d",
               g_instance.port, g_cfg.ready_timeout);
    buf_puts(b, ",\"host\":{\"memoryAvailableBytes\":");
    if (m.have_memory) buf_printf(b, "%llu", (unsigned long long)m.available);
    else buf_puts(b, "null");
    buf_puts(b, ",\"memoryUsedBytes\":");
    if (m.have_memory) buf_printf(b, "%llu", (unsigned long long)m.used);
    else buf_puts(b, "null");
    buf_printf(b, ",\"memoryPhysicalBytes\":%llu,\"memoryUsableBytes\":%llu,\"load1m\":%.2f,"
                  "\"diskFreeBytes\":%llu,\"diskTotalBytes\":%llu,"
                  "\"gpuBudgetBytes\":%llu,\"workingSetBytes\":%llu",
               (unsigned long long)m.physical, (unsigned long long)m.usable, m.load1,
               (unsigned long long)m.disk_free, (unsigned long long)m.disk_total,
               (unsigned long long)m.gpu_budget, (unsigned long long)metal_working_set_bytes());
    {
        struct statvfs models_vfs;
        struct statfs models_fs;
        const char *test_df = getenv("JUCEE_TEST_DISK_FREE");
        if (test_df && test_df[0]) {
            buf_printf(b, ",\"modelsDiskFreeBytes\":%llu,\"modelsSliceCacheBytes\":%llu,\"modelsDiskFloorBytes\":0",
                       strtoull(test_df, NULL, 10),
                       (unsigned long long)models_slice_cache_bytes(g_cfg.models_dir));
        } else if (g_cfg.models_dir[0] && statvfs(g_cfg.models_dir, &models_vfs) == 0) {
            const unsigned long long floor_b = statfs(g_cfg.models_dir, &models_fs) == 0 ? slice_disk_floor(&models_fs) : 0;
            buf_printf(b, ",\"modelsDiskFreeBytes\":%llu,\"modelsSliceCacheBytes\":%llu,\"modelsDiskFloorBytes\":%llu",
                       (unsigned long long)models_vfs.f_bavail * (unsigned long long)models_vfs.f_frsize,
                       (unsigned long long)models_slice_cache_bytes(g_cfg.models_dir),
                       floor_b);
        }
    }
    {
        uint64_t ceiling = 0, ram_ceiling = 0;
        memory_ceilings_bytes(&m, &ceiling, &ram_ceiling);
        const uint64_t sys_wired = __atomic_load_n(&g_system_wired, __ATOMIC_RELAXED);
        const uint64_t sys_app = __atomic_load_n(&g_system_app, __ATOMIC_RELAXED);
        buf_puts(b, ",\"memoryCeilingBytes\":");
        if (ceiling) buf_printf(b, "%llu", (unsigned long long)ceiling); else buf_puts(b, "null");
        buf_puts(b, ",\"streamingBudgetBytes\":");
        buf_printf(b, "%llu", (unsigned long long)streaming_memory_budget_bytes(&m));
        buf_puts(b, ",\"memoryRamCeilingBytes\":");
        if (ram_ceiling) buf_printf(b, "%llu", (unsigned long long)ram_ceiling); else buf_puts(b, "null");
        buf_printf(b, ",\"memoryGuard\":\"%s\"", memory_guard_aggressive() ? "aggressive" : "balanced");
        buf_puts(b, ",\"systemWiredBytes\":");
        if (sys_wired) buf_printf(b, "%llu", (unsigned long long)sys_wired); else buf_puts(b, "null");
        buf_puts(b, ",\"systemAppBytes\":");
        if (sys_wired) buf_printf(b, "%llu", (unsigned long long)sys_app); else buf_puts(b, "null");
        buf_puts(b, ",\"memoryGuardAvailableBytes\":");
        if (m.have_memory) buf_printf(b, "%llu", (unsigned long long)memory_guard_available_bytes(&m));
        else buf_puts(b, "null");
    }
    buf_puts(b, ",\"interfaces\":");
    payload_interfaces_cached(b);
    buf_puts(b, ",\"cpuUsagePercent\":");
    if (m.cpu_pct >= 0.0) buf_printf(b, "%.1f", m.cpu_pct); else buf_puts(b, "null");
    buf_puts(b, ",\"gpuUsagePercent\":");
    if (m.gpu_pct >= 0.0) buf_printf(b, "%.1f", m.gpu_pct); else buf_puts(b, "null");
    buf_puts(b, ",\"powerWatts\":");
    if (m.power_w >= 0.0) buf_printf(b, "%.1f", m.power_w); else buf_puts(b, "null");
    buf_puts(b, ",\"cpuPowerWatts\":");
    if (m.cpu_power_w >= 0.0) buf_printf(b, "%.1f", m.cpu_power_w); else buf_puts(b, "null");
    buf_puts(b, ",\"gpuPowerWatts\":");
    if (m.gpu_power_w >= 0.0) buf_printf(b, "%.1f", m.gpu_power_w); else buf_puts(b, "null");
    buf_puts(b, ",\"cpuTempC\":");
    if (m.cpu_temp_c >= 0.0) buf_printf(b, "%.1f", m.cpu_temp_c); else buf_puts(b, "null");
    buf_puts(b, ",\"gpuTempC\":");
    if (m.gpu_temp_c >= 0.0) buf_printf(b, "%.1f", m.gpu_temp_c); else buf_puts(b, "null");
    buf_puts(b, ",\"gpuClockMHz\":");
    if (m.gpu_clock_mhz > 0.0) buf_printf(b, "%.0f", m.gpu_clock_mhz); else buf_puts(b, "null");
    {
        double clamped_mhz = -1.0, max_mhz = -1.0, clamped_temp = -1.0;
        buf_puts(b, ",\"gpuClamped\":");
        if (gpu_clamped_read(&clamped_mhz, &max_mhz, &clamped_temp)) {
            buf_printf(b, "{\"clockMHz\":%.0f,\"maxMHz\":%.0f,\"tempC\":", clamped_mhz, max_mhz);
            if (clamped_temp >= 0.0) buf_printf(b, "%.1f", clamped_temp); else buf_puts(b, "null");
            buf_puts(b, "}");
        } else {
            buf_puts(b, "null");
        }
    }
    buf_puts(b, "}");
    buf_puts(b, ",\"pull\":");
    payload_pull_json(b);
    buf_puts(b, ",\"instance\":");
    instance_json(b);
    buf_puts(b, "}");
}

void payload_partials(buf *b) {
    buf_puts(b, "{\"partials\":[");
    DIR *d = opendir(g_cfg.models_dir);
    bool first = true;
    struct dirent *de;
    while (d && (de = readdir(d)) != NULL) {
        char base[512];
        const char *suffix = partial_suffix(de->d_name, base, sizeof(base));
        if (!suffix || !base[0]) continue;
        char path[MAX_PATH_LEN];
        snprintf(path, sizeof(path), "%s/%s", g_cfg.models_dir, de->d_name);
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (partial_writing(base, path)) continue;
        long long total = 0;
        if (strcmp(suffix, ".part") == 0) {
            char tpath[MAX_PATH_LEN];
            snprintf(tpath, sizeof(tpath), "%s.total", path);
            FILE *f = fopen(tpath, "r");
            if (f) { if (fscanf(f, "%lld", &total) != 1) total = 0; fclose(f); }
        }
        char id[128] = "";
        const bool listed = partial_catalog_id(base, id, sizeof(id));
        const char *kind = strcmp(suffix, ".partial") == 0 ? "conversion"
            : (total > 0 || listed || strcmp(suffix, ".part") != 0) ? "download" : "transfer";
        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_puts(b, "{\"file\":");
        json_escape(b, de->d_name);
        buf_puts(b, ",\"base\":");
        json_escape(b, base);
        buf_puts(b, ",\"kind\":");
        json_escape(b, kind);
        buf_printf(b, ",\"bytes\":%lld,\"modifiedAt\":%lld", (long long)st.st_size, (long long)st.st_mtime);
        if (total > 0) buf_printf(b, ",\"totalBytes\":%lld", total);
        if (listed && strcmp(kind, "download") == 0) {
            buf_puts(b, ",\"catalogId\":");
            json_escape(b, id);
        }
        buf_puts(b, "}");
    }
    if (d) closedir(d);
    d = opendir(g_cfg.models_dir);
    while (d && (de = readdir(d)) != NULL) {
        const size_t nlen = strlen(de->d_name);
        if (nlen <= 11 || strcmp(de->d_name + nlen - 11, ".split.json") != 0) continue;
        char path[MAX_PATH_LEN];
        snprintf(path, sizeof(path), "%s/%s", g_cfg.models_dir, de->d_name);
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        buf raw = {0};
        if (!read_file(path, &raw) || !raw.ptr) { buf_free(&raw); continue; }
        jv *doc = jv_parse(raw.ptr);
        buf_free(&raw);
        if (!doc) continue;
        const char *sid = jv_s(jv_get(doc, "id"));
        const char *output = jv_s(jv_get(doc, "output"));
        bool active_now = false;
        pthread_mutex_lock(&g_dl.mu);
        if (g_dl.active && g_dl.split && sid[0] && strcmp(g_dl.id, sid) == 0) active_now = true;
        pthread_mutex_unlock(&g_dl.mu);
        if (active_now || !output[0]) { jv_free(doc); continue; }
        char sfile[512];
        snprintf(sfile, sizeof(sfile), "%s.split", output);
        const long long bytes = (long long)jv_num(jv_get(doc, "bytes"), 0);
        const long long total = (long long)jv_num(jv_get(doc, "totalBytes"), 0);
        const long long mod = (long long)jv_num(jv_get(doc, "modifiedAt"), (double)st.st_mtime);
        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_puts(b, "{\"file\":");
        json_escape(b, sfile);
        buf_puts(b, ",\"base\":");
        json_escape(b, output);
        buf_puts(b, ",\"kind\":\"split\",\"grouped\":true");
        buf_printf(b, ",\"bytes\":%lld,\"modifiedAt\":%lld", bytes, mod);
        if (total > 0) buf_printf(b, ",\"totalBytes\":%lld", total);
        if (sid[0]) {
            buf_puts(b, ",\"catalogId\":");
            json_escape(b, sid);
        }
        const char *smode = jv_s(jv_get(doc, "mode"));
        if (smode[0]) {
            buf_puts(b, ",\"mode\":");
            json_escape(b, smode);
        }
        const jv *mids = jv_get(doc, "memberIds");
        if (jv_is_arr(mids) && jv_len(mids) > 0) {
            buf_puts(b, ",\"memberIds\":[");
            for (int i = 0; i < jv_len(mids); i++) {
                if (i) buf_putc_write(b, ',');
                json_escape(b, jv_s(jv_at(mids, i)));
            }
            buf_putc_write(b, ']');
        }
        const jv *nodes = jv_get(doc, "nodes");
        if (jv_is_arr(nodes) && jv_len(nodes) > 0) {
            buf_puts(b, ",\"nodes\":[");
            for (int i = 0; i < jv_len(nodes); i++) {
                if (i) buf_putc_write(b, ',');
                json_escape(b, jv_s(jv_at(nodes, i)));
            }
            buf_putc_write(b, ']');
        }
        buf_puts(b, "}");
        jv_free(doc);
    }
    if (d) closedir(d);
    buf_puts(b, "]}");
}

void payload_peer_links(buf *b) {
    buf_puts(b, "{\"thisNode\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"links\":[");
    bool first = true;
    int count = 0;
    peer *snap = peers_snapshot(&count);
    for (int i = 0; i < count; i++) {
        const peer *p = &snap[i];
        if (!p->node_id[0] || !p->member) continue;
        if (!first) buf_puts(b, ",");
        first = false;
        buf_puts(b, "{\"nodeId\":");
        json_escape(b, p->node_id);
        buf_puts(b, ",\"answered\":");
        buf_puts(b, p->answered ? "true" : "false");
        buf_puts(b, ",\"offline\":");
        buf_puts(b, p->offline ? "true" : "false");
        buf_puts(b, ",\"rttMs\":");
        if (p->answered) buf_printf(b, "%.2f", p->rtt_ms); else buf_puts(b, "null");
        put_cables(b, p->cables, p->answered ? p->cable_count : 0);
        buf_puts(b, "}");
    }
    free(snap);
    buf_puts(b, "]}");
}

void payload_download(buf *b) {
    long long have = 0, total = 0;
    pthread_mutex_lock(&g_dl.mu);
    const bool fetching = g_dl.active;
    const bool is_split = g_dl.split;
    const pid_t fetch_pid = g_dl.pid;
    const int fetch_gen = g_dl.generation;
    char fetch_id[128];
    snprintf(fetch_id, sizeof(fetch_id), "%s", g_dl.id);
    if (is_split) {
        have = g_dl.split_have;
        total = g_dl.split_total;
    }
    pthread_mutex_unlock(&g_dl.mu);
    if (fetching && !is_split) {
        int count = 0;
        const catalog_item *items = catalog_lock(&count);
        const catalog_item *it = catalog_find(items, count, fetch_id);
        const long long named = it ? download_package_bytes(items, count, it, &total) : 0;
        catalog_unlock();
        long long cache_writing = 0;
        const long long writing = download_bytes_written(fetch_pid, &cache_writing);
        const long long combined = named + cache_writing;
        have = writing > combined ? writing : combined;
        if (total > 0 && have > total) have = total;
    }
    pthread_mutex_lock(&g_dl.mu);
    const bool same_fetch = g_dl.active && g_dl.generation == fetch_gen;
    if (same_fetch) {
        if (have > g_dl.have_seen) g_dl.have_seen = have;
        else have = g_dl.have_seen;
    } else if (g_dl.generation != fetch_gen) {
        have = g_dl.active ? g_dl.have_seen : 0;
        total = 0;
    }
    if (same_fetch && have > 0) {
        const double at = now_sec();
        if (g_dl.sample_at > 0) {
            const double span = at - g_dl.sample_at;
            if (span >= 1.0) {
                const double seen = (double)(have - g_dl.sample_bytes) / span;
                const double positive = seen > 0 ? seen : 0;
                g_dl.rate = g_dl.rate > 0 ? g_dl.rate * 0.6 + positive * 0.4 : positive;
                g_dl.sample_at = at;
                g_dl.sample_bytes = have;
            }
        } else {
            g_dl.sample_at = at;
            g_dl.sample_bytes = have;
        }
    }
    if (!g_dl.active && g_dl.queue_n > 0) {
        buf_puts(b, "{\"state\":\"queued\",\"active\":false,\"id\":");
        json_escape(b, g_dl.queue[0]);
        buf_puts(b, ",\"stage\":\"waiting for model unload\",\"error\":null,"
                    "\"percent\":null,\"exitCode\":null,\"registered\":false,"
                    "\"seconds\":0,\"paused\":false,\"bytesPerSecond\":null,"
                    "\"have\":0,\"total\":0,\"interrupted\":false,\"queue\":[");
        for (int q = 0; q < g_dl.queue_n; q++) {
            if (q) buf_putc_write(b, ',');
            json_escape(b, g_dl.queue[q]);
        }
        buf_puts(b, "]}");
        pthread_mutex_unlock(&g_dl.mu);
        return;
    }
    if (!g_dl.active && g_dl.queue_n == 0) {
        pthread_mutex_unlock(&g_dl.mu);
        if (split_handoff_payload(b)) return;
        pthread_mutex_lock(&g_dl.mu);
    }
    const bool paused = g_dl.active && (g_dl.split ? g_dl.paused : download_is_paused(g_dl.pid));
    double seconds = g_dl.active && g_dl.started_at > 0 ? now_sec() - g_dl.started_at
                     : (g_dl.started_at > 0 ? g_dl.started_at : 0.0);
    buf_puts(b, "{\"state\":");
    json_escape(b, g_dl.state);
    buf_puts(b, ",\"active\":");
    buf_puts(b, g_dl.active ? "true" : "false");
    buf_puts(b, ",\"id\":");
    if (g_dl.id[0]) json_escape(b, g_dl.id); else buf_puts(b, "null");
    buf_puts(b, ",\"label\":");
    if (g_dl.label[0]) json_escape(b, g_dl.label); else buf_puts(b, "null");
    buf_puts(b, ",\"directory\":");
    if (g_dl.id[0]) json_escape(b, g_cfg.models_dir); else buf_puts(b, "null");
    buf_puts(b, ",\"percent\":");
    if (g_dl.have_percent) buf_printf(b, "%d", g_dl.percent); else buf_puts(b, "null");
    buf_puts(b, ",\"stage\":");
    if (g_dl.stage[0]) json_escape(b, g_dl.stage); else buf_puts(b, "null");
    buf_puts(b, ",\"error\":");
    if (g_dl.error[0]) json_escape(b, g_dl.error); else buf_puts(b, "null");
    buf_puts(b, ",\"exitCode\":");
    if (!g_dl.active && g_dl.exit_code >= 0) buf_printf(b, "%d", g_dl.exit_code);
    else buf_puts(b, "null");
    buf_printf(b, ",\"registered\":%s,\"seconds\":%.1f",
               g_dl.registered ? "true" : "false", seconds);
    buf_puts(b, ",\"paused\":");
    buf_puts(b, paused ? "true" : "false");
    if (g_dl.split) {
        buf_puts(b, ",\"split\":true");
        if (g_dl.waiting_for[0]) {
            buf_puts(b, ",\"waitingFor\":");
            json_escape(b, g_dl.waiting_for);
        }
        if (g_dl.split_summary[0]) {
            buf_puts(b, ",\"summary\":");
            json_escape(b, g_dl.split_summary);
        }
    }
    buf_puts(b, ",\"bytesPerSecond\":");
    if (g_dl.active && !paused && g_dl.rate > 0) buf_printf(b, "%.0f", g_dl.rate);
    else buf_puts(b, "null");
    buf_printf(b, ",\"have\":%lld,\"total\":%lld,\"interrupted\":false,\"queue\":[",
               have, total);
    for (int q = 0; q < g_dl.queue_n; q++) {
        if (q) buf_putc_write(b, ',');
        json_escape(b, g_dl.queue[q]);
    }
    buf_puts(b, "]}");
    pthread_mutex_unlock(&g_dl.mu);
}

void payload_pull(buf *b) { payload_pull_json(b); }

void payload_state_fallback(buf *b) {
    run_state state = RUN_OFF;
    char model_id[128], last_error[512];
    int port, pid = 0, inst_ctx = 0;
    double started_at, uptime = 0.0;
    pthread_mutex_lock(&g_instance_mu);
    state = g_instance.state;
    snprintf(model_id, sizeof(model_id), "%s", g_instance.model_id);
    snprintf(last_error, sizeof(last_error), "%s", g_instance.last_error);
    port = g_instance.port;
    pid = g_instance.pid > 0 ? (int)g_instance.pid : 0;
    inst_ctx = g_instance.ctx;
    started_at = g_instance.started_at;
    if (started_at > 0) uptime = now_sec() - started_at;
    g_state_seq++;
    long seq = g_state_seq;
    __typeof__(g_tp_link) tp_snap = g_tp_link;
    const bool tp_live = g_instance.tensor_parallel &&
        run_state_up(g_instance.state);
    __typeof__(g_pipe_link) pipe_snap = g_pipe_link;
    const bool pipe_live = !g_instance.tensor_parallel && g_instance.role[0] &&
        run_state_up(g_instance.state);
    pthread_mutex_unlock(&g_instance_mu);

    char path[512] = "", ctx_text[32] = "";
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *e = model_id[0] ? registry_get(&reg, model_id) : NULL;
    if (e) {
        snprintf(path, sizeof(path), "%s", kv(e, "model"));
        snprintf(ctx_text, sizeof(ctx_text), "%s", kv(e, "ctx"));
    }
    registry_free(&reg);

    buf_printf(b, "{\"seq\":%ld,\"updatedAt\":%.1f,\"nodeId\":", seq, now_sec());
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"topology\":{\"nodes\":[");
    json_escape(b, g_node.node_id);
    buf_puts(b, "],\"connections\":{");
    if (tp_snap.active && tp_snap.transport[0] && tp_live) {
        bool first = true;
        for (int i = 0; i < tp_snap.peer_count; i++) {
            char peer_id[64] = "";
            if (!peer_node_for_host(tp_snap.peer_host[i], peer_id, sizeof(peer_id))) continue;
            if (first) { json_escape(b, g_node.node_id); buf_puts(b, ":{"); }
            else buf_puts(b, ",");
            first = false;
            json_escape(b, peer_id);
            buf_puts(b, ":[{\"transport\":");
            json_escape(b, tp_snap.transport);
            if (strcmp(tp_snap.transport, "rdma") == 0 && tp_snap.device[0]) {
                buf_puts(b, ",\"sourceRdmaIface\":");
                json_escape(b, tp_snap.device);
            }
            buf_puts(b, "}]");
        }
        if (!first) buf_puts(b, "}");
    }
    if (pipe_live && pipe_snap.count > 0) {
        bool first = true;
        for (int i = 0; i < pipe_snap.count; i++) {
            char peer_id[64] = "";
            if (!peer_node_for_host(pipe_snap.peer_host[i], peer_id, sizeof(peer_id))) continue;
            if (first) { json_escape(b, g_node.node_id); buf_puts(b, ":{"); }
            else buf_puts(b, ",");
            first = false;
            json_escape(b, peer_id);
            buf_puts(b, pipe_snap.rdma ? ":[{\"transport\":\"rdma\",\"pipeline\":true,\"via\":"
                                      : ":[{\"transport\":\"tcp\",\"pipeline\":true,\"via\":");
            json_escape(b, pipe_snap.via[i]);
            buf_puts(b, ",\"port\":");
            json_escape(b, pipe_snap.port[i]);
            if (pipe_snap.rdma && pipe_snap.cables) buf_printf(b, ",\"cables\":%u", pipe_snap.cables);
            buf_puts(b, "}]");
        }
        if (!first) buf_puts(b, "}");
    }
    buf_puts(b, "}},\"nodeIdentities\":{");
    json_escape(b, g_node.node_id);
    buf_puts(b, ":{\"friendlyName\":");
    json_escape(b, g_node.friendly_name);
    buf_puts(b, ",\"modelId\":");
    json_escape(b, g_node.model_id);
    buf_puts(b, ",\"chipId\":");
    json_escape(b, g_node.chip_id);
    if (g_node.product_name[0]) {
        buf_puts(b, ",\"productName\":");
        json_escape(b, g_node.product_name);
    }
    buf_puts(b, ",\"osVersion\":");
    json_escape(b, g_node.os_version);
    if (g_node.gpu_cores > 0) buf_printf(b, ",\"gpuCores\":%d", g_node.gpu_cores);
    if (g_node.mem_bw_gbs > 0.0) buf_printf(b, ",\"memoryBandwidthGBs\":%.1f", g_node.mem_bw_gbs);
    buf_puts(b, ",\"role\":\"leader\",\"identitySource\":");
    json_escape(b, g_node.identity_persisted ? "persisted" : "ephemeral");
    buf_puts(b, "}},");
    host_metrics hm;
    host_read_cached(&hm);
    buf_puts(b, "\"memoryUsage\":{");
    json_escape(b, g_node.node_id);
    buf_puts(b, ":{\"used\":{\"inBytes\":");
    if (hm.have_memory) buf_printf(b, "%llu", (unsigned long long)hm.used);
    else buf_puts(b, "null");
    buf_puts(b, "},\"available\":{\"inBytes\":");
    if (hm.have_memory) buf_printf(b, "%llu", (unsigned long long)hm.available);
    else buf_puts(b, "null");
    buf_puts(b, "}}");
    buf_printf(b, ",\"total\":{\"inBytes\":%llu}},\"networkInfo\":{\"interfaces\":",
               (unsigned long long)hm.physical);
    payload_interfaces_cached(b);
    buf_puts(b, "},"
                "\"systemPerformanceProfile\":{},\"instances\":{},\"downloads\":{},"
                "\"engine\":{\"name\":");
    json_escape(b, engine_name);
    buf_puts(b, ",\"build\":{\"os\":\"macOS\",\"arch\":");
#if defined(__aarch64__) || defined(__arm64__)
    buf_puts(b, "\"arm64\"");
#else
    buf_puts(b, "\"x86_64\"");
#endif
    buf_printf(b, ",\"time\":null},\"server\":{\"host\":");
    json_escape(b, g_cfg.host);
    buf_printf(b, ",\"port\":%d,\"model\":", port);
    if (model_id[0]) json_escape(b, model_id); else buf_puts(b, "null");
    buf_puts(b, ",\"modelPath\":");
    if (path[0]) json_escape(b, path); else buf_puts(b, "null");
    unsigned long long model_bytes = 0;
    if (path[0]) {
        struct stat mst;
        if (stat(path, &mst) == 0 && S_ISREG(mst.st_mode)) model_bytes = (unsigned long long)mst.st_size;
    }
    buf_printf(b, ",\"modelBytes\":%llu", model_bytes);
    const int metrics_ctx = state != RUN_OFF ? metrics_ctx_size() : 0;
    buf_puts(b, ",\"backend\":null,\"ctxSize\":");
    if (metrics_ctx > 0) buf_printf(b, "%d", metrics_ctx);
    else if (state != RUN_OFF && inst_ctx > 0) buf_printf(b, "%d", inst_ctx);
    else if (ctx_text[0]) buf_printf(b, "%d", atoi(ctx_text));
    else buf_puts(b, "null");
    buf_puts(b, ",\"startedAt\":");
    if (started_at > 0) buf_printf(b, "%.1f", started_at); else buf_puts(b, "null");
    buf_printf(b, ",\"uptimeSeconds\":%.1f,\"state\":", uptime);
    json_escape(b, run_state_name(state));
    buf_printf(b, ",\"processId\":%d,\"sessions\":%d,\"batched\":null,\"cors\":null,"
                  "\"dashboard\":null,\"trace\":null,\"vision\":null,\"defaultTokens\":null},",
             pid, metrics_open_requests());
    buf_puts(b, "\"tp\":");
    if (tp_snap.active && tp_live) {
        buf_puts(b, "{\"enabled\":true,\"failed\":false,\"transport\":");
        if (tp_snap.transport[0]) json_escape(b, tp_snap.transport); else buf_puts(b, "null");
        buf_puts(b, ",\"rdmaDevice\":");
        if (tp_snap.device[0]) json_escape(b, tp_snap.device); else buf_puts(b, "null");
        buf_puts(b, ",\"linkLayer\":");
        if (tp_snap.layer[0]) json_escape(b, tp_snap.layer); else buf_puts(b, "null");
        buf_puts(b, ",\"linkGbps\":");
        if (tp_snap.gbps > 0.0) buf_printf(b, "%g", tp_snap.gbps); else buf_puts(b, "null");
        buf_puts(b, ",\"fallback\":");
        if (tp_snap.fallback[0]) json_escape(b, tp_snap.fallback); else buf_puts(b, "null");
        buf_puts(b, ",\"cables\":[");
        for (int i = 0; i < tp_snap.cable_count; i++) {
            const __typeof__(tp_snap.cable[0]) *c = &tp_snap.cable[i];
            if (i) buf_puts(b, ",");
            buf_printf(b, "{\"rank\":%d,\"peerRank\":%d,\"cable\":%u,\"device\":", c->rank, c->peer_rank, c->index);
            json_escape(b, c->device);
            buf_puts(b, ",\"mine\":");
            if (c->mine[0]) json_escape(b, c->mine); else buf_puts(b, "null");
            buf_puts(b, ",\"peer\":");
            if (c->peer[0]) json_escape(b, c->peer); else buf_puts(b, "null");
            int k = 0;
            while (k < tp_snap.port_count && strcmp(tp_snap.port[k].device, c->device) != 0) k++;
            buf_puts(b, ",\"linkLayer\":");
            if (k < tp_snap.port_count && tp_snap.port[k].layer[0]) json_escape(b, tp_snap.port[k].layer);
            else buf_puts(b, "null");
            buf_puts(b, ",\"linkGbps\":");
            if (k < tp_snap.port_count && tp_snap.port[k].gbps > 0.0) buf_printf(b, "%g", tp_snap.port[k].gbps);
            else buf_puts(b, "null");
            buf_puts(b, "}");
        }
        buf_puts(b, "],\"cablesUnused\":[");
        for (int i = 0; i < tp_snap.unused_count; i++) {
            const __typeof__(tp_snap.unused[0]) *u = &tp_snap.unused[i];
            if (i) buf_puts(b, ",");
            buf_printf(b, "{\"rank\":%d,\"peerRank\":%d,\"cable\":", u->rank, u->peer_rank);
            if (u->index >= 0) buf_printf(b, "%d", u->index); else buf_puts(b, "null");
            buf_puts(b, ",\"found\":");
            if (u->found) buf_printf(b, "%u", u->found); else buf_puts(b, "null");
            buf_puts(b, ",\"mine\":");
            if (u->mine[0]) json_escape(b, u->mine); else buf_puts(b, "null");
            buf_puts(b, ",\"why\":");
            json_escape(b, u->why);
            buf_puts(b, "}");
        }
        buf_puts(b, "],\"gates\":");
        if (tp_snap.gates.seen) {
            buf_printf(b, "{\"tokens\":%u,\"rank\":%u,\"world\":%u,\"gates\":%u,"
                          "\"longestMs\":%.1f,\"longestLayer\":%u,\"longestGate\":%u,"
                          "\"sumMs\":%.1f,\"spanMs\":%.1f,\"share\":%.1f,\"boundMs\":%u}",
                       tp_snap.gates.tokens, tp_snap.gates.rank, tp_snap.gates.world,
                       tp_snap.gates.gates, tp_snap.gates.longest_ms, tp_snap.gates.layer,
                       tp_snap.gates.gate, tp_snap.gates.sum_ms, tp_snap.gates.span_ms,
                       tp_snap.gates.span_ms > 0.0 ? 100.0 * tp_snap.gates.sum_ms / tp_snap.gates.span_ms : 0.0,
                       tp_snap.gates.bound_ms);
        } else {
            buf_puts(b, "null");
        }
        buf_puts(b, "}");
    } else {
        buf_puts(b, "null");
    }
    buf_puts(b, ",\"metrics\":");
    metrics_json(b);
    buf_puts(b, ",\"gpuTelemetryAvailable\":");
    buf_puts(b, hm.gpu_budget > 0 ? "true" : "false");
    buf_puts(b, "},\"lastError\":");
    if (last_error[0]) json_escape(b, last_error); else buf_puts(b, "null");
    buf_puts(b, "}");
}

static void payload_events_fallback(buf *b) {
    buf_puts(b, "{\"events\":[],\"reason\":\"the engine does not report events\","
                "\"nodeId\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, "}");
}

void relay_or_own_page(int cfd, const char *method, const char *path,
                              int no_model_status) {
    int port;
    run_state state = RUN_OFF;
    pthread_mutex_lock(&g_instance_mu);
    port = g_instance.port;
    state = g_instance.state;
    pthread_mutex_unlock(&g_instance_mu);

    if (!run_state_up(state)) {
        buf b = {0};
        payload_no_model(&b);
        respond_json(cfd, no_model_status, &b);
        buf_free(&b);
        close(cfd);
        return;
    }
    if (strcmp(method, "GET") == 0 || strcmp(method, "HEAD") == 0) {
        char head[4096];
        int fd = probe_serving_page(port, path, head, sizeof(head));
        if (fd >= 0) {
            relay_page_body(cfd, fd, head);
            return;
        }
    }
    buf b = {0};
    if (strcmp(path, "/events") == 0) payload_events_fallback(&b);
    else payload_state_fallback(&b);
    respond_json(cfd, 200, &b);
    buf_free(&b);
    close(cfd);
}

static void payload_pull_json(buf *b) {
    pull_staged_follow_disk();
    pthread_mutex_lock(&g_pull.mu);
    buf_puts(b, "{\"active\":");
    buf_puts(b, g_pull.active ? "true" : "false");
    buf_puts(b, ",\"file\":");
    if (g_pull.file[0]) json_escape(b, g_pull.file); else buf_puts(b, "null");
    buf_puts(b, ",\"host\":");
    if (g_pull.host[0]) json_escape(b, g_pull.host); else buf_puts(b, "null");
    buf_printf(b, ",\"port\":%d,\"totalBytes\":%lld,\"haveBytes\":%lld,"
                  "\"percent\":%d,\"stage\":",
               g_pull.port, g_pull.total, g_pull.have, g_pull.percent);
    if (g_pull.stage[0]) json_escape(b, g_pull.stage); else buf_puts(b, "null");
    buf_puts(b, ",\"error\":");
    if (g_pull.error[0]) json_escape(b, g_pull.error); else buf_puts(b, "null");
    buf_printf(b, ",\"registered\":%s,\"app\":%s,\"staged\":%s,\"generation\":%d",
               g_pull.registered ? "true" : "false",
               g_pull.app ? "true" : "false", g_pull.staged ? "true" : "false",
               g_pull.generation);
    buf_puts(b, ",\"bytesPerSecond\":");
    if (g_pull.active && g_pull.bytes_per_second > 0)
        buf_printf(b, "%lld", g_pull.bytes_per_second);
    else buf_puts(b, "null");
    buf_puts(b, ",\"over\":");
    if (g_pull.over[0]) json_escape(b, g_pull.over); else buf_puts(b, "null");
    buf_puts(b, ",\"via\":");
    if (g_pull.via[0]) json_escape(b, g_pull.via); else buf_puts(b, "null");
    buf_puts(b, ",\"viaPort\":");
    if (g_pull.via_port[0]) json_escape(b, g_pull.via_port); else buf_puts(b, "null");
    if (g_pull.steps > 0) buf_printf(b, ",\"step\":%d,\"steps\":%d", g_pull.step, g_pull.steps);
    else buf_puts(b, ",\"step\":null,\"steps\":null");
    buf_printf(b, ",\"slice\":%s}", g_pull.slice ? "true" : "false");
    pthread_mutex_unlock(&g_pull.mu);
}

void payload_slices(buf *b) {
    buf_puts(b, "{\"slices\":[");
    DIR *d = opendir(g_cfg.models_dir);
    slice_manifest *m = calloc(1, sizeof(*m));
    registry reg;
    registry_load(&reg, g_cfg.registry);
    bool first = true;
    struct dirent *de;
    while (d && m && (de = readdir(d)) != NULL) {
        const size_t len = strlen(de->d_name);
        if (len < 7 || strcmp(de->d_name + len - 6, ".slice") != 0) continue;
        char path[MAX_PATH_LEN];
        snprintf(path, sizeof(path), "%s/%.*s", g_cfg.models_dir, (int)(len - 6), de->d_name);
        struct stat st;
        if (stat(path, &st) != 0 || !slice_load(path, m)) continue;
        if (split_slice_incomplete(path)) continue;
        long long oldest = 0;
        for (int i = 0; i < m->count; i++)
            if (strcmp(m->r[i].label, "header") && (!oldest || m->r[i].used < oldest)) oldest = m->r[i].used;
        buf_puts(b, first ? "{" : ",{");
        first = false;
        const char *model_id = NULL;
        for (int i = 0; i < reg.count && !model_id; i++) {
            const char *mp = kv(&reg.entries[i], "model");
            const char *slash = mp ? strrchr(mp, '/') : NULL;
            if (mp && strcmp(slash ? slash + 1 : mp, base_name(path)) == 0) model_id = reg.entries[i].id;
        }
        if (model_id) {
            buf_puts(b, "\"modelId\":");
            json_escape(b, model_id);
            buf_puts(b, ",");
        }
        buf_puts(b, "\"model\":");
        json_escape(b, base_name(path));
        buf_puts(b, ",\"layers\":\"");
        slice_layers_text(m, b);
        buf_printf(b, "\",\"bytes\":%lld", (long long)st.st_blocks * 512);
        if (oldest > 0) buf_printf(b, ",\"modifiedAt\":%lld", oldest);
        const bool used = slice_in_use(path);
        buf_printf(b, ",\"inUse\":%s", used ? "true" : "false");
        if (used) {
            buf_puts(b, ",\"inUseLayers\":\"");
            slice_layers_text(m, b);
            buf_puts(b, "\"");
        }
        if (slice_identity_is_content(m->identity) && !peers_hold_model_whole(model_id))
            buf_puts(b, ",\"onlyCopy\":true");
        buf_puts(b, "}");
    }
    if (d) closedir(d);
    free(m);
    registry_free(&reg);
    buf_puts(b, "]}");
}

void payload_release_fields(buf *b) {
    pthread_mutex_lock(&g_release.mu);
    buf_puts(b, ",\"release\":{\"tag\":");
    if (g_release.tag[0]) json_escape(b, g_release.tag);
    else buf_puts(b, "null");
    buf_puts(b, ",\"state\":");
    json_escape(b, g_release.state);
    if (g_release.state[0]) {
        char notes[700];
        snprintf(notes, sizeof(notes), "%s/tag/%s", g_release.base, g_release.tag);
        buf_puts(b, ",\"notes\":");
        json_escape(b, notes);
    }
    buf_puts(b, ",\"code\":");
    if (g_release.code[0]) json_escape(b, g_release.code);
    else buf_puts(b, "null");
    buf_puts(b, ",\"said\":");
    if (g_release.said[0]) json_escape(b, g_release.said);
    else buf_puts(b, "null");
    buf_printf(b, ",\"checks\":%u,\"checkedAt\":%.0f}", g_release.checks,
               g_release.checked_at);
    pthread_mutex_unlock(&g_release.mu);
}

static void inject_version(buf *page, const char *version) {
    const char *needle = "name=\"console-version\" content=\"";
    char *at = strstr(page->ptr ? page->ptr : "", needle);
    if (!at) {
        const char *head = strstr(page->ptr ? page->ptr : "", "<head>");
        if (!head) return;
        size_t insert = (size_t)(head + 6 - page->ptr);
        buf out = {0};
        buf_reserve(&out, page->len + strlen(version) + 64);
        memcpy(out.ptr, page->ptr, insert);
        out.len = insert;
        buf_puts(&out, "\n<meta name=\"console-version\" content=\"");
        buf_puts(&out, version);
        buf_puts(&out, "\">");
        buf_puts(&out, page->ptr + insert);
        buf_free(page);
        *page = out;
        return;
    }
    char *start = at + strlen(needle);
    char *end = strchr(start, '"');
    if (!end) return;
    buf out = {0};
    size_t head = (size_t)(start - page->ptr);
    buf_reserve(&out, page->len + strlen(version) + 8);
    memcpy(out.ptr, page->ptr, head);
    out.len = head;
    buf_puts(&out, version);
    buf_puts(&out, end);
    buf_free(page);
    *page = out;
}

void serve_static(int fd, const char *rel) {
    if (path_has_parent(rel)) {
        respond_error(fd, 404, "not_found", "Not found.");
        return;
    }
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), g_cfg.console_dir, rel[0] ? rel : "index.html");
    buf body = {0};
    if (!read_file(path, &body)) {
        buf_free(&body);
        respond_error(fd, 404, "not_found", "Not found.");
        return;
    }
    if (strstr(path, "index.html")) {
        char version[64];
        console_version(version, sizeof(version));
        inject_version(&body, version);
    }
    const char *ctype = content_type_for(path);
    respond_with(fd, 200, ctype, body.ptr, body.len,
                 strncmp(ctype, "text/html", 9) == 0
                     ? "Content-Security-Policy: " CONSOLE_CSP "\r\n" : NULL);
    buf_free(&body);
}

void payload_bench_sets(buf *b) {
    bench_set sets[BENCH_SETS_MAX];
    const int n = bench_sets_read(sets, BENCH_SETS_MAX);
    buf_puts(b, "{\"sets\":[");
    for (int i = 0; i < n; i++) {
        if (i) buf_putc_write(b, ',');
        buf_puts(b, "{\"id\":");
        json_escape(b, sets[i].id);
        buf_puts(b, ",\"label\":");
        json_escape(b, sets[i].label);
        buf_puts(b, ",\"kind\":");
        json_escape(b, sets[i].kind);
        buf_printf(b, ",\"questions\":%d", sets[i].questions);
        if (sets[i].arch[0]) {
            buf_puts(b, ",\"arch\":");
            json_escape(b, sets[i].arch);
        }
        if (sets[i].context > 0) buf_printf(b, ",\"context\":%d", sets[i].context);
        buf_putc_write(b, '}');
    }
    buf_printf(b, "],\"corpus\":%s}", bench_corpus_here() ? "true" : "false");
}

static void payload_bench_brief(buf *b) {
    pthread_mutex_lock(&g_bench.mu);
    if (!g_bench.active) {
        pthread_mutex_unlock(&g_bench.mu);
        buf_puts(b, ",\"benchmark\":null");
        return;
    }
    buf_puts(b, ",\"benchmark\":{\"id\":");
    json_escape(b, g_bench.id);
    buf_puts(b, ",\"state\":");
    json_escape(b, g_bench.state);
    buf_puts(b, ",\"modelId\":");
    json_escape(b, g_bench.model_id);
    buf_puts(b, ",\"machines\":[");
    if (g_bench.machine_names.ptr) buf_puts(b, g_bench.machine_names.ptr);
    buf_puts(b, "],\"machineIds\":[");
    if (g_bench.machine_ids.ptr) buf_puts(b, g_bench.machine_ids.ptr);
    buf_puts(b, "]}");
    pthread_mutex_unlock(&g_bench.mu);
}

void payload_bench_results(buf *b, bool all, int limit) {
    char dir[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    buf_puts(b, "{\"results\":[");
    DIR *d = opendir(dir);
    char (*names)[48] = NULL;
    int n = 0, room = 0;
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            const size_t len = strlen(e->d_name);
            if (len < 6 || len > 45 || strcmp(e->d_name + len - 5, ".json") != 0) continue;
            if (n == room) {
                const int grown = room ? room * 2 : 256;
                char (*more)[48] = realloc(names, (size_t)grown * sizeof(*names));
                if (!more) break;
                names = more;
                room = grown;
            }
            snprintf(names[n], sizeof(names[n]), "%.*s", (int)(len - 5), e->d_name);
            if (bench_id_ok(names[n])) n++;
        }
        closedir(d);
    }
    if (n > 1) qsort(names, (size_t)n, sizeof(names[0]), (int (*)(const void *, const void *))strcmp);
    bool first = true;
    const int floor = limit > 0 && limit < n ? n - limit : 0;
    for (int i = n - 1; i >= floor; i--) {
        char path[MAX_PATH_LEN], file[64];
        snprintf(file, sizeof(file), "%s.json", names[i]);
        path_join(path, sizeof(path), dir, file);
        buf text = {0};
        if (read_file(path, &text) && text.ptr) {
            char *summary = json_top_raw(text.ptr, "summary");
            const size_t slen = summary ? strlen(summary) : 0;
            if (summary && slen > 2 && summary[slen - 1] == '}') {
                if (!first) buf_putc_write(b, ',');
                first = false;
                buf_append(b, summary, slen - 1);
                buf_puts(b, ",\"builds\":");
                bench_record_builds(text.ptr, b);
                char link[512];
                bench_record_link(text.ptr, link, sizeof(link));
                if (link[0]) {
                    buf_puts(b, ",\"link\":");
                    json_escape(b, link);
                }
                share_upload_json(names[i], b);
                buf_putc_write(b, '}');
            }
            free(summary);
        }
        buf_free(&text);
    }
    free(names);
    if (all) {
        int count = 0;
        peer *snap = peers_snapshot(&count);
        for (int i = 0; snap && i < count; i++) {
            const peer *p = &snap[i];
            if (p->offline || !p->answered || p->port <= 0) continue;
            if (strcmp(p->node_id, g_node.node_id) == 0) continue;
            buf reply = {0};
            if (bench_http_ex("GET", p->ip[0] ? p->ip : p->host, p->port, "/bench/results",
                              NULL, &reply, 4, false, NULL, NULL) == 200 && reply.ptr) {
                char *list = json_top_raw(reply.ptr, "results");
                if (list && list[0] == '[') {
                    const size_t n = strlen(list);
                    if (n > 2) {
                        if (!first) buf_putc_write(b, ',');
                        first = false;
                        buf_append(b, list + 1, n - 2);
                    }
                }
                free(list);
            }
            buf_free(&reply);
        }
        free(snap);
    }
    buf_puts(b, "]}");
}
