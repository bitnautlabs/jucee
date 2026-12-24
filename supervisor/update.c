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

#include "update.h"

#include "cluster.h"

#include "console.h"

#include "launch.h"

#include "pages.h"

#include "settings.h"

#include "setup.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

#define UPDATE_HOLD_MAX_SECONDS 21600

static const char kUpdateHeldNothingStaged[] =
    "An update was held while the build arrived, so nothing was kept.";

static pthread_mutex_t g_update_hold_mu = PTHREAD_MUTEX_INITIALIZER;

static time_t g_update_hold_until;

static void split_handoff_clear(void);
static bool split_handoff_is_live(bool probe, char *live_id, size_t id_cap, char *live_name, size_t name_cap);
static void split_pending_clear(const char *dest);

char g_app_version[64];

static char g_app_path[MAX_PATH_LEN];

static char g_release_repo[256];

static char g_release_info_base[512];

static char g_release_fallback[512];

char g_app_token[65];

#define AUTOUPDATE_EVERY 30

#define AUTOUPDATE_RETRY (10 * 60)

static char g_auto_done[64];

static char g_auto_tried[64];

static char g_auto_rejected[64];

static double g_auto_tried_at = 0.0;

static char g_auto_held_build[64];

static time_t g_auto_held_until;

typedef struct {
    pid_t pid;
    catalog_item item;
    const package_meta *meta;
    pthread_t pump;
    bool pumping;
} download_job;

static pthread_mutex_t g_download_start_mu = PTHREAD_MUTEX_INITIALIZER;

#define DOWNLOAD_CANNOT_FETCH 3

typedef struct { int generation; bool by_process; pid_t pid; char id[128]; } adopt_watch;

__thread char t_fetch_build_sig[256];

#define RELEASE_FIRST_CHECK 120

#define RELEASE_EVERY (6 * 3600)

#define RELEASE_MANIFEST "Jucee.app.json"

#define RELEASE_ZIP "Jucee.app.zip"

#define RELEASE_ZIP_MAX "4G"

static void update_hold_path(char *out, size_t cap);
time_t update_hold_until(void);
static void update_hold_when(time_t until, char *out, size_t cap);
static bool update_hold_write(const char *path, time_t until);
static bool update_hold_keep(time_t until);
void update_hold_load(void);
void read_app_version(void);
void app_token_write(void);
bool json_download_override(const char *body);
void pull_staged_follow_disk(void);
void *autoupdate_loop(void *arg);
long long download_bytes_written(pid_t pid, long long *cache_out);
bool download_is_paused(pid_t pid);
static bool download_in_flight(pid_t *pid, char *id, size_t id_cap,
                              char *label, size_t label_cap, double *started_at);
static const char *download_record_take(const char *id, const char *label);
static void finish_download(const char *id, int code, bool cancelled, bool adopted);
static bool download_model_loaded(void);
static bool download_is_large(const char *id);
static void fire_queue(void);
void *download_queue_worker(void *unused);
static void *await_download(void *arg);
static bool download_argv_matches(pid_t pid, const char *want_id,
                                  char *id_out, size_t id_cap, double *started_out);
static bool find_running_download(pid_t *pid_out, char *id_out, size_t id_cap, double *started_out);
static void *watch_adopted_download(void *arg);
void adopt_running_download(void);
static int download_chain(const char *id, char chain[3][128]);
static bool download_step_refused(const char *step, char *said, size_t said_cap);
static int download_refusal(const char *id, char *why, size_t why_cap);
static int start_download_locked(const char *id, const char *req_body, bool override, char *why, size_t why_cap);
int start_download(const char *id, bool override, char *why, size_t why_cap);
void cancel_download(void);
void stop_transfer(void);
bool pull_route(const char *host, int port, const char *body,
                       const peer_route *skip, peer_route *out);
void *pull_worker(void *arg);
static void *app_pull_worker(void *arg);
int start_app_pull(const char *host, int port, const char *build, char *why, size_t why_cap);
int update_hold_put(const char *body, time_t *until, char *why, size_t why_cap);
int update_hold_clear(char *why, size_t why_cap);
int start_pull(const char *host, int port, const char *file, const char *id,
                      const char *settings, bool slice, char *why, size_t why_cap);
typedef struct {
    char ticket[COMPANION_TICKET_SIZE];
    double completed_at;
    int status;
    struct stat confirmed;
    char error[512];
} companion_result;

typedef struct {
    companion_binding binding;
    char source_identity[COMPANION_SOURCE_ID_SIZE];
    companion_result *result;
} companion_transfer;

static companion_result companion_results[PEER_MAX * 8];
static uint64_t companion_ticket;

static int start_pull_bound(const char *host, int port, const char *file, const char *id,
                            const char *settings, bool slice, companion_transfer *transfer,
                            char ticket[COMPANION_TICKET_SIZE], char *why, size_t why_cap);
int slices_delete(const char *model, const char *layers, char *why, size_t why_cap);
void app_archive_path(char *path, size_t cap);
void serve_app_bundle(int cfd);
static void release_unstage(void);
static bool release_word_ok(const char *s, size_t max);
static bool release_repo_ok(const char *repo);
static bool release_base_ok(const char *url);
static int release_run(char *const argv[], double seconds);
static int release_fetch(const char *url, const char *dest, const char *max_size, int seconds);
static void release_remove(const char *path);
static bool app_team_id_for(const char *bundle_path, char *out, size_t cap);
static bool app_team_id(char *out, size_t cap);
typedef enum {
    APP_REQ_NONE = 0,
    APP_REQ_HAVE = 1,
    APP_REQ_UNKNOWN = -1,
} app_req_status;
static app_req_status app_bundle_requirement(const char *bundle_path, char *out, size_t cap);
static app_req_status app_signing_requirement(char *out, size_t cap);
static bool release_read_small(const char *path, char *out, size_t cap);
static void release_forget(const char *zip);
static void release_check(void);
static void *release_check_once(void *arg);
void *release_loop(void *arg);
int release_check_now(char *why, size_t cap);
int release_stage(char *why, size_t cap);
static void app_update_rejected_load(void);

static void update_hold_path(char *out, size_t cap) {
    char dir[MAX_PATH_LEN];
    state_dir(dir, sizeof(dir));
    state_file(dir, "update-hold", out, cap);
}

time_t update_hold_until(void) {
    pthread_mutex_lock(&g_update_hold_mu);
    const time_t until = g_update_hold_until;
    pthread_mutex_unlock(&g_update_hold_mu);
    return until > time(NULL) ? until : 0;
}

static void update_hold_when(time_t until, char *out, size_t cap) {
    struct tm tm;
    localtime_r(&until, &tm);
    strftime(out, cap, "%b %d %H:%M:%S", &tm);
}

static bool update_hold_write(const char *path, time_t until) {
    char tmp[MAX_PATH_LEN + 8];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return false;
    const bool wrote = fprintf(f, "%lld\n", (long long)until) > 0;
    if (fclose(f) == 0 && wrote && rename(tmp, path) == 0) return true;
    unlink(tmp);
    return false;
}

static bool update_hold_keep(time_t until) {
    char path[MAX_PATH_LEN];
    update_hold_path(path, sizeof(path));
    pthread_mutex_lock(&g_update_hold_mu);
    const bool kept = until ? update_hold_write(path, until) : unlink(path) == 0 || errno == ENOENT;
    if (kept) g_update_hold_until = until;
    pthread_mutex_unlock(&g_update_hold_mu);
    return kept;
}

void update_hold_load(void) {
    char path[MAX_PATH_LEN];
    update_hold_path(path, sizeof(path));
    FILE *f = fopen(path, "r");
    if (!f) return;
    long long until = 0;
    const bool parsed = fscanf(f, "%lld", &until) == 1;
    fclose(f);
    const time_t now = time(NULL);
    if (!parsed || until <= (long long)now || until > (long long)now + UPDATE_HOLD_MAX_SECONDS) {
        unlink(path);
        return;
    }
    pthread_mutex_lock(&g_update_hold_mu);
    g_update_hold_until = (time_t)until;
    pthread_mutex_unlock(&g_update_hold_mu);
    char when[32];
    update_hold_when((time_t)until, when, sizeof(when));
    log_line("app update: paused until %s (hold set before restart)", when);
}

void read_app_version(void) {
    const char *self = _dyld_get_image_name(0);
    char real[MAX_PATH_LEN];
    if (!self || !realpath(self, real)) return;
    char *at = strstr(real, ".app/Contents/");
    if (!at) return;
    at[4] = '\0';
    snprintf(g_app_path, sizeof(g_app_path), "%s", real);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        NULL, (const UInt8 *)real, (CFIndex)strlen(real), true);
    if (!url) return;
    CFBundleRef bundle = CFBundleCreate(NULL, url);
    CFRelease(url);
    if (!bundle) return;
    CFTypeRef v = CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("CFBundleShortVersionString"));
    if (v && CFGetTypeID(v) == CFStringGetTypeID())
        CFStringGetCString((CFStringRef)v, g_app_version, sizeof(g_app_version),
                           kCFStringEncodingUTF8);
    CFTypeRef repo = CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("JuceeReleaseRepo"));
    if (repo && CFGetTypeID(repo) == CFStringGetTypeID())
        CFStringGetCString((CFStringRef)repo, g_release_repo, sizeof(g_release_repo),
                           kCFStringEncodingUTF8);
    CFTypeRef base = CFBundleGetValueForInfoDictionaryKey(bundle, CFSTR("JuceeReleaseBase"));
    if (base && CFGetTypeID(base) == CFStringGetTypeID()) {
        if (CFStringGetCString((CFStringRef)base, g_release_info_base, sizeof(g_release_info_base),
                               kCFStringEncodingUTF8)) {
            size_t n = strlen(g_release_info_base);
            while (n > 0 && g_release_info_base[n - 1] == '/') g_release_info_base[--n] = '\0';
        } else {
            g_release_info_base[0] = '\0';
        }
    }
    CFRelease(bundle);
}

void app_token_write(void) {
    uint8_t raw[32];
    arc4random_buf(raw, sizeof(raw));
    for (int i = 0; i < 32; i++) snprintf(g_app_token + 2 * i, 3, "%02x", raw[i]);
    memset(raw, 0, sizeof(raw));
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 8];
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(path, sizeof(path), "%.*s/app.token", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(path, sizeof(path), "app.token");
    snprintf(tmp, sizeof(tmp), "%s.new", path);
    unlink(tmp);
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { log_line("account: failed to save app token beside registry"); return; }
    char line[66];
    snprintf(line, sizeof(line), "%s\n", g_app_token);
    const bool wrote = write(fd, line, 65) == 65 && fsync(fd) == 0;
    memset(line, 0, sizeof(line));
    if (close(fd) != 0 || !wrote || rename(tmp, path) != 0) {
        unlink(tmp);
        log_line("account: failed to save app token beside registry");
    }
}

bool json_download_override(const char *body) {
    int depth = 0;
    for (const char *p = body; p && *p; p++) {
        if (*p == '{' || *p == '[') { depth++; continue; }
        if (*p == '}' || *p == ']') { depth--; continue; }
        if (*p != '"') continue;
        const char *start = ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p++;
            p++;
        }
        if (!*p) return false;
        if (depth != 1 || p - start != 20 || strncmp(start, "allowDuringInference", 20)) continue;
        const char *value = p + 1;
        while (isspace((unsigned char)*value)) value++;
        if (*value++ != ':') continue;
        while (isspace((unsigned char)*value)) value++;
        if (strncmp(value, "true", 4)) return false;
        value += 4;
        while (isspace((unsigned char)*value)) value++;
        return *value == ',' || *value == '}';
    }
    return false;
}

void pull_staged_follow_disk(void) {
    char dir[MAX_PATH_LEN], manifest[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    snprintf(manifest, sizeof(manifest), "%s/Jucee.app.json", dir);
    const bool on_disk = access(manifest, F_OK) == 0;
    pthread_mutex_lock(&g_pull.mu);
    const bool gone = g_pull.staged && !g_pull.active && !on_disk;
    const bool found = !g_pull.staged && !g_pull.active && on_disk;
    if (gone) {
        g_pull.staged = false;
        snprintf(g_pull.stage, sizeof(g_pull.stage), "gone");
    }
    if (found) {
        g_pull.staged = true;
        g_pull.app = true;
        snprintf(g_pull.stage, sizeof(g_pull.stage), "staged");
    }
    pthread_mutex_unlock(&g_pull.mu);
    if (!on_disk) release_unstage();
    if (gone)
        log_line("app update: staged build missing from disk (%s); cleared", manifest);
    if (found)
        log_line("app update: staged build ready (%s); will install once machine is free", manifest);
}

void *autoupdate_loop(void *arg) {
    (void)arg;
    if (!g_cfg.install_root[0]) return NULL;
    app_update_rejected_load();
    for (;;) {
        sleep(AUTOUPDATE_EVERY);
        if (!machine_is_idle()) continue;
        int peerc = 0;
        peer *peers_snap = peers_snapshot(&peerc);
        if (!peers_snap) continue;
        const peer *best = NULL;
        int best_epoch = (int)SUP_BUILD_EPOCH;
        for (int i = 0; i < peerc; i++) {
            const peer *p = &peers_snap[i];
            if (p->offline || !p->answered || !p->member) continue;
            if (!peer_can_serve_build(p)) continue;
            const int epoch = peer_build_epoch(p);
            if (epoch <= best_epoch) continue;
            if (strcmp(g_auto_done, p->build) == 0) continue;
            if (g_auto_rejected[0] && strcmp(g_auto_rejected, p->build) == 0) continue;
            if (strcmp(g_auto_tried, p->build) == 0
                && now_sec() - g_auto_tried_at < AUTOUPDATE_RETRY) continue;
            best = p;
            best_epoch = epoch;
        }
        if (!best) {
            free(peers_snap);
            continue;
        }
        char why[256] = "";
        char host[256];
        snprintf(host, sizeof(host), "%s", best->ip[0] ? best->ip : best->host);
        const time_t held = update_hold_until();
        if (held) {
            if (held != g_auto_held_until || strcmp(g_auto_held_build, best->build) != 0) {
                char when[32];
                update_hold_when(held, when, sizeof(when));
                log_line("app update: %s has newer build (%s), paused until %s",
                         best->name[0] ? best->name : host, best->build, when);
                g_auto_held_until = held;
                snprintf(g_auto_held_build, sizeof(g_auto_held_build), "%s", best->build);
            }
            free(peers_snap);
            continue;
        }
        const int status = start_app_pull(host, best->port, best->build, why, sizeof(why));
        log_line("app update: %s has newer build (%s): %s",
                 best->name[0] ? best->name : host, best->build,
                 status == 202 ? "downloading now" : why);
        if (status == 202) {
            for (int i = 0; i < 60; i++) {
                sleep(2);
                pthread_mutex_lock(&g_pull.mu);
                const bool active = g_pull.active;
                const bool staged = g_pull.staged;
                pthread_mutex_unlock(&g_pull.mu);
                if (!active) {
                    if (staged) {
                        log_line("app update: %s",
                                 "staged; app on disk is newer than running process");
                        snprintf(g_auto_done, sizeof(g_auto_done), "%s", best->build);
                        break;
                    }
                    pthread_mutex_lock(&g_pull.mu);
                    const long long moved = g_pull.have;
                    char err[512];
                    snprintf(err, sizeof(err), "%s", g_pull.error);
                    pthread_mutex_unlock(&g_pull.mu);
                    if (update_hold_until()) {
                        log_line("app update: waiting to pull %s's build until hold ends",
                                 best->name[0] ? best->name : host);
                    } else if (moved <= 0) {
                        if (err[0])
                            log_line("app update: %s failed (%s); retrying shortly",
                                     best->name[0] ? best->name : host, err);
                        else
                            log_line("app update: %s did not respond; retrying shortly",
                                     best->name[0] ? best->name : host);
                    } else {
                        log_line("app update: failed; retrying in %d minutes",
                                 AUTOUPDATE_RETRY / 60);
                        snprintf(g_auto_tried, sizeof(g_auto_tried), "%s", best->build);
                        g_auto_tried_at = now_sec();
                    }
                    break;
                }
            }
        }
        free(peers_snap);
    }
    return NULL;
}

long long download_bytes_written(pid_t pid, long long *cache_out) {
    if (cache_out) *cache_out = 0;
    if (pid <= 0) return 0;
    long long best_cache = 0;
    long long best = open_file_bytes(pid, &best_cache);
    const int want = proc_listpids(PROC_PGRP_ONLY, (uint32_t)pid, NULL, 0);
    if (want > 0) {
        pid_t *group = malloc((size_t)want);
        if (group) {
            const int got = proc_listpids(PROC_PGRP_ONLY, (uint32_t)pid, group, want);
            const int count = got > want ? want / (int)sizeof(pid_t) : got / (int)sizeof(pid_t);
            for (int i = 0; i < count; i++) {
                if (group[i] <= 0 || group[i] == pid) continue;
                long long cache_bytes = 0;
                const long long bytes = open_file_bytes(group[i], &cache_bytes);
                if (bytes > best) best = bytes;
                if (cache_bytes > best_cache) best_cache = cache_bytes;
            }
            free(group);
        }
    }
    if (cache_out) *cache_out = best_cache;
    return best;
}

bool download_is_paused(pid_t pid) {
    if (pid <= 0) return false;
    struct proc_bsdinfo info;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) <= 0) return false;
    return info.pbi_status == SSTOP;
}

static bool download_in_flight(pid_t *pid, char *id, size_t id_cap,
                              char *label, size_t label_cap, double *started_at) {
    if (!g_dl_state_path[0]) return false;
    int fd = open(g_dl_state_path, O_RDWR);
    if (fd < 0) return false;
    const bool busy = file_lock_held(fd);
    if (busy) {
        char text[1024];
        lseek(fd, 0, SEEK_SET);
        ssize_t n = read(fd, text, sizeof(text) - 1);
        if (n < 0) n = 0;
        text[n] = '\0';
        char *line = text;
        while (line && *line) {
            char *nl = strchr(line, '\n');
            if (nl) *nl = '\0';
            if (!strncmp(line, "pid=", 4)) { if (pid) *pid = (pid_t)atoi(line + 4); }
            else if (!strncmp(line, "started=", 8)) { if (started_at) *started_at = atof(line + 8); }
            else if (!strncmp(line, "id=", 3)) snprintf(id, id_cap, "%s", line + 3);
            else if (!strncmp(line, "label=", 6)) snprintf(label, label_cap, "%s", line + 6);
            line = nl ? nl + 1 : NULL;
        }
    }
    close(fd);
    return busy;
}

static const char *download_record_take(const char *id, const char *label) {
    if (!g_dl_state_path[0]) return NULL;
    int fd = open(g_dl_state_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) return "its record could not be opened";
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        return "another fetch still holds its record";
    }
    char text[512];
    const int n = snprintf(text, sizeof(text), "pid=%d\nstarted=%.3f\nid=%s\nlabel=%s\n",
                           (int)getpid(), now_sec(), id, label);
    if (ftruncate(fd, 0) != 0 || n <= 0 || write(fd, text, (size_t)n) != n)
        return "its record could not be written";
    return NULL;
}

static bool replaced_file_in_use(const char *path, const char *filename) {
    if (slice_in_use(path)) return true;
    bool busy = false;
    char running_id[128] = "";
    pthread_mutex_lock(&g_instance_mu);
    if (g_instance.model_id[0] && g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED)
        snprintf(running_id, sizeof(running_id), "%s", g_instance.model_id);
    pthread_mutex_unlock(&g_instance_mu);
    if (running_id[0]) {
        registry reg;
        if (registry_load(&reg, g_cfg.registry)) {
            const reg_entry *e = registry_get(&reg, running_id);
            if (e) {
                const char *m = kv(e, "model");
                const char *s = kv(e, "mtp_model");
                const char *v = kv(e, "vision");
                if ((m[0] && strcmp(base_name(m), filename) == 0) ||
                    (s[0] && strcmp(base_name(s), filename) == 0) ||
                    (v[0] && strcmp(base_name(v), filename) == 0))
                    busy = true;
            }
            registry_free(&reg);
        }
    }
    return busy;
}

static bool replaced_file_referenced_except(const char *filename, const char *skip_id) {
    registry reg;
    if (!registry_load(&reg, g_cfg.registry)) return true;
    bool ref = false;
    for (int i = 0; i < reg.count && !ref; i++) {
        const reg_entry *e = &reg.entries[i];
        if (blend_entry_p(e)) continue;
        if (skip_id && skip_id[0] && e->id && strcmp(e->id, skip_id) == 0) continue;
        const char *m = kv(e, "model");
        const char *s = kv(e, "mtp_model");
        const char *v = kv(e, "vision");
        if ((m[0] && strcmp(base_name(m), filename) == 0) ||
            (s[0] && strcmp(base_name(s), filename) == 0) ||
            (v[0] && strcmp(base_name(v), filename) == 0))
            ref = true;
    }
    registry_free(&reg);
    return ref;
}

static int replaced_file_delete_internal(const char *filename, bool require_unreferenced,
                                         const char *skip_id, long long *freed_out,
                                         char *why, size_t why_cap) {
    if (freed_out) *freed_out = 0;
    if (!filename || !filename[0] || strchr(filename, '/') || strstr(filename, "..")) {
        snprintf(why, why_cap, "Invalid model filename.");
        return 400;
    }
    if (!package_is_replaced_file(filename)) {
        snprintf(why, why_cap, "%s is not a retired catalog file.", filename);
        return 403;
    }
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), g_cfg.models_dir, filename);
    struct stat st;
    if (stat(path, &st) != 0) {
        snprintf(why, why_cap, "%s is not on this machine.", filename);
        return 404;
    }
    if (replaced_file_in_use(path, filename)) {
        snprintf(why, why_cap, "This machine is running %s. Stop it before removing the old file.", filename);
        return 409;
    }
    if (require_unreferenced && replaced_file_referenced_except(filename, skip_id)) {
        snprintf(why, why_cap, "%s is still referenced in the models list.", filename);
        return 409;
    }
    const bool is_slice = slice_present(path);
    const long long bytes = is_slice ? (long long)st.st_blocks * 512LL : (long long)st.st_size;
    if (is_slice) {
        slice_remove_whole(path);
        split_pending_clear(path);
    } else {
        if (unlink(path) != 0) {
            snprintf(why, why_cap, "Could not delete %s: %s", filename, strerror(errno));
            return 500;
        }
        char sent[MAX_PATH_LEN];
        snprintf(sent, sizeof(sent), "%s.sent", path);
        unlink(sent);
    }
    if (freed_out) *freed_out = bytes;
    log_line("update: removed retired file %s (%lld bytes)", filename, bytes);
    return 200;
}

int replaced_file_delete_local(const char *filename, long long *freed_out,
                               char *why, size_t why_cap) {
    return replaced_file_delete_internal(filename, true, NULL, freed_out, why, why_cap);
}

int replaced_file_delete_peer(const char *filename, const char *skip_id,
                              long long *freed_out, char *why, size_t why_cap) {
    return replaced_file_delete_internal(filename, true, skip_id, freed_out, why, why_cap);
}

void replaced_file_cleanup_peers_for(const char *filename, const char *for_id) {
    if (!filename || !filename[0] || !package_is_replaced_file(filename)) return;
    if (replaced_file_referenced_except(filename, for_id)) return;
    int peerc = 0;
    peer *peers = peers_snapshot(&peerc);
    for (int k = 0; k < peerc; k++) {
        if (peers[k].offline || !peers[k].host[0] || peers[k].port <= 0) continue;
        char ip[64] = "";
        if (!peer_ip(peers[k].host, peers[k].port, ip, sizeof(ip)))
            snprintf(ip, sizeof(ip), "%s", peers[k].host);
        buf target = {0}, reply = {0};
        buf_puts(&target, "/models/slices?model=");
        url_escape_name(&target, filename);
        buf_puts(&target, "&replaced=1&peer=1");
        if (for_id && for_id[0]) {
            buf_puts(&target, "&for=");
            url_escape_name(&target, for_id);
        }
        const int st = peer_send("DELETE", ip, peers[k].port, target.ptr, "", &reply);
        if (st == 200 || st == 409)
            log_line("update: asked %s to remove retired file %s (HTTP %d)",
                     peers[k].host, filename, st);
        buf_free(&target);
        buf_free(&reply);
    }
    free(peers);
}

void replaced_file_cleanup_peers(const char *filename) {
    replaced_file_cleanup_peers_for(filename, NULL);
}

int models_switch_update(const char *id, const char *target_id, bool remove_old,
                         buf *out, char *why, size_t why_cap) {
    if (!id || !id[0] || !target_id || !target_id[0]) {
        snprintf(why, why_cap, "Missing model id.");
        return 400;
    }
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *it = catalog_find(items, count, target_id);
    const package_meta *meta = package_for(target_id);
    char new_model[512] = "", new_vision[512] = "", new_support[512] = "";
    if (it && it->runnable && it->model[0]) {
        snprintf(new_model, sizeof(new_model), "%s", it->model);
        if (meta && meta->companion[0]) {
            const catalog_item *side = catalog_find(items, count, meta->companion);
            if (side) snprintf(new_vision, sizeof(new_vision), "%s", side->model);
        }
        if (meta && meta->support[0]) {
            const catalog_item *side = catalog_find(items, count, meta->support);
            if (side) snprintf(new_support, sizeof(new_support), "%s", side->model);
        }
    }
    catalog_unlock();
    if (!new_model[0]) {
        snprintf(why, why_cap, "No catalog target named %s.", target_id);
        return 404;
    }
    char new_path[MAX_PATH_LEN];
    path_join(new_path, sizeof(new_path), g_cfg.models_dir, new_model);
    struct stat st;
    if (stat(new_path, &st) != 0) {
        snprintf(why, why_cap, "The newer version (%s) is not on this machine yet.", base_name(new_model));
        return 404;
    }
    if (slice_present(new_path) && split_slice_incomplete(new_path)) {
        snprintf(why, why_cap, "The newer version (%s) is not finished downloading yet.", base_name(new_model));
        return 409;
    }
    pthread_mutex_lock(&g_instance_mu);
    const bool running = g_instance.model_id[0] && strcmp(g_instance.model_id, id) == 0 &&
                         g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED;
    pthread_mutex_unlock(&g_instance_mu);
    if (running) {
        snprintf(why, why_cap, "Stop %s before switching it to the newer version.", id);
        return 409;
    }

    char old_model[256] = "", old_vision[256] = "", old_support[256] = "";
    bool swapped = false;
    pthread_mutex_lock(&g_sync_mu);
    registry reg;
    if (registry_load(&reg, g_cfg.registry)) {
        const reg_entry *was = registry_get(&reg, id);
        if (!was) {
            snprintf(why, why_cap, "No model named %s.", id);
        } else if (!package_replaces_file(target_id, "model", kv(was, "model"))) {
            snprintf(why, why_cap, "%s is not pointing at an older replaced file for %s.", id, target_id);
        } else {
            snprintf(old_model, sizeof(old_model), "%s", base_name(kv(was, "model")));
            char vis_path[MAX_PATH_LEN] = "", sup_path[MAX_PATH_LEN] = "";
            if (new_vision[0]) {
                path_join(vis_path, sizeof(vis_path), g_cfg.models_dir, new_vision);
                if (stat(vis_path, &st) != 0 || !header_admits_vision(new_path)) new_vision[0] = '\0';
            }
            if (new_support[0]) {
                path_join(sup_path, sizeof(sup_path), g_cfg.models_dir, new_support);
                if (stat(sup_path, &st) != 0) new_support[0] = '\0';
            }
            char rev[96];
            rev_now(rev, sizeof(rev));
            reg_pair head = {NULL, NULL, NULL};
            reg_pair *tail = &head;
            bool has_rev = false;
            for (const reg_pair *p = was->pairs; p; p = p->next) {
                if (!p->key || !p->key[0]) continue;
                reg_pair *np = calloc(1, sizeof(*np));
                if (!np) continue;
                np->key = (char *)p->key;
                if (strcmp(p->key, "model") == 0) {
                    np->value = new_path;
                } else if (strcmp(p->key, "rev") == 0) {
                    np->value = rev;
                    has_rev = true;
                } else if (strcmp(p->key, "vision") == 0 && p->value &&
                           package_replaces_file(target_id, "vision", p->value)) {
                    snprintf(old_vision, sizeof(old_vision), "%s", base_name(p->value));
                    np->value = new_vision[0] ? new_vision : (char *)"";
                } else if (strcmp(p->key, "mtp_model") == 0 && p->value &&
                           package_replaces_file(target_id, "support", p->value)) {
                    snprintf(old_support, sizeof(old_support), "%s", base_name(p->value));
                    np->value = new_support[0] ? new_support : (char *)"";
                } else {
                    np->value = p->value;
                }
                tail->next = np;
                tail = np;
            }
            if (!has_rev) {
                reg_pair *added = calloc(1, sizeof(*added));
                if (added) {
                    added->key = (char *)"rev";
                    added->value = rev;
                    tail->next = added;
                    tail = added;
                }
            }
            swapped = registry_put(g_cfg.registry, id, head.next);
            if (swapped) registry_stamped(id);
            for (reg_pair *p = head.next; p;) { reg_pair *nxt = p->next; free(p); p = nxt; }
            if (!swapped) snprintf(why, why_cap, "Could not save the updated model entry.");
        }
        registry_free(&reg);
    } else {
        snprintf(why, why_cap, "The models list could not be read.");
    }
    pthread_mutex_unlock(&g_sync_mu);
    if (!swapped) return why[0] && strstr(why, "No model") ? 404 : 400;

    bool deleted_old = false;
    long long freed = 0;
    if (remove_old && old_model[0]) {
        char dwhy[256] = "";
        int rc = replaced_file_delete_local(old_model, &freed, dwhy, sizeof(dwhy));
        if (rc == 200) deleted_old = true;
        if (rc != 409) replaced_file_cleanup_peers_for(old_model, id);
        if (old_vision[0]) {
            long long vf = 0;
            int vrc = replaced_file_delete_local(old_vision, &vf, dwhy, sizeof(dwhy));
            if (vrc == 200) freed += vf;
            if (vrc != 409) replaced_file_cleanup_peers_for(old_vision, id);
        }
        if (old_support[0]) {
            long long sf = 0;
            int src = replaced_file_delete_local(old_support, &sf, dwhy, sizeof(dwhy));
            if (src == 200) freed += sf;
            if (src != 409) replaced_file_cleanup_peers_for(old_support, id);
        }
    }
    if (out) {
        buf_puts(out, "{\"switched\":true,\"id\":");
        json_escape(out, id);
        buf_puts(out, ",\"model\":");
        json_escape(out, new_path);
        buf_printf(out, ",\"deletedOld\":%s,\"freedBytes\":%lld}",
                   deleted_old ? "true" : "false", freed);
    }
    log_line("update: switched %s from %s to %s%s",
             id, old_model, base_name(new_path), deleted_old ? " (removed old file)" : "");
    return 200;
}

static void finish_download(const char *id, int code, bool cancelled, bool adopted) {
    bool registered = false;
    char old_vision[256] = "", old_support[256] = "";
    if (code == 0 && !cancelled) {
        int count = 0;
        const catalog_item *items = catalog_lock(&count);
        const catalog_item *it = catalog_find(items, count, id);
        const package_meta *meta = package_for(id);
        char vision[512] = "", support[512] = "";
        char *beside[] = { vision, support };
        const char *beside_id[] = { meta ? meta->companion : NULL,
                                    meta ? meta->support : NULL };
        for (int p = 0; p < 2; p++) {
            if (!it || !beside_id[p] || !beside_id[p][0]) continue;
            const catalog_item *side = catalog_find(items, count, beside_id[p]);
            if (side) snprintf(beside[p], 512, "%s", side->model);
        }
        bool found = it != NULL;
        bool runnable = it && it->runnable;
        char item_id[128] = "", model_name[512] = "", extras[8192] = "";
        if (it) {
            snprintf(item_id, sizeof(item_id), "%s", it->id);
            snprintf(model_name, sizeof(model_name), "%s", it->model);
            snprintf(extras, sizeof(extras), "%s", it->extras);
        }
        catalog_unlock();
        bool complete = false;
        if (found) {
            char path[MAX_PATH_LEN];
            path_join(path, sizeof(path), g_cfg.models_dir, model_name);
            struct stat st;
            complete = stat(path, &st) == 0;
            char *save = NULL;
            for (char *f = strtok_r(extras, " ", &save); f; f = strtok_r(NULL, " ", &save)) {
                char extra[MAX_PATH_LEN]; path_join(extra, sizeof(extra), g_cfg.models_dir, f);
                if (stat(extra, &st) != 0) complete = false;
            }
            for (int p = 0; p < 2; p++) {
                if (!beside[p][0]) continue;
                char extra[MAX_PATH_LEN];
                path_join(extra, sizeof(extra), g_cfg.models_dir, beside[p]);
                if (stat(extra, &st) != 0) complete = false;
            }
            if (complete && runnable) {
                gguf_header g; gguf_read(path, &g);
                int context = meta && meta->context ? meta->context : default_context_for_gguf(&g);
                if (context <= 0) context = SUP_DEFAULT_CONTEXT;
                char ctx[32]; snprintf(ctx, sizeof(ctx), "%d", context);
                if (vision[0] && !header_admits_vision(path)) vision[0] = '\0';
                const bool support_dflash = meta && support[0] && engine_names_dflash_file(support);
                const bool meta_dspark = meta && meta->dspark;
                const bool meta_mtp = meta && meta->mtp;
                pthread_mutex_lock(&g_sync_mu);
                registry reg; registry_load(&reg, g_cfg.registry);
                const reg_entry *was = registry_get(&reg, item_id);
                if (!was) {
                    char rev[96];
                    rev_now(rev, sizeof(rev));
                    reg_pair stamp = {"rev", rev, NULL};
                    reg_pair args = {"extra_args", (char *)(meta ? meta->args : ""), &stamp};
                    reg_pair support_model = {"mtp_model", support, &args};
                    reg_pair dflash = {"dflash",
                        support_dflash ? (char *)"true" : (char *)"", &support_model};
                    reg_pair dspark = {"dspark",
                        meta_dspark && support[0] ? (char *)"true" : (char *)"",
                        &dflash};
                    reg_pair mtp = {"mtp",
                        meta_mtp ? (char *)"true" : (char *)"", &dspark};
                    reg_pair vis = {"vision", vision, &mtp};
                    reg_pair context_pair = {"ctx", ctx, &vis};
                    reg_pair model = {"model", path, &context_pair};
                    registered = registry_put(g_cfg.registry, item_id, &model);
                    if (registered) registry_stamped(item_id);
                } else if (strcmp(kv(was, "model"), path) == 0) {
                    registered = true;
                } else {
                    char rev[96];
                    rev_now(rev, sizeof(rev));
                    reg_pair head = {NULL, NULL, NULL};
                    reg_pair *tail = &head;
                    bool has_model = false, has_rev = false, has_vis = false;
                    bool has_sup = false, has_df = false, has_ds = false, has_mtp = false;
                    const bool replacing_support = kv(was, "mtp_model")[0] &&
                        package_replaces_file(item_id, "support", kv(was, "mtp_model"));
                    for (const reg_pair *p = was->pairs; p; p = p->next) {
                        if (!p->key || !p->key[0]) continue;
                        reg_pair *np = calloc(1, sizeof(*np));
                        if (!np) continue;
                        np->key = (char *)p->key;
                        if (strcmp(p->key, "model") == 0) { np->value = path; has_model = true; }
                        else if (strcmp(p->key, "rev") == 0) { np->value = rev; has_rev = true; }
                        else if (strcmp(p->key, "vision") == 0 && p->value &&
                                 package_replaces_file(item_id, "vision", p->value)) {
                            snprintf(old_vision, sizeof(old_vision), "%s", base_name(p->value));
                            np->value = vision[0] ? vision : (char *)"";
                            has_vis = vision[0] != '\0';
                        } else if (strcmp(p->key, "mtp_model") == 0 && replacing_support) {
                            snprintf(old_support, sizeof(old_support), "%s", base_name(p->value));
                            np->value = support[0] ? support : (char *)"";
                            has_sup = support[0] != '\0';
                        } else if (strcmp(p->key, "dflash") == 0 && replacing_support) {
                            np->value = (support[0] && support_dflash) ? (char *)"true" : (char *)"";
                            has_df = true;
                        } else if (strcmp(p->key, "dspark") == 0 && replacing_support) {
                            np->value = (meta_dspark && support[0]) ? (char *)"true" : (char *)"";
                            has_ds = true;
                        } else np->value = p->value;
                        if (strcmp(p->key, "vision") == 0 && np->value && np->value[0]) has_vis = true;
                        if (strcmp(p->key, "mtp_model") == 0 && np->value && np->value[0]) has_sup = true;
                        if (strcmp(p->key, "dflash") == 0 && np->value && np->value[0]) has_df = true;
                        if (strcmp(p->key, "dspark") == 0 && np->value && np->value[0]) has_ds = true;
                        if (strcmp(p->key, "mtp") == 0 && np->value && np->value[0]) has_mtp = true;
                        tail->next = np;
                        tail = np;
                    }
                    const char *ak[7];
                    const char *av[7];
                    int na = 0;
                    if (!has_model) { ak[na] = "model"; av[na++] = path; }
                    if (!has_rev) { ak[na] = "rev"; av[na++] = rev; }
                    if (!has_vis && vision[0]) { ak[na] = "vision"; av[na++] = vision; }
                    if (!has_sup && support[0]) { ak[na] = "mtp_model"; av[na++] = support; }
                    if (!has_df && support_dflash) { ak[na] = "dflash"; av[na++] = "true"; }
                    if (!has_ds && meta_dspark && support[0]) { ak[na] = "dspark"; av[na++] = "true"; }
                    if (!has_mtp && meta_mtp) { ak[na] = "mtp"; av[na++] = "true"; }
                    for (int k = 0; k < na; k++) {
                        reg_pair *added = calloc(1, sizeof(*added));
                        if (!added) continue;
                        added->key = (char *)ak[k];
                        added->value = (char *)av[k];
                        tail->next = added;
                        tail = added;
                    }
                    registered = registry_put(g_cfg.registry, item_id, head.next);
                    if (registered) registry_stamped(item_id);
                    for (reg_pair *p = head.next; p;) { reg_pair *nxt = p->next; free(p); p = nxt; }
                }
                registry_free(&reg);
                pthread_mutex_unlock(&g_sync_mu);
            }
        }
        if (!complete) code = -2;
    }
    char replace_after[256] = "";
    bool cleanup_companions = false;
    pthread_mutex_lock(&g_dl.mu);
    snprintf(replace_after, sizeof(replace_after), "%s", g_dl.replace_after_file);
    cleanup_companions = g_dl.replace_cleanup_companions;
    g_dl.replace_after_file[0] = '\0';
    g_dl.replace_cleanup_companions = false;
    g_dl.active = false;
    g_dl.exit_code = cancelled ? -1 : code;
    g_dl.registered = registered;
    g_dl.pid = 0;
    g_dl.started_at = g_dl.started_at > 0 ? now_sec() - g_dl.started_at : 0;
    snprintf(g_dl.state, sizeof(g_dl.state), "%s", cancelled ? "idle" : code == 0 ? "complete" : "failed");
    snprintf(g_dl.stage, sizeof(g_dl.stage), "%s", cancelled ? "cancelled" : code == 0 ? "complete" : "failed");
    if (code == 0 && !cancelled) { g_dl.percent = 100; g_dl.have_percent = true; }
    if (code != 0 && !cancelled) {
        if (adopted) snprintf(g_dl.error, sizeof(g_dl.error), "The fetch stopped before all its files arrived.");
        else if (code == -2) snprintf(g_dl.error, sizeof(g_dl.error), "The download finished without all package files.");
        else if (g_dl.last_line[0]) snprintf(g_dl.error, sizeof(g_dl.error), "%s", g_dl.last_line);
        else snprintf(g_dl.error, sizeof(g_dl.error), "The download stopped before it finished.");
    }
    pthread_mutex_unlock(&g_dl.mu);
    if (code == 0 && !cancelled && registered && (replace_after[0] || cleanup_companions)) {
        char dwhy[256] = "";
        if (replace_after[0]) {
            if (replaced_file_delete_local(replace_after, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(replace_after, id);
        }
        if (old_vision[0]) {
            if (replaced_file_delete_local(old_vision, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(old_vision, id);
        }
        if (old_support[0]) {
            if (replaced_file_delete_local(old_support, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(old_support, id);
        }
    }
    log_line("fetching %s %s", id, cancelled ? "cancelled" : code == 0 ? "finished" : "failed");
}

static bool download_model_loaded(void) {
    pthread_mutex_lock(&g_instance_mu);
    bool loaded = g_child_pid > 0 || run_state_up(g_instance.state);
    pthread_mutex_unlock(&g_instance_mu);
    return loaded;
}

static bool download_is_large(const char *id) {
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *it = catalog_find(items, count, id);
    long long bytes = it ? human_bytes(it->size) : 0;
    catalog_unlock();
    return bytes <= 0 || bytes >= 8LL * 1024 * 1024 * 1024;
}

static void dl_queue_remove_at_locked(int idx) {
    for (int q = idx; q + 1 < g_dl.queue_n; q++) {
        snprintf(g_dl.queue[q], sizeof(g_dl.queue[0]), "%s", g_dl.queue[q + 1]);
        snprintf(g_dl.queue_body[q], sizeof(g_dl.queue_body[0]), "%s", g_dl.queue_body[q + 1]);
    }
    if (g_dl.queue_n > 0) {
        g_dl.queue_n--;
        g_dl.queue[g_dl.queue_n][0] = '\0';
        g_dl.queue_body[g_dl.queue_n][0] = '\0';
    }
}

static void dl_record_refused_locked(const char *id, const char *why) {
    const package_meta *meta = package_for(id);
    snprintf(g_dl.id, sizeof(g_dl.id), "%s", id);
    snprintf(g_dl.label, sizeof(g_dl.label), "%s", meta && meta->name && meta->name[0] ? meta->name : id);
    snprintf(g_dl.state, sizeof(g_dl.state), "failed");
    snprintf(g_dl.stage, sizeof(g_dl.stage), "refused");
    snprintf(g_dl.error, sizeof(g_dl.error), "%s", why ? why : "");
    g_dl.exit_code = DOWNLOAD_CANNOT_FETCH;
    g_dl.registered = false;
    g_dl.percent = 0;
    g_dl.have_percent = false;
    g_dl.started_at = 0;
    g_dl.split = false;
    g_dl.paused = false;
    g_dl.cancel = false;
    g_dl.waiting_for[0] = '\0';
    g_dl.split_summary[0] = '\0';
    g_dl.split_have = 0;
    g_dl.split_total = 0;
    g_dl.generation++;
}

static void fire_queue(void) {
    if (split_handoff_is_live(true, NULL, 0, NULL, 0)) return;
    char next[128] = "", next_body[4096] = "";
    pthread_mutex_lock(&g_dl.mu);
    if (!g_dl.active && g_dl.queue_n > 0)
        snprintf(next, sizeof(next), "%s", g_dl.queue[0]);
    pthread_mutex_unlock(&g_dl.mu);
    if (!next[0] || (download_model_loaded() && download_is_large(next))) return;
    char why[512] = "";
    const int refused = download_refusal(next, why, sizeof(why));
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) return;
    pthread_mutex_lock(&g_download_start_mu);
    pthread_mutex_lock(&g_dl.mu);
    const bool still = !g_dl.active && g_dl.queue_n > 0 && !strcmp(next, g_dl.queue[0]);
    if (still) {
        snprintf(next_body, sizeof(next_body), "%s", g_dl.queue_body[0]);
        dl_queue_remove_at_locked(0);
    }
    if (still && refused) dl_record_refused_locked(next, why);
    pthread_mutex_unlock(&g_dl.mu);
    pthread_mutex_unlock(&g_download_start_mu);
    if (still && !refused) {
        buf body_buf = {0};
        const char *b = next_body;
        while (*b == ' ' || *b == '\t' || *b == '\n' || *b == '\r') b++;
        if (b[0] == '{') {
            const char *inner = b + 1;
            while (*inner == ' ' || *inner == '\t' || *inner == '\n' || *inner == '\r') inner++;
            if (*inner == '}') {
                buf_puts(&body_buf, "{\"id\":");
                json_escape(&body_buf, next);
                buf_puts(&body_buf, ",\"allowDuringInference\":true}");
            } else {
                buf_puts(&body_buf, "{\"allowDuringInference\":true,");
                buf_puts(&body_buf, inner);
            }
            b = body_buf.ptr ? body_buf.ptr : "";
        } else {
            buf_puts(&body_buf, "{\"id\":");
            json_escape(&body_buf, next);
            buf_puts(&body_buf, ",\"allowDuringInference\":true}");
            b = body_buf.ptr ? body_buf.ptr : "";
        }
        const int status = start_download_body(next, b, why, sizeof(why));
        buf_free(&body_buf);
        if (status != 202) {
            pthread_mutex_lock(&g_dl.mu);
            if (status == 409 && g_dl.active && g_dl.queue_n < (int)(sizeof(g_dl.queue) / sizeof(g_dl.queue[0]))) {
                for (int q = g_dl.queue_n; q > 0; q--) {
                    snprintf(g_dl.queue[q], sizeof(g_dl.queue[0]), "%s", g_dl.queue[q - 1]);
                    snprintf(g_dl.queue_body[q], sizeof(g_dl.queue_body[0]), "%s", g_dl.queue_body[q - 1]);
                }
                snprintf(g_dl.queue[0], sizeof(g_dl.queue[0]), "%s", next);
                snprintf(g_dl.queue_body[0], sizeof(g_dl.queue_body[0]), "%s", next_body);
                g_dl.queue_n++;
            } else if (!g_dl.active) {
                dl_record_refused_locked(next, why[0] ? why : "The download could not start.");
            }
            pthread_mutex_unlock(&g_dl.mu);
            log_line("fetch %s could not start: %s", next, why[0] ? why : "refused");
        }
    }
}

void *download_queue_worker(void *unused) {
    (void)unused;
    for (;;) { fire_queue(); sleep(1); }
    return NULL;
}

static void *await_download(void *arg) {
    download_job *job = arg;
    int status = 0;
    pid_t waited;
    do { waited = waitpid(job->pid, &status, 0); } while (waited < 0 && errno == EINTR);
    int code = waited > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (job->pumping) pthread_join(job->pump, NULL);
    pthread_mutex_lock(&g_dl.mu);
    bool cancelled = !strcmp(g_dl.state, "cancelling");
    pthread_mutex_unlock(&g_dl.mu);
    finish_download(job->item.id, code, cancelled, false);
    free(job);
    fire_queue();
    return NULL;
}

static bool download_argv_matches(pid_t pid, const char *want_id,
                                  char *id_out, size_t id_cap, double *started_out) {
    if (!g_cfg.downloader[0] || !g_cfg.models_dir[0]) return false;
    int mib[3] = {CTL_KERN, KERN_PROCARGS2, pid};
    size_t size = 0;
    if (sysctl(mib, 3, NULL, &size, NULL, 0) != 0 || size < sizeof(int) * 2) return false;
    char *buf = malloc(size);
    if (!buf) return false;
    if (sysctl(mib, 3, buf, &size, NULL, 0) != 0) { free(buf); return false; }
    int argc = 0;
    memcpy(&argc, buf, sizeof(int));
    char *p = buf + sizeof(int), *end = buf + size;
    while (p < end && *p) p++;
    while (p < end && !*p) p++;
    char *arg[6] = {0};
    int n = 0;
    while (p < end && n < argc && n < 6) { arg[n++] = p; p += strlen(p) + 1; }
    const bool match = n >= 5
        && !strcmp(arg[0], "/bin/sh")
        && !strcmp(arg[1], g_cfg.downloader)
        && !strcmp(arg[3], "--dir")
        && !strcmp(arg[4], g_cfg.models_dir)
        && arg[2][0]
        && (!want_id || !strcmp(arg[2], want_id));
    if (match) {
        if (id_out && id_cap) snprintf(id_out, id_cap, "%s", arg[2]);
        if (started_out) {
            struct proc_bsdinfo info;
            if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) > 0)
                *started_out = (double)info.pbi_start_tvsec + (double)info.pbi_start_tvusec / 1e6;
        }
    }
    free(buf);
    return match;
}

static bool find_running_download(pid_t *pid_out, char *id_out, size_t id_cap, double *started_out) {
    const int bytes = proc_listpids(PROC_ALL_PIDS, 0, NULL, 0);
    if (bytes <= 0) return false;
    const int room = bytes / (int)sizeof(pid_t) + 16;
    pid_t *pids = calloc((size_t)room, sizeof(pid_t));
    if (!pids) return false;
    const int got = proc_listpids(PROC_ALL_PIDS, 0, pids, room * (int)sizeof(pid_t));
    const int count = got > 0 ? got / (int)sizeof(pid_t) : 0;
    bool found = false;
    for (int i = 0; i < count && !found; i++) {
        if (pids[i] <= 0) continue;
        if (!download_argv_matches(pids[i], NULL, id_out, id_cap, started_out)) continue;
        *pid_out = pids[i];
        found = true;
    }
    free(pids);
    return found;
}

static void *watch_adopted_download(void *arg) {
    adopt_watch *w = arg;
    for (;;) {
        struct timespec nap = {2, 0};
        nanosleep(&nap, NULL);
        bool running;
        if (w->by_process) {
            running = download_argv_matches(w->pid, w->id, NULL, 0, NULL);
        } else {
            pid_t pid = 0; char id[128] = "", label[256] = ""; double started = 0;
            running = download_in_flight(&pid, id, sizeof(id), label, sizeof(label), &started);
        }
        if (!running) break;
    }
    char id[128];
    bool cancelled;
    pthread_mutex_lock(&g_dl.mu);
    const bool mine = g_dl.active && g_dl.generation == w->generation;
    cancelled = !strcmp(g_dl.state, "cancelling");
    snprintf(id, sizeof(id), "%s", g_dl.id);
    pthread_mutex_unlock(&g_dl.mu);
    if (mine) finish_download(id, 0, cancelled, true);
    free(w);
    return NULL;
}

void adopt_running_download(void) {
    pid_t pid = 0; char id[128] = "", label[256] = ""; double started = 0;
    bool by_process = false;
    if (download_in_flight(&pid, id, sizeof(id), label, sizeof(label), &started)) {
        if (!id[0]) {
            log_line("fetch lock is held with no download record; leaving it alone");
            return;
        }
    } else if (find_running_download(&pid, id, sizeof(id), &started)) {
        by_process = true;
        snprintf(label, sizeof(label), "%s", id);
    } else {
        return;
    }
    if (started <= 0) started = now_sec();
    pthread_mutex_lock(&g_dl.mu);
    snprintf(g_dl.id, sizeof(g_dl.id), "%s", id);
    snprintf(g_dl.label, sizeof(g_dl.label), "%s", label[0] ? label : id);
    snprintf(g_dl.state, sizeof(g_dl.state), "running");
    snprintf(g_dl.stage, sizeof(g_dl.stage), "still downloading");
    g_dl.active = true; g_dl.percent = 0; g_dl.have_percent = false;
    g_dl.last_line[0] = '\0'; g_dl.error[0] = '\0'; g_dl.exit_code = -1; g_dl.registered = false;
    g_dl.pid = pid;
    g_dl.started_at = started;
    g_dl.rate = 0; g_dl.sample_at = 0; g_dl.sample_bytes = 0; g_dl.have_seen = 0;
    const int generation = ++g_dl.generation;
    pthread_mutex_unlock(&g_dl.mu);
    log_line("fetching %s is still running (pid %d, %.0fs elapsed, found via %s); resuming watch",
             id, (int)pid, now_sec() - started, by_process ? "command line" : "record");
    adopt_watch *w = calloc(1, sizeof(*w));
    if (!w) return;
    w->generation = generation; w->by_process = by_process; w->pid = pid;
    snprintf(w->id, sizeof(w->id), "%s", id);
    pthread_t watcher;
    if (pthread_create(&watcher, NULL, watch_adopted_download, w) == 0) pthread_detach(watcher);
    else free(w);
}

static int download_chain(const char *id, char chain[3][128]) {
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *it = catalog_find(items, count, id);
    const package_meta *meta = package_for(id);
    int n = 0;
    if (!it) { catalog_unlock(); return 0; }
    snprintf(chain[n++], 128, "%s", id);
    const catalog_item *beside[] = {
        it && meta && meta->companion[0] ? catalog_find(items, count, meta->companion) : NULL,
        it && meta && meta->support[0] ? catalog_find(items, count, meta->support) : NULL,
    };
    for (int p = 0; p < 2; p++)
        if (beside[p] && !catalog_has_extra(it, beside[p]->model))
            snprintf(chain[n++], 128, "%s", beside[p]->id);
    catalog_unlock();
    return n;
}

static bool download_step_refused(const char *step, char *said, size_t said_cap) {
    said[0] = '\0';
    int fds[2];
    if (pipe(fds) != 0) return false;
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return false; }
    if (pid == 0) {
        setpgid(0, 0);
        const int quiet = open("/dev/null", O_RDONLY);
        if (quiet >= 0) { dup2(quiet, STDIN_FILENO); if (quiet != STDIN_FILENO) close(quiet); }
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[0]);
        close(fds[1]);
        close_extra_fds();
        char *args[] = {"/bin/sh", g_cfg.downloader, (char *)step, "--dir", g_cfg.models_dir, "--check", NULL};
        execv("/bin/sh", args);
        _exit(127);
    }
    setpgid(pid, pid);
    close(fds[1]);
    buf out = {0};
    char chunk[4096];
    const double until = now_sec() + 20.0;
    bool timed_out = false;
    for (;;) {
        const double left = until - now_sec();
        if (left <= 0) { timed_out = true; break; }
        struct pollfd pfd = {fds[0], POLLIN, 0};
        const int r = poll(&pfd, 1, (int)(left * 1000.0) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) { timed_out = true; break; }
        if (r < 0) break;
        const ssize_t got = read(fds[0], chunk, sizeof(chunk) - 1);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        chunk[got] = '\0';
        if (out.len < 16384) buf_puts(&out, chunk);
    }
    close(fds[0]);
    int status = 0;
    for (;;) {
        const pid_t w = timed_out ? 0 : waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        if (w < 0) { status = 0; timed_out = true; break; }
        if (timed_out || now_sec() >= until) {
            timed_out = true;
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            break;
        }
        usleep(20000);
    }
    const bool refused = !timed_out && WIFEXITED(status) && WEXITSTATUS(status) == DOWNLOAD_CANNOT_FETCH;
    if (refused) {
        size_t end = out.len;
        while (end > 0 && (out.ptr[end - 1] == '\n' || out.ptr[end - 1] == '\r' || out.ptr[end - 1] == ' ')) end--;
        size_t start = end;
        while (start > 0 && out.ptr[start - 1] != '\n') start--;
        const size_t n = end - start < said_cap - 1 ? end - start : said_cap - 1;
        if (n > 0) memcpy(said, out.ptr + start, n);
        said[n] = '\0';
        if (!said[0]) snprintf(said, said_cap, "the download program says this machine cannot fetch %s", step);
    } else if (timed_out) {
        log_line("fetch check for %s timed out after 20 s; downloading anyway", step);
    }
    buf_free(&out);
    return refused;
}

static int download_refusal(const char *id, char *why, size_t why_cap) {
    char chain[3][128];
    const int n = download_chain(id, chain);
    for (int step = 0; step < n; step++) {
        char said[640];
        if (download_step_refused(chain[step], said, sizeof(said))) {
            snprintf(why, why_cap, "%s", said);
            log_line("fetch %s rejected before starting: %s", id, said);
            return 422;
        }
    }
    return 0;
}

static int start_download_locked(const char *id, const char *req_body, bool override, char *why, size_t why_cap) {
    if (!g_cfg.downloader[0]) { snprintf(why, why_cap, "This machine has no download program."); return 503; }
    if (!id || !id[0] || strchr(id, '/') != NULL) {
        snprintf(why, why_cap, "A download target is a name, not a path.");
        return 400;
    }
    int validate_count = 0;
    const catalog_item *validate_items = catalog_lock(&validate_count);
    const catalog_item *validate = catalog_find(validate_items, validate_count, id);
    int invalid = !validate ? 404 : (!validate->runnable && !validate->model[0]) ? 400 : 0;
    catalog_unlock();
    if (invalid) {
        snprintf(why, why_cap, "%s", invalid == 404 ? "No target by that id." : "That target is not a model.");
        return invalid;
    }
    char live_id[128] = "", live_name[128] = "";
    if (split_handoff_is_live(true, live_id, sizeof(live_id), live_name, sizeof(live_name))) {
        if (strcmp(live_id, id) == 0)
            snprintf(why, why_cap, "That download is already running on %s.",
                     live_name[0] ? live_name : "another Mac");
        else
            snprintf(why, why_cap, "Another download is already running on %s. Wait for it to finish.",
                     live_name[0] ? live_name : "another Mac");
        return 409;
    }
    bool held = !override && download_model_loaded() && download_is_large(id);
    pthread_mutex_lock(&g_dl.mu);
    bool active = g_dl.active;
    char running_id[128];
    snprintf(running_id, sizeof(running_id), "%s", g_dl.id);
    if (override && active) {
        pthread_mutex_unlock(&g_dl.mu);
        snprintf(why, why_cap, "Another download is running. Wait for it to finish.");
        return 409;
    }
    if (override) {
        for (int q = 0; q < g_dl.queue_n; q++) {
            if (strcmp(id, g_dl.queue[q])) continue;
            dl_queue_remove_at_locked(q);
            break;
        }
    }
    if (active || held || (!override && g_dl.queue_n > 0)) {
        int at = -1;
        for (int q = 0; q < g_dl.queue_n; q++)
            if (strcmp(id, g_dl.queue[q]) == 0) { at = q; break; }
        const int room = (int)(sizeof(g_dl.queue) / sizeof(g_dl.queue[0]));
        bool taken = false;
        if (active && strcmp(id, running_id) == 0) {
            snprintf(why, why_cap, "That download is already running.");
        } else if (at >= 0) {
            snprintf(why, why_cap, "That download is already queued.");
        } else if (g_dl.queue_n >= room) {
            snprintf(why, why_cap, "The download queue is full.");
        } else {
            snprintf(g_dl.queue[g_dl.queue_n], sizeof(g_dl.queue[0]), "%s", id);
            snprintf(g_dl.queue_body[g_dl.queue_n], sizeof(g_dl.queue_body[0]), "%s", req_body ? req_body : "");
            g_dl.queue_n++;
            snprintf(why, why_cap, "%s", active ? "Queued behind the running download." : "Waiting for the model to unload.");
            taken = true;
        }
        pthread_mutex_unlock(&g_dl.mu);
        if (taken) split_handoff_clear();
        return taken ? 202 : 409;
    }
    pthread_mutex_unlock(&g_dl.mu);
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *it = catalog_find(items, count, id);
    if (!it || (!it->runnable && !it->model[0])) {
        snprintf(why, why_cap, "%s", it ? "That target is not a model." : "No target by that id.");
        int result = it ? 400 : 404;
        catalog_unlock();
        return result;
    }
    download_job *job = calloc(1, sizeof(*job));
    if (!job) {
        catalog_unlock();
        snprintf(why, why_cap, "This machine could not start the download: out of memory.");
        return 500;
    }
    job->item = *it; job->meta = package_for(id);
    catalog_unlock();
    char chain[3][128];
    const int chain_count = download_chain(id, chain);
    int fds[2];
    if (pipe(fds) != 0) { free(job); snprintf(why, why_cap, "This machine could not start the download."); return 500; }
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); free(job); snprintf(why, why_cap, "This machine could not start the download."); return 500; }
    char hf_token[512] = "";
    const bool have_hf_token = hf_token_read(hf_token, sizeof(hf_token));
    if (pid == 0) {
        setsid();
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        dup2(fds[1], STDOUT_FILENO); dup2(fds[1], STDERR_FILENO);
        close(fds[0]); close(fds[1]);
        close_extra_fds();
        setenv("NO_COLOR", "1", 1);
        if (have_hf_token) setenv("HF_TOKEN", hf_token, 1);
        const char *unrecorded = download_record_take(job->item.id, job->meta ? job->meta->name : job->item.id);
        if (unrecorded) {
            printf("This download did not start: %s.\n", unrecorded);
            fflush(stdout);
            _exit(1);
        }
        for (int step = 0; step < chain_count; step++) {
            char *step_args[] = { "/bin/sh", g_cfg.downloader, chain[step],
                                  "--dir", g_cfg.models_dir, NULL };
            if (step + 1 == chain_count) { execv("/bin/sh", step_args); _exit(127); }
            pid_t first = fork();
            if (first < 0) _exit(127);
            if (first == 0) { execv("/bin/sh", step_args); _exit(127); }
            int status = 0; pid_t w;
            do { w = waitpid(first, &status, 0); } while (w < 0 && errno == EINTR);
            if (w < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) _exit(1);
        }
        _exit(0);
    }
    close(fds[1]); job->pid = pid;
    split_handoff_clear();
    char replace_after_file[256] = "";
    bool replace_cleanup_companions = false;
    if (req_body && req_body[0]) {
        char rep_mode[32] = "", rep_file[256] = "";
        json_top_field(req_body, "replaceOld", rep_mode, sizeof(rep_mode));
        json_top_field(req_body, "oldFile", rep_file, sizeof(rep_file));
        if (strcmp(rep_mode, "before") == 0 || strcmp(rep_mode, "after") == 0)
            replace_cleanup_companions = true;
        if (strcmp(rep_mode, "after") == 0) {
            if (rep_file[0] && package_replaces_file(id, "model", rep_file)) {
                snprintf(replace_after_file, sizeof(replace_after_file), "%s", base_name(rep_file));
            } else {
                registry rreg;
                if (registry_load(&rreg, g_cfg.registry)) {
                    const reg_entry *re = registry_get(&rreg, id);
                    if (re && package_replaces_file(id, "model", kv(re, "model")))
                        snprintf(replace_after_file, sizeof(replace_after_file), "%s", base_name(kv(re, "model")));
                    registry_free(&rreg);
                }
            }
        }
    }
    pthread_mutex_lock(&g_dl.mu);
    snprintf(g_dl.id, sizeof(g_dl.id), "%s", id);
    snprintf(g_dl.label, sizeof(g_dl.label), "%s", job->meta ? job->meta->name : id);
    snprintf(g_dl.state, sizeof(g_dl.state), "running");
    g_dl.active = true; g_dl.percent = 0; g_dl.have_percent = false;
    g_dl.last_line[0] = '\0'; g_dl.error[0] = '\0'; g_dl.exit_code = -1; g_dl.registered = false;
    g_dl.started_at = now_sec(); g_dl.pid = pid;
    g_dl.generation++;
    g_dl.rate = 0; g_dl.sample_at = 0; g_dl.sample_bytes = 0; g_dl.have_seen = 0;
    g_dl.split = false; g_dl.paused = false; g_dl.cancel = false;
    g_dl.waiting_for[0] = '\0'; g_dl.split_summary[0] = '\0';
    g_dl.split_have = 0; g_dl.split_total = 0;
    snprintf(g_dl.replace_after_file, sizeof(g_dl.replace_after_file), "%s", replace_after_file);
    g_dl.replace_cleanup_companions = replace_cleanup_companions;
    snprintf(g_dl.stage, sizeof(g_dl.stage), "starting");
    pthread_mutex_unlock(&g_dl.mu);
    int *out = malloc(sizeof(*out));
    if (out) {
        *out = fds[0];
        if (pthread_create(&job->pump, NULL, pump_download, out) == 0) job->pumping = true;
        else { close(fds[0]); free(out); }
    } else {
        close(fds[0]);
    }
    pthread_t done;
    if (pthread_create(&done, NULL, await_download, job) != 0) {
        kill(-pid, SIGTERM); kill(pid, SIGTERM);
        await_download(job);
        snprintf(why, why_cap, "This machine could not watch the download."); return 500;
    }
    pthread_detach(done);
    return 202;
}

int start_download(const char *id, bool override, char *why, size_t why_cap) {
    const int refused = download_refusal(id, why, why_cap);
    if (refused) return refused;
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }
    pthread_mutex_lock(&g_download_start_mu);
    int result = start_download_locked(id, NULL, override, why, why_cap);
    pthread_mutex_unlock(&g_download_start_mu);
    return result;
}

void cancel_download(void) {
    pthread_mutex_lock(&g_dl.mu);
    const bool active = g_dl.active;
    const bool is_split = active && g_dl.split;
    pid_t pid = g_dl.pid;
    if (active) snprintf(g_dl.state, sizeof(g_dl.state), "cancelling");
    if (is_split) g_dl.cancel = true;
    pthread_mutex_unlock(&g_dl.mu);
    if (!active) {
        (void)split_handoff_cancel();
        return;
    }
    if (is_split) { log_line("split fetch cancelled"); return; }
    if (pid > 0) { kill(-pid, SIGTERM); kill(pid, SIGTERM); log_line("fetch cancelled"); }
}

void stop_transfer(void) {
    cancel_transfer_watches();
    cancel_launch_companions();
    pthread_mutex_lock(&g_pull.mu);
    if (g_pull.active && !g_pull.app) g_pull.cancel = true;
    pthread_mutex_unlock(&g_pull.mu);
}

bool pull_route(const char *host, int port, const char *body,
                       const peer_route *skip, peer_route *out) {
    if (peer_route_now(host, port, skip, out)) return true;
    char links[PEER_ALT_MAX][64];
    const int count = json_strings(body, "links", links, PEER_ALT_MAX);
    route_candidate c[ROUTE_CANDIDATE_MAX];
    int n = 0;
    for (int i = 0; i < count && n < ROUTE_CANDIDATE_MAX; i++) {
        struct in_addr check;
        if (inet_pton(AF_INET, links[i], &check) != 1) continue;
        if ((ntohl(check.s_addr) >> 24) != 127 && local_address_is_ours(links[i])) continue;
        memset(&c[n], 0, sizeof(c[n]));
        snprintf(c[n].addr, sizeof(c[n].addr), "%s", links[i]);
        c[n].link = true;
        n++;
    }
    char ip[64] = "";
    if (resolve_v4(host, ip, sizeof(ip))) n = route_candidate_add(c, n, ROUTE_CANDIDATE_MAX, ip, true);
    return peer_route_choose(c, n, port, skip, out);
}

void *pull_worker(void *arg) {
    companion_transfer *transfer = arg;
    char host[256], file[256];
    int port;
    pthread_mutex_lock(&g_pull.mu);
    g_pull.slice = false;
    pthread_mutex_unlock(&g_pull.mu);
    pthread_mutex_lock(&g_pull.mu);
    snprintf(host, sizeof(host), "%s", g_pull.host);
    snprintf(file, sizeof(file), "%s", g_pull.file);
    port = g_pull.port;
    long long total = 0, have = 0;
    pthread_mutex_unlock(&g_pull.mu);

    buf url_path = {0};
    buf_puts(&url_path, "/models/file?name=");
    url_escape_name(&url_path, file);
    char dest[MAX_PATH_LEN], part[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, file);
    snprintf(part, sizeof(part), "%s.part", dest);

    char sidecar[MAX_PATH_LEN];
    snprintf(sidecar, sizeof(sidecar), "%s.total", part);
    buf asked_body = {0};
    pthread_mutex_lock(&g_pull.mu);
    buf_puts(&asked_body, g_pull.settings.ptr ? g_pull.settings.ptr : "");
    pthread_mutex_unlock(&g_pull.mu);
    const bool file_only = json_top_bool(asked_body.ptr, "fileOnly") == 1;
    const bool fresh = transfer || file_only;
    char binding_id[128] = "", binding_key[64] = "";
    if (transfer) {
        char main[256] = "";
        json_top_field(asked_body.ptr, "id", binding_id, sizeof(binding_id));
        json_top_field(asked_body.ptr, "main", main, sizeof(main));
        json_top_field(asked_body.ptr, "companion", binding_key, sizeof(binding_key));
        model_file_pin(&url_path, binding_id, main, binding_key, transfer->source_identity);
    } else if (json_top_value(asked_body.ptr, "slice", NULL)) {
        char id[128] = "", identity[96] = "";
        json_top_field(asked_body.ptr, "id", id, sizeof(id));
        json_top_field(asked_body.ptr, "identity", identity, sizeof(identity));
        model_file_pin(&url_path, id, file, "model", identity);
    }

    struct stat pst;
    long long from = 0;
    const bool untouched = !fresh || unlink(part) == 0 || errno == ENOENT;
    if (fresh) unlink(sidecar);
    const long long started_against = fresh ? 0 : read_part_total(sidecar);
    if (started_against > 0 && stat(part, &pst) == 0 && pst.st_size > 0 &&
        (long long)pst.st_size < started_against) {
        from = (long long)pst.st_size;
        log_line("resuming %s at %lld of %lld bytes", file, from, started_against);
    }

    int rc = untouched ? -1 : -3;
    int stalled = 0;
    double progress_at = now_sec();
    long long best = from;
    char via_port[64] = "";
    peer_route skip;
    memset(&skip, 0, sizeof(skip));
    int route_failures = 0;
    while (untouched) {
        peer_route r;
        via_port[0] = '\0';
        if (pull_route(host, port, asked_body.ptr, &skip, &r)) {
            char said[200];
            route_describe(&r, said, sizeof(said));
            if (r.ifname[0]) hardware_port_name(r.ifname, via_port, sizeof(via_port));
            log_line("pulling %s from %s, port %d", file, said, port);
        } else {
            memset(&r, 0, sizeof(r));
            snprintf(r.addr, sizeof(r.addr), "%s", host);
            log_line("pulling %s from %s:%d", file, host, port);
        }
        pthread_mutex_lock(&g_pull.mu);
        snprintf(g_pull.over, sizeof(g_pull.over), "%s", strcmp(r.addr, host) ? r.addr : "");
        snprintf(g_pull.via, sizeof(g_pull.via), "%s", r.ifname);
        snprintf(g_pull.via_port, sizeof(g_pull.via_port), "%s", via_port);
        g_pull.route = r;
        g_pull.reroute = false;
        pthread_mutex_unlock(&g_pull.mu);
        rc = fetch_to_file(r.addr, port, r.ifindex,
                           url_path.ptr ? url_path.ptr : "/models/file",
                           part, from, fresh ? NULL : sidecar, &have, &total, &g_pull.cancel);
        if (rc == -10) {
            from = !fresh && stat(part, &pst) == 0 ? (long long)pst.st_size : 0;
            memset(&skip, 0, sizeof(skip));
            continue;
        }
        if (rc == -1 || rc == -6) {
            const long long now_have = stat(part, &pst) == 0 ? (long long)pst.st_size : 0;
            if (now_have > best) { best = now_have; progress_at = now_sec(); route_failures = 0; }
            peer_route next;
            if (route_failures++ < 4 && pull_route(host, port, asked_body.ptr, &r, &next)) {
                char said[200];
                route_describe(&r, said, sizeof(said));
                log_line("pulling %s from %s failed (rc=%d at %lld bytes); trying next route",
                         file, said, rc, now_have);
                if (!fresh && now_have > 0) from = now_have;
                skip = r;
                continue;
            }
        }
        if (fresh || rc == 0 || rc == -4 || rc == -2 || rc == -3 || rc == -5 || rc == -7 || rc == -11) break;
        if (rc == -9) {
            unlink(part);
            unlink(sidecar);
            from = 0;
            if (++stalled >= 2) break;
            continue;
        }
        const long long now_have = stat(part, &pst) == 0 ? (long long)pst.st_size : 0;
        if (now_have <= 0) break;
        if (now_have > best) {
            best = now_have;
            progress_at = now_sec();
            stalled = 0;
        } else if (rc == -6 && ++stalled >= 2) {
            break;
        }
        if (now_sec() - progress_at > 300.0) break;
        from = now_have;
        log_line("pulling %s interrupted at %lld/%lld bytes (rc=%d); resuming from %s",
                 file, from, total, rc, host);
        pthread_mutex_lock(&g_pull.mu);
        snprintf(g_pull.stage, sizeof(g_pull.stage), "reconnecting");
        g_pull.bytes_per_second = 0;
        pthread_mutex_unlock(&g_pull.mu);
        for (int i = 0; i < 6 && !g_pull.cancel; i++) usleep(500000);
        if (g_pull.cancel) { rc = -4; break; }
    }
    buf_free(&url_path);
    if (rc == 0 && fresh && g_pull.cancel) rc = -4;
    struct stat confirmed = {0};
    if (rc == 0) {
        if (fresh) {
            if (stat(part, &confirmed) != 0) rc = -6;
            else if (renamex_np(part, dest, RENAME_EXCL) != 0)
                rc = errno == EEXIST ? -13 : errno == ENOTSUP ? -14 : -6;
        } else if (rename(part, dest) != 0) {
            rc = -6;
        }
        char mp[MAX_PATH_LEN];
        snprintf(mp, sizeof(mp), "%s.slice", dest);
        if (rc == 0) unlink(mp);
        snprintf(mp, sizeof(mp), "%s.sent", dest);
        if (rc == 0) unlink(mp);
        if (rc == 0) split_pending_clear(dest);
    }
    bool registered = false;
    char binding_error[512] = "";
    if (rc == 0) {
        if (transfer) {
            char landed[MAX_PATH_LEN];
            if (!model_export_readable(file, landed))
                snprintf(binding_error, sizeof(binding_error), "%s arrived but is not a readable GGUF.", file);
            else
                registered = companion_bind(binding_id, binding_key, landed, &transfer->binding,
                                            &confirmed, binding_error, sizeof(binding_error)) == 200;
            if (!registered) rc = -12;
        } else if (!file_only) {
            char id[128];
            pthread_mutex_lock(&g_pull.mu);
            snprintf(id, sizeof(id), "%s", g_pull.id);
            pthread_mutex_unlock(&g_pull.mu);
            if (!id[0]) {
                snprintf(id, sizeof(id), "%s", file);
                char *dot = strrchr(id, '.');
                if (dot) *dot = '\0';
            }
            registered = register_model(id, dest, asked_body.ptr ? asked_body.ptr : "");
        }
        pthread_mutex_lock(&g_pull.mu);
        g_pull.percent = 100;
        pthread_mutex_unlock(&g_pull.mu);
    } else if (untouched && (fresh || rc == -4 || rc == -9 || rc == -3)) {
        unlink(part);
        unlink(sidecar);
    }
    if (rc == 0 || rc == -12) unlink(sidecar);
    buf_free(&asked_body);

    pthread_mutex_lock(&g_pull.mu);
    g_pull.active = false;
    g_pull.total = total;
    g_pull.have = have;
    g_pull.cancel = false;
    g_pull.registered = registered;
    if (rc == 0) {
        snprintf(g_pull.stage, sizeof(g_pull.stage), "complete");
        g_pull.error[0] = '\0';
    } else {
        snprintf(g_pull.stage, sizeof(g_pull.stage), "failed");
        if (rc == -4) snprintf(g_pull.error, sizeof(g_pull.error), "The download was cancelled.");
        else if (rc == -2) snprintf(g_pull.error, sizeof(g_pull.error),
                                    "The other machine does not have %s.", file);
        else if (rc == -12) snprintf(g_pull.error, sizeof(g_pull.error), "%s", binding_error);
        else if (rc == -13) snprintf(g_pull.error, sizeof(g_pull.error),
                                     "%s appeared during the transfer and was not replaced.", file);
        else if (rc == -14) snprintf(g_pull.error, sizeof(g_pull.error),
                                     "This volume cannot publish %s without risking an existing file.", file);
        else if (rc == -7) snprintf(g_pull.error, sizeof(g_pull.error),
                                    "The other machine sent %s without saying how large it is, so its end "
                                    "could not be known. It was not added to the models here.", file);
        else if (rc == -6) snprintf(g_pull.error, sizeof(g_pull.error),
                                    "The copy of %s arrived incomplete (%lld of %lld bytes). "
                                    "It was not added to the models here.", file, have, total);
        else if (rc == -11) {
            const long long free_bytes = disk_free_bytes(dest);
            if (total >= (1ll << 30)) {
                snprintf(g_pull.error, sizeof(g_pull.error),
                         "Not enough free disk space for %s (%.1f GiB free, %.1f GiB needed).",
                         file, free_bytes >= 0 ? (double)free_bytes / 1073741824.0 : 0.0,
                         (double)(long long)total / 1073741824.0);
            } else if (total >= (1ll << 20)) {
                snprintf(g_pull.error, sizeof(g_pull.error),
                         "Not enough free disk space for %s (%.1f MiB free, %.1f MiB needed).",
                         file, free_bytes >= 0 ? (double)free_bytes / 1048576.0 : 0.0,
                         (double)(long long)total / 1048576.0);
            } else {
                snprintf(g_pull.error, sizeof(g_pull.error),
                         "Not enough free disk space for %s (%lld bytes free, %lld bytes needed).",
                         file, free_bytes >= 0 ? free_bytes : 0ll, total);
            }
        }
        else if (rc == -5) snprintf(g_pull.error, sizeof(g_pull.error),
                                    fresh ? "The disk filled while writing %s." :
                                    "The disk filled while writing %s. The part written is kept.",
                                    file);
        else snprintf(g_pull.error, sizeof(g_pull.error),
                      "The download stopped before it finished.");
    }
    g_pull.generation++;
    if (transfer) {
        companion_result *result = transfer->result;
        result->status = rc == 0 && registered ? 200 : 409;
        result->confirmed = confirmed;
        snprintf(result->error, sizeof(result->error), "%s", g_pull.error);
        result->completed_at = now_sec();
    }
    pthread_mutex_unlock(&g_pull.mu);
    free(transfer);
    log_line("pulling %s %s", file, rc == 0 ? "finished" : "failed");
    return NULL;
}

static void *app_pull_worker(void *arg) {
    (void)arg;
    char host[256];
    char build[64];
    int port;
    pthread_mutex_lock(&g_pull.mu);
    snprintf(host, sizeof(host), "%s", g_pull.host);
    port = g_pull.port;
    snprintf(build, sizeof(build), "%s", g_pull.build);
    pthread_mutex_unlock(&g_pull.mu);

    char dir[MAX_PATH_LEN], dest[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    mkdir(dir, 0755);
    snprintf(dest, sizeof(dest), "%s/Jucee.app.zip", dir);
    char part[MAX_PATH_LEN + 8];
    snprintf(part, sizeof(part), "%s.part", dest);

    long long total = 0, have = 0;
    log_line("pulling the app from %s:%d", host, port);
    int rc = fetch_to_file(host, port, 0, "/app/bundle", part, 0, NULL, &have, &total,
                           &g_pull.cancel);
    if (rc != 0) unlink(part);
    bool staged = false;
    char error[512] = "";
    if (rc != 0 && update_hold_until()) {
        snprintf(error, sizeof(error), "%s", kUpdateHeldNothingStaged);
    } else if (rc != 0) {
        snprintf(error, sizeof(error), rc == -2 ? "That machine has no app to give."
                                                : "The app download failed.");
    } else {
        char sum[80] = "";
        char want[65] = "", got_sha[80] = "", got_mac[80] = "";
        char requirement[512] = "";
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        if (!file_sha256(part, sum, sizeof(sum))) {
            snprintf(error, sizeof(error), "The download could not be read back.");
            unlink(part);
        } else if (keyed && (!t_fetch_build_sig[0] ||
                             sscanf(t_fetch_build_sig, "v1 %79s %79s", got_sha, got_mac) != 2 ||
                             strcmp(got_sha, sum) != 0 || strlen(got_mac) != 64 ||
                             !cluster_build_mac(sum, want) ||
                             timingsafe_bcmp(want, got_mac, 64) != 0)) {
            snprintf(error, sizeof(error), "%s",
                     !t_fetch_build_sig[0] ? "The build came without this cluster's signature, so the machine that "
                                             "served it is not part of this cluster."
                     : strcmp(got_sha, sum) != 0 ? "The build's signature is for other bytes than arrived."
                     : "The build is not signed with this cluster's key, so the machine that served it belongs "
                       "to another cluster.");
            unlink(part);
            log_line("app update: rejected build from %s:%d: %s", host, port, error);
        } else {
            const app_req_status req_st = app_signing_requirement(requirement, sizeof(requirement));
            bool verified = true;
            if (req_st == APP_REQ_UNKNOWN) {
                snprintf(error, sizeof(error),
                         "Could not determine the signing requirement of this app, so the build was not staged.");
                verified = false;
            } else if (req_st == APP_REQ_HAVE || g_app_path[0]) {
                char check[MAX_PATH_LEN], app[MAX_PATH_LEN + 16];
                snprintf(check, sizeof(check), "%s/peer-check", dir);
                snprintf(app, sizeof(app), "%s/Jucee.app", check);
                release_remove(check);
                mkdir(check, 0755);
                struct stat app_st;
                char *unpack[] = {"/usr/bin/ditto", "-x", "-k", part, check, NULL};
                if (release_run(unpack, 300) != 0 || stat(app, &app_st) != 0) {
                    snprintf(error, sizeof(error), "The build does not unpack into Jucee.app.");
                    verified = false;
                } else if (req_st == APP_REQ_HAVE) {
                    char req_text[520];
                    snprintf(req_text, sizeof(req_text), "=%s", requirement);
                    char *verify[] = {"/usr/bin/codesign", "--verify", "--deep", "--strict",
                                      "-R", req_text, app, NULL};
                    if (release_run(verify, 300) != 0) {
                        snprintf(error, sizeof(error),
                                 "The build is not signed by the developer who signed this app.");
                        verified = false;
                    }
                } else {
                    char *verify[] = {"/usr/bin/codesign", "--verify", "--deep", "--strict",
                                      app, NULL};
                    if (release_run(verify, 300) != 0) {
                        snprintf(error, sizeof(error), "The build's code signature does not verify.");
                        verified = false;
                    }
                }
                release_remove(check);
            }
            if (!verified) {
                unlink(part);
                log_line("app update: rejected build from %s:%d: %s", host, port, error);
            } else if (rename(part, dest) != 0) {
                snprintf(error, sizeof(error), "The download could not be put in place on this machine.");
                unlink(part);
            } else {
                char manifest[MAX_PATH_LEN];
                snprintf(manifest, sizeof(manifest), "%s/Jucee.app.json", dir);
                pthread_mutex_lock(&g_pull.mu);
                const bool held = update_hold_until() != 0;
                if (!held) {
                    buf m = {0};
                    buf_puts(&m, "{\n  \"zip\": ");
                    json_escape(&m, dest);
                    buf_printf(&m, ",\n  \"sha256\": \"%s\",\n  \"build\": ", sum);
                    json_escape(&m, build);
                    buf_printf(&m, ",\n  \"bytes\": %lld,\n  \"stagedAt\": %lld,\n  \"installRoot\": ",
                               have, (long long)time(NULL));
                    json_escape(&m, g_cfg.install_root);
                    if (requirement[0]) {
                        buf_puts(&m, ",\n  \"requirement\": ");
                        json_escape(&m, requirement);
                    }
                    buf_puts(&m, "\n}\n");
                    if (m.ptr && write_file_atomic(manifest, m.ptr, m.len))
                        staged = g_pull.staged = true;
                    buf_free(&m);
                }
                pthread_mutex_unlock(&g_pull.mu);
                if (held) {
                    unlink(dest);
                    snprintf(error, sizeof(error), "%s", kUpdateHeldNothingStaged);
                    log_line("app update: build from %s:%d arrived during a hold; discarded",
                             host, port);
                } else if (!staged) {
                    snprintf(error, sizeof(error), "The download could not be recorded on this machine.");
                } else {
                    log_line("app update: staged %lld bytes at %s (%s); will install on restart",
                             have, dest, sum);
                }
            }
        }
    }
    pthread_mutex_lock(&g_pull.mu);
    g_pull.active = false;
    g_pull.total = total;
    g_pull.have = have;
    g_pull.app = true;
    g_pull.staged = staged;
    g_pull.cancel = false;
    if (staged) {
        g_pull.percent = 100;
        snprintf(g_pull.stage, sizeof(g_pull.stage), "staged");
        g_pull.error[0] = '\0';
        g_pull.generation++;
    } else {
        snprintf(g_pull.stage, sizeof(g_pull.stage), "failed");
        snprintf(g_pull.error, sizeof(g_pull.error), "%s", error);
    }
    pthread_mutex_unlock(&g_pull.mu);
    log_line("app update: %s", staged ? "staged; app on disk is newer than running process"
                                      : "failed");
    return NULL;
}

int start_app_pull(const char *host, int port, const char *build, char *why, size_t why_cap) {
    if (!host || !host[0] || port <= 0) {
        snprintf(why, why_cap, "A host and a port are required.");
        return 400;
    }
    const char *holder = machine_holds_install();
    if (holder) {
        snprintf(why, why_cap, "%s is still running. This app updates once that has finished.", holder);
        return 409;
    }
    if (!g_cfg.install_root[0]) {
        snprintf(why, why_cap, "This Jucee is not running from its app, so it cannot update.");
        return 409;
    }
    const time_t held = update_hold_until();
    if (held) {
        char when[32];
        update_hold_when(held, when, sizeof(when));
        snprintf(why, why_cap, "The update is held until %s. A newer build waits until then.", when);
        return 409;
    }
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }
    pthread_mutex_lock(&g_pull.mu);
    bool active = g_pull.active;
    if (!active) {
        g_pull.active = true;
        g_pull.cancel = false;
        g_pull.app = true;
        g_pull.staged = false;
        g_pull.file[0] = '\0';
        g_pull.over[0] = g_pull.via[0] = g_pull.via_port[0] = '\0';
        g_pull.step = g_pull.steps = 0;
        g_pull.bytes_per_second = 0;
        snprintf(g_pull.host, sizeof(g_pull.host), "%s", host);
        g_pull.port = port;
        g_pull.total = 0;
        g_pull.have = 0;
        g_pull.percent = 0;
        g_pull.registered = false;
        g_pull.error[0] = '\0';
        snprintf(g_pull.build, sizeof(g_pull.build), "%s", build ? build : "");
        snprintf(g_pull.stage, sizeof(g_pull.stage), "starting");
    }
    pthread_mutex_unlock(&g_pull.mu);
    if (active) {
        snprintf(why, why_cap, "A download is already running.");
        return 409;
    }
    pthread_t th;
    if (pthread_create(&th, NULL, app_pull_worker, NULL) == 0) pthread_detach(th);
    return 202;
}

int update_hold_put(const char *body, time_t *until, char *why, size_t why_cap) {
    pull_staged_follow_disk();
    char *raw = json_top_raw(body, "seconds");
    char *end = NULL;
    const long long seconds = raw && isdigit((unsigned char)raw[0]) ? strtoll(raw, &end, 10) : 0;
    const bool whole = end && *end == '\0';
    free(raw);
    if (!whole || seconds < 1 || seconds > UPDATE_HOLD_MAX_SECONDS) {
        snprintf(why, why_cap, "The hold is a whole number of seconds from 1 to %d", UPDATE_HOLD_MAX_SECONDS);
        return 400;
    }
    *until = time(NULL) + (time_t)seconds;
    pthread_mutex_lock(&g_pull.mu);
    const bool staged = g_pull.staged;
    const bool kept = !staged && update_hold_keep(*until);
    const bool stopping = kept && g_pull.active && g_pull.app;
    if (stopping) g_pull.cancel = true;
    pthread_mutex_unlock(&g_pull.mu);
    if (staged) {
        snprintf(why, why_cap, "A newer build is already waiting to install here, and the app installs it as soon as "
                               "nothing is loaded. A hold cannot keep it out.");
        return 409;
    }
    if (!kept) {
        snprintf(why, why_cap, "The hold could not be written on this machine.");
        return 500;
    }
    char when[32];
    update_hold_when(*until, when, sizeof(when));
    log_line("app update: paused for %lld s until %s%s", seconds, when,
             stopping ? "; cancelled in-flight build download" : "");
    return 200;
}

int update_hold_clear(char *why, size_t why_cap) {
    const bool held = update_hold_until() != 0;
    if (!update_hold_keep(0)) {
        snprintf(why, why_cap, "The hold could not be removed from this machine.");
        return 500;
    }
    if (held) log_line("app update: hold released; accepting updates again");
    return 200;
}

int companion_transfer_status(const char *ticket, struct stat *confirmed, char *why, size_t why_cap) {
    int status = 404;
    why[0] = '\0';
    pthread_mutex_lock(&g_pull.mu);
    if (strlen(ticket) == COMPANION_TICKET_SIZE - 1) {
        for (size_t i = 0; i < sizeof(companion_results) / sizeof(companion_results[0]); i++) {
            const companion_result *result = &companion_results[i];
            if (strcmp(result->ticket, ticket) != 0) continue;
            status = result->status;
            if (confirmed && status == 200) *confirmed = result->confirmed;
            snprintf(why, why_cap, "%s", result->error);
            break;
        }
    }
    pthread_mutex_unlock(&g_pull.mu);
    if (status == 404) snprintf(why, why_cap, "That companion transfer is no longer known.");
    return status;
}

bool cancel_active_pull(const char *ticket, bool only_owned) {
    bool owned = false;
    pthread_mutex_lock(&g_pull.mu);
    if (g_pull.active) {
        for (size_t i = 0; ticket && ticket[0] && i < sizeof(companion_results) / sizeof(companion_results[0]); i++) {
            const companion_result *result = &companion_results[i];
            if (result->status == 202 && strcmp(result->ticket, ticket) == 0) {
                owned = true;
                break;
            }
        }
        if (owned || !only_owned) g_pull.cancel = true;
    }
    pthread_mutex_unlock(&g_pull.mu);
    return owned;
}

int pull_companion(const char *body, const char *expected_model, const char *expected_attachment, const char *source_identity,
                   char ticket[COMPANION_TICKET_SIZE], struct stat *confirmed, char *why, size_t why_cap) {
    ticket[0] = '\0';
    char host[256] = "", port[16] = "", id[128] = "", main[256] = "", key[64] = "", file[256] = "";
    json_top_field(body, "host", host, sizeof(host));
    json_top_field(body, "port", port, sizeof(port));
    json_top_field(body, "id", id, sizeof(id));
    json_top_field(body, "main", main, sizeof(main));
    json_top_field(body, "companion", key, sizeof(key));
    json_top_field(body, "file", file, sizeof(file));
    const char *dot = strrchr(file, '.');
    const int source_port = atoi(port);
    if (!id[0] || !main[0] || !entry_companion_key(key) || !dot ||
        strcasecmp(dot, ".gguf") != 0 || strchr(file, '/') || (host[0] && (source_port <= 0 || source_port > 65535))) {
        snprintf(why, why_cap, "A companion setting, its file, and the local model are required.");
        return 400;
    }
    char path[MAX_PATH_LEN];
    const bool already = !host[0] && model_export_readable(file, path);
    if (!already && !host[0]) {
        snprintf(why, why_cap, "%s is not in this machine's models folder.", file);
        return 404;
    }
    companion_binding here;
    companion_transfer *transfer = already ? NULL : malloc(sizeof(*transfer));
    if (!already && !transfer) {
        snprintf(why, why_cap, "The local model's file settings could not be held during the transfer.");
        return 500;
    }
    companion_binding *binding = already ? &here : &transfer->binding;
    int status = companion_target(id, main, key, file, binding, why, why_cap);
    if (status == 200 && expected_model && (strcmp(binding->model, expected_model) != 0 ||
                                          strcmp(binding->attachment, expected_attachment) != 0)) {
        snprintf(why, why_cap, "The local model %s no longer has these file settings.", id);
        status = 422;
    }
    if (already && status == 200) {
        struct stat here_file;
        if (stat(path, &here_file) != 0) {
            snprintf(why, why_cap, "The confirmed copy of %s is no longer on this machine.", file);
            return 422;
        }
        status = companion_bind(id, key, path, binding, &here_file, why, why_cap);
        if (status == 200 && confirmed) *confirmed = here_file;
    }
    if (!already && status == 200) {
        struct stat local;
        path_join(path, sizeof(path), g_cfg.models_dir, file);
        if (lstat(path, &local) == 0) {
            snprintf(why, why_cap, "This machine has an unverified copy of %s; it was not replaced or attached.", file);
            status = 422;
        } else if (errno != ENOENT) {
            snprintf(why, why_cap, "This machine could not check whether %s is already here.", file);
            status = 500;
        } else {
            bool verified;
            if (source_identity) {
                verified = strlen(source_identity) == sizeof(transfer->source_identity) - 1;
                if (verified) memcpy(transfer->source_identity, source_identity, sizeof(transfer->source_identity));
            } else {
                verified = peer_has_model_file(host, source_port, file, id, main, key, transfer->source_identity);
            }
            if (verified) {
                status = start_pull_bound(host, source_port, file, id, body, false, transfer, ticket, why, why_cap);
            } else {
                snprintf(why, why_cap, "The other machine could not confirm its configured copy of %s.", file);
                status = 404;
            }
        }
    }
    if (status != 202) free(transfer);
    return status;
}

static int start_pull_bound(const char *host, int port, const char *file, const char *id,
                            const char *settings, bool slice, companion_transfer *transfer,
                            char ticket[COMPANION_TICKET_SIZE], char *why, size_t why_cap) {
    if (!host || !host[0] || port <= 0 || !file || !file[0]) {
        snprintf(why, why_cap, "A host, a port and a file are required.");
        return 400;
    }
    const char *base = strrchr(file, '/');
    base = base ? base + 1 : file;
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }
    pthread_mutex_lock(&g_pull.mu);
    if (transfer && !g_pull.active) {
        const double now = now_sec();
        companion_result *slot = NULL;
        for (size_t i = 0; i < sizeof(companion_results) / sizeof(companion_results[0]); i++) {
            companion_result *result = &companion_results[i];
            if (!result->ticket[0] || (result->completed_at > 0 &&
                now - result->completed_at > COMPANION_WAIT_SECONDS + 60)) {
                slot = result;
                break;
            }
        }
        if (!slot) {
            pthread_mutex_unlock(&g_pull.mu);
            snprintf(why, why_cap, "Too many recent companion transfers to hold another launch.");
            return 503;
        }
        if (!companion_ticket) arc4random_buf(&companion_ticket, sizeof(companion_ticket));
        *slot = (companion_result){ .status = 202 };
        snprintf(slot->ticket, sizeof(slot->ticket), "%016llx", (unsigned long long)++companion_ticket);
        memcpy(ticket, slot->ticket, sizeof(slot->ticket));
        transfer->result = slot;
    }
    bool active = g_pull.active;
    if (!active) {
        g_pull.active = true;
        g_pull.cancel = false;
        g_pull.app = false;
        snprintf(g_pull.host, sizeof(g_pull.host), "%s", host);
        g_pull.port = port;
        snprintf(g_pull.file, sizeof(g_pull.file), "%s", base);
        g_pull.over[0] = g_pull.via[0] = g_pull.via_port[0] = '\0';
        g_pull.bytes_per_second = 0;
        char num[16] = "";
        json_field(settings ? settings : "", "step", num, sizeof(num));
        g_pull.step = atoi(num);
        num[0] = '\0';
        json_field(settings ? settings : "", "steps", num, sizeof(num));
        g_pull.steps = atoi(num);
        if (g_pull.step < 1 || g_pull.steps < g_pull.step) g_pull.step = g_pull.steps = 0;
        snprintf(g_pull.id, sizeof(g_pull.id), "%s", id ? id : "");
        buf_clear(&g_pull.settings);
        buf_puts(&g_pull.settings, settings ? settings : "");
        g_pull.total = 0;
        g_pull.have = 0;
        g_pull.percent = 0;
        g_pull.slice = slice;
        g_pull.registered = false;
        g_pull.error[0] = '\0';
        snprintf(g_pull.stage, sizeof(g_pull.stage), "starting");
    }
    pthread_mutex_unlock(&g_pull.mu);
    if (active) {
        snprintf(why, why_cap, "A download is already running.");
        return 409;
    }
    pthread_t th;
    if (pthread_create(&th, NULL, slice ? slice_pull_worker : pull_worker, transfer) == 0) {
        pthread_detach(th);
        return 202;
    }
    pthread_mutex_lock(&g_pull.mu);
    if (transfer) transfer->result->ticket[0] = '\0';
    g_pull.active = false;
    snprintf(g_pull.stage, sizeof(g_pull.stage), "failed");
    snprintf(g_pull.error, sizeof(g_pull.error), "The download could not start on this machine.");
    snprintf(why, why_cap, "%s", g_pull.error);
    pthread_mutex_unlock(&g_pull.mu);
    return 500;
}

static void format_disk_bytes(long long bytes, char *out, size_t cap) {
    if (bytes < 0) bytes = 0;
    if (bytes >= (1ll << 30))
        snprintf(out, cap, "%.1f GiB", (double)bytes / 1073741824.0);
    else if (bytes >= (1ll << 20))
        snprintf(out, cap, "%.1f MiB", (double)bytes / 1048576.0);
    else if (bytes >= (1ll << 10))
        snprintf(out, cap, "%.1f KiB", (double)bytes / 1024.0);
    else
        snprintf(out, cap, "%lld bytes", bytes);
}

int pull_preflight_disk(const char *dest, const char *file, const char *body, bool slice,
                        char *why, size_t why_cap) {
    if (slice || !dest || !dest[0] || !file || !file[0] || !body) return 0;
    pthread_mutex_lock(&g_pull.mu);
    const bool active = g_pull.active;
    pthread_mutex_unlock(&g_pull.mu);
    if (active) return 0;
    char fb_text[32] = "";
    json_top_field(body, "fileBytes", fb_text, sizeof(fb_text));
    if (!fb_text[0]) return 0;
    char *end = NULL;
    const long long expected = strtoll(fb_text, &end, 10);
    if (!end || *end != '\0' || expected <= 0) return 0;
    if (slice_present(dest) && slice_in_use(dest)) return 0;

    long long need = expected;
    const bool file_only = json_top_bool(body, "fileOnly") == 1;
    if (!file_only) {
        char part[MAX_PATH_LEN], sidecar[MAX_PATH_LEN];
        snprintf(part, sizeof(part), "%s.part", dest);
        snprintf(sidecar, sizeof(sidecar), "%s.total", part);
        struct stat pst;
        if (read_part_total(sidecar) == expected && stat(part, &pst) == 0 &&
            pst.st_size > 0 && (long long)pst.st_size < expected) {
            need = expected - (long long)pst.st_size;
        }
    }
    const long long free_now = disk_free_bytes(dest);
    if (free_now < 0 || free_now >= need) return 0;

    const unsigned long long reclaimable = path_under(dest, g_cfg.models_dir)
        ? slice_reclaimable_bytes(dest, NULL, 0) : 0;
    const unsigned long long total_room = (unsigned long long)free_now > ULLONG_MAX - reclaimable
        ? ULLONG_MAX : (unsigned long long)free_now + reclaimable;
    if (total_room < (unsigned long long)need) {
        char free_s[32], need_s[32];
        format_disk_bytes(free_now, free_s, sizeof(free_s));
        format_disk_bytes(need, need_s, sizeof(need_s));
        if (reclaimable >= (64ull << 20)) {
            char room_s[32];
            format_disk_bytes(total_room > (unsigned long long)LLONG_MAX ? LLONG_MAX : (long long)total_room,
                              room_s, sizeof(room_s));
            snprintf(why, why_cap,
                     "Not enough free disk space for %s (%s free, %s with cached layers cleared; %s needed).",
                     file, free_s, room_s, need_s);
        } else {
            snprintf(why, why_cap,
                     "Not enough free disk space for %s (%s free, %s needed).",
                     file, free_s, need_s);
        }
        log_line("pull: refused %s before starting: %s", file, why);
        return 422;
    }

    const long long evicted = path_under(dest, g_cfg.models_dir)
        ? slice_make_room((unsigned long long)need, dest, NULL, 0) : 0;
    const long long free_after = disk_free_bytes(dest);
    if (free_after >= 0 && free_after < need) {
        char free_s[32], need_s[32];
        format_disk_bytes(free_after, free_s, sizeof(free_s));
        format_disk_bytes(need, need_s, sizeof(need_s));
        const bool snapshot_held = evicted > 0 && free_after <= free_now + (64ll << 20);
        snprintf(why, why_cap,
                 "Not enough free disk space for %s (%s free, %s needed).%s",
                 file, free_s, need_s,
                 snapshot_held ? " Local macOS snapshots may be holding recently cleared space." : "");
        log_line("pull: refused %s after slice cleanup: %s", file, why);
        return 422;
    }
    return 0;
}

int start_pull(const char *host, int port, const char *file, const char *id,
               const char *settings, bool slice, char *why, size_t why_cap) {
    return start_pull_bound(host, port, file, id, settings, slice, NULL, NULL, why, why_cap);
}

static int slice_delete_path(const char *path, const char *model, const char *layers,
                             const char *identity, char *why, size_t why_cap) {
    slice_manifest *m = calloc(1, sizeof(*m));
    if (!m) { snprintf(why, why_cap, "This machine could not read the list of parts: out of memory."); return 500; }
    char sent[MAX_PATH_LEN];
    snprintf(sent, sizeof(sent), "%s.sent", path);
    struct stat sent_st;
    if (!slice_present(path) && stat(sent, &sent_st) == 0 && (!layers || !layers[0]) && (!identity || !identity[0])) {
        free(m);
        if (slice_in_use(path)) {
            snprintf(why, why_cap, "A model is running on this copy of %s.", model);
            return 409;
        }
        unlink(path);
        unlink(sent);
        log_line("slices: removed full copy of %s (was sent in place of a slice)", model);
        return 200;
    }
    if (!slice_present(path) || !slice_load(path, m)) {
        free(m);
        snprintf(why, why_cap, "This machine holds no part of %s.", model);
        return 404;
    }
    if (identity && identity[0] && strcmp(m->identity, identity) != 0) {
        free(m);
        snprintf(why, why_cap, "The copy on this machine does not match that download.");
        return 412;
    }
    if (split_slice_incomplete(path) && (!identity || !identity[0])) {
        free(m);
        snprintf(why, why_cap, "This model has an unfinished download. Remove it from unfinished downloads instead.");
        return 409;
    }
    if (slice_in_use(path)) {
        free(m);
        snprintf(why, why_cap, "A model is running on this part of %s.", model);
        return 409;
    }
    if (!layers || !layers[0]) {
        free(m);
        slice_remove_whole(path);
        split_pending_clear(path);
        log_line("slices: removed slice of %s", model);
        return 200;
    }
    long long freed = 0;
    int out = 0;
    for (int i = 0; i < m->count; i++) {
        bool drop = false;
        const char *l = m->r[i].label;
        for (const char *at = layers; *at && !drop; ) {
            char word[32];
            size_t j = 0;
            while (*at && *at != ',' && j + 1 < sizeof(word)) word[j++] = *at++;
            word[j] = '\0';
            if (*at == ',') at++;
            const char *colon = strchr(word, ':');
            if (colon && l[0] >= '0' && l[0] <= '9') {
                const int n = atoi(l), a = atoi(word), b = atoi(colon + 1);
                drop = n >= a && n <= b;
            } else {
                drop = strcmp(word, l) == 0 && strcmp(l, "header") != 0;
            }
        }
        if (drop) freed += slice_punch(path, m->r[i].off, m->r[i].end);
        else m->r[out++] = m->r[i];
    }
    if (out == m->count) {
        free(m);
        snprintf(why, why_cap, "This machine's part of %s holds none of layers %s.", model, layers);
        return 404;
    }
    m->count = out;
    bool only_header = true;
    for (int i = 0; i < m->count; i++)
        if (strcmp(m->r[i].label, "header") != 0) only_header = false;
    if (only_header) { slice_remove_whole(path); split_pending_clear(path); }
    else slice_save(path, m);
    free(m);
    log_line("slices: freed layers %s of %s (%.2f GiB)", layers, model,
             (double)freed / 1073741824.0);
    return 200;
}

int slices_delete_identity(const char *model, const char *layers, const char *identity, char *why, size_t why_cap) {
    const char *dot = model ? strrchr(model, '.') : NULL;
    if (!model || !model[0] || strchr(model, '/') || strchr(model, '%') || strstr(model, "..") ||
        !dot || strcasecmp(dot, ".gguf") != 0) {
        snprintf(why, why_cap, "Name the model file this part belongs to.");
        return 400;
    }
    char path[MAX_PATH_LEN];
    path_join(path, sizeof(path), g_cfg.models_dir, model);
    if (!model_mutation_lock(path)) {
        snprintf(why, why_cap, "A pending launch needs this model.");
        return 409;
    }
    int status = 409;
    if (model_transfer_pending(path))
        snprintf(why, why_cap, "A download is preparing this model.");
    else
        status = slice_delete_path(path, model, layers, identity, why, why_cap);
    model_mutation_unlock();
    return status;
}

int slices_delete(const char *model, const char *layers, char *why, size_t why_cap) {
    return slices_delete_identity(model, layers, NULL, why, why_cap);
}

void app_archive_path(char *path, size_t cap) {
    path[0] = '\0';
    if (g_cfg.app_bundle[0]) {
        snprintf(path, cap, "%s", g_cfg.app_bundle);
        return;
    }
    char dir[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    path_join(path, cap, dir, "Jucee.app.zip");
    struct stat staged;
    if (stat(path, &staged) != 0) {
        char previous[MAX_PATH_LEN];
        snprintf(previous, sizeof(previous), "%s/%s/updates", home_dir(), STATE_DIR_PREVIOUS);
        path_join(path, cap, previous, "Jucee.app.zip");
    }
}

void serve_app_bundle(int cfd) {
    char path[MAX_PATH_LEN] = "";
    app_archive_path(path, sizeof(path));
    FILE *f = fopen(path, "rb");
    if (!f) {
        log_line("app bundle: file not found: %s", path);
        respond_error(cfd, 404, "no_bundle", "The app is not ready to be copied.");
        return;
    }
    struct stat st;
    fstat(fileno(f), &st);
    log_line("app bundle: sending %lld bytes", (long long)st.st_size);
    char sig_line[256] = "";
    {
        uint8_t probe[32];
        if (cluster_key(probe)) {
            memset(probe, 0, sizeof(probe));
            static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
            static char kept_path[MAX_PATH_LEN], kept_sha[80];
            static long long kept_size;
            static time_t kept_mtime;
            char sha[80] = "", mac[65];
            pthread_mutex_lock(&mu);
            if (strcmp(kept_path, path) == 0 && kept_size == (long long)st.st_size &&
                kept_mtime == st.st_mtime && kept_sha[0]) {
                snprintf(sha, sizeof(sha), "%s", kept_sha);
            } else if (file_sha256(path, sha, sizeof(sha))) {
                snprintf(kept_path, sizeof(kept_path), "%s", path);
                snprintf(kept_sha, sizeof(kept_sha), "%s", sha);
                kept_size = (long long)st.st_size;
                kept_mtime = st.st_mtime;
            }
            pthread_mutex_unlock(&mu);
            if (sha[0] && cluster_build_mac(sha, mac))
                snprintf(sig_line, sizeof(sig_line), "X-Jucee-Build-Signature: v1 %s %s\r\n", sha, mac);
        }
    }
    char head[768];
    int n = snprintf(head, sizeof(head),
                     "HTTP/1.0 200 OK\r\nContent-Type: application/zip\r\n"
                     "Content-Length: %lld\r\n%sConnection: close\r\n\r\n",
                     (long long)st.st_size, sig_line);
    send_all(cfd, head, (size_t)n);
    char chunk[65536];
    size_t got, sent = (size_t)n;
    while ((got = fread(chunk, 1, sizeof(chunk), f)) > 0) sent += send_all(cfd, chunk, got);
    fclose(f);
    if (sent < (size_t)st.st_size + (size_t)n) {
        log_line("app bundle: sent %zu/%lld bytes; peer disconnected",
                 sent, (long long)st.st_size);
    }
}

static void release_unstage(void) {
    pthread_mutex_lock(&g_release.mu);
    const bool was = strcmp(g_release.state, "staged") == 0;
    if (was) g_release.state[0] = '\0';
    pthread_mutex_unlock(&g_release.mu);
    if (was) log_line("release: staged release missing from disk; will re-check releases");
}

static bool release_word_ok(const char *s, size_t max) {
    if (!s[0] || strlen(s) > max) return false;
    for (const char *p = s; *p; p++)
        if (!isalnum((unsigned char)*p) && *p != '.' && *p != '-' && *p != '_') return false;
    return true;
}

static bool release_repo_ok(const char *repo) {
    const char *slash = strchr(repo, '/');
    if (!slash || strchr(slash + 1, '/')) return false;
    char owner[128];
    const size_t n = (size_t)(slash - repo);
    if (n == 0 || n >= sizeof(owner)) return false;
    memcpy(owner, repo, n);
    owner[n] = '\0';
    return release_word_ok(owner, 100) && release_word_ok(slash + 1, 100);
}

static bool release_base_ok(const char *url) {
    if (strncmp(url, "https://", 8) != 0 || !url[8]) return false;
    const size_t len = strlen(url);
    if (len >= 500) return false;
    for (size_t i = 0; i < len; i++) {
        const unsigned char c = (unsigned char)url[i];
        if (c <= 0x20 || c >= 0x7f || c == '?' || c == '#' || c == ',') return false;
    }
    return true;
}

static void trim_trailing_slashes(char *s) {
    size_t n = strlen(s);
    while (n > 0 && s[n - 1] == '/') s[--n] = '\0';
}

static int release_run(char *const argv[], double seconds) {
    buf out = {0};
    const int rc = wizard_run(argv, NULL, NULL, &out, seconds);
    char line[256];
    wizard_last_line(&out, line, sizeof(line));
    if (rc != 0 && line[0]) log_line("app release: %s said: %s", argv[0], line);
    buf_free(&out);
    return rc;
}

static int release_fetch(const char *url, const char *dest, const char *max_size, int seconds) {
    char limit[16];
    snprintf(limit, sizeof(limit), "%d", seconds);
    char ua[96];
    snprintf(ua, sizeof(ua), "Jucee/%s", g_app_version[0] ? g_app_version : "dev");
    char *argv[20];
    int n = 0;
    argv[n++] = "/usr/bin/curl";
    argv[n++] = "-fsSL";
    argv[n++] = "-A";
    argv[n++] = ua;
    argv[n++] = "--max-time";
    argv[n++] = limit;
    argv[n++] = "--max-filesize";
    argv[n++] = (char *)max_size;
    if (strncmp(url, "https://", 8) == 0) {
        argv[n++] = "--proto";
        argv[n++] = "=https";
        argv[n++] = "--proto-redir";
        argv[n++] = "=https";
    }
    argv[n++] = "-o";
    argv[n++] = (char *)dest;
    argv[n++] = (char *)url;
    argv[n] = NULL;
    return release_run(argv, seconds + 10);
}

static void release_remove(const char *path) {
    char *argv[] = {"/bin/rm", "-rf", (char *)path, NULL};
    release_run(argv, 60);
}

static bool app_team_id_for(const char *bundle_path, char *out, size_t cap) {
    out[0] = '\0';
    if (!bundle_path || !bundle_path[0]) return false;
    char *argv[] = {"/usr/bin/codesign", "-dv", (char *)bundle_path, NULL};
    buf said = {0};
    wizard_run(argv, NULL, NULL, &said, 30);
    const char *at = said.ptr ? strstr(said.ptr, "TeamIdentifier=") : NULL;
    if (at) {
        at += strlen("TeamIdentifier=");
        const size_t n = strcspn(at, "\r\n");
        if (n < cap) {
            memcpy(out, at, n);
            out[n] = '\0';
        }
    }
    buf_free(&said);
    for (const char *p = out; *p; p++)
        if (!isalnum((unsigned char)*p)) { out[0] = '\0'; break; }
    return out[0] != '\0';
}

static bool app_team_id(char *out, size_t cap) {
    return app_team_id_for(g_app_path, out, cap);
}

static app_req_status app_bundle_requirement(const char *bundle_path, char *out, size_t cap) {
    out[0] = '\0';
    if (!bundle_path || !bundle_path[0]) return APP_REQ_NONE;
    char *dv_argv[] = {"/usr/bin/codesign", "-dv", (char *)bundle_path, NULL};
    buf said = {0};
    const int dv_rc = wizard_run(dv_argv, NULL, NULL, &said, 30);
    if (dv_rc != 0) {
        buf_free(&said);
        return APP_REQ_NONE;
    }
    char team[32] = "";
    const char *at = said.ptr ? strstr(said.ptr, "TeamIdentifier=") : NULL;
    if (at) {
        at += strlen("TeamIdentifier=");
        const size_t n = strcspn(at, "\r\n");
        if (n < sizeof(team)) {
            memcpy(team, at, n);
            team[n] = '\0';
        }
        for (const char *p = team; *p; p++)
            if (!isalnum((unsigned char)*p)) { team[0] = '\0'; break; }
    }
    bool is_adhoc = false;
    if (said.ptr) {
        for (const char *line = said.ptr; *line; ) {
            const size_t len = strcspn(line, "\r\n");
            if (len == strlen("Signature=adhoc") &&
                strncmp(line, "Signature=adhoc", len) == 0) {
                is_adhoc = true;
                break;
            }
            line += len;
            while (*line == '\r' || *line == '\n') line++;
        }
    }
    buf_free(&said);
    if (team[0]) {
        snprintf(out, cap, "anchor apple generic and certificate leaf[subject.OU] = \"%s\"", team);
        return APP_REQ_HAVE;
    }
    char *dr_argv[] = {"/usr/bin/codesign", "-dr", "-", (char *)bundle_path, NULL};
    buf req_said = {0};
    wizard_run(dr_argv, NULL, NULL, &req_said, 30);
    if (req_said.ptr) {
        static const char kPrefix[] = "designated => ";
        const size_t prefix_len = sizeof(kPrefix) - 1;
        for (const char *line = req_said.ptr; *line; ) {
            const size_t len = strcspn(line, "\r\n");
            if (len > prefix_len && strncmp(line, kPrefix, prefix_len) == 0) {
                const size_t rlen = len - prefix_len;
                if (rlen < cap) {
                    memcpy(out, line + prefix_len, rlen);
                    out[rlen] = '\0';
                    if (is_adhoc && strstr(out, "cdhash ")) {
                        out[0] = '\0';
                        buf_free(&req_said);
                        return APP_REQ_NONE;
                    }
                    buf_free(&req_said);
                    return APP_REQ_HAVE;
                }
            }
            line += len;
            while (*line == '\r' || *line == '\n') line++;
        }
    }
    buf_free(&req_said);
    return is_adhoc ? APP_REQ_NONE : APP_REQ_UNKNOWN;
}

static app_req_status app_signing_requirement(char *out, size_t cap) {
    out[0] = '\0';
    if (g_cfg.release_requirement[0]) {
        snprintf(out, cap, "%s", g_cfg.release_requirement);
        return APP_REQ_HAVE;
    }
    if (g_app_path[0]) return app_bundle_requirement(g_app_path, out, cap);
    if (g_cfg.install_root[0]) {
        char installed[MAX_PATH_LEN];
        path_join(installed, sizeof(installed), g_cfg.install_root, "Jucee.app");
        struct stat st;
        if (stat(installed, &st) == 0 && S_ISDIR(st.st_mode))
            return app_bundle_requirement(installed, out, cap);
    }
    return APP_REQ_NONE;
}

static bool release_read_small(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    const size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = '\0';
    return n > 0;
}

static void release_forget(const char *zip) {
    pthread_mutex_lock(&g_release.mu);
    if (strcmp(g_release.state, "ready") == 0) {
        g_release.state[0] = '\0';
        g_release.tag[0] = '\0';
    }
    pthread_mutex_unlock(&g_release.mu);
    unlink(zip);
}

static bool release_fetch_manifest(const char *base, const char *manifest,
                                   char *tag, size_t tag_cap, char *sha, size_t sha_cap,
                                   long long *bytes_out, long long *epoch_out,
                                   char *code, size_t code_cap, char *why, size_t why_cap) {
    char url[1200], text[65536], bytes_text[32] = "", epoch_text[32] = "";
    tag[0] = '\0';
    sha[0] = '\0';
    code[0] = '\0';
    why[0] = '\0';
    *bytes_out = 0;
    *epoch_out = 0;
    snprintf(url, sizeof(url), "%s/latest/download/%s", base, RELEASE_MANIFEST);
    unlink(manifest);
    if (release_fetch(url, manifest, "65536", 30) != 0 || !release_read_small(manifest, text, sizeof(text))) {
        snprintf(code, code_cap, "manifest_unreadable");
        snprintf(why, why_cap, "The newest build's details could not be read from the update server.");
        return false;
    }
    json_field(text, "tag", tag, tag_cap);
    json_field(text, "sha256", sha, sha_cap);
    json_field(text, "bytes", bytes_text, sizeof(bytes_text));
    json_field(text, "epoch", epoch_text, sizeof(epoch_text));
    *bytes_out = atoll(bytes_text);
    *epoch_out = atoll(epoch_text);
    if (!release_word_ok(tag, 60) || strlen(sha) != 64 || *bytes_out <= 0 || *epoch_out <= 0) {
        snprintf(code, code_cap, "manifest_incomplete");
        snprintf(why, why_cap, "The newest build's details are incomplete.");
        return false;
    }
    return true;
}

static void release_check(void) {
    char base[512], fallback[512], requirement[512];
    bool gatekeeper;
    pthread_mutex_lock(&g_release.mu);
    const bool busy = g_release.checking || strcmp(g_release.state, "staged") == 0 || !g_release.base[0];
    if (!busy) g_release.checking = true;
    snprintf(base, sizeof(base), "%s", g_release.base);
    snprintf(fallback, sizeof(fallback), "%s", g_release_fallback);
    snprintf(requirement, sizeof(requirement), "%s", g_release.requirement);
    gatekeeper = g_release.gatekeeper;
    pthread_mutex_unlock(&g_release.mu);
    if (busy) return;

    char dir[MAX_PATH_LEN], manifest[MAX_PATH_LEN], zip[MAX_PATH_LEN], part[MAX_PATH_LEN],
         check[MAX_PATH_LEN], app[MAX_PATH_LEN + 16], url[1200];
    state_updates_dir(dir, sizeof(dir));
    mkdir(dir, 0755);
    strncat(dir, "/release", sizeof(dir) - strlen(dir) - 1);
    mkdir(dir, 0755);
    snprintf(manifest, sizeof(manifest), "%s/%s", dir, RELEASE_MANIFEST);
    snprintf(zip, sizeof(zip), "%s/%s", dir, RELEASE_ZIP);
    snprintf(part, sizeof(part), "%s/%s.part", dir, RELEASE_ZIP);
    snprintf(check, sizeof(check), "%s/check", dir);
    snprintf(app, sizeof(app), "%s/Jucee.app", check);

    char why[400] = "";
    char code[32] = "";
    char tag[64] = "", sha[80] = "";
    long long bytes = 0, epoch = 0;
    const char *active_base = base;
    if (!release_fetch_manifest(base, manifest, tag, sizeof(tag), sha, sizeof(sha),
                                &bytes, &epoch, code, sizeof(code), why, sizeof(why))
        && fallback[0]) {
        log_line("app release: %s failed (%s); falling back to %s", base, code, fallback);
        active_base = fallback;
        release_fetch_manifest(fallback, manifest, tag, sizeof(tag), sha, sizeof(sha),
                               &bytes, &epoch, code, sizeof(code), why, sizeof(why));
    }
    if (!why[0] && epoch <= (long long)SUP_BUILD_EPOCH) {
        release_forget(zip);
        snprintf(code, sizeof(code), "not_newer");
        snprintf(why, sizeof(why), "The latest release, %s, is not newer than this build.", tag);
    } else if (!why[0]) {
        pthread_mutex_lock(&g_release.mu);
        const bool known = strcmp(g_release.state, "ready") == 0 && strcmp(g_release.tag, tag) == 0
                           && strcmp(g_release.sha256, sha) == 0;
        pthread_mutex_unlock(&g_release.mu);
        struct stat st;
        if (known && stat(zip, &st) == 0) {
            pthread_mutex_lock(&g_release.mu);
            g_release.checking = false;
            g_release.code[0] = '\0';
            g_release.said[0] = '\0';
            g_release.checked_at = now_sec();
            g_release.checks++;
            pthread_mutex_unlock(&g_release.mu);
            return;
        }
        release_forget(zip);
        snprintf(url, sizeof(url), "%s/download/%s/%s", active_base, tag, RELEASE_ZIP);
        log_line("app release: %s is newer than this build; fetching %s", tag, url);
        char got[80] = "";
        unlink(part);
        int dl_rc = release_fetch(url, part, RELEASE_ZIP_MAX, 3600);
        if (dl_rc != 0 && active_base == base && fallback[0]) {
            log_line("app release: %s download failed; falling back to %s", base, fallback);
            unlink(part);
            active_base = fallback;
            snprintf(url, sizeof(url), "%s/download/%s/%s", active_base, tag, RELEASE_ZIP);
            dl_rc = release_fetch(url, part, RELEASE_ZIP_MAX, 3600);
        }
        if (dl_rc != 0) {
            snprintf(code, sizeof(code), "download_failed");
            snprintf(why, sizeof(why), "The newest build could not be downloaded.");
        } else if (!file_sha256(part, got, sizeof(got)) || strcmp(got, sha) != 0
                   || stat(part, &st) != 0 || (long long)st.st_size != bytes) {
            snprintf(code, sizeof(code), "hash_mismatch");
            snprintf(why, sizeof(why), "The newest build does not match the details the update server gave.");
        } else {
            release_remove(check);
            mkdir(check, 0755);
            char *unpack[] = {"/usr/bin/ditto", "-x", "-k", part, check, NULL};
            char req_text[520];
            snprintf(req_text, sizeof(req_text), "=%s", requirement);
            char *verify[] = {"/usr/bin/codesign", "--verify", "--deep", "--strict", "-R", req_text, app, NULL};
            char *assess[] = {"/usr/sbin/spctl", "--assess", "--type", "execute", app, NULL};
            if (release_run(unpack, 300) != 0 || stat(app, &st) != 0) {
                snprintf(code, sizeof(code), "unpack_failed");
                snprintf(why, sizeof(why), "The newest build does not unpack into Jucee.app.");
            } else if (release_run(verify, 300) != 0) {
                snprintf(code, sizeof(code), "unsigned");
                snprintf(why, sizeof(why), "The newest build is not signed by the developer who signed this app.");
            } else if (gatekeeper && release_run(assess, 300) != 0) {
                snprintf(code, sizeof(code), "not_notarized");
                snprintf(why, sizeof(why), "macOS does not accept the newest build as notarized.");
            }
            release_remove(check);
        }
        if (why[0]) {
            unlink(part);
        } else if (rename(part, zip) != 0) {
            snprintf(code, sizeof(code), "not_kept");
            snprintf(why, sizeof(why), "The newest build could not be kept on this machine.");
        } else {
            pthread_mutex_lock(&g_release.mu);
            snprintf(g_release.state, sizeof(g_release.state), "ready");
            snprintf(g_release.tag, sizeof(g_release.tag), "%s", tag);
            snprintf(g_release.sha256, sizeof(g_release.sha256), "%s", sha);
            snprintf(g_release.zip, sizeof(g_release.zip), "%s", zip);
            g_release.bytes = bytes;
            pthread_mutex_unlock(&g_release.mu);
            log_line("app release: %s is ready to install (%lld bytes, %s)", tag, bytes, sha);
        }
    }
    if (why[0]) log_line("app release: %s", why);
    pthread_mutex_lock(&g_release.mu);
    g_release.checking = false;
    snprintf(g_release.code, sizeof(g_release.code), "%s", code);
    snprintf(g_release.said, sizeof(g_release.said), "%s", why);
    g_release.checked_at = now_sec();
    g_release.checks++;
    pthread_mutex_unlock(&g_release.mu);
}

static void *release_check_once(void *arg) {
    (void)arg;
    release_check();
    return NULL;
}

void *release_loop(void *arg) {
    (void)arg;
    char base[512] = "", fallback[512] = "", requirement[512] = "", off[200] = "";
    bool gatekeeper = false;
    if (g_cfg.release_base[0]) {
        const char *comma = strchr(g_cfg.release_base, ',');
        if (comma) {
            const size_t n = (size_t)(comma - g_cfg.release_base);
            snprintf(base, sizeof(base), "%.*s", (int)n, g_cfg.release_base);
            snprintf(fallback, sizeof(fallback), "%s", comma + 1);
            trim_trailing_slashes(fallback);
        } else {
            snprintf(base, sizeof(base), "%s", g_cfg.release_base);
        }
        trim_trailing_slashes(base);
    } else if (g_release_info_base[0] && release_base_ok(g_release_info_base)) {
        snprintf(base, sizeof(base), "%s", g_release_info_base);
        trim_trailing_slashes(base);
        if (g_release_repo[0] && release_repo_ok(g_release_repo))
            snprintf(fallback, sizeof(fallback), "https://github.com/%s/releases", g_release_repo);
    } else if (g_release_repo[0] && release_repo_ok(g_release_repo)) {
        snprintf(base, sizeof(base), "https://github.com/%s/releases", g_release_repo);
    }
    if (strcmp(base, fallback) == 0) fallback[0] = '\0';
    if (g_cfg.release_requirement[0]) {
        snprintf(requirement, sizeof(requirement), "%s", g_cfg.release_requirement);
    } else {
        char team[32];
        if (app_team_id(team, sizeof(team))) {
            snprintf(requirement, sizeof(requirement),
                     "anchor apple generic and certificate leaf[subject.OU] = \"%s\"", team);
            gatekeeper = true;
        }
    }
    if (!base[0]) snprintf(off, sizeof(off), "this build names no place to get new builds from");
    else if (!requirement[0]) snprintf(off, sizeof(off), "this app is not signed by a developer team, so a new build cannot be checked against it");
    else if (!g_cfg.install_root[0]) snprintf(off, sizeof(off), "it is not running from its app");
    pthread_mutex_lock(&g_release.mu);
    snprintf(g_release.off, sizeof(g_release.off), "%s", off);
    if (!off[0]) {
        snprintf(g_release.base, sizeof(g_release.base), "%s", base);
        snprintf(g_release_fallback, sizeof(g_release_fallback), "%s", fallback);
        snprintf(g_release.requirement, sizeof(g_release.requirement), "%s", requirement);
        g_release.gatekeeper = gatekeeper;
    }
    pthread_mutex_unlock(&g_release.mu);
    if (off[0]) {
        log_line("app release: not checked: %s", off);
        return NULL;
    }
    if (fallback[0]) log_line("app release: checking %s (fallback %s)", base, fallback);
    else log_line("app release: checking %s", base);
    sleep(RELEASE_FIRST_CHECK);
    for (;;) {
        release_check();
        sleep(RELEASE_EVERY);
    }
    return NULL;
}

#define NOTICE_DEFAULT_URL "https://jucee.ai/notice.json"
#define NOTICE_FIRST_CHECK 5
#define NOTICE_EVERY (6 * 3600)

typedef struct {
    pthread_mutex_t mu;
    bool active;
    char id[65];
    char title[65];
    char text[241];
    char href[257];
    char cta[49];
} notice_state;

static notice_state g_notice = { .mu = PTHREAD_MUTEX_INITIALIZER };

static bool notice_url_ok(const char *url) {
    if (!url || !url[0] || strlen(url) >= 512) return false;
    const bool https = strncmp(url, "https://", 8) == 0 && url[8] != '\0' && url[8] != '/';
    const bool loopback = strncmp(url, "http://127.0.0.1:", 17) == 0 ||
                          strncmp(url, "http://127.0.0.1/", 17) == 0 ||
                          strncmp(url, "http://localhost:", 17) == 0 ||
                          strncmp(url, "http://localhost/", 17) == 0 ||
                          strncmp(url, "http://[::1]:", 13) == 0 ||
                          strncmp(url, "http://[::1]/", 13) == 0;
    if (!https && !loopback) return false;
    for (const unsigned char *p = (const unsigned char *)url; *p; p++)
        if (*p <= 0x20 || *p >= 0x7f) return false;
    return true;
}

static bool notice_id_ok(const char *s) {
    if (!s || !s[0]) return false;
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++, n++) {
        if (n >= 64) return false;
        if (!isalnum(*p) && *p != '.' && *p != '_' && *p != '-' && *p != ':') return false;
    }
    return n > 0;
}

static void notice_copy_clean(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    dst[0] = '\0';
    if (!src) return;
    while (*src && (*src == ' ' || *src == '\t' || *src == '\r' || *src == '\n')) src++;
    size_t n = 0;
    const unsigned char *p = (const unsigned char *)src;
    for (; *p && n + 1 < cap; p++) {
        unsigned char c = *p;
        if (c < 0x20 || c == 0x7f) c = ' ';
        if (c == ' ' && n > 0 && dst[n - 1] == ' ') continue;
        dst[n++] = (char)c;
    }
    if ((*p & 0xC0) == 0x80) {
        while (n > 0 && ((unsigned char)dst[n - 1] & 0xC0) == 0x80) n--;
        if (n > 0 && ((unsigned char)dst[n - 1] & 0x80) != 0) n--;
    }
    while (n > 0 && dst[n - 1] == ' ') n--;
    dst[n] = '\0';
}

static bool notice_href_ok(const char *s) {
    if (!s || !s[0] || strlen(s) >= 256) return false;
    if (strncmp(s, "https://", 8) == 0) {
        if (s[8] == '\0' || s[8] == '/') return false;
        for (const unsigned char *p = (const unsigned char *)s; *p; p++)
            if (*p <= 0x20 || *p >= 0x7f || *p == '"' || *p == '<' || *p == '>') return false;
        return true;
    }
    static const char *const tabs[] = {
        "#topology", "#models", "#chat", "#bench", "#metrics", "#requests", "#logs", "#engine"
    };
    for (size_t i = 0; i < sizeof(tabs) / sizeof(tabs[0]); i++)
        if (strcmp(s, tabs[i]) == 0) return true;
    return false;
}

static void notice_clear(void) {
    pthread_mutex_lock(&g_notice.mu);
    g_notice.active = false;
    g_notice.id[0] = '\0';
    g_notice.title[0] = '\0';
    g_notice.text[0] = '\0';
    g_notice.href[0] = '\0';
    g_notice.cta[0] = '\0';
    pthread_mutex_unlock(&g_notice.mu);
}

static void notice_apply_json(const char *body) {
    jv *root = jv_parse(body);
    if (!root || !jv_is_obj(root)) {
        jv_free(root);
        return;
    }
    const char *raw_id = jv_str(jv_get(root, "id"));
    const char *raw_text = jv_str(jv_get(root, "text"));
    if (!raw_id || !raw_id[0] || !raw_text || !raw_text[0]) {
        jv_free(root);
        notice_clear();
        return;
    }
    if (!notice_id_ok(raw_id)) {
        jv_free(root);
        return;
    }
    char title[65] = "", text[241] = "", href[257] = "", cta[49] = "";
    notice_copy_clean(text, sizeof(text), raw_text);
    if (!text[0]) {
        jv_free(root);
        notice_clear();
        return;
    }
    notice_copy_clean(title, sizeof(title), jv_str(jv_get(root, "title")));
    const char *raw_href = jv_str(jv_get(root, "href"));
    if (raw_href && notice_href_ok(raw_href)) {
        snprintf(href, sizeof(href), "%s", raw_href);
        notice_copy_clean(cta, sizeof(cta), jv_str(jv_get(root, "cta")));
        if (!cta[0]) snprintf(cta, sizeof(cta), "Learn more");
    }
    pthread_mutex_lock(&g_notice.mu);
    g_notice.active = true;
    snprintf(g_notice.id, sizeof(g_notice.id), "%s", raw_id);
    snprintf(g_notice.title, sizeof(g_notice.title), "%s", title);
    snprintf(g_notice.text, sizeof(g_notice.text), "%s", text);
    snprintf(g_notice.href, sizeof(g_notice.href), "%s", href);
    snprintf(g_notice.cta, sizeof(g_notice.cta), "%s", cta);
    pthread_mutex_unlock(&g_notice.mu);
    jv_free(root);
}

static void notice_check(const char *url) {
    char ua[96];
    snprintf(ua, sizeof(ua), "Jucee/%s", g_app_version[0] ? g_app_version : "dev");
    char *argv[22];
    int n = 0;
    argv[n++] = "/usr/bin/curl";
    argv[n++] = "-sL";
    argv[n++] = "-A";
    argv[n++] = ua;
    argv[n++] = "--connect-timeout";
    argv[n++] = "8";
    argv[n++] = "--max-time";
    argv[n++] = "15";
    argv[n++] = "--max-filesize";
    argv[n++] = "4096";
    if (strncmp(url, "https://", 8) == 0) {
        argv[n++] = "--proto";
        argv[n++] = "=https";
        argv[n++] = "--proto-redir";
        argv[n++] = "=https";
    }
    argv[n++] = "-w";
    argv[n++] = "\n%{http_code}";
    argv[n++] = (char *)url;
    argv[n] = NULL;

    buf out = {0};
    const int rc = wizard_run(argv, NULL, NULL, &out, 20.0);
    if (rc == 0 && out.ptr && out.len >= 4) {
        char *nl = strrchr(out.ptr, '\n');
        if (nl) {
            const int status = atoi(nl + 1);
            *nl = '\0';
            if (status == 200) notice_apply_json(out.ptr);
            else if (status == 404 || status == 204) notice_clear();
        }
    }
    buf_free(&out);
}

void *notice_loop(void *arg) {
    (void)arg;
    const char *env = getenv("JUCEE_NOTICE_URL");
    char url[512] = "";
    if (env) {
        if (strcmp(env, "off") == 0 || strcmp(env, "none") == 0 || !env[0]) return NULL;
        if (!notice_url_ok(env)) return NULL;
        snprintf(url, sizeof(url), "%s", env);
    } else if (g_cfg.install_root[0]) {
        snprintf(url, sizeof(url), "%s", NOTICE_DEFAULT_URL);
    } else {
        return NULL;
    }
    const bool fast = env != NULL && getenv("JUCEE_TEST_NOTICE_FAST") != NULL;
    if (!fast) sleep(NOTICE_FIRST_CHECK);
    for (;;) {
        notice_check(url);
        sleep(fast ? 1 : NOTICE_EVERY);
    }
    return NULL;
}

void payload_notice_fields(buf *b) {
    pthread_mutex_lock(&g_notice.mu);
    if (g_notice.active && g_notice.id[0] && g_notice.text[0]) {
        buf_puts(b, ",\"notice\":{\"id\":");
        json_escape(b, g_notice.id);
        if (g_notice.title[0]) {
            buf_puts(b, ",\"title\":");
            json_escape(b, g_notice.title);
        }
        buf_puts(b, ",\"text\":");
        json_escape(b, g_notice.text);
        if (g_notice.href[0]) {
            buf_puts(b, ",\"href\":");
            json_escape(b, g_notice.href);
            buf_puts(b, ",\"cta\":");
            json_escape(b, g_notice.cta[0] ? g_notice.cta : "Learn more");
        }
        buf_puts(b, "}");
    }
    pthread_mutex_unlock(&g_notice.mu);
}

int release_check_now(char *why, size_t cap) {
    pthread_mutex_lock(&g_release.mu);
    const bool on = g_release.base[0] != '\0';
    if (!on) snprintf(why, cap, "This machine does not check for new builds.");
    pthread_mutex_unlock(&g_release.mu);
    if (!on) return 409;
    pthread_t th;
    if (pthread_create(&th, NULL, release_check_once, NULL) == 0) pthread_detach(th);
    return 202;
}

int release_stage(char *why, size_t cap) {
    pull_staged_follow_disk();
    char tag[64], sha[80], zip[MAX_PATH_LEN], requirement[512];
    long long bytes;
    pthread_mutex_lock(&g_release.mu);
    const bool ready = strcmp(g_release.state, "ready") == 0;
    snprintf(tag, sizeof(tag), "%s", g_release.tag);
    snprintf(sha, sizeof(sha), "%s", g_release.sha256);
    snprintf(zip, sizeof(zip), "%s", g_release.zip);
    snprintf(requirement, sizeof(requirement), "%s", g_release.requirement);
    bytes = g_release.bytes;
    pthread_mutex_unlock(&g_release.mu);
    if (!ready) {
        snprintf(why, cap, "No new build is ready to install.");
        return 409;
    }
    if (!g_cfg.install_root[0]) {
        snprintf(why, cap, "This Jucee is not running from its app, so it cannot install an update.");
        return 409;
    }
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, cap, "A private engine has reserved this machine."); return 409; }
    pthread_mutex_lock(&g_pull.mu);
    const bool active = g_pull.active, staged = g_pull.staged;
    pthread_mutex_unlock(&g_pull.mu);
    if (active || staged) {
        snprintf(why, cap, active ? "A download is running. Let it finish before installing %s."
                                  : "Another build is already waiting to install. It installs before %s.", tag);
        return 409;
    }
    char dir[MAX_PATH_LEN], manifest[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    snprintf(manifest, sizeof(manifest), "%s/Jucee.app.json", dir);
    buf m = {0};
    buf_puts(&m, "{\n  \"zip\": ");
    json_escape(&m, zip);
    buf_printf(&m, ",\n  \"sha256\": \"%s\",\n  \"bytes\": %lld,\n  \"stagedAt\": %lld,\n  \"installRoot\": ",
               sha, bytes, (long long)time(NULL));
    json_escape(&m, g_cfg.install_root);
    buf_puts(&m, ",\n  \"release\": ");
    json_escape(&m, tag);
    buf_puts(&m, ",\n  \"requirement\": ");
    json_escape(&m, requirement);
    buf_puts(&m, "\n}\n");
    const bool written = m.ptr && write_file_atomic(manifest, m.ptr, m.len);
    buf_free(&m);
    if (!written) {
        snprintf(why, cap, "The install of %s could not be recorded.", tag);
        return 500;
    }
    pthread_mutex_lock(&g_pull.mu);
    g_pull.app = true;
    g_pull.staged = true;
    g_pull.active = false;
    g_pull.total = g_pull.have = bytes;
    g_pull.percent = 100;
    snprintf(g_pull.stage, sizeof(g_pull.stage), "staged");
    g_pull.error[0] = '\0';
    g_pull.generation++;
    pthread_mutex_unlock(&g_pull.mu);
    pthread_mutex_lock(&g_release.mu);
    snprintf(g_release.state, sizeof(g_release.state), "staged");
    pthread_mutex_unlock(&g_release.mu);
    log_line("app update: staged %s (%s); will install on restart", tag, sha);
    return 202;
}

static void app_update_rejected_load(void) {
    char dir[MAX_PATH_LEN], manifest[MAX_PATH_LEN];
    state_updates_dir(dir, sizeof(dir));
    snprintf(manifest, sizeof(manifest), "%s/Jucee.app.json.rejected", dir);
    buf text = {0};
    if (!read_file(manifest, &text) || !text.ptr) { buf_free(&text); return; }
    char build[64] = "", zip[MAX_PATH_LEN] = "";
    json_field(text.ptr, "build", build, sizeof(build));
    json_field(text.ptr, "zip", zip, sizeof(zip));
    snprintf(g_auto_rejected, sizeof(g_auto_rejected), "%s", build);
    if (zip[0]) unlink(zip);
    buf_free(&text);
}

#define SPLIT_ART_MAX 32
#define SPLIT_PEERS_MAX 16

typedef struct {
    char remote[256];
    unsigned long long bytes;
    char sha256[65];
    char (*blocks)[65];
    int n_blocks;
} split_artifact;

typedef struct {
    char id[128];
    char repo[256];
    char revision[64];
    char output[256];
    unsigned long long block_bytes;
    unsigned long long joined_bytes;
    split_artifact arts[SPLIT_ART_MAX];
    int n_arts;
} split_target;

typedef struct {
    unsigned long long data_start;
    unsigned long long payload_bytes;
    unsigned long long base;
    unsigned long long dst_off;
    unsigned long long aligned_end;
    char header_sha256[65];
} split_shard_layout;

typedef struct {
    unsigned char *header;
    size_t header_len;
    unsigned long long joined_bytes;
    unsigned long long alignment;
    char identity[SLICE_IDENTITY_SIZE];
    split_shard_layout shards[SPLIT_ART_MAX];
    int n_shards;
} split_layout;

static sup_g_handoff g_handoff = { PTHREAD_MUTEX_INITIALIZER, false, "", "", "", "", "", 0, "", false };
static int g_handoff_fails = 0;
static bool g_handoff_terminal = false;
static unsigned long g_handoff_gen = 0;
static buf g_handoff_last = {0};

static void split_handoff_clear_locked(void) {
    g_handoff.active = false;
    g_handoff.id[0] = '\0';
    g_handoff.label[0] = '\0';
    g_handoff.node_id[0] = '\0';
    g_handoff.name[0] = '\0';
    g_handoff.host[0] = '\0';
    g_handoff.port = 0;
    g_handoff.reason[0] = '\0';
    g_handoff.split = false;
    g_handoff_fails = 0;
    g_handoff_terminal = false;
    g_handoff_gen++;
    buf_clear(&g_handoff_last);
}

static void split_handoff_clear(void) {
    pthread_mutex_lock(&g_handoff.mu);
    split_handoff_clear_locked();
    pthread_mutex_unlock(&g_handoff.mu);
}

static void split_handoff_set(const char *id, const char *label, const char *node_id, const char *name,
                              const char *host, int port, const char *reason, bool split) {
    pthread_mutex_lock(&g_handoff.mu);
    split_handoff_clear_locked();
    g_handoff.active = true;
    snprintf(g_handoff.id, sizeof(g_handoff.id), "%s", id ? id : "");
    snprintf(g_handoff.label, sizeof(g_handoff.label), "%s", label ? label : "");
    snprintf(g_handoff.node_id, sizeof(g_handoff.node_id), "%s", node_id ? node_id : "");
    snprintf(g_handoff.name, sizeof(g_handoff.name), "%s", name ? name : "");
    snprintf(g_handoff.host, sizeof(g_handoff.host), "%s", host ? host : "");
    g_handoff.port = port;
    snprintf(g_handoff.reason, sizeof(g_handoff.reason), "%s", reason ? reason : "");
    g_handoff.split = split;
    pthread_mutex_unlock(&g_handoff.mu);
}

static void split_handoff_synth_running(buf *b, const sup_g_handoff *h) {
    buf_puts(b, "{\"state\":\"running\",\"active\":true,\"id\":");
    json_escape(b, h->id);
    buf_puts(b, ",\"label\":");
    json_escape(b, h->label[0] ? h->label : h->id);
    buf_puts(b, ",\"stage\":\"reconnecting\",\"error\":null,\"percent\":null,"
                "\"exitCode\":null,\"registered\":false,\"seconds\":0,\"paused\":false,"
                "\"bytesPerSecond\":null,\"have\":0,\"total\":0,\"interrupted\":false,\"queue\":[]");
    if (h->split) buf_puts(b, ",\"split\":true");
    buf_puts(b, ",\"delegatedTo\":");
    json_escape(b, h->node_id);
    buf_puts(b, ",\"delegatedName\":");
    json_escape(b, h->name);
    buf_puts(b, ",\"delegatedReason\":");
    json_escape(b, h->reason);
    buf_putc_write(b, '}');
}

bool split_handoff_payload(buf *b) {
    sup_g_handoff h;
    unsigned long gen = 0;
    pthread_mutex_lock(&g_handoff.mu);
    if (!g_handoff.active) {
        pthread_mutex_unlock(&g_handoff.mu);
        return false;
    }
    if (g_handoff_terminal && g_handoff_last.len > 0) {
        buf_append(b, g_handoff_last.ptr, g_handoff_last.len);
        pthread_mutex_unlock(&g_handoff.mu);
        return true;
    }
    h = g_handoff;
    gen = g_handoff_gen;
    pthread_mutex_unlock(&g_handoff.mu);
    if (!h.host[0] || h.port <= 0) return false;
    buf pr = {0};
    const int st = peer_get_whole(h.host, h.port, "/models/download", &pr, 65536);
    jv *doc = (st == 200 && pr.ptr) ? jv_parse(pr.ptr) : NULL;
    if (!doc) {
        buf_free(&pr);
        pthread_mutex_lock(&g_handoff.mu);
        if (!g_handoff.active || g_handoff_gen != gen) {
            pthread_mutex_unlock(&g_handoff.mu);
            return false;
        }
        g_handoff_fails++;
        if (g_handoff_fails >= 3) {
            split_handoff_clear_locked();
            pthread_mutex_unlock(&g_handoff.mu);
            return false;
        }
        if (g_handoff_last.len > 0) buf_append(b, g_handoff_last.ptr, g_handoff_last.len);
        else split_handoff_synth_running(b, &h);
        pthread_mutex_unlock(&g_handoff.mu);
        return true;
    }
    const char *pstate = jv_s(jv_get(doc, "state"));
    const bool pactive = jv_is_true(jv_get(doc, "active"));
    const bool still_live = pactive || strcmp(pstate, "queued") == 0 || strcmp(pstate, "running") == 0;
    if (!still_live && strcmp(pstate, "idle") == 0) {
        pthread_mutex_lock(&g_handoff.mu);
        if (g_handoff.active && g_handoff_gen == gen) split_handoff_clear_locked();
        pthread_mutex_unlock(&g_handoff.mu);
        jv_free(doc);
        buf_free(&pr);
        return false;
    }
    size_t trim = pr.len;
    while (trim > 0 && isspace((unsigned char)pr.ptr[trim - 1])) trim--;
    if (trim > 1 && pr.ptr[trim - 1] == '}') {
        buf aug = {0};
        buf_append(&aug, pr.ptr, trim - 1);
        buf_puts(&aug, ",\"delegatedTo\":");
        json_escape(&aug, h.node_id);
        buf_puts(&aug, ",\"delegatedName\":");
        json_escape(&aug, h.name);
        buf_puts(&aug, ",\"delegatedReason\":");
        json_escape(&aug, h.reason);
        buf_putc_write(&aug, '}');
        pthread_mutex_lock(&g_handoff.mu);
        if (g_handoff.active && g_handoff_gen == gen) {
            g_handoff_fails = 0;
            buf_clear(&g_handoff_last);
            buf_append(&g_handoff_last, aug.ptr, aug.len);
            if (!still_live) g_handoff_terminal = true;
        }
        pthread_mutex_unlock(&g_handoff.mu);
        buf_append(b, aug.ptr, aug.len);
        buf_free(&aug);
        jv_free(doc);
        buf_free(&pr);
        return true;
    }
    jv_free(doc);
    buf_free(&pr);
    return false;
}

static bool split_handoff_is_live(bool probe, char *live_id, size_t id_cap, char *live_name, size_t name_cap) {
    if (live_id && id_cap) live_id[0] = '\0';
    if (live_name && name_cap) live_name[0] = '\0';
    pthread_mutex_lock(&g_handoff.mu);
    bool active = g_handoff.active && !g_handoff_terminal;
    pthread_mutex_unlock(&g_handoff.mu);
    if (!active) return false;
    if (probe) {
        buf scratch = {0};
        (void)split_handoff_payload(&scratch);
        buf_free(&scratch);
    }
    pthread_mutex_lock(&g_handoff.mu);
    active = g_handoff.active && !g_handoff_terminal;
    if (active) {
        if (live_id && id_cap) snprintf(live_id, id_cap, "%s", g_handoff.id);
        if (live_name && name_cap) snprintf(live_name, name_cap, "%s", g_handoff.name);
    }
    pthread_mutex_unlock(&g_handoff.mu);
    return active;
}

static bool split_handoff_clear_if_not_live(char *live_id, size_t id_cap, char *live_name, size_t name_cap) {
    if (live_id && id_cap) live_id[0] = '\0';
    if (live_name && name_cap) live_name[0] = '\0';
    pthread_mutex_lock(&g_handoff.mu);
    if (g_handoff.active && !g_handoff_terminal) {
        if (live_id && id_cap) snprintf(live_id, id_cap, "%s", g_handoff.id);
        if (live_name && name_cap) snprintf(live_name, name_cap, "%s", g_handoff.name);
        pthread_mutex_unlock(&g_handoff.mu);
        return false;
    }
    split_handoff_clear_locked();
    pthread_mutex_unlock(&g_handoff.mu);
    return true;
}

int split_handoff_pause(bool pause, char *why, size_t why_cap) {
    sup_g_handoff h;
    bool terminal = false;
    pthread_mutex_lock(&g_handoff.mu);
    h = g_handoff;
    terminal = g_handoff_terminal;
    pthread_mutex_unlock(&g_handoff.mu);
    if (!h.active || terminal || !h.host[0] || h.port <= 0) {
        snprintf(why, why_cap, "No download is running.");
        return 409;
    }
    buf reply = {0};
    const int st = peer_post(h.host, h.port, "/models/download/pause",
                             pause ? "{\"paused\":true}" : "{\"paused\":false}", &reply);
    buf_free(&reply);
    if (st == 200) return 200;
    if (st == 409) split_handoff_clear();
    snprintf(why, why_cap, "Could not pause the download on %s.", h.name[0] ? h.name : "that Mac");
    return st > 0 ? st : 502;
}

bool split_handoff_cancel(void) {
    sup_g_handoff h;
    bool terminal = false;
    pthread_mutex_lock(&g_handoff.mu);
    h = g_handoff;
    terminal = g_handoff_terminal;
    if (h.active && terminal) {
        split_handoff_clear_locked();
        pthread_mutex_unlock(&g_handoff.mu);
        return true;
    }
    pthread_mutex_unlock(&g_handoff.mu);
    if (!h.active || !h.host[0] || h.port <= 0) return false;
    buf reply = {0};
    (void)peer_send("DELETE", h.host, h.port, "/models/download", "", &reply);
    buf_free(&reply);
    split_handoff_clear();
    return true;
}

typedef struct {
    char node_id[64];
    char name[128];
    char host[256];
    int port;
    bool self;
    unsigned long long disk_free;
    unsigned long long mem_total;
    unsigned long long mem_ceiling;
    char layers[64];
    slice_range *ranges;
    int n_ranges;
    slice_range *missing;
    int n_missing;
} split_node;

typedef struct {
    split_target target;
    split_node nodes[SPLIT_PEERS_MAX];
    int n_nodes;
    int self_idx;
    char mode[16];
    char tp_shares[128];
    char replace_after_file[256];
    bool replace_cleanup_companions;
} split_job;

static void split_target_free(split_target *t) {
    if (!t) return;
    for (int i = 0; i < t->n_arts; i++) {
        free(t->arts[i].blocks);
        t->arts[i].blocks = NULL;
        t->arts[i].n_blocks = 0;
    }
    t->n_arts = 0;
}

static void split_layout_free(split_layout *l) {
    if (!l) return;
    free(l->header);
    l->header = NULL;
    l->header_len = 0;
}

static void split_job_free(split_job *j) {
    if (!j) return;
    split_target_free(&j->target);
    for (int i = 0; i < j->n_nodes; i++) {
        free(j->nodes[i].ranges);
        free(j->nodes[i].missing);
    }
    free(j);
}

static bool split_hex_ok(const char *s, size_t want) {
    if (!s || strlen(s) != want) return false;
    for (size_t i = 0; i < want; i++) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static void split_sha256_bytes(const void *data, size_t len, char out[65]) {
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const unsigned char *p = (const unsigned char *)data;
    size_t left = len;
    while (left > 0) {
        const CC_LONG step = left > (1u << 30) ? (1u << 30) : (CC_LONG)left;
        CC_SHA256_Update(&ctx, p, step);
        p += step;
        left -= step;
    }
    CC_SHA256_Final(d, &ctx);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(out + 2 * i, 3, "%02x", d[i]);
    out[64] = '\0';
}

static bool split_align_up_checked(unsigned long long x, unsigned long long a, unsigned long long *out) {
    if (a == 0) return false;
    if (a == 1) { *out = x; return true; }
    if (x > ULLONG_MAX - (a - 1)) return false;
    *out = ((x + a - 1) / a) * a;
    return true;
}

static unsigned long long split_disk_free_here(bool *synthetic) {
    if (synthetic) *synthetic = false;
    const char *env = getenv("JUCEE_TEST_DISK_FREE");
    if (env && env[0]) {
        char *end = NULL;
        const unsigned long long v = strtoull(env, &end, 10);
        if (end && *end == '\0') {
            if (synthetic) *synthetic = true;
            return v;
        }
    }
    struct statfs fs;
    if (statfs(g_cfg.models_dir, &fs) != 0) return 0;
    return (unsigned long long)fs.f_bavail * (unsigned long long)fs.f_bsize;
}

static unsigned long long split_disk_floor_here(bool synthetic) {
    if (synthetic) return 0;
    struct statfs fs;
    if (statfs(g_cfg.models_dir, &fs) != 0) return 0;
    return slice_disk_floor(&fs);
}

unsigned long long models_disk_free_here(bool *synthetic) {
    return split_disk_free_here(synthetic);
}

unsigned long long models_disk_floor_here(bool synthetic) {
    return split_disk_floor_here(synthetic);
}

static int update_preflight_remote(const char *repo, const char *rev, const char *remote,
                                   char *why, size_t why_cap) {
    if (!repo || !repo[0] || !remote || !remote[0]) {
        snprintf(why, why_cap, "Missing remote repository or filename for preflight check.");
        return 422;
    }
    const char *base = getenv("JUCEE_HF_BASE_URL");
    if (!base || !base[0]) base = "https://huggingface.co";
    char url[1024];
    snprintf(url, sizeof(url), "%s/%s/resolve/%s/%s",
             base, repo, (rev && rev[0]) ? rev : "main", remote);
    char hf_token[512] = "";
    const bool have_token = hf_token_read(hf_token, sizeof(hf_token));
    int out_pipe[2] = {-1, -1};
    int in_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) {
        snprintf(why, why_cap, "Could not start the preflight check.");
        return 500;
    }
    if (have_token && pipe(in_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        snprintf(why, why_cap, "Could not start the preflight check.");
        return 500;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        if (have_token) { close(in_pipe[0]); close(in_pipe[1]); }
        snprintf(why, why_cap, "Could not start the preflight check.");
        return 500;
    }
    if (pid == 0) {
        if (have_token) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]); close(in_pipe[1]);
        } else {
            const int q = open("/dev/null", O_RDONLY);
            if (q >= 0) { dup2(q, STDIN_FILENO); if (q != STDIN_FILENO) close(q); }
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        const int errnull = open("/dev/null", O_WRONLY);
        if (errnull >= 0) { dup2(errnull, STDERR_FILENO); if (errnull != STDERR_FILENO) close(errnull); }
        close(out_pipe[0]); close(out_pipe[1]);
        close_extra_fds();
        char *argv[24];
        int n = 0;
        argv[n++] = "/usr/bin/curl";
        argv[n++] = "-sSLI";
        argv[n++] = "--connect-timeout";
        argv[n++] = "10";
        argv[n++] = "--max-time";
        argv[n++] = "20";
        argv[n++] = "-o";
        argv[n++] = "/dev/null";
        argv[n++] = "-w";
        argv[n++] = "%{http_code}";
        if (strncmp(url, "https://", 8) == 0) {
            argv[n++] = "--proto";
            argv[n++] = "=https";
            argv[n++] = "--proto-redir";
            argv[n++] = "=https";
        }
        if (have_token) {
            argv[n++] = "-K";
            argv[n++] = "-";
        }
        argv[n++] = url;
        argv[n] = NULL;
        execv("/usr/bin/curl", argv);
        _exit(127);
    }
    close(out_pipe[1]);
    if (have_token) {
        close(in_pipe[0]);
        char cfg[640];
        const int n = snprintf(cfg, sizeof(cfg), "header = \"Authorization: Bearer %s\"\n", hf_token);
        if (n > 0) (void)send_all(in_pipe[1], cfg, (size_t)n);
        close(in_pipe[1]);
    }
    char code_buf[32] = "";
    size_t got_total = 0;
    for (;;) {
        const ssize_t r = read(out_pipe[0], code_buf + got_total, sizeof(code_buf) - 1 - got_total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got_total += (size_t)r;
        if (got_total + 1 >= sizeof(code_buf)) break;
    }
    code_buf[got_total] = '\0';
    close(out_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    const int http_code = atoi(code_buf);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 && http_code >= 200 && http_code < 400)
        return 0;
    if (http_code == 401 || http_code == 403) {
        snprintf(why, why_cap,
                 "Hugging Face refused access to the new file (HTTP %d). Check your HF token before replacing the old file.",
                 http_code);
        return 401;
    }
    if (http_code > 0) {
        snprintf(why, why_cap,
                 "Could not reach the new model file on Hugging Face (HTTP %d). Your current file was not deleted.",
                 http_code);
        return 502;
    }
    snprintf(why, why_cap,
             "Could not reach Hugging Face to verify the new download. Check your connection; your current file was not deleted.");
    return 502;
}

static unsigned long long split_peer_disk_free(const peer *p, unsigned long long *mem_out,
                                               unsigned long long *ceiling_out) {
    if (mem_out) *mem_out = 0;
    if (ceiling_out) *ceiling_out = 0;
    if (!p || !p->supervisor[0]) return 0;
    jv *doc = jv_parse(p->supervisor);
    if (!doc) return 0;
    const jv *host = jv_get(doc, "host");
    unsigned long long df = (unsigned long long)jv_num(jv_get(host, "modelsDiskFreeBytes"), 0);
    if (df == 0) df = (unsigned long long)jv_num(jv_get(host, "diskFreeBytes"), 0);
    if (mem_out) *mem_out = (unsigned long long)jv_num(jv_get(host, "memoryPhysicalBytes"), 0);
    if (ceiling_out) *ceiling_out = (unsigned long long)jv_num(jv_get(host, "memoryCeilingBytes"), 0);
    jv_free(doc);
    return df;
}

static bool split_manifest_path(char *out, size_t cap) {
    const char *env = getenv("JUCEE_BLOCK_HASHES");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
        return true;
    }
    if (!g_cfg.downloader[0]) return false;
    const char *slash = strrchr(g_cfg.downloader, '/');
    if (slash) {
        const size_t dlen = (size_t)(slash - g_cfg.downloader);
        snprintf(out, cap, "%.*s/block_hashes.json", (int)dlen, g_cfg.downloader);
    } else {
        snprintf(out, cap, "block_hashes.json");
    }
    return true;
}

static bool split_manifest_load(const char *key, bool by_output, split_target *out, bool *blocks_complete) {
    memset(out, 0, sizeof(*out));
    if (blocks_complete) *blocks_complete = false;
    char path[MAX_PATH_LEN];
    if (!split_manifest_path(path, sizeof(path))) return false;
    buf raw = {0};
    if (!read_file(path, &raw) || !raw.ptr) { buf_free(&raw); return false; }
    jv *doc = jv_parse(raw.ptr);
    buf_free(&raw);
    if (!doc) return false;
    if ((int)jv_num(jv_get(doc, "version"), 0) != 1) { jv_free(doc); return false; }
    const unsigned long long block_bytes = (unsigned long long)jv_num(jv_get(doc, "blockBytes"), 0);
    const jv *targets = jv_get(doc, "targets");
    if (!block_bytes || !targets || !jv_is_obj(targets)) { jv_free(doc); return false; }
    const jv *entry = NULL;
    const char *found_id = NULL;
    if (!by_output) {
        entry = jv_get(targets, key);
        found_id = key;
    } else {
        for (int i = 0; i < targets->len; i++) {
            const jv *cand = &targets->kids[i];
            if (strcmp(jv_s(jv_get(cand, "output")), key) == 0) {
                entry = cand;
                found_id = targets->keys[i];
                break;
            }
        }
    }
    if (!entry || !jv_is_obj(entry)) { jv_free(doc); return false; }
    snprintf(out->id, sizeof(out->id), "%s", found_id ? found_id : "");
    snprintf(out->repo, sizeof(out->repo), "%s", jv_s(jv_get(entry, "repo")));
    snprintf(out->revision, sizeof(out->revision), "%s", jv_s(jv_get(entry, "revision")));
    snprintf(out->output, sizeof(out->output), "%s", jv_s(jv_get(entry, "output")));
    out->block_bytes = block_bytes;
    out->joined_bytes = (unsigned long long)jv_num(jv_get(entry, "joinedBytes"), 0);
    const jv *arts = jv_get(entry, "artifacts");
    if (!out->repo[0] || !split_hex_ok(out->revision, 40) || !out->output[0] ||
        !jv_is_arr(arts) || jv_len(arts) <= 0 || jv_len(arts) > SPLIT_ART_MAX) {
        jv_free(doc);
        split_target_free(out);
        return false;
    }
    bool all_ok = true;
    out->n_arts = jv_len(arts);
    for (int i = 0; i < out->n_arts; i++) {
        const jv *a = jv_at(arts, i);
        split_artifact *sa = &out->arts[i];
        snprintf(sa->remote, sizeof(sa->remote), "%s", jv_s(jv_get(a, "remote")));
        sa->bytes = (unsigned long long)jv_num(jv_get(a, "bytes"), 0);
        snprintf(sa->sha256, sizeof(sa->sha256), "%s", jv_s(jv_get(a, "sha256")));
        if (!sa->remote[0] || !sa->bytes || !split_hex_ok(sa->sha256, 64)) {
            jv_free(doc);
            split_target_free(out);
            return false;
        }
        const jv *blks = jv_get(a, "blocks");
        const unsigned long long want_n = (sa->bytes + block_bytes - 1) / block_bytes;
        if (!jv_is_arr(blks) || (unsigned long long)jv_len(blks) != want_n) {
            all_ok = false;
            continue;
        }
        sa->blocks = calloc((size_t)want_n, sizeof(*sa->blocks));
        if (!sa->blocks) {
            jv_free(doc);
            split_target_free(out);
            return false;
        }
        sa->n_blocks = (int)want_n;
        for (int b = 0; b < sa->n_blocks; b++) {
            const char *h = jv_s(jv_at(blks, b));
            if (!split_hex_ok(h, 64)) { all_ok = false; break; }
            memcpy(sa->blocks[b], h, 65);
        }
    }
    jv_free(doc);
    if (blocks_complete) *blocks_complete = all_ok;
    return true;
}

static bool split_hf_fetch_range_ex(const char *repo, const char *rev, const char *remote,
                                    unsigned long long from, unsigned long long to, bool check_cancel,
                                    unsigned char **data_out, size_t *len_out, char *err, size_t err_cap) {
    *data_out = NULL;
    *len_out = 0;
    if (to < from) { snprintf(err, err_cap, "Could not prepare the download."); return false; }
    const unsigned long long want = to - from + 1;
    const char *base = getenv("JUCEE_HF_BASE_URL");
    if (!base || !base[0]) base = "https://huggingface.co";
    char url[1024];
    snprintf(url, sizeof(url), "%s/%s/resolve/%s/%s", base, repo, rev, remote);
    char range_arg[64];
    snprintf(range_arg, sizeof(range_arg), "%llu-%llu", from, to);
    char hf_token[512] = "";
    const bool have_token = hf_token_read(hf_token, sizeof(hf_token));
    int out_pipe[2] = {-1, -1};
    int in_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) { snprintf(err, err_cap, "Could not start the download."); return false; }
    if (have_token && pipe(in_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        snprintf(err, err_cap, "Could not start the download.");
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        if (have_token) { close(in_pipe[0]); close(in_pipe[1]); }
        snprintf(err, err_cap, "Could not start the download.");
        return false;
    }
    if (pid == 0) {
        if (have_token) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]); close(in_pipe[1]);
        } else {
            const int q = open("/dev/null", O_RDONLY);
            if (q >= 0) { dup2(q, STDIN_FILENO); if (q != STDIN_FILENO) close(q); }
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        const int errnull = open("/dev/null", O_WRONLY);
        if (errnull >= 0) { dup2(errnull, STDERR_FILENO); if (errnull != STDERR_FILENO) close(errnull); }
        close(out_pipe[0]); close(out_pipe[1]);
        close_extra_fds();
        char *argv[28];
        int n = 0;
        argv[n++] = "/usr/bin/curl";
        argv[n++] = "-fsSL";
        argv[n++] = "--retry";
        argv[n++] = "2";
        argv[n++] = "--speed-limit";
        argv[n++] = "10240";
        argv[n++] = "--speed-time";
        argv[n++] = "60";
        if (check_cancel) {
            argv[n++] = "--connect-timeout";
            argv[n++] = "30";
        } else {
            argv[n++] = "--max-time";
            argv[n++] = "580";
        }
        argv[n++] = "-r";
        argv[n++] = range_arg;
        if (strncmp(url, "https://", 8) == 0) {
            argv[n++] = "--proto";
            argv[n++] = "=https";
            argv[n++] = "--proto-redir";
            argv[n++] = "=https";
        }
        if (have_token) {
            argv[n++] = "-K";
            argv[n++] = "-";
        }
        argv[n++] = url;
        argv[n] = NULL;
        execv("/usr/bin/curl", argv);
        _exit(127);
    }
    close(out_pipe[1]);
    if (have_token) {
        close(in_pipe[0]);
        char cfg[640];
        const int n = snprintf(cfg, sizeof(cfg), "header = \"Authorization: Bearer %s\"\n", hf_token);
        if (n > 0) (void)send_all(in_pipe[1], cfg, (size_t)n);
        close(in_pipe[1]);
    }
    unsigned char *mem = malloc((size_t)want);
    if (!mem) {
        close(out_pipe[0]);
        kill(pid, SIGTERM);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        snprintf(err, err_cap, "Out of memory while downloading.");
        return false;
    }
    size_t got_total = 0;
    bool overflow = false;
    bool aborted = false;
    for (;;) {
        if (check_cancel) {
            pthread_mutex_lock(&g_dl.mu);
            const bool c = g_dl.cancel;
            pthread_mutex_unlock(&g_dl.mu);
            if (c) {
                aborted = true;
                kill(pid, SIGTERM);
                break;
            }
        }
        struct pollfd pfd = { out_pipe[0], POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) continue;
        if (pr < 0) break;
        unsigned char extra[4096];
        ssize_t r;
        if (got_total < (size_t)want) {
            r = read(out_pipe[0], mem + got_total, (size_t)want - got_total);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got_total += (size_t)r;
        } else {
            r = read(out_pipe[0], extra, sizeof(extra));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            overflow = true;
            kill(pid, SIGTERM);
            break;
        }
    }
    close(out_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (aborted || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || overflow || got_total != (size_t)want) {
        free(mem);
        snprintf(err, err_cap, aborted ? "The download was cancelled." : "Could not download part of the model.");
        return false;
    }
    *data_out = mem;
    *len_out = got_total;
    return true;
}

typedef struct {
    const unsigned char *p;
    size_t len;
    size_t pos;
    bool truncated;
} split_reader;

static bool split_read_bytes(split_reader *r, void *out, size_t n) {
    if (n > r->len - r->pos) { r->truncated = true; return false; }
    if (out) memcpy(out, r->p + r->pos, n);
    r->pos += n;
    return true;
}

static bool split_read_u32(split_reader *r, uint32_t *v) { return split_read_bytes(r, v, 4); }
static bool split_read_u64(split_reader *r, uint64_t *v) { return split_read_bytes(r, v, 8); }

static size_t split_gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static bool split_skip_gguf_val(split_reader *r, uint32_t t, int depth) {
    if (depth > 8) return false;
    if (t == 8) {
        uint64_t slen = 0;
        if (!split_read_u64(r, &slen)) return false;
        if (slen > (uint64_t)(r->len - r->pos)) { r->truncated = true; return false; }
        return split_read_bytes(r, NULL, (size_t)slen);
    }
    if (t == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!split_read_u32(r, &et) || !split_read_u64(r, &cnt)) return false;
        const size_t ss = split_gguf_scalar_size(et);
        if (ss) {
            if (cnt > (uint64_t)((r->len - r->pos) / ss)) { r->truncated = true; return false; }
            return split_read_bytes(r, NULL, (size_t)cnt * ss);
        }
        if (cnt > (uint64_t)(r->len - r->pos)) { r->truncated = true; return false; }
        for (uint64_t i = 0; i < cnt; i++)
            if (!split_skip_gguf_val(r, et, depth + 1)) return false;
        return true;
    }
    const size_t ss = split_gguf_scalar_size(t);
    return ss ? split_read_bytes(r, NULL, ss) : false;
}

static bool split_read_gguf_int(split_reader *r, uint32_t t, long long *out, bool *is_int) {
    *is_int = true;
    switch (t) {
        case 0: { uint8_t v = 0; if (!split_read_bytes(r, &v, 1)) return false; *out = v; return true; }
        case 1: { int8_t v = 0; if (!split_read_bytes(r, &v, 1)) return false; *out = v; return true; }
        case 2: { uint16_t v = 0; if (!split_read_bytes(r, &v, 2)) return false; *out = v; return true; }
        case 3: { int16_t v = 0; if (!split_read_bytes(r, &v, 2)) return false; *out = v; return true; }
        case 4: { uint32_t v = 0; if (!split_read_bytes(r, &v, 4)) return false; *out = v; return true; }
        case 5: { int32_t v = 0; if (!split_read_bytes(r, &v, 4)) return false; *out = v; return true; }
        case 10: { uint64_t v = 0; if (!split_read_bytes(r, &v, 8)) return false; *out = (long long)v; return true; }
        case 11: { int64_t v = 0; if (!split_read_bytes(r, &v, 8)) return false; *out = (long long)v; return true; }
        default: *is_int = false; return split_skip_gguf_val(r, t, 0);
    }
}

typedef struct {
    char *name;
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
} split_tensor_info;

typedef struct {
    uint32_t version;
    uint64_t alignment;
    int split_no;
    int split_count;
    long long split_tensors;
    bool has_split_no;
    bool has_split_count;
    bool has_split_tensors;
    buf kept_kv;
    uint64_t kept_kv_count;
    split_tensor_info *tensors;
    uint64_t n_tensors;
    unsigned long long data_start;
    unsigned long long info_end;
} split_parsed_shard;

static void split_parsed_shard_free(split_parsed_shard *s) {
    if (!s) return;
    buf_free(&s->kept_kv);
    for (uint64_t i = 0; i < s->n_tensors; i++) free(s->tensors[i].name);
    free(s->tensors);
    memset(s, 0, sizeof(*s));
}

static bool split_is_split_key(const char *k, size_t n) {
    return (n == 8 && memcmp(k, "split.no", 8) == 0) ||
           (n == 11 && memcmp(k, "split.count", 11) == 0) ||
           (n == 19 && memcmp(k, "split.tensors.count", 19) == 0);
}

static int split_parse_shard_buf(const unsigned char *data, size_t len, unsigned long long file_size,
                                 bool capture_kv, split_parsed_shard *out) {
    memset(out, 0, sizeof(*out));
    out->alignment = 32;
    split_reader r = { data, len, 0, false };
    char magic[4];
    if (!split_read_bytes(&r, magic, 4)) return r.truncated ? 1 : -1;
    if (memcmp(magic, "GGUF", 4) != 0) return -1;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!split_read_u32(&r, &out->version) || !split_read_u64(&r, &n_tensors) || !split_read_u64(&r, &n_kv))
        return r.truncated ? 1 : -1;
    if (n_tensors > 200000 || n_kv > 200000) return -1;
    for (uint64_t i = 0; i < n_kv; i++) {
        const size_t kv_start = r.pos;
        uint64_t klen = 0;
        if (!split_read_u64(&r, &klen)) { split_parsed_shard_free(out); return r.truncated ? 1 : -1; }
        if (klen > 65535) { split_parsed_shard_free(out); return -1; }
        if (klen > (uint64_t)(r.len - r.pos)) { split_parsed_shard_free(out); return 1; }
        const char *kptr = (const char *)(r.p + r.pos);
        r.pos += (size_t)klen;
        uint32_t vtype = 0;
        if (!split_read_u32(&r, &vtype)) { split_parsed_shard_free(out); return r.truncated ? 1 : -1; }
        long long iv = 0;
        bool is_int = false;
        if (!split_read_gguf_int(&r, vtype, &iv, &is_int)) {
            split_parsed_shard_free(out);
            return r.truncated ? 1 : -1;
        }
        if (is_int) {
            if (klen == 17 && memcmp(kptr, "general.alignment", 17) == 0) {
                const uint64_t al = (uint64_t)iv;
                if (iv <= 0 || al > (64ull << 20) || (al & (al - 1)) != 0) {
                    split_parsed_shard_free(out);
                    return -1;
                }
                out->alignment = al;
            } else if (klen == 8 && memcmp(kptr, "split.no", 8) == 0) {
                out->has_split_no = true; out->split_no = (int)iv;
            } else if (klen == 11 && memcmp(kptr, "split.count", 11) == 0) {
                out->has_split_count = true; out->split_count = (int)iv;
            } else if (klen == 19 && memcmp(kptr, "split.tensors.count", 19) == 0) {
                out->has_split_tensors = true; out->split_tensors = iv;
            }
        }
        if (capture_kv && !split_is_split_key(kptr, (size_t)klen)) {
            buf_append(&out->kept_kv, (const char *)(data + kv_start), r.pos - kv_start);
            out->kept_kv_count++;
        }
    }
    if (n_tensors > 0) {
        out->tensors = calloc((size_t)n_tensors, sizeof(*out->tensors));
        if (!out->tensors) { split_parsed_shard_free(out); return -1; }
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t tlen = 0;
        if (!split_read_u64(&r, &tlen)) { split_parsed_shard_free(out); return r.truncated ? 1 : -1; }
        if (tlen > 65535) { split_parsed_shard_free(out); return -1; }
        if (tlen > (uint64_t)(r.len - r.pos)) { split_parsed_shard_free(out); return 1; }
        split_tensor_info *ti = &out->tensors[i];
        ti->name = malloc((size_t)tlen + 1);
        if (!ti->name) { split_parsed_shard_free(out); return -1; }
        memcpy(ti->name, r.p + r.pos, (size_t)tlen);
        ti->name[tlen] = '\0';
        r.pos += (size_t)tlen;
        if (!split_read_u32(&r, &ti->ndims) || ti->ndims > 4) {
            split_parsed_shard_free(out);
            return r.truncated ? 1 : -1;
        }
        for (uint32_t d = 0; d < ti->ndims; d++) {
            if (!split_read_u64(&r, &ti->dims[d])) {
                split_parsed_shard_free(out);
                return r.truncated ? 1 : -1;
            }
        }
        if (!split_read_u32(&r, &ti->type) || !split_read_u64(&r, &ti->offset)) {
            split_parsed_shard_free(out);
            return r.truncated ? 1 : -1;
        }
        out->n_tensors = i + 1;
    }
    out->info_end = r.pos;
    unsigned long long ds = 0;
    if (!split_align_up_checked(out->info_end, out->alignment, &ds)) {
        split_parsed_shard_free(out);
        return -1;
    }
    if (file_size < ds) {
        if (n_tensors > 0 || file_size < out->info_end) {
            split_parsed_shard_free(out);
            return -1;
        }
        ds = file_size;
    }
    out->data_start = ds;
    return 0;
}

static void split_buf_u32(buf *b, uint32_t v) { buf_append(b, (const char *)&v, 4); }
static void split_buf_u64(buf *b, uint64_t v) { buf_append(b, (const char *)&v, 8); }

static bool split_gguf_preflight(const split_target *t, split_layout *lay, bool check_cancel, char *err, size_t err_cap) {
    memset(lay, 0, sizeof(*lay));
    const char *shas[SPLIT_ART_MAX];
    for (int i = 0; i < t->n_arts; i++) shas[i] = t->arts[i].sha256;
    if (t->n_arts == 1) {
        const split_artifact *a = &t->arts[0];
        unsigned long long probe = 4ull << 20;
        unsigned char *hdr_buf = NULL;
        size_t hdr_got = 0;
        split_parsed_shard ps;
        memset(&ps, 0, sizeof(ps));
        int prc = 1;
        for (int attempt = 0; attempt < 5; attempt++) {
            const unsigned long long end = probe < a->bytes ? probe - 1 : a->bytes - 1;
            free(hdr_buf);
            hdr_buf = NULL;
            split_parsed_shard_free(&ps);
            if (!split_hf_fetch_range_ex(t->repo, t->revision, a->remote, 0, end, check_cancel, &hdr_buf, &hdr_got, err, err_cap))
                return false;
            prc = split_parse_shard_buf(hdr_buf, hdr_got, a->bytes, false, &ps);
            if (prc == 0 && hdr_got >= ps.data_start) break;
            if (prc < 0 || end + 1 >= a->bytes || probe >= (64ull << 20)) break;
            probe *= 4;
            if (probe > (64ull << 20)) probe = 64ull << 20;
        }
        if (prc != 0 || hdr_got < ps.data_start) {
            split_parsed_shard_free(&ps);
            free(hdr_buf);
            snprintf(err, err_cap, "Could not read the model details.");
            return false;
        }
        lay->header = malloc((size_t)ps.data_start);
        if (!lay->header) {
            split_parsed_shard_free(&ps);
            free(hdr_buf);
            snprintf(err, err_cap, "Not enough memory to prepare this download.");
            return false;
        }
        memcpy(lay->header, hdr_buf, (size_t)ps.data_start);
        lay->header_len = (size_t)ps.data_start;
        lay->joined_bytes = a->bytes;
        lay->alignment = ps.alignment;
        lay->n_shards = 1;
        lay->shards[0].data_start = 0;
        lay->shards[0].payload_bytes = a->bytes;
        lay->shards[0].base = 0;
        lay->shards[0].dst_off = 0;
        lay->shards[0].aligned_end = a->bytes;
        split_sha256_bytes(hdr_buf, (size_t)ps.data_start, lay->shards[0].header_sha256);
        split_parsed_shard_free(&ps);
        free(hdr_buf);
        if (!slice_content_identity(shas, 1, lay->joined_bytes, lay->identity)) {
            split_layout_free(lay);
            return false;
        }
        return true;
    }

    split_parsed_shard *shards = calloc((size_t)t->n_arts, sizeof(*shards));
    if (!shards) { snprintf(err, err_cap, "Not enough memory to prepare this download."); return false; }
    for (int i = 0; i < t->n_arts; i++) {
        const split_artifact *a = &t->arts[i];
        unsigned long long probe = 4ull << 20;
        unsigned char *hdr_buf = NULL;
        size_t hdr_got = 0;
        int prc = 1;
        for (int attempt = 0; attempt < 5; attempt++) {
            const unsigned long long end = probe < a->bytes ? probe - 1 : a->bytes - 1;
            free(hdr_buf);
            hdr_buf = NULL;
            split_parsed_shard_free(&shards[i]);
            if (!split_hf_fetch_range_ex(t->repo, t->revision, a->remote, 0, end, check_cancel, &hdr_buf, &hdr_got, err, err_cap)) {
                for (int k = 0; k <= i; k++) split_parsed_shard_free(&shards[k]);
                free(shards);
                return false;
            }
            prc = split_parse_shard_buf(hdr_buf, hdr_got, a->bytes, i == 0, &shards[i]);
            if (prc == 0 && hdr_got >= shards[i].data_start) break;
            if (prc < 0 || end + 1 >= a->bytes || probe >= (64ull << 20)) break;
            probe *= 4;
            if (probe > (64ull << 20)) probe = 64ull << 20;
        }
        if (prc != 0 || hdr_got < shards[i].data_start ||
            !shards[i].has_split_no || !shards[i].has_split_count ||
            shards[i].split_no != i || shards[i].split_count != t->n_arts ||
            shards[i].alignment != shards[0].alignment || shards[i].version != shards[0].version) {
            free(hdr_buf);
            for (int k = 0; k <= i; k++) split_parsed_shard_free(&shards[k]);
            free(shards);
            snprintf(err, err_cap, "Part %d of this model did not pass verification.", i + 1);
            return false;
        }
        split_sha256_bytes(hdr_buf, (size_t)shards[i].data_start, lay->shards[i].header_sha256);
        free(hdr_buf);
    }
    uint64_t total_tensors = 0;
    for (int i = 0; i < t->n_arts; i++) total_tensors += shards[i].n_tensors;
    if (shards[0].has_split_tensors && (uint64_t)shards[0].split_tensors != total_tensors) {
        for (int i = 0; i < t->n_arts; i++) split_parsed_shard_free(&shards[i]);
        free(shards);
        snprintf(err, err_cap, "The model files did not match the expected layout.");
        return false;
    }
    const unsigned long long alignment = shards[0].alignment;
    buf jh = {0};
    buf_append(&jh, "GGUF", 4);
    split_buf_u32(&jh, shards[0].version);
    split_buf_u64(&jh, total_tensors);
    split_buf_u64(&jh, shards[0].kept_kv_count);
    if (shards[0].kept_kv.len) buf_append(&jh, shards[0].kept_kv.ptr, shards[0].kept_kv.len);
    unsigned long long base = 0;
    for (int i = 0; i < t->n_arts; i++) {
        const unsigned long long payload_bytes = t->arts[i].bytes - shards[i].data_start;
        for (uint64_t ti = 0; ti < shards[i].n_tensors; ti++) {
            const split_tensor_info *tinfo = &shards[i].tensors[ti];
            if (tinfo->offset > payload_bytes || tinfo->offset > ULLONG_MAX - base) {
                buf_free(&jh);
                for (int k = 0; k < t->n_arts; k++) split_parsed_shard_free(&shards[k]);
                free(shards);
                snprintf(err, err_cap, "The model files did not match the expected layout.");
                return false;
            }
            const uint64_t nlen = (uint64_t)strlen(tinfo->name);
            split_buf_u64(&jh, nlen);
            buf_append(&jh, tinfo->name, (size_t)nlen);
            split_buf_u32(&jh, tinfo->ndims);
            for (uint32_t d = 0; d < tinfo->ndims; d++) split_buf_u64(&jh, tinfo->dims[d]);
            split_buf_u32(&jh, tinfo->type);
            split_buf_u64(&jh, base + tinfo->offset);
        }
        lay->shards[i].data_start = shards[i].data_start;
        lay->shards[i].payload_bytes = payload_bytes;
        lay->shards[i].base = base;
        unsigned long long next_base = 0;
        if (payload_bytes > ULLONG_MAX - base || !split_align_up_checked(base + payload_bytes, alignment, &next_base)) {
            buf_free(&jh);
            for (int k = 0; k < t->n_arts; k++) split_parsed_shard_free(&shards[k]);
            free(shards);
            snprintf(err, err_cap, "The model files did not match the expected layout.");
            return false;
        }
        base = next_base;
    }
    unsigned long long joined_ds = 0;
    if (!split_align_up_checked(jh.len, alignment, &joined_ds) || joined_ds > (256ull << 20) ||
        base > ULLONG_MAX - joined_ds) {
        buf_free(&jh);
        for (int i = 0; i < t->n_arts; i++) split_parsed_shard_free(&shards[i]);
        free(shards);
        snprintf(err, err_cap, "The model files did not match the expected layout.");
        return false;
    }
    while (jh.len < joined_ds) buf_putc_write(&jh, '\0');
    lay->header = malloc(jh.len);
    if (!lay->header) {
        buf_free(&jh);
        for (int i = 0; i < t->n_arts; i++) split_parsed_shard_free(&shards[i]);
        free(shards);
        snprintf(err, err_cap, "Not enough memory to prepare this download.");
        return false;
    }
    memcpy(lay->header, jh.ptr, jh.len);
    lay->header_len = jh.len;
    lay->alignment = alignment;
    lay->joined_bytes = joined_ds + base;
    lay->n_shards = t->n_arts;
    for (int i = 0; i < t->n_arts; i++) {
        unsigned long long al_end = 0;
        if (!split_align_up_checked(lay->shards[i].base + lay->shards[i].payload_bytes, alignment, &al_end) ||
            al_end > ULLONG_MAX - joined_ds) {
            buf_free(&jh);
            split_layout_free(lay);
            for (int k = 0; k < t->n_arts; k++) split_parsed_shard_free(&shards[k]);
            free(shards);
            snprintf(err, err_cap, "The model files did not match the expected layout.");
            return false;
        }
        lay->shards[i].dst_off = joined_ds + lay->shards[i].base;
        lay->shards[i].aligned_end = joined_ds + al_end;
    }
    buf_free(&jh);
    for (int i = 0; i < t->n_arts; i++) split_parsed_shard_free(&shards[i]);
    free(shards);
    if (!t->joined_bytes || lay->joined_bytes != t->joined_bytes) {
        split_layout_free(lay);
        snprintf(err, err_cap, "The model file size did not match what was expected.");
        return false;
    }
    if (!slice_content_identity(shas, t->n_arts, lay->joined_bytes, lay->identity)) {
        split_layout_free(lay);
        return false;
    }
    return true;
}

static bool split_write_all_at(int fd, const void *data, size_t len, unsigned long long off) {
    const unsigned char *p = (const unsigned char *)data;
    size_t left = len;
    unsigned long long at = off;
    while (left > 0) {
        const ssize_t w = pwrite(fd, p, left, (off_t)at);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += (size_t)w;
        left -= (size_t)w;
        at += (unsigned long long)w;
    }
    return true;
}

static bool split_ranges_overlap(const slice_range *rs, int n, unsigned long long a, unsigned long long b) {
    for (int i = 0; i < n; i++) {
        if (rs[i].off < b && a < rs[i].end) return true;
    }
    return false;
}

static bool split_manifest_remove_range(slice_manifest *m, unsigned long long off, unsigned long long end) {
    slice_range *out = calloc(SLICE_RANGES_MAX, sizeof(*out));
    if (!out) return false;
    int n = 0;
    for (int i = 0; i < m->count; i++) {
        const slice_range r = m->r[i];
        if (r.end <= off || r.off >= end) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            out[n++] = r;
            continue;
        }
        if (r.off < off) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            slice_range left = r;
            left.end = off;
            out[n++] = left;
        }
        if (r.end > end) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            slice_range right = r;
            right.off = end;
            out[n++] = right;
        }
    }
    memcpy(m->r, out, (size_t)n * sizeof(out[0]));
    m->count = n;
    free(out);
    return true;
}

static bool split_manifest_remove_staging(slice_manifest *m, unsigned long long off, unsigned long long end) {
    slice_range *out = calloc(SLICE_RANGES_MAX, sizeof(*out));
    if (!out) return false;
    int n = 0;
    for (int i = 0; i < m->count; i++) {
        const slice_range r = m->r[i];
        if (strcmp(r.label, "staging") != 0 || r.end <= off || r.off >= end) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            out[n++] = r;
            continue;
        }
        if (r.off < off) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            slice_range left = r;
            left.end = off;
            out[n++] = left;
        }
        if (r.end > end) {
            if (n >= SLICE_RANGES_MAX) { free(out); return false; }
            slice_range right = r;
            right.off = end;
            out[n++] = right;
        }
    }
    memcpy(m->r, out, (size_t)n * sizeof(out[0]));
    m->count = n;
    free(out);
    return true;
}

enum { SPLIT_FILE_LOCK_SLOTS = 32, SPLIT_TOPUP_LEASES = 8 };
static pthread_mutex_t g_split_file_locks[SPLIT_FILE_LOCK_SLOTS];
static pthread_once_t g_split_file_locks_once = PTHREAD_ONCE_INIT;

static void split_file_locks_init(void) {
    for (int i = 0; i < SPLIT_FILE_LOCK_SLOTS; i++)
        pthread_mutex_init(&g_split_file_locks[i], NULL);
}

static pthread_mutex_t *split_file_mutex(const char *path) {
    pthread_once(&g_split_file_locks_once, split_file_locks_init);
    const char *bn = base_name(path);
    uint32_t h = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)bn; *p; p++) {
        h ^= *p;
        h *= 16777619u;
    }
    return &g_split_file_locks[h % SPLIT_FILE_LOCK_SLOTS];
}

typedef struct {
    char file[256];
    char identity[SLICE_IDENTITY_SIZE];
    unsigned long stop_epoch;
    long long expires_at;
} split_topup_lease;

static pthread_mutex_t g_split_topup_mu = PTHREAD_MUTEX_INITIALIZER;
static split_topup_lease g_split_topup_leases[SPLIT_TOPUP_LEASES];
static int g_split_topup_busy = 0;

void split_topup_authorize(const char *file, const char *identity, int ttl_sec) {
    if (!file || !file[0] || !identity || !slice_identity_is_content(identity)) return;
    const char *bn = base_name(file);
    const unsigned long ep = transfer_epoch();
    const long long now = now_sec();
    const long long exp = now + (ttl_sec > 0 ? ttl_sec : 1800);
    pthread_mutex_lock(&g_split_topup_mu);
    int slot = -1;
    for (int i = 0; i < SPLIT_TOPUP_LEASES; i++) {
        if (strcmp(g_split_topup_leases[i].file, bn) == 0 &&
            strcmp(g_split_topup_leases[i].identity, identity) == 0) {
            slot = i;
            break;
        }
        if (slot < 0 && (!g_split_topup_leases[i].file[0] ||
                         g_split_topup_leases[i].stop_epoch != ep ||
                         g_split_topup_leases[i].expires_at < now))
            slot = i;
    }
    if (slot < 0) slot = 0;
    snprintf(g_split_topup_leases[slot].file, sizeof(g_split_topup_leases[slot].file), "%s", bn);
    snprintf(g_split_topup_leases[slot].identity, sizeof(g_split_topup_leases[slot].identity), "%s", identity);
    g_split_topup_leases[slot].stop_epoch = ep;
    g_split_topup_leases[slot].expires_at = exp;
    pthread_mutex_unlock(&g_split_topup_mu);
}

static bool split_topup_authorized(const char *file, const char *identity, unsigned long *epoch_out) {
    const char *bn = base_name(file);
    const unsigned long ep = transfer_epoch();
    const long long now = now_sec();
    bool ok = false;
    pthread_mutex_lock(&g_split_topup_mu);
    for (int i = 0; i < SPLIT_TOPUP_LEASES; i++) {
        if (strcmp(g_split_topup_leases[i].file, bn) == 0 &&
            strcmp(g_split_topup_leases[i].identity, identity) == 0 &&
            g_split_topup_leases[i].stop_epoch == ep &&
            g_split_topup_leases[i].expires_at >= now) {
            ok = true;
            if (epoch_out) *epoch_out = ep;
            break;
        }
    }
    pthread_mutex_unlock(&g_split_topup_mu);
    return ok;
}

static bool split_topup_try_enter(void) {
    pthread_mutex_lock(&g_split_topup_mu);
    const bool ok = g_split_topup_busy == 0;
    if (ok) g_split_topup_busy = 1;
    pthread_mutex_unlock(&g_split_topup_mu);
    return ok;
}

static void split_topup_leave(void) {
    pthread_mutex_lock(&g_split_topup_mu);
    g_split_topup_busy = 0;
    pthread_mutex_unlock(&g_split_topup_mu);
}

static int split_peer_post_long(const char *host, int port, const char *path,
                                const char *body, buf *reply, int timeout_sec) {
    const int sfd = connect_within(host, port, 10000);
    if (sfd < 0) return 0;
    const int lim = timeout_sec > 0 ? timeout_sec : 600;
    struct timeval tv = { .tv_sec = lim, .tv_usec = 0 };
    setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(sfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const size_t blen = body ? strlen(body) : 0;
    buf req = {0};
    buf_printf(&req, "POST %s HTTP/1.0\r\nHost: %s:%d\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n",
               path, host, port, blen);
    cluster_sign(&req, "POST", path, body ? body : "", blen);
    buf_puts(&req, "Connection: close\r\n\r\n");
    if (blen) buf_append(&req, body, blen);
    const bool sent = send_all(sfd, req.ptr, req.len) == req.len;
    buf_free(&req);
    if (!sent) { close(sfd); return 0; }
    buf raw = {0};
    char chunk[8192];
    const long long deadline = now_sec() + lim;
    for (;;) {
        pthread_mutex_lock(&g_dl.mu);
        const bool is_cancel = g_dl.cancel;
        pthread_mutex_unlock(&g_dl.mu);
        if (is_cancel) { close(sfd); buf_free(&raw); return -4; }
        struct pollfd pfd = { sfd, POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) {
            if (now_sec() >= deadline) break;
            continue;
        }
        if (pr < 0) break;
        const ssize_t r = read(sfd, chunk, sizeof(chunk));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        if (raw.len < 4194304) buf_append(&raw, chunk, (size_t)r);
    }
    close(sfd);
    if (!raw.ptr) return 0;
    int status = 0;
    sscanf(raw.ptr, "HTTP/%*d.%*d %d", &status);
    const char *sep = strstr(raw.ptr, "\r\n\r\n");
    if (sep && reply) buf_append(reply, sep + 4, raw.len - (size_t)(sep + 4 - raw.ptr));
    buf_free(&raw);
    return status;
}

static bool split_wait_slice_reads_clear(const char *dest, long long deadline, bool *cancelled_out) {
    while (slice_reads_in_flight_for(dest) > 0) {
        if (cancelled_out) {
            pthread_mutex_lock(&g_dl.mu);
            const bool is_cancel = g_dl.cancel;
            pthread_mutex_unlock(&g_dl.mu);
            if (is_cancel) {
                *cancelled_out = true;
                return false;
            }
        }
        if (now_sec() >= deadline) return false;
        usleep(25000);
    }
    return true;
}

static bool split_punch_unowned(const char *dest, slice_manifest *m,
                                const slice_range *own, int n_own,
                                unsigned long long off, unsigned long long end,
                                bool *cancelled_out) {
    if (cancelled_out) *cancelled_out = false;
    const long long deadline = now_sec() + (cancelled_out ? 60 : 10);
    if (!split_wait_slice_reads_clear(dest, deadline, cancelled_out)) return false;
    if (!model_mutation_lock(dest)) return false;
    slice_manifest *backup = malloc(sizeof(*backup));
    if (!backup) {
        model_mutation_unlock();
        return false;
    }
    *backup = *m;
    bool manifest_ok = split_manifest_remove_staging(m, off, end);
    bool has_unowned = false;
    unsigned long long cur = off;
    while (manifest_ok && cur < end) {
        unsigned long long next_own_start = end;
        unsigned long long own_end = cur;
        for (int i = 0; i < n_own; i++) {
            if (own[i].end <= cur || own[i].off >= end) continue;
            if (own[i].off <= cur) {
                if (own[i].end > own_end) own_end = own[i].end;
            } else if (own[i].off < next_own_start) {
                next_own_start = own[i].off;
            }
        }
        if (own_end > cur) {
            cur = own_end < end ? own_end : end;
        } else {
            has_unowned = true;
            if (!split_manifest_remove_range(m, cur, next_own_start)) manifest_ok = false;
            cur = next_own_start;
        }
    }
    const long long now_ts = (long long)time(NULL);
    for (int r = 0; manifest_ok && r < n_own; r++) {
        unsigned long long lo = own[r].off > off ? own[r].off : off;
        unsigned long long hi = own[r].end < end ? own[r].end : end;
        if (hi <= lo) continue;
        if (m->count >= SLICE_RANGES_MAX) { manifest_ok = false; break; }
        slice_range sr = { lo, hi, "", now_ts };
        snprintf(sr.label, sizeof(sr.label), "%s", own[r].label);
        m->r[m->count++] = sr;
    }
    if (!manifest_ok || !slice_save(dest, m)) {
        *m = *backup;
        free(backup);
        model_mutation_unlock();
        return false;
    }
    free(backup);
    model_mutation_unlock();
    if (!has_unowned) return true;
    if (!split_wait_slice_reads_clear(dest, deadline, cancelled_out)) return false;
    if (!model_mutation_lock(dest)) return false;
    cur = off;
    while (cur < end) {
        unsigned long long next_own_start = end;
        unsigned long long own_end = cur;
        for (int i = 0; i < n_own; i++) {
            if (own[i].end <= cur || own[i].off >= end) continue;
            if (own[i].off <= cur) {
                if (own[i].end > own_end) own_end = own[i].end;
            } else if (own[i].off < next_own_start) {
                next_own_start = own[i].off;
            }
        }
        if (own_end > cur) {
            cur = own_end < end ? own_end : end;
        } else {
            slice_punch(dest, cur, next_own_start);
            cur = next_own_start;
        }
    }
    model_mutation_unlock();
    return true;
}

static void split_pending_path(const char *dest, char *out, size_t cap) {
    snprintf(out, cap, "%s.split.pending", dest);
}

static void split_pending_mark(const char *dest, const char *id, const char *identity) {
    if (!dest || !dest[0]) return;
    char ppath[MAX_PATH_LEN];
    split_pending_path(dest, ppath, sizeof(ppath));
    buf b = {0};
    buf_puts(&b, "{\"id\":");
    json_escape(&b, id ? id : "");
    buf_puts(&b, ",\"identity\":");
    json_escape(&b, identity ? identity : "");
    buf_putc_write(&b, '}');
    write_file_atomic(ppath, b.ptr, b.len);
    buf_free(&b);
}

static void split_pending_clear(const char *dest) {
    if (!dest || !dest[0]) return;
    char ppath[MAX_PATH_LEN];
    split_pending_path(dest, ppath, sizeof(ppath));
    unlink(ppath);
}

bool split_slice_incomplete(const char *path) {
    if (!path || !path[0]) return false;
    char spath[MAX_PATH_LEN];
    struct stat st;
    snprintf(spath, sizeof(spath), "%s.split.json", path);
    if (stat(spath, &st) == 0) return true;
    split_pending_path(path, spath, sizeof(spath));
    if (stat(spath, &st) == 0) return true;
    const char *bn = base_name(path);
    bool active = false;
    pthread_mutex_lock(&g_dl.mu);
    if (g_dl.active && g_dl.split && bn[0] && strcmp(g_dl.label, bn) == 0) active = true;
    pthread_mutex_unlock(&g_dl.mu);
    return active;
}

static int split_collect_missing_ranges(const slice_manifest *m, const slice_range *need, int nneed,
                                        slice_range *out, int cap, unsigned long long *miss_bytes_out) {
    unsigned long long total = 0;
    int n = 0;
    for (int i = 0; i < nneed; i++) {
        unsigned long long cur = need[i].off;
        const unsigned long long end = need[i].end;
        while (cur < end) {
            unsigned long long best_cov = cur;
            unsigned long long next_start = end;
            for (int k = 0; m && k < m->count; k++) {
                if (strcmp(m->r[k].label, "staging") == 0) continue;
                if (m->r[k].end <= cur || m->r[k].off >= end) continue;
                if (m->r[k].off <= cur) {
                    if (m->r[k].end > best_cov) best_cov = m->r[k].end;
                } else if (m->r[k].off < next_start) {
                    next_start = m->r[k].off;
                }
            }
            if (best_cov > cur) {
                cur = best_cov < end ? best_cov : end;
            } else {
                const unsigned long long hi = next_start < end ? next_start : end;
                total += hi - cur;
                if (out && n < cap) {
                    out[n].off = cur;
                    out[n].end = hi;
                    snprintf(out[n].label, sizeof(out[n].label), "%s", need[i].label);
                    out[n].used = 0;
                    n++;
                }
                cur = hi;
            }
        }
    }
    if (miss_bytes_out) *miss_bytes_out = total;
    return n;
}

static bool split_register_model(const char *id, const char *dest,
                                 char *old_vision_out, size_t old_vision_cap,
                                 char *old_support_out, size_t old_support_cap) {
    if (old_vision_out && old_vision_cap) old_vision_out[0] = '\0';
    if (old_support_out && old_support_cap) old_support_out[0] = '\0';
    char vision[512] = "", support[512] = "", extra_args[512] = "";
    int meta_ctx = 0;
    bool meta_mtp = false, meta_dspark = false, has_meta = false;
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *it = catalog_find(items, count, id);
    const package_meta *meta = package_for(id);
    if (meta) {
        has_meta = true;
        meta_ctx = meta->context;
        meta_mtp = meta->mtp != 0;
        meta_dspark = meta->dspark != 0;
        if (meta->args && meta->args[0]) snprintf(extra_args, sizeof(extra_args), "%s", meta->args);
        if (it && meta->companion[0]) {
            const catalog_item *side = catalog_find(items, count, meta->companion);
            if (side && side->model[0]) snprintf(vision, sizeof(vision), "%s", side->model);
        }
        if (it && meta->support[0]) {
            const catalog_item *side = catalog_find(items, count, meta->support);
            if (side && side->model[0]) snprintf(support, sizeof(support), "%s", side->model);
        }
    }
    catalog_unlock();
    if (vision[0]) {
        char vp[MAX_PATH_LEN];
        struct stat st;
        path_join(vp, sizeof(vp), g_cfg.models_dir, vision);
        if (stat(vp, &st) != 0 || !header_admits_vision(dest)) vision[0] = '\0';
    }
    if (support[0]) {
        char sp[MAX_PATH_LEN];
        struct stat st;
        path_join(sp, sizeof(sp), g_cfg.models_dir, support);
        if (stat(sp, &st) != 0) support[0] = '\0';
    }
    if (!has_meta) return register_model(id, dest, "");
    gguf_header *g = calloc(1, sizeof(*g));
    int context = meta_ctx;
    if (g) {
        gguf_read(dest, g);
        if (!context) context = default_context_for_gguf(g);
        free(g);
    }
    if (context <= 0) context = SUP_DEFAULT_CONTEXT;
    char ctx[32];
    snprintf(ctx, sizeof(ctx), "%d", context);
    const bool support_dflash = support[0] && engine_names_dflash_file(support);
    pthread_mutex_lock(&g_sync_mu);
    registry reg;
    registry_load(&reg, g_cfg.registry);
    const reg_entry *was = registry_get(&reg, id);
    bool registered = false;
    if (!was) {
        char rev[96];
        rev_now(rev, sizeof(rev));
        reg_pair stamp = {"rev", rev, NULL};
        reg_pair args = {"extra_args", extra_args, &stamp};
        reg_pair support_model = {"mtp_model", support, &args};
        reg_pair dflash = {"dflash", support_dflash ? (char *)"true" : (char *)"", &support_model};
        reg_pair dspark = {"dspark", meta_dspark && support[0] ? (char *)"true" : (char *)"", &dflash};
        reg_pair mtp = {"mtp", meta_mtp ? (char *)"true" : (char *)"", &dspark};
        reg_pair vis = {"vision", vision, &mtp};
        reg_pair context_pair = {"ctx", ctx, &vis};
        reg_pair model = {"model", (char *)dest, &context_pair};
        registered = registry_put(g_cfg.registry, id, &model);
        if (registered) registry_stamped(id);
    } else {
        char rev[96];
        rev_now(rev, sizeof(rev));
        reg_pair head = {NULL, NULL, NULL};
        reg_pair *tail = &head;
        bool has_model = false, has_rev = false, has_vis = false, has_sup = false, has_df = false, has_ds = false, has_mtp = false;
        const bool replacing_support = kv(was, "mtp_model")[0] &&
            package_replaces_file(id, "support", kv(was, "mtp_model"));
        for (const reg_pair *p = was->pairs; p; p = p->next) {
            if (!p->key || !p->key[0]) continue;
            reg_pair *np = calloc(1, sizeof(*np));
            if (!np) continue;
            np->key = (char *)p->key;
            if (strcmp(p->key, "model") == 0) { np->value = (char *)dest; has_model = true; }
            else if (strcmp(p->key, "rev") == 0) { np->value = rev; has_rev = true; }
            else if (strcmp(p->key, "vision") == 0 && p->value &&
                     package_replaces_file(id, "vision", p->value)) {
                if (old_vision_out && old_vision_cap)
                    snprintf(old_vision_out, old_vision_cap, "%s", base_name(p->value));
                np->value = vision[0] ? vision : (char *)"";
                has_vis = vision[0] != '\0';
            } else if (strcmp(p->key, "mtp_model") == 0 && replacing_support) {
                if (old_support_out && old_support_cap)
                    snprintf(old_support_out, old_support_cap, "%s", base_name(p->value));
                np->value = support[0] ? support : (char *)"";
                has_sup = support[0] != '\0';
            } else if (strcmp(p->key, "dflash") == 0 && replacing_support) {
                np->value = (support[0] && support_dflash) ? (char *)"true" : (char *)"";
                has_df = true;
            } else if (strcmp(p->key, "dspark") == 0 && replacing_support) {
                np->value = (meta_dspark && support[0]) ? (char *)"true" : (char *)"";
                has_ds = true;
            } else np->value = p->value;
            if (strcmp(p->key, "vision") == 0 && np->value && np->value[0]) has_vis = true;
            if (strcmp(p->key, "mtp_model") == 0 && np->value && np->value[0]) has_sup = true;
            if (strcmp(p->key, "dflash") == 0 && np->value && np->value[0]) has_df = true;
            if (strcmp(p->key, "dspark") == 0 && np->value && np->value[0]) has_ds = true;
            if (strcmp(p->key, "mtp") == 0 && np->value && np->value[0]) has_mtp = true;
            tail->next = np;
            tail = np;
        }
        const char *ak[7];
        const char *av[7];
        int na = 0;
        if (!has_model) { ak[na] = "model"; av[na++] = dest; }
        if (!has_rev) { ak[na] = "rev"; av[na++] = rev; }
        if (!has_vis && vision[0]) { ak[na] = "vision"; av[na++] = vision; }
        if (!has_sup && support[0]) { ak[na] = "mtp_model"; av[na++] = support; }
        if (!has_df && support_dflash) { ak[na] = "dflash"; av[na++] = "true"; }
        if (!has_ds && meta_dspark && support[0]) { ak[na] = "dspark"; av[na++] = "true"; }
        if (!has_mtp && meta_mtp) { ak[na] = "mtp"; av[na++] = "true"; }
        for (int k = 0; k < na; k++) {
            reg_pair *added = calloc(1, sizeof(*added));
            if (!added) continue;
            added->key = (char *)ak[k];
            added->value = (char *)av[k];
            tail->next = added;
            tail = added;
        }
        registered = registry_put(g_cfg.registry, id, head.next);
        if (registered) registry_stamped(id);
        for (reg_pair *p = head.next; p;) { reg_pair *nxt = p->next; free(p); p = nxt; }
    }
    registry_free(&reg);
    pthread_mutex_unlock(&g_sync_mu);
    return registered;
}

void serve_split_spans(int fd, const char *body) {
    char file[256] = "", id[128] = "", host[256] = "", identity[SLICE_IDENTITY_SIZE] = "";
    char num[32] = "";
    json_top_field(body, "file", file, sizeof(file));
    json_top_field(body, "id", id, sizeof(id));
    json_top_field(body, "host", host, sizeof(host));
    json_top_field(body, "identity", identity, sizeof(identity));
    json_top_field(body, "port", num, sizeof(num));
    const int port = atoi(num);
    json_top_field(body, "fileBytes", num, sizeof(num));
    const unsigned long long size = strtoull(num, NULL, 10);
    json_top_field(body, "headerBytes", num, sizeof(num));
    const unsigned long long header = strtoull(num, NULL, 10);
    char *launch_body = calloc(1, 65536);
    if (launch_body) json_top_field(body, "slice", launch_body, 65536);
    if (!file[0] || strchr(file, '/') || strstr(file, "..") || !host[0] || port <= 0 ||
        !size || !header || header >= size || !slice_identity_is_content(identity) || !launch_body || !launch_body[0]) {
        free(launch_body);
        respond_error(fd, 400, "bad_split_spans", "Could not prepare the download plan.");
        return;
    }
    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, file);
    pthread_mutex_t *fmu = split_file_mutex(dest);
    pthread_mutex_lock(fmu);
    if (!model_mutation_lock(dest)) {
        pthread_mutex_unlock(fmu);
        free(launch_body);
        respond_error(fd, 409, "busy", "Another operation is already using this model.");
        return;
    }
    struct stat existing_st;
    if (stat(dest, &existing_st) == 0 && !slice_present(dest)) {
        model_mutation_unlock();
        pthread_mutex_unlock(fmu);
        free(launch_body);
        char msg[256];
        snprintf(msg, sizeof(msg), "%s already holds the full copy of this model.",
                 g_node.friendly_name[0] ? g_node.friendly_name : "This Mac");
        respond_error(fd, 409, "whole_file_present", msg);
        return;
    }
    slice_manifest *m = calloc(1, sizeof(*m));
    slice_range *need = calloc(SLICE_RANGES_MAX, sizeof(*need));
    if (!m || !need) {
        model_mutation_unlock();
        pthread_mutex_unlock(fmu);
        free(m); free(need); free(launch_body);
        respond_error(fd, 500, "no_memory", "Out of memory.");
        return;
    }
    const bool loaded = slice_load(dest, m);
    bool created_here = !loaded;
    if (loaded && (m->size != size || strcmp(m->identity, identity) != 0)) {
        if (slice_in_use(dest)) {
            model_mutation_unlock();
            pthread_mutex_unlock(fmu);
            free(m); free(need); free(launch_body);
            respond_error(fd, 409, "in_use", "A different copy of this model is currently running.");
            return;
        }
        slice_remove_whole(dest);
        memset(m, 0, sizeof(*m));
        created_here = true;
    }
    snprintf(m->model, sizeof(m->model), "%s", file);
    snprintf(m->identity, sizeof(m->identity), "%s", identity);
    m->size = size;
    if (created_here && !slice_save(dest, m)) {
        model_mutation_unlock();
        pthread_mutex_unlock(fmu);
        free(m); free(need); free(launch_body);
        respond_error(fd, 500, "disk_error", "Could not save download progress to disk.");
        return;
    }
    const int out_fd = open(dest, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0 || ftruncate(out_fd, (off_t)size) != 0) {
        if (out_fd >= 0) close(out_fd);
        if (created_here) slice_remove_whole(dest);
        model_mutation_unlock();
        pthread_mutex_unlock(fmu);
        free(m); free(need); free(launch_body);
        respond_error(fd, 500, "disk_error", "Could not prepare the model file on disk.");
        return;
    }
    const bool need_hdr = !slice_range_covered(m, 0, header);
    model_mutation_unlock();
    if (need_hdr) {
        buf url_path = {0};
        buf_puts(&url_path, "/models/file?name=");
        url_escape_name(&url_path, file);
        model_file_pin(&url_path, id, file, "model", identity);
        long long have = 0;
        const int frc = slice_fetch_range_ex(host, port, 0, url_path.ptr, out_fd, 0, header, size, &have, false, false);
        buf_free(&url_path);
        close(out_fd);
        if (frc != 0) {
            if (created_here && model_mutation_lock(dest)) {
                if (!slice_in_use(dest)) slice_remove_whole(dest);
                model_mutation_unlock();
            }
            pthread_mutex_unlock(fmu);
            free(m); free(need); free(launch_body);
            respond_error(fd, 502, "header_fetch", "Could not reach the downloading Mac.");
            return;
        }
        if (!model_mutation_lock(dest)) {
            pthread_mutex_unlock(fmu);
            free(m); free(need); free(launch_body);
            respond_error(fd, 409, "busy", "Another operation is already using this model.");
            return;
        }
        memset(m, 0, sizeof(*m));
        const bool still_ok = slice_load(dest, m) && m->size == size && strcmp(m->identity, identity) == 0;
        bool saved_hdr = false;
        if (still_ok && m->count < SLICE_RANGES_MAX) {
            if (!slice_range_covered(m, 0, header))
                m->r[m->count++] = (slice_range){0, header, "header", (long long)time(NULL)};
            saved_hdr = slice_save(dest, m);
        }
        if (!saved_hdr && created_here && still_ok && !slice_in_use(dest)) slice_remove_whole(dest);
        model_mutation_unlock();
        if (!saved_hdr) {
            pthread_mutex_unlock(fmu);
            free(m); free(need); free(launch_body);
            respond_error(fd, still_ok ? 500 : 409, still_ok ? "disk_error" : "identity_mismatch",
                          still_ok ? "Could not save download progress to disk." : "Local download state changed.");
            return;
        }
    } else {
        close(out_fd);
    }
    placement pl;
    placement_read(launch_body, &pl);
    char why[256] = "";
    const int nneed = slice_placement_spans(id, dest, &pl, need, SLICE_RANGES_MAX, why, sizeof(why));
    if (nneed <= 0) {
        if (created_here && model_mutation_lock(dest)) {
            if (!slice_in_use(dest)) slice_remove_whole(dest);
            model_mutation_unlock();
        }
        pthread_mutex_unlock(fmu);
        free(m); free(need); free(launch_body);
        respond_error(fd, 422, "spans_failed", why[0] ? why : "Could not plan the download for this Mac.");
        return;
    }
    unsigned long long miss_bytes = 0;
    slice_range *miss = calloc(SLICE_RANGES_MAX, sizeof(*miss));
    const int nmiss = miss ? split_collect_missing_ranges(m, need, nneed, miss, SLICE_RANGES_MAX, &miss_bytes) : 0;
    if (!miss) {
        if (created_here && model_mutation_lock(dest)) {
            if (!slice_in_use(dest)) slice_remove_whole(dest);
            model_mutation_unlock();
        }
        pthread_mutex_unlock(fmu);
        free(m); free(need); free(launch_body);
        respond_error(fd, 500, "no_memory", "Out of memory.");
        return;
    }
    bool synthetic = false;
    const unsigned long long free_b = split_disk_free_here(&synthetic);
    const unsigned long long floor_b = split_disk_floor_here(synthetic);
    if (miss_bytes + floor_b > free_b) {
        if (created_here && model_mutation_lock(dest)) {
            if (!slice_in_use(dest)) slice_remove_whole(dest);
            model_mutation_unlock();
        }
        pthread_mutex_unlock(fmu);
        free(miss); free(m); free(need); free(launch_body);
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "%s does not have enough free disk space for its share (needs %.1f GiB).",
                 g_node.friendly_name[0] ? g_node.friendly_name : "This Mac",
                 (double)miss_bytes / (double)(1024.0 * 1024.0 * 1024.0));
        respond_error(fd, 422, "no_disk", msg);
        return;
    }
    if (created_here) split_pending_mark(dest, id, identity);
    pthread_mutex_unlock(fmu);
    buf out = {0};
    buf_printf(&out, "{\"ok\":true,\"created\":%s,\"missingBytes\":%llu,\"ranges\":[",
               created_here ? "true" : "false", miss_bytes);
    for (int i = 0; i < nneed; i++) {
        if (i) buf_putc_write(&out, ',');
        buf_printf(&out, "[%llu,%llu,", need[i].off, need[i].end);
        json_escape(&out, need[i].label);
        buf_putc_write(&out, ']');
    }
    buf_puts(&out, "],\"missing\":[");
    for (int i = 0; i < nmiss; i++) {
        if (i) buf_putc_write(&out, ',');
        buf_printf(&out, "[%llu,%llu]", miss[i].off, miss[i].end);
    }
    buf_puts(&out, "]}");
    respond_json(fd, 200, &out);
    buf_free(&out);
    free(miss);
    free(m);
    free(need);
    free(launch_body);
}

void serve_split_fetch(int fd, const char *body) {
    char file[256] = "", id[128] = "", host[256] = "", identity[SLICE_IDENTITY_SIZE] = "";
    char num[32] = "";
    json_top_field(body, "file", file, sizeof(file));
    json_top_field(body, "id", id, sizeof(id));
    json_top_field(body, "host", host, sizeof(host));
    json_top_field(body, "identity", identity, sizeof(identity));
    json_top_field(body, "port", num, sizeof(num));
    const int port = atoi(num);
    json_top_field(body, "fileBytes", num, sizeof(num));
    const unsigned long long size = strtoull(num, NULL, 10);
    if (!file[0] || strchr(file, '/') || strstr(file, "..") || !host[0] || port <= 0 ||
        !size || !slice_identity_is_content(identity)) {
        respond_error(fd, 400, "bad_split_fetch", "Download transfer request is incomplete.");
        return;
    }
    jv *doc = jv_parse(body);
    const jv *ranges = jv_get(doc, "ranges");
    if (!doc || !jv_is_arr(ranges)) {
        jv_free(doc);
        respond_error(fd, 400, "bad_ranges", "Download transfer details are missing.");
        return;
    }
    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, file);
    pthread_mutex_t *fmu = split_file_mutex(dest);
    pthread_mutex_lock(fmu);
    if (!model_mutation_lock(dest)) {
        pthread_mutex_unlock(fmu);
        jv_free(doc);
        respond_error(fd, 409, "busy", "Another transfer is already writing this model.");
        return;
    }
    slice_manifest *m = calloc(1, sizeof(*m));
    slice_range *fetched = calloc(SLICE_RANGES_MAX, sizeof(*fetched));
    if (!m || !fetched || !slice_load(dest, m) || m->size != size || strcmp(m->identity, identity) != 0) {
        model_mutation_unlock();
        pthread_mutex_unlock(fmu);
        free(m);
        free(fetched);
        jv_free(doc);
        respond_error(fd, 409, "identity_mismatch", "Local download state does not match.");
        return;
    }
    const int out_fd = open(dest, O_RDWR);
    model_mutation_unlock();
    if (out_fd < 0) {
        pthread_mutex_unlock(fmu);
        free(m);
        free(fetched);
        jv_free(doc);
        respond_error(fd, 500, "disk_error", "Could not open model file on disk.");
        return;
    }
    buf url_path = {0};
    buf_puts(&url_path, "/models/file?name=");
    url_escape_name(&url_path, file);
    model_file_pin(&url_path, id, file, "model", identity);
    int rc = 0;
    int n_fetched = 0;
    bool marked_pending = false;
    for (int i = 0; i < jv_len(ranges) && rc == 0; i++) {
        const jv *r = jv_at(ranges, i);
        if (!jv_is_arr(r) || jv_len(r) < 2) continue;
        const unsigned long long off = (unsigned long long)jv_num(jv_at(r, 0), 0);
        const unsigned long long end = (unsigned long long)jv_num(jv_at(r, 1), 0);
        const char *lbl = jv_len(r) > 2 ? jv_s(jv_at(r, 2)) : "split";
        if (end <= off || end > size) continue;
        if (slice_range_covered(m, off, end)) continue;
        if (!marked_pending) {
            split_pending_mark(dest, id, identity);
            marked_pending = true;
        }
        long long have = 0;
        rc = slice_fetch_range_ex(host, port, 0, url_path.ptr, out_fd, off, end, size, &have, false, false);
        if (rc == 0) {
            if (n_fetched >= SLICE_RANGES_MAX) { rc = -5; break; }
            slice_range sr = { off, end, "", (long long)time(NULL) };
            snprintf(sr.label, sizeof(sr.label), "%s", lbl[0] ? lbl : "split");
            fetched[n_fetched++] = sr;
            if (m->count < SLICE_RANGES_MAX) m->r[m->count++] = sr;
        }
    }
    close(out_fd);
    bool saved = true;
    if (n_fetched > 0) {
        if (!model_mutation_lock(dest)) {
            saved = false;
        } else {
            memset(m, 0, sizeof(*m));
            if (!slice_load(dest, m) || m->size != size || strcmp(m->identity, identity) != 0) {
                saved = false;
            } else {
                for (int k = 0; k < n_fetched; k++) {
                    if (!slice_range_covered(m, fetched[k].off, fetched[k].end)) {
                        if (m->count >= SLICE_RANGES_MAX) { saved = false; break; }
                        m->r[m->count++] = fetched[k];
                    }
                }
                if (saved) saved = slice_save(dest, m);
            }
            model_mutation_unlock();
        }
    }
    pthread_mutex_unlock(fmu);
    buf_free(&url_path);
    free(fetched);
    free(m);
    jv_free(doc);
    if (rc != 0) {
        respond_error(fd, 502, "pull_failed", "Could not transfer part from the downloading Mac.");
        return;
    }
    if (!saved) {
        respond_error(fd, 500, "disk_error", "Could not save download progress to disk.");
        return;
    }
    buf ok = {0};
    buf_puts(&ok, "{\"ok\":true}");
    respond_json(fd, 200, &ok);
    buf_free(&ok);
}

void serve_split_finish(int fd, const char *body) {
    char file[256] = "", id[128] = "";
    json_top_field(body, "file", file, sizeof(file));
    json_top_field(body, "id", id, sizeof(id));
    if (!file[0] || strchr(file, '/') || strstr(file, "..") || !id[0]) {
        respond_error(fd, 400, "bad_split_finish", "Missing model file.");
        return;
    }
    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, file);
    if (!slice_present(dest)) {
        respond_error(fd, 404, "missing_slice", "No model files found on this Mac.");
        return;
    }
    if (!split_register_model(id, dest, NULL, 0, NULL, 0)) {
        respond_error(fd, 500, "register_failed", "Could not add this model to the library.");
        return;
    }
    split_pending_clear(dest);
    buf ok = {0};
    buf_puts(&ok, "{\"ok\":true,\"registered\":true}");
    respond_json(fd, 200, &ok);
    buf_free(&ok);
}

static bool split_fetch_and_verify_block(const split_target *t, const split_layout *lay, int ai, int bi,
                                         bool check_cancel, unsigned char **buf_out, size_t *len_out,
                                         char *err, size_t err_cap) {
    const split_artifact *a = &t->arts[ai];
    if (bi < 0 || bi >= a->n_blocks || !a->blocks) {
        snprintf(err, err_cap, "Verification details are missing for this model.");
        return false;
    }
    const unsigned long long b_start = (unsigned long long)bi * t->block_bytes;
    unsigned long long b_end = b_start + t->block_bytes;
    if (b_end > a->bytes) b_end = a->bytes;
    unsigned char *raw = NULL;
    size_t got = 0;
    if (!split_hf_fetch_range_ex(t->repo, t->revision, a->remote, b_start, b_end - 1, check_cancel,
                                 &raw, &got, err, err_cap))
        return false;
    char actual[65];
    split_sha256_bytes(raw, got, actual);
    if (strcmp(actual, a->blocks[bi]) != 0) {
        free(raw);
        snprintf(err, err_cap, "Part %d of this model did not pass verification.", bi + 1);
        return false;
    }
    if (bi == 0 && lay) {
        const unsigned long long hdr_n = t->n_arts == 1 ? lay->header_len : lay->shards[ai].data_start;
        if (hdr_n > 0 && got >= hdr_n) {
            char hsha[65];
            split_sha256_bytes(raw, (size_t)hdr_n, hsha);
            if (strcmp(hsha, lay->shards[ai].header_sha256) != 0) {
                free(raw);
                snprintf(err, err_cap, "The start of this model did not pass verification.");
                return false;
            }
        }
    }
    *buf_out = raw;
    *len_out = got;
    return true;
}

static bool split_verify_all_headers_block0(const split_target *t, const split_layout *lay,
                                            bool check_cancel, char *err, size_t err_cap) {
    for (int ai = 0; ai < t->n_arts; ai++) {
        unsigned char *blk = NULL;
        size_t blen = 0;
        if (!split_fetch_and_verify_block(t, lay, ai, 0, check_cancel, &blk, &blen, err, err_cap))
            return false;
        free(blk);
    }
    return true;
}

static bool split_client_gone(int fd) {
    if (fd < 0) return false;
    struct pollfd pfd = { fd, POLLIN | POLLHUP | POLLERR, 0 };
    const int pr = poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b;
        const ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
            return true;
    }
    return false;
}

static bool split_verify_block_streaming(const split_target *t, const split_layout *lay, int ai, int bi,
                                         unsigned long lease_epoch, int client_fd, int max_secs,
                                         int *tfd_out, unsigned long long *len_out, char *err, size_t err_cap) {
    if (tfd_out) *tfd_out = -1;
    if (len_out) *len_out = 0;
    const split_artifact *a = &t->arts[ai];
    if (bi < 0 || bi >= a->n_blocks || !a->blocks) {
        snprintf(err, err_cap, "Verification details are missing for this model.");
        return false;
    }
    const unsigned long long b_start = (unsigned long long)bi * t->block_bytes;
    unsigned long long b_end = b_start + t->block_bytes;
    if (b_end > a->bytes) b_end = a->bytes;
    const unsigned long long want = b_end - b_start;
    const unsigned long long hdr_n = (bi == 0 && lay)
        ? (t->n_arts == 1 ? lay->header_len : lay->shards[ai].data_start) : 0;

    int tfd = -1;
    if (tfd_out) {
        char tmp_path[MAX_PATH_LEN];
        snprintf(tmp_path, sizeof(tmp_path), "%s/.jucee-topup-XXXXXX", g_cfg.models_dir);
        tfd = mkstemp(tmp_path);
        if (tfd < 0) {
            snprintf(err, err_cap, "Could not prepare temporary storage for download.");
            return false;
        }
        unlink(tmp_path);
    }

    const char *base = getenv("JUCEE_HF_BASE_URL");
    if (!base || !base[0]) base = "https://huggingface.co";
    char url[1024];
    snprintf(url, sizeof(url), "%s/%s/resolve/%s/%s", base, t->repo, t->revision, a->remote);
    char range_arg[64];
    snprintf(range_arg, sizeof(range_arg), "%llu-%llu", b_start, b_end - 1);
    char hf_token[512] = "";
    const bool have_token = hf_token_read(hf_token, sizeof(hf_token));
    int out_pipe[2] = {-1, -1};
    int in_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) {
        if (tfd >= 0) close(tfd);
        snprintf(err, err_cap, "Could not start the download.");
        return false;
    }
    if (have_token && pipe(in_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        if (tfd >= 0) close(tfd);
        snprintf(err, err_cap, "Could not start the download.");
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        if (have_token) { close(in_pipe[0]); close(in_pipe[1]); }
        if (tfd >= 0) close(tfd);
        snprintf(err, err_cap, "Could not start the download.");
        return false;
    }
    if (pid == 0) {
        if (have_token) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]); close(in_pipe[1]);
        } else {
            const int q = open("/dev/null", O_RDONLY);
            if (q >= 0) { dup2(q, STDIN_FILENO); if (q != STDIN_FILENO) close(q); }
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        const int errnull = open("/dev/null", O_WRONLY);
        if (errnull >= 0) { dup2(errnull, STDERR_FILENO); if (errnull != STDERR_FILENO) close(errnull); }
        close(out_pipe[0]); close(out_pipe[1]);
        close_extra_fds();
        char *argv[32];
        int n = 0;
        argv[n++] = "/usr/bin/curl";
        argv[n++] = "-fsSL";
        argv[n++] = "--retry";
        argv[n++] = "2";
        char max_time_arg[16];
        snprintf(max_time_arg, sizeof(max_time_arg), "%d", max_secs > 0 ? max_secs : 580);
        argv[n++] = "--retry-max-time";
        argv[n++] = max_time_arg;
        argv[n++] = "--speed-limit";
        argv[n++] = "10240";
        argv[n++] = "--speed-time";
        argv[n++] = "60";
        argv[n++] = "--max-time";
        argv[n++] = max_time_arg;
        argv[n++] = "-r";
        argv[n++] = range_arg;
        if (strncmp(url, "https://", 8) == 0) {
            argv[n++] = "--proto";
            argv[n++] = "=https";
            argv[n++] = "--proto-redir";
            argv[n++] = "=https";
        }
        if (have_token) {
            argv[n++] = "-K";
            argv[n++] = "-";
        }
        argv[n++] = url;
        argv[n] = NULL;
        execv("/usr/bin/curl", argv);
        _exit(127);
    }
    close(out_pipe[1]);
    if (have_token) {
        close(in_pipe[0]);
        char cfg[640];
        const int n = snprintf(cfg, sizeof(cfg), "header = \"Authorization: Bearer %s\"\n", hf_token);
        if (n > 0) (void)send_all(in_pipe[1], cfg, (size_t)n);
        close(in_pipe[1]);
    }
    CC_SHA256_CTX full_ctx, hdr_ctx;
    CC_SHA256_Init(&full_ctx);
    if (hdr_n > 0) CC_SHA256_Init(&hdr_ctx);
    unsigned char chunk[65536];
    unsigned long long got_total = 0;
    bool overflow = false;
    bool aborted = false;
    bool timed_out = false;
    bool write_err = false;
    const long long dl = now_sec() + (max_secs > 0 ? max_secs : 580);
    for (;;) {
        if (transfer_epoch() != lease_epoch || split_client_gone(client_fd)) {
            aborted = true;
            kill(pid, SIGTERM);
            break;
        }
        if (now_sec() >= dl) {
            timed_out = true;
            kill(pid, SIGTERM);
            break;
        }
        struct pollfd pfd = { out_pipe[0], POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) continue;
        if (pr < 0) break;
        const ssize_t r = read(out_pipe[0], chunk, sizeof(chunk));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        if (got_total + (unsigned long long)r > want) {
            overflow = true;
            kill(pid, SIGTERM);
            break;
        }
        CC_SHA256_Update(&full_ctx, chunk, (CC_LONG)r);
        if (hdr_n > 0 && got_total < hdr_n) {
            const unsigned long long rem_h = hdr_n - got_total;
            const size_t htake = rem_h < (unsigned long long)r ? (size_t)rem_h : (size_t)r;
            CC_SHA256_Update(&hdr_ctx, chunk, (CC_LONG)htake);
        }
        if (tfd >= 0 && !split_write_all_at(tfd, chunk, (size_t)r, got_total)) {
            write_err = true;
            kill(pid, SIGTERM);
            break;
        }
        got_total += (unsigned long long)r;
    }
    close(out_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (aborted || timed_out || write_err || overflow || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || got_total != want) {
        if (tfd >= 0) close(tfd);
        snprintf(err, err_cap, aborted ? "The download was stopped."
                 : timed_out ? "Downloading missing model parts timed out."
                 : "Could not download part of the model.");
        return false;
    }
    unsigned char dig[CC_SHA256_DIGEST_LENGTH];
    char actual[65];
    CC_SHA256_Final(dig, &full_ctx);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(actual + 2 * i, 3, "%02x", dig[i]);
    actual[64] = '\0';
    if (strcmp(actual, a->blocks[bi]) != 0) {
        if (tfd >= 0) close(tfd);
        snprintf(err, err_cap, "Part %d of this model did not pass verification.", bi + 1);
        return false;
    }
    if (hdr_n > 0 && got_total >= hdr_n) {
        unsigned char hdig[CC_SHA256_DIGEST_LENGTH];
        char hsha[65];
        CC_SHA256_Final(hdig, &hdr_ctx);
        for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hsha + 2 * i, 3, "%02x", hdig[i]);
        hsha[64] = '\0';
        if (strcmp(hsha, lay->shards[ai].header_sha256) != 0) {
            if (tfd >= 0) close(tfd);
            snprintf(err, err_cap, "The start of this model did not pass verification.");
            return false;
        }
    }
    if (tfd_out) *tfd_out = tfd;
    if (len_out) *len_out = got_total;
    return true;
}

static void serve_split_topup_inner(int fd, const char *file, const char *identity,
                                    unsigned long long from, unsigned long long to,
                                    unsigned long lease_epoch) {
    split_target t;
    bool complete = false;
    if (!split_manifest_load(file, true, &t, &complete) || !complete || (t.n_arts > 1 && !t.joined_bytes)) {
        split_target_free(&t);
        respond_error(fd, 422, "no_block_hashes", "Missing parts cannot be downloaded for this model.");
        return;
    }
    split_layout lay;
    char err[512] = "";
    if (!split_gguf_preflight(&t, &lay, false, err, sizeof(err))) {
        split_target_free(&t);
        respond_error(fd, 502, "preflight_failed", err);
        return;
    }
    if (transfer_epoch() != lease_epoch) {
        split_layout_free(&lay);
        split_target_free(&t);
        respond_error(fd, 409, "stopped", "The launch was stopped.");
        return;
    }
    if (strcmp(lay.identity, identity) != 0 || to > lay.joined_bytes) {
        split_layout_free(&lay);
        split_target_free(&t);
        respond_error(fd, 409, "identity_mismatch", "This model does not match the expected version.");
        return;
    }
    if (from < lay.header_len) {
        int hdr_secs = t.n_arts * 120;
        if (hdr_secs < 600) hdr_secs = 600;
        if (hdr_secs > 1800) hdr_secs = 1800;
        if (getenv("JUCEE_HF_BASE_URL")) {
            const char *th = getenv("JUCEE_TEST_TOPUP_HDR_SECS");
            if (th && atoi(th) > 0) hdr_secs = atoi(th);
        }
        const long long hdr_deadline = now_sec() + hdr_secs;
        for (int ai = 0; ai < t.n_arts; ai++) {
            const long long rem = hdr_deadline - now_sec();
            if (rem <= 0) {
                split_layout_free(&lay);
                split_target_free(&t);
                if (!split_client_gone(fd)) respond_error(fd, 504, "topup_timeout", "Downloading missing model parts timed out.");
                return;
            }
            if (!split_verify_block_streaming(&t, &lay, ai, 0, lease_epoch, fd, (int)rem, NULL, NULL, err, sizeof(err))) {
                split_layout_free(&lay);
                split_target_free(&t);
                if (!split_client_gone(fd)) respond_error(fd, 502, "topup_failed", err);
                return;
            }
        }
        const unsigned long long cov_end = to < lay.header_len ? to : lay.header_len;
        const size_t send_n = (size_t)(cov_end - from);
        char extra[96];
        snprintf(extra, sizeof(extra), "X-Jucee-Range-End: %llu\r\n", cov_end);
        respond_with(fd, 200, "application/octet-stream", lay.header + from, send_n, extra);
        split_layout_free(&lay);
        split_target_free(&t);
        return;
    }
    int ai = -1;
    for (int i = 0; i < lay.n_shards; i++) {
        if (from >= lay.shards[i].dst_off && from < lay.shards[i].aligned_end) { ai = i; break; }
    }
    if (ai < 0) {
        split_layout_free(&lay);
        split_target_free(&t);
        respond_error(fd, 404, "range_not_found", "Requested model part was not found.");
        return;
    }
    const split_shard_layout *sl = &lay.shards[ai];
    const unsigned long long data_end = sl->dst_off + sl->payload_bytes;
    if (from >= data_end) {
        const unsigned long long cov_end = to < sl->aligned_end ? to : sl->aligned_end;
        const size_t send_n = (size_t)(cov_end - from);
        unsigned char *zeros = calloc(1, send_n);
        char extra[96];
        snprintf(extra, sizeof(extra), "X-Jucee-Range-End: %llu\r\n", cov_end);
        if (zeros) respond_with(fd, 200, "application/octet-stream", zeros, send_n, extra);
        else respond_error(fd, 500, "no_memory", "Out of memory.");
        free(zeros);
        split_layout_free(&lay);
        split_target_free(&t);
        return;
    }
    const unsigned long long shard_off = sl->data_start + (from - sl->dst_off);
    const int bi = (int)(shard_off / t.block_bytes);
    int tfd = -1;
    unsigned long long blk_len = 0;
    if (!split_verify_block_streaming(&t, &lay, ai, bi, lease_epoch, fd, 580, &tfd, &blk_len, err, sizeof(err))) {
        split_layout_free(&lay);
        split_target_free(&t);
        if (!split_client_gone(fd)) respond_error(fd, 502, "topup_failed", err);
        return;
    }
    const unsigned long long b_start = (unsigned long long)bi * t.block_bytes;
    const unsigned long long b_end = b_start + blk_len;
    const unsigned long long in_blk = shard_off - b_start;
    unsigned long long avail = b_end - shard_off;
    if (from + avail > data_end) avail = data_end - from;
    const unsigned long long cov_end = (from + avail) < to ? (from + avail) : to;
    const unsigned long long send_n = cov_end - from;
    char head[512];
    const int hn = snprintf(head, sizeof(head),
                            "HTTP/1.0 200 OK\r\nContent-Type: application/octet-stream\r\n"
                            "Content-Length: %llu\r\nX-Jucee-Range-End: %llu\r\n"
                            "Cache-Control: no-store\r\nConnection: close\r\n\r\n",
                            send_n, cov_end);
    if (send_all(fd, head, (size_t)hn) == (size_t)hn) {
        unsigned char chunk[65536];
        unsigned long long sent = 0;
        while (sent < send_n && transfer_epoch() == lease_epoch) {
            const size_t want_r = (send_n - sent) < sizeof(chunk) ? (size_t)(send_n - sent) : sizeof(chunk);
            const ssize_t r = pread(tfd, chunk, want_r, (off_t)(in_blk + sent));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            if (send_all(fd, chunk, (size_t)r) != (size_t)r) break;
            sent += (unsigned long long)r;
        }
    }
    close(tfd);
    split_layout_free(&lay);
    split_target_free(&t);
}

void serve_split_topup(int fd, const char *body) {
    char file[256] = "", identity[SLICE_IDENTITY_SIZE] = "", num[32] = "";
    json_top_field(body, "file", file, sizeof(file));
    json_top_field(body, "identity", identity, sizeof(identity));
    json_top_field(body, "from", num, sizeof(num));
    const unsigned long long from = strtoull(num, NULL, 10);
    json_top_field(body, "to", num, sizeof(num));
    const unsigned long long to = strtoull(num, NULL, 10);
    if (!file[0] || !slice_identity_is_content(identity) || to <= from) {
        respond_error(fd, 400, "bad_topup", "Invalid download request.");
        return;
    }
    unsigned long lease_epoch = 0;
    if (!split_topup_authorized(file, identity, &lease_epoch)) {
        respond_error(fd, 403, "no_pending_launch", "No active launch is waiting for missing parts of this model.");
        return;
    }
    int wait_secs = 580;
    if (getenv("JUCEE_HF_BASE_URL")) {
        const char *tw = getenv("JUCEE_TEST_TOPUP_WAIT_SECS");
        if (tw && atoi(tw) > 0) wait_secs = atoi(tw);
    }
    const long long wait_deadline = now_sec() + wait_secs;
    while (!split_topup_try_enter()) {
        if (transfer_epoch() != lease_epoch) {
            respond_error(fd, 409, "stopped", "The launch was stopped.");
            return;
        }
        if (split_client_gone(fd)) return;
        if (now_sec() >= wait_deadline) {
            respond_error(fd, 503, "topup_busy", "Another download for missing model parts is already in progress.");
            return;
        }
        usleep(100000);
    }
    serve_split_topup_inner(fd, file, identity, from, to, lease_epoch);
    split_topup_leave();
}

int split_topup_range(const char *host, int port, const char *file, const char *identity,
                      int out_fd, unsigned long long off, unsigned long long want_end,
                      unsigned long long *covered_end, long long *have, char *err, size_t err_cap) {
    if (!host || !host[0] || port <= 0 || want_end <= off) return -13;
    int work_lim = off < (64ULL << 20) ? 1800 : 600;
    int slot_wait = 580;
    if (getenv("JUCEE_HF_BASE_URL")) {
        const char *twk = getenv("JUCEE_TEST_TOPUP_WORK_SECS");
        if (twk && atoi(twk) > 0) work_lim = atoi(twk);
        const char *tws = getenv("JUCEE_TEST_TOPUP_WAIT_SECS");
        if (tws && atoi(tws) > 0) slot_wait = atoi(tws);
    }
    const int lim = work_lim + slot_wait;
    long long deadline = now_sec() + lim;
    const long long max_deadline = now_sec() + (long long)lim * 2;
    int busy_backoff_ms = 500;
    for (;;) {
        pthread_mutex_lock(&g_pull.mu);
        const bool pre_cancel = g_pull.cancel;
        pthread_mutex_unlock(&g_pull.mu);
        if (pre_cancel) return -4;
        const int sfd = connect_within(host, port, 10000);
        if (sfd < 0) {
            snprintf(err, err_cap, "Could not reach the downloading Mac for missing model parts.");
            return -1;
        }
        const long long rem_sec = deadline - now_sec();
        const int wait_s = rem_sec > 1 ? (int)rem_sec : 1;
        struct timeval tv = { .tv_sec = wait_s, .tv_usec = 0 };
        setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(sfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        buf body = {0};
        buf_puts(&body, "{\"file\":");
        json_escape(&body, file);
        buf_puts(&body, ",\"identity\":");
        json_escape(&body, identity);
        buf_printf(&body, ",\"from\":%llu,\"to\":%llu}", off, want_end);
        buf req = {0};
        buf_printf(&req, "POST /models/split/topup HTTP/1.0\r\nHost: %s:%d\r\n"
                         "Content-Type: application/json\r\nContent-Length: %zu\r\n",
                   host, port, body.len);
        cluster_sign(&req, "POST", "/models/split/topup", body.ptr, body.len);
        buf_puts(&req, "Connection: close\r\n\r\n");
        buf_append(&req, body.ptr, body.len);
        buf_free(&body);
        const bool sent = send_all(sfd, req.ptr, req.len) == req.len;
        buf_free(&req);
        if (!sent) { close(sfd); return -1; }
        char hdr[4096];
        size_t hlen = 0;
        char *sep = NULL;
        while (hlen + 1 < sizeof(hdr)) {
            pthread_mutex_lock(&g_pull.mu);
            const bool is_cancel = g_pull.cancel;
            pthread_mutex_unlock(&g_pull.mu);
            if (is_cancel) { close(sfd); return -4; }
            struct pollfd pfd = { sfd, POLLIN, 0 };
            const int pr = poll(&pfd, 1, 100);
            if (pr < 0 && errno == EINTR) continue;
            if (pr == 0) {
                if (now_sec() >= deadline) { close(sfd); return -1; }
                continue;
            }
            if (pr < 0) break;
            const ssize_t r = read(sfd, hdr + hlen, sizeof(hdr) - 1 - hlen);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            hlen += (size_t)r;
            hdr[hlen] = '\0';
            sep = strstr(hdr, "\r\n\r\n");
            if (sep) break;
        }
        if (!sep) { close(sfd); return -1; }
        int status = 0;
        sscanf(hdr, "HTTP/%*d.%*d %d", &status);
        if (status == 503 && now_sec() < max_deadline) {
            close(sfd);
            int slept = 0;
            while (slept < busy_backoff_ms) {
                pthread_mutex_lock(&g_pull.mu);
                const bool is_cancel = g_pull.cancel;
                pthread_mutex_unlock(&g_pull.mu);
                if (is_cancel) return -4;
                if (now_sec() >= max_deadline) break;
                usleep(100000);
                slept += 100;
            }
            const long long next_dl = now_sec() + lim;
            deadline = next_dl < max_deadline ? next_dl : max_deadline;
            if (busy_backoff_ms < 2000) busy_backoff_ms *= 2;
            continue;
        }
        if (status != 200) {
            close(sfd);
            snprintf(err, err_cap, "Could not download the missing parts of this model.");
            return -13;
        }
        unsigned long long range_end = 0;
        const char *re_hdr = strcasestr(hdr, "X-Jucee-Range-End:");
        if (re_hdr && re_hdr < sep) range_end = strtoull(re_hdr + 18, NULL, 10);
        if (range_end <= off || range_end > want_end) { close(sfd); return -2; }
        const unsigned long long expect = range_end - off;
        const char *body_start = sep + 4;
        const size_t in_hdr = hlen - (size_t)(body_start - hdr);
        unsigned long long written = 0;
        if (in_hdr > 0) {
            const size_t n = in_hdr < expect ? in_hdr : (size_t)expect;
            if (!split_write_all_at(out_fd, body_start, n, off)) { close(sfd); return -3; }
            written += n;
        }
        unsigned char chunk[65536];
        while (written < expect) {
            pthread_mutex_lock(&g_pull.mu);
            const bool is_cancel = g_pull.cancel;
            pthread_mutex_unlock(&g_pull.mu);
            if (is_cancel) { close(sfd); return -4; }
            struct pollfd pfd = { sfd, POLLIN, 0 };
            const int pr = poll(&pfd, 1, 100);
            if (pr < 0 && errno == EINTR) continue;
            if (pr == 0) {
                if (now_sec() >= deadline) { close(sfd); return -1; }
                continue;
            }
            if (pr < 0) break;
            const size_t want_r = (expect - written) < sizeof(chunk) ? (size_t)(expect - written) : sizeof(chunk);
            const ssize_t r = read(sfd, chunk, want_r);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            if (!split_write_all_at(out_fd, chunk, (size_t)r, off + written)) { close(sfd); return -3; }
            written += (unsigned long long)r;
        }
        close(sfd);
        if (written != expect) return -1;
        if (have) *have += (long long)written;
        pthread_mutex_lock(&g_pull.mu);
        g_pull.have += (long long)written;
        pthread_mutex_unlock(&g_pull.mu);
        if (covered_end) *covered_end = range_end;
        return 0;
    }
}

static void split_state_path(const char *output, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s.split.json", g_cfg.models_dir, output);
}

static void split_placement_key(const split_job *job, char out[65]) {
    buf b = {0};
    buf_printf(&b, "%s|", job->mode);
    for (int i = 0; i < job->n_nodes; i++) {
        buf_printf(&b, "%s:", job->nodes[i].node_id);
        for (int r = 0; r < job->nodes[i].n_ranges; r++)
            buf_printf(&b, "%llu-%llu,", job->nodes[i].ranges[r].off, job->nodes[i].ranges[r].end);
        buf_putc_write(&b, ';');
    }
    split_sha256_bytes(b.ptr ? b.ptr : "", b.len, out);
    buf_free(&b);
}

static void split_state_save(const split_job *job, const split_layout *lay, const char *placement_key,
                             const bool *done_bits, int total_blocks,
                             unsigned long long bytes_done, unsigned long long bytes_total) {
    char path[MAX_PATH_LEN];
    split_state_path(job->target.output, path, sizeof(path));
    buf b = {0};
    buf_puts(&b, "{\"id\":");
    json_escape(&b, job->target.id);
    buf_puts(&b, ",\"output\":");
    json_escape(&b, job->target.output);
    buf_puts(&b, ",\"identity\":");
    json_escape(&b, lay->identity);
    buf_puts(&b, ",\"placementKey\":");
    json_escape(&b, placement_key ? placement_key : "");
    buf_puts(&b, ",\"mode\":");
    json_escape(&b, job->mode);
    buf_puts(&b, ",\"memberIds\":[");
    for (int i = 0; i < job->n_nodes; i++) {
        if (i) buf_putc_write(&b, ',');
        json_escape(&b, job->nodes[i].node_id);
    }
    buf_printf(&b, "],\"bytes\":%llu,\"totalBytes\":%llu,\"modifiedAt\":%lld,\"nodes\":[",
               bytes_done, bytes_total, (long long)time(NULL));
    for (int i = 0; i < job->n_nodes; i++) {
        if (i) buf_putc_write(&b, ',');
        json_escape(&b, job->nodes[i].name);
    }
    buf_puts(&b, "],\"peers\":[");
    bool first_p = true;
    for (int i = 0; i < job->n_nodes; i++) {
        if (job->nodes[i].self) continue;
        if (!first_p) buf_putc_write(&b, ',');
        first_p = false;
        buf_puts(&b, "{\"host\":");
        json_escape(&b, job->nodes[i].host);
        buf_printf(&b, ",\"port\":%d,\"name\":", job->nodes[i].port);
        json_escape(&b, job->nodes[i].name);
        buf_putc_write(&b, '}');
    }
    buf_puts(&b, "],\"completed\":[");
    bool first_c = true;
    for (int k = 0; k < total_blocks; k++) {
        if (!done_bits[k]) continue;
        if (!first_c) buf_putc_write(&b, ',');
        first_c = false;
        buf_printf(&b, "%d", k);
    }
    buf_puts(&b, "]}");
    write_file_atomic(path, b.ptr, b.len);
    buf_free(&b);
}

static void split_state_load_done(const char *output, const char *identity, const char *placement_key,
                                  bool *done_bits, int total_blocks) {
    char path[MAX_PATH_LEN];
    split_state_path(output, path, sizeof(path));
    buf raw = {0};
    if (!read_file(path, &raw) || !raw.ptr) { buf_free(&raw); return; }
    jv *doc = jv_parse(raw.ptr);
    buf_free(&raw);
    if (!doc) return;
    if (strcmp(jv_s(jv_get(doc, "identity")), identity) == 0 &&
        placement_key && placement_key[0] &&
        strcmp(jv_s(jv_get(doc, "placementKey")), placement_key) == 0) {
        const jv *comp = jv_get(doc, "completed");
        if (jv_is_arr(comp)) {
            for (int i = 0; i < jv_len(comp); i++) {
                const int idx = (int)jv_num(jv_at(comp, i), -1);
                if (idx >= 0 && idx < total_blocks) done_bits[idx] = true;
            }
        }
    }
    jv_free(doc);
}

static void split_lookup_saved_member_name(const char *output, const char *node_id, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!output || !output[0] || !node_id || !node_id[0]) return;
    char spath[MAX_PATH_LEN];
    split_state_path(output, spath, sizeof(spath));
    buf raw = {0};
    if (!read_file(spath, &raw) || !raw.ptr) { buf_free(&raw); return; }
    jv *doc = jv_parse(raw.ptr);
    buf_free(&raw);
    if (!doc) return;
    const jv *mids = jv_get(doc, "memberIds");
    const jv *nodes = jv_get(doc, "nodes");
    if (jv_is_arr(mids) && jv_is_arr(nodes) && jv_len(mids) == jv_len(nodes)) {
        for (int i = 0; i < jv_len(mids); i++) {
            if (strcmp(jv_s(jv_at(mids, i)), node_id) == 0) {
                const char *nm = jv_s(jv_at(nodes, i));
                if (nm[0]) snprintf(out, cap, "%s", nm);
                break;
            }
        }
    }
    jv_free(doc);
}

int split_partial_remove(const char *name, char *why, size_t why_cap) {
    const size_t nlen = strlen(name);
    char base[512];
    if (nlen <= 6 || nlen - 6 >= sizeof(base)) {
        snprintf(why, why_cap, "That is not an unfinished split download.");
        return 400;
    }
    memcpy(base, name, nlen - 6);
    base[nlen - 6] = '\0';
    char spath[MAX_PATH_LEN];
    split_state_path(base, spath, sizeof(spath));
    buf raw = {0};
    if (!read_file(spath, &raw) || !raw.ptr) {
        buf_free(&raw);
        snprintf(why, why_cap, "%s is not in the models folder.", base);
        return 404;
    }
    jv *doc = jv_parse(raw.ptr);
    buf_free(&raw);
    const char *sid = doc ? jv_s(jv_get(doc, "id")) : "";
    const char *ident = doc ? jv_s(jv_get(doc, "identity")) : "";
    const char *pkey = doc ? jv_s(jv_get(doc, "placementKey")) : "";
    const char *smode = doc ? jv_s(jv_get(doc, "mode")) : "";
    if (!doc || !ident[0]) {
        jv_free(doc);
        snprintf(why, why_cap, "The unfinished download record could not be read.");
        return 422;
    }
    bool busy = false;
    pthread_mutex_lock(&g_dl.mu);
    if (g_dl.active && g_dl.split && sid[0] && strcmp(g_dl.id, sid) == 0) busy = true;
    pthread_mutex_unlock(&g_dl.mu);
    if (busy) {
        jv_free(doc);
        snprintf(why, why_cap, "This model is still downloading.");
        return 409;
    }
    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, base);
    bool local_match = false;
    if (slice_present(dest)) {
        slice_manifest *lm = calloc(1, sizeof(*lm));
        local_match = lm && slice_load(dest, lm) && strcmp(lm->identity, ident) == 0;
        free(lm);
        if (local_match && slice_in_use(dest)) {
            jv_free(doc);
            snprintf(why, why_cap, "This model is currently running. Stop it before deleting.");
            return 409;
        }
        if (local_match) {
            if (!model_mutation_lock(dest)) {
                jv_free(doc);
                snprintf(why, why_cap, "Another operation is already using this model.");
                return 409;
            }
            if (slice_in_use(dest)) {
                model_mutation_unlock();
                jv_free(doc);
                snprintf(why, why_cap, "This model is currently running. Stop it before deleting.");
                return 409;
            }
            slice_remove_whole(dest);
            split_pending_clear(dest);
            model_mutation_unlock();
        }
    }
    buf rem_peers = {0}, rem_nodes = {0}, off_names = {0}, busy_names = {0};
    int rem_count = 0, off_count = 0, busy_count = 0;
    const jv *peers_a = jv_get(doc, "peers");
    if (jv_is_arr(peers_a)) {
        buf target = {0};
        buf_puts(&target, "/models/slices?model=");
        url_escape_name(&target, base);
        buf_puts(&target, "&identity=");
        url_escape_name(&target, ident);
        for (int i = 0; i < jv_len(peers_a); i++) {
            const jv *pe = jv_at(peers_a, i);
            const char *ph = jv_s(jv_get(pe, "host"));
            const char *pn = jv_s(jv_get(pe, "name"));
            const int pp = (int)jv_num(jv_get(pe, "port"), 0);
            if (!ph[0] || pp <= 0) continue;
            buf reply = {0};
            const int st = peer_send("DELETE", ph, pp, target.ptr, "", &reply);
            buf_free(&reply);
            if (st != 200 && st != 404 && st != 412) {
                const char *label = pn[0] ? pn : ph;
                if (rem_count) {
                    buf_putc_write(&rem_peers, ',');
                    buf_putc_write(&rem_nodes, ',');
                }
                rem_count++;
                buf_puts(&rem_peers, "{\"host\":");
                json_escape(&rem_peers, ph);
                buf_printf(&rem_peers, ",\"port\":%d,\"name\":", pp);
                json_escape(&rem_peers, label);
                buf_putc_write(&rem_peers, '}');
                json_escape(&rem_nodes, label);
                if (st == 409) {
                    if (busy_count) buf_puts(&busy_names, ", ");
                    busy_count++;
                    buf_puts(&busy_names, label);
                } else {
                    if (off_count) buf_puts(&off_names, ", ");
                    off_count++;
                    buf_puts(&off_names, label);
                }
            }
        }
        buf_free(&target);
    }
    if (rem_count > 0) {
        buf kept = {0};
        buf_puts(&kept, "{\"id\":");
        json_escape(&kept, sid);
        buf_puts(&kept, ",\"output\":");
        json_escape(&kept, base);
        buf_puts(&kept, ",\"identity\":");
        json_escape(&kept, ident);
        buf_puts(&kept, ",\"placementKey\":");
        json_escape(&kept, pkey);
        if (smode[0]) {
            buf_puts(&kept, ",\"mode\":");
            json_escape(&kept, smode);
        }
        const jv *mids = jv_get(doc, "memberIds");
        if (jv_is_arr(mids) && jv_len(mids) > 0) {
            buf_puts(&kept, ",\"memberIds\":[");
            for (int i = 0; i < jv_len(mids); i++) {
                if (i) buf_putc_write(&kept, ',');
                json_escape(&kept, jv_s(jv_at(mids, i)));
            }
            buf_putc_write(&kept, ']');
        }
        buf_printf(&kept, ",\"bytes\":%lld,\"totalBytes\":%lld,\"modifiedAt\":%lld,\"nodes\":[",
                   (long long)jv_num(jv_get(doc, "bytes"), 0),
                   (long long)jv_num(jv_get(doc, "totalBytes"), 0),
                   (long long)time(NULL));
        if (rem_nodes.ptr) buf_puts(&kept, rem_nodes.ptr);
        buf_puts(&kept, "],\"peers\":[");
        if (rem_peers.ptr) buf_puts(&kept, rem_peers.ptr);
        buf_puts(&kept, "],\"completed\":[]}");
        write_file_atomic(spath, kept.ptr, kept.len);
        buf_free(&kept);
        if (why && why_cap > 0) {
            if (busy_count > 0 && off_count == 0) {
                snprintf(why, why_cap, "%s is currently using this model; stop it and delete again.",
                         busy_names.ptr ? busy_names.ptr : "Another Mac");
            } else if (off_count > 0 && busy_count == 0) {
                snprintf(why, why_cap, "Could not reach %s; delete again when back online.",
                         off_names.ptr ? off_names.ptr : "another Mac");
            } else {
                snprintf(why, why_cap, "%s is currently using this model, and %s could not be reached; stop the model and delete again when back online.",
                         busy_names.ptr ? busy_names.ptr : "Another Mac",
                         off_names.ptr ? off_names.ptr : "another Mac");
            }
        }
    } else {
        unlink(spath);
    }
    buf_free(&busy_names);
    buf_free(&off_names);
    buf_free(&rem_peers);
    buf_free(&rem_nodes);
    jv_free(doc);
    log_line("split download: removed grouped unfinished download %s (%d peer(s) still remaining)", base, rem_count);
    return 200;
}

static bool split_peer_alive(const split_node *n) {
    char out[256] = "";
    return http_get_within(n->host, n->port, "/health", out, sizeof(out), 1500);
}

static bool split_wait_for_peer(const split_node *n) {
    if (split_peer_alive(n)) return true;
    pthread_mutex_lock(&g_dl.mu);
    snprintf(g_dl.waiting_for, sizeof(g_dl.waiting_for), "%s", n->name);
    g_dl.stage[0] = '\0';
    pthread_mutex_unlock(&g_dl.mu);
    for (;;) {
        pthread_mutex_lock(&g_dl.mu);
        const bool cancelled = g_dl.cancel;
        pthread_mutex_unlock(&g_dl.mu);
        if (cancelled) return false;
        if (split_peer_alive(n)) {
            pthread_mutex_lock(&g_dl.mu);
            g_dl.waiting_for[0] = '\0';
            pthread_mutex_unlock(&g_dl.mu);
            return true;
        }
        usleep(250000);
    }
}

static void split_build_placement(const split_job *job, int idx, buf *out) {
    if (strcmp(job->mode, "pipeline") == 0) {
        buf_printf(out, "{\"modelId\":");
        json_escape(out, job->target.id);
        if (idx == 0)
            buf_puts(out, ",\"role\":\"coordinator\",\"listen\":\"0.0.0.0 9911\",\"layers\":");
        else
            buf_puts(out, ",\"role\":\"worker\",\"coordinator\":\"127.0.0.1 9911\",\"listen\":\"0.0.0.0 9913\",\"layers\":");
        json_escape(out, job->nodes[idx].layers);
        buf_putc_write(out, '}');
    } else {
        buf_printf(out, "{\"modelId\":");
        json_escape(out, job->target.id);
        if (idx == 0)
            buf_printf(out, ",\"role\":\"coordinator\",\"listen\":\"0.0.0.0 9911\",\"tensorParallel\":true,\"tpWorkers\":%d,\"tpRank\":0",
                       job->n_nodes);
        else
            buf_printf(out, ",\"role\":\"worker\",\"coordinator\":\"127.0.0.1 9911\",\"tensorParallel\":true,\"tpWorkers\":%d,\"tpRank\":%d",
                       job->n_nodes, idx);
        if (job->tp_shares[0]) {
            buf_puts(out, ",\"tpShares\":");
            json_escape(out, job->tp_shares);
        }
        buf_putc_write(out, '}');
    }
}

static unsigned long long split_self_mem_bytes(unsigned long long *ceiling_out) {
    if (ceiling_out) *ceiling_out = 0;
    host_metrics hm;
    host_read_cached(&hm);
    if (ceiling_out) *ceiling_out = (unsigned long long)memory_ceiling_bytes(&hm);
    if (hm.physical > 0) return (unsigned long long)hm.physical;
    uint64_t v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname("hw.memsize", &v, &sz, NULL, 0) != 0) return 0;
    return (unsigned long long)v;
}

static int split_dfly_tail_limit(const char *id, const char *arch, uint32_t block_count) {
    const bool is_hy4 = gguf_arch_is_hy4(arch);
    const bool is_glm53 = arch && strcmp(arch, "glm5-next") == 0;
    if (!is_hy4 && !is_glm53) return -1;
    const package_meta *meta = package_for(id);
    if (!meta || !meta->support[0]) return -1;
    char support_file[512] = "";
    int count = 0;
    const catalog_item *items = catalog_lock(&count);
    const catalog_item *side = catalog_find(items, count, meta->support);
    if (side && side->model[0]) snprintf(support_file, sizeof(support_file), "%s", side->model);
    catalog_unlock();
    if (support_file[0]) {
        char dpath[MAX_PATH_LEN];
        path_join(dpath, sizeof(dpath), g_cfg.models_dir, support_file);
        struct stat st;
        if (stat(dpath, &st) == 0 && S_ISREG(st.st_mode)) {
            gguf_header *dg = calloc(1, sizeof(*dg));
            if (dg) {
                gguf_read(dpath, dg);
                if (dg->readable && strcmp(dg->arch, "dfly2") == 0) {
                    int idx_i = -1, kv_i = -1;
                    for (uint32_t i = 0; i < dg->shape_array_count; i++) {
                        if (strcmp(dg->shape_array[i].key, "dfly2.target_index_layers") == 0) idx_i = (int)i;
                        if (strcmp(dg->shape_array[i].key, "dfly2.target_kv_layers") == 0) kv_i = (int)i;
                    }
                    if (idx_i >= 0 && kv_i >= 0 && dg->shape_array[idx_i].count > 0 && dg->shape_array[kv_i].count > 0) {
                        int first = (int)block_count;
                        bool valid = true;
                        for (uint32_t j = 0; j < dg->shape_array[idx_i].count; j++) {
                            const int64_t v = dg->shape_array[idx_i].value[j];
                            if (v < 0 || (uint64_t)v >= block_count) { valid = false; break; }
                            if ((int)v < first) first = (int)v;
                        }
                        for (uint32_t j = 0; valid && j < dg->shape_array[kv_i].count; j++) {
                            const int64_t v = dg->shape_array[kv_i].value[j];
                            if (v < 0 || (uint64_t)v >= block_count) { valid = false; break; }
                            if ((int)v < first) first = (int)v;
                        }
                        free(dg);
                        if (valid && first < (int)block_count) return first;
                        dg = NULL;
                    }
                }
                free(dg);
            }
        }
    }
    if (strstr(meta->support, "dfly2") != NULL) {
        if (is_hy4 && block_count == 42) return 25;
        if (is_glm53 && block_count == 45) return 35;
    }
    return -1;
}

static bool split_fill_default_shares(split_job *job, const char *dest, char *err, size_t err_cap) {
    if (!job || job->n_nodes < 2) return true;
    gguf_header *gh = calloc(1, sizeof(*gh));
    if (!gh) { snprintf(err, err_cap, "Out of memory."); return false; }
    gguf_read(dest, gh);
    bool all_mem = true;
    unsigned long long total_mem = 0;
    bool unequal_mem = false;
    for (int i = 0; i < job->n_nodes; i++) {
        if (job->nodes[i].mem_total == 0) all_mem = false;
        total_mem += job->nodes[i].mem_total;
        if (i > 0 && job->nodes[i].mem_total != job->nodes[0].mem_total) unequal_mem = true;
    }
    if (strcmp(job->mode, "pipeline") == 0) {
        int n_set = 0;
        for (int i = 0; i < job->n_nodes; i++)
            if (job->nodes[i].layers[0]) n_set++;
        if (n_set > 0 && n_set < job->n_nodes) {
            free(gh);
            snprintf(err, err_cap, "Pipeline layers must be set for every participating Mac.");
            return false;
        }
        if (n_set == 0) {
            if (!gh->readable || gh->block_count < (uint32_t)job->n_nodes) {
                free(gh);
                snprintf(err, err_cap, "Could not plan pipeline layers for this model.");
                return false;
            }
            int *cuts = calloc((size_t)gh->block_count, sizeof(*cuts));
            if (!cuts) {
                free(gh);
                snprintf(err, err_cap, "Out of memory.");
                return false;
            }
            int ncuts = 0;
            if (strcmp(gh->arch, "deepseek41") == 0) {
                static const int v41[] = { 1, 2, 8, 14, 20 };
                for (size_t i = 0; i < sizeof(v41) / sizeof(v41[0]); i++)
                    if (v41[i] > 0 && (uint32_t)v41[i] < gh->block_count) cuts[ncuts++] = v41[i];
            } else if (strcmp(gh->arch, "glm-dsa") == 0) {
                static const int gdsa[] = { 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46,
                                            50, 54, 58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98 };
                for (size_t i = 0; i < sizeof(gdsa) / sizeof(gdsa[0]); i++)
                    if (gdsa[i] > 0 && (uint32_t)gdsa[i] < gh->block_count) cuts[ncuts++] = gdsa[i];
            } else {
                int max_cut = (int)gh->block_count - 1;
                const int tail_lim = split_dfly_tail_limit(job->target.id, gh->arch, gh->block_count);
                if (tail_lim >= 0 && tail_lim < max_cut) max_cut = tail_lim;
                for (int c = 1; c <= max_cut; c++) cuts[ncuts++] = c;
            }
            const int k = job->n_nodes - 1;
            if (ncuts < k) {
                free(cuts);
                free(gh);
                snprintf(err, err_cap, "Could not plan pipeline layers for this model.");
                return false;
            }
            int chosen[SPLIT_PEERS_MAX];
            int prev_idx = -1;
            unsigned long long cum_mem = 0;
            for (int i = 0; i < k; i++) {
                cum_mem += job->nodes[i].mem_total;
                const double target = (all_mem && total_mem > 0)
                    ? ((double)cum_mem / (double)total_mem) * (double)gh->block_count
                    : ((double)(i + 1) / (double)job->n_nodes) * (double)gh->block_count;
                const int lo = prev_idx + 1;
                const int hi = ncuts - (k - i);
                int best_idx = lo;
                double best_dist = (double)cuts[lo] - target;
                if (best_dist < 0.0) best_dist = -best_dist;
                for (int j = lo + 1; j <= hi; j++) {
                    double d = (double)cuts[j] - target;
                    if (d < 0.0) d = -d;
                    if (d < best_dist) {
                        best_dist = d;
                        best_idx = j;
                    }
                }
                chosen[i] = cuts[best_idx];
                prev_idx = best_idx;
            }
            free(cuts);
            int cur = 0;
            for (int i = 0; i < job->n_nodes; i++) {
                if (i == job->n_nodes - 1) {
                    snprintf(job->nodes[i].layers, sizeof(job->nodes[i].layers), "%d:output", cur);
                } else {
                    snprintf(job->nodes[i].layers, sizeof(job->nodes[i].layers), "%d:%d", cur, chosen[i] - 1);
                    cur = chosen[i];
                }
            }
        }
        free(gh);
        return true;
    }
    if (!gh->readable) { free(gh); return true; }
    if (strcmp(job->mode, "tensor") == 0 && !job->tp_shares[0] &&
        all_mem && unequal_mem && total_mem > 0 &&
        gh->expert_count >= (uint32_t)job->n_nodes) {
        buf sb = {0};
        unsigned long long rem = gh->expert_count;
        for (int i = 0; i < job->n_nodes; i++) {
            unsigned long long cnt = 0;
            if (i == job->n_nodes - 1) {
                cnt = rem;
            } else {
                const double frac = (double)job->nodes[i].mem_total / (double)total_mem;
                cnt = (unsigned long long)(frac * (double)gh->expert_count + 0.5);
                if (cnt < 1) cnt = 1;
                if (cnt > rem - (unsigned long long)(job->n_nodes - 1 - i))
                    cnt = rem - (unsigned long long)(job->n_nodes - 1 - i);
            }
            if (i) buf_putc_write(&sb, ',');
            buf_printf(&sb, "%llu", cnt);
            rem -= cnt;
        }
        if (sb.ptr) snprintf(job->tp_shares, sizeof(job->tp_shares), "%s", sb.ptr);
        buf_free(&sb);
    }
    free(gh);
    return true;
}

static bool split_run_downloader_step(const char *step, const char *comp_file,
                                      bool *cancelled_out, char *err, size_t err_cap) {
    char comp_path[MAX_PATH_LEN] = "";
    if (comp_file && comp_file[0]) {
        path_join(comp_path, sizeof(comp_path), g_cfg.models_dir, comp_file);
        struct stat st;
        if (stat(comp_path, &st) == 0 && S_ISREG(st.st_mode) && !slice_present(comp_path) &&
            file_has_gguf(comp_path))
            return true;
    }
    if (!g_cfg.downloader[0]) {
        snprintf(err, err_cap, "This machine has no download program.");
        return false;
    }
    char hf_token[512] = "";
    const bool have_token = hf_token_read(hf_token, sizeof(hf_token));
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) {
        snprintf(err, err_cap, "Could not start downloading supporting files.");
        return false;
    }
    if (pid == 0) {
        setsid();
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        const int qin = open("/dev/null", O_RDONLY);
        if (qin >= 0) { dup2(qin, STDIN_FILENO); if (qin != STDIN_FILENO) close(qin); }
        const int qout = open("/dev/null", O_WRONLY);
        if (qout >= 0) {
            dup2(qout, STDOUT_FILENO);
            dup2(qout, STDERR_FILENO);
            if (qout != STDOUT_FILENO && qout != STDERR_FILENO) close(qout);
        }
        close_extra_fds();
        setenv("NO_COLOR", "1", 1);
        if (have_token) setenv("HF_TOKEN", hf_token, 1);
        char *args[] = { "/bin/sh", g_cfg.downloader, (char *)step, "--dir", g_cfg.models_dir, NULL };
        execv("/bin/sh", args);
        _exit(127);
    }
    bool child_paused = false;
    int status = 0;
    for (;;) {
        pthread_mutex_lock(&g_dl.mu);
        const bool is_cancel = g_dl.cancel;
        const bool is_pause = g_dl.paused;
        pthread_mutex_unlock(&g_dl.mu);
        if (is_cancel) {
            if (child_paused) { kill(-pid, SIGCONT); kill(pid, SIGCONT); }
            kill(-pid, SIGTERM);
            kill(pid, SIGTERM);
            const double until = now_sec() + 2.0;
            for (;;) {
                const pid_t w = waitpid(pid, &status, WNOHANG);
                if (w == pid || (w < 0 && errno != EINTR)) break;
                if (now_sec() >= until) {
                    kill(-pid, SIGKILL);
                    kill(pid, SIGKILL);
                    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
                    break;
                }
                usleep(50000);
            }
            if (cancelled_out) *cancelled_out = true;
            return false;
        }
        if (is_pause != child_paused) {
            const int sig = is_pause ? SIGSTOP : SIGCONT;
            kill(-pid, sig);
            kill(pid, sig);
            child_paused = is_pause;
        }
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        if (w < 0) {
            snprintf(err, err_cap, "Could not finish downloading supporting files.");
            return false;
        }
        usleep(50000);
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        snprintf(err, err_cap, "Could not download supporting files for this model.");
        return false;
    }
    if (comp_path[0]) {
        struct stat st;
        if (stat(comp_path, &st) != 0) {
            snprintf(err, err_cap, "Supporting files did not arrive on disk.");
            return false;
        }
    }
    return true;
}

static bool split_transfer_companion_to_peer(const split_node *pn, const char *comp_file,
                                             bool *cancelled_out, char *err, size_t err_cap) {
    char me[64] = "";
    if (!local_addr_for(pn->host, pn->port, me, sizeof(me))) snprintf(me, sizeof(me), "127.0.0.1");
    buf req = {0};
    buf_puts(&req, "{\"host\":");
    json_escape(&req, me);
    buf_printf(&req, ",\"port\":%d,\"file\":", g_cfg.port);
    json_escape(&req, comp_file);
    buf_puts(&req, ",\"fileOnly\":true}");
    int live_failures = 0;
    int backoff_ms = 500;
    for (;;) {
        for (;;) {
            pthread_mutex_lock(&g_dl.mu);
            const bool is_cancel = g_dl.cancel;
            const bool is_pause = g_dl.paused;
            pthread_mutex_unlock(&g_dl.mu);
            if (is_cancel) { buf_free(&req); if (cancelled_out) *cancelled_out = true; return false; }
            if (!is_pause) break;
            usleep(200000);
        }
        buf reply = {0};
        const int st = peer_post(pn->host, pn->port, "/models/pull", req.ptr, &reply);
        if (st == 200) { buf_free(&reply); buf_free(&req); return true; }
        if (st == 202) {
            buf_free(&reply);
            for (;;) {
                pthread_mutex_lock(&g_dl.mu);
                const bool is_cancel = g_dl.cancel;
                pthread_mutex_unlock(&g_dl.mu);
                if (is_cancel) {
                    buf reply_del = {0};
                    (void)peer_send("DELETE", pn->host, pn->port, "/models/pull", "", &reply_del);
                    buf_free(&reply_del);
                    buf_free(&req);
                    if (cancelled_out) *cancelled_out = true;
                    return false;
                }
                buf pr = {0};
                const int gst = peer_get_whole(pn->host, pn->port, "/models/pull", &pr, 65536);
                if (gst != 200 || !pr.ptr) {
                    buf_free(&pr);
                    if (!split_peer_alive(pn)) {
                        if (!split_wait_for_peer(pn)) { buf_free(&req); if (cancelled_out) *cancelled_out = true; return false; }
                        break;
                    }
                    usleep(200000);
                    continue;
                }
                const int active = json_top_bool(pr.ptr, "active");
                char pfile[256] = "", pstage[64] = "", perr[256] = "";
                json_top_field(pr.ptr, "file", pfile, sizeof(pfile));
                json_top_field(pr.ptr, "stage", pstage, sizeof(pstage));
                json_top_field(pr.ptr, "error", perr, sizeof(perr));
                buf_free(&pr);
                if (active == 1) { usleep(200000); continue; }
                if (strcmp(pfile, comp_file) == 0 && strcmp(pstage, "complete") == 0) {
                    buf_free(&req);
                    return true;
                }
                if (strcmp(pfile, comp_file) == 0 && strcmp(pstage, "failed") == 0) {
                    if (perr[0] && strstr(perr, "disk")) {
                        buf_free(&req);
                        snprintf(err, err_cap, "%s", perr);
                        return false;
                    }
                    live_failures++;
                    if (live_failures >= 5) {
                        buf_free(&req);
                        snprintf(err, err_cap, "%s", perr[0] ? perr : "Could not send supporting files to another Mac.");
                        return false;
                    }
                }
                break;
            }
            continue;
        }
        if (st >= 400 && st < 500 && st != 409) {
            char msg[256] = "";
            if (reply.ptr) json_field(reply.ptr, "message", msg, sizeof(msg));
            buf_free(&reply);
            buf_free(&req);
            snprintf(err, err_cap, "%s", msg[0] ? msg : "Could not send supporting files to another Mac.");
            return false;
        }
        buf_free(&reply);
        if (!split_peer_alive(pn)) {
            live_failures = 0;
            backoff_ms = 500;
            if (!split_wait_for_peer(pn)) { buf_free(&req); if (cancelled_out) *cancelled_out = true; return false; }
        } else {
            live_failures++;
            if (live_failures >= 5) {
                buf_free(&req);
                snprintf(err, err_cap, "%s could not save supporting files for this model.", pn->name);
                return false;
            }
            usleep((useconds_t)backoff_ms * 1000u);
            if (backoff_ms < 8000) backoff_ms *= 2;
        }
    }
}

typedef struct {
    unsigned long long off;
    unsigned long long end;
} split_cov_span;

static int split_cov_cmp(const void *a, const void *b) {
    const split_cov_span *sa = (const split_cov_span *)a;
    const split_cov_span *sb = (const split_cov_span *)b;
    if (sa->off != sb->off) return sa->off < sb->off ? -1 : 1;
    if (sa->end != sb->end) return sa->end < sb->end ? -1 : 1;
    return 0;
}

static bool split_ranges_cover_model(const split_job *job, const split_layout *lay) {
    size_t total = 0;
    for (int i = 0; i < job->n_nodes; i++) total += (size_t)(job->nodes[i].n_ranges > 0 ? job->nodes[i].n_ranges : 0);
    if (!total || !lay || !lay->joined_bytes) return false;
    split_cov_span *all = malloc(total * sizeof(*all));
    if (!all) return false;
    size_t n = 0;
    for (int i = 0; i < job->n_nodes; i++) {
        for (int r = 0; r < job->nodes[i].n_ranges; r++) {
            unsigned long long a = job->nodes[i].ranges[r].off;
            unsigned long long b = job->nodes[i].ranges[r].end;
            if (b > lay->joined_bytes) b = lay->joined_bytes;
            if (b > a) all[n++] = (split_cov_span){ a, b };
        }
    }
    if (!n) { free(all); return false; }
    qsort(all, n, sizeof(*all), split_cov_cmp);
    const unsigned long long gap_tol = lay->alignment > 4096 ? lay->alignment : 4096;
    unsigned long long cov = 0;
    for (size_t i = 0; i < n; i++) {
        if (all[i].off > cov + gap_tol) { free(all); return false; }
        if (all[i].end > cov) cov = all[i].end;
    }
    free(all);
    return cov + gap_tol >= lay->joined_bytes;
}

static void *split_download_worker(void *arg) {
    split_job *job = (split_job *)arg;
    split_layout lay;
    memset(&lay, 0, sizeof(lay));
    char err[512] = "";
    bool ok = false;
    bool cancelled = false;
    bool state_saved = false;
    bool local_created = false;
    bool peer_prepped[SPLIT_PEERS_MAX];
    memset(peer_prepped, 0, sizeof(peer_prepped));
    bool *done_bits = NULL;
    int total_blocks = 0;
    bool staging_active = false;
    unsigned long long staging_start = 0, staging_end = 0;
    slice_manifest *m = calloc(1, sizeof(*m));
    char dest[MAX_PATH_LEN];
    snprintf(dest, sizeof(dest), "%s/%s", g_cfg.models_dir, job->target.output);
    int out_fd = -1;
    char comp_files[2][512];
    bool comp_existed[2] = { false, false };
    int n_comp_files = 0;
    memset(comp_files, 0, sizeof(comp_files));

    pthread_mutex_lock(&g_dl.mu);
    snprintf(g_dl.stage, sizeof(g_dl.stage), "checking model details");
    pthread_mutex_unlock(&g_dl.mu);

    struct stat existing_st;
    if (stat(dest, &existing_st) == 0 && !slice_present(dest)) {
        snprintf(err, sizeof(err), "This Mac already holds the full copy of this model.");
        goto finish;
    }

    if (!m || !split_gguf_preflight(&job->target, &lay, true, err, sizeof(err))) {
        pthread_mutex_lock(&g_dl.mu);
        if (g_dl.cancel) cancelled = true;
        pthread_mutex_unlock(&g_dl.mu);
        goto finish;
    }
    if (!split_verify_all_headers_block0(&job->target, &lay, true, err, sizeof(err))) {
        pthread_mutex_lock(&g_dl.mu);
        if (g_dl.cancel) cancelled = true;
        pthread_mutex_unlock(&g_dl.mu);
        goto finish;
    }

    for (int i = 0; i < job->target.n_arts; i++) total_blocks += job->target.arts[i].n_blocks;
    done_bits = calloc((size_t)(total_blocks > 0 ? total_blocks : 1), sizeof(bool));
    if (!done_bits) { snprintf(err, sizeof(err), "Out of memory."); goto finish; }

    if (!model_mutation_lock(dest)) {
        snprintf(err, sizeof(err), "Another operation is already using this model.");
        goto finish;
    }
    if (stat(dest, &existing_st) == 0 && !slice_present(dest)) {
        model_mutation_unlock();
        snprintf(err, sizeof(err), "This Mac already holds the full copy of this model.");
        goto finish;
    }
    const bool loaded_local = slice_load(dest, m);
    local_created = !loaded_local;
    if (loaded_local) {
        if (m->size != lay.joined_bytes || strcmp(m->identity, lay.identity) != 0) {
            if (slice_in_use(dest)) {
                model_mutation_unlock();
                snprintf(err, sizeof(err), "A different copy of this model is currently running.");
                goto finish;
            }
            slice_remove_whole(dest);
            memset(m, 0, sizeof(*m));
            local_created = true;
        }
    }
    snprintf(m->model, sizeof(m->model), "%s", job->target.output);
    snprintf(m->identity, sizeof(m->identity), "%s", lay.identity);
    m->size = lay.joined_bytes;
    if (local_created && !slice_save(dest, m)) {
        model_mutation_unlock();
        snprintf(err, sizeof(err), "Could not save download progress to disk.");
        goto finish;
    }
    out_fd = open(dest, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0 || ftruncate(out_fd, (off_t)lay.joined_bytes) != 0 ||
        !split_write_all_at(out_fd, lay.header, lay.header_len, 0)) {
        if (out_fd >= 0) { close(out_fd); out_fd = -1; }
        if (local_created) { slice_remove_whole(dest); local_created = false; }
        model_mutation_unlock();
        snprintf(err, sizeof(err), "Could not write the model to disk.");
        goto finish;
    }
    bool hdr_saved = true;
    if (!slice_range_covered(m, 0, lay.header_len)) {
        if (m->count >= SLICE_RANGES_MAX) hdr_saved = false;
        else m->r[m->count++] = (slice_range){0, lay.header_len, "header", (long long)time(NULL)};
    }
    if (hdr_saved) hdr_saved = slice_save(dest, m);
    if (!hdr_saved && local_created) {
        close(out_fd);
        out_fd = -1;
        slice_remove_whole(dest);
        local_created = false;
    }
    model_mutation_unlock();
    if (!hdr_saved) {
        snprintf(err, sizeof(err), "Could not save download progress to disk.");
        goto finish;
    }
    if (!split_fill_default_shares(job, dest, err, sizeof(err))) goto finish;

    for (int i = 0; i < job->n_nodes; i++) {
        buf pl_json = {0};
        split_build_placement(job, i, &pl_json);
        if (job->nodes[i].self) {
            placement pl;
            placement_read(pl_json.ptr, &pl);
            job->nodes[i].ranges = calloc(SLICE_RANGES_MAX, sizeof(slice_range));
            if (!job->nodes[i].ranges) { buf_free(&pl_json); snprintf(err, sizeof(err), "Out of memory."); goto finish; }
            char swhy[256] = "";
            job->nodes[i].n_ranges = slice_placement_spans(job->target.id, dest, &pl, job->nodes[i].ranges,
                                                           SLICE_RANGES_MAX, swhy, sizeof(swhy));
            if (job->nodes[i].n_ranges <= 0) {
                buf_free(&pl_json);
                snprintf(err, sizeof(err), "%s", swhy[0] ? swhy : "Could not plan parts for this Mac.");
                goto finish;
            }
        } else {
            char me[64] = "";
            if (!local_addr_for(job->nodes[i].host, job->nodes[i].port, me, sizeof(me)))
                snprintf(me, sizeof(me), "127.0.0.1");
            buf req = {0};
            buf_puts(&req, "{\"file\":");
            json_escape(&req, job->target.output);
            buf_puts(&req, ",\"id\":");
            json_escape(&req, job->target.id);
            buf_puts(&req, ",\"host\":");
            json_escape(&req, me);
            buf_printf(&req, ",\"port\":%d,\"fileBytes\":%llu,\"headerBytes\":%zu,\"identity\":",
                       g_cfg.port, lay.joined_bytes, lay.header_len);
            json_escape(&req, lay.identity);
            buf_puts(&req, ",\"slice\":");
            json_escape(&req, pl_json.ptr);
            buf_putc_write(&req, '}');
            buf reply = {0};
            const int st = split_peer_post_long(job->nodes[i].host, job->nodes[i].port, "/models/split/spans", req.ptr, &reply, 60);
            buf_free(&req);
            if (st == -4) {
                buf_free(&reply);
                buf_free(&pl_json);
                cancelled = true;
                goto finish;
            }
            if (st != 200) {
                char msg[256] = "";
                if (reply.ptr) json_field(reply.ptr, "message", msg, sizeof(msg));
                if (msg[0] && strncmp(msg, "This Mac", 8) == 0)
                    snprintf(err, sizeof(err), "%s%s", job->nodes[i].name, msg + 8);
                else
                    snprintf(err, sizeof(err), "%s", msg[0] ? msg : "A participating Mac could not plan its part.");
                buf_free(&reply);
                buf_free(&pl_json);
                goto finish;
            }
            jv *doc = jv_parse(reply.ptr);
            buf_free(&reply);
            const jv *rarr = jv_get(doc, "ranges");
            if (!doc || !jv_is_arr(rarr) || jv_len(rarr) <= 0) {
                jv_free(doc);
                buf_free(&pl_json);
                snprintf(err, sizeof(err), "Could not plan the download for %s.", job->nodes[i].name);
                goto finish;
            }
            const int nr = jv_len(rarr) < SLICE_RANGES_MAX ? jv_len(rarr) : SLICE_RANGES_MAX;
            job->nodes[i].ranges = calloc((size_t)nr, sizeof(slice_range));
            if (!job->nodes[i].ranges) {
                jv_free(doc);
                buf_free(&pl_json);
                snprintf(err, sizeof(err), "Out of memory.");
                goto finish;
            }
            for (int r = 0; r < nr; r++) {
                const jv *item = jv_at(rarr, r);
                job->nodes[i].ranges[r].off = (unsigned long long)jv_num(jv_at(item, 0), 0);
                job->nodes[i].ranges[r].end = (unsigned long long)jv_num(jv_at(item, 1), 0);
                snprintf(job->nodes[i].ranges[r].label, sizeof(job->nodes[i].ranges[r].label), "%s",
                         jv_len(item) > 2 ? jv_s(jv_at(item, 2)) : "split");
            }
            job->nodes[i].n_ranges = nr;
            const jv *marr = jv_get(doc, "missing");
            if (jv_is_arr(marr)) {
                const int nm = jv_len(marr) < SLICE_RANGES_MAX ? jv_len(marr) : SLICE_RANGES_MAX;
                if (nm > 0) {
                    job->nodes[i].missing = calloc((size_t)nm, sizeof(slice_range));
                    if (!job->nodes[i].missing) {
                        jv_free(doc);
                        buf_free(&pl_json);
                        snprintf(err, sizeof(err), "Out of memory.");
                        goto finish;
                    }
                    int mn = 0;
                    for (int r = 0; r < nm; r++) {
                        const jv *item = jv_at(marr, r);
                        const unsigned long long mo = (unsigned long long)jv_num(jv_at(item, 0), 0);
                        const unsigned long long me2 = (unsigned long long)jv_num(jv_at(item, 1), 0);
                        if (me2 > mo) {
                            job->nodes[i].missing[mn].off = mo;
                            job->nodes[i].missing[mn].end = me2;
                            mn++;
                        }
                    }
                    job->nodes[i].n_missing = mn;
                }
            } else if ((unsigned long long)jv_num(jv_get(doc, "missingBytes"), 0) > 0) {
                job->nodes[i].missing = calloc((size_t)nr, sizeof(slice_range));
                if (job->nodes[i].missing) {
                    memcpy(job->nodes[i].missing, job->nodes[i].ranges, (size_t)nr * sizeof(slice_range));
                    job->nodes[i].n_missing = nr;
                }
            }
            if (jv_is_true(jv_get(doc, "created"))) peer_prepped[i] = true;
            jv_free(doc);
        }
        buf_free(&pl_json);
    }

    if (!split_ranges_cover_model(job, &lay)) {
        snprintf(err, sizeof(err), "The planned parts do not cover the full model.");
        goto finish;
    }

    {
        bool synthetic = false;
        const unsigned long long free_b = split_disk_free_here(&synthetic);
        const unsigned long long floor_b = split_disk_floor_here(synthetic);
        unsigned long long self_miss = 0;
        if (job->self_idx >= 0) {
            split_node *sn = &job->nodes[job->self_idx];
            sn->missing = calloc(SLICE_RANGES_MAX, sizeof(slice_range));
            if (!sn->missing) { snprintf(err, sizeof(err), "Out of memory."); goto finish; }
            sn->n_missing = split_collect_missing_ranges(m, sn->ranges, sn->n_ranges,
                                                         sn->missing, SLICE_RANGES_MAX, &self_miss);
        }
        if (self_miss + job->target.block_bytes + floor_b > free_b) {
            snprintf(err, sizeof(err), "This Mac does not have enough free disk space for this model.");
            goto finish;
        }
    }

    char placement_key[65] = "";
    split_placement_key(job, placement_key);
    split_state_load_done(job->target.output, lay.identity, placement_key, done_bits, total_blocks);
    {
        int chk = 0;
        for (int ai = 0; ai < job->target.n_arts; ai++) {
            const split_artifact *art = &job->target.arts[ai];
            const split_shard_layout *sl = &lay.shards[ai];
            for (int bi = 0; bi < art->n_blocks; bi++, chk++) {
                if (!done_bits[chk]) continue;
                const unsigned long long b_start = (unsigned long long)bi * job->target.block_bytes;
                unsigned long long b_end = b_start + job->target.block_bytes;
                if (b_end > art->bytes) b_end = art->bytes;
                const unsigned long long pay_s = b_start > sl->data_start ? b_start : sl->data_start;
                if (b_end <= pay_s) continue;
                const unsigned long long dst_start = sl->dst_off + (pay_s - sl->data_start);
                unsigned long long dst_end = sl->dst_off + (b_end - sl->data_start);
                if (bi + 1 == art->n_blocks && sl->aligned_end > dst_end) dst_end = sl->aligned_end;
                for (int ni = 0; ni < job->n_nodes; ni++) {
                    if (split_ranges_overlap(job->nodes[ni].missing, job->nodes[ni].n_missing, dst_start, dst_end)) {
                        done_bits[chk] = false;
                        break;
                    }
                }
            }
        }
    }
    unsigned long long bytes_total = 0, bytes_done = 0;
    int flat = 0;
    for (int ai = 0; ai < job->target.n_arts; ai++) {
        for (int bi = 0; bi < job->target.arts[ai].n_blocks; bi++, flat++) {
            const unsigned long long b_start = (unsigned long long)bi * job->target.block_bytes;
            unsigned long long b_end = b_start + job->target.block_bytes;
            if (b_end > job->target.arts[ai].bytes) b_end = job->target.arts[ai].bytes;
            bytes_total += b_end - b_start;
            if (done_bits[flat]) bytes_done += b_end - b_start;
        }
    }
    pthread_mutex_lock(&g_dl.mu);
    g_dl.split_total = (long long)bytes_total;
    g_dl.split_have = (long long)bytes_done;
    g_dl.have_percent = true;
    g_dl.percent = bytes_total ? (int)((bytes_done * 100) / bytes_total) : 0;
    pthread_mutex_unlock(&g_dl.mu);
    split_state_save(job, &lay, placement_key, done_bits, total_blocks, bytes_done, bytes_total);
    state_saved = true;

    flat = 0;
    for (int ai = 0; ai < job->target.n_arts; ai++) {
        const split_artifact *art = &job->target.arts[ai];
        const split_shard_layout *sl = &lay.shards[ai];
        for (int bi = 0; bi < art->n_blocks; bi++, flat++) {
            if (done_bits[flat]) continue;
            for (;;) {
                pthread_mutex_lock(&g_dl.mu);
                const bool is_cancel = g_dl.cancel;
                const bool is_pause = g_dl.paused;
                pthread_mutex_unlock(&g_dl.mu);
                if (is_cancel) { cancelled = true; goto finish; }
                if (!is_pause) break;
                usleep(200000);
            }
            const unsigned long long b_start = (unsigned long long)bi * job->target.block_bytes;
            unsigned long long b_end = b_start + job->target.block_bytes;
            if (b_end > art->bytes) b_end = art->bytes;
            const unsigned long long pay_s = b_start > sl->data_start ? b_start : sl->data_start;
            const bool has_payload = b_end > pay_s;
            const unsigned long long dst_start = has_payload ? sl->dst_off + (pay_s - sl->data_start) : 0;
            unsigned long long dst_end = has_payload ? sl->dst_off + (b_end - sl->data_start) : 0;
            if (has_payload && bi + 1 == art->n_blocks && sl->aligned_end > dst_end)
                dst_end = sl->aligned_end;

            bool any_need = false;
            if (has_payload) {
                for (int ni = 0; ni < job->n_nodes; ni++) {
                    if (split_ranges_overlap(job->nodes[ni].ranges, job->nodes[ni].n_ranges, dst_start, dst_end)) {
                        any_need = true;
                        break;
                    }
                }
            }
            if (!any_need) {
                done_bits[flat] = true;
                bytes_done += b_end - b_start;
                continue;
            }
            for (int ni = 0; ni < job->n_nodes; ni++) {
                if (job->nodes[ni].self || !has_payload) continue;
                if (!split_ranges_overlap(job->nodes[ni].ranges, job->nodes[ni].n_ranges, dst_start, dst_end)) continue;
                if (!split_wait_for_peer(&job->nodes[ni])) { cancelled = true; goto finish; }
            }
            pthread_mutex_lock(&g_dl.mu);
            snprintf(g_dl.stage, sizeof(g_dl.stage), "downloading part %d of %d", flat + 1, total_blocks);
            pthread_mutex_unlock(&g_dl.mu);

            unsigned char *blk = NULL;
            size_t blk_len = 0;
            if (!split_fetch_and_verify_block(&job->target, &lay, ai, bi, true, &blk, &blk_len, err, sizeof(err))) {
                pthread_mutex_lock(&g_dl.mu);
                if (g_dl.cancel) cancelled = true;
                pthread_mutex_unlock(&g_dl.mu);
                goto finish;
            }

            if (has_payload) {
                const size_t skip = (size_t)(pay_s - b_start);
                const size_t plen = blk_len - skip;
                const unsigned long long write_off = sl->dst_off + (pay_s - sl->data_start);
                if (!split_write_all_at(out_fd, blk + skip, plen, write_off)) {
                    free(blk);
                    snprintf(err, sizeof(err), "Failed writing downloaded data to disk.");
                    goto finish;
                }
                if (dst_end > write_off + plen) {
                    const size_t zlen = (size_t)(dst_end - (write_off + plen));
                    unsigned char *z = calloc(1, zlen);
                    if (z) { (void)split_write_all_at(out_fd, z, zlen, write_off + plen); free(z); }
                }
                if (!model_mutation_lock(dest)) {
                    free(blk);
                    snprintf(err, sizeof(err), "Could not update download progress for this model.");
                    goto finish;
                }
                bool stage_ok = false;
                if (m->count < SLICE_RANGES_MAX) {
                    m->r[m->count++] = (slice_range){dst_start, dst_end, "staging", (long long)time(NULL)};
                    stage_ok = slice_save(dest, m);
                }
                model_mutation_unlock();
                if (!stage_ok) {
                    free(blk);
                    snprintf(err, sizeof(err), "Could not save download progress to disk.");
                    goto finish;
                }
                staging_active = true;
                staging_start = dst_start;
                staging_end = dst_end;
            }
            free(blk);

            if (has_payload) {
                for (int ni = 0; ni < job->n_nodes; ni++) {
                    if (job->nodes[ni].self) continue;
                    const split_node *pn = &job->nodes[ni];
                    if (!split_ranges_overlap(pn->ranges, pn->n_ranges, dst_start, dst_end)) continue;
                    char me[64] = "";
                    if (!local_addr_for(pn->host, pn->port, me, sizeof(me))) snprintf(me, sizeof(me), "127.0.0.1");
                    buf req = {0};
                    buf_puts(&req, "{\"file\":");
                    json_escape(&req, job->target.output);
                    buf_puts(&req, ",\"id\":");
                    json_escape(&req, job->target.id);
                    buf_puts(&req, ",\"host\":");
                    json_escape(&req, me);
                    buf_printf(&req, ",\"port\":%d,\"fileBytes\":%llu,\"identity\":", g_cfg.port, lay.joined_bytes);
                    json_escape(&req, lay.identity);
                    buf_puts(&req, ",\"ranges\":[");
                    bool first_r = true;
                    for (int r = 0; r < pn->n_ranges; r++) {
                        unsigned long long lo = pn->ranges[r].off > dst_start ? pn->ranges[r].off : dst_start;
                        unsigned long long hi = pn->ranges[r].end < dst_end ? pn->ranges[r].end : dst_end;
                        if (hi <= lo) continue;
                        if (!first_r) buf_putc_write(&req, ',');
                        first_r = false;
                        buf_printf(&req, "[%llu,%llu,", lo, hi);
                        json_escape(&req, pn->ranges[r].label);
                        buf_putc_write(&req, ']');
                    }
                    buf_puts(&req, "]}");
                    int live_failures = 0;
                    int backoff_ms = 500;
                    for (;;) {
                        for (;;) {
                            pthread_mutex_lock(&g_dl.mu);
                            const bool is_cancel = g_dl.cancel;
                            const bool is_pause = g_dl.paused;
                            pthread_mutex_unlock(&g_dl.mu);
                            if (is_cancel) { buf_free(&req); cancelled = true; goto finish; }
                            if (!is_pause) break;
                            usleep(200000);
                        }
                        buf reply = {0};
                        const int st = split_peer_post_long(pn->host, pn->port, "/models/split/fetch", req.ptr, &reply, 600);
                        if (st == -4) { buf_free(&reply); buf_free(&req); cancelled = true; goto finish; }
                        if (st == 200) { buf_free(&reply); break; }
                        if (st >= 400 && st < 500 && st != 409) {
                            char msg[256] = "";
                            if (reply.ptr) json_field(reply.ptr, "message", msg, sizeof(msg));
                            buf_free(&reply);
                            buf_free(&req);
                            snprintf(err, sizeof(err), "%s", msg[0] ? msg : "Could not send a model part to another Mac.");
                            goto finish;
                        }
                        buf_free(&reply);
                        if (!split_peer_alive(pn)) {
                            live_failures = 0;
                            backoff_ms = 500;
                            if (!split_wait_for_peer(pn)) { buf_free(&req); cancelled = true; goto finish; }
                        } else {
                            live_failures++;
                            if (live_failures >= 5) {
                                buf_free(&req);
                                snprintf(err, sizeof(err), "%s could not save its part of the model.", pn->name);
                                goto finish;
                            }
                            usleep((useconds_t)backoff_ms * 1000u);
                            if (backoff_ms < 10000) backoff_ms *= 2;
                        }
                    }
                    buf_free(&req);
                }
                bool punched = false;
                bool punch_cancelled = false;
                for (int attempt = 0; attempt < 3 && !punched && !punch_cancelled; attempt++) {
                    if (attempt > 0) usleep(200000);
                    if (job->self_idx >= 0) {
                        const split_node *sn = &job->nodes[job->self_idx];
                        punched = split_punch_unowned(dest, m, sn->ranges, sn->n_ranges, dst_start, dst_end,
                                                      &punch_cancelled);
                    } else {
                        punched = split_punch_unowned(dest, m, NULL, 0, dst_start, dst_end, &punch_cancelled);
                    }
                }
                if (punch_cancelled) { cancelled = true; goto finish; }
                if (!punched) {
                    snprintf(err, sizeof(err), "Could not free temporary space while downloading this model.");
                    goto finish;
                }
                staging_active = false;
            }
            done_bits[flat] = true;
            bytes_done += b_end - b_start;
            split_state_save(job, &lay, placement_key, done_bits, total_blocks, bytes_done, bytes_total);
            pthread_mutex_lock(&g_dl.mu);
            g_dl.split_have = (long long)bytes_done;
            g_dl.percent = bytes_total ? (int)((bytes_done * 100) / bytes_total) : 100;
            pthread_mutex_unlock(&g_dl.mu);
        }
    }

    {
        char chain[3][128];
        const int chain_count = download_chain(job->target.id, chain);
        if (chain_count > 1) {
            int ccount = 0;
            const catalog_item *citems = catalog_lock(&ccount);
            for (int s = 1; s < chain_count && s - 1 < 2; s++) {
                const catalog_item *ci = catalog_find(citems, ccount, chain[s]);
                if (ci && ci->model[0]) {
                    snprintf(comp_files[s - 1], sizeof(comp_files[s - 1]), "%s", ci->model);
                    char cp[MAX_PATH_LEN];
                    struct stat cst;
                    path_join(cp, sizeof(cp), g_cfg.models_dir, ci->model);
                    comp_existed[s - 1] = stat(cp, &cst) == 0;
                }
            }
            n_comp_files = (chain_count - 1) < 2 ? (chain_count - 1) : 2;
            catalog_unlock();
            for (int s = 1; s < chain_count; s++) {
                for (;;) {
                    pthread_mutex_lock(&g_dl.mu);
                    const bool is_cancel = g_dl.cancel;
                    const bool is_pause = g_dl.paused;
                    pthread_mutex_unlock(&g_dl.mu);
                    if (is_cancel) { cancelled = true; goto finish; }
                    if (!is_pause) break;
                    usleep(200000);
                }
                pthread_mutex_lock(&g_dl.mu);
                snprintf(g_dl.stage, sizeof(g_dl.stage), "downloading supporting files");
                pthread_mutex_unlock(&g_dl.mu);
                const char *cf = (s - 1 < 2) ? comp_files[s - 1] : "";
                if (!split_run_downloader_step(chain[s], cf, &cancelled, err, sizeof(err))) goto finish;
            }
            for (int k = 0; k < n_comp_files; k++) {
                if (!comp_files[k][0]) continue;
                pthread_mutex_lock(&g_dl.mu);
                snprintf(g_dl.stage, sizeof(g_dl.stage), "sending supporting files");
                pthread_mutex_unlock(&g_dl.mu);
                for (int ni = 0; ni < job->n_nodes; ni++) {
                    if (job->nodes[ni].self) continue;
                    if (!split_transfer_companion_to_peer(&job->nodes[ni], comp_files[k], &cancelled, err, sizeof(err)))
                        goto finish;
                }
            }
        }
    }

    char split_old_vision[256] = "", split_old_support[256] = "";
    if (job->self_idx >= 0) {
        if (!split_register_model(job->target.id, dest, split_old_vision, sizeof(split_old_vision),
                                  split_old_support, sizeof(split_old_support))) {
            snprintf(err, sizeof(err), "Could not add this model to the library.");
            goto finish;
        }
    } else {
        if (out_fd >= 0) { close(out_fd); out_fd = -1; }
        if (slice_present(dest) && !slice_in_use(dest) && model_mutation_lock(dest)) {
            if (!slice_in_use(dest)) { slice_remove_whole(dest); split_pending_clear(dest); }
            model_mutation_unlock();
        }
    }
    for (int ni = 0; ni < job->n_nodes; ni++) {
        if (job->nodes[ni].self) continue;
        const split_node *pn = &job->nodes[ni];
        buf req = {0};
        buf_puts(&req, "{\"file\":");
        json_escape(&req, job->target.output);
        buf_puts(&req, ",\"id\":");
        json_escape(&req, job->target.id);
        buf_putc_write(&req, '}');
        int live_failures = 0;
        int backoff_ms = 500;
        for (;;) {
            for (;;) {
                pthread_mutex_lock(&g_dl.mu);
                const bool is_cancel = g_dl.cancel;
                const bool is_pause = g_dl.paused;
                pthread_mutex_unlock(&g_dl.mu);
                if (is_cancel) { buf_free(&req); cancelled = true; goto finish; }
                if (!is_pause) break;
                usleep(200000);
            }
            buf reply = {0};
            const int st = peer_post(pn->host, pn->port, "/models/split/finish", req.ptr, &reply);
            if (st == 200) {
                const bool reg_ok = !reply.ptr || json_top_bool(reply.ptr, "registered") != 0;
                buf_free(&reply);
                if (reg_ok) break;
                buf_free(&req);
                snprintf(err, sizeof(err), "%s could not finish adding this model to its library.", pn->name);
                goto finish;
            }
            if (st >= 400 && st < 500 && st != 409) {
                char msg[256] = "";
                if (reply.ptr) json_field(reply.ptr, "message", msg, sizeof(msg));
                buf_free(&reply);
                buf_free(&req);
                snprintf(err, sizeof(err), "%s", msg[0] ? msg : "A participating Mac could not finish adding this model.");
                goto finish;
            }
            buf_free(&reply);
            if (!split_peer_alive(pn)) {
                live_failures = 0;
                backoff_ms = 500;
                if (!split_wait_for_peer(pn)) { buf_free(&req); cancelled = true; goto finish; }
            } else {
                live_failures++;
                if (live_failures >= 5) {
                    buf_free(&req);
                    snprintf(err, sizeof(err), "%s could not finish adding this model to its library.", pn->name);
                    goto finish;
                }
                usleep((useconds_t)backoff_ms * 1000u);
                if (backoff_ms < 8000) backoff_ms *= 2;
            }
        }
        buf_free(&req);
    }
    split_pending_clear(dest);
    {
        char spath[MAX_PATH_LEN];
        split_state_path(job->target.output, spath, sizeof(spath));
        unlink(spath);
    }
    if (job->replace_after_file[0] || job->replace_cleanup_companions) {
        char dwhy[256] = "";
        if (job->replace_after_file[0]) {
            if (replaced_file_delete_local(job->replace_after_file, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(job->replace_after_file, job->target.id);
        }
        if (split_old_vision[0]) {
            if (replaced_file_delete_local(split_old_vision, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(split_old_vision, job->target.id);
        } else if (job->self_idx < 0) {
            char rv[8][256];
            const int nrv = package_replaces_for(job->target.id, "vision", rv, 8);
            for (int r = 0; r < nrv; r++)
                replaced_file_cleanup_peers_for(rv[r], job->target.id);
        }
        if (split_old_support[0]) {
            if (replaced_file_delete_local(split_old_support, NULL, dwhy, sizeof(dwhy)) != 409)
                replaced_file_cleanup_peers_for(split_old_support, job->target.id);
        } else if (job->self_idx < 0) {
            char rs[8][256];
            const int nrs = package_replaces_for(job->target.id, "support", rs, 8);
            for (int r = 0; r < nrs; r++)
                replaced_file_cleanup_peers_for(rs[r], job->target.id);
        }
    }
    ok = true;

finish:
    if (out_fd >= 0) { close(out_fd); out_fd = -1; }
    if (job->self_idx < 0) {
        for (int k = 0; k < n_comp_files; k++) {
            if (comp_files[k][0] && !comp_existed[k]) {
                char cp[MAX_PATH_LEN];
                path_join(cp, sizeof(cp), g_cfg.models_dir, comp_files[k]);
                unlink(cp);
            }
        }
    }
    if (staging_active && m && slice_present(dest)) {
        if (job->self_idx >= 0) {
            const split_node *sn = &job->nodes[job->self_idx];
            (void)split_punch_unowned(dest, m, sn->ranges, sn->n_ranges, staging_start, staging_end, NULL);
        } else {
            (void)split_punch_unowned(dest, m, NULL, 0, staging_start, staging_end, NULL);
        }
        staging_active = false;
    }
    if (!ok && !state_saved) {
        if (local_created && slice_present(dest) && !slice_in_use(dest) && model_mutation_lock(dest)) {
            if (!slice_in_use(dest)) { slice_remove_whole(dest); split_pending_clear(dest); }
            model_mutation_unlock();
        }
        if (lay.identity[0]) {
            buf target_q = {0};
            buf_puts(&target_q, "/models/slices?model=");
            url_escape_name(&target_q, job->target.output);
            buf_puts(&target_q, "&identity=");
            url_escape_name(&target_q, lay.identity);
            for (int ni = 0; ni < job->n_nodes; ni++) {
                if (job->nodes[ni].self || !peer_prepped[ni]) continue;
                buf reply = {0};
                (void)peer_send("DELETE", job->nodes[ni].host, job->nodes[ni].port, target_q.ptr, "", &reply);
                buf_free(&reply);
            }
            buf_free(&target_q);
        }
    }
    pthread_mutex_lock(&g_dl.mu);
    g_dl.active = false;
    g_dl.paused = false;
    g_dl.cancel = false;
    g_dl.waiting_for[0] = '\0';
    if (ok) {
        snprintf(g_dl.state, sizeof(g_dl.state), "complete");
        g_dl.percent = 100;
        g_dl.have_percent = true;
        g_dl.registered = job->self_idx >= 0;
        g_dl.exit_code = 0;
        g_dl.stage[0] = '\0';
        g_dl.error[0] = '\0';
    } else if (cancelled) {
        snprintf(g_dl.state, sizeof(g_dl.state), "idle");
        g_dl.split = false;
        g_dl.split_summary[0] = '\0';
        g_dl.split_have = 0;
        g_dl.split_total = 0;
        g_dl.exit_code = 0;
        g_dl.stage[0] = '\0';
        g_dl.error[0] = '\0';
    } else {
        snprintf(g_dl.state, sizeof(g_dl.state), "failed");
        g_dl.split = false;
        g_dl.split_summary[0] = '\0';
        g_dl.split_have = 0;
        g_dl.split_total = 0;
        g_dl.exit_code = 1;
        snprintf(g_dl.error, sizeof(g_dl.error), "%s", err[0] ? err : "The download could not finish.");
    }
    g_dl.started_at = g_dl.started_at > 0 ? now_sec() - g_dl.started_at : 0;
    pthread_mutex_unlock(&g_dl.mu);
    free(done_bits);
    free(m);
    split_layout_free(&lay);
    split_job_free(job);
    fire_queue();
    return NULL;
}

static bool split_member_allowed(const char (*members)[64], int n_members, const char *node_id) {
    if (n_members <= 0) return true;
    for (int i = 0; i < n_members; i++) {
        if (strcmp(members[i], node_id) == 0) return true;
    }
    return false;
}

static unsigned long long split_whole_need_bytes(const char *id, const split_target *t) {
    const package_meta *meta = package_for(id);
    if (meta && meta->file_gib > 0.0) {
        unsigned long long need = (unsigned long long)((meta->file_gib + meta->join_gib) * 1073741824.0);
        int count = 0;
        const catalog_item *items = catalog_lock(&count);
        const catalog_item *comp = meta->companion[0] ? catalog_find(items, count, meta->companion) : NULL;
        const catalog_item *supp = meta->support[0] ? catalog_find(items, count, meta->support) : NULL;
        const catalog_item *beside[] = { comp, supp };
        for (int p = 0; p < 2; p++) {
            if (!beside[p] || !beside[p]->model[0]) continue;
            char extra[MAX_PATH_LEN];
            path_join(extra, sizeof(extra), g_cfg.models_dir, beside[p]->model);
            struct stat st;
            if (stat(extra, &st) != 0) need += (unsigned long long)human_bytes(beside[p]->size);
        }
        catalog_unlock();
        return need;
    }
    if (!t || t->n_arts <= 0) return 0;
    unsigned long long sum = 0, max_art = 0;
    for (int i = 0; i < t->n_arts; i++) {
        sum += t->arts[i].bytes;
        if (t->arts[i].bytes > max_art) max_art = t->arts[i].bytes;
    }
    return t->n_arts > 1 ? (sum + max_art) : sum;
}

bool split_target_can_split(const char *id, unsigned long long *whole_need_out) {
    split_target target;
    bool complete = false;
    if (!split_manifest_load(id, false, &target, &complete)) {
        if (whole_need_out) *whole_need_out = 0;
        return false;
    }
    if (whole_need_out) *whole_need_out = split_whole_need_bytes(id, &target);
    const bool ok = complete && (target.n_arts == 1 || target.joined_bytes > 0);
    split_target_free(&target);
    return ok;
}

static bool split_has_local_download_files(const split_target *t) {
    if (!t || !t->output[0]) return false;
    char p[MAX_PATH_LEN];
    struct stat st;
    snprintf(p, sizeof(p), "%s/%s", g_cfg.models_dir, t->output);
    if (stat(p, &st) == 0 && !slice_present(p)) return true;
    static const char *const exts[] = { ".part", ".part1", ".part2", ".partial", ".assembling", NULL };
    for (int i = 0; exts[i]; i++) {
        snprintf(p, sizeof(p), "%s/%s%s", g_cfg.models_dir, t->output, exts[i]);
        if (stat(p, &st) == 0) return true;
    }
    for (int i = 0; i < t->n_arts; i++) {
        const char *bn = base_name(t->arts[i].remote);
        snprintf(p, sizeof(p), "%s/%s", g_cfg.models_dir, bn);
        if (stat(p, &st) == 0 && !slice_present(p)) return true;
        snprintf(p, sizeof(p), "%s/%s.part", g_cfg.models_dir, bn);
        if (stat(p, &st) == 0) return true;
    }
    return false;
}

static void split_forward_fields(buf *fwd, const char *id, bool override, bool force_split,
                                 const char *mode, const char *tp_shares, const char *shares_json,
                                 const char (*members)[64], int n_members,
                                 const char *replace_mode, const char *replace_file) {
    buf_puts(fwd, "{\"id\":");
    json_escape(fwd, id);
    if (override) buf_puts(fwd, ",\"allowDuringInference\":true");
    buf_puts(fwd, ",\"delegated\":true");
    if (force_split) buf_puts(fwd, ",\"forceSplit\":true");
    if (mode && mode[0]) {
        buf_puts(fwd, ",\"mode\":");
        json_escape(fwd, mode);
    }
    if (tp_shares && tp_shares[0]) {
        buf_puts(fwd, ",\"tpShares\":");
        json_escape(fwd, tp_shares);
    }
    if (shares_json && shares_json[0]) {
        buf_puts(fwd, ",\"shares\":");
        buf_puts(fwd, shares_json);
    }
    if (replace_mode && strcmp(replace_mode, "after") == 0) {
        buf_puts(fwd, ",\"replaceOld\":\"after\"");
        if (replace_file && replace_file[0]) {
            buf_puts(fwd, ",\"oldFile\":");
            json_escape(fwd, replace_file);
        }
    }
    if (n_members > 0) {
        buf_puts(fwd, ",\"members\":[");
        for (int k = 0; k < n_members; k++) {
            if (k) buf_putc_write(fwd, ',');
            json_escape(fwd, members[k]);
        }
        buf_putc_write(fwd, ']');
    }
    buf_putc_write(fwd, '}');
}

static unsigned long long split_base_bytes(const char *id, const split_target *t) {
    const package_meta *meta = package_for(id);
    if (meta && meta->file_gib > 0.0)
        return (unsigned long long)(meta->file_gib * 1073741824.0);
    if (!t || t->n_arts <= 0) return 0;
    if (t->joined_bytes > 0) return t->joined_bytes;
    unsigned long long sum = 0;
    for (int i = 0; i < t->n_arts; i++) sum += t->arts[i].bytes;
    return sum;
}

static unsigned long long split_est_share_bytes(const char *id, const split_target *t,
                                                const char *mode, double frac) {
    const package_meta *meta = package_for(id);
    if (meta && meta->file_gib > 0.0) {
        if (mode && strcmp(mode, "tensor") == 0 && meta->resident_gib > 0.0 &&
            meta->file_gib > meta->resident_gib) {
            const double disk_only = (meta->file_gib - meta->resident_gib) * 1073741824.0;
            const double resident = meta->resident_gib * 1073741824.0;
            return (unsigned long long)(disk_only + resident * frac);
        }
        return (unsigned long long)(meta->file_gib * 1073741824.0 * frac);
    }
    return (unsigned long long)((double)split_base_bytes(id, t) * frac);
}

static bool split_refused_for_stream_only(const char *id, const split_job *job, char *why, size_t why_cap) {
    const char *arch = planner_catalog_arch_for_id(id);
    if (!arch[0] || planner_pipeline_streams_offered(arch)) return false;
    const package_meta *meta = package_for(id);
    if (!meta || meta->resident_gib <= 0.0) return false;
    double sum_room = 0.0;
    for (int i = 0; i < job->n_nodes; i++) {
        if (job->nodes[i].mem_total == 0) return false;
        const double room = job->nodes[i].mem_ceiling > 0
            ? (double)job->nodes[i].mem_ceiling * 0.90
            : (double)job->nodes[i].mem_total * 0.85;
        sum_room += room;
    }
    const double resident = meta->resident_gib * 1073741824.0;
    if (sum_room >= resident) return false;
    if (meta->memory[0] && strstr(meta->memory, "SSD streaming")) {
        snprintf(why, why_cap,
                 "This model needs the whole file on one Mac to stream from SSD and cannot fit in memory across these Macs.");
    } else {
        snprintf(why, why_cap,
                 "This model does not fit in memory across these Macs and cannot stream from SSD when split across Macs.");
    }
    return true;
}

int start_download_body(const char *id, const char *req_body, char *why, size_t why_cap) {
    const int refused = download_refusal(id, why, why_cap);
    if (refused) return refused;
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) { snprintf(why, why_cap, "A private engine has reserved this machine."); return 409; }

    const bool override = req_body ? json_download_override(req_body) : false;
    char saved_body[4096] = "";
    if (override) {
        pthread_mutex_lock(&g_dl.mu);
        if (!g_dl.active) {
            for (int q = 0; q < g_dl.queue_n; q++) {
                if (strcmp(id, g_dl.queue[q]) != 0) continue;
                snprintf(saved_body, sizeof(saved_body), "%s", g_dl.queue_body[q]);
                dl_queue_remove_at_locked(q);
                break;
            }
        }
        pthread_mutex_unlock(&g_dl.mu);
    }
    const char *eff_body = (saved_body[0] && (!req_body || (!strstr(req_body, "\"members\"") &&
                            !strstr(req_body, "\"mode\"") && !strstr(req_body, "\"forceSplit\"") &&
                            !strstr(req_body, "\"tpShares\"") && !strstr(req_body, "\"shares\""))))
        ? saved_body : req_body;
    const bool delegated = eff_body && json_top_bool(eff_body, "delegated") == 1;
    const bool force_split = eff_body && json_top_bool(eff_body, "forceSplit") == 1;
    char mode_req[16] = "", tp_shares_req[128] = "";
    if (eff_body) {
        json_top_field(eff_body, "mode", mode_req, sizeof(mode_req));
        json_top_field(eff_body, "tpShares", tp_shares_req, sizeof(tp_shares_req));
    }
    char members[SPLIT_PEERS_MAX][64];
    const int n_members = eff_body ? json_strings(eff_body, "members", members, SPLIT_PEERS_MAX) : 0;
    buf shares_raw = {0};
    if (eff_body) {
        jv *sdoc = jv_parse(eff_body);
        const jv *sh = jv_get(sdoc, "shares");
        if (jv_is_obj(sh) && sh->len > 0) {
            buf_putc_write(&shares_raw, '{');
            for (int k = 0; k < sh->len; k++) {
                if (k) buf_putc_write(&shares_raw, ',');
                json_escape(&shares_raw, sh->keys[k]);
                buf_putc_write(&shares_raw, ':');
                json_escape(&shares_raw, jv_s(&sh->kids[k]));
            }
            buf_putc_write(&shares_raw, '}');
        }
        jv_free(sdoc);
    }

    {
        char live_id[128] = "", live_name[128] = "";
        if (split_handoff_is_live(true, live_id, sizeof(live_id), live_name, sizeof(live_name))) {
            buf_free(&shares_raw);
            if (strcmp(live_id, id) == 0)
                snprintf(why, why_cap, "That download is already running on %s.",
                         live_name[0] ? live_name : "another Mac");
            else
                snprintf(why, why_cap, "Another download is already running on %s. Wait for it to finish.",
                         live_name[0] ? live_name : "another Mac");
            return 409;
        }
    }

    char replace_mode[32] = "", replace_file[256] = "";
    if (eff_body && eff_body[0]) {
        json_top_field(eff_body, "replaceOld", replace_mode, sizeof(replace_mode));
        json_top_field(eff_body, "oldFile", replace_file, sizeof(replace_file));
    }
    if (replace_mode[0] && strcmp(replace_mode, "before") != 0 &&
        strcmp(replace_mode, "after") != 0 && strcmp(replace_mode, "keep") != 0) {
        buf_free(&shares_raw);
        snprintf(why, why_cap, "Invalid replaceOld value.");
        return 400;
    }
    const bool replace_before = strcmp(replace_mode, "before") == 0;
    const bool replace_after = strcmp(replace_mode, "after") == 0;
    if (replace_before || replace_after) {
        if (replace_file[0]) {
            if (!package_replaces_file(id, "model", replace_file)) {
                buf_free(&shares_raw);
                snprintf(why, why_cap, "%s is not a retired file for %s.", replace_file, id);
                return 400;
            }
            char tmp_base[256];
            snprintf(tmp_base, sizeof(tmp_base), "%s", base_name(replace_file));
            snprintf(replace_file, sizeof(replace_file), "%s", tmp_base);
        } else {
            registry rreg;
            if (registry_load(&rreg, g_cfg.registry)) {
                const reg_entry *re = registry_get(&rreg, id);
                if (re && package_replaces_file(id, "model", kv(re, "model")))
                    snprintf(replace_file, sizeof(replace_file), "%s", base_name(kv(re, "model")));
                registry_free(&rreg);
            }
            if (!replace_file[0]) {
                char retired[16][256];
                const int nr = package_replaces_for(id, "model", retired, 16);
                for (int ri = 0; ri < nr; ri++) {
                    char rp[MAX_PATH_LEN];
                    path_join(rp, sizeof(rp), g_cfg.models_dir, retired[ri]);
                    struct stat rst;
                    if (stat(rp, &rst) == 0) {
                        snprintf(replace_file, sizeof(replace_file), "%s", retired[ri]);
                        break;
                    }
                }
            }
        }
    }

    bool must_queue = false;
    const bool held = !override && download_model_loaded() && download_is_large(id);
    pthread_mutex_lock(&g_dl.mu);
    if (g_dl.active || held || (!override && g_dl.queue_n > 0)) must_queue = true;
    pthread_mutex_unlock(&g_dl.mu);
    if (must_queue) {
        buf_free(&shares_raw);
        if (replace_before) {
            snprintf(why, why_cap,
                     held ? "Stop the running model before replacing the old file."
                          : "Wait for the active download to finish before replacing the old file.");
            return 409;
        }
        pthread_mutex_lock(&g_download_start_mu);
        const int qr = start_download_locked(id, eff_body, override, why, why_cap);
        pthread_mutex_unlock(&g_download_start_mu);
        return qr;
    }

    unsigned long long local_reclaim = 0;
    bool replace_was_sliced = false;
    if (replace_before) {
        if (!replace_file[0]) {
            buf_free(&shares_raw);
            snprintf(why, why_cap, "No older model file was found on this Mac to replace.");
            return 404;
        }
        char old_path[MAX_PATH_LEN];
        path_join(old_path, sizeof(old_path), g_cfg.models_dir, replace_file);
        struct stat ost;
        if (stat(old_path, &ost) != 0) {
            buf_free(&shares_raw);
            snprintf(why, why_cap, "The older model file (%s) is not on this Mac.", replace_file);
            return 404;
        }
        if (replaced_file_in_use(old_path, replace_file)) {
            buf_free(&shares_raw);
            snprintf(why, why_cap, "Stop %s before replacing its file.", id);
            return 409;
        }
        replace_was_sliced = slice_present(old_path);
        local_reclaim = replace_was_sliced
            ? (unsigned long long)ost.st_blocks * 512ULL
            : (unsigned long long)ost.st_size;
    }

    split_target target;
    bool blocks_complete = false;
    const bool have_manifest = split_manifest_load(id, false, &target, &blocks_complete);
    const bool can_split = have_manifest && blocks_complete && (target.n_arts == 1 || target.joined_bytes > 0);
    const unsigned long long whole_need = have_manifest ? split_whole_need_bytes(id, &target) : 0;

    if (!force_split && !replace_before && have_manifest && split_has_local_download_files(&target)) {
        buf_free(&shares_raw);
        split_target_free(&target);
        pthread_mutex_lock(&g_download_start_mu);
        const int lr = start_download_locked(id, eff_body, override, why, why_cap);
        pthread_mutex_unlock(&g_download_start_mu);
        return lr;
    }

    bool synthetic = false;
    const unsigned long long self_free = split_disk_free_here(&synthetic);
    const unsigned long long self_floor = split_disk_floor_here(synthetic);
    const unsigned long long self_usable = self_free > self_floor ? self_free - self_floor : 0;
    unsigned long long replace_need = whole_need;
    if (replace_before && replace_need == 0) {
        const package_meta *rmeta = package_for(id);
        if (rmeta && rmeta->file_gib > 0.0)
            replace_need = (unsigned long long)((rmeta->file_gib + (rmeta->join_gib > 0.0 ? rmeta->join_gib : 0.0)) * 1073741824.0);
        int ccount = 0;
        const catalog_item *citems = catalog_lock(&ccount);
        const catalog_item *cit = catalog_find(citems, ccount, id);
        if (replace_need == 0 && cit) {
            const long long hb = human_bytes(cit->size);
            if (hb > 0) replace_need = (unsigned long long)hb;
        }
        if (rmeta) {
            const char *bids[2] = { rmeta->companion, rmeta->support };
            for (int bi = 0; bi < 2; bi++) {
                if (!bids[bi] || !bids[bi][0]) continue;
                const catalog_item *side = catalog_find(citems, ccount, bids[bi]);
                if (!side || !side->model[0]) continue;
                char sp[MAX_PATH_LEN];
                path_join(sp, sizeof(sp), g_cfg.models_dir, side->model);
                struct stat sst;
                if (stat(sp, &sst) != 0) {
                    const long long sb = human_bytes(side->size);
                    if (sb > 0) replace_need += (unsigned long long)sb;
                }
            }
        }
        catalog_unlock();
    }
    const bool fits_whole = replace_before
        ? (replace_need == 0 || self_usable + local_reclaim >= replace_need)
        : (!have_manifest || whole_need == 0 || self_usable >= whole_need);
    if (!force_split && fits_whole) {
        if (replace_before) {
            if (replaced_file_referenced_except(replace_file, id)) {
                buf_free(&shares_raw);
                split_target_free(&target);
                snprintf(why, why_cap,
                         "Another model entry still uses %s. Update or remove that entry first.",
                         replace_file);
                return 409;
            }
            if (have_manifest && target.repo[0] && target.n_arts > 0) {
                const char *pre_rev = target.revision[0] ? target.revision : "main";
                for (int ai = 0; ai < target.n_arts; ai++) {
                    if (!target.arts[ai].remote[0]) continue;
                    const int pre_st = update_preflight_remote(target.repo, pre_rev, target.arts[ai].remote, why, why_cap);
                    if (pre_st != 0) {
                        buf_free(&shares_raw);
                        split_target_free(&target);
                        return pre_st;
                    }
                }
            } else {
                const package_meta *pm = package_for(id);
                if (pm && pm->join_gib > 0.0) {
                    buf_free(&shares_raw);
                    split_target_free(&target);
                    snprintf(why, why_cap, "Cannot verify sharded download before removing %s without block manifest.", replace_file);
                    return 422;
                }
                char pre_repo[256] = "", pre_remote[512] = "";
                int ccount = 0;
                const catalog_item *citems = catalog_lock(&ccount);
                const catalog_item *cit = catalog_find(citems, ccount, id);
                if (cit) {
                    snprintf(pre_repo, sizeof(pre_repo), "%s", cit->repo);
                    snprintf(pre_remote, sizeof(pre_remote), "%s", cit->model);
                }
                catalog_unlock();
                const int pre_st = update_preflight_remote(pre_repo, "main", pre_remote, why, why_cap);
                if (pre_st != 0) {
                    buf_free(&shares_raw);
                    split_target_free(&target);
                    return pre_st;
                }
            }
            {
                const package_meta *pm = package_for(id);
                if (pm) {
                    const char *sides[2] = { pm->companion, pm->support };
                    for (int si = 0; si < 2; si++) {
                        if (!sides[si] || !sides[si][0]) continue;
                        char srepo[256] = "", sfile[256] = "";
                        int ccount = 0;
                        const catalog_item *citems = catalog_lock(&ccount);
                        const catalog_item *sit = catalog_find(citems, ccount, sides[si]);
                        if (sit && sit->repo[0] && sit->model[0]) {
                            snprintf(srepo, sizeof(srepo), "%s", sit->repo);
                            snprintf(sfile, sizeof(sfile), "%s", sit->model);
                        }
                        catalog_unlock();
                        if (!sfile[0]) continue;
                        char sp[MAX_PATH_LEN];
                        struct stat sst;
                        path_join(sp, sizeof(sp), g_cfg.models_dir, sfile);
                        if (stat(sp, &sst) == 0) continue;
                        const int pre_st = update_preflight_remote(srepo, "main", sfile, why, why_cap);
                        if (pre_st != 0) {
                            buf_free(&shares_raw);
                            split_target_free(&target);
                            return pre_st;
                        }
                    }
                }
            }
            long long freed = 0;
            const int del_st = replaced_file_delete_internal(replace_file, true, id, &freed, why, why_cap);
            if (del_st != 200) {
                buf_free(&shares_raw);
                split_target_free(&target);
                return del_st;
            }
            if (replace_was_sliced) replaced_file_cleanup_peers_for(replace_file, id);
        }
        buf_free(&shares_raw);
        split_target_free(&target);
        pthread_mutex_lock(&g_download_start_mu);
        const int lr = start_download_locked(id, eff_body, override, why, why_cap);
        pthread_mutex_unlock(&g_download_start_mu);
        return lr;
    }
    if (replace_before) {
        buf_free(&shares_raw);
        split_target_free(&target);
        snprintf(why, why_cap,
                 "Even after removing %s, this Mac still needs %.1f GiB of free disk space (%.1f GiB would be free).",
                 replace_file, (double)replace_need / 1073741824.0,
                 (double)(self_usable + local_reclaim) / 1073741824.0);
        return 422;
    }

    int pcount = 0;
    peer *snap = peers_snapshot(&pcount);
    if (!delegated && !force_split && whole_need > 0) {
        int best_whole = -1;
        unsigned long long best_df = 0;
        for (int i = 0; i < pcount; i++) {
            const peer *p = &snap[i];
            if (!p->answered || p->offline || !p->member || !p->host[0] || p->port <= 0) continue;
            if (!split_member_allowed(members, n_members, p->node_id)) continue;
            const unsigned long long df = split_peer_disk_free(p, NULL, NULL);
            if (df >= whole_need && df > best_df) {
                best_df = df;
                best_whole = i;
            }
        }
        if (best_whole >= 0) {
            const peer *p = &snap[best_whole];
            buf fwd = {0}, reply = {0};
            split_forward_fields(&fwd, id, override, false, mode_req, tp_shares_req, shares_raw.ptr, members, n_members, replace_mode, replace_file);
            const int st = peer_post(p->host, p->port, "/models/download", fwd.ptr, &reply);
            buf_free(&fwd);
            if (st == 202) {
                const char *pname = p->name[0] ? p->name : p->host;
                char reason[256];
                snprintf(reason, sizeof(reason),
                         "Downloading on %s because this Mac does not have enough free disk.", pname);
                split_handoff_set(id, target.output, p->node_id, pname, p->host, p->port, reason, false);
                buf_free(&reply);
                buf_free(&shares_raw);
                free(snap);
                split_target_free(&target);
                return 202;
            }
            buf_free(&reply);
        }
    }

    if (!can_split) {
        int online_peers = 0;
        for (int i = 0; i < pcount; i++) {
            const peer *p = &snap[i];
            if (p->answered && !p->offline && p->member && p->host[0] && p->port > 0) online_peers++;
        }
        buf_free(&shares_raw);
        free(snap);
        split_target_free(&target);
        if (online_peers == 0 && whole_need > 0) {
            snprintf(why, why_cap, "This Mac needs %.1f GiB of free disk space for this model (%.1f GiB free).",
                     (double)whole_need / 1073741824.0, (double)self_free / 1073741824.0);
        } else if (whole_need > 0) {
            snprintf(why, why_cap, "No single Mac has %.1f GiB of free disk space for this model.",
                     (double)whole_need / 1073741824.0);
        } else {
            snprintf(why, why_cap, "No single Mac has enough free disk space for this model.");
        }
        return 422;
    }

    split_job *job = calloc(1, sizeof(*job));
    if (!job) {
        buf_free(&shares_raw);
        free(snap);
        split_target_free(&target);
        snprintf(why, why_cap, "Out of memory.");
        return 500;
    }
    job->self_idx = -1;
    job->target = target;
    snprintf(job->mode, sizeof(job->mode), "%s", strcmp(mode_req, "pipeline") == 0 ? "pipeline" : "tensor");
    snprintf(job->tp_shares, sizeof(job->tp_shares), "%s", tp_shares_req);
    if (replace_after && replace_file[0])
        snprintf(job->replace_after_file, sizeof(job->replace_after_file), "%s", replace_file);
    if (replace_after || replace_before)
        job->replace_cleanup_companions = true;

    if (n_members > 0) {
        for (int mi = 0; mi < n_members && job->n_nodes < SPLIT_PEERS_MAX; mi++) {
            bool dup = false;
            for (int j = 0; j < job->n_nodes; j++)
                if (strcmp(job->nodes[j].node_id, members[mi]) == 0) dup = true;
            if (dup) continue;
            if (strcmp(members[mi], g_node.node_id) == 0) {
                split_node *sn = &job->nodes[job->n_nodes++];
                snprintf(sn->node_id, sizeof(sn->node_id), "%s", g_node.node_id);
                snprintf(sn->name, sizeof(sn->name), "%s", g_node.friendly_name[0] ? g_node.friendly_name : "This Mac");
                snprintf(sn->host, sizeof(sn->host), "127.0.0.1");
                sn->port = g_cfg.port;
                sn->self = true;
                sn->disk_free = self_free;
                sn->mem_total = split_self_mem_bytes(&sn->mem_ceiling);
                job->self_idx = job->n_nodes - 1;
                continue;
            }
            bool found_online = false;
            for (int i = 0; i < pcount; i++) {
                const peer *p = &snap[i];
                if (!p->answered || p->offline || !p->member || !p->host[0] || p->port <= 0) continue;
                if (strcmp(p->node_id, members[mi]) != 0) continue;
                split_node *pn = &job->nodes[job->n_nodes++];
                snprintf(pn->node_id, sizeof(pn->node_id), "%s", p->node_id);
                snprintf(pn->name, sizeof(pn->name), "%s", p->name[0] ? p->name : p->host);
                snprintf(pn->host, sizeof(pn->host), "%s", p->host);
                pn->port = p->port;
                pn->self = false;
                pn->disk_free = split_peer_disk_free(p, &pn->mem_total, &pn->mem_ceiling);
                found_online = true;
                break;
            }
            if (!found_online && force_split) {
                char mname[128] = "";
                for (int i = 0; i < pcount; i++) {
                    if (strcmp(snap[i].node_id, members[mi]) == 0) {
                        snprintf(mname, sizeof(mname), "%s", snap[i].name[0] ? snap[i].name : snap[i].host);
                        break;
                    }
                }
                if (!mname[0]) split_lookup_saved_member_name(job->target.output, members[mi], mname, sizeof(mname));
                if (!mname[0]) snprintf(mname, sizeof(mname), "A required Mac");
                buf_free(&shares_raw);
                free(snap);
                split_job_free(job);
                snprintf(why, why_cap, "%s is offline. Resume when it's back.", mname);
                return 422;
            }
        }
    } else {
        split_node *sn = &job->nodes[job->n_nodes++];
        snprintf(sn->node_id, sizeof(sn->node_id), "%s", g_node.node_id);
        snprintf(sn->name, sizeof(sn->name), "%s", g_node.friendly_name[0] ? g_node.friendly_name : "This Mac");
        snprintf(sn->host, sizeof(sn->host), "127.0.0.1");
        sn->port = g_cfg.port;
        sn->self = true;
        sn->disk_free = self_free;
        sn->mem_total = split_self_mem_bytes(&sn->mem_ceiling);
        job->self_idx = job->n_nodes - 1;
        for (int i = 0; i < pcount && job->n_nodes < SPLIT_PEERS_MAX; i++) {
            const peer *p = &snap[i];
            if (!p->answered || p->offline || !p->member || !p->host[0] || p->port <= 0) continue;
            split_node *pn = &job->nodes[job->n_nodes++];
            snprintf(pn->node_id, sizeof(pn->node_id), "%s", p->node_id);
            snprintf(pn->name, sizeof(pn->name), "%s", p->name[0] ? p->name : p->host);
            snprintf(pn->host, sizeof(pn->host), "%s", p->host);
            pn->port = p->port;
            pn->self = false;
            pn->disk_free = split_peer_disk_free(p, &pn->mem_total, &pn->mem_ceiling);
        }
    }
    free(snap);

    if (eff_body) {
        jv *rdoc = jv_parse(eff_body);
        const jv *shares = jv_get(rdoc, "shares");
        if (jv_is_obj(shares)) {
            for (int i = 0; i < job->n_nodes; i++) {
                const char *l = jv_s(jv_get(shares, job->nodes[i].node_id));
                if (l[0]) snprintf(job->nodes[i].layers, sizeof(job->nodes[i].layers), "%s", l);
            }
        }
        jv_free(rdoc);
    }

    if (job->n_nodes < 2) {
        buf_free(&shares_raw);
        split_job_free(job);
        if (whole_need > 0) {
            snprintf(why, why_cap, "This Mac needs %.1f GiB of free disk space for this model (%.1f GiB free).",
                     (double)whole_need / 1073741824.0, (double)self_free / 1073741824.0);
        } else {
            snprintf(why, why_cap, "This Mac does not have enough free disk space for this model.");
        }
        return 422;
    }

    if (split_refused_for_stream_only(id, job, why, why_cap)) {
        buf_free(&shares_raw);
        split_job_free(job);
        return 422;
    }

    if (!delegated && !force_split) {
        bool all_mem = true;
        unsigned long long total_mem = 0;
        for (int i = 0; i < job->n_nodes; i++) {
            if (job->nodes[i].mem_total == 0) all_mem = false;
            total_mem += job->nodes[i].mem_total;
        }
        const double frac = (job->self_idx >= 0 && all_mem && total_mem > 0)
            ? (double)job->nodes[job->self_idx].mem_total / (double)total_mem
            : 1.0 / (double)job->n_nodes;
        const unsigned long long est_share = split_est_share_bytes(id, &job->target, job->mode, frac);
        const unsigned long long floor_b = split_disk_floor_here(synthetic);
        const unsigned long long need_here = (job->self_idx >= 0 ? est_share : 0) + job->target.block_bytes + floor_b;
        if (self_free < need_here) {
            int best_relay = -1;
            unsigned long long best_df = self_free;
            for (int i = 0; i < job->n_nodes; i++) {
                if (job->nodes[i].self) continue;
                if (job->nodes[i].disk_free > best_df) {
                    best_df = job->nodes[i].disk_free;
                    best_relay = i;
                }
            }
            if (best_relay >= 0) {
                const split_node *rn = &job->nodes[best_relay];
                buf fwd = {0}, reply = {0};
                split_forward_fields(&fwd, id, override, true, job->mode, job->tp_shares, shares_raw.ptr, members, n_members, replace_mode, replace_file);
                const int st = peer_post(rn->host, rn->port, "/models/download", fwd.ptr, &reply);
                buf_free(&fwd);
                if (st == 202) {
                    char reason[256];
                    snprintf(reason, sizeof(reason),
                             "%s is downloading and sharing parts across your Macs.", rn->name);
                    split_handoff_set(id, job->target.output, rn->node_id, rn->name, rn->host, rn->port, reason, true);
                    buf_free(&reply);
                    buf_free(&shares_raw);
                    split_job_free(job);
                    return 202;
                }
                buf_free(&reply);
            }
        }
    }
    buf_free(&shares_raw);

    pthread_mutex_lock(&g_download_start_mu);
    pthread_mutex_lock(&g_dl.mu);
    if (g_dl.active) {
        pthread_mutex_unlock(&g_dl.mu);
        split_job_free(job);
        const int qr = start_download_locked(id, eff_body, override, why, why_cap);
        pthread_mutex_unlock(&g_download_start_mu);
        return qr;
    }
    {
        char live_id[128] = "", live_name[128] = "";
        if (!split_handoff_clear_if_not_live(live_id, sizeof(live_id), live_name, sizeof(live_name))) {
            pthread_mutex_unlock(&g_dl.mu);
            pthread_mutex_unlock(&g_download_start_mu);
            split_job_free(job);
            if (strcmp(live_id, id) == 0)
                snprintf(why, why_cap, "That download is already running on %s.",
                         live_name[0] ? live_name : "another Mac");
            else
                snprintf(why, why_cap, "Another download is already running on %s. Wait for it to finish.",
                         live_name[0] ? live_name : "another Mac");
            return 409;
        }
    }
    snprintf(g_dl.state, sizeof(g_dl.state), "running");
    g_dl.active = true;
    g_dl.split = true;
    g_dl.paused = false;
    g_dl.cancel = false;
    g_dl.waiting_for[0] = '\0';
    snprintf(g_dl.id, sizeof(g_dl.id), "%s", id);
    snprintf(g_dl.label, sizeof(g_dl.label), "%s", job->target.output);
    snprintf(g_dl.stage, sizeof(g_dl.stage), "preparing download");
    g_dl.error[0] = '\0';
    g_dl.percent = 0;
    g_dl.have_percent = false;
    g_dl.registered = false;
    g_dl.exit_code = -1;
    g_dl.pid = 0;
    g_dl.started_at = now_sec();
    g_dl.generation++;
    g_dl.rate = 0;
    g_dl.sample_at = 0;
    g_dl.sample_bytes = 0;
    g_dl.have_seen = 0;
    g_dl.split_have = 0;
    const unsigned long long init_split_total = split_base_bytes(id, &job->target);
    g_dl.split_total = (long long)(init_split_total ? init_split_total : whole_need);
    buf sum = {0};
    buf_puts(&sum, "Splits across ");
    for (int i = 0; i < job->n_nodes; i++) {
        if (i) buf_puts(&sum, ", ");
        buf_puts(&sum, job->nodes[i].name);
    }
    snprintf(g_dl.split_summary, sizeof(g_dl.split_summary), "%s", sum.ptr ? sum.ptr : "");
    buf_free(&sum);
    pthread_mutex_unlock(&g_dl.mu);
    pthread_mutex_unlock(&g_download_start_mu);

    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2u << 20);
    const int pc = pthread_create(&th, &attr, split_download_worker, job);
    pthread_attr_destroy(&attr);
    if (pc != 0) {
        pthread_mutex_lock(&g_dl.mu);
        g_dl.active = false;
        g_dl.split = false;
        g_dl.split_summary[0] = '\0';
        g_dl.split_have = 0;
        g_dl.split_total = 0;
        g_dl.stage[0] = '\0';
        snprintf(g_dl.state, sizeof(g_dl.state), "failed");
        snprintf(g_dl.error, sizeof(g_dl.error), "Could not start the download.");
        pthread_mutex_unlock(&g_dl.mu);
        split_job_free(job);
        snprintf(why, why_cap, "Could not start the download.");
        return 500;
    }
    pthread_detach(th);
    return 202;
}
