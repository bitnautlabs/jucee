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

char g_app_version[64];

static char g_app_path[MAX_PATH_LEN];

static char g_release_repo[256];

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
static int start_download_locked(const char *id, bool override, char *why, size_t why_cap);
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
    log_line("app update: held until %s, by a hold given before this process started", when);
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
    if (fd < 0) { log_line("account: the app's token could not be written beside the registry"); return; }
    char line[66];
    snprintf(line, sizeof(line), "%s\n", g_app_token);
    const bool wrote = write(fd, line, 65) == 65 && fsync(fd) == 0;
    memset(line, 0, sizeof(line));
    if (close(fd) != 0 || !wrote || rename(tmp, path) != 0) {
        unlink(tmp);
        log_line("account: the app's token could not be written beside the registry");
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
        log_line("app update: the staged build is no longer on disk (%s); nothing is staged here now", manifest);
    if (found)
        log_line("app update: a staged build is on disk (%s); it is installed once nothing holds this machine", manifest);
}

void *autoupdate_loop(void *arg) {
    (void)arg;
    if (!g_cfg.install_root[0]) return NULL;
    app_update_rejected_load();
    for (;;) {
        sleep(AUTOUPDATE_EVERY);
        if (!machine_is_idle()) continue;
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        if (!keyed) continue;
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
                log_line("app update: %s has a newer build (%s) — held until %s",
                         best->name[0] ? best->name : host, best->build, when);
                g_auto_held_until = held;
                snprintf(g_auto_held_build, sizeof(g_auto_held_build), "%s", best->build);
            }
            free(peers_snap);
            continue;
        }
        const int status = start_app_pull(host, best->port, best->build, why, sizeof(why));
        log_line("app update: %s has a newer build (%s) — %s",
                 best->name[0] ? best->name : host, best->build,
                 status == 202 ? "pulling it now" : why);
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
                                 "staged; the app on disk is newer than this process");
                        snprintf(g_auto_done, sizeof(g_auto_done), "%s", best->build);
                        break;
                    }
                    pthread_mutex_lock(&g_pull.mu);
                    const long long moved = g_pull.have;
                    char err[512];
                    snprintf(err, sizeof(err), "%s", g_pull.error);
                    pthread_mutex_unlock(&g_pull.mu);
                    if (update_hold_until()) {
                        log_line("app update: %s's build waits until the hold ends",
                                 best->name[0] ? best->name : host);
                    } else if (moved <= 0) {
                        if (err[0])
                            log_line("app update: %s — %s; will try again shortly",
                                     best->name[0] ? best->name : host, err);
                        else
                            log_line("app update: %s did not answer; will try again shortly",
                                     best->name[0] ? best->name : host);
                    } else {
                        log_line("app update: did not land; will try again in %d minutes",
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

static void finish_download(const char *id, int code, bool cancelled, bool adopted) {
    bool registered = false;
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
        bool complete = false;
        if (it) {
            char path[MAX_PATH_LEN];
            path_join(path, sizeof(path), g_cfg.models_dir, it->model);
            struct stat st;
            complete = stat(path, &st) == 0;
            char extras[8192]; snprintf(extras, sizeof(extras), "%s", it->extras);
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
            if (complete && it->runnable) {
                gguf_header g; gguf_read(path, &g);
                int context = meta && meta->context ? meta->context : default_context_for_gguf(&g);
                if (context <= 0) context = SUP_DEFAULT_CONTEXT;
                char ctx[32]; snprintf(ctx, sizeof(ctx), "%d", context);
                registry reg; registry_load(&reg, g_cfg.registry);
                bool exists = registry_get(&reg, it->id) != NULL;
                registry_free(&reg);
                if (exists) registered = true;
                else {
                    char rev[96];
                    rev_now(rev, sizeof(rev));
                    reg_pair stamp = {"rev", rev, NULL};
                    reg_pair args = {"extra_args", (char *)(meta ? meta->args : ""), &stamp};
                    reg_pair support_model = {"mtp_model", support, &args};
                    const bool support_dflash = meta && support[0] && engine_names_dflash_file(support);
                    reg_pair dflash = {"dflash",
                        support_dflash ? (char *)"true" : (char *)"", &support_model};
                    reg_pair dspark = {"dspark",
                        meta && meta->dspark && support[0] ? (char *)"true" : (char *)"",
                        &dflash};
                    reg_pair mtp = {"mtp",
                        meta && meta->mtp ? (char *)"true" : (char *)"", &dspark};
                    if (vision[0] && !header_admits_vision(path)) vision[0] = '\0';
                    reg_pair vis = {"vision", vision, &mtp};
                    reg_pair context_pair = {"ctx", ctx, &vis};
                    reg_pair model = {"model", path, &context_pair};
                    pthread_mutex_lock(&g_sync_mu);
                    registered = registry_put(g_cfg.registry, it->id, &model);
                    if (registered) registry_stamped(it->id);
                    pthread_mutex_unlock(&g_sync_mu);
                }
            }
        }
        catalog_unlock();
        if (!complete) code = -2;
    }
    pthread_mutex_lock(&g_dl.mu);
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

static void fire_queue(void) {
    char next[128] = "";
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
        for (int q = 0; q + 1 < g_dl.queue_n; q++)
            snprintf(g_dl.queue[q], sizeof(g_dl.queue[0]), "%s", g_dl.queue[q + 1]);
        g_dl.queue_n--;
    }
    if (still && refused) {
        const package_meta *meta = package_for(next);
        snprintf(g_dl.id, sizeof(g_dl.id), "%s", next);
        snprintf(g_dl.label, sizeof(g_dl.label), "%s", meta && meta->name && meta->name[0] ? meta->name : next);
        snprintf(g_dl.state, sizeof(g_dl.state), "failed");
        snprintf(g_dl.stage, sizeof(g_dl.stage), "refused");
        snprintf(g_dl.error, sizeof(g_dl.error), "%s", why);
        g_dl.exit_code = DOWNLOAD_CANNOT_FETCH;
        g_dl.registered = false;
        g_dl.percent = 0;
        g_dl.have_percent = false;
        g_dl.started_at = 0;
        g_dl.generation++;
    }
    pthread_mutex_unlock(&g_dl.mu);
    const int status = still && !refused ? start_download_locked(next, true, why, sizeof(why)) : 202;
    pthread_mutex_unlock(&g_download_start_mu);
    if (still && !refused && status != 202)
        log_line("fetch %s could not start: %s", next, why[0] ? why : "refused");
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
            log_line("a fetch lock is held without a record; leaving it alone");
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
    log_line("fetching %s was still running (pid %d, %.0fs in, found by %s); carrying it on",
             id, (int)pid, now_sec() - started, by_process ? "its command line" : "its record");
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
        log_line("fetch check of %s took longer than 20 s; fetching it anyway", step);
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
            log_line("fetch %s refused before it started: %s", id, said);
            return 422;
        }
    }
    return 0;
}

static int start_download_locked(const char *id, bool override, char *why, size_t why_cap) {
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
            for (int j = q; j + 1 < g_dl.queue_n; j++)
                snprintf(g_dl.queue[j], sizeof(g_dl.queue[0]), "%s", g_dl.queue[j + 1]);
            g_dl.queue_n--;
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
            g_dl.queue_n++;
            snprintf(why, why_cap, "%s", active ? "Queued behind the running download." : "Waiting for the model to unload.");
            taken = true;
        }
        pthread_mutex_unlock(&g_dl.mu);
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
    pthread_mutex_lock(&g_dl.mu);
    snprintf(g_dl.id, sizeof(g_dl.id), "%s", id);
    snprintf(g_dl.label, sizeof(g_dl.label), "%s", job->meta ? job->meta->name : id);
    snprintf(g_dl.state, sizeof(g_dl.state), "running");
    g_dl.active = true; g_dl.percent = 0; g_dl.have_percent = false;
    g_dl.last_line[0] = '\0'; g_dl.error[0] = '\0'; g_dl.exit_code = -1; g_dl.registered = false;
    g_dl.started_at = now_sec(); g_dl.pid = pid;
    g_dl.generation++;
    g_dl.rate = 0; g_dl.sample_at = 0; g_dl.sample_bytes = 0; g_dl.have_seen = 0;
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
    int result = start_download_locked(id, override, why, why_cap);
    pthread_mutex_unlock(&g_download_start_mu);
    return result;
}

void cancel_download(void) {
    pthread_mutex_lock(&g_dl.mu);
    pid_t pid = g_dl.pid;
    if (g_dl.active) snprintf(g_dl.state, sizeof(g_dl.state), "cancelling");
    pthread_mutex_unlock(&g_dl.mu);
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
                log_line("pulling %s from %s failed (%d at %lld bytes); trying the next fastest way",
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
        log_line("pulling %s stopped at %lld of %lld bytes (%d); asking %s for the rest",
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
        g_pull.generation++;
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
            snprintf(g_pull.error, sizeof(g_pull.error),
                     "The disk cannot hold %s: %.2f GiB free, %.2f GiB needed.",
                     file, free_bytes >= 0 ? (double)free_bytes / 1073741824.0 : -1.0,
                     (double)(long long)total / 1073741824.0);
        }
        else if (rc == -5) snprintf(g_pull.error, sizeof(g_pull.error),
                                    fresh ? "The disk filled while writing %s." :
                                    "The disk filled while writing %s. The part written is kept.",
                                    file);
        else snprintf(g_pull.error, sizeof(g_pull.error),
                      "The download stopped before it finished.");
    }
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
        } else if (!keyed) {
            snprintf(error, sizeof(error),
                     "This machine is not in a cluster, so the build was not staged.");
            unlink(part);
            log_line("app update: refused the build from %s:%d: %s", host, port, error);
        } else if (!t_fetch_build_sig[0] ||
                   sscanf(t_fetch_build_sig, "v1 %79s %79s", got_sha, got_mac) != 2 ||
                   strcmp(got_sha, sum) != 0 || strlen(got_mac) != 64 ||
                   !cluster_build_mac(sum, want) ||
                   timingsafe_bcmp(want, got_mac, 64) != 0) {
            snprintf(error, sizeof(error), "%s",
                     !t_fetch_build_sig[0] ? "The build came without this cluster's signature, so the machine that "
                                             "served it is not part of this cluster."
                     : strcmp(got_sha, sum) != 0 ? "The build's signature is for other bytes than arrived."
                     : "The build is not signed with this cluster's key, so the machine that served it belongs "
                       "to another cluster.");
            unlink(part);
            log_line("app update: refused the build from %s:%d: %s", host, port, error);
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
                log_line("app update: refused the build from %s:%d: %s", host, port, error);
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
                    log_line("app update: the build from %s:%d arrived during a hold; nothing is staged",
                             host, port);
                } else if (!staged) {
                    snprintf(error, sizeof(error), "The download could not be recorded on this machine.");
                } else {
                    log_line("app update: %lld bytes staged at %s (%s); installed when the "
                             "app is not running", have, dest, sum);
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
    log_line("app update: %s", staged ? "staged; the app on disk is newer than this process"
                                      : "failed");
    return NULL;
}

int start_app_pull(const char *host, int port, const char *build, char *why, size_t why_cap) {
    uint8_t probe[32];
    const bool keyed = cluster_key(probe);
    memset(probe, 0, sizeof(probe));
    if (!keyed) {
        snprintf(why, why_cap,
                 "This machine is not in a cluster, so it will not pull an app update from another machine.");
        return 403;
    }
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
    log_line("app update: held for %lld s, until %s%s", seconds, when,
             stopping ? "; the build in flight is stopped and not staged" : "");
    return 200;
}

int update_hold_clear(char *why, size_t why_cap) {
    const bool held = update_hold_until() != 0;
    if (!update_hold_keep(0)) {
        snprintf(why, why_cap, "The hold could not be removed from this machine.");
        return 500;
    }
    if (held) log_line("app update: the hold is released; a newer build is taken again");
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

int start_pull(const char *host, int port, const char *file, const char *id,
               const char *settings, bool slice, char *why, size_t why_cap) {
    return start_pull_bound(host, port, file, id, settings, slice, NULL, NULL, why, why_cap);
}

static int slice_delete_path(const char *path, const char *model, const char *layers, char *why, size_t why_cap) {
    slice_manifest *m = calloc(1, sizeof(*m));
    if (!m) { snprintf(why, why_cap, "This machine could not read the list of parts: out of memory."); return 500; }
    char sent[MAX_PATH_LEN];
    snprintf(sent, sizeof(sent), "%s.sent", path);
    struct stat sent_st;
    if (!slice_present(path) && stat(sent, &sent_st) == 0 && (!layers || !layers[0])) {
        free(m);
        if (slice_in_use(path)) {
            snprintf(why, why_cap, "A model is running on this copy of %s.", model);
            return 409;
        }
        unlink(path);
        unlink(sent);
        log_line("slices: the whole copy of %s sent in place of a slice was removed", model);
        return 200;
    }
    if (!slice_present(path) || !slice_load(path, m)) {
        free(m);
        snprintf(why, why_cap, "This machine holds no part of %s.", model);
        return 404;
    }
    if (slice_in_use(path)) {
        free(m);
        snprintf(why, why_cap, "A model is running on this part of %s.", model);
        return 409;
    }
    if (!layers || !layers[0]) {
        free(m);
        slice_remove_whole(path);
        log_line("slices: the slice of %s was removed", model);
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
    if (only_header) slice_remove_whole(path);
    else slice_save(path, m);
    free(m);
    log_line("slices: layers %s of %s given back (%.2f GiB)", layers, model,
             (double)freed / 1073741824.0);
    return 200;
}

int slices_delete(const char *model, const char *layers, char *why, size_t why_cap) {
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
        status = slice_delete_path(path, model, layers, why, why_cap);
    model_mutation_unlock();
    return status;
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
        log_line("app bundle: nothing to give — %s", path);
        respond_error(cfd, 404, "no_bundle", "The app is not ready to be copied.");
        return;
    }
    struct stat st;
    fstat(fileno(f), &st);
    log_line("app bundle: handing over %lld bytes", (long long)st.st_size);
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
        log_line("app bundle: sent %zu of %lld bytes — the peer stopped reading",
                 sent, (long long)st.st_size);
    }
}

static void release_unstage(void) {
    pthread_mutex_lock(&g_release.mu);
    const bool was = strcmp(g_release.state, "staged") == 0;
    if (was) g_release.state[0] = '\0';
    pthread_mutex_unlock(&g_release.mu);
    if (was) log_line("release: the staged release is no longer on disk; releases are checked again");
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
    char *argv[16];
    int n = 0;
    argv[n++] = "/usr/bin/curl";
    argv[n++] = "-fsSL";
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

static void release_check(void) {
    char base[512], requirement[512];
    bool gatekeeper;
    pthread_mutex_lock(&g_release.mu);
    const bool busy = g_release.checking || strcmp(g_release.state, "staged") == 0 || !g_release.base[0];
    if (!busy) g_release.checking = true;
    snprintf(base, sizeof(base), "%s", g_release.base);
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
    char text[65536], tag[64] = "", sha[80] = "", bytes_text[32] = "", epoch_text[32] = "";
    long long bytes = 0, epoch = 0;
    snprintf(url, sizeof(url), "%s/latest/download/%s", base, RELEASE_MANIFEST);
    unlink(manifest);
    if (release_fetch(url, manifest, "65536", 30) != 0 || !release_read_small(manifest, text, sizeof(text))) {
        snprintf(code, sizeof(code), "manifest_unreadable");
        snprintf(why, sizeof(why), "The newest build's details could not be read from the update server.");
    } else {
        json_field(text, "tag", tag, sizeof(tag));
        json_field(text, "sha256", sha, sizeof(sha));
        json_field(text, "bytes", bytes_text, sizeof(bytes_text));
        json_field(text, "epoch", epoch_text, sizeof(epoch_text));
        bytes = atoll(bytes_text);
        epoch = atoll(epoch_text);
        if (!release_word_ok(tag, 60) || strlen(sha) != 64 || bytes <= 0 || epoch <= 0) {
            snprintf(code, sizeof(code), "manifest_incomplete");
            snprintf(why, sizeof(why), "The newest build's details are incomplete.");
        }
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
        snprintf(url, sizeof(url), "%s/download/%s/%s", base, tag, RELEASE_ZIP);
        log_line("app release: %s is newer than this build; fetching %s", tag, url);
        char got[80] = "";
        unlink(part);
        if (release_fetch(url, part, RELEASE_ZIP_MAX, 3600) != 0) {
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
    char base[512] = "", requirement[512] = "", off[200] = "";
    bool gatekeeper = false;
    if (g_cfg.release_base[0])
        snprintf(base, sizeof(base), "%s", g_cfg.release_base);
    else if (g_release_repo[0] && release_repo_ok(g_release_repo))
        snprintf(base, sizeof(base), "https://github.com/%s/releases", g_release_repo);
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
        snprintf(g_release.requirement, sizeof(g_release.requirement), "%s", requirement);
        g_release.gatekeeper = gatekeeper;
    }
    pthread_mutex_unlock(&g_release.mu);
    if (off[0]) {
        log_line("app release: not checked: %s", off);
        return NULL;
    }
    log_line("app release: checking %s", base);
    sleep(RELEASE_FIRST_CHECK);
    for (;;) {
        release_check();
        sleep(RELEASE_EVERY);
    }
    return NULL;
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
    log_line("app update: %s staged from its release (%s); installed when the app is not running", tag, sha);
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
