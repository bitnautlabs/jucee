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

#include "pages.h"

#include "cluster.h"

#include "launch.h"

#include "supervisor.h"

#include "update.h"

#include "util.h"

void disk_table_note(const engine_line *ev);
static int picker_roots(char roots[][MAX_PATH_LEN], int cap);
static bool picker_path_offered(const char *resolved, char roots[][MAX_PATH_LEN], int root_count);
static void picker_payload(buf *b, const char *resolved, const char *why,
                           char roots[][MAX_PATH_LEN], int root_count);
void payload_engine_directories(buf *b, const char *query);
static bool volume_name(const char *path, char *out, size_t cap);
void payload_engine_space(buf *b, const char *query);
long long read_part_total(const char *sidecar);
static void write_part_total(const char *sidecar, long long total);
long long disk_free_bytes(const char *path);
int fetch_to_file(const char *host, int port, unsigned ifindex, const char *url_path,
                         const char *dest, long long from, const char *sidecar,
                         long long *have, long long *total, volatile bool *cancel);

void disk_table_note(const engine_line *ev) {
    pthread_mutex_lock(&g_instance_mu);
    int at = 0;
    while (at < g_instance.table_count && strcmp(g_instance.tables[at].what, ev->table_what) != 0) at++;
    if (at < (int)(sizeof(g_instance.tables) / sizeof(g_instance.tables[0]))) {
        snprintf(g_instance.tables[at].what, sizeof(g_instance.tables[at].what), "%s", ev->table_what);
        snprintf(g_instance.tables[at].read, sizeof(g_instance.tables[at].read), "%s", ev->table_read);
        g_instance.tables[at].gib = ev->table_gib;
        if (at == g_instance.table_count) g_instance.table_count++;
    }
    pthread_mutex_unlock(&g_instance_mu);
}

static int picker_roots(char roots[][MAX_PATH_LEN], int cap) {
    int n = 0;
    if (n < cap && realpath(home_dir(), roots[n])) n++;
    if (n < cap && realpath("/Volumes", roots[n])) n++;
    return n;
}

static bool picker_path_offered(const char *resolved, char roots[][MAX_PATH_LEN], int root_count) {
    for (int i = 0; i < root_count; i++) {
        const size_t len = strlen(roots[i]);
        if (!len || strncmp(resolved, roots[i], len) != 0) continue;
        if (resolved[len] == '\0' || resolved[len] == '/') return true;
    }
    return false;
}

static void picker_payload(buf *b, const char *resolved, const char *why,
                           char roots[][MAX_PATH_LEN], int root_count) {
    buf_puts(b, "{\"path\":");
    if (resolved) json_escape(b, resolved); else buf_puts(b, "null");
    buf_puts(b, ",\"roots\":[");
    for (int i = 0; i < root_count; i++) {
        if (i) buf_putc_write(b, ',');
        json_escape(b, roots[i]);
    }
    buf_puts(b, "],\"why\":");
    if (why) json_escape(b, why); else buf_puts(b, "null");
    buf_puts(b, ",\"directories\":[");
}

void payload_engine_directories(buf *b, const char *query) {
    char encoded[MAX_PATH_LEN] = "", requested[MAX_PATH_LEN] = "", resolved[MAX_PATH_LEN] = "";
    char roots[2][MAX_PATH_LEN];
    const int root_count = picker_roots(roots, 2);
    query_value(query, "path", encoded, sizeof(encoded));
    query_decode(encoded, requested, sizeof(requested));
    if (!requested[0] && root_count) snprintf(requested, sizeof(requested), "%s", roots[0]);
    if (!requested[0]) {
        picker_payload(b, NULL, "This machine does not say where its folders are.", roots, root_count);
        buf_puts(b, "]}");
        return;
    }
    static const char outside_roots[] =
        "This machine offers the folders you can write a checkpoint to: your home, and anything mounted in /Volumes.";
    if (!realpath(requested, resolved)) {
        char walk[MAX_PATH_LEN], above[MAX_PATH_LEN];
        snprintf(walk, sizeof(walk), "%s", requested);
        bool inside = false;
        for (char *slash; !inside && (slash = strrchr(walk, '/')) != NULL; ) {
            *slash = '\0';
            if (realpath(walk[0] ? walk : "/", above)) {
                inside = picker_path_offered(above, roots, root_count);
                break;
            }
        }
        picker_payload(b, NULL, inside ? "There is no folder by that name on this machine." : outside_roots,
                       roots, root_count);
        buf_puts(b, "]}");
        return;
    }
    if (!picker_path_offered(resolved, roots, root_count)) {
        picker_payload(b, NULL, outside_roots, roots, root_count);
        buf_puts(b, "]}");
        return;
    }
    struct stat st;
    if (stat(resolved, &st) != 0 || !S_ISDIR(st.st_mode)) {
        picker_payload(b, NULL, "That is a file, not a folder.", roots, root_count);
        buf_puts(b, "]}");
        return;
    }
    DIR *dir = opendir(resolved);
    picker_payload(b, resolved, NULL, roots, root_count);
    bool first = true;
    if (dir) {
        struct dirent *entry;
        while ((entry = readdir(dir)) != NULL) {
            if (entry->d_name[0] == '.') continue;
            char child[MAX_PATH_LEN];
            struct stat cst;
            path_join(child, sizeof(child), resolved, entry->d_name);
            if (stat(child, &cst) != 0 || !S_ISDIR(cst.st_mode)) continue;
            if (!first) buf_putc_write(b, ','); first = false;
            buf_puts(b, "{\"name\":"); json_escape(b, entry->d_name);
            buf_puts(b, ",\"path\":"); json_escape(b, child); buf_putc_write(b, '}');
        }
        closedir(dir);
    }
    buf_puts(b, "]}");
}

static bool volume_name(const char *path, char *out, size_t cap) {
    out[0] = '\0';
    const CFStringRef text = CFStringCreateWithCString(NULL, path, kCFStringEncodingUTF8);
    if (text) {
        const CFURLRef url = CFURLCreateWithFileSystemPath(NULL, text, kCFURLPOSIXPathStyle, true);
        CFStringRef name = NULL;
        if (url) {
            if (CFURLCopyResourcePropertyForKey(url, kCFURLVolumeNameKey, &name, NULL) && name) {
                char found[512] = "";
                if (CFStringGetCString(name, found, sizeof(found), kCFStringEncodingUTF8))
                    snprintf(out, cap, "%s", found);
            }
            if (name) CFRelease(name);
            CFRelease(url);
        }
        CFRelease(text);
    }
    if (out[0]) return true;
    struct statfs here;
    if (statfs(path, &here) != 0) return false;
    struct statfs *mounts = NULL;
    const int count = getmntinfo(&mounts, MNT_NOWAIT);
    const char *best = NULL;
    for (int i = 0; i < count; i++) {
        if (mounts[i].f_fsid.val[0] != here.f_fsid.val[0]
            || mounts[i].f_fsid.val[1] != here.f_fsid.val[1]) continue;
        if (!best || strlen(mounts[i].f_mntonname) < strlen(best)) best = mounts[i].f_mntonname;
    }
    if (!best || !best[0]) return false;
    snprintf(out, cap, "%s", best);
    return true;
}

void payload_engine_space(buf *b, const char *query) {
    char encoded[MAX_PATH_LEN] = "", asked[MAX_PATH_LEN] = "", resolved[MAX_PATH_LEN] = "";
    char roots[2][MAX_PATH_LEN];
    const int root_count = picker_roots(roots, 2);
    query_value(query, "path", encoded, sizeof(encoded));
    query_decode(encoded, asked, sizeof(asked));

    char expanded[MAX_PATH_LEN];
    if (asked[0] == '~' && (asked[1] == '/' || asked[1] == '\0')) {
        snprintf(expanded, sizeof(expanded), "%s%s", home_dir(), asked + 1);
        snprintf(asked, sizeof(asked), "%s", expanded);
    }

    char walk[MAX_PATH_LEN] = "";
    bool found = false;
    if (asked[0]) {
        snprintf(walk, sizeof(walk), "%s", asked);
        while (walk[0]) {
            if (realpath(walk, resolved)) { found = true; break; }
            char *slash = strrchr(walk, '/');
            if (!slash) break;
            *slash = '\0';
        }
    }
    const bool offered = found && picker_path_offered(resolved, roots, root_count);
    buf_puts(b, "{\"path\":");
    if (offered) json_escape(b, resolved); else buf_puts(b, "null");
    const char *why = NULL;
    if (!asked[0]) why = "This machine was not asked about a folder.";
    else if (!found) why = "There is no folder above that name on this machine.";
    else if (!offered)
        why = "This machine answers for the folders you can write a checkpoint to: "
              "your home, and anything mounted in /Volumes.";
    struct statfs fs;
    memset(&fs, 0, sizeof(fs));
    if (!why && statfs(resolved, &fs) != 0)
        why = "This machine could not read the space on that volume.";
    char volume[MAX_PATH_LEN] = "";
    if (!why && !volume_name(resolved, volume, sizeof(volume)))
        why = "This machine could not say which volume that folder is on.";
    if (why) {
        buf_puts(b, ",\"volume\":null,\"why\":");
        json_escape(b, why);
        buf_puts(b, "}");
        return;
    }
    buf_puts(b, ",\"volume\":{\"name\":");
    json_escape(b, volume);
    buf_printf(b, ",\"freeBytes\":%llu,\"totalBytes\":%llu},\"why\":null}",
               (unsigned long long)((uint64_t)fs.f_bavail * (uint64_t)fs.f_bsize),
               (unsigned long long)((uint64_t)fs.f_blocks * (uint64_t)fs.f_bsize));
}

long long read_part_total(const char *sidecar) {
    FILE *f = sidecar ? fopen(sidecar, "r") : NULL;
    if (!f) return 0;
    long long v = 0;
    if (fscanf(f, "%lld", &v) != 1) v = 0;
    fclose(f);
    return v;
}

static void write_part_total(const char *sidecar, long long total) {
    if (!sidecar) return;
    char line[32];
    const int n = snprintf(line, sizeof(line), "%lld\n", total);
    if (n > 0 && (size_t)n < sizeof(line))
        (void)write_file_atomic(sidecar, line, (size_t)n);
}

long long disk_free_bytes(const char *path) {
    if (path && g_cfg.models_dir[0] &&
        (strcmp(path, g_cfg.models_dir) == 0 || path_under(path, g_cfg.models_dir))) {
        const char *env = getenv("JUCEE_TEST_PULL_DISK_FREE");
        if (env && env[0]) {
            char *end = NULL;
            const unsigned long long v = strtoull(env, &end, 10);
            if (end && *end == '\0')
                return v > (unsigned long long)LLONG_MAX ? LLONG_MAX : (long long)v;
        }
    }
    struct statvfs vfs;
    if (statvfs(path, &vfs) == 0) return (long long)vfs.f_bavail * (long long)vfs.f_frsize;
    char dir[PATH_MAX];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (!slash) return -1;
    if (slash == dir) slash[1] = '\0'; else *slash = '\0';
    if (statvfs(dir, &vfs) != 0) return -1;
    return (long long)vfs.f_bavail * (long long)vfs.f_frsize;
}

int fetch_to_file(const char *host, int port, unsigned ifindex, const char *url_path,
                         const char *dest, long long from, const char *sidecar,
                         long long *have, long long *total, volatile bool *cancel) {
    t_fetch_build_sig[0] = '\0';
    int fd = connect_on(host, port, ifindex, 4000);
    if (fd < 0) return -1;

    buf req = {0};
    buf_printf(&req, "GET %s HTTP/1.0\r\nHost: %s:%d\r\n", url_path, host, port);
    if (from > 0) buf_printf(&req, "Range: bytes=%lld-\r\n", from);
    cluster_sign(&req, "GET", url_path, "", 0);
    buf_puts(&req, "Connection: close\r\n\r\n");
    const size_t asked = req.len;
    const size_t wrote = send_all(fd, req.ptr, req.len);
    if (wrote < asked)
        log_line("transfer: wrote %zu of %zu request bytes to %s:%d (%s)",
                 wrote, asked, host, port, strerror(errno));
    buf_free(&req);

    char head[2048];
    size_t used = 0;
    while (used + 1 < sizeof(head)) {
        ssize_t n = recv(fd, head + used, 1, 0);
        if (n <= 0) { close(fd); return -1; }
        used += (size_t)n;
        head[used] = '\0';
        if (used >= 4 && strcmp(head + used - 4, "\r\n\r\n") == 0) break;
    }
    const bool whole = strncmp(head, "HTTP/1.0 200", 12) == 0 || strncmp(head, "HTTP/1.1 200", 12) == 0;
    const bool rest = strncmp(head, "HTTP/1.0 206", 12) == 0 || strncmp(head, "HTTP/1.1 206", 12) == 0;
    {
        const char *sig = strcasestr(head, "\r\nX-Jucee-Build-Signature:");
        if (sig) {
            sig += 27;
            while (*sig == ' ') sig++;
            size_t n = strcspn(sig, "\r\n");
            if (n >= sizeof(t_fetch_build_sig)) n = sizeof(t_fetch_build_sig) - 1;
            memcpy(t_fetch_build_sig, sig, n);
            t_fetch_build_sig[n] = '\0';
        }
    }
    if (from > 0 && (strncmp(head, "HTTP/1.0 416", 12) == 0 || strncmp(head, "HTTP/1.1 416", 12) == 0)) {
        close(fd);
        return -9;
    }
    if (!whole && !(rest && from > 0)) {
        close(fd);
        return -2;
    }
    if (whole && from > 0) {
        log_line("transfer: %s:%d sent the full file instead of resuming; restarting %s",
                 host, port, dest);
        from = 0;
    }
    const char *cl = strcasestr(head, "Content-Length:");
    if (!cl) {
        log_line("transfer: %s:%d response missing Content-Length", host, port);
        close(fd);
        return -7;
    }
    const long long length = strtoll(cl + 15, NULL, 10);
    if (length <= 0) {
        log_line("transfer: %s:%d invalid Content-Length: %s", host, port, cl + 15);
        close(fd);
        return -7;
    }
    const long long before_free = disk_free_bytes(dest);
    if (before_free >= 0 && path_under(dest, g_cfg.models_dir) &&
        (before_free < length || length >= (64ll << 20))) {
        char target[MAX_PATH_LEN];
        snprintf(target, sizeof(target), "%s", dest);
        const size_t dlen = strlen(target);
        if (dlen > 5 && strcmp(target + dlen - 5, ".part") == 0) target[dlen - 5] = '\0';
        slice_make_room((unsigned long long)length, target, NULL, 0);
    }
    const long long free_bytes = disk_free_bytes(dest);
    *total = length;
    if (free_bytes >= 0 && free_bytes < length) {
        log_line("transfer: not enough disk space for %s (%lld bytes free, need %lld)",
                 dest, free_bytes, length);
        close(fd);
        return -11;
    }
    if (from > 0) {
        const char *cr = strcasestr(head, "Content-Range:");
        long long a = -1, b = -1, size = -1;
        if (cr) sscanf(cr + 14, " bytes %lld-%lld/%lld", &a, &b, &size);
        if (a != from || size <= 0 || size != read_part_total(sidecar) ||
            length != size - from) {
            log_line("transfer: %s:%d returned a different file when resuming %s "
                     "(bytes %lld-%lld/%lld); restarting", host, port, dest, a, b, size);
            close(fd);
            return -9;
        }
        *total = size;
    } else {
        write_part_total(sidecar, *total);
    }

    FILE *out = fopen(dest, from > 0 ? "ab" : "wb");
    if (!out) { close(fd); return -3; }
    char chunk[65536];
    *have = from;
    pthread_mutex_lock(&g_pull.mu);
    g_pull.total = *total;
    g_pull.have = *have;
    g_pull.percent = (int)((*have * 100) / *total);
    g_pull.bytes_per_second = 0;
    g_pull.rate_at = now_sec();
    g_pull.rate_have = *have;
    pthread_mutex_unlock(&g_pull.mu);
    int idle_ticks = 0;
    for (;;) {
        if (cancel && *cancel) { fclose(out); close(fd); return -4; }
        if (sidecar && g_pull.reroute) { fclose(out); close(fd); return -10; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        const int pr = poll(&pfd, 1, 100);
        if (pr == 0) {
            if (++idle_ticks >= 300) break;
            continue;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        idle_ticks = 0;
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) break;
        if (fwrite(chunk, 1, (size_t)n, out) != (size_t)n) {
            log_line("transfer: write failed for %s (%s) after %lld/%lld bytes",
                     dest, strerror(errno), *have, *total);
            fclose(out);
            close(fd);
            return -5;
        }
        *have += n;
        pthread_mutex_lock(&g_pull.mu);
        g_pull.have = *have;
        g_pull.percent = (int)((*have * 100) / *total);
        snprintf(g_pull.stage, sizeof(g_pull.stage), "receiving");
        const double at = now_sec();
        if (at - g_pull.rate_at >= 2.0) {
            g_pull.bytes_per_second =
                (long long)((double)(*have - g_pull.rate_have) / (at - g_pull.rate_at));
            g_pull.rate_at = at;
            g_pull.rate_have = *have;
        }
        pthread_mutex_unlock(&g_pull.mu);
    }
    fclose(out);
    close(fd);
    if (*total > 0 && *have != *total) {
        log_line("transfer: %s ended early (%lld/%lld bytes received)",
                 dest, *have, *total);
        errno = EIO;
        return -6;
    }
    return 0;
}
