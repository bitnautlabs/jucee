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

#include "setup.h"

#include "access.h"

#include "cluster.h"

#include "console.h"

#include "launch.h"

#include "supervisor.h"

#include "update.h"

#include "util.h"

#define SSH_SEEN_MAX 64

static pthread_mutex_t g_ssh_seen_mu = PTHREAD_MUTEX_INITIALIZER;

static char g_ssh_seen[SSH_SEEN_MAX][128];

static int g_ssh_seen_n = 0;

#define LAN_SEEN_MAX 64

typedef struct {
    char name[128];
    char model[48];
    unsigned char sources;
    bool checked;
    bool is_mac;
} lan_seen_entry;

static pthread_mutex_t g_lan_seen_mu = PTHREAD_MUTEX_INITIALIZER;

static lan_seen_entry g_lan_seen[LAN_SEEN_MAX];

static int g_lan_seen_n = 0;

pthread_mutex_t g_account_mu = PTHREAD_MUTEX_INITIALIZER;

#define THUNDERBOLT_SCRIPT "/Applications/Jucee.app/Contents/Resources/installer/jucee-thunderbolt-setup.sh"

#define THUNDERBOLT_CHECK_EVERY 60

#define THUNDERBOLT_CHECK_RETRY 30

int g_tb_ready = -1;

static pthread_mutex_t g_wiz_mu = PTHREAD_MUTEX_INITIALIZER;

static wizard_add g_wiz;

static char g_wiz_unkeyed_note[512];

static char g_wiz_shown_host[256];

static char g_wiz_shown_line[1024];

static char g_wiz_shown_print[160];

#define WIZ_SHOWN_MAX 32

typedef struct { char host[256], line[1024], print[160]; } sup_g_wiz_shown;

static sup_g_wiz_shown g_wiz_shown[WIZ_SHOWN_MAX];

static int g_wiz_shown_next;

#define TB_MACS_MAX 32

typedef struct {
    char host[256], name[128], line[1024];
    char state[12], said[400];
} thunderbolt_mac;

typedef struct {
    bool active, done;
    char user[64], password[256], token[33];
    int n;
    thunderbolt_mac macs[TB_MACS_MAX];
} sup_g_tb;

static sup_g_tb g_tb;

#define JOIN_TTL 300.0

typedef struct {
    bool active;
    double at;
    char host[256], name[128], said[256], state[16];
    int port;
    SecKeyRef priv;
    uint8_t mine[65], theirs[65], z[32], commit[32];
    bool have_z;
    char code[8];
} join_side;

static pthread_mutex_t g_join_mu = PTHREAD_MUTEX_INITIALIZER;

static join_side g_join_out;

static join_side g_join_in;

void *thunderbolt_check_loop(void *arg);
void ssh_browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                             DNSServiceErrorType err, const char *name, const char *regtype,
                             const char *domain, void *context);
void cluster_leave_here(void);
static bool wizard_name_ok(const char *s, bool host);
int wizard_run(char *const argv[], char *const extra_env[], const char *in, buf *out, double timeout_s);
void wizard_last_line(const buf *out, char *line, size_t cap);
static bool wizard_hostkey(const char *host, char *line, size_t line_cap, char *print, size_t print_cap,
                           char *why, size_t why_cap);
static void wizard_say(const char *step, const char *said, bool done, bool ok);
bool wizard_own_key(char hex[65], bool *made);
static void wizard_drop_key_if(const char *expected_hex);
static void *wizard_add_thread(void *arg);
static void thunderbolt_all_set(int i, const char *state, const char *said);
static void *thunderbolt_all_thread(void *arg);
static void thunderbolt_all_status(buf *b);
static void thunderbolt_all_route(int fd, const char *method, const char *body);
static void account_route(int fd, const char *method, const char *body);
bool wizard_route(int fd, const char *method, const char *path, const char *query, const char *body);
static void join_clear(join_side *j);
static SecKeyRef join_keypair(uint8_t pub[65]);
static bool join_secret(SecKeyRef priv, const uint8_t theirs[65], uint8_t z[32]);
static void join_code(const uint8_t adder[65], const uint8_t joiner[65], const uint8_t z[32], char out[8]);
static void join_seal(const uint8_t z[32], const uint8_t adder[65], const uint8_t joiner[65],
                      const uint8_t ct[32], uint8_t pad[32], uint8_t mac[32]);
void remote_ip(int fd, char *out, size_t cap);
bool join_route(int fd, const char *method, const char *path, const char *body);
int wizard_askpass_main(void);

void *thunderbolt_check_loop(void *arg) {
    (void)arg;
    char exe[MAX_PATH_LEN], real[MAX_PATH_LEN], script[MAX_PATH_LEN] = "";
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) == 0 && realpath(exe, real)) {
        char *slash = strrchr(real, '/');
        if (slash) *slash = '\0';
        snprintf(script, sizeof(script), "%s/../installer/jucee-thunderbolt-setup.sh", real);
    }
    for (;;) {
        int ready = -1;
        struct stat st;
        if (script[0] && stat(script, &st) == 0) {
            char *const a[] = {"/bin/bash", script, "--check", NULL};
            buf out = {0};
            const int rc = wizard_run(a, NULL, NULL, &out, 30.0);
            buf_free(&out);
            ready = rc == 0 ? 1 : rc == 1 ? 0 : -1;
            const int was = __atomic_exchange_n(&g_tb_ready, ready, __ATOMIC_RELAXED);
            if (was != ready) log_line("thunderbolt: %s", ready == 1 ? "set up" : ready == 0 ? "not set up" : "unknown");
        }
        sleep(ready == 1 ? THUNDERBOLT_CHECK_EVERY : THUNDERBOLT_CHECK_RETRY);
    }
    return NULL;
}

void ssh_browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                             DNSServiceErrorType err, const char *name, const char *regtype,
                             const char *domain, void *context) {
    (void)sd; (void)iface; (void)regtype; (void)domain; (void)context;
    if (err != kDNSServiceErr_NoError || !name || !name[0]) return;
    pthread_mutex_lock(&g_ssh_seen_mu);
    int at = -1;
    for (int i = 0; i < g_ssh_seen_n; i++)
        if (strcmp(g_ssh_seen[i], name) == 0) at = i;
    if ((flags & kDNSServiceFlagsAdd) && at < 0 && g_ssh_seen_n < SSH_SEEN_MAX)
        snprintf(g_ssh_seen[g_ssh_seen_n++], sizeof(g_ssh_seen[0]), "%s", name);
    else if (!(flags & kDNSServiceFlagsAdd) && at >= 0)
        memmove(g_ssh_seen[at], g_ssh_seen[at + 1], (size_t)(--g_ssh_seen_n - at) * sizeof(g_ssh_seen[0]));
    pthread_mutex_unlock(&g_ssh_seen_mu);
}

void lan_browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                             DNSServiceErrorType err, const char *name, const char *regtype,
                             const char *domain, void *context) {
    (void)sd; (void)iface; (void)regtype; (void)domain;
    if (err != kDNSServiceErr_NoError || !name || !name[0]) return;
    const unsigned char bit = (unsigned char)((uintptr_t)context & 0xffu);
    pthread_mutex_lock(&g_lan_seen_mu);
    int at = -1;
    for (int i = 0; i < g_lan_seen_n; i++)
        if (strcmp(g_lan_seen[i].name, name) == 0) at = i;
    if (flags & kDNSServiceFlagsAdd) {
        if (at >= 0) {
            g_lan_seen[at].sources |= bit;
        } else if (g_lan_seen_n < LAN_SEEN_MAX) {
            lan_seen_entry *e = &g_lan_seen[g_lan_seen_n++];
            memset(e, 0, sizeof(*e));
            snprintf(e->name, sizeof(e->name), "%s", name);
            e->sources = bit;
        }
    } else if (at >= 0) {
        g_lan_seen[at].sources &= (unsigned char)~bit;
        if (g_lan_seen[at].sources == 0)
            memmove(&g_lan_seen[at], &g_lan_seen[at + 1],
                    (size_t)(--g_lan_seen_n - at) * sizeof(g_lan_seen[0]));
    }
    pthread_mutex_unlock(&g_lan_seen_mu);
}

void cluster_leave_here(void) {
    char path[MAX_PATH_LEN];
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(path, sizeof(path), "%.*s/cluster.key", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(path, sizeof(path), "cluster.key");
    unlink(path);
    cluster_epoch_path(path, sizeof(path));
    unlink(path);
    api_key_path(path, sizeof(path));
    unlink(path);
    pthread_mutex_lock(&g_account_mu);
    if (g_account.status[0]) snprintf(g_account.cluster, sizeof(g_account.cluster), "none");
    pthread_mutex_unlock(&g_account_mu);
    log_line("cluster: API key cleared; trusting local network");
}

static bool wizard_name_ok(const char *s, bool host) {
    if (!s || !s[0] || s[0] == '-' || strlen(s) > 200) return false;
    for (const char *c = s; *c; c++) {
        const bool ok = isalnum((unsigned char)*c) || *c == '.' || *c == '-' || *c == '_' ||
                        (host && *c == ':');
        if (!ok) return false;
    }
    return true;
}

int wizard_run(char *const argv[], char *const extra_env[], const char *in, buf *out, double timeout_s) {
    extern char **environ;
    int n_env = 0, n_extra = 0;
    while (environ && environ[n_env]) n_env++;
    while (extra_env && extra_env[n_extra]) n_extra++;
    char **envp = calloc((size_t)(n_env + n_extra + 1), sizeof(char *));
    if (!envp) return -1;
    int k = 0;
    for (int i = 0; i < n_env; i++) envp[k++] = environ[i];
    for (int i = 0; i < n_extra; i++) envp[k++] = extra_env[i];
    envp[k] = NULL;
    int in_fds[2], out_fds[2];
    if (pipe(in_fds) != 0) { free(envp); return -1; }
    if (pipe(out_fds) != 0) { close(in_fds[0]); close(in_fds[1]); free(envp); return -1; }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_fds[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&fa, out_fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&fa, out_fds[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&fa, in_fds[1]);
    posix_spawn_file_actions_addclose(&fa, out_fds[0]);
    posix_spawn_file_actions_addclose(&fa, in_fds[0]);
    posix_spawn_file_actions_addclose(&fa, out_fds[1]);
    pid_t pid = -1;
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
    const int rc = posix_spawnp(&pid, argv[0], &fa, &attr, argv, envp);
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&fa);
    free(envp);
    close(in_fds[0]);
    close(out_fds[1]);
    if (rc != 0) { close(in_fds[1]); close(out_fds[0]); return -1; }
    if (in && in[0]) (void)!write(in_fds[1], in, strlen(in));
    close(in_fds[1]);
    char chunk[4096];
    const double until = now_sec() + timeout_s;
    bool late = false;
    for (;;) {
        const double left = until - now_sec();
        if (left <= 0) { late = true; break; }
        struct pollfd pfd = {out_fds[0], POLLIN, 0};
        const int r = poll(&pfd, 1, (int)(left * 1000.0) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { late = r == 0; break; }
        const ssize_t got = read(out_fds[0], chunk, sizeof(chunk) - 1);
        if (got <= 0) break;
        chunk[got] = '\0';
        if (out && out->len < 65536) buf_puts(out, chunk);
    }
    close(out_fds[0]);
    if (late) kill(pid, SIGKILL);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return late ? -1 : (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
}

void wizard_last_line(const buf *out, char *line, size_t cap) {
    line[0] = '\0';
    if (!out || !out->ptr) return;
    const char *s = out->ptr;
    const char *best = NULL;
    size_t best_n = 0;
    while (*s) {
        const size_t n = strcspn(s, "\n");
        if (n > 0) { best = s; best_n = n; }
        s += n;
        if (*s == '\n') s++;
    }
    if (best) snprintf(line, cap, "%.*s", (int)(best_n < cap - 1 ? best_n : cap - 1), best);
}

static bool wizard_hostkey(const char *host, char *line, size_t line_cap, char *print, size_t print_cap,
                           char *why, size_t why_cap) {
    char *const scan[] = {"ssh-keyscan", "-T", "5", "-t", "ed25519", (char *)host, NULL};
    buf out = {0};
    (void)wizard_run(scan, NULL, NULL, &out, 12.0);
    line[0] = print[0] = '\0';
    for (const char *s = out.ptr ? out.ptr : ""; *s; ) {
        const size_t n = strcspn(s, "\n");
        if (s[0] != '#' && n < line_cap && memmem(s, n, " ssh-ed25519 ", 13)) {
            snprintf(line, line_cap, "%.*s", (int)n, s);
            break;
        }
        s += n;
        if (*s == '\n') s++;
    }
    const bool answered_ssh = out.ptr && strstr(out.ptr, "SSH-") != NULL;
    buf_free(&out);
    if (!line[0]) {
        snprintf(why, why_cap, answered_ssh
                                   ? "That Mac answered without an ed25519 key this machine can check."
                                   : "That Mac didn't answer over Remote Login. Check that it's on and reachable.");
        return false;
    }
    char *const keygen[] = {"ssh-keygen", "-l", "-f", "-", NULL};
    char in[1100];
    snprintf(in, sizeof(in), "%s\n", line);
    buf fp = {0};
    const int krc = wizard_run(keygen, NULL, in, &fp, 5.0);
    const char *sha = fp.ptr ? strstr(fp.ptr, "SHA256:") : NULL;
    if (krc != 0 || !sha) {
        buf_free(&fp);
        snprintf(why, why_cap, "The key that Mac answered with could not be read.");
        return false;
    }
    snprintf(print, print_cap, "%.*s", (int)strcspn(sha, " \n"), sha);
    buf_free(&fp);
    return true;
}

static void wizard_say(const char *step, const char *said, bool done, bool ok) {
    pthread_mutex_lock(&g_wiz_mu);
    snprintf(g_wiz.step, sizeof(g_wiz.step), "%s", step);
    snprintf(g_wiz.said, sizeof(g_wiz.said), "%s", said ? said : "");
    if (done) {
        g_wiz.done = true;
        g_wiz.ok = ok;
        g_wiz.active = false;
        memset(g_wiz.password, 0, sizeof(g_wiz.password));
        g_wiz.token[0] = '\0';
    }
    pthread_mutex_unlock(&g_wiz_mu);
    log_line("wizard: %s %s%s%s", g_wiz.host, step, said && said[0] ? ": " : "", said ? said : "");
}

bool wizard_own_key(char hex[65], bool *made) {
    uint8_t key[32];
    if (made) *made = false;
    if (!cluster_key(key)) {
        arc4random_buf(key, sizeof(key));
        if (cluster_key_write(key)) {
            if (made) *made = true;
            log_line("wizard: generated cluster key");
        } else if (!cluster_key(key)) {
            memset(key, 0, sizeof(key));
            return false;
        }
    }
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", key[i]);
    memset(key, 0, sizeof(key));
    return true;
}

static void wizard_drop_key_if(const char *expected_hex) {
    char path[MAX_PATH_LEN];
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(path, sizeof(path), "%.*s/cluster.key", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(path, sizeof(path), "cluster.key");
    if (expected_hex && expected_hex[0]) {
        uint8_t now[32];
        char now_hex[65];
        if (!cluster_key(now)) return;
        hex_of(now, 32, now_hex);
        memset(now, 0, sizeof(now));
        const bool same = timingsafe_bcmp(now_hex, expected_hex, 64) == 0;
        memset(now_hex, 0, sizeof(now_hex));
        if (!same) return;
    }
    if (unlink(path) == 0) log_line("wizard: setup didn't finish; reverted new cluster key");
}

typedef struct {
    char name[128];
    char host[256];
    char ip[64];
    int port;
} unkeyed_peer;

static int wizard_snapshot_unkeyed_peers(const char *skip_host, int skip_port, unkeyed_peer *out, int cap) {
    if (!out || cap <= 0) return 0;
    const bool skip_ours = skip_host && skip_host[0] ? local_address_is_ours(skip_host) : false;
    int n = 0;
    pthread_mutex_lock(&g_peers_mu);
    for (int i = 0; i < g_peer_count && n < cap; i++) {
        const peer *p = &g_peers[i];
        if (!p->answered || p->offline) continue;
        if (p->node_id[0] && g_node.node_id[0] && strcmp(p->node_id, g_node.node_id) == 0) continue;
        if (skip_host && skip_host[0] && (skip_port <= 0 || p->port == skip_port) &&
            peer_named_by(p, skip_host, skip_ours))
            continue;
        if (!p->supervisor[0] || !strstr(p->supervisor, "\"clusterKeyed\":false")) continue;
        const char *phost = p->host[0] ? p->host : p->ip;
        if (!phost[0]) continue;
        snprintf(out[n].name, sizeof(out[n].name), "%s", p->name[0] ? p->name : phost);
        snprintf(out[n].host, sizeof(out[n].host), "%s", phost);
        snprintf(out[n].ip, sizeof(out[n].ip), "%s", p->ip);
        out[n].port = p->port;
        n++;
    }
    pthread_mutex_unlock(&g_peers_mu);
    return n;
}

static bool wizard_try_ssh_key_peer(const unkeyed_peer *ep, const char *ours) {
    if (!ep || !ours || strlen(ours) != 64) return false;
    const struct passwd *pw = getpwuid(getuid());
    const char *me = pw && pw->pw_name ? pw->pw_name : "";
    if (!me[0] || !wizard_name_ok(me, false)) return false;
    char state[MAX_PATH_LEN];
    state_dir(state, sizeof(state));
    if (!state[0] || strchr(state, '"')) return false;
    const char *home = getenv("HOME");
    char o_known[MAX_PATH_LEN * 2 + 64];
    if (home && home[0] && !strchr(home, '"'))
        snprintf(o_known, sizeof(o_known), "UserKnownHostsFile=\"%s/known_hosts\" \"%s/.ssh/known_hosts\"", state, home);
    else
        snprintf(o_known, sizeof(o_known), "UserKnownHostsFile=\"%s/known_hosts\"", state);
    const char *cands[2] = {ep->host, (ep->ip[0] && strcmp(ep->ip, ep->host) != 0) ? ep->ip : NULL};
    for (int c = 0; c < 2; c++) {
        const char *h = cands[c];
        if (!h || !h[0] || !wizard_name_ok(h, true)) continue;
        char target[340];
        snprintf(target, sizeof(target), "%s@%s", me, h);
        char *const a[] = {
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", o_known,
            "-o", "PasswordAuthentication=no", "-o", "KbdInteractiveAuthentication=no",
            "-o", "ConnectTimeout=5", target,
            "umask 077; IFS= read -r k && [ ${#k} -eq 64 ] && mkdir -p ~/.jucee && "
            "if [ ! -f ~/.jucee/cluster.key ]; then printf '%s\\n' \"$k\" > ~/.jucee/cluster.key.new && "
            "mv -f ~/.jucee/cluster.key.new ~/.jucee/cluster.key && echo keyed-ok; "
            "elif [ \"$(head -c 64 ~/.jucee/cluster.key 2>/dev/null)\" = \"$k\" ]; then echo keyed-ok; fi",
            NULL
        };
        char in[68];
        snprintf(in, sizeof(in), "%s\n", ours);
        buf out = {0};
        const int rc = wizard_run(a, NULL, in, &out, 15.0);
        memset(in, 0, sizeof(in));
        const bool keyed = rc == 0 && out.ptr && strstr(out.ptr, "keyed-ok") != NULL;
        buf_free(&out);
        if (keyed) {
            log_line("wizard: propagated new cluster key to existing peer %s over trusted SSH", ep->name);
            if (cluster_epoch() > 0 && ep->port > 0) {
                buf msg = {0};
                api_key_message(&msg, cluster_epoch());
                (void)peer_post(ep->ip[0] ? ep->ip : ep->host, ep->port, "/cluster/apikey/epoch", msg.ptr, NULL);
                buf_free(&msg);
            }
            return true;
        }
    }
    return false;
}

static void wizard_propagate_unkeyed_peers(const unkeyed_peer *peers, int count, const char *ours,
                                           char *note, size_t note_cap) {
    if (note && note_cap) note[0] = '\0';
    if (!peers || count <= 0) return;
    char missed_names[384] = "";
    char first_missed[128] = "";
    int missed = 0;
    for (int i = 0; i < count; i++) {
        if (wizard_try_ssh_key_peer(&peers[i], ours)) continue;
        if (missed == 0) snprintf(first_missed, sizeof(first_missed), "%s", peers[i].name);
        const size_t used = strlen(missed_names);
        if (used + strlen(peers[i].name) + 3 < sizeof(missed_names))
            snprintf(missed_names + used, sizeof(missed_names) - used, "%s%s", missed ? ", " : "", peers[i].name);
        missed++;
    }
    peers_wake_probe();
    if (missed > 0) {
        log_line("wizard: existing peer(s) still need cluster key via Add machines: %s", missed_names);
        if (note && note_cap) {
            if (missed == 1)
                snprintf(note, note_cap,
                         "%s still has no cluster key. Open Add machines and click Secure next to %s so it stays connected.",
                         first_missed, first_missed);
            else
                snprintf(note, note_cap,
                         "%s still have no cluster key. Open Add machines and click Secure next to each Mac so they stay connected.",
                         missed_names);
        }
    }
}

static void *wizard_add_thread(void *arg) {
    (void)arg;
    char host[256], user[64], keyline[1024], token[33], password[256];
    pthread_mutex_lock(&g_wiz_mu);
    snprintf(password, sizeof(password), "%s", g_wiz.password);
    snprintf(host, sizeof(host), "%s", g_wiz.host);
    snprintf(user, sizeof(user), "%s", g_wiz.user);
    snprintf(keyline, sizeof(keyline), "%s", g_wiz.keyline);
    snprintf(token, sizeof(token), "%s", g_wiz.token);
    pthread_mutex_unlock(&g_wiz_mu);
    char state[MAX_PATH_LEN], known[MAX_PATH_LEN], control[MAX_PATH_LEN];
    state_dir(state, sizeof(state));
    snprintf(known, sizeof(known), "%s/known_hosts", state);
    snprintf(control, sizeof(control), "%s/ssh-%%C", state);
    {
        buf have = {0};
        const bool pinned = read_file(known, &have) && have.ptr && strstr(have.ptr, keyline);
        buf_free(&have);
        FILE *kh = pinned ? NULL : fopen(known, "a");
        if (kh) { fprintf(kh, "%s\n", keyline); fclose(kh); }
        else if (!pinned) { wizard_say("contact", "the host key could not be pinned", true, false); return NULL; }
    }
    char exe[MAX_PATH_LEN], real[MAX_PATH_LEN];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0 || !realpath(exe, real)) {
        wizard_say("contact", "this program could not find itself to answer ssh's password prompt", true, false);
        return NULL;
    }
    char e_askpass[MAX_PATH_LEN + 16], e_token[64], e_port[48];
    snprintf(e_askpass, sizeof(e_askpass), "SSH_ASKPASS=%s", real);
    snprintf(e_token, sizeof(e_token), "JUCEE_ASKPASS_TOKEN=%s", token);
    snprintf(e_port, sizeof(e_port), "JUCEE_ASKPASS_PORT=%d", g_cfg.port);
    char *const env[] = {e_askpass, "SSH_ASKPASS_REQUIRE=force", e_token, e_port, NULL};
    char o_known[MAX_PATH_LEN + 24], o_control[MAX_PATH_LEN + 16], target[340];
    snprintf(o_known, sizeof(o_known), "UserKnownHostsFile=%s", known);
    snprintf(o_control, sizeof(o_control), "ControlPath=%s", control);
    snprintf(target, sizeof(target), "%s@%s", user, host);
#define WIZ_OPTS "-o", "StrictHostKeyChecking=yes", "-o", o_known, "-o", "ControlMaster=auto", "-o", o_control, \
                 "-o", "ControlPersist=120", "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=10"
    buf out = {0};
    char line[400];
    bool ok = false;
    bool made_key = false, key_there = false;
    wizard_say("contact", "", false, false);
    {
        char *const a[] = {"ssh", WIZ_OPTS, target,
                           "uname -s; test -d /Applications/Jucee.app && echo has-jucee; "
                           "test -f ~/.jucee/cluster.key && echo keyed; exit 0", NULL};
        const int rc = wizard_run(a, env, NULL, &out, 60.0);
        if (rc != 0) {
            wizard_last_line(&out, line, sizeof(line));
            wizard_say("contact", line[0] ? line : "The login was refused.", true, false);
            goto done;
        }
    }
    const bool has_jucee = out.ptr && strstr(out.ptr, "has-jucee");
    const bool keyed_there = out.ptr && strstr(out.ptr, "keyed");
    pthread_mutex_lock(&g_wiz_mu);
    g_wiz.has_jucee = has_jucee ? 1 : 0;
    pthread_mutex_unlock(&g_wiz_mu);
    if (!out.ptr || !strstr(out.ptr, "Darwin")) {
        wizard_say("contact", "That machine is not a Mac.", true, false);
        goto done;
    }
    char ours[65] = "";
    uint8_t key_bytes[32];
    const bool was_keyed = cluster_key(key_bytes);
    unkeyed_peer prev_unkeyed[PEER_MAX];
    const int prev_unkeyed_n = was_keyed ? 0 : wizard_snapshot_unkeyed_peers(host, g_cfg.port, prev_unkeyed, PEER_MAX);
    if (was_keyed) {
        hex_of(key_bytes, 32, ours);
        memset(key_bytes, 0, sizeof(key_bytes));
    }
    if (keyed_there) {
        bool same = false;
        if (was_keyed) {
            buf theirs = {0};
            char *const a[] = {"ssh", WIZ_OPTS, target, "cat ~/.jucee/cluster.key", NULL};
            const int rc = wizard_run(a, NULL, NULL, &theirs, 30.0);
            same = rc == 0 && theirs.ptr && strncmp(theirs.ptr, ours, 64) == 0;
            buf_free(&theirs);
        }
        if (!same) {
            memset(key_bytes, 0, sizeof(key_bytes));
            wizard_say("key", "That Mac is already in another cluster. Sign in to the same Apple Account in System Settings, or open Jucee on that Mac and add this Mac from Add machines.", true, false);
            goto done;
        }
    }
    if (!was_keyed && has_jucee) {
        arc4random_buf(key_bytes, sizeof(key_bytes));
        hex_of(key_bytes, 32, ours);
    } else if (!was_keyed) {
        memset(key_bytes, 0, sizeof(key_bytes));
    }
    if (!has_jucee) {
        wizard_say("copy", "", false, false);
        char archive[MAX_PATH_LEN], sum[80] = "";
        app_archive_path(archive, sizeof(archive));
        if (!archive[0] || !file_sha256(archive, sum, sizeof(sum))) {
            wizard_say("copy", "this machine has no app archive to give: it runs from a checkout", true, false);
            goto done;
        }
        char *const mk[] = {"ssh", WIZ_OPTS, target, "mkdir -p ~/.jucee/updates", NULL};
        buf_free(&out);
        if (wizard_run(mk, NULL, NULL, &out, 30.0) != 0) {
            wizard_last_line(&out, line, sizeof(line));
            wizard_say("copy", line, true, false);
            goto done;
        }
        char dest[400];
        snprintf(dest, sizeof(dest), "%s:.jucee/updates/Jucee.app.zip", target);
        char *const cp[] = {"scp", "-q", WIZ_OPTS, archive, dest, NULL};
        buf_free(&out);
        if (wizard_run(cp, NULL, NULL, &out, 600.0) != 0) {
            wizard_last_line(&out, line, sizeof(line));
            wizard_say("copy", line[0] ? line : "the copy did not finish", true, false);
            goto done;
        }
        char *const ck[] = {"ssh", WIZ_OPTS, target, "shasum -a 256 ~/.jucee/updates/Jucee.app.zip", NULL};
        buf_free(&out);
        if (wizard_run(ck, NULL, NULL, &out, 60.0) != 0 || !out.ptr || strncmp(out.ptr, sum, 64) != 0) {
            wizard_say("copy", "the copy there is not this machine's build (its SHA-256 differs)", true, false);
            goto done;
        }
        wizard_say("install", "", false, false);
        char *const in[] = {"ssh", WIZ_OPTS, target, "ditto -x -k ~/.jucee/updates/Jucee.app.zip /Applications/",
                            NULL};
        buf_free(&out);
        if (wizard_run(in, NULL, NULL, &out, 300.0) != 0) {
            wizard_say("install", "this login cannot write /Applications on that Mac: an administrator's can", true,
                       false);
            goto done;
        }
    }
    char unkeyed_note[512] = "";
    wizard_say("key", "", false, false);
    if (!was_keyed && has_jucee) {
        uint8_t raced[32];
        if (cluster_key(raced)) {
            hex_of(raced, 32, ours);
            memset(raced, 0, sizeof(raced));
        } else if (cluster_key_write(key_bytes)) {
            made_key = true;
            log_line("wizard: generated cluster key");
        } else if (cluster_key(raced)) {
            hex_of(raced, 32, ours);
            memset(raced, 0, sizeof(raced));
        } else {
            memset(key_bytes, 0, sizeof(key_bytes));
            wizard_say("key", "This machine's cluster key could not be made.", true, false);
            goto done;
        }
        memset(key_bytes, 0, sizeof(key_bytes));
    }
    if (ours[0]) {
        char *const a[] = {"ssh", WIZ_OPTS, target,
                           "umask 077; mkdir -p ~/.jucee && cat > ~/.jucee/cluster.key.new && "
                           "mv -f ~/.jucee/cluster.key.new ~/.jucee/cluster.key", NULL};
        char in[68];
        snprintf(in, sizeof(in), "%s\n", ours);
        buf_free(&out);
        const int rc = wizard_run(a, NULL, in, &out, 30.0);
        memset(in, 0, sizeof(in));
        if (rc != 0) {
            wizard_last_line(&out, line, sizeof(line));
            wizard_say("key", line[0] ? line : "The key could not be written there.", true, false);
            goto done;
        }
        key_there = true;
    }
    if (made_key && prev_unkeyed_n > 0)
        wizard_propagate_unkeyed_peers(prev_unkeyed, prev_unkeyed_n, ours, unkeyed_note, sizeof(unkeyed_note));
    wizard_say("thunderbolt", "", false, false);
    {
        const char *fw_cmd = password[0]
            ? "sudo -S -p '' /bin/bash \"$s\" --firewall >/dev/null 2>&1 || true; echo tb-ready; "
            : "sudo -n /bin/bash \"$s\" --firewall >/dev/null 2>&1 || true; echo tb-ready; ";
        char tb_cmd[768];
        snprintf(tb_cmd, sizeof(tb_cmd),
                 "s=/Applications/Jucee.app/Contents/Resources/installer/jucee-thunderbolt-setup.sh; "
                 "if /bin/bash \"$s\" --check >/dev/null 2>&1; then "
                 "%s"
                 "elif w=$(sudo -S -p '' /bin/bash \"$s\" --install '/Library/Application Support/Jucee' "
                 "2>&1); then echo tb-ready; "
                 "else printf 'tb-why %%s\\n' \"$(printf '%%s\\n' \"$w\" | tail -n 1)\"; fi; "
                 "r=$(rdma_ctl status 2>/dev/null) && echo \"rdma-ctl $r\"; "
                 "ibv_devices 2>/dev/null | grep -q rdma_ && echo rdma-listed; exit 0",
                 fw_cmd);
        char *const a[] = {"ssh", WIZ_OPTS, target, tb_cmd, NULL};
        char in[260];
        snprintf(in, sizeof(in), "%s\n", password);
        buf_free(&out);
        (void)wizard_run(a, NULL, in, &out, 120.0);
        memset(in, 0, sizeof(in));
        const bool ready = out.ptr && strstr(out.ptr, "tb-ready");
        const bool has_ctl = out.ptr && strstr(out.ptr, "rdma-ctl ");
        const bool rdma = out.ptr && strstr(out.ptr, "rdma-ctl enabled") && strstr(out.ptr, "rdma-listed");
        char why[200] = "";
        const char *w = out.ptr ? strstr(out.ptr, "tb-why ") : NULL;
        if (w) {
            w += 7;
            const size_t n = strcspn(w, "\n");
            snprintf(why, sizeof(why), "%.*s", (int)(n < sizeof(why) ? n : sizeof(why) - 1), w);
        }
        char said[640] = "";
        if (!ready)
            snprintf(said, sizeof(said), "Its Thunderbolt ports are not set up, so the app there asks for an "
                     "administrator's password when it starts.");
        if (!has_ctl)
            snprintf(said + strlen(said), sizeof(said) - strlen(said), "%sIt cannot pass data over Thunderbolt at "
                     "high speed: that needs macOS 26.2 and Thunderbolt 5.", said[0] ? " " : "");
        else if (!rdma)
            snprintf(said + strlen(said), sizeof(said) - strlen(said), "%sHigh-speed data over Thunderbolt is off "
                     "there. It is switched on once, in System Settings > Privacy & Security > Developer Tools on "
                     "macOS 27, or in macOS Recovery with rdma_ctl enable in its Terminal on macOS 26. Then restart.",
                     said[0] ? " " : "");
        pthread_mutex_lock(&g_wiz_mu);
        snprintf(g_wiz.thunderbolt, sizeof(g_wiz.thunderbolt), "%s", said);
        snprintf(g_wiz_unkeyed_note, sizeof(g_wiz_unkeyed_note), "%s", unkeyed_note);
        pthread_mutex_unlock(&g_wiz_mu);
    }
    wizard_say("start", "", false, false);
    {
        char *const a[] = {"ssh", WIZ_OPTS, target,
                           "open -g -a /Applications/Jucee.app --args --background --start-at-login", NULL};
        buf_free(&out);
        if (wizard_run(a, NULL, NULL, &out, 30.0) != 0) {
            wizard_say("start", "the app could not be opened there: no one is logged in on that Mac (one with no screen "
                       "needs automatic login)", true, false);
            goto done;
        }
    }
    for (int i = 0; i < 45 && !ok; i++) {
        char body[16384];
        if (http_get_body(host, g_cfg.port, "/supervisor", body, sizeof(body)) &&
            (key_there ? strstr(body, "\"clusterKeyed\":true")
                       : strstr(body, "\"clusterKeyed\":false")))
            ok = true;
        else {
            if (i == 4) {
                wizard_say("start", "Waiting for Jucee to answer... If a Local Network or Firewall prompt appeared "
                           "on that Mac's screen, click Allow.", false, false);
            }
            sleep(2);
        }
    }
    if (ok && cluster_epoch() > 0) {
        buf msg = {0};
        api_key_message(&msg, cluster_epoch());
        if (peer_post(host, g_cfg.port, "/cluster/apikey/epoch", msg.ptr, NULL) == 200)
            log_line("wizard: sent API key v%ld to %s", cluster_epoch(), host);
        buf_free(&msg);
    }
    wizard_say(ok ? "done" : "start",
               ok ? "" : "the app started there did not answer in 90 s (check its screen for a Local Network or Firewall Allow prompt)",
               true, ok);
done:
    if (made_key && !key_there) wizard_drop_key_if(ours);
    memset(key_bytes, 0, sizeof(key_bytes));
    {
        char *const a[] = {"ssh", "-o", o_control, "-O", "exit", target, NULL};
        buf_free(&out);
        (void)wizard_run(a, NULL, NULL, &out, 10.0);
    }
    buf_free(&out);
    memset(ours, 0, sizeof(ours));
    memset(password, 0, sizeof(password));
#undef WIZ_OPTS
    return NULL;
}

static void thunderbolt_all_set(int i, const char *state, const char *said) {
    pthread_mutex_lock(&g_wiz_mu);
    snprintf(g_tb.macs[i].state, sizeof(g_tb.macs[i].state), "%s", state);
    snprintf(g_tb.macs[i].said, sizeof(g_tb.macs[i].said), "%s", said ? said : "");
    pthread_mutex_unlock(&g_wiz_mu);
}

static void *thunderbolt_all_thread(void *arg) {
    (void)arg;
    char state[MAX_PATH_LEN], known[MAX_PATH_LEN];
    state_dir(state, sizeof(state));
    snprintf(known, sizeof(known), "%s/known_hosts.thunderbolt", state);
    char exe[MAX_PATH_LEN], real[MAX_PATH_LEN];
    uint32_t size = sizeof(exe);
    const bool found = _NSGetExecutablePath(exe, &size) == 0 && realpath(exe, real);
    char user[64], password[256];
    pthread_mutex_lock(&g_wiz_mu);
    snprintf(user, sizeof(user), "%s", g_tb.user);
    snprintf(password, sizeof(password), "%s", g_tb.password);
    const int n = g_tb.n;
    pthread_mutex_unlock(&g_wiz_mu);
    for (int i = 0; i < n; i++) {
        char host[256], line[1024], token[33];
        uint8_t raw[16];
        arc4random_buf(raw, sizeof(raw));
        pthread_mutex_lock(&g_wiz_mu);
        snprintf(host, sizeof(host), "%s", g_tb.macs[i].host);
        snprintf(line, sizeof(line), "%s", g_tb.macs[i].line);
        for (int k = 0; k < 16; k++) snprintf(g_tb.token + 2 * k, 3, "%02x", raw[k]);
        snprintf(token, sizeof(token), "%s", g_tb.token);
        snprintf(g_tb.macs[i].state, sizeof(g_tb.macs[i].state), "now");
        pthread_mutex_unlock(&g_wiz_mu);
        if (!found) {
            thunderbolt_all_set(i, "failed", "This program could not find itself to answer ssh's password prompt.");
            continue;
        }
        {
            FILE *kh = fopen(known, "w");
            if (!kh) { thunderbolt_all_set(i, "failed", "Its host key could not be pinned."); continue; }
            fprintf(kh, "%s\n", line);
            fclose(kh);
        }
        char e_askpass[MAX_PATH_LEN + 16], e_token[64], e_port[48];
        snprintf(e_askpass, sizeof(e_askpass), "SSH_ASKPASS=%s", real);
        snprintf(e_token, sizeof(e_token), "JUCEE_ASKPASS_TOKEN=%s", token);
        snprintf(e_port, sizeof(e_port), "JUCEE_ASKPASS_PORT=%d", g_cfg.port);
        char *const env[] = {e_askpass, "SSH_ASKPASS_REQUIRE=force", e_token, e_port, NULL};
        char o_known[MAX_PATH_LEN + 24], target[340];
        snprintf(o_known, sizeof(o_known), "UserKnownHostsFile=%s", known);
        snprintf(target, sizeof(target), "%s@%s", user, host);
        char *const a[] = {"ssh", "-o", "StrictHostKeyChecking=yes", "-o", o_known,
                           "-o", "GlobalKnownHostsFile=/dev/null", "-o", "NumberOfPasswordPrompts=1",
                           "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password,keyboard-interactive",
                           "-o", "ConnectTimeout=10", target,
                           "s=" THUNDERBOLT_SCRIPT "; "
                           "if /bin/bash \"$s\" --check >/dev/null 2>&1; then echo tb-ready; "
                           "elif w=$(sudo -S -p '' /bin/bash \"$s\" --install '/Library/Application Support/Jucee' "
                           "2>&1); then echo tb-ready; "
                           "else printf 'tb-why %s\\n' \"$(printf '%s\\n' \"$w\" | tail -n 1)\"; fi; exit 0", NULL};
        char in[260];
        snprintf(in, sizeof(in), "%s\n", password);
        buf out = {0};
        const int rc = wizard_run(a, env, in, &out, 120.0);
        memset(in, 0, sizeof(in));
        unlink(known);
        pthread_mutex_lock(&g_wiz_mu);
        g_tb.token[0] = '\0';
        pthread_mutex_unlock(&g_wiz_mu);
        char said[400] = "";
        const char *why = out.ptr ? strstr(out.ptr, "tb-why ") : NULL;
        if (out.ptr && strstr(out.ptr, "tb-ready")) {
            thunderbolt_all_set(i, "done", "");
            log_line("thunderbolt: set up on %s", host);
        } else if (!why && out.ptr && strstr(out.ptr, "Permission denied")) {
            thunderbolt_all_set(i, "login", "This login was refused there.");
        } else {
            if (why) {
                why += 7;
                snprintf(said, sizeof(said), "%.*s", (int)strcspn(why, "\n"), why);
            } else {
                wizard_last_line(&out, said, sizeof(said));
            }
            thunderbolt_all_set(i, "failed", said[0] ? said : (rc == 255 ? "That Mac did not answer over ssh." :
                                                             "The setup did not finish there."));
        }
        buf_free(&out);
    }
    pthread_mutex_lock(&g_wiz_mu);
    memset(g_tb.password, 0, sizeof(g_tb.password));
    g_tb.token[0] = '\0';
    g_tb.done = true;
    g_tb.active = false;
    pthread_mutex_unlock(&g_wiz_mu);
    memset(password, 0, sizeof(password));
    return NULL;
}

static void thunderbolt_all_status(buf *b) {
    pthread_mutex_lock(&g_wiz_mu);
    buf_printf(b, "{\"active\":%s,\"done\":%s,\"macs\":[", g_tb.active ? "true" : "false", g_tb.done ? "true" : "false");
    for (int i = 0; i < g_tb.n; i++) {
        buf_puts(b, i ? ",{\"host\":" : "{\"host\":");
        json_escape(b, g_tb.macs[i].host);
        buf_puts(b, ",\"name\":");
        json_escape(b, g_tb.macs[i].name);
        buf_puts(b, ",\"state\":");
        json_escape(b, g_tb.macs[i].state);
        buf_puts(b, ",\"said\":");
        json_escape(b, g_tb.macs[i].said);
        buf_puts(b, "}");
    }
    buf_puts(b, "]}");
    pthread_mutex_unlock(&g_wiz_mu);
}

static void thunderbolt_all_route(int fd, const char *method, const char *body) {
    if (strcmp(method, "GET") == 0) {
        buf b = {0};
        thunderbolt_all_status(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
        return;
    }
    if (strcmp(method, "POST") != 0) { respond_error(fd, 405, "method", "GET or POST"); return; }
    jv *req = jv_parse(body ? body : "");
    const char *user = jv_str(jv_get(req, "user"));
    const char *password = jv_str(jv_get(req, "password"));
    const jv *macs = jv_get(req, "macs");
    const int n = jv_len(macs);
    const char *refused = NULL;
    pthread_mutex_lock(&g_wiz_mu);
    if (g_tb.active || g_wiz.active) refused = "Another setup is running from this Mac. One at a time.";
    else if (!user || !wizard_name_ok(user, false) || !password || !password[0] || strlen(password) >= sizeof(g_tb.password))
        refused = "A login and its password are needed.";
    else if (n < 1 || n > TB_MACS_MAX) refused = "Name the Macs to set up.";
    thunderbolt_mac *chosen = calloc(TB_MACS_MAX, sizeof(*chosen));
    if (!chosen) refused = "The setup could not be started.";
    for (int i = 0; i < n && !refused; i++) {
        const jv *m = jv_at(macs, i);
        const char *host = jv_str(jv_get(m, "host"));
        const char *print = jv_str(jv_get(m, "fingerprint"));
        const char *name = jv_str(jv_get(m, "name"));
        if (!host || !wizard_name_ok(host, true) || !print) { refused = "Each Mac needs its host name and host key."; break; }
        const char *line = NULL;
        for (int k = 0; k < WIZ_SHOWN_MAX && !line; k++)
            if (g_wiz_shown[k].host[0] && !strcmp(g_wiz_shown[k].host, host) && !strcmp(g_wiz_shown[k].print, print))
                line = g_wiz_shown[k].line;
        if (!line) { refused = "A Mac's key was not the one shown. Ask for it again."; break; }
        snprintf(chosen[i].host, sizeof(chosen[i].host), "%s", host);
        snprintf(chosen[i].name, sizeof(chosen[i].name), "%s", name ? name : host);
        snprintf(chosen[i].line, sizeof(chosen[i].line), "%s", line);
        snprintf(chosen[i].state, sizeof(chosen[i].state), "later");
    }
    if (!refused) {
        memset(&g_tb, 0, sizeof(g_tb));
        g_tb.active = true;
        g_tb.n = n;
        memcpy(g_tb.macs, chosen, (size_t)TB_MACS_MAX * sizeof(*chosen));
        snprintf(g_tb.user, sizeof(g_tb.user), "%s", user);
        snprintf(g_tb.password, sizeof(g_tb.password), "%s", password);
    }
    pthread_mutex_unlock(&g_wiz_mu);
    {
        const jv *given = jv_get(req, "password");
        if (given && given->s) memset(given->s, 0, strlen(given->s));
    }
    jv_free(req);
    if (body) memset((char *)body, 0, strlen(body));
    free(chosen);
    if (refused) { respond_error(fd, 409, "thunderbolt_refused", refused); return; }
    pthread_t th;
    if (pthread_create(&th, NULL, thunderbolt_all_thread, NULL) != 0) {
        pthread_mutex_lock(&g_wiz_mu);
        memset(g_tb.password, 0, sizeof(g_tb.password));
        g_tb.active = false;
        pthread_mutex_unlock(&g_wiz_mu);
        respond_error(fd, 500, "thread", "The setup could not be started.");
        return;
    }
    pthread_detach(th);
    log_line("thunderbolt: setting up %d Mac(s) from here", n);
    buf b = {0};
    thunderbolt_all_status(&b);
    respond_json(fd, 202, &b);
    buf_free(&b);
}

static void account_route(int fd, const char *method, const char *body) {
    if (strcmp(method, "POST") != 0) { respond_error(fd, 405, "method", "POST"); return; }
    const bool app = g_app_token[0] && strlen(request_app_token) == 64 &&
                     timingsafe_bcmp(request_app_token, g_app_token, 64) == 0;
    memset(request_app_token, 0, sizeof(request_app_token));
    if (!app) {
        if (body) memset((char *)body, 0, strlen(body));
        respond_error(fd, 403, "app_only", "Only this Mac's Jucee app reports its Apple Account.");
        return;
    }
    char status[24] = "", hex[80] = "", proof[80] = "";
    json_field(body, "status", status, sizeof(status));
    json_field(body, "key", hex, sizeof(hex));
    json_field(body, "proof", proof, sizeof(proof));
    if (body) memset((char *)body, 0, strlen(body));
    static const char *const words[] = {"available", "noAccount", "restricted", "unavailable"};
    bool known = false;
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); i++) known = known || !strcmp(status, words[i]);
    uint8_t theirs[32], mine[32];
    const bool given = !strcmp(status, "available") && strlen(hex) == 64 && bytes_of_hex(hex, theirs, 32);
    memset(hex, 0, sizeof(hex));
    if (!known) {
        memset(theirs, 0, sizeof(theirs));
        respond_error(fd, 400, "bad_status", "The account's status is one of available, noAccount, restricted, unavailable.");
        return;
    }
    bool proof_ok = strlen(proof) == 64 || !proof[0];
    for (size_t i = 0; proof[i] && proof_ok; i++) {
        proof_ok = isxdigit((unsigned char)proof[i]) != 0;
        proof[i] = (char)tolower((unsigned char)proof[i]);
    }
    if (!proof_ok) {
        memset(theirs, 0, sizeof(theirs));
        respond_error(fd, 400, "bad_proof", "The account's proof is 64 hex digits.");
        return;
    }
    const bool keyed = cluster_key(mine);
    const char *cluster = keyed ? "mine" : "none";
    bool took = false;
    if (given && !keyed) {
        took = cluster_key_write(theirs);
        cluster = took ? "same" : "none";
    } else if (given) {
        cluster = timingsafe_bcmp(theirs, mine, 32) == 0 ? "same" : "other";
    }
    memset(theirs, 0, sizeof(theirs));
    memset(mine, 0, sizeof(mine));
    pthread_mutex_lock(&g_account_mu);
    snprintf(g_account.status, sizeof(g_account.status), "%s", status);
    snprintf(g_account.cluster, sizeof(g_account.cluster), "%s", cluster);
    snprintf(g_account.proof, sizeof(g_account.proof), "%s", proof);
    pthread_mutex_unlock(&g_account_mu);
    if (took) log_line("account: loaded cluster key from Apple Account");
    buf b = {0};
    buf_puts(&b, "{\"status\":");
    json_escape(&b, status);
    buf_puts(&b, ",\"cluster\":");
    json_escape(&b, cluster);
    buf_puts(&b, "}");
    respond_json(fd, 200, &b);
    buf_free(&b);
}

bool wizard_route(int fd, const char *method, const char *path, const char *query, const char *body) {
    const bool candidates = strcmp(path, "/cluster/candidates") == 0;
    const bool hostkey = strcmp(path, "/cluster/hostkey") == 0;
    const bool add = strcmp(path, "/cluster/add") == 0;
    const bool askpass = strcmp(path, "/cluster/askpass") == 0;
    const bool thunderbolt = strcmp(path, "/cluster/thunderbolt") == 0;
    const bool account = strcmp(path, "/cluster/account") == 0;
    if (!candidates && !hostkey && !add && !askpass && !thunderbolt && !account) return false;
    if (!peer_is_loopback(fd)) {
        respond_error(fd, 403, "own_window_only", "Machines are added only from this machine's own window.");
        return true;
    }
    if (askpass) {
        char token[48] = "";
        json_field(body, "token", token, sizeof(token));
        char password[256] = "";
        pthread_mutex_lock(&g_wiz_mu);
        const bool good = token[0] && g_wiz.token[0] && strlen(token) == strlen(g_wiz.token) &&
                          timingsafe_bcmp(token, g_wiz.token, strlen(token)) == 0;
        if (good) {
            snprintf(password, sizeof(password), "%s", g_wiz.password);
            memset(g_wiz.password, 0, sizeof(g_wiz.password));
            g_wiz.token[0] = '\0';
        }
        const bool good_tb = !good && token[0] && g_tb.token[0] && strlen(token) == strlen(g_tb.token) &&
                             timingsafe_bcmp(token, g_tb.token, strlen(token)) == 0;
        if (good_tb) {
            snprintf(password, sizeof(password), "%s", g_tb.password);
            g_tb.token[0] = '\0';
        }
        pthread_mutex_unlock(&g_wiz_mu);
        if (!good && !good_tb) respond_error(fd, 403, "askpass_used", "That prompt was already used.");
        else respond(fd, 200, "text/plain; charset=utf-8", password, strlen(password));
        memset(password, 0, sizeof(password));
        return true;
    }
    if (thunderbolt) {
        thunderbolt_all_route(fd, method, body);
        return true;
    }
    if (account) {
        account_route(fd, method, body);
        return true;
    }
    if (candidates) {
        buf b = {0};
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        buf_printf(&b, "{\"clusterKeyed\":%s,", keyed ? "true" : "false");
        const struct passwd *pw = getpwuid(getuid());
        if (pw && pw->pw_name) {
            buf_puts(&b, "\"user\":");
            json_escape(&b, pw->pw_name);
            buf_puts(&b, ",");
        }
        buf_puts(&b, "\"remoteLogin\":[");
        char names[SSH_SEEN_MAX][128];
        pthread_mutex_lock(&g_ssh_seen_mu);
        const int n = g_ssh_seen_n;
        memcpy(names, g_ssh_seen, sizeof(names));
        pthread_mutex_unlock(&g_ssh_seen_mu);
        int listed = 0;
        for (int i = 0; i < n; i++) {
            found_service f;
            const bool got = mdns_resolve(names[i], "_ssh._tcp", NULL, 0, &f);
            if (got && host_is_local(f.host)) continue;
            char model[48];
            if (!mdns_is_mac(names[i], model)) continue;
            buf_puts(&b, listed++ ? ",{\"name\":" : "{\"name\":");
            json_escape(&b, names[i]);
            buf_puts(&b, ",\"host\":");
            json_escape(&b, got ? f.host : "");
            if (model[0]) {
                buf_puts(&b, ",\"model\":");
                json_escape(&b, model);
            }
            buf_puts(&b, "}");
        }
        buf_puts(&b, "],\"nearby\":[");
        lan_seen_entry lan[LAN_SEEN_MAX];
        pthread_mutex_lock(&g_lan_seen_mu);
        const int ln = g_lan_seen_n;
        memcpy(lan, g_lan_seen, (size_t)ln * sizeof(lan[0]));
        pthread_mutex_unlock(&g_lan_seen_mu);
        int near_listed = 0;
        for (int i = 0; i < ln; i++) {
            if (g_node.friendly_name[0] && strcmp(lan[i].name, g_node.friendly_name) == 0) continue;
            bool in_ssh = false;
            for (int j = 0; j < n; j++) {
                if (strcmp(names[j], lan[i].name) == 0) { in_ssh = true; break; }
            }
            if (in_ssh) continue;
            if (!lan[i].checked) {
                char model[48];
                lan[i].is_mac = mdns_is_mac(lan[i].name, model);
                snprintf(lan[i].model, sizeof(lan[i].model), "%s", model);
                lan[i].checked = true;
                pthread_mutex_lock(&g_lan_seen_mu);
                for (int k = 0; k < g_lan_seen_n; k++) {
                    if (strcmp(g_lan_seen[k].name, lan[i].name) == 0) {
                        g_lan_seen[k].checked = true;
                        g_lan_seen[k].is_mac = lan[i].is_mac;
                        snprintf(g_lan_seen[k].model, sizeof(g_lan_seen[k].model), "%s", lan[i].model);
                        break;
                    }
                }
                pthread_mutex_unlock(&g_lan_seen_mu);
            }
            if (!lan[i].is_mac) continue;
            buf_puts(&b, near_listed++ ? ",{\"name\":" : "{\"name\":");
            json_escape(&b, lan[i].name);
            if (lan[i].model[0]) {
                buf_puts(&b, ",\"model\":");
                json_escape(&b, lan[i].model);
            }
            buf_puts(&b, "}");
        }
        buf_puts(&b, "]}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    if (hostkey) {
        char host[256] = "";
        query_value(query, "host", host, sizeof(host));
        if (!wizard_name_ok(host, true)) {
            respond_error(fd, 400, "bad_host", "That is not a host name.");
            return true;
        }
        char line[1024], print[160], why[256];
        if (!wizard_hostkey(host, line, sizeof(line), print, sizeof(print), why, sizeof(why))) {
            respond_error(fd, 502, "no_host_key", why);
            return true;
        }
        pthread_mutex_lock(&g_wiz_mu);
        snprintf(g_wiz_shown_host, sizeof(g_wiz_shown_host), "%s", host);
        snprintf(g_wiz_shown_line, sizeof(g_wiz_shown_line), "%s", line);
        snprintf(g_wiz_shown_print, sizeof(g_wiz_shown_print), "%s", print);
        {
            int slot = -1;
            for (int k = 0; k < WIZ_SHOWN_MAX && slot < 0; k++)
                if (!strcmp(g_wiz_shown[k].host, host)) slot = k;
            if (slot < 0) { slot = g_wiz_shown_next; g_wiz_shown_next = (g_wiz_shown_next + 1) % WIZ_SHOWN_MAX; }
            snprintf(g_wiz_shown[slot].host, sizeof(g_wiz_shown[slot].host), "%s", host);
            snprintf(g_wiz_shown[slot].line, sizeof(g_wiz_shown[slot].line), "%s", line);
            snprintf(g_wiz_shown[slot].print, sizeof(g_wiz_shown[slot].print), "%s", print);
        }
        pthread_mutex_unlock(&g_wiz_mu);
        const struct passwd *pw = getpwuid(getuid());
        const char *me = pw && pw->pw_name ? pw->pw_name : "";
        bool key_login = false, password_needed = true;
        if (me[0] && wizard_name_ok(me, false)) {
            char state[MAX_PATH_LEN], probe[MAX_PATH_LEN], o_known[MAX_PATH_LEN + 24], target[340];
            state_dir(state, sizeof(state));
            snprintf(probe, sizeof(probe), "%s/known_hosts.probe", state);
            FILE *kh = fopen(probe, "w");
            if (kh) {
                fprintf(kh, "%s\n", line);
                fclose(kh);
                snprintf(o_known, sizeof(o_known), "UserKnownHostsFile=%s", probe);
                snprintf(target, sizeof(target), "%s@%s", me, host);
                char *const a[] = {"ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", o_known,
                                   "-o", "PasswordAuthentication=no", "-o", "KbdInteractiveAuthentication=no",
                                   "-o", "ConnectTimeout=5", target,
                                   "echo key-ok; s=/Applications/Jucee.app/Contents/Resources/installer/"
                                   "jucee-thunderbolt-setup.sh; [ -f \"$s\" ] && /bin/bash \"$s\" --check >/dev/null 2>&1 "
                                   "&& echo tb-ready; sudo -n true 2>/dev/null && echo sudo-ok; exit 0", NULL};
                buf out = {0};
                const int rc = wizard_run(a, NULL, NULL, &out, 15.0);
                key_login = rc == 0 && out.ptr && strstr(out.ptr, "key-ok");
                password_needed = !key_login || !(strstr(out.ptr, "tb-ready") || strstr(out.ptr, "sudo-ok"));
                buf_free(&out);
                unlink(probe);
            }
        }
        buf b = {0};
        buf_puts(&b, "{\"host\":");
        json_escape(&b, host);
        buf_puts(&b, ",\"fingerprint\":");
        json_escape(&b, print);
        bool trusted = false;
        {
            char kh[MAX_PATH_LEN];
            const char *home = getenv("HOME");
            snprintf(kh, sizeof(kh), "%s/.ssh/known_hosts", home ? home : "");
            const char *k1 = strchr(line, ' '), *k2 = k1 ? strchr(k1 + 1, ' ') : NULL;
            char want[600] = "";
            if (k2) snprintf(want, sizeof(want), "%.*s", (int)strcspn(k2 + 1, " \r\n"), k2 + 1);
            char *const a[] = {"ssh-keygen", "-F", host, "-f", kh, NULL};
            buf out = {0};
            if (want[0] && home && wizard_run(a, NULL, NULL, &out, 10.0) == 0 && out.ptr) trusted = strstr(out.ptr, want) != NULL;
            buf_free(&out);
        }
        bool pinned_any = false, pinned_shown = false;
        {
            char state[MAX_PATH_LEN], pinned[MAX_PATH_LEN];
            state_dir(state, sizeof(state));
            snprintf(pinned, sizeof(pinned), "%s/known_hosts", state);
            buf have = {0};
            if (read_file(pinned, &have) && have.ptr) {
                const size_t hl = strlen(host);
                for (char *at = have.ptr; at && *at; ) {
                    char *end = strchr(at, '\n');
                    const size_t n = end ? (size_t)(end - at) : strlen(at);
                    if (n > hl && !strncmp(at, host, hl) && at[hl] == ' ') {
                        pinned_any = true;
                        if (n == strlen(line) && !strncmp(at, line, n)) pinned_shown = true;
                    }
                    at = end ? end + 1 : NULL;
                }
            }
            buf_free(&have);
        }
        const bool changed = pinned_any && !pinned_shown;
        buf_printf(&b, ",\"keyLogin\":%s,\"passwordNeeded\":%s,\"trusted\":%s,\"changed\":%s",
                   key_login ? "true" : "false", password_needed ? "true" : "false", trusted ? "true" : "false",
                   changed ? "true" : "false");
        if (key_login) {
            buf_puts(&b, ",\"user\":");
            json_escape(&b, me);
        }
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    if (strcmp(method, "GET") == 0) {
        buf b = {0};
        pthread_mutex_lock(&g_wiz_mu);
        buf_printf(&b, "{\"active\":%s,\"done\":%s,\"ok\":%s,\"host\":", g_wiz.active ? "true" : "false",
                   g_wiz.done ? "true" : "false", g_wiz.ok ? "true" : "false");
        json_escape(&b, g_wiz.host);
        buf_puts(&b, ",\"step\":");
        json_escape(&b, g_wiz.step);
        buf_puts(&b, ",\"said\":");
        json_escape(&b, g_wiz.said);
        if (g_wiz.thunderbolt[0]) {
            buf_puts(&b, ",\"thunderbolt\":");
            json_escape(&b, g_wiz.thunderbolt);
        }
        if (g_wiz_unkeyed_note[0]) {
            buf_puts(&b, ",\"unkeyedNote\":");
            json_escape(&b, g_wiz_unkeyed_note);
        }
        if (g_wiz.has_jucee >= 0)
            buf_puts(&b, g_wiz.has_jucee ? ",\"steps\":[\"contact\",\"key\",\"thunderbolt\",\"start\"]"
                                         : ",\"steps\":[\"contact\",\"copy\",\"install\",\"key\",\"thunderbolt\",\"start\"]");
        pthread_mutex_unlock(&g_wiz_mu);
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    char host[256] = "", user[80] = "", password[256] = "", print[160] = "";
    json_field(body, "host", host, sizeof(host));
    json_field(body, "user", user, sizeof(user));
    json_field(body, "password", password, sizeof(password));
    json_field(body, "fingerprint", print, sizeof(print));
    if (body) memset((char *)body, 0, strlen(body));
    const char *refused = NULL;
    pthread_mutex_lock(&g_wiz_mu);
    if (g_wiz.active || g_tb.active) refused = "Another setup is running from this Mac. One at a time.";
    else if (!wizard_name_ok(host, true) || !wizard_name_ok(user, false)) refused = "A host and a login are needed.";
    else if (strcmp(host, g_wiz_shown_host) != 0 || strcmp(print, g_wiz_shown_print) != 0)
        refused = "That Mac's key was not the one shown. Ask for it again.";
    if (!refused) {
        memset(&g_wiz, 0, sizeof(g_wiz));
        g_wiz_unkeyed_note[0] = '\0';
        g_wiz.active = true;
        g_wiz.has_jucee = -1;
        snprintf(g_wiz.host, sizeof(g_wiz.host), "%s", host);
        snprintf(g_wiz.user, sizeof(g_wiz.user), "%s", user);
        snprintf(g_wiz.password, sizeof(g_wiz.password), "%s", password);
        snprintf(g_wiz.keyline, sizeof(g_wiz.keyline), "%s", g_wiz_shown_line);
        uint8_t tb[16];
        arc4random_buf(tb, sizeof(tb));
        for (int i = 0; i < 16; i++) snprintf(g_wiz.token + 2 * i, 3, "%02x", tb[i]);
        snprintf(g_wiz.step, sizeof(g_wiz.step), "contact");
    }
    pthread_mutex_unlock(&g_wiz_mu);
    memset(password, 0, sizeof(password));
    if (refused) {
        respond_error(fd, 409, "add_refused", refused);
        return true;
    }
    pthread_t th;
    if (pthread_create(&th, NULL, wizard_add_thread, NULL) != 0) {
        wizard_say("contact", "The add could not start.", true, false);
        respond_error(fd, 500, "add_failed", "The add could not start.");
        return true;
    }
    pthread_detach(th);
    buf b = {0};
    buf_puts(&b, "{\"ok\":true}");
    respond_json(fd, 202, &b);
    buf_free(&b);
    return true;
}

static void join_clear(join_side *j) {
    if (j->priv) CFRelease(j->priv);
    memset(j, 0, sizeof(*j));
}

static SecKeyRef join_keypair(uint8_t pub[65]) {
    int bits = 256;
    CFNumberRef n = CFNumberCreate(NULL, kCFNumberIntType, &bits);
    const void *k[] = {kSecAttrKeyType, kSecAttrKeySizeInBits};
    const void *v[] = {kSecAttrKeyTypeECSECPrimeRandom, n};
    CFDictionaryRef a = CFDictionaryCreate(NULL, k, v, 2, &kCFTypeDictionaryKeyCallBacks,
                                           &kCFTypeDictionaryValueCallBacks);
    SecKeyRef priv = SecKeyCreateRandomKey(a, NULL);
    CFRelease(a);
    CFRelease(n);
    if (!priv) return NULL;
    SecKeyRef pk = SecKeyCopyPublicKey(priv);
    CFDataRef d = pk ? SecKeyCopyExternalRepresentation(pk, NULL) : NULL;
    const bool ok = d && CFDataGetLength(d) == 65;
    if (ok) memcpy(pub, CFDataGetBytePtr(d), 65);
    if (d) CFRelease(d);
    if (pk) CFRelease(pk);
    if (!ok) { CFRelease(priv); return NULL; }
    return priv;
}

static bool join_secret(SecKeyRef priv, const uint8_t theirs[65], uint8_t z[32]) {
    CFDataRef d = CFDataCreate(NULL, theirs, 65);
    const void *k[] = {kSecAttrKeyType, kSecAttrKeyClass};
    const void *v[] = {kSecAttrKeyTypeECSECPrimeRandom, kSecAttrKeyClassPublic};
    CFDictionaryRef a = CFDictionaryCreate(NULL, k, v, 2, &kCFTypeDictionaryKeyCallBacks,
                                           &kCFTypeDictionaryValueCallBacks);
    SecKeyRef pub = SecKeyCreateWithData(d, a, NULL);
    CFRelease(a);
    CFRelease(d);
    if (!pub) return false;
    CFDictionaryRef none = CFDictionaryCreate(NULL, NULL, NULL, 0, &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    CFDataRef r = SecKeyCopyKeyExchangeResult(priv, kSecKeyAlgorithmECDHKeyExchangeStandard, pub, none, NULL);
    CFRelease(none);
    CFRelease(pub);
    const bool ok = r && CFDataGetLength(r) == 32;
    if (ok) memcpy(z, CFDataGetBytePtr(r), 32);
    if (r) CFRelease(r);
    return ok;
}

static void join_code(const uint8_t adder[65], const uint8_t joiner[65], const uint8_t z[32], char out[8]) {
    CC_SHA256_CTX c;
    uint8_t h[32];
    CC_SHA256_Init(&c);
    CC_SHA256_Update(&c, "jucee-join-code", 15);
    CC_SHA256_Update(&c, adder, 65);
    CC_SHA256_Update(&c, joiner, 65);
    CC_SHA256_Update(&c, z, 32);
    CC_SHA256_Final(h, &c);
    const uint32_t n = ((uint32_t)h[0] << 24 | (uint32_t)h[1] << 16 | (uint32_t)h[2] << 8 | h[3]) % 1000000u;
    snprintf(out, 8, "%03u %03u", n / 1000u, n % 1000u);
}

static void join_seal(const uint8_t z[32], const uint8_t adder[65], const uint8_t joiner[65],
                      const uint8_t ct[32], uint8_t pad[32], uint8_t mac[32]) {
    uint8_t mk[32];
    CCHmac(kCCHmacAlgSHA256, z, 32, "jucee-join-key", 14, pad);
    CCHmac(kCCHmacAlgSHA256, z, 32, "jucee-join-mac", 14, mk);
    uint8_t m[65 + 65 + 32];
    memcpy(m, adder, 65);
    memcpy(m + 65, joiner, 65);
    memcpy(m + 130, ct, 32);
    CCHmac(kCCHmacAlgSHA256, mk, 32, m, sizeof(m), mac);
    memset(mk, 0, sizeof(mk));
}

void remote_ip(int fd, char *out, size_t cap) {
    struct sockaddr_storage ss;
    socklen_t len = sizeof(ss);
    out[0] = '\0';
    if (getpeername(fd, (struct sockaddr *)&ss, &len) != 0) return;
    if (ss.ss_family == AF_INET) inet_ntop(AF_INET, &((struct sockaddr_in *)&ss)->sin_addr, out, (socklen_t)cap);
    else if (ss.ss_family == AF_INET6) inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&ss)->sin6_addr, out, (socklen_t)cap);
}

bool join_route(int fd, const char *method, const char *path, const char *body) {
    const bool invite = strcmp(path, "/cluster/invite") == 0;
    const bool confirm = strcmp(path, "/cluster/invite/confirm") == 0;
    const bool join = strcmp(path, "/cluster/join") == 0;
    const bool reveal = strcmp(path, "/cluster/join/reveal") == 0;
    const bool keyp = strcmp(path, "/cluster/join/key") == 0;
    const bool refuse = strcmp(path, "/cluster/join/refuse") == 0;
    if (!invite && !confirm && !join && !reveal && !keyp && !refuse) return false;
    const bool own = peer_is_loopback(fd);
    const bool post = strcmp(method, "POST") == 0;
    if ((invite || confirm || refuse || (join && !post)) && !own) {
        respond_error(fd, 403, "own_window_only", "Machines are added only from this machine's own window.");
        return true;
    }
    buf b = {0};
    if (invite || confirm) {
        if (!post) { respond_error(fd, 405, "method", "POST"); return true; }
        char host[256] = "", name[128] = "", port_s[16] = "", why[256] = "";
        json_field(body, "host", host, sizeof(host));
        json_field(body, "name", name, sizeof(name));
        json_field(body, "port", port_s, sizeof(port_s));
        const int port = atoi(port_s);
        if (!wizard_name_ok(host, true) || port <= 0 || port > 65535) {
            respond_error(fd, 400, "bad_host", "A host and a port are needed.");
            return true;
        }
        if (invite) {
            uint8_t mine[65], commit[32], theirs[65], z[32];
            SecKeyRef priv = join_keypair(mine);
            if (!priv) { respond_error(fd, 500, "join_failed", "A key for the join could not be made."); return true; }
            CC_SHA256(mine, 65, commit);
            char hx[131], ch[65], req[512];
            hex_of(commit, 32, ch);
            buf_puts(&b, "{\"from\":");
            json_escape(&b, g_node.friendly_name);
            buf_printf(&b, ",\"commit\":\"%s\"}", ch);
            buf reply = {0};
            int st = peer_post(host, port, "/cluster/join", b.ptr, &reply);
            char pubhex[160] = "";
            if (st == 200) json_field(reply.ptr, "pub", pubhex, sizeof(pubhex));
            else if (reply.ptr) json_field(reply.ptr, "message", why, sizeof(why));
            if (st != 200 || !bytes_of_hex(pubhex, theirs, 65)) {
                buf_free(&b); buf_free(&reply); CFRelease(priv);
                respond_error(fd, 502, "join_refused", why[0] ? why : "That Mac did not answer the join.");
                return true;
            }
            hex_of(mine, 65, hx);
            snprintf(req, sizeof(req), "{\"pub\":\"%s\"}", hx);
            st = peer_post(host, port, "/cluster/join/reveal", req, &reply);
            if (st != 200 || !join_secret(priv, theirs, z)) {
                if (st != 200 && reply.ptr) json_field(reply.ptr, "message", why, sizeof(why));
                buf_free(&b); buf_free(&reply); CFRelease(priv); memset(z, 0, sizeof(z));
                respond_error(fd, 502, "join_refused", why[0] ? why : "That Mac's key could not be used.");
                return true;
            }
            buf_free(&reply);
            pthread_mutex_lock(&g_join_mu);
            join_clear(&g_join_out);
            g_join_out.active = true;
            g_join_out.at = now_sec();
            snprintf(g_join_out.host, sizeof(g_join_out.host), "%s", host);
            snprintf(g_join_out.name, sizeof(g_join_out.name), "%s", name);
            g_join_out.port = port;
            g_join_out.priv = priv;
            memcpy(g_join_out.mine, mine, 65);
            memcpy(g_join_out.theirs, theirs, 65);
            memcpy(g_join_out.z, z, 32);
            g_join_out.have_z = true;
            join_code(mine, theirs, z, g_join_out.code);
            buf_clear(&b);
            buf_printf(&b, "{\"code\":\"%s\"}", g_join_out.code);
            pthread_mutex_unlock(&g_join_mu);
            memset(z, 0, sizeof(z));
            respond_json(fd, 200, &b);
            buf_free(&b);
            return true;
        }
        pthread_mutex_lock(&g_join_mu);
        const bool live = g_join_out.active && g_join_out.have_z && strcmp(g_join_out.host, host) == 0 &&
                          g_join_out.port == port && now_sec() - g_join_out.at < JOIN_TTL;
        join_side j = g_join_out;
        if (live) { g_join_out.priv = NULL; join_clear(&g_join_out); }
        pthread_mutex_unlock(&g_join_mu);
        if (!live) {
            memset(&j, 0, sizeof(j));
            respond_error(fd, 409, "no_join", "That Mac's code has expired. Start again.");
            return true;
        }
        uint8_t probe_before[32];
        const bool was_keyed_join = cluster_key(probe_before);
        memset(probe_before, 0, sizeof(probe_before));
        unkeyed_peer prev_unkeyed[PEER_MAX];
        const int prev_unkeyed_n = was_keyed_join ? 0 : wizard_snapshot_unkeyed_peers(host, port, prev_unkeyed, PEER_MAX);
        char hexkey[65] = "";
        uint8_t key[32], ct[32], pad[32], mac[32];
        bool made_key = false;
        const bool have = wizard_own_key(hexkey, &made_key) && bytes_of_hex(hexkey, key, 32);
        if (!have) {
            memset(hexkey, 0, sizeof(hexkey));
            if (j.priv) CFRelease(j.priv);
            memset(&j, 0, sizeof(j));
            respond_error(fd, 500, "no_key", "This machine's cluster key could not be made.");
            return true;
        }
        uint8_t zero[32] = {0};
        join_seal(j.z, j.mine, j.theirs, zero, pad, mac);
        for (int i = 0; i < 32; i++) ct[i] = key[i] ^ pad[i];
        join_seal(j.z, j.mine, j.theirs, ct, pad, mac);
        memset(key, 0, sizeof(key));
        memset(pad, 0, sizeof(pad));
        char cth[65], mach[65], req[200];
        hex_of(ct, 32, cth);
        hex_of(mac, 32, mach);
        snprintf(req, sizeof(req), "{\"ct\":\"%s\",\"mac\":\"%s\"}", cth, mach);
        if (j.priv) CFRelease(j.priv);
        memset(&j, 0, sizeof(j));
        buf reply = {0};
        const int st = peer_post(host, port, "/cluster/join/key", req, &reply);
        if (st != 200) {
            char why[256] = "";
            if (reply.ptr) json_field(reply.ptr, "message", why, sizeof(why));
            buf_free(&reply);
            if (made_key) wizard_drop_key_if(hexkey);
            memset(hexkey, 0, sizeof(hexkey));
            respond_error(fd, 502, "join_refused", why[0] ? why : "That Mac did not take the key.");
            return true;
        }
        buf_free(&reply);
        log_line("join: %s joined the cluster", host);
        char unkeyed_note[512] = "";
        if (made_key && prev_unkeyed_n > 0)
            wizard_propagate_unkeyed_peers(prev_unkeyed, prev_unkeyed_n, hexkey, unkeyed_note, sizeof(unkeyed_note));
        memset(hexkey, 0, sizeof(hexkey));
        if (cluster_epoch() > 0) {
            buf msg = {0};
            api_key_message(&msg, cluster_epoch());
            (void)peer_post(host, port, "/cluster/apikey/epoch", msg.ptr, NULL);
            buf_free(&msg);
        }
        if (unkeyed_note[0]) {
            buf_puts(&b, "{\"ok\":true,\"unkeyedNote\":");
            json_escape(&b, unkeyed_note);
            buf_puts(&b, "}");
        } else {
            buf_puts(&b, "{\"ok\":true}");
        }
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    uint8_t probe[32];
    const bool keyed = cluster_key(probe);
    memset(probe, 0, sizeof(probe));
    char ip[64];
    remote_ip(fd, ip, sizeof(ip));
    if (join && !post) {
        pthread_mutex_lock(&g_join_mu);
        if (g_join_in.active && now_sec() - g_join_in.at >= JOIN_TTL) join_clear(&g_join_in);
        buf_printf(&b, "{\"clusterKeyed\":%s,\"state\":", keyed ? "true" : "false");
        json_escape(&b, g_join_in.state[0] ? g_join_in.state : "idle");
        if (g_join_in.name[0]) {
            buf_puts(&b, ",\"from\":");
            json_escape(&b, g_join_in.name);
        }
        if (g_join_in.active && g_join_in.have_z) buf_printf(&b, ",\"code\":\"%s\"", g_join_in.code);
        buf_puts(&b, ",\"said\":");
        json_escape(&b, g_join_in.said);
        pthread_mutex_unlock(&g_join_mu);
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    if (refuse) {
        pthread_mutex_lock(&g_join_mu);
        join_clear(&g_join_in);
        snprintf(g_join_in.state, sizeof(g_join_in.state), "refused");
        snprintf(g_join_in.said, sizeof(g_join_in.said), "refused");
        pthread_mutex_unlock(&g_join_mu);
        buf_puts(&b, "{\"ok\":true}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return true;
    }
    if (!post) { respond_error(fd, 405, "method", "POST"); return true; }
    if (keyed) {
        respond_error(fd, 409, "in_a_cluster", "This Mac is already in a cluster.");
        return true;
    }
    pthread_mutex_lock(&g_join_mu);
    if (g_join_in.active && now_sec() - g_join_in.at >= JOIN_TTL) join_clear(&g_join_in);
    const char *refused = NULL;
    if (join) {
        char from[128] = "", ch[80] = "";
        uint8_t commit[32];
        json_field(body, "from", from, sizeof(from));
        json_field(body, "commit", ch, sizeof(ch));
        if (g_join_in.active) refused = "another Mac is asking this one to join; one at a time";
        else if (!bytes_of_hex(ch, commit, 32)) refused = "a join needs the adder's commitment";
        else {
            join_clear(&g_join_in);
            g_join_in.priv = join_keypair(g_join_in.mine);
            if (!g_join_in.priv) refused = "a key for the join could not be made";
            else {
                g_join_in.active = true;
                g_join_in.at = now_sec();
                snprintf(g_join_in.state, sizeof(g_join_in.state), "asked");
                snprintf(g_join_in.name, sizeof(g_join_in.name), "%s", from[0] ? from : ip);
                snprintf(g_join_in.host, sizeof(g_join_in.host), "%s", ip);
                memcpy(g_join_in.commit, commit, 32);
                char hx[131];
                hex_of(g_join_in.mine, 65, hx);
                buf_printf(&b, "{\"pub\":\"%s\"}", hx);
            }
        }
    } else if (!g_join_in.active || strcmp(g_join_in.host, ip) != 0) {
        refused = "no join from this machine is open";
    } else if (reveal) {
        char ph[160] = "";
        uint8_t theirs[65], h[32];
        json_field(body, "pub", ph, sizeof(ph));
        if (g_join_in.have_z) refused = "this join's key was given already";
        else if (!bytes_of_hex(ph, theirs, 65)) refused = "that is not a public key";
        else {
            CC_SHA256(theirs, 65, h);
            if (timingsafe_bcmp(h, g_join_in.commit, 32) != 0) refused = "That key is not the one this join expected.";
            else if (!join_secret(g_join_in.priv, theirs, g_join_in.z)) refused = "That key does not fit this join.";
            else {
                memcpy(g_join_in.theirs, theirs, 65);
                g_join_in.have_z = true;
                join_code(theirs, g_join_in.mine, g_join_in.z, g_join_in.code);
                buf_puts(&b, "{\"ok\":true}");
            }
        }
        if (refused) join_clear(&g_join_in);
    } else {
        char cth[80] = "", mach[80] = "";
        uint8_t ct[32], mac[32], want[32], pad[32], key[32], zero[32] = {0};
        json_field(body, "ct", cth, sizeof(cth));
        json_field(body, "mac", mach, sizeof(mach));
        if (!g_join_in.have_z) refused = "This join has no secret yet.";
        else if (!bytes_of_hex(cth, ct, 32) || !bytes_of_hex(mach, mac, 32)) refused = "That is not the key this join expects.";
        else {
            join_seal(g_join_in.z, g_join_in.theirs, g_join_in.mine, ct, pad, want);
            if (timingsafe_bcmp(want, mac, 32) != 0) refused = "The key does not match this join.";
            else {
                join_seal(g_join_in.z, g_join_in.theirs, g_join_in.mine, zero, pad, want);
                for (int i = 0; i < 32; i++) key[i] = ct[i] ^ pad[i];
                if (!cluster_key_write(key)) refused = "The key could not be written on this machine.";
                else {
                    char name[128];
                    snprintf(name, sizeof(name), "%s", g_join_in.name);
                    join_clear(&g_join_in);
                    snprintf(g_join_in.state, sizeof(g_join_in.state), "joined");
                    snprintf(g_join_in.name, sizeof(g_join_in.name), "%s", name);
                    snprintf(g_join_in.said, sizeof(g_join_in.said), "Joined %s", name);
                    buf_puts(&b, "{\"ok\":true}");
                }
                memset(key, 0, sizeof(key));
            }
            memset(pad, 0, sizeof(pad));
        }
        if (refused) join_clear(&g_join_in);
    }
    pthread_mutex_unlock(&g_join_mu);
    if (refused) { buf_free(&b); respond_error(fd, 409, "join_refused", refused); return true; }
    respond_json(fd, 200, &b);
    buf_free(&b);
    if (keyp) log_line("join: saved cluster key");
    return true;
}

int wizard_askpass_main(void) {
    const char *token = getenv("JUCEE_ASKPASS_TOKEN");
    const int port = atoi(getenv("JUCEE_ASKPASS_PORT"));
    if (!token || !token[0] || port <= 0 || port > 65535) return 1;
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 1;
    struct sockaddr_in sa = {0};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) { close(fd); return 1; }
    char body[96], req[512];
    const int bl = snprintf(body, sizeof(body), "{\"token\":\"%s\"}", token);
    const int rl = snprintf(req, sizeof(req), "POST /cluster/askpass HTTP/1.0\r\nHost: 127.0.0.1\r\n"
                            "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", bl, body);
    if (write(fd, req, (size_t)rl) != rl) { close(fd); return 1; }
    char reply[4096];
    size_t got = 0;
    ssize_t n;
    while (got < sizeof(reply) - 1 && (n = read(fd, reply + got, sizeof(reply) - 1 - got)) > 0) got += (size_t)n;
    close(fd);
    reply[got] = '\0';
    const char *head_end = strstr(reply, "\r\n\r\n");
    const bool good = strncmp(reply, "HTTP/1.0 200", 12) == 0 || strncmp(reply, "HTTP/1.1 200", 12) == 0;
    if (!good || !head_end) { memset(reply, 0, sizeof(reply)); return 1; }
    fputs(head_end + 4, stdout);
    fputc('\n', stdout);
    memset(reply, 0, sizeof(reply));
    return 0;
}
