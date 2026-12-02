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

#include "access.h"

#include "cluster.h"

#include "setup.h"

#include "supervisor.h"

#include "util.h"

#define SEARCH_DOMAINS 6

static pthread_mutex_t g_search_mu = PTHREAD_MUTEX_INITIALIZER;

static char g_search[SEARCH_DOMAINS][256];

static int g_search_n = 0;

static double g_search_at = -1.0;

bool method_writes(const char *m);
void api_key_path(char *out, size_t cap);
bool api_key_read(char out[API_KEY_MAX + 1]);
bool api_key_valid(const char *k);
bool api_key_write(const char *k);
static void api_key_pad(const uint8_t key[32], const uint8_t nonce[16], uint8_t pad[API_KEY_MAX]);
static void api_key_mac(const uint8_t key[32], const uint8_t nonce[16], long epoch, const uint8_t *ct, size_t n,
                        uint8_t mac[32]);
static void hex_put(buf *b, const uint8_t *v, size_t n);
static bool hex_get(const char *h, uint8_t *out, size_t n);
void api_key_message(buf *b, long epoch);
bool api_key_unseal(const char *body, long epoch, char out[API_KEY_MAX + 1]);
bool api_key_ok(const char *given);
bool c2_token_make(const char *label, long long exp, char *out, size_t cap);
bool c2_token_ok(const char *label, const char *tok);
bool c2_bearer_ok(void);
bool c2_cookie_ok(void);
bool c2_open(const char *method, const char *path);
bool api_key_set_everywhere(const char *k, bool *made_cluster, int *told, int *others);
void hex_of(const uint8_t *p, size_t n, char *out);
const char *content_type_for(const char *path);
bool path_has_parent(const char *rel);
static bool host_name_of(const char *host_port, char *out, size_t cap, bool *v6);
static int search_domains(char out[][256], int cap);
static bool name_is_this_hosts(const char *h);
bool origin_on_this_network(const char *origin);
bool host_is_this_machine(const char *host_port);

bool method_writes(const char *m) {
    return !strcmp(m, "POST") || !strcmp(m, "PUT") || !strcmp(m, "PATCH") || !strcmp(m, "DELETE");
}

void api_key_path(char *out, size_t cap) {
    const char *at = strrchr(g_cfg.registry, '/');
    if (at) snprintf(out, cap, "%.*s/api.key", (int)(at - g_cfg.registry), g_cfg.registry);
    else snprintf(out, cap, "api.key");
}

bool api_key_read(char out[API_KEY_MAX + 1]) {
    char path[MAX_PATH_LEN];
    api_key_path(path, sizeof(path));
    out[0] = '\0';
    FILE *f = fopen(path, "r");
    if (!f) return false;
    const bool got = fgets(out, API_KEY_MAX + 1, f) != NULL;
    fclose(f);
    if (!got) { out[0] = '\0'; return false; }
    out[strcspn(out, "\r\n")] = '\0';
    return out[0] != '\0';
}

bool api_key_valid(const char *k) {
    const size_t n = k ? strlen(k) : 0;
    if (n < 8 || n > API_KEY_MAX) return false;
    for (size_t i = 0; i < n; i++) if ((unsigned char)k[i] < 0x21 || (unsigned char)k[i] > 0x7e) return false;
    return true;
}

bool api_key_write(const char *k) {
    char path[MAX_PATH_LEN], tmp[MAX_PATH_LEN + 8];
    api_key_path(path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.new", path);
    const int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const size_t n = strlen(k);
    const bool wrote = write(fd, k, n) == (ssize_t)n && write(fd, "\n", 1) == 1;
    close(fd);
    if (!wrote) { unlink(tmp); return false; }
    return rename(tmp, path) == 0;
}

static void api_key_pad(const uint8_t key[32], const uint8_t nonce[16], uint8_t pad[API_KEY_MAX]) {
    for (int blk = 0; blk * 32 < API_KEY_MAX; blk++) {
        uint8_t m[14 + 16 + 1], out[32];
        memcpy(m, "jucee-api-seal", 14);
        memcpy(m + 14, nonce, 16);
        m[30] = (uint8_t)blk;
        CCHmac(kCCHmacAlgSHA256, key, 32, m, sizeof(m), out);
        memcpy(pad + blk * 32, out, 32);
    }
}

static void api_key_mac(const uint8_t key[32], const uint8_t nonce[16], long epoch, const uint8_t *ct, size_t n,
                        uint8_t mac[32]) {
    CCHmacContext c;
    char e[24];
    snprintf(e, sizeof(e), "%ld", epoch);
    CCHmacInit(&c, kCCHmacAlgSHA256, key, 32);
    CCHmacUpdate(&c, "jucee-api-mac", 13);
    CCHmacUpdate(&c, nonce, 16);
    CCHmacUpdate(&c, e, strlen(e));
    CCHmacUpdate(&c, ct, n);
    CCHmacFinal(&c, mac);
}

static void hex_put(buf *b, const uint8_t *v, size_t n) {
    for (size_t i = 0; i < n; i++) buf_printf(b, "%02x", v[i]);
}

static bool hex_get(const char *h, uint8_t *out, size_t n) {
    if (strlen(h) != 2 * n) return false;
    for (size_t i = 0; i < n; i++) { unsigned v; if (sscanf(h + 2 * i, "%2x", &v) != 1) return false; out[i] = (uint8_t)v; }
    return true;
}

void api_key_message(buf *b, long epoch) {
    char k[API_KEY_MAX + 1];
    uint8_t key[32];
    buf_printf(b, "{\"epoch\":%ld", epoch);
    if (api_key_read(k) && cluster_key(key)) {
        const size_t n = strlen(k);
        uint8_t nonce[16], pad[API_KEY_MAX], ct[API_KEY_MAX], mac[32];
        arc4random_buf(nonce, sizeof(nonce));
        api_key_pad(key, nonce, pad);
        for (size_t i = 0; i < n; i++) ct[i] = (uint8_t)k[i] ^ pad[i];
        api_key_mac(key, nonce, epoch, ct, n, mac);
        buf_puts(b, ",\"nonce\":\""); hex_put(b, nonce, 16);
        buf_puts(b, "\",\"ct\":\""); hex_put(b, ct, n);
        buf_puts(b, "\",\"mac\":\""); hex_put(b, mac, 32);
        buf_puts(b, "\"");
        memset(pad, 0, sizeof(pad));
    } else buf_puts(b, ",\"key\":null");
    memset(k, 0, sizeof(k));
    memset(key, 0, sizeof(key));
    buf_puts(b, "}");
}

bool api_key_unseal(const char *body, long epoch, char out[API_KEY_MAX + 1]) {
    char nh[40] = "", ch[2 * API_KEY_MAX + 4] = "", mh[70] = "";
    json_field(body, "nonce", nh, sizeof(nh));
    json_field(body, "ct", ch, sizeof(ch));
    json_field(body, "mac", mh, sizeof(mh));
    const size_t n = strlen(ch) / 2;
    uint8_t nonce[16], ct[API_KEY_MAX], mac[32], want[32], key[32], pad[API_KEY_MAX];
    if (n < 8 || n > API_KEY_MAX || !hex_get(nh, nonce, 16) || !hex_get(ch, ct, n) || !hex_get(mh, mac, 32)
        || !cluster_key(key))
        return false;
    api_key_mac(key, nonce, epoch, ct, n, want);
    bool ok = timingsafe_bcmp(mac, want, 32) == 0;
    if (ok) {
        api_key_pad(key, nonce, pad);
        for (size_t i = 0; i < n; i++) out[i] = (char)(ct[i] ^ pad[i]);
        out[n] = '\0';
        ok = api_key_valid(out);
    }
    memset(key, 0, sizeof(key));
    memset(pad, 0, sizeof(pad));
    return ok;
}

bool api_key_ok(const char *given) {
    char want[65], typed[24];
    size_t n = 0;
    char own[API_KEY_MAX + 1];
    if (api_key_read(own)) {
        const size_t gl = strlen(given), ol = strlen(own);
        const bool ok = gl == ol && timingsafe_bcmp(given, own, ol) == 0;
        memset(own, 0, sizeof(own));
        return ok;
    }
    if (strlen(given) == 64) {
        char low[65];
        for (int i = 0; i < 64; i++) low[i] = (char)tolower((unsigned char)given[i]);
        low[64] = '\0';
        const bool ok = cluster_api_key(want) && timingsafe_bcmp(low, want, 64) == 0;
        memset(want, 0, sizeof(want));
        memset(low, 0, sizeof(low));
        return ok;
    }
    for (const char *c = given; *c && n < sizeof(typed) - 1; c++) {
        char ch = (char)tolower((unsigned char)*c);
        if (ch == '-' || ch == ' ') continue;
        if (ch == 'o') ch = '0';
        else if (ch == 'i' || ch == 'l') ch = '1';
        typed[n++] = ch;
    }
    typed[n] = '\0';
    char shortk[20], bare[17];
    if (n != 16 || !cluster_api_key_short(shortk)) return false;
    size_t m = 0;
    for (const char *c = shortk; *c; c++) if (*c != '-') bare[m++] = *c;
    bare[m] = '\0';
    const bool ok = timingsafe_bcmp(typed, bare, 16) == 0;
    memset(shortk, 0, sizeof(shortk));
    memset(bare, 0, sizeof(bare));
    memset(typed, 0, sizeof(typed));
    return ok;
}

bool c2_token_make(const char *label, long long exp, char *out, size_t cap) {
    char e[32], d[64], mac[65];
    snprintf(e, sizeof(e), "%lld", exp);
    with_epoch(e, d, sizeof(d));
    if (!cluster_mac_hex(label, d, mac)) return false;
    snprintf(out, cap, "%lld.%s", exp, mac);
    return true;
}

bool c2_token_ok(const char *label, const char *tok) {
    long long exp = 0;
    char mac[80] = "", want[160];
    if (!tok || sscanf(tok, "%lld.%79[0-9a-f]", &exp, mac) != 2 || strlen(mac) != 64 ||
        exp < (long long)time(NULL) || !c2_token_make(label, exp, want, sizeof(want)))
        return false;
    const char *wm = strchr(want, '.');
    return wm && timingsafe_bcmp(mac, wm + 1, 64) == 0;
}

bool c2_bearer_ok(void) {
    const char *v = request_authorization;
    if (strncasecmp(v, "Bearer ", 7) != 0) return false;
    v += 7;
    while (*v == ' ') v++;
    return api_key_ok(v);
}

bool c2_cookie_ok(void) {
    for (const char *c = request_cookie; (c = strstr(c, "jucee_session=")) != NULL; c += 14) {
        if (c != request_cookie && c[-1] != ' ' && c[-1] != ';') continue;
        char tok[160];
        snprintf(tok, sizeof(tok), "%.*s", (int)strcspn(c + 14, "; "), c + 14);
        return c2_token_ok(C2_SESSION, tok);
    }
    return false;
}

bool c2_open(const char *method, const char *path) {
    const bool get = strcmp(method, "GET") == 0 || strcmp(method, "HEAD") == 0;
    const size_t n = strcspn(path, "?");
    if (strcmp(method, "POST") == 0)
        return (n == 6 && !strncmp(path, "/login", 6)) || (n == 7 && !strncmp(path, "/logout", 7));
    if (!get) return false;
    if ((n == 7 && !strncmp(path, "/health", 7)) || (n == 8 && !strncmp(path, "/healthz", 8))) return true;
    if (n <= 1) return true;
    if (path[0] != '/' || memchr(path + 1, '/', n - 1)) return false;
    static const char *const ext[] = { ".html", ".js", ".css", ".png", ".svg", ".ico", ".woff2", ".woff", ".ttf" };
    for (size_t i = 0; i < sizeof(ext) / sizeof(ext[0]); i++) {
        const size_t el = strlen(ext[i]);
        if (n > el && !strncmp(path + n - el, ext[i], el)) return true;
    }
    return false;
}

bool api_key_set_everywhere(const char *k, bool *made_cluster, int *told, int *others) {
    char hex[65];
    *made_cluster = false;
    *told = *others = 0;
    if (!wizard_own_key(hex, made_cluster)) return false;
    memset(hex, 0, sizeof(hex));
    if (!api_key_write(k) || !cluster_epoch_write(cluster_epoch() + 1)) return false;
    buf msg = {0};
    api_key_message(&msg, cluster_epoch());
    cluster_tell_all("/cluster/apikey/epoch", msg.ptr, told, others);
    buf_free(&msg);
    log_line("cluster: the API key was set, version %ld; %d of %d other Macs told", cluster_epoch(), *told, *others);
    return true;
}

void hex_of(const uint8_t *p, size_t n, char *out) {
    for (size_t i = 0; i < n; i++) snprintf(out + 2 * i, 3, "%02x", p[i]);
}

const char *content_type_for(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return "application/octet-stream";
    if (strcmp(dot, ".html") == 0) return "text/html; charset=utf-8";
    if (strcmp(dot, ".js") == 0) return "text/javascript; charset=utf-8";
    if (strcmp(dot, ".css") == 0) return "text/css; charset=utf-8";
    if (strcmp(dot, ".json") == 0) return "application/json";
    if (strcmp(dot, ".png") == 0) return "image/png";
    if (strcmp(dot, ".svg") == 0) return "image/svg+xml";
    if (strcmp(dot, ".woff2") == 0) return "font/woff2";
    return "application/octet-stream";
}

bool path_has_parent(const char *rel) {
    return strstr(rel, "..") != NULL;
}

static bool host_name_of(const char *host_port, char *out, size_t cap, bool *v6) {
    *v6 = false;
    snprintf(out, cap, "%s", host_port ? host_port : "");
    if (out[0] == '[') {
        char *close = strchr(out, ']');
        if (!close) return false;
        *close = '\0';
        memmove(out, out + 1, strlen(out + 1) + 1);
        *v6 = true;
        return out[0] != '\0';
    }
    char *colon = strrchr(out, ':');
    if (colon && strchr(out, ':') == colon) *colon = '\0';
    size_t n = strlen(out);
    if (n && out[n - 1] == '.') out[--n] = '\0';
    return n > 0;
}

static int search_domains(char out[][256], int cap) {
    pthread_mutex_lock(&g_search_mu);
    const double t = now_sec();
    if (g_search_at < 0.0 || t - g_search_at > 60.0) {
        g_search_at = t;
        g_search_n = 0;
        FILE *f = fopen("/etc/resolv.conf", "r");
        char line[1024];
        while (f && fgets(line, sizeof(line), f)) {
            char *save = NULL, *w = strtok_r(line, " \t\r\n", &save);
            if (!w || (strcmp(w, "search") != 0 && strcmp(w, "domain") != 0)) continue;
            while ((w = strtok_r(NULL, " \t\r\n", &save)) && g_search_n < SEARCH_DOMAINS) {
                size_t n = strlen(w);
                while (n && w[n - 1] == '.') w[--n] = '\0';
                if (n) snprintf(g_search[g_search_n++], sizeof(g_search[0]), "%s", w);
            }
        }
        if (f) fclose(f);
    }
    const int n = g_search_n < cap ? g_search_n : cap;
    for (int i = 0; i < n; i++) snprintf(out[i], 256, "%s", g_search[i]);
    pthread_mutex_unlock(&g_search_mu);
    return n;
}

static bool name_is_this_hosts(const char *h) {
    char me[256];
    if (gethostname(me, sizeof(me)) != 0) return false;
    me[sizeof(me) - 1] = '\0';
    size_t m = strlen(me);
    if (m > 6 && strcasecmp(me + m - 6, ".local") == 0) me[m - 6] = '\0';
    if (strcasecmp(h, me) == 0) return true;
    m = strlen(me);
    if (!m || strncasecmp(h, me, m) != 0 || h[m] != '.') return false;
    char dom[SEARCH_DOMAINS][256];
    const int n = search_domains(dom, SEARCH_DOMAINS);
    for (int i = 0; i < n; i++)
        if (strcasecmp(h + m + 1, dom[i]) == 0) return true;
    return false;
}

bool origin_on_this_network(const char *origin) {
    for (const char *c = origin; *c; c++)
        if (!isalnum((unsigned char)*c) && !strchr(".-:/[]", *c)) return false;
    const char *a = origin;
    if (strncasecmp(a, "http://", 7) == 0) a += 7;
    else if (strncasecmp(a, "https://", 8) == 0) a += 8;
    else return false;
    char h[256];
    bool v6;
    if (!host_name_of(a, h, sizeof(h), &v6)) return false;
    struct in_addr a4;
    struct in6_addr a6;
    if (v6) {
        if (inet_pton(AF_INET6, h, &a6) != 1) return false;
        return IN6_IS_ADDR_LOOPBACK(&a6) || IN6_IS_ADDR_LINKLOCAL(&a6) || (a6.s6_addr[0] & 0xfe) == 0xfc;
    }
    if (inet_pton(AF_INET, h, &a4) == 1) {
        const uint32_t ip = ntohl(a4.s_addr);
        return (ip >> 24) == 127 || (ip >> 24) == 10 || (ip >> 20) == 0xac1 || (ip >> 16) == 0xc0a8 ||
               (ip >> 16) == 0xa9fe;
    }
    const size_t n = strlen(h);
    if (strcasecmp(h, "localhost") == 0) return true;
    if (n > 6 && strcasecmp(h + n - 6, ".local") == 0) return true;
    char dom[6][256];
    const int nd = search_domains(dom, 6);
    for (int i = 0; i < nd; i++) {
        const size_t dl = strlen(dom[i]);
        if (dl && n > dl + 1 && h[n - dl - 1] == '.' && strcasecmp(h + n - dl, dom[i]) == 0) return true;
    }
    return name_is_this_hosts(h);
}

bool host_is_this_machine(const char *host_port) {
    char h[256];
    bool v6;
    if (!host_name_of(host_port, h, sizeof(h), &v6)) return false;
    struct in_addr a4;
    struct in6_addr a6;
    if (v6) return inet_pton(AF_INET6, h, &a6) == 1;
    if (inet_pton(AF_INET, h, &a4) == 1 || inet_pton(AF_INET6, h, &a6) == 1) return true;
    const size_t n = strlen(h);
    if (strcasecmp(h, "localhost") == 0) return true;
    if (n > 6 && strcasecmp(h + n - 6, ".local") == 0) return true;
    return name_is_this_hosts(h);
}
