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

#include "supervisor.h"

#include "access.h"

#include "bench.h"

#include "cluster.h"

#include "console.h"

#include "launch.h"

#include "metrics.h"

#include "pages.h"

#include "plan.h"

#include "relay.h"

#include "restore.h"

#include "settings.h"
#include "share.h"

#include "setup.h"

#include "status.h"

#include "tensor.h"

#include "update.h"

#include "util.h"

static bool setting_present_in(const jv *obj, const setting_def *d) {
    if (!jv_is_obj(obj)) return false;
    if (jv_get(obj, d->body) || jv_get(obj, d->key)) return true;
    const jv *nested = jv_get(obj, "settings");
    return jv_is_obj(nested) && (jv_get(nested, d->body) || jv_get(nested, d->key));
}

static bool key_in_settings(const char *key) {
    for (int k = 0; k < SETTING_COUNT; k++)
        if (strcmp(g_settings[k].key, key) == 0) return true;
    return false;
}

config g_cfg = {.log_rotate_bytes = LOG_ROTATE_BYTES};

char g_dl_state_path[MAX_PATH_LEN];

double g_proc_started = 0.0;

__thread char request_content_type[128];

__thread char request_origin[256];

__thread char request_host[256];

__thread char request_agent[128];

__thread char request_client[48];

__thread char request_app_token[80];

__thread char request_signature[256];

__thread char request_proof_nonce[40];

__thread char request_authorization[160];

__thread char request_cookie[1024];

__thread long long request_range_from = -1;

__thread long long request_range_to = -1;

__thread char request_id[96];

__thread bool request_wants_timings;

typedef struct {
    int fd;
} client_arg;

#define MAX_REQUEST_BODY (64u * 1024u * 1024u)

#define REQUEST_SECONDS 30.0

static void arm_request_deadline(int fd, double started_at);
static bool read_request(int fd, char *method, char *path,
                         char **body, size_t *blen,
                         bool *too_large, bool *incomplete, bool *timed_out);
static void *client_entry(void *arg);
static void *client_thread(void *arg);
static int parse_args(int argc, char **argv);
int main(int argc, char **argv);

static void arm_request_deadline(int fd, double started_at) {
    double left = REQUEST_SECONDS - (now_sec() - started_at);
    if (left < 0.05) left = 0.05;
    struct timeval tv;
    tv.tv_sec = (time_t)left;
    tv.tv_usec = (suseconds_t)((left - (double)tv.tv_sec) * 1000000.0);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static bool read_request(int fd, char *method, char *path,
                         char **body, size_t *blen,
                         bool *too_large, bool *incomplete, bool *timed_out) {
    *too_large = false;
    *incomplete = false;
    *timed_out = false;
    (void)method;
    (void)path;
    request_content_type[0] = '\0';
    request_origin[0] = '\0';
    request_host[0] = '\0';
    request_agent[0] = '\0';
    request_client[0] = '\0';
    request_app_token[0] = '\0';
    request_signature[0] = '\0';
    request_proof_nonce[0] = '\0';
    request_authorization[0] = '\0';
    request_cookie[0] = '\0';
    request_range_from = -1;
    request_range_to = -1;
    request_id[0] = '\0';
    request_wants_timings = false;
    const double started_at = now_sec();
    char raw[MAX_REQ];
    size_t used = 0;
    char *blank = NULL;
    while (used + 1 < sizeof(raw)) {
        arm_request_deadline(fd, started_at);
        ssize_t n = recv(fd, raw + used, sizeof(raw) - 1 - used, 0);
        if (n <= 0) {
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                *timed_out = true;
            return false;
        }
        used += (size_t)n;
        raw[used] = '\0';
        blank = strstr(raw, "\r\n\r\n");
        if (blank) break;
    }
    if (!blank) return false;
    size_t header_len = (size_t)(blank - raw);
    char *body_at = blank + 4;
    size_t body_have = used > header_len + 4 ? used - (header_len + 4) : 0;

    char *line_end = strstr(raw, "\r\n");
    if (!line_end) return false;
    *line_end = '\0';
    if (sscanf(raw, "%15s %4095s", method, path) != 2) return false;

    size_t content_length = 0;
    for (char *line = line_end + 2; (size_t)(line - raw) < header_len && *line;) {
        char *next = strstr(line, "\r\n");
        if (!next || next == line) break;
        *next = '\0';
        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            const unsigned long long claimed = strtoull(line + 15, NULL, 10);
            if (claimed > MAX_REQUEST_BODY) {
                *too_large = true;
                return true;
            }
            content_length = (size_t)claimed;
        } else if (strncasecmp(line, "Content-Type:", 13) == 0) {
            const char *v = line + 13;
            while (*v == ' ') v++;
            snprintf(request_content_type, sizeof(request_content_type), "%s", v);
        } else if (strncasecmp(line, "Origin:", 7) == 0) {
            const char *v = line + 7;
            while (*v == ' ') v++;
            snprintf(request_origin, sizeof(request_origin), "%s", v);
        } else if (strncasecmp(line, "User-Agent:", 11) == 0) {
            const char *v = line + 11;
            while (*v == ' ') v++;
            snprintf(request_agent, sizeof(request_agent), "%s", v);
        } else if (strncasecmp(line, "X-Jucee-Signature:", 18) == 0) {
            const char *v = line + 18;
            while (*v == ' ') v++;
            snprintf(request_signature, sizeof(request_signature), "%s", v);
        } else if (strncasecmp(line, "Authorization:", 14) == 0) {
            const char *v = line + 14;
            while (*v == ' ') v++;
            snprintf(request_authorization, sizeof(request_authorization), "%s", v);
        } else if (strncasecmp(line, "Cookie:", 7) == 0) {
            const char *v = line + 7;
            while (*v == ' ') v++;
            snprintf(request_cookie, sizeof(request_cookie), "%s", v);
        } else if (strncasecmp(line, "X-Jucee-Client:", 15) == 0) {
            const char *v = line + 15;
            while (*v == ' ') v++;
            snprintf(request_client, sizeof(request_client), "%s", v);
        } else if (strncasecmp(line, "X-Request-Id:", 13) == 0) {
            const char *v = line + 13;
            while (*v == ' ') v++;
            snprintf(request_id, sizeof(request_id), "%s", v);
        } else if (strncasecmp(line, "X-Jucee-Timings:", 16) == 0) {
            const char *v = line + 16;
            while (*v == ' ') v++;
            request_wants_timings = strcmp(v, "0") != 0;
        } else if (strncasecmp(line, "X-Jucee-App:", 12) == 0) {
            const char *v = line + 12;
            while (*v == ' ') v++;
            snprintf(request_app_token, sizeof(request_app_token), "%s", v);
        } else if (strncasecmp(line, "Host:", 5) == 0) {
            const char *v = line + 5;
            while (*v == ' ') v++;
            snprintf(request_host, sizeof(request_host), "%s", v);
        } else if (strncasecmp(line, "Range:", 6) == 0) {
            const char *v = line + 6;
            while (*v == ' ') v++;
            char *end = NULL;
            if (strncasecmp(v, "bytes=", 6) == 0) {
                const long long from = strtoll(v + 6, &end, 10);
                if (end && *end == '-' && from >= 0) {
                    request_range_from = from;
                    if (end[1] >= '0' && end[1] <= '9') {
                        char *stop = NULL;
                        const long long to = strtoll(end + 1, &stop, 10);
                        if (to >= from) request_range_to = to;
                    }
                }
            }
        }
        line = next + 2;
    }

    *blen = 0;
    *body = NULL;
    if (content_length > 0) {
        char *buf = malloc(content_length + 1);
        if (!buf) return false;
        size_t copied = body_have < content_length ? body_have : content_length;
        if (copied) memcpy(buf, body_at, copied);
        while (copied < content_length) {
            arm_request_deadline(fd, started_at);
            ssize_t n = recv(fd, buf + copied, content_length - copied, 0);
            if (n <= 0) {
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                    *timed_out = true;
                break;
            }
            copied += (size_t)n;
        }
        if (copied < content_length) {
            free(buf);
            *incomplete = true;
            return true;
        }
        buf[copied] = '\0';
        *body = buf;
        *blen = copied;
    }
    return true;
}

static void *client_entry(void *arg) {
    void *result = client_thread(arg);
    clients_leave();
    return result;
}

static bool utf8_well_formed(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        if (*p < 0x80) { p++; continue; }
        int more = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (*p >= 0xC2 && *p <= 0xDF) more = 1;
        else if (*p >= 0xE0 && *p <= 0xEF) {
            more = 2;
            if (*p == 0xE0) lo = 0xA0;
            if (*p == 0xED) hi = 0x9F;
        } else if (*p >= 0xF0 && *p <= 0xF4) {
            more = 3;
            if (*p == 0xF0) lo = 0x90;
            if (*p == 0xF4) hi = 0x8F;
        } else return false;
        p++;
        for (int k = 0; k < more; k++, p++) {
            if (*p < (k ? 0x80 : lo) || *p > (k ? 0xBF : hi)) return false;
        }
    }
    return true;
}

static void *client_thread(void *arg) {
    client_arg *ca = arg;
    int fd = ca->fd;
    free(ca);

    char method[16] = "", path[MAX_PATH_LEN] = "";
    char *request_body __attribute__((cleanup(free_request_body))) = NULL;
    size_t blen = 0;
    bool too_large = false, incomplete = false, timed_out = false;
    if (!read_request(fd, method, path, &request_body, &blen, &too_large, &incomplete,
                      &timed_out) ||
        timed_out) {
        if (timed_out)
            respond_error(fd, 408, "request_timeout",
                          "The request did not arrive in time.");
        close(fd);
        return NULL;
    }
    if (too_large) {
        respond_error(fd, 413, "body_too_large",
                      "The request is larger than this Jucee will hold.");
        close(fd);
        return NULL;
    }
    if (incomplete) {
        respond_error(fd, 400, "incomplete_body",
                      "The request stopped before the length it said it would send.");
        close(fd);
        return NULL;
    }
    const char *body = request_body ? request_body : "";
    extern __thread char request_content_type[128];
    extern __thread char request_origin[256];
    extern __thread char request_host[256];
    if (request_host[0] && !host_is_this_machine(request_host)) {
        static double said_at = -1.0;
        const double t = now_sec();
        if (said_at < 0.0 || t - said_at > 60.0) {
            said_at = t;
            log_line("refused request for unknown host %s", request_host);
        }
        respond_error(fd, 403, "foreign_host",
                      "This Jucee answers only under its address, localhost, its .local name or its own host name.");
        close(fd);
        return NULL;
    }
    if (request_origin[0] &&
        (strcmp(method, "POST") == 0 || strcmp(method, "PUT") == 0 ||
         strcmp(method, "PATCH") == 0 || strcmp(method, "DELETE") == 0)) {
        const char *their_host = request_origin;
        if (strncasecmp(their_host, "http://", 7) == 0) their_host += 7;
        else if (strncasecmp(their_host, "https://", 8) == 0) their_host += 8;
        if (!request_host[0] || strcasecmp(their_host, request_host) != 0) {
            log_line("refused write from %s (expected host %s)", request_origin,
                     request_host[0] ? request_host : "unknown");
            respond_error(fd, 403, "foreign_origin",
                          "A page from another site cannot write to this Jucee.");
            close(fd);
            return NULL;
        }
    }
    if (request_origin[0] && !request_client[0])
        snprintf(request_client, sizeof(request_client), "console");
    const char *self_content_type = request_content_type;
    if (blen > 0 && strncasecmp(self_content_type, "application/json", 16) != 0) {
        log_line("refused %s body (%zu bytes) on %s", self_content_type, blen, path);
        respond_error(fd, 415, "unsupported_media_type",
                      "This Jucee takes JSON only.");
        close(fd);
        return NULL;
    }
    uint8_t c2_key[32];
    const bool peer_proof = request_signature[0] &&
        ((strcmp(method, "POST") == 0 && strcmp(path, "/instance") == 0) ||
         (strcmp(method, "GET") == 0 &&
          (strcmp(path, "/models") == 0 || strcmp(path, "/instance") == 0 ||
           strcmp(path, "/supervisor") == 0 || strcmp(path, "/registry/here") == 0 ||
           strncmp(path, "/models/file/meta?", sizeof("/models/file/meta?") - 1) == 0 ||
           strncmp(path, "/models/pull?ticket=", sizeof("/models/pull?ticket=") - 1) == 0)));
    if ((!peer_is_loopback(fd) || peer_proof) && !c2_open(method, path) && cluster_key(c2_key)) {
        memset(c2_key, 0, sizeof(c2_key));
        char why[256] = "";
        int st = 0;
        if (request_signature[0]) st = cluster_verify(method, path, body, blen, why, sizeof(why));
        else if (!c2_bearer_ok() && !c2_cookie_ok()) {
            st = 401;
            snprintf(why, sizeof(why), method_writes(method) ?
                     "this machine is in a cluster: a write from another machine is signed with the cluster's key "
                     "(X-Jucee-Signature), or carries its API key (log in, or send Authorization: Bearer)" :
                     "this Jucee is in a cluster: log in with its API key, or send it as Authorization: Bearer");
        }
        if (st) {
            char from[64] = "";
            remote_ip(fd, from, sizeof(from));
            log_line("refused %s %s from %s (%s): %s", method, path, from[0] ? from : "unknown address",
                     request_agent[0] ? request_agent : "no user agent", why);
            respond_error(fd, st, request_signature[0] ? "unsigned" :
                          method_writes(method) ? "unsigned" : "login_required", why);
            close(fd);
            return NULL;
        }
        if (request_signature[0]) sscanf(request_signature, "v1 %*s %32[0-9a-f]", request_proof_nonce);
    }
    char query[2048] = "";
    char *qmark = strchr(path, '?');
    if (qmark) {
        snprintf(query, sizeof(query), "%s", qmark + 1);
        *qmark = '\0';
    }

    if (strncmp(path, RESTORE_PATH, sizeof(RESTORE_PATH) - 1) == 0) {
        if (restore_answer(fd, method, path + sizeof(RESTORE_PATH) - 1, query, body, blen)) return NULL;
    } else if (strcmp(path, "/requests") == 0) {
        char from_text[24] = "", limit_text[16] = "";
        query_value(query, "from", from_text, sizeof(from_text));
        query_value(query, "limit", limit_text, sizeof(limit_text));
        long from = from_text[0] ? strtol(from_text, NULL, 10) : 0;
        if (from < 0) from = 0;
        int limit = limit_text[0] ? atoi(limit_text) : 2000;
        if (limit <= 0) limit = 2000;
        if (limit > 20000) limit = 20000;
        buf b = {0};
        pthread_mutex_lock(&g_metrics.mu);
        long next = from;
        int written = 0;
        buf start = {0};
        for (int i = 0; i < g_metrics.history_n && written < limit; i++) {
            const long absolute = g_metrics.history_first + i;
            if (absolute < from) continue;
            if (written) buf_putc_write(&start, ',');
            metrics_record_json(&start, &g_metrics.history[i]);
            written++;
            next = absolute + 1;
        }
        buf_printf(&b, "{\"total\":%ld,\"first\":%ld,\"next\":%ld,",
                   g_metrics.requests_total, g_metrics.history_first, next);
        if (g_metrics.batch_lines > 0) {
            buf_printf(&b, "\"decodeBatches\":{\"lines\":%lld,\"together\":%lld,\"rows\":%lld",
                       g_metrics.batch_lines, g_metrics.batch_together, g_metrics.batch_rows);
            if (g_metrics.batch_turns[0]) {
                buf_puts(&b, ",\"turns\":");
                json_escape(&b, g_metrics.batch_turns);
            }
            bool any_counts = false;
            for (int c = 1; c <= BENCH_AT_ONCE_MAX; c++) {
                if (g_metrics.batch_count_steps[c] > 0) { any_counts = true; break; }
            }
            if (any_counts) {
                buf_puts(&b, ",\"byCount\":{");
                bool first = true;
                for (int c = 1; c <= BENCH_AT_ONCE_MAX; c++) {
                    if (g_metrics.batch_count_steps[c] <= 0) continue;
                    if (!first) buf_putc_write(&b, ',');
                    first = false;
                    buf_printf(&b, "\"%d\":{\"steps\":%lld,\"tokens\":%lld,\"ms\":%.3f}",
                               c, g_metrics.batch_count_steps[c], g_metrics.batch_count_tokens[c],
                               g_metrics.batch_count_ms[c]);
                }
                buf_puts(&b, "}");
            }
            buf_puts(&b, "},");
        }
        buf_puts(&b, "\"requests\":[");
        if (start.ptr) buf_puts(&b, start.ptr);
        buf_puts(&b, "]}");
        buf_free(&start);
        pthread_mutex_unlock(&g_metrics.mu);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (!strncmp(path, "/requests/", 10) && path[10]) {
        buf b = {0};
        int found = 0;
        pthread_mutex_lock(&g_metrics.mu);
        for (int i = g_metrics.history_n - 1; i >= 0; i--) {
            if (strcmp(g_metrics.history[i].id, path + 10) != 0) continue;
            metrics_record_json(&b, &g_metrics.history[i]);
            found = 1;
            break;
        }
        pthread_mutex_unlock(&g_metrics.mu);
        if (!found) {
            buf_free(&b);
            respond_error(fd, 404, "not_found", "No request with that id on this machine.");
        } else {
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/cluster/bench") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char host[256] = "", port_text[16] = "", action[16] = "", id[48] = "";
            json_field(body, "host", host, sizeof(host));
            json_field(body, "port", port_text, sizeof(port_text));
            json_field(body, "action", action, sizeof(action));
            json_field(body, "id", id, sizeof(id));
            const int peer_port = atoi(port_text);
            const bool remove = strcmp(action, "remove") == 0;
            if (!host[0] || peer_port <= 0) {
                respond_error(fd, 400, "no_address", "No address for that machine.");
            } else if (!remove && strcmp(action, "stop") != 0) {
                respond_error(fd, 400, "no_action", "Say stop or remove.");
            } else if (remove && !bench_id_ok(id)) {
                respond_error(fd, 404, "not_found", "No such benchmark.");
            } else {
                char ip[64] = "", target[96];
                if (!peer_ip(host, peer_port, ip, sizeof(ip)))
                    snprintf(ip, sizeof(ip), "%s", host);
                snprintf(target, sizeof(target), remove ? "/bench/results/%s" : "/bench", id);
                buf reply = {0};
                const int status = peer_send("DELETE", ip, peer_port, target, "", &reply);
                log_line("benchmark: asked %s:%d to %s%s%s (%d)", host, peer_port,
                         remove ? "remove " : "stop its benchmark", remove ? id : "", "", status);
                if (status == 0)
                    respond_error(fd, 502, "no_answer", "That machine did not answer.");
                else {
                    if (!remove && status >= 200 && status < 300) peers_wake_probe();
                    respond(fd, status, "application/json", reply.ptr ? reply.ptr : "", reply.len);
                }
                buf_free(&reply);
            }
        }
    } else if (strcmp(path, "/bench") == 0 || strncmp(path, "/bench/", 7) == 0) {
        bench_route(fd, method, path, query, body);
    } else if (strcmp(path, "/models/catalog") == 0) {
        buf b = {0};
        payload_catalog(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/models/token") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char token[512] = "";
            json_field(body, "token", token, sizeof(token));
            if (!hf_token_write(token)) {
                respond_error(fd, 500, "token_not_saved",
                              "The token could not be written on this machine.");
            } else {
                buf b = {0};
                buf_printf(&b, "{\"ok\":true,\"hfToken\":%s}", token[0] ? "true" : "false");
                respond_json(fd, 200, &b);
                buf_free(&b);
                log_line("hf token: %s", token[0] ? "saved" : "cleared");
            }
        }
    } else if (strcmp(path, "/models/download") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                char id[128] = "", why[512] = "";
                const char *at = strstr(body, "\"id\"");
                if (at) {
                    at = strchr(at, ':');
                    if (at) {
                        at = strchr(at, '"');
                        if (at) {
                            at++;
                            size_t j = 0;
                            while (*at && *at != '"' && j + 1 < sizeof(id)) id[j++] = *at++;
                            id[j] = '\0';
                        }
                    }
                }
                if (!id[0]) {
                    respond_error(fd, 400, "no_id", "No target given.");
                } else {
                    int status = start_download_body(id, body, why, sizeof(why));
                    if (status == 202) {
                        buf b = {0};
                        payload_download(&b);
                        respond_json(fd, 202, &b);
                        buf_free(&b);
                    } else {
                        respond_error(fd, status, "fetch_refused", why);
                    }
                }
            }
        } else if (strcmp(method, "DELETE") == 0) {
            char want[128] = "";
            const char *at = strstr(query, "id=");
            if (at) {
                at += 3;
                size_t j = 0;
                while (*at && *at != '&' && *at != ' ' && j + 1 < sizeof(want))
                    want[j++] = *at++;
                want[j] = '\0';
            }
            if (want[0]) {
                bool dropped = false;
                pthread_mutex_lock(&g_dl.mu);
                for (int q = 0; q < g_dl.queue_n; q++) {
                    if (!strcmp(g_dl.queue[q], want)) {
                        for (int r = q; r + 1 < g_dl.queue_n; r++) {
                            snprintf(g_dl.queue[r], sizeof(g_dl.queue[0]), "%s", g_dl.queue[r + 1]);
                            snprintf(g_dl.queue_body[r], sizeof(g_dl.queue_body[0]), "%s", g_dl.queue_body[r + 1]);
                        }
                        g_dl.queue_n--;
                        dropped = true;
                        break;
                    }
                }
                pthread_mutex_unlock(&g_dl.mu);
                if (dropped) log_line("removed %s from download queue", want);
                buf b = {0};
                payload_download(&b);
                if (dropped) { respond_json(fd, 200, &b); }
                else respond_error(fd, 404, "not_queued", "That download is not in the queue.");
                buf_free(&b);
            } else {
                cancel_download();
                buf b = {0};
                payload_download(&b);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        } else {
            buf b = {0};
            payload_download(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/models/switch") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "Switching takes a POST request.");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char id[128] = "", target_id[128] = "", why[512] = "";
            json_top_field(body, "id", id, sizeof(id));
            json_top_field(body, "targetId", target_id, sizeof(target_id));
            const bool remove_old = json_top_bool(body, "removeOld") == 1;
            if (!id[0] && target_id[0]) snprintf(id, sizeof(id), "%s", target_id);
            if (!target_id[0] && id[0]) snprintf(target_id, sizeof(target_id), "%s", id);
            buf b = {0};
            const int st = models_switch_update(id, target_id, remove_old, &b, why, sizeof(why));
            if (st == 200) {
                respond_json(fd, 200, &b);
            } else {
                respond_error(fd, st,
                              st == 409 ? "model_running" : st == 404 ? "not_found" : "switch_refused",
                              why[0] ? why : "Could not switch to the newer model version.");
            }
            buf_free(&b);
        }
    } else if (strcmp(path, "/models/download/pause") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "Pausing takes a POST request.");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            pthread_mutex_lock(&g_dl.mu);
            const bool active = g_dl.active;
            const bool is_split = g_dl.split;
            const pid_t pid = active ? g_dl.pid : 0;
            const bool pause = strstr(body, "true") != NULL;
            if (active && is_split) g_dl.paused = pause;
            pthread_mutex_unlock(&g_dl.mu);
            if (!active) {
                char why[256] = "";
                const int hst = split_handoff_pause(pause, why, sizeof(why));
                if (hst == 200) {
                    buf b = {0};
                    payload_download(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else {
                    respond_error(fd, hst, hst == 409 ? "no_fetch" : "signal_failed",
                                  why[0] ? why : "No download is running.");
                }
            } else if (!is_split && pid <= 0) {
                respond_error(fd, 409, "no_fetch", "No download is running.");
            } else if (is_split) {
                buf b = {0};
                payload_download(&b);
                respond_json(fd, 200, &b);
                buf_free(&b);
            } else {
                const int stop = pause ? SIGSTOP : SIGCONT;
                if (kill(-pid, stop) != 0 && kill(pid, stop) != 0) {
                    respond_error(fd, 500, "signal_failed",
                                  "This machine refused to stop that download.");
                } else {
                    buf b = {0};
                    payload_download(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                }
            }
        }
    } else if (strcmp(path, "/models/partials") == 0) {
        if (strcmp(method, "GET") == 0) {
            buf b = {0}; payload_partials(&b); respond_json(fd, 200, &b); buf_free(&b);
        } else if (strcmp(method, "DELETE") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                char file[512] = "", why[640] = "";
                query_value(query, "file", file, sizeof(file));
                const int status = partial_remove(file, why, sizeof(why));
                if (status == 200) {
                    buf b = {0};
                    payload_partials(&b);
                    if (why[0] && b.len > 0 && b.ptr[b.len - 1] == '}') {
                        b.len--;
                        buf_puts(&b, ",\"note\":");
                        json_escape(&b, why);
                        buf_putc_write(&b, '}');
                    }
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else respond_error(fd, status, status == 409 ? "busy" : "refused", why);
            }
        } else respond_error(fd, 405, "method", "GET, DELETE");
    } else if (strcmp(path, "/models/split/spans") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!g_cfg.allow_control) respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        else serve_split_spans(fd, body);
    } else if (strcmp(path, "/models/split/fetch") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!g_cfg.allow_control) respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        else serve_split_fetch(fd, body);
    } else if (strcmp(path, "/models/split/finish") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!g_cfg.allow_control) respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        else serve_split_finish(fd, body);
    } else if (strcmp(path, "/models/split/topup") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!g_cfg.allow_control) respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        else serve_split_topup(fd, body);
    } else if (strcmp(path, "/models/file/meta") == 0) {
        if (strcmp(method, "GET") == 0) serve_model_metadata(fd, query);
        else respond_error(fd, 405, "method", "GET");
    } else if (strcmp(path, "/models/file") == 0) {
        sends_move(1);
        serve_model_file(fd, query);
        sends_move(-1);
    } else if (strcmp(path, "/app/bundle") == 0) {
        sends_move(1);
        serve_app_bundle(fd);
        sends_move(-1);
    } else if (strncmp(path, "/cluster/", 9) == 0 &&
               (wizard_route(fd, method, path, query, body) || join_route(fd, method, path, body))) {
    } else if (strcmp(path, "/cluster/host") == 0 || strcmp(path, "/cluster/host/apply") == 0) {
        const bool get = strcmp(method, "GET") == 0;
        if (get && strcmp(path, "/cluster/host") == 0) {
            char chost[64] = "";
            long cepoch = 0;
            bool cactive = false, cconflict = false;
            cluster_host_status(chost, sizeof(chost), &cepoch, &cactive, &cconflict);
            buf b = {0};
            buf_puts(&b, "{\"host\":");
            json_escape(&b, chost);
            buf_puts(&b, ",\"fqdn\":");
            if (chost[0]) {
                char fqdn[80];
                snprintf(fqdn, sizeof(fqdn), "%s.local", chost);
                json_escape(&b, fqdn);
            } else {
                buf_puts(&b, "\"\"");
            }
            buf_printf(&b, ",\"epoch\":%ld,\"active\":%s,\"conflict\":%s}",
                       cepoch, cactive ? "true" : "false", cconflict ? "true" : "false");
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else if (strcmp(path, "/cluster/host/apply") == 0) {
            char raw[128] = "", etext[32] = "", saved[64] = "", why[256] = "";
            if (body) {
                json_field(body, "host", raw, sizeof(raw));
                json_field(body, "epoch", etext, sizeof(etext));
            }
            const long ep = etext[0] ? strtol(etext, NULL, 10) : 0;
            if (ep < 1) {
                respond_error(fd, 400, "bad_epoch", "A cluster host update requires a positive epoch.");
            } else if (!cluster_host_set(raw, ep, true, saved, sizeof(saved), why, sizeof(why))) {
                respond_error(fd, 400, "bad_cluster_host", why[0] ? why : "Invalid cluster name.");
            } else {
                long cur_ep = 0;
                cluster_host_status(saved, sizeof(saved), &cur_ep, NULL, NULL);
                buf b = {0};
                buf_puts(&b, "{\"ok\":true,\"host\":");
                json_escape(&b, saved);
                buf_printf(&b, ",\"epoch\":%ld}", cur_ep);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        } else {
            char raw[128] = "", saved[64] = "", why[256] = "";
            if (body) json_field(body, "host", raw, sizeof(raw));
            if (!cluster_host_set(raw, 0, false, saved, sizeof(saved), why, sizeof(why))) {
                respond_error(fd, 400, "bad_cluster_host", why[0] ? why : "Invalid cluster name.");
            } else {
                long cur_ep = 0;
                bool cactive = false, cconflict = false;
                cluster_host_status(saved, sizeof(saved), &cur_ep, &cactive, &cconflict);
                buf msg = {0};
                buf_puts(&msg, "{\"host\":");
                json_escape(&msg, saved);
                buf_printf(&msg, ",\"epoch\":%ld}", cur_ep);
                struct { char host[256]; int port; } m[PEER_MAX];
                int n = 0;
                pthread_mutex_lock(&g_peers_mu);
                for (int i = 0; i < g_peer_count && n < PEER_MAX; i++) {
                    if (!g_peers[i].answered || g_peers[i].offline || !g_peers[i].member) continue;
                    snprintf(m[n].host, sizeof(m[n].host), "%s",
                             g_peers[i].ip[0] ? g_peers[i].ip : g_peers[i].host);
                    m[n].port = g_peers[i].port;
                    n++;
                }
                pthread_mutex_unlock(&g_peers_mu);
                int told = 0;
                for (int i = 0; i < n; i++) {
                    if (peer_post(m[i].host, m[i].port, "/cluster/host/apply", msg.ptr, NULL) == 200) told++;
                }
                buf_free(&msg);
                buf b = {0};
                buf_puts(&b, "{\"ok\":true,\"host\":");
                json_escape(&b, saved);
                buf_puts(&b, ",\"fqdn\":");
                if (saved[0]) {
                    char fqdn[80];
                    snprintf(fqdn, sizeof(fqdn), "%s.local", saved);
                    json_escape(&b, fqdn);
                } else {
                    buf_puts(&b, "\"\"");
                }
                buf_printf(&b, ",\"epoch\":%ld,\"active\":%s,\"conflict\":%s,\"told\":%d,\"others\":%d}",
                           cur_ep, cactive ? "true" : "false", cconflict ? "true" : "false", told, n);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        }
    } else if (strcmp(path, "/cluster/community-upload/apply") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char offtext[16] = "", etext[32] = "";
            if (body) {
                json_field(body, "off", offtext, sizeof(offtext));
                json_field(body, "epoch", etext, sizeof(etext));
            }
            const long epoch = etext[0] ? strtol(etext, NULL, 10) : 0;
            const bool off = !strcmp(offtext, "true") || !strcmp(offtext, "1");
            if (epoch < 1) {
                respond_error(fd, 400, "bad_epoch",
                              "A benchmark upload update requires a positive epoch.");
            } else {
                const bool applied = community_upload_policy_accept(off, epoch);
                buf b = {0};
                buf_printf(&b, "{\"ok\":true,\"applied\":%s,\"epoch\":%ld}",
                           applied ? "true" : "false", community_upload_policy_epoch());
                if (applied)
                    log_line("engine settings: upload finished benchmarks %s from a cluster peer",
                             off ? "off" : "on");
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        }
    } else if (strcmp(path, "/cluster/port") == 0 || strcmp(path, "/cluster/port/check") == 0 ||
               strcmp(path, "/cluster/port/apply") == 0) {
        char ptext[16] = "";
        if (body) json_field(body, "port", ptext, sizeof(ptext));
        const int want = atoi(ptext);
        const bool get = strcmp(method, "GET") == 0;
        if (get && strcmp(path, "/cluster/port") == 0) {
            buf b = {0};
            buf_printf(&b, "{\"port\":%d}", g_cfg.port);
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else if (want < 1024 || want > 49151) {
            respond_error(fd, 400, "bad_port", "A port is a number from 1024 to 49151.");
        } else if (strcmp(path, "/cluster/port/check") == 0) {
            char holder[160];
            buf b = {0};
            const bool running = g_child_pid > 0;
            const bool free_here = !running && port_free_here(want, holder, sizeof(holder));
            buf_printf(&b, "{\"free\":%s,\"running\":%s,\"takenBy\":", free_here ? "true" : "false",
                       running ? "true" : "false");
            json_escape(&b, holder);
            buf_puts(&b, "}");
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else if (strcmp(path, "/cluster/port/apply") == 0) {
            char pf[MAX_PATH_LEN];
            port_file(pf, sizeof(pf));
            char port_line[32];
            const int port_len = snprintf(port_line, sizeof(port_line), "%d\n", want);
            if (g_child_pid > 0) {
                respond_error(fd, 409, "model_running", "This machine is running a model. Stop it, then move the port.");
            } else if (port_len <= 0 || (size_t)port_len >= sizeof(port_line) ||
                       !write_file_atomic(pf, port_line, (size_t)port_len)) {
                respond_error(fd, 500, "cannot_write", "This machine could not write its port.");
            } else {
                log_line("port: changed from %d to %d", g_cfg.port, want);
                buf ok = {0};
                buf_puts(&ok, "{\"ok\":true}");
                respond_json(fd, 200, &ok);
                buf_free(&ok);
                pthread_t th;
                if (pthread_create(&th, NULL, port_restart_main, NULL) == 0) pthread_detach(th);
            }
        } else {
            struct { char host[256]; int port; } m[PEER_MAX];
            int n = 0;
            pthread_mutex_lock(&g_peers_mu);
            for (int i = 0; i < g_peer_count && n < PEER_MAX; i++) {
                if (!g_peers[i].answered || g_peers[i].offline) continue;
                snprintf(m[n].host, sizeof(m[n].host), "%s", g_peers[i].host);
                m[n].port = g_peers[i].port;
                n++;
            }
            pthread_mutex_unlock(&g_peers_mu);
            char holder[160], why[512] = "", ask[48];
            snprintf(ask, sizeof(ask), "{\"port\":%d}", want);
            if (g_child_pid > 0) snprintf(why, sizeof(why), "This machine is running a model. Stop it, then move the port.");
            else if (!port_free_here(want, holder, sizeof(holder)))
                snprintf(why, sizeof(why), "Port %d is taken on this machine%s%s", want, holder[0] ? " by " : "", holder);
            for (int i = 0; !why[0] && i < n; i++) {
                buf reply = {0};
                const int st = peer_post(m[i].host, m[i].port, "/cluster/port/check", ask, &reply);
                if (st != 200) snprintf(why, sizeof(why), "%s did not answer when asked about the port.", m[i].host);
                else if (reply.ptr && strstr(reply.ptr, "\"running\":true"))
                    snprintf(why, sizeof(why), "%s is running a model. Stop it, then move the port.", m[i].host);
                else if (!reply.ptr || !strstr(reply.ptr, "\"free\":true")) {
                    char by[160] = "";
                    json_field(reply.ptr, "takenBy", by, sizeof(by));
                    snprintf(why, sizeof(why), "Port %d is taken on %s%s%s", want, m[i].host, by[0] ? " by " : "", by);
                }
                buf_free(&reply);
            }
            for (int i = 0; !why[0] && i < n; i++) {
                buf reply = {0};
                const int st = peer_post(m[i].host, m[i].port, "/cluster/port/apply", ask, &reply);
                if (st != 200) {
                    char said[256] = "";
                    if (reply.ptr) json_field(reply.ptr, "message", said, sizeof(said));
                    snprintf(why, sizeof(why), "%s did not move: %s", m[i].host, said[0] ? said : "it did not answer");
                }
                buf_free(&reply);
            }
            char pf[MAX_PATH_LEN];
            port_file(pf, sizeof(pf));
            char port_line[32];
            const int port_len = snprintf(port_line, sizeof(port_line), "%d\n", want);
            if (!why[0] && (port_len <= 0 || (size_t)port_len >= sizeof(port_line) ||
                            !write_file_atomic(pf, port_line, (size_t)port_len)))
                snprintf(why, sizeof(why), "This machine could not write its port.");
            if (why[0]) {
                respond_error(fd, 409, "port_not_moved", why);
            } else {
                log_line("port: changed from %d to %d (notified %d peer(s))", g_cfg.port, want, n);
                buf b = {0};
                buf_printf(&b, "{\"ok\":true,\"port\":%d,\"machines\":%d}", want, n + 1);
                respond_json(fd, 200, &b);
                buf_free(&b);
                pthread_t th;
                if (pthread_create(&th, NULL, port_restart_main, NULL) == 0) pthread_detach(th);
            }
        }
    } else if (strcmp(path, "/cluster/update") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char host[256] = "", port_text[16] = "";
            json_field(body, "host", host, sizeof(host));
            json_field(body, "port", port_text, sizeof(port_text));
            const int peer_port = atoi(port_text);
            buf b = {0};
            if (!host[0] || peer_port <= 0) {
                buf_puts(&b, "{\"ok\":false,\"detail\":\"no address for that machine\"}");
            } else {
                char ip[64] = "";
                if (!peer_ip(host, peer_port, ip, sizeof(ip)))
                    snprintf(ip, sizeof(ip), "%s", host);
                char me[64] = "";
                char ask[256] = "";
                if (!local_addr_for(ip, peer_port, me, sizeof(me))) {
                    buf_puts(&b, "{\"ok\":false,\"detail\":\"no address for this machine, as it sees it\"}");
                } else {
                    snprintf(ask, sizeof(ask), "{\"host\":\"%s\",\"port\":%d}", me, g_cfg.port);
                    buf reply = {0};
                    const int status = peer_post(ip, peer_port, "/app/pull", ask, &reply);
                    buf_free(&reply);
                    if (status == 202) {
                        buf_puts(&b, "{\"ok\":true,\"detail\":\"that machine is pulling this build\"}");
                        log_line("app update: requested this build from %s:%d", host, peer_port);
                    } else {
                        buf_printf(&b, "{\"ok\":false,\"detail\":\"that machine answered %d\"}",
                                   status);
                    }
                }
            }
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/cluster/stop") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char host[256] = "", port_text[16] = "";
            json_field(body, "host", host, sizeof(host));
            json_field(body, "port", port_text, sizeof(port_text));
            const int peer_port = atoi(port_text);
            if (!host[0] || peer_port <= 0) {
                respond_error(fd, 400, "no_address",
                              "No address for the machine that should stop.");
            } else {
                char ip[64] = "";
                if (!peer_ip(host, peer_port, ip, sizeof(ip)))
                    snprintf(ip, sizeof(ip), "%s", host);
                buf reply = {0};
                buf who = {0};
                buf_puts(&who, "{\"by\":");
                json_escape(&who, g_node.friendly_name[0] ? g_node.friendly_name : g_node.node_id);
                buf_puts(&who, "}");
                const int status = peer_send("DELETE", ip, peer_port, "/instance",
                                             who.ptr ? who.ptr : "", &reply);
                buf_free(&who);
                if (status == 200) {
                    log_line("stop: asked %s:%d to stop", host, peer_port);
                    peers_wake_probe();
                    respond(fd, 200, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                } else if (status == 0) {
                    log_line("stop: %s:%d did not respond", host, peer_port);
                    respond_error(fd, 502, "no_answer",
                                  "The machine to stop did not answer.");
                } else {
                    log_line("stop: %s:%d refused (HTTP %d)", host, peer_port, status);
                    respond(fd, status, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                }
                buf_free(&reply);
            }
        }
    } else if (strcmp(path, "/cluster/pull-stop") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char host[256] = "", port_text[16] = "";
            json_field(body, "host", host, sizeof(host));
            json_field(body, "port", port_text, sizeof(port_text));
            const int peer_port = atoi(port_text);
            if (!host[0] || peer_port <= 0) {
                respond_error(fd, 400, "no_address",
                              "No address for the machine whose download should stop.");
            } else {
                char ip[64] = "";
                if (!peer_ip(host, peer_port, ip, sizeof(ip)))
                    snprintf(ip, sizeof(ip), "%s", host);
                buf reply = {0};
                const int status = peer_send("DELETE", ip, peer_port, "/models/pull", "", &reply);
                if (status == 200) {
                    log_line("pull-stop: asked %s:%d to cancel transfer", host, peer_port);
                    respond(fd, 200, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                } else if (status == 0) {
                    log_line("pull-stop: %s:%d did not respond", host, peer_port);
                    respond_error(fd, 502, "no_answer",
                                  "The machine whose download should stop did not answer.");
                } else {
                    log_line("pull-stop: %s:%d refused (HTTP %d)", host, peer_port, status);
                    respond(fd, status, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                }
                buf_free(&reply);
            }
        }
    } else if (strcmp(path, "/cluster/launch") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method", "POST");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char host[256] = "", port_text[16] = "", via_host[256] = "", via_port_text[16] = "";
            json_top_field(body, "host", host, sizeof(host));
            json_top_field(body, "port", port_text, sizeof(port_text));
            json_top_field(body, "viaHost", via_host, sizeof(via_host));
            json_top_field(body, "viaPort", via_port_text, sizeof(via_port_text));
            const int peer_port = atoi(port_text);
            const int via_port = atoi(via_port_text);
            if (via_host[0] && via_port > 0 && !(host_is_local(via_host) && via_port == g_cfg.port)) {
                cluster_launch_via(fd, body, via_host, via_port);
            } else if (!host[0] || peer_port <= 0) {
                respond_error(fd, 400, "no_address",
                              "No address for the machine that should lead.");
            } else {
                const unsigned long stop_epoch = transfer_epoch();
                char ip[64] = "";
                if (!peer_ip(host, peer_port, ip, sizeof(ip)))
                    snprintf(ip, sizeof(ip), "%s", host);
                buf reply = {0};
                buf sent = {0};
                const bool via_relayed = json_top_bool(body, "viaRelayed") == 1;
                char *clean = strdup(body ? body : "");
                static const char *const drop_keys[] = { "viaRelayed", "viaHost", "viaPort" };
                for (size_t dk = 0; clean && dk < sizeof(drop_keys) / sizeof(drop_keys[0]); dk++) {
                    while (clean && json_top_value(clean, drop_keys[dk], NULL)) {
                        char *next = json_without(clean, drop_keys[dk]);
                        free(clean);
                        clean = next;
                    }
                }
                if (via_relayed) buf_puts(&sent, clean ? clean : "");
                else body_with_self_worker(&sent, clean ? clean : "", ip, peer_port);
                free(clean);
                const int status = peer_post(ip, peer_port, "/instance", sent.ptr, &reply);
                if (status == 202) {
                    log_line("launch: asked %s:%d to lead", host, peer_port);
                    peers_wake_probe();
                    respond(fd, 202, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                } else if (status == 0) {
                    log_line("launch: %s:%d did not respond", host, peer_port);
                    respond_error(fd, 502, "no_answer",
                                  "The machine that should lead did not answer.");
                } else if ((status == 404 || (status == 422 && json_top_bool(reply.ptr, "missingMain") == 1)) &&
                           cluster_launch_send(fd, host, peer_port, ip, sent.ptr, reply.ptr, stop_epoch)) {
                } else {
                    log_line("launch: %s:%d refused (HTTP %d)", host, peer_port, status);
                    respond(fd, status, "application/json",
                            reply.ptr ? reply.ptr : "", reply.len);
                }
                buf_free(&reply);
                buf_free(&sent);
            }
        }
    } else if (strcmp(path, "/app/release/install") == 0 || strcmp(path, "/app/release/check") == 0) {
        if (strcmp(method, "POST") != 0) {
            respond_error(fd, 405, "method_not_allowed", "POST only");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char why[512] = "";
            const int status = strcmp(path, "/app/release/install") == 0
                ? release_stage(why, sizeof(why)) : release_check_now(why, sizeof(why));
            if (status == 202) {
                buf b = {0};
                buf_puts(&b, "{\"ok\":true");
                payload_release_fields(&b);
                buf_puts(&b, "}");
                respond_json(fd, 202, &b);
                buf_free(&b);
            } else {
                respond_error(fd, status, "app_release_refused", why);
            }
        }
    } else if (strcmp(path, "/app/pull") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                char host[256] = "", port_text[16] = "", build[64] = "", why[512] = "";
                json_field(body, "host", host, sizeof(host));
                json_field(body, "port", port_text, sizeof(port_text));
                json_field(body, "build", build, sizeof(build));
                int status = start_app_pull(host, atoi(port_text), build, why, sizeof(why));
                if (status == 202) {
                    buf b = {0};
                    payload_pull(&b);
                    respond_json(fd, 202, &b);
                    buf_free(&b);
                } else {
                    respond_error(fd, status, "app_update_refused", why);
                }
            }
        } else {
            buf b = {0};
            payload_pull(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/update/hold") == 0) {
        const bool put = strcmp(method, "PUT") == 0;
        if (!put && strcmp(method, "DELETE") != 0) {
            respond_error(fd, 405, "method", "PUT or DELETE");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char why[256] = "";
            time_t until = 0;
            const int status = put ? update_hold_put(body, &until, why, sizeof(why))
                                   : update_hold_clear(why, sizeof(why));
            if (status == 200) {
                buf b = {0};
                buf_puts(&b, "{\"ok\":true");
                if (until) buf_printf(&b, ",\"updateHeldUntil\":%lld", (long long)until);
                buf_puts(&b, "}");
                respond_json(fd, 200, &b);
                buf_free(&b);
            } else {
                respond_error(fd, status, status == 400 ? "bad_seconds" : status == 409 ? "update_staged"
                                                                                  : "hold_not_kept", why);
            }
        }
    } else if (strcmp(path, "/load/hold") == 0) {
        const bool put = strcmp(method, "PUT") == 0;
        if (!put && strcmp(method, "DELETE") != 0) {
            respond_error(fd, 405, "method", "PUT or DELETE");
        } else if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char why[256] = "";
            time_t until = 0;
            const int status = put ? load_hold_put(body, &until, why, sizeof(why))
                                   : load_hold_clear(why, sizeof(why));
            if (status == 200) {
                buf b = {0};
                buf_puts(&b, "{\"ok\":true");
                if (until) buf_printf(&b, ",\"loadHeldUntil\":%lld", (long long)until);
                buf_puts(&b, "}");
                respond_json(fd, 200, &b);
                buf_free(&b);
            } else {
                respond_error(fd, status, status == 400 ? "bad_seconds" : "hold_not_kept", why);
            }
        }
    } else if (strcmp(path, "/models/slices") == 0) {
        if (strcmp(method, "GET") == 0) {
            buf b = {0};
            payload_slices(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else if (strcmp(method, "DELETE") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                char model_raw[512] = "", model[256] = "", layers[256] = "", ident_raw[SLICE_IDENTITY_SIZE * 2] = "", ident[SLICE_IDENTITY_SIZE] = "", rep_raw[16] = "", peer_raw[16] = "", for_raw[160] = "", for_id[128] = "", why[512] = "";
                query_value(query, "model", model_raw, sizeof(model_raw));
                query_decode(model_raw, model, sizeof(model));
                query_value(query, "layers", layers, sizeof(layers));
                query_value(query, "identity", ident_raw, sizeof(ident_raw));
                query_value(query, "replaced", rep_raw, sizeof(rep_raw));
                query_value(query, "peer", peer_raw, sizeof(peer_raw));
                query_value(query, "for", for_raw, sizeof(for_raw));
                query_decode(for_raw, for_id, sizeof(for_id));
                query_decode(ident_raw, ident, sizeof(ident));
                const bool replaced_only = strcmp(rep_raw, "1") == 0 || strcmp(rep_raw, "true") == 0;
                const bool from_peer = strcmp(peer_raw, "1") == 0 || strcmp(peer_raw, "true") == 0;
                const int st = replaced_only
                    ? (from_peer ? replaced_file_delete_peer(model, for_id[0] ? for_id : NULL, NULL, why, sizeof(why))
                                 : replaced_file_delete_local(model, NULL, why, sizeof(why)))
                    : slices_delete_identity(model, layers, ident, why, sizeof(why));
                if (st == 200) {
                    buf b = {0};
                    payload_slices(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else {
                    respond_error(fd, st, st == 409 ? "slice_in_use" : st == 412 ? "identity_mismatch" : st == 404 ? "no_slice" : "bad_request", why);
                }
            }
        } else {
            respond_error(fd, 405, "method", "GET or DELETE");
        }
    } else if (strcmp(path, "/models/pull") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                const bool guarded = json_top_value(body, "launchEpoch", NULL) != NULL;
                const unsigned long pull_epoch = transfer_epoch();
                if (guarded) {
                    char requested[32] = "", current[32];
                    json_top_field(body, "launchEpoch", requested, sizeof(requested));
                    snprintf(current, sizeof(current), "%lu", pull_epoch);
                    if (strcmp(requested, current) != 0) {
                        respond_error(fd, 422, "launch_stopped", "The launch was stopped before its files arrived.");
                        close(fd);
                        return NULL;
                    }
                }
                char companion[64] = "";
                json_top_field(body, "companion", companion, sizeof(companion));
                if (companion[0]) {
                    char why[512] = "", ticket[COMPANION_TICKET_SIZE];
                    const int status = pull_companion(body, NULL, NULL, NULL, ticket, NULL, why, sizeof(why));
                    if (status == 200 || status == 202) {
                        buf b = {0};
                        if (status == 202) {
                            buf_puts(&b, "{\"ticket\":");
                            json_escape(&b, ticket);
                            buf_puts(&b, "}");
                        } else {
                            payload_pull(&b);
                        }
                        respond_json(fd, status, &b);
                        buf_free(&b);
                    } else {
                        respond_error(fd, status, status == 409 ? "transfer_busy" : "pull_refused", why);
                    }
                    close(fd);
                    return NULL;
                }
                char host[256] = "", file[256] = "", id[128] = "", why[512] = "";
                int port = 0;
                log_line("pull request (%zu bytes): %.120s", blen, body);
                json_top_field(body, "host", host, sizeof(host));
                json_top_field(body, "file", file, sizeof(file));
                json_top_field(body, "id", id, sizeof(id));
                char port_text[16] = "";
                json_top_field(body, "port", port_text, sizeof(port_text));
                port = atoi(port_text);
                const char *base = strrchr(file, '/');
                base = base ? base + 1 : file;
                char existing[MAX_PATH_LEN];
                path_join(existing, sizeof(existing), g_cfg.models_dir, base);
                struct stat st_existing;
                bool already = base[0] && stat(existing, &st_existing) == 0 &&
                               S_ISREG(st_existing.st_mode) && st_existing.st_size > 0 &&
                               file_has_gguf(existing);
                const bool want_slice = strstr(body, "\"slice\"") != NULL;
                const bool have_slice = base[0] && slice_present(existing);
                if (have_slice) already = false;
                const bool file_only = json_top_bool(body, "fileOnly") == 1;
                if (file_only && (id[0] || want_slice)) {
                    respond_error(fd, 400, "pull_refused", "A file-only pull cannot register or slice a model.");
                } else if (file_only && already && !model_export_readable(base, existing)) {
                    respond_error(fd, 422, "pull_refused", "The local copy is not an exportable model file.");
                } else if (already && !id[0]) {
                    log_line("pull: %s already downloaded (%lld bytes)", base,
                             (long long)st_existing.st_size);
                    buf b = {0};
                    payload_pull(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else if (already) {
                    const bool again = register_model(id, existing, body);
                    log_line("pull: %s already downloaded (%lld bytes); registered as %s%s",
                             base, (long long)st_existing.st_size, id,
                             again ? "" : " (failed to save registry)");
                    buf b = {0};
                    payload_pull(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else {
                    int status = pull_preflight_disk(existing, base, body, want_slice, why, sizeof(why));
                    if (status == 0) {
                        status = 409;
                        if (!model_mutation_lock(existing)) {
                            snprintf(why, sizeof(why), "A pending launch needs this model.");
                        } else {
                            const bool have_slice_now = base[0] && slice_present(existing);
                            const bool already_now = base[0] && !have_slice_now &&
                                                     stat(existing, &st_existing) == 0 &&
                                                     S_ISREG(st_existing.st_mode) && st_existing.st_size > 0 &&
                                                     file_has_gguf(existing);
                            if (guarded && pull_epoch != transfer_epoch()) {
                                status = 422;
                                snprintf(why, sizeof(why), "The launch was stopped before its files arrived.");
                            } else if (already_now) {
                                if (file_only && !model_export_readable(base, existing)) {
                                    status = 422;
                                    snprintf(why, sizeof(why), "The local copy is not an exportable model file.");
                                } else {
                                    if (id[0]) (void)register_model(id, existing, body);
                                    status = 200;
                                }
                            } else if (have_slice_now && !want_slice && slice_in_use(existing)) {
                                status = 422;
                                snprintf(why, sizeof(why), "The running slice cannot be replaced with the whole model.");
                            } else {
                                status = start_pull(host, port, file, id, body, want_slice, why, sizeof(why));
                            }
                            model_mutation_unlock();
                        }
                    }
                    if (status == 200 || status == 202) {
                        buf b = {0};
                        payload_pull(&b);
                        respond_json(fd, status, &b);
                        buf_free(&b);
                    } else {
                        respond_error(fd, status, status == 409 ? "transfer_busy" : "pull_refused", why);
                    }
                }
            }
        } else if (strcmp(method, "DELETE") == 0) {
            cancel_inbound_transfer();
            buf b = {0};
            payload_pull(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else {
            char ticket[COMPANION_TICKET_SIZE + 1];
            query_value(query, "ticket", ticket, sizeof(ticket));
            buf b = {0};
            if (ticket[0] && strcmp(method, "GET") == 0) {
                char why[512];
                const int status = companion_transfer_status(ticket, NULL, why, sizeof(why));
                buf_printf(&b, "{\"status\":%d,\"reason\":", status);
                json_escape(&b, why);
                buf_puts(&b, "}");
            } else {
                payload_pull(&b);
            }
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/logs") == 0) {
        long asked_from = LOG_TAIL;
        char asked_gen[LOG_GEN_MAX];
        if (!log_offset_value(query, &asked_from)) {
            respond_error(fd, 400, "bad_offset", "from takes a byte offset into the log");
        } else if (!log_gen_value(query, asked_gen, sizeof(asked_gen))) {
            respond_error(fd, 400, "bad_gen", "gen takes the log generation /logs named");
        } else {
            buf b = {0};
            payload_logs(&b, strstr(query, "all=1") != NULL, asked_from, asked_gen);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/peer/log") == 0 || strcmp(path, "/peer/supervisor") == 0) {
        char host[256] = "";
        int peer_port = 0;
        char ip[64] = "";
        if (!peer_address_query(query, host, sizeof(host), &peer_port)) {
            respond_error(fd, 400, "no_address", "A host and a port are required.");
        } else if (!peer_log_address(host, peer_port, ip, sizeof(ip))) {
            respond_error(fd, 404, "not_a_peer", "No machine this one knows answers at that address.");
        } else if (strcmp(path, "/peer/supervisor") == 0) {
            buf reply = {0};
            const int status = peer_get_whole(ip, peer_port, "/supervisor", &reply, 4u << 20);
            if (status != 200 || !reply.ptr || !json_object_whole(reply.ptr)) {
                respond_error(fd, 502, "peer_supervisor_unreachable",
                              "That machine did not answer.");
            } else {
                respond(fd, 200, "application/json", reply.ptr, reply.len);
            }
            buf_free(&reply);
        } else {
            long asked_from = LOG_TAIL;
            char asked_gen[LOG_GEN_MAX];
            if (!log_offset_value(query, &asked_from)) {
                respond_error(fd, 400, "bad_offset", "from takes a byte offset into the log");
            } else if (!log_gen_value(query, asked_gen, sizeof(asked_gen))) {
                respond_error(fd, 400, "bad_gen", "gen takes the log generation /logs named");
            } else {
                const bool all = strstr(query, "all=1") != NULL;
                char logs_path[96];
                if (asked_from != LOG_TAIL)
                    snprintf(logs_path, sizeof(logs_path), "/logs?from=%ld%s%s", asked_from,
                             asked_gen[0] ? "&gen=" : "", asked_gen);
                else snprintf(logs_path, sizeof(logs_path), "%s", all ? "/logs?all=1" : "/logs");
                const size_t cap = LOG_WINDOW + 8192;
                char *answer = malloc(cap);
                if (!answer) {
                    respond_error(fd, 500, "no_memory", "That machine's log could not be read.");
                } else if (!http_get_body(ip, peer_port, logs_path, answer, cap)) {
                    respond_error(fd, 502, "peer_log_unreachable",
                                  "That machine did not answer for its log.");
                    free(answer);
                } else {
                    respond(fd, 200, "application/json", answer, strlen(answer));
                    free(answer);
                }
            }
        }
    } else if (strcmp(path, "/peers") == 0) {
        buf b = {0};
        payload_peers(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/peers/links") == 0) {
        buf b = {0};
        payload_peer_links(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/state") == 0 || strcmp(path, "/events") == 0) {
        relay_or_own_page(fd, method, path, 503);
        return NULL;
    } else if (strcmp(path, "/v1/feature-flags") == 0) {
        buf b = {0};
        buf_puts(&b, "{}");
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/v1/models") == 0) {
        answer_v1_models(fd, query);
    } else if (strncmp(path, "/v1/", 4) == 0 && strcmp(path, "/v1/models") != 0 &&
               strcmp(path, "/v1/feature-flags") != 0) {
        {
            char asked_bench[48] = "", running_bench[48] = "";
            char running_model[128] = "";
            query_value(query, "benchmark", asked_bench, sizeof(asked_bench));
            pthread_mutex_lock(&g_instance_mu);
            if (g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED) {
                snprintf(running_bench, sizeof(running_bench), "%s", g_instance.bench_id);
                snprintf(running_model, sizeof(running_model), "%s", g_instance.model_id);
            }
            pthread_mutex_unlock(&g_instance_mu);
            if (asked_bench[0] && strcmp(asked_bench, running_bench) != 0) {
                respond_error(fd, 409, "benchmark_not_serving",
                              "The benchmark's model is not running on this machine.");
                close(fd);
                return NULL;
            }
            char machine[64] = "";
            query_value(query, "machine", machine, sizeof(machine));
            char asked_model[128] = "";
            if (strcmp(method, "POST") == 0)
                json_top_field(body, "model", asked_model, sizeof(asked_model));
            if (!asked_bench[0] && running_bench[0] && strcmp(method, "POST") == 0
                && !(machine[0] && strcmp(machine, g_node.node_id) != 0)
                && (!asked_model[0]
                    || serving_name_matches(asked_model, running_model))) {
                respond_error(fd, 409, "benchmark_running",
                              "A benchmark is running on this model. It answers again when the benchmark ends.");
                close(fd);
                return NULL;
            }
            if (asked_bench[0]) snprintf(request_client, sizeof(request_client), "benchmark");
        }
        char machine[64] = "";
        query_value(query, "machine", machine, sizeof(machine));
        if (machine[0] && strcmp(machine, g_node.node_id) != 0) {
            char host[128] = "";
            int port = 0;
            if (!peer_endpoint(machine, host, sizeof(host), &port)) {
                respond_error(fd, 404, "unknown_machine",
                              "No machine in this cluster answers to that id.");
                close(fd);
                return NULL;
            }
            log_line("relay: forwarding %s %s to %s:%d", method, path, host, port);
            char routed_path[1024];
            snprintf(routed_path, sizeof(routed_path), "%s?machine=%s", path, machine);
            relay_peer(fd, method, routed_path, self_content_type, body, blen, host, port);
            return NULL;
        }
        relay_or_reload(fd, method, path, self_content_type, body, blen,
                        machine[0] != '\0');
        return NULL;
    } else if (strcmp(path, "/reload") == 0) {
        buf b = {0};
        pthread_mutex_lock(&g_reload_mu);
        buf_puts(&b, "{\"model\":");
        json_escape(&b, g_reload_model);
        buf_printf(&b, ",\"armed\":%s,\"running\":%s,\"canStart\":%s,\"served\":[",
                   g_reload_armed ? "true" : "false",
                   g_reload_owner ? "true" : "false",
                   g_cfg.allow_control ? "true" : "false");
        for (int i = 0; i < g_reload_served_count; i++) {
            if (i) buf_puts(&b, ",");
            json_escape(&b, g_reload_served[i]);
        }
        buf_printf(&b, "],\"launchedAt\":%.0f,\"launch\":", g_reload_at);
        json_escape(&b, g_reload_body);
        pthread_mutex_unlock(&g_reload_mu);
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/instance") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                buf reply = {0};
                char why[512] = "";
                char from_ip[INET6_ADDRSTRLEN] = "";
                struct sockaddr_storage asker;
                socklen_t alen = sizeof(asker);
                if (getpeername(fd, (struct sockaddr *)&asker, &alen) == 0 &&
                    asker.ss_family == AF_INET)
                    inet_ntop(AF_INET, &((struct sockaddr_in *)&asker)->sin_addr,
                              from_ip, sizeof(from_ip));
                const int status = instance_launch(body, from_ip, &reply, why, sizeof(why));
                if (status == 202) {
                    respond_json(fd, 202, &reply);
                } else if (reply.len && (status == 404 ||
                           (status == 409 && (json_top_bool(reply.ptr, "mainPreparing") == 1 ||
                                              json_top_bool(reply.ptr, "loadHeld") == 1 ||
                                              json_top_bool(reply.ptr, "memoryGuard") == 1)))) {
                    buf b = {0};
                    buf_printf(&b, "{\"error\":{\"code\":\"%s\",\"message\":",
                               status == 404 ? "unknown_model" : "launch_refused");
                    json_escape(&b, why);
                    buf_puts(&b, "},");
                    buf_puts(&b, reply.ptr + 1);
                    respond_json_proven(fd, status, &b);
                    buf_free(&b);
                } else if (status == 404) {
                    respond_error(fd, 404, "unknown_model", why);
                } else if (status == 400) {
                    respond_error(fd, 400, "no_model_id", why);
                } else {
                    respond_error(fd, status, "launch_refused", why);
                }
                buf_free(&reply);
            }
        } else if (strcmp(method, "DELETE") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                stop_transfer();
                pthread_mutex_lock(&g_instance_mu);
                const bool benched = g_instance.bench_id[0] != '\0';
                pthread_mutex_unlock(&g_instance_mu);
                if (!benched) {
                    char by[96] = "";
                    if (body) json_field(body, "by", by, sizeof(by));
                    reload_restore_last(g_instance.model_id);
                    reload_arm();
                    reload_freeze(strcmp(by, "jucee-test") == 0);
                }
                char why[160];
                stop_request_reason(fd, body, why, sizeof(why));
                stop_model(why);
                buf b = {0};
                instance_json(&b);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        } else {
            buf b = {0};
            instance_json(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strncmp(path, "/models/", 8) == 0 && strcmp(method, "DELETE") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char id_text[512];
            query_decode(path + 8, id_text, sizeof(id_text));
            const char *id = id_text;
            char want[512] = "";
            query_value(query, "file", want, sizeof(want));
            const bool file_too = want[0] != '\0';
            registry reg;
            const bool loaded = registry_load(&reg, g_cfg.registry);
            const reg_entry *e = loaded ? registry_get(&reg, id) : NULL;
            entry_file files[8];
            const int file_count = e ? entry_files(&reg, e, files, 8) : 0;
            bool serving = false;
            if (e) {
                pthread_mutex_lock(&g_instance_mu);
                serving = g_instance.model_id[0]
                    && strcmp(g_instance.model_id, id) == 0
                    && g_instance.state != RUN_OFF
                    && g_instance.state != RUN_FAILED;
                pthread_mutex_unlock(&g_instance_mu);
            }
            if (!loaded) {
                respond_error(fd, 500, "read_failed", "The models list could not be read.");
            } else if (!e) {
                registry_free(&reg);
                respond_error(fd, 404, "unknown_model", "No model by that id.");
            } else if (file_too && serving) {
                registry_free(&reg);
                respond_error(fd, 409, "model_running",
                              "This machine is running that model. Stop it before its file is deleted.");
            } else {
                char rev[96];
                rev_now(rev, sizeof(rev));
                char removed_file[MAX_PATH_LEN];
                snprintf(removed_file, sizeof(removed_file), "%s", base_name(kv(e, "model")));
                pthread_mutex_lock(&g_sync_mu);
                registry_remove(g_cfg.registry, id);
                tombstone_put_file(id, rev, removed_file);
                conflicts_drop(id);
                pthread_mutex_unlock(&g_sync_mu);
                registry_free(&reg);
                buf b = {0};
                buf_puts(&b, "{\"removed\":");
                json_escape(&b, id);
                buf_puts(&b, ",\"deleted\":[");
                int deleted = 0;
                long long freed = 0;
                for (int j = 0; file_too && j < file_count; j++) {
                    if (!files[j].removable || !file_wanted(want, files[j].name)) continue;
                    if (unlink(files[j].real) != 0) {
                        snprintf(files[j].why, sizeof(files[j].why),
                                 "The file could not be deleted: %s", strerror(errno));
                        continue;
                    }
                    if (deleted) buf_puts(&b, ",");
                    buf_puts(&b, "{\"name\":");
                    json_escape(&b, files[j].name);
                    buf_printf(&b, ",\"bytes\":%lld}", files[j].bytes);
                    deleted++;
                    freed += files[j].bytes;
                    char mp[MAX_PATH_LEN];
                    snprintf(mp, sizeof(mp), "%s.slice", files[j].real);
                    unlink(mp);
                }
                buf_puts(&b, "],\"kept\":[");
                bool first = true;
                for (int j = 0; file_too && j < file_count; j++) {
                    struct stat still;
                    if (files[j].removable && stat(files[j].real, &still) != 0) continue;
                    buf_puts(&b, first ? "" : ",");
                    first = false;
                    buf_puts(&b, "{\"name\":");
                    json_escape(&b, files[j].name);
                    buf_puts(&b, ",\"why\":");
                    const char *kept_why = files[j].why[0] ? files[j].why
                        : (files[j].removable && !file_wanted(want, files[j].name))
                            ? "the request did not name this file"
                            : "the file was not deleted";
                    json_escape(&b, kept_why);
                    buf_puts(&b, "}");
                }
                buf_puts(&b, "]}");
                for (int j = 0; deleted && file_too && j < file_count; j++) {
                    struct stat gone;
                    if (!files[j].removable || stat(files[j].real, &gone) == 0) continue;
                    const char *dot = strrchr(files[j].name, '.');
                    if (!dot || strcasecmp(dot, ".gguf") != 0) continue;
                    int peerc = 0;
                    peer *peers = peers_snapshot(&peerc);
                    for (int k = 0; k < peerc; k++) {
                        if (peers[k].offline || !peers[k].host[0] || peers[k].port <= 0) continue;
                        char ip[64] = "";
                        if (!peer_ip(peers[k].host, peers[k].port, ip, sizeof(ip)))
                            snprintf(ip, sizeof(ip), "%s", peers[k].host);
                        buf target = {0}, reply = {0};
                        buf_puts(&target, "/models/slices?model=");
                        url_escape_name(&target, files[j].name);
                        const int st = peer_send("DELETE", ip, peers[k].port, target.ptr, "", &reply);
                        if (st == 200 || st == 409)
                            log_line("registry: asked %s to free its slice of %s (HTTP %d)",
                                     peers[k].host, files[j].name, st);
                        buf_free(&target);
                        buf_free(&reply);
                    }
                    free(peers);
                }
                if (deleted)
                    log_line("registry: removed %s; deleted %d file%s (%lld bytes)",
                             id, deleted, deleted == 1 ? "" : "s", freed);
                else if (file_too)
                    log_line("registry: removed %s (none of its %d files could be deleted here)",
                             id, file_count);
                else
                    log_line("registry: removed %s", id);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        }
    } else if (strcmp(path, "/models") == 0 && strcmp(method, "POST") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char id[128] = "", why[512] = "", model_in[MAX_PATH_LEN] = "";
            json_field(body, "id", id, sizeof(id));
            setting_value(body, &g_settings[0], model_in, sizeof(model_in));
            if (!id[0]) {
                const char *base = strrchr(model_in, '/');
                base = base ? base + 1 : model_in;
                snprintf(id, sizeof(id), "%s", base);
                char *dot = strstr(id, ".gguf");
                if (!dot) dot = strstr(id, ".GGUF");
                if (dot) *dot = '\0';
            }
            jv *treq = jv_parse(body);
            const jv *tv = treq ? jv_get(treq, "title") : NULL;
            const bool titled = tv != NULL;
            const char *typed = jv_is_str(tv) ? tv->s : "";
            const size_t typed_len = jv_is_str(tv) ? (size_t)tv->len : 0;
            bool title_bad = (!treq && json_top_value(body, "title", NULL)) ||
                (tv && !jv_is_str(tv) && tv->t != JV_NULL) ||
                typed_len > REG_TITLE_MAX || strlen(typed) != typed_len || !utf8_well_formed(typed);
            for (const char *c = typed; *c; c++)
                if ((unsigned char)*c < 0x20 || *c == 0x7f) title_bad = true;
            char title[REG_TITLE_MAX + 1] = "";
            if (!title_bad) snprintf(title, sizeof(title), "%s", typed);

            bool read_ok = true, known_loaded = false;
            registry known = {0};
            const reg_entry *was = NULL;
            if (id[0]) {
                if (!registry_load(&known, g_cfg.registry)) {
                    read_ok = false;
                } else {
                    known_loaded = true;
                    was = registry_get(&known, id);
                }
            }
            const bool same_file = was && strcmp(base_name(kv(was, "model")), base_name(model_in)) == 0;
            size_t extra_cap = 0;
            if (same_file) {
                for (const reg_pair *p = was->pairs; p; p = p->next) {
                    if (!p->key || !p->key[0] || !p->value || !p->value[0]) continue;
                    if (strcmp(p->key, "title") == 0 || strcmp(p->key, "rev") == 0 ||
                        key_in_settings(p->key)) continue;
                    extra_cap++;
                }
            }

            const size_t pair_cap = (size_t)SETTING_COUNT + extra_cap + 4;
            char (*values)[MAX_PATH_LEN] = calloc(pair_cap, MAX_PATH_LEN);
            reg_pair *pairs = calloc(pair_cap, sizeof(reg_pair));
            char **owned_keys = extra_cap ? calloc(extra_cap, sizeof(char *)) : NULL;
            size_t n_owned = 0;
            int n = 0;
            if (values && pairs && (!extra_cap || owned_keys)) {
                for (int k = 0; k < SETTING_COUNT; k++) {
                    const setting_def *d = &g_settings[k];
                    char v[MAX_PATH_LEN];
                    if (k == 0) {
                        snprintf(v, sizeof(v), "%s", model_in);
                    } else if (!treq || setting_present_in(treq, d)) {
                        setting_value(body, d, v, sizeof(v));
                    } else if (same_file) {
                        snprintf(v, sizeof(v), "%s", registry_value(was, d->key));
                    } else {
                        v[0] = '\0';
                    }
                    if (!v[0] && k != 0) continue;
                    snprintf(values[n], MAX_PATH_LEN, "%s", v);
                    pairs[n].key = (char *)d->key;
                    pairs[n].value = values[n];
                    pairs[n].next = NULL;
                    if (n > 0) pairs[n - 1].next = &pairs[n];
                    n++;
                }
                const char *keep_title = titled ? title : same_file ? registry_value(was, "title") : "";
                if (keep_title[0]) {
                    snprintf(values[n], MAX_PATH_LEN, "%s", keep_title);
                    pairs[n].key = (char *)"title";
                    pairs[n].value = values[n];
                    pairs[n].next = NULL;
                    if (n > 0) pairs[n - 1].next = &pairs[n];
                    n++;
                }
                if (same_file) {
                    for (const reg_pair *p = was->pairs; p; p = p->next) {
                        if (!p->key || !p->key[0] || !p->value || !p->value[0]) continue;
                        if (strcmp(p->key, "title") == 0 || strcmp(p->key, "rev") == 0 ||
                            key_in_settings(p->key)) continue;
                        bool seen = false;
                        for (int i = 0; i < n; i++)
                            if (strcmp(pairs[i].key, p->key) == 0) { seen = true; break; }
                        if (seen) continue;
                        char *kdup = strdup(p->key);
                        if (!kdup) continue;
                        owned_keys[n_owned++] = kdup;
                        snprintf(values[n], MAX_PATH_LEN, "%s", p->value);
                        pairs[n].key = kdup;
                        pairs[n].value = values[n];
                        pairs[n].next = NULL;
                        if (n > 0) pairs[n - 1].next = &pairs[n];
                        n++;
                    }
                }
                if (n > 0) {
                    rev_now(values[n], MAX_PATH_LEN);
                    pairs[n].key = (char *)"rev";
                    pairs[n].value = values[n];
                    pairs[n].next = NULL;
                    pairs[n - 1].next = &pairs[n];
                    n++;
                }
            }
            if (known_loaded) registry_free(&known);
            jv_free(treq);
            const char *model = (n > 0) ? pairs[0].value : "";
            pthread_mutex_lock(&g_sync_mu);
            if (!id[0] || !pairs || !values || (extra_cap && !owned_keys)) {
                respond_error(fd, 400, "no_id", "No id given.");
            } else if (!read_ok) {
                respond_error(fd, 500, "read_failed", "The models list could not be read.");
            } else if (title_bad) {
                snprintf(why, sizeof(why), "A name is one line of at most %d bytes.", REG_TITLE_MAX);
                respond_error(fd, 400, "bad_title", why);
            } else if (!model[0]) {
                if (registry_put(g_cfg.registry, id, pairs)) {
                    registry_stamped(id);
                    log_line("registry: saved %s", id);
                    buf b = {0};
                    payload_models(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                } else {
                    respond_error(fd, 500, "write_failed", "The models list could not be written.");
                }
            } else {
                if (model[0] != '/') {
                    char joined[MAX_PATH_LEN];
                    path_join(joined, sizeof(joined), g_cfg.models_dir, model);
                    snprintf(values[0], MAX_PATH_LEN, "%s", joined);
                }
                struct stat st;
                registry known;
                if (!registry_load(&known, g_cfg.registry)) {
                    respond_error(fd, 500, "read_failed", "The models list could not be read.");
                } else {
                    const reg_entry *was = registry_get(&known, id);
                    const bool elsewhere = was && stat(values[0], &st) != 0
                        && strcmp(base_name(kv(was, "model")), base_name(values[0])) == 0;
                    char was_ctx[32] = "";
                    if (elsewhere) snprintf(was_ctx, sizeof(was_ctx), "%s", kv(was, "ctx"));
                    registry_free(&known);
                    if (elsewhere) {
                        bool has_ctx = false;
                        for (int k = 0; k < n; k++)
                            if (strcmp(pairs[k].key, "ctx") == 0 && pairs[k].value[0]) has_ctx = true;
                        if (!has_ctx && was_ctx[0]) {
                            snprintf(values[n], MAX_PATH_LEN, "%s", was_ctx);
                            pairs[n].key = (char *)"ctx";
                            pairs[n].value = values[n];
                            pairs[n].next = NULL;
                            pairs[n - 1].next = &pairs[n];
                            n++;
                        }
                        if (!registry_put(g_cfg.registry, id, pairs)) {
                            respond_error(fd, 500, "write_failed", "The models list could not be written on this machine.");
                        } else {
                            registry_stamped(id);
                            log_line("registry: saved %s (weights not on this machine)", id);
                            buf b = {0};
                            payload_models(&b);
                            respond_json(fd, 200, &b);
                            buf_free(&b);
                        }
                    } else if (stat(values[0], &st) != 0) {
                        snprintf(why, sizeof(why), "The model file could not be read on this machine.");
                        respond_error(fd, 409, "model_missing", why);
                    } else {
                        gguf_header g;
                        gguf_read(values[0], &g);
                        if (!g.readable) {
                            respond_error(fd, 409, "unreadable",
                                          "The model file could not be read on this machine.");
                        } else if (!g.ds4_family) {
                            snprintf(why, sizeof(why),
                                     "This engine does not support the \"%s\" model architecture.", g.arch);
                            respond_error(fd, 400, "unsupported_model", why);
                        } else {
                            bool has_ctx = false;
                            for (int k = 0; k < n; k++)
                                if (strcmp(pairs[k].key, "ctx") == 0 && pairs[k].value[0]) has_ctx = true;
                            if (!has_ctx) {
                                snprintf(values[n], MAX_PATH_LEN, "%d", default_context_for_gguf(&g));
                                pairs[n].key = (char *)"ctx";
                                pairs[n].value = values[n];
                                pairs[n].next = NULL;
                                if (n > 0) pairs[n - 1].next = &pairs[n];
                                n++;
                            }
                            if (!registry_put(g_cfg.registry, id, pairs)) {
                                respond_error(fd, 500, "write_failed", "The models list could not be written on this machine.");
                            } else {
                                registry_stamped(id);
                                tombstone_drop_file(values[0]);
                                log_line("registry: saved %s", id);
                                buf b = {0};
                                payload_models(&b);
                                respond_json(fd, 200, &b);
                                buf_free(&b);
                            }
                        }
                    }
                }
            }
            pthread_mutex_unlock(&g_sync_mu);
            for (size_t i = 0; i < n_owned; i++) free(owned_keys[i]);
            free(owned_keys);
            free(values);
            free(pairs);
        }
    } else if (strcmp(path, "/blends") == 0 && strcmp(method, "POST") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char id[512] = "", from[512] = "", model[512] = "", mode[32] = "", machines[4096] = "";
            json_field(body, "id", id, sizeof(id));
            json_field(body, "from", from, sizeof(from));
            json_field(body, "blend", model, sizeof(model));
            json_field(body, "mode", mode, sizeof(mode));
            json_field(body, "machines", machines, sizeof(machines));
            if (from[0]) {
                char *start = id;
                while (*start == ' ' || *start == '\t') start++;
                size_t len = strlen(start);
                while (len > 0 && (start[len - 1] == ' ' || start[len - 1] == '\t')) len--;
                memmove(id, start, len);
                id[len] = '\0';
                bool ctrl = false;
                for (size_t i = 0; i < len; i++) {
                    const unsigned char c = (unsigned char)id[i];
                    if (c < 0x20 || c == 0x7f) { ctrl = true; break; }
                }
                if (!id[0] || ctrl) {
                    respond_error(fd, 400, "bad_blend", "Give the blend a valid name.");
                } else {
                    pthread_mutex_lock(&g_sync_mu);
                    registry reg;
                    if (!registry_load(&reg, g_cfg.registry)) {
                        pthread_mutex_unlock(&g_sync_mu);
                        respond_error(fd, 500, "read_failed", "The models list could not be read on this machine.");
                    } else {
                        const reg_entry *old = registry_get(&reg, from);
                        if (!old || !blend_entry_p(old)) {
                            registry_free(&reg);
                            pthread_mutex_unlock(&g_sync_mu);
                            respond_error(fd, 404, "unknown_blend", "No blend by that name.");
                        } else if (strcmp(from, id) != 0 && registry_get(&reg, id) != NULL) {
                            registry_free(&reg);
                            pthread_mutex_unlock(&g_sync_mu);
                            respond_error(fd, 409, "name_taken", "An entry with that name already exists.");
                        } else {
                            bool ok = true;
                            if (strcmp(from, id) != 0) {
                                char rev[96];
                                rev_now(rev, sizeof(rev));
                                reg_pair pairs[4] = {
                                    { "blend", (char *)registry_value(old, "blend"), NULL },
                                    { "mode", (char *)registry_value(old, "mode"), NULL },
                                    { "machines", (char *)registry_value(old, "machines"), NULL },
                                    { "rev", rev, NULL },
                                };
                                for (int i = 1; i < 4; i++) pairs[i - 1].next = &pairs[i];
                                ok = registry_put(g_cfg.registry, id, pairs);
                                if (ok) {
                                    if (!registry_remove(g_cfg.registry, from)) {
                                        registry_remove(g_cfg.registry, id);
                                        ok = false;
                                    } else {
                                        registry_stamped(id);
                                        tombstone_put(from, rev);
                                        conflicts_drop(from);
                                    }
                                }
                            }
                            registry_free(&reg);
                            pthread_mutex_unlock(&g_sync_mu);
                            if (ok) {
                                if (strcmp(from, id) != 0) log_line("registry: blend %s renamed to %s", from, id);
                                buf b = {0};
                                payload_models(&b);
                                respond_json(fd, 200, &b);
                                buf_free(&b);
                            } else {
                                respond_error(fd, 500, "write_failed", "The models list could not be written on this machine.");
                            }
                        }
                    }
                }
            } else if (!id[0] || !model[0]) {
                respond_error(fd, 400, "bad_blend", "No blend id or model given.");
            } else if (!blend_mode_ok(mode)) {
                respond_error(fd, 400, "bad_mode", "The mode is Single, Pipeline or Tensor.");
            } else {
                int names = 0;
                for (const char *at = machines; at && *at; ) {
                    while (*at == ' ' || *at == ',') at++;
                    if (*at) { names = 1; break; }
                    while (*at && *at != ',') at++;
                }
                if (!names) {
                    respond_error(fd, 400, "bad_machines", "The machines name nobody.");
                } else {
                    reg_pair *pairs = calloc(4, sizeof(reg_pair));
                    int n = 0;
                    char rev[96];
                    rev_now(rev, sizeof(rev));
                    pairs[n].key = "blend"; pairs[n].value = strdup(model); pairs[n].next = NULL; n++;
                    pairs[n].key = "mode"; pairs[n].value = strdup(mode); pairs[n].next = NULL; n++;
                    pairs[n].key = "machines"; pairs[n].value = strdup(machines); pairs[n].next = NULL; n++;
                    pairs[n].key = "rev"; pairs[n].value = strdup(rev); pairs[n].next = NULL; n++;
                    for (int i = 1; i < n; i++) pairs[i - 1].next = &pairs[i];
                    pthread_mutex_lock(&g_sync_mu);
                    const bool ok = registry_put(g_cfg.registry, id, pairs);
                    if (ok) registry_stamped(id);
                    pthread_mutex_unlock(&g_sync_mu);
                    for (int i = 0; i < n; i++) free(pairs[i].value);
                    free(pairs);
                    if (ok) {
                        log_line("registry: saved blend %s", id);
                        buf b = {0};
                        payload_models(&b);
                        respond_json(fd, 200, &b);
                        buf_free(&b);
                    } else {
                        respond_error(fd, 500, "write_failed", "The models list could not be written on this machine.");
                    }
                }
            }
        }
    } else if (strcmp(path, "/registry/sync") == 0) {
        buf b = {0};
        registry_sync_text(&b);
        respond(fd, 200, "text/plain; charset=utf-8", b.ptr ? b.ptr : "", b.len);
        buf_free(&b);
    } else if (strcmp(path, "/registry/here") == 0) {
        buf b = {0};
        registry_here_json(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/registry/keep") == 0 && strcmp(method, "POST") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
        } else {
            char id[256] = "", node[64] = "";
            json_field(body, "id", id, sizeof(id));
            json_field(body, "nodeId", node, sizeof(node));
            if (!id[0] || !node[0]) {
                respond_error(fd, 400, "bad_keep", "No entry id or machine given.");
            } else {
                const int status = registry_keep(id, node);
                if (status == 404) {
                    respond_error(fd, 404, "no_conflict",
                                  "No machine's copy of that entry is in question.");
                } else if (status != 200) {
                    respond_error(fd, 500, "write_failed", "The models list could not be written on this machine.");
                } else {
                    buf b = {0};
                    payload_models(&b);
                    respond_json(fd, 200, &b);
                    buf_free(&b);
                }
            }
        }
    } else if (strcmp(path, "/models/scan") == 0) {
        buf b = {0};
        payload_scan(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/models") == 0) {
        registry_auto_register();
        buf b = {0};
        payload_models(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/health") == 0 || strcmp(path, "/healthz") == 0) {
        pthread_mutex_lock(&g_instance_mu);
        run_state state = RUN_OFF;
        state = g_instance.state;
        pthread_mutex_unlock(&g_instance_mu);
        buf b = {0};
        buf_puts(&b, "{\"ok\":true,\"state\":");
        json_escape(&b, run_state_name(state));
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/console-version") == 0) {
        char version[64];
        console_version(version, sizeof(version));
        buf b = {0};
        buf_puts(&b, "{\"version\":");
        json_escape(&b, version);
        buf_puts(&b, ",\"git\":");
        json_escape(&b, SUP_NAME "-" SUP_VERSION);
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/engine") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            } else {
                bool was_upload_off = false;
                pthread_mutex_lock(&g_engine_mu);
                for (int i = 0; i < ENGINE_SETTING_COUNT; i++) {
                    char value[256] = "";
                    json_field(body, g_engine_settings[i].body, value, sizeof(value));
                    if (strcmp(value, "null") == 0) value[0] = '\0';
                    if (g_engine_settings[i].shape == 1 ||
                        g_engine_settings[i].shape == 2) {
                        char num[64];
                        sampling_canonical(value, g_engine_settings[i].shape == 2,
                                           num, sizeof(num));
                        snprintf(value, sizeof(value), "%s", num);
                    } else if (strcmp(g_engine_settings[i].key, "community_upload") == 0) {
                        was_upload_off = community_upload_off(g_engine_values[i]);
                        const bool off = json_top_has(body, blen, g_engine_settings[i].body)
                            ? community_upload_off(value) : community_upload_off(g_engine_values[i]);
                        snprintf(value, sizeof(value), "%s", off ? "false" : "");
                    } else if (strcmp(g_engine_settings[i].key, "kv_disk_dir") == 0 &&
                               value[0] == '~' && (value[1] == '/' || value[1] == '\0')) {
                        char expanded[MAX_PATH_LEN];
                        snprintf(expanded, sizeof(expanded), "%s%s", home_dir(), value + 1);
                        snprintf(value, sizeof(value), "%s", expanded);
                    }
                    snprintf(g_engine_values[i], sizeof(g_engine_values[i]), "%s", value);
                }
                pthread_mutex_unlock(&g_engine_mu);
                engine_settings_save();
                log_line("engine settings: saved");
                char upload_value[32] = "";
                engine_setting_copy("community_upload", upload_value, sizeof(upload_value));
                const bool upload_off = community_upload_off(upload_value);
                const bool upload_changed = upload_off != was_upload_off;
                long upload_epoch = 0;
                int upload_told = 0, upload_others = 0;
                if (upload_changed) {
                    upload_epoch = community_upload_policy_commit();
                    buf msg = {0};
                    buf_printf(&msg, "{\"off\":%s,\"epoch\":%ld}",
                               upload_off ? "true" : "false", upload_epoch);
                    cluster_tell_members("/cluster/community-upload/apply", msg.ptr,
                                         &upload_told, &upload_others);
                    buf_free(&msg);
                    log_line("engine settings: upload finished benchmarks %s on this Mac; told %d of %d peers",
                             upload_off ? "off" : "on", upload_told, upload_others);
                }
                buf b = {0};
                payload_engine_settings(&b);
                if (upload_changed && b.len > 0 && b.ptr[b.len - 1] == '}') {
                    b.len--;
                    buf_printf(&b,
                               ",\"communityUploadEpoch\":%ld,\"communityUploadTold\":%d,"
                               "\"communityUploadOthers\":%d}",
                               upload_epoch, upload_told, upload_others);
                }
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        } else {
            buf b = {0};
            payload_engine_settings(&b);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/plan/stage-bytes") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else {
            jv *req = jv_parse(body ? body : "");
            char *answer = jv_is_obj(req) ? planner_stage_bytes(req) : NULL;
            jv_free(req);
            if (answer) respond(fd, 200, "application/json", answer, strlen(answer));
            else respond_error(fd, 400, "bad_request", "The stage bytes request needs arch and points.");
            free(answer);
        }
    } else if (strcmp(path, "/plan") == 0 || strcmp(path, "/mock/plan") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else answer_plan(fd, body);
    } else if (strcmp(path, "/setup/pick") == 0) {
        answer_setup_pick(fd, method, body);
    } else if (strcmp(path, "/tensor/shares") == 0) {
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "method", "GET");
        else { buf b = {0}; payload_tensor_shares(&b, query); respond_json(fd, 200, &b); buf_free(&b); }
    } else if (strcmp(path, "/engine/directories") == 0) {
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "method", "GET");
        else { buf b = {0}; payload_engine_directories(&b, query); respond_json(fd, 200, &b); buf_free(&b); }
    } else if (strcmp(path, "/engine/space") == 0) {
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "method", "GET");
        else { buf b = {0}; payload_engine_space(&b, query); respond_json(fd, 200, &b); buf_free(&b); }
    } else if (strcmp(path, "/login") == 0) {
        char key[160] = "", link[160] = "", want[65];
        const bool post = strcmp(method, "POST") == 0 && body;
        if (post) {
            json_field(body, "key", key, sizeof(key));
            json_field(body, "link", link, sizeof(link));
        }
        const bool remember = post && json_bool(body, "remember") == 1;
        if (!post) respond_error(fd, 405, "method", "POST");
        else if (!cluster_api_key(want))
            respond_error(fd, 409, "not_in_cluster", "This Jucee is in no cluster, so it asks for no login.");
        else if (api_key_ok(key) || c2_token_ok(C2_LINK, link)) {
            const long long exp = (long long)time(NULL) + (remember ? 30LL * 86400 : 86400);
            char tok[160], cookie[320];
            c2_token_make(C2_SESSION, exp, tok, sizeof(tok));
            snprintf(cookie, sizeof(cookie), "jucee_session=%s; Path=/; HttpOnly; SameSite=Strict%s", tok,
                     remember ? "; Max-Age=2592000" : "");
            respond_cookie(fd, 200, cookie, "{\"ok\":true}");
        } else respond_error(fd, 401, "wrong_key", "That is not this cluster's API key.");
        memset(key, 0, sizeof(key));
    } else if (strcmp(path, "/logout") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else respond_cookie(fd, 200, "jucee_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0", "{\"ok\":true}");
    } else if (strcmp(path, "/cluster/apikey/new") == 0 || strcmp(path, "/cluster/apikey/set") == 0) {
        const bool random_key = strcmp(path, "/cluster/apikey/new") == 0;
        char k[API_KEY_MAX + 1] = "";
        if (random_key) {
            static const char a32[] = "0123456789abcdefghjkmnpqrstvwxyz";
            uint8_t r[16];
            arc4random_buf(r, sizeof(r));
            int o = 0;
            for (int g = 0; g < 16; g++) { if (g && g % 4 == 0) k[o++] = '-'; k[o++] = a32[r[g] & 31]; }
            k[o] = '\0';
            memset(r, 0, sizeof(r));
        } else if (body) json_field(body, "key", k, sizeof(k));
        bool made = false;
        int told = 0, others = 0;
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!peer_is_loopback(fd))
            respond_error(fd, 403, "own_window_only", "The API key is set only in a machine's own window.");
        else if (!api_key_valid(k))
            respond_error(fd, 400, "bad_key", "An API key is 8 to 128 letters, digits or symbols, with no spaces.");
        else if (!api_key_set_everywhere(k, &made, &told, &others))
            respond_error(fd, 500, "not_written", "The API key could not be written here.");
        else {
            buf b = {0};
            buf_puts(&b, "{\"apiKey\":");
            json_escape(&b, k);
            buf_printf(&b, ",\"own\":true,\"madeCluster\":%s,\"told\":%d,\"others\":%d}", made ? "true" : "false",
                       told, others);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
        memset(k, 0, sizeof(k));
    } else if (strcmp(path, "/cluster/apikey/epoch") == 0) {
        long n = 0;
        char k[API_KEY_MAX + 1] = "";
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!peer_is_loopback(fd) && !request_signature[0])
            respond_error(fd, 403, "signed_only", "A new API key must be signed by a Mac of the cluster.");
        else if (!body || !strstr(body, "\"epoch\":") || (n = strtol(strstr(body, "\"epoch\":") + 8, NULL, 10)) < 1)
            respond_error(fd, 400, "bad_epoch", "The version is a positive number.");
        else if (strstr(body, "\"ct\":") && !api_key_unseal(body, n, k))
            respond_error(fd, 400, "bad_seal", "That key was not made with this cluster's key.");
        else {
            if (n > cluster_epoch()) {
                char path_k[MAX_PATH_LEN];
                api_key_path(path_k, sizeof(path_k));
                if (k[0]) api_key_write(k); else unlink(path_k);
                if (cluster_epoch_write(n)) log_line("cluster: received API key v%ld from peer", n);
            }
            buf b = {0};
            buf_printf(&b, "{\"epoch\":%ld}", cluster_epoch());
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
        memset(k, 0, sizeof(k));
    } else if (strcmp(path, "/cluster/leave") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "method", "POST");
        else if (!peer_is_loopback(fd) && !request_signature[0])
            respond_error(fd, 403, "signed_only", "One Mac of the cluster unlocks the others. It must be signed.");
        else {
            cluster_leave_here();
            buf b = {0};
            buf_puts(&b, "{\"ok\":true}");
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/cluster/apikey") == 0 && strcmp(method, "DELETE") == 0) {
        uint8_t probe[32];
        const bool keyed = cluster_key(probe);
        memset(probe, 0, sizeof(probe));
        if (!peer_is_loopback(fd))
            respond_error(fd, 403, "own_window_only", "The API key is removed only in a machine's own window.");
        else if (!keyed) respond_error(fd, 404, "not_in_cluster", "This Jucee has no API key.");
        else {
            char away[256] = "";
            int count = 0;
            peer *snap = peers_snapshot(&count);
            for (int i = 0; snap && i < count; i++) {
                const peer *q = &snap[i];
                if (!strstr(q->supervisor, "\"clusterKeyed\":true") || (q->answered && !q->offline)) continue;
                const size_t used = strlen(away);
                snprintf(away + used, sizeof(away) - used, "%s%s", used ? ", " : "", q->name[0] ? q->name : q->host);
            }
            free(snap);
            if (away[0]) {
                char why[400];
                snprintf(why, sizeof(why), "These Macs are not answering: %s. A Mac that stays away keeps its key "
                         "and refuses the others. Remove the key when every Mac of the cluster is on.",
                         away);
                respond_error(fd, 409, "mac_away", why);
            } else {
                int told = 0, others = 0;
                cluster_tell_all("/cluster/leave", "{}", &told, &others);
                cluster_leave_here();
                buf b = {0};
                buf_printf(&b, "{\"ok\":true,\"told\":%d,\"others\":%d}", told, others);
                respond_json(fd, 200, &b);
                buf_free(&b);
            }
        }
    } else if (strcmp(path, "/cluster/apikey") == 0) {
        char key[API_KEY_MAX + 1];
        bool own = false;
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "method", "GET");
        else if (!peer_is_loopback(fd))
            respond_error(fd, 403, "own_window_only", "The API key is shown only in a machine's own window.");
        else if (!(own = api_key_read(key)) && !cluster_api_key_short(key))
            respond_error(fd, 404, "not_in_cluster", "This Jucee is in no cluster.");
        else {
            buf b = {0};
            buf_puts(&b, "{\"apiKey\":");
            json_escape(&b, key);
            buf_printf(&b, ",\"own\":%s}", own ? "true" : "false");
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
        memset(key, 0, sizeof(key));
    } else if (strcmp(path, "/cluster/login-link") == 0) {
        char tok[160];
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "method", "GET");
        else if (!c2_token_make(C2_LINK, (long long)time(NULL) + 60, tok, sizeof(tok)))
            respond_error(fd, 404, "not_in_cluster", "This Jucee is in no cluster.");
        else {
            buf b = {0};
            buf_puts(&b, "{\"link\":");
            json_escape(&b, tok);
            buf_puts(&b, "}");
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
    } else if (strcmp(path, "/supervisor") == 0) {
        buf b = {0};
        payload_supervisor(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
    } else if (strcmp(path, "/") == 0 || path[0] == '\0') {
        serve_static(fd, "index.html");
    } else if (strcmp(path, "/mock") == 0 || strncmp(path, "/mock/", 6) == 0) {
        serve_static(fd, path + 1);
    } else if (path[0] == '/' && strchr(path + 1, '/') == NULL) {
        serve_static(fd, path + 1);
    } else {
        respond_error(fd, 501, "not_implemented", "Not implemented yet.");
    }
    (void)query;
    close(fd);
    return NULL;
}

static int parse_args(int argc, char **argv) {
    snprintf(g_cfg.host, sizeof(g_cfg.host), "127.0.0.1");
    g_cfg.port = DS4_DEFAULT_PORT;
    g_cfg.ready_timeout = 900;
    g_cfg.stream_idle_seconds = 1800;
    g_cfg.bench_quiet_seconds = 600;
    g_cfg.lost_after = 20;
    g_cfg.allow_control = false;
    g_cfg.advertise = true;
    char state[MAX_PATH_LEN];
    state_dir(state, sizeof(state));
    path_join(g_cfg.log_path, sizeof(g_cfg.log_path), state, "supervisor.log");
    path_join(g_cfg.registry, sizeof(g_cfg.registry), state, "models.ini");
    snprintf(g_cfg.models_dir, sizeof(g_cfg.models_dir), "%s/Models", home_dir());
    path_join(g_cfg.nodes_file, sizeof(g_cfg.nodes_file), state, "nodes.json");
    snprintf(g_cfg.service, sizeof(g_cfg.service), "_ds4._tcp");

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        bool takes_value = true;
        if (strcmp(a, "--host") == 0 && v) snprintf(g_cfg.host, sizeof(g_cfg.host), "%s", v);
        else if (strcmp(a, "--port") == 0 && v) g_cfg.port = atoi(v);
        else if (strcmp(a, "--dashboard-dir") == 0 && v)
            snprintf(g_cfg.console_dir, sizeof(g_cfg.console_dir), "%s", v);
        else if (strcmp(a, "--console-dir") == 0 && v)
            snprintf(g_cfg.console_dir, sizeof(g_cfg.console_dir), "%s", v);
        else if (strcmp(a, "--models-dir") == 0 && v)
            snprintf(g_cfg.models_dir, sizeof(g_cfg.models_dir), "%s", v);
        else if (strcmp(a, "--registry") == 0 && v)
            snprintf(g_cfg.registry, sizeof(g_cfg.registry), "%s", v);
        else if (strcmp(a, "--log") == 0 && v)
            snprintf(g_cfg.log_path, sizeof(g_cfg.log_path), "%s", v);
        else if (strcmp(a, "--self") == 0 && v)
            snprintf(g_cfg.self_cmd, sizeof(g_cfg.self_cmd), "%s", v);
        else if (strcmp(a, "--chdir") == 0 && v)
            snprintf(g_cfg.chdir_to, sizeof(g_cfg.chdir_to), "%s", v);
        else if (strcmp(a, "--downloader") == 0 && v)
            snprintf(g_cfg.downloader, sizeof(g_cfg.downloader), "%s", v);
        else if (strcmp(a, "--app-bundle") == 0 && v)
            snprintf(g_cfg.app_bundle, sizeof(g_cfg.app_bundle), "%s", v);
        else if (strcmp(a, "--install-root") == 0 && v)
            snprintf(g_cfg.install_root, sizeof(g_cfg.install_root), "%s", v);
        else if (strcmp(a, "--release-base") == 0 && v)
            snprintf(g_cfg.release_base, sizeof(g_cfg.release_base), "%s", v);
        else if (strcmp(a, "--release-requirement") == 0 && v)
            snprintf(g_cfg.release_requirement, sizeof(g_cfg.release_requirement), "%s", v);
        else if (strcmp(a, "--service") == 0 && v)
            snprintf(g_cfg.service, sizeof(g_cfg.service), "%s", v);
        else if (strcmp(a, "--nodes-file") == 0 && v)
            snprintf(g_cfg.nodes_file, sizeof(g_cfg.nodes_file), "%s", v);
        else if (strcmp(a, "--ready-timeout") == 0 && v) g_cfg.ready_timeout = atoi(v);
        else if (strcmp(a, "--stream-idle") == 0 && v) g_cfg.stream_idle_seconds = atoi(v);
        else if (strcmp(a, "--bench-quiet") == 0 && v) g_cfg.bench_quiet_seconds = atoi(v) > 0 ? atoi(v) : 600;
        else if (strcmp(a, "--lost-after") == 0 && v) g_cfg.lost_after = atoi(v) > 0 ? atoi(v) : 20;
        else if (strcmp(a, "--log-rotate-bytes") == 0 && v)
            g_cfg.log_rotate_bytes = atol(v) > 0 ? atol(v) : LOG_ROTATE_BYTES;
        else if (strcmp(a, "--allow-control") == 0) { g_cfg.allow_control = true; takes_value = false; }
        else if (strcmp(a, "--advertise") == 0) { g_cfg.advertise = true; takes_value = false; }
        else if (strcmp(a, "--no-advertise") == 0) { g_cfg.advertise = false; takes_value = false; }
        else if (strcmp(a, "--no-peers") == 0) { g_cfg.no_peers = true; takes_value = false; }
        else if (strcmp(a, "--supervise") == 0 || strcmp(a, "--cors") == 0) takes_value = false;
        else if (strcmp(a, "--child-log") == 0 && v) { }
        else if (strcmp(a, "--child-timeout") == 0 && v) { }
        else if (strcmp(a, "--child-arg") == 0) { i++; continue; }
        else {
            const bool known = flag_is_known(a);
            fprintf(stderr, "%s: %s %s\n", SUP_NAME,
                    known ? "this flag needs a value:" : "unknown flag:", a);
            return 2;
        }
        if (takes_value && v) i++;
    }
    if (g_cfg.no_peers) g_cfg.advertise = false;
    if (g_cfg.advertise && strncmp(g_cfg.host, "127.", 4) == 0) g_cfg.advertise = false;
    return 0;
}

int main(int argc, char **argv) {
    if (getenv("JUCEE_ASKPASS_TOKEN") && getenv("JUCEE_ASKPASS_PORT")) return wizard_askpass_main();
    g_proc_started = now_sec();
    read_app_version();
    const int args_ok = parse_args(argc, argv);
    if (args_ok) return args_ok;
    state_dir_ensure();
    update_hold_load();
    load_hold_load();
    node_load();
    engine_settings_load();
    reload_record_load();
    known_runs_load();
    resolve_engine();
    registry_auto_register();

    if (!g_cfg.console_dir[0]) {
        snprintf(g_cfg.console_dir, sizeof(g_cfg.console_dir), "%s/console", home_dir());
    }

    {
        char holder[160];
        if (port_held_elsewhere(g_cfg.port, holder, sizeof(holder))) {
            log_line("cannot listen on %s:%d: already in use by %s", g_cfg.host, g_cfg.port, holder);
            fprintf(stderr, "jucee-supervisor: port %d is taken by %s\n", g_cfg.port, holder);
            return 1;
        }
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        log_line("cannot open a socket: %s", strerror(errno));
        return 1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    fcntl(fd, F_SETFD, FD_CLOEXEC);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)g_cfg.port);
    addr.sin_addr.s_addr = strcmp(g_cfg.host, "0.0.0.0") == 0
                               ? INADDR_ANY : inet_addr(g_cfg.host);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        const int e = errno;
        log_line("cannot listen on %s:%d: %s", g_cfg.host, g_cfg.port, strerror(e));
        if (e == EADDRINUSE) {
            char holder[160] = "";
            port_holder(g_cfg.port, holder, sizeof(holder));
            fprintf(stderr, "jucee-supervisor: port %d is taken%s%s\n", g_cfg.port, holder[0] ? " by " : "", holder);
        }
        return 1;
    }
    if (listen(fd, 64) != 0) {
        log_line("cannot listen on %s:%d: %s", g_cfg.host, g_cfg.port, strerror(errno));
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    restore_identify_supervisor();
    if (!g_cfg.no_peers) {
        peers_load();
        pthread_t probing;
        if (pthread_create(&probing, NULL, probe_loop, NULL) == 0)
            pthread_detach(probing);
        pthread_t updating;
        if (pthread_create(&updating, NULL, autoupdate_loop, NULL) == 0)
            pthread_detach(updating);
        mdns_start();
    }
    pthread_t releasing;
    if (pthread_create(&releasing, NULL, release_loop, NULL) == 0)
        pthread_detach(releasing);
    pthread_t noticing;
    if (pthread_create(&noticing, NULL, notice_loop, NULL) == 0)
        pthread_detach(noticing);
    pthread_t ttl_thread;
    if (pthread_create(&ttl_thread, NULL, ttl_loop, NULL) == 0)
        pthread_detach(ttl_thread);
    pthread_t thunderbolt_thread;
    if (pthread_create(&thunderbolt_thread, NULL, thunderbolt_check_loop, NULL) == 0)
        pthread_detach(thunderbolt_thread);
    share_sweep_start();
    app_token_write();
    {
        const char *slash = strrchr(g_cfg.log_path, '/');
        if (slash) {
            size_t n = (size_t)(slash - g_cfg.log_path);
            if (n + 20 < sizeof(g_child_pid_path)) {
                memcpy(g_child_pid_path, g_cfg.log_path, n);
                g_child_pid_path[n] = '\0';
                snprintf(g_dl_state_path, sizeof(g_dl_state_path), "%.*s/download.lock",
                         (int)n, g_cfg.log_path);
                strncat(g_child_pid_path, "/child.pid",
                        sizeof(g_child_pid_path) - n - 1);
            }
            if (n + 20 < sizeof(g_extra_pids_path)) {
                memcpy(g_extra_pids_path, g_cfg.log_path, n);
                g_extra_pids_path[n] = '\0';
                strncat(g_extra_pids_path, "/extra.pids",
                        sizeof(g_extra_pids_path) - n - 1);
            }
        }
    }
    stop_stale_engines();
    if (g_dl_state_path[0]) {
        int fd = open(g_dl_state_path, O_CREAT | O_RDWR, 0600);
        if (fd >= 0) close(fd);
    }
    adopt_running_download();
    pthread_t download_queue_thread;
    if (pthread_create(&download_queue_thread, NULL, download_queue_worker, NULL) == 0)
        pthread_detach(download_queue_thread);

    struct stat log_st;
    g_run_offset = stat(g_cfg.log_path, &log_st) == 0 ? (long)log_st.st_size : 0;
    log_line("%s %s on %s:%d (console %s, registry %s)",
             SUP_NAME, SUP_VERSION, g_cfg.host, g_cfg.port, g_cfg.console_dir, g_cfg.registry);
    log_line("no model started");
    clients_refresh();

    {
        struct stat console_st;
        char index[MAX_PATH_LEN];
        path_join(index, sizeof(index), g_cfg.console_dir, "index.html");
        if (g_cfg.console_dir[0] && stat(index, &console_st) == 0) {
            fprintf(stderr, "jucee-supervisor: console http://%s:%d/  (%s)\n",
                    g_cfg.host, g_cfg.port, g_cfg.console_dir);
        } else {
            fprintf(stderr, "jucee-supervisor: no console found\n");
        }
        fflush(stderr);
    }

    double accept_failure_at = 0.0;
    for (;;) {
        int cfd = accept(fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            const double now = now_sec();
            if (now - accept_failure_at > 5.0) {
                accept_failure_at = now;
                log_line("failed to accept connection on %s:%d: %s",
                         g_cfg.host, g_cfg.port, strerror(errno));
            }
            struct timespec pause = {0, 50 * 1000 * 1000};
            nanosleep(&pause, NULL);
            continue;
        }
        if (!clients_enter()) {
            respond_error(cfd, 503, "too_many_requests",
                          "This Jucee is answering as many requests as it can hold.");
            close(cfd);
            continue;
        }
        int nd = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        struct timeval read_deadline = {15, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &read_deadline, sizeof(read_deadline));
        struct timeval write_deadline = {60, 0};
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &write_deadline, sizeof(write_deadline));
        socket_watch_peer(cfd);
        fcntl(cfd, F_SETFD, FD_CLOEXEC);
        client_arg *ca = malloc(sizeof(*ca));
        if (!ca) {
            clients_leave();
            close(cfd);
            continue;
        }
        ca->fd = cfd;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 2 * 1024 * 1024);
        const int created = pthread_create(&th, &attr, client_entry, ca);
        pthread_attr_destroy(&attr);
        if (created != 0) {
            clients_leave();
            close(cfd);
            free(ca);
            continue;
        }
        pthread_detach(th);
    }
    close(fd);
    return 0;
}
