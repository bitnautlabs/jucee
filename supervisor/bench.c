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
#include <math.h>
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

#include "bench.h"

#include "cluster.h"

#include "console.h"

#include "launch.h"

#include "metrics.h"

#include "relay.h"

#include "settings.h"
#include "share.h"

#include "status.h"

#include "supervisor.h"

#include "util.h"

typedef struct {
    char node[64];
    char name[160];
    char host[256];
    int port;
    bool self;
} bench_machine;

typedef struct {
    const char *name, *file, *intro, *ask, *word;
} bench_text;

static const bench_text g_bench_texts[] = {
    {"prose", "corpus.txt", "Read this passage.", "Continue the passage from where it stops.", "Prose"},
    {"code", "code.txt", "Read this Python source.", "Continue the code from where it stops.", "Code"},
};

#define BENCH_TEXTS ((int)(sizeof(g_bench_texts) / sizeof(g_bench_texts[0])))

static __thread char bench_send_id[96];

typedef struct {
    char *body;
    char id[48];
    char model[128];
    char strategy[16];
    char blend[128];
    bench_machine machines[BENCH_MACHINES_MAX];
    int machine_count;
    bench_machine leader;
    char leader_ip[64];
    int leader_port;
    char run_id[48];
    long next_record;
    bool launched;
    double started_at;
    int ctx_need;
    int ctx_launch;
    bool estimated;
    char stalled[200];
    double leader_heard;
    double engine_seen;
    bool decode_leader;
    unsigned request_seq;
} bench_run;

typedef struct {
    bool http_ok;
    bool seen;
    long long lines, together, rows;
    char turns[160];
    long long count_steps[BENCH_AT_ONCE_MAX + 1];
    long long count_tokens[BENCH_AT_ONCE_MAX + 1];
    double count_ms[BENCH_AT_ONCE_MAX + 1];
} bench_batches;

typedef struct {
    bench_run *r;
    const char *prompt;
    int gen;
    int status;
    buf content, reasoning;
    char why[256];
} bench_crowd_request;

typedef struct {
    double *nll;
    size_t count, cap;
} bench_token_scores;

void bench_data_dir(char *out, size_t cap);
void bench_results_dir(char *out, size_t cap);
int bench_sets_read(bench_set *out, int max);
static void bench_perf_with_texts(buf *out, const char *perf_raw);
bool bench_corpus_here(void);
static void bench_status_locked(buf *b);
static void bench_say(const char *state, const char *fmt, ...);
static bool bench_cancelled(void);
int bench_http_ex(const char *method, const char *host, int port, const char *path,
                         const char *body, buf *out, int timeout_s, bool tracked,
                         bool (*stalled)(void *), void *stalled_ud);
static int bench_http(const char *method, const char *host, int port, const char *path,
                      const char *body, buf *out, int timeout_s);
static void bench_reply_words(const buf *reply, int status, char *out, size_t cap);
static int bench_ints(const char *raw, int *out, int max);
static int bench_key_ints(const char *raw, char keys[][32], int *values, int max);
static const char *bench_next_object(const char *p, const char **end_out);
static void bench_put_raw(buf *b, const char *record, const char *key);
static const char *bench_after_thinking(const char *text);
static bool bench_word_char(char c);
static char bench_choice(const char *reply, const char *letters);
static bool bench_number_at(const char *p, char *out, size_t cap);
static void bench_number(const char *reply, char *out, size_t cap);
static bool bench_numbers_equal(const char *a, const char *b);
static bool bench_instance_quiet(const bench_machine *m, char *state, size_t scap, int *quiet);
static bool bench_stalled_locked(bench_run *r);
static bool bench_stalled(void *ud);
static int bench_chat_post(bench_run *r, const char *body, buf *reply);
static void bench_chat_body(bench_run *r, const char *prompt, int max_tokens, bool thinking,
                            bool exact_length, buf *req);
static int bench_chat(bench_run *r, const char *prompt, int max_tokens, bool thinking,
                      bool exact_length, buf *content, buf *reasoning, char *why, size_t why_cap);
static long bench_request_count(bench_run *r);
static bool bench_record(bench_run *r, long from, buf *record);
static bool bench_instance(const bench_machine *m, char *state, size_t scap, char *run,
                           size_t rcap, char *err, size_t ecap, char *bench, size_t bcap);
static bool bench_decode_leader(const bench_machine *m);
static bool bench_pull_words(const bench_machine *m, char *file, size_t fcap,
                             char *error, size_t ecap);
static bool bench_run_pulling(const bench_run *r);
static void bench_pull_why(const bench_run *r, char *why, size_t why_cap);
static void bench_stop_run(bench_run *r);
static bool bench_run_gone(bench_run *r, char *why, size_t why_cap);
static void bench_snapshot(bench_run *r, buf *out, bool after);
static void bench_add_perf(const char *row);
static bool bench_record_failed(const buf *record, char *why, size_t why_cap);
static void bench_prompt(buf *prompt, const bench_text *text, const char *corpus, size_t corpus_len,
                         int target, int trial, int crowd, size_t chars);
static int bench_tokens(bench_run *r, const char *prompt, int gen);
static int bench_fit_prompt(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                            int target, int trial, int crowd, int gen, size_t guess, buf *prompt);
static bool bench_cut_prompt(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                             double per_char, double overhead, int target, int trial, int crowd, int gen,
                             buf *prompt, char *why, size_t why_cap);
static bool bench_perf_one(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                           double per_char, double overhead, int target, int gen, int trial, buf *row,
                           char *why, size_t why_cap);
static bench_batches bench_batch_counts(bench_run *r);
static int bench_records(bench_run *r, long from, int want, buf *records);
static double bench_record_number(const buf *record, const char *key);
static void bench_count_done(int n);
static void bench_put_rate(buf *row, double v, const char *format);
static void *bench_crowd_thread(void *arg);
static bool bench_perf_crowd(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                             double per_char, double overhead, int target, int gen, int trial, int count,
                             int repeats, buf *row, char *why, size_t why_cap);
static int bench_calibrate_one(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                               size_t chars, char *why, size_t why_cap);
static void bench_marks_begin(const bench_set *set);
static void bench_mark(char mark);
static void bench_marks_end(const bench_set *set);
static FILE *bench_set_open(const bench_set *set, char *why, size_t why_cap);
static bool bench_token_scores_add(bench_token_scores *t, double nll);
static bool bench_score_case(bench_run *r, const char *line, size_t len, buf *item,
                             bench_token_scores *scores, char *why, size_t why_cap);
static bool bench_score_run(bench_run *r, const bench_set *set, int asked, buf *summary, buf *items,
                            char *why, size_t why_cap);
static bool bench_set_run(bench_run *r, const bench_set *set, int asked, bool thinking,
                          buf *summary, buf *items, char *why, size_t why_cap);
static void bench_finish(bench_run *r, const char *status, const char *error,
                         const char *tests, const char *machines, const char *items);
static void *bench_thread(void *arg);
static bool bench_machine_read(const char *raw, bench_machine *m);
static bool bench_machine_held(const bench_machine *m, char *by, size_t by_cap);
static int bench_context_needed(const char *perf);
static void bench_intel_context_needed(const char *intel, int *score_hard_out, int *intel_want_out);
static int bench_start(const char *body, buf *reply, char *why, size_t why_cap, char *code, size_t code_cap);
bool bench_id_ok(const char *id);
void bench_record_builds(const char *record, buf *out);
void bench_record_link(const char *record, char *out, size_t cap);
void bench_route(int fd, const char *method, const char *path, const char *query,
                        const char *body);

void bench_data_dir(char *out, size_t cap) {
    char parent[MAX_PATH_LEN];
    snprintf(parent, sizeof(parent), "%s", g_cfg.console_dir);
    size_t n = strlen(parent);
    while (n > 1 && parent[n - 1] == '/') parent[--n] = '\0';
    char *slash = strrchr(parent, '/');
    if (slash && slash != parent) *slash = '\0';
    path_join(out, cap, parent, "bench");
}

void bench_results_dir(char *out, size_t cap) {
    char dir[MAX_PATH_LEN];
    snprintf(dir, sizeof(dir), "%s", g_cfg.registry);
    char *slash = strrchr(dir, '/');
    if (slash) *slash = '\0';
    else snprintf(dir, sizeof(dir), ".");
    path_join(out, cap, dir, "benchmarks");
}

static int bench_sets_scan(bench_set *out, int max, bool need_files) {
    char dir[MAX_PATH_LEN], path[MAX_PATH_LEN];
    bench_data_dir(dir, sizeof(dir));
    path_join(path, sizeof(path), dir, "sets.tsv");
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[1024];
    int n = 0;
    while (n < max && fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\r\n")] = '\0';
        char *field[7] = {0};
        int k = 0;
        for (char *p = line, *tab; k < 7 && p; p = tab ? tab + 1 : NULL, k++) {
            tab = strchr(p, '\t');
            if (tab) *tab = '\0';
            field[k] = p;
        }
        if (k < 5 || !field[0][0]) continue;
        bench_set *s = &out[n];
        snprintf(s->id, sizeof(s->id), "%s", field[0]);
        snprintf(s->label, sizeof(s->label), "%s", field[1]);
        snprintf(s->kind, sizeof(s->kind), "%s", field[2]);
        s->questions = atoi(field[3]);
        snprintf(s->file, sizeof(s->file), "%s", field[4]);
        snprintf(s->arch, sizeof(s->arch), "%s", k > 5 ? field[5] : "");
        s->context = k > 6 ? atoi(field[6]) : 0;
        char file[MAX_PATH_LEN];
        struct stat st;
        path_join(file, sizeof(file), dir, s->file);
        if (!need_files || (s->questions > 0 && stat(file, &st) == 0)) n++;
    }
    fclose(f);
    return n;
}

int bench_sets_read(bench_set *out, int max) { return bench_sets_scan(out, max, true); }

int bench_sets_known(bench_set *out, int max) { return bench_sets_scan(out, max, false); }

static void bench_perf_with_texts(buf *out, const char *perf_raw) {
    const char *close = perf_raw && perf_raw[0] == '{' ? strrchr(perf_raw, '}') : NULL;
    if (!close) {
        buf_puts(out, "null");
        return;
    }
    buf_append(out, perf_raw, (size_t)(close - perf_raw));
    buf_puts(out, close > perf_raw + 1 ? ",\"texts\":[" : "\"texts\":[");
    for (int k = 0; k < BENCH_TEXTS; k++) buf_printf(out, k ? ",\"%s\"" : "\"%s\"", g_bench_texts[k].name);
    buf_puts(out, "]}");
}

bool bench_corpus_here(void) {
    char dir[MAX_PATH_LEN], path[MAX_PATH_LEN];
    struct stat st;
    bench_data_dir(dir, sizeof(dir));
    for (int k = 0; k < BENCH_TEXTS; k++) {
        path_join(path, sizeof(path), dir, g_bench_texts[k].file);
        if (stat(path, &st) != 0 || st.st_size <= 4096) return false;
    }
    return true;
}

static void bench_telemetry_record(const char *node_id, double gpu_clock_mhz,
                                   double cpu_temp_c, double gpu_temp_c) {
    if (!node_id || !node_id[0]) return;
    pthread_mutex_lock(&g_bench.mu);
    for (int i = 0; i < g_bench.telemetry_count; i++) {
        bench_telemetry *t = &g_bench.telemetry[i];
        if (strcmp(t->node, node_id) != 0) continue;
        if (isfinite(gpu_clock_mhz) && gpu_clock_mhz > 0.0) {
            t->gpu_clock_last = gpu_clock_mhz;
            if (!t->has_gpu_clock) {
                t->gpu_clock_min = t->gpu_clock_max = gpu_clock_mhz;
                t->has_gpu_clock = true;
            } else {
                if (gpu_clock_mhz < t->gpu_clock_min) t->gpu_clock_min = gpu_clock_mhz;
                if (gpu_clock_mhz > t->gpu_clock_max) t->gpu_clock_max = gpu_clock_mhz;
            }
        }
        if (isfinite(cpu_temp_c) && cpu_temp_c >= 0.0) {
            t->cpu_temp_last = cpu_temp_c;
            if (!t->has_cpu_temp) {
                t->cpu_temp_min = t->cpu_temp_max = cpu_temp_c;
                t->has_cpu_temp = true;
            } else {
                if (cpu_temp_c < t->cpu_temp_min) t->cpu_temp_min = cpu_temp_c;
                if (cpu_temp_c > t->cpu_temp_max) t->cpu_temp_max = cpu_temp_c;
            }
        }
        if (isfinite(gpu_temp_c) && gpu_temp_c >= 0.0) {
            t->gpu_temp_last = gpu_temp_c;
            if (!t->has_gpu_temp) {
                t->gpu_temp_min = t->gpu_temp_max = gpu_temp_c;
                t->has_gpu_temp = true;
            } else {
                if (gpu_temp_c < t->gpu_temp_min) t->gpu_temp_min = gpu_temp_c;
                if (gpu_temp_c > t->gpu_temp_max) t->gpu_temp_max = gpu_temp_c;
            }
        }
        break;
    }
    pthread_mutex_unlock(&g_bench.mu);
}

static void bench_telemetry_parse_host(const char *host_json, double *clock_out,
                                       double *cpu_out, double *gpu_out) {
    *clock_out = -1.0;
    *cpu_out = -1.0;
    *gpu_out = -1.0;
    if (!host_json || host_json[0] != '{') return;
    jv *h = jv_parse(host_json);
    if (!h) return;
    const jv *clk = jv_get(h, "gpuClockMHz");
    if (jv_is_num(clk)) *clock_out = clk->n;
    const jv *cpu = jv_get(h, "cpuTempC");
    if (jv_is_num(cpu)) *cpu_out = cpu->n;
    const jv *gpu = jv_get(h, "gpuTempC");
    if (jv_is_num(gpu)) *gpu_out = gpu->n;
    jv_free(h);
}

static void bench_telemetry_sample_all(const bench_run *r) {
    for (int i = 0; i < r->machine_count; i++) {
        const bench_machine *m = &r->machines[i];
        if (m->self) {
            sensor_readings s;
            sensors_read(&s);
            bench_telemetry_record(m->node, s.gpu_clock_mhz, s.cpu_temp_c, s.gpu_temp_c);
            continue;
        }
        char ip[64] = "";
        if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
        buf reply = {0};
        if (bench_http_ex("GET", ip, m->port, "/supervisor", NULL, &reply, 2, false, NULL, NULL) == 200
            && reply.ptr) {
            char *host = json_top_raw(reply.ptr, "host");
            if (host) {
                double clk = -1.0, cpu = -1.0, gpu = -1.0;
                bench_telemetry_parse_host(host, &clk, &cpu, &gpu);
                bench_telemetry_record(m->node, clk, cpu, gpu);
                free(host);
            }
        }
        buf_free(&reply);
    }
}

static void *bench_telemetry_thread(void *arg) {
    const bench_run *r = arg;
    for (;;) {
        bench_telemetry_sample_all(r);
        pthread_mutex_lock(&g_bench.mu);
        if (g_bench.telemetry_stop || g_bench.closing || g_bench.cancel) {
            pthread_mutex_unlock(&g_bench.mu);
            break;
        }
        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct timespec ts = { .tv_sec = tv.tv_sec + 2, .tv_nsec = tv.tv_usec * 1000L };
        pthread_cond_timedwait(&g_bench.telemetry_cv, &g_bench.mu, &ts);
        const bool stop = g_bench.telemetry_stop || g_bench.closing || g_bench.cancel;
        pthread_mutex_unlock(&g_bench.mu);
        if (stop) break;
    }
    return NULL;
}

static void bench_telemetry_emit_ranges_locked(buf *out, const char *node_id) {
    for (int i = 0; i < g_bench.telemetry_count; i++) {
        const bench_telemetry *t = &g_bench.telemetry[i];
        if (strcmp(t->node, node_id) != 0) continue;
        if (t->has_gpu_clock)
            buf_printf(out, ",\"gpuClockMHzRange\":{\"min\":%.0f,\"max\":%.0f}",
                       t->gpu_clock_min, t->gpu_clock_max);
        if (t->has_cpu_temp)
            buf_printf(out, ",\"cpuTempCRange\":{\"min\":%.1f,\"max\":%.1f}",
                       t->cpu_temp_min, t->cpu_temp_max);
        if (t->has_gpu_temp)
            buf_printf(out, ",\"gpuTempCRange\":{\"min\":%.1f,\"max\":%.1f}",
                       t->gpu_temp_min, t->gpu_temp_max);
        return;
    }
}

static void bench_telemetry_status_locked(buf *b) {
    bool any = false;
    for (int i = 0; i < g_bench.telemetry_count; i++) {
        const bench_telemetry *t = &g_bench.telemetry[i];
        if (t->has_gpu_clock || t->has_cpu_temp || t->has_gpu_temp) { any = true; break; }
    }
    if (!any) return;
    buf_puts(b, ",\"telemetry\":[");
    bool first = true;
    for (int i = 0; i < g_bench.telemetry_count; i++) {
        const bench_telemetry *t = &g_bench.telemetry[i];
        if (!t->has_gpu_clock && !t->has_cpu_temp && !t->has_gpu_temp) continue;
        if (!first) buf_putc_write(b, ',');
        first = false;
        buf_puts(b, "{\"nodeId\":");
        json_escape(b, t->node);
        buf_puts(b, ",\"name\":");
        json_escape(b, t->name);
        if (t->has_gpu_clock)
            buf_printf(b, ",\"gpuClockMHz\":%.0f,\"gpuClockMHzRange\":{\"min\":%.0f,\"max\":%.0f}",
                       t->gpu_clock_last, t->gpu_clock_min, t->gpu_clock_max);
        if (t->has_cpu_temp)
            buf_printf(b, ",\"cpuTempC\":%.1f,\"cpuTempCRange\":{\"min\":%.1f,\"max\":%.1f}",
                       t->cpu_temp_last, t->cpu_temp_min, t->cpu_temp_max);
        if (t->has_gpu_temp)
            buf_printf(b, ",\"gpuTempC\":%.1f,\"gpuTempCRange\":{\"min\":%.1f,\"max\":%.1f}",
                       t->gpu_temp_last, t->gpu_temp_min, t->gpu_temp_max);
        buf_puts(b, "}");
    }
    buf_puts(b, "]");
}

static void bench_status_locked(buf *b) {
    buf_printf(b, "{\"active\":%s", g_bench.active ? "true" : "false");
    if (g_bench.id[0]) {
        buf_puts(b, ",\"id\":");
        json_escape(b, g_bench.id);
        buf_puts(b, ",\"state\":");
        json_escape(b, g_bench.state);
        buf_puts(b, ",\"step\":");
        if (g_bench.step[0]) json_escape(b, g_bench.step); else buf_puts(b, "null");
        buf_printf(b, ",\"done\":%d,\"total\":%d,\"startedAt\":%.3f", g_bench.done,
                   g_bench.total, g_bench.started_at);
        buf_puts(b, ",\"modelId\":");
        json_escape(b, g_bench.model_id);
        buf_puts(b, ",\"strategy\":");
        json_escape(b, g_bench.strategy);
        buf_puts(b, ",\"leader\":");
        json_escape(b, g_bench.leader_name);
        buf_puts(b, ",\"machines\":[");
        if (g_bench.machine_names.ptr) buf_puts(b, g_bench.machine_names.ptr);
        buf_puts(b, "],\"error\":");
        if (g_bench.error[0]) json_escape(b, g_bench.error); else buf_puts(b, "null");
        buf_puts(b, ",\"performance\":[");
        if (g_bench.perf.ptr) buf_puts(b, g_bench.perf.ptr);
        buf_puts(b, "]");
        if (g_bench.crowd.len) {
            buf_puts(b, ",\"atOnce\":[");
            buf_puts(b, g_bench.crowd.ptr);
            buf_puts(b, "]");
        }
        buf_puts(b, ",\"intelligence\":[");
        if (g_bench.intel.ptr) buf_puts(b, g_bench.intel.ptr);
        buf_puts(b, "],\"tests\":");
        buf_puts(b, g_bench.tests.len ? g_bench.tests.ptr : "null");
        buf_puts(b, ",\"answers\":{");
        if (g_bench.answers.len) buf_puts(b, g_bench.answers.ptr);
        if (g_bench.cur_set[0]) {
            if (g_bench.answers.len) buf_putc_write(b, ',');
            json_escape(b, g_bench.cur_set);
            buf_putc_write(b, ':');
            json_escape(b, g_bench.cur_marks);
        }
        buf_puts(b, "}");
        bench_telemetry_status_locked(b);
    }
    buf_puts(b, "}");
}

static void bench_say(const char *state, const char *fmt, ...) {
    char step[256] = "";
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(step, sizeof(step), fmt, ap);
        va_end(ap);
    }
    pthread_mutex_lock(&g_bench.mu);
    if (state) snprintf(g_bench.state, sizeof(g_bench.state), "%s", state);
    snprintf(g_bench.step, sizeof(g_bench.step), "%s", step);
    pthread_mutex_unlock(&g_bench.mu);
}

static bool bench_cancelled(void) {
    pthread_mutex_lock(&g_bench.mu);
    const bool c = g_bench.cancel;
    pthread_mutex_unlock(&g_bench.mu);
    return c;
}

int bench_http_ex(const char *method, const char *host, int port, const char *path,
                         const char *body, buf *out, int timeout_s, bool tracked,
                         bool (*stalled)(void *), void *stalled_ud) {
    buf_clear(out);
    const int fd = connect_within(host, port, 4000);
    if (fd < 0) return 0;
    const int quiet = g_cfg.bench_quiet_seconds > 0 ? g_cfg.bench_quiet_seconds : BENCH_WATCH_S;
    const int slice = !stalled || timeout_s <= BENCH_WATCH_S ? timeout_s
        : quiet < BENCH_WATCH_S ? quiet : BENCH_WATCH_S;
    const double until = now_sec() + timeout_s;
    struct timeval wait_in = {slice, 0}, wait_out = {timeout_s, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait_in, sizeof(wait_in));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wait_out, sizeof(wait_out));
    bool cancel = false;
    if (tracked) {
        pthread_mutex_lock(&g_bench.mu);
        if (g_bench.sock_count < BENCH_SOCKETS_MAX) g_bench.socks[g_bench.sock_count++] = fd;
        cancel = g_bench.cancel && !g_bench.closing;
        pthread_mutex_unlock(&g_bench.mu);
    }
    int status = 0;
    if (!cancel) {
        const size_t blen = body ? strlen(body) : 0;
        buf req = {0};
        buf_printf(&req, "%s %s HTTP/1.0\r\nHost: %s:%d\r\n"
                         "Content-Type: application/json\r\nContent-Length: %zu\r\n",
                   method, path, host, port, blen);
        cluster_sign(&req, method, path, body, blen);
        if (bench_send_id[0] && !strncmp(path, "/v1/chat/completions?", sizeof("/v1/chat/completions?") - 1))
            buf_printf(&req, "X-Request-Id: %s\r\nX-Jucee-Timings: 1\r\n", bench_send_id);
        buf_puts(&req, "Connection: close\r\n\r\n");
        if (blen) buf_append(&req, body, blen);
        send_all(fd, req.ptr, req.len);
        buf_free(&req);
        buf raw = {0};
        size_t head_len = 0, want = 0;
        bool sized = false;
        for (;;) {
            char chunk[16384];
            const ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
            if (n < 0 && stalled && (errno == EAGAIN || errno == EWOULDBLOCK) && now_sec() < until &&
                !bench_cancelled() && !stalled(stalled_ud))
                continue;
            if (n <= 0) break;
            buf_append(&raw, chunk, (size_t)n);
            if (!head_len) {
                const char *sep = strstr(raw.ptr, "\r\n\r\n");
                if (sep) {
                    head_len = (size_t)(sep + 4 - raw.ptr);
                    const char *cl = strcasestr(raw.ptr, "\r\nContent-Length:");
                    if (cl && cl < sep) {
                        want = (size_t)strtoul(cl + 17, NULL, 10);
                        sized = true;
                    }
                }
            }
            if (sized && raw.len >= head_len + want) break;
        }
        if (raw.ptr && strncmp(raw.ptr, "HTTP/1.", 7) == 0) status = atoi(raw.ptr + 9);
        if (head_len && raw.len >= head_len) {
            const bool chunked = strcasestr(raw.ptr, "Transfer-Encoding: chunked") != NULL &&
                                 strcasestr(raw.ptr, "Transfer-Encoding: chunked") < raw.ptr + head_len;
            const char *p = raw.ptr + head_len;
            if (!chunked) {
                buf_append(out, p, raw.len - head_len);
            } else {
                const char *end = raw.ptr + raw.len;
                while (p < end) {
                    char *after = NULL;
                    const unsigned long size = strtoul(p, &after, 16);
                    if (!after || after == p) break;
                    const char *data = strstr(after, "\r\n");
                    if (!data || size == 0) break;
                    data += 2;
                    if (data + size > end) { buf_append(out, data, (size_t)(end - data)); break; }
                    buf_append(out, data, size);
                    p = data + size + 2;
                }
            }
        }
        buf_free(&raw);
    }
    if (tracked) {
        pthread_mutex_lock(&g_bench.mu);
        for (int i = 0; i < g_bench.sock_count; i++) {
            if (g_bench.socks[i] != fd) continue;
            g_bench.socks[i] = g_bench.socks[--g_bench.sock_count];
            break;
        }
        pthread_mutex_unlock(&g_bench.mu);
    }
    close(fd);
    if (!out->ptr) buf_puts(out, "");
    return status;
}

static int bench_http(const char *method, const char *host, int port, const char *path,
                      const char *body, buf *out, int timeout_s) {
    return bench_http_ex(method, host, port, path, body, out, timeout_s, true, NULL, NULL);
}

static void bench_reply_words(const buf *reply, int status, char *out, size_t cap) {
    out[0] = '\0';
    if (reply->ptr) json_field(reply->ptr, "message", out, cap);
    if (!out[0] && reply->ptr) json_field(reply->ptr, "detail", out, cap);
    if (!out[0]) {
        if (status == 0) snprintf(out, cap, "It did not answer.");
        else snprintf(out, cap, "The other machine refused the request.");
    }
}

static int bench_ints(const char *raw, int *out, int max) {
    int n = 0;
    if (!raw) return 0;
    for (const char *p = raw; *p && n < max; p++) {
        if (isdigit((unsigned char)*p)) {
            char *end = NULL;
            const long v = strtol(p, &end, 10);
            if (v > 0 && v < 100000000) out[n++] = (int)v;
            p = end - 1;
        }
    }
    return n;
}

static int bench_key_ints(const char *raw, char keys[][32], int *values, int max) {
    int n = 0;
    if (!raw) return 0;
    const char *p = strchr(raw, '{');
    while (p && n < max) {
        const char *q = strchr(p, '"');
        if (!q) break;
        const char *e = strchr(q + 1, '"');
        if (!e) break;
        const char *colon = strchr(e, ':');
        if (!colon) break;
        const size_t len = (size_t)(e - q - 1);
        snprintf(keys[n], 32, "%.*s", (int)(len < 31 ? len : 31), q + 1);
        values[n] = atoi(colon + 1);
        n++;
        p = strchr(colon, ',');
    }
    return n;
}

static const char *bench_next_object(const char *p, const char **end_out) {
    if (!p) return NULL;
    while (*p && *p != '{' && *p != ']') p++;
    if (*p != '{') return NULL;
    const char *end = json_value_end(p);
    if (!end) return NULL;
    *end_out = end;
    return p;
}

static void bench_put_raw(buf *b, const char *record, const char *key) {
    char *v = json_top_raw(record, key);
    buf_puts(b, v && v[0] ? v : "null");
    free(v);
}

static const char *bench_after_thinking(const char *text) {
    const char *at = text, *t;
    while ((t = strstr(at, "</think>")) != NULL) at = t + 8;
    return at;
}

static bool bench_word_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static char bench_choice(const char *reply, const char *letters) {
    const char *text = bench_after_thinking(reply);
    const size_t n = strlen(text);
    char *up = malloc(n + 1);
    if (!up) return '\0';
    for (size_t i = 0; i <= n; i++) up[i] = (char)toupper((unsigned char)text[i]);
    char got = '\0';
    for (const char *p = strstr(up, "ANSWER"); p; p = strstr(p + 6, "ANSWER")) {
        if ((p > up && bench_word_char(p[-1])) || bench_word_char(p[6])) continue;
        const char *q = p + 6;
        while (*q == ' ' || *q == '*') q++;
        if (strncmp(q, "IS", 2) == 0 && !bench_word_char(q[2])) q += 2;
        while (*q == ' ' || *q == ':' || *q == '*' || *q == '(' || *q == '"') q++;
        if (*q && strchr(letters, *q) && !bench_word_char(q[1])) got = *q;
    }
    if (!got) {
        size_t end = n;
        while (end > 0 && isspace((unsigned char)up[end - 1])) end--;
        size_t start = end;
        while (start > 0 && up[start - 1] != '\n') start--;
        char bare[8];
        size_t k = 0;
        for (size_t i = start; i < end && k + 1 < sizeof(bare); i++) {
            const char c = up[i];
            if (c == '*' || c == '(' || c == ')' || c == '.' || c == ' ' || c == '"') continue;
            bare[k++] = c;
        }
        bare[k] = '\0';
        if (k == 1 && strchr(letters, bare[0])) got = bare[0];
    }
    if (!got) {
        const char *q = up;
        while (*q == ' ' || *q == '\n' || *q == '*' || *q == '(' || *q == '"') q++;
        if (*q && strchr(letters, *q) &&
            (q[1] == '\0' || q[1] == '.' || q[1] == ')' || q[1] == ':' || q[1] == '*' || q[1] == '\n'))
            got = *q;
    }
    free(up);
    return got;
}

static bool bench_number_at(const char *p, char *out, size_t cap) {
    while (*p && !(isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)p[1]))))
        p++;
    if (!*p) return false;
    size_t j = 0;
    if (*p == '-') out[j++] = *p++;
    while (*p && j + 1 < cap && (isdigit((unsigned char)*p) || *p == ',' ||
                                 (*p == '.' && isdigit((unsigned char)p[1])))) {
        if (*p != ',') out[j++] = *p;
        p++;
    }
    out[j] = '\0';
    return j > 0 && !(j == 1 && out[0] == '-');
}

static void bench_number(const char *reply, char *out, size_t cap) {
    out[0] = '\0';
    const char *text = bench_after_thinking(reply);
    const char *last = NULL;
    for (const char *p = strcasestr(text, "answer"); p; p = strcasestr(p + 6, "answer")) {
        const char *q = p + 6;
        while (*q == ' ' || *q == '*') q++;
        if (strncasecmp(q, "is", 2) == 0) q += 2;
        while (*q == ' ' || *q == '*') q++;
        if (*q == ':' || isdigit((unsigned char)*q) || *q == '$' || *q == '-') last = q;
    }
    if (!last) {
        for (const char *p = strstr(text, "####"); p; p = strstr(p + 4, "####")) last = p + 4;
    }
    if (last) {
        const char *q = last;
        while (*q == ':' || *q == ' ' || *q == '$' || *q == '*') q++;
        if (bench_number_at(q, out, cap)) return;
    }
    char tmp[64];
    for (const char *p = text; *p; p++) {
        if (isdigit((unsigned char)*p) && (p == text || !isdigit((unsigned char)p[-1]))) {
            if (bench_number_at(p > text && p[-1] == '-' ? p - 1 : p, tmp, sizeof(tmp)))
                snprintf(out, cap, "%s", tmp);
        }
    }
}

static bool bench_numbers_equal(const char *a, const char *b) {
    if (!a[0] || !b[0]) return false;
    const double d = strtod(a, NULL) - strtod(b, NULL);
    return d < 1e-6 && d > -1e-6;
}

static bool bench_instance_quiet(const bench_machine *m, char *state, size_t scap, int *quiet) {
    char ip[64] = "";
    int port = m->port;
    if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
    else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    const int status = bench_http_ex("GET", ip, port, "/instance", NULL, &reply, 10, false, NULL, NULL);
    if (status != 200) { buf_free(&reply); return false; }
    char text[32] = "";
    json_field(reply.ptr, "state", state, scap);
    json_field(reply.ptr, "engineQuietSeconds", text, sizeof(text));
    buf_free(&reply);
    *quiet = text[0] && strcmp(text, "null") != 0 ? atoi(text) : -1;
    return true;
}

static bool bench_stalled_locked(bench_run *r) {
    const double now = now_sec();
    if (r->leader_heard <= 0.0) r->leader_heard = now;
    if (r->engine_seen <= 0.0) r->engine_seen = now;
    char state[16] = "";
    int quiet = -1;
    if (!bench_instance_quiet(&r->leader, state, sizeof(state), &quiet)) {
        if (now - r->leader_heard < g_cfg.bench_quiet_seconds) return false;
        snprintf(r->stalled, sizeof(r->stalled), "%s did not answer for %.0f s while a request was open",
                 r->leader.name, now - r->leader_heard);
        return true;
    }
    r->leader_heard = now;
    if (quiet < 0) {
        if (now - r->engine_seen < g_cfg.bench_quiet_seconds) return false;
        snprintf(r->stalled, sizeof(r->stalled), "The model on %s did not answer for %.0f s while a request was open",
                 r->leader.name, now - r->engine_seen);
        return true;
    }
    r->engine_seen = now;
    if (quiet < g_cfg.bench_quiet_seconds) return false;
    snprintf(r->stalled, sizeof(r->stalled), "The model on %s said nothing for %d s while a request was open",
             r->leader.name, quiet);
    return true;
}

static bool bench_stalled(void *ud) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    const bool stalled = bench_stalled_locked(ud);
    pthread_mutex_unlock(&mu);
    return stalled;
}

static int bench_chat_post(bench_run *r, const char *body, buf *reply) {
    char path[160];
    snprintf(path, sizeof(path), "/v1/chat/completions?benchmark=%s", r->id);
    snprintf(bench_send_id, sizeof(bench_send_id), "bench-%s-%u", r->id,
             __atomic_add_fetch(&r->request_seq, 1, __ATOMIC_RELAXED));
    return bench_http_ex("POST", r->leader_ip, r->leader_port, path, body, reply, BENCH_REQUEST_WAIT_S, true,
                         bench_stalled, r);
}

static void bench_chat_body(bench_run *r, const char *prompt, int max_tokens, bool thinking,
                            bool exact_length, buf *req) {
    buf_puts(req, "{\"model\":");
    json_escape(req, r->model);
    buf_puts(req, ",\"messages\":[{\"role\":\"user\",\"content\":");
    json_escape(req, prompt);
    buf_printf(req, "}],\"max_tokens\":%d,\"temperature\":0,\"stream\":false,"
                    "\"thinking\":%s,\"prompt_cache\":false%s}",
               max_tokens, thinking ? "true" : "false",
               exact_length ? ",\"ignore_eos\":true" : "");
}

static int bench_chat(bench_run *r, const char *prompt, int max_tokens, bool thinking,
                      bool exact_length, buf *content, buf *reasoning, char *why, size_t why_cap) {
    buf req = {0}, reply = {0};
    bench_chat_body(r, prompt, max_tokens, thinking, exact_length, &req);
    const int status = bench_chat_post(r, req.ptr, &reply);
    buf_free(&req);
    buf_clear(content);
    if (status != 200) {
        bench_reply_words(&reply, status, why, why_cap);
        buf_free(&reply);
        return status ? status : -1;
    }
    char *text = malloc(reply.len + 1);
    if (text) {
        json_field(reply.ptr, "content", text, reply.len + 1);
        buf_puts(content, text);
        if (reasoning) {
            buf_clear(reasoning);
            json_field(reply.ptr, "reasoning_content", text, reply.len + 1);
            buf_puts(reasoning, text);
        }
        free(text);
    }
    buf_free(&reply);
    return 200;
}

static long bench_request_count(bench_run *r) {
    buf reply = {0};
    char path[64];
    snprintf(path, sizeof(path), "/requests?from=%d&limit=1", 1000000000);
    const int status = bench_http("GET", r->leader_ip, r->leader_port, path, NULL, &reply, 10);
    long total = -1;
    if (status == 200) {
        char text[32] = "";
        json_field(reply.ptr, "total", text, sizeof(text));
        if (text[0]) total = atol(text);
    }
    buf_free(&reply);
    return total;
}

static bool bench_record(bench_run *r, long from, buf *record) {
    buf_clear(record);
    char path[160];
    const bool by_id = bench_send_id[0] != '\0';
    if (by_id) snprintf(path, sizeof(path), "/requests/%s", bench_send_id);
    else if (from < 0) return false;
    else snprintf(path, sizeof(path), "/requests?from=%ld&limit=50", from);
    buf reply = {0};
    for (int tries = 0; tries < 30; tries++) {
        if (bench_http("GET", r->leader_ip, r->leader_port, path, NULL, &reply, 10) == 200) {
            if (by_id) {
                jv *doc = jv_parse(reply.ptr);
                const char *code = doc ? jv_str(jv_get(doc, "code")) : NULL;
                const bool not_found = code && strcmp(code, "not_found") == 0;
                jv_free(doc);
                if (!not_found) {
                    buf_append(record, reply.ptr, reply.len);
                    buf_free(&reply);
                    return true;
                }
                usleep(200 * 1000);
                continue;
            }
            char *list = json_top_raw(reply.ptr, "requests");
            const char *last = NULL, *last_end = NULL, *end = NULL;
            for (const char *o = bench_next_object(list ? list + 1 : NULL, &end); o;
                 o = bench_next_object(end, &end)) {
                last = o;
                last_end = end;
            }
            if (last) {
                buf_append(record, last, (size_t)(last_end - last));
                free(list);
                buf_free(&reply);
                return true;
            }
            free(list);
        }
        usleep(200 * 1000);
    }
    buf_free(&reply);
    return false;
}

static bool bench_instance(const bench_machine *m, char *state, size_t scap, char *run,
                           size_t rcap, char *err, size_t ecap, char *bench, size_t bcap) {
    char ip[64] = "";
    int port = m->port;
    if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
    else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    const int status = bench_http("GET", ip, port, "/instance", NULL, &reply, 10);
    if (status != 200) { buf_free(&reply); return false; }
    json_field(reply.ptr, "state", state, scap);
    json_field(reply.ptr, "runId", run, rcap);
    if (err) {
        json_field(reply.ptr, "lastError", err, ecap);
        if (strcmp(err, "null") == 0) err[0] = '\0';
    }
    if (bench) json_field(reply.ptr, "benchmark", bench, bcap);
    buf_free(&reply);
    return true;
}

static bool bench_decode_leader(const bench_machine *m) {
    char ip[64] = "";
    int port = m->port;
    if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
    else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    const bool on = bench_http("GET", ip, port, "/instance", NULL, &reply, 10) == 200 &&
        json_bool(reply.ptr, "decodeLeader") == 1;
    buf_free(&reply);
    return on;
}

typedef struct {
    bool known;
    bool have_gen;
    long gen;
    char stage[32];
    char file[256];
    char error[300];
    bool seen_active;
    bool seen_clear;
} bench_pull_watch;

static bool bench_pull_state(const bench_machine *m, bool *active, char *stage, size_t scap,
                             char *file, size_t fcap, char *error, size_t ecap,
                             bool *have_gen, long *gen) {
    if (active) *active = false;
    if (stage && scap) stage[0] = '\0';
    if (file && fcap) file[0] = '\0';
    if (error && ecap) error[0] = '\0';
    if (have_gen) *have_gen = false;
    if (gen) *gen = 0;
    char ip[64] = "";
    int port = m->port;
    if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
    else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    const int status = bench_http("GET", ip, port, "/models/pull", NULL, &reply, 10);
    if (status != 200) { buf_free(&reply); return false; }
    if (active) *active = json_top_bool(reply.ptr, "active") == 1;
    if (stage && scap) {
        json_top_field(reply.ptr, "stage", stage, scap);
        if (strcmp(stage, "null") == 0) stage[0] = '\0';
    }
    if (file && fcap) {
        json_top_field(reply.ptr, "file", file, fcap);
        if (strcmp(file, "null") == 0) file[0] = '\0';
    }
    if (error && ecap) {
        json_top_field(reply.ptr, "error", error, ecap);
        if (strcmp(error, "null") == 0) error[0] = '\0';
    }
    if (have_gen && gen) {
        char gtext[32] = "";
        json_top_field(reply.ptr, "generation", gtext, sizeof(gtext));
        if (gtext[0] && strcmp(gtext, "null") != 0) {
            char *end = NULL;
            const long v = strtol(gtext, &end, 10);
            if (end && *end == '\0') { *have_gen = true; *gen = v; }
        }
    }
    buf_free(&reply);
    return true;
}

static void bench_pull_baseline(const bench_run *r, bench_pull_watch base[BENCH_MACHINES_MAX]) {
    memset(base, 0, sizeof(*base) * BENCH_MACHINES_MAX);
    for (int i = 0; i < r->machine_count; i++) {
        bool active = false;
        base[i].known = bench_pull_state(&r->machines[i], &active,
                                         base[i].stage, sizeof(base[i].stage),
                                         base[i].file, sizeof(base[i].file),
                                         base[i].error, sizeof(base[i].error),
                                         &base[i].have_gen, &base[i].gen);
        if (base[i].known && active) base[i].seen_active = true;
    }
}

static bool bench_pull_words(const bench_machine *m, char *file, size_t fcap,
                             char *error, size_t ecap) {
    char ip[64] = "";
    int port = m->port;
    if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
    else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    const int status = bench_http("GET", ip, port, "/instance", NULL, &reply, 10);
    if (status != 200) { buf_free(&reply); return false; }
    json_field(reply.ptr, "pullFile", file, fcap);
    json_field(reply.ptr, "pullError", error, ecap);
    buf_free(&reply);
    if (strcmp(file, "null") == 0) file[0] = '\0';
    if (strcmp(error, "null") == 0) error[0] = '\0';
    return error[0] != '\0';
}

static bool bench_run_pulling(const bench_run *r) {
    for (int i = 0; i < r->machine_count; i++) {
        bool active = false;
        if (bench_pull_state(&r->machines[i], &active, NULL, 0, NULL, 0, NULL, 0, NULL, NULL) && active)
            return true;
    }
    return false;
}

static bool bench_pull_is_fresh_error(const bench_pull_watch *b, const char *stage,
                                      const char *file, const char *error,
                                      bool have_gen, long gen) {
    if (!error || !error[0]) return false;
    if (!b || !b->known) return true;
    if (b->seen_active || b->seen_clear) return true;
    if (have_gen && b->have_gen && gen != b->gen) return true;
    return strcmp(stage, b->stage) != 0 || strcmp(file, b->file) != 0 || strcmp(error, b->error) != 0;
}

static bool bench_pull_failed(const bench_run *r, bench_pull_watch base[BENCH_MACHINES_MAX],
                              char *why, size_t why_cap) {
    for (int i = 0; i < r->machine_count; i++) {
        bool active = false, have_gen = false;
        long gen = 0;
        char stage[32] = "", file[256] = "", error[300] = "";
        if (!bench_pull_state(&r->machines[i], &active, stage, sizeof(stage),
                              file, sizeof(file), error, sizeof(error), &have_gen, &gen))
            continue;
        if (active) { base[i].seen_active = true; continue; }
        if (strcmp(stage, "failed") != 0 || !error[0]) { base[i].seen_clear = true; continue; }
        if (bench_pull_is_fresh_error(&base[i], stage, file, error, have_gen, gen)) {
            snprintf(why, why_cap, "%s: %s", r->machines[i].name, error);
            return true;
        }
    }
    return false;
}

static void bench_pull_why_fresh(const bench_run *r, const bench_pull_watch *base,
                                 char *why, size_t why_cap) {
    for (int i = 0; i < r->machine_count; i++) {
        char pf[256] = "", pe[300] = "";
        if (!bench_pull_words(&r->machines[i], pf, sizeof(pf), pe, sizeof(pe))) continue;
        if (base) {
            bool active = false, have_gen = false;
            long gen = 0;
            char stage[32] = "", file[256] = "", error[300] = "";
            if (bench_pull_state(&r->machines[i], &active, stage, sizeof(stage),
                                 file, sizeof(file), error, sizeof(error), &have_gen, &gen)) {
                if (active) continue;
                if (!bench_pull_is_fresh_error(&base[i], stage[0] ? stage : "failed",
                                               file[0] ? file : pf, error[0] ? error : pe,
                                               have_gen, gen))
                    continue;
            } else if (base[i].known && !base[i].seen_active && !base[i].seen_clear &&
                       strcmp(pe, base[i].error) == 0 && strcmp(pf, base[i].file) == 0) {
                continue;
            }
        }
        const size_t len = strlen(why);
        snprintf(why + len, why_cap - len, "%s%s: %s",
                 len ? " " : "", r->machines[i].name, pe);
        return;
    }
}

static void bench_pull_why(const bench_run *r, char *why, size_t why_cap) {
    bench_pull_why_fresh(r, NULL, why, why_cap);
}

static void bench_stop_run(bench_run *r) {
    if (!r->run_id[0]) return;
    for (int i = 0; i < r->machine_count; i++) {
        const bench_machine *m = &r->machines[i];
        char state[16] = "", run[48] = "";
        if (!bench_instance(m, state, sizeof(state), run, sizeof(run), NULL, 0, NULL, 0)) continue;
        if (strcmp(run, r->run_id) != 0 || run_state_from_name(state) == RUN_OFF) continue;
        char ip[64] = "";
        int port = m->port;
        if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
        else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
        buf reply = {0};
        const int status = bench_http("DELETE", ip, port, "/instance", "{\"by\":\"the benchmark\"}",
                                      &reply, 120);
        log_line("benchmark %s: asked %s to stop (%d)", r->id, m->name, status);
        buf_free(&reply);
    }
    const double deadline = now_sec() + 15.0;
    for (;;) {
        bool any_live = false;
        for (int i = 0; i < r->machine_count; i++) {
            char state[16] = "", run[48] = "";
            if (!bench_instance(&r->machines[i], state, sizeof(state), run, sizeof(run), NULL, 0, NULL, 0))
                continue;
            if (strcmp(run, r->run_id) == 0 && run_state_from_name(state) != RUN_OFF) {
                any_live = true;
                break;
            }
        }
        if (!any_live || now_sec() >= deadline) break;
        const struct timespec pause = {0, 50000000L};
        nanosleep(&pause, NULL);
    }
    if (r->machine_count > 1) peers_probe_sync(5.0);
}

static bool bench_run_gone(bench_run *r, char *why, size_t why_cap) {
    if (!r->run_id[0]) return false;
    char state[16] = "", run[48] = "", err[400] = "";
    if (!bench_instance(&r->leader, state, sizeof(state), run, sizeof(run), err, sizeof(err),
                        NULL, 0))
        return false;
    if (strcmp(run, r->run_id) == 0 && run_state_from_name(state) == RUN_READY) return false;
    if (run_state_from_name(state) == RUN_FAILED) {
        snprintf(why, why_cap, "The run failed%s%s", err[0] ? ": " : "", err);
        if (!err[0]) bench_pull_why(r, why, why_cap);
    }
    else
        snprintf(why, why_cap, "The run was stopped before the benchmark finished.");
    return run_state_from_name(state) != RUN_FAILED;
}

static void bench_snapshot(bench_run *r, buf *out, bool after) {
    buf_puts(out, "[");
    for (int i = 0; i < r->machine_count; i++) {
        const bench_machine *m = &r->machines[i];
        if (i) buf_putc_write(out, ',');
        buf_puts(out, "{\"nodeId\":");
        json_escape(out, m->node);
        buf_puts(out, ",\"name\":");
        json_escape(out, m->name);
        buf_puts(out, ",\"host\":");
        json_escape(out, m->host);
        buf_printf(out, ",\"port\":%d,\"leads\":%s", m->port,
                   strcmp(m->node, r->leader.node) == 0 ? "true" : "false");
        char ip[64] = "";
        int port = m->port;
        if (m->self) { snprintf(ip, sizeof(ip), "%s", bench_self_ip()); port = g_cfg.port; }
        else if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
        buf reply = {0};
        if (bench_http("GET", ip, port, "/supervisor", NULL, &reply, 15) == 200 && reply.ptr) {
            static const char *const keys[] = {"node", "instance", "build"};
            for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
                char *v = json_top_raw(reply.ptr, keys[k]);
                if (v) {
                    buf_printf(out, ",\"%s\":%s", keys[k], v);
                    free(v);
                }
            }
            char *host = json_top_raw(reply.ptr, "host");
            if (host) {
                static const char *const readings[] = {
                    "memoryPhysicalBytes", "gpuBudgetBytes", "gpuClockMHz", "cpuTempC", "gpuTempC"
                };
                for (size_t k = 0; k < sizeof(readings) / sizeof(readings[0]); k++) {
                    buf_printf(out, ",\"%s\":", readings[k]);
                    bench_put_raw(out, host, readings[k]);
                }
                double clk = -1.0, cpu = -1.0, gpu = -1.0;
                bench_telemetry_parse_host(host, &clk, &cpu, &gpu);
                bench_telemetry_record(m->node, clk, cpu, gpu);
                free(host);
            }
            if (after) {
                pthread_mutex_lock(&g_bench.mu);
                bench_telemetry_emit_ranges_locked(out, m->node);
                pthread_mutex_unlock(&g_bench.mu);
                buf state = {0};
                if (bench_http("GET", ip, port, "/state", NULL, &state, 15) == 200 && state.ptr) {
                    char *engine = json_top_raw(state.ptr, "engine");
                    char *tp = engine ? json_top_raw(engine, "tp") : NULL;
                    if (tp && strcmp(tp, "null") != 0) buf_printf(out, ",\"tp\":%s", tp);
                    free(tp);
                    free(engine);
                    char *topo = json_top_raw(state.ptr, "topology");
                    char *conn = topo ? json_top_raw(topo, "connections") : NULL;
                    if (conn && strcmp(conn, "{}") != 0) buf_printf(out, ",\"connections\":%s", conn);
                    free(conn);
                    free(topo);
                }
                buf_free(&state);
                char *metrics = json_top_raw(reply.ptr, "metrics");
                if (metrics) {
                    buf_puts(out, ",\"peakProcessMemoryBytes\":");
                    bench_put_raw(out, metrics, "peakProcessMemoryBytes");
                    buf_puts(out, ",\"residentModelBytes\":");
                    bench_put_raw(out, metrics, "residentModelBytes");
                    free(metrics);
                }
            }
        }
        buf_free(&reply);
        buf_puts(out, "}");
    }
    buf_puts(out, "]");
}

static void bench_add_perf(const char *row) {
    pthread_mutex_lock(&g_bench.mu);
    if (g_bench.perf.len) buf_putc_write(&g_bench.perf, ',');
    buf_puts(&g_bench.perf, row);
    pthread_mutex_unlock(&g_bench.mu);
}

static bool bench_record_failed(const buf *record, char *why, size_t why_cap) {
    char text[8] = "";
    json_field(record->ptr, "ok", text, sizeof(text));
    if (strcmp(text, "false") != 0) return false;
    json_field(record->ptr, "error", why, why_cap);
    if (!why[0]) snprintf(why, why_cap, "The model did not answer the request.");
    return true;
}

static void bench_append_corpus_span(buf *prompt, const char *corpus, size_t size, size_t at, size_t end) {
    while (at < end && ((unsigned char)corpus[at] & 0xc0) == 0x80) at++;
    while (end > at && end < size && ((unsigned char)corpus[end] & 0xc0) == 0x80) end--;
    buf_append(prompt, corpus + at, end - at);
}

static void bench_prompt(buf *prompt, const bench_text *text, const char *corpus, size_t corpus_len,
                         int target, int trial, int crowd, size_t chars) {
    buf_clear(prompt);
    size_t at;
    if (crowd > 0) {
        buf_printf(prompt, "Benchmark test %d at once %d. %s\n\n", target, crowd, text->intro);
        at = ((size_t)target * 7919u + (size_t)crowd * 15485863u) % corpus_len;
    } else {
        buf_printf(prompt, "Benchmark test %d.%d. %s\n\n", target, trial, text->intro);
        at = ((size_t)target * 7919u + (size_t)trial * 104729u) % corpus_len;
    }
    size_t left = chars;
    while (left > 0) {
        const size_t take = left < corpus_len - at ? left : corpus_len - at;
        bench_append_corpus_span(prompt, corpus, corpus_len, at, at + take);
        left -= take;
        at = 0;
    }
    buf_printf(prompt, "\n\n%s", text->ask);
}

static int bench_tokens(bench_run *r, const char *prompt, int gen) {
    buf req = {0}, reply = {0};
    bench_chat_body(r, prompt, gen, false, true, &req);
    char path[160];
    snprintf(path, sizeof(path), "/v1/tokenize?benchmark=%s", r->id);
    const int status = bench_http_ex("POST", r->leader_ip, r->leader_port, path, req.ptr, &reply,
                                     BENCH_REQUEST_WAIT_S, true, bench_stalled, r);
    buf_free(&req);
    int tokens = BENCH_TOKENS_FAILED;
    if (status == 200) {
        char text[32] = "";
        json_field(reply.ptr, "n_prompt_tokens", text, sizeof(text));
        if (text[0]) tokens = atoi(text);
    } else if (status == 404) {
        tokens = BENCH_TOKENS_UNKNOWN;
    }
    buf_free(&reply);
    return tokens;
}

static int bench_fit_prompt(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                            int target, int trial, int crowd, int gen, size_t guess, buf *prompt) {
    const size_t most = corpus_len - 1;
    size_t chars = guess < 64 ? 64 : guess > most ? most : guess;
    size_t under = 0, over = 0;
    int under_tokens = 0, tokens = 0;
    for (int tries = 0; tries < BENCH_FIT_TRIES; tries++) {
        bench_prompt(prompt, text, corpus, corpus_len, target, trial, crowd, chars);
        tokens = bench_tokens(r, prompt->ptr, gen);
        if (tokens < 0 || tokens == target) return tokens;
        if (tokens < target) {
            under = chars;
            under_tokens = tokens;
            if (chars == most) return tokens;
        } else {
            over = chars;
        }
        if (under && over && over <= under + 1) break;
        size_t next;
        if (under && over) {
            next = under + (over - under) / 2;
        } else {
            const double scaled = (double)chars * (double)target / (double)(tokens > 0 ? tokens : 1);
            next = scaled < 64 ? 64 : scaled > (double)most ? most : (size_t)scaled;
            if (next == chars) next = tokens < target ? chars + 1 : chars - 1;
        }
        chars = next;
    }
    if (tokens > target) {
        if (!under) return BENCH_TOKENS_TOO_FEW;
        bench_prompt(prompt, text, corpus, corpus_len, target, trial, crowd, under);
        tokens = under_tokens;
    }
    return tokens;
}

static bool bench_cut_prompt(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                             double per_char, double overhead, int target, int trial, int crowd, int gen,
                             buf *prompt, char *why, size_t why_cap) {
    double want = ((double)target - overhead) / (per_char > 0 ? per_char : 0.25);
    if (want < 64) want = 64;
    const size_t chars = (size_t)want < corpus_len ? (size_t)want : corpus_len - 1;
    const int fitted = bench_fit_prompt(r, text, corpus, corpus_len, target, trial, crowd, gen, chars, prompt);
    if (fitted == BENCH_TOKENS_UNKNOWN) {
        bench_prompt(prompt, text, corpus, corpus_len, target, trial, crowd, chars);
        r->estimated = true;
    } else if (fitted < 0) {
        snprintf(why, why_cap, fitted == BENCH_TOKENS_TOO_FEW
                 ? "No %s prompt of %d tokens could be cut from the text"
                 : "The model did not count the %s prompt of %d tokens", text->name, target);
        return false;
    }
    return true;
}

static bool bench_perf_one(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                           double per_char, double overhead, int target, int gen, int trial, buf *row,
                           char *why, size_t why_cap) {
    buf prompt = {0};
    if (!bench_cut_prompt(r, text, corpus, corpus_len, per_char, overhead, target, trial, 0, gen, &prompt,
                          why, why_cap)) {
        buf_free(&prompt);
        return false;
    }
    const long before = bench_request_count(r);
    buf content = {0}, reasoning = {0};
    const int status = bench_chat(r, prompt.ptr, gen, false, true, &content, &reasoning, why, why_cap);
    buf_free(&prompt);
    const buf *said = content.len ? &content : &reasoning;
    uint64_t text_hash = 1469598103934665603ULL;
    for (size_t i = 0; i < said->len; i++) {
        text_hash ^= (unsigned char)said->ptr[i];
        text_hash *= 1099511628211ULL;
    }
    const bool have_text = said->len > 0;
    buf_free(&content);
    buf_free(&reasoning);
    if (status != 200) return false;
    buf record = {0};
    const bool have = bench_record(r, before, &record);
    if (have && bench_record_failed(&record, why, why_cap)) {
        buf_free(&record);
        return false;
    }
    buf_clear(row);
    buf_printf(row, "{\"target\":%d,\"trial\":%d,\"text\":\"%s\"", target, trial, text->name);
    static const char *const keys[] = {"promptRawTokens", "promptTokens", "completionTokens",
                                       "ttftSeconds", "prefillTokensPerSecond", "diskRowsWaitSeconds",
                                       "tokensPerSecond", "seconds", "specPrefill", "specPrefillTokensPerSecond"};
    for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
        buf_printf(row, ",\"%s\":", keys[k]);
        if (have) bench_put_raw(row, record.ptr, keys[k]);
        else buf_puts(row, "null");
    }
    char *drafts = have ? json_top_raw(record.ptr, "drafts") : NULL;
    if (drafts && drafts[0] == '{') buf_printf(row, ",\"drafts\":%s", drafts);
    free(drafts);
    char *helper = have ? json_top_raw(record.ptr, "helper") : NULL;
    if (helper && helper[0] == '{') buf_printf(row, ",\"helper\":%s", helper);
    free(helper);
    if (have_text) buf_printf(row, ",\"textHash\":\"%016llx\"", (unsigned long long)text_hash);
    buf_puts(row, "}");
    buf_free(&record);
    return true;
}

static bench_batches bench_batch_counts(bench_run *r) {
    bench_batches c = {0};
    buf reply = {0};
    if (bench_http("GET", r->leader_ip, r->leader_port, "/requests?from=1000000000&limit=1", NULL, &reply, 10) == 200) {
        c.http_ok = true;
        jv *root = reply.ptr ? jv_parse(reply.ptr) : NULL;
        const jv *raw = jv_get(root, "decodeBatches");
        if (jv_is_obj(raw)) {
            c.seen = true;
            c.lines = (long long)jv_num(jv_get(raw, "lines"), 0.0);
            c.together = (long long)jv_num(jv_get(raw, "together"), 0.0);
            c.rows = (long long)jv_num(jv_get(raw, "rows"), 0.0);
            const char *turns = jv_str(jv_get(raw, "turns"));
            if (turns && turns[0]) snprintf(c.turns, sizeof(c.turns), "%s", turns);
            const jv *by_count = jv_get(raw, "byCount");
            if (jv_is_obj(by_count)) {
                for (int k = 1; k <= BENCH_AT_ONCE_MAX; k++) {
                    char key[8];
                    snprintf(key, sizeof(key), "%d", k);
                    const jv *entry = jv_get(by_count, key);
                    if (!jv_is_obj(entry)) continue;
                    c.count_steps[k] = (long long)jv_num(jv_get(entry, "steps"), 0.0);
                    c.count_tokens[k] = (long long)jv_num(jv_get(entry, "tokens"), 0.0);
                    c.count_ms[k] = jv_num(jv_get(entry, "ms"), 0.0);
                }
            }
        }
        jv_free(root);
    }
    buf_free(&reply);
    return c;
}

static int bench_records(bench_run *r, long from, int want, buf *records) {
    if (from < 0) return 0;
    char path[96];
    snprintf(path, sizeof(path), "/requests?from=%ld&limit=%d", from, want);
    buf reply = {0};
    int found = 0;
    for (int tries = 0; tries < 30 && found < want; tries++) {
        if (tries) usleep(200 * 1000);
        if (bench_http("GET", r->leader_ip, r->leader_port, path, NULL, &reply, 10) != 200) continue;
        char *list = json_top_raw(reply.ptr, "requests");
        const char *end = NULL;
        found = 0;
        for (const char *o = bench_next_object(list ? list + 1 : NULL, &end); o && found < want;
             o = bench_next_object(end, &end)) {
            buf_clear(&records[found]);
            buf_append(&records[found++], o, (size_t)(end - o));
        }
        free(list);
    }
    buf_free(&reply);
    return found;
}

static double bench_record_number(const buf *record, const char *key) {
    char text[32] = "";
    if (record->ptr) json_field(record->ptr, key, text, sizeof(text));
    return text[0] && strcmp(text, "null") != 0 ? strtod(text, NULL) : -1.0;
}

static void bench_count_done(int n) {
    pthread_mutex_lock(&g_bench.mu);
    g_bench.done += n;
    pthread_mutex_unlock(&g_bench.mu);
}

static void bench_put_rate(buf *row, double v, const char *format) {
    if (v > 0) buf_printf(row, format, v);
    else buf_puts(row, "null");
}

static void *bench_crowd_thread(void *arg) {
    bench_crowd_request *q = arg;
    q->status = bench_chat(q->r, q->prompt, q->gen, false, true, &q->content, &q->reasoning, q->why, sizeof(q->why));
    if (q->status == 200) bench_count_done(1);
    return NULL;
}

static bool bench_perf_crowd(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                             double per_char, double overhead, int target, int gen, int trial, int count,
                             int repeats, buf *row, char *why, size_t why_cap) {
    buf prompts[BENCH_AT_ONCE_MAX] = {{0}}, records[BENCH_AT_ONCE_MAX] = {{0}};
    bench_crowd_request together[BENCH_AT_ONCE_MAX];
    pthread_t threads[BENCH_AT_ONCE_MAX];
    memset(together, 0, sizeof(together));
    bool ok = true;
    for (int c = 0; c < count && ok; c++)
        ok = bench_cut_prompt(r, text, corpus, corpus_len, per_char, overhead, target, trial, c + 1, gen, &prompts[c],
                              why, why_cap);
    int started = 0, found = 0;
    bench_batches lines_before = {0}, lines_after = {0};
    if (ok && !bench_cancelled()) {
        if (repeats > 1)
            bench_say("running", "%s prompts of %d tokens, %d concurrent, run %d of %d", text->word, target, count,
                      trial, repeats);
        else
            bench_say("running", "%s prompts of %d tokens, %d concurrent", text->word, target, count);
        const long before = bench_request_count(r);
        lines_before = bench_batch_counts(r);
        for (; started < count; started++) {
            together[started] = (bench_crowd_request){.r = r, .prompt = prompts[started].ptr, .gen = gen};
            if (pthread_create(&threads[started], NULL, bench_crowd_thread, &together[started]) != 0) break;
        }
        for (int c = 0; c < started; c++) pthread_join(threads[c], NULL);
        if (started < count) {
            snprintf(why, why_cap, "This machine could not send %d concurrent requests.", count);
            ok = false;
        }
        for (int c = 0; c < started && ok; c++) {
            if (together[c].status == 200) continue;
            snprintf(why, why_cap, "%s", together[c].why[0] ? together[c].why : "The model did not answer the request.");
            ok = false;
        }
        if (ok) {
            found = bench_records(r, before, count, records);
            for (int c = 0; c < found && ok; c++) ok = !bench_record_failed(&records[c], why, why_cap);
            lines_after = bench_batch_counts(r);
        }
    } else {
        ok = false;
    }
    if (ok) {
        double first = 0.0, last = 0.0;
        bool rates_all = found == count;
        long long req_tokens = 0;
        double prompt_raw_sum = 0.0, prompt_sum = 0.0, ttft_sum = 0.0, ttft_max = 0.0, prefill_sum = 0.0, disk_sum = 0.0;
        int prompt_raw_n = 0, prompt_n = 0, ttft_n = 0, prefill_n = 0, disk_n = 0;
        for (int c = 0; c < found; c++) {
            const double praw = bench_record_number(&records[c], "promptRawTokens");
            if (praw > 0) { prompt_raw_sum += praw; prompt_raw_n++; }
            const double ptok = bench_record_number(&records[c], "promptTokens");
            if (ptok > 0) { prompt_sum += ptok; prompt_n++; }
            const double ttft = bench_record_number(&records[c], "ttftSeconds");
            if (ttft > 0) {
                ttft_sum += ttft;
                ttft_n++;
                if (ttft > ttft_max) ttft_max = ttft;
            }
            const double pref = bench_record_number(&records[c], "prefillTokensPerSecond");
            if (pref > 0) { prefill_sum += pref; prefill_n++; }
            const double dwait = bench_record_number(&records[c], "diskRowsWaitSeconds");
            if (dwait > 0) { disk_sum += dwait; disk_n++; }
            const double tps = bench_record_number(&records[c], "tokensPerSecond");
            const double done_at = bench_record_number(&records[c], "at");
            const double made = bench_record_number(&records[c], "completionTokens");
            if (!(tps > 0) || !(made > 0) || !(done_at > 0)) { rates_all = false; continue; }
            req_tokens += (long long)made;
            const double began = done_at - made / tps;
            if (!c || began < first) first = began;
            if (!c || done_at > last) last = done_at;
        }
        const int slot = count <= BENCH_AT_ONCE_MAX ? count : BENCH_AT_ONCE_MAX;
        const bool have_batches = lines_before.http_ok && lines_after.seen;
        const long long steps_c = have_batches ? lines_after.count_steps[slot] - lines_before.count_steps[slot] : 0;
        const long long tokens_c = have_batches ? lines_after.count_tokens[slot] - lines_before.count_tokens[slot] : 0;
        const double ms_c = have_batches ? lines_after.count_ms[slot] - lines_before.count_ms[slot] : 0.0;
        long long steps_all = 0, tokens_all = 0;
        double ms_all = 0.0;
        if (have_batches) {
            for (int k = 1; k <= BENCH_AT_ONCE_MAX; k++) {
                const long long ds = lines_after.count_steps[k] - lines_before.count_steps[k];
                const long long dt = lines_after.count_tokens[k] - lines_before.count_tokens[k];
                const double dm = lines_after.count_ms[k] - lines_before.count_ms[k];
                if (ds > 0 && dt > 0 && dm > 0.0) {
                    steps_all += ds;
                    tokens_all += dt;
                    ms_all += dm;
                }
            }
        }
        long long tokens = req_tokens;
        double seconds = rates_all && last > first ? last - first : -1.0;
        bool have_tokens = rates_all;
        if (steps_c > 0 && tokens_c > 0 && ms_c > 0.0) {
            tokens = tokens_c;
            seconds = ms_c / 1000.0;
            have_tokens = true;
        } else if (steps_all > 0 && tokens_all > 0 && ms_all > 0.0) {
            tokens = tokens_all;
            seconds = ms_all / 1000.0;
            have_tokens = true;
        }
        const double total = have_tokens && seconds > 0 ? (double)tokens / seconds : -1.0;
        const double per_stream = total > 0 ? total / (double)count : -1.0;
        buf_clear(row);
        buf_printf(row, "{\"target\":%d,\"trial\":%d,\"text\":\"%s\",\"requests\":%d,\"promptRawTokens\":",
                   target, trial, text->name, count);
        if (prompt_raw_n > 0) buf_printf(row, "%lld", (long long)(prompt_raw_sum / prompt_raw_n + 0.5));
        else buf_puts(row, "null");
        buf_puts(row, ",\"promptTokens\":");
        if (prompt_n > 0) buf_printf(row, "%lld", (long long)(prompt_sum / prompt_n + 0.5));
        else buf_puts(row, "null");
        buf_puts(row, ",\"completionTokens\":");
        if (req_tokens > 0) buf_printf(row, "%lld", req_tokens);
        else if (have_tokens) buf_printf(row, "%lld", tokens);
        else buf_puts(row, "null");
        const double prefill_rate = (prompt_n == count && ttft_n == count && ttft_max > 0.0)
            ? prompt_sum / ttft_max
            : (prefill_n > 0 ? prefill_sum / prefill_n : -1.0);
        buf_puts(row, ",\"ttftSeconds\":");
        bench_put_rate(row, ttft_n > 0 ? ttft_sum / ttft_n : -1.0, "%.3f");
        buf_puts(row, ",\"prefillTokensPerSecond\":");
        bench_put_rate(row, prefill_rate, "%.2f");
        buf_puts(row, ",\"diskRowsWaitSeconds\":");
        bench_put_rate(row, disk_n > 0 ? disk_sum / disk_n : -1.0, "%.3f");
        buf_puts(row, ",\"tokensPerSecond\":");
        bench_put_rate(row, total, "%.2f");
        buf_puts(row, ",\"perStreamTokensPerSecond\":");
        bench_put_rate(row, per_stream, "%.2f");
        buf_puts(row, ",\"seconds\":");
        bench_put_rate(row, seconds, "%.3f");
        buf_puts(row, ",\"specPrefill\":false,\"specPrefillTokensPerSecond\":null");
        if (have_batches && lines_after.lines > lines_before.lines) {
            const long long together_steps = lines_after.together - lines_before.together;
            const long long rows_steps = lines_after.rows - lines_before.rows;
            buf_printf(row, ",\"steps\":{\"together\":%lld,\"rows\":%lld", together_steps, rows_steps);
            if (lines_after.turns[0] && rows_steps < together_steps) {
                buf_puts(row, ",\"turns\":");
                json_escape(row, lines_after.turns);
            }
            buf_puts(row, "}");
        }
        buf_puts(row, "}");
    }
    for (int c = 0; c < BENCH_AT_ONCE_MAX; c++) {
        buf_free(&prompts[c]);
        buf_free(&records[c]);
        buf_free(&together[c].content);
        buf_free(&together[c].reasoning);
    }
    return ok;
}

static int bench_calibrate_one(bench_run *r, const bench_text *text, const char *corpus, size_t corpus_len,
                               size_t chars, char *why, size_t why_cap) {
    buf prompt = {0};
    buf_printf(&prompt, "Benchmark warm-up %zu. %s\n\n", chars, text->intro);
    const size_t from = corpus_len > 2 * chars ? corpus_len / 3 : 0;
    bench_append_corpus_span(&prompt, corpus, corpus_len, from, from + (chars < corpus_len - from ? chars : corpus_len - from));
    buf_printf(&prompt, "\n\n%s", text->ask);
    const long before = bench_request_count(r);
    buf content = {0};
    const int status = bench_chat(r, prompt.ptr, 8, false, true, &content, NULL, why, why_cap);
    buf_free(&prompt);
    buf_free(&content);
    if (status != 200) return -1;
    buf record = {0};
    int tokens = 0;
    if (bench_record(r, before, &record)) {
        if (bench_record_failed(&record, why, why_cap)) {
            buf_free(&record);
            return -1;
        }
        char text[32] = "";
        json_field(record.ptr, "promptRawTokens", text, sizeof(text));
        if (!text[0]) json_field(record.ptr, "promptTokens", text, sizeof(text));
        tokens = atoi(text);
    }
    buf_free(&record);
    return tokens;
}

static void bench_marks_begin(const bench_set *set) {
    pthread_mutex_lock(&g_bench.mu);
    snprintf(g_bench.cur_set, sizeof(g_bench.cur_set), "%s", set->id);
    g_bench.cur_marks[0] = '\0';
    pthread_mutex_unlock(&g_bench.mu);
}

static void bench_mark(char mark) {
    pthread_mutex_lock(&g_bench.mu);
    g_bench.done++;
    const size_t m = strlen(g_bench.cur_marks);
    if (m + 1 < sizeof(g_bench.cur_marks)) {
        g_bench.cur_marks[m] = mark;
        g_bench.cur_marks[m + 1] = '\0';
    }
    pthread_mutex_unlock(&g_bench.mu);
}

static void bench_marks_end(const bench_set *set) {
    pthread_mutex_lock(&g_bench.mu);
    if (g_bench.answers.len) buf_putc_write(&g_bench.answers, ',');
    json_escape(&g_bench.answers, set->id);
    buf_putc_write(&g_bench.answers, ':');
    json_escape(&g_bench.answers, g_bench.cur_marks);
    g_bench.cur_set[0] = '\0';
    g_bench.cur_marks[0] = '\0';
    pthread_mutex_unlock(&g_bench.mu);
}

static FILE *bench_set_open(const bench_set *set, char *why, size_t why_cap) {
    char dir[MAX_PATH_LEN], path[MAX_PATH_LEN];
    bench_data_dir(dir, sizeof(dir));
    path_join(path, sizeof(path), dir, set->file);
    FILE *f = fopen(path, "r");
    if (!f) snprintf(why, why_cap, "The file %s is not in this build.", set->file);
    return f;
}

static bool bench_token_scores_add(bench_token_scores *t, double nll) {
    if (t->count == t->cap) {
        const size_t cap = t->cap ? t->cap * 2 : 4096;
        double *grown = realloc(t->nll, cap * sizeof(*grown));
        if (!grown) return false;
        t->nll = grown;
        t->cap = cap;
    }
    t->nll[t->count++] = nll;
    return true;
}

typedef struct {
    const char *name, *value, *end;
} bench_json_field;

static const char *bench_json_space(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static bool bench_json_digit(char c) {
    return c >= '0' && c <= '9';
}

static const char *bench_json_number_end(const char *p) {
    if (*p == '-') p++;
    if (!bench_json_digit(*p)) return NULL;
    if (*p == '0') p++;
    else while (bench_json_digit(*p)) p++;
    if (*p == '.') {
        if (!bench_json_digit(*++p)) return NULL;
        while (bench_json_digit(*p)) p++;
    }
    if (*p == 'e' || *p == 'E') {
        p++;
        if (*p == '+' || *p == '-') p++;
        if (!bench_json_digit(*p)) return NULL;
        while (bench_json_digit(*p)) p++;
    }
    return p;
}

static jv *bench_json_parse_span(const char *start, const char *end) {
    if (!start) return NULL;
    char *raw = strndup(start, (size_t)(end - start));
    jv *value = jv_parse(raw);
    free(raw);
    return value;
}

enum { BENCH_SHA256_HEX_LEN = 64, BENCH_JSON_ESCAPE_LEN = 6 };

static int bench_json_hex(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool bench_score_ascii(const char *p, size_t *len, char *decoded, size_t cap) {
    const char *end = p + *len;
    const bool fits_wire = *len <= cap * BENCH_JSON_ESCAPE_LEN;
    size_t n = 0;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\') {
            if (p == end) return false;
            switch (c = (unsigned char)*p++) {
                case '"': case '\\': case '/': break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    if (end - p < 4) return false;
                    unsigned code = 0;
                    for (int i = 0; i < 4; i++) {
                        const int digit = bench_json_hex((unsigned char)*p++);
                        if (digit < 0) return false;
                        code = (code << 4) | (unsigned)digit;
                    }
                    c = code < 128 ? (unsigned char)code : 0x7f;
                    break;
                }
                default: return false;
            }
        } else if (c < 0x20) {
            return false;
        }
        if (fits_wire && n < cap) decoded[n] = (char)c;
        n++;
    }
    *len = fits_wire ? n : cap + 1;
    return true;
}

static const char *bench_unique_members(const char *object, bench_json_field *fields, size_t count) {
    if (!object || *object != '{') return NULL;
    const char *p = bench_json_space(object + 1);
    if (*p == '}') return p + 1;
    for (;;) {
        if (*p != '"') return NULL;
        const char *name_end = json_value_end(p);
        if (!name_end) return NULL;
        const char *name = p + 1;
        size_t len = (size_t)(name_end - name - 1);
        char decoded[BENCH_SHA256_HEX_LEN];
        if (memchr(name, '\\', len)) {
            if (!bench_score_ascii(name, &len, decoded, sizeof(decoded))) return NULL;
            name = decoded;
        }
        bench_json_field *field = NULL;
        if (len <= sizeof(decoded)) {
            for (size_t i = 0; i < count; i++) {
                if (len == strlen(fields[i].name) && !memcmp(name, fields[i].name, len)) {
                    field = &fields[i];
                    break;
                }
            }
        }
        p = bench_json_space(name_end);
        if (*p != ':') return NULL;
        const char *value = bench_json_space(p + 1);
        if (*value == '"' || *value == '{' || *value == '[') p = json_value_end(value);
        else if (!strncmp(value, "true", 4) || !strncmp(value, "null", 4)) p = value + 4;
        else if (!strncmp(value, "false", 5)) p = value + 5;
        else p = bench_json_number_end(value);
        if (!p) return NULL;
        if (field) {
            if (field->value) return NULL;
            field->value = value;
            field->end = p;
        }
        p = bench_json_space(p);
        if (*p == '}') return p + 1;
        if (*p != ',') return NULL;
        p = bench_json_space(p + 1);
    }
}

static bool bench_score_number(const bench_json_field *field, double *out) {
    if (!field->value) return false;
    char *end = NULL;
    const double value = strtod(field->value, &end);
    if (end != field->end || !isfinite(value)) return false;
    if (out) *out = value;
    return true;
}

typedef struct {
    const char *hex;
    char decoded[BENCH_SHA256_HEX_LEN];
} bench_score_digest;

typedef struct {
    bench_score_digest prompt, continuation;
    size_t tokens;
} bench_score_ids;

static bool bench_score_hash(const bench_json_field *field, bench_score_digest *digest) {
    if (!field->value || *field->value != '"') return false;
    const char *hex = field->value + 1;
    size_t len = (size_t)(field->end - hex - 1);
    if (len > BENCH_SHA256_HEX_LEN * BENCH_JSON_ESCAPE_LEN) return false;
    if (memchr(hex, '\\', len)) {
        if (!bench_score_ascii(hex, &len, digest->decoded, sizeof(digest->decoded))) return false;
        hex = digest->decoded;
    }
    if (len != BENCH_SHA256_HEX_LEN) return false;
    for (size_t i = 0; i < len; i++)
        if (!bench_json_digit(hex[i]) && (hex[i] < 'a' || hex[i] > 'f')) return false;
    digest->hex = hex;
    return true;
}

static bool bench_score_count(const bench_json_field *field, size_t *count) {
    const char *p = field->value;
    if (!p || *p < '1' || *p > '9') return false;
    size_t n = 0;
    for (; p < field->end; p++) {
        if (!bench_json_digit(*p)) return false;
        const unsigned digit = (unsigned)(*p - '0');
        if (n > (SIZE_MAX - digit) / 10) return false;
        n = n * 10 + digit;
    }
    *count = n;
    return true;
}

static const char *bench_score_ids_read(const bench_json_field fields[3], bool required,
                                        bench_score_ids *ids) {
    if (required || fields[0].value || fields[1].value) {
        if (!bench_score_hash(&fields[0], &ids->prompt)) return fields[0].name;
        if (!bench_score_hash(&fields[1], &ids->continuation)) return fields[1].name;
    }
    return bench_score_count(&fields[2], &ids->tokens) ? NULL : fields[2].name;
}

static bool bench_score_reply(const buf *reply, const char *id, const jv *expected_date,
                              const bench_score_ids *expected, buf *item, bench_token_scores *scores,
                              char *why, size_t why_cap) {
    bench_json_field root[] = {{.name = "score"}, {.name = "choices"}};
    const char *reply_end = reply->ptr ? bench_unique_members(bench_json_space(reply->ptr), root, 2) : NULL;
    bench_json_field fields[] = {
        {.name = "prompt_ids_sha256"}, {.name = "continuation_ids_sha256"}, {.name = "tokens"},
        {.name = "mean_nll"}, {.name = "prompt_date"},
    };
    const bool have_reply = reply_end && bench_json_space(reply_end) == reply->ptr + reply->len;
    const char *score_end = have_reply ? bench_unique_members(root[0].value, fields, expected_date ? 5 : 4) : NULL;
    const bool have_score = score_end && score_end == root[0].end;
    const bench_json_field *date_field = &fields[4];
    bench_score_ids actual = {0};
    const char *bad = have_score ? bench_score_ids_read(fields, expected != NULL, &actual) : NULL;
    if (bad) {
        snprintf(why, why_cap, "Case %s: model reply has missing or invalid score.%s.", id, bad);
        return false;
    }
    if (expected_date) {
        jv *date = have_score ? bench_json_parse_span(date_field->value, date_field->end) : NULL;
        bool matches = jv_is_str(date) && date->len == expected_date->len &&
                       !memcmp(date->s, expected_date->s, (size_t)date->len);
        jv_free(date);
        if (matches) {
            jv *score_doc = bench_json_parse_span(root[0].value, root[0].end);
            matches = jv_is_obj(score_doc);
            jv_free(score_doc);
        }
        if (!matches) {
            snprintf(why, why_cap, "The model's reply to case %s did not confirm score.prompt_date %s.",
                     id, expected_date->s);
            return false;
        }
    }
    if (!have_score) {
        snprintf(why, why_cap, "Case %s: model reply has missing, invalid, or duplicate score fields.", id);
        return false;
    }

    if (expected) {
        if (memcmp(actual.prompt.hex, expected->prompt.hex, BENCH_SHA256_HEX_LEN))
            bad = fields[0].name;
        else if (memcmp(actual.continuation.hex, expected->continuation.hex, BENCH_SHA256_HEX_LEN))
            bad = fields[1].name;
        else if (actual.tokens != expected->tokens) bad = fields[2].name;
        if (bad) {
            snprintf(why, why_cap, "Case %s: model reply score.%s does not match tokenWitness.", id, bad);
            return false;
        }
    }
    const bench_json_field *mean = &fields[3];
    if (!bench_score_number(mean, NULL)) {
        snprintf(why, why_cap, "Case %s: model reply has missing or invalid score.mean_nll.", id);
        return false;
    }

    const bench_json_field *choices = &root[1];
    bench_json_field logprobs = {.name = "logprobs"}, content = {.name = "content"};
    if (choices->value && *choices->value == '[' && choices->end[-1] == ']') {
        const char *choice_end = bench_unique_members(bench_json_space(choices->value + 1), &logprobs, 1);
        const char *next = choice_end ? bench_json_space(choice_end) : NULL;
        if (next && next < choices->end && (*next == ',' || next == choices->end - 1)) {
            const char *end = bench_unique_members(logprobs.value, &content, 1);
            if (!end || end != logprobs.end) content.value = NULL;
        }
    }
    if (!content.value || *content.value != '[' || content.end[-1] != ']') {
        snprintf(why, why_cap, "Case %s: model reply has missing, invalid, or duplicate logprobs.content.", id);
        return false;
    }

    buf_puts(item, "{\"id\":");
    json_escape(item, id);
    buf_printf(item, ",\"tokens\":%zu,\"meanNll\":", actual.tokens);
    buf_append(item, mean->value, (size_t)(mean->end - mean->value));
    buf_puts(item, ",\"lp\":[");
    const size_t before = scores->count;
    const char *close = content.end - 1;
    const char *p = bench_json_space(content.value + 1);
    bool complete = p == close;
    while (p < close && *p == '{') {
        bench_json_field logprob = {.name = "logprob"};
        const char *end = bench_unique_members(p, &logprob, 1);
        double value = 0;
        if (!end || end > close || !bench_score_number(&logprob, &value) ||
            !bench_token_scores_add(scores, -value)) break;
        if (scores->count - before > 1) buf_putc_write(item, ',');
        buf_append(item, logprob.value, (size_t)(logprob.end - logprob.value));
        p = bench_json_space(end);
        if (p == close) { complete = true; break; }
        if (p > close || *p != ',') break;
        p = bench_json_space(p + 1);
    }
    if (!complete || scores->count - before != actual.tokens) {
        scores->count = before;
        buf_clear(item);
        snprintf(why, why_cap, complete
                 ? "Case %s: model reply score.tokens does not match its per-token score count."
                 : "Case %s: model reply has missing, invalid, or duplicate per-token logprob.", id);
        return false;
    }

    buf_putc_write(item, ']');
    if (date_field->value) {
        buf_puts(item, ",\"promptDate\":");
        buf_append(item, date_field->value, (size_t)(date_field->end - date_field->value));
    }
    if (actual.prompt.hex) {
        buf_puts(item, ",\"promptIdsSha256\":\"");
        buf_append(item, actual.prompt.hex, BENCH_SHA256_HEX_LEN);
        buf_puts(item, "\",\"continuationIdsSha256\":\"");
        buf_append(item, actual.continuation.hex, BENCH_SHA256_HEX_LEN);
        buf_putc_write(item, '"');
    }
    buf_putc_write(item, '}');
    return true;
}

static bool bench_score_case(bench_run *r, const char *line, size_t len, buf *item,
                             bench_token_scores *scores, char *why, size_t why_cap) {
    char id[64] = "";
    json_top_field(line, "id", id, sizeof(id));
    bench_json_field fields[] = {{.name = "tokenWitness"}, {.name = "request"}};
    const char *line_end = bench_unique_members(bench_json_space(line), fields, 2);
    if (!line_end || bench_json_space(line_end) != line + len) {
        snprintf(why, why_cap, "Case %s: invalid score data or duplicate tokenWitness or request.", id);
        return false;
    }
    const bench_json_field *witness = &fields[0], *request = &fields[1];
    bench_score_ids expected = {0};
    if (witness->value) {
        bench_json_field ids[] = {
            {.name = "promptIdsSha256"}, {.name = "continuationIdsSha256"}, {.name = "tokens"},
        };
        const char *end = bench_unique_members(witness->value, ids, 3);
        if (!end || end != witness->end) {
            snprintf(why, why_cap, "Case %s: invalid tokenWitness or duplicate witness fields.", id);
            return false;
        }
        const char *bad = bench_score_ids_read(ids, true, &expected);
        if (bad) {
            snprintf(why, why_cap, "Case %s: missing or invalid tokenWitness.%s.", id, bad);
            return false;
        }
    }

    bench_json_field date_field = {.name = "score_prompt_date"};
    const char *request_end = bench_unique_members(request->value, &date_field, 1);
    if (request->value && (!request_end || request_end != request->end)) {
        snprintf(why, why_cap, "Case %s has an invalid score_prompt_date.", id);
        return false;
    }
    jv *expected_date = bench_json_parse_span(date_field.value, date_field.end);
    if (date_field.value && (!jv_is_str(expected_date) || !expected_date->len ||
                            memchr(expected_date->s, '\0', (size_t)expected_date->len))) {
        snprintf(why, why_cap, "Case %s has an invalid score_prompt_date.", id);
        jv_free(expected_date);
        return false;
    }

    char *prompt = malloc(len + 1);
    char *continuation = malloc(len + 1);
    bool ok = prompt && continuation;
    if (ok) {
        json_top_field(line, "prompt", prompt, len + 1);
        json_top_field(line, "continuation", continuation, len + 1);
        ok = continuation[0] != '\0';
        if (!ok) snprintf(why, why_cap, "Case %s has no continuation.", id);
    }
    buf req = {0}, reply = {0};
    if (ok) {
        buf_puts(&req, "{\"model\":");
        json_escape(&req, r->model);
        buf_puts(&req, ",\"messages\":[{\"role\":\"user\",\"content\":");
        json_escape(&req, prompt);
        buf_puts(&req, "}],\"temperature\":0,\"stream\":false,\"prompt_cache\":false,"
                       "\"score_continuation\":");
        json_escape(&req, continuation);
        if (request_end) {
            const char *in = bench_json_space(request->value + 1);
            const size_t in_len = (size_t)(request_end - 1 - in);
            if (in_len) {
                buf_putc_write(&req, ',');
                buf_append(&req, in, in_len);
            }
        } else {
            buf_puts(&req, ",\"thinking\":false");
        }
        buf_puts(&req, "}");
        const int status = bench_chat_post(r, req.ptr, &reply);
        if (status != 200) {
            bench_reply_words(&reply, status, why, why_cap);
            ok = false;
        } else {
            ok = bench_score_reply(&reply, id, expected_date, witness->value ? &expected : NULL,
                                   item, scores, why, why_cap);
        }
    }
    buf_free(&req);
    buf_free(&reply);
    jv_free(expected_date);
    free(continuation);
    free(prompt);
    return ok;
}

static bool bench_score_run(bench_run *r, const bench_set *set, int asked, buf *summary, buf *items,
                            char *why, size_t why_cap) {
    FILE *f = bench_set_open(set, why, why_cap);
    if (!f) return false;
    int done = 0;
    const double t0 = now_sec();
    size_t cap = 1 << 16;
    char *line = malloc(cap);
    bench_token_scores scores = {0};
    bool ok = true;
    buf_puts(items, "[");
    bench_marks_begin(set);
    while (line && done < asked) {
        const ssize_t got = getline(&line, &cap, f);
        if (got <= 0) break;
        if (bench_cancelled()) { ok = false; snprintf(why, why_cap, "The benchmark was stopped."); break; }
        bench_say(NULL, "%s: case %d of %d", set->label, done + 1, asked);
        buf item = {0};
        ok = bench_score_case(r, line, (size_t)got, &item, &scores, why, why_cap);
        if (ok) {
            if (done) buf_putc_write(items, ',');
            buf_puts(items, item.ptr);
        }
        buf_free(&item);
        if (!ok) break;
        done++;
        bench_mark('s');
    }
    buf_puts(items, "]");
    bench_marks_end(set);
    free(line);
    fclose(f);
    buf_clear(summary);
    buf_puts(summary, "{\"set\":");
    json_escape(summary, set->id);
    buf_puts(summary, ",\"label\":");
    json_escape(summary, set->label);
    buf_printf(summary, ",\"kind\":\"score\",\"asked\":%d,\"of\":%d,\"tokens\":%zu", done, asked,
               scores.count);
    if (scores.count) {
        double sum = 0;
        for (size_t i = 0; i < scores.count; i++) sum += scores.nll[i];
        const double mean = sum / (double)scores.count;
        double spread = 0;
        for (size_t i = 0; i < scores.count; i++)
            spread += (scores.nll[i] - mean) * (scores.nll[i] - mean);
        const double standard_error = sqrt(spread / (double)scores.count) / sqrt((double)scores.count);
        buf_printf(summary, ",\"meanNll\":%.6f,\"standardError\":%.6f", mean, standard_error);
    }
    buf_printf(summary, ",\"seconds\":%.1f}", now_sec() - t0);
    free(scores.nll);
    return ok;
}

static bool bench_set_run(bench_run *r, const bench_set *set, int asked, bool thinking,
                          buf *summary, buf *items, char *why, size_t why_cap) {
    FILE *f = bench_set_open(set, why, why_cap);
    if (!f) return false;
    const bool number = strcmp(set->kind, "number") == 0;
    const int max_tokens = thinking ? 16384 : 1024;
    int correct = 0, unanswered = 0, done = 0;
    const double t0 = now_sec();
    size_t cap = 1 << 16;
    char *line = malloc(cap);
    buf content = {0};
    bool ok = true;
    buf_puts(items, "[");
    bench_marks_begin(set);
    while (line && done < asked) {
        ssize_t got = getline(&line, &cap, f);
        if (got <= 0) break;
        if (bench_cancelled()) { ok = false; snprintf(why, why_cap, "The benchmark was stopped."); break; }
        char id[48] = "", category[96] = "", answer[64] = "", letters[24] = "";
        json_field(line, "id", id, sizeof(id));
        json_field(line, "category", category, sizeof(category));
        json_field(line, "answer", answer, sizeof(answer));
        json_field(line, "choices", letters, sizeof(letters));
        char *prompt = malloc((size_t)got + 1);
        if (!prompt) break;
        json_field(line, "prompt", prompt, (size_t)got + 1);
        bench_say(NULL, "%s: question %d of %d", set->label, done + 1, asked);
        const int status = bench_chat(r, prompt, max_tokens, thinking, false, &content, NULL, why, why_cap);
        free(prompt);
        if (status != 200) { ok = false; break; }
        char mine[64] = "";
        if (number) bench_number(content.ptr ? content.ptr : "", mine, sizeof(mine));
        else {
            const char c = bench_choice(content.ptr ? content.ptr : "", letters);
            if (c) { mine[0] = c; mine[1] = '\0'; }
        }
        const bool right = number ? bench_numbers_equal(mine, answer) : (mine[0] && strcmp(mine, answer) == 0);
        if (right) correct++;
        if (!mine[0]) unanswered++;
        if (done) buf_putc_write(items, ',');
        buf_puts(items, "{\"id\":");
        json_escape(items, id);
        if (category[0]) { buf_puts(items, ",\"category\":"); json_escape(items, category); }
        buf_puts(items, ",\"answer\":");
        json_escape(items, answer);
        buf_puts(items, ",\"got\":");
        if (mine[0]) json_escape(items, mine); else buf_puts(items, "null");
        buf_printf(items, ",\"ok\":%s", right ? "true" : "false");
        if (!right) {
            char said[241];
            snprintf(said, sizeof(said), "%s", bench_after_thinking(content.ptr ? content.ptr : ""));
            buf_puts(items, ",\"said\":");
            json_escape(items, said);
        }
        buf_puts(items, "}");
        done++;
        bench_mark(right ? '1' : (mine[0] ? '0' : '-'));
    }
    buf_puts(items, "]");
    bench_marks_end(set);
    free(line);
    buf_free(&content);
    fclose(f);
    buf_clear(summary);
    buf_puts(summary, "{\"set\":");
    json_escape(summary, set->id);
    buf_puts(summary, ",\"label\":");
    json_escape(summary, set->label);
    buf_printf(summary, ",\"asked\":%d,\"of\":%d,\"correct\":%d,\"unanswered\":%d,\"seconds\":%.1f,"
                        "\"thinking\":%s}",
               done, asked, correct, unanswered, now_sec() - t0, thinking ? "true" : "false");
    return ok;
}

static void bench_finish(bench_run *r, const char *status, const char *error,
                         const char *tests, const char *machines, const char *items) {
    char dir[MAX_PATH_LEN], path[MAX_PATH_LEN], tmp[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    mkdir(dir, 0755);
    char name[96];
    snprintf(name, sizeof(name), "%s.json", r->id);
    path_join(path, sizeof(path), dir, name);
    snprintf(tmp, sizeof(tmp), "%s.part", path);
    buf b = {0};
    pthread_mutex_lock(&g_bench.mu);
    buf_puts(&b, "{\"summary\":{\"id\":");
    json_escape(&b, r->id);
    buf_printf(&b, ",\"startedAt\":%.3f,\"finishedAt\":%.3f,\"status\":", r->started_at, now_sec());
    json_escape(&b, status);
    buf_puts(&b, ",\"error\":");
    if (error && error[0]) json_escape(&b, error); else buf_puts(&b, "null");
    buf_puts(&b, ",\"modelId\":");
    json_escape(&b, r->model);
    buf_puts(&b, ",\"blend\":");
    if (r->blend[0]) json_escape(&b, r->blend); else buf_puts(&b, "null");
    buf_puts(&b, ",\"strategy\":");
    json_escape(&b, r->strategy);
    buf_puts(&b, r->decode_leader ? ",\"decodeLeader\":true" : ",\"decodeLeader\":false");
    buf_puts(&b, ",\"leader\":");
    json_escape(&b, r->leader.name);
    buf_puts(&b, ",\"machines\":[");
    if (g_bench.machine_names.ptr) buf_puts(&b, g_bench.machine_names.ptr);
    buf_puts(&b, "],\"ranOn\":");
    json_escape(&b, g_node.friendly_name[0] ? g_node.friendly_name : g_node.node_id);
    buf_puts(&b, ",\"ranOnNode\":");
    json_escape(&b, g_node.node_id);
    buf_printf(&b, ",\"promptScheme\":\"%s\"", r->estimated ? "fixed" : "exact");
    buf_puts(&b, ",\"performance\":[");
    if (g_bench.perf.ptr) buf_puts(&b, g_bench.perf.ptr);
    buf_puts(&b, "]");
    if (g_bench.crowd.len) {
        buf_puts(&b, ",\"atOnce\":[");
        buf_puts(&b, g_bench.crowd.ptr);
        buf_puts(&b, "]");
    }
    buf_puts(&b, ",\"intelligence\":[");
    if (g_bench.intel.ptr) buf_puts(&b, g_bench.intel.ptr);
    buf_puts(&b, "]}");
    pthread_mutex_unlock(&g_bench.mu);
    buf_printf(&b, ",\"tests\":%s", tests && tests[0] ? tests : "null");
    buf_printf(&b, ",\"machines\":%s", machines && machines[0] ? machines : "[]");
    char *launch = json_top_raw(r->body, "launch");
    char *plan = json_top_raw(r->body, "plan");
    buf_printf(&b, ",\"launch\":%s,\"plan\":%s", launch ? launch : "null", plan ? plan : "null");
    free(launch);
    free(plan);
    {
        buf section = {0};
        registry_sync_section(&section, r->model);
        buf_puts(&b, ",\"entry\":");
        if (section.len) json_escape(&b, section.ptr); else buf_puts(&b, "null");
        buf_free(&section);
    }
    buf_printf(&b, ",\"items\":{%s}}\n", items ? items : "");
    FILE *f = fopen(tmp, "w");
    if (f) {
        fwrite(b.ptr, 1, b.len, f);
        fclose(f);
        if (rename(tmp, path) != 0) unlink(tmp);
    }
    buf_free(&b);
    log_line("benchmark %s: %s%s%s", r->id, status, error && error[0] ? ": " : "",
             error && error[0] ? error : "");
}

static void *bench_thread(void *arg) {
    bench_run *r = arg;
    char why[512] = "";
    const char *status = "done";
    buf machines = {0}, items = {0}, tests = {0};
    bool items_first = true;
    pthread_t telemetry_tid;
    bool telemetry_started = false;

    char *perf_raw = json_top_raw(r->body, "performance");
    char *intel_raw = json_top_raw(r->body, "intelligence");
    int lengths[BENCH_LENGTHS_MAX];
    int length_count = 0, gen = BENCH_DEFAULT_GENERATION, repeats = 1, crowd = 1;
    if (perf_raw && strcmp(perf_raw, "null") != 0) {
        char *raw = json_top_raw(perf_raw, "promptLengths");
        length_count = bench_ints(raw, lengths, BENCH_LENGTHS_MAX);
        free(raw);
        char text[16] = "";
        json_field(perf_raw, "generationTokens", text, sizeof(text));
        if (atoi(text) > 0) gen = atoi(text);
        json_field(perf_raw, "repeats", text, sizeof(text));
        if (atoi(text) > 0) repeats = atoi(text) > 5 ? 5 : atoi(text);
        json_field(perf_raw, "atOnce", text, sizeof(text));
        if (atoi(text) > 1) crowd = atoi(text) > BENCH_AT_ONCE_MAX ? BENCH_AT_ONCE_MAX : atoi(text);
    }
    char set_ids[BENCH_SETS_MAX][32];
    int set_asked[BENCH_SETS_MAX];
    int set_count = 0;
    bool thinking = false;
    if (intel_raw && strcmp(intel_raw, "null") != 0) {
        char *raw = json_top_raw(intel_raw, "sets");
        set_count = bench_key_ints(raw, set_ids, set_asked, BENCH_SETS_MAX);
        free(raw);
        thinking = json_bool(intel_raw, "thinking") == 1;
    }
    bench_set sets[BENCH_SETS_MAX];
    const int known = bench_sets_read(sets, BENCH_SETS_MAX);
    buf_puts(&tests, "{\"performance\":");
    bench_perf_with_texts(&tests, length_count ? perf_raw : NULL);
    buf_printf(&tests, ",\"intelligence\":%s}", intel_raw && set_count ? intel_raw : "null");

    int total = length_count * BENCH_TEXTS * repeats * crowd;
    for (int i = 0; i < set_count; i++) {
        for (int k = 0; k < known; k++) {
            if (strcmp(sets[k].id, set_ids[i]) != 0) continue;
            if (set_asked[i] <= 0 || set_asked[i] > sets[k].questions) set_asked[i] = sets[k].questions;
            total += set_asked[i];
        }
    }
    pthread_mutex_lock(&g_bench.mu);
    g_bench.total = total;
    pthread_mutex_unlock(&g_bench.mu);

    {
        bench_say("starting", "Starting %s", r->model);
        char *launch = json_top_raw(r->body, "launch");
        if (!launch || launch[0] != '{') {
            snprintf(why, sizeof(why), "The benchmark did not carry a launch.");
            free(launch);
            status = "failed";
            goto out;
        }
        char via[256] = "";
        json_field(launch, "viaHost", via, sizeof(via));
        buf body = {0};
        buf_puts(&body, "{\"benchmark\":");
        json_escape(&body, r->id);
        char given[24] = "";
        json_top_field(launch, "ctx", given, sizeof(given));
        const int given_ctx = atoi(given);
        if (given_ctx > 0) {
            if (r->ctx_need > given_ctx) buf_printf(&body, ",\"ctx\":\"%d\"", r->ctx_need);
        } else if (r->ctx_launch > 0) {
            buf_printf(&body, ",\"ctx\":\"%d\"", r->ctx_launch);
        }
        if (length_count && crowd > 1) {
            char sessions[16] = "";
            json_top_field(launch, "batchedSessions", sessions, sizeof(sessions));
            buf_puts(&body, ",\"batchLog\":true");
            if (atoi(sessions) < crowd) buf_printf(&body, ",\"batchedSessions\":%d", crowd);
        }
        if (!r->leader.self) {
            buf_puts(&body, ",\"host\":");
            json_escape(&body, r->leader.host);
            buf_printf(&body, ",\"port\":%d", r->leader.port);
        }
        const char *rest = launch + 1;
        while (isspace((unsigned char)*rest)) rest++;
        if (*rest != '}') buf_putc_write(&body, ',');
        buf_puts(&body, rest);
        free(launch);
        bench_pull_watch pull_base[BENCH_MACHINES_MAX];
        bench_pull_baseline(r, pull_base);
        buf reply = {0};
        const int st = bench_http("POST", bench_self_ip(), g_cfg.port,
                                  r->leader.self && !via[0] ? "/instance" : "/cluster/launch",
                                  body.ptr, &reply, 600);
        buf_free(&body);
        if (st != 202) {
            char words[400];
            bench_reply_words(&reply, st, words, sizeof(words));
            snprintf(why, sizeof(why), "%s would not start it: %s", r->leader.name, words);
            buf_free(&reply);
            status = "failed";
            goto out;
        }
        r->launched = true;
        bool waiting_for_pull = false;
        char *leader_raw = reply.ptr ? json_top_raw(reply.ptr, "leader") : NULL;
        if (leader_raw && json_bool(leader_raw, "downloading") == 1) waiting_for_pull = true;
        free(leader_raw);
        char *workers = reply.ptr ? json_top_raw(reply.ptr, "workers") : NULL;
        const char *w_end = NULL;
        for (const char *o = bench_next_object(workers ? workers + 1 : NULL, &w_end); o;
             o = bench_next_object(w_end, &w_end)) {
            char *one = strndup(o, (size_t)(w_end - o));
            if (!one) break;
            if (json_bool(one, "downloading") == 1) waiting_for_pull = true;
            if (json_bool(one, "ok") != 1 && json_bool(one, "downloading") != 1) {
                char host[160] = "", detail[256] = "";
                json_field(one, "host", host, sizeof(host));
                json_field(one, "detail", detail, sizeof(detail));
                snprintf(why, sizeof(why), "The machine %s did not start: %s", host, detail[0] ? detail : "it would not start");
                status = "failed";
            }
            free(one);
            if (strcmp(status, "failed") == 0) break;
        }
        free(workers);
        buf_free(&reply);
        if (strcmp(status, "failed") == 0) goto out;

        bench_say("loading", "Loading %s", r->model);
        const double load_started = now_sec();
        const double until = load_started + BENCH_LAUNCH_WAIT_S;
        double pull_idle_since = 0.0;
        bool ready = false;
        while (now_sec() < until) {
            if (bench_cancelled()) { status = "stopped"; goto out; }
            char state[16] = "", run[48] = "", err[400] = "", mark[48] = "";
            if (bench_instance(&r->leader, state, sizeof(state), run, sizeof(run), err, sizeof(err),
                               mark, sizeof(mark))) {
                const bool ours = strcmp(mark, r->id) == 0;
                const run_state st_now = run_state_from_name(state);
                if (ours && run[0] && !r->run_id[0]) snprintf(r->run_id, sizeof(r->run_id), "%s", run);
                if (ours && st_now == RUN_READY) { ready = true; break; }
                if ((r->run_id[0] && (st_now == RUN_FAILED || st_now == RUN_OFF ||
                                      strcmp(run, r->run_id) != 0)) ||
                    (ours && st_now == RUN_FAILED)) {
                    snprintf(why, sizeof(why), "The run %s%s%s", st_now == RUN_FAILED
                             ? "failed" : "stopped before it answered", err[0] ? ": " : "", err);
                    if (!err[0]) bench_pull_why_fresh(r, pull_base, why, sizeof(why));
                    status = "failed";
                    goto out;
                }
            }
            if (!r->run_id[0] && waiting_for_pull) {
                if (bench_pull_failed(r, pull_base, why, sizeof(why))) {
                    status = "failed";
                    goto out;
                }
                if (bench_run_pulling(r)) {
                    pull_idle_since = 0.0;
                } else {
                    if (pull_idle_since == 0.0) pull_idle_since = now_sec();
                    else if (now_sec() - pull_idle_since >= 15.0) {
                        bench_pull_why_fresh(r, pull_base, why, sizeof(why));
                        if (!why[0])
                            snprintf(why, sizeof(why), "%s did not start %s after the transfer ended.",
                                     r->leader.name, r->model);
                        status = "failed";
                        goto out;
                    }
                }
            } else if (!r->run_id[0] && !waiting_for_pull && now_sec() - load_started >= 60.0) {
                bench_pull_why_fresh(r, pull_base, why, sizeof(why));
                if (!why[0])
                    snprintf(why, sizeof(why), "%s did not start %s.", r->leader.name, r->model);
                status = "failed";
                goto out;
            }
            char quiet_state[16] = "";
            int quiet = -1;
            if (r->run_id[0] && bench_instance_quiet(&r->leader, quiet_state, sizeof(quiet_state), &quiet) &&
                quiet >= g_cfg.bench_quiet_seconds && !bench_run_pulling(r)) {
                snprintf(why, sizeof(why), "The model on %s said nothing for %d seconds while it loaded.",
                         r->leader.name, quiet);
                status = "failed";
                goto out;
            }
            usleep(1000 * 1000);
        }
        if (!ready) {
            snprintf(why, sizeof(why), "The run did not answer within %d hours.",
                     BENCH_LAUNCH_WAIT_S / 3600);
            status = "failed";
            goto out;
        }
        r->decode_leader = bench_decode_leader(&r->leader);
        pthread_mutex_lock(&g_bench.mu);
        snprintf(g_bench.run_id, sizeof(g_bench.run_id), "%s", r->run_id);
        pthread_mutex_unlock(&g_bench.mu);
        telemetry_started = pthread_create(&telemetry_tid, NULL, bench_telemetry_thread, r) == 0;
    }

    if (length_count) {
        bench_say("running", "Warming up");
        char dir[MAX_PATH_LEN], path[MAX_PATH_LEN];
        bench_data_dir(dir, sizeof(dir));
        buf corpus[BENCH_TEXTS] = {{0}};
        double per_char[BENCH_TEXTS], overhead[BENCH_TEXTS];
        for (int k = 0; k < BENCH_TEXTS && strcmp(status, "done") == 0; k++) {
            path_join(path, sizeof(path), dir, g_bench_texts[k].file);
            if (!read_file(path, &corpus[k]) || corpus[k].len < 8192) {
                snprintf(why, sizeof(why), "The %s prompt text is not in this build.", g_bench_texts[k].name);
                status = "failed";
                break;
            }
            const int small = bench_calibrate_one(r, &g_bench_texts[k], corpus[k].ptr, corpus[k].len, 1000,
                                                  why, sizeof(why));
            const int large = small >= 0
                ? bench_calibrate_one(r, &g_bench_texts[k], corpus[k].ptr, corpus[k].len, 5000, why, sizeof(why))
                : -1;
            if (small < 0 || large < 0) {
                if (!why[0]) snprintf(why, sizeof(why), "The warm-up request was not answered.");
                status = bench_cancelled() ? "stopped" : "failed";
                break;
            }
            per_char[k] = 0.25;
            overhead[k] = 0.0;
            if (large > small && small > 0) {
                per_char[k] = (double)(large - small) / 4000.0;
                overhead[k] = (double)small - per_char[k] * 1000.0;
                if (overhead[k] < 0) overhead[k] = 0;
            }
        }
        for (int i = 0; i < length_count && strcmp(status, "done") == 0; i++) {
            for (int t = 1; t <= repeats && strcmp(status, "done") == 0; t++) {
                for (int k = 0; k < BENCH_TEXTS; k++) {
                    if (bench_cancelled()) { status = "stopped"; break; }
                    buf row = {0};
                    bool ok_one = false;
                    if (crowd > 1) {
                        ok_one = bench_perf_crowd(r, &g_bench_texts[k], corpus[k].ptr, corpus[k].len, per_char[k],
                                                  overhead[k], lengths[i], gen, t, crowd, repeats, &row, why, sizeof(why));
                    } else {
                        if (repeats > 1)
                            bench_say("running", "%s prompt of %d tokens, run %d of %d", g_bench_texts[k].word,
                                      lengths[i], t, repeats);
                        else
                            bench_say("running", "%s prompt of %d tokens", g_bench_texts[k].word, lengths[i]);
                        ok_one = bench_perf_one(r, &g_bench_texts[k], corpus[k].ptr, corpus[k].len, per_char[k],
                                                overhead[k], lengths[i], gen, t, &row, why, sizeof(why));
                    }
                    if (!ok_one) {
                        buf_free(&row);
                        status = bench_cancelled() || bench_run_gone(r, why, sizeof(why))
                            ? "stopped" : "failed";
                        break;
                    }
                    bench_add_perf(row.ptr);
                    if (crowd <= 1) bench_count_done(1);
                    buf_free(&row);
                }
            }
        }
        for (int k = 0; k < BENCH_TEXTS; k++) buf_free(&corpus[k]);
        if (strcmp(status, "done") != 0) goto out;
    }

    for (int i = 0; i < set_count; i++) {
        const bench_set *set = NULL;
        for (int k = 0; k < known; k++)
            if (strcmp(sets[k].id, set_ids[i]) == 0) set = &sets[k];
        if (!set) continue;
        bench_say("running", "%s", set->label);
        buf summary = {0}, set_items = {0};
        const bool ok = strcmp(set->kind, "score") == 0
            ? bench_score_run(r, set, set_asked[i], &summary, &set_items, why, sizeof(why))
            : bench_set_run(r, set, set_asked[i], thinking, &summary, &set_items, why, sizeof(why));
        pthread_mutex_lock(&g_bench.mu);
        if (g_bench.intel.len) buf_putc_write(&g_bench.intel, ',');
        buf_puts(&g_bench.intel, summary.ptr ? summary.ptr : "{}");
        pthread_mutex_unlock(&g_bench.mu);
        if (!items_first) buf_putc_write(&items, ',');
        items_first = false;
        json_escape(&items, set->id);
        buf_putc_write(&items, ':');
        buf_puts(&items, set_items.ptr ? set_items.ptr : "[]");
        buf_free(&summary);
        buf_free(&set_items);
        if (!ok) {
            status = bench_cancelled() || bench_run_gone(r, why, sizeof(why)) ? "stopped" : "failed";
            break;
        }
    }

out:
    if (bench_cancelled()) why[0] = '\0';
    else if (r->stalled[0]) {
        snprintf(why, sizeof(why), "%s", r->stalled);
        status = "failed";
    }
    pthread_mutex_lock(&g_bench.mu);
    g_bench.closing = true;
    g_bench.telemetry_stop = true;
    pthread_cond_broadcast(&g_bench.telemetry_cv);
    pthread_mutex_unlock(&g_bench.mu);
    if (telemetry_started) pthread_join(telemetry_tid, NULL);
    bench_say("stopping", "Stopping %s", r->model);
    if (r->run_id[0]) bench_snapshot(r, &machines, true);
    if (r->launched) bench_stop_run(r);
    bench_finish(r, status, why, tests.ptr, machines.ptr, items.ptr);
    pthread_mutex_lock(&g_bench.mu);
    g_bench.active = false;
    g_bench.cancel = false;
    g_bench.closing = false;
    snprintf(g_bench.state, sizeof(g_bench.state), "%s", status);
    g_bench.step[0] = '\0';
    snprintf(g_bench.error, sizeof(g_bench.error), "%s", why);
    pthread_mutex_unlock(&g_bench.mu);
    if (strcmp(status, "done") == 0 && !why[0]) share_auto(r->id);
    buf_free(&machines);
    buf_free(&items);
    buf_free(&tests);
    free(perf_raw);
    free(intel_raw);
    free(r->body);
    free(r);
    return NULL;
}

static bool bench_machine_read(const char *raw, bench_machine *m) {
    memset(m, 0, sizeof(*m));
    if (!raw) return false;
    char port[16] = "";
    json_field(raw, "nodeId", m->node, sizeof(m->node));
    json_field(raw, "name", m->name, sizeof(m->name));
    json_field(raw, "host", m->host, sizeof(m->host));
    json_field(raw, "port", port, sizeof(port));
    m->port = atoi(port);
    m->self = json_bool(raw, "self") == 1 || strcmp(m->node, g_node.node_id) == 0;
    if (!m->name[0]) snprintf(m->name, sizeof(m->name), "%s", m->self ? "this machine" : m->host);
    return m->self || (m->host[0] && m->port > 0);
}

static bool bench_machine_held(const bench_machine *m, char *by, size_t by_cap) {
    if (m->self) return load_hold_until(by, by_cap) != 0;
    char ip[64] = "";
    if (!peer_ip(m->host, m->port, ip, sizeof(ip))) snprintf(ip, sizeof(ip), "%s", m->host);
    buf reply = {0};
    bool held = false;
    if (bench_http_ex("GET", ip, m->port, "/supervisor", NULL, &reply, 3, false, NULL, NULL) == 200) {
        jv *answer = jv_parse(reply.ptr);
        if (jv_num(jv_get(answer, "loadHeldUntil"), 0) > 0) {
            held = true;
            snprintf(by, by_cap, "%s", jv_s(jv_get(answer, "loadHeldBy")));
        }
        jv_free(answer);
    }
    buf_free(&reply);
    return held;
}

#define BENCH_MIN_CTX 4096
#define BENCH_THINKING_CTX (16384 + 2048)

static int bench_context_needed(const char *perf) {
    if (!perf || strcmp(perf, "null") == 0) return 0;
    char *raw = json_top_raw(perf, "promptLengths");
    int lengths[BENCH_LENGTHS_MAX];
    const int count = bench_ints(raw, lengths, BENCH_LENGTHS_MAX);
    free(raw);
    int longest = 0;
    for (int i = 0; i < count; i++) if (lengths[i] > longest) longest = lengths[i];
    if (!longest) return 0;
    char text[16] = "";
    json_field(perf, "generationTokens", text, sizeof(text));
    const int gen = atoi(text) > 0 ? atoi(text) : BENCH_DEFAULT_GENERATION;
    if (longest > INT_MAX - gen - 1) return INT_MAX;
    return longest + gen + 1;
}

static void bench_intel_context_needed(const char *intel, int *score_hard_out, int *intel_want_out) {
    *score_hard_out = 0;
    *intel_want_out = 0;
    if (!intel || strcmp(intel, "null") == 0) return;
    char *raw = json_top_raw(intel, "sets");
    char set_ids[BENCH_SETS_MAX][32];
    int set_asked[BENCH_SETS_MAX];
    const int set_count = bench_key_ints(raw, set_ids, set_asked, BENCH_SETS_MAX);
    free(raw);
    if (set_count <= 0) return;
    const bool thinking = json_bool(intel, "thinking") == 1;
    bench_set sets[BENCH_SETS_MAX];
    const int known = bench_sets_read(sets, BENCH_SETS_MAX);
    for (int i = 0; i < set_count; i++) {
        (void)set_asked[i];
        const bench_set *set = NULL;
        for (int k = 0; k < known; k++) {
            if (strcmp(sets[k].id, set_ids[i]) == 0) { set = &sets[k]; break; }
        }
        if (!set) continue;
        if (strcmp(set->kind, "score") == 0) {
            if (set->context > 0) {
                if (set->context > *score_hard_out) *score_hard_out = set->context;
                const int padded = set->context > INT_MAX - 512 ? INT_MAX : set->context + 512;
                if (padded > *intel_want_out) *intel_want_out = padded;
            } else if (BENCH_MIN_CTX > *intel_want_out) {
                *intel_want_out = BENCH_MIN_CTX;
            }
        } else {
            const int one = thinking ? BENCH_THINKING_CTX : BENCH_MIN_CTX;
            if (one > *intel_want_out) *intel_want_out = one;
        }
    }
}

static int bench_start(const char *body, buf *reply, char *why, size_t why_cap, char *code, size_t code_cap) {
    bench_run *r = calloc(1, sizeof(*r));
    if (!r) { snprintf(why, why_cap, "This machine could not start the benchmark: out of memory."); return 500; }
    json_field(body, "modelId", r->model, sizeof(r->model));
    json_field(body, "strategy", r->strategy, sizeof(r->strategy));
    json_field(body, "blend", r->blend, sizeof(r->blend));
    if (!r->strategy[0]) snprintf(r->strategy, sizeof(r->strategy), "single");
    if (strcmp(r->blend, "null") == 0) r->blend[0] = '\0';
    char *leader = json_top_raw(body, "leader");
    const bool have_leader = bench_machine_read(leader, &r->leader);
    free(leader);
    char *list = json_top_raw(body, "machines");
    const char *m_end = NULL;
    for (const char *o = bench_next_object(list ? list + 1 : NULL, &m_end);
         o && r->machine_count < BENCH_MACHINES_MAX; o = bench_next_object(m_end, &m_end)) {
        char *one = strndup(o, (size_t)(m_end - o));
        if (one && bench_machine_read(one, &r->machines[r->machine_count])) r->machine_count++;
        free(one);
    }
    free(list);
    char *perf = json_top_raw(body, "performance");
    char *intel = json_top_raw(body, "intelligence");
    const bool tests = (perf && strcmp(perf, "null") != 0) || (intel && strcmp(intel, "null") != 0);
    const int perf_need = bench_context_needed(perf);
    int score_hard = 0, intel_want = 0;
    bench_intel_context_needed(intel, &score_hard, &intel_want);
    char at_once[16] = "", fit[16] = "";
    if (perf && strcmp(perf, "null") != 0) json_field(perf, "atOnce", at_once, sizeof(at_once));
    char *launch_raw = json_top_raw(body, "launch");
    if (launch_raw) json_top_field(launch_raw, "sessionsFit", fit, sizeof(fit));
    free(launch_raw);
    free(perf);
    const int crowd = atoi(at_once) > BENCH_AT_ONCE_MAX ? BENCH_AT_ONCE_MAX : atoi(at_once);
    if (perf_need > 0 && crowd > 1 && atoi(fit) > 0 && atoi(fit) < crowd) {
        snprintf(why, why_cap, "%d concurrent requests need %d batched sessions, and the plan fits %d.",
                 crowd, crowd, atoi(fit));
        free(intel);
        free(r);
        return 400;
    }
    free(intel);
    if (!r->model[0] || !have_leader || !r->machine_count || !tests) {
        snprintf(why, why_cap, !r->model[0] ? "No model given." : !have_leader
                 ? "No machine to run it." : !r->machine_count ? "No machines given."
                 : "No tests chosen.");
        free(r);
        return 400;
    }
    const int hard_need = perf_need > score_hard ? perf_need : score_hard;
    const int want_need = hard_need > intel_want ? hard_need : intel_want;
    if (want_need > 0 && !r->blend[0]) {
        registry reg;
        registry_load(&reg, g_cfg.registry);
        const reg_entry *e = registry_get(&reg, r->model);
        gguf_header g = {0};
        if (e && registry_value(e, "model")[0]) {
            char file[MAX_PATH_LEN];
            entry_file_path(registry_value(e, "model"), file, sizeof(file));
            gguf_read(file, &g);
        }
        const int trained = g.readable ? (int)g.context_length : 0;
        registry_free(&reg);
        if (trained > 0 && perf_need > trained) {
            snprintf(why, why_cap, "Its longest prompt and its answer need %d tokens of context, but %s was "
                     "trained for %d.", perf_need, r->model, trained);
            free(r);
            return 400;
        }
        if (trained > 0 && score_hard > trained) {
            snprintf(why, why_cap, "Its chosen benchmark sets need %d tokens of context, but %s was "
                     "trained for %d.", score_hard, r->model, trained);
            free(r);
            return 400;
        }
        int launch_ctx = want_need > BENCH_MIN_CTX ? want_need : BENCH_MIN_CTX;
        if (trained > 0 && launch_ctx > trained) launch_ctx = trained;
        r->ctx_need = hard_need;
        r->ctx_launch = launch_ctx;
    }
    char holder[128] = "";
    json_field(body, "holder", holder, sizeof(holder));
    for (int i = 0; i < r->machine_count; i++) {
        char by[128] = "";
        if (bench_machine_held(&r->machines[i], by, sizeof(by)) && (!holder[0] || strcmp(holder, by) != 0)) {
            snprintf(why, why_cap, "%s is held by %s. A benchmark can run there only from that job.",
                     r->machines[i].name, by[0] ? by : "a queue job");
            snprintf(code, code_cap, "bench_held");
            free(r);
            return 409;
        }
    }
    pthread_mutex_lock(&g_bench.mu);
    const bool bench_already = g_bench.active;
    pthread_mutex_unlock(&g_bench.mu);
    if (bench_already) {
        snprintf(why, why_cap, "A benchmark is already running on this machine.");
        free(r);
        return 409;
    }
    if (!machine_is_idle()) {
        bool self_in = false;
        for (int i = 0; i < r->machine_count; i++) if (r->machines[i].self) self_in = true;
        pthread_mutex_lock(&g_instance_mu);
        const bool loaded = g_instance.state != RUN_OFF && g_instance.state != RUN_FAILED;
        pthread_mutex_unlock(&g_instance_mu);
        if (self_in || !loaded) {
            snprintf(why, why_cap, loaded ? "This machine is running a model."
                     : "This machine is busy with a download or an update.");
            free(r);
            return 409;
        }
    }
    for (int i = 0; i < r->machine_count; i++) {
        const bench_machine *m = &r->machines[i];
        if (m->self) continue;
        char state[16] = "", run[48] = "";
        if (!bench_instance(m, state, sizeof(state), run, sizeof(run), NULL, 0, NULL, 0)) {
            snprintf(why, why_cap, "%s is not answering.", m->name);
            free(r);
            return 409;
        }
        const run_state theirs = run_state_from_name(state);
        if (theirs != RUN_OFF && theirs != RUN_FAILED) {
            snprintf(why, why_cap, "%s is running a model.", m->name);
            free(r);
            return 409;
        }
    }
    const bool occupancy __attribute__((cleanup(engine_activity_end))) = engine_activity_begin();
    if (!occupancy) {
        snprintf(why, why_cap, "A private engine has reserved this machine.");
        free(r);
        return 409;
    }
    pthread_mutex_lock(&g_bench.mu);
    if (g_bench.active) {
        pthread_mutex_unlock(&g_bench.mu);
        snprintf(why, why_cap, "A benchmark is already running on this machine.");
        free(r);
        return 409;
    }
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tm);
    snprintf(r->id, sizeof(r->id), "%s-%04x", stamp, arc4random() & 0xffff);
    r->started_at = now_sec();
    r->body = strdup(body);
    if (!r->body) {
        pthread_mutex_unlock(&g_bench.mu);
        snprintf(why, why_cap, "This machine could not start the benchmark: out of memory.");
        free(r);
        return 500;
    }
    if (r->leader.self) {
        snprintf(r->leader_ip, sizeof(r->leader_ip), "%s", bench_self_ip());
        r->leader_port = g_cfg.port;
    } else {
        if (!peer_ip(r->leader.host, r->leader.port, r->leader_ip, sizeof(r->leader_ip)))
            snprintf(r->leader_ip, sizeof(r->leader_ip), "%s", r->leader.host);
        r->leader_port = r->leader.port;
    }
    g_bench.active = true;
    g_bench.cancel = false;
    g_bench.closing = false;
    g_bench.telemetry_stop = false;
    g_bench.telemetry_count = r->machine_count;
    for (int i = 0; i < r->machine_count; i++) {
        memset(&g_bench.telemetry[i], 0, sizeof(g_bench.telemetry[i]));
        snprintf(g_bench.telemetry[i].node, sizeof(g_bench.telemetry[i].node), "%s", r->machines[i].node);
        snprintf(g_bench.telemetry[i].name, sizeof(g_bench.telemetry[i].name), "%s", r->machines[i].name);
    }
    snprintf(g_bench.id, sizeof(g_bench.id), "%s", r->id);
    snprintf(g_bench.state, sizeof(g_bench.state), "starting");
    g_bench.step[0] = '\0';
    g_bench.error[0] = '\0';
    g_bench.run_id[0] = '\0';
    g_bench.done = g_bench.total = 0;
    g_bench.started_at = r->started_at;
    snprintf(g_bench.model_id, sizeof(g_bench.model_id), "%s", r->model);
    snprintf(g_bench.strategy, sizeof(g_bench.strategy), "%s", r->strategy);
    snprintf(g_bench.leader_name, sizeof(g_bench.leader_name), "%s", r->leader.name);
    buf_clear(&g_bench.perf);
    buf_clear(&g_bench.crowd);
    buf_clear(&g_bench.intel);
    buf_clear(&g_bench.machine_names);
    buf_clear(&g_bench.machine_ids);
    buf_clear(&g_bench.answers);
    buf_clear(&g_bench.tests);
    g_bench.cur_set[0] = '\0';
    g_bench.cur_marks[0] = '\0';
    {
        char *perf_raw = json_top_raw(body, "performance");
        char *intel_raw = json_top_raw(body, "intelligence");
        buf_puts(&g_bench.tests, "{\"performance\":");
        bench_perf_with_texts(&g_bench.tests, perf_raw);
        buf_printf(&g_bench.tests, ",\"intelligence\":%s}", intel_raw ? intel_raw : "null");
        free(perf_raw);
        free(intel_raw);
    }
    for (int i = 0; i < r->machine_count; i++) {
        if (i) {
            buf_putc_write(&g_bench.machine_names, ',');
            buf_putc_write(&g_bench.machine_ids, ',');
        }
        json_escape(&g_bench.machine_names, r->machines[i].name);
        json_escape(&g_bench.machine_ids, r->machines[i].node);
    }
    pthread_t t;
    if (pthread_create(&t, NULL, bench_thread, r) != 0) {
        g_bench.active = false;
        pthread_mutex_unlock(&g_bench.mu);
        free(r->body);
        free(r);
        snprintf(why, why_cap, "This machine could not start the benchmark.");
        return 500;
    }
    pthread_detach(t);
    log_line("benchmark %s: starting %s on %d machine%s (leader: %s)", g_bench.id, r->model,
             r->machine_count, r->machine_count == 1 ? "" : "s", r->leader.name);
    buf_puts(reply, "{\"id\":");
    json_escape(reply, g_bench.id);
    buf_puts(reply, "}");
    pthread_mutex_unlock(&g_bench.mu);
    return 202;
}

bool bench_id_ok(const char *id) {
    if (!id || !id[0] || strlen(id) > 40) return false;
    for (const char *p = id; *p; p++)
        if (!isalnum((unsigned char)*p) && *p != '-') return false;
    return true;
}

void bench_record_builds(const char *record, buf *out) {
    buf_puts(out, "[");
    char *list = json_top_raw(record, "machines");
    char seen[EXPECTED_WORKERS_MAX + 1][128];
    int n = 0;
    const char *p = list && list[0] == '[' ? list + 1 : NULL;
    while (p && n < EXPECTED_WORKERS_MAX + 1) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p != '{') break;
        const char *end = json_value_end(p);
        if (!end) break;
        char *item = strndup(p, (size_t)(end - p));
        char *build = item ? json_top_raw(item, "build") : NULL;
        char git[128] = "";
        if (build) json_field(build, "git", git, sizeof(git));
        free(build);
        free(item);
        bool known = !git[0];
        for (int k = 0; !known && k < n; k++) known = strcmp(seen[k], git) == 0;
        if (!known) {
            if (n) buf_putc_write(out, ',');
            json_escape(out, git);
            snprintf(seen[n++], sizeof(seen[0]), "%s", git);
        }
        p = end;
    }
    free(list);
    buf_puts(out, "]");
}

void bench_record_link(const char *record, char *out, size_t cap) {
    if (out && cap) out[0] = '\0';
    char *list = json_top_raw(record, "machines");
    char ids[EXPECTED_WORKERS_MAX + 1][64], names[EXPECTED_WORKERS_MAX + 1][128];
    int nm = 0;
    char words[12][256];
    int wc = 0;
    char conn_words[12][256];
    int cwc = 0;
    const char *p = list && list[0] == '[' ? list + 1 : NULL;
    while (p && nm < EXPECTED_WORKERS_MAX + 1) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p != '{') break;
        const char *end = json_value_end(p);
        if (!end) break;
        char *item = strndup(p, (size_t)(end - p));
        if (item) {
            json_field(item, "nodeId", ids[nm], sizeof(ids[0]));
            json_field(item, "name", names[nm], sizeof(names[0]));
            nm++;
        }
        free(item);
        p = end;
    }
    p = list && list[0] == '[' ? list + 1 : NULL;
    while (p) {
        while (isspace((unsigned char)*p) || *p == ',') p++;
        if (*p != '{') break;
        const char *end = json_value_end(p);
        if (!end) break;
        char *item = strndup(p, (size_t)(end - p));
        char *tp = item ? json_top_raw(item, "tp") : NULL;
        if (tp && tp[0] && strcmp(tp, "null") != 0) {
            char transport[32] = "", layer[64] = "", gbps[32] = "";
            json_field(tp, "transport", transport, sizeof(transport));
            json_field(tp, "linkLayer", layer, sizeof(layer));
            json_field(tp, "linkGbps", gbps, sizeof(gbps));
            char *cables = json_top_raw(tp, "cables");
            char *unused = json_top_raw(tp, "cablesUnused");
            int on = 0, left = 0, found = 0;
            for (const char *c = cables && cables[0] == '[' ? cables + 1 : NULL; c;) {
                while (isspace((unsigned char)*c) || *c == ',') c++;
                if (*c != '{') break;
                const char *cend = json_value_end(c);
                if (!cend) break;
                on++;
                c = cend;
            }
            for (const char *c = unused && unused[0] == '[' ? unused + 1 : NULL; c;) {
                while (isspace((unsigned char)*c) || *c == ',') c++;
                if (*c != '{') break;
                const char *cend = json_value_end(c);
                if (!cend) break;
                char *one = strndup(c, (size_t)(cend - c));
                if (one) {
                    char cable[64] = "";
                    json_field(one, "cable", cable, sizeof(cable));
                    if (cable[0] && strcmp(cable, "null") != 0) left++;
                    char f[32] = "";
                    json_field(one, "found", f, sizeof(f));
                    if (f[0] && strcmp(f, "null") != 0) {
                        const int v = atoi(f);
                        if (v > found) found = v;
                    }
                }
                free(one);
                c = cend;
            }
            const int total = on + left > found ? on + left : found;
            char rate[48] = "";
            if (gbps[0] && strcmp(gbps, "null") != 0 && atof(gbps) > 0)
                snprintf(rate, sizeof(rate), "%.0f Gb/s%s", atof(gbps), on > 1 ? " each" : "");
            char word[256] = "";
            if (on > 1)
                snprintf(word, sizeof(word), "%s%s%d × %s%s%s%s",
                         transport, transport[0] ? " · " : "", on,
                         layer[0] ? layer : "cables", rate[0] ? " · " : "", rate,
                         total > on ? " · some cables idle" : "");
            else if (on == 1)
                snprintf(word, sizeof(word), "%s%s%s%s%s",
                         transport, transport[0] ? " · " : "", layer,
                         layer[0] ? " · " : "", rate);
            if (word[0] && wc < 12) {
                bool known = false;
                for (int k = 0; !known && k < wc; k++) known = strcmp(words[k], word) == 0;
                if (!known) snprintf(words[wc++], sizeof(words[0]), "%s", word);
            }
        }
        free(tp);
        char *conn = item ? json_top_raw(item, "connections") : NULL;
        if (conn && conn[0] && strcmp(conn, "null") != 0 && strcmp(conn, "{}") != 0) {
            for (const char *inner = conn + 1; inner && *inner;) {
                while (isspace((unsigned char)*inner) || *inner == ',') inner++;
                if (*inner != '"') break;
                const char *key0 = strchr(inner + 1, '"');
                if (!key0) break;
                char from_id[64];
                snprintf(from_id, sizeof(from_id), "%.*s", (int)(key0 - inner - 1), inner + 1);
                const char *from_name = from_id;
                for (int k = 0; k < nm; k++)
                    if (strcmp(ids[k], from_id) == 0 && names[k][0]) { from_name = names[k]; break; }
                inner = key0 + 1;
                while (isspace((unsigned char)*inner)) inner++;
                if (*inner != ':') break;
                inner++;
                while (isspace((unsigned char)*inner)) inner++;
                if (*inner != '{') break;
                const char *iend = json_value_end(inner);
                if (!iend) break;
                for (const char *q = inner + 1; q && *q && q < iend;) {
                    while (q < iend && (isspace((unsigned char)*q) || *q == ',')) q++;
                    if (q >= iend || *q != '"') break;
                    const char *kend = strchr(q + 1, '"');
                    if (!kend || kend >= iend) break;
                    char peer_id[64];
                    snprintf(peer_id, sizeof(peer_id), "%.*s", (int)(kend - q - 1), q + 1);
                    q = kend + 1;
                    while (q < iend && (isspace((unsigned char)*q) || *q == ':')) q++;
                    if (q >= iend || *q != '[') break;
                    const char *aend = json_value_end(q);
                    if (!aend) break;
                    char *paths = strndup(q, (size_t)(aend - q));
                    char *first = NULL;
                    const char *f0 = paths && paths[0] == '[' ? paths + 1 : NULL;
                    while (f0) {
                        while (isspace((unsigned char)*f0) || *f0 == ',') f0++;
                        if (*f0 != '{') break;
                        const char *fend = json_value_end(f0);
                        if (!fend) break;
                        first = strndup(f0, (size_t)(fend - f0));
                        break;
                    }
                    if (first) {
                        char transport2[32] = "", port2[64] = "", via2[64] = "";
                        json_field(first, "transport", transport2, sizeof(transport2));
                        json_field(first, "port", port2, sizeof(port2));
                        json_field(first, "via", via2, sizeof(via2));
                        const char *way = port2[0] ? port2 : via2;
                        const char *peer_name = peer_id;
                        for (int k = 0; k < nm; k++)
                            if (strcmp(ids[k], peer_id) == 0 && names[k][0]) { peer_name = names[k]; break; }
                        char detail[160] = "";
                        if (transport2[0] && way[0])
                            snprintf(detail, sizeof(detail), "%s · %s", transport2, way);
                        else if (transport2[0])
                            snprintf(detail, sizeof(detail), "%s", transport2);
                        else if (way[0])
                            snprintf(detail, sizeof(detail), "%s", way);
                        char word[256] = "";
                        if (detail[0]) {
                            if (nm <= 2)
                                snprintf(word, sizeof(word), "%s", detail);
                            else
                                snprintf(word, sizeof(word), "%s \xe2\x86\x92 %s · %s",
                                         from_name, peer_name, detail);
                        }
                        bool known = !word[0];
                        for (int k = 0; !known && k < cwc; k++) known = strcmp(conn_words[k], word) == 0;
                        if (!known && cwc < 12) snprintf(conn_words[cwc++], sizeof(conn_words[0]), "%s", word);
                        free(first);
                    }
                    free(paths);
                    q = aend;
                }
                inner = iend;
            }
        }
        free(conn);
        free(item);
        p = end;
    }
    free(list);
    if (!wc) {
        for (int k = 0; k < cwc && wc < 12; k++)
            snprintf(words[wc++], sizeof(words[0]), "%s", conn_words[k]);
    }
    size_t at = 0;
    for (int k = 0; k < wc && at + 1 < cap; k++) {
        if (k && at + 2 < cap) { out[at++] = ';'; out[at++] = ' '; }
        snprintf(out + at, cap - at, "%s", words[k]);
        at += strlen(out + at);
    }
}

static bool bench_forward_machine(jb *out, const jv *machine, const char *target,
                                  const char *origin) {
    const char *id = jv_s(jv_get(machine, "nodeId"));
    if (!id[0]) return false;
    jb_puts(out, "{\"nodeId\":");
    jb_str(out, id);
    jb_puts(out, ",\"name\":");
    jb_str(out, jv_s(jv_get(machine, "name")));
    if (strcmp(id, target) == 0) jb_puts(out, ",\"self\":true");
    else if (strcmp(id, g_node.node_id) == 0) {
        if (!origin[0]) return false;
        jb_puts(out, ",\"host\":");
        jb_str(out, origin);
        jb_printf(out, ",\"port\":%d", g_cfg.port);
    } else {
        jb_puts(out, ",\"host\":");
        jb_value(out, jv_get(machine, "host"));
        jb_puts(out, ",\"port\":");
        jb_value(out, jv_get(machine, "port"));
    }
    jb_putc(out, '}');
    return !out->failed;
}

static bool bench_forward_body(jb *out, const char *body, const char *target,
                               const char *host, int port) {
    jv *request = jv_parse(body);
    const jv *leader = jv_get(request, "leader");
    const jv *machines = jv_get(request, "machines");
    const jv *launch = jv_get(request, "launch");
    if (!jv_is_obj(request) || strcmp(jv_s(jv_get(leader, "nodeId")), target) != 0
        || !jv_is_arr(machines) || !jv_is_obj(launch)) {
        jv_free(request);
        return false;
    }
    char origin[128] = "";
    if (!local_peer_name(origin, sizeof(origin))) local_addr_for(host, port, origin, sizeof(origin));
    jb_putc(out, '{');
    for (int i = 0; i < jv_len(request); i++) {
        if (i) jb_putc(out, ',');
        const char *key = request->keys[i];
        jb_str(out, key);
        jb_putc(out, ':');
        const jv *value = &request->kids[i];
        if (strcmp(key, "leader") == 0) {
            if (!bench_forward_machine(out, leader, target, origin)) {
                out->failed = true;
                break;
            }
        } else if (strcmp(key, "machines") == 0) {
            jb_putc(out, '[');
            for (int k = 0; k < jv_len(machines); k++) {
                if (k) jb_putc(out, ',');
                if (!bench_forward_machine(out, jv_at(machines, k), target, origin)) {
                    out->failed = true;
                    break;
                }
            }
            jb_putc(out, ']');
        } else if (strcmp(key, "launch") == 0) {
            jb original = {0};
            jb_value(&original, launch);
            buf resolved = {0};
            if (!original.failed) body_with_self_worker(&resolved, original.p, host, port);
            if (original.failed || !resolved.ptr) out->failed = true;
            else jb_puts(out, resolved.ptr);
            jb_free(&original);
            buf_free(&resolved);
        } else jb_value(out, value);
    }
    jb_putc(out, '}');
    jv_free(request);
    return !out->failed;
}

static bool bench_result_action(const char *path, const char *tail, char *id, size_t cap) {
    static const char head[] = "/bench/results/";
    const size_t n = strlen(path), h = sizeof(head) - 1, t = strlen(tail);
    if (n <= h + t || strncmp(path, head, h) != 0 || strcmp(path + n - t, tail) != 0) return false;
    const size_t len = n - h - t;
    if (len >= cap) {
        id[0] = '\0';
        return true;
    }
    memcpy(id, path + h, len);
    id[len] = '\0';
    return true;
}

void bench_route(int fd, const char *method, const char *path, const char *query,
                        const char *body) {
    char node[64] = "";
    query_value(query, "node", node, sizeof(node));
    const bool start = strcmp(method, "POST") == 0 && strcmp(path, "/bench") == 0;
    char export_id[48];
    const bool export = bench_result_action(path, "/export", export_id, sizeof(export_id));
    const bool share = !export && bench_result_action(path, "/share", export_id, sizeof(export_id));
    const bool post = strcmp(method, "POST") == 0;
    const bool export_post = (export || share) && post;
    if (node[0] && strcmp(node, g_node.node_id) != 0 && (start || export_post || strcmp(method, "GET") == 0)) {
        if ((start || (share && post)) && !g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            return;
        }
        char host[256] = "";
        int port = 0;
        if (!peer_member_endpoint(node, host, sizeof(host), &port)) {
            respond_error(fd, 404, "unknown_machine", "No machine in this cluster answers to that id.");
            return;
        }
        jb forwarded = {0};
        if (start && !bench_forward_body(&forwarded, body, node, host, port)) {
            jb_free(&forwarded);
            respond_error(fd, 400, "benchmark_leader", "The benchmark must name its leader and machines.");
            return;
        }
        buf reply = {0};
        const int status = bench_http_ex(method, host, port, path, export_post ? body : forwarded.p, &reply,
                                         start ? 30 : share ? 60 : 10, false, NULL, NULL);
        jb_free(&forwarded);
        if (status == 0) respond_error(fd, 502, "no_answer", "That machine did not answer.");
        else {
            if (start && status == 202) peers_wake_probe();
            respond(fd, status, "application/json", reply.ptr ? reply.ptr : "", reply.len);
        }
        buf_free(&reply);
        return;
    }
    if (strcmp(path, "/bench") == 0) {
        if (strcmp(method, "POST") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
                return;
            }
            buf reply = {0};
            char why[512] = "";
            char code[32] = "";
            const int status = bench_start(body, &reply, why, sizeof(why), code, sizeof(code));
            if (status == 202) respond_json(fd, 202, &reply);
            else respond_error(fd, status, code[0] ? code : "benchmark_refused", why);
            buf_free(&reply);
        } else if (strcmp(method, "DELETE") == 0) {
            if (!g_cfg.allow_control) {
                respond_error(fd, 403, "read_only", "This Jucee is read-only.");
                return;
            }
            pthread_mutex_lock(&g_bench.mu);
            if (g_bench.active) {
                g_bench.cancel = true;
                pthread_cond_broadcast(&g_bench.telemetry_cv);
                snprintf(g_bench.step, sizeof(g_bench.step), "Stopping");
                for (int i = 0; i < g_bench.sock_count && !g_bench.closing; i++) shutdown(g_bench.socks[i], SHUT_RDWR);
            }
            buf b = {0};
            bench_status_locked(&b);
            pthread_mutex_unlock(&g_bench.mu);
            respond_json(fd, 200, &b);
            buf_free(&b);
        } else {
            buf b = {0};
            pthread_mutex_lock(&g_bench.mu);
            bench_status_locked(&b);
            pthread_mutex_unlock(&g_bench.mu);
            respond_json(fd, 200, &b);
            buf_free(&b);
        }
        return;
    }
    if (strcmp(path, "/bench/sets") == 0) {
        buf b = {0};
        payload_bench_sets(&b);
        respond_json(fd, 200, &b);
        buf_free(&b);
        return;
    }
    if (strcmp(path, "/bench/results") == 0) {
        buf b = {0};
        char all[8] = "";
        query_value(query, "all", all, sizeof(all));
        payload_bench_results(&b, strcmp(all, "1") == 0, BENCH_RESULTS_LISTED);
        respond_json(fd, 200, &b);
        buf_free(&b);
        return;
    }
    if (export || share) {
        if (!bench_id_ok(export_id)) respond_error(fd, 404, "not_found", "No such benchmark.");
        else if (export) share_export(fd, method, export_id, body);
        else share_send(fd, method, export_id, body);
        return;
    }
    const char *id = path + strlen("/bench/results/");
    if (strncmp(path, "/bench/results/", 15) != 0 || !bench_id_ok(id)) {
        respond_error(fd, 404, "not_found", "No such benchmark.");
        return;
    }
    char dir[MAX_PATH_LEN], file[64], full[MAX_PATH_LEN];
    bench_results_dir(dir, sizeof(dir));
    snprintf(file, sizeof(file), "%s.json", id);
    path_join(full, sizeof(full), dir, file);
    if (strcmp(method, "DELETE") == 0) {
        if (!g_cfg.allow_control) {
            respond_error(fd, 403, "read_only", "This Jucee is read-only.");
            return;
        }
        if (unlink(full) != 0) {
            respond_error(fd, 404, "not_found", "No such benchmark.");
            return;
        }
        share_forget(id);
        log_line("benchmark %s: removed", id);
        buf b = {0};
        buf_puts(&b, "{\"removed\":");
        json_escape(&b, id);
        buf_puts(&b, "}");
        respond_json(fd, 200, &b);
        buf_free(&b);
        return;
    }
    buf text = {0};
    if (!read_file(full, &text) || !text.ptr) {
        buf_free(&text);
        respond_error(fd, 404, "not_found", "No such benchmark.");
        return;
    }
    respond(fd, 200, "application/json", text.ptr, text.len);
    buf_free(&text);
}
