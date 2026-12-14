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

#include "plan.h"

#include "console.h"

#include "launch.h"

#include "status.h"

#include "supervisor.h"

#include "tensor.h"

#include "util.h"

__thread plan_reads * t_plan_reads;

#define PLAN_STATE_BODY (4 * 1024 * 1024)

static void plan_reads_free(plan_reads *r);
static void plan_world_state(buf *b);
static void plan_world_json(buf *b, bool with_bench);
static void plan_local_world_json(buf *b);
char *plan_for(const char *body, bool *bad);
void answer_plan(int fd, const char *body);
void answer_setup_pick(int fd, const char *method, const char *body);
bool plan_runs(const jv *a);
void plan_why(const jv *a, char *out, size_t cap);

static void plan_reads_free(plan_reads *r) {
    jv_free(r->bench);
    for (int i = 0; i < r->peers; i++) free(r->peer_body[i]);
}

static void plan_world_state(buf *b) {
    int port;
    run_state state = RUN_OFF;
    pthread_mutex_lock(&g_instance_mu);
    port = g_instance.port;
    state = g_instance.state;
    pthread_mutex_unlock(&g_instance_mu);
    if (!run_state_up(state)) { buf_puts(b, "null"); return; }
    char *body = malloc(PLAN_STATE_BODY);
    if (body && port > 0 && http_get_within("127.0.0.1", port, "/state", body, PLAN_STATE_BODY, 2000)
        && json_object_whole(body)) {
        buf_puts(b, body);
    } else {
        payload_state_fallback(b);
    }
    free(body);
}

static void plan_world_json(buf *b, bool with_bench) {
    buf_puts(b, "{\"sup\":");
    payload_supervisor(b);
    buf_puts(b, ",\"peers\":");
    payload_peers(b);
    buf_puts(b, ",\"registry\":");
    payload_models(b);
    buf_puts(b, ",\"scan\":");
    payload_scan(b);
    buf_puts(b, ",\"catalog\":");
    payload_catalog(b);
    buf_puts(b, ",\"state\":");
    plan_world_state(b);
    if (with_bench) {
        buf r = {0};
        payload_bench_results(&r, true, 0);
        char *list = r.ptr ? json_top_raw(r.ptr, "results") : NULL;
        buf_puts(b, ",\"benchResults\":");
        buf_puts(b, list && list[0] == '[' ? list : "[]");
        free(list);
        buf_free(&r);
    }
    buf_puts(b, "}");
}

static void plan_local_world_json(buf *b) {
    buf_puts(b, "{\"sup\":");
    payload_supervisor(b);
    buf_puts(b, ",\"peers\":{\"peers\":[]},\"registry\":");
    payload_models(b);
    buf_puts(b, ",\"scan\":");
    payload_scan(b);
    buf_puts(b, ",\"catalog\":{},\"state\":null}");
}

bool plan_launch_stage_budget(const char *model_id, const char *layers, const char *role,
                              double ctx, bool streamed, planner_launch_budget *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!model_id || !model_id[0] || streamed) return false;
    buf w = {0};
    plan_local_world_json(&w);
    jv *world = jv_parse(w.ptr ? w.ptr : "");
    buf_free(&w);
    if (!world) return false;
    const bool ok = planner_launch_stage_budget(world, model_id, layers, role, ctx, streamed, out);
    jv_free(world);
    return ok;
}

bool plan_launch_memory_guard(const char *model_id, const char *layers, const char *role,
                              double ctx, double ceiling_bytes, double live_free_bytes,
                              bool aggressive, double wired_bytes, planner_launch_guard *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!model_id || !model_id[0]) return false;
    buf w = {0};
    plan_local_world_json(&w);
    jv *world = jv_parse(w.ptr ? w.ptr : "");
    buf_free(&w);
    if (!world) return false;
    const bool refused = planner_launch_memory_guard(world, model_id, layers, role, ctx, ceiling_bytes,
                                                     live_free_bytes, aggressive, wired_bytes, out);
    jv_free(world);
    return refused;
}

static void plan_refused_world_json(buf *b, double room_bytes) {
    const uint64_t phys = memory_physical_now();
    const uint64_t room = room_bytes > 0.0 ? (uint64_t)room_bytes : 0;
    const uint64_t ws = metal_working_set_bytes();
    const uint64_t eff_ws = room && (!ws || room < ws) ? room : ws;
    buf_puts(b, "{\"sup\":{\"role\":\"supervisor\",\"nodeId\":");
    json_escape(b, g_node.node_id);
    buf_puts(b, ",\"node\":{\"friendlyName\":");
    json_escape(b, g_node.friendly_name);
    buf_printf(b, "},\"host\":{\"memoryPhysicalBytes\":%llu,\"memoryUsableBytes\":%llu,"
                  "\"memoryAvailableBytes\":%llu,\"gpuBudgetBytes\":%llu,\"workingSetBytes\":%llu,"
                  "\"memoryCeilingBytes\":%llu,\"memoryGuard\":\"%s\"}},\"peers\":{\"peers\":[]},\"registry\":",
               (unsigned long long)(phys ? phys : room),
               (unsigned long long)(phys ? phys : room),
               (unsigned long long)room,
               (unsigned long long)room,
               (unsigned long long)(eff_ws ? eff_ws : room),
               (unsigned long long)room,
               memory_guard_aggressive() ? "aggressive" : "balanced");
    payload_models(b);
    buf_puts(b, ",\"scan\":");
    payload_scan(b);
    buf_puts(b, ",\"catalog\":{},\"state\":null}");
}

void plan_engine_refused_sentence(const char *model_id, const char *layers, const char *role,
                                  double ctx, bool tensor, bool streamed,
                                  double need_gib, double allows_gib, char *out, size_t cap) {
    buf w = {0};
    plan_refused_world_json(&w, allows_gib * 1073741824.0);
    jv *world = jv_parse(w.ptr ? w.ptr : "");
    buf_free(&w);
    planner_engine_refused_sentence(world, model_id, layers, role, ctx, tensor, streamed,
                                    need_gib, allows_gib, out, cap);
    jv_free(world);
}

char *plan_for(const char *body, bool *bad) {
    *bad = false;
    jv *req = jv_parse(body ? body : "");
    if (!jv_is_obj(req)) { jv_free(req); *bad = true; return NULL; }
    const jv *given = jv_get(req, "world");
    jv *own = NULL;
    if (!jv_is_obj(given)) {
        buf w = {0};
        const char *placement = jv_str(jv_get(req, "placement"));
        plan_world_json(&w, jv_is_true(jv_get(req, "auto")) || (placement && !strcmp(placement, "helper")));
        own = jv_parse(w.ptr ? w.ptr : "");
        buf_free(&w);
        given = own;
    }
    const planner_hooks hooks = { plan_tensor_shares, NULL, g_cfg.port, g_cfg.chdir_to };
    char *answer = given ? planner_answer(req, given, &hooks) : NULL;
    jv_free(own);
    jv_free(req);
    return answer;
}

char *plan_run_internal(const char *body) {
    bool bad = false;
    plan_reads reads = {0};
    plan_reads *prev = t_plan_reads;
    t_plan_reads = &reads;
    char *answer = plan_for(body, &bad);
    t_plan_reads = prev;
    plan_reads_free(&reads);
    if (bad) {
        free(answer);
        return NULL;
    }
    return answer;
}

void answer_plan(int fd, const char *body) {
    bool bad = false;
    plan_reads reads = {0};
    t_plan_reads = &reads;
    char *answer = plan_for(body, &bad);
    t_plan_reads = NULL;
    plan_reads_free(&reads);
    if (bad) { respond_error(fd, 400, "bad_request", "The plan needs an object, not text."); return; }
    if (!answer) { respond_error(fd, 500, "plan_failed", "The plan could not be made."); return; }
    respond(fd, 200, "application/json", answer, strlen(answer));
    free(answer);
}

void answer_setup_pick(int fd, const char *method, const char *body) {
    jv *req = NULL, *own = NULL;
    const jv *world = NULL;
    if (strcmp(method, "POST") == 0) {
        req = jv_parse(body ? body : "");
        world = jv_is_obj(req) ? jv_get(req, "world") : NULL;
        if (!jv_is_obj(world)) {
            jv_free(req);
            respond_error(fd, 400, "bad_request", "The pick needs a world object.");
            return;
        }
    } else if (strcmp(method, "GET") == 0) {
        buf w = {0};
        plan_world_json(&w, false);
        own = jv_parse(w.ptr ? w.ptr : "");
        buf_free(&w);
        world = own;
    } else {
        respond_error(fd, 405, "method", "GET");
        return;
    }
    char *answer = world ? planner_setup_pick(world) : NULL;
    jv_free(req);
    jv_free(own);
    if (!answer) { respond_error(fd, 500, "pick_failed", "The pick could not be made."); return; }
    respond(fd, 200, "application/json", answer, strlen(answer));
    free(answer);
}

bool plan_runs(const jv *a) {
    return a && jv_is_true(jv_path(a, "plan.fits")) && !jv_s(jv_get(a, "refusal"))[0]
        && jv_is_obj(jv_get(a, "body"));
}

void plan_why(const jv *a, char *out, size_t cap) {
    const char *refusal = jv_s(jv_get(a, "refusal"));
    if (refusal[0]) { snprintf(out, cap, "%s", refusal); return; }
    const jv *issues = jv_path(a, "plan.issues");
    for (int i = 0; i < jv_len(issues); i++) {
        const jv *x = jv_at(issues, i);
        const char *level = jv_s(jv_get(x, "level"));
        if (!strcmp(level, "error") || (!strcmp(level, "warn") && jv_is_true(jv_get(x, "size")))) {
            snprintf(out, cap, "%s", jv_s(jv_get(x, "text")));
            return;
        }
    }
    if (!out[0]) snprintf(out, cap, "The plan for this model will not run on these machines.");
}
