#include "planner.h"
#include "common.h"
#include "engine.h"
#include "gguf.h"
#include "../engine/core/ds4_core_moe_exact.h"
#include "../engine/ds4_tp.h"
#include "../engine/models/hy4/ds4_hy4_gpu.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAXN 32
#define MAXT 64
#define MAXL 512
#define MAXI 40
#define ID_CAP 96
#define NAME_CAP 192
#define V41_ENCODER_LAYERS 20
#define V41_UPPER_EXTRA_LAYERS 1.0

static const double GIB = 1024.0 * 1024.0 * 1024.0;
static const char DASH[] = "\xe2\x80\x94";

static double M(const jv *v) { return jv_is_num(v) ? v->n : NAN; }
static double Z(double x) { return isnan(x) ? 0.0 : x; }
static bool switch_is_on(const jv *v) {
    if (jv_is_true(v)) return true;
    const char *s = jv_s(v);
    return !strcmp(s, "on") || !strcmp(s, "true") || !strcmp(s, "1");
}
static double OR(double a, double b) { return (a != 0 && !isnan(a)) ? a : b; }
static double jround(double x) { return floor(x + 0.5); }

static void scpy(char *dst, size_t cap, const char *src) {
    snprintf(dst, cap, "%s", src ? src : "");
}

static void group_int(char *out, size_t cap, double v) {
    char digits[64];
    snprintf(digits, sizeof(digits), "%.0f", fabs(v));
    const size_t n = strlen(digits);
    size_t o = 0;
    if (v < 0 && o + 1 < cap) out[o++] = '-';
    for (size_t i = 0; i < n && o + 2 < cap; i++) {
        if (i && (n - i) % 3 == 0) out[o++] = ',';
        out[o++] = digits[i];
    }
    out[o] = '\0';
}

static const char *FB(double v) {
    static _Thread_local char ring[16][48];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 15u];
    if (isnan(v)) { scpy(out, 48, DASH); return out; }
    if (v <= 0) { scpy(out, 48, "0 B"); return out; }
    static const char *units[] = { "B", "KiB", "MiB", "GiB", "TiB", "PiB" };
    int i = 0;
    double n = v;
    while (i < 5) {
        const bool whole = n >= 100 || i == 0;
        const double shown = whole ? jround(n) : jround(n * 10) / 10;
        if (shown < 1024) {
            char num[40];
            if (whole || shown == floor(shown)) group_int(num, sizeof(num), shown);
            else snprintf(num, sizeof(num), "%.1f", shown);
            snprintf(out, 48, "%s %s", num, units[i]);
            return out;
        }
        n /= 1024;
        i++;
    }
    char num[40];
    group_int(num, sizeof(num), jround(n));
    snprintf(out, 48, "%s %s", num, units[i]);
    return out;
}

void planner_format_ctx_k(double ctx, char *out, size_t cap) {
    if (!out || !cap) return;
    const double n = jround(Z(ctx));
    if (n > 0 && fmod(n, 1024.0) == 0.0) {
        snprintf(out, cap, "%.0fK", n / 1024.0);
        return;
    }
    group_int(out, cap, n);
}

static const char *FK(double ctx) {
    static _Thread_local char ring[16][32];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 15u];
    planner_format_ctx_k(ctx, out, 32);
    return out;
}

static void format_mem_pair(double need, double room, char need_s[48], char room_s[48]) {
    scpy(need_s, 48, FB(need));
    scpy(room_s, 48, FB(room));
    if (need >= GIB && room >= GIB &&
        (strcmp(need_s, room_s) == 0 || (need >= 100 * GIB && fabs(need - room) < 2.0 * GIB))) {
        snprintf(need_s, 48, "%.1f GiB", need / GIB);
        snprintf(room_s, 48, "%.1f GiB", room / GIB);
        if (strcmp(need_s, room_s) == 0 && need != room) {
            snprintf(need_s, 48, "%.2f GiB", need / GIB);
            snprintf(room_s, 48, "%.2f GiB", room / GIB);
        }
    }
}

static const char *base_name(const char *p) {
    const char *s = p ? p : "";
    const char *slash = strrchr(s, '/');
    return slash ? slash + 1 : s;
}

typedef struct {
    char level[8];
    char *text;
    bool size, busy, split, ngrams, admission;
} pissue;

typedef struct {
    pissue it[MAXI];
    int n;
} pissues;

static pissue *issue_add(pissues *is, const char *level, const char *text, bool size, bool busy, bool split) {
    if (!text || is->n >= MAXI) return NULL;
    pissue *x = &is->it[is->n++];
    scpy(x->level, sizeof(x->level), level);
    x->text = strdup(text);
    x->size = size;
    x->busy = busy;
    x->split = split;
    return x;
}

static void admission_error(pissues *is, const char *text) {
    pissue *x = issue_add(is, "error", text, false, false, false);
    if (x) x->admission = true;
}

static const char *admission_refusal(const pissues *is) {
    for (int i = 0; i < is->n; i++)
        if (is->it[i].admission) return is->it[i].text;
    return NULL;
}

static bool issues_have(const pissues *is, const char *level) {
    for (int i = 0; i < is->n; i++)
        if (strcmp(is->it[i].level, level) == 0) return true;
    return false;
}

static bool issues_have_other_error(const pissues *is) {
    for (int i = 0; i < is->n; i++)
        if (strcmp(is->it[i].level, "error") == 0 && !is->it[i].size) return true;
    return false;
}

static bool issues_have_size_error(const pissues *is) {
    for (int i = 0; i < is->n; i++)
        if (strcmp(is->it[i].level, "error") == 0 && is->it[i].size) return true;
    return false;
}

static bool issues_have_text(const pissues *is, const char *text) {
    for (int i = 0; i < is->n; i++)
        if (is->it[i].text && strcmp(is->it[i].text, text) == 0) return true;
    return false;
}

static void issues_free(pissues *is) {
    for (int i = 0; i < is->n; i++) free(is->it[i].text);
    is->n = 0;
}

typedef struct {
    char s[4096];
} ptext;

static void tx_cat(ptext *t, const char *s) {
    const size_t at = strlen(t->s);
    snprintf(t->s + at, sizeof(t->s) - at, "%s", s ? s : "");
}

static void tx_catf(ptext *t, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static void tx_catf(ptext *t, const char *fmt, ...) {
    const size_t at = strlen(t->s);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t->s + at, sizeof(t->s) - at, fmt, ap);
    va_end(ap);
}

static const char *NUM(double v) {
    static _Thread_local char ring[16][32];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 15u];
    if (v == floor(v)) snprintf(out, 32, "%.0f", v);
    else snprintf(out, 32, "%.17g", v);
    return out;
}

typedef struct {
    char id[ID_CAP];
    char name[NAME_CAP];
    char host[256];
    int port;
    bool self;
    double memFree, gpu, workingSet, memTotal, memUsable, ceiling, ramCeiling, guardFree;
    double streamRoom;
    double sysWired, sysApp, mteUnwireable;
    double gpuCores, memBw;
    bool guardBalanced, guardAggressive;
} pnode;

typedef struct {
    int idx[MAXN];
    int n;
} nlist;

typedef struct {
    const jv *j;
    const jv *gguf;
    bool configured, unregistered;
    char id[NAME_CAP];
    char model[1024];
    char file[512];
} prow;

typedef struct {
    char selected[NAME_CAP];
    char blend[NAME_CAP];
    char placement[16];
    bool members_all;
    char members[MAXN][ID_CAP];
    int nmembers;
    char node[ID_CAP];
    bool leaderPicked;
    int streamRun;
    double ctxRun;
    int sessionsRun;
    char ngramsRun[8];
} pchoice;
typedef struct {
    bool ok;
    bool on;
    int k, kStar;
    const char *source;
    double leaderRate, helperRate;
    double helperMs, leaderMs;
    int helperLayers, leaderLayers;
    double need, room, weights;
    double kStarD;
    bool measured;
    int lead, helper;
    int count;
    int nodes[MAXN];
    int start[MAXN], end[MAXN];
    double hweights[MAXN], hneed[MAXN], hrate[MAXN];
} phelper;

typedef struct {
    char a[ID_CAP], b[ID_CAP];
    bool answered;
} plink;

typedef struct {
    const jv *sup, *state, *peers, *registry, *catalog, *scan, *bench, *peerInfo, *tensorFixture;
    const jv *peerList;
    char self_id[ID_CAP];
    bool has_self;
    pnode nodes[MAXN];
    int n;
    char tids[MAXT][ID_CAP];
    char tlabel[MAXT][NAME_CAP];
    const jv *tpeer[MAXT];
    int nt;
    plink links[MAXL];
    int nl;
    const planner_hooks *hooks;
    bool displace;
    jv *owned[64];
    int nowned;
    char askKey[16][2048];
    const jv *askAnswer[16];
    int nasks;
    pchoice c;
    bool lead_known;
    pchoice lead_for;
    int lead_was;
    bool failover_why;
    bool probing_ctx;
    bool tensor_probe_skip;
    bool skip_way_out;
} pw;

static const jv *peers_arr(const pw *w) { return w->peerList; }

static void peer_node_id(const jv *p, char *out, size_t cap) {
    if (!p) { out[0] = '\0'; return; }
    const char *id = jv_str(jv_get(p, "nodeId"));
    if (id && id[0]) { scpy(out, cap, id); return; }
    const char *host = jv_str(jv_get(p, "host"));
    snprintf(out, cap, "%s:%.0f", host && host[0] ? host : "peer", Z(OR(M(jv_get(p, "port")), 0)));
}

static bool is_supervisor(const jv *payload) {
    return payload && strcmp(jv_s(jv_get(payload, "role")), "supervisor") == 0;
}

typedef struct {
    const jv *j;
    bool reachable;
} ppay;

static ppay peer_payload(const pw *w, const jv *p) {
    ppay out = { NULL, false };
    if (!p) return out;
    char id[ID_CAP];
    peer_node_id(p, id, sizeof(id));
    const jv *live = jv_get(w->peerInfo, id);
    if (live && !jv_truthy(live)) live = NULL;
    if (live && jv_truthy(jv_get(live, "reachable"))) { out.j = live; out.reachable = true; return out; }
    const jv *sup = jv_path(p, "probe.supervisor");
    if (sup && is_supervisor(sup)) { out.j = sup; out.reachable = true; return out; }
    out.j = live;
    out.reachable = false;
    return out;
}

static bool peer_read_ok(const pw *w, const jv *p) {
    return peer_payload(w, p).reachable;
}

static int peer_score(const pw *w, const jv *p) {
    const bool ok = peer_read_ok(w, p);
    const bool answered = jv_truthy(jv_path(p, "probe.answered"));
    const double port = OR(M(jv_get(p, "port")), 9999);
    return (ok ? 0 : (answered ? 1 : 2)) * 100000 + (int)port;
}

static const jv *peer_for_node(const pw *w, const char *id) {
    const jv *list = peers_arr(w), *best = NULL;
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (strcmp(pid, id) != 0) continue;
        if (!best || peer_score(w, p) < peer_score(w, best)) best = p;
    }
    return best;
}

static const jv *topo_peer(const pw *w, const char *id) {
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (strcmp(pid, id) == 0) return p;
    }
    return NULL;
}

static void node_identity(const pw *w, const char *id, char *friendly, size_t fcap,
                          char *model, size_t mcap) {
    friendly[0] = model[0] = '\0';
    const jv *ids = jv_get(w->state, "nodeIdentities");
    const jv *mine = id ? jv_get(ids, id) : NULL;
    if (mine && jv_truthy(mine)) {
        scpy(friendly, fcap, jv_str(jv_get(mine, "friendlyName")));
        scpy(model, mcap, jv_str(jv_get(mine, "modelId")));
        return;
    }
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (!id || strcmp(pid, id) != 0) continue;
        const ppay pay = peer_payload(w, p);
        const jv *n = jv_get(pay.j, "node");
        if (jv_truthy(jv_get(n, "friendlyName")) || jv_truthy(jv_get(n, "chipId"))) {
            scpy(friendly, fcap, jv_str(jv_get(n, "friendlyName")));
            scpy(model, mcap, jv_str(jv_get(n, "modelId")));
            return;
        }
        break;
    }
    if (id && w->has_self && strcmp(id, w->self_id) == 0 && jv_truthy(jv_get(w->sup, "node"))) {
        scpy(friendly, fcap, jv_str(jv_path(w->sup, "node.friendlyName")));
        scpy(model, mcap, jv_str(jv_path(w->sup, "node.modelId")));
    }
}

static void node_label(const pw *w, const char *id, char *out, size_t cap) {
    char friendly[NAME_CAP], model[NAME_CAP];
    node_identity(w, id, friendly, sizeof(friendly), model, sizeof(model));
    if (friendly[0]) { scpy(out, cap, friendly); return; }
    if (model[0]) { scpy(out, cap, model); return; }
    if (!id || !id[0]) { scpy(out, cap, DASH); return; }
    snprintf(out, cap, "%.8s", id);
}

static void self_host(const pw *w, char *out, size_t cap) {
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (!jv_truthy(jv_get(p, "self"))) continue;
        const char *h = jv_str(jv_get(p, "host"));
        if (h && h[0]) { scpy(out, cap, h); return; }
        break;
    }
    scpy(out, cap, "127.0.0.1");
}

static bool chip_has_mte(const char *chip) {
    if (!chip) return false;
    const char *p = strstr(chip, "Apple M");
    if (!p) return false;
    p += 7;
    if (*p < '0' || *p > '9') return false;
    int gen = 0;
    while (*p >= '0' && *p <= '9') { gen = gen * 10 + (*p - '0'); p++; }
    return gen >= 5;
}

static double node_mte_unwireable(const jv *host, const jv *node, const jv *ident, double memTotal, double memUsable) {
    const double explicit_b = M(jv_get(host, "mteTagStorageBytes"));
    if (explicit_b > 0) return explicit_b;
    const bool mte = jv_is_true(jv_get(host, "mte"))
        || chip_has_mte(jv_str(jv_get(node, "chipId")))
        || chip_has_mte(jv_str(jv_get(ident, "chipId")));
    if (!mte) return 0;
    const double phys = memTotal > 0 ? memTotal : memUsable;
    return phys > 0 ? floor(phys / 32.0) : 0;
}

static void planner_chip_hw(const char *chip, double cores_in, double *cores_out, double *bw_out) {
    double cores = cores_in > 0 ? cores_in : 0;
    double bw = 0;
    const char *m = chip ? strstr(chip, "Apple M") : NULL;
    if (m) {
        int gen = 0;
        const char *p = m + 7;
        while (*p >= '0' && *p <= '9') { gen = gen * 10 + (*p - '0'); p++; }
        const bool ultra = strstr(p, "Ultra") != NULL;
        const bool max_tier = !ultra && strstr(p, "Max") != NULL;
        const bool pro = !ultra && !max_tier && strstr(p, "Pro") != NULL;
        if (gen >= 5) {
            if (ultra) { if (!(cores > 0)) cores = 80; bw = 1228.8; }
            else if (max_tier) { if (!(cores > 0)) cores = 40; bw = (cores > 0 && cores <= 32) ? 491.5 : 614.4; }
            else if (pro) { if (!(cores > 0)) cores = 20; bw = 307.2; }
            else { if (!(cores > 0)) cores = 10; bw = 153.6; }
        } else if (gen == 4) {
            if (ultra) { if (!(cores > 0)) cores = 80; bw = 1092.0; }
            else if (max_tier) { if (!(cores > 0)) cores = 40; bw = (cores > 0 && cores <= 32) ? 410.0 : 546.0; }
            else if (pro) { if (!(cores > 0)) cores = 20; bw = 273.0; }
            else { if (!(cores > 0)) cores = 10; bw = 120.0; }
        } else if (gen == 3) {
            if (ultra) { if (!(cores > 0)) cores = 80; bw = 819.2; }
            else if (max_tier) { if (!(cores > 0)) cores = 40; bw = (cores > 0 && cores <= 30) ? 300.0 : 400.0; }
            else if (pro) { if (!(cores > 0)) cores = 18; bw = 150.0; }
            else { if (!(cores > 0)) cores = 10; bw = 100.0; }
        } else if (gen == 2) {
            if (ultra) { if (!(cores > 0)) cores = 76; bw = 800.0; }
            else if (max_tier) { if (!(cores > 0)) cores = 38; bw = 400.0; }
            else if (pro) { if (!(cores > 0)) cores = 19; bw = 200.0; }
            else { if (!(cores > 0)) cores = 10; bw = 100.0; }
        } else if (gen == 1) {
            if (ultra) { if (!(cores > 0)) cores = 64; bw = 800.0; }
            else if (max_tier) { if (!(cores > 0)) cores = 32; bw = 400.0; }
            else if (pro) { if (!(cores > 0)) cores = 16; bw = 200.0; }
            else { if (!(cores > 0)) cores = 8; bw = 68.25; }
        }
    }
    *cores_out = cores;
    *bw_out = bw;
}

static void node_hw_read(const jv *node, const jv *ident, double *cores_out, double *bw_out) {
    double cores = Z(M(jv_get(node, "gpuCores")));
    if (!(cores > 0)) cores = Z(M(jv_get(ident, "gpuCores")));
    double bw = Z(M(jv_get(node, "memoryBandwidthGBs")));
    if (!(bw > 0)) bw = Z(M(jv_get(ident, "memoryBandwidthGBs")));
    const char *chip = jv_str(jv_get(node, "chipId"));
    if (!chip || !chip[0]) chip = jv_str(jv_get(ident, "chipId"));
    double est_cores = 0, est_bw = 0;
    planner_chip_hw(chip, cores, &est_cores, &est_bw);
    if (!(cores > 0)) cores = est_cores;
    if (!(bw > 0)) bw = est_bw;
    *cores_out = cores;
    *bw_out = bw;
}

static void build_cluster(pw *w) {
    const jv *host = jv_get(w->sup, "host");
    pnode *s = &w->nodes[0];
    memset(s, 0, sizeof(*s));
    if (w->has_self) {
        scpy(s->id, sizeof(s->id), w->self_id);
        node_label(w, w->self_id, s->name, sizeof(s->name));
    } else {
        scpy(s->id, sizeof(s->id), "self");
        scpy(s->name, sizeof(s->name), "this machine");
    }
    self_host(w, s->host, sizeof(s->host));
    s->memFree = M(jv_get(host, "memoryAvailableBytes"));
    s->gpu = M(jv_get(host, "gpuBudgetBytes"));
    s->workingSet = M(jv_get(host, "workingSetBytes"));
    s->memTotal = M(jv_get(host, "memoryPhysicalBytes"));
    s->memUsable = M(jv_get(host, "memoryUsableBytes"));
    s->ceiling = M(jv_get(host, "memoryCeilingBytes"));
    s->ramCeiling = M(jv_get(host, "memoryRamCeilingBytes"));
    s->streamRoom = M(jv_get(host, "streamingBudgetBytes"));
    s->guardFree = M(jv_get(host, "memoryGuardAvailableBytes"));
    s->sysWired = M(jv_get(host, "systemWiredBytes"));
    s->sysApp = M(jv_get(host, "systemAppBytes"));
    s->guardBalanced = strcmp(jv_s(jv_get(host, "memoryGuard")), "balanced") == 0;
    s->guardAggressive = strcmp(jv_s(jv_get(host, "memoryGuard")), "aggressive") == 0;
    const jv *idents = jv_get(w->state, "nodeIdentities");
    const jv *self_ident = w->has_self ? jv_get(idents, w->self_id) : NULL;
    s->mteUnwireable = node_mte_unwireable(host, jv_get(w->sup, "node"), self_ident, s->memTotal, s->memUsable);
    node_hw_read(jv_get(w->sup, "node"), self_ident, &s->gpuCores, &s->memBw);
    s->self = true;
    w->n = 1;
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list) && w->n < MAXN; i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self")) || jv_truthy(jv_get(p, "offline")) || !jv_truthy(jv_get(p, "host")))
            continue;
        if (jv_get(p, "member") && !jv_truthy(jv_get(p, "member"))) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (w->has_self && strcmp(pid, w->self_id) == 0) continue;
        bool seen = false;
        for (int k = 0; k < w->n && !seen; k++) seen = strcmp(w->nodes[k].id, pid) == 0;
        if (seen) continue;
        if (!jv_is_true(jv_path(p, "probe.answered"))) continue;
        const jv *ph = jv_path(p, "probe.supervisor.host");
        pnode *n = &w->nodes[w->n++];
        memset(n, 0, sizeof(*n));
        scpy(n->id, sizeof(n->id), pid);
        char friendly[NAME_CAP], model[NAME_CAP];
        node_identity(w, pid, friendly, sizeof(friendly), model, sizeof(model));
        if (friendly[0]) scpy(n->name, sizeof(n->name), friendly);
        else if (jv_truthy(jv_get(p, "name"))) scpy(n->name, sizeof(n->name), jv_str(jv_get(p, "name")));
        else node_label(w, pid, n->name, sizeof(n->name));
        scpy(n->host, sizeof(n->host), jv_str(jv_get(p, "host")));
        n->port = (int)Z(M(jv_get(p, "port")));
        n->memFree = M(jv_get(ph, "memoryAvailableBytes"));
        n->gpu = M(jv_get(ph, "gpuBudgetBytes"));
        n->workingSet = M(jv_get(ph, "workingSetBytes"));
        n->memTotal = M(jv_get(ph, "memoryPhysicalBytes"));
        n->memUsable = M(jv_get(ph, "memoryUsableBytes"));
        n->ceiling = M(jv_get(ph, "memoryCeilingBytes"));
        n->ramCeiling = M(jv_get(ph, "memoryRamCeilingBytes"));
        n->streamRoom = M(jv_get(ph, "streamingBudgetBytes"));
        n->guardFree = M(jv_get(ph, "memoryGuardAvailableBytes"));
        n->sysWired = M(jv_get(ph, "systemWiredBytes"));
        n->sysApp = M(jv_get(ph, "systemAppBytes"));
        n->guardBalanced = strcmp(jv_s(jv_get(ph, "memoryGuard")), "balanced") == 0;
        n->guardAggressive = strcmp(jv_s(jv_get(ph, "memoryGuard")), "aggressive") == 0;
        n->mteUnwireable = node_mte_unwireable(ph, jv_path(p, "probe.supervisor.node"),
                                               jv_get(idents, pid), n->memTotal, n->memUsable);
        node_hw_read(jv_path(p, "probe.supervisor.node"), jv_get(idents, pid), &n->gpuCores, &n->memBw);
    }
}

static int node_index(const pw *w, const char *id) {
    for (int i = 0; i < w->n; i++)
        if (id && strcmp(w->nodes[i].id, id) == 0) return i;
    return -1;
}

static void build_topo(pw *w) {
    w->nt = 0;
    if (!w->has_self) return;
    #define TPUSH(ID) do { \
        const char *id_ = (ID); \
        bool dup_ = !id_ || !id_[0]; \
        for (int k_ = 0; k_ < w->nt && !dup_; k_++) dup_ = strcmp(w->tids[k_], id_) == 0; \
        if (!dup_ && w->nt < MAXT) scpy(w->tids[w->nt++], ID_CAP, id_); \
    } while (0)
    const jv *tn = jv_path(w->state, "topology.nodes");
    for (int i = 0; i < jv_len(tn); i++) TPUSH(jv_str(jv_at(tn, i)));
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        if (jv_truthy(jv_get(p, "nodeId")) && strcmp(jv_s(jv_get(p, "nodeId")), w->self_id) == 0) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        TPUSH(pid);
    }
    #undef TPUSH
    int at = -1;
    for (int k = 0; k < w->nt; k++) if (strcmp(w->tids[k], w->self_id) == 0) at = k;
    if (at >= 0) {
        for (int k = at; k > 0; k--) scpy(w->tids[k], ID_CAP, w->tids[k - 1]);
    } else if (w->nt < MAXT) {
        for (int k = w->nt; k > 0; k--) scpy(w->tids[k], ID_CAP, w->tids[k - 1]);
        w->nt++;
    }
    scpy(w->tids[0], ID_CAP, w->self_id);
    for (int k = 0; k < w->nt; k++) {
        const char *id = w->tids[k];
        const bool self = strcmp(id, w->self_id) == 0;
        const jv *p = self ? NULL : peer_for_node(w, id);
        w->tpeer[k] = p;
        const ppay pay = peer_payload(w, p);
        const bool reached = !p || pay.reachable;
        const jv *node = self ? jv_get(w->sup, "node") : (reached ? jv_get(pay.j, "node") : NULL);
        char friendly[NAME_CAP], model[NAME_CAP];
        node_identity(w, id, friendly, sizeof(friendly), model, sizeof(model));
        if (jv_truthy(jv_get(node, "friendlyName"))) scpy(w->tlabel[k], NAME_CAP, jv_str(jv_get(node, "friendlyName")));
        else if (friendly[0]) scpy(w->tlabel[k], NAME_CAP, friendly);
        else if (p && jv_truthy(jv_get(p, "name"))) scpy(w->tlabel[k], NAME_CAP, jv_str(jv_get(p, "name")));
        else node_label(w, id, w->tlabel[k], NAME_CAP);
    }
}

static void label_of(const pw *w, const char *id, char *out, size_t cap) {
    for (int k = 0; k < w->nt; k++)
        if (strcmp(w->tids[k], id) == 0) { scpy(out, cap, w->tlabel[k]); return; }
    snprintf(out, cap, "%.8s", id ? id : "");
}

static const char *LABEL(const pw *w, const char *id) {
    static _Thread_local char ring[16][NAME_CAP];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 15u];
    label_of(w, id, out, NAME_CAP);
    return out;
}

static const char *NODE_LABEL(const pw *w, const char *id) {
    static _Thread_local char ring[16][NAME_CAP];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 15u];
    node_label(w, id, out, NAME_CAP);
    return out;
}

static void link_add(pw *w, const char *a, const char *b, bool answered) {
    if (!a || !b || !a[0] || !b[0] || strcmp(a, b) == 0) return;
    for (int i = 0; i < w->nl; i++) {
        plink *l = &w->links[i];
        if ((strcmp(l->a, a) == 0 && strcmp(l->b, b) == 0) || (strcmp(l->a, b) == 0 && strcmp(l->b, a) == 0)) {
            if (answered) l->answered = true;
            return;
        }
    }
    if (w->nl >= MAXL) return;
    plink *l = &w->links[w->nl++];
    scpy(l->a, sizeof(l->a), a);
    scpy(l->b, sizeof(l->b), b);
    l->answered = answered;
}

static void build_links(pw *w) {
    w->nl = 0;
    const char *self = w->has_self ? w->self_id : "unknown";
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (!pid[0]) continue;
        link_add(w, self, pid, peer_read_ok(w, p));
    }
    const jv *pl = jv_get(w->peers, "links");
    for (int i = 0; i < jv_len(pl); i++) {
        const jv *l = jv_at(pl, i);
        link_add(w, jv_str(jv_get(l, "a")), jv_str(jv_get(l, "b")), jv_is_true(jv_get(l, "answered")));
    }
    const jv *conns = jv_path(w->state, "topology.connections");
    for (int i = 0; i < jv_len(conns) && jv_is_obj(conns); i++) {
        const jv *to = &conns->kids[i];
        for (int k = 0; k < jv_len(to) && jv_is_obj(to); k++)
            link_add(w, conns->keys[i], to->keys[k], true);
    }
}

static const plink *link_between(const pw *w, const char *a, const char *b) {
    for (int i = 0; i < w->nl; i++) {
        const plink *l = &w->links[i];
        if ((strcmp(l->a, a) == 0 && strcmp(l->b, b) == 0) || (strcmp(l->a, b) == 0 && strcmp(l->b, a) == 0))
            return l;
    }
    return NULL;
}

static bool ipv4_int(const char *text, uint32_t *out) {
    if (!text) return false;
    uint32_t v = 0;
    int parts = 0;
    const char *at = text;
    while (*at) {
        if (*at < '0' || *at > '9') return false;
        unsigned n = 0;
        int digits = 0;
        while (*at >= '0' && *at <= '9') { n = n * 10u + (unsigned)(*at - '0'); at++; if (++digits > 3) return false; }
        if (n > 255) return false;
        v = v * 256u + n;
        parts++;
        if (*at == '.') { at++; if (!*at) return false; }
        else if (*at) return false;
    }
    if (parts != 4) return false;
    *out = v;
    return true;
}

static uint32_t subnet_mask(double prefix) {
    if (isnan(prefix) || prefix <= 0) return 0;
    if (prefix >= 32) return 0xffffffffu;
    return (uint32_t)(0xffffffffu << (32 - (int)prefix));
}

static bool iface_up(const jv *i) { return !jv_is_false(jv_get(i, "up")); }

static bool interfaces_meet(const jv *a, const jv *b) {
    if (!jv_truthy(a) || !jv_truthy(b)) return false;
    if (jv_truthy(jv_get(a, "loopback")) || jv_truthy(jv_get(b, "loopback"))) return false;
    if (!iface_up(a) || !iface_up(b)) return false;
    uint32_t ai, bi;
    if (!ipv4_int(jv_str(jv_get(a, "ipv4")), &ai) || !ipv4_int(jv_str(jv_get(b, "ipv4")), &bi)) return false;
    if (!jv_is_num(jv_get(a, "prefix")) || !jv_is_num(jv_get(b, "prefix"))) return false;
    return (ai & subnet_mask(M(jv_get(a, "prefix")))) == (bi & subnet_mask(M(jv_get(b, "prefix"))));
}

static double slowest2(const jv *a, const jv *b) {
    double best = NAN;
    const jv *two[2] = { a, b };
    for (int i = 0; i < 2; i++) {
        const double r = M(jv_get(two[i], "speedBps"));
        if (!isnan(r) && r > 0 && (isnan(best) || r < best)) best = r;
    }
    return best;
}

static const jv *iface_for_address(const jv *ifaces, const char *ip) {
    uint32_t want;
    if (!ipv4_int(ip, &want)) return NULL;
    for (int k = 0; k < jv_len(ifaces); k++) {
        const jv *i = jv_at(ifaces, k);
        if (!jv_truthy(i) || jv_truthy(jv_get(i, "loopback")) || !iface_up(i)) continue;
        uint32_t mine;
        if (!ipv4_int(jv_str(jv_get(i, "ipv4")), &mine) || !jv_is_num(jv_get(i, "prefix"))) continue;
        const uint32_t m = subnet_mask(M(jv_get(i, "prefix")));
        if ((mine & m) == (want & m)) return i;
    }
    return NULL;
}

static const char *route_via_for(const pw *w, const char *ip) {
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        const jv *route = jv_get(p, "route");
        if (route && strcmp(jv_s(jv_get(route, "addr")), ip) == 0) {
            const char *via = jv_str(jv_get(route, "via"));
            return via && via[0] ? via : NULL;
        }
    }
    return NULL;
}

static double link_speed(const pw *w, const jv *aIfaces, const jv *bIfaces, const char *peerIp) {
    if (peerIp && peerIp[0]) {
        const char *via = route_via_for(w, peerIp);
        const jv *near = NULL, *far = NULL;
        if (via)
            for (int k = 0; k < jv_len(aIfaces) && !near; k++) {
                const jv *i = jv_at(aIfaces, k);
                if (jv_truthy(i) && strcmp(jv_s(jv_get(i, "name")), via) == 0 && iface_up(i)) near = i;
            }
        if (!near) near = iface_for_address(aIfaces, peerIp);
        for (int k = 0; k < jv_len(bIfaces) && !far; k++) {
            const jv *i = jv_at(bIfaces, k);
            if (jv_truthy(i) && iface_up(i) && strcmp(jv_s(jv_get(i, "ipv4")), peerIp) == 0) far = i;
        }
        if (near && far) return slowest2(near, far);
    }
    double best = NAN;
    for (int x = 0; x < jv_len(aIfaces); x++)
        for (int y = 0; y < jv_len(bIfaces); y++) {
            const jv *a = jv_at(aIfaces, x), *b = jv_at(bIfaces, y);
            if (!interfaces_meet(a, b)) continue;
            const double slow = slowest2(a, b);
            if (!isnan(slow) && (isnan(best) || slow > best)) best = slow;
        }
    return best;
}

static const char *peer_address(const pw *w, const char *id) {
    if (!id || (w->has_self && strcmp(id, w->self_id) == 0)) return NULL;
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (strcmp(pid, id) != 0) continue;
        const char *addr = jv_str(jv_path(p, "route.addr"));
        if (addr && addr[0]) return addr;
        const char *ip = jv_str(jv_get(p, "ip"));
        return ip && ip[0] ? ip : NULL;
    }
    return NULL;
}

static const jv *machine_interfaces(const pw *w, const char *id) {
    const jv *host = NULL;
    if (w->has_self && strcmp(id, w->self_id) == 0) {
        host = jv_get(w->sup, "host");
    } else {
        const jv *p = peer_for_node(w, id);
        const ppay pay = peer_payload(w, p);
        host = p && pay.reachable ? jv_get(pay.j, "host") : NULL;
    }
    const jv *ifs = jv_get(host, "interfaces");
    return jv_is_arr(ifs) ? ifs : NULL;
}

static bool link_endpoints(const pw *w, const jv *aIfaces, const jv *bIfaces, const char *peerIp,
                           const jv **near_out, const jv **far_out, double *speed_out) {
    *near_out = NULL;
    *far_out = NULL;
    *speed_out = NAN;
    if (peerIp && peerIp[0]) {
        const char *via = route_via_for(w, peerIp);
        const jv *near = NULL, *far = NULL;
        if (via)
            for (int k = 0; k < jv_len(aIfaces) && !near; k++) {
                const jv *i = jv_at(aIfaces, k);
                if (jv_truthy(i) && strcmp(jv_s(jv_get(i, "name")), via) == 0 && iface_up(i)) near = i;
            }
        if (!near) near = iface_for_address(aIfaces, peerIp);
        for (int k = 0; k < jv_len(bIfaces) && !far; k++) {
            const jv *i = jv_at(bIfaces, k);
            if (jv_truthy(i) && iface_up(i) && strcmp(jv_s(jv_get(i, "ipv4")), peerIp) == 0) far = i;
        }
        if (near || far) {
            *near_out = near;
            *far_out = far;
            if (near && far) *speed_out = slowest2(near, far);
            else {
                const double r = M(jv_get(near ? near : far, "speedBps"));
                if (!isnan(r) && r > 0) *speed_out = r;
            }
            return true;
        }
    }
    double best = NAN;
    const jv *bestA = NULL, *bestB = NULL, *meetA = NULL, *meetB = NULL;
    for (int x = 0; x < jv_len(aIfaces); x++)
        for (int y = 0; y < jv_len(bIfaces); y++) {
            const jv *a = jv_at(aIfaces, x), *b = jv_at(bIfaces, y);
            if (!interfaces_meet(a, b)) continue;
            if (!meetA) { meetA = a; meetB = b; }
            const double slow = slowest2(a, b);
            if (!isnan(slow) && (isnan(best) || slow > best)) { best = slow; bestA = a; bestB = b; }
        }
    if (bestA && bestB) {
        *near_out = bestA;
        *far_out = bestB;
        *speed_out = best;
        return true;
    }
    if (meetA && meetB) {
        *near_out = meetA;
        *far_out = meetB;
        *speed_out = NAN;
        return true;
    }
    return false;
}

static bool iface_kind_is(const jv *iface, const char *kind) {
    return iface && strcmp(jv_s(jv_get(iface, "kind")), kind) == 0;
}

static bool pair_has_cable(const pw *w, const char *aId, const char *bId) {
    const bool selfA = w->has_self && strcmp(aId, w->self_id) == 0;
    const bool selfB = w->has_self && strcmp(bId, w->self_id) == 0;
    if (selfA || selfB) {
        const jv *p = peer_for_node(w, selfA ? bId : aId);
        if (p && jv_len(jv_get(p, "cables")) > 0) return true;
    }
    const jv *pl = jv_get(w->peers, "links");
    for (int i = 0; i < jv_len(pl); i++) {
        const jv *l = jv_at(pl, i);
        const char *la = jv_s(jv_get(l, "a")), *lb = jv_s(jv_get(l, "b"));
        if (((strcmp(la, aId) == 0 && strcmp(lb, bId) == 0) ||
             (strcmp(la, bId) == 0 && strcmp(lb, aId) == 0)) &&
            jv_len(jv_get(l, "cables")) > 0)
            return true;
    }
    return false;
}

static bool pair_link_info(const pw *w, const char *aId, const char *bId,
                           const jv **near_out, const jv **far_out, double *speed_out) {
    const bool selfB = w->has_self && strcmp(bId, w->self_id) == 0;
    const bool selfA = w->has_self && strcmp(aId, w->self_id) == 0;
    if (selfB && !selfA) return pair_link_info(w, bId, aId, near_out, far_out, speed_out);
    const jv *aIf = machine_interfaces(w, aId);
    const jv *bIf = machine_interfaces(w, bId);
    if (!aIf && !bIf) { *near_out = *far_out = NULL; *speed_out = NAN; return false; }
    return link_endpoints(w, aIf, bIf, selfA ? peer_address(w, bId) : NULL, near_out, far_out, speed_out);
}

static bool pair_over_wifi(const pw *w, const char *aId, const char *bId) {
    if (pair_has_cable(w, aId, bId)) return false;
    const jv *near = NULL, *far = NULL;
    double speed = NAN;
    if (!pair_link_info(w, aId, bId, &near, &far, &speed)) return false;
    return iface_kind_is(near, "wifi") || iface_kind_is(far, "wifi");
}

static bool pair_fast_for_tensor(const pw *w, const char *aId, const char *bId) {
    if (pair_has_cable(w, aId, bId)) return true;
    const jv *near = NULL, *far = NULL;
    double speed = NAN;
    if (!pair_link_info(w, aId, bId, &near, &far, &speed)) return true;
    if (iface_kind_is(near, "wifi") || iface_kind_is(far, "wifi")) return false;
    if (!isnan(speed)) return speed >= 20e9;
    return (!near || iface_kind_is(near, "thunderbolt")) && (!far || iface_kind_is(far, "thunderbolt"));
}

static bool nodes_over_wifi(const pw *w, const nlist *nodes) {
    for (int i = 0; i < nodes->n; i++)
        for (int j = i + 1; j < nodes->n; j++)
            if (pair_over_wifi(w, w->nodes[nodes->idx[i]].id, w->nodes[nodes->idx[j]].id))
                return true;
    return false;
}

static bool nodes_fast_for_tensor(const pw *w, const nlist *nodes) {
    for (int i = 0; i < nodes->n; i++)
        for (int j = i + 1; j < nodes->n; j++)
            if (!pair_fast_for_tensor(w, w->nodes[nodes->idx[i]].id, w->nodes[nodes->idx[j]].id))
                return false;
    return true;
}

static double pair_link_rate(const pw *w, const char *aId, const jv *aIf, const char *bId, const jv *bIf) {
    const bool selfB = w->has_self && strcmp(bId, w->self_id) == 0;
    const bool selfA = w->has_self && strcmp(aId, w->self_id) == 0;
    if (selfB && !selfA) return pair_link_rate(w, bId, bIf, aId, aIf);
    return link_speed(w, aIf, bIf, selfA ? peer_address(w, bId) : NULL);
}

static bool inst_serving(const jv *inst) {
    const char *st = jv_s(jv_get(inst, "state"));
    return inst && jv_truthy(inst) && (strcmp(st, "ready") == 0 || strcmp(st, "starting") == 0);
}

static const jv *instance_of(const pw *w, int idx) {
    if (idx < 0 || idx >= w->n) return NULL;
    const pnode *n = &w->nodes[idx];
    const jv *inst = NULL;
    if (n->self) inst = jv_get(w->sup, "instance");
    else inst = jv_get(peer_payload(w, topo_peer(w, n->id)).j, "instance");
    if (!inst_serving(inst)) return NULL;
    if (w->displace && !jv_truthy(jv_get(inst, "benchmark"))) return NULL;
    return inst;
}

static bool serving_other_run(const pw *w, int idx) {
    const jv *inst = instance_of(w, idx);
    if (!inst) return false;
    const jv *mine = instance_of(w, 0);
    bool in_run = false;
    const char *run_id = NULL;
    if (mine) {
        in_run = true;
        run_id = jv_str(jv_get(mine, "runId"));
    } else {
        for (int k = 1; k < w->n && !in_run; k++) {
            const jv *other = instance_of(w, k);
            const char *wait = jv_str(jv_path(other, "waiting.name"));
            if (wait && strcmp(wait, w->nodes[0].name) == 0) {
                in_run = true;
                run_id = jv_str(jv_get(other, "runId"));
            }
        }
    }
    if (!in_run) return true;
    if (idx == 0) return false;
    const char *theirs = jv_str(jv_get(inst, "runId"));
    const char *a = run_id && run_id[0] ? run_id : NULL;
    const char *b = theirs && theirs[0] ? theirs : NULL;
    if (!a && !b) return false;
    if (a && b && strcmp(a, b) == 0) return false;
    return true;
}

static void row_from_entry(prow *r, const jv *e) {
    memset(r, 0, sizeof(*r));
    r->j = e;
    r->gguf = jv_get(e, "gguf");
    r->configured = true;
    scpy(r->id, sizeof(r->id), jv_str(jv_get(e, "id")));
    scpy(r->model, sizeof(r->model), jv_str(jv_get(e, "model")));
    scpy(r->file, sizeof(r->file), jv_str(jv_get(e, "file")));
}

static bool find_row(const pw *w, const char *id, prow *out) {
    if (!id || !id[0]) return false;
    const jv *list = jv_get(w->registry, "models");
    for (int i = 0; i < jv_len(list); i++) {
        const jv *e = jv_at(list, i);
        if (strcmp(jv_s(jv_get(e, "id")), id) == 0) { row_from_entry(out, e); return true; }
    }
    const jv *files = jv_get(w->scan, "files");
    const char *dir = jv_s(jv_get(w->registry, "modelsDir"));
    for (int i = 0; i < jv_len(files); i++) {
        const jv *f = jv_at(files, i);
        if (jv_truthy(jv_get(f, "registeredId"))) continue;
        const char *file = jv_s(jv_get(f, "file"));
        char path[1024];
        if (dir[0]) {
            size_t n = strlen(dir);
            while (n && dir[n - 1] == '/') n--;
            snprintf(path, sizeof(path), "%.*s/%s", (int)n, dir, file);
        } else {
            scpy(path, sizeof(path), file);
        }
        bool seen = false;
        for (int k = 0; k < jv_len(list) && !seen; k++)
            seen = strcmp(jv_s(jv_get(jv_at(list, k), "model")), path) == 0;
        if (seen) continue;
        char rid[NAME_CAP];
        scpy(rid, sizeof(rid), file);
        const size_t n = strlen(rid);
        if (n > 5 && strcasecmp(rid + n - 5, ".gguf") == 0) rid[n - 5] = '\0';
        if (strcmp(rid, id) != 0) continue;
        memset(out, 0, sizeof(*out));
        out->j = f;
        out->gguf = jv_get(f, "gguf");
        out->unregistered = true;
        scpy(out->id, sizeof(out->id), rid);
        scpy(out->model, sizeof(out->model), path);
        scpy(out->file, sizeof(out->file), file);
        return true;
    }
    return false;
}

static const prow *selected_row(const pw *w, prow *buf) {
    return find_row(w, w->c.selected, buf) ? buf : NULL;
}

static const jv *RG(const prow *r, const char *key) { return r ? jv_get(r->j, key) : NULL; }
static const char *gguf_family(const jv *gguf) { return gguf_arch_family(jv_s(jv_get(gguf, "arch"))); }
static const char *row_arch(const prow *r) { return r ? gguf_family(r->gguf) : ""; }

static double row_context(const prow *r) {
    if (!r) return 0;
    const jv *ctx = RG(r, "ctx");
    if (jv_truthy(ctx)) return Z(M(ctx));
    const jv *cl = jv_get(r->gguf, "contextLength");
    if (jv_truthy(cl)) return Z(M(cl));
    return 0;
}

enum { PLAN_MIN_CTX = 4096, PLAN_DEFAULT_MAX_CTX = 131072, PLAN_CTX_STEP = 16384, PLAN_LOWEST_MSG_CTX = 32768 };

static double row_max_ctx(const prow *r) {
    double m = r && r->gguf ? Z(M(jv_get(r->gguf, "contextLength"))) : 0;
    if (!(m > 0)) m = row_context(r);
    if (!(m > 0)) m = PLAN_DEFAULT_MAX_CTX;
    if (r && !strcmp(row_arch(r), "hy_v4_flash") && m > HY4_MAX_CONTEXT) m = HY4_MAX_CONTEXT;
    return m;
}

static double row_min_ctx(const prow *r) {
    const double m = row_max_ctx(r);
    return m > 0 && m < PLAN_MIN_CTX ? m : PLAN_MIN_CTX;
}

static double row_resident_bytes(const prow *r) {
    if (!r || !jv_truthy(r->gguf)) return 0;
    const jv *res = jv_get(r->gguf, "residentBytes");
    const jv *pick = jv_truthy(res) ? res : jv_get(r->gguf, "fileBytes");
    return jv_truthy(pick) ? Z(M(pick)) : 0;
}

static double row_blocks(const prow *r) {
    return r ? fmin(INT_MAX, fmax(0, M(jv_get(r->gguf, "blockCount")))) : 0;
}

static bool elsewhere(const prow *r) {
    return r && r->configured && jv_is_false(RG(r, "onDisk"));
}

static bool row_held_by(const prow *r, const char *id) {
    const jv *h = RG(r, "holders");
    for (int i = 0; i < jv_len(h); i++)
        if (strcmp(jv_s(jv_get(jv_at(h, i), "nodeId")), id) == 0) return true;
    return false;
}

static bool peer_reports_here(const pw *w, const pnode *n) {
    if (!w || !n || n->self) return false;
    const ppay pay = peer_payload(w, topo_peer(w, n->id));
    return pay.reachable && jv_truthy(jv_get(pay.j, "here"));
}

static bool leader_lacks_weights(const pw *w, const prow *r, const pnode *n) {
    if (!r || !n) return false;
    if (elsewhere(r)) {
        if (n->self) return true;
        return !row_held_by(r, n->id);
    }
    if (n->self || !r->configured || !jv_is_true(RG(r, "onDisk"))) return false;
    if (!peer_reports_here(w, n)) return false;
    return !row_held_by(r, n->id);
}

typedef struct {
    const char *arch;
    int cuts[32];
    int ncuts;
    const char *cutsWords;
    int streaming, pipelineStreaming;
} famrule;

static const famrule rules[3] = {
    { .arch = "qwen4exp", .streaming = -1, .pipelineStreaming = 0 },
    { .arch = "deepseek41", .cuts = { 1, 2, 8, 14, 20 }, .ncuts = 5,
      .pipelineStreaming = 0, .streaming = -1 },
    { .arch = "glm-dsa", .cutsWords = "1, 2 and every fourth layer from 6",
      .cuts = { 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58,
                62, 66, 70, 74, 78, 82, 86, 90, 94, 98 },
      .ncuts = 26, .streaming = -1, .pipelineStreaming = -1 },
};

static const famrule *family_rule(const char *arch) {
    for (int i = 0; i < 3; i++)
        if (arch && strcmp(rules[i].arch, arch) == 0) return &rules[i];
    return NULL;
}

static int pipeline_cuts(const famrule *rule, int blocks, int *cuts) {
    int n = 0;
    for (int i = 0; rule && i < rule->ncuts; i++) {
        if (rule->cuts[i] <= 0 || (blocks > 0 && rule->cuts[i] >= blocks)) continue;
        if (cuts) cuts[n] = rule->cuts[i];
        n++;
    }
    return n;
}

static void cuts_words(const famrule *r, char *out, size_t cap) {
    if (r->cutsWords) { scpy(out, cap, r->cutsWords); return; }
    out[0] = '\0';
    for (int i = 0; i < r->ncuts; i++) {
        const size_t at = strlen(out);
        const char *sep = i == 0 ? "" : (i == r->ncuts - 1 ? " and " : ", ");
        snprintf(out + at, cap - at, "%s%d", sep, r->cuts[i]);
    }
}

static bool blend_machine_match(const pw *w, const pnode *n, const char *name) {
    (void)w;
    if (!n || !name || !name[0]) return false;
    if (n->self) return strcmp(name, "this machine") == 0 || strcmp(name, n->name) == 0 || strcmp(name, n->id) == 0;
    return strcmp(name, n->name) == 0 || strcmp(name, n->id) == 0;
}

static const jv *blend_entry(const pw *w) {
    if (!w->c.blend[0]) return NULL;
    const jv *list = jv_get(w->registry, "models");
    for (int i = 0; i < jv_len(list); i++) {
        const jv *e = jv_at(list, i);
        if (jv_truthy(jv_get(e, "blend")) && strcmp(jv_s(jv_get(e, "id")), w->c.blend) == 0) return e;
    }
    return NULL;
}

static int blend_names(const pw *w, const char *names[MAXN]) {
    const jv *b = blend_entry(w);
    if (!b) return -1;
    int n = 0;
    const jv *ms = jv_get(b, "machines");
    for (int i = 0; i < jv_len(ms) && n < MAXN; i++) {
        const char *name = jv_str(jv_get(jv_at(ms, i), "name"));
        if (name && name[0]) names[n++] = name;
    }
    return n;
}

static nlist plan_nodes(const pw *w) {
    nlist out = { .n = 0 };
    if (w->c.blend[0]) {
        const char *names[MAXN];
        const int nn = blend_names(w, names);
        if (nn < 0) {
            for (int i = 0; i < w->n; i++) out.idx[out.n++] = i;
            return out;
        }
        for (int k = 0; k < nn; k++)
            for (int i = 0; i < w->n; i++) {
                if (!blend_machine_match(w, &w->nodes[i], names[k])) continue;
                bool dup = false;
                for (int j = 0; j < out.n && !dup; j++) dup = out.idx[j] == i;
                if (!dup) out.idx[out.n++] = i;
                break;
            }
        return out;
    }
    for (int i = 0; i < w->n; i++) {
        if (!w->c.members_all) {
            bool in = false;
            for (int k = 0; k < w->c.nmembers && !in; k++) in = strcmp(w->c.members[k], w->nodes[i].id) == 0;
            if (!in) continue;
        }
        out.idx[out.n++] = i;
    }
    return out;
}

static bool nlist_has(const nlist *l, int idx) {
    for (int i = 0; i < l->n; i++) if (l->idx[i] == idx) return true;
    return false;
}

static double machine_ceiling(const pnode *n) {
    if (!n) return 0;
    const double ceiling = Z(n->ceiling);
    if (ceiling > 0) return ceiling;
    const double total = OR(OR(OR(n->memUsable, n->memTotal), n->memFree), 0);
    const double wired = Z(n->gpu);
    return wired > 0 ? fmin(total, wired) : total;
}

static double aggressive_ceiling(const pnode *n) {
    if (!n || !n->guardBalanced) return 0;
    const double usable = Z(n->memUsable);
    const double wired = Z(n->sysWired);
    if (!(usable > 0) || !(wired > 0)) return 0;
    const double app = Z(n->sysApp);
    const double kept = app - floor(app * 0.8);
    const double reserve = 4.0 * GIB + kept;
    double room = usable > wired + reserve ? usable - wired - reserve : 0;
    const double mte = Z(n->mteUnwireable);
    if (mte > 0) {
        const double wireable = usable > mte ? usable - mte : 0;
        const double wireable_room = wireable > wired + 4.0 * GIB ? wireable - wired - 4.0 * GIB : 0;
        if (wireable_room < room) room = wireable_room;
    }
    const double limit = Z(n->gpu) > 0 ? Z(n->gpu) : Z(n->workingSet);
    const double agg = limit > 0 && limit < room ? limit : room;
    return agg > machine_ceiling(n) ? agg : 0;
}

static double stream_metal_room(const pnode *n) {
    if (n->streamRoom > 0) return fmin(n->streamRoom, n->ceiling > 0 ? n->ceiling : n->streamRoom);
    if (!(n->workingSet > 2 * GIB)) return 0;
    const double room = n->workingSet - 2 * GIB;
    return n->ceiling > 0 ? fmin(n->ceiling, room) : room;
}

typedef int (*idx_cmp)(const pw *w, int a, int b, const void *ctx);
static void stable_sort(const pw *w, int *v, int n, idx_cmp cmp, const void *ctx) {
    for (int i = 1; i < n; i++) {
        const int x = v[i];
        int j = i - 1;
        while (j >= 0 && cmp(w, v[j], x, ctx) > 0) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x;
    }
}

static int cmp_memfree_desc(const pw *w, int a, int b, const void *ctx) {
    (void)ctx;
    const double fa = Z(w->nodes[a].memFree), fb = Z(w->nodes[b].memFree);
    return fb > fa ? 1 : (fb < fa ? -1 : 0);
}

static int cmp_ceiling_desc_id(const pw *w, int a, int b, const void *ctx) {
    (void)ctx;
    const double ca = machine_ceiling(&w->nodes[a]), cb = machine_ceiling(&w->nodes[b]);
    if (cb != ca) return cb > ca ? 1 : -1;
    return strcmp(w->nodes[a].id, w->nodes[b].id);
}

static bool node_holds_slice_of(const pw *w, const prow *row, const pnode *n);
static bool row_sliced_only(const pw *w, const prow *row);

static int best_leader_for(const pw *w, const prow *row) {
    const nlist plan = plan_nodes(w);
    if (!plan.n) return -1;
    int holders[MAXN], nh = 0;
    for (int i = 0; i < plan.n; i++)
        if (!leader_lacks_weights(w, row, &w->nodes[plan.idx[i]])) holders[nh++] = plan.idx[i];
    if (row && !nh && !row_sliced_only(w, row)) return -1;
    int pool[MAXN], np = 0;
    if (nh) {
        memcpy(pool, holders, sizeof(int) * (size_t)nh);
        np = nh;
    } else if (row && row_sliced_only(w, row)) {
        int sholders[MAXN], nsh = 0;
        for (int i = 0; i < plan.n; i++)
            if (node_holds_slice_of(w, row, &w->nodes[plan.idx[i]])) sholders[nsh++] = plan.idx[i];
        if (nsh) { memcpy(pool, sholders, sizeof(int) * (size_t)nsh); np = nsh; }
        else { memcpy(pool, plan.idx, sizeof(int) * (size_t)plan.n); np = plan.n; }
    } else {
        memcpy(pool, plan.idx, sizeof(int) * (size_t)plan.n);
        np = plan.n;
    }
    int open[MAXN], no = 0;
    for (int i = 0; i < np; i++) if (!instance_of(w, pool[i])) open[no++] = pool[i];
    int *pick = no ? open : pool;
    const int count = no ? no : np;
    int v[MAXN];
    memcpy(v, pick, sizeof(int) * (size_t)count);
    stable_sort(w, v, count, cmp_ceiling_desc_id, NULL);
    return v[0];
}

static int best_leader(const pw *w) {
    prow rb;
    return best_leader_for(w, selected_row(w, &rb));
}

static int blend_leader(const pw *w) {
    const nlist plan = plan_nodes(w);
    if (w->c.node[0] && w->c.leaderPicked) {
        for (int i = 0; i < plan.n; i++)
            if (strcmp(w->nodes[plan.idx[i]].id, w->c.node) == 0) return plan.idx[i];
    }
    return plan.n ? plan.idx[0] : -1;
}

static int chosen_leader_for(const pw *w, const prow *row) {
    if (w->c.blend[0]) return blend_leader(w);
    const int self = w->n ? 0 : -1;
    const nlist plan = plan_nodes(w);
    if (!w->c.leaderPicked || !w->c.node[0]) {
        const int best = row ? best_leader_for(w, row) : best_leader(w);
        if (best >= 0) return best;
        if (!plan.n || nlist_has(&plan, self)) return self;
        int v[MAXN];
        memcpy(v, plan.idx, sizeof(int) * (size_t)plan.n);
        stable_sort(w, v, plan.n, cmp_memfree_desc, NULL);
        return v[0];
    }
    const int chosen = node_index(w, w->c.node);
    if (chosen < 0) return self;
    if (!nlist_has(&plan, chosen)) {
        if (!plan.n) return self;
        int v[MAXN];
        memcpy(v, plan.idx, sizeof(int) * (size_t)plan.n);
        stable_sort(w, v, plan.n, cmp_memfree_desc, NULL);
        return v[0];
    }
    return chosen;
}

static int chosen_leader(const pw *w) {
    return chosen_leader_for(w, NULL);
}

static int fitting_leader(pw *w, int chosen);

static bool choice_same(const pchoice *a, const pchoice *b) {
    if (strcmp(a->selected, b->selected) || strcmp(a->blend, b->blend) || strcmp(a->placement, b->placement)
        || a->members_all != b->members_all || a->nmembers != b->nmembers || strcmp(a->node, b->node)
        || a->leaderPicked != b->leaderPicked || a->streamRun != b->streamRun || a->ctxRun != b->ctxRun)
        return false;
    for (int i = 0; i < a->nmembers; i++) if (strcmp(a->members[i], b->members[i])) return false;
    return true;
}

static int leader_node(pw *w) {
    if (w->lead_known && choice_same(&w->lead_for, &w->c)) return w->lead_was;
    int lead = chosen_leader(w);
    if (lead >= 0 && strcmp(w->c.placement, "pipeline") == 0) {
        const int fit = fitting_leader(w, lead);
        if (fit >= 0) lead = fit;
    }
    w->lead_for = w->c;
    w->lead_was = lead;
    w->lead_known = true;
    return lead;
}

static const char *picked_leader_id(pw *w) {
    const int chosen = chosen_leader(w);
    const int lead = leader_node(w);
    if (lead >= 0 && (!w->c.leaderPicked || w->c.blend[0] || (chosen >= 0 && lead != chosen)))
        return w->nodes[lead].id;
    const nlist plan = plan_nodes(w);
    const int asked = node_index(w, w->c.node);
    if (asked >= 0 && !nlist_has(&plan, asked)) return lead >= 0 && nlist_has(&plan, lead) ? w->nodes[lead].id : NULL;
    return w->c.node[0] ? w->c.node : NULL;
}

static bool streams_offered(const prow *r) {
    const famrule *rule = family_rule(row_arch(r));
    return r && !(rule && rule->streaming == 0);
}

static bool split_refuses_pipeline_streaming(const pw *w, const prow *r) {
    const famrule *rule = family_rule(row_arch(r));
    return rule && rule->pipelineStreaming == 0 && strcmp(w->c.placement, "pipeline") == 0
        && plan_nodes(w).n > 1;
}
static bool helper_refuses_streaming(const prow *r) {
    const famrule *rule = family_rule(row_arch(r));
    return rule && rule->pipelineStreaming == 0;
}

static bool tensor_refuses_streaming(const pw *w, const prow *r) {
    return strcmp(w->c.placement, "tensor") == 0 && plan_nodes(w).n > 1 &&
           strcmp(row_arch(r), "hy_v4_flash") == 0;
}

static bool node_holds_slice_of(const pw *w, const prow *row, const pnode *n) {
    if (!w || !row || !n) return false;
    if (n->self) return jv_is_true(RG(row, "sliced"));
    const jv *sh = RG(row, "slicedHolders");
    for (int i = 0; i < jv_len(sh); i++) {
        if (strcmp(jv_s(jv_get(jv_at(sh, i), "nodeId")), n->id) == 0) return true;
    }
    const jv *pay = peer_payload(w, topo_peer(w, n->id)).j;
    const jv *sliced = jv_get(pay, "slicedHere");
    for (int i = 0; i < jv_len(sliced); i++) {
        if (strcmp(jv_s(jv_at(sliced, i)), row->id) == 0) return true;
    }
    return false;
}

static bool row_sliced_only(const pw *w, const prow *row) {
    if (!row || !row->j) return false;
    if (jv_is_true(jv_get(row->j, "onDisk"))) return false;
    const jv *holders = jv_get(row->j, "holders");
    if (jv_is_arr(holders) && jv_len(holders) > 0) return false;
    if (jv_is_true(jv_get(row->j, "sliced"))) return true;
    const jv *sh = jv_get(row->j, "slicedHolders");
    if (jv_is_arr(sh) && jv_len(sh) > 0) return true;
    if (!w) return false;
    for (int i = 0; i < w->n; i++) {
        if (!w->nodes[i].self && node_holds_slice_of(w, row, &w->nodes[i])) return true;
    }
    return false;
}

static bool sliced_only_pipeline(const pw *w) {
    return strcmp(w->c.placement, "pipeline") == 0 && plan_nodes(w).n > 1;
}

static bool launch_streams_offered(const pw *w, const prow *r) {
    if (strcmp(w->c.placement, "single") != 0 && plan_nodes(w).n >= 2 &&
        !strcmp(row_arch(r), "qwen4exp")) return false;
    return streams_offered(r) && (!row_sliced_only(w, r) || sliced_only_pipeline(w)) &&
           !split_refuses_pipeline_streaming(w, r) && !tensor_refuses_streaming(w, r) &&
           !(strcmp(w->c.placement, "helper") == 0 && plan_nodes(w).n > 1 && helper_refuses_streaming(r));
}

static bool row_streams(const pw *w, const prow *row) {
    if (!launch_streams_offered(w, row)) return false;
    if (w->c.streamRun >= 0 && !strcmp(row->id, w->c.selected)) return w->c.streamRun == 1;
    return jv_is_true(RG(row, "ssdStreaming"));
}

static const char *explicit_stream_refusal(const pw *w, const prow *row) {
    if (!row || w->c.streamRun != 1 || strcmp(row->id, w->c.selected)) return NULL;
    if (!streams_offered(row)) return "This model doesn't support SSD streaming.";
    if (strcmp(w->c.placement, "single") != 0 && plan_nodes(w).n >= 2 &&
        !strcmp(row_arch(row), "qwen4exp"))
        return "Qwen3.8 doesn't support SSD streaming with Pipeline, Tensor or Co-Prefill.";
    if (split_refuses_pipeline_streaming(w, row))
        return "DeepSeek V4.1 doesn't support SSD streaming in Pipeline mode.";
    if (tensor_refuses_streaming(w, row))
        return "HY4-Flash does not support SSD streaming in Tensor mode.";
    if (row_sliced_only(w, row) && !sliced_only_pipeline(w))
        return "Streaming from disk needs Pipeline mode or the whole model on one Mac, and this model is split across Macs.";
    if (!strcmp(w->c.placement, "helper") && plan_nodes(w).n > 1 && !strcmp(row_arch(row), "deepseek4"))
        return "DeepSeek V4 does not support SSD streaming with Co-Prefill.";
    return NULL;
}

static bool run_streams(const pw *w) {
    prow rb;
    return row_streams(w, selected_row(w, &rb));
}

static const double TAIL_LAYER_FACTOR = 1.7;
static const double HEAD_LAYERS = 1;
static const double BUFFER_BYTES_PER_TOKEN = 8 * 1024;
static const double KV_BYTES_PER_LAYER_PER_1K = 1.6 * 1024 * 1024;

static double machine_buffers_bytes(double ctx) {
    const double by = BUFFER_BYTES_PER_TOKEN * fmax(0, Z(ctx));
    return fmax(32.0 * 1024 * 1024, by);
}

static double SK(const jv *sh, const char *key) { return Z(M(jv_get(sh, key))); }
static const jv *SA(const jv *sh, const char *key) {
    const jv *a = jv_get(sh, key);
    return jv_is_arr(a) ? a : NULL;
}
static double SAT(const jv *a, int i) { return a && i >= 0 && i < jv_len(a) ? jv_num(jv_at(a, i), 0) : 0; }
static bool SA_HAS(const jv *a, int v) {
    for (int i = 0; a && i < jv_len(a); i++) if ((int)jv_num(jv_at(a, i), -1) == v) return true;
    return false;
}

typedef struct {
    double hc, embd, topk, used, loraQ, head, headDim, idxHeadDim, idxHead, outGroup, loraO, expert, ffExp, vocab;
    int layers;
    const jv *kvSrc, *idxSrc, *engram, *ratios;
} v41_shape;

static bool v41_shape_read(v41_shape *s, const jv *sh) {
    memset(s, 0, sizeof(*s));
    s->hc = SK(sh, "hc_mult");
    s->embd = SK(sh, "hidden_size");
    s->topk = SK(sh, "index_topk");
    s->used = SK(sh, "num_experts_per_tok");
    s->loraQ = SK(sh, "q_lora_rank");
    s->head = SK(sh, "num_attention_heads");
    s->headDim = SK(sh, "head_dim");
    s->idxHeadDim = SK(sh, "index_head_dim");
    s->idxHead = SK(sh, "index_n_heads");
    s->outGroup = SK(sh, "o_groups");
    s->loraO = SK(sh, "o_lora_rank");
    s->expert = SK(sh, "n_routed_experts");
    s->ffExp = SK(sh, "moe_intermediate_size");
    s->vocab = SK(sh, "vocab_size");
    s->layers = (int)SK(sh, "num_hidden_layers");
    s->kvSrc = SA(sh, "kv_source_layer_ids");
    s->idxSrc = SA(sh, "index_source_layer_ids");
    s->engram = SA(sh, "engram.layer_ids");
    s->ratios = SA(sh, "compress_ratios");
    return s->hc > 0 && s->embd > 0 && s->head > 0 && s->headDim > 0 && s->expert > 0 && s->vocab > 0 &&
           s->layers > 0 && jv_len(s->kvSrc) > 0 && s->idxSrc && s->engram && jv_len(s->ratios) == s->layers;
}

enum { V41_ENGRAM_COLS = 24, V41_ENGRAM_DIM = 256, V41_COMP_ROW = 288, V41_KEY_ROW = 68, V41_GRAPH_STRUCT = 51792,
       V41_BLOCK_MASK_LAYER = 20,
       V41_DSPARK_TARGETS = 3, V41_STREAM_BATCH_ROWS = 8,
       V41_PREFILL_STORAGE_FIELDS = 28, V41_PREFILL_ALIAS_FIELDS = 10 };

static int v41_owner(const v41_shape *s, int il) {
    int o = -1;
    for (int i = 0; i < jv_len(s->kvSrc); i++) if (il >= (int)SAT(s->kvSrc, i)) o = i;
    return o;
}
static bool v41_owner_used(const v41_shape *s, int o, int start, int end) {
    for (int il = start; il <= end; il++) if (v41_owner(s, il) == o) return true;
    return false;
}

static double ds41_e4m3_bytes(const v41_shape *s, int start, int end) {
    const double ec = (double)V41_ENGRAM_COLS * V41_ENGRAM_DIM, er = (s->hc + 1) * s->embd;
    const double qc = s->loraQ, qr = s->idxHead * s->idxHeadDim;
    double bytes = 0;
    for (int il = start; il <= end && il < s->layers; il++) {
        bytes += s->embd * s->expert * 2;
        if (SA_HAS(s->engram, il)) bytes += ec * er + floor(ec / 32) * floor(er / 32) * 4;
        if (SA_HAS(s->idxSrc, il)) bytes += qc * qr + floor(qc / 32) * floor(qr / 32) * 4;
    }
    return bytes;
}

static double fdiv(double a, double b) { return floor(a / b); }

static double ds41_cache_bytes(const v41_shape *s, double ctx, int start, int end) {
    double cacheBytes = 0;
    for (int o = 0; o < jv_len(s->kvSrc); o++) {
        const double ratio = SAT(s->ratios, (int)SAT(s->kvSrc, o));
        if (ratio > 0 && v41_owner_used(s, o, start, end)) cacheBytes += (fdiv(ctx, ratio) + 1) * (V41_COMP_ROW + V41_KEY_ROW);
    }
    return cacheBytes;
}

static double ds41_prefill_cap(double ctx) { return fmin(ctx, ctx < 8192 ? 2048 : ctx < 16384 ? 4096 : 8192); }

#define BF16(x) fdiv((x) + 1, 2)
#define BITS(x) fdiv((x) + 31, 32)

static double ds41_carry_cap(const v41_shape *s, double ctx) {
    const double rowBytes = (BF16(s->hc * s->embd) + s->hc + 24 + s->topk + BITS(fdiv(ctx + 7, 8))) * 4;
    double cap = fdiv(3 * GIB, rowBytes);
    cap = fmin(fmin(cap, 32768), ctx);
    cap -= fmod(cap, 2048);
    return cap > ds41_prefill_cap(ctx) ? cap : 0;
}

static double ds41_packed_bytes(double prefillCap) {
    return prefillCap >= 512 ? (prefillCap > 4096 ? 512.0 : 256.0) * 1024 * 1024 : 0;
}

static double ds41_workspace_floats(const v41_shape *s, double ctx, int end) {
    const double prefillCap = ds41_prefill_cap(ctx), carryCap = ds41_carry_cap(s, ctx);
    const double blockCols = end >= V41_BLOCK_MASK_LAYER ? fdiv(ctx + 7, 8) : 1;
    const double R = s->hc * s->embd, HQ = s->head * s->headDim, MID = s->used * s->ffExp;
    const double ENGRAM = (double)V41_ENGRAM_COLS * V41_ENGRAM_DIM, engramRows = carryCap ? carryCap : prefillCap;
    const double storage[] = {
        R, s->hc, s->topk, s->used, R, 24, 24, s->loraQ, HQ, s->headDim, s->headDim,
        s->idxHeadDim, s->headDim, s->headDim, s->idxHead * s->idxHeadDim, s->idxHead,
        HQ, s->outGroup * s->loraO, s->embd, 24, s->embd, s->embd, s->expert, s->expert,
        s->used, MID, blockCols, ENGRAM,
    };
    double floats = 0;
    for (size_t i = 0; i < sizeof(storage) / sizeof(*storage); i++) floats += storage[i] * prefillCap;
    floats += (BF16(R) + s->hc + 24 + s->topk + BITS(blockCols)) * carryCap;
    return floats + engramRows * ENGRAM + engramRows;
}

static double ds41_shared_bytes(const v41_shape *s, double ctx, int end) {
    return ds41_workspace_floats(s, ctx, end) * 4 + ds41_packed_bytes(ds41_prefill_cap(ctx));
}

static double ds41_graph_bytes(const v41_shape *s, double ctx, int start, int end) {
    const double prefillCap = ds41_prefill_cap(ctx), carryCap = ds41_carry_cap(s, ctx);
    const double mask = fdiv(ctx + 7, 8);
    double floats = (double)(end - start + 1) * 128 * 512;
    for (int o = 0; o < jv_len(s->kvSrc); o++) if (v41_owner_used(s, o, start, end)) floats += 2 * 512;
    const double cacheBytes = ds41_cache_bytes(s, ctx, start, end);
    double compF16Rows = 0;
    for (int o = 0; o < jv_len(s->kvSrc); o++) {
        const double ratio = SAT(s->ratios, (int)SAT(s->kvSrc, o));
        if (ratio > 0 && v41_owner_used(s, o, start, end)) compF16Rows = fmax(compF16Rows, fdiv(ctx, ratio) + 1);
    }
    for (int il = start; il <= end; il++) if (SA_HAS(s->engram, il)) floats += 2.0 * s->embd * s->hc;
    const double R = s->hc * s->embd, HQ = s->head * s->headDim, MID = s->used * s->ffExp;
    const double ENGRAM = (double)V41_ENGRAM_COLS * V41_ENGRAM_DIM;
    const double src = ctx, rows = prefillCap;
    const double packedIndex = floor(((rows + fdiv(src + 63, 64)) * 4 + 255) / 256) * 256
        + rows * 32 * 128 * 2 + fdiv(src + 63, 64) * 64 * 128 * 2;
    const double scratch[] = {
        fdiv(prefillCap + 3, 4), R, R, R, 24, 24, 24, 4, s->embd, s->embd, s->embd,
        s->loraQ, HQ, s->headDim, s->headDim, (prefillCap + 128) * s->headDim,
        s->headDim, s->headDim, s->idxHead * s->idxHeadDim, s->idxHeadDim, s->idxHead,
        32 * ctx, s->topk, fdiv(packedIndex, 4), s->topk * s->headDim,
        32 * mask, 32 * 2048, mask, HQ, s->outGroup * s->loraO, s->expert, s->expert, s->used, s->used,
        MID, MID, MID, s->used * s->embd, s->embd, s->ffExp, s->ffExp, s->ffExp, s->embd,
        2 * ENGRAM, (s->hc + 1) * s->embd, s->vocab,
        compF16Rows * fdiv(s->headDim, 2),
    };
    for (size_t i = 0; i < sizeof(scratch) / sizeof(*scratch); i++) floats += scratch[i];
    floats += ds41_workspace_floats(s, ctx, end);
    floats += prefillCap * 512;
    floats += (carryCap ? carryCap : prefillCap) * 2 * V41_ENGRAM_COLS;
    if (carryCap > prefillCap) floats += (carryCap - prefillCap) * 2 * V41_ENGRAM_COLS;
    const double sort = 32 * ctx * 2 * 4;
    return floats * 4 + cacheBytes + V41_GRAPH_STRUCT + s->vocab * 4 + ds41_packed_bytes(prefillCap) + sort;
}

static double ds41_q4_bytes(double cols, double rows) {
    return rows * fdiv(cols, 32) * 18;
}

static double ds41_dfly_q4_bytes(const v41_shape *s) {
    const double E = s->embd, HQ = s->head * s->headDim, low = s->outGroup * s->loraO;
    const double groupIn = fdiv(HQ, s->outGroup);
    return ds41_q4_bytes(E, s->vocab)
        + 2 * ds41_q4_bytes(2 * E, E) + ds41_q4_bytes(E, E)
        + ds41_q4_bytes(2 * E, s->loraQ) + ds41_q4_bytes(s->loraQ, HQ)
        + ds41_q4_bytes(2 * E, s->headDim) + ds41_q4_bytes(low, E)
        + ds41_q4_bytes(groupIn, low);
}

#undef BF16
#undef BITS

typedef struct {
    double embd, head, headKv, headDim, latent, ffExp, expert, used, vocab, window;
    int layers;
    const jv *sliding;
} muse_shape;

static bool muse_shape_read(muse_shape *s, const jv *sh) {
    memset(s, 0, sizeof(*s));
    s->embd = SK(sh, "embedding_length");
    s->head = SK(sh, "attention.head_count");
    s->headKv = SK(sh, "attention.head_count_kv");
    s->headDim = SK(sh, "attention.key_length");
    s->latent = SK(sh, "moe_latent_size");
    s->ffExp = SK(sh, "expert_feed_forward_length");
    s->expert = SK(sh, "expert_count");
    s->used = SK(sh, "expert_used_count");
    s->vocab = SK(sh, "tokens");
    s->window = SK(sh, "attention.sliding_window");
    s->layers = (int)SK(sh, "block_count");
    s->sliding = SA(sh, "attention.sliding_window_pattern");
    return s->embd > 0 && s->head > 0 && s->headKv > 0 && s->headDim > 0 && s->expert > 0 && s->vocab > 0 &&
           s->window > 0 && s->layers > 0 && jv_len(s->sliding) == s->layers;
}

enum { MU_PREFILL_CAP = 2048 };

static double muse_cache_bytes(const muse_shape *s, double ctx, int start, int end) {
    const double ring = 2.0 * s->window, KD = s->headKv * s->headDim;
    double caches = 0;
    for (int il = start; il <= end; il++) caches += 2 * KD * (SAT(s->sliding, il) != 0 ? ring : ctx) * 2;
    return caches;
}

static double muse_graph_bytes(const muse_shape *s, double ctx, int start, int end) {
    const double ring = 2.0 * s->window;
    const double rows = fmin(fmin(MU_PREFILL_CAP, s->window), ctx);
    const double E = s->embd, QD = s->head * s->headDim, KD = s->headKv * s->headDim;
    const double LAT = s->latent, FF = s->ffExp, NE = s->expert, K = s->used;
    const double caches = muse_cache_bytes(s, ctx, start, end);
    double scratch = rows * 4;
    scratch += rows * E * 4 * 7;
    scratch += rows * QD * 4 * 4;
    scratch += rows * KD * 4 * 3;
    scratch += rows * NE * 4;
    scratch += rows * K * 8;
    scratch += rows * LAT * 4 * 3;
    scratch += rows * K * FF * 4;
    scratch += rows * K * LAT * 4;
    scratch += NE * rows * K * 4 + NE * 4;
    scratch += rows * ring * 2;
    scratch += E * 4 + s->vocab * 4;
    return caches + scratch;
}

static double muse_shared_bytes(const muse_shape *s, double ctx) {
    const double rows = fmin(fmin(MU_PREFILL_CAP, s->window), ctx);
    return muse_graph_bytes(s, ctx, 0, -1) - rows * 2.0 * s->window * 2 - s->embd * 4 - s->vocab * 4;
}

typedef struct {
    double embd, head, headKv, headDim, ffDense, ffShared, ffExp, expert, used, vocab, window, chunk;
    int layers, globalPeriod, leadDense;
} ergo_shape;

static bool ergo_shape_read(ergo_shape *s, const jv *sh) {
    memset(s, 0, sizeof(*s));
    s->embd = SK(sh, "embedding_length");
    s->head = SK(sh, "attention.head_count");
    s->headKv = SK(sh, "attention.head_count_kv");
    s->headDim = SK(sh, "attention.key_length");
    s->ffDense = SK(sh, "feed_forward_length");
    s->ffShared = SK(sh, "expert_shared_feed_forward_length");
    s->ffExp = SK(sh, "expert_feed_forward_length");
    s->expert = SK(sh, "expert_count");
    s->used = SK(sh, "expert_used_count");
    s->vocab = SK(sh, "tokens");
    s->window = SK(sh, "attention.sliding_window");
    s->layers = (int)SK(sh, "block_count");
    s->globalPeriod = (int)SK(sh, "attention.global_period");
    if (s->globalPeriod <= 0) s->globalPeriod = 4;
    s->leadDense = (int)SK(sh, "leading_dense_block_count");
    if (s->leadDense <= 0) s->leadDense = 1;
    return s->embd > 0 && s->head > 0 && s->headKv > 0 && s->headDim > 0 && s->ffDense > 0 &&
           s->ffShared > 0 && s->ffExp > 0 && s->expert > 0 && s->used > 0 && s->vocab > 0 &&
           s->window > 0 && s->layers > 0 && s->leadDense <= s->layers;
}

enum { ERGO_PREFILL_CAP = 2048, ERGO_MAX_PREFILL_CAP = 8192 };

static double ergo_prefill_cap_for(double chunk, double ctx) {
    double cap = chunk > 0 ? chunk : ERGO_PREFILL_CAP;
    if (cap > ERGO_MAX_PREFILL_CAP) cap = ERGO_MAX_PREFILL_CAP;
    if (cap > ctx) cap = ctx;
    if (cap < 1) cap = 1;
    return floor(cap);
}

static bool ergo_layer_is_sliding(const ergo_shape *s, int il) {
    return s->globalPeriod > 0 && (il + 1) % s->globalPeriod != 0;
}

static double ergo_layer_kv_cap(const ergo_shape *s, int il, double ctx, double cap) {
    if (!ergo_layer_is_sliding(s, il)) return ctx;
    return fmin(s->window + cap, ctx);
}

static double ergo_workspace_row_floats(const ergo_shape *s) {
    const double E = s->embd, D = s->headDim, QD = s->head * D, KD = s->headKv * D;
    const double maxmid = fmax(s->ffDense, fmax(s->ffShared, s->ffExp));
    return 6 * E + 3 * QD + 2 * KD + maxmid + s->used * E + 4 * s->used + s->expert + D;
}

static double ergo_cache_bytes(const ergo_shape *s, double ctx, int start, int end) {
    const double c = fmax(1, floor(Z(ctx))), cap = ergo_prefill_cap_for(s->chunk, c);
    const double kvDim = s->headKv * s->headDim;
    double caches = 0;
    for (int il = start; il <= end; il++)
        caches += 4.0 * kvDim * ergo_layer_kv_cap(s, il, c, cap);
    return caches;
}

static double ergo_shared_bytes(const ergo_shape *s, double ctx) {
    const double c = fmax(1, floor(Z(ctx))), cap = ergo_prefill_cap_for(s->chunk, c);
    return cap * ergo_workspace_row_floats(s) * 4.0;
}

static double ergo_graph_bytes(const ergo_shape *s, double ctx, int start, int end) {
    return ergo_cache_bytes(s, ctx, start, end) + ergo_shared_bytes(s, ctx) + s->vocab * 4.0;
}

typedef struct {
    double embd, head, headKv, headDim, ffDense, ffShared, ffExp, expert, used, latent, vocab;
    double idxHead, idxDim, topk, qkHeads, vHeads, qkDim, vDim, householder, conv, mtpLayers, chunk;
    int layers;
    const jv *mixerTypes;
} mistral5_shape;

static bool mistral5_shape_read(mistral5_shape *s, const jv *sh) {
    memset(s, 0, sizeof(*s));
    s->embd = SK(sh, "embedding_length");
    s->head = SK(sh, "attention.head_count");
    s->headKv = SK(sh, "attention.head_count_kv");
    s->headDim = SK(sh, "attention.key_length");
    s->ffDense = SK(sh, "feed_forward_length");
    s->ffShared = SK(sh, "expert_shared_feed_forward_length");
    s->ffExp = SK(sh, "expert_feed_forward_length");
    s->expert = SK(sh, "expert_count");
    s->used = SK(sh, "expert_used_count");
    s->latent = SK(sh, "expert_latent_dim");
    s->vocab = SK(sh, "tokens");
    s->idxHead = SK(sh, "attention.indexer.head_count");
    s->idxDim = SK(sh, "attention.indexer.key_length");
    s->topk = SK(sh, "attention.indexer.top_k");
    s->qkHeads = SK(sh, "gdp.n_qk_heads");
    s->vHeads = SK(sh, "gdp.n_v_heads");
    s->qkDim = SK(sh, "gdp.qk_head_dim");
    s->vDim = SK(sh, "gdp.v_head_dim");
    s->householder = SK(sh, "gdp.num_householder");
    s->conv = SK(sh, "gdp.conv_kernel");
    s->mtpLayers = SK(sh, "mtp.layers");
    s->layers = (int)SK(sh, "block_count");
    s->mixerTypes = SA(sh, "layer_mixer_types");
    return s->embd > 0 && s->head > 0 && s->headKv > 0 && s->headDim > 0 && s->ffDense > 0 &&
           s->ffShared > 0 && s->ffExp > 0 && s->expert > 0 && s->used > 0 && s->latent > 0 &&
           s->vocab > 0 && s->idxHead > 0 && s->idxDim > 0 && s->topk > 0 &&
           s->qkHeads > 0 && s->vHeads > 0 && s->qkDim > 0 && s->vDim > 0 &&
           s->householder > 0 && s->conv >= 2 && s->layers > 0 &&
           jv_len(s->mixerTypes) >= s->layers;
}

static double mistral5_prefill_cap_for(double chunk, double ctx, bool streamed) {
    double cap = chunk > 0 ? chunk : (streamed ? 2048.0 : 4096.0);
    if (cap > ctx) cap = ctx;
    if (cap < 1.0) cap = 1.0;
    return floor(cap);
}

static double mistral5_align64(double n) {
    return ceil(n / 64.0) * 64.0;
}

static double mistral5_workspace_floats(const mistral5_shape *s, double T, double ctx) {
    const double E = s->embd;
    const double qdim = s->qkHeads * s->qkDim;
    const double kdim = qdim * s->householder;
    const double vdim = s->vHeads * s->vDim * s->householder;
    const double odim = s->vHeads * s->vDim;
    const double qdimMqa = s->head * s->headDim;
    const double kvdimMqa = s->headKv * s->headDim;
    const double idxQ = s->idxHead * s->idxDim;
    const double idxRows = T < 512.0 ? (T < 32.0 ? 32.0 : T) : 512.0;
    double total = 0;
    total += mistral5_align64(T < 32.0 ? 32.0 : T);
    total += 6.0 * mistral5_align64(T * E);
    total += mistral5_align64(T * 3.0 * E);
    total += mistral5_align64(T * qdimMqa);
    total += mistral5_align64(8.0 * s->head * 128.0 * (2.0 + s->headDim));
    total += 2.0 * mistral5_align64(T * qdim);
    total += 2.0 * mistral5_align64(T * kdim);
    total += 2.0 * mistral5_align64(T * vdim);
    total += 2.0 * mistral5_align64(T * s->vHeads);
    total += 2.0 * mistral5_align64(T * s->vHeads * s->householder);
    total += 3.0 * mistral5_align64(T * odim);
    total += 2.0 * mistral5_align64(T * qdimMqa);
    total += 2.0 * mistral5_align64(T * kvdimMqa);
    total += mistral5_align64(T * E);
    total += mistral5_align64(T * idxQ);
    total += 2.0 * mistral5_align64(T * s->idxDim);
    total += mistral5_align64(T * s->idxHead);
    total += mistral5_align64(idxRows * ctx);
    total += mistral5_align64(T * s->topk);
    total += mistral5_align64(T);
    total += mistral5_align64(T * s->ffDense);
    total += mistral5_align64(T * s->ffShared);
    total += 2.0 * mistral5_align64(T * E);
    total += 3.0 * mistral5_align64(T * s->latent);
    total += mistral5_align64(T * s->used * s->latent);
    total += mistral5_align64(T * s->ffExp);
    total += mistral5_align64(T * s->used * s->ffExp);
    total += mistral5_align64(T * s->expert);
    total += 2.0 * mistral5_align64(T * s->used);
    total += mistral5_align64(32.0 * s->vocab);
    total += 2.0 * mistral5_align64(T * s->expert);
    total += 2.0 * mistral5_align64(T * s->latent);
    total += 4.0 * mistral5_align64(T * E);
    total += mistral5_align64(T * 2.0 * E);
    total += mistral5_align64(T + 8.0 * 16.0);
    total += mistral5_align64(s->vocab);
    total += mistral5_align64(32.0);
    total += mistral5_align64(floor((s->vocab + 4095.0) / 4096.0) * 4.0);
    return total;
}

static double mistral5_shared_bytes(const mistral5_shape *s, double ctx, bool streamed) {
    const double c = fmax(1.0, floor(Z(ctx)));
    const double cap = mistral5_prefill_cap_for(s->chunk, c, streamed);
    return mistral5_workspace_floats(s, cap, c) * 4.0;
}

static double mistral5_cache_bytes(const mistral5_shape *s, double ctx, int start, int end) {
    const double c = fmax(1.0, floor(Z(ctx)));
    const double qdim = s->qkHeads * s->qkDim;
    const double kdim = qdim * s->householder;
    const double vdim = s->vHeads * s->vDim * s->householder;
    const double gdpMult = 1.0 + (s->mtpLayers > 0 ? 7.0 : 0.0);
    const double gdpPerLayer = gdpMult * ((s->conv - 1.0) * (qdim + kdim + vdim) * 4.0 +
                                          s->vHeads * s->vDim * s->qkDim * 4.0);
    const double mqaPerLayer = c * (2.0 * s->headKv * s->headDim * 2.0 + s->idxDim * 4.0);
    int nGdp = 0, nMqa = 0;
    for (int il = start; il <= end; il++) {
        if (SAT(s->mixerTypes, il) == 1) nGdp++;
        else nMqa++;
    }
    if (s->mtpLayers > 0 && end + 1 == s->layers) nMqa += (int)s->mtpLayers;
    const double swFloats = (s->embd + 63.0) + (8.0 + 1.0 + 63.0) + (8.0 + 63.0) + (4.0 + 63.0);
    return nGdp * gdpPerLayer + nMqa * mqaPerLayer + swFloats * 4.0;
}

static double mistral5_graph_bytes(const mistral5_shape *s, double ctx, int start, int end, bool streamed) {
    return mistral5_cache_bytes(s, ctx, start, end) + mistral5_shared_bytes(s, ctx, streamed);
}

typedef struct {
    double embd, head, headMax, headDim, valueDim, loraQ, kvLora, rot, latent, ffExp, ffDense, leadDense, expert,
        used, vocab, window, pool, hc, idxHead, idxDim, kpool, pleCols, pleDim, pleOut, kvElem, chunk;
    int layers;
    uint32_t raggedMvRows, bf16FallbackOut;
    bool tensor, headWorker, moeTiles, moeNax, serialLists, rowdot, raggedSmall, raggedTail;
    bool paddedTail;
    bool topkRankCheck;
    const jv *heads, *sliding, *sparse, *ple;
} hy4_shape;

static bool hy4_shape_read(hy4_shape *s, const jv *sh) {
    memset(s, 0, sizeof(*s));
    s->kvElem = 2;
    s->raggedMvRows = 8;
    s->moeTiles = s->moeNax = s->rowdot = true;
    s->raggedSmall = s->raggedTail = true;
    s->paddedTail = true;
    const jv *heads = SA(sh, "attention.head_count");
    s->heads = heads;
    s->embd = SK(sh, "embedding_length");
    s->head = heads ? SAT(heads, 0) : 0;
    for (int i = 0; heads && i < jv_len(heads); i++) s->headMax = fmax(s->headMax, SAT(heads, i));
    s->headDim = SK(sh, "attention.key_length_mla");
    s->valueDim = SK(sh, "attention.value_length_mla");
    s->loraQ = SK(sh, "attention.q_lora_rank");
    s->kvLora = SK(sh, "attention.kv_lora_rank");
    s->rot = SK(sh, "rope.dimension_count");
    s->latent = SK(sh, "expert_latent_length");
    s->ffExp = SK(sh, "expert_feed_forward_length");
    s->ffDense = SK(sh, "feed_forward_length");
    s->leadDense = SK(sh, "leading_dense_block_count");
    s->expert = SK(sh, "expert_count");
    s->used = SK(sh, "expert_used_count");
    s->vocab = SK(sh, "vocab_size");
    s->window = SK(sh, "attention.sliding_window");
    s->pool = SK(sh, "attention.indexer.top_k");
    s->hc = SK(sh, "hyper_connection.count");
    s->idxHead = SK(sh, "attention.indexer.head_count");
    s->idxDim = SK(sh, "attention.indexer.key_length");
    s->kpool = SK(sh, "attention.indexer.kpool");
    const double pleHeads = SK(sh, "ple.heads_per_ngram");
    s->pleCols = (SK(sh, "ple.ngram_size") - 1) * pleHeads;
    s->pleDim = SK(sh, "embedding_length_per_layer_input");
    s->pleOut = pleHeads * s->pleDim * 20;
    s->ple = SA(sh, "ple.layers");
    s->layers = (int)SK(sh, "block_count") - (int)SK(sh, "nextn_predict_layers");
    s->sliding = SA(sh, "attention.sliding_window_pattern");
    s->sparse = SA(sh, "attention.indexer.types");
    return s->embd > 0 && s->head > 0 && s->headDim > 0 && s->valueDim > 0 && s->loraQ > 0 && s->kvLora > 0 &&
           s->rot > 0 && s->ffDense > 0 && s->expert > 0 && s->vocab > 0 &&
           s->window > 0 && s->pool > 0 && s->hc > 0 && s->layers > 0 && s->idxHead > 0 &&
           s->idxDim > 0 && s->kpool > 0 &&
           jv_len(s->sliding) >= s->layers && jv_len(s->sparse) >= s->layers;
}

static double hy4_prefill_cap_for(double chunk, double ctx) {
    double cap = chunk <= 0 ? 2048 : chunk < 128 ? 128 : chunk > 4096 ? 4096 : floor(chunk);
    while (cap > 128 && cap > ctx) cap = floor(cap / 2);
    return cap;
}

static double hy4_prefill_cap(const hy4_shape *s, double ctx) {
    return hy4_prefill_cap_for(s->chunk, ctx);
}

static bool hy4_engram_layer(const hy4_shape *s, int il) {
    for (int i = 0; s->ple && i < jv_len(s->ple); i++)
        if ((int)SAT(s->ple, i) == il) return true;
    return false;
}

enum { HY4_BATCH_ROWS = 16 };

static double hy4_moe_scratch_bytes(const hy4_shape *s, uint32_t rows) {
    if (rows < 96 || !s->moeTiles) return 0;
    const uint32_t ff = (uint32_t)s->ffExp, experts = (uint32_t)s->expert, slots = (uint32_t)s->used;
    const uint64_t grouped = ds4_moe_exact_grouped_scratch_bytes(rows, ff, ff, experts, slots);
    if (!s->moeNax) return grouped;
    const uint64_t nax = ds4_moe_exact_nax_scratch_bytes(rows, ff, ff, ff, experts, slots, s->tensor, !s->serialLists);
    return s->tensor ? grouped + nax : (nax > grouped ? nax : grouped);
}

static double hy4_prefill_half_bytes(const hy4_shape *s, uint32_t rows, int start, int end) {
    const bool ragged = rows < 192 ? s->raggedSmall : s->raggedTail;
    const uint32_t denseRows = ragged && rows > s->raggedMvRows ? rows : rows - rows % 32;
    const bool mixedHeads = rows >= 96 && s->rowdot;
    const bool denseTail = s->paddedTail && rows >= 193;
    const bool bf16Tail = s->paddedTail && rows >= 33 && s->bf16FallbackOut;
    if (!denseRows && !mixedHeads && !bf16Tail) return 0;
    uint32_t dense = (uint32_t)(start < s->leadDense ? fmax(s->embd, s->ffDense) : s->embd), head = 0;
    uint32_t tailIn = 0, tailOut = 0;
    for (int il = start; il <= end; il++) {
        const double nh = s->heads && il < jv_len(s->heads) ? SAT(s->heads, il) : s->head;
        if (!s->headWorker) dense = (uint32_t)fmax(dense, nh * s->valueDim);
        if (mixedHeads) head = (uint32_t)fmax(head, nh * s->kvLora);
        const uint32_t headsOut = (uint32_t)(nh * s->headDim);
        const uint32_t ff = (uint32_t)(il < s->leadDense ? s->ffDense : s->ffExp);
        if (denseTail) {
            tailOut = (uint32_t)fmax(tailOut, fmax(headsOut, ff));
            if (hy4_engram_layer(s, il)) tailOut = (uint32_t)fmax(tailOut, s->pleOut);
        } else if (bf16Tail) {
            const uint32_t emb = (uint32_t)s->embd, q = (uint32_t)s->loraQ, kv = (uint32_t)(s->kvLora + s->rot);
            const uint32_t dims[][2] = {
                {s->headWorker ? 0 : (uint32_t)(nh * s->valueDim), emb},
                {emb, headsOut}, {q, headsOut}, {emb, q}, {emb, kv}, {emb, ff}, {ff, emb},
                {emb, SAT(s->sparse, il) ? (uint32_t)s->idxDim : 0},
                {q, SAT(s->sparse, il) ? (uint32_t)(s->idxHead * s->idxDim) : 0},
            };
            for (size_t i = 0; i < sizeof(dims) / sizeof(*dims); i++) {
                const uint32_t in = dims[i][0], out = dims[i][1];
                if (!in || !out || in % 32 || out % 64 || out >= s->bf16FallbackOut) continue;
                if (in > tailIn) tailIn = in;
                if (out > tailOut) tailOut = out;
            }
        }
    }
    return ds4_prefill_half_activation_bytes(denseRows, dense, head ? rows : 0, head, head) +
           ds4_prefill_padded_tail_bytes(denseTail ? dense : tailIn, tailOut);
}

static double hy4_process_bytes(const hy4_shape *s, double ctx, int start, int end) {
    const uint32_t rows = (uint32_t)fmax(0, fmin(ctx, hy4_prefill_cap(s, ctx)));
    uint32_t sparse = 0;
    for (int il = start; il <= end; il++) sparse += SAT(s->sparse, il) != 0;
    const uint32_t pools = (uint32_t)fmax(0, ceil(ctx / s->kpool));
    const uint32_t top = (uint32_t)fmax(0, fmin(pools, floor(s->pool / s->kpool) - 1));
    const uint64_t topk = ds4_hy4_topk_process_bytes(pools, top, rows, sparse, s->topkRankCheck);
    return topk + hy4_prefill_half_bytes(s, rows, start, end) +
           (end >= s->leadDense ? hy4_moe_scratch_bytes(s, rows) : 0);
}

static double hy4_session_scratch_bytes(const hy4_shape *s, double ctx, int start, int end) {
    const double T = hy4_prefill_cap(s, ctx), E = s->embd, HC = s->hc, NH = s->headMax, D = s->headDim;
    const double LQ = s->loraQ, KV = s->kvLora, R = s->rot, K = s->used, FF = s->ffExp;
    const double ffw = start < s->leadDense ? s->ffDense : FF;
    const double eng = s->pleCols * s->pleDim;
    double modules = 0;
    bool sparse = false;
    for (int il = start; il <= end; il++) {
        sparse = sparse || SAT(s->sparse, il) != 0;
        modules += hy4_engram_layer(s, il) ? 1 : 0;
    }
    double b = T * HC * E * 2 + T * 2 * HC + T * E * 2 + T * LQ * 2 + T * NH * D * 2 + T * NH * KV * 2 +
               T * (KV + R) + T * KV + T * R + T * NH * s->valueDim + T * E +
               T * s->expert * 2 + T * K * 2 + T * FF * 2 + T * ffw * 3 + T * E * 2;
    b += modules * (T * s->pleCols * 2 + T * eng + T);
    b += T * eng + T * E * (HC + 1) + T * HC + T * E + T + T * K * FF + HY4_BATCH_ROWS * s->vocab;
    if (sparse)
        b += T * s->idxDim * 3 + T * s->idxHead * s->idxDim + T * s->idxHead + T * ceil(ctx / s->kpool) +
             2 * T * s->pool;
    b += T * 3 * 2 + s->vocab;
    return b * 4 + T * ds4_moe_exact_compact_row_bytes((uint32_t)FF);
}

static double hy4_cache_bytes(const hy4_shape *s, double ctx, int start, int end) {
    const double cap = hy4_prefill_cap(s, ctx);
    const double pool = ceil(ctx / s->kpool), row = s->kvLora + s->rot;
    double caches = 0;
    for (int il = start; il <= end; il++) {
        if (SAT(s->sparse, il) != 0)
            caches += ctx * row * s->kvElem + pool * s->idxDim * 4 + s->kpool * 2 * s->idxDim * 4;
        else
            caches += fmin(s->window + cap, ctx) * row * s->kvElem;
    }
    return caches;
}

static double hy4_graph_bytes(const hy4_shape *s, double ctx, int start, int end) {
    return hy4_cache_bytes(s, ctx, start, end) + hy4_session_scratch_bytes(s, ctx, start, end) +
           hy4_process_bytes(s, ctx, start, end);
}

static double hy4_shared_bytes(const hy4_shape *s, double ctx, int start, int end) {
    return hy4_session_scratch_bytes(s, ctx, start, end) + hy4_process_bytes(s, ctx, start, end) - s->vocab * 4;
}

static double hy4_xin_bytes(const hy4_shape *s, double cap) {
    return cap * s->ffExp * 4 + ceil(cap * s->used * 4 / 256) * 256 + cap * s->used * 4;
}

static double hy4_tp_bytes(const hy4_shape *s, double ctx, int world, bool experts) {
    if (world < 2) return 0;
    const double cap = hy4_prefill_cap(s, ctx), exact = ds4_moe_exact_compact_row_bytes((uint32_t)s->ffExp);
    const double bounce = fmax(exact, s->embd * 4);
    return cap * (world * bounce + exact) + (experts ? world * hy4_xin_bytes(s, cap) : 0);
}

static double hy4_worker_bytes(const hy4_shape *s, double ctx, int world) {
    const double T = hy4_prefill_cap(s, ctx);
    return T * s->used * s->ffExp * 4 + hy4_moe_scratch_bytes(s, (uint32_t)fmin(ctx, T)) +
           hy4_tp_bytes(s, ctx, world, true);
}

enum { HY4_DFLY_LAYERS = 5, HY4_DFLY_ROWS = 8 };

static double hy4_dfly_bytes(const hy4_shape *s, double ctx, int start, int end) {
    const double B = HY4_DFLY_ROWS, E = s->embd, V = s->vocab, R = s->kpool, F = 4;
    const double sel = fmin(floor(s->pool / R) - 1, ceil(ctx / R)) * R + R;
    double b = B * E * F + B * V * F + B * 4 + floor((V + 4095) / 4096) * 8 + 6 * E * F +
               HY4_DFLY_LAYERS * B * (2 * sel + B) * 4;
    for (int il = start; il <= end; il++)
        if (SAT(s->sparse, il) != 0) b += R * 2 * s->idxDim * F + 2 * B * s->idxDim * F;
    return b;
}

typedef struct {
    bool flash;
    double layers, embd, vocab, head, rot, loraQ, expert, used, ffExp, ffDense, ih, ihd, topk, hc, kvLora, keyMla,
        valueMla, kdaHead, kdaDim, kdaConv, nextn;
    const jv *layerTypes;
} glm_shape;

static bool glm_shape_read(glm_shape *g, const jv *sh, bool flash) {
    memset(g, 0, sizeof(*g));
    g->flash = flash;
    g->layers = SK(sh, "block_count");
    g->embd = SK(sh, "embedding_length");
    g->vocab = SK(sh, "vocab_size");
    g->head = SK(sh, "attention.head_count");
    g->rot = flash ? SK(sh, "attention.rope_dimension_count") : SK(sh, "rope.dimension_count");
    g->loraQ = SK(sh, "attention.q_lora_rank");
    g->expert = SK(sh, "expert_count");
    g->used = SK(sh, "expert_used_count");
    g->ffExp = SK(sh, "expert_feed_forward_length");
    g->ffDense = SK(sh, "feed_forward_length");
    g->ih = SK(sh, "attention.indexer.head_count");
    g->ihd = SK(sh, "attention.indexer.key_length");
    g->topk = SK(sh, "attention.indexer.top_k");
    g->hc = SK(sh, "hyper_connection.count");
    g->kvLora = SK(sh, "attention.kv_lora_rank");
    g->keyMla = flash ? SK(sh, "attention.key_length") : SK(sh, "attention.key_length_mla");
    g->valueMla = flash ? SK(sh, "attention.value_length") : SK(sh, "attention.value_length_mla");
    g->kdaHead = SK(sh, "linear_attention.head_count");
    g->kdaDim = SK(sh, "linear_attention.head_dimension");
    g->kdaConv = SK(sh, "linear_attention.conv_kernel");
    g->nextn = SK(sh, "nextn_predict_layers");
    g->layerTypes = SA(sh, "layer_types");
    return g->layers > 0 && g->embd > 0 && g->vocab > 0 && g->head > 0 && g->kvLora > 0 && g->expert > 0 &&
           g->ih > 0 && g->ihd > 0 && g->topk > 0 &&
           (!flash || (g->hc > 0 && g->kdaHead > 0 && g->kdaDim > 0 && g->kdaConv > 0 &&
                       jv_len(g->layerTypes) == (int)g->layers));
}

static bool glm_kda(const glm_shape *g, int il) {
    return g->flash && il + g->nextn < g->layers && SAT(g->layerTypes, il) == 0;
}

typedef enum { CACHE_LAW, CACHE_GLM_LINEAR, CACHE_GLM_DSA, CACHE_V4, CACHE_QWEN } cache_kind;

enum { PLAN_MAX_LAYERS = 1022, MAX_RULE_CUTS = 64 };

typedef struct {
    bool known, measured;
    int L;
    double sums[PLAN_MAX_LAYERS + 1], payload[GGUF_MAX_LAYERS + 1];
    double streamPayload[GGUF_MAX_LAYERS + 1], narrow[GGUF_MAX_LAYERS + 1];
    double streamEmbed, streamHead, streamNextn, pageBytes, expertUsed, expertCount, streamCache;
    double glmWorkCap;
    bool steering, v4OneTier;
    bool mtpNoPrefix, mtpIndexer, draftCompatible;
    const jv *slotBytes, *sharedPages;
    bool tiedHead;
    bool routedMeasured;
    bool streamMeasured, fullGlm, narrowOff, visionOn, mtpEmbedded;
    double embed, head, resident, embedHeadOverlap, embedPayload, headPayload, payloadOverlap;
    bool v41, muse, hy4, ergo, mistral5;
    double perLayer;
    cache_kind ck;
    const jv *shape;
    int layersAll;
    double kvLora, rot, idx, pool, keyLen, hkv, swa, interval, lead, embd;
    const jv *ratios;
    glm_shape glm;
    v41_shape s41;
    muse_shape mu;
    hy4_shape hy;
    ergo_shape eg;
    mistral5_shape m5;
    double visionFile, visionBytes, drafterBytes;
    double streamDrafterBytes, dsparkLayers, dsparkBlock, dsparkWindow, dsparkMarkov, dsparkTargets;
    double prefillChunk, rawCapOverride;
    bool dspark, v41Dfly, ergoDspark, ergoTpFfnOff, streamGlm;
    int dsparkFirst;
    bool dsparkCapture;
    double glmDraftCap;
    int drafterAt;
    bool drafterOnWorkers;
    bool mtpChain, dfOn, glmDfly, hyExperts;
    struct { double layers, embd, ff, head, headKv, headDim, window, block, targets, selRank, convGroup; } df;
    const jv *capture;
} smodel;

static void stage_cache_shape(smodel *m, const jv *gguf) {
    const jv *sh = jv_get(gguf, "shape");
    if (!jv_is_obj(sh)) return;
    m->shape = sh;
    const char *arch = gguf_family(gguf);
    const bool flash = !strcmp(arch, "glm5-next");
    m->kvLora = SK(sh, "attention.kv_lora_rank");
    m->rot = flash ? SK(sh, "attention.rope_dimension_count") : SK(sh, "rope.dimension_count");
    m->idx = SK(sh, "attention.indexer.key_length");
    m->pool = SK(sh, "attention.indexer.pool_size");
    m->keyLen = SK(sh, "attention.key_length");
    m->hkv = SK(sh, "attention.head_count_kv");
    m->swa = SK(sh, "attention.sliding_window");
    m->interval = SK(sh, "full_attention_interval");
    m->lead = SK(sh, "leading_dense_block_count");
    m->embd = SK(sh, "embedding_length");
    m->layersAll = (int)SK(sh, "block_count");
    m->ratios = SA(sh, "attention.compress_ratios");
    if ((flash || !strcmp(arch, "glm-dsa")) && glm_shape_read(&m->glm, sh, flash))
        m->ck = flash ? CACHE_GLM_LINEAR : CACHE_GLM_DSA;
    else if (!strcmp(arch, "deepseek4") && m->keyLen > 0 && jv_len(m->ratios) > 0)
        m->ck = CACHE_V4;
    else if (!strcmp(arch, "qwen4exp") && m->keyLen > 0 && m->hkv > 0 && m->interval > 0)
        m->ck = CACHE_QWEN;
}

static void stage_model(smodel *m, double bytes, int blocks, const jv *gguf) {
    memset(m, 0, sizeof(*m));
    const int L = blocks > 0 ? blocks : 0;
    m->L = L;
    stage_cache_shape(m, gguf);
    const char *arch = gguf_family(gguf);
    m->v41 = strcmp(arch, "deepseek41") == 0 && v41_shape_read(&m->s41, m->shape) && m->s41.layers == L;
    m->muse = strcmp(arch, "muse-spark") == 0 && muse_shape_read(&m->mu, m->shape) && m->mu.layers == L;
    m->hy4 = strcmp(arch, "hy_v4_flash") == 0 && hy4_shape_read(&m->hy, m->shape) && m->hy.layers == L;
    m->ergo = strcmp(arch, "ergo") == 0 && ergo_shape_read(&m->eg, m->shape) && m->eg.layers == L;
    m->mistral5 = strcmp(arch, "mistral5") == 0 && mistral5_shape_read(&m->m5, m->shape) && m->m5.layers == L;
    const jv *lb = jv_get(gguf, "layerBytes");
    bool every = jv_is_arr(lb) && L && jv_len(lb) == L && L <= PLAN_MAX_LAYERS;
    for (int i = 0; every && i < L; i++) every = jv_num(jv_at(lb, i), 0) > 0;
    const jv *payload = jv_get(gguf, "layerPayloadMin");
    const jv *stream = jv_get(gguf, "layerStreamBytes"), *narrow = jv_get(gguf, "layerNarrowBytes");
    m->slotBytes = jv_get(gguf, "layerExpertSlotBytes");
    m->pageBytes = SK(gguf, "pageBytes");
    m->expertUsed = m->v41 ? m->s41.used : m->ergo ? m->eg.used : m->mistral5 ? m->m5.used : SK(m->shape, "expert_used_count");
    m->expertCount = m->v41 ? m->s41.expert : m->ergo ? m->eg.expert : m->mistral5 ? m->m5.expert : SK(gguf, "expertCount");
    m->streamEmbed = SK(gguf, "streamEmbedBytes");
    m->streamHead = SK(gguf, "streamHeadBytes");
    m->streamNextn = SK(gguf, "streamNextnBytes");
    m->sharedPages = jv_get(gguf, "streamSharedPages");
    m->tiedHead = jv_is_true(jv_get(gguf, "streamTiedHead"));
    if (L > 0 && L <= GGUF_MAX_LAYERS && jv_is_arr(narrow) && jv_len(narrow) == L) {
        for (int i = 0; i < L; i++) m->narrow[i + 1] = m->narrow[i] + SAT(narrow, i);
    }
    m->streamMeasured = strcmp(arch, "hy_v4_flash") != 0 && L > 0 && L <= GGUF_MAX_LAYERS && jv_len(stream) == L &&
                        jv_len(narrow) == L && jv_len(m->slotBytes) == L && m->pageBytes > 0;
    for (int i = 0; m->streamMeasured && i < L; i++) {
        m->streamPayload[i + 1] = m->streamPayload[i] + SAT(stream, i);
        m->routedMeasured |= SAT(m->slotBytes, i) > 0;
    }
    const double overlap = M(jv_get(gguf, "embedHeadOverlapBytes"));
    const bool bounded = L > 0 && L <= GGUF_MAX_LAYERS && jv_is_arr(payload) && jv_len(payload) == L;
    if (bounded) {
        m->embedPayload = fmax(0, M(jv_get(gguf, "embedPayloadBytes")));
        m->headPayload = fmax(0, M(jv_get(gguf, "headPayloadMin")));
        const double smaller = fmin(m->embedPayload, m->headPayload);
        m->payloadOverlap = isnan(overlap) ? smaller : fmin(smaller, fmax(0, overlap));
    }
    if (bounded || every) {
        for (int i = 0; i < L; i++) {
            const double lower = bounded ? fmax(0, jv_num(jv_at(payload, i), 0)) : 0;
            if (bounded) m->payload[i + 1] = m->payload[i] + lower;
            if (every) m->sums[i + 1] = m->sums[i] + fmax(lower, jv_num(jv_at(lb, i), 0));
        }
    }
    if (every) {
        m->embed = fmax(m->embedPayload, Z(M(jv_get(gguf, "embedBytes"))));
        m->head = fmax(m->headPayload, Z(M(jv_get(gguf, "headBytes"))));
        m->resident = Z(M(jv_get(gguf, "residentBytes")));
        m->embedHeadOverlap = fmin(fmin(m->embed, m->head), fmax(0, Z(overlap)));
        m->known = m->measured = true;
        return;
    }
    m->perLayer = L && bytes > 0 ? bytes / L : 0;
    m->known = m->perLayer > 0 || bounded || m->v41 || m->muse || m->hy4 || m->ergo || m->mistral5;
}

typedef enum { DRAFTER_NONE, DRAFTER_EVERY_STAGE, DRAFTER_HEAD_STAGE, DRAFTER_NO_STAGE } drafter_where;

static const jv *companion_gguf(const pw *w, const prow *row, const char *key, const char *path, bool exact) {
    const jv *header = RG(row, key);
    if (header || !path[0]) return header;
    const jv *files = jv_get(w->scan, "files");
    const char *file = exact ? path : base_name(path);
    for (int i = 0; (!exact || path[0] != '/') && i < jv_len(files); i++) {
        const jv *f = jv_at(files, i);
        if (!strcmp(jv_s(jv_get(f, "file")), file)) return jv_get(f, "gguf");
    }
    const jv *models = jv_get(w->registry, "models");
    for (int i = 0; i < jv_len(models); i++) {
        const jv *r = jv_at(models, i);
        const char *listed = jv_s(jv_get(r, "model"));
        if (!strcmp(exact ? listed : base_name(listed), file)) return jv_get(r, "gguf");
    }
    return NULL;
}

static bool env_value(const char *text, const char *name, char *out, size_t cap);

static bool hy4_dfly_configured(const prow *row) {
    if (!row) return false;
    const char *arch = row_arch(row);
    const bool hy4 = !strcmp(arch, "hy_v4_flash");
    const bool glm53 = !strcmp(arch, "glm5-next");
    if (!hy4 && !glm53) return false;
    if (!jv_is_true(RG(row, "dflash")) || !jv_s(RG(row, "mtpModel"))[0]) return false;
    if (glm53) {
        char v[16];
        const char *env = jv_str(RG(row, "extraEnv"));
        if (env_value(env, "DS4_GLM_DFLY2", v, sizeof(v)) && v[0] && !strcmp(v, "0")) return false;
    }
    return hy4 || RG(row, "dflyDraft") != NULL || strstr(jv_s(RG(row, "mtpModel")), "DFly2") != NULL;
}

static int hy4_dfly_tail_limit(const prow *row, int blocks) {
    const jv *shape = RG(row, "dflyDraft");
    const jv *index = SA(shape, "target_index_layers"), *kv = SA(shape, "target_kv_layers");
    const int want = !strcmp(row_arch(row), "glm5-next") ? 3 : HY4_DFLY_LAYERS;
    if (jv_len(index) != want || jv_len(kv) != want) return -1;
    int first = blocks;
    for (int i = 0; i < want; i++) {
        const double a = M(jv_at(index, i)), b = M(jv_at(kv, i));
        if (!(a >= 0 && a < blocks && b >= 0 && b < blocks) || a != floor(a) || b != floor(b)) return -1;
        if (a < first) first = (int)a;
        if (b < first) first = (int)b;
    }
    return first;
}

static double resident_companion_size(const pw *w, const jv *gguf, const char *path) {
    if (gguf) return SK(gguf, "fileBytes");
    const jv *files = jv_get(w->scan, "files");
    const char *file = base_name(path);
    for (int i = 0; file[0] && i < jv_len(files); i++) {
        const jv *f = jv_at(files, i);
        if (!strcmp(jv_s(jv_get(f, "file")), file)) return SK(f, "bytes");
    }
    return 0;
}

static bool dflash_shape_read(smodel *m, const jv *sh) {
    m->df.layers = SK(sh, "block_count");
    m->df.embd = SK(sh, "embedding_length");
    m->df.ff = SK(sh, "feed_forward_length");
    m->df.head = SK(sh, "attention.head_count");
    m->df.headKv = SK(sh, "attention.head_count_kv");
    m->df.headDim = SK(sh, "attention.key_length");
    m->df.window = SK(sh, "attention.sliding_window");
    m->df.block = SK(sh, "block_size");
    m->capture = SA(sh, "target_layer_ids");
    m->df.targets = jv_len(m->capture);
    m->df.selRank = SK(sh, "selector.rank");
    m->df.convGroup = SK(sh, "conv.group_size");
    return m->df.layers > 0 && m->df.embd > 0 && m->df.block > 0 && m->df.headKv > 0 && m->df.headDim > 0 &&
           m->df.targets > 0 && m->df.convGroup > 0;
}

static bool capture_ids_valid(const jv *ids, int n, int trunk);

static bool ergo_dspark_shape_read(smodel *m, const jv *dg, const jv *sh) {
    m->df.layers = SK(sh, "block_count");
    m->df.embd = SK(sh, "embedding_length");
    m->df.ff = SK(sh, "feed_forward_length");
    m->df.head = SK(sh, "attention.head_count");
    m->df.headKv = SK(sh, "attention.head_count_kv");
    m->df.headDim = SK(sh, "attention.key_length");
    m->df.window = SK(sh, "attention.sliding_window");
    m->df.block = SK(sh, "block_size");
    m->capture = SA(sh, "target_layer_ids");
    m->df.targets = jv_len(m->capture);
    m->dsparkMarkov = SK(sh, "markov.rank");
    if (!(m->dsparkMarkov > 0)) m->dsparkMarkov = SK(sh, "markov_rank");
    const double mask = jv_num(jv_get(sh, "mask_token_id"), -1);
    return m->df.layers >= 1 && m->df.layers <= 8 && m->df.targets >= 1 && m->df.targets <= 8 &&
        m->df.block >= 2 && m->df.block <= 15 && m->df.ff > 0 &&
        m->df.embd == m->eg.embd && SK(sh, "target_embedding_length") == m->eg.embd &&
        SK(sh, "vocab_size") == m->eg.vocab && SK(sh, "target_layer_count") == m->L &&
        mask >= 0 && mask < m->eg.vocab &&
        m->df.head > 0 && m->df.headKv > 0 && fmod(m->df.head, m->df.headKv) == 0 &&
        m->df.headDim >= 64 && m->df.headDim <= 1024 && fmod(m->df.headDim, 64) == 0 &&
        m->dsparkMarkov >= 4 && m->dsparkMarkov <= 512 && fmod(m->dsparkMarkov, 4) == 0 &&
        capture_ids_valid(m->capture, (int)m->df.targets, m->L) &&
        SK(dg, "dflashRmsEpsilon") > 0 && SK(dg, "dflashRopeBase") > 0;
}

enum { GLM_FULL_ATTENTION_ROWS = 4096, GLM53_PREFILL_CHUNK_TOKENS = 8192 };

static bool hy4_workers_expert_only(const prow *row) {
    const char *v = jv_s(RG(row, "tpAttnSplit"));
    return strcmp(v, "on") != 0 && strcmp(v, "true") != 0 && strcmp(v, "1") != 0;
}

static bool env_value(const char *text, const char *name, char *out, size_t cap);
static double engine_size_bytes(const jv *raw);

static bool hy4_env_flag(const char *env, const char *name, bool fallback) {
    char v[16];
    return env_value(env, name, v, sizeof(v)) && v[0] ? strcmp(v, "0") != 0 : fallback;
}

static bool hy4_per_row_experts(const prow *row) {
    return gguf_arch_is_hy4(row_arch(row)) && engine_hy4_per_row_experts(jv_str(RG(row, "extraEnv")));
}

static void hy4_topk_settings(hy4_shape *s, const char *env) {
    char value[1];
    s->topkRankCheck = env_value(env, "DS4_METAL_TOPK_RANK_CHECK", value, sizeof(value)) &&
                      !env_value(env, "DS4_METAL_DISABLE_TOPK_RANK", value, sizeof(value));
}

static bool stream_dflash_shape(const smodel *m, const jv *dg, const jv *shape) {
    const double top = SK(shape, "selector.top_k");
    const double mask = jv_num(jv_get(shape, "mask_token_id"), -1);
    return m->df.layers >= 1 && m->df.layers <= 8 && m->df.targets >= 1 && m->df.targets <= 8 &&
        m->df.block >= 2 && m->df.block <= 16 && m->df.ff > 0 && m->df.selRank > 0 &&
        top >= 1 && top <= 16 && mask >= 0 && mask < SK(shape, "vocab_size") &&
        m->df.head > 0 && fmod(m->df.head, m->df.headKv) == 0 &&
        m->df.headDim <= 1024 && fmod(m->df.headDim, 64) == 0 &&
        fmod(m->df.embd, m->df.convGroup) == 0 && SK(shape, "conv.kernel_size") == 2 &&
        !(jv_is_true(jv_get(shape, "attention.causal")) || SK(shape, "attention.causal") > 0) &&
        SK(dg, "dflashRmsEpsilon") > 0 && SK(dg, "dflashRopeBase") > 0;
}

static bool capture_ids_valid(const jv *ids, int n, int trunk) {
    if (n < 1 || jv_len(ids) != n) return false;
    double prev = -1;
    for (int i = 0; i < n; i++) {
        const double l = jv_num(jv_at(ids, i), -1);
        if (l <= prev || l >= trunk || l != floor(l)) return false;
        prev = l;
    }
    return true;
}

static bool stream_uses_sessions(const smodel *m) {
    return m && !m->hy4 && m->streamMeasured;
}

static bool row_uses_stream_sessions(const prow *row) {
    if (!row || !row->gguf || !strcmp(row_arch(row), "hy_v4_flash")) return false;
    const int L = (int)row_blocks(row);
    const jv *stream = jv_get(row->gguf, "layerStreamBytes");
    const jv *narrow = jv_get(row->gguf, "layerNarrowBytes");
    const jv *slots = jv_get(row->gguf, "layerExpertSlotBytes");
    return L > 0 && L <= GGUF_MAX_LAYERS && jv_len(stream) == L &&
           jv_len(narrow) == L && jv_len(slots) == L && SK(row->gguf, "pageBytes") > 0;
}

static bool streamed_drafter_default_arch(const char *arch) {
    return arch && (!strcmp(arch, "muse-spark") ||
                    !strcmp(arch, "glm-dsa") || !strcmp(arch, "ergo"));
}

static void stage_companions(smodel *m, const pw *w, const prow *row, bool streamed) {
    if (!row) return;
    const char *arch = row_arch(row), *extra = jv_s(RG(row, "extraEnv"));
    m->fullGlm = !strcmp(arch, "glm-dsa");
    m->streamGlm = m->fullGlm || !strcmp(arch, "glm5-next");
    const bool mtp = m->streamGlm && jv_is_true(RG(row, "mtp"));
    m->mtpChain = mtp && !m->fullGlm;
    char env[32];
    m->narrowOff = env_value(extra, "DS4_METAL_DISABLE_NARROW_WEIGHTS", env, sizeof(env));
    const unsigned cap = env_value(extra, "DS4_GLM53_PREFILL_CHUNK", env, sizeof(env)) ? (unsigned)strtoul(env, NULL, 10) : 0;
    m->glmDraftCap = cap >= 2048 && cap <= 8192 && cap % 256 == 0 ? cap : GLM53_PREFILL_CHUNK_TOKENS;
    const unsigned work = env_value(extra, "DS4_GLM53_WORK_CAP", env, sizeof(env)) ? (unsigned)strtoul(env, NULL, 10) : 0;
    m->glmWorkCap = work >= 4096 && work <= 8192 && work % 256 == 0 ? work : 0;
    m->mtpNoPrefix = env_value(extra, "DS4_GLM_DISABLE_MTP_SPEC_PREFIX", env, sizeof(env));
    m->mtpIndexer = env_value(extra, "DS4_GLM_MTP_DRAFT_TOPK", env, sizeof(env)) && !strcmp(env, "1");
    m->v4OneTier = env_value(extra, "DS4_TP_PREFILL_HALVES", env, sizeof(env)) && !strcmp(env, "0");
    m->ergoTpFfnOff = !hy4_env_flag(extra, "DS4_ERGO_TP_FFN_SPLIT", true);
    double visionCache = 512 * 1048576.0;
    const char *args = jv_s(RG(row, "extraArgs"));
    if (streamed && args[0]) {
        argv_list words = { 0 };
        argv_add_words(&words, args);
        for (int i = 0; i + 1 < words.count; i++) {
            if (!strcmp(words.word[i], "--dir-steering-file")) m->steering = words.word[++i][0] != '\0';
            else if (!strcmp(words.word[i], "--image-cache")) {
                const jv raw = { .t = JV_STR, .s = words.word[++i] };
                visionCache = engine_size_bytes(&raw);
            }
        }
        argv_free(&words);
    }
    const jv *cache = RG(row, "ssdStreamingCacheExperts");
    m->streamCache = INFINITY;
    if (jv_is_str(cache)) {
        const char *s = jv_s(cache);
        char *end;
        const double count = strtod(s, &end);
        if (end != s && *end) m->streamCache = OR(engine_size_bytes(cache), INFINITY);
        else if (end != s && count > 0) m->streamCache = -count;
    }
    m->prefillChunk = Z(M(RG(row, "prefillChunk")));
    if (m->prefillChunk <= 0 && env_value(extra, "DS4_METAL_PREFILL_CHUNK", env, sizeof(env))) {
        const long v = strtol(env, NULL, 10);
        m->prefillChunk = v > 0 ? v : -1;
    }
    if (env_value(extra, "DS4_METAL_GRAPH_RAW_CAP", env, sizeof(env)))
        m->rawCapOverride = strtol(env, NULL, 10);
    const char *vision = jv_s(RG(row, "vision"));
    if (vision[0]) {
        const bool exact = streamed && stream_uses_sessions(m);
        const jv *v = companion_gguf(w, row, "visionGguf", vision, exact);
        m->visionOn = true;
        m->visionFile = exact ? SK(v, "fileBytes") : resident_companion_size(w, v, vision);
        m->visionBytes = SK(v, "mappedTensorBytes");
        if (m->visionBytes > 0) m->visionBytes += visionCache;
    }
    m->hyExperts = hy4_workers_expert_only(row);
    if (m->ergo) m->eg.chunk = Z(M(RG(row, "prefillChunk")));
    if (m->mistral5) m->m5.chunk = Z(M(RG(row, "prefillChunk")));
    if (m->hy4) {
        m->hy.kvElem = switch_is_on(RG(row, "hy4KvF32")) ? 4 : 2;
        m->hy.chunk = Z(M(RG(row, "prefillChunk")));
        const char *env = jv_str(RG(row, "extraEnv"));
        m->hy.moeTiles = hy4_env_flag(env, "DS4_HY4_MOE_TILES", true) &&
                         !engine_hy4_per_row_experts(env);
        m->hy.moeNax = hy4_env_flag(env, "DS4_HY4_MOE_NAX", true);
        m->hy.rowdot = hy4_env_flag(env, "DS4_HY4_ROWDOT_MM", true);
        hy4_topk_settings(&m->hy, env);
        m->hy.serialLists = hy4_env_flag(env, "DS4_METAL_MOE_LISTS_SERIAL", false);
        char kernel[32];
        const bool forced = env_value(env, "DS4_CORE_MM_KERNEL", kernel, sizeof(kernel));
        const bool forcedStaged = forced && !strcmp(kernel, "staged");
        const bool staged = !forced || forcedStaged;
        const bool tail = hy4_env_flag(env, "DS4_CORE_MM_TAIL", true);
        m->hy.raggedSmall = staged && hy4_env_flag(env, "DS4_CORE_MM_STAGED_SMALL", true);
        m->hy.raggedTail = staged && tail;
        m->hy.paddedTail = tail && !forcedStaged;
        if (m->hy.paddedTail && hy4_env_flag(env, "DS4_GLM53_BF16_CORE", true) &&
            hy4_env_flag(env, "DS4_GLM53_BF16_NARROW_CORE", true)) {
            if (env_value(env, "DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE", kernel, sizeof(kernel)) ||
                env_value(env, "DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI", kernel, sizeof(kernel))) {
                m->hy.bf16FallbackOut = UINT32_MAX;
            } else if (env_value(env, "DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK", kernel, sizeof(kernel))) {
                m->hy.bf16FallbackOut = env_value(env, "DS4_METAL_GLM53_BF16_SPLITK_MAX_ROWS", kernel, sizeof(kernel)) &&
                    kernel[0] ? (uint32_t)strtoul(kernel, NULL, 10) : 512;
            }
        }
        if (env_value(env, "DS4_METAL_Q8_MV_EXT_MAX_TOKENS", kernel, sizeof(kernel))) {
            char *end;
            errno = 0;
            const unsigned long long limit = strtoull(kernel, &end, 10);
            if (end != kernel && !*end && errno != ERANGE && limit >= 2 && limit < 8)
                m->hy.raggedMvRows = (uint32_t)limit;
        }
    }
    const bool stream_env_set = env_value(extra, "DS4_STREAMED_DRAFTERS", env, sizeof(env));
    if (streamed && (stream_env_set ? strcmp(env, "1") != 0 :
                                     !streamed_drafter_default_arch(arch))) {
        m->mtpEmbedded = mtp;
        return;
    }
    const char *drafter = jv_s(RG(row, "mtpModel"));
    const jv *dg = companion_gguf(w, row, "drafterGguf", drafter, streamed);
    const jv *shape = jv_get(dg, "shape");
    const char *draftArch = jv_s(jv_get(dg, "arch"));
    if ((m->streamGlm || !strcmp(arch, "muse-spark")) && jv_is_true(RG(row, "dflash"))) {
        m->drafterAt = DRAFTER_EVERY_STAGE;
        m->drafterOnWorkers = true;
        if (!streamed && hy4_dfly_configured(row)) {
            m->glmDfly = true;
            m->mtpChain = false;
            m->dfOn = false;
        } else {
            m->dfOn = !strcmp(draftArch, "dflash2") && dflash_shape_read(m, shape);
        }
    } else if (!streamed && hy4_dfly_configured(row)) {
        m->drafterAt = DRAFTER_EVERY_STAGE;
        m->drafterOnWorkers = true;
        m->dfOn = m->hy4;
    } else if (!strcmp(arch, "deepseek41") && jv_is_true(RG(row, "dflash"))) {
        m->drafterAt = DRAFTER_HEAD_STAGE;
        m->drafterOnWorkers = false;
        m->v41Dfly = true;
    } else if (!strcmp(arch, "deepseek4") && jv_is_true(RG(row, "dspark"))) {
        m->drafterAt = DRAFTER_HEAD_STAGE;
        m->drafterOnWorkers = true;
    } else if (m->ergo && jv_is_true(RG(row, "dspark"))) {
        m->drafterAt = DRAFTER_EVERY_STAGE;
        m->drafterOnWorkers = false;
        m->ergoDspark = !strcmp(draftArch, "dspark") && ergo_dspark_shape_read(m, dg, shape);
        m->draftCompatible = m->ergoDspark;
    } else if (!strcmp(arch, "deepseek4") && jv_is_true(RG(row, "mtp"))) {
        m->drafterAt = DRAFTER_NO_STAGE;
        m->drafterOnWorkers = true;
    }
    if (m->dfOn && !m->hy4) {
        const double embd = m->muse ? m->mu.embd : m->glm.embd;
        const double vocab = m->muse ? m->mu.vocab : m->glm.vocab;
        m->draftCompatible = m->df.embd == embd && SK(shape, "target_embedding_length") == embd &&
            SK(shape, "vocab_size") == vocab && SK(shape, "target_layer_count") == m->L &&
            capture_ids_valid(m->capture, (int)m->df.targets, m->L) && stream_dflash_shape(m, dg, shape);
    }
    m->mtpEmbedded = mtp && m->drafterAt == DRAFTER_NONE;
    if (!streamed && m->drafterAt != DRAFTER_NONE)
        m->drafterBytes = hy4_dfly_configured(row) && SK(RG(row, "dflyDraft"), "fileBytes") > 0
            ? SK(RG(row, "dflyDraft"), "fileBytes")
            : resident_companion_size(w, dg, drafter);
    m->streamDrafterBytes = fmax(0, Z(M(jv_get(dg, "mappedTensorBytes"))));
    m->dsparkFirst = m->L - 1;
    m->dspark = m->drafterAt == DRAFTER_HEAD_STAGE;
    if (m->dspark) {
        if (!strcmp(arch, "deepseek41") && m->v41Dfly) {
            m->dsparkLayers = SK(shape, "block_count");
            m->dsparkBlock = SK(shape, "block_size");
            const jv *ids = SA(shape, "target_kv_layers");
            m->dsparkCapture = capture_ids_valid(ids, V41_DSPARK_TARGETS, m->L);
            if (m->dsparkCapture) m->dsparkFirst = (int)SAT(ids, 0);
            m->draftCompatible = !strcmp(draftArch, "dfly2") && SK(shape, "embedding_length") == m->s41.embd &&
                m->dsparkLayers == V41_DSPARK_TARGETS && m->dsparkBlock >= 2 && m->dsparkBlock <= V41_STREAM_BATCH_ROWS &&
                m->dsparkCapture;
        } else {
            const jv *ds = jv_get(dg, "dspark");
            m->dsparkLayers = SK(ds, "stages");
            m->dsparkBlock = SK(ds, "block");
            m->dsparkMarkov = SK(ds, "markov");
            m->dsparkTargets = SK(ds, "targets");
            const jv *ids = jv_get(ds, "captureLayers");
            m->dsparkCapture = capture_ids_valid(ids, (int)m->dsparkTargets, m->L);
            if (m->dsparkCapture) m->dsparkFirst = (int)SAT(ids, 0);
            m->draftCompatible = m->dsparkCapture && m->dsparkLayers >= 3 && m->dsparkBlock >= 2 &&
                m->dsparkBlock <= 16 && m->dsparkMarkov > 0;
        }
    }
}

static void stage_without_drafter(smodel *m) {
    m->drafterAt = DRAFTER_NONE;
    m->dfOn = false;
    m->ergoDspark = false;
    m->glmDfly = false;
    m->mtpChain = false;
}

static void stage_streamed(smodel *m) {
    stage_without_drafter(m);
}

static bool glm_pipe_mtp_preferred(const prow *row) {
    if (hy4_dfly_configured(row)) return false;
    const char *env = row ? jv_str(RG(row, "extraEnv")) : NULL;
    char v[16];
    if (env_value(env, "DS4_GLM_PIPE_MTP", v, sizeof(v)) && v[0] && !strcmp(v, "0")) return false;
    if (env_value(env, "DS4_GLM_MTP_DEPTH", v, sizeof(v)) && v[0] && atoi(v) < 1) return false;
    return true;
}

static void stage_pipeline_companions(smodel *m, const prow *row, bool streamed) {
    if (streamed && !stream_uses_sessions(m)) stage_streamed(m);
    else if (!strcmp(row_arch(row), "glm-dsa")) stage_without_drafter(m);
    else if (streamed) m->mtpChain = false;
    else if (m->glm.flash && m->mtpChain) {
        if (glm_pipe_mtp_preferred(row)) {
            m->drafterAt = DRAFTER_NONE;
            m->dfOn = false;
        } else {
            m->mtpChain = false;
        }
    }
}

static void stage_helper_companions(smodel *m, bool streamed) {
    if (streamed && !stream_uses_sessions(m)) stage_streamed(m);
    else stage_without_drafter(m);
    m->visionOn = false;
    m->visionFile = 0;
    m->visionBytes = 0;
}

static double stage_companion_bytes(const smodel *m, int from, bool tail) {
    double b = from == 0 && m->visionOn ? m->visionFile + 512 * 1048576.0 : 0;
    if (!m->fullGlm && ((m->ergoDspark && from == 0) ||
                        (!m->ergoDspark && (m->drafterAt == DRAFTER_EVERY_STAGE ||
                                            (m->drafterAt == DRAFTER_HEAD_STAGE && tail)))))
        b += m->drafterBytes;
    return b;
}

static double whole_companion_bytes(const smodel *m, bool tensor) {
    double b = m->visionOn ? m->visionFile + 512 * 1048576.0 : 0;
    if (m->drafterAt != DRAFTER_NONE && (!tensor || (!m->fullGlm && m->drafterOnWorkers))) b += m->drafterBytes;
    return b;
}

static bool stage_has_overhead(const smodel *m) {
    return m->measured && (m->v41 || m->muse || m->hy4 || m->ergo || m->mistral5);
}

static double stage_weight_minimum(const smodel *m, int from, int to, bool output) {
    if (from < 0 || to < from - 1 || to >= GGUF_MAX_LAYERS) return 0;
    return m->payload[to + 1] - m->payload[from] + (from == 0 ? m->embedPayload : 0)
        + (output ? m->headPayload : 0) - (from == 0 && output ? m->payloadOverlap : 0);
}

static double stage_weights(const smodel *m, int from, int to, bool tail, bool coordinator) {
    if (from < 0 || to >= m->L || to < from - 1) return 0;
    const bool embeds = from == 0 || (tail && (m->drafterAt == DRAFTER_HEAD_STAGE ||
                                               (m->hy4 && m->dfOn) ||
                                               (m->mistral5 && m->m5.mtpLayers > 0) ||
                                               (m->glm.flash && (m->glmDfly || (m->mtpChain && !m->dfOn)))));
    const bool output = tail || (!m->hy4 && coordinator);
    const double nextn = tail && ((m->glm.flash && m->mtpChain && !m->dfOn) || (m->mistral5 && m->m5.mtpLayers > 0)) && m->resident > 0
        ? fmax(0.0, m->resident - (m->sums[m->L] + m->embed + m->head)) : 0;
    const double estimate = m->measured
        ? m->sums[to + 1] - m->sums[from] + (embeds ? m->embed : 0) + nextn
          + (output ? m->head : 0) - (from == 0 && output ? m->embedHeadOverlap : 0)
        : m->perLayer * (to - from + 1) * (tail ? TAIL_LAYER_FACTOR : 1) + (tail ? m->perLayer * HEAD_LAYERS : 0);
    return fmax(estimate, stage_weight_minimum(m, from, to, output));
}

static double muse_narrow_bytes(const smodel *m, int from, int to) {
    if (!m || !m->muse || m->narrowOff || from < 0 || to < from || to >= m->L || to >= GGUF_MAX_LAYERS) return 0;
    return m->narrow[to + 1] - m->narrow[from];
}

static double stage_overhead(const smodel *m, int from, int to, double ctx) {
    if (m->v41) return ds41_graph_bytes(&m->s41, ctx, from, to) + ds41_e4m3_bytes(&m->s41, from, to) + 2 * GIB;
    if (m->hy4) return hy4_graph_bytes(&m->hy, ctx, from, to) + 2 * GIB;
    if (m->ergo) return ergo_graph_bytes(&m->eg, ctx, from, to) + 2 * GIB;
    if (m->mistral5) return mistral5_graph_bytes(&m->m5, ctx, from, to, false) + 2 * GIB;
    return muse_graph_bytes(&m->mu, ctx, from, to) + muse_narrow_bytes(m, from, to) + 2 * GIB;
}

static double stage_caches(const smodel *m, int from, int to, double ctx) {
    const double c = floor(Z(ctx));
    const int all = (m->layersAll > m->L ? m->layersAll : m->L) - 1;
    double b = 0;
    switch (m->ck) {
    case CACHE_GLM_LINEAR: {
        const double pool = m->pool > 0 ? m->pool : 4;
        int a = 0;
        for (int il = from; il <= to; il++) a += SAT(m->glm.layerTypes, il) != 0;
        b = a * c * (m->kvLora + m->rot) * 2 + a * ceil(c / pool) * m->idx * 2 + a * 2.0 * pool * m->idx * 4;
        break;
    }
    case CACHE_GLM_DSA: {
        const int lead = (int)m->lead;
        int ix = 0;
        for (int il = from; il <= to; il++) ix += il < lead || (il >= 6 && (il - 6) % 4 == 0);
        b = (to - from + 1) * c * (m->kvLora + m->rot) * 2 + ix * c * m->idx * 2;
        break;
    }
    case CACHE_V4: {
        const double prefill = c > 4096 ? 4096 : c;
        const double win = fmax(1, fmin(m->swa, c));
        double want = fmin(c, win + prefill);
        want = ceil(want / 256) * 256;
        const double rawCap = fmax(fmin(want, 8192), win);
        b = (all + 1) * rawCap * m->keyLen * 4;
        for (int il = 0; il <= all && il < jv_len(m->ratios); il++) {
            const int r = (int)SAT(m->ratios, il);
            if (r <= 0) continue;
            b += (floor(c / r) + 2) * m->keyLen * 2;
            if (r == 4) b += (floor(c / 4) + 2) * m->idx * 4;
        }
        break;
    }
    case CACHE_QWEN: {
        int n = 0;
        for (int il = 0; il <= all; il++) n += il >= m->L || (il + 1) % (int)m->interval == 0;
        b = n * c * (2 * m->hkv * m->keyLen * 2) + c * 16;
        b += n * (c * m->idx * 4 + (floor(c / 4) + 1) * m->idx * 2);
        break;
    }
    case CACHE_LAW:
        b = KV_BYTES_PER_LAYER_PER_1K * fmax(0, to - from + 1) * fmax(0, c / 1000);
        break;
    }
    return b;
}

typedef struct { double work, ir, cols, sr, br, sel; } glm_rows;

static glm_rows glm_rows_for(const glm_shape *g, double c, double work, double chunk) {
    const double F = 4, pool = 4;
    glm_rows r;
    r.work = fmax(1, fmin(work, c));
    r.ir = c ? fmin(g->flash ? chunk : GLM_FULL_ATTENTION_ROWS, r.work) : 0;
    r.cols = g->flash ? ceil(c / pool) : c;
    r.sr = r.ir && c ? fmax(1, fmin(floor(256.0 * 1048576 / (r.cols * F)), r.ir)) : 0;
    r.br = g->flash ? fmin(r.work, chunk) : (r.ir ? r.ir : r.work);
    if (g->flash) { if (r.ir && r.br > r.ir) r.br = r.ir; if (!r.br) r.br = 1; }
    r.sel = g->flash ? g->topk + pool - 1 : g->topk;
    return r;
}

static glm_rows glm_prefill_rows(const glm_shape *g, double c) {
    const double work = g->flash ? GLM53_PREFILL_CHUNK_TOKENS : GLM_FULL_ATTENTION_ROWS;
    return glm_rows_for(g, c, work, work);
}

static double glm_workspace_rows(const glm_shape *g, double c, glm_rows r) {
    const double F = 4, pool = 4, E = g->embd;
    const double ir = r.ir, br = r.br;
    const double qDim = g->head * g->keyMla, qNope = fmax(0, g->keyMla - g->rot), heads = g->head * g->valueMla;
    const double kvr = g->kvLora + g->rot, dmax = fmax(g->ffDense, g->ffExp), mid = fmax(dmax, g->used * g->ffExp);
    const double qk = g->head * g->kvLora, iq = g->ih * g->ihd;
    double b = 0;
    if (c) {
        b += r.sr * r.cols * F + ir * iq * F + ir * g->ih * F + ir * r.sel * 4;
        if (g->flash) b += ir * g->ihd * F + ir * floor(g->topk / pool) * 4;
        b += 2 * ir * qk * F;
    }
    b += br * g->expert * 2 * F + br * g->used * 4 + br * g->used * F + br * E * 7 * F + br * g->loraQ * 2 * F;
    b += br * qDim * F + br * g->ihd * F + br * kvr * F + br * g->kvLora * F + br * g->head * qNope * F;
    b += br * heads * 2 * F + br * dmax * 2 * F + br * g->ffExp * F + br * mid * F;
    if (g->flash) {
        const double hcDim = g->hc * E, kp = g->kdaHead * g->kdaDim;
        double grown = 1;
        while (grown < br) grown *= 2;
        b += br * heads * 2 + br * E * 2 * 2;
        b += grown * 4 * hcDim * F + grown * 3 * (2 * g->hc + g->hc * g->hc) * F + grown * 6 * kp * F
            + 2 * grown * g->kdaDim * F + grown * g->kdaHead * F + grown * kp * 2;
    }
    return b;
}

static double glm_buffers_rows(const glm_shape *g, int from, int to, double c, glm_rows r) {
    const double F = 4, pool = 4, E = g->embd;
    const double itk = g->flash ? r.work : g->topk;
    const double qDim = g->head * g->keyMla, qNope = fmax(0, g->keyMla - g->rot), heads = g->head * g->valueMla;
    const double kvr = g->kvLora + g->rot, dmax = fmax(g->ffDense, g->ffExp), mid = fmax(dmax, g->used * g->ffExp);
    const double qk = g->head * g->kvLora, blocks = ceil(r.sel / 32), iq = g->ih * g->ihd;
    double b = glm_workspace_rows(g, c, r) + r.br * 4;
    if (c) b += r.cols * F;
    b += 3 * E * F + 2 * g->loraQ * F + qDim * F + g->ihd * F;
    if (g->flash) b += g->ihd * F + floor(g->topk / pool) * 4;
    b += iq * F + g->ih * F + itk * 4 + qk * F + blocks * qk * F + blocks * g->head * 2 * F;
    b += kvr * F + g->kvLora * F + g->head * qNope * F + 2 * heads * F + 6 * E * F + 2 * dmax * F + mid * F;
    b += g->ffExp * F;
    b += g->expert * 2 * F + g->used * 4 + g->used * F + g->vocab * F + g->layers * 64 * g->used * 4;
    if (g->flash) {
        const double blocksUsed = fmax(ceil(fmin(r.sel, 1024) / 32), r.sel > 1024 ? ceil(r.sel / 128) : 0);
        b += 8 * blocksUsed * qk * F + 8 * blocksUsed * g->head * 2 * F;
    }
    if (g->flash) {
        const double hcDim = g->hc * E, kp = g->kdaHead * g->kdaDim;
        int kda = 0;
        for (int il = from; il <= to; il++) kda += glm_kda(g, il);
        b += kda * (3 * (g->kdaConv - 1) * kp + kp * g->kdaDim) * F;
        b += (4 * hcDim + 2 * g->hc * (g->hc + 2) + E + g->hc) * F + (6 * kp + 2 * g->kdaDim + g->kdaHead) * F;
    }
    return b;
}

static double glm_workspace(const glm_shape *g, double c) {
    return glm_workspace_rows(g, c, glm_prefill_rows(g, c));
}

static double glm_buffers(const glm_shape *g, int from, int to, double c) {
    return glm_buffers_rows(g, from, to, c, glm_prefill_rows(g, c));
}

static double qwen_workspace(const smodel *m, double c, double rows) {
    const jv *sh = m->shape;
    const double E = m->embd, hc = SK(sh, "hyper_connection.count"), used = SK(sh, "expert_used_count");
    const double ffExp = SK(sh, "expert_feed_forward_length");
    const double blocks = floor(c / 4) + 1;
    return rows * (12 * hc * E + 24 * E + (used + 1) * (E + 2 * ffExp) + 2 * blocks) * 4;
}

static double qwen_batch_arena(const smodel *m, bool gdn, bool attn) {
    const jv *sh = m->shape;
    const double layers = m->layersAll > m->L ? m->layersAll : m->L;
    const double head_dim = SK(sh, "attention.key_length");
    return 32 * (SK(sh, "vocab_size") + m->embd) * 4
        + (gdn ? (layers + 1) * 64 * 48 : 0)
        + (attn ? layers * 64 * 64 + 32 * SK(sh, "attention.head_count") * 64 * (2 + head_dim) * 4 : 0);
}

static double qwen_frontiers(const smodel *m, double ctx, bool snapshots) {
    return m->embd * SK(m->shape, "hyper_connection.count") * 4 *
           (1 + 4 + (snapshots && ctx >= 2048 ? 8 : 0));
}

static double qwen_prime_scratch(const smodel *m, double cap) {
    const double hc = SK(m->shape, "hyper_connection.count");
    const double rows = fmin(cap, ceil(32 / (hc + 1)));
    return 4 * (m->embd * (1 + hc + 3 * (hc + 1) * rows) + 1);
}

typedef struct { double resident, peak; } qwen_draft_memory;

typedef struct { uint32_t cols, vocab, base; } qwen_output_head;

static qwen_output_head qwen_q8_head(const jv *data) {
    const double type = M(jv_at(data, 0)), cols = M(jv_at(data, 1)), vocab = M(jv_at(data, 2));
    const double base = M(jv_at(data, 3));
    if (type != 8 || !(cols > 0 && cols <= UINT32_MAX) || fmod(cols, 32) ||
        !(vocab > 1 && vocab <= (double)INT32_MAX + 1) || vocab != floor(vocab)) return (qwen_output_head){0};
    return (qwen_output_head){ (uint32_t)cols, (uint32_t)vocab,
                              base > 0 && base < vocab && base == floor(base) ? (uint32_t)base : 0 };
}

static qwen_draft_memory qwen_shortlist(qwen_output_head h, uint32_t rows, uint32_t cap, bool q4) {
    if (!rows || !h.cols) return (qwen_draft_memory){0};
    const double weights = (double)(h.cols / 32u) * rows * (q4 ? 18 : 34);
    const double gpu_ids = cap ? 4.0 * rows : 0, host_ids = 4.0 * cap;
    return (qwen_draft_memory){ weights + host_ids + gpu_ids, weights + host_ids + fmax(weights, gpu_ids) };
}

static qwen_draft_memory qwen_file_shortlist(qwen_output_head h, const char *path, const char *cwd, bool q4) {
    if (!h.cols || !path[0]) return (qwen_draft_memory){0};
    char joined[PATH_MAX];
    if (path[0] != '/' && cwd && cwd[0]) {
        const int len = snprintf(joined, sizeof(joined), "%s/%s", cwd, path);
        if (len < 0 || (size_t)len >= sizeof(joined)) return (qwen_draft_memory){0};
        path = joined;
    }
    const int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return (qwen_draft_memory){0};
    struct stat st;
    FILE *fp = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? fdopen(fd, "r") : NULL;
    if (!fp) { close(fd); return (qwen_draft_memory){0}; }
    uint8_t *seen = calloc(((size_t)h.vocab + 7u) / 8u, 1);
    uint32_t rows = 0;
    long long v;
    while (seen && rows < h.vocab && fscanf(fp, "%lld", &v) == 1) {
        if (v < 0 || v >= h.vocab) continue;
        const uint32_t id = (uint32_t)v;
        const uint8_t bit = (uint8_t)(1u << (id % 8u));
        if (seen[id / 8u] & bit) continue;
        seen[id / 8u] |= bit;
        rows++;
    }
    fclose(fp);
    free(seen);
    if (rows == 0 || rows == h.vocab) return (qwen_draft_memory){0};
    uint64_t cap = 64;
    while (cap < rows) cap *= 2;
    if (cap >= h.vocab) cap = h.vocab - 1;
    return qwen_shortlist(h, rows, (uint32_t)cap, q4);
}

static double stage_buffers(const smodel *m, int from, int to, double ctx) {
    const double c = floor(Z(ctx));
    if ((m->ck == CACHE_GLM_LINEAR || m->ck == CACHE_GLM_DSA) && c > 0) return glm_buffers(&m->glm, from, to, c);
    if (m->ck == CACHE_V4 && c > 0) {
        int minr = 0;
        for (int il = 0; il < jv_len(m->ratios); il++) {
            const int r = (int)SAT(m->ratios, il);
            if (r > 0 && (!minr || r < minr)) minr = r;
        }
        if (!minr) minr = (int)c;
        const bool pro = m->embd == 7168 && m->layersAll == 61;
        const double prefill = c > 4096 ? (pro ? 8192 : 4096) : c;
        return 2 * fmax(2, floor(c / minr) + 2) * prefill * 4 + fmax(2, floor(prefill / minr) + 2) * m->keyLen * 4;
    }
    const jv *sh = m->shape;
    if (m->ck == CACHE_QWEN && c > 0 && SK(sh, "ssm.state_size") > 0) {
        const double linK = SK(sh, "ssm.group_count");
        const double linV = SK(sh, "ssm.time_step_rank"), linD = SK(sh, "ssm.state_size");
        const double linConv = SK(sh, "ssm.conv_kernel");
        const int all = m->layersAll > m->L ? m->layersAll : m->L, nextn = all - m->L;
        int linear = 0;
        for (int il = 0; il < all; il++) linear += il + nextn < all && (il + 1) % (int)m->interval != 0;
        return qwen_workspace(m, c, fmin(8192, c))
            + 3.0 * linear * (linV * linD * linD + (linConv - 1) * (2 * linK * linD + linV * linD)) * 4;
    }
    return machine_buffers_bytes(ctx);
}

static double stage_session_bytes(const smodel *m, int from, int to, double ctx) {
    if (m->measured && m->v41) return ds41_graph_bytes(&m->s41, ctx, from, to);
    if (m->measured && m->muse) return muse_graph_bytes(&m->mu, ctx, from, to);
    if (m->measured && m->hy4) return hy4_graph_bytes(&m->hy, ctx, from, to);
    if (m->measured && m->ergo) return ergo_graph_bytes(&m->eg, ctx, from, to);
    if (m->measured && m->mistral5) return mistral5_graph_bytes(&m->m5, ctx, from, to, false);
    return stage_caches(m, from, to, ctx) + stage_buffers(m, from, to, ctx);
}

static double stage_shared_workspace(const smodel *m, double ctx, bool helper) {
    const double c = floor(Z(ctx));
    if (helper || c <= 0) return 0;
    if (m->ck == CACHE_GLM_LINEAR || m->ck == CACHE_GLM_DSA) return glm_workspace(&m->glm, c);
    if (m->ck == CACHE_QWEN && SK(m->shape, "ssm.state_size") > 0) return qwen_workspace(m, c, fmin(8192, c));
    return 0;
}

enum { GLM_MTP_CHAIN_ROWS = 8 };

static double glm_spec_state_range(const glm_shape *g, int from, int to) {
    const double F = 4, pool = 4, kp = g->kdaHead * g->kdaDim;
    double b = 0;
    for (int il = from; g->flash && il <= to; il++)
        b += glm_kda(g, il) ? 3 * (g->kdaConv - 1) * kp + kp * g->kdaDim : 2 * pool * g->ihd;
    return b * F;
}

static double glm_stash_rows(const glm_shape *g, int from, int to, double rows) {
    const double F = 4, kp = g->kdaHead * g->kdaDim;
    double b = 0;
    for (int il = from; il <= to; il++)
        b += glm_kda(g, il) ? rows * (kp * 5 + g->kdaHead) * F : rows * g->ihd * 2 * F;
    return b;
}

static double glm_kda_spares_range(const glm_shape *g, int from, int to) {
    const double F = 4, kp = g->kdaHead * g->kdaDim;
    double b = 0;
    for (int il = from; g->flash && il <= to; il++)
        if (glm_kda(g, il)) b += 3 * (g->kdaConv - 1) * kp + kp * g->kdaDim;
    return b * F;
}

static double glm_verify_head_rows(const glm_shape *g, double rows) {
    const double F = 4, E = g->embd, V = g->vocab, hc = g->flash ? g->hc : 1;
    return rows * hc * E * F + rows * hc * F + 2 * rows * E * F + rows * V * F + rows * 4
        + floor((V + 4095) / 4096) * 8;
}

static double glm_spec_state(const glm_shape *g) {
    return glm_spec_state_range(g, 0, (int)(g->layers - g->nextn) - 1);
}

static double glm_spec_rows(const glm_shape *g, double rows) {
    const int last = (int)(g->layers - g->nextn) - 1;
    return glm_spec_state(g) + glm_kda_spares_range(g, 0, last) + glm_stash_rows(g, 0, last, rows) +
           glm_verify_head_rows(g, rows);
}

enum { DFLASH_MAX_TOPK = 16, SPEC_WINDOW_CHUNK = 8 };

static double dflash_draft_bytes(const smodel *m, double cap, double target_embd, double vocab) {
    const double F = 4, E = m->df.embd, B = m->df.block, FF = m->df.ff;
    const double kv = m->df.headKv * m->df.headDim, attn = m->df.head * m->df.headDim;
    const double groups = floor(E / m->df.convGroup);
    const double ring = m->df.window ? m->df.window : 4096;
    double b = cap * m->df.targets * target_embd * F + 2 * m->df.layers * ring * kv * F;
    b += 2 * cap * E * F + 2 * cap * kv * F + B * 4 + 3 * B * E * F + B * 4 * groups * F;
    b += 2 * B * attn * F + 2 * B * kv * F + B * E * F + 3 * B * FF * F;
    return b + B * m->df.head * (ring + B) * F + B * vocab * F + B * DFLASH_MAX_TOPK * (F + 4) + B * m->df.selRank * F;
}

static double glm_dflash_stage(const smodel *m, int from, int to) {
    const glm_shape *g = &m->glm;
    const double B = m->df.block;
    return dflash_draft_bytes(m, GLM53_PREFILL_CHUNK_TOKENS, g->embd, g->vocab) + glm_spec_state_range(g, from, to) +
           glm_kda_spares_range(g, from, to) + glm_stash_rows(g, from, to, B) + glm_verify_head_rows(g, B);
}

static double muse_dflash_session(const smodel *m, double ctx) {
    const double cap = fmin(fmin(MU_PREFILL_CAP, m->mu.window), ctx);
    return dflash_draft_bytes(m, cap, m->mu.embd, m->mu.vocab) +
           4 * (fmin(cap, SPEC_WINDOW_CHUNK) * (m->mu.embd + 2 * m->mu.vocab) + m->df.block * m->df.selRank);
}

static double ergo_dspark_draft_bytes(const smodel *m, double cap, double ctx) {
    const double F = 4, E = m->df.embd, B = m->df.block, FF = m->df.ff, V = m->eg.vocab;
    const double kv = m->df.headKv * m->df.headDim, attn = m->df.head * m->df.headDim;
    const double win = m->df.window > 0 ? m->df.window : 4096;
    const double ring = fmin(fmax(1, floor(Z(ctx))), win);
    const double n_partial = ceil(V / 64.0);
    const bool flash = m->df.headDim == 64 || m->df.headDim == 128;
    const double ring_elem = flash ? 2.0 : F;
    double b = cap * m->df.targets * m->eg.embd * F + 2 * m->df.layers * ring * kv * ring_elem;
    b += 2 * cap * E * F + 2 * cap * kv * F + B * 4 + 2 * B * E * F;
    b += 2 * B * attn * F + 2 * B * kv * F + B * E * F + 3 * B * FF * F;
    if (!flash) b += B * m->df.head * (ring + B) * F;
    return b + B * V * F + 4096.0 + n_partial * 2 * F + E * F;
}

static double ergo_dspark_session(const smodel *m, int from, int to, double ctx,
                                  bool pipeline, bool owns, bool tail) {
    if (!m->ergoDspark) return 0;
    const double c = fmax(1, floor(Z(ctx)));
    const double cap = ergo_prefill_cap_for(m->eg.chunk, c);
    const double rows = fmin(cap, SPEC_WINDOW_CHUNK);
    if (!owns) {
        if (!pipeline) return 0;
        int layers = 0;
        for (int i = 0; i < jv_len(m->capture); i++) {
            const double at = SAT(m->capture, i);
            layers += at >= from && at <= to;
        }
        return 4.0 * cap * layers * m->eg.embd + (tail && rows >= 2 ? 4.0 * rows * m->eg.vocab : 0);
    }
    return ergo_dspark_draft_bytes(m, cap, c) +
           (!pipeline && rows >= 2 ? 8.0 * rows * m->eg.vocab
                                   : (tail && rows >= 2 ? 4.0 * rows * m->eg.vocab : 0));
}

static bool stream_drafter_owns(const smodel *m, bool pipeline, bool tensor, bool lead, bool tail) {
    if (m->drafterAt == DRAFTER_NONE || (m->fullGlm && (pipeline || tensor))) return false;
    if (pipeline && m->dspark) return tail;
    if (m->drafterAt == DRAFTER_NO_STAGE) return false;
    if (pipeline && (m->muse || m->streamGlm || m->ergo)) return lead;
    return !tensor || lead;
}

static double v4_prefill(const smodel *m, double ctx) {
    const bool pro = m->embd == 7168 && m->layersAll == 61;
    return m->prefillChunk < 0 ? ctx : fmin(ctx, m->prefillChunk > 0 ? m->prefillChunk : pro && ctx > 4096 ? 8192 : 4096);
}

static double v4_raw_cap(const smodel *m, double ctx, double prefill) {
    const double window = fmax(1, fmin(m->swa, ctx));
    return m->rawCapOverride > 0 ? fmax(window, fmin(8192, fmin(ctx, m->rawCapOverride)))
        : fmax(window, fmin(8192, ceil(fmin(ctx, window + prefill) / 256) * 256));
}

static double stream_drafter_session(const smodel *m, int from, int to, double ctx, bool pipeline, bool owns) {
    if (m->ergoDspark) return ergo_dspark_session(m, from, to, ctx, pipeline, owns, to == m->L - 1);
    if (m->dspark && owns) {
        const double B = m->dsparkBlock;
        if (m->v41) {
            if (!m->v41Dfly) return 0;
            const double D = m->s41.headDim, E = m->s41.embd, NH = m->s41.head, V = m->s41.vocab;
            const double R = V41_STREAM_BATCH_ROWS, ctxMax = 128 + m->s41.topk;
            return B > 0 ? sizeof(void *) * 38 + B * V41_GRAPH_STRUCT +
                (V41_PREFILL_STORAGE_FIELDS + V41_PREFILL_ALIAS_FIELDS) * sizeof(void *) +
                4 * (R * E + V41_DSPARK_TARGETS * R * m->s41.topk + B * D + B * E +
                     8 * E + m->s41.loraQ + 2 * NH * D + m->s41.outGroup * m->s41.loraO + NH + V + 2 * B) +
                ctxMax * D * 2 + ceil(V / 4096) * 16 + 16 : 0;
        }
        if (m->ck != CACHE_V4 || !(B > 0) || m->dsparkTargets <= 0) return 0;
        const double E = m->embd, D = m->keyLen, V = SK(m->shape, "vocab_size");
        const double H = SK(m->shape, "hyper_connection.count"), T = m->dsparkTargets, M = m->dsparkMarkov;
        const double cap = v4_prefill(m, ctx), raw = v4_raw_cap(m, ctx, cap);
        double floats = V + E + M;
        floats += (H + T * E) * (1 + cap) + 2 * E + (B + 1) * T * E + (3 * B + 2) * H * E +
            2 * B + 1 + 1024 + 2 * ceil(V / 64) + m->dsparkLayers * raw * D;
        return 4 * (floats + (B + 1) * V + B * E + E + 3 * M + B);
    }
    if (!m->dfOn || (pipeline && m->fullGlm)) return 0;
    const double cap = m->muse ? fmin(ctx, fmin(MU_PREFILL_CAP, m->mu.window)) : m->glmDraftCap;
    const double embd = m->muse ? m->mu.embd : m->glm.embd, vocab = m->muse ? m->mu.vocab : m->glm.vocab;
    if (!(embd > 0)) return 0;
    if (owns) return dflash_draft_bytes(m, cap, embd, vocab) +
                     4 * (m->muse ? m->df.block : 16) * m->df.selRank;
    if (pipeline) {
        int layers = 0;
        for (int i = 0; i < jv_len(m->capture); i++) {
            const double at = SAT(m->capture, i);
            layers += at >= from && at <= to;
        }
        return 4 * cap * layers * embd;
    }
    return 0;
}

static double stream_weight_bytes(const smodel *m, int from, int to, bool token, bool output, bool nextn) {
    token |= output && m->tiedHead;
    double total = m->streamPayload[to + 1] - m->streamPayload[from] + (token ? m->streamEmbed : 0)
        + (output ? m->streamHead : 0) + (nextn ? m->streamNextn : 0);
    for (int i = 0; i < jv_len(m->sharedPages); i++) {
        const jv *groups = jv_at(m->sharedPages, i);
        for (int j = 0; j < jv_len(groups); j++) {
            const int g = (int)jv_num(jv_at(groups, j), -3);
            if ((g >= from && g <= to) || (token && g == GGUF_STREAM_EMBED) ||
                (output && g == GGUF_STREAM_HEAD) || (nextn && g == GGUF_STREAM_NEXTN)) {
                total += m->pageBytes;
                break;
            }
        }
    }
    return total;
}

static double streamed_mtp_session(const smodel *m, int from, int to, double ctx) {
    const glm_shape *g = &m->glm;
    const double E = g->embd, V = g->vocab, F = 4, pool = 4;
    const double rope = ctx * g->rot * 2;
    const double hc = g->flash ? g->hc : 1;
    double b = ctx * g->kvLora * 2 + (rope ? rope : F) + 2 * E * F + ctx * F + 2 * V * F + 2 * hc * E * F;
    if (g->flash) {
        b += glm_spec_state_range(g, from, to) * (m->mtpNoPrefix ? 1 : 2);
        b += 2 * g->hc * E * F + 16 + 4 * V * F + 4 * E * F;
        b += 2 * (g->kvLora + g->rot) * 2 + ceil(V / 4096) * 8;
        if (m->mtpIndexer) b += (ceil(ctx / pool) * 2 + 2 * pool * F + 2 * (2 * F + 2)) * g->ihd;
    }
    return b;
}

typedef struct {
    double fixed, familyFixed, first, each, weights, draft, draftSession, minSlots, maxSlots;
} streamcost;

static double stream_expert_slab(const smodel *m, int from, int to, int *matched) {
    double sizes[GGUF_MAX_LAYERS];
    int counts[GGUF_MAX_LAYERS], kinds = 0, best = -1;
    for (int il = from; il <= to; il++) {
        const double size = SAT(m->slotBytes, il);
        if (size <= 0) continue;
        int i = 0;
        while (i < kinds && sizes[i] != size) i++;
        if (i == kinds) {
            sizes[kinds] = size;
            counts[kinds++] = 1;
        } else counts[i]++;
    }
    for (int i = 0; i < kinds; i++)
        if (best < 0 || counts[i] > counts[best]) best = i;
    *matched = best < 0 ? 0 : counts[best];
    return best < 0 ? 0 : sizes[best];
}

enum { V4_STREAM_PREFIX_SLOTS = 5, V4_STREAM_PREFILL_SEED_TOKENS = 64, STREAM_RESERVE_LAYERS = 2 };

static double v4_stream_session(const smodel *m, int from, int to, double ctx,
                               int world, bool verifier, double *workspace) {
    const jv *shape = m->shape;
    const double F = 4, E = m->embd, H = SK(shape, "hyper_connection.count"), D = m->keyLen, I = m->idx;
    const double V = SK(shape, "vocab_size"), IH = SK(shape, "attention.indexer.head_count");
    const double P = v4_prefill(m, ctx), R = v4_raw_cap(m, ctx, P), hc = H * E, mix = H * (H + 2);
    const double qr = SK(shape, "attention.q_lora_rank"), q = SK(shape, "attention.head_count") * D;
    const double outGroup = SK(shape, "attention.output_group_count"), loraO = SK(shape, "attention.output_lora_rank");
    const double K = m->expertUsed, ne = m->expertCount, mid = SK(shape, "expert_feed_forward_length");
    const double shared = mid * SK(shape, "expert_shared_count");
    double bytes = (to - from + 1) * R * D * F, state = 0, minRatio = INFINITY;
    for (int il = from; il <= to; il++) {
        const double ratio = SAT(m->ratios, il);
        if (ratio <= 0) continue;
        minRatio = fmin(minRatio, ratio);
        bytes += (floor(ctx / ratio) + 2) * (2 * D + (ratio == 4 ? I * F : 0));
        state += 2 * ratio * (ratio == 4 ? 4 * (D + I) : D);
    }
    if (!isfinite(minRatio)) minRatio = ctx;
    const double compCap = floor(ctx / minRatio) + 2, stage = (floor(P / minRatio) + 2) * D;
    const double tiers = m->v4OneTier ? 1 : 2;
    const double common = 4 * hc + 2 * mix + 2 * qr + 2 * q + 2 * D + 4 * fmax(D, I) +
        IH * (I + 1) + outGroup * loraO + 3 * shared + 2 * ne + 2 * K + 3 * K * mid + K * E;
    const double topk = fmax(1, SK(shape, "attention.indexer.top_k"));
    const double decode = tiers * (common + 8 * E + 4 * I + stage + P * (2 * compCap + topk));
    double own = decode + 2 * H + 3 * E + 3 * V + state * (verifier ? 2 + V4_STREAM_PREFIX_SLOTS : 1);
    if (verifier) own += 3 * E + 6 * hc + R * D + 17 * V;
    *workspace = tiers * P * ((common + (7 + fmax(1, world - 1)) * E + q / outGroup + loraO) * F + 4 + 2 * q)
                 + m->L * V4_STREAM_PREFILL_SEED_TOKENS * K * 4;
    return bytes + own * F + *workspace;
}

static double stream_tp_transport_bytes(const smodel *m, int world, bool lead) {
    if (world <= 1) return 0;
    const double layers = m->layersAll > m->L ? m->layersAll : m->L;
    const double embd = m->v41 ? m->s41.embd : m->muse ? m->mu.embd : m->ergo ? m->eg.embd : m->mistral5 ? m->m5.embd : m->embd;
    if (!(layers > 0 && embd > 0)) return 0;
    const double inRegions = (lead || (world > 2 && world <= 8)) ? (world - 1) : 1;
    if (m->ergo) {
        const bool ffn = !m->ergoTpFfnOff && m->eg.ffDense >= world && m->eg.ffShared >= world;
        const uint64_t ffn_row = ffn ? 2ull * (uint64_t)m->eg.embd * sizeof(float) : 0u;
        return ds4_tp_slab_layout_bytes((uint32_t)layers, (uint32_t)m->eg.embd, ffn_row, (uint32_t)inRegions) +
               (uint64_t)m->eg.embd * sizeof(float);
    }
    const double vec = embd * 4;
    const double slots = layers * 3;
    const double slab = slots * vec + inRegions * slots * vec +
                        slots * 8 + inRegions * slots * 8 +
                        16 + slots * 4 +
                        (inRegions + 1) * slots * (double)DS4_TP_BATCH_MAX_ROWS * vec;
    return slab + vec;
}

static streamcost stream_rank_cost(const smodel *m, int from, int to, double ctx,
                                 bool pipeline, int world, bool lead, bool tail, bool helper) {
    streamcost c = { 0 };
    if (from < 0 || to < from || to >= m->L || to >= GGUF_MAX_LAYERS) return c;
    ctx = fmax(1, floor(Z(ctx)));
    const bool tensor = world > 1;
    const bool owns = !helper && stream_drafter_owns(m, pipeline, tensor, lead, tail);
    const bool mtp = !helper && m->mtpEmbedded && !pipeline && (!tensor || !m->fullGlm);
    const bool output = !helper && (!pipeline || lead || tail);
    const bool token = !m->ergo && (from == 0 || (pipeline && owns && m->dspark));
    c.weights = stream_weight_bytes(m, from, to, token, output, !helper && !pipeline && m->streamGlm);
    c.draft = owns ? m->streamDrafterBytes : 0;
    c.draftSession = helper ? 0 : mtp ? streamed_mtp_session(m, from, to, ctx)
                                     : stream_drafter_session(m, from, to, ctx, pipeline, owns);
    int matching = 0;
    const double slab = stream_expert_slab(m, from, to, &matching);
    if (m->muse && slab > 0 && m->expertCount > 0) {
        const double page = m->pageBytes > 0 ? m->pageBytes : 16384;
        for (int il = from; il <= to; il++) {
            const double size = SAT(m->slotBytes, il);
            if (size > 0 && size != slab)
                c.weights += ceil(size * m->expertCount / page) * page;
        }
    }
    const double stride = m->pageBytes > 0 ? ceil(slab / m->pageBytes) * m->pageBytes : slab;
    const double prefill = slab * m->expertCount * fmin(STREAM_RESERVE_LAYERS, matching);
    const double reserve = m->streamCache > 0 ? fmin(prefill, fmax(0, m->streamCache - slab)) : 0;
    c.maxSlots = matching * m->expertCount;
    if (m->streamCache < 0) c.maxSlots = fmin(c.maxSlots, -m->streamCache);
    else if (isfinite(m->streamCache) && slab > 0)
        c.maxSlots = fmin(c.maxSlots, floor((m->streamCache - reserve) / slab));
    c.fixed = c.weights + c.draft + reserve;
    if (tensor) c.fixed += stream_tp_transport_bytes(m, world, lead);
    const double vision = lead && !helper ? m->visionBytes : 0;
    c.fixed += vision;
    if (!m->narrowOff) c.fixed += m->narrow[to + 1] - m->narrow[from];
    double shared = 0;
    if (m->muse) {
        const double cap = fmin(ctx, fmin(MU_PREFILL_CAP, m->mu.window));
        c.minSlots = fmin(m->expertCount, m->expertUsed * cap);
        c.familyFixed = c.weights + c.draft + reserve + c.minSlots * stride + 2 * GIB + 1
            + (tensor ? stream_tp_transport_bytes(m, world, lead) : 0);
        c.first = muse_graph_bytes(&m->mu, ctx, from, to) + 8 * m->mu.vocab + 4 * (cap * m->mu.used + m->mu.expert);
        if (tensor) c.first += (world + 1) * fmax(m->mu.latent * 8, m->mu.embd * 4) * cap;
        if (!helper) shared = muse_shared_bytes(&m->mu, ctx);
    } else if (m->ergo) {
        const double cap = ergo_prefill_cap_for(m->eg.chunk, ctx);
        const bool ffn = !m->ergoTpFfnOff && m->eg.ffDense >= world && m->eg.ffShared >= world;
        c.minSlots = fmin(m->expertCount, m->expertUsed);
        c.familyFixed = c.weights + c.draft + reserve + c.minSlots * stride + 2 * GIB + 1
            + (tensor ? stream_tp_transport_bytes(m, world, lead) : 0);
        c.first = ergo_graph_bytes(&m->eg, ctx, from, to) + 8 * m->eg.vocab;
        if (tensor) c.first += (world > 2 ? (double)world : 2.0) * (ffn ? 2.0 : 1.0) * m->eg.embd * 4.0 * cap;
        if (!helper) shared = ergo_shared_bytes(&m->eg, ctx);
    } else if (m->mistral5) {
        const double cap = mistral5_prefill_cap_for(m->m5.chunk, ctx, true);
        c.minSlots = 1;
        c.familyFixed = c.weights + c.draft + reserve + c.minSlots * stride + 2 * GIB + 1
            + (tensor ? stream_tp_transport_bytes(m, world, lead) : 0);
        c.first = mistral5_graph_bytes(&m->m5, ctx, from, to, true) + 8 * m->m5.vocab;
        if (tensor) c.first += (world > 2 ? (double)world : 2.0) * m->m5.embd * 4.0 * cap;
        if (!helper) shared = mistral5_shared_bytes(&m->m5, ctx, true);
    } else if (m->v41) {
        const double derived = m->narrowOff ? 0 : ds41_e4m3_bytes(&m->s41, from, to);
        c.minSlots = 1;
        c.fixed += derived;
        c.familyFixed = c.weights + c.draft + reserve + derived + (lead && !helper ? m->visionFile : 0) + 2 * GIB + slab
            + (tensor ? stream_tp_transport_bytes(m, world, lead) : 0);
        c.first = ds41_graph_bytes(&m->s41, ctx, from, to) + 8 * m->s41.vocab;
        if (!helper) shared = ds41_shared_bytes(&m->s41, ctx, to);
    } else if (m->ck == CACHE_GLM_LINEAR || m->ck == CACHE_GLM_DSA) {
        const glm_shape *g = &m->glm;
        const double cap = m->glmWorkCap ? m->glmWorkCap : ctx >= 65536 ? 4096 : 8192;
        const glm_rows r = glm_rows_for(g, ctx, cap, m->glmDraftCap);
        c.first = stage_caches(m, from, to, ctx) + glm_buffers_rows(g, from, to, ctx, r) + 8 * g->vocab;
        if (tensor) c.first += r.br * g->embd * 4 * world;
        if (!helper) shared = glm_workspace_rows(g, ctx, r);
    } else if (m->ck == CACHE_V4) {
        double ws = 0;
        c.first = v4_stream_session(m, from, to, ctx, world, owns || tensor, &ws);
        if (!pipeline && !helper) shared = ws;
    }
    c.fixed += c.minSlots * stride;
    if (m->steering) c.first += 4 * (m->layersAll > m->L ? m->layersAll : m->L) *
        (m->v41 ? m->s41.embd : m->ergo ? m->eg.embd : m->mistral5 ? m->m5.embd : m->embd);
    c.first += c.draftSession;
    c.each = fmax(0, c.first - shared);
    return c;
}

static double v41_budget(const pnode *n);

static double stream_family_room(const pnode *n) {
    return n->memTotal > 0 ? v41_budget(n) : 0;
}

static double stream_stage_minimum(const smodel *m, const pnode *n, int from, int to, double ctx, bool tail, bool lead) {
    const streamcost c = stream_rank_cost(m, from, to, ctx, true, 0, lead, tail, false);
    if (c.maxSlots < c.minSlots || (c.familyFixed > 0 && c.familyFixed + c.first > stream_family_room(n)))
        return INFINITY;
    return c.fixed + c.first;
}

static const char *stream_model_refusal(const smodel *m, bool pipeline, bool tensor) {
    if (!m->streamMeasured || !m->routedMeasured || !(m->expertCount > 0) || !(m->expertUsed > 0) ||
        !(m->muse || m->v41 || m->ergo || m->mistral5 || m->ck != CACHE_LAW) ||
        (m->ck == CACHE_V4 && (m->swa <= 0 || jv_len(m->ratios) < m->L ||
         !(m->embd > 0 && m->idx > 0 && SK(m->shape, "vocab_size") > 0 &&
           SK(m->shape, "hyper_connection.count") > 0 && SK(m->shape, "attention.head_count") > 0 &&
           SK(m->shape, "attention.q_lora_rank") > 0 && SK(m->shape, "attention.output_lora_rank") > 0 &&
           SK(m->shape, "attention.output_group_count") > 0 && SK(m->shape, "attention.indexer.head_count") > 0 &&
           SK(m->shape, "expert_feed_forward_length") > 0 && SK(m->shape, "expert_shared_count") > 0))))
        return "This model file is missing the size details needed for SSD streaming.";
    if (m->visionOn && m->visionBytes <= 0)
        return "Couldn't read the vision file size needed for SSD streaming.";
    if (m->drafterAt == DRAFTER_NO_STAGE)
        return "DeepSeek V4's older MTP drafter needs the full model in memory. Use DSpark with SSD streaming.";
    if (m->drafterAt != DRAFTER_NONE && !(m->fullGlm && (pipeline || tensor))) {
        if (!(m->streamDrafterBytes > 0))
            return "Couldn't read the drafter file size needed for SSD streaming.";
        if (!m->draftCompatible)
            return "This drafter doesn't match this model for SSD streaming.";
    }
    if (m->mtpEmbedded && !pipeline && (!tensor || !m->fullGlm) && !m->glm.nextn)
        return "This model doesn't include built-in MTP drafting weights.";
    if (!pipeline && m->streamGlm && m->glm.nextn > 0 && m->streamNextn <= 0) {
        bool measured = false;
        for (int i = 0; !measured && i < jv_len(m->sharedPages); i++) {
            const jv *groups = jv_at(m->sharedPages, i);
            for (int j = 0; j < jv_len(groups); j++) measured |= jv_num(jv_at(groups, j), 0) == GGUF_STREAM_NEXTN;
        }
        if (!measured) return "This model file is missing the built-in MTP details needed for SSD streaming.";
    }
    return NULL;
}

static double glm_mtp_prime_rows(const glm_shape *g) {
    const double R = GLM53_PREFILL_CHUNK_TOKENS, E = g->embd, F = 4;
    return R * E * F * 3 + R * 2 * E * F + R * (g->kvLora + g->rot) * F + R * g->kvLora * F;
}

static double glm_mtp_session(const glm_shape *g, double c) {
    const double F = 4, E = g->embd, V = g->vocab, hc = g->hc, R = GLM53_PREFILL_CHUNK_TOKENS;
    const double rope = c * g->rot * 2, state = glm_spec_state(g);
    double b = c * g->kvLora * 2 + (rope ? rope : F) + 2 * E * F + c * 4 + 2 * state;
    b += 2 * hc * E * F + 16 + 2 * V * F + 4 * E * F + 2 * V * F;
    b += 2 * (g->kvLora + g->rot) * 2 + floor((V + 4095) / 4096) * 8;
    b += glm_spec_rows(g, GLM_MTP_CHAIN_ROWS) + (GLM_MTP_CHAIN_ROWS - 1) * 4 + E * F;
    return b + (R + 1) * 4 + R * hc * F + hc * E * F;
}

static double glm_dfly_stage_bytes(const glm_shape *g, int from, int to, bool tail, bool drafts) {
    const double B = 6, E = g->embd, V = g->vocab, HC = g->hc, F = 4, U = 4;
    const double NH = g->head, QL = g->loraQ, KL = g->kvLora, VL = g->valueMla;
    double b = glm_spec_state_range(g, from, to) + glm_kda_spares_range(g, from, to) + glm_stash_rows(g, from, to, B);
    if (tail) {
        b += B * HC * E * F + B * HC * F + 2 * B * E * F + B * V * F + B * U + floor((V + 4095) / 4096) * 8;
    }
    if (tail && drafts) {
        const double sel = g->topk + 3, key = sel + B, hcmix = HC * (HC + 2);
        b += 3 * (B * sel * U + B * key * U) + sel * U + B * E * F;
        b += 2 * B * U + B * E * F + 3 * B * HC * E * F + 3 * B * hcmix * F + 2 * B * E * F;
        b += 2 * B * QL * F + B * NH * 256 * F + 2 * B * KL * F + 2 * B * NH * KL * F;
        b += B * NH * VL * F + B * E * F;
        b += 2 * B * 128 * F + 2 * B * 3 * F + B * 3 * 2048 * F + B * E * F + 3 * B * 2048 * F;
        b += 2 * B * E * F + B * HC * F + 2 * E * F + 3 * 4096 * F + 3 * E * F;
        b += B * KL * F + NH * F + V * F + floor((V + 4095) / 4096) * 8;
    }
    return b;
}

static double ds41_spec_session_bytes(const smodel *m, bool dflyHere) {
    const v41_shape *s = &m->s41;
    const double R = V41_STREAM_BATCH_ROWS, F = 4;
    const double dspark = R * (46 * s->headDim + s->vocab + 1) * F;
    if (!dflyHere) return dspark;
    const double B = m->dsparkBlock >= 2 && m->dsparkBlock <= V41_STREAM_BATCH_ROWS ? m->dsparkBlock : 6;
    const double ctxMax = 128 + s->topk;
    const double dfly = R * s->embd * F
        + V41_DSPARK_TARGETS * R * s->topk * 4
        + ctxMax * s->headDim * 2
        + B * s->headDim * F + B * s->embd * F
        + (8 * s->embd + s->loraQ + 2 * s->head * s->headDim + s->outGroup * s->loraO + s->head + s->vocab) * F
        + 2 * B * 4 + 16 + fdiv(s->vocab + 4095, 4096) * 16
        + B * V41_GRAPH_STRUCT;
    return dspark + dfly;
}

static double stage_session_extra_bytes(const smodel *m, double ctx, int world, bool drafts, bool first) {
    const double c = floor(Z(ctx));
    if (c > 0 && drafts && m->dfOn && m->muse) return muse_dflash_session(m, c);
    if (c > 0 && drafts && m->measured && m->v41 && m->v41Dfly)
        return ds41_spec_session_bytes(m, true) + (first ? ds41_dfly_q4_bytes(&m->s41) : 0);
    if (c > 0 && drafts && m->ergoDspark)
        return ergo_dspark_session(m, 0, m->L - 1, c, false, true, true) + (first && world >= 2 ? m->drafterBytes : 0);
    if (m->measured && m->hy4)
        return (c > 0 && first ? hy4_tp_bytes(&m->hy, c, world, m->hyExperts) : 0) +
               (c > 0 && drafts && m->dfOn ? hy4_dfly_bytes(&m->hy, c, 0, m->L - 1) : 0);
    if (c <= 0 || (m->ck != CACHE_GLM_LINEAR && m->ck != CACHE_GLM_DSA)) return 0;
    double b = world >= 2 ? glm_prefill_rows(&m->glm, c).br * m->glm.embd * 4 * world : 0;
    if (drafts && m->glmDfly && m->glm.flash)
        b += glm_dfly_stage_bytes(&m->glm, 0, m->L - 1, true, true);
    else if (drafts && m->mtpChain && m->glm.flash)
        b += glm_mtp_session(&m->glm, c) + (first ? glm_mtp_prime_rows(&m->glm) : 0);
    else if (drafts && m->dfOn && world < 2)
        b += glm_dflash_stage(m, 0, m->L - 1);
    return b;
}

static double stage_more_session_bytes(const smodel *m, int from, int to, double ctx, bool pipeline, bool helper) {
    if (m->measured && m->muse)
        return stage_session_bytes(m, from, to, ctx) - (helper ? 0 : muse_shared_bytes(&m->mu, ctx)) +
               (pipeline && m->dfOn ? muse_dflash_session(m, ctx) : 0);
    if (m->measured && m->v41)
        return stage_session_bytes(m, from, to, ctx) - (helper ? 0 : ds41_shared_bytes(&m->s41, ctx, to)) +
               (pipeline && m->v41Dfly ? ds41_spec_session_bytes(m, to == m->L - 1) : 0);
    if (m->measured && m->ergo)
        return stage_session_bytes(m, from, to, ctx) - (helper ? 0 : ergo_shared_bytes(&m->eg, ctx)) +
               (pipeline && m->ergoDspark ? ergo_dspark_session(m, from, to, ctx, true, from == 0, to == m->L - 1) : 0);
    if (m->measured && m->mistral5)
        return stage_session_bytes(m, from, to, ctx) - (helper ? 0 : mistral5_shared_bytes(&m->m5, ctx, false));
    return stage_session_bytes(m, from, to, ctx) - stage_shared_workspace(m, ctx, helper);
}

static double glm_mtp_stage_bytes(const glm_shape *g, int from, int to, double c, bool tail) {
    const double base = glm_spec_state_range(g, from, to) + glm_kda_spares_range(g, from, to) +
                        glm_stash_rows(g, from, to, GLM_MTP_CHAIN_ROWS);
    if (!tail) return base;
    const double F = 4, E = g->embd, V = g->vocab, hc = g->hc, R = GLM53_PREFILL_CHUNK_TOKENS;
    const double rope = c * g->rot * 2, state = glm_spec_state_range(g, from, to);
    double b = base + glm_verify_head_rows(g, GLM_MTP_CHAIN_ROWS) + (GLM_MTP_CHAIN_ROWS - 1) * 4 + E * F;
    b += c * g->kvLora * 2 + (rope ? rope : F) + 2 * E * F + c * 4 + 2 * state;
    b += 2 * hc * E * F + 16 + 2 * V * F + 4 * E * F + 2 * V * F;
    b += 2 * (g->kvLora + g->rot) * 2 + floor((V + 4095) / 4096) * 8;
    b += (R + 1) * 4 + R * hc * F + hc * E * F + glm_mtp_prime_rows(g);
    return b;
}

static double stage_fixed_bytes(const smodel *m, int from, int to, double ctx, bool tail) {
    const double more = stage_companion_bytes(m, from, tail);
    if (stage_has_overhead(m))
        return stage_overhead(m, from, to, ctx) + fmax(0, more +
               (m->muse && m->dfOn ? muse_dflash_session(m, ctx) : 0) +
               (m->v41 && m->v41Dfly ? ds41_spec_session_bytes(m, tail) + (tail ? ds41_dfly_q4_bytes(&m->s41) : 0) : 0) +
               (m->ergo && m->ergoDspark ? ergo_dspark_session(m, from, to, ctx, true, from == 0, tail) : 0) +
               (m->hy4 && m->dfOn ? hy4_dfly_bytes(&m->hy, ctx, from, to) : 0));
    const double drafter = m->glm.flash && m->glmDfly
        ? glm_dfly_stage_bytes(&m->glm, from, to, tail, tail)
        : (tail && m->dfOn && m->glm.flash
        ? glm_dflash_stage(m, from, to)
        : (m->glm.flash && m->mtpChain && !m->dfOn ? glm_mtp_stage_bytes(&m->glm, from, to, floor(Z(ctx)), tail) : 0));
    return fmax(0, stage_session_bytes(m, from, to, ctx) + more + drafter);
}

static double stage_cost(const smodel *m, int from, int to, double ctx, bool tail, bool coordinator) {
    return stage_weights(m, from, to, tail, coordinator) + stage_fixed_bytes(m, from, to, ctx, tail);
}

static double stage_minimum(const smodel *m, int from, int to, double ctx, bool tail, bool coordinator) {
    return stage_weight_minimum(m, from, to, tail || coordinator)
        + (stage_has_overhead(m) ? stage_overhead(m, from, to, ctx) : 0);
}

static double stage_guard_need(const smodel *m, const pnode *n, double cost) {
    const double cushion = stage_has_overhead(m) ? 2.0 * GIB : 0.0;
    const double exact = fmax(0.0, cost - cushion);
    return n && n->guardAggressive ? exact + (cost - exact) * 0.5 : exact;
}

static double stage_floor_need(const smodel *m, const pnode *n, int from, int to, double ctx,
                               bool tail, bool coordinator) {
    const double min_need = stage_minimum(m, from, to, ctx, tail, coordinator);
    if (!stage_has_overhead(m)) return min_need;
    const double guard = stage_guard_need(m, n, stage_cost(m, from, to, ctx, tail, coordinator));
    return fmax(min_need, guard);
}

bool planner_muse_restore_bytes(const jv *model, const jv *drafter, int ctx, bool coordinator,
                                const muse_restore_span *spans, int local_ranks, double bytes[2]) {
    if (local_ranks < 1 || local_ranks > 2 || (coordinator && local_ranks != 1)) return false;
    smodel *m = malloc(sizeof(*m));
    if (!m) return false;
    stage_model(m, jv_num(jv_get(model, "fileBytes"), 0), MUSE_RESTORE_LAYERS, model);
    m->drafterBytes = jv_num(jv_get(drafter, "fileBytes"), 0);
    m->dfOn = dflash_shape_read(m, jv_get(drafter, "shape"));
    m->drafterAt = DRAFTER_EVERY_STAGE;
    m->drafterOnWorkers = true;
    const bool measured = m->measured && m->muse && m->dfOn && m->drafterBytes > 0 &&
        m->embed > 0 && m->head > 0;
    if (measured) for (int i = 0; i < local_ranks; i++) {
        const int from = spans[i].first, to = spans[i].last;
        bytes[i] = stage_cost(m, from, to, ctx, to == MUSE_RESTORE_LAYERS - 1, coordinator);
    }
    free(m);
    return measured;
}

typedef struct stream_stats stream_stats;
typedef struct { uint32_t rows; bool compare; } hy4_stream_cfg;

static stream_stats *stream_stats_prepare(const prow *row, int blocks);
static double stream_need_with_stats(const prow *row, const stream_stats *stats, const pnode *n, int from, int to,
                                    double weights, bool whole, double fixed, double graph, hy4_stream_cfg hy4);

static double stream_need(const prow *row, const pnode *n, int from, int to, double weights, bool whole,
                          double fixed, double graph, hy4_stream_cfg hy4);

typedef struct { char s[MAXN][24]; const char *why; bool ok, fits, estimatedOver, exhaustive; } pslices;

static bool slice_range(const char *slice, int blocks, int *from, int *to) {
    if (!slice || !slice[0]) return false;
    char *end = NULL;
    const long f = strtol(slice, &end, 10);
    if (end == slice || *end != ':' || slice[0] < '0' || slice[0] > '9') return false;
    const char *rest = end + 1;
    long t;
    if (strcmp(rest, "output") == 0) t = blocks - 1;
    else {
        if (!*rest || *rest < '0' || *rest > '9') return false;
        t = strtol(rest, &end, 10);
        if (*end) return false;
    }
    if (t < f) return false;
    *from = (int)f;
    *to = (int)t;
    return true;
}

static int layers_in(const char *slice, int blocks) {
    if (!slice || !slice[0]) return 0;
    char *end = NULL;
    const long f = strtol(slice, &end, 10);
    if (end == slice || *end != ':') return 0;
    const char *rest = end + 1;
    long t;
    if (strcmp(rest, "output") == 0) t = blocks - 1;
    else {
        if (!*rest || *rest < '0' || *rest > '9') return 0;
        t = strtol(rest, &end, 10);
        if (*end) return 0;
    }
    const long n = t - f + 1;
    return n > 0 ? (int)n : 0;
}

static bool ends_output(const char *slice) {
    const size_t n = strlen(slice ? slice : "");
    return n >= 6 && strcmp(slice + n - 6, "output") == 0;
}

typedef struct { char id[MAXN][ID_CAP]; double v[MAXN]; int n; } prates;

static void rates_put(prates *r, const jv *obj) {
    for (int i = 0; i < jv_len(obj) && jv_is_obj(obj); i++) {
        int at = -1;
        for (int k = 0; k < r->n; k++) if (strcmp(r->id[k], obj->keys[i]) == 0) at = k;
        if (at < 0) {
            if (r->n >= MAXN) continue;
            at = r->n++;
            scpy(r->id[at], ID_CAP, obj->keys[i]);
        }
        r->v[at] = jv_is_num(&obj->kids[i]) ? obj->kids[i].n : NAN;
    }
}

static bool measured_stage_rates(const pw *w, const prow *row, const char *coordinatorId, prates *out) {
    memset(out, 0, sizeof(*out));
    if (!row || !row->id[0]) return false;
    const jv *lead_rates = NULL;
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (jv_truthy(jv_get(p, "self"))) continue;
        const jv *m = jv_get(jv_get(peer_payload(w, p).j, "stageRates"), row->id);
        if (!jv_is_obj(m)) continue;
        char pid[ID_CAP];
        peer_node_id(p, pid, sizeof(pid));
        if (coordinatorId && coordinatorId[0] && pid[0] && strcmp(pid, coordinatorId) == 0)
            lead_rates = m;
        else
            rates_put(out, m);
    }
    if (jv_is_obj(w->peerInfo))
        for (int i = 0; i < w->peerInfo->len; i++) {
            const jv *m = jv_get(jv_get(&w->peerInfo->kids[i], "stageRates"), row->id);
            if (!jv_is_obj(m)) continue;
            if (coordinatorId && coordinatorId[0] && strcmp(w->peerInfo->keys[i], coordinatorId) == 0)
                lead_rates = m;
            else
                rates_put(out, m);
        }
    const jv *own = RG(row, "stageRates");
    if (jv_is_obj(own)) rates_put(out, own);
    if (lead_rates) rates_put(out, lead_rates);
    return out->n > 0;
}

static double rate_of(const prates *r, const char *id) {
    if (!r) return NAN;
    for (int k = 0; k < r->n; k++)
        if (strcmp(r->id[k], id) == 0) return !isnan(r->v[k]) && r->v[k] > 0 ? r->v[k] : NAN;
    return NAN;
}

static double engine_size_bytes(const jv *raw) {
    char text[64];
    if (jv_is_num(raw)) snprintf(text, sizeof(text), "%s", NUM(raw->n));
    else scpy(text, sizeof(text), jv_s(raw));
    char *s = text;
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = '\0';
    if (!n) return 0;
    size_t i = 0;
    double v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
    if (!i || i >= n) return 0;
    const char u = (char)(s[i] & ~0x20);
    const int shift = u == 'K' ? 10 : u == 'M' ? 20 : u == 'G' ? 30 : u == 'T' ? 40 : -1;
    if (shift < 0) return 0;
    i++;
    if (i < n && (s[i] == 'i' || s[i] == 'I')) i++;
    if (i < n && (s[i] == 'b' || s[i] == 'B')) i++;
    if (i != n) return 0;
    return v * pow(2, shift);
}

static int plan_sessions(const pw *w, const prow *row) {
    if (w->c.sessionsRun > 0) return w->c.sessionsRun;
    double most = 0;
    bool set = false;
    const double self = M(jv_get(w->sup, "batchedSession"));
    if (!isnan(self)) { set = true; most = fmax(most, self); }
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const double pv = M(jv_get(peer_payload(w, jv_at(list, i)).j, "batchedSession"));
        if (!isnan(pv)) { set = true; most = fmax(most, pv); }
    }
    if (most < 1) most = Z(M(RG(row, "batchedSession")));
    if (most < 1) most = set ? 1 : SESSIONS_BY_DEFAULT;
    return most > 1 ? (int)most : 1;
}

static hy4_stream_cfg hy4_stream_config(const pw *w, const prow *row, double ctx, bool streamed) {
    hy4_stream_cfg cfg = { 0 };
    if (!streamed || strcmp(row_arch(row), "hy_v4_flash")) return cfg;
    cfg.compare = engine_hy4_per_row_experts(jv_str(RG(row, "extraEnv")));
    if (!cfg.compare) {
        const double cap = hy4_prefill_cap_for(Z(M(RG(row, "prefillChunk"))), ctx);
        cfg.rows = (uint32_t)fmin(cap, fmax(ctx, fmin(1024, plan_sessions(w, row))));
    }
    return cfg;
}

static double plan_companion_bytes(const pw *w, const prow *row, double bytes, bool tensor, bool streamed) {
    const int blocks = (int)row_blocks(row);
    if (!row || blocks < 1) return 0;
    smodel *model = malloc(sizeof(*model));
    if (!model) return 0;
    stage_model(model, bytes, blocks, row->gguf);
    stage_companions(model, w, row, streamed);
    if (streamed && !stream_uses_sessions(model)) stage_without_drafter(model);
    const double b = whole_companion_bytes(model, tensor) + (streamed ? 0 : muse_narrow_bytes(model, 0, model->L - 1));
    free(model);
    return b;
}

static double whole_session_bytes(const smodel *m, double ctx, int world, bool drafts) {
    const bool family = m->ck != CACHE_LAW || stage_has_overhead(m);
    return family ? stage_session_bytes(m, 0, m->L - 1, ctx) +
                    stage_session_extra_bytes(m, ctx, world, drafts, true)
                  : machine_buffers_bytes(ctx);
}

static double plan_session_bytes(const pw *w, const prow *row, double bytes, double ctx, int world, bool drafts,
                                 bool streamed) {
    const int blocks = (int)row_blocks(row);
    if (!row || blocks < 1) return machine_buffers_bytes(ctx);
    smodel *model = malloc(sizeof(*model));
    if (!model) return machine_buffers_bytes(ctx);
    stage_model(model, bytes, blocks, row->gguf);
    stage_companions(model, w, row, streamed);
    if (streamed && !stream_uses_sessions(model)) stage_streamed(model);
    model->hy.tensor = world >= 2;
    const double each = whole_session_bytes(model, ctx, world, drafts && (!streamed || stream_uses_sessions(model)));
    free(model);
    return each;
}

static double plan_tensor_worker_bytes(const pw *w, const prow *row, double bytes, double ctx, int world,
                                       double leader) {
    const int blocks = (int)row_blocks(row);
    if (!row || blocks < 1) return leader;
    const char *arch = row_arch(row);
    if (!strcmp(arch, "deepseek41")) {
        smodel *model = malloc(sizeof(*model));
        if (!model) return leader;
        stage_model(model, bytes, blocks, row->gguf);
        stage_companions(model, w, row, false);
        double each = leader;
        if (model->measured && model->v41 && model->v41Dfly && floor(Z(ctx)) > 0) {
            const double leadOnly = (ds41_spec_session_bytes(model, true) - ds41_spec_session_bytes(model, false)) +
                                    ds41_dfly_q4_bytes(&model->s41);
            each = fmax(0.0, leader - leadOnly);
        }
        free(model);
        return each;
    }
    if (strcmp(arch, "hy_v4_flash")) return leader;
    smodel *model = malloc(sizeof(*model));
    if (!model) return leader;
    stage_model(model, bytes, blocks, row->gguf);
    stage_companions(model, w, row, false);
    model->hy.tensor = world >= 2;
    const double c = floor(Z(ctx));
    double each = leader;
    if (model->measured && model->hy4 && c > 0) {
        const double companions = whole_companion_bytes(model, true);
        if (model->hyExperts)
            each = hy4_worker_bytes(&model->hy, c, world) + companions +
                   (model->dfOn ? hy4_dfly_bytes(&model->hy, c, 0, model->L - 1) : 0);
        else {
            model->hy.headWorker = true;
            each = whole_session_bytes(model, c, world, true) + companions;
        }
    }
    free(model);
    return each;
}

static double plan_tensor_transport_bytes(const prow *row, int world) {
    if (world < 2 || world > 8 || !row) return 0;
    const char *arch = row_arch(row);
    if (!strcmp(arch, "ergo")) {
        ergo_shape eg;
        if (!ergo_shape_read(&eg, jv_get(row->gguf, "shape"))) return 0;
        const char *env = jv_str(RG(row, "extraEnv"));
        const bool ffn = hy4_env_flag(env, "DS4_ERGO_TP_FFN_SPLIT", true) &&
            eg.ffDense >= world && eg.ffShared >= world;
        const uint64_t ffn_row = ffn ? 2ull * (uint64_t)eg.embd * sizeof(float) : 0u;
        return ds4_tp_slab_layout_bytes((uint32_t)eg.layers, (uint32_t)eg.embd, ffn_row, (uint32_t)world - 1) +
               (uint64_t)eg.embd * sizeof(float);
    }
    if (strcmp(arch, "hy_v4_flash")) return 0;
    const jv *sh = jv_get(row->gguf, "shape");
    const double layers = SK(sh, "block_count"), embd = SK(sh, "embedding_length"), ff = SK(sh, "expert_feed_forward_length");
    if (!(layers >= 1 && layers <= UINT32_MAX / DS4_TP_GATES_PER_LAYER &&
          embd >= 1 && embd <= UINT32_MAX && ff >= 1 && ff <= UINT32_MAX)) return 0;
    const uint64_t exact = ds4_moe_exact_compact_row_bytes((uint32_t)ff);
    return ds4_tp_slab_layout_bytes((uint32_t)layers, (uint32_t)embd, exact, (uint32_t)world - 1) +
           (uint64_t)embd * sizeof(float);
}

static double machine_kv_mem_bytes(const pw *w, const char *id) {
    const jv *raw = NULL;
    if (!id || (w->has_self && strcmp(id, w->self_id) == 0)) {
        raw = jv_get(w->sup, "kvMemCache");
    } else {
        const jv *list = peers_arr(w);
        for (int i = 0; i < jv_len(list); i++) {
            const jv *p = jv_at(list, i);
            char pid[ID_CAP];
            peer_node_id(p, pid, sizeof(pid));
            if (strcmp(pid, id) != 0) continue;
            const jv *probe = jv_get(p, "probe");
            raw = jv_get(probe, "kvMemCache");
            if (!raw) raw = jv_path(probe, "supervisor.kvMemCache");
            break;
        }
    }
    return engine_size_bytes(raw);
}

static const char *tp_switch_family(const prow *r) {
    const char *arch = row_arch(r);
    if (!strcmp(arch, "glm5-next") || !strcmp(arch, "glm-dsa")) return "glm";
    if (!strcmp(arch, "qwen4exp")) return "qwen";
    if (!strcmp(arch, "deepseek4")) return "v4";
    if (!strcmp(arch, "muse-spark")) return "muse";
    if (!strcmp(arch, "ergo")) return "ergo";
    if (!strcmp(arch, "mistral5")) return "mistral5";
    return NULL;
}

static double plan_kv_cache_bytes(const pw *w, const prow *model, const char *mode, const char *leaderId) {
    const char *arch = row_arch(model);
    const char *family = strcmp(arch, "deepseek41") == 0 ? "v41"
                       : strcmp(arch, "hy_v4_flash") == 0 ? "hy4" : tp_switch_family(model);
    const bool keeps = (!strcmp(mode, "pipeline") || !strcmp(mode, "tensor")) && family != NULL;
    return keeps && leaderId ? machine_kv_mem_bytes(w, leaderId) : 0;
}

typedef struct {
    const pw *w;
    const nlist *nodes;
    int L;
    const smodel *model;
    const prow *row;
    bool streamed;
    double streamGraph;
    hy4_stream_cfg hy4Stream;
    stream_stats *streamStats;
    double ctx;
    const int *cuts;
    int ncuts;
    const prates *rates;
    bool has_rates;
    double leadExtra[MAXN];
} splitctx;

typedef struct { pslices slices; int fit; } psplit;

static const pnode *SN(const splitctx *s, int pos) { return &s->w->nodes[s->nodes->idx[pos]]; }

static double split_stage_room(const splitctx *s, const pnode *node) {
    return s->streamed && stream_uses_sessions(s->model) ? stream_metal_room(node) : machine_ceiling(node);
}

static double split_stage_cost(const splitctx *s, const pnode *node, int from, int to, bool tail, bool lead) {
    if (s->streamed) {
        if (stream_uses_sessions(s->model)) return stream_stage_minimum(s->model, node, from, to, s->ctx, tail, lead);
        const double weights = stage_weights(s->model, from, to, tail, lead);
        const double fixed = stage_fixed_bytes(s->model, from, to, s->ctx, tail);
        return stream_need_with_stats(s->row, s->streamStats, node, from, to, weights, false,
                                      fixed, s->streamGraph, s->hy4Stream);
    }
    return stage_cost(s->model, from, to, s->ctx, tail, lead);
}

typedef struct { int layer; double worst[2], compute[2], time[2]; } cut_state;

static bool split_order_hetero_cores(const splitctx *s, const int *order, int n) {
    double lo = 0, hi = 0;
    for (int k = 0; k < n; k++) {
        const double c = SN(s, order[k])->gpuCores;
        if (!(c > 0)) return false;
        if (k == 0 || c < lo) lo = c;
        if (k == 0 || c > hi) hi = c;
    }
    return hi > lo * 1.05;
}

static psplit slice_split_at_cuts(const splitctx *s, const int *order, int n) {
    psplit out;
    memset(&out, 0, sizeof(out));
    out.fit = 2;
    const int ncuts = s->cuts ? s->ncuts : s->L - 1;
    if (n < 2 || n - 1 > ncuts || ncuts >= PLAN_MAX_LAYERS) return out;
    const int M = ncuts + 2;
    cut_state *cuts = malloc((size_t)M * (sizeof(*cuts) + 2 * (size_t)n * sizeof(uint16_t)));
    if (!cuts) return out;
    uint16_t *wfrom = (uint16_t *)(cuts + M), *tfrom = wfrom + (size_t)M * n;
    cuts[0].layer = 0;
    for (int i = 0; i < ncuts; i++) cuts[i + 1].layer = s->cuts ? s->cuts[i] : i + 1;
    cuts[M - 1].layer = s->L;
    const bool hetero_cores = split_order_hetero_cores(s, order, n);
    bool timed = s->has_rates;
    for (int k = 0; k < n && timed; k++) timed = !isnan(rate_of(s->rates, SN(s, order[k])->id));
    for (int k = 0; k < n && timed; k++)
        for (int j = k + 1; j < n && timed; j++)
            timed = strcmp(SN(s, order[k])->id, SN(s, order[j])->id) != 0;
    const double extra = timed ? s->leadExtra[order[0]] : 0;
    for (int j = 1; j < M; j++) { cuts[j].worst[0] = NAN; cuts[j].compute[0] = INFINITY; cuts[j].time[0] = INFINITY; }
    cuts[0].worst[0] = cuts[0].compute[0] = cuts[0].time[0] = 0;
    for (int k = 0; k < n; k++) {
        const pnode *node = SN(s, order[k]);
        const double usable = split_stage_room(s, node);
        const double rate = timed ? rate_of(s->rates, node->id) : 0;
        const double hw_w = hetero_cores ? node->gpuCores : 1.0;
        const int prev = k & 1, cur = prev ^ 1;
        for (int j = 0; j < M; j++) { cuts[j].worst[cur] = NAN; cuts[j].compute[cur] = INFINITY; cuts[j].time[cur] = INFINITY; }
        for (int j = k == n - 1 ? M - 1 : k + 1; j <= M - (n - k); j++) {
            for (int i = k; i < j; i++) {
                const double prior = cuts[i].worst[prev];
                if (isnan(prior)) continue;
                const int from = cuts[i].layer, end = cuts[j].layer;
                if (k == n - 1 && s->model->dsparkCapture && from > s->model->dsparkFirst) continue;
                const double cost = split_stage_cost(s, node, from, end - 1, k == n - 1, k == 0);
                if (isnan(cost) || (s->streamed && stream_uses_sessions(s->model) && (!usable || !isfinite(cost)))) continue;
                double load = 0;
                if (s->model->known && usable) {
                    if (cost <= usable) {
                        load = cost / usable;
                    } else {
                        const double need = !s->streamed ? stage_guard_need(s->model, node, cost) : cost;
                        const double slack = cost - need;
                        load = slack > 0.0 && need <= usable
                            ? 1.0 + (cost - usable) / slack
                            : 2.0 + (need - usable) / GIB;
                    }
                }
                const double worst = fmax(prior, load);
                const double comp = fmax(cuts[i].compute[prev], (double)(end - from) / hw_w);
                const int at = k * M + j;
                const double cur_w = cuts[j].worst[cur];
                const double cur_c = cuts[j].compute[cur];
                bool better = isnan(cur_w);
                if (!better) {
                    if (hetero_cores && worst <= 1.0 && cur_w <= 1.0)
                        better = comp < cur_c - 1e-9 || (fabs(comp - cur_c) <= 1e-9 && worst < cur_w - 1e-9);
                    else
                        better = worst < cur_w - 1e-9 || (fabs(worst - cur_w) <= 1e-9 && comp < cur_c - 1e-9);
                }
                if (better) {
                    cuts[j].worst[cur] = worst;
                    cuts[j].compute[cur] = comp;
                    wfrom[at] = (uint16_t)i;
                }
                if (!timed || !isfinite(cuts[i].time[prev])) continue;
                if (s->model->known && usable && cost + (k == 0 ? extra : 0) > usable) continue;
                const double time = cuts[i].time[prev] + rate * (end - from);
                if (time < cuts[j].time[cur]) { cuts[j].time[cur] = time; tfrom[at] = (uint16_t)i; }
            }
        }
    }
    const double worst = cuts[M - 1].worst[n & 1];
    const bool have_fast = timed && isfinite(cuts[M - 1].time[n & 1]);
    if (isnan(worst) && !have_fast) { free(cuts); return out; }
    int e[MAXN];
    e[n - 1] = M - 1;
    const uint16_t *prev = have_fast ? tfrom : wfrom;
    for (int k = n - 1; k > 0; k--) e[k - 1] = prev[k * M + e[k]];
    out.fit = have_fast || worst <= 1 ? 0 : 1;
    int start = 0;
    for (int k = 0; k < n; k++) {
        if (k == n - 1) {
            snprintf(out.slices.s[order[k]], 24, "%d:output", start);
        } else {
            const int to = cuts[e[k]].layer - 1;
            snprintf(out.slices.s[order[k]], 24, "%d:%d", start, to);
            start = to + 1;
        }
    }
    free(cuts);
    out.slices.ok = true;
    return out;
}

static bool ss_holds(const splitctx *s, const int *order, int k, int from, int to, bool tail) {
    const pnode *node = SN(s, order[k]);
    const double usable = split_stage_room(s, node);
    const double cost = split_stage_cost(s, node, from, to, tail, k == 0);
    return s->streamed && stream_uses_sessions(s->model) ? usable > 0 && cost <= usable
                                                         : !s->model->known || !usable || cost <= usable;
}

static int ss_grow_from(const splitctx *s, const int *order, int k, int at) {
    int c = 0;
    while (at + c < s->L && ss_holds(s, order, k, at, at + c, false)) c++;
    return c;
}

static int ss_tail_cap(const splitctx *s, const int *order, int k) {
    int c = 0;
    while (c < s->L && ss_holds(s, order, k, s->L - 1 - c, s->L - 1, true)) c++;
    return c;
}

static void ss_slices_of(const int *order, int n, const int *takes, pslices *out) {
    int start = 0;
    for (int k = 0; k < n; k++) {
        if (k == n - 1) snprintf(out->s[order[k]], 24, "%d:output", start);
        else snprintf(out->s[order[k]], 24, "%d:%d", start, start + takes[k] - 1);
        start += takes[k];
    }
    out->ok = true;
}

static psplit slice_split(const splitctx *s, const int *order, int n) {
    psplit none;
    memset(&none, 0, sizeof(none));
    none.fit = 2;
    const int L = s->L;
    int takes[MAXN];
    int start = 0;
    double share_w[MAXN];
    bool by_time = s->has_rates;
    for (int k = 0; k < n && by_time; k++) {
        const double r = rate_of(s->rates, SN(s, order[k])->id);
        by_time = !isnan(r);
        share_w[k] = by_time ? 1.0 / r : 1.0;
        for (int j = 0; j < k && by_time; j++)
            by_time = strcmp(SN(s, order[j])->id, SN(s, order[k])->id) != 0;
    }
    const bool by_cores = !by_time && split_order_hetero_cores(s, order, n);
    if (by_cores) {
        for (int k = 0; k < n; k++) share_w[k] = SN(s, order[k])->gpuCores;
    }
    for (int k = 0; k < n - 1; k++) {
        int share = (L - start) / (n - k);
        if (by_time || by_cores) {
            double left = 0;
            for (int j = k; j < n; j++) left += share_w[j];
            share = by_cores ? (int)jround((double)(L - start) * share_w[k] / left)
                             : (int)((double)(L - start) * share_w[k] / left);
            const int reserve = n - 1 - k;
            if (share > L - start - reserve) share = L - start - reserve;
            if (share < 1) share = 1;
        }
        const int grow = ss_grow_from(s, order, k, start);
        const int take = grow < share ? grow : share;
        if (take < 1) return none;
        takes[k] = take;
        start += take;
    }
    takes[n - 1] = L - start;
    if (s->model->dsparkCapture && start > s->model->dsparkFirst) return none;
    if (takes[n - 1] < 1) return none;
    for (;;) {
        if (ss_holds(s, order, n - 1, L - takes[n - 1], L - 1, true)) break;
        bool moved = false;
        for (int k = n - 2; k >= 0 && takes[n - 1] > 1; k--) {
            int next[MAXN];
            memcpy(next, takes, sizeof(int) * (size_t)n);
            next[k] += 1;
            next[n - 1] -= 1;
            if (s->model->dsparkCapture && L - next[n - 1] > s->model->dsparkFirst) continue;
            bool head_fits = true;
            int at = 0;
            for (int j = 0; j < n - 1 && head_fits; j++) {
                if (!ss_holds(s, order, j, at, at + next[j] - 1, false)) head_fits = false;
                at += next[j];
            }
            if (head_fits) { memcpy(takes, next, sizeof(int) * (size_t)n); moved = true; break; }
        }
        if (!moved) {
            double weight[MAXN], weightLeft = 0;
            for (int k = 0; k < n; k++) {
                const int c = k == n - 1 ? ss_tail_cap(s, order, k)
                    : ss_grow_from(s, order, k, (int)jround((double)(k * L) / n));
                weight[k] = c > 1 ? c : 1;
                weightLeft += weight[k];
            }
            int t2[MAXN], at = 0;
            for (int k = 0; k < n; k++) {
                if (k == n - 1) {
                    if (L - at < 1) return none;
                    t2[k] = L - at;
                    break;
                }
                const int after = n - k - 1;
                const int share = (int)jround((L - at) * weight[k] / weightLeft);
                int take = share < L - at - after ? share : L - at - after;
                if (take < 1) take = 1;
                if (ss_grow_from(s, order, k, at) < 1 || take < 1) return none;
                t2[k] = take;
                at += take;
                weightLeft -= weight[k];
            }
            psplit out;
            memset(&out, 0, sizeof(out));
            ss_slices_of(order, n, t2, &out.slices);
            out.fit = 1;
            return out;
        }
    }
    psplit out;
    memset(&out, 0, sizeof(out));
    ss_slices_of(order, n, takes, &out.slices);
    out.fit = 0;
    return out;
}

static bool ss_find_fit(const splitctx *s, const int *order, int n, bool minimum, pslices *out) {
    if (s->L > GGUF_MAX_LAYERS) return false;
    const int count = s->cuts ? s->ncuts + 2 : s->L + 1;
    if (count <= n) return false;
    int pos[GGUF_MAX_LAYERS + 1];
    pos[0] = 0;
    for (int i = 1; i + 1 < count; i++) pos[i] = s->cuts ? s->cuts[i - 1] : i;
    pos[count - 1] = s->L;
    uint16_t prev[MAXN + 1][GGUF_MAX_LAYERS + 1];
    memset(prev[0], 0, (size_t)count * sizeof(prev[0][0]));
    prev[0][0] = 1;
    for (int k = 1; k <= n; k++) {
        const bool tail = k == n;
        const pnode *node = SN(s, order[k - 1]);
        const double room = split_stage_room(s, node);
        int latest = -1;
        bool reached = false;
        memset(prev[k], 0, (size_t)count * sizeof(prev[k][0]));
        for (int end = k; end <= count - 1 - (n - k); end++) {
            if (prev[k - 1][end - 1] && (!tail || !s->model->dsparkCapture || pos[end - 1] <= s->model->dsparkFirst))
                latest = end - 1;
            if (latest < 0 || (tail && end != count - 1)) continue;
            const int to = pos[end] - 1;
            for (int start = latest; start >= k - 1; start--) {
                if (!prev[k - 1][start]) continue;
                const int from = pos[start];
                const double cost = !s->streamed && minimum
                    ? stage_floor_need(s->model, node, from, to, s->ctx, tail, k == 1)
                    : split_stage_cost(s, node, from, to, tail, k == 1);
                if (s->streamed && stream_uses_sessions(s->model) ? room > 0 && cost <= room : room <= 0 || cost <= room) {
                    prev[k][end] = (uint16_t)(start + 1);
                    reached = true;
                    break;
                }
                if (!s->streamed) break;
            }
        }
        if (!reached) return false;
    }
    int takes[MAXN], end = count - 1;
    for (int k = n; k > 0; k--) {
        const int start = prev[k][end] - 1;
        takes[k - 1] = pos[end] - pos[start];
        end = start;
    }
    ss_slices_of(order, n, takes, out);
    return true;
}

static bool ss_keeps_candidate(const splitctx *s, const int *order, int n, const pslices *plan) {
    if (!plan->ok) return false;
    for (int k = 0; k < n; k++) {
        int from, to;
        if (!slice_range(plan->s[order[k]], s->L, &from, &to)) return false;
        if (k == n - 1 && s->model->dsparkCapture && from > s->model->dsparkFirst) return false;
        const pnode *node = SN(s, order[k]);
        const double room = split_stage_room(s, node);
        const double need = s->streamed ? split_stage_cost(s, node, from, to, k == n - 1, k == 0)
                                        : stage_floor_need(s->model, node, from, to, s->ctx, k == n - 1, k == 0);
        if (s->streamed && stream_uses_sessions(s->model) ? !(room > 0 && need <= room) : room > 0 && need > room) return false;
    }
    return true;
}

static psplit do_split(const splitctx *s, const int *order, int n, bool recover) {
    if (s->streamed && !stream_uses_sessions(s->model)) {
        if (s->cuts) return slice_split_at_cuts(s, order, n);
        const psplit out = slice_split(s, order, n);
        if (out.fit == 0) return out;
        const psplit exact = slice_split_at_cuts(s, order, n);
        return exact.slices.ok ? exact : out;
    }
    psplit out = s->cuts ? slice_split_at_cuts(s, order, n) : slice_split(s, order, n);
    if (!out.fit) return out;
    if (recover && !s->cuts && ss_find_fit(s, order, n, false, &out.slices)) { out.fit = 0; return out; }
    if (recover && !s->cuts && !s->streamed) {
        const psplit balanced = slice_split_at_cuts(s, order, n);
        if (balanced.slices.ok && ss_keeps_candidate(s, order, n, &balanced.slices)) {
            out = balanced;
            if (out.fit) {
                out.fit = 1;
                out.slices.estimatedOver = true;
            }
            return out;
        }
    }
    if (ss_keeps_candidate(s, order, n, &out.slices) || (recover && ss_find_fit(s, order, n, true, &out.slices))) {
        out.fit = 1;
        out.slices.estimatedOver = true;
    } else {
        out.fit = 2;
        out.slices.ok = false;
    }
    return out;
}

typedef struct { bool linked; double bps; bool known; } phop;

typedef struct {
    const splitctx *s;
    phop hops[MAXN][MAXN];
    const jv *ifs[MAXN];
    int workers[MAXN];
    int nw;
    int n;
    int seen, cap;
    int best[MAXN];
    double best_score[5];
} orderwalk;

static phop hop_get(orderwalk *o, int i, int j) {
    phop *h = &o->hops[i < j ? i : j][i < j ? j : i];
    if (!h->known) {
        const pw *w = o->s->w;
        const pnode *a = SN(o->s, i), *b = SN(o->s, j);
        const plink *l = link_between(w, a->id, b->id);
        h->linked = l && l->answered;
        h->bps = h->linked ? pair_link_rate(w, a->id, o->ifs[i], b->id, o->ifs[j]) : NAN;
        h->known = true;
    }
    return *h;
}

static bool score_better(const double *a, const double *b, int n) {
    for (int i = 0; i < n; i++) {
        const double tol = i == n - 1 ? 1e-9 * fmax(1, fabs(b[i])) : 0;
        if (a[i] < b[i] - tol) return true;
        if (a[i] > b[i] + tol) return false;
    }
    return false;
}

static void order_score(orderwalk *o, const int *order, bool recover, double out[5]) {
    const psplit sp = do_split(o->s, order, o->n, recover);
    double missing = 0, unrated = 0, perBit = 0;
    for (int k = 0; k + 1 < o->n; k++) {
        const phop h = hop_get(o, order[k], order[k + 1]);
        if (!h.linked) missing++;
        else if (isnan(h.bps) || !h.bps) unrated++;
        else perBit += 1e9 / h.bps;
    }
    out[0] = sp.fit == 2 ? 1 : 0;
    out[1] = missing;
    out[2] = sp.fit;
    out[3] = unrated;
    out[4] = perBit;
}

static void order_consider(orderwalk *o, const int *order, bool recover) {
    double sc[5];
    order_score(o, order, recover, sc);
    if (score_better(sc, o->best_score, 5)) {
        memcpy(o->best, order, sizeof(int) * (size_t)o->n);
        memcpy(o->best_score, sc, sizeof(sc));
    }
}

static void order_walk(orderwalk *o, int *path, int depth, bool *used) {
    if (depth == o->n) {
        if (o->seen++ >= o->cap) return;
        order_consider(o, path, o->n <= 3);
        return;
    }
    for (int j = 0; j < o->nw; j++) {
        if (used[j]) continue;
        used[j] = true;
        path[depth] = o->workers[j];
        order_walk(o, path, depth + 1, used);
        used[j] = false;
    }
}

static bool slice_order(const splitctx *s, const char *coordinatorId, int *order_out) {
    const int n = s->nodes->n;
    int asked = -1, selfIdx = -1;
    for (int i = 0; i < n; i++) {
        if (coordinatorId && strcmp(SN(s, i)->id, coordinatorId) == 0 && asked < 0) asked = i;
        if (SN(s, i)->self && selfIdx < 0) selfIdx = i;
    }
    if (asked >= 0) selfIdx = asked;
    if (selfIdx < 0) selfIdx = 0;
    orderwalk *o = calloc(1, sizeof(*o));
    if (!o) {
        order_out[0] = selfIdx;
        for (int i = 0, k = 1; i < n; i++) if (i != selfIdx) order_out[k++] = i;
        return n == 2;
    }
    o->s = s;
    o->n = n;
    for (int i = 0; i < n; i++) if (i != selfIdx) o->workers[o->nw++] = i;
    for (int i = 1; i < o->nw; i++) {
        const int x = o->workers[i];
        int j = i - 1;
        while (j >= 0 && Z(SN(s, o->workers[j])->memFree) > Z(SN(s, x)->memFree)) { o->workers[j + 1] = o->workers[j]; j--; }
        o->workers[j + 1] = x;
    }
    order_out[0] = selfIdx;
    for (int i = 0; i < o->nw; i++) order_out[i + 1] = o->workers[i];
    if (o->nw < 2) { free(o); return true; }
    for (int i = 0; i < n; i++) o->ifs[i] = machine_interfaces(s->w, SN(s, i)->id);
    memcpy(o->best, order_out, sizeof(int) * (size_t)n);
    order_score(o, o->best, true, o->best_score);
    o->cap = s->cuts || s->streamed ? 32 : (1 << 30);
    if (o->nw <= 7) {
        int path[MAXN];
        bool used[MAXN] = { false };
        path[0] = selfIdx;
        order_walk(o, path, 1, used);
    } else {
        int left[MAXN], nl = o->nw, path[MAXN], np = 1;
        memcpy(left, o->workers, sizeof(int) * (size_t)o->nw);
        path[0] = selfIdx;
        while (nl) {
            const int tail = path[np - 1];
            int pick = 0;
            for (int j = 1; j < nl; j++) {
                const phop a = hop_get(o, tail, left[j]), b = hop_get(o, tail, left[pick]);
                const bool ar = !isnan(a.bps) && a.bps, br = !isnan(b.bps) && b.bps;
                const double ca[3] = { a.linked ? 0 : 1, ar ? 0 : 1, ar ? 1e9 / a.bps : 0 };
                const double cb[3] = { b.linked ? 0 : 1, br ? 0 : 1, br ? 1e9 / b.bps : 0 };
                if (score_better(ca, cb, 3)) pick = j;
            }
            path[np++] = left[pick];
            for (int j = pick; j + 1 < nl; j++) left[j] = left[j + 1];
            nl--;
        }
        order_consider(o, path, true);
    }
    if (n > 3 && o->best_score[0] > 0) {
        int tight[MAXN];
        tight[0] = selfIdx;
        memcpy(tight + 1, o->workers, (size_t)o->nw * sizeof(*tight));
        for (int i = 2; i < n; i++) {
            const int x = tight[i];
            const double room = OR(machine_ceiling(SN(s, x)), INFINITY);
            int j = i;
            while (j > 1 && OR(machine_ceiling(SN(s, tight[j - 1])), INFINITY) > room) {
                tight[j] = tight[j - 1];
                j--;
            }
            tight[j] = x;
        }
        order_consider(o, tight, true);
    }
    memcpy(order_out, o->best, sizeof(int) * (size_t)n);
    free(o);
    return n <= 3;
}

static pslices slice_plan(pw *w, const nlist *nodes, int blocks, double modelBytes,
                          const char *coordinatorId, const prow *row, double ctx, bool streamed) {
    pslices out;
    memset(&out, 0, sizeof(out));
    const int L = blocks > 0 ? blocks : 0;
    const int n = nodes->n;
    if (n <= 1) { scpy(out.s[0], 24, "0:output"); out.ok = true; return out; }
    prow rb;
    if (!row) row = selected_row(w, &rb);
    int cuts[MAX_RULE_CUTS];
    const famrule *rule = family_rule(row_arch(row));
    int nc = pipeline_cuts(rule, L, cuts);
    if ((L && n > L) || (rule && rule->ncuts && n > nc + 1)) return out;
    if (!L) { scpy(out.s[0], 24, "0:output"); out.ok = true; return out; }
    const double bytes = modelBytes ? modelBytes : row_resident_bytes(row);
    smodel *model = malloc(sizeof(*model));
    if (!model) return out;
    stage_model(model, bytes, L, row ? row->gguf : NULL);
    stage_companions(model, w, row, streamed);
    stage_pipeline_companions(model, row, streamed);
    const bool streamSessions = streamed && stream_uses_sessions(model);
    if (streamSessions && (out.why = stream_model_refusal(model, true, false))) {
        free(model);
        return out;
    }
    splitctx s;
    memset(&s, 0, sizeof(s));
    s.w = w;
    s.nodes = nodes;
    s.L = L;
    s.model = model;
    s.ctx = ctx > 0 ? ctx : row_context(row);
    s.row = row;
    s.streamed = streamed;
    if (streamed && !streamSessions) s.streamGraph = whole_session_bytes(model, s.ctx, 0, false);
    if (rule && rule->ncuts) {
        s.cuts = cuts;
        s.ncuts = nc;
    } else if (!streamed && hy4_dfly_configured(row)) {
        const int lastCut = hy4_dfly_tail_limit(row, L);
        if (lastCut < n - 1 || lastCut > MAX_RULE_CUTS) { free(model); return out; }
        nc = 0;
        for (int i = 1; i <= lastCut; i++) cuts[nc++] = i;
        s.cuts = cuts;
        s.ncuts = nc;
    }
    s.streamStats = streamed && !streamSessions ? stream_stats_prepare(row, L) : NULL;
    s.hy4Stream = hy4_stream_config(w, row, s.ctx, streamed);
    prates rates;
    s.has_rates = measured_stage_rates(w, row, coordinatorId, &rates);
    s.rates = s.has_rates ? &rates : NULL;
    for (int i = 0; i < n; i++)
        s.leadExtra[i] = plan_kv_cache_bytes(w, row, "pipeline", w->nodes[nodes->idx[i]].id);
    int order[MAXN];
    const bool exhaustive = slice_order(&s, coordinatorId, order) && L <= GGUF_MAX_LAYERS;
    psplit sp = do_split(&s, order, n, true);
    sp.slices.fits = sp.fit == 0;
    sp.slices.exhaustive = exhaustive;
    free(s.streamStats);
    free(model);
    return sp.slices;
}

typedef struct { char name[NAME_CAP]; int layers; double need, room; } pshort;

static double slice_cost(pw *w, const char *slice, double modelBytes, int blocks, bool isOutput,
                         bool coordinator, const prow *row, double ctx) {
    int from, to;
    if (!slice_range(slice, blocks, &from, &to)) return 0;
    prow rb;
    if (!row) row = selected_row(w, &rb);
    smodel *model = malloc(sizeof(*model));
    if (!model) return 0;
    stage_model(model, modelBytes, blocks, row ? row->gguf : NULL);
    stage_companions(model, w, row, false);
    stage_pipeline_companions(model, row, false);
    const double cost = stage_cost(model, from, to, ctx > 0 ? ctx : row_context(row), isOutput, coordinator);
    free(model);
    return cost;
}


static int slice_shortfall(pw *w, const nlist *nodes, const pslices *plan, double modelBytes, int blocks,
                           int lead, pshort *out, const prow *row, double ctx) {
    int n = 0;
    if (!modelBytes || !blocks) return 0;
    for (int i = 0; i < nodes->n; i++) {
        const pnode *node = &w->nodes[nodes->idx[i]];
        const bool isOutput = nodes->n > 1 && ends_output(plan->s[i]);
        const double room = machine_ceiling(node);
        if (!room) continue;
        const double need = slice_cost(w, plan->s[i], modelBytes, blocks, isOutput,
                                       nodes->idx[i] == lead, row, ctx);
        if (need <= room) continue;
        pshort *x = &out[n++];
        scpy(x->name, sizeof(x->name), node->name[0] ? node->name : node->host);
        x->layers = layers_in(plan->s[i], blocks);
        x->need = need;
        x->room = room;
    }
    return n;
}

static int leader_fit(pw *w, const nlist *nodes, int blocks, double bytes, int idx,
                      const prow *row, double ctx, bool streamed) {
    const pslices plan = slice_plan(w, nodes, blocks, bytes, w->nodes[idx].id, row, ctx, streamed);
    if (!plan.ok) return 2;
    if (streamed) return plan.fits ? 0 : 2;
    return plan.estimatedOver ? 1 : 0;
}

typedef struct { const prow *row; } fitctx;

static int cmp_fitting(const pw *w, int a, int b, const void *ctx) {
    const fitctx *f = ctx;
    const bool ba = instance_of(w, a) != NULL, bb = instance_of(w, b) != NULL;
    if (ba != bb) return ba ? 1 : -1;
    const bool ha = !leader_lacks_weights(w, f->row, &w->nodes[a]), hb = !leader_lacks_weights(w, f->row, &w->nodes[b]);
    if (ha != hb) return hb ? 1 : -1;
    if (w->nodes[a].self != w->nodes[b].self) return w->nodes[b].self ? 1 : -1;
    const double ca = machine_ceiling(&w->nodes[a]), cb = machine_ceiling(&w->nodes[b]);
    return cb > ca ? 1 : (cb < ca ? -1 : 0);
}

static int fitting_leader_at(pw *w, int chosen, const prow *row, double ctx, bool streamed) {
    const nlist nodes = plan_nodes(w);
    prow rb;
    if (!row) row = selected_row(w, &rb);
    const int blocks = (int)row_blocks(row);
    const double bytes = row_resident_bytes(row);
    if (nodes.n < 2 || blocks < nodes.n || bytes <= 0) return -1;
    if (streamed && strcmp(row_arch(row), "hy_v4_flash") != 0 &&
        !jv_is_true(RG(row, "dflash")) && !jv_is_true(RG(row, "dspark"))) return -1;
    const int chosenFit = leader_fit(w, &nodes, blocks, bytes, chosen, row, ctx, streamed);
    if (chosenFit == 0) return -1;
    bool sendable = false;
    for (int i = 0; i < nodes.n && !sendable; i++) sendable = !leader_lacks_weights(w, row, &w->nodes[nodes.idx[i]]);
    int order[MAXN], no = 0;
    for (int i = 0; i < nodes.n; i++) {
        const int idx = nodes.idx[i];
        if (idx == chosen) continue;
        if (sendable || !leader_lacks_weights(w, row, &w->nodes[idx])) order[no++] = idx;
    }
    fitctx f = { row };
    stable_sort(w, order, no, cmp_fitting, &f);
    int advisory = -1;
    for (int i = 0; i < no; i++) {
        const int fit = leader_fit(w, &nodes, blocks, bytes, order[i], row, ctx, streamed);
        if (!fit) return order[i];
        if (advisory < 0 && fit < chosenFit) advisory = order[i];
    }
    return advisory;
}

static int fitting_leader(pw *w, int chosen) {
    return fitting_leader_at(w, chosen, NULL, w->c.ctxRun, run_streams(w));
}

static int plan_leader_at(pw *w, const prow *row, double ctx, bool streamed) {
    int lead = chosen_leader_for(w, row);
    if (lead >= 0 && strcmp(w->c.placement, "pipeline") == 0) {
        const int fit = fitting_leader_at(w, lead, row, ctx, streamed);
        if (fit >= 0) lead = fit;
    }
    return lead;
}

typedef struct {
    bool ok;
    int ranks[MAXN];
    int nranks;
    bool has_shares;
    double shares[MAXN];
    bool has_dense;
    double dense[MAXN];
    bool has_prefill;
    double prefill[MAXN];
    bool has_windows;
    double windows[MAXN];
    double windowTotal;
    double total;
    bool has_short;
    int shortNode;
    bool every;
    double needBytes, roomBytes;
} tsplit;

static bool tensor_reply_usable(const jv *v) {
    return v && (jv_is_obj(jv_get(v, "short")) || jv_is_arr(jv_get(v, "shares")) || jv_is_arr(jv_get(v, "windows")));
}

static const jv *tensor_answer(pw *w, const char *model, const char *ranks, double ctx, int sessions, jv **temp_out) {
    if (temp_out) *temp_out = NULL;
    char ask[2048];
    if (sessions > 1)
        snprintf(ask, sizeof(ask), "tensor/shares?model=%s&ranks=%s&ctx=%.0f&sessions=%d", model, ranks, ctx, sessions);
    else
        snprintf(ask, sizeof(ask), "tensor/shares?model=%s&ranks=%s&ctx=%.0f", model, ranks, ctx);
    for (int i = 0; i < w->nasks; i++)
        if (!strcmp(w->askKey[i], ask)) return w->askAnswer[i];
    if (w->probing_ctx) {
        if (w->tensorFixture) return jv_truthy(w->tensorFixture) ? w->tensorFixture : NULL;
        if (w->tensor_probe_skip || !w->hooks || !w->hooks->tensor_shares) return NULL;
        jb out = { 0 };
        if (!w->hooks->tensor_shares(w->hooks->ctx, model, ranks, ctx, sessions, &out) || !out.p) {
            jb_free(&out);
            w->tensor_probe_skip = true;
            return NULL;
        }
        jv *v = jv_parse(out.p);
        jb_free(&out);
        if (!tensor_reply_usable(v)) w->tensor_probe_skip = true;
        if (temp_out) *temp_out = v;
        return v;
    }
    if (w->nasks >= 16) return NULL;
    const int at = w->nasks++;
    scpy(w->askKey[at], sizeof(w->askKey[at]), ask);
    w->askAnswer[at] = NULL;
    if (w->tensorFixture) {
        w->askAnswer[at] = jv_truthy(w->tensorFixture) ? w->tensorFixture : NULL;
        return w->askAnswer[at];
    }
    if (!w->hooks || !w->hooks->tensor_shares || w->nowned >= 64) {
        w->tensor_probe_skip = true;
        return NULL;
    }
    jb out = { 0 };
    if (!w->hooks->tensor_shares(w->hooks->ctx, model, ranks, ctx, sessions, &out) || !out.p) {
        jb_free(&out);
        w->tensor_probe_skip = true;
        return NULL;
    }
    jv *v = jv_parse(out.p);
    jb_free(&out);
    if (!v) {
        w->tensor_probe_skip = true;
        return NULL;
    }
    if (!tensor_reply_usable(v)) w->tensor_probe_skip = true;
    w->owned[w->nowned++] = v;
    w->askAnswer[at] = v;
    return v;
}

static void tp_worker_order(const pw *w, const nlist *nodes, int lead, int *out, int *nout) {
    int n = 0;
    for (int i = 0; i < nodes->n; i++)
        if (nodes->idx[i] != lead) out[n++] = nodes->idx[i];
    bool hetero = false;
    for (int i = 1; i < n && !hetero; i++) {
        const pnode *a = &w->nodes[out[0]], *b = &w->nodes[out[i]];
        if ((a->memBw > 0 || b->memBw > 0) && fabs(a->memBw - b->memBw) > 1.0) hetero = true;
        if ((a->gpuCores > 0 || b->gpuCores > 0) && fabs(a->gpuCores - b->gpuCores) > 0.5) hetero = true;
    }
    if (hetero) {
        for (int i = 1; i < n; i++) {
            const int key = out[i];
            const pnode *kn = &w->nodes[key];
            int j = i - 1;
            while (j >= 0) {
                const pnode *jn = &w->nodes[out[j]];
                const bool after = kn->memBw > jn->memBw + 1.0 ||
                    (fabs(kn->memBw - jn->memBw) <= 1.0 && kn->gpuCores > jn->gpuCores + 0.5);
                if (!after) break;
                out[j + 1] = out[j];
                j--;
            }
            out[j + 1] = key;
        }
    }
    *nout = n;
}

static tsplit tensor_split(pw *w, const nlist *nodes, const prow *row, int lead, double ctx) {
    tsplit t;
    memset(&t, 0, sizeof(t));
    t.shortNode = -1;
    const char *model = row && row->id[0] ? row->id : (w->c.selected[0] ? w->c.selected : NULL);
    if (!model || lead < 0 || nodes->n < 2) return t;
    t.ranks[t.nranks++] = lead;
    int ordered[MAXN], nordered = 0;
    tp_worker_order(w, nodes, lead, ordered, &nordered);
    for (int i = 0; i < nordered; i++) t.ranks[t.nranks++] = ordered[i];
    char words[2048] = "";
    for (int k = 0; k < t.nranks; k++) {
        const pnode *n = &w->nodes[t.ranks[k]];
        char word[320];
        if (n->self) scpy(word, sizeof(word), "self");
        else {
            const char *addr = peer_address(w, n->id);
            if (n->port) snprintf(word, sizeof(word), "%s:%d", addr ? addr : n->host, n->port);
            else snprintf(word, sizeof(word), "%s:", addr ? addr : n->host);
            const char *colon = strchr(word, ':');
            if (!colon || colon == word || !colon[1]) return t;
            for (const char *d = colon + 1; *d; d++) if (*d < '0' || *d > '9') return t;
        }
        const size_t at = strlen(words);
        snprintf(words + at, sizeof(words) - at, "%s%s", k ? "," : "", word);
    }
    jv *temp_v = NULL;
    const int sessions = w->probing_ctx ? 1 : plan_sessions(w, row);
    const jv *v = tensor_answer(w, model, words, ctx, sessions, &temp_v);
    if (!v) { jv_free(temp_v); return t; }
    const jv *sh = jv_get(v, "short");
    if (jv_is_obj(sh)) {
        t.ok = true;
        t.has_short = true;
        const int r = (int)Z(M(jv_get(sh, "rank")));
        t.shortNode = r >= 0 && r < t.nranks ? t.ranks[r] : -1;
        t.every = jv_truthy(jv_get(sh, "every"));
        t.needBytes = M(jv_get(sh, "needBytes"));
        t.roomBytes = M(jv_get(sh, "roomBytes"));
        const jv *sp = jv_get(sh, "split");
        if (jv_is_arr(sp) && jv_len(sp) == t.nranks) {
            t.has_shares = true;
            for (int k = 0; k < t.nranks; k++) { t.shares[k] = jv_num(jv_at(sp, k), 0); t.total += t.shares[k]; }
            const jv *ds = jv_get(sh, "dense");
            if (jv_is_arr(ds) && jv_len(ds) == t.nranks) {
                t.has_dense = true;
                for (int k = 0; k < t.nranks; k++) t.dense[k] = jv_num(jv_at(ds, k), 0);
            }
        }
        jv_free(temp_v);
        return t;
    }
    const jv *shares = jv_get(v, "shares");
    const jv *windows = jv_get(v, "windows");
    const double mapped_of = M(jv_get(v, "experts"));
    if (jv_is_arr(windows) && jv_len(windows) == t.nranks && mapped_of > 0) {
        t.ok = true;
        t.has_windows = true;
        t.windowTotal = mapped_of;
        for (int k = 0; k < t.nranks; k++) t.windows[k] = jv_num(jv_at(windows, k), 0);
    }
    if (!jv_is_arr(shares) || jv_len(shares) != t.nranks) { jv_free(temp_v); return t; }
    t.ok = true;
    t.has_shares = true;
    for (int k = 0; k < t.nranks; k++) { t.shares[k] = jv_num(jv_at(shares, k), 0); t.total += t.shares[k]; }
    const jv *ds = jv_get(v, "denseShares");
    if (jv_is_arr(ds) && jv_len(ds) == t.nranks) {
        t.has_dense = true;
        for (int k = 0; k < t.nranks; k++) t.dense[k] = jv_num(jv_at(ds, k), 0);
    }
    const jv *pf = jv_get(v, "prefillShares");
    if (jv_is_arr(pf) && jv_len(pf) == t.nranks) {
        t.has_prefill = true;
        for (int k = 0; k < t.nranks; k++) t.prefill[k] = jv_num(jv_at(pf, k), 0);
    }
    jv_free(temp_v);
    return t;
}

static double tensor_share_bytes(double bytes, double expertBytes, int n) {
    const double expert = Z(expertBytes);
    if (!n || expert <= 0 || expert >= bytes) return bytes / n;
    return bytes - expert + expert / n;
}

static double tensor_node_bytes(double bytes, double expertBytes, int nnodes, const tsplit *t, int idx) {
    const double expert = Z(expertBytes);
    double mine = 0, total = t->total;
    bool any = false;
    if (t->ok && t->has_windows) {
        total = t->windowTotal;
        for (int k = 0; k < t->nranks; k++)
            if (t->ranks[k] == idx) { mine += t->windows[k]; any = true; }
    } else if (t->ok && t->has_shares) {
        double d0 = 0, p0 = 0;
        for (int k = 0; k < t->nranks; k++) {
            double span = t->shares[k];
            if (t->has_prefill) {
                span = fmax(d0 + t->shares[k], p0 + t->prefill[k]) - fmin(d0, p0);
                d0 += t->shares[k];
                p0 += t->prefill[k];
            }
            if (t->ranks[k] == idx) { mine += span; any = true; }
        }
    }
    if (!any || expert <= 0 || expert >= bytes || !total) return tensor_share_bytes(bytes, expertBytes, nnodes);
    return (bytes - expert) + expert * mine / total;
}

static bool ergo_setting_switch(const jv *v, const char *env, const char *name, bool def) {
    if (jv_is_str(v)) {
        const char *s = jv_s(v);
        if (!strcmp(s, "on") || !strcmp(s, "true") || !strcmp(s, "1")) return true;
        if (!strcmp(s, "off") || !strcmp(s, "false") || !strcmp(s, "0")) return false;
    } else if (jv_is_true(v)) {
        return true;
    } else if (jv_is_false(v)) {
        return false;
    }
    return hy4_env_flag(env, name, def);
}

static bool ergo_tp_switches(const prow *row, const ergo_shape *eg, int world,
                             bool *attn, bool *ffn, bool *vocab, bool *worker_head) {
    if (!row || !eg || world < 2 || world > (int)DS4_TP_SHARE_SLOTS) return false;
    const char *env = jv_str(RG(row, "extraEnv"));
    *attn = ergo_setting_switch(RG(row, "tpAttnSplit"), env, "DS4_ERGO_TP_ATTN_SPLIT", true) &&
        (double)world <= eg->headKv;
    *ffn = hy4_env_flag(env, "DS4_ERGO_TP_FFN_SPLIT", true) && eg->ffDense >= world && eg->ffShared >= world;
    *vocab = ergo_setting_switch(RG(row, "tpVocabSplit"), env, "DS4_ERGO_TP_VOCAB_SPLIT", false);
    *worker_head = hy4_env_flag(env, "DS4_TP_WORKER_HEAD", false);
    return true;
}

static void ergo_tp_share_arrays(const tsplit *t, int world,
                                 uint32_t exp_sh[DS4_TP_SHARE_SLOTS], const uint32_t **exp_ptr,
                                 uint32_t dense_sh[DS4_TP_SHARE_SLOTS], const uint32_t **dense_ptr) {
    *exp_ptr = NULL;
    *dense_ptr = NULL;
    if (!t || !t->ok || t->nranks != world || world < 2 || world > (int)DS4_TP_SHARE_SLOTS) return;
    if (t->has_shares && t->total > 0) {
        for (int r = 0; r < world; r++) exp_sh[r] = (uint32_t)fmax(0.0, jround(t->shares[r]));
        *exp_ptr = exp_sh;
    }
    if (t->has_dense) {
        bool ok = true;
        for (int r = 0; r < world; r++) {
            dense_sh[r] = (uint32_t)fmax(0.0, jround(t->dense[r]));
            if (!dense_sh[r]) ok = false;
        }
        if (ok) *dense_ptr = dense_sh;
    }
}

static double ergo_tensor_node_bytes(const prow *row, double bytes, double expertBytes,
                                     int world, const tsplit *t, int idx, int lead) {
    ergo_shape eg;
    if (!row || strcmp(row_arch(row), "ergo") != 0 || world < 2 || world > (int)DS4_TP_SHARE_SLOTS ||
        !ergo_shape_read(&eg, jv_get(row->gguf, "shape")))
        return tensor_node_bytes(bytes, expertBytes, world, t, idx);
    const double expert = Z(expertBytes);
    if (expert <= 0 || expert >= bytes) return tensor_node_bytes(bytes, expertBytes, world, t, idx);
    bool attn_on = false, ffn_on = false, vocab_on = false, worker_head = false;
    ergo_tp_switches(row, &eg, world, &attn_on, &ffn_on, &vocab_on, &worker_head);
    uint32_t exp_sh[DS4_TP_SHARE_SLOTS] = {0}, dense_sh[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t *exp_ptr = NULL, *dense_ptr = NULL;
    ergo_tp_share_arrays(t, world, exp_sh, &exp_ptr, dense_sh, &dense_ptr);
    const uint32_t *dsh = dense_ptr ? dense_ptr : exp_ptr;
    const double E = eg.embd, D = eg.headDim, H = eg.head, HK = eg.headKv;
    const jv *dense = jv_get(row->gguf, "ergoDenseBytes");
    const bool measured = jv_is_arr(dense) && jv_len(dense) == 3 && jv_num(jv_at(dense, 0), 0) > 0 &&
        jv_num(jv_at(dense, 1), 0) > 0 && jv_num(jv_at(dense, 2), 0) > 0;
    const double attn_bytes = measured ? jv_num(jv_at(dense, 0), 0)
        : (double)eg.layers * E * (2.0 * H + 2.0 * HK) * D * 2.0;
    const double ffn_dense_bytes = measured ? jv_num(jv_at(dense, 1), 0)
        : (double)eg.leadDense * 2.0 * E * eg.ffDense * 2.0;
    const double ffn_shared_bytes = measured ? jv_num(jv_at(dense, 2), 0)
        : (double)(eg.layers - eg.leadDense) * 2.0 * E * eg.ffShared * 2.0;
    const double head_bytes = E * eg.vocab * 2.0;
    const double accounted = expert + attn_bytes + ffn_dense_bytes + ffn_shared_bytes + head_bytes;
    const double replicated = bytes > accounted ? bytes - accounted : 0.0;
    double total = 0.0;
    bool matched = false;
    for (int r = 0; r < world; r++) {
        const bool mine = (t && t->nranks == world) ? t->ranks[r] == idx : (r == 0 ? idx == lead : r == 1 && idx != lead);
        if (!mine) continue;
        matched = true;
        uint32_t kv0 = 0u, nkv = (uint32_t)HK;
        if (attn_on) ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, (uint32_t)HK, 1u, &kv0, &nkv);
        uint32_t dc0 = 0u, dnc = (uint32_t)eg.ffDense, sc0 = 0u, snc = (uint32_t)eg.ffShared;
        if (ffn_on) {
            ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, (uint32_t)eg.ffDense,
                                            ds4_ergo_tp_ffn_align_inline((uint32_t)eg.ffDense, (uint32_t)world), &dc0, &dnc);
            ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, (uint32_t)eg.ffShared,
                                            ds4_ergo_tp_ffn_align_inline((uint32_t)eg.ffShared, (uint32_t)world), &sc0, &snc);
        }
        uint32_t v0 = 0u, nv = (uint32_t)eg.vocab;
        if (vocab_on && r != 0 && !worker_head)
            ds4_tp_dense_range_inline(dense_ptr, (uint32_t)r, (uint32_t)world, (uint32_t)eg.vocab, 32u, &v0, &nv);
        const double exp_frac = exp_ptr ? t->shares[r] / t->total : 1.0 / (double)world;
        total += replicated + expert * exp_frac;
        total += attn_on ? attn_bytes * (double)nkv / HK : attn_bytes;
        total += ffn_on ? ffn_dense_bytes * (double)dnc / eg.ffDense + ffn_shared_bytes * (double)snc / eg.ffShared
                        : ffn_dense_bytes + ffn_shared_bytes;
        if (r == 0 || worker_head) total += head_bytes;
        else if (vocab_on) total += head_bytes * (double)nv / eg.vocab;
    }
    return matched ? total : tensor_node_bytes(bytes, expertBytes, world, t, idx);
}

static double plan_tensor_rank_bytes(const pw *w, const prow *row, double bytes, double ctx,
                                     int world, const tsplit *t, int idx, int lead,
                                     double leader_default, double worker_default) {
    if (!row || strcmp(row_arch(row), "ergo") != 0 || world < 2 || world > (int)DS4_TP_SHARE_SLOTS)
        return idx == lead ? leader_default : worker_default;
    const int blocks = (int)row_blocks(row);
    if (blocks < 1) return idx == lead ? leader_default : worker_default;
    smodel *model = malloc(sizeof(*model));
    if (!model) return idx == lead ? leader_default : worker_default;
    stage_model(model, bytes, blocks, row->gguf);
    stage_companions(model, w, row, false);
    const double c = fmax(1.0, floor(Z(ctx)));
    double out = idx == lead ? leader_default : worker_default;
    if (model->measured && model->ergo) {
        bool attn_on = false, ffn_on = false, vocab_on = false, worker_head = false;
        ergo_tp_switches(row, &model->eg, world, &attn_on, &ffn_on, &vocab_on, &worker_head);
        uint32_t exp_sh[DS4_TP_SHARE_SLOTS] = {0}, dense_sh[DS4_TP_SHARE_SLOTS] = {0};
        const uint32_t *exp_ptr = NULL, *dense_ptr = NULL;
        ergo_tp_share_arrays(t, world, exp_sh, &exp_ptr, dense_sh, &dense_ptr);
        const uint32_t *dsh = dense_ptr ? dense_ptr : exp_ptr;
        const double cap = ergo_prefill_cap_for(model->eg.chunk, c);
        const double kv_full = ergo_cache_bytes(&model->eg, c, 0, model->L - 1);
        const double ws = ergo_shared_bytes(&model->eg, c) + model->eg.vocab * 4.0;
        const double bounce_one = (ffn_on ? 2.0 : 1.0) * cap * model->eg.embd * 4.0;
        const double bounce = (world > 2 ? (double)world : 2.0) * bounce_one;
        const double dspark = model->ergoDspark
            ? model->drafterBytes + ergo_dspark_session(model, 0, model->L - 1, c, false, true, true) : 0.0;
        const double vision = model->visionOn ? model->visionFile + 512.0 * 1048576.0 : 0.0;
        double sum = 0.0;
        bool matched = false;
        for (int r = 0; r < world; r++) {
            const bool mine = (t && t->nranks == world) ? t->ranks[r] == idx : (r == 0 ? idx == lead : r == 1 && idx != lead);
            if (!mine) continue;
            matched = true;
            uint32_t kv0 = 0u, nkv = (uint32_t)model->eg.headKv;
            if (attn_on)
                ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, (uint32_t)model->eg.headKv, 1u, &kv0, &nkv);
            sum += kv_full * (attn_on ? (double)nkv / model->eg.headKv : 1.0) + ws + bounce;
            if (r == 0) sum += dspark + vision;
        }
        if (matched) out = sum;
    }
    free(model);
    return out;
}

static double ergo_tensor_more_session_bytes(const prow *row, const smodel *m, double ctx,
                                             int world, const tsplit *t, int idx, int lead) {
    const double c = fmax(1.0, floor(Z(ctx)));
    bool attn_on = false, ffn_on = false, vocab_on = false, worker_head = false;
    ergo_tp_switches(row, &m->eg, world, &attn_on, &ffn_on, &vocab_on, &worker_head);
    uint32_t exp_sh[DS4_TP_SHARE_SLOTS] = {0}, dense_sh[DS4_TP_SHARE_SLOTS] = {0};
    const uint32_t *exp_ptr = NULL, *dense_ptr = NULL;
    ergo_tp_share_arrays(t, world, exp_sh, &exp_ptr, dense_sh, &dense_ptr);
    const uint32_t *dsh = dense_ptr ? dense_ptr : exp_ptr;
    const double cap = ergo_prefill_cap_for(m->eg.chunk, c);
    const double kv_full = ergo_cache_bytes(&m->eg, c, 0, m->L - 1);
    const double bounce_one = (ffn_on ? 2.0 : 1.0) * cap * m->eg.embd * 4.0;
    const double bounce = (world > 2 ? (double)world : 2.0) * bounce_one;
    const double dspark_sess = m->ergoDspark ? ergo_dspark_session(m, 0, m->L - 1, c, false, true, true) : 0.0;
    double sum = 0.0;
    for (int r = 0; r < world; r++) {
        const bool mine = (t && t->nranks == world) ? t->ranks[r] == idx : (r == 0 ? idx == lead : r == 1 && idx != lead);
        if (!mine) continue;
        uint32_t kv0 = 0u, nkv = (uint32_t)m->eg.headKv;
        if (attn_on)
            ds4_tp_dense_split_every_inline(dsh, (uint32_t)r, (uint32_t)world, (uint32_t)m->eg.headKv, 1u, &kv0, &nkv);
        sum += kv_full * (attn_on ? (double)nkv / m->eg.headKv : 1.0) + m->eg.vocab * 4.0 + bounce;
        if (r == 0) sum += dspark_sess;
    }
    return sum;
}

static const char *where_word(const pnode *n) {
    return n->self ? "this machine" : (n->name[0] ? n->name : n->host);
}

static const char *Where_word(const pnode *n) {
    static _Thread_local char ring[8][NAME_CAP];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 7u];
    scpy(out, NAME_CAP, where_word(n));
    if (out[0] >= 'a' && out[0] <= 'z') out[0] = (char)(out[0] - 'a' + 'A');
    return out;
}

static const char *mac_word(const pnode *n) {
    return n->self ? "this Mac" : (n->name[0] ? n->name : n->host);
}

static const char *Mac_word(const pnode *n) {
    static _Thread_local char ring[8][NAME_CAP];
    static _Thread_local unsigned at;
    char *out = ring[at++ & 7u];
    scpy(out, NAME_CAP, mac_word(n));
    if (out[0] >= 'a' && out[0] <= 'z') out[0] = (char)(out[0] - 'a' + 'A');
    return out;
}

static bool bench_uses_node(const pw *w, int idx) {
    if (jv_truthy(jv_get(instance_of(w, idx), "benchmark"))) return true;
    const pnode *node = &w->nodes[idx];
    for (int i = 0; i < w->n; i++) {
        const pnode *owner = &w->nodes[i];
        const jv *sup = owner->self ? w->sup : peer_payload(w, topo_peer(w, owner->id)).j;
        const jv *bench = jv_get(sup, "benchmark");
        if (!jv_truthy(bench)) continue;
        if (i == idx) return true;
        const jv *machines = jv_get(bench, "machineIds");
        for (int k = 0; k < jv_len(machines); k++)
            if (strcmp(jv_s(jv_at(machines, k)), node->id) == 0) return true;
    }
    return false;
}

static void bench_blocking(pw *w, ptext *t) {
    t->s[0] = '\0';
    nlist plan = plan_nodes(w);
    if (strcmp(w->c.placement, "single") == 0) {
        const int lead = leader_node(w);
        plan.n = lead >= 0 ? 1 : 0;
        plan.idx[0] = lead;
    }
    int held[MAXN], nh = 0;
    for (int i = 0; i < plan.n; i++) {
        if (bench_uses_node(w, plan.idx[i])) held[nh++] = plan.idx[i];
    }
    if (!nh) return;
    if (nh == 1 && w->nodes[held[0]].self) {
        tx_cat(t, "A benchmark is running on this machine. Launch is back when it ends.");
        return;
    }
    for (int i = 0; i < nh; i++) {
        const pnode *n = &w->nodes[held[i]];
        tx_catf(t, "%s%s", i ? ", " : "", n->self ? "This machine" : (n->name[0] ? n->name : NODE_LABEL(w, n->id)));
    }
    tx_cat(t, nh > 1 ? " are running a benchmark. Launch is back when it ends."
                     : " is running a benchmark. Launch is back when it ends.");
}

static void leader_refusal(pw *w, ptext *t) {
    t->s[0] = '\0';
    if (w->c.blend[0]) {
        const char *names[MAXN];
        const int nn = blend_names(w, names);
        const int lead = leader_node(w);
        if (lead < 0) {
            tx_catf(t, "%s isn't responding, so nothing can be started on it", nn > 0 ? names[0] : "its first machine");
            return;
        }
        const jv *inst = instance_of(w, lead);
        if (!w->nodes[lead].self && serving_other_run(w, lead)) {
            const char *model = jv_str(jv_get(inst, "modelId"));
            tx_catf(t, "%s is already running %s. Stop it first to start another model there.",
                    w->nodes[lead].name[0] ? w->nodes[lead].name : NODE_LABEL(w, w->nodes[lead].id),
                    model && model[0] ? model : "a model");
        }
        return;
    }
    if (!w->c.node[0]) return;
    const int idx = node_index(w, w->c.node);
    if (idx < 0) {
        tx_catf(t, "%s isn't responding, so nothing can be started on it", NODE_LABEL(w, w->c.node));
        return;
    }
    const jv *inst = instance_of(w, idx);
    if (!w->nodes[idx].self && serving_other_run(w, idx)) {
        const char *model = jv_str(jv_get(inst, "modelId"));
        tx_catf(t, "%s is already running %s. Stop it first to start another model there.",
                w->nodes[idx].name[0] ? w->nodes[idx].name : NODE_LABEL(w, w->c.node),
                model && model[0] ? model : "a model");
    }
}

typedef struct { bool ok; char id[ID_CAP], name[NAME_CAP], host[256]; int port; } psender;

static void self_sender_host(const pw *w, char *out, size_t cap) {
    const jv *ifs = jv_path(w->sup, "host.interfaces");
    const char *best = NULL;
    double best_bps = -1.0;
    bool best_non_ll = false;
    for (int i = 0; i < jv_len(ifs); i++) {
        const jv *x = jv_at(ifs, i);
        if (!jv_is_true(jv_get(x, "up")) || jv_is_true(jv_get(x, "loopback"))) continue;
        const char *ip = jv_str(jv_get(x, "ipv4"));
        if (!ip || !ip[0]) continue;
        const double bps = M(jv_get(x, "speedBps"));
        if (isnan(bps) || bps <= 0) continue;
        const bool ll = strncmp(ip, "169.254.", 8) == 0;
        const bool tb = strcmp(jv_s(jv_get(x, "kind")), "thunderbolt") == 0;
        if (ll && !tb) continue;
        const bool non_ll = !ll;
        if (!best || bps > best_bps || (bps == best_bps && non_ll && !best_non_ll)) {
            best = ip;
            best_bps = bps;
            best_non_ll = non_ll;
        }
    }
    if (best) { scpy(out, cap, best); return; }
    self_host(w, out, cap);
}

static int self_sender_port(const pw *w) {
    if (w->hooks && w->hooks->self_port > 0) return w->hooks->self_port;
    const jv *list = peers_arr(w);
    for (int i = 0; i < jv_len(list); i++) {
        const jv *p = jv_at(list, i);
        if (!jv_truthy(jv_get(p, "self"))) continue;
        const int port = (int)Z(M(jv_get(p, "port")));
        if (port > 0) return port;
    }
    return 0;
}

static psender weights_sender(pw *w, const prow *row, int lead) {
    psender s;
    memset(&s, 0, sizeof(s));
    if (!row || lead < 0 || !leader_lacks_weights(w, row, &w->nodes[lead])) return s;
    const nlist plan = plan_nodes(w);
    for (int i = 0; i < plan.n; i++) {
        const pnode *n = &w->nodes[plan.idx[i]];
        if (n->self || leader_lacks_weights(w, row, n)) continue;
        s.ok = true;
        scpy(s.id, sizeof(s.id), n->id);
        scpy(s.name, sizeof(s.name), n->name);
        scpy(s.host, sizeof(s.host), n->host);
        s.port = n->port;
        return s;
    }
    if (!w->failover_why) {
        const jv *h = RG(row, "holders");
        for (int i = 0; i < jv_len(h); i++) {
            const char *id = jv_str(jv_get(jv_at(h, i), "nodeId"));
            if (!id || !id[0]) continue;
            if (w->has_self && strcmp(id, w->self_id) == 0) continue;
            const jv *p = peer_for_node(w, id);
            if (!p) continue;
            const char *host = jv_str(jv_get(p, "host"));
            const double port = Z(M(jv_get(p, "port")));
            if (!host || !host[0] || !port) continue;
            s.ok = true;
            scpy(s.id, sizeof(s.id), id);
            label_of(w, id, s.name, sizeof(s.name));
            scpy(s.host, sizeof(s.host), host);
            s.port = (int)port;
            return s;
        }
    }
    if (w->n > 0 && w->nodes[0].self && lead != 0 &&
        (!w->failover_why || nlist_has(&plan, 0)) &&
        !leader_lacks_weights(w, row, &w->nodes[0])) {
        const int port = self_sender_port(w);
        if (port > 0) {
            s.ok = true;
            scpy(s.id, sizeof(s.id), w->nodes[0].id);
            scpy(s.name, sizeof(s.name), w->nodes[0].name);
            self_sender_host(w, s.host, sizeof(s.host));
            s.port = port;
            return s;
        }
    }
    return s;
}

static bool row_orphan_slice(const pw *w, const prow *row) {
    if (!row_sliced_only(w, row)) return false;
    bool any = false;
    if (jv_is_true(RG(row, "sliced"))) {
        any = true;
        if (!jv_is_false(RG(row, "slicePinned"))) return false;
    }
    const jv *sh = RG(row, "slicedHolders");
    for (int i = 0; i < jv_len(sh); i++) {
        const jv *x = jv_at(sh, i);
        if (!jv_truthy(jv_get(x, "nodeId"))) continue;
        any = true;
        if (!jv_is_false(jv_get(x, "pinned"))) return false;
    }
    return any;
}

static void append_slice_holder_names(const pw *w, const prow *row, ptext *t) {
    int k = 0;
    if (w && w->n > 0 && w->nodes[0].self && jv_is_true(RG(row, "sliced"))) {
        tx_catf(t, "%s", w->nodes[0].name[0] ? w->nodes[0].name : "this machine");
        k++;
    }
    const jv *sh = RG(row, "slicedHolders");
    for (int i = 0; i < jv_len(sh); i++) {
        const jv *x = jv_at(sh, i);
        if (!jv_truthy(jv_get(x, "nodeId"))) continue;
        const char *name = jv_str(jv_get(x, "name"));
        tx_catf(t, "%s%s", k++ ? ", " : "", name && name[0] ? name : jv_s(jv_get(x, "nodeId")));
    }
    if (!k && w) {
        for (int i = 0; i < w->n; i++) {
            if (!node_holds_slice_of(w, row, &w->nodes[i])) continue;
            const char *name = w->nodes[i].self
                ? (w->nodes[i].name[0] ? w->nodes[i].name : "this machine")
                : (w->nodes[i].name[0] ? w->nodes[i].name : NODE_LABEL(w, w->nodes[i].id));
            tx_catf(t, "%s%s", k++ ? ", " : "", name);
        }
    }
    if (!k) tx_cat(t, "another Mac");
}

static void weights_refusal_for(pw *w, const prow *row, int lead, ptext *t) {
    t->s[0] = '\0';
    if (lead < 0 || !leader_lacks_weights(w, row, &w->nodes[lead]) || weights_sender(w, row, lead).ok) return;
    if (row_sliced_only(w, row)) {
        const pnode *L = &w->nodes[lead];
        const char *file = base_name(row->model);
        const char *name = file[0] ? file : row->id;
        if (row_orphan_slice(w, row)) {
            tx_catf(t, "%s is missing its full weights; only an incomplete part remains on ", name);
            append_slice_holder_names(w, row, t);
            tx_cat(t, ". Download it again to run.");
            return;
        }
        if (!strcmp(w->c.placement, "tensor") || !strcmp(w->c.placement, "pipeline")) {
            if (!node_holds_slice_of(w, row, L)) {
                const char *who = L->self ? "this machine" : (L->name[0] ? L->name : NODE_LABEL(w, L->id));
                tx_catf(t, "%s isn't on %s; only parts of it are on ", name, who);
                append_slice_holder_names(w, row, t);
                tx_cat(t, ". Download it again, or start from a Mac that holds part of it.");
                return;
            }
            return;
        }
        tx_catf(t, "%s needs the whole model on one Mac, and this model is split across Macs.",
                !strcmp(w->c.placement, "helper") ? "Co-Prefill" : "Single");
        return;
    }
    const pnode *L = &w->nodes[lead];
    const char *who = L->self ? "This machine" : (L->name[0] ? L->name : NODE_LABEL(w, L->id));
    const jv *h = RG(row, "holders");
    const bool self_holds = w->n > 0 && w->nodes[0].self && !leader_lacks_weights(w, row, &w->nodes[0]);
    int holders = self_holds ? 1 : 0;
    for (int i = 0; i < jv_len(h); i++) if (jv_truthy(jv_get(jv_at(h, i), "nodeId"))) holders++;
    if (!holders) {
        const char *file = base_name(row->model);
        tx_catf(t, "%s isn't on %s, and no machine that answers has it.", file[0] ? file : row->id,
                L->self ? "this machine" : who);
        return;
    }
    if (!strcmp(w->c.placement, "single"))
        tx_cat(t, "Single needs the model's weights on the machine it starts on. They are on ");
    else tx_catf(t, "%s needs the model's weights on the machine it starts on. They are on ",
                 !strcmp(w->c.placement, "tensor") ? "Tensor" : "Pipeline");
    int k = 0;
    if (self_holds) {
        tx_catf(t, "%s", w->nodes[0].name[0] ? w->nodes[0].name : "this machine");
        k++;
    }
    for (int i = 0; i < jv_len(h); i++) {
        const jv *x = jv_at(h, i);
        if (!jv_truthy(jv_get(x, "nodeId"))) continue;
        const char *name = jv_str(jv_get(x, "name"));
        tx_catf(t, "%s%s", k++ ? ", " : "", name && name[0] ? name : jv_s(jv_get(x, "nodeId")));
    }
    tx_catf(t, ". %s doesn\xe2\x80\x99t have them.", who);
}

static void weights_refusal(pw *w, ptext *t) {
    prow rb;
    weights_refusal_for(w, selected_row(w, &rb), leader_node(w), t);
}

static void wired_cap_tail(const pnode *node, double room, ptext *t) {
    t->s[0] = '\0';
    if (!node) return;
    const double total = Z(node->memTotal), wired = Z(node->gpu);
    if (!total || !wired || wired >= total) return;
    const double ceiling = Z(node->ceiling);
    if (ceiling > 0 && ceiling < wired) return;
    const double raisedBytes = total - 16 * GIB;
    if (raisedBytes <= room) return;
    tx_catf(t, ": macOS lets the GPU use only part of the machine\xe2\x80\x99s %s of memory. "
               "To raise it, run: sudo sysctl iogpu.wired_limit_mb=%.0f.",
            FB(total), floor(raisedBytes / (1024 * 1024)));
}

typedef struct {
    bool on;
    const prow *row;
    double bytes, ctx;
    bool streamed;
} psizing;

static double v41_rank_fixed(const smodel *m, int from, int to, double weights,
                             bool hasVision, bool hasDrafter, bool dflyHere);
static bool helper_size(pw *w, const prow *row, int lead, int helper, int blocks, double bytes, double ctx,
                        bool streamed, phelper *out, ptext *why);
static bool helpers_plan_size(pw *w, const prow *row, const nlist *nodes, int lead, int blocks, double bytes,
                              double ctx, bool streamed, phelper *out, ptext *why);

static bool placed_allows_streaming(const pw *w, const prow *row, const nlist *nodes, const char *placed) {
    if (!row || !streams_offered(row)) return false;
    const famrule *rule = family_rule(row_arch(row));
    const bool multi = nodes && nodes->n > 1;
    if (row_sliced_only(w, row) && !(multi && !strcmp(placed, "pipeline"))) return false;
    if (rule && rule->pipelineStreaming == 0 && multi && !strcmp(placed, "pipeline")) return false;
    if (strcmp(placed, "single") != 0 && !strcmp(row_arch(row), "qwen4exp")) return false;
    if (multi && !strcmp(placed, "tensor") && !strcmp(row_arch(row), "hy_v4_flash")) return false;
    if (multi && !strcmp(placed, "helper") && helper_refuses_streaming(row)) return false;
    return true;
}

static bool v41_rank_fits_budget(const smodel *m, const pnode *n, int from, int to, double weights, double ctx,
                                 bool hasVision, bool hasDrafter, bool dflyHere) {
    if (!stage_has_overhead(m) || !m->v41) return true;
    double budget = v41_budget(n);
    const double ceil = Z(n->ceiling);
    if (budget > 0 && ceil > 0 && ceil < budget) budget = ceil;
    if (!(budget > 0)) return true;
    const double each = ds41_graph_bytes(&m->s41, ctx, from, to) +
                        (m->v41Dfly ? ds41_spec_session_bytes(m, dflyHere) : 0);
    if (!(each > 0)) return true;
    const double fixed = v41_rank_fixed(m, from, to, weights, hasVision, hasDrafter, dflyHere);
    return fixed + each < budget;
}

static int single_target_node(pw *w, const nlist *nodes, const prow *row, double ctx, bool streamed) {
    const int lead = plan_leader_at(w, row, ctx, streamed);
    for (int i = 0; i < nodes->n; i++) if (nodes->idx[i] == lead) return nodes->idx[i];
    for (int i = 0; i < nodes->n; i++) if (w->nodes[nodes->idx[i]].self) return nodes->idx[i];
    return nodes->n > 0 ? nodes->idx[0] : -1;
}

static bool stream_rank_fits_node(const smodel *m, const pnode *n, int from, int to, double ctx,
                                  bool pipeline, int world, bool lead, bool tail, bool helper) {
    const streamcost c = stream_rank_cost(m, from, to, ctx, pipeline, world, lead, tail, helper);
    const double room = stream_metal_room(n);
    if (!(room > 0) || c.maxSlots < c.minSlots) return false;
    if (c.fixed + c.first > room) return false;
    if (c.familyFixed > 0 && c.familyFixed + c.first > stream_family_room(n)) return false;
    return true;
}

static bool plan_fits_at_ctx(pw *w, const prow *row, const nlist *nodes, const char *placed_in,
                             double bytes, double ctx, bool streamed) {
    if (!row || !(bytes > 0) || !nodes || !nodes->n || !(ctx > 0)) return false;
    const char *placed = (strcmp(placed_in, "single") != 0 && nodes->n < 2) ? "single" : placed_in;
    const bool pipeline = !strcmp(placed, "pipeline");
    const bool tensor = !strcmp(placed, "tensor");
    const bool helper_mode = !strcmp(placed, "helper");
    const char *arch = row_arch(row);
    if (!strcmp(arch, "hy_v4_flash") && ctx > HY4_MAX_CONTEXT) return false;
    if (tensor && hy4_per_row_experts(row)) return false;
    if (streamed && !placed_allows_streaming(w, row, nodes, placed)) return false;
    const int blocks = (int)row_blocks(row);
    if (helper_mode) {
        if (nodes->n < 2 || nodes->n > 8 || blocks < 1) return false;
        const int lead = plan_leader_at(w, row, ctx, streamed);
        if (lead < 0) return false;
        phelper hs = { 0 };
        ptext why = { "" };
        return helpers_plan_size(w, row, nodes, lead, blocks, bytes, ctx, streamed, &hs, &why);
    }
    const bool streamSessions = streamed && row_uses_stream_sessions(row);
    const bool streamLegacy = streamed && !streamSessions;
    if (streamSessions) {
        if (blocks < 1) return false;
        smodel *m = calloc(1, sizeof(*m));
        if (!m) return false;
        stage_model(m, bytes, blocks, row->gguf);
        stage_companions(m, w, row, true);
        if (pipeline) stage_pipeline_companions(m, row, true);
        if (stream_model_refusal(m, pipeline, tensor) != NULL) { free(m); return false; }
        bool ok = true;
        if (!pipeline && !tensor) {
            const int where = single_target_node(w, nodes, row, ctx, true);
            ok = where >= 0 && stream_rank_fits_node(m, &w->nodes[where], 0, blocks - 1, ctx, false, 0, true, true, false);
        } else if (tensor) {
            if (nodes->n > 8) ok = false;
            else {
                const int lead = plan_leader_at(w, row, ctx, true);
                for (int i = 0; i < nodes->n && ok; i++) {
                    const int idx = nodes->idx[i];
                    ok = stream_rank_fits_node(m, &w->nodes[idx], 0, blocks - 1, ctx, false, nodes->n, idx == lead, true, false);
                }
            }
        } else {
            const famrule *rule = family_rule(arch);
            const int nc = rule && rule->ncuts ? pipeline_cuts(rule, blocks, NULL) : 0;
            if (nodes->n > blocks || (rule && rule->ncuts && nodes->n > nc + 1)) ok = false;
            else {
                const int lead = plan_leader_at(w, row, ctx, true);
                const pslices sl = slice_plan(w, nodes, blocks, bytes, lead >= 0 ? w->nodes[lead].id : NULL, row, ctx, true);
                ok = sl.ok && sl.fits;
                for (int i = 0; i < nodes->n && ok; i++) {
                    if (!sl.s[i][0]) continue;
                    int from = 0, to = -1;
                    if (!slice_range(sl.s[i], blocks, &from, &to)) { ok = false; break; }
                    const bool tail = ends_output(sl.s[i]);
                    const bool leads = from == 0;
                    ok = stream_rank_fits_node(m, &w->nodes[nodes->idx[i]], from, to, ctx, true, 0, leads, tail, false);
                }
            }
        }
        free(m);
        return ok;
    }
    if (streamLegacy) {
        const double graph = plan_session_bytes(w, row, bytes, ctx, tensor ? nodes->n : 0, !pipeline, true);
        const double buffers = graph + plan_companion_bytes(w, row, bytes, tensor, true);
        const hy4_stream_cfg hy4Stream = hy4_stream_config(w, row, ctx, true);
        if (!pipeline && !tensor) {
            const int where = single_target_node(w, nodes, row, ctx, true);
            if (where < 0) return false;
            const pnode *L = &w->nodes[where];
            const double ceil = machine_ceiling(L);
            if (!(ceil > 0)) return true;
            const double cost = stream_need(row, L, 0, blocks - 1, bytes, true, buffers, graph, hy4Stream);
            return cost <= ceil;
        }
        if (pipeline) {
            const famrule *rule = family_rule(arch);
            const int nc = rule && rule->ncuts ? pipeline_cuts(rule, blocks, NULL) : 0;
            if (blocks < 1 || nodes->n > blocks || (rule && rule->ncuts && nodes->n > nc + 1)) return false;
            const int lead = plan_leader_at(w, row, ctx, true);
            const pslices sl = slice_plan(w, nodes, blocks, bytes, lead >= 0 ? w->nodes[lead].id : NULL, row, ctx, true);
            if (!sl.ok) return false;
            smodel *m = calloc(1, sizeof(*m));
            if (!m) return false;
            stage_model(m, bytes, blocks, row->gguf);
            stage_companions(m, w, row, true);
            stage_pipeline_companions(m, row, true);
            bool ok = true;
            for (int i = 0; i < nodes->n && ok; i++) {
                if (!sl.s[i][0]) continue;
                int from = 0, to = -1;
                if (!slice_range(sl.s[i], blocks, &from, &to)) { ok = false; break; }
                const pnode *n = &w->nodes[nodes->idx[i]];
                const double ceil = machine_ceiling(n);
                if (!(ceil > 0)) continue;
                const bool isTail = ends_output(sl.s[i]);
                const bool coord = nodes->idx[i] == lead;
                const double wt = stage_weights(m, from, to, isTail, coord);
                const double fixed = stage_fixed_bytes(m, from, to, ctx, isTail);
                const double cost = stream_need(row, n, from, to, wt, false, fixed, graph, hy4Stream);
                if (cost > ceil) ok = false;
            }
            free(m);
            return ok;
        }
        if (nodes->n > 8) return false;
        const int lead = plan_leader_at(w, row, ctx, true);
        const double expertBytes = M(jv_get(row->gguf, "expertBytes"));
        const bool was_probing = w->probing_ctx;
        w->probing_ctx = true;
        tsplit split = tensor_split(w, nodes, row, lead, ctx);
        w->probing_ctx = was_probing;
        if (split.has_short) { split.has_shares = false; split.has_dense = false; split.total = 0; }
        const double workerBuffers = plan_tensor_worker_bytes(w, row, bytes, ctx, nodes->n, buffers);
        const double transport = plan_tensor_transport_bytes(row, nodes->n);
        for (int i = 0; i < nodes->n; i++) {
            const pnode *n = &w->nodes[nodes->idx[i]];
            const double ceil = machine_ceiling(n);
            if (!(ceil > 0)) continue;
            const double wt = ergo_tensor_node_bytes(row, bytes, expertBytes, nodes->n, &split, nodes->idx[i], lead);
            const double held = plan_tensor_rank_bytes(w, row, bytes, ctx, nodes->n, &split,
                                                       nodes->idx[i], lead, buffers, workerBuffers) + transport;
            if (wt + held > ceil) return false;
        }
        return true;
    }
    if (!pipeline && !tensor) {
        const int where = single_target_node(w, nodes, row, ctx, false);
        if (where < 0) return false;
        const pnode *L = &w->nodes[where];
        const double ceil = machine_ceiling(L);
        if (!(ceil > 0)) return true;
        const double buffers = plan_session_bytes(w, row, bytes, ctx, 0, true, false)
            + plan_companion_bytes(w, row, bytes, false, false);
        if (bytes + buffers > ceil) return false;
        if (!strcmp(arch, "deepseek41") && blocks > 0) {
            smodel *m = calloc(1, sizeof(*m));
            if (m) {
                stage_model(m, bytes, blocks, row->gguf);
                stage_companions(m, w, row, false);
                const bool ok = v41_rank_fits_budget(m, L, 0, blocks - 1, bytes, ctx, true, true, m->v41Dfly);
                free(m);
                if (!ok) return false;
            }
        }
        return true;
    }
    if (pipeline) {
        if (blocks < 1 || nodes->n > blocks) return false;
        const famrule *rule = family_rule(arch);
        if (rule && rule->ncuts && nodes->n > pipeline_cuts(rule, blocks, NULL) + 1) return false;
        if (hy4_dfly_configured(row)) {
            const int first = hy4_dfly_tail_limit(row, blocks);
            if (first < 0 || nodes->n - 1 > first) return false;
        }
        const int lead = plan_leader_at(w, row, ctx, false);
        const pslices sl = slice_plan(w, nodes, blocks, bytes, lead >= 0 ? w->nodes[lead].id : NULL, row, ctx, false);
        if (!sl.ok) return false;
        pshort sh[MAXN];
        if (slice_shortfall(w, nodes, &sl, bytes, blocks, lead, sh, row, ctx) > 0) return false;
        if (!strcmp(arch, "deepseek41")) {
            smodel *m = calloc(1, sizeof(*m));
            if (m) {
                stage_model(m, bytes, blocks, row->gguf);
                stage_companions(m, w, row, false);
                stage_pipeline_companions(m, row, false);
                bool ok = true;
                for (int i = 0; i < nodes->n && ok; i++) {
                    if (!sl.s[i][0]) continue;
                    int from = 0, to = -1;
                    if (!slice_range(sl.s[i], blocks, &from, &to)) { ok = false; break; }
                    const bool isTail = ends_output(sl.s[i]);
                    const bool coord = nodes->idx[i] == lead;
                    const double wt = stage_weights(m, from, to, isTail, coord);
                    ok = v41_rank_fits_budget(m, &w->nodes[nodes->idx[i]], from, to, wt, ctx,
                                              from == 0, isTail, isTail && m->v41Dfly);
                }
                free(m);
                if (!ok) return false;
            }
        }
        return true;
    }
    if (nodes->n > 8) return false;
    const int lead = plan_leader_at(w, row, ctx, false);
    const double expertBytes = M(jv_get(row->gguf, "expertBytes"));
    const bool was_probing = w->probing_ctx;
    w->probing_ctx = true;
    const tsplit split = tensor_split(w, nodes, row, lead, ctx);
    w->probing_ctx = was_probing;
    if (split.ok && split.has_short && split.shortNode >= 0) return false;
    const double buffers = plan_session_bytes(w, row, bytes, ctx, nodes->n, true, false)
        + plan_companion_bytes(w, row, bytes, true, false);
    const double workerBuffers = plan_tensor_worker_bytes(w, row, bytes, ctx, nodes->n, buffers);
    const double transport = plan_tensor_transport_bytes(row, nodes->n);
    for (int i = 0; i < nodes->n; i++) {
        const pnode *n = &w->nodes[nodes->idx[i]];
        const double ceil = machine_ceiling(n);
        if (!(ceil > 0)) continue;
        const double need = ergo_tensor_node_bytes(row, bytes, expertBytes, nodes->n, &split, nodes->idx[i], lead);
        const double held = plan_tensor_rank_bytes(w, row, bytes, ctx, nodes->n, &split,
                                                   nodes->idx[i], lead, buffers, workerBuffers) + transport;
        if (need + held > ceil) return false;
    }
    if (!strcmp(arch, "deepseek41") && blocks > 0) {
        smodel *m = calloc(1, sizeof(*m));
        if (m) {
            stage_model(m, bytes, blocks, row->gguf);
            stage_companions(m, w, row, false);
            bool ok = true;
            for (int i = 0; i < nodes->n && ok; i++) {
                const int idx = nodes->idx[i];
                const bool isTail = idx == lead;
                const double wt = ergo_tensor_node_bytes(row, bytes, expertBytes, nodes->n, &split, idx, lead);
                ok = v41_rank_fits_budget(m, &w->nodes[idx], 0, blocks - 1, wt, ctx,
                                          true, isTail, isTail && m->v41Dfly);
            }
            free(m);
            if (!ok) return false;
        }
    }
    return true;
}

static double best_fit_ctx_for(pw *w, const prow *row, const nlist *nodes, const char *placed_in,
                               double bytes, double upper_ctx, bool streamed) {
    if (!row || !(bytes > 0) || !nodes || !nodes->n || !(upper_ctx >= PLAN_CTX_STEP)) return 0;
    const char *placed = (strcmp(placed_in, "single") != 0 && nodes->n < 2) ? "single" : placed_in;
    const double start = floor(upper_ctx / PLAN_CTX_STEP) * PLAN_CTX_STEP;
    if (start < PLAN_CTX_STEP) return 0;
    if (!streamed && !strcmp(placed, "tensor")) {
        int hi = (int)(start / PLAN_CTX_STEP);
        if (plan_fits_at_ctx(w, row, nodes, placed, bytes, (double)hi * PLAN_CTX_STEP, false))
            return (double)hi * PLAN_CTX_STEP;
        if (!plan_fits_at_ctx(w, row, nodes, placed, bytes, (double)PLAN_CTX_STEP, false))
            return 0;
        int lo = 1;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (plan_fits_at_ctx(w, row, nodes, placed, bytes, (double)mid * PLAN_CTX_STEP, false)) lo = mid;
            else hi = mid;
        }
        return (double)lo * PLAN_CTX_STEP;
    }
    for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
        if (plan_fits_at_ctx(w, row, nodes, placed, bytes, c, streamed)) return c;
    }
    return 0;
}

static void format_ctx_suffix(double ctx, ptext *t) {
    if (ctx > 0) tx_catf(t, " at %s context", FK(ctx));
}

static void format_single_memory_problem(const pnode *L, double need, double room, double ctx,
                                         bool live_limit, const ptext *cap, ptext *t) {
    char need_s[48], room_s[48];
    format_mem_pair(need, room, need_s, room_s);
    tx_catf(t, "Single needs %s", need_s);
    format_ctx_suffix(ctx, t);
    if (live_limit)
        tx_catf(t, ". %s has %s of live available memory.", Mac_word(L), room_s);
    else
        tx_catf(t, ". %s can hold %s%s", Mac_word(L), room_s, cap && cap->s[0] ? cap->s : ".");
}

static void append_verified_way_out(bool streamed, bool can_stream, double ctx_alone, bool stream_alone,
                                    double both_ctx, bool multi, double req_ctx, ptext *t) {
    const char *low_k = (req_ctx > 0 && req_ctx < PLAN_LOWEST_MSG_CTX) ? FK(req_ctx) : "32K";
    const char *macs = multi ? "these Macs" : "this Mac";
    if (streamed) {
        if (ctx_alone > 0)
            tx_catf(t, " Even with SSD streaming, lower context to %s to fit.", FK(ctx_alone));
        else
            tx_catf(t, " Too big for %s, even with SSD streaming at %s.", macs, low_k);
        return;
    }
    if (ctx_alone > 0 && stream_alone)
        tx_catf(t, " Lower context to %s, or turn on SSD streaming.", FK(ctx_alone));
    else if (ctx_alone > 0)
        tx_catf(t, " Lower context to %s to fit.", FK(ctx_alone));
    else if (stream_alone)
        tx_cat(t, " Turn on SSD streaming to run it from disk.");
    else if (both_ctx > 0)
        tx_catf(t, " Turn on SSD streaming and lower context to %s to fit.", FK(both_ctx));
    else if (can_stream)
        tx_catf(t, " Too big for %s, even with SSD streaming at %s.", macs, low_k);
    else
        tx_catf(t, " Too big for %s, even at %s.", macs, low_k);
}

typedef struct {
    bool active;
    bool streamed;
    bool can_stream;
    bool stream_alone;
    bool multi;
    double ctx_alone;
    double both_ctx;
    double req_ctx;
} memory_way_out;

static memory_way_out compute_memory_way_out(pw *w, const prow *row, const nlist *nodes, const char *placed_in,
                                             double bytes, double req_ctx, bool streamed) {
    memory_way_out out = { 0 };
    if (w->failover_why || w->skip_way_out || !row || !(bytes > 0) || !nodes || !nodes->n) return out;
    const char *placed = (strcmp(placed_in, "single") != 0 && nodes->n < 2) ? "single" : placed_in;
    out.active = true;
    out.streamed = streamed;
    out.can_stream = placed_allows_streaming(w, row, nodes, placed);
    const double max_ctx = row_max_ctx(row);
    const double eff_ctx = req_ctx > 0 ? req_ctx : row_context(row);
    const double lower_upper = eff_ctx > 0 ? fmin(max_ctx, eff_ctx - 1) : max_ctx;
    out.multi = nodes->n > 1;
    out.req_ctx = eff_ctx;
    if (streamed) {
        out.ctx_alone = best_fit_ctx_for(w, row, nodes, placed, bytes, lower_upper, true);
        return out;
    }
    out.ctx_alone = best_fit_ctx_for(w, row, nodes, placed, bytes, lower_upper, false);
    out.stream_alone = out.can_stream && eff_ctx > 0
        && plan_fits_at_ctx(w, row, nodes, placed, bytes, eff_ctx, true);
    if (!(out.ctx_alone > 0) && !out.stream_alone && out.can_stream)
        out.both_ctx = best_fit_ctx_for(w, row, nodes, placed, bytes, lower_upper, true);
    return out;
}

static void append_memory_way_out(const memory_way_out *way, ptext *t) {
    if (!way || !way->active) return;
    append_verified_way_out(way->streamed, way->can_stream, way->ctx_alone, way->stream_alone,
                            way->both_ctx, way->multi, way->req_ctx, t);
}

static void memory_way_out_append(pw *w, const prow *row, const nlist *nodes, const char *placed_in,
                                  double bytes, double req_ctx, bool streamed, ptext *t) {
    const memory_way_out way = compute_memory_way_out(w, row, nodes, placed_in, bytes, req_ctx, streamed);
    append_memory_way_out(&way, t);
}

typedef enum { SIZING_MEMORY, SIZING_STRUCTURE, SIZING_SEARCH } sizing_refusal;

static void size_refusal(pw *w, const psizing *over, ptext *t, sizing_refusal *kind) {
    t->s[0] = '\0';
    if (kind) *kind = SIZING_MEMORY;
    if (!strcmp(w->c.placement, "helper")) return;
    prow rb;
    const prow *sel = selected_row(w, &rb);
    const bool ov = over && over->on;
    const double bytes = ov ? over->bytes : row_resident_bytes(sel);
    const nlist nodes = plan_nodes(w);
    const char *placed = (strcmp(w->c.placement, "single") != 0 && nodes.n < 2) ? "single" : w->c.placement;
    const bool pipeline = !strcmp(placed, "pipeline");
    const bool streamed = ov ? over->streamed : run_streams(w);
    if (!pipeline && bytes <= 0) return;
    const double ctxTok = ov ? over->ctx : row_context(sel);
    const prow *srow = ov && over->row ? over->row : sel;
    const int lead = ov ? plan_leader_at(w, srow, ctxTok, streamed) : leader_node(w);
    if (lead < 0 || !nodes.n) return;
    const bool tensor = !strcmp(placed, "tensor");
    if (streamed) {
        if (bytes <= 0 || !srow) return;
        const int blocks = (int)row_blocks(srow);
        if (blocks < 1) return;
        if (tensor && nodes.n > 8) {
            tx_catf(t, "Tensor works across at most 8 machines. This plan has %d.", nodes.n);
            return;
        }
        if (pipeline) {
            if (nodes.n > blocks) {
                if (kind) *kind = SIZING_STRUCTURE;
                tx_catf(t, "Pipeline gives every machine at least one layer. This model has %d layers for %d machines.",
                        blocks, nodes.n);
                return;
            }
            const famrule *rule = family_rule(row_arch(srow));
            if (rule && rule->ncuts) {
                const int nc = pipeline_cuts(rule, blocks, NULL);
                if (nodes.n > nc + 1) {
                    if (kind) *kind = SIZING_STRUCTURE;
                    char words[256];
                    cuts_words(rule, words, sizeof(words));
                    tx_catf(t, "Pipeline can split this model only at layers %s, so it can run on at most %d machines. "
                                "This plan has %d.", words, nc + 1, nodes.n);
                    return;
                }
            }
        }
        const bool streamSessions = row_uses_stream_sessions(srow);
        if (streamSessions) {
            smodel *m = calloc(1, sizeof(*m));
            if (!m) return;
            stage_model(m, bytes, blocks, srow->gguf);
            stage_companions(m, w, srow, true);
            if (pipeline) stage_pipeline_companions(m, srow, true);
            if (stream_model_refusal(m, pipeline, tensor) != NULL) { free(m); return; }
            if (!pipeline && !tensor) {
                const int where = single_target_node(w, &nodes, srow, ctxTok, true);
                if (where >= 0) {
                    const pnode *L = &w->nodes[where];
                    const streamcost c = stream_rank_cost(m, 0, blocks - 1, ctxTok, false, 0, true, true, false);
                    const double room = stream_metal_room(L);
                    const double familyRoom = c.familyFixed > 0 ? stream_family_room(L) : INFINITY;
                    const double need = c.fixed + c.first, familyNeed = c.familyFixed + c.first;
                    if (room > 0 && c.maxSlots >= c.minSlots && (need > room || familyNeed > familyRoom)) {
                        const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "single", bytes, ctxTok, true);
                        const bool metalShort = need > room;
                        char need_s[48], room_s[48];
                        format_mem_pair(metalShort ? need : familyNeed, metalShort ? room : familyRoom, need_s, room_s);
                        tx_catf(t, "SSD streaming needs at least %s on %s", need_s, mac_word(L));
                        format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                        tx_catf(t, ". %s can hold %s.", Mac_word(L), room_s);
                        append_memory_way_out(&way, t);
                    }
                }
            } else if (tensor) {
                for (int i = 0; i < nodes.n; i++) {
                    const int idx = nodes.idx[i];
                    const pnode *n = &w->nodes[idx];
                    const streamcost c = stream_rank_cost(m, 0, blocks - 1, ctxTok, false, nodes.n, idx == lead, true, false);
                    const double room = stream_metal_room(n);
                    const double familyRoom = c.familyFixed > 0 ? stream_family_room(n) : INFINITY;
                    const double need = c.fixed + c.first, familyNeed = c.familyFixed + c.first;
                    if (room > 0 && c.maxSlots >= c.minSlots && (need > room || familyNeed > familyRoom)) {
                        const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "tensor", bytes, ctxTok, true);
                        const bool metalShort = need > room;
                        char need_s[48], room_s[48];
                        format_mem_pair(metalShort ? need : familyNeed, metalShort ? room : familyRoom, need_s, room_s);
                        tx_catf(t, "SSD streaming needs at least %s on %s", need_s, mac_word(n));
                        format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                        tx_catf(t, ". %s can hold %s.", Mac_word(n), room_s);
                        append_memory_way_out(&way, t);
                        break;
                    }
                }
            } else {
                const pslices slices = slice_plan(w, &nodes, blocks, bytes, w->nodes[lead].id, srow, ctxTok, true);
                if (!slices.ok || !slices.fits) {
                    const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "pipeline", bytes, ctxTok, true);
                    tx_cat(t, "Pipeline with SSD streaming needs more memory than these Macs can hold");
                    format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                    tx_cat(t, ".");
                    append_memory_way_out(&way, t);
                } else {
                    for (int i = 0; i < nodes.n; i++) {
                        if (!slices.s[i][0]) continue;
                        int from = 0, to = -1;
                        if (!slice_range(slices.s[i], blocks, &from, &to)) continue;
                        const pnode *n = &w->nodes[nodes.idx[i]];
                        const streamcost c = stream_rank_cost(m, from, to, ctxTok, true, 0, from == 0,
                                                              ends_output(slices.s[i]), false);
                        const double room = stream_metal_room(n);
                        const double familyRoom = c.familyFixed > 0 ? stream_family_room(n) : INFINITY;
                        const double need = c.fixed + c.first, familyNeed = c.familyFixed + c.first;
                        if (room > 0 && c.maxSlots >= c.minSlots && (need > room || familyNeed > familyRoom)) {
                            const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "pipeline", bytes, ctxTok, true);
                            const bool metalShort = need > room;
                            char need_s[48], room_s[48];
                            format_mem_pair(metalShort ? need : familyNeed, metalShort ? room : familyRoom, need_s, room_s);
                            tx_catf(t, "SSD streaming needs at least %s on %s", need_s, mac_word(n));
                            format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                            tx_catf(t, ". %s can hold %s.", Mac_word(n), room_s);
                            append_memory_way_out(&way, t);
                            break;
                        }
                    }
                }
            }
            free(m);
            return;
        }
        const double graph_s = plan_session_bytes(w, srow, bytes, ctxTok, tensor ? nodes.n : 0, !pipeline, true);
        const double buffers_s = graph_s + plan_companion_bytes(w, srow, bytes, tensor, true);
        const hy4_stream_cfg hy4Stream = hy4_stream_config(w, srow, ctxTok, true);
        if (!pipeline && !tensor) {
            const int where = single_target_node(w, &nodes, srow, ctxTok, true);
            if (where < 0) return;
            const pnode *L = &w->nodes[where];
            const double room = machine_ceiling(L);
            if (!(room > 0)) return;
            const double cost = stream_need(srow, L, 0, blocks - 1, bytes, true, buffers_s, graph_s, hy4Stream);
            if (cost <= room) return;
            const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "single", bytes, ctxTok, true);
            char need_s[48], room_s[48];
            format_mem_pair(cost, room, need_s, room_s);
            tx_catf(t, "SSD streaming needs at least %s on %s", need_s, mac_word(L));
            format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
            tx_catf(t, ". %s can hold %s.", Mac_word(L), room_s);
            append_memory_way_out(&way, t);
            return;
        }
        if (pipeline) {
            const pslices slices = slice_plan(w, &nodes, blocks, bytes, w->nodes[lead].id, srow, ctxTok, true);
            if (!slices.ok) {
                const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "pipeline", bytes, ctxTok, true);
                tx_cat(t, "Pipeline with SSD streaming needs more memory than these Macs can hold");
                format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                tx_cat(t, ".");
                append_memory_way_out(&way, t);
                return;
            }
            smodel *m = calloc(1, sizeof(*m));
            if (!m) return;
            stage_model(m, bytes, blocks, srow->gguf);
            stage_companions(m, w, srow, true);
            stage_pipeline_companions(m, srow, true);
            for (int i = 0; i < nodes.n; i++) {
                if (!slices.s[i][0]) continue;
                int from = 0, to = -1;
                if (!slice_range(slices.s[i], blocks, &from, &to)) continue;
                const pnode *n = &w->nodes[nodes.idx[i]];
                const double room = machine_ceiling(n);
                if (!(room > 0)) continue;
                const bool isTail = ends_output(slices.s[i]);
                const bool coord = nodes.idx[i] == lead;
                const double wt = stage_weights(m, from, to, isTail, coord);
                const double fixed = stage_fixed_bytes(m, from, to, ctxTok, isTail);
                const double cost = stream_need(srow, n, from, to, wt, false, fixed, graph_s, hy4Stream);
                if (cost > room) {
                    const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "pipeline", bytes, ctxTok, true);
                    char need_s[48], room_s[48];
                    format_mem_pair(cost, room, need_s, room_s);
                    tx_catf(t, "SSD streaming needs at least %s on %s", need_s, mac_word(n));
                    format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
                    tx_catf(t, ". %s can hold %s.", Mac_word(n), room_s);
                    append_memory_way_out(&way, t);
                    break;
                }
            }
            free(m);
            return;
        }
        return;
    }
    const double buffers = pipeline ? 0 : plan_session_bytes(w, srow, bytes, ctxTok, tensor ? nodes.n : 0, true, false)
        + plan_companion_bytes(w, srow, bytes, tensor, false);
    ptext cap;
    if (!strcmp(placed, "single")) {
        const pnode *L = &w->nodes[lead];
        const double room = machine_ceiling(L);
        if (!(room > 0)) return;
        const double need = bytes + buffers;
        if (need <= room) return;
        const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "single", bytes, ctxTok, false);
        wired_cap_tail(L, room, &cap);
        format_single_memory_problem(L, need, room, way.ctx_alone > 0 ? ctxTok : 0, false, &cap, t);
        append_memory_way_out(&way, t);
        return;
    }
    if (!strcmp(placed, "tensor")) {
        if (nodes.n > 8) {
            tx_catf(t, "Tensor works across at most 8 machines. This plan has %d.", nodes.n);
            return;
        }
        const double expertBytes = srow ? M(jv_get(srow->gguf, "expertBytes")) : NAN;
        const tsplit split = tensor_split(w, &nodes, srow, lead, ctxTok);
        if (split.ok && split.has_short && split.shortNode >= 0) {
            const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "tensor", bytes, ctxTok, false);
            const pnode *n = &w->nodes[split.shortNode];
            char need_s[48], room_s[48];
            format_mem_pair(split.needBytes, split.roomBytes, need_s, room_s);
            tx_catf(t, "Tensor needs %s", need_s);
            if (split.every) tx_cat(t, " on every machine");
            else tx_catf(t, " on %s", mac_word(n));
            format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
            tx_catf(t, ". %s can hold %s.", Mac_word(n), room_s);
            append_memory_way_out(&way, t);
            return;
        }
        const double workerBuffers = plan_tensor_worker_bytes(w, srow, bytes, ctxTok, nodes.n, buffers);
        int first = -1;
        const double transport = plan_tensor_transport_bytes(srow, nodes.n);
        for (int i = 0; i < nodes.n && first < 0; i++) {
            const pnode *n = &w->nodes[nodes.idx[i]];
            const double need = ergo_tensor_node_bytes(srow, bytes, expertBytes, nodes.n, &split, nodes.idx[i], lead);
            const double held = plan_tensor_rank_bytes(w, srow, bytes, ctxTok, nodes.n, &split,
                                                       nodes.idx[i], lead, buffers, workerBuffers) + transport;
            if (machine_ceiling(n) > 0 && need + held > machine_ceiling(n)) first = nodes.idx[i];
        }
        if (first < 0) return;
        const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "tensor", bytes, ctxTok, false);
        const pnode *s0 = &w->nodes[first];
        const double firstHeld = plan_tensor_rank_bytes(w, srow, bytes, ctxTok, nodes.n, &split,
                                                        first, lead, buffers, workerBuffers) + transport;
        const double room = fmax(0, machine_ceiling(s0) - firstHeld);
        const double rankNeed = ergo_tensor_node_bytes(srow, bytes, expertBytes, nodes.n, &split, first, lead);
        wired_cap_tail(s0, room, &cap);
        char need_s[48], room_s[48];
        format_mem_pair(rankNeed, room, need_s, room_s);
        tx_catf(t, "Tensor needs %s", need_s);
        if (split.ok && split.has_shares) tx_catf(t, " on %s", mac_word(s0));
        else tx_cat(t, " on every machine");
        format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
        tx_catf(t, ". %s can hold %s%s", Mac_word(s0), room_s, cap.s[0] ? cap.s : ".");
        append_memory_way_out(&way, t);
        return;
    }
    const prow *prow_ = ov ? over->row : NULL;
    const int blocks = (int)(ov ? row_blocks(prow_) : row_blocks(sel));
    if (blocks > 0 && nodes.n > blocks) {
        if (kind) *kind = SIZING_STRUCTURE;
        tx_catf(t, "Pipeline gives every machine at least one layer. This model has %d layers for %d machines.",
                blocks, nodes.n);
        return;
    }
    {
        const famrule *rule = family_rule(row_arch(srow));
        if (rule && rule->ncuts) {
            const int nc = pipeline_cuts(rule, blocks, NULL);
            if (nodes.n > nc + 1) {
                if (kind) *kind = SIZING_STRUCTURE;
                char words[256];
                cuts_words(rule, words, sizeof(words));
                tx_catf(t, "Pipeline can split this model only at layers %s, so it can run on at most %d machines. "
                            "This plan has %d.", words, nc + 1, nodes.n);
                return;
            }
        }
    }
    if (blocks > 0 && bytes > 0) {
        const pslices slices = slice_plan(w, &nodes, blocks, bytes, w->nodes[lead].id, srow, ctxTok, false);
        if (slices.ok) return;
        if (!slices.exhaustive) {
            if (kind) *kind = SIZING_SEARCH;
            tx_cat(t, "Pipeline couldn't fit this model across these Macs. Try a different set of Macs.");
            return;
        }
        smodel *model = malloc(sizeof(*model));
        if (!model) return;
        stage_model(model, bytes, blocks, srow ? srow->gguf : NULL);
        stage_companions(model, w, srow, false);
        stage_pipeline_companions(model, srow, false);
        const pnode *coordinator = &w->nodes[lead];
        const double room = machine_ceiling(coordinator);
        const famrule *rule = family_rule(row_arch(srow));
        const int firstEnd = rule && rule->ncuts ? rule->cuts[0] - 1 : 0;
        const double need = stage_floor_need(model, coordinator, 0, firstEnd, ctxTok, false, true);
        free(model);
        const memory_way_out way = compute_memory_way_out(w, srow, &nodes, "pipeline", bytes, ctxTok, false);
        if (room > 0 && need > room) {
            char need_s[48], room_s[48];
            format_mem_pair(need, room, need_s, room_s);
            tx_catf(t, "Pipeline needs %s on %s for its first layer%s",
                    need_s, mac_word(coordinator), firstEnd ? "s" : "");
            format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
            tx_catf(t, ". %s can hold %s.", Mac_word(coordinator), room_s);
        } else {
            tx_cat(t, "Pipeline needs more memory than these Macs can hold");
            format_ctx_suffix(way.ctx_alone > 0 ? ctxTok : 0, t);
            tx_cat(t, ".");
        }
        if (hy4_dfly_configured(srow))
            tx_cat(t, " With DFly2 on, the last Mac has to hold the layers it drafts from.");
        append_memory_way_out(&way, t);
    }
}

static void helper_refusal(pw *w, const psizing *over, ptext *t) {
    t->s[0] = '\0';
    if (strcmp(w->c.placement, "helper") != 0) return;
    prow rb;
    const prow *sel = over && over->on && over->row ? over->row : selected_row(w, &rb);
    if (!sel) return;
    const nlist nodes = plan_nodes(w);
    if (nodes.n < 2) {
        tx_catf(t, "Co-Prefill needs at least two machines. This plan has %d.", nodes.n);
        return;
    }
    if (nodes.n > 8) {
        tx_catf(t, "Co-Prefill works across at most 8 machines. This plan has %d.", nodes.n);
        return;
    }
    const int lead = over && over->on ? plan_leader_at(w, sel, over->ctx, over->streamed) : leader_node(w);
    if (lead < 0) return;
    const double bytes = over && over->on ? over->bytes : row_resident_bytes(sel);
    const double ctxTok = over && over->on ? over->ctx : row_context(sel);
    phelper hs;
    ptext why = { "" };
    const bool streamed = over && over->on ? over->streamed : run_streams(w);
    if (!helpers_plan_size(w, sel, &nodes, lead, (int)row_blocks(sel), bytes, ctxTok, streamed, &hs, &why) && why.s[0])
        tx_cat(t, why.s);
}
static void placement_refusal(pw *w, const psizing *over, ptext *t) {
    prow rb;
    const char *streamWhy = explicit_stream_refusal(w, over && over->on ? over->row : selected_row(w, &rb));
    if (streamWhy) {
        t->s[0] = '\0';
        tx_cat(t, streamWhy);
        return;
    }
    bench_blocking(w, t);
    if (t->s[0]) return;
    leader_refusal(w, t);
    if (t->s[0]) return;
    if (over && over->on) {
        const int lead = plan_leader_at(w, over->row, over->ctx, over->streamed);
        weights_refusal_for(w, over->row, lead, t);
    } else {
        weights_refusal(w, t);
    }
    if (t->s[0]) return;
    if (w->c.blend[0]) {
        const char *names[MAXN];
        const int nn = blend_names(w, names);
        const nlist plan = plan_nodes(w);
        int missing = 0;
        for (int k = 0; k < nn; k++) {
            bool there = false;
            for (int i = 0; i < plan.n && !there; i++) there = blend_machine_match(w, &w->nodes[plan.idx[i]], names[k]);
            if (there) continue;
            tx_catf(t, "%s%s", missing++ ? ", " : "", names[k]);
        }
        if (missing) {
            tx_cat(t, missing > 1 ? " are missing, so this blend cannot run" : " is missing, so this blend cannot run");
            return;
        }
    }
    if (strcmp(w->c.placement, "single") != 0) {
        const nlist plan = plan_nodes(w);
        int busy[MAXN], nb = 0;
        for (int i = 0; i < plan.n; i++) if (serving_other_run(w, plan.idx[i])) busy[nb++] = plan.idx[i];
        if (nb) {
            if (w->c.blend[0]) {
                for (int i = 0; i < nb; i++) {
                    const pnode *m = &w->nodes[busy[i]];
                    const char *model = jv_str(jv_get(instance_of(w, busy[i]), "modelId"));
                    tx_catf(t, "%s%s is already running %s", i ? "; " : "", m->name[0] ? m->name : NODE_LABEL(w, m->id),
                            model && model[0] ? model : "a model");
                }
                tx_cat(t, nb > 1 ? ". Stop those runs first to run this blend."
                                 : ". Stop it first to run this blend.");
                return;
            }
            for (int i = 0; i < nb; i++) {
                const pnode *m = &w->nodes[busy[i]];
                tx_catf(t, "%s%s", i ? ", " : "", m->name[0] ? m->name : NODE_LABEL(w, m->id));
            }
            tx_cat(t, nb > 1 ? " are already running another model. Stop those runs first to use these Macs."
                             : " is already running another model. Stop it first to use this Mac.");
            return;
        }
    }
    ptext helperWhy = { "" };
    helper_refusal(w, over, &helperWhy);
    if (helperWhy.s[0]) { tx_cat(t, helperWhy.s); return; }
    size_refusal(w, over, t, NULL);
}

typedef struct {
    char id[ID_CAP];
    bool has_layers;
    char layers[24];
    int layerCount;
    int stage;
    double weights, fileWeights, cost, over, table, extraSessions;
    double draftWeights, draftSession;
    bool has_room;
    double room;
    bool tail;
    bool has_experts;
    double experts, expertTotal;
} pper;

typedef struct {
    char mode[16];
    pper per[MAXN];
    int nper;
    pissues issues;
    nlist nodes;
    int blocks;
    double bytes;
    bool streamed;
    ptext streamRefusal;
    bool ok;
    bool leftOut[MAXN];
    char model[NAME_CAP];
    bool has_model;
    tsplit tensor;
    int sessionsAsked, sessionsFit;
    bool sessionsByMode;
    phelper helper;
} pplan;

static void per_set(pplan *p, const pper *e) {
    for (int i = 0; i < p->nper; i++)
        if (strcmp(p->per[i].id, e->id) == 0) { p->per[i] = *e; return; }
    if (p->nper < MAXN) p->per[p->nper++] = *e;
}

static const pper *per_get(const pplan *p, const char *id) {
    for (int i = 0; i < p->nper; i++) if (strcmp(p->per[i].id, id) == 0) return &p->per[i];
    return NULL;
}

static void aggressive_guard_say(const pw *w, const int *idx, int count, pissues *is) {
    if (!count) return;
    ptext t = { "" };
    tx_cat(&t, "Turning on Aggressive memory guard in Engine settings on ");
    for (int i = 0; i < count; i++) {
        if (i > 0) {
            if (count == 2) tx_cat(&t, " and ");
            else if (i == count - 1) tx_cat(&t, ", and ");
            else tx_cat(&t, ", ");
        }
        tx_cat(&t, where_word(&w->nodes[idx[i]]));
    }
    tx_cat(&t, " would free enough memory to fit in RAM.");
    if (!issues_have_text(is, t.s)) issue_add(is, "info", t.s, false, false, false);
}

static void single_aggressive_hint(const pw *w, int where, double bytes, double buffers, pissues *is) {
    if (w->failover_why || issues_have_other_error(is)) return;
    const double agg = aggressive_ceiling(&w->nodes[where]);
    if (agg > 0 && bytes + buffers <= agg) aggressive_guard_say(w, &where, 1, is);
}

static bool pipeline_fits_ceilings(pw *w, const nlist *nodes, int blocks, double bytes, int lead,
                                   const prow *row, double ctxTok, const double *ceilings) {
    double saved[MAXN];
    for (int i = 0; i < nodes->n; i++) {
        saved[i] = w->nodes[nodes->idx[i]].ceiling;
        w->nodes[nodes->idx[i]].ceiling = ceilings[i];
    }
    const pslices sl = slice_plan(w, nodes, blocks, bytes, lead >= 0 ? w->nodes[lead].id : NULL, row, ctxTok, false);
    bool fit = sl.ok;
    if (fit) {
        pshort sh[MAXN];
        fit = slice_shortfall(w, nodes, &sl, bytes, blocks, lead, sh, row, ctxTok) == 0;
    }
    for (int i = 0; i < nodes->n; i++) w->nodes[nodes->idx[i]].ceiling = saved[i];
    return fit;
}

static void pipeline_aggressive_hint(pw *w, const nlist *nodes, int blocks, double bytes, int lead,
                                     const prow *row, double ctxTok, const pplan *P, pissues *is) {
    if (w->failover_why || issues_have_other_error(is) || !nodes->n) return;
    double base[MAXN], agg[MAXN], cand[MAXN];
    bool any = false;
    for (int i = 0; i < nodes->n; i++) {
        base[i] = machine_ceiling(&w->nodes[nodes->idx[i]]);
        agg[i] = aggressive_ceiling(&w->nodes[nodes->idx[i]]);
        if (agg[i] > 0) any = true;
    }
    if (!any) return;
    if (pipeline_fits_ceilings(w, nodes, blocks, bytes, lead, row, ctxTok, base)) return;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < nodes->n; i++) {
            if (!(agg[i] > 0)) continue;
            const pper *e = per_get(P, w->nodes[nodes->idx[i]].id);
            const bool short_here = e && e->over > 0;
            if ((pass == 0) != short_here) continue;
            memcpy(cand, base, sizeof(double) * (size_t)nodes->n);
            cand[i] = agg[i];
            if (pipeline_fits_ceilings(w, nodes, blocks, bytes, lead, row, ctxTok, cand)) {
                aggressive_guard_say(w, &nodes->idx[i], 1, is);
                return;
            }
        }
    }
    bool use[MAXN] = { 0 };
    for (int i = 0; i < nodes->n; i++) {
        use[i] = agg[i] > 0;
        cand[i] = use[i] ? agg[i] : base[i];
    }
    if (!pipeline_fits_ceilings(w, nodes, blocks, bytes, lead, row, ctxTok, cand)) return;
    for (int i = 0; i < nodes->n; i++) {
        if (!use[i]) continue;
        cand[i] = base[i];
        if (pipeline_fits_ceilings(w, nodes, blocks, bytes, lead, row, ctxTok, cand)) use[i] = false;
        else cand[i] = agg[i];
    }
    int pick[MAXN], npick = 0;
    for (int i = 0; i < nodes->n; i++) if (use[i]) pick[npick++] = nodes->idx[i];
    aggressive_guard_say(w, pick, npick, is);
}

static bool tensor_fits_ceilings(const pw *w, const nlist *nodes, const prow *row, int lead,
                                 double bytes, double expertBytes, double ctxTok,
                                 double buffers, double workerBuffers, double transport,
                                 const tsplit *split, const double *ceilings) {
    const int world = nodes->n;
    if (world < 2 || world > (int)DS4_TP_SHARE_SLOTS) return false;
    double eff[DS4_TP_SHARE_SLOTS], base_ceil[DS4_TP_SHARE_SLOTS], base_tot[DS4_TP_SHARE_SLOTS];
    for (int i = 0; i < world; i++) {
        base_ceil[i] = machine_ceiling(&w->nodes[nodes->idx[i]]);
        const double bw = ergo_tensor_node_bytes(row, bytes, expertBytes, world, split, nodes->idx[i], lead);
        const double bh = plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, split, nodes->idx[i], lead,
                                                 buffers, workerBuffers) + transport;
        base_tot[i] = bw + bh;
        eff[i] = ceilings[i];
    }
    if (split && split->ok && split->has_short && split->shortNode >= 0) {
        const double short_over = fmax(0.0, split->needBytes - split->roomBytes);
        for (int i = 0; i < world; i++) {
            if (nodes->idx[i] != split->shortNode) continue;
            const double delta = fmax(0.0, ceilings[i] - base_ceil[i]);
            const double tight = base_tot[i] - short_over + delta;
            if (tight < eff[i]) eff[i] = fmax(0.0, tight);
        }
    }
    const bool has_exp = expertBytes > 0 && expertBytes < bytes;
    const int total = has_exp
        ? (split && split->has_shares && split->total > 0 ? (int)jround(split->total)
                                                          : (int)Z(M(jv_get(row->gguf, "expertCount"))))
        : 0;
    if (strcmp(row_arch(row), "ergo") == 0 && total >= world) {
        tsplit cur = { 0 };
        if (split && split->nranks == world) cur = *split;
        cur.ok = true;
        cur.has_shares = true;
        cur.nranks = world;
        cur.total = (double)total;
        if (!(split && split->nranks == world)) {
            int k = 0;
            if (lead >= 0 && nlist_has(nodes, lead)) cur.ranks[k++] = lead;
            for (int i = 0; i < world && k < world; i++)
                if (nodes->idx[i] != lead) cur.ranks[k++] = nodes->idx[i];
        }
        if (!(split && split->has_shares && split->nranks == world && split->total > 0)) {
            const int base_sh = total / world;
            int rem = total % world;
            for (int r = 0; r < world; r++) cur.shares[r] = (double)(base_sh + (rem-- > 0 ? 1 : 0));
        }
        int pos[DS4_TP_SHARE_SLOTS];
        for (int r = 0; r < world; r++) {
            pos[r] = -1;
            for (int i = 0; i < world; i++) if (nodes->idx[i] == cur.ranks[r]) { pos[r] = i; break; }
            if (pos[r] < 0) return false;
        }
        for (int step = 0; step < total; step++) {
            int over = -1;
            double worst = 0.0;
            double before[DS4_TP_SHARE_SLOTS] = { 0 };
            for (int r = 0; r < world; r++) {
                const double lim = eff[pos[r]];
                if (!(lim > 0.0)) return false;
                const double tot = ergo_tensor_node_bytes(row, bytes, expertBytes, world, &cur, cur.ranks[r], lead)
                    + plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, &cur, cur.ranks[r], lead,
                                             buffers, workerBuffers) + transport;
                before[r] = tot;
                if (tot > lim && tot - lim > worst) { worst = tot - lim; over = r; }
            }
            if (over < 0) return true;
            if (cur.shares[over] <= 1.0) return false;
            int best_to = -1;
            double best_hr = -1e30;
            for (int r = 0; r < world; r++) {
                if (r == over) continue;
                cur.shares[over] -= 1.0;
                cur.shares[r] += 1.0;
                const double lim_r = eff[pos[r]];
                const double tot_r = ergo_tensor_node_bytes(row, bytes, expertBytes, world, &cur, cur.ranks[r], lead)
                    + plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, &cur, cur.ranks[r], lead,
                                             buffers, workerBuffers) + transport;
                bool safe = lim_r > 0.0 && tot_r <= lim_r;
                for (int q = 0; safe && q < world; q++) {
                    if (q == over || q == r) continue;
                    const double lim_q = eff[pos[q]];
                    const double tot_q = ergo_tensor_node_bytes(row, bytes, expertBytes, world, &cur, cur.ranks[q], lead)
                        + plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, &cur, cur.ranks[q], lead,
                                                 buffers, workerBuffers) + transport;
                    if (!(lim_q > 0.0) || tot_q > fmax(lim_q, before[q])) safe = false;
                }
                cur.shares[r] -= 1.0;
                cur.shares[over] += 1.0;
                if (safe && lim_r - tot_r > best_hr) { best_hr = lim_r - tot_r; best_to = r; }
            }
            if (best_to < 0) return false;
            cur.shares[over] -= 1.0;
            cur.shares[best_to] += 1.0;
        }
        for (int r = 0; r < world; r++) {
            const double lim = eff[pos[r]];
            const double tot = ergo_tensor_node_bytes(row, bytes, expertBytes, world, &cur, cur.ranks[r], lead)
                + plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, &cur, cur.ranks[r], lead,
                                         buffers, workerBuffers) + transport;
            if (!(lim > 0.0) || tot > lim) return false;
        }
        return true;
    }
    if (total >= world) {
        const double per_exp = expertBytes / (double)total;
        double sum_cap = 0.0;
        for (int i = 0; i < world; i++) {
            const double held = plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, split, nodes->idx[i], lead,
                                                       buffers, workerBuffers) + transport;
            const double fixed = (bytes - expertBytes) + held;
            const double cap = eff[i] > fixed ? floor((eff[i] - fixed) / per_exp) : 0.0;
            if (cap < 1.0) return false;
            sum_cap += cap > (double)total ? (double)total : cap;
        }
        return sum_cap >= (double)total;
    }
    for (int i = 0; i < world; i++) {
        const double bw = ergo_tensor_node_bytes(row, bytes, expertBytes, world, split, nodes->idx[i], lead);
        const double bh = plan_tensor_rank_bytes(w, row, bytes, ctxTok, world, split, nodes->idx[i], lead,
                                                 buffers, workerBuffers) + transport;
        if (!(eff[i] > 0.0) || bw + bh > eff[i]) return false;
    }
    return true;
}

static void tensor_aggressive_hint(const pw *w, const nlist *nodes, const prow *row, int lead,
                                   double bytes, double expertBytes, double ctxTok,
                                   double buffers, double workerBuffers, double transport,
                                   const tsplit *split, const pplan *P, pissues *is) {
    const int world = nodes->n;
    if (w->failover_why || issues_have_other_error(is) || world < 2 || world > (int)DS4_TP_SHARE_SLOTS) return;
    double base[DS4_TP_SHARE_SLOTS], agg[DS4_TP_SHARE_SLOTS], cand[DS4_TP_SHARE_SLOTS];
    bool any = false;
    for (int i = 0; i < world; i++) {
        base[i] = machine_ceiling(&w->nodes[nodes->idx[i]]);
        agg[i] = aggressive_ceiling(&w->nodes[nodes->idx[i]]);
        if (agg[i] > 0) any = true;
    }
    if (!any) return;
    if (tensor_fits_ceilings(w, nodes, row, lead, bytes, expertBytes, ctxTok, buffers, workerBuffers,
                             transport, split, base)) return;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < world; i++) {
            if (!(agg[i] > 0)) continue;
            const pper *e = per_get(P, w->nodes[nodes->idx[i]].id);
            const bool short_here = (split && split->has_short && split->shortNode == nodes->idx[i])
                || (e && e->over > 0);
            if ((pass == 0) != short_here) continue;
            memcpy(cand, base, sizeof(double) * (size_t)world);
            cand[i] = agg[i];
            if (tensor_fits_ceilings(w, nodes, row, lead, bytes, expertBytes, ctxTok, buffers, workerBuffers,
                                     transport, split, cand)) {
                aggressive_guard_say(w, &nodes->idx[i], 1, is);
                return;
            }
        }
    }
    bool use[DS4_TP_SHARE_SLOTS] = { 0 };
    for (int i = 0; i < world; i++) {
        use[i] = agg[i] > 0;
        cand[i] = use[i] ? agg[i] : base[i];
    }
    if (!tensor_fits_ceilings(w, nodes, row, lead, bytes, expertBytes, ctxTok, buffers, workerBuffers,
                              transport, split, cand)) return;
    for (int i = 0; i < world; i++) {
        if (!use[i]) continue;
        cand[i] = base[i];
        if (tensor_fits_ceilings(w, nodes, row, lead, bytes, expertBytes, ctxTok, buffers, workerBuffers,
                                 transport, split, cand)) use[i] = false;
        else cand[i] = agg[i];
    }
    int pick[DS4_TP_SHARE_SLOTS], npick = 0;
    for (int i = 0; i < world; i++) if (use[i]) pick[npick++] = nodes->idx[i];
    aggressive_guard_say(w, pick, npick, is);
}

static const char *model_kind(const pw *w, const prow *r) {
    if (jv_truthy(RG(r, "blend"))) return "blend";
    const char *arch = row_arch(r);
    char a[64];
    scpy(a, sizeof(a), arch);
    for (char *c = a; *c; c++) if (*c >= 'A' && *c <= 'Z') *c = (char)(*c - 'A' + 'a');
    if (!strcmp(a, "clip")) return "projector";
    if (strstr(a, "vision")) return "encoder";
    if (!strcmp(a, "dflash2") || !strcmp(a, "dfly2") || !strcmp(a, "deepseek4-dspark") || !strcmp(a, "dspark")) return "companion";
    const char *file = base_name(r->file[0] ? r->file : r->model);
    if (!file[0]) return "chat";
    const jv *items = jv_get(w->catalog, "items");
    for (int i = 0; i < jv_len(items); i++) {
        const jv *it = jv_at(items, i);
        const char *path = jv_str(jv_get(it, "path"));
        if (!jv_is_false(jv_get(it, "runnable")) && path && path[0] && !strcmp(base_name(path), file)) return "chat";
    }
    const jv *models = jv_get(w->registry, "models");
    for (int i = 0; i < jv_len(models); i++) {
        const jv *m = jv_at(models, i);
        static const char *keys[] = { "vision", "mtpModel", "specPrefillModel" };
        for (int k = 0; k < 3; k++) {
            const char *p = jv_str(jv_get(m, keys[k]));
            if (p && p[0] && !strcmp(base_name(p), file)) return "companion";
        }
    }
    {
        const char *draft = "Qwen3.5-0.8B-Q4_K_M.gguf";
        const jv *files = jv_get(w->scan, "files");
        const char *named = NULL, *small = NULL, *only = NULL;
        int qwen = 0;
        for (int i = 0; i < jv_len(files); i++) {
            const jv *f = jv_at(files, i);
            if (!jv_truthy(jv_get(f, "gguf")) || !jv_truthy(jv_path(f, "gguf.readable"))) continue;
            const char *fn = jv_s(jv_get(f, "file"));
            if (!strcmp(fn, draft)) named = fn;
            char fa[64];
            scpy(fa, sizeof(fa), jv_s(jv_path(f, "gguf.arch")));
            for (char *c = fa; *c; c++) if (*c >= 'A' && *c <= 'Z') *c = (char)(*c - 'A' + 'a');
            if (!strcmp(fa, "qwen35")) {
                qwen++;
                only = fn;
                if (!small && (strstr(fn, "0.8b") || strstr(fn, "0.8B"))) small = fn;
            }
        }
        const char *d = named ? named : small ? small : (qwen == 1 ? only : draft);
        if (!strcmp(base_name(d), file)) return "companion";
    }
    for (int i = 0; i < jv_len(items); i++) {
        const jv *it = jv_at(items, i);
        const char *path = jv_str(jv_get(it, "path"));
        if (jv_is_false(jv_get(it, "runnable")) && path && path[0] && !strcmp(base_name(path), file)) return "companion";
    }
    return "chat";
}

static const char *kind_label(const char *kind) {
    if (!strcmp(kind, "projector")) return "Vision projector";
    if (!strcmp(kind, "encoder")) return "Vision encoder";
    if (!strcmp(kind, "companion")) return "Companion";
    if (!strcmp(kind, "blend")) return "Blend";
    return "Chat";
}

static double resident_model_bytes(const pw *w, const char *id) {
    const char *key = id && id[0] ? id : (w->has_self ? w->self_id : NULL);
    if (key && w->has_self && strcmp(key, w->self_id) != 0) {
        const jv *list = peers_arr(w);
        for (int i = 0; i < jv_len(list); i++) {
            const jv *p = jv_at(list, i);
            if (jv_truthy(jv_get(p, "self"))) continue;
            char pid[ID_CAP];
            peer_node_id(p, pid, sizeof(pid));
            if (strcmp(pid, key) != 0) continue;
            const jv *m = jv_path(p, "probe.supervisor.metrics");
            if (jv_truthy(m)) return Z(M(jv_get(m, "residentModelBytes")));
            break;
        }
    }
    const jv *fromState = jv_path(w->state, "engine.metrics");
    const bool stateHas = jv_truthy(fromState) && (Z(M(jv_get(fromState, "requestsTotal"))) > 0
        || jv_len(jv_get(fromState, "recent")) > 0 || jv_len(jv_get(fromState, "samples")) > 0
        || jv_len(jv_get(fromState, "memorySamples")) > 0);
    if (stateHas) return Z(M(jv_get(fromState, "residentModelBytes")));
    const jv *fromSup = is_supervisor(w->sup) ? jv_get(w->sup, "metrics") : NULL;
    const jv *m = jv_truthy(fromSup) ? fromSup : fromState;
    return Z(M(jv_get(m, "residentModelBytes")));
}

static double disk_free_of(const pw *w, const pnode *n) {
    const jv *host = n->self ? jv_get(w->sup, "host") : jv_get(peer_payload(w, topo_peer(w, n->id)).j, "host");
    const double models = M(jv_get(host, "modelsDiskFreeBytes"));
    return isnan(models) ? M(jv_get(host, "diskFreeBytes")) : models;
}

static double disk_reclaimable_of(const pw *w, const pnode *n) {
    const jv *host = n->self ? jv_get(w->sup, "host") : jv_get(peer_payload(w, topo_peer(w, n->id)).j, "host");
    const double cache = M(jv_get(host, "modelsSliceCacheBytes"));
    return (!isnan(cache) && cache > 0) ? cache : 0.0;
}

static double per_slice_weights(const pper *e) {
    if (!e) return 0;
    return e->fileWeights > 0 ? e->fileWeights : e->weights;
}

static bool plan_leader_slices(const pplan *P, const pnode *L, bool streamed) {
    if (!P || !L || P->nodes.n < 2) return false;
    if (strcmp(P->mode, "pipeline") == 0) {
        const pper *e = per_get(P, L->id);
        return e && e->has_layers && e->layers[0] && strcmp(e->layers, "0:output") != 0 && per_slice_weights(e) > 0;
    }
    if (streamed) return false;
    if (strcmp(P->mode, "tensor") == 0) {
        const pper *e = per_get(P, L->id);
        return e && per_slice_weights(e) > 0;
    }
    return false;
}

static double machine_table_bytes(const prow *row, const pper *e, bool pipeline);

static double leader_transfer_bytes(const prow *row, const pplan *P, const pnode *L, bool streamed, bool *sliced) {
    const double fileBytes = row ? M(jv_get(row->gguf, "fileBytes")) : NAN;
    const bool is_slice = plan_leader_slices(P, L, streamed);
    if (sliced) *sliced = is_slice;
    if (!is_slice || !row) return fileBytes;
    const pper *e = per_get(P, L->id);
    const double diskOnly = machine_table_bytes(row, e, true);
    const double total = per_slice_weights(e) + (diskOnly > 0 ? diskOnly : 0);
    return (!isnan(fileBytes) && fileBytes > 0 && total > fileBytes) ? fileBytes : total;
}

static double node_slice_bytes(const prow *row, const pnode *n) {
    if (!row || !n) return NAN;
    if (n->self) {
        const double b = M(RG(row, "sliceBytes"));
        return !isnan(b) && b >= 0 ? b : NAN;
    }
    const jv *sh = RG(row, "slicedHolders");
    for (int i = 0; i < jv_len(sh); i++) {
        const jv *x = jv_at(sh, i);
        if (strcmp(jv_s(jv_get(x, "nodeId")), n->id) != 0) continue;
        const double b = M(jv_get(x, "bytes"));
        return !isnan(b) && b >= 0 ? b : NAN;
    }
    return NAN;
}

static const char *node_slice_layers(const prow *row, const pnode *n) {
    if (!row || !n) return NULL;
    if (n->self) {
        const char *s = jv_str(RG(row, "sliceLayers"));
        return s && s[0] ? s : NULL;
    }
    const jv *sh = RG(row, "slicedHolders");
    for (int i = 0; i < jv_len(sh); i++) {
        const jv *x = jv_at(sh, i);
        if (strcmp(jv_s(jv_get(x, "nodeId")), n->id) != 0) continue;
        const char *s = jv_str(jv_get(x, "layers"));
        return s && s[0] ? s : NULL;
    }
    return NULL;
}

static void slice_layers_overlap(const char *held_layers, int blocks, int from, int to,
                                 int *held_count, int *overlap) {
    *held_count = 0;
    *overlap = 0;
    if (!held_layers || !held_layers[0] || blocks <= 0 || blocks > GGUF_MAX_LAYERS) return;
    bool seen[GGUF_MAX_LAYERS];
    memset(seen, 0, (size_t)blocks * sizeof(bool));
    const char *p = held_layers;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        const char *end = p;
        while (*end && *end != ',') end++;
        if (*p >= '0' && *p <= '9') {
            char tok[32];
            size_t len = (size_t)(end - p);
            if (len >= sizeof(tok)) len = sizeof(tok) - 1;
            memcpy(tok, p, len);
            tok[len] = '\0';
            int a = -1, b = -1;
            char *colon = strchr(tok, ':');
            if (colon) {
                *colon = '\0';
                a = atoi(tok);
                b = strcmp(colon + 1, "output") == 0 ? blocks - 1 : atoi(colon + 1);
            } else {
                a = b = atoi(tok);
            }
            if (a < 0) a = 0;
            if (b >= blocks) b = blocks - 1;
            for (int l = a; l <= b; l++) seen[l] = true;
        }
        p = end;
    }
    for (int l = 0; l < blocks; l++) {
        if (!seen[l]) continue;
        (*held_count)++;
        if (l >= from && l <= to) (*overlap)++;
    }
}

static void disk_short_issues(pw *w, const prow *row, const nlist *nodes, int lead, const pplan *plan, bool streamed, pissues *is) {
    if (!row) return;
    const double fileBytes = M(jv_get(row->gguf, "fileBytes"));
    if (isnan(fileBytes) || !fileBytes) return;
    const bool pipe_mode = plan && !strcmp(plan->mode, "pipeline");
    const bool pipe_or_helper = plan && (pipe_mode || !strcmp(plan->mode, "helper"));
    const bool tensor_mode = plan && !strcmp(plan->mode, "tensor");
    const bool sliced_only = row_sliced_only(w, row);
    if (sliced_only && !pipe_mode && !tensor_mode) return;
    if (sliced_only && (row_orphan_slice(w, row) || lead < 0 || lead >= w->n || !node_holds_slice_of(w, row, &w->nodes[lead]))) return;
    const bool whole_needed = streamed && !pipe_mode;
    for (int i = 0; i < nodes->n; i++) {
        const pnode *n = &w->nodes[nodes->idx[i]];
        if (!leader_lacks_weights(w, row, n)) continue;
        const bool holds_slice = node_holds_slice_of(w, row, n);
        const double held_slice = holds_slice ? node_slice_bytes(row, n) : NAN;
        if (sliced_only && !whole_needed && holds_slice && isnan(held_slice)) continue;
        const double free_ = disk_free_of(w, n);
        if (isnan(free_)) continue;
        const double reclaimable = disk_reclaimable_of(w, n);
        const double room = free_ + reclaimable;
        const pper *e = per_get(plan, n->id);
        double sliceNeed = fileBytes;
        const double pw_bytes = per_slice_weights(e);
        if (e && pw_bytes > 0) {
            const double tables = (pipe_or_helper || tensor_mode) ? fmax(0.0, machine_table_bytes(row, e, true)) : 0.0;
            sliceNeed = pw_bytes + tables;
            if (sliceNeed > fileBytes) sliceNeed = fileBytes;
        }
        double need = whole_needed ? fileBytes : sliceNeed;
        const bool delta_only = sliced_only && !whole_needed && holds_slice && !isnan(held_slice);
        if (delta_only) {
            double reusable = held_slice;
            const char *held_layers = node_slice_layers(row, n);
            int from = 0, to = -1;
            if (held_layers && e && e->has_layers && plan->blocks > 0 && slice_range(e->layers, plan->blocks, &from, &to) && to >= from) {
                int held_n = 0, overlap_n = 0;
                slice_layers_overlap(held_layers, plan->blocks, from, to, &held_n, &overlap_n);
                if (held_n > 0) {
                    const int need_n = to - from + 1;
                    const double held_in_range = held_slice * ((double)overlap_n / (double)held_n);
                    const double max_cover = sliceNeed * ((double)overlap_n / (double)need_n);
                    reusable = fmin(held_in_range, max_cover);
                }
            }
            need = sliceNeed > reusable ? sliceNeed - reusable : 0.0;
        }
        if (!(need > 0) || room >= need) continue;
        ptext t = { "" };
        const char *free_s = FB(free_), *room_s = FB(room);
        const char *from_who = sliced_only ? "from your other Macs." : "from the machine that holds the model.";
        if (reclaimable > 0 && strcmp(free_s, room_s) != 0)
            tx_catf(&t, "%s has %s free (%s with cached layers cleared)%s%s%s has to be copied %s %s",
                    n->self ? "This machine" : LABEL(w, n->id), free_s, room_s,
                    whole_needed ? ", and a streaming run needs the whole file, " : ", and about ", FB(need),
                    delta_only ? " more" : "", n->self ? "here" : "there", from_who);
        else
            tx_catf(&t, "%s has %s free%s%s%s has to be copied %s %s",
                    n->self ? "This machine" : LABEL(w, n->id), free_s,
                    whole_needed ? ", and a streaming run needs the whole file, " : ", and about ", FB(need),
                    delta_only ? " more" : "", n->self ? "here" : "there", from_who);
        if (whole_needed || sliced_only) admission_error(is, t.s);
        else issue_add(is, "warn", t.s, false, false, false);
    }
}

static int cmp_open_room(const pw *w, int a, int b, const void *ctx) {
    const double buffers = *(const double *)ctx;
    const bool oa = !instance_of(w, a), ob = !instance_of(w, b);
    if (oa != ob) return ob ? 1 : -1;
    const double ra = fmax(0, machine_ceiling(&w->nodes[a]) - buffers);
    const double rb = fmax(0, machine_ceiling(&w->nodes[b]) - buffers);
    return rb > ra ? 1 : (rb < ra ? -1 : 0);
}

static const char *row_ngram_tables(const pw *w, const prow *row) {
    if (w->c.ngramsRun[0]) return w->c.ngramsRun;
    const char *v = jv_str(RG(row, "ngramTables"));
    return v && (!strcmp(v, "ram") || !strcmp(v, "ssd")) ? v : "";
}

static double ngram_ram_budget(const pnode *n) {
    if (!n) return 0;
    if (Z(n->ramCeiling) > 0) return n->ramCeiling;
    if (Z(n->ceiling) > 0) return n->ceiling;
    return 0.70 * Z(n->memTotal);
}

static bool env_value(const char *text, const char *name, char *out, size_t cap) {
    const size_t nl = strlen(name);
    bool found = false;
    for (const char *p = text ? text : ""; *p; ) {
        while (*p == ' ' || *p == '\t') p++;
        const char *w = p;
        while (*p && *p != ' ' && *p != '\t') p++;
        const size_t len = (size_t)(p - w);
        if (len <= nl || w[nl] != '=' || memcmp(w, name, nl) != 0) continue;
        const size_t vl = len - nl - 1 < cap - 1 ? len - nl - 1 : cap - 1;
        memcpy(out, w + nl + 1, vl);
        out[vl] = '\0';
        found = true;
    }
    return found;
}

enum { ROUND_TABLE_PAGE = 16384, ROUND_SPEC_WINDOW_MAX = 16 };

static bool round_declined_by_env(const char *env) {
    char v[32];
    return (env_value(env, "DS4_QWEN4_ROUND", v, sizeof(v)) && !strcmp(v, "0")) ||
           (env_value(env, "DS4_QWEN4_MTP_GPU_CHAIN", v, sizeof(v)) && v[0] == '0') ||
           (env_value(env, "DS4_QWEN4_MTP_GPU_ARGMAX", v, sizeof(v)) && !strcmp(v, "0")) ||
           env_value(env, "DS4_METAL_NO_RESIDENCY", v, sizeof(v)) ||
           env_value(env, "DS4_QWEN4_CPU_VERIFY_SELECT", v, sizeof(v)) ||
           env_value(env, "DS4_QWEN4_CPU_SAMPLE_SELECT", v, sizeof(v)) ||
           env_value(env, "DS4_QWEN4_COPY_SPEC", v, sizeof(v)) ||
           (env_value(env, "DS4_QWEN4_HELD_ROUND", v, sizeof(v)) && !strcmp(v, "1")) ||
           (env_value(env, "DS4_QWEN4_MTP_DEPTH", v, sizeof(v)) && atoi(v) == 4) ||
           (env_value(env, "DS4_SPEC_WINDOW", v, sizeof(v)) && atol(v) >= 2 && atol(v) <= ROUND_SPEC_WINDOW_MAX);
}

static double round_table_bytes(const pw *w, const prow *row, const pnode *n, bool streamed) {
    if (!row || streamed || strcmp(row_arch(row), "qwen4exp") != 0 || !jv_is_true(RG(row, "mtp"))) return 0;
    const char *env = jv_str(RG(row, "extraEnv"));
    if (round_declined_by_env(env)) return 0;
    const double diskOnly = Z(M(jv_get(row->gguf, "diskOnlyBytes")));
    const double table = ceil(diskOnly / ROUND_TABLE_PAGE) * ROUND_TABLE_PAGE;
    if (!(table > 0)) return 0;
    char v[32];
    const char *ng = row_ngram_tables(w, row);
    const char *cache = env_value(env, "DS4_DISK_TABLE_CACHE", v, sizeof(v)) ? v
                      : !strcmp(ng, "ram") ? "1" : !strcmp(ng, "ssd") ? "touched" : "";
    if (cache[0]) return strcmp(cache, "0") != 0 && strcmp(cache, "touched") != 0 ? table : 0;
    return row_resident_bytes(row) + diskOnly <= ngram_ram_budget(n) ? table : 0;
}

static bool round_table_fits(const pnode *n, double all) {
    const double ceiling = machine_ceiling(n), limit = Z(n->gpu) > 0 ? Z(n->gpu) : Z(n->workingSet);
    return ceiling > 0 && all <= ceiling && (!(limit > 0) || all + 2 * GIB <= limit);
}

typedef struct {
    double size, cumulative;
    int type, nextEligible, eligibleEnd, offset, occurrences;
} stream_layer;

typedef struct { uint16_t type, layers; } stream_span;

struct stream_stats {
    double experts, asked, bytes;
    int count, prefix;
    bool largest, glm, qwen;
    stream_span *spans;
    int *positions;
    stream_layer layers[];
};

static int stream_prefix_requested(const prow *row) {
    const jv *setting = RG(row, "ssdStreamingFullLayers");
    const char *text = jv_str(setting);
    char *end = NULL;
    const double requested = text ? strtol(text, &end, 10) : M(setting);
    return requested >= 1 && requested <= INT_MAX && requested == floor(requested) && (!text || !*end)
        ? (int)requested : 0;
}

static double stream_slots_requested(const jv *set) {
    const char *word = jv_str(set);
    size_t digits = 0;
    while (word && word[digits] >= '0' && word[digits] <= '9') digits++;
    return jv_is_num(set) ? Z(M(set)) : word && digits && !word[digits] ? atof(word) : 0;
}

static size_t stream_span_start(int from, int count) {
    return (size_t)from * (2 * count - from + 1) / 2;
}

static stream_stats *stream_stats_prepare(const prow *row, int blocks) {
    const jv *slots = jv_get(row->gguf, "expertSlotBytes");
    const char *arch = row_arch(row);
    const bool qwen = !strcmp(arch, "qwen4exp");
    const int count = qwen ? jv_len(slots) : fmin(blocks, jv_len(slots));
    const double experts = Z(M(jv_get(row->gguf, "expertCount")));
    if (count <= 0 || count > PLAN_MAX_LAYERS + 1 || !(experts > 0)) return NULL;
    const bool glm = !strcmp(arch, "glm5-next") || !strcmp(arch, "glm-dsa");
    const int prefix = glm ? stream_prefix_requested(row) : 0;
    const size_t spans = (size_t)count * (count + 1) / 2;
    stream_stats *s = malloc(sizeof(*s) + (size_t)(count + 1) * sizeof(*s->layers) +
                             spans * sizeof(*s->spans) + (prefix ? (size_t)count * sizeof(int) : 0));
    if (!s) return NULL;
    const jv *setting = RG(row, "ssdStreamingCacheExperts");
    *s = (stream_stats){ .experts = experts, .asked = stream_slots_requested(setting),
        .bytes = engine_size_bytes(setting), .count = count, .prefix = prefix,
        .largest = !strcmp(arch, "hy_v4_flash"), .glm = glm, .qwen = qwen };
    s->spans = (stream_span *)(s->layers + count + 1);
    if (prefix) s->positions = (int *)(s->spans + spans);
    stream_layer *layers = s->layers;
    layers[0].cumulative = 0;
    for (int i = 0; i < count; i++) {
        const double size = Z(M(jv_at(slots, i)));
        layers[i].size = size;
        layers[i + 1].cumulative = layers[i].cumulative + size;
        int type = i;
        if (!s->largest && size > 0)
            for (int j = 0; j < i; j++)
                if (layers[j].size == size) { type = j; break; }
        layers[i].type = type;
        layers[i].occurrences = 0;
    }
    if (prefix) {
        const jv *eligible = jv_get(row->gguf, "expertResidentLayers");
        layers[count].nextEligible = layers[count].eligibleEnd = count;
        for (int i = count - 1; i >= 0; i--) {
            const bool can = jv_is_true(jv_at(eligible, i));
            layers[i].nextEligible = can ? i : layers[i + 1].nextEligible;
            layers[i].eligibleEnd = can && layers[i].size > 0 ? layers[i + 1].eligibleEnd : i;
            layers[layers[i].type].occurrences++;
        }
        int offset = 0;
        for (int i = 0; i < count; i++) {
            layers[i].offset = offset;
            offset += layers[i].occurrences;
            layers[i].occurrences = 0;
        }
        for (int i = 0; i < count; i++) {
            stream_layer *type = &layers[layers[i].type];
            s->positions[type->offset + type->occurrences++] = i;
        }
    }
    uint16_t frequency[PLAN_MAX_LAYERS + 1], first[PLAN_MAX_LAYERS + 1];
    for (int from = 0; from < count; from++) {
        if (!s->largest) memset(frequency, 0, (size_t)count * sizeof(*frequency));
        stream_span *put = &s->spans[stream_span_start(from, count)];
        int type = from, best = 0;
        for (int i = from; i < count; i++, put++) {
            if (layers[i].size > 0) {
                const int t = layers[i].type;
                if (s->largest) {
                    best++;
                    if (layers[t].size > layers[type].size) type = t;
                } else {
                    const int seen = ++frequency[t];
                    if (seen == 1) first[t] = (uint16_t)i;
                    if (seen > best || (seen == best && first[t] < first[type])) { best = seen; type = t; }
                }
            }
            *put = (stream_span){ (uint16_t)type, (uint16_t)best };
        }
    }
    return s;
}

static double stream_stats_sum(const stream_stats *s, int from, int to) {
    const int end = to < s->count ? to + 1 : s->count;
    if (from >= end) return 0;
    return s->layers[end].cumulative - s->layers[from].cumulative;
}

static int stream_lower_bound(const int *values, int count, int value) {
    int lo = 0, hi = count;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (values[mid] < value) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static double stream_stats_prefix(const stream_stats *s, int from, int last, int type, double cap, double *overlap) {
    if (!s->prefix || from >= s->count) return 0;
    const stream_layer *layers = s->layers;
    const int first = layers[from].nextEligible;
    if (first > last) return 0;
    int lo = first, hi = layers[first].eligibleEnd;
    if (hi > last + 1) hi = last + 1;
    if (hi - first > s->prefix) hi = first + s->prefix;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (stream_stats_sum(s, first, mid - 1) * s->experts <= cap) lo = mid;
        else hi = mid - 1;
    }
    const double bytes = stream_stats_sum(s, first, lo - 1) * s->experts;
    const stream_layer *entry = &layers[type];
    const int *positions = &s->positions[entry->offset];
    const int matches = stream_lower_bound(positions, entry->occurrences, lo) -
                        stream_lower_bound(positions, entry->occurrences, first);
    *overlap = bytes - matches * entry->size * s->experts;
    return bytes;
}

static double stream_glm_prefix_bytes(const prow *row, const jv *slots, int from, int last,
                                      double N, double slot, double cap, double *overlap) {
    *overlap = 0;
    const jv *eligible = jv_get(row->gguf, "expertResidentLayers");
    const int requested = stream_prefix_requested(row);
    if (!requested) return 0;
    last = fmin(last, jv_len(eligible) - 1);
    while (from <= last && !jv_is_true(jv_at(eligible, from))) from++;
    double bytes = 0;
    for (int l = from; l <= last && l - from < requested && jv_is_true(jv_at(eligible, l)); l++) {
        const double s = Z(M(jv_at(slots, l)));
        if (!(s > 0) || s * N > cap - bytes) break;
        bytes += s * N;
        if (s != slot) *overlap += s * N;
    }
    return bytes;
}

static double stream_cache_bytes(const prow *row, const stream_stats *stats, const pnode *n, int from, int to, double nonExpert,
                                 double graph, bool whole, hy4_stream_cfg hy4, double *mappedExperts) {
    const jv *slots = stats ? NULL : jv_get(row->gguf, "expertSlotBytes");
    const int count = stats ? stats->count : jv_len(slots);
    const double N = stats ? stats->experts : Z(M(jv_get(row->gguf, "expertCount")));
    *mappedExperts = 0;
    if (!count || !(N > 0)) return 0;
    const char *arch = stats ? NULL : row_arch(row);
    const bool largest = stats ? stats->largest : !strcmp(arch, "hy_v4_flash");
    const bool glm = stats ? stats->glm : !strcmp(arch, "glm-dsa") || !strcmp(arch, "glm5-next");
    const bool qwen = stats ? stats->qwen : !strcmp(arch, "qwen4exp");
    const int last = ((whole && glm) || (qwen && to == (int)row_blocks(row) - 1)) ? count - 1 : fmin(to, count - 1);
    if (last < from) return 0;
    double P = 0, layers = 0, mappedSlots = 0;
    int type = 0;
    if (stats) {
        const stream_span span = stats->spans[stream_span_start(from, count) + last - from];
        if (!span.layers) return 0;
        type = span.type;
        P = stats->layers[type].size;
        layers = span.layers;
        if (!largest) mappedSlots = stream_stats_sum(stats, from, last) - P * layers;
    } else {
        int best = 0;
        for (int l = from; l <= last; l++) {
            const double size = Z(M(jv_at(slots, l)));
            if (!(size > 0)) continue;
            if (largest) { P = fmax(P, size); continue; }
            int c = 0;
            for (int j = from; j <= last; j++) c += Z(M(jv_at(slots, j))) == size;
            if (c > best) { best = c; P = size; }
        }
        if (!(P > 0)) return 0;
        for (int l = from; l <= last; l++) {
            const double size = Z(M(jv_at(slots, l)));
            if (!(size > 0)) continue;
            if (largest || size == P) layers++;
            else mappedSlots += size;
        }
    }
    *mappedExperts = mappedSlots * N;
    enum { PAGE = 16384, LATENT = 1536, USED = 16 };
    if (largest && hy4.compare) return ds4_moe_compare_stream_peak_bytes((uint64_t)P, USED, PAGE);
    const double most = layers * N;
    const jv *set = stats ? NULL : RG(row, "ssdStreamingCacheExperts");
    const double asked = stats ? stats->asked : stream_slots_requested(set);
    if (asked > 0 && !largest) {
        double overlap = 0;
        const double prefix = stats ? stream_stats_prefix(stats, from, last, type, INFINITY, &overlap)
                            : glm ? stream_glm_prefix_bytes(row, slots, from, last, N, P, INFINITY, &overlap) : 0;
        return fmin(asked, most) * P + prefix - overlap;
    }
    const double rec = asked > 0 ? 0 : Z(n->workingSet);
    const double safe = rec > 0 ? fmax(GIB, floor(fmax(0, floor(rec * 7 / 8) - graph) / GIB) * GIB) : 0;
    double total = asked > 0 ? 0 : stats ? stats->bytes : engine_size_bytes(set);
    if (total > 0 && safe > 0) total = fmin(total, safe);
    if (largest) {
        const uint64_t slot = ds4_moe_exact_stream_slot_bytes((uint64_t)P, PAGE, true);
        double headroom = asked > 0 ? 0 : 2.0 * N * P;
        double requested;
        if (asked > 0) {
            requested = asked;
        } else if (total > 0) {
            if (headroom >= total) headroom = 0;
            requested = floor((total - headroom) / slot);
        } else {
            requested = floor(total / slot);
        }
        if (asked <= 0 && !(total > 0) && safe > 0) {
            const double target = fmin(floor(rec * 86 / 100), safe);
            double budget = fmax(0, target - nonExpert);
            if (headroom >= budget) headroom = 0;
            else budget -= headroom;
            requested = fmax(1, floor(budget / slot));
        }
        const uint32_t cached = (uint32_t)fmin(fmin(most, UINT32_MAX), requested);
        const uint64_t cache = ds4_moe_exact_stream_cache_bytes(cached * slot, hy4.rows, USED,
                                                               (uint32_t)N, (uint32_t)layers, cached);
        const uint64_t cold = ds4_moe_exact_stream_cold_bytes((uint64_t)P, LATENT, PAGE);
        const uint64_t peak = cache > cold ? cache : cold;
        return peak + (uint64_t)headroom;
    }
    if (!(total > 0)) {
        if (!(safe > 0)) return 0;
        const double target = fmin(floor(rec * (glm ? 80 : 86) / 100), safe);
        total = fmin(fmax(1, floor(fmax(0, target - nonExpert) / P)), most) * P;
    }
    double headroom = fmin(layers, 2) * N * P;
    if (headroom >= total) headroom = total > P ? total - P : 0;
    const double available = total - headroom;
    double overlap = 0;
    const double prefix = !glm || available <= N * P ? 0 : stats
        ? stream_stats_prefix(stats, from, last, type, available - N * P, &overlap)
        : stream_glm_prefix_bytes(row, slots, from, last, N, P, available - N * P, &overlap);
    return headroom + prefix - overlap + fmin(floor((available - prefix) / P), most) * P;
}

static double stream_slot_sum(const prow *row, int from, int to) {
    const jv *slots = jv_get(row->gguf, "expertSlotBytes");
    const double N = Z(M(jv_get(row->gguf, "expertCount")));
    double sum = 0;
    for (int l = from; l <= to && l < jv_len(slots); l++) sum += Z(M(jv_at(slots, l)));
    return sum * N;
}

static bool stream_layout_known(const prow *row, const stream_stats *stats) {
    if (stats) return true;
    const jv *slots = row ? jv_get(row->gguf, "expertSlotBytes") : NULL;
    return jv_is_arr(slots) && jv_len(slots) > 0 && Z(M(jv_get(row->gguf, "expertCount"))) > 0;
}

static double stream_need_with_stats(const prow *row, const stream_stats *stats, const pnode *n, int from, int to,
                                    double weights, bool whole, double fixed, double graph, hy4_stream_cfg hy4) {
    if (!stream_layout_known(row, stats)) return weights + fixed;
    const int first = whole ? 0 : from, last = whole ? INT_MAX - 1 : to;
    const double routed = stats ? stream_stats_sum(stats, first, last) * stats->experts
                                : stream_slot_sum(row, first, last);
    const double nonExpert = fmax(0, weights - routed);
    double mappedExperts;
    const double cache = stream_cache_bytes(row, stats, n, from, to, nonExpert, graph, whole, hy4, &mappedExperts);
    return nonExpert + mappedExperts + cache + fixed;
}

static double stream_need(const prow *row, const pnode *n, int from, int to, double weights, bool whole,
                          double fixed, double graph, hy4_stream_cfg hy4) {
    return stream_need_with_stats(row, NULL, n, from, to, weights, whole, fixed, graph, hy4);
}

static double stream_over(pissues *is, const pnode *n, double need) {
    const double room = n->streamRoom > 0 ? stream_metal_room(n) : machine_ceiling(n);
    const double over = room > 0 ? fmax(0, need - room) : 0;
    if (over > 0 && !issues_have(is, "error")) {
        ptext t = { "" };
        tx_catf(&t, "SSD streaming needs at least %s on %s. %s can hold %s.", FB(need), mac_word(n), Mac_word(n),
                FB(room));
        if (!issues_have_text(is, t.s)) admission_error(is, t.s);
    }
    return over;
}

static void topo_plan_sized(pw *w, const char *mode_in, const prow *preview, double ctxRun, pplan *P) {
    memset(P, 0, sizeof(*P));
    const nlist nodes = plan_nodes(w);
    P->nodes = nodes;
    char mode[16];
    scpy(mode, sizeof(mode), mode_in);
    if (strcmp(mode, "single") != 0 && nodes.n < 2) scpy(mode, sizeof(mode), "single");
    scpy(P->mode, sizeof(P->mode), mode);
    prow selb;
    const prow *sel = selected_row(w, &selb);
    const prow *row = preview ? preview : sel;
    const int blocks = (int)(preview ? row_blocks(preview) : row_blocks(sel));
    const double bytes = preview ? row_resident_bytes(preview) : row_resident_bytes(sel);
    const double ctxTok = preview && (!sel || strcmp(preview->id, sel->id)) ? row_context(preview)
                          : ctxRun ? ctxRun : row_context(row);
    const bool streamed = row_streams(w, row);
    const bool hy4Arch = !strcmp(row_arch(row), "hy_v4_flash");
    const bool streamSessions = streamed && row_uses_stream_sessions(row);
    const bool streamLegacy = streamed && !streamSessions;
    P->blocks = blocks;
    P->bytes = bytes;
    P->streamed = streamed;
    if (row) { P->has_model = true; scpy(P->model, sizeof(P->model), row->id); }
    pissues *is = &P->issues;
    if (hy4Arch && ctxTok > HY4_MAX_CONTEXT) {
        admission_error(is, HY4_CONTEXT_REFUSAL);
        return;
    }
    if (!strcmp(mode, "tensor") && hy4_per_row_experts(row)) {
        admission_error(is, HY4_PER_ROW_TENSOR_REFUSAL);
        return;
    }
    const char *streamWhy = explicit_stream_refusal(w, row);
    if (streamWhy) {
        tx_cat(&P->streamRefusal, streamWhy);
        issue_add(is, "error", streamWhy, false, false, false);
        return;
    }
    if (!strcmp(mode, "pipeline") && hy4_dfly_configured(row)) {
        if (streamed) {
            issue_add(is, "info", "DFly2 is off when streaming from the SSD.", false, false, false);
        } else {
            const int first = hy4_dfly_tail_limit(row, blocks);
            if (first < 0) {
                admission_error(is, "Couldn't read the DFly2 drafter file for Pipeline mode. "
                                    "Make sure the file is present or turn DFly2 off.");
                return;
            }
            if (nodes.n - 1 > first) {
                ptext why = { "" };
                tx_catf(&why, "With DFly2 on, Pipeline can use at most %d Macs (this plan has %d). "
                              "Turn DFly2 off or use fewer Macs.", first + 1, nodes.n);
                admission_error(is, why.s);
                return;
            }
        }
    }
    const double graph = streamSessions ? 0
        : plan_session_bytes(w, row, bytes, ctxTok, !strcmp(mode, "tensor") ? nodes.n : 0,
                             strcmp(mode, "pipeline") != 0, streamed);
    const double buffers = streamSessions ? 0
        : graph + plan_companion_bytes(w, row, bytes, !strcmp(mode, "tensor"), streamed);
    const hy4_stream_cfg hy4Stream = hy4_stream_config(w, row, ctxTok, streamed);
    #define ROOM(N) fmax(0, machine_ceiling(N) - buffers)
    int sorted[MAXN];
    memcpy(sorted, nodes.idx, sizeof(int) * (size_t)nodes.n);
    stable_sort(w, sorted, nodes.n, cmp_open_room, &buffers);
    int bestRoom = -1;
    for (int i = 0; i < nodes.n && bytes > 0 && !row_sliced_only(w, row) && (!streamed || !strcmp(mode, "pipeline")); i++) {
        const pnode *node = &w->nodes[sorted[i]];
        if (instance_of(w, sorted[i])) continue;
        const double cost = streamLegacy
            ? stream_need(row, node, 0, blocks - 1, bytes, true, buffers, graph, hy4Stream)
            : bytes + buffers;
        if (cost <= machine_ceiling(node)) { bestRoom = sorted[i]; break; }
    }
    const bool fitsOne = bestRoom >= 0;
    int nleft = 0;
    for (int i = 0; i < w->n; i++) if (!nlist_has(&nodes, i)) { P->leftOut[i] = true; nleft++; }

    if (jv_is_false(jv_get(w->registry, "canControl")))
        issue_add(is, "warn", "This supervisor is read-only. It can list models but can't start them.", false, false, false);

    const famrule *famRule = family_rule(row_arch(row));
    psizing sizing = { .on = preview || ctxRun, .row = row, .bytes = bytes, .ctx = ctxTok, .streamed = streamed };
    ptext sizeHold = { "" }, cannotHold = { "" }, benching = { "" };
    sizing_refusal sizeKind;
    size_refusal(w, sizing.on ? &sizing : NULL, &sizeHold, &sizeKind);
    if (sizeHold.s[0]) {
        issue_add(is, "error", sizeHold.s, sizeKind == SIZING_MEMORY, false, sizeKind == SIZING_STRUCTURE);
        if (streamed && !P->streamRefusal.s[0]) tx_cat(&P->streamRefusal, sizeHold.s);
    }
    placement_refusal(w, sizing.on ? &sizing : NULL, &cannotHold);
    bench_blocking(w, &benching);
    if (cannotHold.s[0] && strcmp(cannotHold.s, sizeHold.s) != 0)
        issue_add(is, "error", cannotHold.s, false, strcmp(cannotHold.s, benching.s) == 0, false);

    if (nleft && nodes.n) {
        ptext t = { "" };
        tx_catf(&t, "%d of %d machines take part; ", nodes.n, w->n);
        int k = 0;
        for (int i = 0; i < w->n; i++) {
            if (!P->leftOut[i]) continue;
            const pnode *n = &w->nodes[i];
            tx_catf(&t, "%s%s", k++ ? ", " : "", n->self ? "this machine" : (n->name[0] ? n->name : n->host));
        }
        tx_cat(&t, k == 1 ? " is left out." : " are left out.");
        if (blend_entry(w)) tx_catf(&t, " The %s blend names the machines it runs on.", w->c.blend);
        issue_add(is, "info", t.s, false, false, false);
    }

    if (!row || !nodes.n || bytes <= 0) {
        if (nodes.n) {
            int self = nodes.idx[0];
            for (int i = 0; i < nodes.n; i++) if (w->nodes[nodes.idx[i]].self) { self = nodes.idx[i]; break; }
            pper e = { .stage = 1 };
            scpy(e.id, sizeof(e.id), w->nodes[self].id);
            per_set(P, &e);
        }
        ptext why = { "" };
        const char *level = "warn";
        if (!row) {
            level = "info";
            tx_cat(&why, "Select a model to see how it would be spread across your machines.");
        } else if (!nodes.n) {
            tx_cat(&why, "No machine is available to spread it across.");
        } else {
            const char *kind = model_kind(w, row);
            if (strcmp(kind, "chat") != 0) {
                tx_catf(&why, "%s entries load alongside a model, not instead of one. In Settings, attach this "
                              "one to the model it belongs to.", kind_label(kind));
            } else if (elsewhere(row)) {
                level = "error";
                ptext wr;
                const int lead = preview ? plan_leader_at(w, row, ctxTok, streamed) : leader_node(w);
                weights_refusal_for(w, row, lead, &wr);
                if (wr.s[0]) tx_cat(&why, wr.s);
                else tx_catf(&why, "%s is not on this machine.", base_name(row->model)[0] ? base_name(row->model) : row->id);
            } else if (jv_truthy(row->gguf) && jv_is_false(jv_get(row->gguf, "readable"))) {
                level = "error";
                const char *detail = jv_str(jv_get(row->gguf, "detail"));
                tx_cat(&why, detail && detail[0] ? detail : "This file couldn't be read.");
            } else {
                tx_cat(&why, "This model\xe2\x80\x99s size is not known yet, so the plan is a count of machines and not a measurement.");
            }
        }
        if (!issues_have_text(is, why.s)) issue_add(is, level, why.s, false, false, false);
        P->ok = !issues_have(is, "error");
        return;
    }

    if (!strcmp(mode, "single")) {
        const int leadIdx = preview ? plan_leader_at(w, row, ctxTok, streamed) : leader_node(w);
        int where = -1;
        for (int i = 0; i < nodes.n && where < 0; i++) if (nodes.idx[i] == leadIdx) where = nodes.idx[i];
        for (int i = 0; i < nodes.n && where < 0; i++) if (w->nodes[nodes.idx[i]].self) where = nodes.idx[i];
        if (where < 0) where = nodes.idx[0];
        const pnode *W = &w->nodes[where];
        const double table = round_table_bytes(w, row, W, streamed);
        const double cost = streamLegacy
            ? stream_need(row, W, 0, blocks - 1, bytes, true, buffers + table, graph, hy4Stream)
            : bytes + buffers + table;
        const double usable = ROOM(W);
        const double sizeOver = fmax(0, bytes - usable);
        pper e = { .stage = 1, .weights = bytes, .fileWeights = bytes, .cost = cost, .table = table,
                   .over = streamed ? (streamLegacy ? stream_over(is, W, cost) : 0) : sizeOver,
                   .has_room = !streamed, .room = usable, .layerCount = blocks };
        scpy(e.id, sizeof(e.id), W->id);
        if (blocks) { e.has_layers = true; scpy(e.layers, sizeof(e.layers), "0:output"); }
        per_set(P, &e);
        if (!streamed && sizeOver > 0 && !sizeHold.s[0]) {
            ptext t = { "" };
            tx_catf(&t, "about %s to load; %s can hold %s of weights%s", FB(bytes),
                    W->self ? "this machine" : LABEL(w, W->id), FB(usable),
                    nodes.n > 1 ? ". Pipeline would spread the model across machines." : ".");
            issue_add(is, "warn", t.s, true, false, false);
        } else if (!issues_have(is, "error") && nodes.n > 1) {
            bool busy = false;
            for (int i = 0; i < w->n && !busy; i++) busy = i != where && instance_of(w, i);
            ptext t = { "" };
            tx_catf(&t, "Runs the full model on %s.%s", LABEL(w, W->id), busy ? "" : " The other machines sit idle.");
            issue_add(is, "info", t.s, false, false, false);
        }
        const nlist one = { .idx = { where }, .n = 1 };
        if (!streamed && sizeOver > 0) single_aggressive_hint(w, where, bytes, buffers, is);
        disk_short_issues(w, row, &one, leadIdx, P, streamed, is);
        P->ok = !issues_have(is, "error");
        return;
    }

    if (!strcmp(mode, "pipeline")) {
        if (!blocks) {
            int self = nodes.idx[0];
            for (int i = 0; i < nodes.n; i++) if (w->nodes[nodes.idx[i]].self) { self = nodes.idx[i]; break; }
            pper e = { .stage = 1 };
            scpy(e.id, sizeof(e.id), w->nodes[self].id);
            per_set(P, &e);
            issue_add(is, "warn", "This model\xe2\x80\x99s layer count is not known yet, so the split is not known either.",
                      false, false, false);
            P->ok = !issues_have(is, "error");
            return;
        }
        const int lead = preview ? plan_leader_at(w, row, ctxTok, streamed) : leader_node(w);
        const pslices slices = slice_plan(w, &nodes, blocks, bytes, lead >= 0 ? w->nodes[lead].id : NULL,
                                          row, ctxTok, streamed);
        if (!slices.ok) {
            if (streamLegacy) {
                if (!sizeHold.s[0])
                    admission_error(is, "Pipeline with SSD streaming can't divide this model across these Macs.");
                P->ok = !issues_have(is, "error");
            } else {
                if (streamed && !sizeHold.s[0])
                    tx_cat(&P->streamRefusal, slices.why ? slices.why :
                           "Pipeline with SSD streaming needs more memory than these Macs can hold.");
                if (!sizeHold.s[0])
                    issue_add(is, "error", streamed ? P->streamRefusal.s : "Pipeline couldn't fit this model across these Macs.",
                              false, false, false);
                if (!streamed) pipeline_aggressive_hint(w, &nodes, blocks, bytes, lead, row, ctxTok, P, is);
                P->ok = false;
            }
            return;
        }
        smodel *model = malloc(sizeof(*model));
        if (!model) { P->ok = false; return; }
        stage_model(model, bytes, blocks, row->gguf);
        stage_companions(model, w, row, streamed);
        stage_pipeline_companions(model, row, streamed);
        int started[MAXN], startAt[MAXN], ns = 0;
        for (int i = 0; i < nodes.n; i++) {
            if (!slices.s[i][0]) continue;
            started[ns] = i;
            startAt[ns] = atoi(slices.s[i]);
            ns++;
        }
        for (int i = 1; i < ns; i++) {
            const int a = started[i], b = startAt[i];
            int j = i - 1;
            while (j >= 0 && startAt[j] > b) { started[j + 1] = started[j]; startAt[j + 1] = startAt[j]; j--; }
            started[j + 1] = a;
            startAt[j + 1] = b;
        }
        for (int k = 0; k < ns; k++) {
            const int pos = started[k];
            const pnode *n = &w->nodes[nodes.idx[pos]];
            const char *slice = slices.s[pos];
            const bool isTail = ns > 1 && ends_output(slice);
            int from = 0, to = -1;
            slice_range(slice, blocks, &from, &to);
            const bool coordinator = nodes.idx[pos] == lead;
            const double weights = stage_weights(model, from, to, isTail, coordinator);
            const double fixed = stage_fixed_bytes(model, from, to, ctxTok, isTail);
            const double cost = streamLegacy
                ? stream_need(row, n, from, to, weights, false, fixed, graph, hy4Stream)
                : weights + fixed;
            pper e = { .has_layers = true, .layerCount = layers_in(slice, blocks), .stage = k + 1,
                       .weights = weights, .fileWeights = weights, .cost = cost, .tail = isTail,
                       .over = streamed ? (streamLegacy ? stream_over(is, n, cost) : 0) : fmax(0, cost - machine_ceiling(n)) };
            scpy(e.id, sizeof(e.id), n->id);
            scpy(e.layers, sizeof(e.layers), slice);
            per_set(P, &e);
        }
        int broken = 0;
        for (int k = 0; k + 1 < ns; k++) {
            const plink *l = link_between(w, w->nodes[nodes.idx[started[k]]].id, w->nodes[nodes.idx[started[k + 1]]].id);
            if (!l || !l->answered) broken++;
        }
        if (broken) {
            issue_add(is, "error",
                      ns <= 2
                          ? "These Macs can't reach each other right now. Check the connection between them."
                          : "These Macs can't all reach each other right now. Check the connections between them.",
                      false, false, false);
        }
        pshort sh[MAXN];
        const int nshort = streamed ? 0 : slice_shortfall(w, &nodes, &slices, bytes, blocks, lead, sh, row, ctxTok);
        if (nshort) {
            if (!sizeHold.s[0]) {
                ptext t = { "" };
                for (int i = 0; i < nshort; i++)
                    tx_catf(&t, "%s%s needs %s for %d layers; it can hold %s", i ? "; " : "",
                            sh[i].name[0] ? sh[i].name : "", FB(sh[i].need), sh[i].layers, FB(sh[i].room));
                tx_cat(&t, ".");
                memory_way_out_append(w, row, &nodes, "pipeline", bytes, ctxTok, false, &t);
                issue_add(is, "warn", t.s, true, false, false);
            }
            if (!streamed) pipeline_aggressive_hint(w, &nodes, blocks, bytes, lead, row, ctxTok, P, is);
        } else if (!issues_have(is, "error") && fitsOne && nodes.n > 1) {
            ptext t = { "" };
            tx_catf(&t, "This fits on %s by itself. Single avoids network hops.", LABEL(w, w->nodes[bestRoom].id));
            issue_add(is, "warn", t.s, false, false, false);
        }
        if (!issues_have(is, "error") && ns > 1) {
            ptext t = { "" };
            tx_catf(&t, "Splits %d layers into %d stages (", blocks, ns);
            for (int k = 0; k < ns; k++) tx_catf(&t, "%s%d", k ? " / " : "", layers_in(slices.s[started[k]], blocks));
            tx_cat(&t, nshort ? "), in proportion to what each machine can hold."
                              : "), each stage sized to what its machine can hold.");
            if (famRule && famRule->ncuts) {
                char words[256];
                cuts_words(famRule, words, sizeof(words));
                tx_catf(&t, " This model splits only at layers %s.", words);
            }
            issue_add(is, "info", t.s, false, false, true);
            if (jv_is_true(RG(row, "ssdStreaming")) && famRule && famRule->pipelineStreaming == 0)
                issue_add(is, "info", "Runs without SSD streaming: each machine holds its own layers in memory.",
                          false, false, false);
            const psender sender = weights_sender(w, row, lead);
            if (sender.ok) {
                const pnode *L = &w->nodes[lead];
                bool sliced_send = false;
                const double size = leader_transfer_bytes(row, P, L, streamed, &sliced_send);
                ptext s = { "" };
                tx_catf(&s, "%s sends %s %s", sender.name[0] ? sender.name : sender.host,
                        L->self ? "this machine" : (L->name[0] ? L->name : L->host),
                        sliced_send ? "its layers" : "the model");
                if (!isnan(size) && size) tx_catf(&s, ", %s,", FB(size));
                tx_cat(&s, " before the run starts.");
                issue_add(is, "info", s.s, false, false, false);
            }
        }
        free(model);
        disk_short_issues(w, row, &nodes, lead, P, streamed, is);
        P->ok = !issues_have(is, "error");
        return;
    }
    if (!strcmp(mode, "helper")) {
        const int lead = preview ? plan_leader_at(w, row, ctxTok, streamed) : leader_node(w);
        if (!blocks) {
            int self = nodes.idx[0];
            for (int i = 0; i < nodes.n; i++) if (w->nodes[nodes.idx[i]].self) { self = nodes.idx[i]; break; }
            pper e = { .stage = 1 };
            scpy(e.id, sizeof(e.id), w->nodes[self].id);
            per_set(P, &e);
            issue_add(is, "warn", "This model\xe2\x80\x99s layer count is not known yet, so the split is not known either.",
                      false, false, false);
            P->ok = !issues_have(is, "error");
            return;
        }
        phelper hs = { 0 };
        ptext why = { "" };
        const bool fit = lead >= 0 && nodes.n >= 2 && nodes.n <= 8
            && helpers_plan_size(w, row, &nodes, lead, blocks, bytes, ctxTok, streamed, &hs, &why);
        P->helper = hs;
        P->helper.on = true;
        if (!fit && why.s[0] && !issues_have_text(is, why.s))
            issue_add(is, "error", why.s, false, false, false);
        if (lead >= 0) {
            const pnode *L = &w->nodes[lead];
            const double usable = ROOM(L);
            const double table = round_table_bytes(w, row, L, streamed);
            const double cost = streamLegacy
                ? stream_need(row, L, 0, blocks - 1, bytes, true, buffers + table, graph, hy4Stream)
                : bytes + buffers + table;
            pper e = { .stage = 1, .weights = bytes, .fileWeights = bytes, .cost = cost, .table = table,
                       .over = streamed ? (streamLegacy ? stream_over(is, L, cost) : 0) : fmax(0, bytes - usable),
                       .has_room = !streamed, .room = usable,
                       .layerCount = blocks };
            scpy(e.id, sizeof(e.id), L->id);
            if (blocks) { e.has_layers = true; scpy(e.layers, sizeof(e.layers), "0:output"); }
            per_set(P, &e);
        }
        for (int hi = 0; hi < hs.count; hi++) {
            const int hnode = hs.nodes[hi];
            if (hnode < 0 || hs.start[hi] < 0 || hs.end[hi] < hs.start[hi] || hs.end[hi] >= blocks) continue;
            const pnode *H = &w->nodes[hnode];
            char slice[24];
            snprintf(slice, sizeof(slice), "%d:%d", hs.start[hi], hs.end[hi]);
            pper e = { .has_layers = true, .layerCount = hs.end[hi] - hs.start[hi] + 1, .stage = 2 + hi,
                       .weights = hs.hweights[hi], .fileWeights = hs.hweights[hi], .cost = hs.hneed[hi],
                       .over = streamed ? (streamLegacy ? stream_over(is, H, hs.hneed[hi]) : 0)
                                        : fmax(0, hs.hneed[hi] - machine_ceiling(H)) };
            scpy(e.id, sizeof(e.id), H->id);
            scpy(e.layers, sizeof(e.layers), slice);
            per_set(P, &e);
        }
        disk_short_issues(w, row, &nodes, lead, P, streamed, is);
        P->ok = !issues_have(is, "error");
        return;
    }

    const double expertBytes = M(jv_get(row->gguf, "expertBytes"));
    const int lead = preview ? plan_leader_at(w, row, ctxTok, streamed) : leader_node(w);
    tsplit split = tensor_split(w, &nodes, row, lead, ctxTok);
    if (streamed && split.has_short) {
        split.has_shares = false;
        split.has_dense = false;
        split.total = 0;
    }
    const double shareWeights = !strcmp(row_arch(row), "ergo") && lead >= 0
        ? ergo_tensor_node_bytes(row, bytes, expertBytes, nodes.n, &split, lead, lead)
        : tensor_share_bytes(bytes, expertBytes, nodes.n);
    P->tensor = split;
    const double workerBuffers = plan_tensor_worker_bytes(w, row, bytes, ctxTok, nodes.n, buffers);
    const double transport = plan_tensor_transport_bytes(row, nodes.n);
    for (int i = 0; i < nodes.n; i++) {
        const pnode *n = &w->nodes[nodes.idx[i]];
        const double weights = ergo_tensor_node_bytes(row, bytes, expertBytes, nodes.n, &split, nodes.idx[i], lead);
        const double held = plan_tensor_rank_bytes(w, row, bytes, ctxTok, nodes.n, &split,
                                                   nodes.idx[i], lead, buffers, workerBuffers) + transport;
        const double cost = weights + held;
        pper e = { .layerCount = blocks, .stage = 1, .weights = weights, .fileWeights = weights, .cost = cost,
                   .over = fmax(0, cost - machine_ceiling(n)) };
        scpy(e.id, sizeof(e.id), n->id);
        if (blocks) { e.has_layers = true; scpy(e.layers, sizeof(e.layers), "0:output"); }
        if (split.ok && split.has_shares) {
            double owned = 0;
            bool any = false;
            for (int k = 0; k < split.nranks; k++) if (split.ranks[k] == nodes.idx[i]) { owned += split.shares[k]; any = true; }
            if (any) { e.has_experts = true; e.experts = owned; e.expertTotal = split.total; }
        }
        per_set(P, &e);
    }
    if (nodes.n > 1) {
        int missing = 0;
        for (int i = 0; i < nodes.n; i++)
            for (int j = i + 1; j < nodes.n; j++) {
                const plink *l = link_between(w, w->nodes[nodes.idx[i]].id, w->nodes[nodes.idx[j]].id);
                if (!l || !l->answered) missing++;
            }
        if (missing) {
            ptext t = { "" };
            tx_catf(&t, "Tensor needs every machine to be directly linked, and %d%s connected.", missing,
                    missing == 1 ? " pair isn't" : " pairs aren't");
            issue_add(is, "error", t.s, false, false, false);
        }
        if (fitsOne) {
            ptext t = { "" };
            tx_catf(&t, "This fits on %s by itself. Single avoids syncing every layer over the link.",
                    LABEL(w, w->nodes[bestRoom].id));
            issue_add(is, "warn", t.s, false, false, false);
        }
        if (!issues_have(is, "error")) {
            ptext t = { "" };
            if (split.ok && split.has_shares && !split.has_short) {
                tx_catf(&t, "Splits every layer %d ways by each machine's measured speed: ", nodes.n);
                for (int k = 0; k < split.nranks; k++)
                    tx_catf(&t, "%s%s %s", k ? ", " : "", LABEL(w, w->nodes[split.ranks[k]].id), NUM(split.shares[k]));
                tx_catf(&t, " of %s experts", NUM(split.total));
                if (split.has_prefill) {
                    tx_cat(&t, ", and ");
                    for (int k = 0; k < split.nranks; k++)
                        tx_catf(&t, "%s%s %s", k ? ", " : "", LABEL(w, w->nodes[split.ranks[k]].id), NUM(split.prefill[k]));
                    tx_cat(&t, " when reading a prompt");
                }
                tx_cat(&t, ". The machines exchange results after every layer.");
            } else {
                tx_catf(&t, "Splits every layer %d ways, %s per machine. The machines exchange results after every layer.",
                        nodes.n, FB(shareWeights));
            }
            issue_add(is, "info", t.s, false, false, true);
        }
    }
    bool anyOver = false;
    for (int i = 0; i < P->nper && !anyOver; i++) anyOver = P->per[i].over > 0;
    if (!streamed && ((split.ok && split.has_short) || anyOver))
        tensor_aggressive_hint(w, &nodes, row, lead, bytes, expertBytes, ctxTok, buffers, workerBuffers,
                               transport, &split, P, is);
    disk_short_issues(w, row, &nodes, lead, P, streamed, is);
    P->ok = !issues_have(is, "error");
    #undef ROOM
}

static double v41_budget(const pnode *n) {
    const double wired = Z(n->gpu), host = Z(n->memTotal), working = Z(n->workingSet);
    if (wired > 0) return host > 0 && host < wired ? host : wired;
    return host > 0 && working > 0 ? fmin(floor(host / 8) * 7, working) : 0;
}

static double v41_rank_fixed(const smodel *m, int from, int to, double weights,
                             bool hasVision, bool hasDrafter, bool dflyHere) {
    return weights
        + (hasVision && m->visionOn ? m->visionFile : 0)
        + (hasDrafter && m->drafterAt == DRAFTER_HEAD_STAGE ? m->drafterBytes : 0)
        + (dflyHere && m->v41Dfly ? ds41_dfly_q4_bytes(&m->s41) : 0)
        + ds41_e4m3_bytes(&m->s41, from, to) + 2 * GIB;
}

static void plan_v41_fit(pw *w, const smodel *m, double ctx, bool streamed, pplan *P) {
    const bool tensor = !strcmp(P->mode, "tensor");
    const bool pipeline = !strcmp(P->mode, "pipeline");
    if (!stage_has_overhead(m) || !m->v41 || streamed ||
        ((tensor || pipeline) ? P->nper < 2 : strcmp(P->mode, "single") || P->nper != 1)) return;
    const int lead = tensor ? (P->tensor.nranks ? P->tensor.ranks[0] : -1)
                   : pipeline ? -1 : node_index(w, P->per[0].id);
    for (int i = 0; i < P->nper; i++) {
        const int idx = node_index(w, P->per[i].id);
        double budget = idx >= 0 ? v41_budget(&w->nodes[idx]) : 0;
        const double ceil = idx >= 0 ? Z(w->nodes[idx].ceiling) : 0;
        if (budget > 0 && ceil > 0 && ceil < budget) budget = ceil;
        if (!(budget > 0)) continue;
        int from = 0, to = m->L - 1;
        if (pipeline && P->per[i].has_layers) slice_range(P->per[i].layers, P->blocks, &from, &to);
        const bool isTail = pipeline ? (P->per[i].tail || to == m->L - 1) : (idx == lead);
        const bool hasVision = pipeline ? from == 0 : true;
        const bool hasDrafter = isTail;
        const bool dflyHere = isTail && m->v41Dfly;
        const bool drafts = m->v41Dfly;
        const double each = ds41_graph_bytes(&m->s41, ctx, from, to) +
                            (drafts ? ds41_spec_session_bytes(m, dflyHere) : 0);
        const double more = each - ds41_shared_bytes(&m->s41, ctx, to);
        if (!(each > 0) || !(more > 0)) continue;
        const double fixed = v41_rank_fixed(m, from, to, (tensor || pipeline) ? P->per[i].weights : P->bytes,
                                            hasVision, hasDrafter, dflyHere);
        const double fit = fixed + each < budget ? 1 + floor((budget - 1 - fixed - each) / more) : 0;
        if (fit < 1) {
            if (issues_have(&P->issues, "error")) return;
            ptext t = { "" };
            tx_catf(&t, "DeepSeek V4.1 needs %.1f GiB on %s. %s can hold %.1f GiB.", (fixed + each) / GIB,
                    mac_word(&w->nodes[idx]), Mac_word(&w->nodes[idx]), budget / GIB);
            pissue *x = issue_add(&P->issues, "error", t.s, true, false, false);
            if (x) x->admission = true;
            P->ok = false;
            return;
        }
        if (fit < P->sessionsFit) P->sessionsFit = (int)fit;
    }
}

static double hy4_more_session_bytes(const smodel *m, int from, int to, double ctx, bool workspace,
                                     bool drafts, bool worker) {
    const double draft = drafts && m->dfOn ? hy4_dfly_bytes(&m->hy, ctx, from, to) : 0;
    if (worker) return draft;
    const double scratch = workspace ? m->hy.vocab * 4 : hy4_session_scratch_bytes(&m->hy, ctx, from, to);
    return hy4_cache_bytes(&m->hy, ctx, from, to) + scratch + draft;
}

static void stream_plan_refuse(pplan *P, const char *why) {
    if (!P->streamRefusal.s[0]) {
        tx_cat(&P->streamRefusal, why);
        issue_add(&P->issues, "error", why, false, false, false);
    }
    P->ok = false;
}

static void plan_stream_rank(pw *w, pplan *P, pper *e, const smodel *m, const pnode *n, double ctx,
                             int from, int to, bool pipeline, int world, bool lead, bool tail, bool helper) {
    const streamcost c = stream_rank_cost(m, from, to, ctx, pipeline, world, lead, tail, helper);
    const double need = c.fixed + c.first;
    e->weights = c.weights;
    e->draftWeights = c.draft;
    e->draftSession = c.draftSession;
    e->cost = need;
    e->over = 0;
    const double room = stream_metal_room(n);
    e->has_room = room > 0;
    e->room = room;
    if (!(room > 0)) {
        stream_plan_refuse(P, "A Mac hasn't reported its available GPU memory for SSD streaming yet.");
        return;
    }
    if (c.maxSlots < c.minSlots) {
        ptext why = { "" };
        tx_catf(&why, "SSD streaming needs at least %.0f cache slots on %s, but the current cache setting only allows %.0f.",
                c.minSlots, LABEL(w, e->id), c.maxSlots);
        stream_plan_refuse(P, why.s);
        return;
    }
    const double familyRoom = c.familyFixed > 0 ? stream_family_room(n) : INFINITY;
    const double familyNeed = c.familyFixed + c.first;
    if (need > room || familyNeed > familyRoom) {
        const bool metalShort = need > room;
        const double available = metalShort ? room : familyRoom;
        const double required = metalShort ? need : familyNeed;
        e->over = required - available;
        ptext why = { "" };
        tx_catf(&why, "SSD streaming needs at least %s on %s. %s can hold %s.",
                FB(required), mac_word(n), Mac_word(n), FB(available));
        stream_plan_refuse(P, why.s);
    } else if (c.each > 0) {
        const double fit = 1 + floor(fmin(room - need, familyRoom - familyNeed) / c.each);
        if (fit < P->sessionsFit) P->sessionsFit = (int)fit;
    }
}

static void plan_streamed_sessions(pw *w, const prow *row, pplan *P, const smodel *m, double ctx) {
    const bool pipeline = !strcmp(P->mode, "pipeline"), tensor = !strcmp(P->mode, "tensor");
    const char *why = stream_model_refusal(m, pipeline, tensor);
    if (why) {
        for (int i = 0; i < P->nper; i++) {
            P->per[i].cost = NAN;
            P->per[i].over = NAN;
            P->per[i].has_room = false;
        }
        stream_plan_refuse(P, why);
        return;
    }
    const int lead = tensor && P->tensor.nranks > 0 ? P->tensor.ranks[0] : leader_node(w);
    for (int i = 0; i < P->nper; i++) {
        pper *e = &P->per[i];
        const int idx = node_index(w, e->id);
        if (idx < 0) continue;
        const bool helper = P->helper.on && e->stage != 1;
        if (helper && helper_refuses_streaming(row)) continue;
        int from = 0, to = P->blocks - 1;
        if (e->has_layers && !slice_range(e->layers, P->blocks, &from, &to)) continue;
        const bool leads = pipeline ? e->stage == 1 : !tensor || idx == lead;
        plan_stream_rank(w, P, e, m, &w->nodes[idx], ctx, from, to, pipeline,
                         tensor ? P->nodes.n : 0, leads, e->tail || !pipeline, helper);
    }
    if (!P->streamRefusal.s[0])
        issue_add(&P->issues, "info", "SSD streaming memory is estimated from the model files. The engine checks the allocation when it starts.",
                  false, false, false);
}

static double qwen_launch_chunk(const prow *row, const char *env, double ctx) {
    double chunk = jv_num(RG(row, "prefillChunk"), 0);
    argv_list extra = {0};
    argv_add_words(&extra, jv_str(RG(row, "extraArgs")));
    for (int i = 0; i + 1 < extra.count; i++)
        if (strcmp(extra.word[i], "--prefill-chunk") == 0) chunk = strtol(extra.word[++i], NULL, 10);
    argv_free(&extra);
    if (chunk > 0) return fmin(chunk, ctx);
    char v[32];
    const unsigned long from_env = env_value(env, "DS4_QWEN4_PREFILL_CHUNK", v, sizeof(v)) ?
        strtoul(v, NULL, 10) : 0;
    return fmin(ctx, from_env > 0 && from_env <= 65536 ? (double)from_env : 8192);
}

static void plan_qwen_batch_room(pw *w, const prow *row, const smodel *m, double ctx,
                                 bool streamed, pplan *P) {
    if (m->ck != CACHE_QWEN || streamed || !strcmp(P->mode, "pipeline")) return;
    const char *env = jv_str(RG(row, "extraEnv"));
    char v[32];
    const bool tensor = !strcmp(P->mode, "tensor");
    if ((env_value(env, "DS4_QWEN4_BATCH_WIDE16", v, sizeof(v)) && !strcmp(v, "0")) ||
        (env_value(env, "DS4_QWEN4_SESSION_BATCH", v, sizeof(v)) && !strcmp(v, "0")) ||
        (tensor && env_value(env, "DS4_METAL_TP_SESSION_BATCH", v, sizeof(v)) && !strcmp(v, "0"))) return;
    const double cap = qwen_launch_chunk(row, env, ctx);
    if (cap <= 8) return;
    const double used = SK(m->shape, "expert_used_count") + 1;
    const double projection = 10 * (SK(m->shape, "hyper_connection.count") + 1) * m->embd;
    const bool retain = !tensor && jv_is_true(RG(row, "mtp")) && SK(m->shape, "nextn_predict_layers") > 0 &&
        cap >= 10 && cap * used * SK(m->shape, "expert_feed_forward_length") >= projection &&
        cap * used * m->embd >= 2 * projection &&
        !(env_value(env, "DS4_QWEN4_MTP_PRIME", v, sizeof(v)) && !strcmp(v, "0"));
    const bool snapshots = !(env_value(env, "DS4_QWEN4_PREFILL_SNAPS", v, sizeof(v)) && !strcmp(v, "0"));
    const bool spec = retain && P->sessionsFit >= 5;
    const bool plain = P->sessionsFit >= 9;
    if (!plain && !retain) return;
    const double head_dim = SK(m->shape, "attention.key_length");
    const bool rows_off = env_value(env, "DS4_METAL_DISABLE_QWEN4_ROWS_FORMS", v, sizeof(v)) &&
        v[0] && strcmp(v, "0");
    const bool ple = !(env_value(env, "DS4_QWEN4_PLE_ROWS", v, sizeof(v)) && !strcmp(v, "0"));
    const bool front = !env_value(env, "DS4_QWEN4_NO_FUSE", v, sizeof(v));
    const bool gdn = spec || (!rows_off && (ple || front));
    const bool attn = !rows_off && (head_dim == 128 || head_dim == 256) &&
        !env_value(env, "DS4_QWEN4_NO_BATCH_ATTN", v, sizeof(v)) &&
        !env_value(env, "DS4_QWEN4_NO_IDX_SELECT", v, sizeof(v));
    const double arena = plain || spec ? qwen_batch_arena(m, gdn, attn) : 0;
    const double frontier = retain ? P->sessionsFit *
        (qwen_frontiers(m, ctx, snapshots) + qwen_prime_scratch(m, cap)) : 0;
    const double workspace_delta = SK(m->shape, "ssm.state_size") > 0 ?
        qwen_workspace(m, ctx, cap) - qwen_workspace(m, ctx, fmin(8192, ctx)) : 0;
    const double later = (P->sessionsFit - 1) * stage_more_session_bytes(m, 0, m->L - 1, ctx, false, false);
    const bool draft = spec && !env_value(env, "DS4_QWEN4_NO_BATCH_DRAFT", v, sizeof(v)) &&
        !(env_value(env, "DS4_QWEN4_MTP_GPU_ARGMAX", v, sizeof(v)) && !strcmp(v, "0"));
    const qwen_output_head head = qwen_q8_head(jv_get(row->gguf, "qwenDraftHead"));
    qwen_draft_memory base_shortlist = {0}, full = {0};
    char shortlist_path[PATH_MAX] = "";
    bool q4 = false;
    if (draft && head.cols) {
        const bool vocab_set = env_value(env, "DS4_DRAFT_VOCAB", shortlist_path, sizeof(shortlist_path));
        const bool subset = !vocab_set || (shortlist_path[0] && strcmp(shortlist_path, "0"));
        const bool base = !vocab_set || !strcmp(shortlist_path, "base");
        q4 = subset && !(env_value(env, "DS4_DRAFT_VOCAB_Q4", v, sizeof(v)) && !strcmp(v, "0"));
        if (base) {
            base_shortlist = qwen_shortlist(head, head.base, head.base, q4);
            shortlist_path[0] = '\0';
        } else if (!subset && !env_value(env, "DS4_QWEN4_MTP_DRAFT_VOCAB", shortlist_path, sizeof(shortlist_path))) {
            shortlist_path[0] = '\0';
        }
        if (!env_value(env, "DS4_QWEN4_MTP_Q8_DRAFT_HEAD", v, sizeof(v)))
            full = qwen_shortlist(head, head.vocab, 0, true);
    }

    for (int i = 0; i < (tensor ? P->nper : 1); i++) {
        pper *e = &P->per[i];
        const int idx = node_index(w, e->id);
        if (idx < 0) continue;
        const pnode *n = &w->nodes[idx];
        const double ceiling = machine_ceiling(n);
        const double room = n->workingSet > 0 ? fmin(ceiling, n->workingSet) : ceiling;
        const double need = e->cost + later + workspace_delta + arena + frontier;
        if (room <= 0 || need > room) continue;
        e->cost += arena + frontier;
        qwen_draft_memory shortlist = base_shortlist;
        if (shortlist_path[0]) {
            if (!n->self) {
                issue_add(&P->issues, "info", "The draft vocabulary size is unknown on the other machine. "
                          "That machine checks whether its draft head fits when it runs.", false, false, false);
                continue;
            }
            shortlist = qwen_file_shortlist(head, shortlist_path, w->hooks ? w->hooks->launch_cwd : NULL, q4);
        }
        if (shortlist.peak > 0 && need + shortlist.peak <= room) e->cost += shortlist.resident;
        else if (full.peak > 0 && need + full.peak <= room) e->cost += full.resident;
    }
}

static void plan_sessions_fit(pw *w, const prow *preview, double ctxRun, pplan *P) {
    prow selb;
    const prow *sel = selected_row(w, &selb);
    const prow *row = preview ? preview : sel;
    P->sessionsAsked = P->sessionsFit = plan_sessions(w, row);
    if (!row) return;
    if (P->streamed && (P->blocks < 1 || P->bytes <= 0)) {
        stream_plan_refuse(P, "This model file is missing the size details needed for SSD streaming.");
        return;
    }
    if (P->blocks < 1 || !P->nper) return;
    const double ctx = preview && (!sel || strcmp(preview->id, sel->id)) ? row_context(preview)
                       : ctxRun ? ctxRun : row_context(row);
    smodel *m = calloc(1, sizeof(*m));
    if (!m) {
        if (P->streamed) stream_plan_refuse(P, "Could not size the selected files for SSD streaming.");
        return;
    }
    stage_model(m, P->bytes, P->blocks, row->gguf);
    stage_companions(m, w, row, P->streamed);
    const bool pipeline = !strcmp(P->mode, "pipeline");
    const bool streamed = P->streamed;
    if (pipeline) stage_pipeline_companions(m, row, streamed);
    P->sessionsByMode = pipeline && P->sessionsFit > 1 && !stage_has_overhead(m) && m->ck != CACHE_QWEN;
    if (P->sessionsByMode) P->sessionsFit = 1;
    if (streamed && stream_uses_sessions(m)) {
        plan_streamed_sessions(w, row, P, m, ctx);
        free(m);
        return;
    }
    const bool tensor = !strcmp(P->mode, "tensor");
    m->hy.tensor = tensor && P->nper >= 2;
    const int lead = tensor ? (preview ? plan_leader_at(w, row, ctx, streamed) : leader_node(w)) : -1;
    for (int i = 0; i < P->nper; i++) {
        pper *e = &P->per[i];
        const int idx = node_index(w, e->id);
        const pnode *n = idx >= 0 ? &w->nodes[idx] : NULL;
        const double ceiling = n ? machine_ceiling(n) : 0;
        int from = 0, to = P->blocks - 1;
        const bool helper = !strcmp(P->mode, "helper") && e->stage >= 2;
        if ((pipeline || helper) && e->has_layers) slice_range(e->layers, P->blocks, &from, &to);
        const bool worker = tensor && idx != lead && m->hyExperts;
        const double each = m->measured && m->hy4 && ctx > 0
            ? hy4_more_session_bytes(m, from, to, ctx, !helper,
                                     !streamed && !helper, worker)
            : (tensor && m->measured && m->ergo && ctx > 0 && idx >= 0
                ? ergo_tensor_more_session_bytes(row, m, ctx, P->nper, &P->tensor, idx, lead)
                : (tensor && idx != lead && !streamed && m->measured && m->v41 && m->v41Dfly
                    ? stage_more_session_bytes(m, from, to, ctx, false, false) + ds41_spec_session_bytes(m, false)
                    : stage_more_session_bytes(m, from, to, ctx, pipeline, helper)
                      + stage_session_extra_bytes(m, ctx, tensor ? P->nper : 0, !pipeline && !helper && !streamed, false)));
        e->extraSessions = P->sessionsAsked > 1 && each > 0 ? (P->sessionsAsked - 1) * each : 0;
        if (e->table > 0) {
            const double all = e->cost + e->extraSessions;
            if (!n || !round_table_fits(n, all)) {
                e->cost -= e->table;
                e->table = 0;
            }
        }
        if (P->sessionsAsked < 2 || !(e->cost > 0) || !(ceiling > 0) || !(each > 0)) continue;
        if (e->cost > ceiling) {
            P->sessionsFit = 1;
            continue;
        }
        const double k = 1 + floor((ceiling - e->cost) / each);
        if (k < P->sessionsFit) P->sessionsFit = k < 1 ? 1 : (int)k;
    }
    plan_v41_fit(w, m, ctx, streamed, P);
    plan_qwen_batch_room(w, row, m, ctx, streamed, P);
    free(m);
}

enum { V41_ENGRAM_ROW_BYTES = 264 };

static double machine_table_bytes(const prow *row, const pper *e, bool pipeline) {
    const double diskOnly = Z(M(jv_get(row->gguf, "diskOnlyBytes")));
    if (strcmp(row_arch(row), "deepseek41") != 0) return diskOnly;
    const jv *rows = SA(jv_get(row->gguf, "shape"), "engram.rows");
    if (jv_len(rows) != 2) return diskOnly;
    int from = 0, to = INT_MAX;
    if (pipeline && e && e->has_layers && sscanf(e->layers, "%d:%d", &from, &to) < 2) to = INT_MAX;
    double bytes = 0;
    if (from <= 1 && 1 <= to) bytes += SAT(rows, 0) * V41_ENGRAM_ROW_BYTES;
    if (from <= 14 && 14 <= to) bytes += SAT(rows, 1) * V41_ENGRAM_ROW_BYTES;
    return bytes;
}

static void plan_ngram_tables(pw *w, const prow *preview, pplan *P) {
    prow selb;
    const prow *row = preview ? preview : selected_row(w, &selb);
    if (!row || strcmp(row_ngram_tables(w, row), "ram") != 0) return;
    const double resident = row_resident_bytes(row);
    if (!(Z(M(jv_get(row->gguf, "diskOnlyBytes"))) > 0) || !(resident > 0)) return;
    const bool pipeline = !strcmp(P->mode, "pipeline");
    const bool tensor = !strcmp(P->mode, "tensor");
    const bool v41 = strcmp(row_arch(row), "deepseek41") == 0;
    const jv *v41_rows = v41 ? SA(jv_get(row->gguf, "shape"), "engram.rows") : NULL;
    if (tensor && !P->streamed && P->nper >= 2) {
        const int lead_idx = P->tensor.nranks > 0 ? P->tensor.ranks[0] : -1;
        int lead_i = 0;
        double bases[MAXN] = {0}, budgets[MAXN] = {0}, rooms[MAXN] = {0};
        const pnode *nodes[MAXN] = {0};
        for (int i = 0; i < P->nper && i < MAXN; i++) {
            const pper *e = &P->per[i];
            const int idx = node_index(w, e->id);
            if (idx < 0 || !nlist_has(&P->nodes, idx)) continue;
            if (idx == lead_idx) lead_i = i;
            const pnode *n = &w->nodes[idx];
            nodes[i] = n;
            const bool has_guard = Z(n->ramCeiling) > 0 || Z(n->ceiling) > 0;
            bases[i] = (has_guard && e->cost > 0) ? fmax(0.0, e->cost - Z(e->table)) + Z(e->extraSessions)
                     : (e->weights > 0 ? e->weights : resident);
            budgets[i] = ngram_ram_budget(n);
            rooms[i] = budgets[i] > bases[i] ? budgets[i] - bases[i] : 0.0;
        }
        if (v41 && jv_len(v41_rows) == 2) {
            const double t0 = SAT(v41_rows, 0) * V41_ENGRAM_ROW_BYTES;
            const double t1 = SAT(v41_rows, 1) * V41_ENGRAM_ROW_BYTES;
            int valid = 0;
            bool fits = false;
            for (int a = 0; a < P->nper && a < MAXN; a++) {
                if (!nodes[a]) continue;
                valid++;
                if (rooms[a] >= t0 + t1) fits = true;
                for (int b = 0; b < P->nper && b < MAXN && !fits; b++) {
                    if (b == a || !nodes[b]) continue;
                    if (rooms[a] >= t0 && rooms[b] >= t1) fits = true;
                }
            }
            if (fits) return;
            if (valid >= 2 && nodes[lead_i]) {
                int other_i = -1;
                for (int i = 0; i < P->nper && i < MAXN; i++) {
                    if (i == lead_i || !nodes[i]) continue;
                    if (other_i < 0 || rooms[i] > rooms[other_i]) other_i = i;
                }
                if (other_i >= 0) {
                    const int order[2] = { lead_i, other_i };
                    const double share[2] = { t0, t1 };
                    for (int k = 0; k < 2; k++) {
                        const int i = order[k];
                        const pnode *n = nodes[i];
                        if (!(budgets[i] > 0) || bases[i] + share[k] <= budgets[i]) continue;
                        ptext t = { "" };
                        tx_catf(&t, "N-grams in RAM need %s on %s. It can hold %s.", FB(bases[i] + share[k]),
                                n->name[0] ? n->name : NODE_LABEL(w, n->id), FB(budgets[i]));
                        pissue *x = issue_add(&P->issues, "error", t.s, false, false, false);
                        if (x) x->ngrams = true;
                    }
                    return;
                }
            }
        }
    }
    for (int i = 0; i < P->nper; i++) {
        const pper *e = &P->per[i];
        const int idx = node_index(w, e->id);
        if (idx < 0 || !nlist_has(&P->nodes, idx)) continue;
        const pnode *n = &w->nodes[idx];
        const double tables = machine_table_bytes(row, e, pipeline);
        const double total = Z(n->memTotal);
        if (!(tables > 0) || !(total > 0)) continue;
        const bool has_guard = Z(n->ramCeiling) > 0 || Z(n->ceiling) > 0;
        const double base = (has_guard && e->cost > 0) ? fmax(0.0, e->cost - Z(e->table)) + Z(e->extraSessions)
                          : (e->weights > 0 ? e->weights : resident);
        const double need = base + tables, budget = ngram_ram_budget(n);
        if (need <= budget) continue;
        ptext t = { "" };
        tx_catf(&t, "N-grams in RAM need %s on %s. It can hold %s.", FB(need),
                n->name[0] ? n->name : NODE_LABEL(w, n->id), FB(budget));
        pissue *x = issue_add(&P->issues, "error", t.s, false, false, false);
        if (x) x->ngrams = true;
    }
}

static void ngram_refusal(const pplan *P, ptext *t) {
    for (int i = 0; i < P->issues.n && !t->s[0]; i++)
        if (P->issues.it[i].ngrams && !strcmp(P->issues.it[i].level, "error")) tx_cat(t, P->issues.it[i].text);
}

static void topo_plan(pw *w, const char *mode, const prow *preview, double ctxRun, pplan *P) {
    topo_plan_sized(w, mode, preview, ctxRun, P);
    plan_sessions_fit(w, preview, ctxRun, P);
    plan_ngram_tables(w, preview, P);
    if (P->streamed || issues_have(&P->issues, "error")) return;
    for (int i = 0; i < P->nper; i++) {
        const pper *p = &P->per[i];
        const int idx = node_index(w, p->id);
        if (idx < 0 || !nlist_has(&P->nodes, idx)) continue;
        const pnode *n = &w->nodes[idx];
        if (!(p->cost > 0) || isnan(n->guardFree)) continue;
        const double avail = n->guardFree + resident_model_bytes(w, p->id);
        if (p->cost > avail) {
            ptext t = { "" };
            tx_catf(&t, "This launch needs about %s on %s. It has %s available now.", FB(p->cost),
                    n->name[0] ? n->name : NODE_LABEL(w, n->id), FB(avail));
            issue_add(&P->issues, "warn", t.s, false, false, false);
        }
    }
}

static bool plan_fits(pw *w, const pplan *P) {
    if (P->bytes <= 0 || !P->nper) return false;
    if (!P->streamed && P->tensor.ok && P->tensor.has_short) return false;
    for (int i = 0; i < P->issues.n; i++) {
        const pissue *x = &P->issues.it[i];
        if (!strcmp(x->level, "error")) return false;
        if (!strcmp(x->level, "warn") && x->size) return false;
    }
    for (int i = 0; i < P->nper; i++) {
        const pper *e = &P->per[i];
        double room = e->room;
        if (!e->has_room) {
            const int idx = node_index(w, e->id);
            room = idx >= 0 && nlist_has(&P->nodes, idx) ? machine_ceiling(&w->nodes[idx]) : 0;
        }
        if (!(e->cost > 0) || (!P->streamed && e->has_room ? e->weights : e->cost) > room) return false;
    }
    return true;
}

static void plan_free(pplan *P) { issues_free(&P->issues); }

static void worker_endpoint(const pw *w, const pnode *leader, const pnode *n,
                            char *host, size_t cap, int *port) {
    const char *addr = peer_address(w, n->id);
    if (addr) {
        scpy(host, cap, addr);
        *port = n->port;
        return;
    }
    if (n->self) {
        const jv *near = NULL, *far = NULL;
        double speed = NAN;
        const char *ip = NULL;
        if (leader && !leader->self && pair_link_info(w, n->id, leader->id, &near, &far, &speed))
            ip = jv_str(jv_get(near, "ipv4"));
        if (ip && ip[0]) scpy(host, cap, ip);
        else self_sender_host(w, host, cap);
        *port = n->port ? n->port : self_sender_port(w);
        return;
    }
    scpy(host, cap, n->host);
    *port = n->port;
}

static bool placement_body(pw *w, jb *b) {
    ptext lr;
    leader_refusal(w, &lr);
    if (lr.s[0]) return false;
    prow launchRow;
    if (explicit_stream_refusal(w, selected_row(w, &launchRow))) return false;
    const bool streams = run_streams(w);
    if (!strcmp(w->c.placement, "helper")) {
        const nlist nodes = plan_nodes(w);
        prow hb;
        const prow *hsel = selected_row(w, &hb);
        const int hlead = leader_node(w);
        if (nodes.n < 2 || nodes.n > 8 || !hsel || hlead < 0) return false;
        phelper hs;
        ptext why = { "" };
        if (!helpers_plan_size(w, hsel, &nodes, hlead, (int)row_blocks(hsel), row_resident_bytes(hsel),
                               w->c.ctxRun ? w->c.ctxRun : row_context(hsel), streams, &hs, &why) ||
            hs.count < 1)
            return false;
        jb_printf(b, "\"ssdStreaming\":%s,\"workers\":[", streams ? "true" : "false");
        for (int hi = 0; hi < hs.count; hi++) {
            const pnode *H = &w->nodes[hs.nodes[hi]];
            char whost[256];
            int wport = 0;
            worker_endpoint(w, &w->nodes[hlead], H, whost, sizeof(whost), &wport);
            int lport = 9920;
            for (int pj = 0; pj < hi; pj++) {
                char phost[256];
                int pport = 0;
                worker_endpoint(w, &w->nodes[hlead], &w->nodes[hs.nodes[pj]], phost, sizeof(phost), &pport);
                if (strcmp(phost, whost) == 0) lport = 9920 + hi;
            }
            if (hi) jb_putc(b, ',');
            jb_puts(b, "{\"host\":");
            jb_str(b, whost);
            if (wport) jb_printf(b, ",\"port\":%d", wport);
            jb_puts(b, ",\"node\":");
            jb_str(b, H->id);
            jb_puts(b, ",\"modelId\":");
            jb_str(b, w->c.selected[0] ? w->c.selected : NULL);
            jb_printf(b, ",\"role\":\"helper\",\"listen\":\"0.0.0.0 %d\",\"layers\":\"%d:%d\"}",
                      lport, hs.start[hi], hs.end[hi]);
        }
        jb_putc(b, ']');
        return true;
    }
    if (!strcmp(w->c.placement, "single")) { jb_printf(b, "\"ssdStreaming\":%s", streams ? "true" : "false"); return true; }
    const nlist nodes = plan_nodes(w);
    if (nodes.n < 2) { jb_printf(b, "\"ssdStreaming\":%s", streams ? "true" : "false"); return true; }
    const int lead = leader_node(w);
    int leadPos = 0;
    for (int i = 0; i < nodes.n; i++) if (nodes.idx[i] == lead) { leadPos = i; break; }
    const bool tensor = !strcmp(w->c.placement, "tensor");
    pslices plan = { 0 };
    prow rb;
    const prow *sel = selected_row(w, &rb);
    if (tensor && hy4_per_row_experts(sel)) return false;
    if (!tensor) {
        plan = slice_plan(w, &nodes, (int)row_blocks(sel), 0, lead >= 0 ? w->nodes[lead].id : NULL,
                          sel, w->c.ctxRun, streams);
    }
    if (!tensor && (!plan.ok || (streams && !plan.fits))) return false;
    jb workers = { 0 };
    jb_putc(&workers, '[');
    int nw = 0;
    int tp_workers[MAXN], ntp_workers = 0;
    if (tensor) tp_worker_order(w, &nodes, lead, tp_workers, &ntp_workers);
    const int loop_n = tensor ? ntp_workers : nodes.n;
    for (int i = 0; i < loop_n; i++) {
        if (!tensor && i == leadPos) continue;
        const pnode *n = &w->nodes[tensor ? tp_workers[i] : nodes.idx[i]];
        char whost[256];
        int wport = 0;
        worker_endpoint(w, lead >= 0 ? &w->nodes[lead] : NULL, n, whost, sizeof(whost), &wport);
        if (nw++) jb_putc(&workers, ',');
        jb_puts(&workers, "{\"host\":");
        jb_str(&workers, whost);
        if (wport) jb_printf(&workers, ",\"port\":%d", wport);
        jb_puts(&workers, ",\"node\":");
        jb_str(&workers, n->id);
        jb_puts(&workers, ",\"modelId\":");
        jb_str(&workers, w->c.selected[0] ? w->c.selected : NULL);
        if (tensor) jb_puts(&workers, ",\"role\":\"worker\",\"tensorParallel\":true,\"transport\":\"auto\"}");
        else {
            jb_printf(&workers, ",\"role\":\"worker\",\"listen\":\"0.0.0.0 %d\"", 9912 + i);
            if (plan.s[i][0]) { jb_puts(&workers, ",\"layers\":"); jb_str(&workers, plan.s[i]); }
            jb_putc(&workers, '}');
        }
    }
    jb_putc(&workers, ']');
    if (tensor) {
        jb_printf(b, "\"role\":\"coordinator\",\"coordinator\":\"\",\"listen\":\"0.0.0.0 9911\","
                     "\"tensorParallel\":true,\"transport\":\"auto\",\"tpWorkers\":%d,\"workers\":%s",
                  nodes.n, workers.p ? workers.p : "[]");
    } else {
        jb_puts(b, "\"role\":\"coordinator\"");
        if (plan.s[leadPos][0]) { jb_puts(b, ",\"layers\":"); jb_str(b, plan.s[leadPos]); }
        jb_printf(b, ",\"coordinator\":\"\",\"listen\":\"0.0.0.0 9911\",\"workers\":%s", workers.p ? workers.p : "[]");
    }
    jb_printf(b, ",\"ssdStreaming\":%s", streams ? "true" : "false");
    jb_free(&workers);
    return true;
}

static bool failover_try(pw *w, const pchoice *saved, const int *members, int nm, int next,
                         const char *try_mode, bool pin_leader, pplan **out_plan, jb *out_body,
                         int *out_by, psender *out_sender, const pissue **out_held) {
    *out_plan = NULL;
    *out_held = NULL;
    *out_by = next;
    if (out_sender) memset(out_sender, 0, sizeof(*out_sender));
    memset(out_body, 0, sizeof(*out_body));
    w->c = *saved;
    w->c.blend[0] = '\0';
    w->c.members_all = false;
    w->c.nmembers = nm;
    for (int k = 0; k < nm; k++) scpy(w->c.members[k], ID_CAP, w->nodes[members[k]].id);
    scpy(w->c.node, ID_CAP, w->nodes[next].id);
    w->c.leaderPicked = pin_leader;
    scpy(w->c.placement, sizeof(w->c.placement), try_mode);
    pplan *P = calloc(1, sizeof(*P));
    if (!P) { w->c = *saved; return false; }
    w->failover_why = true;
    topo_plan(w, w->c.placement, NULL, saved->ctxRun, P);
    w->failover_why = false;
    const pissue *held = NULL;
    for (int k = 0; k < P->issues.n && !held; k++) {
        const pissue *x = &P->issues.it[k];
        if (!strcmp(x->level, "error") || (!strcmp(x->level, "warn") && x->size)) held = x;
    }
    const bool bodyOk = !held && placement_body(w, out_body);
    int by = leader_node(w);
    if (by < 0) by = next;
    if (bodyOk && out_sender) {
        w->failover_why = true;
        prow rb;
        *out_sender = weights_sender(w, selected_row(w, &rb), by);
        w->failover_why = false;
    }
    w->c = *saved;
    *out_plan = P;
    *out_held = held;
    *out_by = by;
    return !held && bodyOk;
}

static void failover_plan(pw *w, jb *b) {
    const nlist nodes = plan_nodes(w);
    if (nodes.n < 2 || !strcmp(w->c.placement, "single")) { jb_puts(b, "null"); return; }
    const int lead = leader_node(w);
    char mode[16];
    scpy(mode, sizeof(mode), w->c.placement);
    const pchoice saved = w->c;
    jb_putc(b, '[');
    for (int i = 0; i < nodes.n; i++) {
        const int lost = nodes.idx[i];
        int rest[MAXN], sorted[MAXN], nr = 0;
        bool leadStays = false;
        for (int k = 0; k < nodes.n; k++) {
            if (nodes.idx[k] == lost) continue;
            rest[nr++] = nodes.idx[k];
            if (nodes.idx[k] == lead) leadStays = true;
        }
        memcpy(sorted, rest, sizeof(int) * (size_t)nr);
        stable_sort(w, sorted, nr, cmp_memfree_desc, NULL);
        const int next = leadStays ? lead : sorted[0];
        const char *primary_mode = nr > 1 ? mode : "single";
        pplan *P = NULL;
        jb body = { 0 };
        int by = next;
        psender sender;
        memset(&sender, 0, sizeof(sender));
        const pissue *held = NULL;
        bool ok = failover_try(w, &saved, rest, nr, next, primary_mode, true, &P, &body, &by, &sender, &held);
        if (!ok && (!held || !held->admission) && nr > 1) {
            const char *fallbacks[4];
            bool pin[4];
            int nfb = 0;
            if (!strcmp(mode, "pipeline")) {
                fallbacks[nfb] = "pipeline"; pin[nfb++] = false;
                fallbacks[nfb] = "tensor"; pin[nfb++] = true;
            } else {
                fallbacks[nfb] = "pipeline"; pin[nfb++] = false;
                if (strcmp(mode, "tensor") != 0) {
                    fallbacks[nfb] = "tensor"; pin[nfb++] = true;
                }
            }
            for (int f = 0; f < nfb && !ok; f++) {
                pplan *altP = NULL;
                jb altBody = { 0 };
                int altBy = next;
                psender altSender;
                const pissue *altHeld = NULL;
                if (failover_try(w, &saved, rest, nr, next, fallbacks[f], pin[f],
                                 &altP, &altBody, &altBy, &altSender, &altHeld)) {
                    jb_free(&body);
                    if (P) { plan_free(P); free(P); }
                    P = altP; body = altBody; by = altBy; sender = altSender; held = NULL;
                    ok = true;
                } else {
                    jb_free(&altBody);
                    if (altP) { plan_free(altP); free(altP); }
                }
            }
            for (int sub = nr - 1; sub >= 1 && !ok; sub--) {
                const char *sub_mode = sub == 1 ? "single" : "pipeline";
                pplan *altP = NULL;
                jb altBody = { 0 };
                int altBy = sorted[0];
                psender altSender;
                const pissue *altHeld = NULL;
                if (failover_try(w, &saved, sorted, sub, sorted[0], sub_mode, sub == 1,
                                 &altP, &altBody, &altBy, &altSender, &altHeld)) {
                    jb_free(&body);
                    if (P) { plan_free(P); free(P); }
                    P = altP; body = altBody; by = altBy; sender = altSender; held = NULL;
                    ok = true;
                } else {
                    jb_free(&altBody);
                    if (altP) { plan_free(altP); free(altP); }
                }
            }
        }
        if (i) jb_putc(b, ',');
        jb_puts(b, "{\"lost\":");
        jb_str(b, w->nodes[lost].id);
        if (!ok) {
            jb_puts(b, ",\"why\":");
            jb_str(b, held ? held->text : "The machines that are left cannot hold it.");
        } else {
            const pnode *B = &w->nodes[by];
            char host[256];
            if (B->self) self_host(w, host, sizeof(host));
            else scpy(host, sizeof(host), peer_address(w, B->id) ? peer_address(w, B->id) : B->host);
            jb_puts(b, ",\"node\":");
            jb_str(b, B->id);
            jb_puts(b, ",\"host\":");
            jb_str(b, host);
            const int port = B->self ? (w->hooks && w->hooks->self_port ? w->hooks->self_port : DS4_DEFAULT_PORT) : B->port;
            if (port) jb_printf(b, ",\"port\":%d", port);
            if (sender.ok && strcmp(sender.id, B->id) != 0) {
                const char *vh = peer_address(w, sender.id);
                jb_puts(b, ",\"viaNode\":");
                jb_str(b, sender.id);
                jb_puts(b, ",\"viaHost\":");
                jb_str(b, vh && vh[0] ? vh : sender.host);
                if (sender.port) jb_printf(b, ",\"viaPort\":%d", sender.port);
            }
            jb_puts(b, ",\"body\":{\"modelId\":");
            jb_str(b, saved.selected[0] ? saved.selected : NULL);
            if (saved.ctxRun) jb_printf(b, ",\"ctx\":\"%.0f\"", saved.ctxRun);
            if (body.p && body.p[0]) { jb_putc(b, ','); jb_puts(b, body.p); }
            if (P && P->streamed && P->sessionsAsked > 0) jb_printf(b, ",\"batchedSessions\":%d", P->sessionsAsked);
            if (P && P->sessionsFit < P->sessionsAsked) jb_printf(b, ",\"sessionsFit\":%d", P->sessionsFit);
            jb_putc(b, '}');
        }
        jb_putc(b, '}');
        jb_free(&body);
        if (P) { plan_free(P); free(P); }
        w->c = saved;
    }
    jb_putc(b, ']');
    w->c = saved;
}

static bool bench_same(const pw *w, const jv *r, const int *set, int n) {
    const jv *ms = jv_get(r, "machines");
    if (!jv_is_arr(ms) || jv_len(ms) != n) return false;
    for (int i = 0; i < n; i++) {
        bool any = false;
        for (int k = 0; k < jv_len(ms) && !any; k++)
            any = blend_machine_match(w, &w->nodes[set[i]], jv_str(jv_at(ms, k)));
        if (!any) return false;
    }
    return true;
}

typedef struct { double target[64], sum[64]; int n[64], count; } bdecode;

static void bench_decode(const jv *r, bdecode *d) {
    memset(d, 0, sizeof(*d));
    const jv *perf = jv_get(r, "performance");
    for (int i = 0; i < jv_len(perf); i++) {
        const jv *row = jv_at(perf, i);
        const double tps = M(jv_get(row, "tokensPerSecond"));
        if (!(tps > 0)) continue;
        const double target = M(jv_get(row, "target"));
        int at = -1;
        for (int k = 0; k < d->count; k++) if (d->target[k] == target || (isnan(target) && isnan(d->target[k]))) at = k;
        if (at < 0) { if (d->count >= 64) continue; at = d->count++; d->target[at] = target; }
        d->sum[at] += tps;
        d->n[at]++;
    }
}

bool planner_decode_faster(const jv *record, const jv *than) {
    bdecode a, b;
    bench_decode(than, &a);
    bench_decode(record, &b);
    double ma = 0, mb = 0;
    int common = 0;
    for (int i = 0; i < a.count; i++)
        for (int k = 0; k < b.count; k++)
            if (a.target[i] == b.target[k]) {
                ma += a.sum[i] / a.n[i];
                mb += b.sum[k] / b.n[k];
                common++;
            }
    if (!common) return false;
    return mb / common > ma / common;
}

bool planner_bench_one_at_a_time(const jv *record) {
    if (jv_truthy(jv_get(record, "atOnce"))) return false;
    const jv *perf = jv_get(record, "performance");
    for (int i = 0; i < jv_len(perf); i++)
        if (M(jv_get(jv_at(perf, i), "requests")) > 1.0) return false;
    return true;
}

static bool bench_tensor_faster(pw *w, const nlist *nodes, int singleOn) {
    const jv *single = NULL, *tensor = NULL;
    for (int i = 0; i < jv_len(w->bench); i++) {
        const jv *r = jv_at(w->bench, i);
        if (!jv_truthy(r) || strcmp(jv_s(jv_get(r, "status")), "done") != 0) continue;
        if (!planner_bench_one_at_a_time(r)) continue;
        if (strcmp(jv_s(jv_get(r, "modelId")), w->c.selected) != 0) continue;
        const char *strategy = jv_s(jv_get(r, "strategy"));
        if (!single && singleOn >= 0 && !strcmp(strategy, "single") && bench_same(w, r, &singleOn, 1)) single = r;
        if (!tensor && !strcmp(strategy, "tensor") && bench_same(w, r, nodes->idx, nodes->n)) tensor = r;
    }
    return single && tensor && planner_decode_faster(tensor, single);
}
static const jv *latest_bench_of(pw *w, const char *strategy, const int *set, int n) {
    for (int i = 0; i < jv_len(w->bench); i++) {
        const jv *r = jv_at(w->bench, i);
        if (!jv_truthy(r) || strcmp(jv_s(jv_get(r, "status")), "done") != 0) continue;
        if (!planner_bench_one_at_a_time(r)) continue;
        if (strcmp(jv_s(jv_get(r, "modelId")), w->c.selected) != 0) continue;
        if (strcmp(jv_s(jv_get(r, "strategy")), strategy) != 0) continue;
        if (!bench_same(w, r, set, n)) continue;
        return r;
    }
    return NULL;
}

static void bench_prefill_decode(const jv *r, bdecode *d) {
    memset(d, 0, sizeof(*d));
    const jv *perf = jv_get(r, "performance");
    for (int i = 0; i < jv_len(perf); i++) {
        const jv *row = jv_at(perf, i);
        const double pps = M(jv_get(row, "prefillTokensPerSecond"));
        if (!(pps > 0)) continue;
        const double target = M(jv_get(row, "target"));
        int at = -1;
        for (int k = 0; k < d->count; k++) if (d->target[k] == target || (isnan(target) && isnan(d->target[k]))) at = k;
        if (at < 0) { if (d->count >= 64) continue; at = d->count++; d->target[at] = target; }
        d->sum[at] += pps;
        d->n[at]++;
    }
}

static double prefill_mean(const jv *r) {
    bdecode d;
    bench_prefill_decode(r, &d);
    double sum = 0;
    int n = 0;
    for (int i = 0; i < d.count; i++) { sum += d.sum[i] / d.n[i]; n++; }
    return n ? sum / n : 0;
}

static bool prefill_pair(const jv *a, const jv *b, double *ra, double *rb) {
    bdecode x, y;
    bench_prefill_decode(a, &x);
    bench_prefill_decode(b, &y);
    if (!x.count || !y.count) return false;
    double sa = 0, sb = 0;
    int common = 0;
    for (int i = 0; i < x.count; i++)
        for (int k = 0; k < y.count; k++)
            if (x.target[i] == y.target[k]) {
                sa += x.sum[i] / x.n[i];
                sb += y.sum[k] / y.n[k];
                common++;
            }
    if (common) { *ra = sa / common; *rb = sb / common; return *ra > 0 && *rb > 0; }
    *ra = prefill_mean(a);
    *rb = prefill_mean(b);
    return *ra > 0 && *rb > 0;
}

static bool helper_bench_times(const jv *r, double *helper_ms, int *helper_layers, double *leader_ms,
                               int *leader_layers) {
    const jv *perf = jv_get(r, "performance");
    double hs = 0, ls = 0;
    int n = 0;
    for (int i = 0; i < jv_len(perf); i++) {
        const jv *h = jv_get(jv_at(perf, i), "helper");
        const double hm = M(jv_get(h, "helperMsPerChunk")), lm = M(jv_get(h, "leaderMsPerChunk"));
        const double hl = M(jv_get(h, "helperLayers")), ll = M(jv_get(h, "leaderLayers"));
        if (!(hm > 0 && lm > 0 && hl >= 1 && ll >= 1)) continue;
        hs += hm;
        ls += lm;
        *helper_layers = (int)hl;
        *leader_layers = (int)ll;
        n++;
    }
    if (!n) return false;
    *helper_ms = hs / n;
    *leader_ms = ls / n;
    return true;
}

static bool helper_size(pw *w, const prow *row, int lead, int helper, int blocks, double bytes, double ctx,
                        bool streamed, phelper *out, ptext *why) {
    memset(out, 0, sizeof(*out));
    out->k = -1;
    out->kStar = -1;
    out->source = "half";
    out->lead = lead;
    out->helper = helper;
    why->s[0] = '\0';
    if (!row || lead < 0 || helper < 0) return false;
    const char *arch = row_arch(row);
    if (strcmp(arch, "qwen4exp") != 0 && strcmp(arch, "glm5-next") != 0 && strcmp(arch, "muse-spark") != 0
        && strcmp(arch, "deepseek41") != 0 && strcmp(arch, "hy_v4_flash") != 0 && strcmp(arch, "ergo") != 0
        && strcmp(arch, "mistral5") != 0) {
        tx_cat(why, "Co-Prefill works only with DeepSeek V4.1 Flash, Qwen3.8, GLM-5.3 Flash, Muse Spark, HY4-Flash, Amazon Ergo and Mistral 5.");
        return false;
    }
    if (blocks < 2) {
        tx_catf(why, "Co-Prefill needs a model of more than one layer. This model has %d.", blocks);
        return false;
    }
    const pnode *L = &w->nodes[lead], *H = &w->nodes[helper];
    const double graph = plan_session_bytes(w, row, bytes, ctx, 0, true, streamed);
    const double buffers = graph + plan_companion_bytes(w, row, bytes, false, streamed);
    const hy4_stream_cfg hy4Stream = hy4_stream_config(w, row, ctx, streamed);
    const double leadRoom = fmax(0, machine_ceiling(L) - buffers);
    out->room = leadRoom;
    const bool hy4Arch = !strcmp(arch, "hy_v4_flash");
    const bool streamSessions = streamed && row_uses_stream_sessions(row);
    const bool streamLegacy = streamed && !streamSessions;
    const double leadNeed = streamLegacy
        ? stream_need(row, L, 0, blocks - 1, bytes, true, buffers, graph, hy4Stream)
        : bytes + buffers;
    if ((!streamed || streamLegacy) && machine_ceiling(L) > 0 && leadNeed > machine_ceiling(L)) {
        if (streamed) return false;
        ptext cap;
        wired_cap_tail(L, leadRoom, &cap);
        tx_catf(why, "Co-Prefill needs the whole model on %s: %s. %s can hold %s%s", where_word(L), FB(bytes),
                Where_word(L), FB(leadRoom), cap.s[0] ? cap.s : ".");
        return false;
    }
    const bool v41 = !strcmp(arch, "deepseek41");
    const int span = v41 ? V41_ENCODER_LAYERS : blocks;
    const double upperExtra = v41 ? V41_UPPER_EXTRA_LAYERS : 0;
    int usable[64], nu = 0;
    const famrule *rule = family_rule(row_arch(row));
    if (v41) {
        for (int k = 2; k <= span && k < blocks && nu < 64; k++) usable[nu++] = k;
    } else if (rule && rule->ncuts) {
        for (int i = 0; i < rule->ncuts && nu < 64; i++)
            if (rule->cuts[i] > 0 && rule->cuts[i] < blocks) usable[nu++] = rule->cuts[i];
    } else {
        for (int k = 1; k < blocks && nu < 64; k++) usable[nu++] = k;
    }
    if (!nu) {
        tx_catf(why, "Co-Prefill can't split this model's %d layers.", blocks);
        return false;
    }
    const int pair[2] = { lead, helper };
    const jv *hb = latest_bench_of(w, "helper", pair, 2);
    double hms = 0, lms = 0;
    int hlayers = 0, llayers = 0;
    if (hb && helper_bench_times(hb, &hms, &hlayers, &lms, &llayers)) {
        bool swapped = false;
        if (blend_machine_match(w, &w->nodes[helper], jv_str(jv_get(hb, "leader")))) {
            const double ms = hms;
            const int layers = hlayers;
            hms = lms;
            hlayers = llayers;
            lms = ms;
            llayers = layers;
            swapped = true;
        }
        out->source = "helperBenchmark";
        out->helperMs = hms;
        out->leaderMs = lms;
        out->helperLayers = hlayers;
        out->leaderLayers = llayers;
        const int lowerLayers = swapped ? llayers : hlayers;
        const double lowerUnits = fmin(lowerLayers, span), upperUnits = span - lowerUnits + upperExtra;
        const bool helperLower = !swapped;
        const double th = hms / (helperLower ? lowerUnits : upperUnits);
        const double tl = lms / (helperLower ? upperUnits : lowerUnits);
        out->kStarD = (span + upperExtra) * tl / (tl + th);
        out->measured = true;
    } else {
        const jv *lr = latest_bench_of(w, "single", &lead, 1);
        const jv *hr = latest_bench_of(w, "single", &helper, 1);
        double rl, rh;
        if (lr && hr && prefill_pair(lr, hr, &rl, &rh)) {
            out->source = "singleBenchmark";
            out->kStarD = (span + upperExtra) * rh / (rl + rh);
            out->leaderRate = rl;
            out->helperRate = rh;
            out->measured = true;
        }
    }
    const bool known = machine_ceiling(H) > 0;
    if (!out->measured && !known) {
        tx_catf(why, "Waiting for %s to report its available memory before planning Co-Prefill.", mac_word(H));
        return false;
    }
    int snapped = -1;
    if (out->measured && out->kStarD > 0) {
        double best = INFINITY;
        for (int i = 0; i < nu; i++) {
            const double d = fabs(usable[i] - out->kStarD);
            if (d < best) { best = d; snapped = usable[i]; }
        }
        out->kStar = snapped;
    }
    int half = usable[0];
    for (int i = 0; i < nu; i++) if (usable[i] <= span / 2) half = usable[i];
    const int ceiling = out->measured ? snapped : half;
    smodel *model = calloc(1, sizeof(*model));
    if (!model) return false;
    stage_model(model, bytes, blocks, row->gguf);
    const bool helperStreams = streamed && !helper_refuses_streaming(row);
    stage_companions(model, w, row, helperStreams);
    stage_helper_companions(model, helperStreams);
    if (hy4Arch || (helperStreams && !stream_uses_sessions(model))) {
        for (int i = nu - 1; i >= 0; i--) {
            if (usable[i] > ceiling && i != 0) continue;
            out->k = usable[i];
            out->weights = stage_weights(model, 0, out->k - 1, false, false);
            const double fixed = stage_fixed_bytes(model, 0, out->k - 1, ctx, false);
            out->need = helperStreams ? stream_need(row, H, 0, out->k - 1, out->weights, false, fixed, graph, hy4Stream)
                                      : out->weights + fixed;
            if (!known || !bytes || out->need <= machine_ceiling(H)) {
                out->ok = true;
                free(model);
                return true;
            }
        }
        free(model);
        if (!helperStreams)
            tx_catf(why, "Co-Prefill needs %s on %s for even one layer. %s can hold %s.", FB(out->need),
                    where_word(H), Where_word(H), FB(machine_ceiling(H)));
        return false;
    }
    double need = 0, weights = 0;
    int chosen = -1;
    for (int i = nu - 1; chosen < 0 && i >= 0; i--) {
        if (usable[i] > ceiling) continue;
        if (helperStreams) {
            const streamcost c = stream_rank_cost(model, 0, usable[i] - 1, ctx, false, 0, false, false, true);
            const double native = c.familyFixed > 0 ? stream_family_room(H) : INFINITY;
            need = c.maxSlots < c.minSlots || c.familyFixed + c.first > native ? INFINITY : c.fixed + c.first;
            weights = c.weights;
        } else {
            weights = stage_weights(model, 0, usable[i] - 1, false, false);
            need = stage_cost(model, 0, usable[i] - 1, ctx, false, false);
        }
        if (helperStreams ? stream_metal_room(H) > 0 && need <= stream_metal_room(H)
                          : !known || need <= machine_ceiling(H)) chosen = usable[i];
    }
    free(model);
    if (chosen < 0) {
        out->k = usable[0];
        out->weights = weights;
        out->need = need;
        tx_catf(why, "Co-Prefill needs %s on %s for even one layer. %s can hold %s.", FB(out->need),
                where_word(H), Where_word(H), FB(machine_ceiling(H)));
        return false;
    }
    out->k = chosen;
    out->ok = true;
    out->weights = weights;
    out->need = need;
    out->count = 1;
    out->nodes[0] = helper;
    out->start[0] = 0;
    out->end[0] = chosen - 1;
    out->hweights[0] = weights;
    out->hneed[0] = need;
    out->hrate[0] = out->helperRate;
    return true;
}

static bool helpers_size_multi(pw *w, const prow *row, const nlist *nodes, int lead, int blocks, double bytes,
                               double ctx, bool streamed, phelper *out, ptext *why) {
    memset(out, 0, sizeof(*out));
    out->k = -1;
    out->kStar = -1;
    out->source = "even";
    out->lead = lead;
    out->helper = -1;
    why->s[0] = '\0';
    if (!row || !nodes || nodes->n < 3 || nodes->n > 8 || lead < 0) return false;
    const char *arch = row_arch(row);
    if (strcmp(arch, "qwen4exp") != 0 && strcmp(arch, "glm5-next") != 0 && strcmp(arch, "muse-spark") != 0
        && strcmp(arch, "deepseek41") != 0 && strcmp(arch, "hy_v4_flash") != 0 && strcmp(arch, "ergo") != 0
        && strcmp(arch, "mistral5") != 0) {
        tx_cat(why, "Co-Prefill works only with DeepSeek V4.1 Flash, Qwen3.8, GLM-5.3 Flash, Muse Spark, HY4-Flash, Amazon Ergo and Mistral 5.");
        return false;
    }
    if (blocks < nodes->n) {
        tx_catf(why, "Co-Prefill gives every machine at least one layer. This model has %d layers for %d machines.",
                blocks, nodes->n);
        return false;
    }
    const pnode *L = &w->nodes[lead];
    const double graph = plan_session_bytes(w, row, bytes, ctx, 0, true, streamed);
    const double buffers = graph + plan_companion_bytes(w, row, bytes, false, streamed);
    const hy4_stream_cfg hy4Stream = hy4_stream_config(w, row, ctx, streamed);
    const double leadRoom = fmax(0, machine_ceiling(L) - buffers);
    out->room = leadRoom;
    const bool hy4Arch = !strcmp(arch, "hy_v4_flash");
    const bool streamSessions = streamed && row_uses_stream_sessions(row);
    const bool streamLegacy = streamed && !streamSessions;
    const double leadNeed = streamLegacy
        ? stream_need(row, L, 0, blocks - 1, bytes, true, buffers, graph, hy4Stream)
        : bytes + buffers;
    if ((!streamed || streamLegacy) && machine_ceiling(L) > 0 && leadNeed > machine_ceiling(L)) {
        if (streamed) return false;
        ptext cap;
        wired_cap_tail(L, leadRoom, &cap);
        tx_catf(why, "Co-Prefill needs the whole model on %s: %s. %s can hold %s%s", where_word(L), FB(bytes),
                Where_word(L), FB(leadRoom), cap.s[0] ? cap.s : ".");
        return false;
    }
    int hnodes[MAXN], H = 0;
    for (int i = 0; i < nodes->n; i++)
        if (nodes->idx[i] != lead) hnodes[H++] = nodes->idx[i];
    if (H < 2) return false;
    for (int i = 1; i < H; i++) {
        const int cur = hnodes[i];
        const double cc = machine_ceiling(&w->nodes[cur]) > 0 ? machine_ceiling(&w->nodes[cur]) : 1e30;
        const int cg = w->nodes[cur].gpuCores > 0 ? w->nodes[cur].gpuCores : 1000;
        int j = i - 1;
        while (j >= 0) {
            const double pc = machine_ceiling(&w->nodes[hnodes[j]]) > 0 ? machine_ceiling(&w->nodes[hnodes[j]]) : 1e30;
            const int pg = w->nodes[hnodes[j]].gpuCores > 0 ? w->nodes[hnodes[j]].gpuCores : 1000;
            if (pc < cc || (pc == cc && pg <= cg)) break;
            hnodes[j + 1] = hnodes[j];
            j--;
        }
        hnodes[j + 1] = cur;
    }
    out->helper = hnodes[0];
    const bool v41 = !strcmp(arch, "deepseek41");
    const int span = v41 ? V41_ENCODER_LAYERS : blocks;
    const double upperExtra = v41 ? V41_UPPER_EXTRA_LAYERS : 0;
    int usable[64], nu = 0;
    const famrule *rule = family_rule(arch);
    if (v41) {
        const int v41_cuts[4] = { 2, 8, 14, 20 };
        for (int i = 0; i < 4; i++)
            if (v41_cuts[i] <= span && v41_cuts[i] < blocks) usable[nu++] = v41_cuts[i];
    } else if (rule && rule->ncuts) {
        for (int i = 0; i < rule->ncuts && nu < 64; i++)
            if (rule->cuts[i] > 0 && rule->cuts[i] < blocks) usable[nu++] = rule->cuts[i];
    } else {
        for (int k = 1; k < blocks && nu < 64; k++) usable[nu++] = k;
    }
    if (nu < H) {
        tx_catf(why, "Co-Prefill can't split this model's %d layers across %d machines.", blocks, nodes->n);
        return false;
    }
    double speed[MAXN] = { 0 }, leadSpeed = 0;
    bool allBench = true, allCores = w->nodes[lead].gpuCores > 0;
    const jv *lbench = latest_bench_of(w, "single", &lead, 1);
    for (int i = 0; i < H; i++) {
        if (w->nodes[hnodes[i]].gpuCores <= 0) allCores = false;
        const jv *hb = latest_bench_of(w, "single", &hnodes[i], 1);
        double rl = 0, rh = 0;
        if (!lbench || !hb || !prefill_pair(lbench, hb, &rl, &rh)) {
            allBench = false;
        } else {
            leadSpeed = rl;
            speed[i] = rh;
        }
    }
    if (allBench && leadSpeed > 0) {
        out->source = "singleBenchmark";
        out->leaderRate = leadSpeed;
        out->helperRate = speed[0];
        out->measured = true;
    } else if (allCores) {
        out->source = "cores";
        leadSpeed = (double)w->nodes[lead].gpuCores;
        for (int i = 0; i < H; i++) speed[i] = (double)w->nodes[hnodes[i]].gpuCores;
    } else {
        out->source = "even";
        leadSpeed = 1.0;
        for (int i = 0; i < H; i++) speed[i] = 1.0;
    }
    for (int i = 0; i < H; i++) {
        const pnode *Hi = &w->nodes[hnodes[i]];
        if (!out->measured && !(machine_ceiling(Hi) > 0)) {
            tx_catf(why, "Waiting for %s to report its available memory before planning Co-Prefill.", mac_word(Hi));
            return false;
        }
    }
    smodel *model = calloc(1, sizeof(*model));
    if (!model) return false;
    stage_model(model, bytes, blocks, row->gguf);
    const bool helperStreams = streamed && !helper_refuses_streaming(row);
    stage_companions(model, w, row, helperStreams);
    stage_helper_companions(model, helperStreams);
    int cur_start = 0, cur_ui = -1;
    for (int i = 0; i < H; i++) {
        const pnode *Hi = &w->nodes[hnodes[i]];
        const bool known = machine_ceiling(Hi) > 0;
        double remSpeed = leadSpeed;
        for (int j = i; j < H; j++) remSpeed += speed[j];
        const double remUnits = fmax(1.0, ((double)span + upperExtra) - (double)cur_start);
        const double wantEnd = fmin((double)span, (double)cur_start + remUnits * speed[i] / remSpeed);
        const int max_ui = nu - (H - i);
        int snap_ui = cur_ui + 1;
        double best = INFINITY;
        for (int ui = cur_ui + 1; ui <= max_ui; ui++) {
            const double d = fabs((double)usable[ui] - wantEnd);
            if (d < best) { best = d; snap_ui = ui; }
        }
        int chosen_ui = -1;
        double need = 0, weights = 0;
        for (int ui = snap_ui; chosen_ui < 0 && ui > cur_ui; ui--) {
            const int end = usable[ui] - 1;
            if (hy4Arch || (helperStreams && !stream_uses_sessions(model))) {
                weights = stage_weights(model, cur_start, end, false, false);
                const double fixed = stage_fixed_bytes(model, cur_start, end, ctx, false);
                need = helperStreams ? stream_need(row, Hi, cur_start, end, weights, false, fixed, graph, hy4Stream)
                                     : weights + fixed;
                if (!known || !bytes || need <= machine_ceiling(Hi)) chosen_ui = ui;
            } else if (helperStreams) {
                const streamcost c = stream_rank_cost(model, cur_start, end, ctx, false, 0, false, false, true);
                const double native = c.familyFixed > 0 ? stream_family_room(Hi) : INFINITY;
                need = c.maxSlots < c.minSlots || c.familyFixed + c.first > native ? INFINITY : c.fixed + c.first;
                weights = c.weights;
                if (stream_metal_room(Hi) > 0 && need <= stream_metal_room(Hi)) chosen_ui = ui;
            } else {
                weights = stage_weights(model, cur_start, end, false, false);
                need = stage_cost(model, cur_start, end, ctx, false, false);
                if (!known || need <= machine_ceiling(Hi)) chosen_ui = ui;
            }
        }
        if (chosen_ui < 0) {
            out->k = usable[cur_ui + 1];
            out->weights = weights;
            out->need = need;
            out->helper = hnodes[i];
            free(model);
            if (!helperStreams)
                tx_catf(why, "Co-Prefill needs %s on %s for even one slice. %s can hold %s.", FB(need),
                        where_word(Hi), Where_word(Hi), FB(machine_ceiling(Hi)));
            return false;
        }
        out->nodes[i] = hnodes[i];
        out->start[i] = cur_start;
        out->end[i] = usable[chosen_ui] - 1;
        out->hweights[i] = weights;
        out->hneed[i] = need;
        out->hrate[i] = out->measured ? speed[i] : 0;
        cur_start = usable[chosen_ui];
        cur_ui = chosen_ui;
    }
    free(model);
    out->count = H;
    out->k = cur_start;
    out->weights = out->hweights[0];
    out->need = out->hneed[0];
    out->ok = true;
    return true;
}

static bool helpers_plan_size(pw *w, const prow *row, const nlist *nodes, int lead, int blocks, double bytes,
                              double ctx, bool streamed, phelper *out, ptext *why) {
    if (!nodes || nodes->n < 2 || nodes->n > 8 || lead < 0) return false;
    if (nodes->n == 2) {
        int helper = -1;
        for (int i = 0; i < nodes->n; i++) if (nodes->idx[i] != lead) helper = nodes->idx[i];
        if (helper < 0) return false;
        if (!helper_size(w, row, lead, helper, blocks, bytes, ctx, streamed, out, why)) return false;
        if (out->count == 0 && out->k > 0) {
            out->count = 1;
            out->nodes[0] = helper;
            out->start[0] = 0;
            out->end[0] = out->k - 1;
            out->hweights[0] = out->weights;
            out->hneed[0] = out->need;
            out->hrate[0] = out->helperRate;
        }
        return true;
    }
    return helpers_size_multi(w, row, nodes, lead, blocks, bytes, ctx, streamed, out, why);
}

static bool bench_helper_faster(pw *w, const nlist *nodes, int singleOn) {
    if (nodes->n != 2 || singleOn < 0) return false;
    const jv *helper = latest_bench_of(w, "helper", nodes->idx, 2);
    const jv *single = latest_bench_of(w, "single", &singleOn, 1);
    double rh = 0, rs = 0;
    return helper && single && prefill_pair(helper, single, &rh, &rs) && rh > rs;
}

static bool preselect_strategy(pw *w, char *mode_out, size_t cap, char *leader_out, size_t lcap) {
    mode_out[0] = leader_out[0] = '\0';
    const nlist nodes = plan_nodes(w);
    prow rb;
    const prow *sel = selected_row(w, &rb);
    if (w->c.blend[0] || nodes.n < 2 || !sel || row_resident_bytes(sel) <= 0) return false;
    const pchoice saved = w->c;
    bool fits_single = false, fits_tensor = false, fits_pipeline = false;
    int singleOn = -1;
    static const char *modes[] = { "single", "tensor", "pipeline" };
    pplan *P = calloc(1, sizeof(*P));
    if (!P) return false;
    for (int m = 0; m < 3; m++) {
        scpy(w->c.placement, sizeof(w->c.placement), modes[m]);
        topo_plan(w, modes[m], NULL, saved.ctxRun, P);
        const bool fits = plan_fits(w, P);
        if (m == 0) { fits_single = fits; if (fits && P->nper) singleOn = node_index(w, P->per[0].id); }
        else if (m == 1) fits_tensor = fits;
        else fits_pipeline = fits;
        plan_free(P);
    }
    bool fits_helper = false;
    if (nodes.n == 2) {
        scpy(w->c.placement, sizeof(w->c.placement), "helper");
        topo_plan(w, "helper", NULL, saved.ctxRun, P);
        fits_helper = plan_fits(w, P);
        plan_free(P);
    }
    if (!fits_single) {
        scpy(w->c.placement, sizeof(w->c.placement), "single");
        const int lead = leader_node(w);
        int order[MAXN], no = 0;
        for (int i = 0; i < nodes.n; i++)
            if (nodes.idx[i] != lead && !leader_lacks_weights(w, sel, &w->nodes[nodes.idx[i]])) order[no++] = nodes.idx[i];
        for (int i = 1; i < no; i++) {
            const int x = order[i];
            int j = i - 1;
            while (j >= 0 && machine_ceiling(&w->nodes[order[j]]) < machine_ceiling(&w->nodes[x])) { order[j + 1] = order[j]; j--; }
            order[j + 1] = x;
        }
        for (int i = 0; i < no; i++) {
            scpy(w->c.node, ID_CAP, w->nodes[order[i]].id);
            w->c.leaderPicked = true;
            topo_plan(w, "single", NULL, saved.ctxRun, P);
            const bool fits = plan_fits(w, P);
            plan_free(P);
            if (fits) { fits_single = true; singleOn = order[i]; break; }
        }
    }
    bool fits_stream_pipeline = false;
    if (!fits_single && !fits_tensor && !fits_pipeline && saved.streamRun != 0
        && row_sliced_only(w, sel) && planner_pipeline_streams_offered(row_arch(sel))) {
        w->c = saved;
        scpy(w->c.placement, sizeof(w->c.placement), "pipeline");
        w->c.streamRun = 1;
        topo_plan(w, "pipeline", NULL, saved.ctxRun, P);
        fits_stream_pipeline = plan_fits(w, P);
        plan_free(P);
    }
    free(P);
    w->c = saved;
    const bool wifi = nodes_over_wifi(w, &nodes);
    const bool fast_tensor = !wifi && nodes_fast_for_tensor(w, &nodes);
    const char *mode = NULL;
    if (fits_single)
        mode = fits_tensor && fast_tensor && bench_tensor_faster(w, &nodes, singleOn) ? "tensor"
             : fits_helper && !wifi && bench_helper_faster(w, &nodes, singleOn) ? "helper" : "single";
    else if (fast_tensor && fits_tensor) mode = "tensor";
    else if (fits_pipeline) mode = "pipeline";
    else if (fits_tensor) mode = "tensor";
    else if (fits_stream_pipeline) mode = "pipeline";
    if (!mode) return false;
    scpy(mode_out, cap, mode);
    if (!strcmp(mode, "single") && singleOn >= 0 && singleOn != leader_node(w))
        scpy(leader_out, lcap, w->nodes[singleOn].id);
    return true;
}

static void write_node(jb *b, const pnode *n) {
    jb_puts(b, "{\"id\":");
    jb_str(b, n->id);
    jb_puts(b, ",\"name\":");
    jb_str(b, n->name);
    jb_puts(b, ",\"host\":");
    jb_str(b, n->host);
    if (!n->self) jb_printf(b, ",\"port\":%d", n->port);
    const struct { const char *k; double v; } f[] = {
        { "memFree", n->memFree }, { "gpu", n->gpu }, { "memTotal", n->memTotal },
        { "ceiling", n->ceiling }, { "guardFree", n->guardFree },
    };
    for (size_t i = 0; i < sizeof(f) / sizeof(*f); i++) { jb_printf(b, ",\"%s\":", f[i].k); jb_num(b, f[i].v); }
    jb_printf(b, ",\"self\":%s}", n->self ? "true" : "false");
}

static void write_plan(pw *w, const pplan *P, jb *b) {
    jb_puts(b, "{\"mode\":");
    jb_str(b, P->mode);
    jb_puts(b, ",\"nodes\":[");
    for (int i = 0; i < P->nodes.n; i++) {
        if (i) jb_putc(b, ',');
        write_node(b, &w->nodes[P->nodes.idx[i]]);
    }
    jb_puts(b, "],\"leftOut\":[");
    int k = 0;
    for (int i = 0; i < w->n; i++) {
        if (!P->leftOut[i]) continue;
        if (k++) jb_putc(b, ',');
        jb_str(b, w->nodes[i].id);
    }
    jb_puts(b, "],\"per\":[");
    for (int i = 0; i < P->nper; i++) {
        const pper *e = &P->per[i];
        if (i) jb_putc(b, ',');
        jb_puts(b, "{\"id\":");
        jb_str(b, e->id);
        jb_puts(b, ",\"layers\":");
        jb_str(b, e->has_layers ? e->layers : NULL);
        jb_printf(b, ",\"layerCount\":%d,\"stage\":%d,\"weights\":", e->layerCount, e->stage);
        jb_num(b, e->weights);
        jb_puts(b, ",\"cost\":");
        jb_num(b, e->cost);
        if (e->draftWeights > 0) {
            jb_puts(b, ",\"draftWeightsBytes\":");
            jb_num(b, e->draftWeights);
        }
        if (e->draftSession > 0) {
            jb_puts(b, ",\"draftSessionBytes\":");
            jb_num(b, e->draftSession);
        }
        jb_puts(b, ",\"over\":");
        jb_num(b, e->over);
        if (e->has_room) { jb_puts(b, ",\"room\":"); jb_num(b, e->room); }
        if (e->tail) jb_puts(b, ",\"tail\":true");
        if (e->has_experts) {
            jb_puts(b, ",\"experts\":");
            jb_num(b, e->experts);
            jb_puts(b, ",\"expertTotal\":");
            jb_num(b, e->expertTotal);
        }
        jb_putc(b, '}');
    }
    jb_puts(b, "],\"issues\":[");
    for (int i = 0; i < P->issues.n; i++) {
        const pissue *x = &P->issues.it[i];
        if (i) jb_putc(b, ',');
        jb_puts(b, "{\"level\":");
        jb_str(b, x->level);
        jb_puts(b, ",\"text\":");
        jb_str(b, x->text);
        if (x->size) jb_puts(b, ",\"size\":true");
        if (x->busy) jb_puts(b, ",\"busy\":true");
        if (x->split) jb_puts(b, ",\"split\":true");
        if (x->ngrams) jb_puts(b, ",\"ngrams\":true");
        jb_putc(b, '}');
    }
    jb_printf(b, "],\"blocks\":%d,\"bytes\":", P->blocks);
    jb_num(b, P->bytes);
    if (P->sessionsAsked > 1)
        jb_printf(b, ",\"sessions\":{\"asked\":%d,\"fit\":%d%s}", P->sessionsAsked, P->sessionsFit,
                  P->sessionsByMode ? ",\"byMode\":true" : "");
    jb_printf(b, ",\"ok\":%s,\"fits\":%s,\"model\":", P->ok ? "true" : "false", plan_fits(w, P) ? "true" : "false");
    jb_str(b, P->has_model ? P->model : NULL);
    jb_puts(b, ",\"tensor\":");
    const tsplit *t = &P->tensor;
    if (t->ok && (t->has_shares || t->has_short)) {
        jb_puts(b, "{\"ranks\":[");
        for (int i = 0; i < t->nranks; i++) { if (i) jb_putc(b, ','); jb_str(b, w->nodes[t->ranks[i]].id); }
        jb_puts(b, "]");
        if (t->has_shares) {
            jb_puts(b, ",\"shares\":[");
            for (int i = 0; i < t->nranks; i++) { if (i) jb_putc(b, ','); jb_num(b, t->shares[i]); }
            jb_puts(b, "]");
            if (t->has_prefill) {
                jb_puts(b, ",\"prefill\":[");
                for (int i = 0; i < t->nranks; i++) { if (i) jb_putc(b, ','); jb_num(b, t->prefill[i]); }
                jb_puts(b, "]");
            }
            jb_puts(b, ",\"total\":");
            jb_num(b, t->total);
        }
        if (t->has_short) {
            jb_puts(b, ",\"short\":{\"node\":");
            jb_str(b, t->shortNode >= 0 ? w->nodes[t->shortNode].id : NULL);
            jb_printf(b, ",\"every\":%s,\"needBytes\":", t->every ? "true" : "false");
            jb_num(b, t->needBytes);
            jb_puts(b, ",\"roomBytes\":");
            jb_num(b, t->roomBytes);
            jb_putc(b, '}');
        }
        jb_putc(b, '}');
    } else {
        jb_puts(b, "null");
    }
    jb_puts(b, ",\"helper\":");
    if (!P->helper.on) jb_puts(b, "null");
    else {
        jb_puts(b, "{\"k\":");
        jb_printf(b, "%d", P->helper.k);
        jb_puts(b, ",\"source\":");
        jb_str(b, P->helper.source ? P->helper.source : "half");
        if (P->helper.kStar > 0) jb_printf(b, ",\"snapped\":%d", P->helper.kStar);
        if (P->helper.leaderRate > 0) { jb_puts(b, ",\"leaderRate\":"); jb_num(b, P->helper.leaderRate); }
        if (P->helper.helperRate > 0) { jb_puts(b, ",\"helperRate\":"); jb_num(b, P->helper.helperRate); }
        if (P->helper.helperMs > 0) {
            jb_puts(b, ",\"helperMsPerChunk\":");
            jb_num(b, P->helper.helperMs);
            jb_puts(b, ",\"leaderMsPerChunk\":");
            jb_num(b, P->helper.leaderMs);
            jb_printf(b, ",\"helperLayers\":%d,\"leaderLayers\":%d", P->helper.helperLayers, P->helper.leaderLayers);
            if (P->helper.helperLayers > 0 && P->helper.leaderLayers > 0) {
                jb_puts(b, ",\"helperLayerMs\":");
                jb_num(b, P->helper.helperMs / P->helper.helperLayers);
                jb_puts(b, ",\"leaderLayerMs\":");
                jb_num(b, P->helper.leaderMs / P->helper.leaderLayers);
            }
        }
        if (P->helper.need > 0) { jb_puts(b, ",\"need\":"); jb_num(b, P->helper.need); }
        if (P->helper.room > 0) { jb_puts(b, ",\"room\":"); jb_num(b, P->helper.room); }
        jb_puts(b, ",\"leader\":");
        jb_str(b, P->helper.lead >= 0 ? w->nodes[P->helper.lead].id : NULL);
        jb_puts(b, ",\"helper\":");
        jb_str(b, P->helper.helper >= 0 ? w->nodes[P->helper.helper].id : NULL);
        if (P->helper.count > 1) {
            jb_puts(b, ",\"helpers\":[");
            for (int hi = 0; hi < P->helper.count; hi++) {
                if (hi) jb_putc(b, ',');
                jb_puts(b, "{\"node\":");
                jb_str(b, w->nodes[P->helper.nodes[hi]].id);
                jb_printf(b, ",\"start\":%d,\"end\":%d}", P->helper.start[hi], P->helper.end[hi]);
            }
            jb_putc(b, ']');
        }
        jb_putc(b, '}');
    }
    jb_putc(b, '}');
}

static void read_choice(const jv *req, pchoice *c) {
    memset(c, 0, sizeof(*c));
    scpy(c->selected, sizeof(c->selected), jv_str(jv_get(req, "model")));
    scpy(c->blend, sizeof(c->blend), jv_str(jv_get(req, "blend")));
    const char *pl = jv_str(jv_get(req, "placement"));
    scpy(c->placement, sizeof(c->placement),
         pl && (!strcmp(pl, "pipeline") || !strcmp(pl, "tensor") || !strcmp(pl, "helper")) ? pl : "single");
    const jv *members = jv_get(req, "members");
    c->members_all = !jv_is_arr(members);
    for (int i = 0; i < jv_len(members) && c->nmembers < MAXN; i++) {
        const char *id = jv_str(jv_at(members, i));
        if (id) scpy(c->members[c->nmembers++], ID_CAP, id);
    }
    scpy(c->node, sizeof(c->node), jv_str(jv_get(req, "node")));
    c->leaderPicked = jv_is_true(jv_get(req, "leaderPicked"));
    const jv *sr = jv_get(req, "streamRun");
    c->streamRun = jv_is_true(sr) ? 1 : jv_is_false(sr) ? 0 : -1;
    c->ctxRun = Z(M(jv_get(req, "ctx")));
    c->sessionsRun = (int)Z(M(jv_get(req, "sessions")));
    const char *ng = jv_str(jv_get(req, "ngramTables"));
    scpy(c->ngramsRun, sizeof(c->ngramsRun), ng && (!strcmp(ng, "ram") || !strcmp(ng, "ssd")) ? ng : "");
}

char *planner_stage_bytes(const jv *req) {
    const char *arch = gguf_arch_family(jv_s(jv_get(req, "arch")));
    const jv *sh = jv_get(req, "shape");
    jb b = { 0 };
    const jv *points = jv_get(req, "points");
    v41_shape s41;
    muse_shape mu;
    hy4_shape hy;
    ergo_shape eg;
    mistral5_shape m5;
    const bool v41 = !strcmp(arch, "deepseek41") && v41_shape_read(&s41, sh);
    const bool muse = !strcmp(arch, "muse-spark") && muse_shape_read(&mu, sh);
    const bool hy4 = !strcmp(arch, "hy_v4_flash") && hy4_shape_read(&hy, sh);
    const bool ergo = !strcmp(arch, "ergo") && ergo_shape_read(&eg, sh);
    const bool mistral5 = !strcmp(arch, "mistral5") && mistral5_shape_read(&m5, sh);
    if (hy4 && switch_is_on(jv_get(req, "hy4KvF32"))) hy.kvElem = 4;
    if (hy4) {
        hy.chunk = Z(M(jv_get(req, "prefillChunk")));
        hy4_topk_settings(&hy, jv_str(jv_get(req, "extraEnv")));
    }
    if (ergo) eg.chunk = Z(M(jv_get(req, "prefillChunk")));
    if (mistral5) m5.chunk = Z(M(jv_get(req, "prefillChunk")));
    if (v41 || muse || hy4 || ergo || mistral5) {
        jb_puts(&b, "{\"graph\":[");
        for (int i = 0; i < jv_len(points); i++) {
            const jv *pt = jv_at(points, i);
            const double ctx = jv_num(jv_at(pt, 0), 0);
            const int from = (int)jv_num(jv_at(pt, 1), 0), to = (int)jv_num(jv_at(pt, 2), 0);
            if (i) jb_putc(&b, ',');
            jb_num(&b, v41 ? ds41_graph_bytes(&s41, ctx, from, to)
                           : muse ? muse_graph_bytes(&mu, ctx, from, to)
                                  : ergo ? ergo_graph_bytes(&eg, ctx, from, to)
                                         : mistral5 ? mistral5_graph_bytes(&m5, ctx, from, to, false)
                                                    : hy4_graph_bytes(&hy, ctx, from, to));
        }
        jb_puts(&b, "],\"e4m3\":[");
        for (int i = 0; i < jv_len(points) && v41; i++) {
            const jv *pt = jv_at(points, i);
            if (i) jb_putc(&b, ',');
            jb_num(&b, ds41_e4m3_bytes(&s41, (int)jv_num(jv_at(pt, 1), 0), (int)jv_num(jv_at(pt, 2), 0)));
        }
        jb_puts(&b, "],\"shared\":[");
        for (int i = 0; i < jv_len(points); i++) {
            const jv *pt = jv_at(points, i);
            if (i) jb_putc(&b, ',');
            jb_num(&b, v41 ? ds41_shared_bytes(&s41, jv_num(jv_at(pt, 0), 0), (int)jv_num(jv_at(pt, 2), 0))
                           : muse ? muse_shared_bytes(&mu, jv_num(jv_at(pt, 0), 0))
                                  : ergo ? ergo_shared_bytes(&eg, jv_num(jv_at(pt, 0), 0))
                                         : mistral5 ? mistral5_shared_bytes(&m5, jv_num(jv_at(pt, 0), 0), false)
                                                    : hy4_shared_bytes(&hy, jv_num(jv_at(pt, 0), 0), (int)jv_num(jv_at(pt, 1), 0),
                                                                       (int)jv_num(jv_at(pt, 2), 0)));
        }
        jb_puts(&b, "],\"sliding\":[");
        const hy4_shape *hs = hy4 ? &hy : NULL;
        for (int il = 0; muse && il < mu.layers; il++) {
            if (il) jb_putc(&b, ',');
            jb_puts(&b, SAT(mu.sliding, il) != 0 ? "true" : "false");
        }
        for (int il = 0; hs && il < hs->layers; il++) {
            if (il) jb_putc(&b, ',');
            jb_puts(&b, SAT(hs->sliding, il) != 0 ? "true" : "false");
        }
        for (int il = 0; ergo && il < eg.layers; il++) {
            if (il) jb_putc(&b, ',');
            jb_puts(&b, ergo_layer_is_sliding(&eg, il) ? "true" : "false");
        }
        jb_puts(&b, "]}");
        if (b.failed) { jb_free(&b); return NULL; }
        return b.p;
    }
    if (!strcmp(arch, "deepseek41") || !strcmp(arch, "muse-spark") || !strcmp(arch, "hy_v4_flash") ||
        !strcmp(arch, "ergo") || !strcmp(arch, "mistral5")) return NULL;
    smodel *m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    stage_cache_shape(m, req);
    m->L = (int)jv_num(jv_get(req, "blocks"), 0);
    const bool glm = m->ck == CACHE_GLM_LINEAR || m->ck == CACHE_GLM_DSA;
    m->dfOn = glm && dflash_shape_read(m, jv_get(req, "drafter"));
    static const char *const heads[] = { "{\"kind\":", "],\"buffers\":[", "],\"shared\":[", "],\"mtp\":[",
                                         "],\"dflash\":[", "],\"wideFrontier\":[", "],\"widePrime\":[" };
    const bool qwen = m->ck == CACHE_QWEN;
    for (int pass = 0; pass < (qwen ? 7 : 5); pass++) {
        jb_puts(&b, heads[pass]);
        if (!pass) { jb_num(&b, m->ck); jb_puts(&b, ",\"kv\":["); }
        for (int i = 0; i < jv_len(points); i++) {
            const jv *pt = jv_at(points, i);
            const double ctx = jv_num(jv_at(pt, 0), 0);
            const int from = (int)jv_num(jv_at(pt, 1), 0), to = (int)jv_num(jv_at(pt, 2), 0);
            const bool whole = from == 0 && to == m->L - 1, head = to == m->L - 1;
            if (i) jb_putc(&b, ',');
            jb_num(&b, pass == 6 ? (whole ? qwen_prime_scratch(m, fmin(ctx, 8192)) : 0)
                       : pass == 5 ? (whole ? qwen_frontiers(m, ctx, true) : 0)
                       : pass == 4 ? (m->dfOn && head ? glm_dflash_stage(m, from, to) : 0)
                       : pass == 3 ? (glm && m->glm.flash && whole ?
                                          glm_mtp_session(&m->glm, ctx) + glm_mtp_prime_rows(&m->glm) : 0)
                       : pass == 2 ? stage_shared_workspace(m, ctx, false)
                       : pass ? stage_buffers(m, from, to, ctx) : stage_caches(m, from, to, ctx));
        }
    }
    jb_putc(&b, ']');
    if (qwen) {
        const qwen_output_head h = qwen_q8_head(jv_get(req, "qwenDraftHead"));
        const qwen_draft_memory shortlist = qwen_shortlist(h, h.base, h.base, true);
        const double rows = qwen_batch_arena(m, false, false);
        jb_puts(&b, ",\"wideBatch\":");
        jb_num(&b, qwen_batch_arena(m, true, true));
        jb_puts(&b, ",\"wideBatchTables\":[");
        jb_num(&b, qwen_batch_arena(m, true, false) - rows);
        jb_putc(&b, ',');
        jb_num(&b, qwen_batch_arena(m, false, true) - rows);
        jb_putc(&b, ']');
        jb_puts(&b, ",\"wideShortlist\":[");
        jb_num(&b, shortlist.resident);
        jb_putc(&b, ',');
        jb_num(&b, shortlist.peak);
        jb_putc(&b, ']');
    }
    jb_putc(&b, '}');
    free(m);
    if (b.failed) { jb_free(&b); return NULL; }
    return b.p;
}

char *planner_kinds(const jv *world) {
    pw *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->registry = jv_get(world, "registry");
    w->catalog = jv_get(world, "catalog");
    w->scan = jv_get(world, "scan");
    jb b = {0};
    jb_putc(&b, '{');
    const jv *list = jv_get(w->registry, "models");
    for (int i = 0; i < jv_len(list); i++) {
        prow r;
        row_from_entry(&r, jv_at(list, i));
        if (!r.id[0]) continue;
        if (b.len > 1) jb_putc(&b, ',');
        jb_str(&b, r.id);
        jb_putc(&b, ':');
        jb_str(&b, model_kind(w, &r));
    }
    jb_putc(&b, '}');
    free(w);
    return b.p;
}

bool planner_streams_offered(const char *arch) {
    const famrule *rule = family_rule(arch);
    return !(rule && rule->streaming == 0);
}

bool planner_pipeline_streams_offered(const char *arch) {
    const famrule *rule = family_rule(arch);
    return !(rule && (rule->streaming == 0 || rule->pipelineStreaming == 0));
}

static void read_world(pw *w, const jv *world) {
    w->sup = jv_get(world, "sup");
    w->state = jv_get(world, "state");
    w->peers = jv_get(world, "peers");
    w->registry = jv_get(world, "registry");
    w->catalog = jv_get(world, "catalog");
    w->scan = jv_get(world, "scan");
    w->bench = jv_get(world, "benchResults");
    w->peerInfo = jv_get(world, "peerInfo");
    w->tensorFixture = jv_get(world, "tensorShares");
    const jv *pl = jv_get(w->peers, "peers");
    w->peerList = jv_is_arr(pl) ? pl : NULL;
    const char *sid = jv_truthy(jv_get(w->state, "nodeId")) ? jv_str(jv_get(w->state, "nodeId"))
        : jv_truthy(jv_get(w->sup, "nodeId")) ? jv_str(jv_get(w->sup, "nodeId"))
        : jv_truthy(jv_get(w->peers, "thisNode")) ? jv_str(jv_get(w->peers, "thisNode")) : NULL;
    if (sid) { scpy(w->self_id, sizeof(w->self_id), sid); w->has_self = true; }
}

static const double SETUP_SPARE = 0.25;

typedef struct {
    const jv *item;
    double rank, resident, file, join;
} setup_candidate;

static int setup_candidate_order(const void *a, const void *b) {
    const setup_candidate *x = a, *y = b;
    if (x->rank != y->rank) return x->rank < y->rank ? -1 : 1;
    if (x->file != y->file) return x->file > y->file ? -1 : 1;
    return 0;
}

static double setup_usable(const pnode *n) {
    return Z(n->memTotal) * (1.0 - SETUP_SPARE);
}

static void setup_fit(const pw *w, const setup_candidate *c, int *machines, const char **limit, const char **on) {
    *machines = 0;
    *limit = "memory";
    *on = NULL;
    double usable = 0, total = 0;
    int counted = 0;
    for (int i = 0; i < w->n; i++) {
        if (Z(w->nodes[i].memTotal) <= 0) continue;
        usable += setup_usable(&w->nodes[i]);
        total += w->nodes[i].memTotal;
        counted++;
    }
    int use = 0;
    if (c->resident <= setup_usable(&w->nodes[0])) use = 1;
    else if (counted > 1 && c->resident <= usable) use = counted;
    if (!use) return;
    *limit = "disk";
    const double here = (jv_is_true(jv_get(c->item, "weightsPresent")) ? 0 : c->file + c->join)
        + Z(M(jv_get(c->item, "besideMissingBytes")));
    const double free_here = disk_free_of(w, &w->nodes[0]);
    if (!isnan(free_here) && here > free_here) { *on = w->nodes[0].name; return; }
    if (use > 1) {
        prow held;
        const bool listed = find_row(w, jv_s(jv_get(c->item, "id")), &held);
        for (int i = 1; i < w->n; i++) {
            if (Z(w->nodes[i].memTotal) <= 0) continue;
            if (listed && row_held_by(&held, w->nodes[i].id)) continue;
            const double share = c->file * w->nodes[i].memTotal / total;
            const double free_there = disk_free_of(w, &w->nodes[i]);
            if (!isnan(free_there) && share > free_there + disk_reclaimable_of(w, &w->nodes[i])) { *on = w->nodes[i].name; return; }
        }
    }
    *limit = NULL;
    *machines = use;
}

static double catalog_node_room(const pnode *n) {
    if (!n || Z(n->memTotal) <= 0) return 0;
    if (Z(n->ceiling) > 0) return Z(n->ceiling) * 0.90;
    return Z(n->memTotal) * 0.85;
}

static int catalog_tier_gb(double resident_bytes) {
    static const int tiers[] = { 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024 };
    const double need = resident_bytes / (0.85 * GIB);
    for (size_t i = 0; i < sizeof(tiers) / sizeof(tiers[0]); i++)
        if (need <= (double)tiers[i]) return tiers[i];
    return ((int)ceil(need / 64.0)) * 64;
}

static bool catalog_suffix_ok(const char *tail) {
    return !tail || !tail[0]
        || strcmp(tail, " or more") == 0
        || strcmp(tail, " + SSD streaming") == 0
        || strcmp(tail, " + n-grams on SSD") == 0;
}

static int catalog_stream_gb(const char *memory) {
    if (!memory || !strstr(memory, "SSD streaming")) return 0;
    const char *p = strstr(memory, "or ");
    const char *scan = p ? p + 3 : memory;
    int gb = 0, n = 0;
    if (sscanf(scan, "%d GB + SSD streaming%n", &gb, &n) == 1 && n > 0 && gb > 0 && scan[n] == '\0')
        return gb;
    return 0;
}

static bool catalog_parse_memory(const char *memory, int *macs, int *gb) {
    if (!memory || !memory[0]) return false;
    int a = 0, b = 0, n = 0;
    if (sscanf(memory, "%d \xc3\x97 %d GB%n", &a, &b, &n) == 2 && n > 0 && a > 0 && b > 0 && memory[n] == '\0') {
        *macs = a;
        *gb = b;
        return true;
    }
    n = 0;
    if (sscanf(memory, "%d / %d GB%n", &a, &b, &n) == 2 && n > 0 && a > 0 && b > 0 && catalog_suffix_ok(memory + n)) {
        *macs = 1;
        *gb = a < b ? a : b;
        return true;
    }
    n = 0;
    if (sscanf(memory, "%d GB, or %d GB%n", &a, &b, &n) == 2 && n > 0 && a > 0 && b > 0 && catalog_suffix_ok(memory + n)) {
        *macs = 1;
        *gb = a < b ? a : b;
        return true;
    }
    n = 0;
    if (sscanf(memory, "%d GB%n", &a, &n) == 1 && n > 0 && a > 0 && catalog_suffix_ok(memory + n)) {
        *macs = 1;
        *gb = a;
        return true;
    }
    return false;
}

static int cmp_double_desc(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x > y ? -1 : x < y ? 1 : 0;
}

const char *planner_catalog_arch_for_id(const char *id) {
    if (!id || !id[0]) return "";
    if (strncmp(id, "ds41", 4) == 0) return "deepseek41";
    if (strncmp(id, "qwen38", 6) == 0 || strncmp(id, "qwen4", 5) == 0) return "qwen4exp";
    if (strncmp(id, "glm53-full", 10) == 0) return "glm-dsa";
    if (strncmp(id, "glm", 3) == 0) return "glm5-next";
    if (strncmp(id, "hy4", 3) == 0) return "hy_v4_flash";
    if (strncmp(id, "muse", 4) == 0) return "muse-spark";
    if (strncmp(id, "ergo", 4) == 0) return "ergo";
    if (strncmp(id, "mistral5", 8) == 0) return "mistral5";
    if (strncmp(id, "ds4f", 4) == 0 || strncmp(id, "pro-", 4) == 0) return "deepseek4";
    return "";
}

static const char *catalog_item_arch(const pw *w, const jv *it) {
    const char *arch = jv_s(jv_get(it, "arch"));
    if (arch[0]) return gguf_arch_family(arch);
    const char *id = jv_s(jv_get(it, "id"));
    prow row;
    if (id[0] && find_row(w, id, &row)) {
        const char *ra = row_arch(&row);
        if (ra[0]) return ra;
    }
    return planner_catalog_arch_for_id(id);
}

static bool catalog_item_fit_json(const pw *w, const jv *it, jb *b) {
    const char *id = jv_s(jv_get(it, "id"));
    if (!id[0] || jv_is_false(jv_get(it, "runnable"))) return false;
    int valid = 0;
    double rooms[MAXN];
    int node_gb[MAXN];
    for (int i = 0; i < w->n; i++) {
        const double total = Z(w->nodes[i].memTotal);
        if (total <= 0) return false;
        rooms[valid] = catalog_node_room(&w->nodes[i]);
        node_gb[valid] = (int)llround(total / GIB);
        valid++;
    }
    if (valid == 0) return false;

    const double resident = Z(M(jv_get(it, "residentBytes")));
    const char *memory = jv_s(jv_get(it, "memory"));
    int mem_macs = (int)Z(M(jv_get(it, "memoryMacs")));
    int mem_gb = (int)Z(M(jv_get(it, "memoryGb")));
    if ((mem_macs <= 0 || mem_gb <= 0) && resident <= 0) catalog_parse_memory(memory, &mem_macs, &mem_gb);
    bool fits = false, fits_single = false;
    const char *mode = "none";
    int machines = 0, min_total_gb = 0;
    char text[160] = "";

    if (resident > 0) {
        min_total_gb = catalog_tier_gb(resident);
        int single_count = 0, best_single = -1;
        for (int i = 0; i < w->n; i++) {
            if (resident <= rooms[i]) {
                single_count++;
                if (best_single < 0 || w->nodes[i].self
                    || (!w->nodes[best_single].self && rooms[i] > rooms[best_single]))
                    best_single = i;
            }
        }
        if (single_count > 0) {
            fits = true;
            fits_single = true;
            mode = "single";
            machines = 1;
            if (w->n == 1) {
                scpy(text, sizeof(text), "Runs on this Mac");
            } else if (single_count == w->n) {
                if (w->n == 2) scpy(text, sizeof(text), "Runs on either Mac");
                else snprintf(text, sizeof(text), "Runs on any of your %d Macs", w->n);
            } else if (single_count == 1) {
                const pnode *h = &w->nodes[best_single];
                snprintf(text, sizeof(text), "Runs on %s", h->self ? "this Mac" : h->name);
            } else {
                snprintf(text, sizeof(text), "Runs on %d of your Macs", single_count);
            }
        } else {
            double sorted[MAXN];
            for (int i = 0; i < valid; i++) sorted[i] = rooms[i];
            qsort(sorted, (size_t)valid, sizeof(sorted[0]), cmp_double_desc);
            double sum = 0;
            int need_k = 0;
            for (int i = 0; i < valid; i++) {
                sum += sorted[i];
                need_k = i + 1;
                if (sum >= resident) break;
            }
            if (need_k > 1 && sum >= resident) {
                fits = true;
                mode = "cluster";
                machines = need_k;
                if (need_k == w->n) snprintf(text, sizeof(text), "Runs across your %d Macs", need_k);
                else snprintf(text, sizeof(text), "Runs across %d of your Macs", need_k);
            } else {
                const int sgb = catalog_stream_gb(memory);
                int stream_host = -1;
                if (sgb > 0) {
                    for (int i = 0; i < w->n; i++) {
                        if (node_gb[i] >= sgb) {
                            if (stream_host < 0 || w->nodes[i].self) stream_host = i;
                        }
                    }
                }
                if (stream_host >= 0) {
                    const pnode *h = &w->nodes[stream_host];
                    fits = true;
                    fits_single = true;
                    mode = "stream";
                    machines = 1;
                    snprintf(text, sizeof(text), "Runs on %s (SSD stream)", h->self ? "this Mac" : h->name);
                } else if (min_total_gb >= 384) {
                    snprintf(text, sizeof(text), "Needs %d GB+ total RAM", min_total_gb);
                } else {
                    snprintf(text, sizeof(text), "Needs %d GB RAM", min_total_gb);
                }
            }
        }
    } else if (mem_macs > 0 && mem_gb > 0) {
        min_total_gb = mem_macs * mem_gb;
        int roomy_count = 0, host = -1, total_gb = 0;
        for (int i = 0; i < w->n; i++) {
            total_gb += node_gb[i];
            if (node_gb[i] >= mem_gb) {
                roomy_count++;
                if (host < 0 || w->nodes[i].self) host = i;
            }
        }
        if (mem_macs == 1) {
            if (host >= 0) {
                const pnode *h = &w->nodes[host];
                fits = true;
                fits_single = true;
                mode = "single";
                machines = 1;
                snprintf(text, sizeof(text), "Runs on %s", h->self ? "this Mac" : h->name);
            } else {
                snprintf(text, sizeof(text), "Needs a Mac with %d GB", mem_gb);
            }
        } else if (roomy_count >= mem_macs) {
            fits = true;
            mode = "cluster";
            machines = mem_macs;
            if (mem_macs == w->n) snprintf(text, sizeof(text), "Runs on your %d Macs", mem_macs);
            else snprintf(text, sizeof(text), "Runs on %d of your Macs", mem_macs);
        } else {
            int big = -1;
            for (int i = 0; i < w->n; i++)
                if (node_gb[i] >= min_total_gb) { big = i; break; }
            if (big >= 0) {
                const pnode *h = &w->nodes[big];
                fits = true;
                fits_single = true;
                mode = "single";
                machines = 1;
                snprintf(text, sizeof(text), "Runs on %s", h->self ? "this Mac" : h->name);
            } else if (w->n > 1 && total_gb >= min_total_gb) {
                fits = true;
                mode = "cluster";
                machines = w->n;
                snprintf(text, sizeof(text), "Runs across your %d Macs", w->n);
            } else {
                snprintf(text, sizeof(text), "Needs %d Macs with %d GB each", mem_macs, mem_gb);
            }
        }
    } else {
        return false;
    }

    jb_puts(b, "{\"id\":"); jb_str(b, id);
    jb_puts(b, ",\"fits\":"); jb_puts(b, fits ? "true" : "false");
    jb_puts(b, ",\"fitsSingle\":"); jb_puts(b, fits_single ? "true" : "false");
    jb_puts(b, ",\"mode\":"); jb_str(b, mode);
    jb_puts(b, ",\"machines\":"); jb_num(b, machines);
    jb_puts(b, ",\"minTotalGb\":"); jb_num(b, min_total_gb);
    jb_puts(b, ",\"residentBytes\":");
    if (resident > 0) jb_num(b, resident); else jb_puts(b, "null");
    jb_puts(b, ",\"text\":"); jb_str(b, text);
    if (w->n >= 2) {
        const char *arch = catalog_item_arch(w, it);
        const bool pipe_stream = planner_pipeline_streams_offered(arch);
        const bool split_allowed = strcmp(mode, "stream") != 0 || pipe_stream;
        jb_puts(b, ",\"splitAllowed\":"); jb_puts(b, split_allowed ? "true" : "false");
        if (split_allowed) {
            int order[MAXN], n_idle = 0;
            for (int i = 0; i < w->n; i++) {
                if (!instance_of(w, i)) order[n_idle++] = i;
            }
            if (n_idle < 2) {
                n_idle = 0;
                for (int i = 0; i < w->n; i++) order[n_idle++] = i;
            }
            for (int i = 1; i < n_idle; i++) {
                const int x = order[i];
                int j = i - 1;
                while (j >= 0 && rooms[order[j]] < rooms[x]) { order[j + 1] = order[j]; j--; }
                order[j + 1] = x;
            }
            int pick_n = n_idle;
            if (machines >= 2 && machines < n_idle) pick_n = machines;
            nlist auto_nl = {0};
            for (int i = 0; i < pick_n && auto_nl.n < MAXN; i++) auto_nl.idx[auto_nl.n++] = order[i];
            const bool stream_pipe = strcmp(mode, "stream") == 0 && pipe_stream;
            const bool fast_tp = !stream_pipe && !nodes_over_wifi(w, &auto_nl) && nodes_fast_for_tensor(w, &auto_nl);
            jb_puts(b, ",\"splitMode\":"); jb_str(b, fast_tp ? "tensor" : "pipeline");
            jb_puts(b, ",\"splitMembers\":[");
            for (int i = 0; i < auto_nl.n; i++) {
                if (i) jb_putc(b, ',');
                jb_str(b, w->nodes[auto_nl.idx[i]].id);
            }
            jb_putc(b, ']');
        } else {
            jb_puts(b, ",\"splitMode\":null,\"splitMembers\":[]");
        }
    }
    jb_putc(b, '}');
    return true;
}

char *planner_setup_pick(const jv *world) {
    pw *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    read_world(w, world);
    build_cluster(w);
    build_topo(w);
    build_links(w);
    const jv *items = jv_get(w->catalog, "items");
    const int count = jv_len(items);
    setup_candidate *cands = calloc(count > 0 ? (size_t)count : 1, sizeof(*cands));
    if (!cands) { free(w); return NULL; }
    int n = 0;
    for (int i = 0; i < count; i++) {
        const jv *it = jv_at(items, i);
        const double rank = Z(M(jv_get(it, "rank")));
        if (rank <= 0 || jv_is_false(jv_get(it, "runnable"))) continue;
        cands[n++] = (setup_candidate){ it, rank, Z(M(jv_get(it, "residentBytes"))),
                                        Z(M(jv_get(it, "fileBytes"))), Z(M(jv_get(it, "joinBytes"))) };
    }
    qsort(cands, (size_t)n, sizeof(*cands), setup_candidate_order);
    jb b = {0};
    double total = 0;
    jb_puts(&b, "{\"macs\":[");
    for (int i = 0; i < w->n; i++) {
        const pnode *node = &w->nodes[i];
        total += Z(node->memTotal);
        if (i) jb_putc(&b, ',');
        jb_puts(&b, "{\"id\":"); jb_str(&b, node->id);
        jb_puts(&b, ",\"name\":"); jb_str(&b, node->name);
        jb_puts(&b, ",\"self\":"); jb_puts(&b, node->self ? "true" : "false");
        jb_puts(&b, ",\"memoryBytes\":"); jb_num(&b, Z(node->memTotal));
        const double free_disk = disk_free_of(w, node);
        jb_puts(&b, ",\"diskFreeBytes\":");
        if (isnan(free_disk)) jb_puts(&b, "null"); else jb_num(&b, free_disk);
        jb_putc(&b, '}');
    }
    jb_puts(&b, "],\"memoryBytes\":"); jb_num(&b, total);
    jb_puts(&b, ",\"candidates\":[");
    int picked = -1, picked_machines = 0;
    for (int i = 0; i < n; i++) {
        int machines;
        const char *limit, *on;
        setup_fit(w, &cands[i], &machines, &limit, &on);
        if (machines && picked < 0) { picked = i; picked_machines = machines; }
        if (i) jb_putc(&b, ',');
        jb_puts(&b, "{\"id\":"); jb_str(&b, jv_s(jv_get(cands[i].item, "id")));
        jb_puts(&b, ",\"packageName\":"); jb_str(&b, jv_s(jv_get(cands[i].item, "packageName")));
        jb_puts(&b, ",\"quant\":"); jb_str(&b, jv_s(jv_get(cands[i].item, "quant")));
        jb_puts(&b, ",\"present\":"); jb_puts(&b, jv_is_true(jv_get(cands[i].item, "present")) ? "true" : "false");
        jb_puts(&b, ",\"residentBytes\":"); jb_num(&b, cands[i].resident);
        jb_puts(&b, ",\"fileBytes\":"); jb_num(&b, cands[i].file);
        jb_puts(&b, ",\"joinBytes\":"); jb_num(&b, cands[i].join);
        jb_puts(&b, ",\"rank\":"); jb_num(&b, cands[i].rank);
        jb_puts(&b, ",\"machines\":"); jb_num(&b, machines);
        jb_puts(&b, ",\"limit\":"); if (limit) jb_str(&b, limit); else jb_puts(&b, "null");
        jb_puts(&b, ",\"on\":"); if (on) jb_str(&b, on); else jb_puts(&b, "null");
        jb_putc(&b, '}');
    }
    jb_puts(&b, "],\"pick\":");
    if (picked < 0) {
        jb_puts(&b, "null");
    } else {
        jb_puts(&b, "{\"id\":"); jb_str(&b, jv_s(jv_get(cands[picked].item, "id")));
        jb_puts(&b, ",\"machines\":[");
        int listed = 0;
        for (int i = 0; i < w->n && listed < picked_machines; i++) {
            if (Z(w->nodes[i].memTotal) <= 0) continue;
            if (listed++) jb_putc(&b, ',');
            jb_str(&b, w->nodes[i].id);
        }
        jb_puts(&b, "]}");
    }
    jb_puts(&b, ",\"catalog\":[");
    int fit_n = 0;
    for (int i = 0; i < count; i++) {
        jb entry = {0};
        if (catalog_item_fit_json(w, jv_at(items, i), &entry) && !entry.failed && entry.p) {
            if (fit_n++) jb_putc(&b, ',');
            jb_puts(&b, entry.p);
        }
        jb_free(&entry);
    }
    jb_puts(&b, "]}");
    free(cands);
    free(w);
    if (b.failed) { jb_free(&b); return NULL; }
    return b.p;
}

char *planner_answer(const jv *req, const jv *world, const planner_hooks *hooks) {
    pw *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->hooks = hooks;
    read_world(w, world);
    read_choice(req, &w->c);
    w->displace = jv_is_true(jv_get(req, "displace"));
    build_cluster(w);
    build_topo(w);
    build_links(w);
    if (jv_is_true(jv_get(req, "free"))) {
        const nlist named = plan_nodes(w);
        w->c.members_all = false;
        w->c.nmembers = 0;
        for (int i = 0; i < named.n; i++)
            if (!instance_of(w, named.idx[i])) scpy(w->c.members[w->c.nmembers++], ID_CAP, w->nodes[named.idx[i]].id);
    }
    char picked_mode[16] = "";
    if (jv_is_true(jv_get(req, "pick"))) {
        char m[16], l[ID_CAP];
        if (preselect_strategy(w, m, sizeof(m), l, sizeof(l))) {
            scpy(w->c.placement, sizeof(w->c.placement), m);
            scpy(picked_mode, sizeof(picked_mode), m);
            if (l[0]) { scpy(w->c.node, sizeof(w->c.node), l); w->c.leaderPicked = true; }
        }
    }

    const char *mode = picked_mode[0] ? picked_mode : jv_str(jv_get(req, "mode"));
    char shown[16];
    scpy(shown, sizeof(shown), mode && (!strcmp(mode, "pipeline") || !strcmp(mode, "tensor") || !strcmp(mode, "single") || !strcmp(mode, "helper"))
         ? mode : w->c.placement);
    scpy(w->c.placement, sizeof(w->c.placement), shown);
    prow previewb;
    const char *pid = jv_str(jv_get(req, "preview"));
    const prow *preview = pid && find_row(w, pid, &previewb) ? &previewb : NULL;

    jb b = { 0 };
    pplan *P = calloc(1, sizeof(*P));
    if (!P) { free(w); return NULL; }
    topo_plan(w, shown, preview, w->c.ctxRun, P);
    jb_puts(&b, "{\"plan\":");
    write_plan(w, P, &b);

    const int lead = leader_node(w);
    const int chosen = chosen_leader(w);
    jb_puts(&b, ",\"placement\":");
    jb_str(&b, w->c.placement);
    jb_puts(&b, ",\"leader\":");
    jb_str(&b, lead >= 0 ? w->nodes[lead].id : NULL);
    jb_puts(&b, ",\"chosen\":");
    jb_str(&b, chosen >= 0 ? w->nodes[chosen].id : NULL);
    jb_puts(&b, ",\"picked\":");
    jb_str(&b, picked_leader_id(w));
    ptext t;
    const char *held = admission_refusal(&P->issues);
    if (held) scpy(t.s, sizeof(t.s), held);
    else if (w->c.ctxRun) {
        prow rb;
        const prow *rsel = selected_row(w, &rb);
        const psizing at = { .on = true, .row = rsel, .bytes = row_resident_bytes(rsel),
                             .ctx = w->c.ctxRun, .streamed = run_streams(w) };
        placement_refusal(w, &at, &t);
    } else placement_refusal(w, NULL, &t);
    if (!preview) ngram_refusal(P, &t);
    if (!preview && !t.s[0]) tx_cat(&t, P->streamRefusal.s);
    jb_puts(&b, ",\"refusal\":");
    jb_str(&b, t.s);
    if (w->c.ctxRun) {
        if (!held) {
            prow selb_r;
            const prow *rsel = selected_row(w, &selb_r);
            const psizing at = { .on = true, .row = rsel, .bytes = row_resident_bytes(rsel),
                                 .ctx = w->c.ctxRun, .streamed = run_streams(w) };
            placement_refusal(w, &at, &t);
            if (!preview) ngram_refusal(P, &t);
            if (!preview && !t.s[0]) tx_cat(&t, P->streamRefusal.s);
        }
        jb_puts(&b, ",\"refusalSized\":");
        jb_str(&b, t.s);
    }
    leader_refusal(w, &t);
    jb_puts(&b, ",\"leaderRefusal\":");
    jb_str(&b, t.s);
    weights_refusal(w, &t);
    jb_puts(&b, ",\"weightsRefusal\":");
    jb_str(&b, t.s);
    bench_blocking(w, &t);
    jb_puts(&b, ",\"benchBlocking\":");
    jb_str(&b, t.s);
    prow selb;
    const prow *sel = selected_row(w, &selb);
    const bool same = !preview || !sel || !strcmp(preview->id, sel->id);
    const bool streams = run_streams(w);
    pplan *launch = NULL;
    if (!same) {
        launch = calloc(1, sizeof(*launch));
        if (launch) topo_plan(w, shown, NULL, w->c.ctxRun, launch);
    }
    const pplan *launch_plan = same ? P : launch;
    const psender sender = weights_sender(w, sel, lead);
    jb_puts(&b, ",\"weightsSender\":");
    if (sender.ok) {
        bool sliced_send = false;
        const double sbytes = leader_transfer_bytes(sel, launch_plan, &w->nodes[lead], streams, &sliced_send);
        jb_puts(&b, "{\"id\":");
        jb_str(&b, sender.id);
        jb_puts(&b, ",\"name\":");
        jb_str(&b, sender.name);
        jb_puts(&b, ",\"host\":");
        jb_str(&b, sender.host);
        jb_printf(&b, ",\"port\":%d,\"slice\":%s", sender.port, sliced_send ? "true" : "false");
        if (!isnan(sbytes) && sbytes > 0) {
            jb_puts(&b, ",\"bytes\":");
            jb_num(&b, sbytes);
        }
        jb_putc(&b, '}');
    } else {
        jb_puts(&b, "null");
    }
    jb_printf(&b, ",\"streams\":%s,\"streamsOffered\":%s,\"launchStreamsOffered\":%s",
              streams ? "true" : "false", streams_offered(sel) ? "true" : "false",
              launch_streams_offered(w, sel) ? "true" : "false");
    {
        const prow *ctxRow = preview ? preview : sel;
        const nlist ctxNodes = plan_nodes(w);
        const char *ctxPlaced = (strcmp(shown, "single") != 0 && ctxNodes.n < 2) ? "single" : shown;
        const double savedCtx = ctxRow ? row_context(ctxRow) : 0;
        const double reqCtx = !same ? savedCtx : (w->c.ctxRun > 0 ? w->c.ctxRun : savedCtx);
        const double maxCtx = ctxRow ? row_max_ctx(ctxRow) : PLAN_DEFAULT_MAX_CTX;
        const double minCtx = ctxRow ? row_min_ctx(ctxRow) : PLAN_MIN_CTX;
        const double ctxBytes = ctxRow ? row_resident_bytes(ctxRow) : 0;
        const bool ctxStreamed = P->streamed;
        const bool canEval = ctxRow && ctxBytes > 0 && ctxNodes.n > 0;
        const bool savedFits = !canEval || !(savedCtx > 0)
            ? true : plan_fits_at_ctx(w, ctxRow, &ctxNodes, ctxPlaced, ctxBytes, savedCtx, ctxStreamed);
        const bool reqFits = !canEval || !(reqCtx > 0)
            ? true : (reqCtx == savedCtx ? savedFits : plan_fits_at_ctx(w, ctxRow, &ctxNodes, ctxPlaced, ctxBytes, reqCtx, ctxStreamed));
        double bestFit = 0;
        if (canEval) {
            double upper = maxCtx;
            if (!reqFits && reqCtx > 0) upper = fmin(maxCtx, reqCtx - 1);
            else if (!savedFits && savedCtx > 0) upper = fmin(maxCtx, savedCtx - 1);
            else if (savedCtx > 0) upper = fmin(maxCtx, fmax(savedCtx, reqCtx));
            bestFit = best_fit_ctx_for(w, ctxRow, &ctxNodes, ctxPlaced, ctxBytes, upper, ctxStreamed);
        }
        jb_puts(&b, ",\"requestedCtx\":");
        if (reqCtx > 0) jb_num(&b, reqCtx); else jb_puts(&b, "null");
        jb_puts(&b, ",\"savedCtx\":");
        if (savedCtx > 0) jb_num(&b, savedCtx); else jb_puts(&b, "null");
        jb_puts(&b, ",\"maxCtx\":");
        jb_num(&b, maxCtx);
        jb_puts(&b, ",\"minCtx\":");
        jb_num(&b, minCtx);
        jb_puts(&b, ",\"bestFitCtx\":");
        if (bestFit > 0) jb_num(&b, bestFit); else jb_puts(&b, "null");
        jb_printf(&b, ",\"savedCtxFits\":%s,\"contextOptions\":[", savedFits ? "true" : "false");
        struct ctx_opt {
            double ctx;
            bool saved;
            bool bestFit;
        } ctxOpts[8];
        int nopts = 0;
        if (ctxRow && savedCtx > 0 && savedFits) {
            ctxOpts[nopts].ctx = savedCtx;
            ctxOpts[nopts].saved = true;
            ctxOpts[nopts].bestFit = (bestFit > 0 && bestFit == savedCtx);
            nopts++;
        }
        if (ctxRow && bestFit > 0) {
            bool dup = false;
            for (int k = 0; k < nopts && !dup; k++) dup = ctxOpts[k].ctx == bestFit;
            if (!dup) {
                ctxOpts[nopts].ctx = bestFit;
                ctxOpts[nopts].saved = false;
                ctxOpts[nopts].bestFit = true;
                nopts++;
            }
        }
        static const double presets[] = { 32768, 65536, 131072, 196608 };
        for (size_t pi = 0; ctxRow && pi < sizeof(presets) / sizeof(*presets); pi++) {
            const double pc = presets[pi];
            if (pc > maxCtx) continue;
            bool dup = false;
            for (int k = 0; k < nopts && !dup; k++) dup = ctxOpts[k].ctx == pc;
            if (dup) continue;
            bool pfits = true;
            if (canEval) {
                if (!ctxStreamed && !strcmp(ctxPlaced, "tensor") && savedFits && pc <= savedCtx) pfits = true;
                else pfits = plan_fits_at_ctx(w, ctxRow, &ctxNodes, ctxPlaced, ctxBytes, pc, ctxStreamed);
            }
            if (!pfits) continue;
            ctxOpts[nopts].ctx = pc;
            ctxOpts[nopts].saved = false;
            ctxOpts[nopts].bestFit = false;
            nopts++;
        }
        for (int i = 1; i < nopts; i++) {
            const struct ctx_opt key = ctxOpts[i];
            int j = i - 1;
            while (j >= 0 && ctxOpts[j].ctx > key.ctx) {
                ctxOpts[j + 1] = ctxOpts[j];
                j--;
            }
            ctxOpts[j + 1] = key;
        }
        for (int i = 0; i < nopts; i++) {
            if (i) jb_putc(&b, ',');
            jb_puts(&b, "{\"ctx\":");
            jb_num(&b, ctxOpts[i].ctx);
            jb_puts(&b, ",\"fits\":true");
            if (ctxOpts[i].saved) jb_puts(&b, ",\"saved\":true");
            if (ctxOpts[i].bestFit) jb_puts(&b, ",\"bestFit\":true");
            jb_putc(&b, '}');
        }
        jb_putc(&b, ']');
    }
    jb_puts(&b, ",\"kvCache\":");
    jb_num(&b, plan_kv_cache_bytes(w, preview ? preview : sel, P->mode, lead >= 0 ? w->nodes[lead].id : NULL));
    jb_puts(&b, ",\"ceilings\":[");
    for (int i = 0; i < w->n; i++) {
        if (i) jb_putc(&b, ',');
        jb_puts(&b, "{\"id\":");
        jb_str(&b, w->nodes[i].id);
        jb_puts(&b, ",\"ceiling\":");
        jb_num(&b, machine_ceiling(&w->nodes[i]));
        jb_putc(&b, '}');
    }
    jb_puts(&b, "],\"planNodes\":[");
    {
        const nlist nodes = plan_nodes(w);
        for (int i = 0; i < nodes.n; i++) { if (i) jb_putc(&b, ','); jb_str(&b, w->nodes[nodes.idx[i]].id); }
    }
    jb_puts(&b, "],\"body\":");
    {
        jb body = { 0 };
        bool allowed = same ? (!held && !P->streamRefusal.s[0] && !issues_have_size_error(&P->issues))
            : (launch && !admission_refusal(&launch->issues) && !launch->streamRefusal.s[0] && !issues_have_size_error(&launch->issues));
        int sessions = streams ? (launch_plan ? launch_plan->sessionsAsked : w->c.sessionsRun) : w->c.sessionsRun;
        int fit = launch_plan ? launch_plan->sessionsFit : P->sessionsFit;
        int asked = launch_plan ? launch_plan->sessionsAsked : P->sessionsAsked;
        if (allowed && placement_body(w, &body)) {
            jb_putc(&b, '{');
            jb_puts(&b, body.p ? body.p : "");
            if (w->c.ctxRun) jb_printf(&b, ",\"ctx\":\"%.0f\"", w->c.ctxRun);
            if (sessions > 0) jb_printf(&b, ",\"batchedSessions\":%d", sessions);
            if (w->c.ngramsRun[0]) jb_printf(&b, ",\"ngramTables\":\"%s\"", w->c.ngramsRun);
            if (fit < (streams ? sessions : asked)) jb_printf(&b, ",\"sessionsFit\":%d", fit);
            jb_putc(&b, '}');
        }
        else jb_puts(&b, "null");
        jb_free(&body);
    }
    if (launch) {
        plan_free(launch);
        free(launch);
    }
    if (jv_is_true(jv_get(req, "failover"))) {
        jb_puts(&b, ",\"failover\":");
        failover_plan(w, &b);
    }
    if (jv_is_true(jv_get(req, "auto"))) {
        char m[16], l[ID_CAP];
        jb_puts(&b, ",\"preselect\":");
        if (preselect_strategy(w, m, sizeof(m), l, sizeof(l))) {
            jb_puts(&b, "{\"mode\":");
            jb_str(&b, m);
            jb_puts(&b, ",\"leader\":");
            jb_str(&b, l[0] ? l : NULL);
            jb_putc(&b, '}');
        } else {
            jb_puts(&b, "null");
        }
    }
    const jv *rows = jv_get(req, "rows");
    const bool rows_auto = jv_is_true(jv_get(req, "rowsAuto"));
    if (jv_is_arr(rows)) {
        jb_puts(&b, ",\"rows\":[");
        int k = 0;
        const pchoice asked = w->c;
        const bool prev_skip = w->skip_way_out;
        const bool prev_probing = w->probing_ctx;
        const bool prev_probe_skip = w->tensor_probe_skip;
        w->skip_way_out = true;
        if (rows_auto) w->probing_ctx = true;
        for (int i = 0; i < jv_len(rows); i++) {
            const char *id = jv_str(jv_at(rows, i));
            prow rr;
            if (!id || !find_row(w, id, &rr)) continue;
            pplan *R = calloc(1, sizeof(*R));
            if (!R) break;
            scpy(w->c.selected, sizeof(w->c.selected), id);
            w->c.blend[0] = '\0';
            w->c.streamRun = -1;
            const char *row_mode = shown;
            char pm[16], pl[ID_CAP];
            if (rows_auto) {
                w->c.ctxRun = 0;
                w->tensor_probe_skip = false;
                if (preselect_strategy(w, pm, sizeof(pm), pl, sizeof(pl)) && pm[0]) {
                    row_mode = pm;
                    scpy(w->c.placement, sizeof(w->c.placement), pm);
                    if (!strcmp(pm, "single") && pl[0]) {
                        scpy(w->c.node, sizeof(w->c.node), pl);
                        w->c.leaderPicked = true;
                    }
                }
            }
            topo_plan(w, row_mode, &rr, 0, R);
            bool runnable = !R->streamRefusal.s[0] && (strcmp(R->mode, "pipeline") != 0 || R->nper > 0);
            for (int x = 0; x < R->issues.n && runnable; x++)
                if (R->issues.it[x].admission ||
                    (!strcmp(R->issues.it[x].level, "error") && (R->issues.it[x].size || R->issues.it[x].split)))
                    runnable = false;
            plan_free(R);
            w->c = asked;
            free(R);
            if (k++) jb_putc(&b, ',');
            jb_puts(&b, "{\"id\":");
            jb_str(&b, id);
            jb_printf(&b, ",\"runnable\":%s}", runnable ? "true" : "false");
        }
        w->skip_way_out = prev_skip;
        w->probing_ctx = prev_probing;
        w->tensor_probe_skip = prev_probe_skip;
        jb_putc(&b, ']');
    }
    jb_puts(&b, ",\"tensorAsks\":[");
    for (int i = 0; i < w->nasks; i++) { if (i) jb_putc(&b, ','); jb_str(&b, w->askKey[i]); }
    jb_puts(&b, "]}");
    plan_free(P);
    free(P);
    for (int i = 0; i < w->nowned; i++) jv_free(w->owned[i]);
    char *out = b.failed ? NULL : b.p;
    if (b.failed) jb_free(&b);
    free(w);
    return out;
}

bool planner_launch_stage_budget(const jv *world, const char *model_id, const char *layers, const char *role,
                                 double ctx, bool streamed, planner_launch_budget *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!world || !model_id || !model_id[0] || streamed) return false;
    pw *w = calloc(1, sizeof(*w));
    if (!w) return false;
    read_world(w, world);
    prow rb;
    if (!find_row(w, model_id, &rb)) {
        free(w);
        return false;
    }
    const double bytes = row_resident_bytes(&rb);
    const int blocks = (int)row_blocks(&rb);
    if (!(bytes > 0)) {
        free(w);
        return false;
    }
    const double eff_ctx = ctx > 0 ? ctx : row_context(&rb);
    if (layers && layers[0]) {
        int from = 0, to = 0;
        if (blocks < 1 || !slice_range(layers, blocks, &from, &to) || from < 0 || to >= blocks) {
            free(w);
            return false;
        }
        const bool helper = role && strcmp(role, "helper") == 0;
        const bool tail = !helper && ends_output(layers);
        const bool coordinator = !role || !role[0] || strcmp(role, "coordinator") == 0;
        smodel *model = malloc(sizeof(*model));
        if (!model) {
            free(w);
            return false;
        }
        stage_model(model, bytes, blocks, rb.gguf);
        stage_companions(model, w, &rb, false);
        if (helper) stage_helper_companions(model, false);
        else stage_pipeline_companions(model, &rb, false);
        const double cost = stage_cost(model, from, to, eff_ctx, tail, coordinator);
        const double cushion = stage_has_overhead(model) ? 2.0 * GIB : 0.0;
        const double exact = fmax(0.0, cost - cushion);
        const bool known = model->known && cost > 0;
        free(model);
        free(w);
        if (!known) return false;
        out->known = true;
        out->cost = cost;
        out->exact = exact;
        return true;
    }
    const double session = plan_session_bytes(w, &rb, bytes, eff_ctx, 0, true, false);
    const double companions = plan_companion_bytes(w, &rb, bytes, false, false);
    const double exact = bytes + session + companions;
    free(w);
    if (!(exact > 0)) return false;
    out->known = true;
    out->cost = exact;
    out->exact = exact;
    return true;
}

static bool stage_stream_fits_local(pw *w, const prow *row, const pnode *self, double bytes, int blocks,
                                    int from, int to, bool tail, bool coordinator, bool helper, double ctx,
                                    double room) {
    if (row_uses_stream_sessions(row)) {
        smodel *m = calloc(1, sizeof(*m));
        if (!m) return false;
        stage_model(m, bytes, blocks, row->gguf);
        stage_companions(m, w, row, true);
        if (helper) stage_helper_companions(m, true);
        else stage_pipeline_companions(m, row, true);
        const bool ok = stream_model_refusal(m, !helper, false) == NULL
            && stream_rank_fits_node(m, self, from, to, ctx, !helper, 0, from == 0, tail, helper);
        free(m);
        return ok;
    }
    smodel *m = calloc(1, sizeof(*m));
    if (!m) return false;
    stage_model(m, bytes, blocks, row->gguf);
    stage_companions(m, w, row, true);
    if (helper) stage_helper_companions(m, true);
    else stage_pipeline_companions(m, row, true);
    const double graph = plan_session_bytes(w, row, bytes, ctx, 0, false, true);
    const hy4_stream_cfg hy4Stream = hy4_stream_config(w, row, ctx, true);
    const double wt = stage_weights(m, from, to, tail, coordinator);
    const double fixed = stage_fixed_bytes(m, from, to, ctx, tail);
    const double cost = stream_need(row, self, from, to, wt, false, fixed, graph, hy4Stream);
    free(m);
    return cost <= room;
}

bool planner_launch_memory_guard(const jv *world, const char *model_id, const char *layers, const char *role,
                                 double ctx, double ceiling_bytes, double live_free_bytes,
                                 bool aggressive, double wired_bytes, planner_launch_guard *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!world || !model_id || !model_id[0]) return false;
    pw *w = calloc(1, sizeof(*w));
    if (!w) return false;
    read_world(w, world);
    build_cluster(w);
    build_topo(w);
    build_links(w);
    prow rb;
    if (!w->n || !find_row(w, model_id, &rb)) { free(w); return false; }
    const double bytes = row_resident_bytes(&rb);
    const int blocks = (int)row_blocks(&rb);
    if (!(bytes > 0)) { free(w); return false; }
    const double eff_ctx = ctx > 0 ? ctx : row_context(&rb);
    const double max_ctx = row_max_ctx(&rb);
    const bool staged = layers && layers[0];
    double cost = 0, exact = 0;
    int from = 0, to = blocks > 0 ? blocks - 1 : 0;
    bool helper = false, tail = false, coordinator = true;
    smodel *smod = NULL;
    if (staged) {
        if (blocks < 1 || !slice_range(layers, blocks, &from, &to) || from < 0 || to >= blocks) {
            free(w);
            return false;
        }
        helper = role && strcmp(role, "helper") == 0;
        tail = !helper && ends_output(layers);
        coordinator = !role || !role[0] || strcmp(role, "coordinator") == 0;
        smod = calloc(1, sizeof(*smod));
        if (!smod) { free(w); return false; }
        stage_model(smod, bytes, blocks, rb.gguf);
        stage_companions(smod, w, &rb, false);
        if (helper) stage_helper_companions(smod, false);
        else stage_pipeline_companions(smod, &rb, false);
        cost = stage_cost(smod, from, to, eff_ctx, tail, coordinator);
        const double cushion = stage_has_overhead(smod) ? 2.0 * GIB : 0.0;
        exact = fmax(0.0, cost - cushion);
        if (!smod->known || !(cost > 0)) { free(smod); free(w); return false; }
    } else {
        const double session = plan_session_bytes(w, &rb, bytes, eff_ctx, 0, true, false);
        const double companions = plan_companion_bytes(w, &rb, bytes, false, false);
        exact = bytes + session + companions;
        cost = exact;
        if (!(exact > 0)) { free(w); return false; }
    }
    const double need = aggressive ? exact + (cost - exact) * 0.5 : exact;
    out->need_bytes = need;
    out->cost_bytes = cost;
    out->exact_bytes = exact;
    const bool over_ceil = ceiling_bytes > 0 && need > ceiling_bytes;
    const bool over_live = live_free_bytes > 0 && need > live_free_bytes;
    if (!over_ceil && !over_live) { free(smod); free(w); return false; }
    const bool by_ceil = over_ceil && (!over_live || ceiling_bytes <= live_free_bytes);
    const double room = by_ceil ? ceiling_bytes : live_free_bytes;
    w->nodes[0].ceiling = room;
    w->nodes[0].guardAggressive = aggressive;
    const nlist one = { .idx = { 0 }, .n = 1 };
    const double lower_upper = eff_ctx > 0 ? fmin(max_ctx, eff_ctx - 1) : max_ctx;
    double best_fit = 0;
    ptext msg = { "" };
    if (staged) {
        const double start = floor(lower_upper / PLAN_CTX_STEP) * PLAN_CTX_STEP;
        for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
            const double cc = stage_cost(smod, from, to, c, tail, coordinator);
            const double cushion = stage_has_overhead(smod) ? 2.0 * GIB : 0.0;
            const double ex = fmax(0.0, cc - cushion);
            const double nd = aggressive ? ex + (cc - ex) * 0.5 : ex;
            if (nd <= room) { best_fit = c; break; }
        }
        char need_s[48], room_s[48];
        format_mem_pair(need, room, need_s, room_s);
        tx_catf(&msg, "Pipeline needs %s for layers %s", need_s, layers);
        format_ctx_suffix(best_fit > 0 ? eff_ctx : 0, &msg);
        if (by_ceil)
            tx_catf(&msg, ". This Mac can hold %s (memory ceiling).", room_s);
        else
            tx_catf(&msg, ". This Mac has %s of live available memory.", room_s);
        const bool can_stream = helper ? (streams_offered(&rb) && !helper_refuses_streaming(&rb))
            : planner_pipeline_streams_offered(row_arch(&rb));
        const bool stream_alone = can_stream && eff_ctx > 0
            && stage_stream_fits_local(w, &rb, &w->nodes[0], bytes, blocks, from, to, tail, coordinator, helper, eff_ctx, room);
        double both_ctx = 0;
        if (!(best_fit > 0) && !stream_alone && can_stream) {
            for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
                if (stage_stream_fits_local(w, &rb, &w->nodes[0], bytes, blocks, from, to, tail, coordinator, helper, c, room)) {
                    both_ctx = c;
                    break;
                }
            }
        }
        append_verified_way_out(false, can_stream, best_fit, stream_alone, both_ctx, false, eff_ctx, &msg);
    } else {
        const memory_way_out way = compute_memory_way_out(w, &rb, &one, "single", bytes, eff_ctx, false);
        best_fit = way.ctx_alone;
        ptext cap = { "" };
        if (by_ceil) wired_cap_tail(&w->nodes[0], room, &cap);
        format_single_memory_problem(&w->nodes[0], need, room, way.ctx_alone > 0 ? eff_ctx : 0, !by_ceil, &cap, &msg);
        append_memory_way_out(&way, &msg);
    }
    out->refused = true;
    out->requested_ctx = eff_ctx;
    out->best_fit_ctx = best_fit;
    out->need_bytes = need;
    out->ceiling_bytes = ceiling_bytes > 0 ? ceiling_bytes : room;
    out->wired_bytes = wired_bytes;
    out->cost_bytes = cost;
    out->exact_bytes = exact;
    out->live_free_bytes = live_free_bytes;
    out->by_live_free = !by_ceil;
    scpy(out->message, sizeof(out->message), msg.s);
    free(smod);
    free(w);
    return true;
}

void planner_engine_refused_sentence(const jv *world, const char *model_id, const char *layers, const char *role,
                                     double ctx, bool tensor, bool streamed,
                                     double need_gib, double allows_gib, char *out, size_t cap) {
    if (!out || !cap) return;
    const double need = need_gib * GIB;
    const double room = allows_gib * GIB;
    char need_s[48], room_s[48];
    format_mem_pair(need, room, need_s, room_s);
    const bool staged = layers && layers[0];
    memory_way_out way = { 0 };
    if (world && model_id && model_id[0]) {
        pw *w = calloc(1, sizeof(*w));
        if (w) {
            read_world(w, world);
            build_cluster(w);
            build_topo(w);
            build_links(w);
            prow rb;
            if (w->n && find_row(w, model_id, &rb)) {
                const double bytes = row_resident_bytes(&rb);
                const int blocks = (int)row_blocks(&rb);
                const double eff_ctx = ctx > 0 ? ctx : row_context(&rb);
                w->nodes[0].ceiling = room;
                if (bytes > 0) {
                    if (staged && blocks > 0) {
                        int from = 0, to = 0;
                        if (slice_range(layers, blocks, &from, &to) && from >= 0 && to < blocks) {
                            const bool helper = role && strcmp(role, "helper") == 0;
                            const bool tail = !helper && ends_output(layers);
                            const bool coordinator = !role || !role[0] || strcmp(role, "coordinator") == 0;
                            const double max_ctx = row_max_ctx(&rb);
                            const double lower_upper = eff_ctx > 0 ? fmin(max_ctx, eff_ctx - 1) : max_ctx;
                            const double start = floor(lower_upper / PLAN_CTX_STEP) * PLAN_CTX_STEP;
                            const bool can_stream = helper
                                ? (streams_offered(&rb) && !helper_refuses_streaming(&rb))
                                : planner_pipeline_streams_offered(row_arch(&rb));
                            double lower_fit = 0, both_ctx = 0;
                            bool stream_alone = false;
                            if (streamed) {
                                for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
                                    if (stage_stream_fits_local(w, &rb, &w->nodes[0], bytes, blocks, from, to,
                                                                tail, coordinator, helper, c, room)) {
                                        lower_fit = c;
                                        break;
                                    }
                                }
                            } else {
                                smodel *smod = calloc(1, sizeof(*smod));
                                if (smod) {
                                    stage_model(smod, bytes, blocks, rb.gguf);
                                    stage_companions(smod, w, &rb, false);
                                    if (helper) stage_helper_companions(smod, false);
                                    else stage_pipeline_companions(smod, &rb, false);
                                    for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
                                        const double cc = stage_cost(smod, from, to, c, tail, coordinator);
                                        const double cushion = stage_has_overhead(smod) ? 2.0 * GIB : 0.0;
                                        const double ex = fmax(0.0, cc - cushion);
                                        const double nd = w->nodes[0].guardAggressive ? ex + (cc - ex) * 0.5 : ex;
                                        if (nd <= room) { lower_fit = c; break; }
                                    }
                                    free(smod);
                                }
                                stream_alone = can_stream && eff_ctx > 0
                                    && stage_stream_fits_local(w, &rb, &w->nodes[0], bytes, blocks, from, to,
                                                               tail, coordinator, helper, eff_ctx, room);
                                if (!(lower_fit > 0) && !stream_alone && can_stream) {
                                    for (double c = start; c >= PLAN_CTX_STEP; c -= PLAN_CTX_STEP) {
                                        if (stage_stream_fits_local(w, &rb, &w->nodes[0], bytes, blocks, from, to,
                                                                    tail, coordinator, helper, c, room)) {
                                            both_ctx = c;
                                            break;
                                        }
                                    }
                                }
                            }
                            way.active = true;
                            way.streamed = streamed;
                            way.can_stream = can_stream;
                            way.ctx_alone = lower_fit;
                            way.stream_alone = stream_alone;
                            way.both_ctx = both_ctx;
                            way.multi = false;
                            way.req_ctx = eff_ctx;
                        }
                    } else if (!tensor) {
                        const nlist one = { .idx = { 0 }, .n = 1 };
                        way = compute_memory_way_out(w, &rb, &one, "single", bytes, eff_ctx, streamed);
                    }
                }
            }
            free(w);
        }
    }
    const double show_ctx = way.ctx_alone > 0 ? ctx : 0;
    ptext msg = { "" };
    if (staged) {
        tx_catf(&msg, "Pipeline needs %s for layers %s", need_s, layers);
        format_ctx_suffix(show_ctx, &msg);
        tx_catf(&msg, ". This Mac can hold %s.", room_s);
    } else if (tensor) {
        tx_catf(&msg, "Tensor needs %s on this Mac", need_s);
        format_ctx_suffix(show_ctx, &msg);
        tx_catf(&msg, ". This Mac can hold %s.", room_s);
    } else if (streamed) {
        tx_catf(&msg, "SSD streaming needs at least %s on this Mac", need_s);
        format_ctx_suffix(show_ctx, &msg);
        tx_catf(&msg, ". This Mac can hold %s.", room_s);
    } else {
        tx_catf(&msg, "Single needs %s", need_s);
        format_ctx_suffix(show_ctx, &msg);
        tx_catf(&msg, ". This Mac can hold %s.", room_s);
    }
    append_memory_way_out(&way, &msg);
    scpy(out, cap, msg.s);
}
