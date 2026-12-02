#include "ds4_internal.h"
#include "ds4_gpu_tp.h"

#ifndef DS4_NO_GPU
static bool rows_share_table(uint32_t world, uint32_t *weight) {
    uint32_t shares[DS4_TP_SHARE_SLOTS];
    if (ds4_tp_prefill_rows_shares(shares) != (int)world) return false;
    for (uint32_t r = 0; r < world; r++) weight[r] = shares[r];
    return true;
}

static bool rows_cut(uint32_t world, uint32_t total, uint32_t align, uint32_t min_rows, const uint32_t *order,
                     const uint32_t *weight, uint32_t *row0, uint32_t *rows) {
    uint32_t sum = 0, at = 0;
    for (uint32_t r = 0; r < world; r++) sum += weight[r];
    if (!sum) return false;
    for (uint32_t i = 0; i < world; i++) {
        const uint32_t r = order[i];
        uint32_t n = i + 1u == world ? total - at :
            (uint32_t)(((uint64_t)total * weight[r] / sum) / align * align);
        if (n < min_rows || at + n > total) return false;
        row0[r] = at;
        rows[r] = n;
        at += n;
    }
    return at == total;
}

bool ds4_rows_table(uint32_t world, uint32_t total, uint32_t align, uint32_t min_rows,
                    uint32_t *row0, uint32_t *rows) {
    if (world < 2u || world > DS4_ROWS_MAX_WORLD || total < 2u * min_rows) return false;
    uint32_t weight[DS4_ROWS_MAX_WORLD], order[DS4_ROWS_MAX_WORLD];
    if (rows_share_table(world, weight)) {
        for (uint32_t r = 0; r < world; r++) order[r] = r;
        return rows_cut(world, total, align, min_rows, order, weight, row0, rows);
    }
    for (uint32_t r = 0; r < world; r++) {
        ds4_tp_dense_split(r, world, total, align, &row0[r], &rows[r]);
        if (rows[r] < min_rows) return false;
        if (r && row0[r] != row0[r - 1u] + rows[r - 1u]) return false;
    }
    return row0[world - 1u] + rows[world - 1u] == total;
}

static void rows_launch_weights(uint32_t world, uint32_t total, uint32_t align, uint32_t *weight) {
    if (rows_share_table(world, weight)) return;
    for (uint32_t r = 0; r < world; r++) {
        uint32_t f = 0, n = 0;
        ds4_tp_dense_split(r, world, total, align, &f, &n);
        weight[r] = n;
    }
}

static uint32_t rows_launch_tail(uint32_t world, const uint32_t *weight, uint32_t forced) {
    if (forced < world) return forced;
    uint32_t tail = 0;
    for (uint32_t r = 1; r < world; r++) if (weight[r] > weight[tail]) tail = r;
    return tail;
}

bool ds4_rows_table_tail(uint32_t world, uint32_t total, uint32_t align, uint32_t min_rows,
                         const ds4_rows_plan *plan, uint32_t *tail_rank, uint32_t *row0, uint32_t *rows) {
    if (world < 2u || world > DS4_ROWS_MAX_WORLD || total < world * min_rows) return false;
    uint32_t weight[DS4_ROWS_MAX_WORLD] = {0};
    rows_launch_weights(world, total, align, weight);
    const uint32_t tail = rows_launch_tail(world, weight, *tail_rank);
    *tail_rank = tail;
    if (plan) for (uint32_t r = 0; r < world; r++) weight[r] = plan->weight[r];
    uint32_t order[DS4_ROWS_MAX_WORLD], k = 0;
    for (uint32_t r = 0; r < world; r++) if (r != tail) order[k++] = r;
    order[k] = tail;
    return rows_cut(world, total, align, min_rows, order, weight, row0, rows) && rows[tail] >= min_rows;
}

typedef char rows_carry_fits_the_barrier[sizeof(ds4_rows_carry) <= DS4_TP_AGREE_CARRY_MAX ? 1 : -1];

static struct {
    uint32_t world, lines;
    bool limits_said;
    bool last_valid;
    ds4_rows_plan ran, now, next;
    ds4_tp_rows_figures last[DS4_ROWS_MAX_WORLD];
} g_rows_follow;

bool ds4_rows_follow_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_TP_PREFILL_FOLLOW");
        on = v && v[0] && strcmp(v, "0") != 0;
    }
    return on != 0;
}

void ds4_rows_follow_bind(void) {
    memset(&g_rows_follow, 0, sizeof(g_rows_follow));
    ds4_gpu_tp_rows_plan_said(NULL);
}

const ds4_rows_plan *ds4_rows_follow_plan(bool next_chunk) {
    const ds4_rows_plan *plan = next_chunk ? &g_rows_follow.next : &g_rows_follow.now;
    return ds4_rows_follow_on() && g_rows_follow.world && plan->epoch ? plan : NULL;
}

void ds4_rows_follow_experts(uint32_t rank, uint32_t world, uint32_t n_expert, uint32_t *first, uint32_t *count) {
    const ds4_rows_plan *plan = ds4_rows_follow_plan(false);
    uint32_t held = 0, before = 0;
    for (uint32_t r = 0; plan && r < world && r < DS4_ROWS_MAX_WORLD; r++) {
        held += plan->experts[r];
        if (r < rank) before += plan->experts[r];
    }
    if (!plan || held != n_expert || rank >= world) {
        ds4_tp_expert_prefill_range(rank, world, n_expert, first, count);
        return;
    }
    *first = before;
    *count = plan->experts[rank];
}

void ds4_rows_follow_cut_by_launch(uint32_t world, uint32_t rows, const ds4_rows_plan *plan, const char *why) {
    if (g_rows_follow.lines++ >= DS4_ROWS_FOLLOW_LINES_A_PROMPT) return;
    char weights[48];
    ds4_rows_plan_weights_said(plan, world, weights, sizeof(weights));
    fprintf(stderr, "ds4-tp: balance prefill plan: a chunk of %u rows is cut by the launch's table, not by epoch %u's "
                    "rows weights %s of %u: %s\n",
            rows, plan->epoch, weights, (unsigned)DS4_ROWS_PLAN_WEIGHTS, why ? why : "the plan's cut is refused");
}

static void rows_follow_launch(const ds4_rows_follow_family *f, ds4_rows_plan *plan, ds4_rows_limits *limits) {
    uint32_t weight[DS4_ROWS_MAX_WORLD] = {0}, experts[DS4_ROWS_MAX_WORLD] = {0};
    const int phase = g_tp_dense_phase_prefill;
    g_tp_dense_phase_prefill = 1;
    rows_launch_weights(f->world, DS4_ROWS_PLAN_WEIGHTS, 1u, weight);
    g_tp_dense_phase_prefill = phase;
    const uint32_t tail = rows_launch_tail(f->world, weight, f->tail_rank);
    *limits = (ds4_rows_limits){.world = f->world, .n_expert = f->n_expert};
    for (uint32_t r = 0; r < f->world; r++) {
        uint32_t first = 0;
        if (!ds4_tp_prefill_rows_home()) ds4_tp_expert_prefill_range(r, f->world, f->n_expert, &first, &experts[r]);
        ds4_tp_expert_map_range(r, f->world, f->n_expert, &limits->window_first[r], &limits->window_count[r]);
        limits->floor_rows[r] = r == tail ? f->tail_floor_rows : f->rank_floor_rows;
    }
    ds4_rows_plan_launch(f->world, weight, experts, plan);
}

static void rows_follow_limits_differ(const ds4_rows_follow_family *f, const ds4_rows_limits *limits,
                                      uint32_t other) {
    if (g_rows_follow.limits_said) return;
    g_rows_follow.limits_said = true;
    char floors[96] = "", windows[192] = "";
    size_t floors_at = 0, windows_at = 0;
    for (uint32_t r = 0; r < f->world && floors_at < sizeof(floors) && windows_at < sizeof(windows); r++) {
        floors_at += (size_t)snprintf(floors + floors_at, sizeof(floors) - floors_at, "%s%u", r ? "," : "",
                                      limits->floor_rows[r]);
        windows_at += (size_t)snprintf(windows + windows_at, sizeof(windows) - windows_at, "%s%u+%u",
                                       r ? "," : "", limits->window_first[r], limits->window_count[r]);
    }
    fprintf(stderr, "ds4-tp: balance prefill plan: rank %u of %u keeps the split it holds: rank %u's limits are not "
                    "this rank's, whose ranks keep rows %s at least and run experts inside %s; the prefill follows "
                    "only where every rank is given the family's rows switches and DS4_TP_EXPERT_WINDOWS alike\n",
            f->rank, f->world, other, floors, windows);
}

static void rows_follow_costs_said(const uint64_t *ns, uint32_t world, char *out, size_t cap) {
    size_t at = 0;
    out[0] = '\0';
    for (uint32_t r = 0; r < world && at < cap; r++)
        at += (size_t)snprintf(out + at, cap - at, "%s%llu", r ? "," : "", (unsigned long long)ns[r]);
}

static void rows_follow_say(const ds4_rows_follow_family *f, const ds4_rows_plan *was, const ds4_rows_plan *plan,
                            const ds4_tp_rows_figures *mine, const ds4_rows_costs *costs) {
    char weights[48], experts[128], was_weights[48], was_experts[128], row_ns[176], expert_ns[176];
    ds4_rows_plan_weights_said(plan, f->world, weights, sizeof(weights));
    ds4_rows_plan_experts_said(plan, f->world, experts, sizeof(experts));
    ds4_rows_plan_weights_said(was, f->world, was_weights, sizeof(was_weights));
    ds4_rows_plan_experts_said(was, f->world, was_experts, sizeof(was_experts));
    rows_follow_costs_said(costs->row_ns, f->world, row_ns, sizeof(row_ns));
    rows_follow_costs_said(costs->expert_ns, f->world, expert_ns, sizeof(expert_ns));
    fprintf(stderr, "ds4-tp: balance prefill plan: rank %u of %u, epoch %u from chunk %u of the prompt: rows weights "
                    "%s of %u (were %s), prefill experts %s (were %s); by rank a row cost %s ns and an expert %s ns "
                    "a layer, over %u layers of %u rows\n",
            f->rank, f->world, plan->epoch, mine->chunk + 1u, weights, (unsigned)DS4_ROWS_PLAN_WEIGHTS, was_weights,
            experts, was_experts, row_ns, expert_ns, mine->layers, mine->total_rows);
    {
        char event[768];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "balance", "plan");
        ds4_json_uint(&j, "rank", f->rank);
        ds4_json_uint(&j, "world", f->world);
        ds4_json_uint(&j, "epoch", plan->epoch);
        ds4_json_uint(&j, "chunk", mine->chunk + 1u);
        ds4_json_text(&j, "weights", weights);
        ds4_json_uint(&j, "weightsOf", (unsigned)DS4_ROWS_PLAN_WEIGHTS);
        ds4_json_text(&j, "experts", experts);
        ds4_json_uint(&j, "layers", mine->layers);
        ds4_json_uint(&j, "rows", mine->total_rows);
        ds4_json_send(&j);
    }
}

static void rows_follow_note(const ds4_rows_plan *plan, uint32_t world) {
    char weights[48], experts[128], said[192];
    ds4_rows_plan_weights_said(plan, world, weights, sizeof(weights));
    ds4_rows_plan_experts_said(plan, world, experts, sizeof(experts));
    if (plan->epoch)
        snprintf(said, sizeof(said), "epoch %u: rows weights %s of %u, prefill experts %s",
                 plan->epoch, weights, (unsigned)DS4_ROWS_PLAN_WEIGHTS, experts);
    else snprintf(said, sizeof(said), "epoch 0, the launch's tables");
    ds4_gpu_tp_rows_plan_said(said);
    ds4_gpu_tp_rows_plan_fields(plan->epoch, weights, experts);
}

bool ds4_rows_follow_chunk(const ds4_rows_follow_family *f, uint32_t *agreed) {
    const uint32_t world = f->world, me = f->rank;
    if (world < 2u || world > DS4_ROWS_MAX_WORLD || me >= world) return false;
    ds4_rows_plan launch;
    ds4_rows_limits limits;
    rows_follow_launch(f, &launch, &limits);
    if (g_rows_follow.world != world) {
        g_rows_follow.world = world;
        g_rows_follow.now = g_rows_follow.next = launch;
        if (ds4_tp_prefill_rows_home()) g_rows_follow.last_valid = false;
    }
    g_rows_follow.ran = g_rows_follow.now;
    g_rows_follow.now = g_rows_follow.next;
    const ds4_rows_plan *now = &g_rows_follow.now;
    const ds4_rows_plan was = *now;
    ds4_rows_carry mine, by_rank[DS4_ROWS_MAX_WORLD];
    memset(&mine, 0, sizeof(mine));
    memset(by_rank, 0, sizeof(by_rank));
    ds4_gpu_tp_rows_chunk_take(&mine.figures);
    mine.figures.experts = g_rows_follow.ran.experts[me];
    mine.plan = *now;
    if (!mine.figures.chunk) g_rows_follow.lines = 0;
    mine.limits = ds4_rows_limits_word(&limits);
    by_rank[me] = mine;
    if (!ds4_gpu_tp_agree_min_carry(agreed, &mine, by_rank, sizeof(mine))) return false;
    char said[640];
    if (!ds4_rows_carry_agrees(by_rank, world, me, said, sizeof(said))) {
        fprintf(stderr, "ds4-tp: %s: the world stops before a gate is sized from either\n", said);
        ds4_gpu_tp_world_fail();
        return false;
    }
    uint32_t experts[DS4_ROWS_MAX_WORLD] = {0}, held = 0;
    ds4_tp_rows_figures figures[DS4_ROWS_MAX_WORLD];
    for (uint32_t r = 0; r < world; r++) {
        experts[r] = now->experts[r];
        held += experts[r];
        figures[r] = by_rank[r].figures;
    }
    const ds4_tp_rows_figures *plan_figures = figures;
    ds4_tp_rows_figures rule[DS4_ROWS_MAX_WORLD];
    if (ds4_tp_prefill_rows_home()) {
        memcpy(rule, figures, world * sizeof(rule[0]));
        if (g_rows_follow.last_valid) {
            for (uint32_t r = 0; r < world; r++) {
                const ds4_tp_rows_figures *held_f = &g_rows_follow.last[r];
                if (held_f->chunk + 1u != figures[r].chunk || held_f->layers < DS4_ROWS_FOLLOW_MIN_LAYERS ||
                    held_f->total_rows != figures[r].total_rows || !held_f->own_row_layers ||
                    !figures[r].own_row_layers || !figures[r].layers) continue;
                const uint64_t was_us = (uint64_t)held_f->handoff_us + held_f->stages_us;
                const uint64_t now_us = (uint64_t)figures[r].handoff_us + figures[r].stages_us;
                const uint64_t was_cost = was_us * held_f->layers / held_f->own_row_layers;
                const uint64_t now_cost = now_us * figures[r].layers / figures[r].own_row_layers;
                if (was_cost <= now_cost) continue;
                const uint64_t want_us =
                    (was_cost * figures[r].own_row_layers + figures[r].layers - 1u) / figures[r].layers;
                if (want_us > now_us && want_us - figures[r].stages_us <= UINT32_MAX)
                    rule[r].handoff_us = (uint32_t)(want_us - figures[r].stages_us);
            }
        }
        memcpy(g_rows_follow.last, figures, world * sizeof(g_rows_follow.last[0]));
        g_rows_follow.last_valid = true;
        plan_figures = rule;
    }
    if (!ds4_gpu_tp_set_prefill_expert_plan(now->epoch && held ? experts : NULL, world)) {
        ds4_gpu_tp_world_fail();
        return false;
    }
    ds4_rows_costs costs;
    uint32_t other = me;
    if (!ds4_rows_limits_agree(by_rank, world, me, &other)) rows_follow_limits_differ(f, &limits, other);
    else {
        const bool moved = ds4_rows_plan_next(now, plan_figures, &limits, &g_rows_follow.next, &costs);
        if (moved && g_rows_follow.lines++ < DS4_ROWS_FOLLOW_LINES_A_PROMPT)
            rows_follow_say(f, &was, &g_rows_follow.next, &mine.figures, &costs);
    }
    if (ds4_tp_prefill_rows_home()) g_rows_follow.now = g_rows_follow.next;
    rows_follow_note(&g_rows_follow.next, world);
    return true;
}

static uint64_t rows_gate(uint32_t il, uint32_t peer, uint32_t rows, const ds4_gpu_tensor *out, uint64_t out_bytes,
                          ds4_gpu_tensor *in, uint64_t in_bytes, uint32_t stage) {
    return ds4_gpu_tp_big_gate_publish_kind(il, DS4_TP_GATE_FFN, rows ? rows : 1u, out, out_bytes, in, in_bytes,
                                            DS4_TP_BIG_SHAPE_PEER | DS4_TP_BIG_SHAPE_ROWS | stage | (peer << 8));
}

uint64_t ds4_rows_peer_gate(uint32_t il, uint32_t peer, uint32_t rows,
                            const ds4_gpu_tensor *out, uint64_t out_bytes,
                            ds4_gpu_tensor *in, uint64_t in_bytes) {
    return rows_gate(il, peer, rows, out, out_bytes, in, in_bytes, 0u);
}

bool ds4_rows_gather(uint32_t il, uint32_t world, uint32_t me, uint32_t to, const uint32_t *first,
                     const uint32_t *count, ds4_gpu_tensor *t, uint64_t row_bytes) {
    if (world < 2u || world > DS4_ROWS_MAX_WORLD || me >= world || to > world || !t || !row_bytes) return false;
    uint64_t seqs[DS4_ROWS_MAX_WORLD] = {0};
    for (uint32_t p = 0; p < world; p++) {
        if (p == me) continue;
        const bool send = (to == world || to == p) && count[me];
        const bool recv = (to == world || to == me) && count[p];
        if (!send && !recv) continue;
        const uint64_t out_bytes = send ? (uint64_t)count[me] * row_bytes : 0;
        const uint64_t in_bytes = recv ? (uint64_t)count[p] * row_bytes : 0;
        ds4_gpu_tensor *out = send ? ds4_gpu_tensor_view(t, (uint64_t)first[me] * row_bytes, out_bytes) : NULL;
        ds4_gpu_tensor *in = recv ? ds4_gpu_tensor_view(t, (uint64_t)first[p] * row_bytes, in_bytes) : NULL;
        seqs[p] = (out || !send) && (in || !recv) ? ds4_rows_peer_gate(il, p, 1u, out, out_bytes, in, in_bytes) : 0;
        ds4_gpu_tensor_free(out);
        ds4_gpu_tensor_free(in);
        if (!seqs[p]) return false;
    }
    for (uint32_t p = 0; p < world; p++)
        if (seqs[p] && !ds4_gpu_tp_big_gate_wait_seq(seqs[p])) return false;
    return true;
}

bool ds4_rows_trail_push(ds4_rows_trail *t, uint64_t seq, uint32_t il, uint32_t peer, uint32_t kind) {
    if (!seq) return false;
    if (t->n >= DS4_ROWS_TRAIL_CAP) {
        fprintf(stderr, "ds4: TP rows by rank: too many trailing gates\n");
        return false;
    }
    t->item[t->n].seq = seq;
    t->item[t->n].il = il;
    t->item[t->n].peer = peer;
    t->item[t->n].kind = kind;
    t->n++;
    return true;
}

bool ds4_rows_chain_receive(uint32_t il, uint32_t me, ds4_gpu_tensor *in, uint64_t bytes, uint64_t *seq) {
    *seq = 0;
    if (me == 0u) return true;
    *seq = ds4_rows_peer_gate(il, me - 1u, 1u, NULL, 0, in, bytes);
    return *seq != 0;
}

bool ds4_rows_chain_send(uint32_t il, uint32_t world, uint32_t me, const ds4_gpu_tensor *out, ds4_gpu_tensor *final_in,
                         uint64_t bytes, ds4_rows_trail *trail, uint32_t kind) {
    if (me + 1u < world && !ds4_rows_peer_gate(il, me + 1u, 1u, out, bytes, NULL, 0)) return false;
    for (uint32_t p = 0; p < world; p++) {
        if (p == me) continue;
        uint64_t seq = 0;
        if (me == world - 1u) seq = ds4_rows_peer_gate(il, p, 1u, out, bytes, NULL, 0);
        else if (p == world - 1u) seq = ds4_rows_peer_gate(il, p, 1u, NULL, 0, final_in, bytes);
        else continue;
        if (!ds4_rows_trail_push(trail, seq, il, p, kind)) return false;
    }
    return true;
}

static uint32_t rows_ffn_rank_at(const ds4_rows_ffn_ops *o, uint32_t k) {
    if (o->order == DS4_ROWS_FFN_RANK_ORDER) return k;
    return k + 1u < o->world ? (k < o->me ? k : k + 1u) : o->me;
}

static uint64_t rows_ffn_gate(uint32_t il, const ds4_rows_ffn_ops *o, uint32_t p, uint32_t nm, uint32_t total,
                              bool partial, const ds4_gpu_tensor *out, uint64_t out_bytes,
                              ds4_gpu_tensor *in, uint64_t in_bytes) {
    const uint64_t seq = rows_gate(il, p, o->gate_rows(o->ctx, p, partial), out, out_bytes, in, in_bytes,
                                   partial ? DS4_TP_BIG_SHAPE_ROWS_PARTIAL : DS4_TP_BIG_SHAPE_ROWS_MIX);
    if (seq) ds4_gpu_tp_rows_gate_mark(seq, nm, total, o->tail_min_rows, o->rank_min_rows);
    return seq;
}

static bool rows_ffn_partial(uint32_t il, const ds4_rows_ffn_ops *o, uint32_t p, uint32_t nm, uint32_t total,
                             bool runs_here, uint64_t *part_seq) {
    const uint32_t np = o->rows_of(o->ctx, p);
    const bool from_peer = o->runs_experts(o->ctx, p);
    if (!(runs_here && np) && !(from_peer && nm)) return true;
    if (runs_here && np && o->partial_ready && !o->partial_ready(o->ctx, p)) return false;
    ds4_gpu_tensor *out = runs_here && np ? o->partial_out(o->ctx, p) : NULL;
    ds4_gpu_tensor *in = from_peer && nm ? o->partial_in(o->ctx, p) : NULL;
    part_seq[p] = (out || !runs_here || !np) && (in || !from_peer || !nm)
        ? rows_ffn_gate(il, o, p, nm, total, true,
                        out, runs_here ? (uint64_t)np * o->partial_row_bytes : 0,
                        in, from_peer ? (uint64_t)nm * o->partial_row_bytes : 0) : 0;
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(in);
    return part_seq[p] != 0;
}

static bool rows_idle_own_first_ms(double *min_ms) {
    static int set = -1;
    static double value;
    if (set < 0) {
        const char *env = getenv("DS4_TP_ROWS_IDLE_OWN_FIRST");
        char *end = NULL;
        const double v = env && env[0] ? strtod(env, &end) : -1.0;
        set = env && env[0] && !*end && isfinite(v) && v >= 0.0;
        value = set ? v : 0.0;
    }
    *min_ms = value;
    return set != 0;
}

static bool rows_ffn_own_first(uint32_t il, const ds4_rows_ffn_ops *o, uint32_t nm, bool runs_here) {
    double min_ms = 0.0, waited_ms = 0.0;
    if (o->order != DS4_ROWS_FFN_PEERS_FIRST || o->one_pass || !nm || !rows_idle_own_first_ms(&min_ms)) return false;
    bool waits = false;
    for (uint32_t p = 0; p < o->world && !waits; p++)
        waits = p != o->me && (runs_here ? o->rows_of(o->ctx, p) != 0u : o->runs_experts(o->ctx, p));
    if (!waits) return false;
    const bool own_first = ds4_gpu_tp_rows_last_mix_wait(&waited_ms) && waited_ms >= min_ms;
    ds4_gpu_tp_rows_order_note(own_first, min_ms);
    static bool said;
    if (own_first && !said) {
        said = true;
        fprintf(stderr, "ds4-tp: rows by rank: rank %u of %u takes its own rows first at layer %u: it waited %.3f ms "
                        "at the mix gates of the last layer by rank (DS4_TP_ROWS_IDLE_OWN_FIRST=%g)\n",
                o->me, o->world, il, waited_ms, min_ms);
    }
    return own_first;
}

bool ds4_rows_ffn(uint32_t il, const ds4_rows_ffn_ops *o, uint64_t *part_seq) {
    const uint32_t W = o->world, me = o->me, nm = o->rows_of(o->ctx, me);
    const bool runs_here = o->runs_experts(o->ctx, me);
    const bool own_first = rows_ffn_own_first(il, o, nm, runs_here);
    uint64_t mix_seq[DS4_ROWS_MAX_WORLD] = {0};
    uint32_t total = 0;
    for (uint32_t p = 0; p < W; p++) total += o->rows_of(o->ctx, p);
    if (o->input_ready && !o->input_ready(o->ctx)) return false;
    if (o->rows_home) {
        ds4_gpu_tp_rows_home_mark(nm, total, o->tail_min_rows, o->rank_min_rows);
        return !nm || o->experts(o->ctx, me);
    }
    for (uint32_t p = 0; p < W; p++) {
        if (p == me) continue;
        const uint32_t np = o->rows_of(o->ctx, p);
        const bool send = o->runs_experts(o->ctx, p);
        if (!(send && nm) && !(runs_here && np)) continue;
        ds4_gpu_tensor *out = send && nm ? o->input_view(o->ctx, me) : NULL;
        ds4_gpu_tensor *in = runs_here && np ? o->input_view(o->ctx, p) : NULL;
        mix_seq[p] = (out || !send || !nm) && (in || !runs_here || !np)
            ? rows_ffn_gate(il, o, p, nm, total, false,
                            out, send ? (uint64_t)nm * o->input_row_bytes : 0,
                            in, runs_here ? (uint64_t)np * o->input_row_bytes : 0) : 0;
        ds4_gpu_tensor_free(out);
        ds4_gpu_tensor_free(in);
        if (!mix_seq[p]) return false;
    }
    if (o->own_early && !o->own_early(o->ctx)) return false;
    if (o->one_pass) {
        for (uint32_t p = 0; p < W; p++) {
            if (p == me) continue;
            const uint32_t np = o->rows_of(o->ctx, p);
            if (!mix_seq[p] || (!np && runs_here)) continue;
            if (!ds4_gpu_tp_big_gate_wait_seq(mix_seq[p])) return false;
            if (runs_here && o->input_arrived && !o->input_arrived(o->ctx, p)) return false;
        }
        if (runs_here && !o->experts(o->ctx, W)) return false;
        for (uint32_t p = 0; p < W; p++)
            if (p != me && !rows_ffn_partial(il, o, p, nm, total, runs_here, part_seq)) return false;
        return true;
    }
    if (own_first && !o->experts(o->ctx, me)) return false;
    for (uint32_t k = 0; k < W; k++) {
        const uint32_t p = rows_ffn_rank_at(o, k);
        if (p == me) {
            if (!own_first && !o->experts(o->ctx, me)) return false;
            continue;
        }
        const uint32_t np = o->rows_of(o->ctx, p);
        const bool from_peer = o->runs_experts(o->ctx, p);
        if ((!runs_here && !from_peer) || (!np && !nm)) continue;
        if (mix_seq[p] && (np || !runs_here)) {
            if (!ds4_gpu_tp_big_gate_wait_seq(mix_seq[p])) return false;
            if (runs_here && ((o->input_arrived && !o->input_arrived(o->ctx, p)) || !o->experts(o->ctx, p)))
                return false;
        }
        if (!rows_ffn_partial(il, o, p, nm, total, runs_here, part_seq)) return false;
    }
    return true;
}

bool ds4_rows_ffn_sum(const ds4_rows_ffn_ops *o, ds4_gpu_tensor *own, uint32_t elems, uint64_t *part_seq) {
    const uint32_t W = o->world, me = o->me;
    bool any = false;
    for (uint32_t p = 0; p < W; p++) if (p != me && part_seq[p]) any = true;
    if (!any || !elems) return true;
    ds4_gpu_tensor *views[DS4_ROWS_MAX_WORLD] = {NULL};
    const ds4_gpu_tensor *acc = NULL;
    bool ok = true;
    for (uint32_t r = 0; ok && r < W; r++) {
        const ds4_gpu_tensor *part;
        if (r == me) {
            if (!o->own_partial_without_experts && !o->runs_experts(o->ctx, me)) continue;
            part = own;
        } else {
            const bool from_peer = o->runs_experts(o->ctx, r);
            if (!part_seq[r] || (!from_peer && !o->runs_experts(o->ctx, me))) continue;
            ok = ds4_gpu_tp_big_gate_wait_seq(part_seq[r]) != 0;
            part_seq[r] = 0;
            if (!from_peer) continue;
            if (ok && o->partial_arrived && !o->partial_arrived(o->ctx, r)) ok = false;
            views[r] = o->partial_sum ? o->partial_sum(o->ctx, r) : o->partial_in(o->ctx, r);
            if (!views[r]) ok = false;
            part = views[r];
        }
        if (!ok) break;
        if (!acc) {
            acc = part;
        } else {
            ds4_gpu_tensor *dst = r >= me ? own : views[0];
            ok = o->partial_add ? o->partial_add(o->ctx, dst, acc, part, elems)
                                : ds4_gpu_add_tensor(dst, acc, part, elems) != 0;
            acc = dst;
        }
    }
    const uint64_t elem_bytes = o->partial_elem_bytes ? o->partial_elem_bytes : sizeof(float);
    if (ok && acc && acc != own) ok = ds4_gpu_tensor_copy(own, 0, acc, 0, (uint64_t)elems * elem_bytes) != 0;
    for (uint32_t r = 0; r < W; r++) ds4_gpu_tensor_free(views[r]);
    return ok;
}

#ifdef __APPLE__
void ds4_gate_prefetch_rows(ds4_gate_prefetch *p, const ds4_tensor *t, uint64_t row0, uint64_t rows) {
    uint64_t row_bytes = 0;
    if (!t || t->ndim != 2u || p->n >= DS4_TP_PREFETCH_MAX || rows == 0 || row0 >= t->dim[1] ||
        rows > t->dim[1] - row0 || !tensor_nbytes(t->type, t->dim[0], &row_bytes)) return;
    p->offset[p->n] = t->abs_offset + row0 * row_bytes;
    p->bytes[p->n] = rows * row_bytes;
    p->n++;
}

void ds4_gate_prefetch_tensor(ds4_gate_prefetch *p, const ds4_tensor *t) {
    if (!t || p->n >= DS4_TP_PREFETCH_MAX || t->bytes == 0) return;
    p->offset[p->n] = t->abs_offset;
    p->bytes[p->n] = t->bytes;
    p->n++;
}

void ds4_gate_prefetch_set(const ds4_gate_prefetch *p, uint32_t gate, const ds4_model *m,
                           const char *family, bool verify_rows) {
    static bool said[2];
    if (!ds4_gpu_tp_gate_prefetch_plan(gate, m->map, m->size, p->offset, p->bytes, p->n) || p->n == 0 ||
        said[verify_rows]) return;
    said[verify_rows] = true;
    fprintf(stderr, "ds4: %s %s gates read ahead the weights their next phase takes from the model map "
                    "while they wait for the peer's partial (DS4_TP_DISABLE_GATE_PREFETCH=1 turns it off)\n",
            family, verify_rows ? "verify-rows" : "one-row");
}

ds4_rows_taped_result ds4_rows_taped(uint32_t n, ds4_rows_tape_row_fn encode_row, void *ctx) {
    if (n > DS4_ROWS_TAPED_MAX) return DS4_ROWS_TAPED_UNRECORDED;
    void *tapes[DS4_ROWS_TAPED_MAX] = {0};
    ds4_rows_taped_result result = DS4_ROWS_TAPED_REPLAYED;
    for (uint32_t r = 0; result == DS4_ROWS_TAPED_REPLAYED && r < n; r++) {
        if (!ds4_gpu_tape_begin_row(r)) {
            result = DS4_ROWS_TAPED_UNRECORDED;
            break;
        }
        const bool row_ok = encode_row(ctx, r);
        tapes[r] = ds4_gpu_tape_end();
        if (!row_ok) result = DS4_ROWS_TAPED_ROW_FAILED;
        else if (!tapes[r]) result = DS4_ROWS_TAPED_UNRECORDED;
    }
    if (result == DS4_ROWS_TAPED_REPLAYED && !ds4_gpu_tapes_replay(tapes, n)) result = DS4_ROWS_TAPED_REPLAY_FAILED;
    for (uint32_t r = 0; r < n; r++) ds4_gpu_tape_free(tapes[r]);
    return result;
}
#endif

ds4_gpu_tensor *metal_graph_tensor_row_view(
        const ds4_gpu_tensor *base,
        uint32_t          row,
        uint64_t          row_values) {
    if (!row_values || row_values > UINT64_MAX / sizeof(float)) return NULL;
    const uint64_t bytes = row_values * sizeof(float);
    if (row && bytes > UINT64_MAX / row) return NULL;
    return ds4_gpu_tensor_view(base, (uint64_t)row * bytes, bytes);
}

void ds4_rows_views_free(ds4_gpu_tensor **const *slots, size_t n) {
    for (size_t i = 0; i < n; i++) {
        ds4_gpu_tensor_free(*slots[i]);
        *slots[i] = NULL;
    }
}

bool ds4_rows_views_make(ds4_gpu_tensor **const *slots, ds4_gpu_tensor *const *bases, const uint64_t *row_values,
                         size_t n, uint32_t row) {
    bool ok = true;
    for (size_t i = 0; i < n; i++) {
        *slots[i] = bases[i] ? metal_graph_tensor_row_view(bases[i], row, row_values[i]) : NULL;
        ok = ok && (*slots[i] || !bases[i]);
    }
    if (!ok) ds4_rows_views_free(slots, n);
    return ok;
}

bool ds4_rows_logits_copy(ds4_gpu_tensor *const *logits, const ds4_gpu_tensor *batch_logits, uint32_t n) {
    const uint64_t bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    for (uint32_t r = 0; r < n; r++)
        if (!ds4_gpu_tensor_copy(logits[r], 0, batch_logits, (uint64_t)r * bytes, bytes)) return false;
    return true;
}

bool ds4_session_batch_read_logits(ds4_decode_item *items, int count, ds4_gpu_tensor *(*logits)(const ds4_session *s)) {
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!ds4_gpu_tensor_read(logits(s), 0, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float))) return false;
    }
    return true;
}

void ds4_session_batch_say_once(bool *said, const char *fmt, ...) {
    if (*said) return;
    *said = true;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}
#endif
