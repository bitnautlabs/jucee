#include "../models/hy4/ds4_hy4.c"
#include <assert.h>
#include <sys/wait.h>
#include <unistd.h>

enum { TRUNK = 42, DENSE = 1, EMBD = 3072, MAX_GATES = 256, POOL = 65536 };

ds4_shape g_ds4_shape;

typedef struct {
    uint32_t layer, gate, kind, rows, shape, role;
    uint32_t command, expert_entry;
    uint64_t bytes, tag;
    const ds4_gpu_tensor *out;
} fired_gate;

static fired_gate g_fired[MAX_GATES];
static uint32_t g_n_fired;
static const ds4_gpu_tensor *g_pair_x, *g_pair_sel, *g_pair_wts, *g_router_sel, *g_router_wts, *g_latent_out;
static const ds4_tensor *g_latent_down, *g_latent_up, *g_shared_down;
static const ds4_gpu_tensor *g_up_in, *g_shared_down_in;
static uint32_t g_up_projections, g_exact_to_f32, g_expert_entry, g_joins, g_joined, g_mids, g_swiglus;
static uint32_t g_join_rows_max = 8u;
static ds4_gpu_tensor g_tensor_pool[POOL];
static const ds4_gpu_tensor *g_tensor_base[POOL];
static uint64_t g_tensor_off[POOL];
static uint32_t g_pool_used;
static bool g_commands_active, g_agree_fail, g_native_leader;
static uint32_t g_begins, g_ends, g_waits, g_agreements, g_local_cap, g_peer_cap;
ds4_tp *g_tp_block_ctx;
static uint32_t g_win_begins, g_win_ends, g_win_rows, g_win_form, g_win_n_slots;
static uint32_t g_win_slots[MAX_GATES], g_win_slot_rows[MAX_GATES];
static bool g_win_open, g_win_fail_begin, g_win_commands_active_at_end;

static ds4_gpu_tensor *pool_take(const ds4_gpu_tensor *base, uint64_t off, uint64_t bytes) {
    assert(g_pool_used < POOL);
    g_tensor_pool[g_pool_used] = (ds4_gpu_tensor){.bytes = bytes};
    g_tensor_base[g_pool_used] = base;
    g_tensor_off[g_pool_used] = off;
    return &g_tensor_pool[g_pool_used++];
}

static const ds4_gpu_tensor *base_of(const ds4_gpu_tensor *t) {
    return g_tensor_base[t - g_tensor_pool];
}

static uint64_t off_of(const ds4_gpu_tensor *t) {
    return g_tensor_off[t - g_tensor_pool];
}

static void fire(uint32_t layer, uint32_t gate, uint32_t kind, uint32_t rows, uint32_t shape, uint64_t bytes,
                 const ds4_gpu_tensor *out, uint32_t role, uint64_t tag) {
    assert(g_n_fired < MAX_GATES);
    g_fired[g_n_fired++] = (fired_gate){layer, gate, kind, rows, shape, role, g_begins, g_expert_entry,
                                      bytes, tag, out};
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) { return pool_take(NULL, 0, bytes); }
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    return pool_take(base, offset, bytes);
}
ds4_gpu_tensor *metal_graph_tensor_row_view(const ds4_gpu_tensor *base, uint32_t row, uint64_t row_values) {
    return pool_take(base, (uint64_t)row * row_values * sizeof(float), row_values * sizeof(float));
}
bool ds4_gpu_matmul_rows_exact_takes(uint32_t weight_type, uint64_t in_dim) {
    (void)in_dim;
    return g_native_leader && weight_type == DS4_TENSOR_Q8_0;
}
int ds4_gpu_matmul_rows_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t weight_type, uint64_t in_dim, uint64_t out_dim,
                                     const ds4_gpu_tensor *x, uint32_t n_rows, bool joined) {
    assert(ds4_gpu_matmul_rows_exact_takes(weight_type, in_dim) && !joined);
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
}
int ds4_gpu_matmul_q8_0_batch_rows_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                          uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                          const ds4_gpu_tensor *x, uint32_t n_rows) {
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
}
int ds4_gpu_matmul_q6_K_batch_rows_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                          uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                          const ds4_gpu_tensor *x, uint32_t n_rows, bool joined) {
    (void)joined;
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
}
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor) { (void)tensor; }
static bool g_fail_tensor_read, g_fail_pool_carry;
int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes) {
    (void)tensor; (void)offset;
    if (g_fail_tensor_read) return 0;
    if (data && bytes) memset(data, 0, (size_t)bytes);
    return 1;
}
void ds4_draft_head_free(ds4_draft_head *h) { (void)h; }
bool ds4_draft_head_load(ds4_draft_head *h, const ds4_model *m, const ds4_tensor *w, const ds4_vocab *vocab,
                         const char *gather_path, const char *who, bool (*fits)(uint64_t)) {
    (void)h; (void)m; (void)w; (void)vocab; (void)gather_path; (void)who; (void)fits;
    return false;
}
ds4_gpu_tensor *ds4_draft_head_q4(const ds4_model *m, const ds4_tensor *w, const char *who) {
    (void)m; (void)w; (void)who;
    return NULL;
}
bool ds4_draft_head_argmax(const ds4_draft_head *h, ds4_gpu_tensor *out_token, ds4_gpu_tensor *scores,
                           ds4_gpu_tensor *partials, uint32_t in_dim, const ds4_gpu_tensor *x) {
    (void)h; (void)out_token; (void)scores; (void)partials; (void)in_dim; (void)x;
    return false;
}
int ds4_gpu_core_matvec_q4_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x) {
    (void)out; (void)w; (void)in_dim; (void)out_dim; (void)x;
    return 0;
}
double ds4_bytes_to_gib(uint64_t bytes) { return (double)bytes / 1073741824.0; }
ds4_tensor *model_find_tensor(const ds4_model *m, const char *name) { (void)m; (void)name; return NULL; }
uint32_t ds4_tp_world(const ds4_tp *tp) { return (uint32_t)(uintptr_t)tp; }

static uint8_t g_expert_offers[DS4_TP_SHARE_SLOTS][TRUNK - DENSE];
static uint32_t g_offer_rank;

int ds4_tp_agree_min_u32_carry(ds4_tp *tp, uint32_t *value, const void *mine, void *by_rank, size_t len) {
    assert(*value == 0u && len == HY4_N_TRUNK - DENSE && len <= sizeof(g_expert_offers[0]));
    memcpy(g_expert_offers[g_offer_rank], mine, len);
    for (uint32_t r = 0; r < ds4_tp_world(tp); r++)
        memcpy((uint8_t *)by_rank + r * len, g_expert_offers[r], len);
    return 1;
}
uint64_t ds4_tp_slab_bytes_for_link(const ds4_tp *tp) {
    return ds4_tp_slab_layout_bytes(TRUNK + 1u, EMBD, 13824u, ds4_tp_world(tp) - 1u);
}
void ds4_context_memory_add_scratch(ds4_context_memory *mem, uint64_t own, uint64_t shared) {
    mem->scratch_bytes += own + shared;
    mem->total_bytes += own + shared;
    mem->shared_scratch_bytes += shared;
}
bool ds4_tp_rows_take_flag_gate(uint32_t n_tokens) { return n_tokens >= 1u && n_tokens <= DS4_TP_BATCH_MAX_ROWS; }
bool ds4_tp_slot_copy(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes) {
    (void)dst; (void)src; (void)bytes;
    return true;
}
bool ds4_env_flag(const char *name, bool dflt) { (void)name; return dflt; }
bool ds4_engine_layer_slice(const ds4_engine *e, uint32_t n_layers, uint32_t *start, uint32_t *end, char *why,
                            size_t whylen) {
    (void)e; (void)n_layers; (void)start; (void)end; (void)why; (void)whylen;
    return false;
}
void ds4_rows_ahead_pair_join(ds4_rows_ahead_pair *pair) { (void)pair; }
bool ds4_rows_ahead_join(ds4_rows_ahead *ahead, bool cancel) {
    (void)ahead; (void)cancel;
    return true;
}
ds4_disk_rows_client *ds4_disk_rows_leader(void) { return NULL; }
bool ds4_disk_rows_tables_remote(void) { return false; }
bool ds4_steering_on(const ds4_steering *st, bool attn) {
    (void)st; (void)attn;
    return false;
}
bool ds4_steering_apply(const ds4_steering *st, ds4_gpu_tensor *x, uint32_t il, uint32_t rows,
                        bool attn, bool bf16_round) {
    (void)st; (void)x; (void)il; (void)rows; (void)attn; (void)bf16_round;
    return true;
}
const uint8_t *tensor_expert_bytes(const ds4_model *m, const ds4_tensor *t, uint32_t il, uint64_t *in,
                                   uint64_t *out, uint64_t *row_bytes) {
    (void)m; (void)t; (void)il;
    *in = *out = HY4_N_FF_EXP;
    *row_bytes = 1632;
    return NULL;
}
void ds4_tp_dense_split(uint32_t rank, uint32_t world, uint32_t units, uint32_t align, uint32_t *first,
                        uint32_t *count) {
    (void)align;
    *first = units * rank / world;
    *count = units * (rank + 1u) / world - *first;
}
int ds4_gpu_begin_commands(void) {
    assert(!g_commands_active);
    g_commands_active = true;
    g_begins++;
    return 1;
}
int ds4_gpu_end_commands(void) {
    assert(g_commands_active);
    g_commands_active = false;
    g_ends++;
    return 1;
}
int ds4_gpu_commands_active(void) { return g_commands_active ? 1 : 0; }
int ds4_gpu_concurrent_group_begin(void) { return 0; }
void ds4_gpu_concurrent_group_end(int token) { (void)token; }
int ds4_gpu_quality_mode(void) { return 0; }
int ds4_tp_batch_block_begin_slot_rows(ds4_tp *tp, uint32_t rows, const uint32_t *slots, const uint32_t *slot_rows,
                                       uint32_t n_slots, uint32_t rows_form) {
    assert(tp && tp == g_tp_block_ctx && !g_win_open && n_slots > 0u && n_slots <= MAX_GATES);
    g_win_begins++;
    if (g_win_fail_begin) return 0;
    g_win_open = true;
    g_win_rows = rows;
    g_win_form = rows_form;
    g_win_n_slots = n_slots;
    memcpy(g_win_slots, slots, (size_t)n_slots * sizeof(*slots));
    for (uint32_t i = 0; i < n_slots; i++) g_win_slot_rows[i] = slot_rows ? slot_rows[i] : rows;
    return 1;
}
int ds4_tp_batch_block_end(ds4_tp *tp) {
    assert(tp && tp == g_tp_block_ctx && g_win_open);
    g_win_commands_active_at_end = g_commands_active;
    g_win_open = false;
    g_win_ends++;
    return 1;
}
int ds4_gpu_wait_committed(void) {
    assert(!g_commands_active);
    g_waits++;
    return 1;
}
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
bool ds4_batch_gpu_argmax_wanted(const ds4_decode_item *items, int count, const ds4_engine *e) {
    (void)items; (void)count; (void)e;
    return false;
}
bool ds4_session_publish_batch_argmax(ds4_session *s, int token) {
    (void)s; (void)token;
    return false;
}
void ds4_session_publish_batch_host_logits(ds4_session *s) {
    if (s) s->logits_behind = false;
}
#endif
int ds4_gpu_core_argmax_rows_tensor(ds4_gpu_tensor *out_idx, const ds4_gpu_tensor *logits,
                                    uint32_t n_vocab, uint32_t n_rows) {
    (void)out_idx; (void)logits; (void)n_vocab; (void)n_rows;
    return 1;
}
int ds4_gpu_tp_agree_min_u32(uint32_t *rows) {
    assert(g_commands_active && g_n_fired == 0u);
    g_agreements++;
    g_local_cap = *rows;
    if (g_agree_fail) return 0;
    if (*rows > g_peer_cap) *rows = g_peer_cap;
    return 1;
}
int ds4_gpu_synchronize(void) { return g_commands_active ? ds4_gpu_end_commands() : 1; }
int ds4_gpu_tp_failed(void) { return 0; }
bool ds4_session_is_cpu(const ds4_session *s) { (void)s; return false; }
bool ds4_tp_failed(const ds4_tp *tp) { (void)tp; return false; }
void ds4_tp_mark_failed(ds4_tp *tp) { (void)tp; }
int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos) {
    (void)tp; (void)session_id; (void)pos;
    return 1;
}
int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items, uint32_t count) {
    (void)tp; (void)items; (void)count;
    return 1;
}
int ds4_tp_leader_wait_command_ack(ds4_tp *tp, uint64_t session_id, const char *operation,
                                   char *err, size_t errlen) {
    (void)tp; (void)session_id; (void)operation; (void)err; (void)errlen;
    return 1;
}

int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate) {
    fire(layer, gate, 0, 1, 0, 0, NULL, DS4_TP_ROLE_BOTH, 0);
    return 1;
}
int ds4_gpu_tp_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t role, uint64_t tag) {
    fire(layer, gate, 0, 1, 0, 0, NULL, role, tag);
    return 1;
}
int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t gate, uint32_t rows) {
    fire(layer, gate, 1, rows, 0, 0, NULL, DS4_TP_ROLE_BOTH, 0);
    return 1;
}
int ds4_gpu_tp_batch_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t rows, uint32_t role, uint64_t tag) {
    fire(layer, gate, 1, rows, 0, 0, NULL, role, tag);
    return 1;
}
int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows, const ds4_gpu_tensor *out_t, ds4_gpu_tensor *in_t,
                               uint64_t bytes, uint32_t shape) {
    (void)in_t;
    const uint32_t gate = (shape & 0x0fu) == DS4_TP_BIG_SHAPE_SELECT ? DS4_TP_GATE_SELECT :
                          shape & DS4_TP_BIG_SHAPE_HY4_EXACT ? DS4_TP_GATE_FFN : DS4_TP_GATE_ATTN;
    fire(layer, gate, 2, rows, shape, bytes, out_t, DS4_TP_ROLE_BOTH, 0);
    return 1;
}

int ds4_gpu_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                               uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                               const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)model_map; (void)model_size; (void)in_dim; (void)out_dim; (void)x; (void)n_tok;
    if (weight_offset == g_latent_down->abs_offset) g_latent_out = out;
    if (weight_offset == g_latent_up->abs_offset) {
        g_up_projections++;
        g_up_in = x;
    }
    if (weight_offset == g_shared_down->abs_offset) g_shared_down_in = x;
    return 1;
}
int ds4_gpu_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                              uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_tok;
    return 1;
}
int ds4_gpu_matmul_f16_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                              uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                              const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_tok;
    return 0;
}
int ds4_gpu_matmul_quant_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                uint64_t weight_offset, uint32_t weight_type, uint64_t in_dim, uint64_t out_dim,
                                const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim;
    (void)out_dim; (void)x; (void)n_tok;
    return weight_type == DS4_TENSOR_Q4_K ? 1 : 0;
}
int ds4_gpu_matmul_q8_0_exact_nax_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                         uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                         const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_tok;
    return 0;
}
int ds4_gpu_core_matmul_bf16_decode_rows_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                                uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                                                const ds4_gpu_tensor *x, uint32_t n_rows) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_rows;
    return 0;
}
int ds4_gpu_core_matmul_bf16_multi_rows_tensor(const ds4_gpu_matvec_item *items, int count, uint32_t n_rows,
                                               const void *model_map, uint64_t model_size) {
    (void)items; (void)count; (void)n_rows; (void)model_map; (void)model_size;
    return 0;
}
uint32_t ds4_gpu_verify_rows_exact(void) { return 0; }
int ds4_gpu_matmul_f32_rows_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                         uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
                                         const ds4_gpu_tensor *x, uint64_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_tok;
    return 0;
}
int ds4_gpu_core_matmul_bf16(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset,
                             uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x, uint32_t n_rows) {
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_rows;
    return 0;
}
int ds4_gpu_rms_norm_plain_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n, uint32_t rows,
                                       float eps) {
    (void)out; (void)x; (void)n; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_rms_norm_weight_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map,
                                        uint64_t model_size, uint64_t weight_offset, uint32_t n, uint32_t rows,
                                        float eps) {
    (void)out; (void)x; (void)model_map; (void)model_size; (void)weight_offset; (void)n; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_hy4_hc_pre_tensor(ds4_gpu_tensor *split, const ds4_gpu_tensor *mix, const void *model_map,
                              uint64_t model_size, uint64_t scale_offset, uint64_t base_offset,
                              uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    (void)split; (void)mix; (void)model_map; (void)model_size; (void)scale_offset; (void)base_offset;
    (void)n_embd; (void)n_hc; (void)rows;
    return 1;
}
int ds4_gpu_hy4_hc_post_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *value, const ds4_gpu_tensor *split,
                               const ds4_gpu_tensor *fn, const ds4_gpu_tensor *scale, const ds4_gpu_tensor *base,
                               uint32_t n_embd, uint32_t n_hc, uint32_t rows) {
    (void)hc; (void)value; (void)split; (void)fn; (void)scale; (void)base; (void)n_embd; (void)n_hc; (void)rows;
    return 1;
}
int ds4_gpu_hc_weighted_sum_rows_tensor(ds4_gpu_tensor *out, uint64_t out_row_stride,
                                        const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *weights,
                                        uint64_t weight_row_stride, uint32_t n_embd, uint32_t n_hc,
                                        uint32_t n_rows) {
    (void)out; (void)out_row_stride; (void)residual_hc; (void)weights; (void)weight_row_stride; (void)n_embd;
    (void)n_hc; (void)n_rows;
    return 1;
}
int ds4_gpu_swiglu_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t n,
                          float clamp, float weight) {
    (void)out; (void)gate; (void)up; (void)n; (void)clamp; (void)weight;
    g_swiglus++;
    return 1;
}
int ds4_gpu_add_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t n) {
    (void)out; (void)a; (void)b; (void)n;
    return 1;
}
bool ds4_gpu_matmul_join_decode_takes(const ds4_gpu_matvec_join_item *items, int count, uint64_t in_dim) {
    (void)items; (void)in_dim;
    return count >= 1 && count <= 4;
}
int ds4_gpu_matmul_join_decode_tensor(const ds4_gpu_matvec_join_item *items, int count, const void *model_map,
                                      uint64_t model_size, uint64_t in_dim, const ds4_gpu_tensor *x) {
    (void)model_map; (void)model_size; (void)in_dim;
    for (int i = 0; i < count; i++) {
        const ds4_gpu_tensor *in = items[i].x ? items[i].x : x;
        if (items[i].weight_offset == g_latent_down->abs_offset) g_latent_out = items[i].out;
        if (items[i].weight_offset == g_latent_up->abs_offset) {
            g_up_projections++;
            g_up_in = in;
        }
        if (items[i].weight_offset == g_shared_down->abs_offset) g_shared_down_in = in;
    }
    g_joins++;
    g_joined += (uint32_t)count;
    return 1;
}
bool ds4_gpu_matmul_join_rows_takes(const ds4_gpu_matvec_join_item *items, int count, uint64_t in_dim,
                                    uint32_t n_rows) {
    (void)items; (void)in_dim;
    return count >= 2 && count <= 4 && n_rows >= 2u && n_rows <= g_join_rows_max;
}
int ds4_gpu_matmul_join_rows_tensor(const ds4_gpu_matvec_join_item *items, int count, const void *model_map,
                                    uint64_t model_size, uint64_t in_dim, const ds4_gpu_tensor *x, uint32_t n_rows) {
    (void)n_rows;
    return ds4_gpu_matmul_join_decode_tensor(items, count, model_map, model_size, in_dim, x);
}
int ds4_gpu_shared_mid_swiglu_q8_0_tensor(ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
                                          uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim,
                                          uint64_t out_dim, const ds4_gpu_tensor *x, float clamp) {
    (void)mid; (void)model_map; (void)model_size; (void)gate_offset; (void)up_offset; (void)in_dim; (void)out_dim;
    (void)x; (void)clamp;
    g_mids++;
    return 1;
}
int ds4_gpu_hy4_kv_norm_tensor(ds4_gpu_tensor *latent, ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv,
                               const void *model_map, uint64_t model_size, uint64_t weight_offset,
                               uint32_t latent_w, uint32_t rot_w, uint32_t rows, float eps) {
    (void)latent; (void)rot; (void)kv; (void)model_map; (void)model_size; (void)weight_offset;
    (void)latent_w; (void)rot_w; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_hy4_hc_read_norm_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *normed, const ds4_gpu_tensor *hc,
                                    const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t rows,
                                    float eps) {
    (void)pre; (void)normed; (void)hc; (void)split; (void)model_map; (void)model_size; (void)weight_offset;
    (void)n_embd; (void)n_hc; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_hy4_hc_pre_read_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                   ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                   uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                   uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                   uint32_t rows, float rms_eps) {
    (void)split; (void)pre; (void)normed; (void)part; (void)hc; (void)model_map; (void)model_size;
    (void)fn_offset; (void)scale_offset; (void)base_offset; (void)norm_offset; (void)n_embd; (void)n_hc;
    (void)rows; (void)rms_eps;
    return 1;
}
int ds4_gpu_hy4_hc_read_mixed_tensor(ds4_gpu_tensor *split, ds4_gpu_tensor *pre, ds4_gpu_tensor *normed,
                                     const ds4_gpu_tensor *part, const ds4_gpu_tensor *hc, const void *model_map,
                                     uint64_t model_size, uint64_t fn_offset, uint64_t scale_offset,
                                     uint64_t base_offset, uint64_t norm_offset, uint32_t n_embd, uint32_t n_hc,
                                     uint32_t rows, float rms_eps) {
    (void)split; (void)pre; (void)normed; (void)part; (void)hc; (void)model_map; (void)model_size;
    (void)fn_offset; (void)scale_offset; (void)base_offset; (void)norm_offset; (void)n_embd; (void)n_hc;
    (void)rows; (void)rms_eps;
    return 1;
}
int ds4_gpu_hy4_norm_hc_post_mix_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                        const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                        const ds4_gpu_tensor *split, const void *model_map, uint64_t model_size,
                                        uint64_t weight_offset, uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc,
                                        uint32_t rows, float eps) {
    (void)hc; (void)normed; (void)part; (void)value; (void)value2; (void)split; (void)model_map; (void)model_size;
    (void)weight_offset; (void)fn_offset; (void)n_embd; (void)n_hc; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_hy4_norm_hc_post_mix_available(uint32_t n_embd) {
    (void)n_embd;
    return 0;
}
int ds4_gpu_hy4_norm_hc_post_mix_read_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, ds4_gpu_tensor *part,
                                             const ds4_gpu_tensor *value, const ds4_gpu_tensor *value2,
                                             ds4_gpu_tensor *split, ds4_gpu_tensor *pre, const void *model_map,
                                             uint64_t model_size, uint64_t weight_offset, uint64_t fn_offset,
                                             uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                                             uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps,
                                             float read_eps, bool *rode) {
    (void)hc; (void)normed; (void)part; (void)value; (void)value2; (void)split; (void)pre; (void)model_map;
    (void)model_size; (void)weight_offset; (void)fn_offset; (void)scale_offset; (void)base_offset; (void)norm_offset;
    (void)n_embd; (void)n_hc; (void)rows; (void)eps; (void)read_eps;
    *rode = false;
    return 1;
}
int ds4_gpu_hy4_norm_hc_post_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *normed, const ds4_gpu_tensor *value,
                                    const ds4_gpu_tensor *value2, const ds4_gpu_tensor *split,
                                    const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                    uint32_t n_embd, uint32_t n_hc, uint32_t rows, float eps) {
    (void)hc; (void)normed; (void)value; (void)value2; (void)split; (void)model_map; (void)model_size;
    (void)weight_offset; (void)n_embd; (void)n_hc; (void)rows; (void)eps;
    return 1;
}
int ds4_gpu_hy4_kv_fold_tensor(ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                               ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                               uint64_t model_size, uint64_t weight_offset, uint32_t latent_w, uint32_t rot_w,
                               uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                               float rope_base, uint32_t rows, float eps, bool ring_half) {
    (void)ring_latent; (void)ring_rot; (void)latent; (void)rot; (void)kv; (void)model_map; (void)model_size;
    (void)weight_offset; (void)latent_w; (void)rot_w; (void)ring; (void)pos0; (void)rope_pos0; (void)n_ctx_orig;
    (void)rope_base; (void)rows; (void)eps; (void)ring_half;
    return 1;
}
int ds4_gpu_hy4_qb_kv_fold_available(uint32_t in_dim, uint32_t out_dim, uint32_t latent_w) {
    (void)in_dim; (void)out_dim; (void)latent_w;
    return 0;
}
int ds4_gpu_hy4_qb_kv_fold_tensor(ds4_gpu_tensor *q, uint64_t q_offset, uint32_t q_out, ds4_gpu_tensor *iq,
                                  uint64_t iq_offset, uint32_t iq_out, const ds4_gpu_tensor *x, uint32_t in_dim,
                                  ds4_gpu_tensor *ring_latent, ds4_gpu_tensor *ring_rot, ds4_gpu_tensor *latent,
                                  ds4_gpu_tensor *rot, const ds4_gpu_tensor *kv, const void *model_map,
                                  uint64_t model_size, uint64_t norm_offset, uint32_t latent_w, uint32_t rot_w,
                                  uint32_t ring, uint32_t pos0, uint32_t rope_pos0, uint32_t n_ctx_orig,
                                  float rope_base, float eps, bool ring_half) {
    (void)q; (void)q_offset; (void)q_out; (void)iq; (void)iq_offset; (void)iq_out; (void)x; (void)in_dim;
    (void)ring_latent; (void)ring_rot; (void)latent; (void)rot; (void)kv; (void)model_map; (void)model_size;
    (void)norm_offset; (void)latent_w; (void)rot_w; (void)ring; (void)pos0; (void)rope_pos0; (void)n_ctx_orig;
    (void)rope_base; (void)eps; (void)ring_half;
    return 1;
}
int ds4_gpu_hy4_rowdot_gate_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                                   const void *model_map, uint64_t model_size, uint64_t weight_offset,
                                   uint32_t n_head, uint32_t n_in, uint32_t x_stride, uint32_t n_out, uint32_t rows) {
    (void)out; (void)x; (void)gate; (void)model_map; (void)model_size; (void)weight_offset; (void)n_head; (void)n_in;
    (void)x_stride; (void)n_out; (void)rows;
    return 1;
}
int ds4_gpu_hy4_rowdot_q_rope_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *q, const void *model_map,
                                     uint64_t model_size, uint64_t weight_offset, uint32_t n_head, uint32_t n_in,
                                     uint32_t q_stride, uint32_t n_out, uint32_t rot_w, uint32_t rope_pos0,
                                     uint32_t n_ctx_orig, float rope_base) {
    (void)out; (void)q; (void)model_map; (void)model_size; (void)weight_offset; (void)n_head; (void)n_in;
    (void)q_stride; (void)n_out; (void)rot_w; (void)rope_pos0; (void)n_ctx_orig; (void)rope_base;
    return 1;
}
int ds4_gpu_router_sigmoid_select_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
                                         const void *model_map, uint64_t model_size, uint64_t bias_offset,
                                         const ds4_gpu_tensor *logits, uint32_t n_expert, uint32_t n_used,
                                         float scale) {
    (void)probs; (void)model_map; (void)model_size; (void)bias_offset; (void)logits; (void)n_expert; (void)n_used;
    (void)scale;
    g_router_sel = selected;
    g_router_wts = weights;
    return 1;
}
int ds4_gpu_router_sigmoid_select_batch_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
                                               ds4_gpu_tensor *probs, const void *model_map, uint64_t model_size,
                                               uint64_t bias_offset, const ds4_gpu_tensor *logits,
                                               uint32_t n_expert, uint32_t n_used, float scale, uint32_t n_tokens) {
    (void)n_tokens;
    return ds4_gpu_router_sigmoid_select_tensor(selected, weights, probs, model_map, model_size, bias_offset, logits,
                                                n_expert, n_used, scale);
}
int ds4_gpu_core_moe_exact_add_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                                              uint32_t rows, uint32_t dim) {
    assert(out && a && b && rows && dim == HY4_N_FF_EXP);
    return 1;
}
int ds4_gpu_core_moe_exact_to_f32_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint32_t rows,
                                                 uint32_t dim) {
    assert(out && in && rows && dim == HY4_N_FF_EXP);
    g_exact_to_f32++;
    return 1;
}
int ds4_gpu_core_moe_pair_one_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map,
                                     uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
                                     uint64_t down_offset, uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                     uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t up_expert_bytes,
                                     uint64_t up_row_bytes, uint64_t down_expert_bytes, uint64_t down_row_bytes,
                                     uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                     const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                     uint32_t n_expert, uint32_t n_used, float clamp, uint32_t il,
                                     const ds4_gpu_tensor *x, bool add) {
    (void)out; (void)mid; (void)model_map; (void)model_size; (void)gate_offset; (void)up_offset; (void)down_offset;
    (void)gate_type; (void)up_type; (void)down_type; (void)gate_expert_bytes; (void)gate_row_bytes;
    (void)up_expert_bytes; (void)up_row_bytes; (void)down_expert_bytes; (void)down_row_bytes; (void)in_dim;
    (void)mid_dim; (void)out_dim; (void)selected; (void)weights; (void)n_expert; (void)n_used; (void)clamp; (void)il;
    (void)x; (void)add;
    return 0;
}
int ds4_gpu_core_moe_pair_stream_compare_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        const uint64_t offsets[3], const uint32_t types[3], const uint64_t row_bytes[3], uint32_t dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t slots,
        float clamp, uint32_t layer, const ds4_gpu_tensor *x, uint32_t rows) {
    (void)out; (void)mid; (void)model_map; (void)model_size; (void)offsets; (void)types; (void)row_bytes;
    (void)dim; (void)selected; (void)weights; (void)n_total_expert; (void)slots;
    (void)clamp; (void)layer; (void)x; (void)rows;
    abort();
}
int ds4_gpu_core_moe_tiled_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map,
                                  uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
                                  uint64_t down_offset, uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                  uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                  const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                  uint32_t n_expert, uint32_t n_used, float clamp, uint32_t il,
                                  const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format format) {
    (void)out; (void)mid; (void)model_map; (void)model_size; (void)gate_offset; (void)up_offset; (void)down_offset;
    (void)gate_type; (void)up_type; (void)down_type; (void)in_dim; (void)mid_dim; (void)out_dim;
    (void)selected; (void)weights; (void)n_expert; (void)n_used; (void)clamp; (void)il;
    (void)x; (void)n_tokens; (void)format;
    return 0;
}
int ds4_gpu_core_moe_pair_batch_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map,
                                       uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
                                       uint64_t down_offset, uint32_t gate_type, uint32_t up_type,
                                       uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
                                       uint64_t up_expert_bytes, uint64_t up_row_bytes, uint64_t down_expert_bytes,
                                       uint64_t down_row_bytes, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                       uint32_t n_expert, uint32_t n_used, float clamp, uint32_t il,
                                       const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t mid_stride,
                                       bool add, ds4_gpu_moe_sum_format format) {
    (void)out; (void)mid; (void)model_map; (void)model_size; (void)gate_offset; (void)up_offset; (void)down_offset;
    (void)gate_type; (void)up_type; (void)down_type; (void)gate_expert_bytes; (void)gate_row_bytes;
    (void)up_expert_bytes; (void)up_row_bytes; (void)down_expert_bytes; (void)down_row_bytes; (void)in_dim;
    (void)mid_dim; (void)out_dim; (void)n_expert; (void)n_used; (void)clamp; (void)il; (void)n_tokens;
    (void)mid_stride; (void)add;
    assert(format == DS4_GPU_MOE_SUM_COMPACT);
    g_pair_x = x;
    g_pair_sel = selected;
    g_pair_wts = weights;
    g_expert_entry = 1u;
    return 1;
}
int ds4_gpu_core_moe_pair_batch_tail_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map,
                                            uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
                                            uint64_t down_offset, uint32_t gate_type, uint32_t up_type,
                                            uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
                                            uint64_t up_expert_bytes, uint64_t up_row_bytes,
                                            uint64_t down_expert_bytes, uint64_t down_row_bytes, uint32_t in_dim,
                                            uint32_t mid_dim, uint32_t out_dim, const ds4_gpu_tensor *selected,
                                            const ds4_gpu_tensor *weights, uint32_t n_expert, uint32_t n_used,
                                            float clamp, uint32_t il, const ds4_gpu_tensor *x, uint32_t n_tokens,
                                            uint32_t mid_stride, ds4_gpu_moe_sum_format format,
                                            const ds4_gpu_moe_tail *tail) {
    (void)tail;
    return ds4_gpu_core_moe_pair_batch_tensor(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
                                              gate_type, up_type, down_type, gate_expert_bytes, gate_row_bytes,
                                              up_expert_bytes, up_row_bytes, down_expert_bytes, down_row_bytes,
                                              in_dim, mid_dim, out_dim, selected, weights, n_expert, n_used, clamp,
                                              il, x, n_tokens, mid_stride, false, format);
}
int ds4_gpu_hy4_moe_fast_exact_tensor(ds4_gpu_tensor *out_exact, ds4_gpu_tensor *out_f32, ds4_gpu_tensor *mid,
                                      const void *model_map, uint64_t model_size, uint64_t gate_offset,
                                      uint64_t up_offset, uint64_t down_offset, uint32_t gate_type, uint32_t up_type,
                                      uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
                                      uint64_t up_expert_bytes, uint64_t up_row_bytes, uint64_t down_expert_bytes,
                                      uint64_t down_row_bytes, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                      const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                      uint32_t n_total_expert, uint32_t n_expert, float swiglu_clamp,
                                      uint32_t layer_index, const ds4_gpu_tensor *x, uint32_t n_tokens,
                                      uint32_t mid_token_stride, bool compact) {
    (void)out_exact; (void)out_f32; (void)mid; (void)model_map; (void)model_size;
    (void)gate_offset; (void)up_offset; (void)down_offset; (void)gate_type; (void)up_type; (void)down_type;
    (void)gate_expert_bytes; (void)gate_row_bytes; (void)up_expert_bytes; (void)up_row_bytes;
    (void)down_expert_bytes; (void)down_row_bytes; (void)in_dim; (void)mid_dim; (void)out_dim;
    (void)selected; (void)weights; (void)n_total_expert; (void)n_expert; (void)swiglu_clamp; (void)layer_index;
    (void)x; (void)n_tokens; (void)mid_token_stride; (void)compact;
    return 0;
}
void ds4_gpu_core_mm_same_input(int same) { (void)same; }
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_off, const ds4_gpu_tensor *src, uint64_t src_off,
                        uint64_t bytes) {
    (void)dst; (void)dst_off; (void)src; (void)src_off; (void)bytes;
    return 1;
}
int ds4_gpu_hy4_pool_carry_tensor(ds4_gpu_tensor *carry, const ds4_gpu_tensor *value, const ds4_gpu_tensor *gate,
                                  uint32_t width, uint32_t pos0, uint32_t rows, uint32_t ratio) {
    (void)carry; (void)value; (void)gate; (void)width; (void)pos0; (void)rows; (void)ratio;
    return g_fail_pool_carry ? 0 : 1;
}
void ds4_spec_held_drop(ds4_spec_held *h) {
    if (!h) return;
    h->cb = NULL;
    h->owner = NULL;
}
void *ds4_spec_held_begin(ds4_spec_held *h, const void *owner, const void *state, size_t bytes) {
    ds4_spec_held_drop(h);
    free(h->before); free(h->after);
    h->before = malloc(bytes); h->after = malloc(bytes);
    assert(h->before && h->after);
    memcpy(h->before, state, bytes);
    memcpy(h->after, state, bytes);
    h->bytes = bytes;
    h->owner = owner;
    h->n_also = 0;
    return h->after;
}
bool ds4_spec_held_also(ds4_spec_held *h, void *state, size_t bytes) {
    assert(h && h->owner && state && bytes > 0 && h->n_also < DS4_SPEC_HELD_ALSO);
    ds4_spec_held_region *r = &h->also[h->n_also++];
    free(r->before); free(r->after);
    r->before = malloc(bytes); r->after = malloc(bytes);
    assert(r->before && r->after);
    memcpy(r->before, state, bytes);
    r->state = state;
    r->bytes = bytes;
    return true;
}
bool ds4_spec_held_end(ds4_spec_held *h, bool ok, uint32_t pos, uint32_t rows, int first_token) {
    for (uint32_t i = 0; i < h->n_also; i++) {
        ds4_spec_held_region *r = &h->also[i];
        memcpy(r->after, r->state, r->bytes);
        memcpy(r->state, r->before, r->bytes);
    }
    if (!ok) {
        h->owner = NULL;
        h->refused++;
        return false;
    }
    h->cb = (ds4_gpu_held *)1;
    h->pos = pos;
    h->rows = rows;
    h->first_token = first_token;
    return true;
}
bool ds4_spec_held_take(ds4_spec_held *h, const void *owner, void *state, uint32_t pos, uint32_t rows,
                        int first_token) {
    if (!h || !h->cb) return false;
    if (h->owner != owner || h->pos != pos || h->rows != rows || h->first_token != first_token) {
        h->dropped_match++;
        ds4_spec_held_drop(h);
        return false;
    }
    if (memcmp(state, h->before, h->bytes) != 0) {
        h->dropped_state++;
        ds4_spec_held_drop(h);
        return false;
    }
    for (uint32_t i = 0; i < h->n_also; i++) {
        if (memcmp(h->also[i].state, h->also[i].before, h->also[i].bytes) != 0) {
            h->dropped_state++;
            ds4_spec_held_drop(h);
            return false;
        }
    }
    memcpy(state, h->after, h->bytes);
    for (uint32_t i = 0; i < h->n_also; i++)
        memcpy(h->also[i].state, h->also[i].after, h->also[i].bytes);
    h->taken++;
    return true;
}

static bool g_nax_available;
uint32_t ds4_gpu_kernel_class(void) { return g_nax_available ? DS4_GPU_CLASS_TENSOR_UNITS : 0; }
static uint64_t g_missing_expert_offset = UINT64_MAX;
static bool g_grouped_available = true, g_nax_kernels = true;

bool ds4_gpu_core_moe_pair_batch_grouped_available(uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                                   uint32_t n_expert, uint32_t n_tokens) {
    (void)down_type;
    assert(n_expert == HY4_N_EXPERT_USED && n_tokens == 96u);
    return g_grouped_available && gate_type == up_type;
}

bool ds4_gpu_core_moe_mm_exact_kernels_available(uint32_t gate_type, uint32_t down_type) {
    (void)gate_type; (void)down_type;
    return g_nax_kernels;
}

bool ds4_gpu_core_moe_expert_ranges_registered(const void *model_map, uint64_t model_size,
                                                const uint64_t expert_offsets[3], const uint64_t expert_bytes[3],
                                                uint32_t n_total_expert) {
    (void)model_map; (void)model_size; (void)expert_bytes; (void)n_total_expert;
    return expert_offsets[0] != g_missing_expert_offset;
}

bool ds4_gpu_core_moe_mm_exact_available(uint32_t gate_type, uint32_t up_type, uint32_t down_type, uint32_t in_dim,
                                         uint32_t mid_dim, uint32_t out_dim, uint32_t n_total_expert) {
    assert(in_dim == HY4_N_FF_EXP && mid_dim == in_dim && out_dim == in_dim && n_total_expert == HY4_N_EXPERT);
    (void)down_type;
    return g_nax_available && gate_type == up_type;
}
int ds4_gpu_core_moe_mm_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint32_t gate_type, uint32_t down_type, uint32_t in_dim, uint32_t mid_dim,
                                     uint32_t out_dim, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                     uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp,
                                     const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format format) {
    (void)out; (void)model_map; (void)model_size; (void)gate_offset; (void)up_offset; (void)down_offset;
    (void)gate_type; (void)down_type; (void)in_dim; (void)mid_dim; (void)out_dim; (void)n_total_expert;
    (void)n_slots; (void)swiglu_clamp; (void)n_tokens;
    assert(format == DS4_GPU_MOE_SUM_COMPACT);
    g_pair_x = x;
    g_pair_sel = selected;
    g_pair_wts = weights;
    g_expert_entry = 3u;
    return 1;
}

int ds4_gpu_core_moe_pair_batch_tiles_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map,
                                             uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
                                             uint64_t down_offset, uint32_t gate_type, uint32_t up_type,
                                             uint32_t down_type, uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
                                             uint64_t up_expert_bytes, uint64_t up_row_bytes,
                                             uint64_t down_expert_bytes, uint64_t down_row_bytes, uint32_t in_dim,
                                             uint32_t mid_dim, uint32_t out_dim, const ds4_gpu_tensor *selected,
                                             const ds4_gpu_tensor *weights, uint32_t n_expert, uint32_t n_used,
                                             float clamp, uint32_t il, const ds4_gpu_tensor *x, uint32_t n_tokens,
                                             uint32_t mid_stride, bool require_grouped, ds4_gpu_moe_sum_format format) {
    assert(!require_grouped || (g_grouped_available && n_tokens >= 96u));
    const int ok = ds4_gpu_core_moe_pair_batch_tensor(out, mid, model_map, model_size, gate_offset, up_offset,
                                                      down_offset, gate_type, up_type, down_type, gate_expert_bytes,
                                                      gate_row_bytes, up_expert_bytes, up_row_bytes,
                                                      down_expert_bytes, down_row_bytes, in_dim, mid_dim, out_dim,
                                                      selected, weights, n_expert, n_used, clamp, il, x, n_tokens,
                                                      mid_stride, false, format);
    g_expert_entry = 2u;
    return ok;
}

typedef struct {
    const ds4_gpu_tensor *t;
    uint64_t off, bytes;
} hashed_span;

static hashed_span g_hashed[4];
static uint32_t g_n_hashed;

bool ds4_session_tp_hash_tensor(ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes, uint64_t *hash) {
    assert(g_n_hashed < 4u);
    g_hashed[g_n_hashed++] = (hashed_span){t, offset, bytes};
    *hash += bytes;
    return t != NULL;
}

static ds4_engine g_engine;
static ds4_tensor g_tensors[sizeof(ds4_layer_weights) / sizeof(ds4_tensor *)];
static ds4_gpu_tensor *g_gate_out[DS4_MAX_LAYER * DS4_TP_GATES_PER_LAYER], *g_gate_in[DS4_MAX_LAYER * 3];
static ds4_gpu_tensor *g_batch_out[DS4_MAX_LAYER * 3], *g_batch_in[DS4_MAX_LAYER * 3];

static void engine_setup(uint32_t world, uint32_t rank, hy4_tp_arm arm) {
    memset(&g_engine, 0, sizeof(g_engine));
    g_pool_used = 0;
    for (uint32_t s = 0; s < DS4_MAX_LAYER * DS4_TP_GATES_PER_LAYER; s++) {
        g_gate_out[s] = pool_take(NULL, 0, EMBD * sizeof(float));
        g_gate_in[s] = pool_take(NULL, 0, EMBD * sizeof(float));
        g_batch_out[s] = pool_take(NULL, 0, (uint64_t)DS4_TP_BATCH_MAX_ROWS * EMBD * sizeof(float));
        g_batch_in[s] = pool_take(NULL, 0, (uint64_t)DS4_TP_BATCH_MAX_ROWS * EMBD * sizeof(float));
    }
    g_engine.tp.ctx = (struct ds4_tp *)(uintptr_t)world;
    g_engine.tp.active = true;
    g_engine.tp.rank = (int)rank;
    g_engine.tp.out_views = g_gate_out;
    g_engine.tp.in_views = g_gate_in;
    g_engine.tp.batch_out_views = g_batch_out;
    g_engine.tp.batch_in_views = g_batch_in;
    for (size_t i = 0; i < sizeof(g_tensors) / sizeof(g_tensors[0]); i++)
        g_tensors[i] = (ds4_tensor){.type = DS4_TENSOR_Q8_0, .abs_offset = 4096u * (i + 1u)};
    for (uint32_t il = 0; il < TRUNK; il++) {
        ds4_tensor **field = (ds4_tensor **)&g_engine.weights.layer[il];
        for (size_t i = 0; i < sizeof(g_tensors) / sizeof(g_tensors[0]); i++) field[i] = &g_tensors[i];
    }
    g_ds4_shape.n_layer = TRUNK + 1;
    g_ds4_shape.n_nextn_predict = 1;
    g_ds4_shape.n_embd = EMBD;
    g_hy4_tp_arm = arm;
    g_latent_down = g_engine.weights.layer[1].ffn_latent_down;
    g_latent_up = g_engine.weights.layer[1].ffn_latent_up;
    g_shared_down = g_engine.weights.layer[1].ffn_down_shexp;
}

static const char *arm_name(hy4_tp_arm arm) {
    return arm == HY4_TP_EXPERTS ? "experts on the workers" : "DS4_HY4_TP_ATTN_SPLIT";
}

static uint32_t design_gates(hy4_tp_arm arm, uint32_t il) {
    const uint32_t ffn = il >= DENSE ? 1u << DS4_TP_GATE_FFN : 0u;
    if (arm == HY4_TP_HEADS) return ffn | 1u << DS4_TP_GATE_ATTN;
    return ffn | (il + 1u < TRUNK ? 1u << DS4_TP_GATE_SELECT : 0u);
}

static uint32_t kind_of(uint32_t rows) {
    return rows == 1u ? 0u : rows <= DS4_TP_BATCH_MAX_ROWS ? 1u : 2u;
}

static void expect_ffn(const fired_gate *f, uint32_t il, uint32_t rows, const struct ds4_hy4_graph *g) {
    assert(f->layer == il && f->gate == DS4_TP_GATE_FFN && f->kind == kind_of(rows) && f->rows == rows);
    assert(f->role == DS4_TP_ROLE_BOTH);
    if (f->kind == 2u)
        assert(f->shape == (DS4_TP_BIG_SHAPE_REDUCE | DS4_TP_BIG_SHAPE_HY4_EXACT) &&
               f->bytes == rows * ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP) && f->out == g->tp_bounce_out);
}

static void expect_select(const fired_gate *f, uint32_t il, uint32_t rows, const struct ds4_hy4_graph *g) {
    const uint64_t vec = (uint64_t)EMBD * sizeof(float);
    const uint32_t kind = kind_of(rows);
    const uint32_t sent = kind == 1u ? (uint32_t)((hy4_xin_bytes(rows, vec) + vec - 1u) / vec) : rows;
    assert(f->layer == il - 1u && f->gate == DS4_TP_GATE_SELECT && f->kind == kind && f->rows == sent);
    if (kind == 2u) {
        assert(f->shape == DS4_TP_BIG_SHAPE_SELECT && f->bytes == hy4_xin_bytes(rows, 0) && f->out == g->tp_xin_out);
        return;
    }
    assert(f->role == (g->tp_rank == 0u ? DS4_TP_ROLE_SEND : DS4_TP_ROLE_RECV) && f->tag == il);
}

static void expect_inputs_in_slot(const struct ds4_hy4_graph *g, uint32_t il, uint32_t rows, bool theirs) {
    const ds4_gpu_tensor *base = hy4_tp_xin_base(g, il, rows, theirs);
    const uint64_t vec = (uint64_t)EMBD * sizeof(float);
    const uint64_t lat = kind_of(rows) == 1u ? vec : 2u * hy4_xin_wts_off(rows);
    assert(base_of(g_pair_x) == base && off_of(g_pair_x) == lat);
    assert(g_pair_x->bytes == (uint64_t)rows * HY4_N_FF_EXP * sizeof(float));
    assert(base_of(g_pair_sel) == base && off_of(g_pair_sel) == 0u);
    assert(g_pair_sel->bytes == (uint64_t)rows * HY4_N_EXPERT_USED * sizeof(uint32_t));
    assert(base_of(g_pair_wts) == base && off_of(g_pair_wts) == hy4_xin_wts_off(rows));
    assert(g_pair_wts->bytes == (uint64_t)rows * HY4_N_EXPERT_USED * sizeof(float));
    if (kind_of(rows) != 2u) {
        assert(off_of(g_pair_wts) + g_pair_wts->bytes <= vec - DS4_TP_SELECT_FOOTER_BYTES);
        assert(kind_of(rows) == 1u || off_of(g_pair_x) + g_pair_x->bytes <= vec - DS4_TP_SELECT_FOOTER_BYTES);
        assert(kind_of(rows) == 0u || off_of(g_pair_x) >= vec);
    }
}

static void expect_hash(struct ds4_hy4_graph *g, uint32_t rows, bool theirs) {
    ds4_session s = {.hy4_graph = g};
    uint64_t hash = 0;
    g_n_hashed = 0;
    const ds4_gpu_tensor *base = hy4_tp_xin_base(g, TRUNK - 1u, rows, theirs);
    const uint64_t vec = (uint64_t)EMBD * sizeof(float);
    assert(hy4_family_residual_hash(&s, &hash) && g_n_hashed == 4u);
    assert(g_hashed[0].t == base && g_hashed[0].off == 0u && g_hashed[0].bytes == hy4_xin_ids_bytes(rows));
    assert(g_hashed[1].t == base && g_hashed[1].off == hy4_xin_wts_off(rows));
    assert(g_hashed[2].t == base && g_hashed[2].off == (kind_of(rows) == 1u ? vec : 2u * hy4_xin_wts_off(rows)));
    assert(g_hashed[2].bytes == (uint64_t)rows * HY4_N_FF_EXP * sizeof(float));
    assert(g_hashed[3].t == g->tp_sum && g_hashed[3].bytes == ds4_moe_exact_compact_row_bytes(HY4_N_FF_EXP));
}

static void check_layer_gates(void) {
    for (hy4_tp_arm arm = HY4_TP_EXPERTS; arm <= HY4_TP_HEADS; arm++) {
        engine_setup(3, 0, arm);
        for (uint32_t il = 0; il < TRUNK + 1u; il++)
            assert(hy4_tp_layer_gates(il) == (il < TRUNK ? design_gates(arm, il) : 0u));
    }
    puts("HY4 tensor gates by arm: experts 82 a token (rank 0's select on layers 0-40, the int64 sum on 1-41), head "
         "cut 83: ok");
}

static void check_leader(uint32_t world, hy4_tp_arm arm, uint32_t rows) {
    engine_setup(world, 0, arm);
    struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && !g->tp_experts_only && g->tp_attn == (arm == HY4_TP_HEADS));
    g->rows_exact = g_native_leader;
    for (uint32_t il = 0; il < TRUNK; il++) {
        g_n_fired = 0;
        g_pair_x = g_pair_sel = g_pair_wts = g_router_sel = g_router_wts = g_latent_out = NULL;
        g_up_projections = 0;
        g_up_in = g_shared_down_in = NULL;
        assert(hy4_layer_ffn_body(g, &g_engine.model, &g_engine.weights.layer[il], il, rows, NULL));
        if (il < DENSE) {
            assert(g_n_fired == 0u && !g_pair_x);
            continue;
        }
        assert(g_up_projections == 1u && g_up_in == g->moe && g_shared_down_in == g->shared_mid);
        assert(g_router_sel == g_pair_sel && g_router_wts == g_pair_wts && g_latent_out == g_pair_x);
        if (g_native_leader) assert(g_expert_entry == 1u);
        if (arm != HY4_TP_EXPERTS) {
            assert(g_n_fired == 1u);
            expect_ffn(&g_fired[0], il, rows, g);
            assert(g_pair_x == g->latent && g_pair_sel == g->selected && g_pair_wts == g->weights);
            continue;
        }
        assert(g_n_fired == 2u && (design_gates(arm, il - 1u) & (1u << DS4_TP_GATE_SELECT)));
        expect_select(&g_fired[0], il, rows, g);
        expect_ffn(&g_fired[1], il, rows, g);
        expect_inputs_in_slot(g, il, rows, false);
    }
    if (arm == HY4_TP_EXPERTS) {
        g->tp_last_rows = rows;
        expect_hash(g, rows, false);
    }
    printf("HY4 rank 0, %s, %u row%s: the feed-forward fires %s on layers 1-41, the experts reading %s: ok\n",
           arm_name(arm), rows, rows == 1u ? "" : "s",
           arm == HY4_TP_EXPERTS ? "its select (sent) then the expert sum" : "the expert sum alone",
           arm == HY4_TP_EXPERTS ? "the select slot" : "its own router");
}

static void check_worker(uint32_t rows) {
    engine_setup(3, 2, HY4_TP_EXPERTS);
    struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && g->tp_experts_only && !g->x && !g->latent && !g->layer[TRUNK - 1u].ring_latent);
    g_n_fired = 0;
    g_up_projections = 0;
    g_exact_to_f32 = 0;
    assert(hy4_forward_experts(g, &g_engine, rows, 0, 0, TRUNK - 1u));
    assert(g_n_fired == 2u * (TRUNK - DENSE) && g_up_projections == 0u && g_exact_to_f32 == 0u);
    for (uint32_t il = DENSE; il < TRUNK; il++) {
        expect_select(&g_fired[2u * (il - DENSE)], il, rows, g);
        expect_ffn(&g_fired[2u * (il - DENSE) + 1u], il, rows, g);
    }
    expect_inputs_in_slot(g, TRUNK - 1u, rows, true);
    assert(g->pos == rows && g->tp_last_rows == rows);
    expect_hash(g, rows, true);
    printf("HY4 worker, %u row%s: no KV, rank 0's select (received) then the expert sum on each of layers 1-41, "
           "no up projection: ok\n", rows, rows == 1u ? "" : "s");
}

static void check_native_worker(uint32_t world, uint32_t rank, uint32_t cap, uint32_t peer_cap, uint32_t n) {
    engine_setup(world, rank, HY4_TP_EXPERTS);
    hy4_set_prefill_chunk(cap);
    ds4_session *sessions = calloc(n, sizeof(*sessions));
    ds4_decode_item *items = calloc(n, sizeof(*items));
    float *logits = calloc(n, sizeof(*logits));
    assert(sessions && items && logits && n >= 2u);
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t ctx = r == 1u ? 256u : 64u;
        struct ds4_hy4_graph *g = hy4_graph_alloc(ctx, 0, TRUNK - 1u, &g_engine, NULL);
        assert(g && g->tp_experts_only && !g->x && !g->latent && !g->logits && !g->batch_logits &&
               !g->layer[TRUNK - 1u].ring_latent);
        g->pos = (r * 23u + 17u) % (ctx - 1u);
        g->valid = true;
        g->tp_last_rows = 17u;
        logits[r] = 5.0f;
        sessions[r] = (ds4_session){.engine = &g_engine, .hy4_graph = g, .logits = &logits[r],
                                    .checkpoint = {.len = (int)g->pos}, .checkpoint_valid = true, .logits_behind = true};
        items[r] = (ds4_decode_item){&sessions[r], (int)r};
        assert(hy4_family_batch_session_ok(&sessions[r], &g_engine));
    }
    struct ds4_hy4_graph *owner = sessions[1].hy4_graph;
    assert(hy4_batch_owner(items, (int)n) == owner && owner->cap == cap);
    const bool agree = n > HY4_ROWS_MIN / 2u;
    const uint32_t offered = n < cap ? n : cap;
    const uint32_t group = offered < peer_cap ? offered : peer_cap;
    const uint32_t groups = (n + group - 1u) / group;
    ds4_batch_paths paths = {0};
    g_peer_cap = peer_cap;
    if (agree) {
        g_agree_fail = true;
        g_n_fired = g_begins = g_ends = g_waits = g_agreements = 0;
        assert(ds4_gpu_begin_commands());
        assert(!hy4_batch_encode_groups(items, (int)n, &g_engine, hy4_rows_experts));
        assert(g_agreements == 1u && g_local_cap == offered && g_n_fired == 0u && !owner->rows_exact);
        assert(ds4_gpu_end_commands() && g_begins == 1u && g_ends == 1u && g_waits == 0u);
        g_agree_fail = false;
    }
    g_nax_available = true;
    g_n_fired = g_begins = g_ends = g_waits = g_agreements = g_up_projections = g_exact_to_f32 = 0;
    assert(ds4_gpu_begin_commands());
    assert(hy4_batch_encode_groups(items, (int)n, &g_engine, hy4_rows_experts));
    assert(g_commands_active && g_begins == groups && g_ends + 1u == groups && g_waits + 1u == groups);
    assert(ds4_gpu_end_commands());
    assert(g_agreements == (uint32_t)agree && (!agree || g_local_cap == offered));
    assert(g_n_fired == groups * 2u * (TRUNK - DENSE) && g_up_projections == 0u && g_exact_to_f32 == 0u);
    uint32_t at = 0;
    for (uint32_t j = 0; j < groups; j++) {
        const uint32_t remain = n - j * group, rows = remain < group ? remain : group;
        for (uint32_t il = DENSE; il < TRUNK; il++) {
            const fired_gate *sel = &g_fired[at++], *ffn = &g_fired[at++];
            expect_select(sel, il, rows, owner);
            expect_ffn(ffn, il, rows, owner);
            assert(sel->command == j + 1u && ffn->command == j + 1u && ffn->expert_entry == 1u);
        }
        if (j + 1u == groups) expect_inputs_in_slot(owner, TRUNK - 1u, rows, true);
    }
    for (uint32_t r = 0; r < n; r++) {
        ds4_session *s = &sessions[r];
        struct ds4_hy4_graph *g = s->hy4_graph;
        const uint32_t old = (r * 23u + 17u) % (g->ctx - 1u);
        assert(g->pos == old && g->tp_last_rows == 17u && s->logits_behind && logits[r] == 5.0f &&
               s->checkpoint.len == (int)old && s->checkpoint_valid);
        s->checkpoint.len++;
        hy4_family_batch_committed(s, old, false, &paths);
        assert(g->pos == old + 1u && g->tp_last_rows == 1u && s->logits_behind && logits[r] == 5.0f &&
               hy4_family_batch_session_ok(s, &g_engine));
        hy4_graph_free(g);
    }
    g_nax_available = false;
    hy4_set_prefill_chunk(0);
    free(logits);
    free(items);
    free(sessions);
    printf("HY4 rank %u of %u: a %u-session expert batch with caps %u/%u uses %u exact group(s): ok\n",
           rank, world, n, cap, peer_cap, groups);
}

static void setup_expert_case(uint32_t world, uint32_t rank, hy4_tp_arm arm, uint32_t scenario) {
    engine_setup(world, rank, arm);
    const bool last = rank + 1u == world;
    g_offer_rank = rank;
    g_nax_available = !last || (scenario != 1u && scenario != 4u);
    g_nax_kernels = !last || scenario != 5u;
    g_grouped_available = rank != 0u || scenario != 4u;
    g_engine.ssd_streaming = scenario == 3u && last;
    ds4_layer_weights *l = &g_engine.weights.layer[TRUNK - 1u];
    static ds4_tensor gate;
    gate = *l->ffn_gate_exps;
    gate.abs_offset += UINT64_C(1) << 32;
    l->ffn_gate_exps = &gate;
    g_missing_expert_offset = scenario == 2u && last ? gate.abs_offset : UINT64_MAX;
}

static void check_expert_entry(void) {
    const uint32_t worlds[] = {2, 3, DS4_TP_SHARE_SLOTS};
    const uint32_t counts[] = {1, 95, 96, 97, 129};
    for (size_t w = 0; w < sizeof(worlds) / sizeof(*worlds); w++) {
        const uint32_t world = worlds[w];
        for (hy4_tp_arm arm = HY4_TP_EXPERTS; arm <= HY4_TP_HEADS; arm++) {
            for (uint32_t scenario = 0; scenario < 6u; scenario++) {
                for (uint32_t r = 0; r < world; r++) {
                    setup_expert_case(world, r, arm, scenario);
                    for (uint32_t il = DENSE; il < TRUNK; il++)
                        g_expert_offers[r][il - DENSE] = hy4_tp_expert_offer(&g_engine, &g_engine.weights.layer[il]);
                }
                const uint32_t large = scenario == 0u ? 3u : scenario == 1u || scenario == 5u ? 2u : 1u;
                for (uint32_t r = 0; r < world; r++) {
                    setup_expert_case(world, r, arm, scenario);
                    assert(hy4_tp_agree_expert_math(&g_engine, g_engine.tp.ctx));
                    if (scenario == 2u) {
                        assert(g_hy4_tp_expert_math[0] == (HY4_EXPERT_GROUPED | HY4_EXPERT_NAX));
                        assert(g_hy4_tp_expert_math[TRUNK - DENSE - 1u] == 0u);
                    }
                    struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
                    assert(g);
                    for (size_t i = 0; i < sizeof(counts) / sizeof(*counts); i++) {
                        const uint32_t rows = counts[i], il = TRUNK - 1u;
                        g->rows_exact = true;
                        g_n_fired = g_expert_entry = 0;
                        if (g->tp_experts_only) {
                            assert(hy4_forward_experts(g, &g_engine, rows, 0, il, il));
                        } else {
                            g->rows_exact = rows == 1u;
                            assert(hy4_layer_ffn_body(g, &g_engine.model, &g_engine.weights.layer[il], il, rows, NULL));
                        }
                        assert(g_expert_entry == (rows >= 96u ? large : 1u));
                        assert(g_fired[g_n_fired - 1u].expert_entry == g_expert_entry);
                    }
                    hy4_graph_free(g);
                }
            }
        }
    }
    engine_setup(3, 0, HY4_TP_EXPERTS);
    g_ds4_shape.n_layer = DENSE + 4u;
    g_offer_rank = 0;
    g_nax_available = g_nax_kernels = g_grouped_available = true;
    g_missing_expert_offset = UINT64_MAX;
    memset(g_expert_offers, HY4_EXPERT_GROUPED | HY4_EXPERT_NAX, sizeof(g_expert_offers));
    g_expert_offers[2][1] = HY4_EXPERT_GROUPED;
    assert(hy4_tp_agree_expert_math(&g_engine, g_engine.tp.ctx));
    assert(g_hy4_tp_expert_math[0] == (HY4_EXPERT_GROUPED | HY4_EXPERT_NAX));
    assert(g_hy4_tp_expert_math[1] == HY4_EXPERT_GROUPED);
    assert(g_hy4_tp_expert_math[2] == (HY4_EXPERT_GROUPED | HY4_EXPERT_NAX));
    g_ds4_shape.n_layer = 0;
    assert(!hy4_tp_agree_expert_math(&g_engine, g_engine.tp.ctx));
    g_nax_available = false;
    g_nax_kernels = g_grouped_available = true;
    g_missing_expert_offset = UINT64_MAX;
    puts("HY4 expert entry: 2, 3 and 8 ranks agree NAX, grouped or pairs before the FFN gate; "
         "both TP arms preserve the pair path for one row and short tails: ok");
}

static void check_heads_worker(void) {
    engine_setup(3, 2, HY4_TP_HEADS);
    struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && !g->tp_experts_only && g->tp_attn && g->x && g->layer[TRUNK - 1u].ring_latent && !g->tp_xin_out);
    puts("HY4 DS4_HY4_TP_ATTN_SPLIT worker: the whole graph and its KV, no select buffers: ok");
}

static void check_worker_context(uint32_t world, uint32_t ctx) {
    engine_setup(world, world - 1u, HY4_TP_EXPERTS);
    g_engine.backend = DS4_BACKEND_METAL;
    const uint32_t first = g_pool_used;
    struct ds4_hy4_graph *g = hy4_graph_alloc(ctx, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && g->tp_experts_only);
    uint64_t allocated = 0;
    for (uint32_t i = first; i < g_pool_used; i++)
        if (!g_tensor_base[i]) allocated += g_tensor_pool[i].bytes;
    g_hy4_tp_worker = true;
    g_hy4_tp_world = world;
    ds4_context_memory mem;
    assert(hy4_family_slice_context(&g_engine, (int)ctx, &mem));
    const uint64_t tiles = hy4_tile_scratch_bytes(ctx < g->cap ? ctx : g->cap, TRUNK - 1u, true);
    assert(tiles > 0u && mem.total_bytes == allocated + tiles && mem.raw_bytes == 0u && mem.prefill_cap == g->cap);
    assert(mem.shared_scratch_bytes == allocated && mem.process_scratch_bytes == tiles);
    assert(g->tp_sum->bytes == (uint64_t)g->cap * 13824u);
    assert(g->tp_bounce_out->bytes == g->tp_sum->bytes &&
           g->tp_bounce_in->bytes == (world - 1u) * g->tp_sum->bytes);
    const uint64_t link = ds4_tp_slab_bytes_for_link(g_engine.tp.ctx) + EMBD * sizeof(float);
    hy4_family_session_context(&g_engine, &mem);
    assert(mem.shared_scratch_bytes == allocated && mem.process_scratch_bytes == tiles + link &&
           mem.total_bytes == allocated + tiles + link);
    const uint32_t rows = ctx < g->cap ? ctx : g->cap;
    const uint32_t last = TRUNK - 1u;
    const uint64_t grouped = ds4_moe_exact_grouped_scratch_bytes(rows, HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_EXPERT,
                                                               HY4_N_EXPERT_USED);
    const char *serial = getenv("DS4_METAL_MOE_LISTS_SERIAL");
    const bool parallel = !serial || !serial[0] || !strcmp(serial, "0");
    const uint64_t nax = ds4_moe_exact_nax_scratch_bytes(rows, HY4_N_FF_EXP, HY4_N_FF_EXP, HY4_N_FF_EXP,
                                                       HY4_N_EXPERT, HY4_N_EXPERT_USED, true, parallel);
    assert(tiles == grouped + nax);
    assert(hy4_tile_scratch_bytes_for(95u, last, true, true) == 0u);
    assert(hy4_tile_scratch_bytes_for(rows, DENSE - 1u, true, true) == 0u);
    g_engine.metal_ready = true;
    assert(hy4_family_slice_context(&g_engine, (int)ctx, &mem) && mem.process_scratch_bytes == grouped);
    g_engine.quality = true;
    assert(hy4_family_slice_context(&g_engine, (int)ctx, &mem) && mem.process_scratch_bytes == 0u);
    g_engine.quality = false;
    g_engine.ssd_streaming = true;
    assert(hy4_family_slice_context(&g_engine, (int)ctx, &mem) && mem.process_scratch_bytes == grouped);
    g_hy4_tp_worker = false;
    printf("HY4 worker at %u ranks, %u context: its admission figure is its allocation, %llu bytes, and the expert "
           "tiles' %llu, no KV: ok\n", world, ctx, (unsigned long long)allocated, (unsigned long long)tiles);
}

static void check_dead_world(void) {
    engine_setup(3, 2, HY4_TP_EXPERTS);
    g_engine.tp.active = false;
    struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && g->tp_world == 0u && !g->tp_experts_only && g->x && g->layer[TRUNK - 1u].ring_latent);
    ds4_session s = {.hy4_graph = g};
    uint64_t hash = 0;
    g_n_hashed = 0;
    assert(hy4_family_residual_hash(&s, &hash) && g_n_hashed == 1u && g_hashed[0].t == g->x);
    puts("HY4 after the world is lost: a new session binds no tensor world, holds its KV and hashes its residual: ok");
}

static void check_tp_b16_select_layout(void) {
    const uint64_t vec = (uint64_t)EMBD * sizeof(float);
    assert(hy4_xin_bytes(1u, 0u) <= vec - DS4_TP_SELECT_FOOTER_BYTES);
    assert(2u * hy4_xin_wts_off(16u) <= vec - DS4_TP_SELECT_FOOTER_BYTES);
    assert(hy4_xin_bytes(16u, vec) <= 16u * vec);
    assert(hy4_tp_xin_rows(16u) == 9u);
    assert(2u * hy4_xin_wts_off(DS4_TP_BATCH_MAX_ROWS) <= vec - DS4_TP_SELECT_FOOTER_BYTES);
    assert(hy4_xin_bytes(DS4_TP_BATCH_MAX_ROWS, vec) <= (uint64_t)DS4_TP_BATCH_MAX_ROWS * vec);
    assert(hy4_tp_xin_rows(48u) == 25u);
    for (uint32_t T = 2u; T <= DS4_TP_BATCH_MAX_ROWS; T++) {
        assert(hy4_tp_xin_batch_fits(T, vec));
        assert(2u * hy4_xin_wts_off(T) <= vec - DS4_TP_SELECT_FOOTER_BYTES);
        assert(hy4_xin_bytes(T, vec) <= (uint64_t)T * vec);
        assert(hy4_tp_xin_rows(T) <= T);
    }
    assert(!hy4_tp_xin_batch_fits(48u, 256u));
    puts("HY4 TP select slot layout at B=2..48: ids+wts fit row 0 before footer (6144 <= 12272 B) and T=48 packs into "
         "25 of 48 rows (307200 <= 589824 B): ok");
}

static void check_decode_fusion(void) {
    enum { WINDOW = 2u, SPARSE = 3u, IN = 3072u, FF = 1536u };
    const uint32_t caps[] = {8u, 16u};
    const uint32_t row_cases[] = {1u, 2u, 8u, 9u, 16u, 17u};
    for (size_t ci = 0; ci < sizeof(caps) / sizeof(caps[0]); ci++) {
        g_join_rows_max = caps[ci];
        g_hy4_sparse[SPARSE] = true;
        engine_setup(3, 0, HY4_TP_EXPERTS);
        struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
        assert(g && !g->tp_experts_only);
        g->rows_exact = true;
        ds4_layer_weights *lw = &g_engine.weights.layer[WINDOW];
        lw->ffn_gate_shexp->dim[0] = lw->ffn_up_shexp->dim[0] = IN;
        lw->ffn_gate_shexp->dim[1] = lw->ffn_up_shexp->dim[1] = FF;
        for (size_t ri = 0; ri < sizeof(row_cases) / sizeof(row_cases[0]); ri++) {
            const uint32_t rows = row_cases[ri];
            const bool joins_rows = rows <= g_join_rows_max;
            g_joins = g_joined = g_mids = 0;
            assert(hy4_attn_in(g, &g_engine.model, lw, WINDOW, rows, false, 0u));
            assert(joins_rows ? g_joins == 1u && g_joined == 3u : g_joins == 0u);
            g_joins = g_joined = 0;
            assert(hy4_attn_in(g, &g_engine.model, &g_engine.weights.layer[SPARSE], SPARSE, rows, false, 0u));
            assert(joins_rows ? g_joins == 3u && g_joined == 8u : g_joins == 0u);
            g_n_fired = 0;
            g_joins = g_joined = g_mids = g_swiglus = 0;
            assert(hy4_layer_ffn_body(g, &g_engine.model, lw, WINDOW, rows, NULL));
            assert(g_mids == (rows == 1u ? 1u : 0u) &&
                   g_joins == (rows >= 2u && rows <= g_join_rows_max ? 1u : 0u) &&
                   g_joined == (rows >= 2u && rows <= g_join_rows_max ? 2u : 0u) &&
                   g_swiglus == (rows == 1u ? 0u : 1u));
        }
        g_hy4_sparse[SPARSE] = false;
        engine_setup(3, 0, HY4_TP_HEADS);
        g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
        assert(g && g->tp_attn);
        g->rows_exact = true;
        lw = &g_engine.weights.layer[WINDOW];
        lw->ffn_latent_down->dim[0] = lw->ffn_gate_shexp->dim[0] = lw->ffn_up_shexp->dim[0] = IN;
        lw->ffn_latent_down->dim[1] = lw->ffn_gate_shexp->dim[1] = lw->ffn_up_shexp->dim[1] = FF;
        for (size_t ri = 0; ri < sizeof(row_cases) / sizeof(row_cases[0]); ri++) {
            const uint32_t rows = row_cases[ri];
            const bool joins_rows = rows <= g_join_rows_max;
            g_n_fired = 0;
            g_joins = g_joined = g_mids = g_swiglus = 0;
            g_latent_out = NULL;
            assert(hy4_layer_ffn_body(g, &g_engine.model, lw, WINDOW, rows, NULL));
            assert(joins_rows ? g_joins == 2u && g_joined == 5u && g_mids == 0u && g_swiglus == 1u
                              : g_joins == 0u && g_mids == 0u && g_swiglus == 1u);
            assert(g_latent_out == g->latent);
        }
        g->rows_exact = false;
        g_joins = g_joined = g_mids = g_swiglus = 0;
        assert(hy4_layer_ffn_body(g, &g_engine.model, lw, WINDOW, 9u, NULL));
        assert(g_joins == 0u && g_mids == 0u && g_swiglus == 1u);
        g->rows_exact = true;
        lw->ffn_latent_down->dim[0] = lw->ffn_gate_shexp->dim[0] = lw->ffn_up_shexp->dim[0] = 0;
        lw->ffn_latent_down->dim[1] = lw->ffn_gate_shexp->dim[1] = lw->ffn_up_shexp->dim[1] = 0;
        {
            ds4_tensor q4_up = *lw->ffn_latent_up, q4_down = *lw->ffn_down_shexp;
            ds4_tensor *saved_up = lw->ffn_latent_up, *saved_down = lw->ffn_down_shexp;
            q4_up.type = q4_down.type = DS4_TENSOR_Q4_K;
            lw->ffn_latent_up = &q4_up;
            lw->ffn_down_shexp = &q4_down;
            ds4_gpu_tensor *const outs[2] = {g->ffn_out, g->shared_down};
            const ds4_tensor *const ws[2] = {lw->ffn_latent_up, lw->ffn_down_shexp};
            const ds4_gpu_tensor *const xs[2] = {g->moe, g->shared_mid};
            for (size_t ri = 0; ri < sizeof(row_cases) / sizeof(row_cases[0]); ri++) {
                const uint32_t rows = row_cases[ri];
                g_joins = g_joined = 0;
                assert(hy4_dense_join_each(g, &g_engine.model, 2u, outs, ws, xs, rows));
                const uint32_t want_joins = rows < 2u || rows > 16u ? 0u : rows <= g_join_rows_max ? 1u : 2u;
                assert(g_joins == want_joins && g_joined == 2u * want_joins);
            }
            g->rows_exact = false;
            g_joins = g_joined = 0;
            assert(hy4_dense_join_each(g, &g_engine.model, 2u, outs, ws, xs, 9u));
            assert(g_joins == 0u && g_joined == 0u);
            g->rows_exact = true;
            lw->ffn_latent_up = saved_up;
            lw->ffn_down_shexp = saved_down;
        }
    }
    g_join_rows_max = 8u;
    puts("HY4 decode fusion: rows 1..16 join Q8_0 whenever core join_rows takes them (leaving 9..16 on single-pass "
         "batch_rows when core caps at 8), and rows 2..16 join Q4_K (direct or 8+rem chunks); 17 rows take neither: ok");
}

static void check_kv_record_type(void) {
    const uint32_t tags[] = {0x48593402u, 0x48593412u, 0x48593422u, 0x48593432u};
    for (size_t i = 0; i < 2u; i++) {
        const pid_t child = fork();
        assert(child >= 0);
        if (!child) {
            enum { VOCAB = 1000 };
            const bool half = i != 0u;
            g_hy4_kv_half = half;
            engine_setup(3, 0, HY4_TP_EXPERTS);
            struct ds4_hy4_graph *g = hy4_graph_alloc(4096, 0, TRUNK - 1u, &g_engine, NULL);
            assert(g);
            uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
            hy4_payload_header(h, 4096, 1024, 4096, 17, VOCAB);
            assert(h[12] == tags[i] && hy4_payload_shape.tag == tags[i]);
            for (size_t j = 0; j < sizeof(tags) / sizeof(*tags); j++) {
                h[12] = tags[j];
                assert(hy4_payload_header_ok(h, VOCAB) == (i == j));
            }
            const uint64_t elem = half ? 2u : 4u;
            assert(hy4_kv_half() == half && hy4_kv_elem() == elem);
            const uint64_t window = (uint64_t)HY4_PAYLOAD_STATE_WORDS * sizeof(uint32_t) +
                                    17u * (HY4_N_KV_LORA + HY4_N_ROT) * elem;
            assert(hy4_payload_layers_bytes(0, 0, 17) == window);
            hy4_graph_free(g);
            g_hy4_sparse[1] = true;
            const uint64_t closed_pools = 4u, carry_rows = 8u;
            assert(hy4_payload_layers_bytes(1, 1, 17) ==
                   window + (closed_pools + carry_rows) * HY4_N_INDEXER_HEAD_DIM * sizeof(float));
            _exit(0);
        }
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    puts("HY4 KV records: FP16 and FP32 keep their bytes and accept only their own payload tags: ok");
}

static void check_prefill_chunk(uint32_t chunk) {
    hy4_set_prefill_chunk(chunk);
    engine_setup(3, 0, HY4_TP_EXPERTS);
    struct ds4_hy4_graph *g = hy4_graph_alloc(262144, 0, TRUNK - 1u, &g_engine, NULL);
    assert(g && g->cap == chunk && hy4_prefill_cap(262144) == chunk && hy4_family_tp_lockstep_min_rows() == 2u * chunk);
    assert(ds4_hy4_tp_prefill_chunk(DS4_VARIANT_HY4) == g->cap);
    uint32_t win = 0;
    while (win < TRUNK && ds4_hy4_layer_is_sparse(win)) win++;
    assert(win < TRUNK);
    assert(g->layer[win].ring_latent->bytes == ((uint64_t)HY4_N_SWA + chunk) * HY4_N_KV_LORA * hy4_kv_elem());
    assert(hy4_family_layer_kv_bytes(win, 262144, chunk) ==
           ((uint64_t)HY4_N_SWA + chunk) * (HY4_N_KV_LORA + HY4_N_ROT) * hy4_kv_elem());
    const ds4_context_memory mem = hy4_family_graph_context(262144, chunk, false);
    assert(mem.prefill_cap == chunk);
    check_worker_context(2, 262144);
    check_worker_context(3, 65536);
    const uint64_t at64 = hy4_family_graph_context(65536, chunk, false).total_bytes;
    const uint64_t at256 = mem.total_bytes;
    hy4_set_prefill_chunk(0);
    const uint64_t base64 = hy4_family_graph_context(65536, 0, false).total_bytes;
    const uint64_t base256 = hy4_family_graph_context(262144, 0, false).total_bytes;
    printf("HY4 prefill chunk %u: the graph's cap, window rings, layer KV bytes, lockstep rows and the worker's "
           "admission all follow it; the whole graph is %llu bytes over the default cap's at 64K and %llu at 256K: ok\n",
           chunk, (unsigned long long)(at64 - base64), (unsigned long long)(at256 - base256));
}

static void check_hello_chunk_normalization(void) {
    const uint32_t cases[][2] = {{0, 2048}, {2048, 2048}, {1, 128}, {UINT32_MAX, 4096}, {1024, 1024}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        hy4_set_prefill_chunk(cases[i][0]);
        assert(ds4_hy4_tp_prefill_chunk(DS4_VARIANT_HY4) == cases[i][1]);
        assert(ds4_hy4_tp_prefill_chunk(DS4_VARIANT_FLASH) == 0);
    }
    assert(hy4_prefill_cap_for(0, 1024) == hy4_prefill_cap_for(1024, 1024));
    assert(hy4_prefill_cap_for(0, 4096) != hy4_prefill_cap_for(1024, 4096));
    hy4_set_prefill_chunk(0);
}

static void check_verify_window(void) {
    const uint32_t verify_rows[] = { 2u, 4u, 8u, 16u, 32u, 48u };
    for (size_t i = 0; i < sizeof(verify_rows) / sizeof(verify_rows[0]); i++) {
        const uint32_t rows = verify_rows[i];
        if (rows > DS4_TP_BATCH_MAX_ROWS) continue;
        engine_setup(2, 0, HY4_TP_EXPERTS);
        g_tp_block_ctx = g_engine.tp.ctx;
        struct ds4_hy4_graph *g = hy4_graph_alloc(64, 0, TRUNK - 1u, &g_engine, NULL);
        assert(g);
        g_n_fired = g_win_begins = g_win_ends = 0;
        g_win_open = g_win_fail_begin = g_win_commands_active_at_end = false;
        assert(hy4_tp_window_wanted(g, rows, 0, TRUNK - 1u));
        assert(hy4_tp_window_begin(g, rows, 0, TRUNK - 1u));
        assert(ds4_gpu_begin_commands());
        for (uint32_t il = 0; il < TRUNK; il++)
            assert(hy4_layer_ffn_body(g, &g_engine.model, &g_engine.weights.layer[il], il, rows, NULL));
        assert(ds4_gpu_end_commands());
        assert(hy4_tp_window_end());
        assert(g_win_begins == 1u && g_win_ends == 1u && !g_win_open && !g_win_commands_active_at_end);
        assert(g_win_rows == rows && g_win_form == DS4_TP_BLOCK_WHOLE_ROWS && g_win_n_slots == g_n_fired);
        assert(g_n_fired == 2u * (TRUNK - DENSE));
        for (uint32_t k = 0; k < g_n_fired; k++) {
            assert(g_fired[k].kind == 1u);
            assert(ds4_tp_batch_slot(g_fired[k].layer, g_fired[k].gate) == g_win_slots[k]);
            assert(g_fired[k].rows == g_win_slot_rows[k]);
        }
        hy4_graph_free(g);

        engine_setup(2, 1, HY4_TP_EXPERTS);
        g_tp_block_ctx = g_engine.tp.ctx;
        g = hy4_graph_alloc(64, 0, TRUNK - 1u, &g_engine, NULL);
        assert(g && g->tp_experts_only);
        g_n_fired = g_win_begins = g_win_ends = 0;
        g_win_open = g_win_fail_begin = g_win_commands_active_at_end = false;
        assert(hy4_forward_experts(g, &g_engine, rows, 0, 0, TRUNK - 1u));
        assert(g_win_begins == 1u && g_win_ends == 1u && !g_win_open && !g_win_commands_active_at_end);
        assert(g_win_n_slots == g_n_fired && g_n_fired == 2u * (TRUNK - DENSE));
        for (uint32_t k = 0; k < g_n_fired; k++) {
            assert(g_fired[k].kind == 1u);
            assert(ds4_tp_batch_slot(g_fired[k].layer, g_fired[k].gate) == g_win_slots[k]);
            assert(g_fired[k].rows == g_win_slot_rows[k]);
        }
        assert(!hy4_tp_window_wanted(g, 1u, 0, TRUNK - 1u));
        assert(!hy4_tp_window_wanted(g, 64u, 0, TRUNK - 1u));
        g_win_begins = g_win_ends = 0;
        assert(hy4_forward_experts(g, &g_engine, 1u, rows, 0, TRUNK - 1u));
        assert(g_win_begins == 0u && g_win_ends == 0u);
        g_win_fail_begin = true;
        assert(!hy4_forward_experts(g, &g_engine, rows, rows + 1u, 0, TRUNK - 1u));
        assert(!g_commands_active && !g_win_open && g_win_begins == 1u && g_win_ends == 0u);
        g_win_fail_begin = false;
        hy4_graph_free(g);
    }

    engine_setup(2, 0, HY4_TP_HEADS);
    g_tp_block_ctx = g_engine.tp.ctx;
    struct ds4_hy4_graph *gh = hy4_graph_alloc(64, 0, TRUNK - 1u, &g_engine, NULL);
    assert(gh);
    const uint32_t heads_rows = DS4_TP_BATCH_MAX_ROWS;
    g_n_fired = g_win_begins = g_win_ends = 0;
    g_win_open = g_win_fail_begin = g_win_commands_active_at_end = false;
    assert(hy4_tp_window_wanted(gh, heads_rows, 0, TRUNK - 1u));
    assert(hy4_tp_window_begin(gh, heads_rows, 0, TRUNK - 1u));
    assert(ds4_gpu_begin_commands());
    for (uint32_t il = 0; il < TRUNK; il++) {
        assert(hy4_tp_attn_gate(gh, il, heads_rows));
        assert(hy4_layer_ffn_body(gh, &g_engine.model, &g_engine.weights.layer[il], il, heads_rows, NULL));
    }
    assert(ds4_gpu_end_commands());
    assert(hy4_tp_window_end());
    assert(g_win_begins == 1u && g_win_ends == 1u && !g_win_open && !g_win_commands_active_at_end);
    assert(g_win_n_slots == g_n_fired && g_n_fired == TRUNK + (TRUNK - DENSE));
    for (uint32_t k = 0; k < g_n_fired; k++) {
        assert(ds4_tp_batch_slot(g_fired[k].layer, g_fired[k].gate) == g_win_slots[k]);
        assert(g_fired[k].rows == heads_rows && g_win_slot_rows[k] == heads_rows);
    }
    hy4_graph_free(gh);

    engine_setup(2, 1, HY4_TP_EXPERTS);
    g_tp_block_ctx = g_engine.tp.ctx;
    ds4_session sessions[10];
    ds4_decode_item items[10];
    for (uint32_t r = 0; r < 10u; r++) {
        struct ds4_hy4_graph *sg = hy4_graph_alloc(64, 0, TRUNK - 1u, &g_engine, NULL);
        assert(sg);
        sg->cap = 6u;
        sg->pos = 1u;
        sg->valid = true;
        sessions[r] = (ds4_session){.engine = &g_engine, .hy4_graph = sg};
        items[r] = (ds4_decode_item){&sessions[r], (int)r};
    }
    g_n_fired = g_begins = g_ends = g_waits = g_win_begins = g_win_ends = 0;
    g_win_open = g_win_commands_active_at_end = false;
    assert(ds4_gpu_begin_commands());
    assert(hy4_batch_encode_groups(items, 10, &g_engine, hy4_rows_experts));
    assert(g_commands_active && !g_win_open && g_win_begins == 2u && g_win_ends == 2u && !g_win_commands_active_at_end);
    assert(ds4_gpu_end_commands());
    for (uint32_t r = 0; r < 10u; r++) hy4_graph_free(sessions[r].hy4_graph);

    {
        ds4_session ws[2];
        for (uint32_t r = 0; r < 2u; r++) {
            struct ds4_hy4_graph *wg = hy4_graph_alloc(64, 0, TRUNK - 1u, &g_engine, NULL);
            assert(wg && wg->tp_experts_only);
            wg->pos = 10u + r * 5u;
            wg->valid = true;
            ws[r] = (ds4_session){.engine = &g_engine, .hy4_graph = wg,
                                  .checkpoint = {.len = (int)wg->pos}, .checkpoint_valid = true};
        }
        ds4_decode_item rep[5] = {
            {&ws[0], 1}, {&ws[0], 2}, {&ws[0], 3}, {&ws[1], 4}, {&ws[1], 5},
        };
        ds4_decode_item bad_rep[3] = {
            {&ws[0], 1}, {&ws[1], 4}, {&ws[0], 2},
        };
        assert(hy4_family_batch_supported(rep, 5, &g_engine));
        assert(!hy4_family_batch_supported(bad_rep, 3, &g_engine));
        g_win_begins = g_win_ends = 0;
        assert(ds4_gpu_begin_commands());
        assert(hy4_batch_encode_groups(rep, 5, &g_engine, hy4_rows_experts));
        assert(ds4_gpu_end_commands());
        assert(g_win_begins == 1u && g_win_ends == 1u && g_win_rows == 5u);
        hy4_graph_free(ws[0].hy4_graph);
        hy4_graph_free(ws[1].hy4_graph);
    }

    g_tp_block_ctx = NULL;
    printf("HY4 TP verify windows (EXPERTS leader/worker, HEADS, rows up to %u, 1-row bypass, begin failure, native batch): ok\n",
           (unsigned)DS4_TP_BATCH_MAX_ROWS);
}

static void check_dfly_held_and_deferred_keep(void) {
    engine_setup(1, 0, HY4_TP_EXPERTS);
    const uint32_t saved_vocab = g_ds4_shape.n_vocab;
    g_ds4_shape.n_vocab = 256u;
    ds4_engine eng = g_engine;
    eng.backend = DS4_BACKEND_METAL;
    eng.tp.active = false;
    eng.tp.ctx = NULL;
    eng.distributed.role = DS4_DISTRIBUTED_NONE;
    const bool saved_eng2 = g_hy4_engram[2];
    g_hy4_engram[2] = true;
    struct ds4_hy4_graph *g = hy4_graph_alloc(64, 0, TRUNK - 1u, &eng, NULL);
    assert(g && !g->tp_experts_only && g->tp_world < 2u);
    hy4_dfly_state df = {0};
    df.drafts = true;
    df.block = 8u;
    df.logits = pool_take(NULL, 0, (uint64_t)HY4_DFLY_CHUNK * DS4_N_VOCAB * sizeof(float));
    df.carry[0] = pool_take(NULL, 0, HY4_POOL_CARRY_BYTES);
    df.stash_v[0] = pool_take(NULL, 0, (uint64_t)HY4_DFLY_CHUNK * HY4_N_INDEXER_HEAD_DIM * sizeof(float));
    df.stash_g[0] = pool_take(NULL, 0, (uint64_t)HY4_DFLY_CHUNK * HY4_N_INDEXER_HEAD_DIM * sizeof(float));
    g->layer[0].pool_carry = pool_take(NULL, 0, HY4_POOL_CARRY_BYTES);
    g->df = &df;
    g->pos = 8u;
    g->valid = true;

    float *logits_buf = calloc(DS4_N_VOCAB, sizeof(float));
    assert(logits_buf);
    ds4_session s = {.engine = &eng, .hy4_graph = g, .logits = logits_buf, .checkpoint_valid = true};

    g_hy4_held_arm_session = &s;
    g->eng_table_rows = 0u;
    assert(!hy4_dfly_held_wanted(&s, 8u, 4u));
    const uint64_t page = (uint64_t)getpagesize();
    ds4_tensor nt = {.type = DS4_TENSOR_F8_E4M3, .dim = {HY4_N_PLE_HEAD_DIM, 8u}, .bytes = 8u * HY4_N_PLE_HEAD_DIM};
    eng.model.ngram_tensor = &nt;
    eng.model.ngram_map = (const uint8_t *)(uintptr_t)page;
    eng.model.ngram_map_bytes = 4u * page;
    g_hy4_engram_kept_map = eng.model.ngram_map;
    g_hy4_engram_kept_bytes = eng.model.ngram_map_bytes;
    g->eng_table_rows = 8u;
    assert(hy4_dfly_held_wanted(&s, 8u, 4u));
    g_hy4_engram_kept_map = NULL;
    g_hy4_engram_kept_bytes = 0u;
    g_hy4_engram[2] = saved_eng2;
    g_hy4_held_arm_session = NULL;

    const hy4_dfly_state saved = *g->df;
    assert(hy4_verify_begin(g, 8u, 4u));
    struct ds4_hy4_graph *h = ds4_spec_held_begin(&s.spec_held, &s, g, sizeof(*g));
    assert(h);
    assert(hy4_dfly_held_also_bytes() == offsetof(hy4_dfly_state, rewind_pending));
    assert(ds4_spec_held_also(&s.spec_held, g->df, hy4_dfly_held_also_bytes()));
    h->pos = 12u;
    g->df->verify_rows = 4u;
    assert(ds4_spec_held_end(&s.spec_held, true, 8u, 4u, 42));
    *g->df = saved;

    assert(hy4_dfly_adapt_want_cap(g->df, 7u, 0.22f) == 7u);
    g->df->last_draft_rows = 1u;
    g->df->adapt_hist[0] = 0u;
    g->df->adapt_at = 1u;
    assert(hy4_dfly_adapt_want_cap(g->df, 7u, 0.22f) == 2u);
    g->df->last_draft_rows = 4u;
    g->df->adapt_hist[1] = 3u;
    g->df->adapt_at = 2u;
    assert(hy4_dfly_adapt_want_cap(g->df, 7u, 0.22f) == 4u);
    assert(hy4_dfly_adapt_want_cap(g->df, 3u, 0.22f) == 3u);

    const int tokens[4] = {42, 7, 9, 11};
    assert(hy4_verify_begin(g, 8u, 4u));
    assert(hy4_held_take(&s, tokens, 8u, 4u));
    assert(s.spec_held.taken == 1u && s.spec_held.dropped_state == 0u);
    assert(g->pos == 12u && g->df->verify_rows == 4u);
    assert(g->df->last_draft_rows == 4u && g->df->adapt_hist[1] == 3u && g->df->adapt_at == 2u);

    g->df->rewind_pending = true;
    g->df->rewind_pos = 8u;
    g->df->rewind_kept = 2u;
    g->df->logits_pending = true;
    g->df->logits_pending_row = 1u;
    g->df->logits_pending_pos = 9u;

    g_fail_pool_carry = true;
    g_fail_tensor_read = true;
    assert(!hy4_dfly_flush_pending(&s));
    assert(g->df->rewind_pending && g->df->logits_pending);

    g_fail_pool_carry = false;
    assert(!hy4_dfly_flush_pending(&s));
    assert(!g->df->rewind_pending && g->df->logits_pending);

    g_fail_tensor_read = false;
    assert(hy4_dfly_flush_pending(&s));
    assert(!g->df->rewind_pending && !g->df->logits_pending);

    g->df->rewind_pending = true;
    g->df->logits_pending = true;
    hy4_graph_reset(g);
    assert(!g->df->rewind_pending && !g->df->logits_pending);
    assert(g->df->last_draft_rows == 0u && g->df->adapt_hist[0] == 0u && g->df->adapt_at == 0u);

    free(s.spec_held.before); free(s.spec_held.after);
    for (uint32_t i = 0; i < s.spec_held.n_also; i++) {
        free(s.spec_held.also[i].before);
        free(s.spec_held.also[i].after);
    }
    free(logits_buf);
    g->df = NULL;
    hy4_graph_free(g);
    g_ds4_shape.n_vocab = saved_vocab;
    printf("HY4 DFly2 held-CB adaptive state and fail-closed deferred keep: ok\n");
}

int main(void) {
    check_kv_record_type();
    check_layer_gates();
    check_tp_b16_select_layout();
    const uint32_t rows[] = {1, 4, 16, 48, 64};
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        for (hy4_tp_arm arm = HY4_TP_EXPERTS; arm <= HY4_TP_HEADS; arm++) check_leader(3, arm, rows[i]);
        check_worker(rows[i]);
    }
    g_native_leader = g_nax_available = true;
    check_leader(2, HY4_TP_EXPERTS, 1);
    check_leader(2, HY4_TP_EXPERTS, 4);
    check_leader(2, HY4_TP_EXPERTS, 16);
    check_leader(2, HY4_TP_EXPERTS, 128);
    check_leader(3, HY4_TP_EXPERTS, 128);
    check_leader(3, HY4_TP_EXPERTS, 4);
    g_native_leader = g_nax_available = false;
    check_native_worker(2, 1, 256, 128, 129);
    check_native_worker(3, 1, 128, 256, 132);
    check_native_worker(3, 2, 256, 128, 132);
    check_native_worker(2, 1, 128, 256, 4);
    check_native_worker(2, 1, 128, 256, 16);
    check_expert_entry();
    check_heads_worker();
    check_worker_context(2, 262144);
    check_worker_context(3, 4096);
    check_prefill_chunk(2048);
    check_prefill_chunk(4096);
    check_hello_chunk_normalization();
    check_dead_world();
    check_decode_fusion();
    check_verify_window();
    check_dfly_held_and_deferred_keep();
    return 0;
}
