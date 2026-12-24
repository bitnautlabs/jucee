#ifndef DS4_TP_H
#define DS4_TP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ds4.h"

typedef struct ds4_tp ds4_tp;

enum {
    DS4_TP_GATE_ATTN = 0,
    DS4_TP_GATE_FFN = 1,
    DS4_TP_GATE_SELECT = 2,
    DS4_TP_GATES_PER_LAYER = 3,
    DS4_TP_BATCH_MAX_ROWS = 48,
};

typedef struct {
    uint64_t gguf_bytes;
    uint32_t model_id;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t quant_bits;
    uint32_t ctx_size;
    uint32_t world;
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    uint64_t gate_slot_mask[DS4_TP_GATE_MASK_WORDS];
} ds4_tp_identity;

bool ds4_tp_enabled(const ds4_tp_options *opt);

uint32_t ds4_tp_world_size(const ds4_tp_options *opt);

typedef enum {
    DS4_TP_CLI_ERROR = -1,
    DS4_TP_CLI_NOT_MATCHED = 0,
    DS4_TP_CLI_MATCHED = 1,
} ds4_tp_cli_parse_result;

int ds4_tp_parse_cli_arg(
        const char *arg,
        int *index,
        int argc,
        char **argv,
        ds4_tp_options *opt,
        char *err,
        size_t errlen);
int ds4_tp_adopt_distributed_options(
        ds4_tp_options *tp,
        ds4_distributed_options *dist,
        char *err,
        size_t errlen);
void ds4_tp_usage(FILE *fp);

void ds4_tp_set_kernel_class(uint32_t bits);

uint32_t ds4_hy4_tp_prefill_chunk(uint32_t model_id);
uint32_t ds4_hy4_tp_exact_dim(uint32_t model_id);
uint64_t ds4_ergo_tp_ffn_row_bytes(uint32_t model_id, uint32_t n_embd, uint32_t world);
uint64_t ds4_m5_tp_ffn_row_bytes(uint32_t model_id, uint32_t n_embd, uint32_t world);
uint32_t ds4_hy4_kv_bits(uint32_t model_id);

int ds4_tp_validate_engine_options(
        const ds4_engine_options *opt,
        char *err,
        size_t errlen);

int ds4_tp_create(
        ds4_tp **out,
        const ds4_tp_options *opt,
        const ds4_tp_identity *id,
        char *err,
        size_t errlen);
void ds4_tp_free(ds4_tp *tp);
void ds4_tp_request_stop(ds4_tp *tp);

int ds4_tp_rank(const ds4_tp *tp);
bool ds4_tp_is_rdma(const ds4_tp *tp);
uint32_t ds4_tp_cables(const ds4_tp *tp);
int ds4_tp_peer_rdma_ok(const ds4_tp *tp);
void ds4_tp_set_payload_i64(ds4_tp *tp, uint32_t gates);
int ds4_tp_set_gate_schedule(ds4_tp *tp, uint32_t start, uint32_t step,
                             uint32_t per_token,
                             const uint64_t mask[DS4_TP_GATE_MASK_WORDS],
                             char *err, size_t errlen);
uint32_t ds4_tp_debug_hash(const ds4_tp *tp);

#define DS4_TP_SHARE_SLOTS 8u
uint64_t ds4_tp_gate_timeout(const ds4_tp *tp);
void ds4_tp_set_gate_timeout(ds4_tp *tp, uint64_t ms);
#define DS4_TP_IMAGE_GATE_TIMEOUT_MS 60000u
int ds4_tp_shares_machine(const ds4_tp *tp);
int ds4_tp_expert_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]);
int ds4_tp_expert_slots(uint32_t slots[DS4_TP_SHARE_SLOTS]);
int ds4_tp_prefill_expert_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]);
int ds4_tp_dense_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]);
int ds4_tp_prefill_dense_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]);
int ds4_tp_prefill_rows_shares(uint32_t shares[DS4_TP_SHARE_SLOTS]);
void ds4_tp_dense_range(const uint32_t shares[DS4_TP_SHARE_SLOTS], uint32_t rank,
                        uint32_t world, uint32_t units, uint32_t align,
                        uint32_t *first, uint32_t *count);
void ds4_tp_set_active_shares(const uint32_t *shares, uint32_t world);
bool ds4_tp_decode_unit_range(uint32_t rank, uint32_t world, uint32_t total_units,
                              uint32_t align, uint32_t *first_out, uint32_t *count_out);
bool ds4_tp_proportional_split(uint32_t rank, uint32_t world, uint32_t total_units,
                               uint32_t *first_out, uint32_t *count_out);
uint32_t ds4_tp_world(const ds4_tp *tp);
uint32_t ds4_tp_peer_ctx(const ds4_tp *tp);
bool ds4_tp_failed(const ds4_tp *tp);
void ds4_tp_mark_failed(ds4_tp *tp);
void ds4_tp_set_leader_carries_on(bool on);

static inline uint64_t ds4_tp_dense_cut_inline(uint64_t blocks, uint64_t sum, uint64_t total, uint32_t k,
                                               uint32_t world, uint64_t previous) {
    if (k == 0) return 0;
    const uint64_t bias = (total - 1u) / 2u;
    uint64_t c = total <= UINT32_MAX ? (blocks * sum + bias) / total :
        (uint64_t)(((__uint128_t)blocks * sum + bias) / total);
    if (blocks >= world) {
        if (c <= previous) c = previous + 1u;
        if (c > blocks - (world - k)) c = blocks - (world - k);
    }
    return c;
}

static inline void ds4_tp_dense_range_inline(const uint32_t *shares, uint32_t rank,
                                             uint32_t world, uint32_t units, uint32_t align,
                                             uint32_t *first, uint32_t *count) {
    if (align == 0) align = 1;
    if (world == 0 || world > DS4_TP_SHARE_SLOTS || rank >= world) { *first = 0; *count = 0; return; }
    const uint64_t blocks = units / align;
    uint64_t total = 0;
    for (uint32_t r = 0; shares && r < world; r++) total += shares[r];
    uint64_t lo, hi;
    if (total == 0) {
        const uint64_t per = blocks / world * align;
        lo = (uint64_t)rank * per;
        hi = rank + 1u == world ? units : lo + per;
    } else {
        uint64_t before = 0, previous = 0;
        for (uint32_t r = 0; r < rank; r++) {
            before += shares[r];
            if (blocks >= world)
                previous = ds4_tp_dense_cut_inline(blocks, before, total, r + 1u, world, previous);
        }
        if (blocks < world) previous = ds4_tp_dense_cut_inline(blocks, before, total, rank, world, 0);
        lo = previous * align;
        hi = rank + 1u == world ? units :
             ds4_tp_dense_cut_inline(blocks, before + shares[rank], total, rank + 1u, world, previous) * align;
    }
    *first = (uint32_t)lo;
    *count = (uint32_t)(hi - lo);
}

static inline void ds4_tp_dense_split_every_inline(const uint32_t *shares, uint32_t rank,
                                                   uint32_t world, uint32_t units, uint32_t align,
                                                   uint32_t *first, uint32_t *count) {
    if (align == 0) align = 1;
    bool every = true;
    for (uint32_t r = 0; r < world; r++) {
        uint32_t f = 0, n = 0;
        ds4_tp_dense_range_inline(shares, r, world, units, align, &f, &n);
        if (n == 0) every = false;
    }
    if (every) {
        ds4_tp_dense_range_inline(shares, rank, world, units, align, first, count);
        return;
    }
    const uint32_t per = units / align / world * align;
    *first = rank * per;
    *count = rank + 1u == world ? units - *first : per;
}

static inline uint32_t ds4_ergo_tp_ffn_align_inline(uint32_t width, uint32_t world) {
    if (width >= world * 64u && (width % 64u) == 0u) return 64u;
    if (width >= world * 32u && (width % 32u) == 0u) return 32u;
    return 1u;
}

static inline uint64_t ds4_tp_layout_row_bytes(uint64_t vec, uint64_t ffn, uint32_t slot) {
    return ffn && slot % DS4_TP_GATES_PER_LAYER == DS4_TP_GATE_FFN ? ffn : vec;
}

static inline uint64_t ds4_tp_layout_slot_offset(uint64_t vec, uint64_t ffn, uint32_t slot) {
    if (!ffn) return (uint64_t)slot * vec;
    const uint64_t ffn_slots = (slot + (DS4_TP_GATES_PER_LAYER - 1u - DS4_TP_GATE_FFN)) /
                               DS4_TP_GATES_PER_LAYER;
    return ((uint64_t)slot - ffn_slots) * vec + ffn_slots * ffn;
}

static inline uint64_t ds4_tp_layout_batch_base(uint64_t region, uint64_t ffn,
                                                uint32_t slots, uint32_t in_regions) {
    const uint64_t base = (in_regions + 1ull) * (region + (uint64_t)slots * 8u) +
                          16u + (uint64_t)slots * 4u;
    return ffn ? (base + 7u) & ~UINT64_C(7) : base;
}

static inline uint64_t ds4_tp_slab_layout_bytes(uint32_t n_layer, uint32_t n_embd,
                                                uint64_t ffn_row_bytes, uint32_t in_regions) {
    const uint32_t slots = n_layer * DS4_TP_GATES_PER_LAYER;
    const uint64_t region = ds4_tp_layout_slot_offset((uint64_t)n_embd * sizeof(float), ffn_row_bytes, slots);
    return ds4_tp_layout_batch_base(region, ffn_row_bytes, slots, in_regions) +
           (in_regions + 1ull) * DS4_TP_BATCH_MAX_ROWS * region;
}

static inline bool ds4_tp_batch_range_fits(uint32_t row0, uint32_t rows) {
    return rows != 0 && rows <= DS4_TP_BATCH_MAX_ROWS && row0 <= DS4_TP_BATCH_MAX_ROWS - rows;
}

uint64_t ds4_tp_slab_bytes(uint32_t n_layer, uint32_t n_embd,
                           uint32_t world, bool leader);
uint64_t ds4_tp_slab_bytes_for_link(const ds4_tp *tp);
uint64_t ds4_tp_gate_row_bytes(const ds4_tp *tp, uint32_t slot);
uint64_t ds4_tp_slab_out_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate);
uint64_t ds4_tp_slab_in_offset(const ds4_tp *tp, uint32_t layer, uint32_t gate);
uint64_t ds4_tp_slab_in_region_offset(const ds4_tp *tp, uint32_t region,
                                      uint32_t layer, uint32_t gate);
static inline uint32_t ds4_tp_batch_slot(uint32_t layer, uint32_t gate) {
    return layer * DS4_TP_GATES_PER_LAYER + gate;
}
uint64_t ds4_tp_slab_batch_out_offset(const ds4_tp *tp, uint32_t bslot);
uint64_t ds4_tp_slab_batch_in_offset(const ds4_tp *tp, uint32_t bslot);
uint64_t ds4_tp_slab_batch_in_region_offset(const ds4_tp *tp, uint32_t region,
                                            uint32_t bslot);
uint64_t ds4_tp_slab_gpu_flags_offset(const ds4_tp *tp);
int ds4_tp_attach_slab(ds4_tp *tp, void *base, char *err, size_t errlen);
void ds4_tp_detach_slab(ds4_tp *tp);

int ds4_tp_gate_exchange(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq);
int ds4_tp_gate_select(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq);
int ds4_tp_batch_gate_select_rows(ds4_tp *tp, uint32_t bslot, uint32_t row0, uint32_t rows,
                                  uint64_t seq);

int ds4_tp_batch_gate_exchange(ds4_tp *tp, uint32_t bslot, uint32_t rows,
                               uint64_t seq);
int ds4_tp_batch_gate_exchange_rows(ds4_tp *tp, uint32_t bslot, uint32_t row0,
                                    uint32_t rows, uint64_t seq);
enum {
    DS4_TP_BLOCK_WHOLE_ROWS = 0,
    DS4_TP_BLOCK_ROW_RANGES = 1,
};
int ds4_tp_batch_block_begin(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                             uint32_t n_slots, uint32_t rows_form);
int ds4_tp_batch_block_begin_slot_rows(ds4_tp *tp, uint32_t rows, const uint32_t *slots,
                                       const uint32_t *slot_rows, uint32_t n_slots,
                                       uint32_t rows_form);
int ds4_tp_batch_block_end(ds4_tp *tp);

int ds4_tp_big_gate_exchange(ds4_tp *tp, uint32_t layer, uint64_t seq,
                             const void *out, void *in, uint64_t bytes);
int ds4_tp_big_gate_exchange_sizes(ds4_tp *tp, uint32_t layer, uint64_t seq,
                                   const void *out, uint64_t bytes,
                                   void *in, uint64_t in_bytes);
int ds4_tp_agree_min_u32(ds4_tp *tp, uint32_t *value);
#define DS4_TP_AGREE_CARRY_MAX 84u
int ds4_tp_agree_min_u32_carry(ds4_tp *tp, uint32_t *value, const void *mine, void *by_rank, size_t len);

struct ds4_tp_decode_figure;
struct ds4_decode_move;
typedef int (*ds4_tp_before_pass_fn)(void *ud);
void ds4_tp_set_before_pass(ds4_tp *tp, ds4_tp_before_pass_fn fn, void *ud);
int ds4_tp_send_decode_figure(ds4_tp *tp, const struct ds4_tp_decode_figure *figure);
int ds4_tp_leader_decode_figures(ds4_tp *tp, struct ds4_tp_decode_figure *by_rank);
int ds4_tp_leader_send_split(ds4_tp *tp, const struct ds4_decode_move *move);
int ds4_tp_send_split_echo(ds4_tp *tp, uint32_t epoch, int refused);
void ds4_tp_set_split_epoch(ds4_tp *tp, uint32_t epoch);
uint32_t ds4_tp_split_epoch(const ds4_tp *tp);

typedef struct {
    uint64_t session_id;
    int32_t token;
    uint32_t reserved;
} ds4_tp_batch_item;

#define DS4_TP_NATIVE_BATCH_MAX_ITEMS ((UINT32_MAX - 16u) / sizeof(ds4_tp_batch_item))

enum {
    DS4_TP_BATCH_EXEC_MEMBERS = 1,
    DS4_TP_BATCH_EXEC_FLAG_ROWS = 2,
    DS4_TP_BATCH_EXEC_BIG_ROWS = 3,
    DS4_TP_BATCH_EXEC_FORM_MASK = 0xffu,
    DS4_TP_BATCH_EXEC_GLM_SHARED_SMALL = 1u << 8,
    DS4_TP_BATCH_EXEC_GLM_SHARED_PREFILL = 1u << 9,
};

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size);
int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id);
int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens);
int ds4_tp_send_sync_multimodal(ds4_tp *tp, uint64_t session_id,
                                const int *tokens, uint32_t n_tokens,
                                const ds4_vision_span *images,
                                uint32_t image_count);
int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token, int whole);
int ds4_tp_send_glm_mtp(ds4_tp *tp, uint64_t session_id,
                       uint64_t seq, int token, int limit, uint32_t flags);
int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos);
int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id);
int ds4_tp_send_eval_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                           uint32_t count);
bool ds4_tp_native_batch_groups_enabled(void);
int ds4_tp_check_native_batch(ds4_tp *tp, const ds4_tp_batch_item *items,
                              uint32_t count, uint32_t first_count,
                              uint32_t first_exec, uint32_t second_exec,
                              char *err, size_t errlen);
int ds4_tp_send_eval_batch_rows(ds4_tp *tp, const ds4_tp_batch_item *items,
                                uint32_t count);
int ds4_tp_finish_native_batch(ds4_tp *tp);
void ds4_tp_abort_native_batch(ds4_tp *tp);
uint32_t ds4_sessions_eval_batch_native_descriptor(ds4_decode_item *items,
                                                    int count, ds4_engine *e);
int ds4_sessions_eval_batch_native_rows(ds4_decode_item *items, int count,
                                       ds4_engine *e, ds4_session *prefill,
                                       const ds4_tokens *prefill_prompt, uint32_t exec,
                                       char *err, size_t errlen);
int ds4_tp_send_mixed_batch(ds4_tp *tp, uint64_t prefill_session_id,
                            const int *prompt, uint32_t prompt_count,
                            const ds4_tp_batch_item *items,
                            uint32_t count);
int ds4_tp_send_command_ack(ds4_tp *tp, uint64_t session_id, int status);
int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen);
int ds4_tp_wait_command_status(ds4_tp *tp, uint64_t session_id, int *status,
                               const char *operation, char *err, size_t errlen);
int ds4_tp_sync_checkpoint(ds4_tp *tp, ds4_session *session, uint32_t point, int current, int total,
                            uint32_t requested, uint32_t *agreed);
int ds4_tp_send_stop(ds4_tp *tp);

int ds4_tp_leader_wait_command_status(ds4_tp *tp, uint64_t session_id,
                                      int *status, const char *operation,
                                      char *err, size_t errlen);
int ds4_tp_leader_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                                   const char *operation, char *err,
                                   size_t errlen);
int ds4_tp_leader_sync_checkpoint(ds4_tp *tp, uint32_t point, int current,
                                  int total, uint32_t requested, uint32_t *agreed);

typedef enum {
    DS4_TP_FRAME_ERROR = -1,
    DS4_TP_FRAME_SYNC = 1,
    DS4_TP_FRAME_EVAL = 2,
    DS4_TP_FRAME_REWIND = 3,
    DS4_TP_FRAME_INVALIDATE = 4,
    DS4_TP_FRAME_STOP = 5,
    DS4_TP_FRAME_HASH = 6,
    DS4_TP_FRAME_RDMA_INFO = 7,
    DS4_TP_FRAME_SYNC_ACK = 8,
    DS4_TP_FRAME_RDMA_READY = 9,
    DS4_TP_FRAME_LOGITS = 10,
    DS4_TP_FRAME_VERIFY = 11,
    DS4_TP_FRAME_VERIFY_COMMIT = 12,
    DS4_TP_FRAME_SESSION_CREATE = 13,
    DS4_TP_FRAME_SESSION_DESTROY = 14,
    DS4_TP_FRAME_EVAL_BATCH = 15,
    DS4_TP_FRAME_MIXED_BATCH = 16,
    DS4_TP_FRAME_COMMAND_ACK = 17,
    DS4_TP_FRAME_SYNC_MULTIMODAL = 18,
    DS4_TP_FRAME_RDMA_WARM = 19,
    DS4_TP_FRAME_RDMA_POSTED = 20,
    DS4_TP_FRAME_GLM_MTP = 21,
    DS4_TP_FRAME_SYNC_CHECKPOINT = 22,
    DS4_TP_FRAME_PING = 23,
    DS4_TP_FRAME_MESH_ADDR = 24,
    DS4_TP_FRAME_MESH_ROSTER = 25,
    DS4_TP_FRAME_VOCAB_TOP = 26,
    DS4_TP_FRAME_VOCAB_FETCH = 27,
    DS4_TP_FRAME_DFLASH_DRAFTS = 28,
    DS4_TP_FRAME_DFLASH_KEEP = 29,
    DS4_TP_FRAME_CABLES = 30,
    DS4_TP_FRAME_STATE_PUSH = 31,
    DS4_TP_FRAME_STATE_PULL = 32,
    DS4_TP_FRAME_STATE_DATA = 33,
    DS4_TP_FRAME_SPEC_VERDICT = 34,
    DS4_TP_FRAME_DECODE_FIGURE = 35,
    DS4_TP_FRAME_SPLIT = 36,
    DS4_TP_FRAME_SPLIT_ECHO = 37,
    DS4_TP_FRAME_CHECK_NATIVE_BATCH = 38,
    DS4_TP_FRAME_EVAL_BATCH_ROWS = 39,
    DS4_TP_FRAME_STATE_TARGET_ONLY = 40,
    DS4_TP_FRAME_LINK_RECONF = 41,
    DS4_TP_FRAME_RECONNECT = 42,
    DS4_TP_FRAME_EVAL_BATCH_ROWS_DIRECT = 43,
    DS4_TP_FRAME_VOCAB_TOPS_BATCH = 44,
} ds4_tp_frame_type;

#define DS4_TP_DFLASH_DRAFTS_MAX 16

typedef struct {
    ds4_tp_frame_type type;
    uint64_t session_id;
    uint64_t seq;
    int value;
    int limit;
    int whole;
    uint32_t spec_flags;
    int *tokens;
    uint32_t n_tokens;
    ds4_tp_batch_item *items;
    uint32_t n_items;
    uint32_t first_count;
    uint32_t first_exec;
    uint32_t second_exec;
    ds4_tp_batch_item native_items[2 * DS4_TP_BATCH_MAX_ROWS];
    const ds4_tp_batch_item *native_rows;
    ds4_vision_span *images;
    uint32_t n_images;
    uint8_t *blob;
    uint64_t blob_bytes;
} ds4_tp_command;

int ds4_tp_recv_command(
        ds4_tp *tp,
        ds4_tp_command *command,
        char *err,
        size_t errlen);
void ds4_tp_command_free(ds4_tp_command *command);

int ds4_tp_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash, char *err, size_t errlen);

enum {
    DS4_TP_PROF_LEADER_EVAL_SINCE_RELEASE,
    DS4_TP_PROF_LEADER_CYCLE_SINCE_RELEASE,
    DS4_TP_PROF_LEADER_CYCLE_ACK_WAIT,
    DS4_TP_PROF_WORKER_EVAL_SINCE_RELEASE,
    DS4_TP_PROF_WORKER_CYCLE_SINCE_RELEASE,
    DS4_TP_PROF_WORKER_VERIFY_SINCE_RELEASE,
    DS4_TP_PROF_WORKER_COMMAND_WAIT,
    DS4_TP_PROF_WORKER_COMMIT_WAIT,
    DS4_TP_PROF_BARRIER_DECODE,
    DS4_TP_PROF_BARRIER_VERIFY,
    DS4_TP_PROF_BARRIER_BULK,
    DS4_TP_PROF_LOGITS_MERGE,
    DS4_TP_PROF_PING,
    DS4_TP_PROF_NGRAM_READ,
    DS4_TP_PROF_WORKER_SNAPSHOT,
    DS4_TP_PROF_BLOCK_POST_RECV,
    DS4_TP_PROF_BLOCK_POST_SEND,
    DS4_TP_PROF_BLOCK_PEER_WAIT,
    DS4_TP_PROF_KINDS
};
int ds4_tp_profile_enabled(void);
void ds4_tp_profile_note(int kind, double ms);
int ds4_tp_leader_ping(ds4_tp *tp, int count);
int ds4_tp_leader_health_check(ds4_tp *tp);
int ds4_tp_worker_handle_link_reconf(ds4_tp *tp, const void *blob, uint64_t bytes);

typedef void (*ds4_tp_side_fn)(int fd, void *ctx);
int ds4_tp_side_serve(ds4_tp *tp, ds4_tp_side_fn fn, void *ctx);
void ds4_tp_side_stop(ds4_tp *tp);
int ds4_tp_side_connect(ds4_tp *tp, char *err, size_t errlen);
int ds4_tp_side_connect_peer(ds4_tp *tp, uint32_t peer_rank, char *err, size_t errlen);
int ds4_tp_side_write(int fd, const void *buf, size_t len);
int ds4_tp_side_read(int fd, void *buf, size_t len);

#define DS4_TP_SCHED_MAX_STEPS 8u
#define DS4_TP_SCHED_MAX_BUFS 12u
#define DS4_TP_SCHED_NONE 0xFFu
typedef enum {
    DS4_TP_SCHED_MESH = 0,
    DS4_TP_SCHED_HEADS = 1,
    DS4_TP_SCHED_CUBE = 2,
    DS4_TP_SCHED_RING = 3,
    DS4_TP_SCHED_KINDS
} ds4_tp_sched_kind;
typedef struct {
    uint8_t n_xfer;
    struct { uint8_t peer, send, recv; } xfer[7];
    uint8_t n_add;
    struct { uint8_t dst, a, b; } add[10];
} ds4_tp_sched_step;
typedef struct {
    uint8_t n_steps;
    uint8_t n_bufs;
    uint8_t result;
    ds4_tp_sched_step step[DS4_TP_SCHED_MAX_STEPS];
} ds4_tp_sched;
int ds4_tp_sched_build(ds4_tp_sched_kind kind, uint32_t world, uint32_t rank,
                       ds4_tp_sched *out);
int ds4_tp_sched_check_tables(const ds4_tp_sched *tables, uint32_t world,
                              char *why, size_t whylen);

int ds4_tp_mesh(const ds4_tp *tp);
int ds4_tp_gate_allreduce(ds4_tp *tp, uint32_t layer, uint32_t gate, uint64_t seq);
int ds4_tp_batch_gate_allreduce(ds4_tp *tp, uint32_t bslot, uint32_t rows, uint64_t seq);
int ds4_tp_batch_gate_allreduce_rows(ds4_tp *tp, uint32_t bslot, uint32_t row0, uint32_t rows,
                                     uint64_t seq);
int ds4_tp_big_gate_allreduce(ds4_tp *tp, uint32_t layer, uint64_t seq,
                              void *out, void *in, uint64_t bytes, int i64);
int ds4_tp_big_gate_select(ds4_tp *tp, uint32_t layer, uint64_t seq, const void *out, void *in,
                           uint64_t bytes);
int ds4_tp_big_gate_route(ds4_tp *tp, uint32_t layer, uint64_t seq, const void *out, uint64_t bytes,
                          void *in, uint64_t in_bytes, uint32_t shape);
int ds4_tp_big_gate_exchange_peer(ds4_tp *tp, uint32_t peer, uint32_t layer, uint64_t seq,
                                  const void *out, uint64_t bytes, void *in, uint64_t in_bytes);
int ds4_tp_big_gate_allgather(ds4_tp *tp, uint32_t layer, uint64_t seq,
                              const void *out, void *in, uint64_t chunk_bytes);

int ds4_tp_leader_hash_check(ds4_tp *tp, uint64_t seq, uint64_t hash,
                             char *err, size_t errlen);

int ds4_tp_send_logits_slice(ds4_tp *tp, const float *slice, uint32_t count);
int ds4_tp_recv_logits_slice(ds4_tp *tp, float *slice, uint32_t count);

#define DS4_TP_VOCAB_TOP_K 64u
typedef struct {
    int32_t id;
    float logit;
} ds4_tp_vocab_cand;
typedef struct {
    uint32_t count;
    int32_t argmax_id;
    float argmax_logit;
    uint32_t reserved;
    ds4_tp_vocab_cand cand[DS4_TP_VOCAB_TOP_K];
} ds4_tp_vocab_top;
int ds4_tp_send_vocab_top(ds4_tp *tp, const ds4_tp_vocab_top *top);
int ds4_tp_leader_recv_vocab_tops(ds4_tp *tp, ds4_tp_vocab_top *tops);
int ds4_tp_send_vocab_tops_batch(ds4_tp *tp, const ds4_tp_vocab_top *tops, uint32_t count);
int ds4_tp_leader_recv_vocab_tops_batch(ds4_tp *tp, ds4_tp_vocab_top *tops, uint32_t count);
int ds4_tp_send_state_push(ds4_tp *tp, uint64_t session_id, const void *payload, uint64_t bytes);
enum { DS4_TP_STATE_TARGET_ONLY = -1 };
int ds4_tp_finish_state_push(ds4_tp *tp, uint64_t session_id, int local_status, bool *target_only,
                             char *err, size_t errlen);
int ds4_tp_send_state_pull(ds4_tp *tp, uint64_t session_id);
int ds4_tp_leader_recv_state(ds4_tp *tp, bool at_checkpoint, uint8_t **datas, uint64_t *bytes);
int ds4_tp_send_state_data(ds4_tp *tp, const void *data, uint64_t bytes);

int ds4_tp_send_vocab_fetch(ds4_tp *tp, uint64_t session_id);
int ds4_tp_leader_recv_logits_ranges(ds4_tp *tp, float *logits,
                                     const uint32_t *first, const uint32_t *count);

int ds4_tp_leader_recv_logits_slices(ds4_tp *tp, float *buf, uint32_t slice,
                                     uint32_t last_slice);

#define DS4_TP_GLM_SPEC_LIMIT_MAX 17
#define DS4_TP_SPEC_LEADER_JUDGES (1u << 16)
#define DS4_TP_SPEC_START_SNAPSHOT (1u << 17)
#define DS4_TP_SPEC_FLAGS (DS4_TP_SPEC_LEADER_JUDGES | DS4_TP_SPEC_START_SNAPSHOT)

typedef enum {
    DS4_TP_VERIFY_ROLLBACK_REPLAY = 0,
    DS4_TP_VERIFY_COMMIT_FULL = 1,
    DS4_TP_VERIFY_COMMIT_PREFIX = 2,
} ds4_tp_verify_commit_mode;

int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n);
int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t token_count);
int ds4_tp_recv_verify_commit(ds4_tp *tp, int32_t *mode, int32_t *token_count);
int ds4_tp_send_dflash_drafts(ds4_tp *tp, int32_t n, const int *toks);
int ds4_tp_recv_dflash_drafts(ds4_tp *tp, int32_t *n, int *toks);
int ds4_tp_send_dflash_keep(ds4_tp *tp, int32_t keep);
int ds4_tp_recv_dflash_keep(ds4_tp *tp, int32_t *keep);
int ds4_tp_send_spec_verdict(ds4_tp *tp, int32_t kept, int32_t replacement);
int ds4_tp_recv_spec_verdict(ds4_tp *tp, int32_t *kept, int32_t *replacement);

int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt);

#endif
