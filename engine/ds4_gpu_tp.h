#ifndef DS4_GPU_TP_H
#define DS4_GPU_TP_H

#include <stddef.h>
#include <stdint.h>
#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif
#ifdef __cplusplus
extern "C" {
#endif

typedef int (*ds4_gpu_tp_exchange_fn)(void *ud, uint32_t layer, uint32_t gate, uint64_t seq);
typedef int (*ds4_gpu_tp_batch_exchange_fn)(void *ud, uint32_t bslot,
                                          uint32_t row0, uint32_t rows, uint64_t seq);
typedef void (*ds4_gpu_tp_select_poison_fn)(void *ud, uint32_t layer, uint32_t gate,
                                            uint32_t rows);
enum {
    DS4_TP_BIG_SHAPE_REDUCE = 0,
    DS4_TP_BIG_SHAPE_ROW = 1,
    DS4_TP_BIG_SHAPE_PEER = 2,
    DS4_TP_BIG_SHAPE_SELECT = 3,
    DS4_TP_BIG_SHAPE_I64 = 0x10,
    DS4_TP_BIG_SHAPE_ROWS = 0x20,
    DS4_TP_BIG_SHAPE_ROWS_MIX = 0x40,
    DS4_TP_BIG_SHAPE_ROWS_PARTIAL = 0x80,
    DS4_TP_BIG_SHAPE_HY4_EXACT = 0x100,
    DS4_TP_BIG_SHAPE_BF16 = 0x200
};
enum {
    DS4_TP_ROLE_BOTH = 0,
    DS4_TP_ROLE_SEND = 1,
    DS4_TP_ROLE_RECV = 2
};
enum { DS4_TP_SELECT_FOOTER_BYTES = 16 };
#define DS4_TP_PREFILL_GATE_WAIT_MS 60000u
typedef int (*ds4_gpu_tp_big_exchange_fn)(void *ud, uint32_t layer,
                                        uint64_t seq, const void *out,
                                        void *in, uint64_t bytes,
                                        uint64_t in_bytes, uint32_t shape);

void ds4_gpu_tp_prefer_coherent_gates(int on);
int ds4_gpu_tp_init(uint32_t rank, uint32_t world, ds4_gpu_tensor *slab,
                    uint64_t gpu_flags_off, uint64_t out_off, uint64_t vec_bytes,
                    ds4_gpu_tp_exchange_fn fn, void *ud);
void ds4_gpu_tp_shutdown(void);
int ds4_gpu_tp_failed(void);
double ds4_gpu_tp_since_release_ms(void);
typedef int (*ds4_gpu_tp_agree_min_fn)(void *ud, uint32_t *rows, const void *mine, void *by_rank, size_t len);
void ds4_gpu_tp_set_agree_min(ds4_gpu_tp_agree_min_fn fn, void *ud);
int ds4_gpu_tp_agree_min_u32(uint32_t *rows);
int ds4_gpu_tp_agree_min_carry(uint32_t *rows, const void *mine, void *by_rank, size_t len);
void ds4_gpu_tp_world_fail(void);
void ds4_gpu_tp_gate_waits_begin(void);
void ds4_gpu_tp_gate_waits_report(uint32_t tokens);
int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate);
int ds4_gpu_tp_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t role, uint64_t tag);
void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn);
void ds4_gpu_tp_set_batch_slots(uint64_t out_off, uint64_t slot_stride);
#ifdef __APPLE__
void ds4_gpu_tp_set_ffn_row_bytes(uint64_t bytes);
#endif
void ds4_gpu_tp_set_select_slots(uint64_t in_off, uint64_t batch_in_off);
void ds4_gpu_tp_set_select_poison(ds4_gpu_tp_select_poison_fn fn, void *ud);
int ds4_gpu_tp_batch_gate_encode_rows(uint32_t layer, uint32_t gate, uint32_t row0, uint32_t rows);
uint64_t ds4_gpu_tp_batch_gate_publish(uint32_t layer, uint32_t gate, uint32_t row0, uint32_t rows);
int ds4_gpu_tp_batch_gate_wait(uint64_t seq);
int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t gate, uint32_t rows);
uint64_t ds4_gpu_tp_batch_gate_publish_role(uint32_t layer, uint32_t gate, uint32_t row0,
                                            uint32_t rows, uint32_t role, uint64_t tag);
int ds4_gpu_tp_batch_gate_wait_role(uint64_t seq, uint32_t role);
int ds4_gpu_tp_batch_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t rows,
                                      uint32_t role, uint64_t tag);
void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn);
int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                              const ds4_gpu_tensor *out_t,
                              ds4_gpu_tensor *in_t, uint64_t bytes,
                              uint32_t shape);
int ds4_gpu_tp_big_gate_encode_sizes(uint32_t layer, uint32_t rows,
                                    const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                    ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                    uint32_t shape);
uint64_t ds4_gpu_tp_big_gate_publish_sizes(uint32_t layer, uint32_t rows,
                                           const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                           ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                           uint32_t shape);
uint64_t ds4_gpu_tp_big_gate_publish_kind(uint32_t layer, uint32_t gate, uint32_t rows,
                                          const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                          ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                          uint32_t shape);
int ds4_gpu_tp_big_gate_encode_kind(uint32_t layer, uint32_t gate, uint32_t rows,
                                    const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                    ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                    uint32_t shape);
int ds4_gpu_tp_big_gate_wait_seq(uint64_t seq);
int ds4_gpu_tp_pending_release_block(void);
void ds4_gpu_tp_rows_gate_mark(uint64_t seq, uint32_t own_rows, uint32_t total_rows, uint32_t tail_min_rows,
                               uint32_t rank_min_rows);
void ds4_gpu_tp_rows_home_mark(uint32_t own_rows, uint32_t total_rows, uint32_t tail_min_rows,
                               uint32_t rank_min_rows);
int ds4_gpu_tp_rows_last_mix_wait(double *wait_ms);
void ds4_gpu_tp_rows_order_note(int own_first, double min_ms);
typedef struct {
    uint32_t chunk, layers, own_rows, total_rows, own_row_layers, total_row_layers, experts;
    uint32_t handoff_us, stages_us, experts_us, handoff_wait_us, mix_wait_us, partial_wait_us;
} ds4_tp_rows_figures;
void ds4_gpu_tp_rows_chunk_take(ds4_tp_rows_figures *out);
void ds4_gpu_tp_rows_plan_said(const char *plan);
void ds4_gpu_tp_rows_plan_fields(uint32_t epoch, const char *weights, const char *experts);
enum { DS4_TP_DECODE_WINDOW_PASSES = 32 };
typedef struct ds4_tp_decode_figure {
    uint64_t passes;
    uint32_t rank, epoch, window, compute_us, attention_us, ffn_us, rows, reserved;
} ds4_tp_decode_figure;
int ds4_gpu_tp_decode_figure(ds4_tp_decode_figure *out);
void ds4_gpu_tp_decode_tables_said(uint32_t epoch, const char *experts, const char *heads);

void ds4_gpu_tp_set_session_batch_mode(int enabled);
int ds4_gpu_tp_decode_split_flush_safe(void);
#define DS4_TP_PREFETCH_MAX 8u
int ds4_gpu_tp_gate_prefetch_plan(uint32_t gate,
                                const void *model_map, uint64_t model_size,
                                const uint64_t *offsets, const uint64_t *bytes,
                                uint32_t count);
int ds4_gpu_tp_gate_prefetch_on(void);
void ds4_gpu_tp_suspend_expert_sharding(int suspend);
void ds4_gpu_tp_set_expert_shares(const uint32_t *shares, uint32_t world);
void ds4_gpu_tp_set_expert_slots(const uint32_t *slots, uint32_t world);
int ds4_gpu_tp_expert_slots_on(void);
int ds4_gpu_tp_set_decode_expert_plan(const uint32_t *experts, uint32_t world);
const ds4_gpu_tensor *ds4_gpu_tp_slot_masked_ids(const ds4_gpu_tensor *selected, uint32_t n_tokens,
                                                 uint32_t n_used);
void ds4_gpu_tp_set_prefill_expert_shares(const uint32_t *shares, uint32_t world);
void ds4_gpu_tp_set_expert_windows(const uint32_t *first, const uint32_t *count, uint32_t world);
int ds4_gpu_tp_set_prefill_expert_plan(const uint32_t *experts, uint32_t world);
void ds4_gpu_tp_set_expert_phase(int prefill);
void ds4_gpu_tp_prefer_event_gates(int on);
double ds4_gpu_measure_read_gbps(const void *model_map, uint64_t model_size,
                                 uint64_t offset, uint64_t bytes);

void ds4_gpu_tp_keepalive_pause(int paused);
void ds4_gpu_tp_keepalive_idle(int waiting);
void ds4_gpu_tp_set_attn_head_split(int enabled, uint32_t head_base, uint32_t head_count);
void ds4_gpu_tp_attn_head_range(uint32_t n_head, uint32_t group,
                               uint32_t *head_base, uint32_t *head_count);

#ifdef __cplusplus
}
#endif
#endif
