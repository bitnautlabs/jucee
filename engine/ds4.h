#ifndef DS4_H
#define DS4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ds4_ssd.h"
#include "ds4_qwen_config.h"

typedef enum {
    DS4_BACKEND_METAL,
    DS4_BACKEND_CUDA,
    DS4_BACKEND_CPU,
} ds4_backend;

typedef enum {
    DS4_THINK_NONE,
    DS4_THINK_HIGH,
    DS4_THINK_MAX,
    DS4_THINK_LOW,
    DS4_THINK_MEDIUM,
} ds4_think_mode;
#define DS4_THINK_LEVEL_BASE 1000

typedef enum {
    DS4_LOG_DEFAULT,
    DS4_LOG_PREFILL,
    DS4_LOG_GENERATION,
    DS4_LOG_KVCACHE,
    DS4_LOG_TOOL,
    DS4_LOG_WARNING,
    DS4_LOG_TIMING,
    DS4_LOG_OK,
    DS4_LOG_ERROR,
} ds4_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
    uint64_t *starts;
    uint64_t *ends;
    bool has_offsets;
} ds4_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} ds4_token_score;

#define DS4_DEFAULT_TEMPERATURE 1.0f
#define DS4_DEFAULT_TOP_P 1.0f
#define DS4_DEFAULT_MIN_P 0.05f

typedef struct ds4_engine ds4_engine;
typedef struct ds4_session ds4_session;

typedef void (*ds4_session_progress_fn)(void *ud, const char *event, int current, int total);
typedef bool (*ds4_session_cancel_fn)(void *ud);

typedef int (*ds4_prefill_helper_fn)(void *ud, ds4_session *s, const int *tokens, uint32_t upto, uint32_t chunk,
                                     char *err, size_t errlen);
void ds4_engine_set_prefill_helper(ds4_engine *e, ds4_prefill_helper_fn fn, void *ud);
#define DS4_SESSION_SYNC_INTERRUPTED 2
#define DS4_SESSION_SYNC_RANK_DROPPED 3

typedef enum {
    DS4_DISTRIBUTED_NONE = 0,
    DS4_DISTRIBUTED_COORDINATOR,
    DS4_DISTRIBUTED_WORKER,
} ds4_distributed_role;

typedef struct {
    uint32_t start;
    uint32_t end;
    bool has_output;
    bool set;
} ds4_distributed_layers;

typedef enum {
    DS4_TP_NONE = 0,
    DS4_TP_LEADER,
    DS4_TP_WORKER,
} ds4_tp_role;

typedef enum {
    DS4_TP_TRANSPORT_AUTO = 0,
    DS4_TP_TRANSPORT_RDMA,
    DS4_TP_TRANSPORT_TCP,
} ds4_tp_transport;

typedef struct {
    ds4_distributed_role role;
    ds4_distributed_layers layers;
    const char *listen_host;
    int listen_port;
    const char *coordinator_host;
    int coordinator_port;
    uint32_t prefill_chunk;
    uint32_t prefill_window;
    uint32_t activation_bits;
    ds4_tp_transport transport;
    const char *rdma_device;
    int rdma_gid_index;
    bool rdma_gid_index_set;
    bool replay_check;
    bool decode_profile;
    bool debug;
} ds4_distributed_options;

typedef struct {
    ds4_tp_role role;
    bool requested;
    const char *listen_host;
    int listen_port;
    bool listen_ready;
    int listen_fd;
    const char *leader_host;
    int leader_port;
    ds4_tp_transport transport;
    const char *said_as;
    uint32_t timeout_sec;
    const char *rdma_device;
    int rdma_gid_index;
    bool rdma_gid_index_set;
    bool glm_token_prefill;
    int debug_hash;
    uint32_t workers;
    uint32_t rank;
} ds4_tp_options;

typedef struct {
    const char *model_path;
    const char *mtp_path;
    const char *vision_path;
    ds4_backend backend;
    int n_threads;
    int context_size;
    uint32_t prefill_chunk;
    int mtp_draft_tokens;
    float mtp_margin;
    float dspark_confidence_threshold;
    const char *directional_steering_file;
    const char *expert_profile_path;
    float directional_steering_attn;
    float directional_steering_ffn;
    int power_percent;
    uint32_t ssd_streaming_cache_experts;
    uint64_t ssd_streaming_cache_bytes;
    uint32_t ssd_streaming_full_layers;
    uint32_t ssd_streaming_preload_experts;
    uint64_t simulate_used_memory_bytes;
    uint64_t memory_ceiling_bytes;
    uint64_t ram_ceiling_bytes;
    const char *spec_draft_path;
    uint32_t spec_draft_context;
    uint32_t spec_draft_chunk;
    uint64_t vision_cache_bytes;
    bool warm_weights;
    bool quality;
    bool glm_mtp;
    bool glm_mtp_timing;
    bool dspark;
    bool dspark_strict;
    bool dspark_exact_sampling;
    bool dspark_confidence_threshold_set;
    bool dflash;
    bool cuda_tensor_parallel;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool ssd_streaming_full_layers_set;
    bool inspect_only;
    bool print_spans;
    bool tp_engram_local_mask_set;
    uint32_t tp_engram_local_mask;
    int placement_ctx_hint;
    int placement_session_count_hint;
    bool share_session_prefill_workspace;
    bool first_token_test;
    bool metal_graph_test;
    bool load_slice;
    uint32_t load_layer_start;
    uint32_t load_layer_end;
    bool load_output;
    ds4_distributed_options distributed;
    ds4_tp_options tp;
} ds4_engine_options;

typedef struct {
    float *data;
    uint32_t token_count;
    uint32_t layout;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t width;
    uint32_t height;
    uint32_t content_width;
    uint32_t content_height;
    uint8_t fingerprint[32];
} ds4_vision_embedding;

typedef struct {
    uint32_t token_start;
    uint32_t token_count;
    uint8_t fingerprint[32];
} ds4_vision_identity;

typedef struct {
    uint32_t token_start;
    ds4_vision_embedding embedding;
} ds4_vision_span;

typedef void (*ds4_token_emit_fn)(void *ud, int token);
typedef void (*ds4_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
    uint64_t shared_scratch_bytes;
    uint64_t process_scratch_bytes;
    uint32_t prefill_cap;
    uint32_t raw_cap;
    uint32_t comp_cap;
} ds4_context_memory;

typedef struct {
    uint8_t *ptr;
    uint64_t len;
    uint64_t cap;
} ds4_session_snapshot;

typedef struct {
    char *path;
    uint64_t bytes;
    FILE *stream;
} ds4_session_payload_file;

uint32_t ds4_engine_session_count(const ds4_engine *e);
int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt);
uint32_t ds4_engine_spec_draft_capacity(const ds4_engine *e);

uint64_t ds4_qwen_runtime_bound_bytes(const ds4_qwen_config *cfg,
                                      uint32_t full_attention_layers,
                                      uint32_t context_capacity,
                                      uint32_t chunk);
bool ds4_qwen_runtime_bound_for_file(const char *model_path,
                                     uint32_t context_capacity,
                                     uint32_t chunk,
                                     uint64_t *out_runtime_bytes,
                                     uint64_t *out_model_bytes);

int ds4_model_span_fits_wired_budget(uint64_t span_bytes,
                                     uint64_t physical_bytes,
                                     uint64_t wired_limit_bytes);

struct ds4_gpu_config;
int ds4_engine_create_with_gpu_config(ds4_engine **out,
                                       const ds4_engine_options *opt,
                                       const struct ds4_gpu_config *gpu_cfg);
void ds4_engine_close(ds4_engine *e);
void ds4_engine_summary(ds4_engine *e);
int ds4_engine_vocab_size(ds4_engine *e);
uint32_t ds4_engine_prefill_chunk(ds4_engine *e);
bool ds4_engine_shares_session_workspace(const ds4_engine *e);
ds4_context_memory ds4_engine_session_memory(const ds4_engine *e, int ctx_size);
uint64_t ds4_engine_planned_bytes(const ds4_engine *e, int ctx_size);
uint64_t ds4_session_admit_bytes(const ds4_engine *e, int ctx_size, uint32_t held, uint64_t measured);
int ds4_engine_power(ds4_engine *e);
int ds4_engine_set_power(ds4_engine *e, int power_percent);
const char *ds4_engine_model_name(ds4_engine *e);
int ds4_engine_layer_count(ds4_engine *e);
int ds4_engine_tp_layer_count(ds4_engine *e);
enum { DS4_TP_GATE_MASK_WORDS = 4 };
void ds4_engine_tp_gate_schedule(ds4_engine *e,
                                 uint32_t *start,
                                 uint32_t *step,
                                 uint32_t *per_token,
                                 uint64_t mask[DS4_TP_GATE_MASK_WORDS]);
uint32_t ds4_engine_layer_compress_ratio(ds4_engine *e, uint32_t layer);
uint64_t ds4_engine_hidden_f32_values(ds4_engine *e);
int ds4_engine_embd_dim(ds4_engine *e);
uint64_t ds4_engine_model_bytes(ds4_engine *e);
bool ds4_engine_has_vision(ds4_engine *e);
bool ds4_engine_vision_typed_token(ds4_engine *e, int token);
int ds4_engine_vision_encode_file(ds4_engine *e,
                                  const char *path,
                                  ds4_vision_embedding *out,
                                  char *error,
                                  size_t error_cap);
int ds4_engine_vision_encode_memory(ds4_engine *e,
                                    const uint8_t *encoded,
                                    size_t encoded_len,
                                    ds4_vision_embedding *out,
                                    char *error,
                                    size_t error_cap);
void ds4_vision_embedding_free(ds4_vision_embedding *embedding);
bool ds4_vision_embedding_copy(ds4_vision_embedding *out, const ds4_vision_embedding *src, uint32_t row_width);
void ds4_vision_spans_free(ds4_vision_span *spans, size_t count);
int ds4_prompt_append_vision(ds4_engine *e,
                             ds4_tokens *tokens,
                             ds4_vision_span *span,
                             ds4_vision_embedding *embedding,
                             char *error,
                             size_t error_cap);
int ds4_chat_append_multimodal_message(ds4_engine *e,
                                       ds4_tokens *tokens,
                                       const char *role,
                                       const char *const *text_parts,
                                       ds4_vision_embedding *embeddings,
                                       size_t image_count,
                                       ds4_vision_span *spans,
                                       char *error,
                                       size_t error_cap);
int ds4_engine_tp_vocab_split(ds4_engine *e);
int ds4_engine_tp_vocab_range(uint32_t rank, uint32_t *first, uint32_t *count);
double ds4_engine_tp_since_release_ms(void);
void ds4_engine_tp_worker_waiting(int waiting);
struct ds4_decode_move;
struct ds4_tp_decode_figure;
int ds4_engine_tp_split_apply(ds4_engine *e, const struct ds4_decode_move *move, uint32_t *epoch);
int ds4_engine_tp_decode_figure_due(ds4_engine *e, struct ds4_tp_decode_figure *figure);
bool ds4_engine_glm_layer_payload_bytes(ds4_engine *e,
                                        uint32_t layer,
                                        uint32_t full_live,
                                        uint32_t key_dim,
                                        uint32_t value_dim,
                                        uint32_t compact_live,
                                        uint32_t index_live,
                                        bool packed,
                                        uint64_t *out);
bool ds4_engine_ds41_layer_payload_bytes(ds4_engine *e,
                                         uint32_t layer,
                                         uint32_t raw_live,
                                         uint32_t comp_live,
                                         uint32_t index_live,
                                         bool packed,
                                         uint64_t *out);
int ds4_engine_model_id(ds4_engine *e);
bool ds4_engine_is_glm_dsa(ds4_engine *e);
bool ds4_engine_is_glm53(ds4_engine *e);
bool ds4_engine_is_qwen4(ds4_engine *e);
bool ds4_engine_is_muse(ds4_engine *e);
bool ds4_engine_is_mistral5(ds4_engine *e);
const char *ds4_muse_reasoning_strength(ds4_think_mode mode);
char *ds4_muse_system_text(const char *instructions, const char *tools_text,
                           const char *first_tool, ds4_think_mode mode);
char *ds4_muse_escape(const char *text);
#define DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS 12u
uint64_t ds4_qwen4_payload_layer_bytes(uint32_t il, uint32_t rows, uint32_t mtp_rows);
#define DS4_STAGE_PAYLOAD_U32_FIELDS 9u
bool ds4_engine_is_hy4(ds4_engine *e);
bool ds4_engine_is_ergo(ds4_engine *e);
const char *ds4_ergo_default_system(void);
struct ds4_marker_list;
const struct ds4_marker_list *ds4_engine_marker_list(ds4_engine *e);
const char *ds4_engine_tokenizer_split(ds4_engine *e);
#define DS4_HY4_TK ":6124c78e"
#define DS4_HY4_TK_OPENSOURCE ":opensource"
#define DS4_HY4_LIT_START(tk) "<｜hy_start" tk "｜>"
#define DS4_HY4_LIT_MIDDLE(tk) "<｜hy_middle" tk "｜>"
#define DS4_HY4_LIT_END(tk) "<｜hy_end" tk "｜>"
#define DS4_HY4_LIT_THINK_START(tk) "<think" tk ">"
#define DS4_HY4_LIT_THINK_END(tk) "</think" tk ">"
#define DS4_HY4_LIT_TOOL_CALLS_START(tk) "<tool_calls" tk ">"
#define DS4_HY4_LIT_TOOL_CALLS_END(tk) "</tool_calls" tk ">"
#define DS4_HY4_LIT_TOOL_CALL_START(tk) "<tool_call" tk ">"
#define DS4_HY4_LIT_TOOL_CALL_END(tk) "</tool_call" tk ">"
#define DS4_HY4_LIT_ARG_KEY_START(tk) "<arg_key" tk ">"
#define DS4_HY4_LIT_ARG_KEY_END(tk) "</arg_key" tk ">"
#define DS4_HY4_LIT_ARG_VALUE_START(tk) "<arg_value" tk ">"
#define DS4_HY4_LIT_ARG_VALUE_END(tk) "</arg_value" tk ">"
#define DS4_HY4_LIT_TOOL_RESPONSE_START(tk) "<tool_response" tk ">"
#define DS4_HY4_LIT_TOOL_RESPONSE_END(tk) "</tool_response" tk ">"
#define DS4_HY4_LIT_REASONING_MODE(tk) "<｜reasoning_mode" tk "｜>"
#define DS4_HY4_LIT_IMAGE_START(tk) "<｜hy_image▁start" tk "｜>"
#define DS4_HY4_LIT_IMAGE_PAD(tk) "<｜hy_image▁pad" tk "｜>"
#define DS4_HY4_LIT_IMAGE_END(tk) "<｜hy_image▁end" tk "｜>"
#define DS4_HY4_LIT_TOOL_FORMAT(tk) \
    "For function call returns, you should first print " DS4_HY4_LIT_TOOL_CALLS_START(tk) \
    "\nFor each function call, you should return object like:\n" \
    DS4_HY4_LIT_TOOL_CALL_START(tk) "{function-name}" \
    DS4_HY4_LIT_ARG_KEY_START(tk) "{arg-key-1}" DS4_HY4_LIT_ARG_KEY_END(tk) \
    DS4_HY4_LIT_ARG_VALUE_START(tk) "{arg-value-1}" DS4_HY4_LIT_ARG_VALUE_END(tk) \
    DS4_HY4_LIT_ARG_KEY_START(tk) "{arg-key-2}" DS4_HY4_LIT_ARG_KEY_END(tk) \
    DS4_HY4_LIT_ARG_VALUE_START(tk) "{arg-value-2}" DS4_HY4_LIT_ARG_VALUE_END(tk) \
    "..." DS4_HY4_LIT_TOOL_CALL_END(tk) \
    "\nAt the end of function call returns, you should print " DS4_HY4_LIT_TOOL_CALLS_END(tk)
#define HY4_START DS4_HY4_LIT_START(DS4_HY4_TK)
#define HY4_MIDDLE DS4_HY4_LIT_MIDDLE(DS4_HY4_TK)
#define HY4_END DS4_HY4_LIT_END(DS4_HY4_TK)
#define HY4_THINK_START DS4_HY4_LIT_THINK_START(DS4_HY4_TK)
#define HY4_THINK_END DS4_HY4_LIT_THINK_END(DS4_HY4_TK)
#define HY4_TOOL_CALLS_START DS4_HY4_LIT_TOOL_CALLS_START(DS4_HY4_TK)
#define HY4_TOOL_CALLS_END DS4_HY4_LIT_TOOL_CALLS_END(DS4_HY4_TK)
#define HY4_TOOL_CALL_START DS4_HY4_LIT_TOOL_CALL_START(DS4_HY4_TK)
#define HY4_TOOL_CALL_END DS4_HY4_LIT_TOOL_CALL_END(DS4_HY4_TK)
#define HY4_ARG_KEY_START DS4_HY4_LIT_ARG_KEY_START(DS4_HY4_TK)
#define HY4_ARG_KEY_END DS4_HY4_LIT_ARG_KEY_END(DS4_HY4_TK)
#define HY4_ARG_VALUE_START DS4_HY4_LIT_ARG_VALUE_START(DS4_HY4_TK)
#define HY4_ARG_VALUE_END DS4_HY4_LIT_ARG_VALUE_END(DS4_HY4_TK)
#define HY4_TOOL_RESPONSE_START DS4_HY4_LIT_TOOL_RESPONSE_START(DS4_HY4_TK)
#define HY4_TOOL_RESPONSE_END DS4_HY4_LIT_TOOL_RESPONSE_END(DS4_HY4_TK)
#define HY4_REASONING_MODE DS4_HY4_LIT_REASONING_MODE(DS4_HY4_TK)
#define HY4_IMAGE_START DS4_HY4_LIT_IMAGE_START(DS4_HY4_TK)
#define HY4_IMAGE_PAD DS4_HY4_LIT_IMAGE_PAD(DS4_HY4_TK)
#define HY4_IMAGE_END DS4_HY4_LIT_IMAGE_END(DS4_HY4_TK)
#define HY4_TOOL_FORMAT DS4_HY4_LIT_TOOL_FORMAT(DS4_HY4_TK)
typedef struct ds4_hy4_tags {
    const char *start;
    const char *middle;
    const char *end;
    const char *think_start;
    const char *think_end;
    const char *tool_calls_start;
    const char *tool_calls_end;
    const char *tool_call_start;
    const char *tool_call_end;
    const char *arg_key_start;
    const char *arg_key_end;
    const char *arg_value_start;
    const char *arg_value_end;
    const char *tool_response_start;
    const char *tool_response_end;
    const char *reasoning_mode;
    const char *image_start;
    const char *image_pad;
    const char *image_end;
    const char *tool_format;
    const char *system_turn;
    const char *user_turn;
    const char *tool_turn;
    const char *assistant_turn;
    const char *assistant_think_open;
    const char *assistant_think_empty;
    const char *think_empty;
    const char *arg_key_end_value_start;
    const char *arg_arguments_open;
    const char *end_tool_turn;
    const char *reasoning_effort_prefix;
} ds4_hy4_tags;
#define DS4_HY4_TAGS_INIT(tk) { \
    .start = DS4_HY4_LIT_START(tk), \
    .middle = DS4_HY4_LIT_MIDDLE(tk), \
    .end = DS4_HY4_LIT_END(tk), \
    .think_start = DS4_HY4_LIT_THINK_START(tk), \
    .think_end = DS4_HY4_LIT_THINK_END(tk), \
    .tool_calls_start = DS4_HY4_LIT_TOOL_CALLS_START(tk), \
    .tool_calls_end = DS4_HY4_LIT_TOOL_CALLS_END(tk), \
    .tool_call_start = DS4_HY4_LIT_TOOL_CALL_START(tk), \
    .tool_call_end = DS4_HY4_LIT_TOOL_CALL_END(tk), \
    .arg_key_start = DS4_HY4_LIT_ARG_KEY_START(tk), \
    .arg_key_end = DS4_HY4_LIT_ARG_KEY_END(tk), \
    .arg_value_start = DS4_HY4_LIT_ARG_VALUE_START(tk), \
    .arg_value_end = DS4_HY4_LIT_ARG_VALUE_END(tk), \
    .tool_response_start = DS4_HY4_LIT_TOOL_RESPONSE_START(tk), \
    .tool_response_end = DS4_HY4_LIT_TOOL_RESPONSE_END(tk), \
    .reasoning_mode = DS4_HY4_LIT_REASONING_MODE(tk), \
    .image_start = DS4_HY4_LIT_IMAGE_START(tk), \
    .image_pad = DS4_HY4_LIT_IMAGE_PAD(tk), \
    .image_end = DS4_HY4_LIT_IMAGE_END(tk), \
    .tool_format = DS4_HY4_LIT_TOOL_FORMAT(tk), \
    .system_turn = DS4_HY4_LIT_START(tk) "system" DS4_HY4_LIT_MIDDLE(tk), \
    .user_turn = DS4_HY4_LIT_START(tk) "user" DS4_HY4_LIT_MIDDLE(tk), \
    .tool_turn = DS4_HY4_LIT_START(tk) "tool" DS4_HY4_LIT_MIDDLE(tk), \
    .assistant_turn = DS4_HY4_LIT_START(tk) "assistant" DS4_HY4_LIT_MIDDLE(tk), \
    .assistant_think_open = DS4_HY4_LIT_START(tk) "assistant" DS4_HY4_LIT_MIDDLE(tk) DS4_HY4_LIT_THINK_START(tk), \
    .assistant_think_empty = DS4_HY4_LIT_START(tk) "assistant" DS4_HY4_LIT_MIDDLE(tk) DS4_HY4_LIT_THINK_START(tk) DS4_HY4_LIT_THINK_END(tk), \
    .think_empty = DS4_HY4_LIT_THINK_START(tk) DS4_HY4_LIT_THINK_END(tk), \
    .arg_key_end_value_start = DS4_HY4_LIT_ARG_KEY_END(tk) DS4_HY4_LIT_ARG_VALUE_START(tk), \
    .arg_arguments_open = DS4_HY4_LIT_ARG_KEY_START(tk) "arguments" DS4_HY4_LIT_ARG_KEY_END(tk) DS4_HY4_LIT_ARG_VALUE_START(tk), \
    .end_tool_turn = DS4_HY4_LIT_END(tk) DS4_HY4_LIT_START(tk) "tool" DS4_HY4_LIT_MIDDLE(tk), \
    .reasoning_effort_prefix = DS4_HY4_LIT_REASONING_MODE(tk) "reasoning_effort:", \
}
const ds4_hy4_tags *ds4_hy4_active_tags(void);
void ds4_hy4_set_opensource_tags(bool opensource);
uint64_t ds4_qwen4_payload_ple_bytes(void);
uint64_t ds4_qwen4_payload_pos_bytes(uint32_t rows);
uint64_t ds4_qwen4_payload_frontier_bytes(uint32_t rows, uint32_t mtp_rows);
void ds4_qwen4_payload_header(uint32_t *h, uint32_t ctx,
                              uint32_t prefill_cap, uint32_t ctx_cap, uint32_t rows, uint32_t vocab);
bool ds4_qwen4_payload_header_ok(const uint32_t *h, uint32_t vocab);
uint32_t ds4_qwen4_ple_layer(void);
uint32_t ds4_qwen4_layer_count(void);
const char *ds4_qwen4_reasoning_effort_text(ds4_think_mode mode);
const char *ds4_hy4_reasoning_effort_text(ds4_think_mode mode);
const char *ds4_backend_name(ds4_backend backend);
bool ds4_think_mode_enabled(ds4_think_mode mode);
int ds4_think_mode_level(ds4_think_mode mode);
bool ds4_think_mode_parse_level(const char *text, ds4_think_mode *out);
const char *ds4_think_mode_name(ds4_think_mode mode);
const char *ds4_think_max_prefix(void);
const char *ds4_glm_reasoning_effort_text(ds4_think_mode mode);
uint32_t ds4_think_max_min_context(void);
ds4_think_mode ds4_think_mode_for_context(ds4_think_mode mode, int ctx_size);
ds4_context_memory ds4_context_memory_estimate(ds4_backend backend, int ctx_size);
ds4_context_memory ds4_context_memory_estimate_with_prefill(
        ds4_backend backend,
        int ctx_size,
        uint32_t prefill_chunk);
ds4_context_memory ds4_context_memory_estimate_with_prefill_mode(
        ds4_backend backend,
        int ctx_size,
        uint32_t prefill_chunk,
        bool ssd_streaming);
bool ds4_log_is_tty(FILE *fp);
void ds4_log(FILE *fp, ds4_log_type type, const char *fmt, ...);
int ds4_engine_generate_argmax(ds4_engine *e, const ds4_tokens *prompt,
                               int n_predict, int ctx_size,
                               ds4_token_emit_fn emit,
                               ds4_generation_done_fn done,
                               void *emit_ud,
                               ds4_session_progress_fn progress,
                               void *progress_ud);
int ds4_engine_collect_imatrix(ds4_engine *e,
                               const char *dataset_path,
                               const char *output_path,
                               int ctx_size,
                               int max_prompts,
                               int max_tokens,
                               int min_expert_samples);
void ds4_engine_dump_tokens(ds4_engine *e, const ds4_tokens *tokens);
bool ds4_cli_prompt_is_rendered(const char *prompt);
const char *ds4_cli_default_system_prompt(void);
int ds4_dump_cli_tokenization(const char *model_path, const char *system, const char *prompt,
                              bool raw, ds4_think_mode think_mode, int ctx_size, FILE *fp);
int ds4_dump_text_tokenization(const char *model_path, const char *text, FILE *fp);
int ds4_dump_chat_tokenization(const char *model_path,
                               const char *system,
                               const char *prompt,
                               ds4_think_mode think_mode,
                               int ctx_size,
                               FILE *fp);
int ds4_engine_head_test(ds4_engine *e, const ds4_tokens *prompt);
bool ds4_engine_is_glm_dsa(ds4_engine *e);
bool ds4_engine_is_deepseek41(ds4_engine *e);
bool ds4_engine_packs_records(ds4_engine *e);
uint64_t ds4_engine_v4_kv_row_bytes(bool packed);
uint64_t ds4_engine_v4_index_row_bytes(bool packed);
const char *ds4_deepseek41_reasoning_effort_text(ds4_think_mode mode);
int ds4_engine_first_token_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_full_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_prompt_test(ds4_engine *e, const ds4_tokens *prompt, int ctx_size);

void ds4_tokens_push(ds4_tokens *tv, int token);
void ds4_tokens_free(ds4_tokens *tv);
void ds4_tokens_copy(ds4_tokens *dst, const ds4_tokens *src);
bool ds4_tokens_starts_with(const ds4_tokens *tokens, const ds4_tokens *prefix);

void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out);
void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out);
void ds4_tokenize_text_offsets(ds4_engine *e, const char *text, ds4_tokens *out);
void ds4_tokenize_rendered_chat_offsets(ds4_engine *e, const char *text, ds4_tokens *out);
char *ds4_decode_text(ds4_engine *e, const ds4_tokens *tokens);
int ds4_tokenize_text_file(const char *model_path, const char *text, ds4_tokens *out);
int ds4_tokenize_rendered_chat_file(const char *model_path, const char *text, ds4_tokens *out);
int ds4_decode_text_file(const char *model_path, const int *ids, int n, char **out);
bool ds4_token_span_contiguous(const ds4_tokens *tokens, int i0, int i1,
                               uint64_t start, uint64_t end);
char *ds4_render_qwen_one_shot(const char *system, const char *content);
char *ds4_render_qwen_serialized(const char *system, const char *content);
char *ds4_chat_template(const char *model_path);
void ds4_chat_begin(ds4_engine *e, ds4_tokens *tokens);
void ds4_encode_chat_prompt(
        ds4_engine *e,
        const char *system,
        const char *prompt,
        ds4_think_mode think_mode,
        ds4_tokens *out);
void ds4_chat_append_max_effort_prefix(ds4_engine *e, ds4_tokens *tokens);
void ds4_chat_append_think_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode mode);
void ds4_chat_append_message(ds4_engine *e, ds4_tokens *tokens, const char *role, const char *content);
void ds4_chat_append_assistant_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode think_mode);
void ds4_chat_append_system_rendered(ds4_engine *e, ds4_tokens *tokens, const char *rendered,
                                     bool with_think_mode, ds4_think_mode think_mode);

char *ds4_token_text(ds4_engine *e, int token, size_t *len);
bool ds4_token_text_matches_prefix(ds4_engine *e, int token, const char *text,
                                    size_t text_bytes, size_t *matched_bytes);
int ds4_token_eos(ds4_engine *e);
bool ds4_token_is_stop(ds4_engine *e, int token);
bool ds4_token_is_thinking_control(ds4_engine *e, int token);
bool ds4_token_is_stop_for_think_mode(ds4_engine *e,
                                      int token,
                                      ds4_think_mode mode);
int ds4_token_user(ds4_engine *e);
int ds4_token_assistant(ds4_engine *e);

struct ds4_tp;
int ds4_engine_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *err, size_t errlen);
void ds4_engine_tp_unbind(ds4_engine *e);
bool ds4_engine_tp_try_carry_on(ds4_engine *e);

int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx_size);
bool ds4_session_room(uint32_t held, uint64_t each, const char *where, char *why, size_t whylen);
void ds4_session_free(ds4_session *s);
int ds4_session_power(ds4_session *s);
int ds4_session_set_power(ds4_session *s, int power_percent);
float ds4_session_directional_steering_ffn(ds4_session *s);
int ds4_session_set_directional_steering_ffn(ds4_session *s, float scale);
bool ds4_session_is_distributed(ds4_session *s);
void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud);
void ds4_session_set_display_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud);
void ds4_session_set_cancel(ds4_session *s, ds4_session_cancel_fn fn, void *ud);
void ds4_session_report_progress(ds4_session *s, const char *event, int current, int total);
int ds4_session_distributed_route_ready(ds4_session *s, char *err, size_t errlen);

typedef struct {
    uint32_t first_layer, last_layer;
    bool has_output;
    uint64_t registration_tag;
} ds4_restore_route_rank;

typedef struct {
    uint64_t generation;
    uint32_t count;
    bool busy;
    ds4_restore_route_rank ranks[2];
} ds4_restore_route_snapshot;

void ds4_session_restore_route(const ds4_session *s, ds4_restore_route_snapshot *out);

typedef enum {
    DS4_SESSION_REWRITE_ERROR = -1,
    DS4_SESSION_REWRITE_OK = 0,
    DS4_SESSION_REWRITE_REBUILD_NEEDED = 1,
} ds4_session_rewrite_result;

#define DS4_SESSION_SYNC_INTERRUPTED 2
#define DS4_SESSION_SYNC_RANK_DROPPED 3
int ds4_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
int ds4_session_sync_multimodal(ds4_session *s,
                                const ds4_tokens *prompt,
                                const ds4_vision_span *images,
                                size_t image_count,
                                char *err,
                                size_t errlen);
bool ds4_session_vision_prefix_matches(const ds4_session *s,
                                       const ds4_vision_span *images,
                                       size_t image_count);
bool ds4_session_vision_prefix_matches_until(const ds4_session *s,
                                             const ds4_vision_span *images,
                                             size_t image_count,
                                             int keep);
bool ds4_session_vision_state_matches(const ds4_session *s,
                                      const ds4_vision_span *images,
                                      size_t image_count);
bool ds4_session_vision_fingerprint_prefix_matches(const ds4_session *s,
                                                   const ds4_vision_span *images,
                                                   size_t image_count);
bool ds4_session_rebase_vision_state(const ds4_session *s,
                                     ds4_vision_span *images, size_t image_count);
bool ds4_session_has_vision_state(const ds4_session *s);
size_t ds4_session_vision_identity_count(const ds4_session *s);
bool ds4_session_vision_identity_at(const ds4_session *s, size_t i,
                                    ds4_vision_identity *out);
bool ds4_session_vision_saved_identities(const ds4_session *s, ds4_vision_identity **out, size_t *count);
typedef bool (*ds4_vision_replay_fn)(void *ud, const ds4_vision_identity *id, ds4_vision_embedding *out,
                                     char *err, size_t errlen);
void ds4_session_set_vision_replay(ds4_session *s, ds4_vision_replay_fn fn, void *ud);
bool ds4_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common);
ds4_session_rewrite_result ds4_session_rewrite_from_common(
        ds4_session *s, const ds4_tokens *prompt, int common,
        char *err, size_t errlen);
int ds4_session_common_prefix(ds4_session *s, const ds4_tokens *prompt);
bool ds4_session_checkpoint_valid(const ds4_session *s);
ds4_session *ds4_session_new_test_checkpoint(const int *tokens, int n);
void ds4_session_free_test_checkpoint(ds4_session *s);
void ds4_session_test_set_engine(ds4_session *s, ds4_engine *e);
void ds4_session_test_set_checkpoint_valid(ds4_session *s, bool valid);
void ds4_session_test_set_rewind_floor(ds4_session *s, int floor);
ds4_engine *ds4_engine_new_test_dummy(void);
void ds4_engine_test_set_tokens(ds4_engine *e, const char *const *pieces, int n);
void ds4_engine_free_test_dummy(ds4_engine *e);
void ds4_session_set_test_images(ds4_session *s,
                                 const ds4_vision_span *images, size_t n);
int ds4_session_argmax(ds4_session *s);
int ds4_session_argmax_excluding(ds4_session *s, int excluded_id);
int ds4_session_argmax_ignoring_eos(ds4_session *s,
                                    ds4_think_mode think_mode);
int ds4_session_sample_ignoring_stop(ds4_session *s,
                                     float temperature, int top_k,
                                     float top_p, float min_p, uint64_t *rng,
                                     ds4_think_mode think_mode);
int ds4_sample_logits(const float *logits, int n_vocab, float temperature,
                      int top_k, float top_p, float min_p, uint64_t *rng);
int ds4_session_sample(ds4_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
#ifdef DS4_TEST_HOOKS
uint32_t ds4_test_qwen4_accept_plan(uint32_t verify_rows, uint32_t match_mask,
                                    uint32_t *live_row, uint32_t *restore_snapshot);
int ds4_test_context_copy_proposal(const int *history, int history_len,
                                   int first_token, int min_match,
                                   int *drafts, int draft_cap);
int ds4_test_sample_compact_topk(const int32_t *ids, const float *logits,
                                 uint32_t candidate_count, int top_k,
                                 float temperature, float top_p, float min_p,
                                 const int *excluded, uint32_t excluded_count,
                                 uint64_t *rng);
int ds4_test_sample_logits(const float *logits, uint32_t n_vocab,
                           float temperature, int top_k,
                           float top_p, float min_p, uint64_t *rng,
                           float *prob_scratch);
int ds4_test_sampling_probabilities(const float *logits, uint32_t n_vocab,
                                    float temperature, int top_k,
                                    float top_p, float min_p, float *probs);
int ds4_test_speculative_sample(const float *target_logits,
                                const float *draft_logits,
                                uint32_t n_vocab,
                                float temperature,
                                int top_k,
                                float top_p,
                                float min_p,
                                uint64_t *rng,
                                float *target_probs,
                                float *draft_probs);
int ds4_test_speculative_delta_sample(const float *target_logits,
                                      uint32_t n_vocab,
                                      int draft_token,
                                      float temperature,
                                      int top_k,
                                      float top_p,
                                      float min_p,
                                      uint64_t *rng,
                                      float *target_probs);
int ds4_test_argmax_excluding_logits(const float *logits, uint32_t n_vocab,
                                     int excluded_id);
uint64_t ds4_test_mixed_native_count(void);
uint64_t ds4_test_ds41_batch_count(void);
#endif
int ds4_session_top_logprobs(ds4_session *s, ds4_token_score *out, int k);
int ds4_session_token_logprob(ds4_session *s, int token, ds4_token_score *out);
int ds4_session_copy_logits(ds4_session *s, float *out, int cap);
int ds4_session_tp_copy_own_logits(ds4_session *s, float *out, int cap);
int ds4_session_tp_send_vocab_slice(ds4_session *s, char *err, size_t errlen);
int ds4_session_tp_load_state(ds4_session *s, const uint8_t *payload, uint64_t bytes,
                              bool *target_only, char *err, size_t errlen);
int ds4_session_tp_load_state_stream(ds4_session *s, FILE *fp, uint64_t bytes,
                                     bool *target_only, char *err, size_t errlen);
void ds4_session_tp_set_restore_target_only(ds4_session *s);
int ds4_session_tp_local_state(ds4_session *s, uint8_t **out, uint64_t *out_bytes,
                               char *err, size_t errlen);
void ds4_session_tp_set_vocab_whole(ds4_session *s, bool whole);
int ds4_session_set_logits(ds4_session *s, const float *logits, int n);
void ds4_session_gpu_warmup(ds4_session *s);
int ds4_session_eval(ds4_session *s, int token, char *err, size_t errlen);

typedef struct {
    ds4_session *session;
    int token;
} ds4_decode_item;

int ds4_sessions_eval_batch(ds4_decode_item *items, int count,
                            char *err, size_t errlen);
#define DS4_BATCH_ROWS_REFUSED (-2)
int ds4_sessions_eval_batch_rows(ds4_decode_item *items, int count,
                                 char *err, size_t errlen);
int ds4_sessions_eval_batch_report(ds4_decode_item *items, int count, bool rows_only,
                                   unsigned *native_rows, char *err, size_t errlen);
int ds4_sessions_eval_batch_speculative_argmax(ds4_decode_item *items, int count,
                                               int (*accepted)[2], int *n_accepted,
                                               char *err, size_t errlen);
#define DS4_BATCH_SPEC_MAX_TOKENS 17
int ds4_sessions_eval_batch_speculative_argmax_wide(
        ds4_decode_item *items, int count,
        int (*accepted)[DS4_BATCH_SPEC_MAX_TOKENS], int *n_accepted,
        char *err, size_t errlen);
typedef struct {
    bool exclude_stop;
    int eos_token;
    ds4_think_mode think_mode;
} ds4_decode_mask;
typedef struct ds4_spec_sampling {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    uint64_t *rng;
} ds4_spec_sampling;
int ds4_sessions_eval_batch_speculative_argmax_wide_masked(
        ds4_decode_item *items, const ds4_decode_mask *masks, int count,
        int (*accepted)[DS4_BATCH_SPEC_MAX_TOKENS], int *n_accepted,
        char *err, size_t errlen);
int ds4_sessions_try_batch_verify(
        ds4_decode_item *items, const ds4_decode_mask *masks, int count,
        int (*accepted)[DS4_BATCH_SPEC_MAX_TOKENS], int *n_accepted,
        char *err, size_t errlen);
int ds4_sessions_eval_batch_with_prefill(
        ds4_decode_item *items, int count,
        ds4_session *prefill_session, const ds4_tokens *prefill_prompt,
        char *err, size_t errlen);
int ds4_session_eval_speculative_argmax(ds4_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
int ds4_session_eval_speculative_argmax_ignoring_eos(
        ds4_session *s, int first_token, int max_tokens, int eos_token,
        ds4_think_mode think_mode,
        int *accepted, int accepted_cap, char *err, size_t errlen);
int ds4_session_eval_speculative(ds4_session *s, int first_token,
                                 int max_tokens, int eos_token,
                                 float temperature, int top_k,
                                 float top_p, float min_p, uint64_t *rng,
                                 int *accepted, int accepted_cap,
                                 char *err, size_t errlen);
int ds4_session_eval_speculative_masked(ds4_session *s, int first_token, int max_tokens,
                                        const ds4_decode_mask *mask, float temperature, int top_k,
                                        float top_p, float min_p, uint64_t *rng,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
int ds4_session_tp_spec_cycle(ds4_session *s, const int *drafts, int draft_n,
                              char *err, size_t errlen);
int ds4_session_glm_tp_spec_cycle(ds4_session *s, int token, int limit,
                                 char *err, size_t errlen);
void ds4_session_tp_cycle_ack_id(ds4_session *s, uint64_t session_id);
bool ds4_session_tp_take_cycle_ack(ds4_session *s);
void ds4_session_tp_set_cycle_flags(ds4_session *s, uint32_t flags);
int ds4_session_tp_cycle_check_hash(ds4_session *s, int kept, char *err, size_t errlen);
typedef struct {
    uint64_t cycles;
    uint64_t accepted_cycles;
    uint64_t depth2_cycles;
    uint64_t depth3_cycles;
    uint64_t depth4_cycles;
    uint64_t copy_cycles;
    uint64_t copy_proposed;
    uint64_t copy_accepted;
    uint64_t copy_full;
} ds4_session_spec_stats;
bool ds4_session_get_spec_stats(const ds4_session *s,
                                ds4_session_spec_stats *out);
bool ds4_session_draft_counts(const ds4_session *s, uint64_t *cycles, uint64_t *proposed);
void ds4_session_invalidate(ds4_session *s);
typedef enum {
    DS4_REWIND_NOTHING,
    DS4_REWIND_KEPT,
    DS4_REWIND_FROM_ZERO,
} ds4_rewind_outcome;

ds4_rewind_outcome ds4_session_rewind(ds4_session *s, int pos);
bool ds4_session_can_rewind_to(const ds4_session *s, int pos);
bool ds4_session_rewind_supported(const ds4_session *s);
bool ds4_session_rewinds_in_place(const ds4_session *s);
typedef int (*ds4_block_limit_fn)(void *ud, const int *toks, int n);
void ds4_session_set_block_limit(ds4_session *s, ds4_block_limit_fn fn, void *ud);
void ds4_session_set_greedy_request(ds4_session *s, bool greedy);
void ds4_session_set_spec_sampling(ds4_session *s, const ds4_spec_sampling *sp);
void ds4_session_set_batch_gpu_argmax(ds4_session *s, bool allow, const ds4_decode_mask *mask);
int ds4_session_pos(ds4_session *s);
int ds4_session_resume_pos(ds4_session *s);
int ds4_session_sync_start(const ds4_session *s);
int ds4_session_prefill_snapshot_atmost(ds4_session *s, int max_pos);
int ds4_session_restore_prefill_snapshot(ds4_session *s, int pos);
int ds4_session_ctx(ds4_session *s);
int ds4_session_prefill_cap(ds4_session *s);
int ds4_session_prefill_chunk(ds4_session *s);
int ds4_session_prefill_frontier(ds4_session *s, const ds4_tokens *prompt);
int ds4_session_cold_store_len(ds4_session *s, int prompt_len, int store_len);
int ds4_engine_routed_quant_bits(ds4_engine *e);
bool ds4_engine_has_output_head(ds4_engine *e);
bool ds4_engine_has_mtp(ds4_engine *e);
int ds4_engine_mtp_draft_tokens(ds4_engine *e);
bool ds4_engine_mtp_exact_sampling(ds4_engine *e);
const ds4_tokens *ds4_session_tokens(ds4_session *s);

int ds4_session_layer_slice_reset(ds4_session *s, char *err, size_t errlen);
bool ds4_session_slice_can_reposition(const ds4_session *s);
int ds4_session_slice_unwind_one(ds4_session *s);
int ds4_session_slice_rewind_token(ds4_session *s, int token);
int ds4_session_eval_layer_slice(ds4_session *s,
                                 const int *tokens,
                                 uint32_t n_tokens,
                                 uint32_t pos0,
                                 uint32_t layer_start,
                                 uint32_t layer_end,
                                 const float *input_hc,
                                 float *output_hc,
                                 bool output_logits,
                                 float *logits,
                                 char *err,
                                 size_t errlen);
void ds4_session_set_dist_verify_rows(ds4_session *s, uint32_t n);
void ds4_session_set_dist_verify_sampled(ds4_session *s, bool sampled);
void ds4_session_set_dflash_defer_commit(ds4_session *s, bool defer);
bool ds4_session_dflash_ready(const ds4_session *s);
bool ds4_session_dflash_every_stage(const ds4_session *s);
uint32_t ds4_session_dflash_capture_count(const ds4_session *s, bool local);
uint32_t ds4_session_dflash_capture_row_values(const ds4_session *s, bool local);
uint32_t ds4_session_dflash_capture_cap(const ds4_session *s);
uint32_t ds4_session_dflash_ring(const ds4_session *s);
int ds4_session_dflash_local_captures_read(ds4_session *s, uint32_t rows, float *out);
int ds4_session_dflash_remote_captures_apply(ds4_session *s, uint32_t row0, uint32_t rows, const float *in);
int ds4_session_dflash_ring_commit(ds4_session *s, uint32_t pos, uint32_t rows);
bool ds4_session_dflash_rows_move(const ds4_session *s);
uint32_t ds4_session_dflash_row(const ds4_session *s, uint32_t pos);
void ds4_session_dflash_capture_at(ds4_session *s, uint32_t row);
int ds4_session_dflash_hold(ds4_session *s, uint32_t pos, uint32_t row);
int ds4_session_dflash_room(ds4_session *s, uint32_t pos);
int ds4_session_dflash_settle(ds4_session *s);
void ds4_session_dflash_diag_layout(const ds4_session *s);
void ds4_session_dflash_diag_capture(const ds4_session *s, uint32_t pos, uint32_t row0, uint32_t rows);
void ds4_spec_diag_finish(void);
int ds4_session_dflash_stage_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen);
bool ds4_session_qwen4_mtp_ready(const ds4_session *s);
bool ds4_session_stage_spec_ready(const ds4_session *s);
bool ds4_session_stage_spec_drafts(const ds4_session *s);
#define DS4_SPEC_DRAWS_WORDS_MAX 38u
uint32_t ds4_session_spec_draws_words(ds4_session *s, uint32_t drafts, int *words);
int ds4_session_stage_judge_sampled(ds4_session *s, const int *toks, uint32_t rows, const float *logits,
                                    const int *words, uint32_t n_words, uint32_t *keep, int *replacement);
int ds4_session_stage_spec_judge(ds4_session *s, const int *toks, uint32_t rows, uint32_t *keep, int *parent,
                                 float *rows_buf, int vocab, char *err, size_t errlen);
int ds4_session_stage_spec_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                                  char *err, size_t errlen);
int ds4_session_stage_spec_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, int parent,
                                 int *drafts, uint32_t *n_drafts, char *err, size_t errlen);
int ds4_session_qwen4_verify_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen);
#define DS4_QWEN4_MTP_MAX_DRAFTS 3u
#define DS4_SPEC_PIPE_MAX_DRAFTS 8u
int ds4_session_qwen4_stage_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                  int parent, int *drafts, uint32_t *n_drafts,
                                  char *err, size_t errlen);
int ds4_session_qwen4_verify_judge(ds4_session *s, const int *toks, uint32_t rows,
                                   uint32_t *keep, int *parent, float *rows_buf, int vocab,
                                   char *err, size_t errlen);
int ds4_session_eval_output_head_from_hc(ds4_session *s,
                                         const float *hidden_hc,
                                         uint32_t n_tokens,
                                         float *logits,
                                         char *err,
                                         size_t errlen);

#define DS4_SESSION_PAYLOAD_MAGIC UINT32_C(0x34565344)
#define DS4_SESSION_PAYLOAD_VERSION UINT32_C(2)
#define DS4_SESSION_PAYLOAD_U32_FIELDS 13u
#define DS4_QWEN4_PAYLOAD_TAG 0x51573802u
#define DS4_MUSE_PAYLOAD_TAG 0x4d555301u
#define DS4_ERGO_PAYLOAD_TAG 0x45524701u
#define DS4_SESSION_LAYER_PAYLOAD_MAGIC UINT32_C(0x4c565344)
#define DS4_SESSION_LAYER_PAYLOAD_VERSION UINT32_C(1)
#define DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED UINT32_C(2)
#define DS4_SESSION_PAYLOAD_VERSION_PACKED UINT32_C(3)
#define DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS 14u

uint64_t ds4_session_payload_bytes(ds4_session *s);
int ds4_session_stage_payload(ds4_session *s, ds4_session_payload_file *out,
                              char *err, size_t errlen);
int ds4_session_stage_payload_within(ds4_session *s, ds4_session_payload_file *out,
                                     uint64_t max_bytes, uint64_t *at_least,
                                     char *err, size_t errlen);
typedef struct ds4_session_payload_pending ds4_session_payload_pending;
ds4_session_payload_pending *ds4_session_payload_begin(ds4_session *s, char *err, size_t errlen);
int ds4_session_payload_finish(ds4_session_payload_pending *p, FILE *fp, uint64_t max_bytes,
                               uint64_t *at_least, char *err, size_t errlen);
uint64_t ds4_session_payload_pending_bytes(const ds4_session_payload_pending *p);
int ds4_session_payload_pending_tokens(const ds4_session_payload_pending *p);
uint64_t ds4_session_payload_pending_token_hash(const ds4_session_payload_pending *p);
const ds4_vision_identity *ds4_session_payload_pending_images(const ds4_session_payload_pending *p, size_t *count);
void ds4_session_payload_pending_free(ds4_session_payload_pending *p);
int ds4_session_stage_payload_finish(ds4_session_payload_pending *pending, ds4_session_payload_file *out,
                                     uint64_t max_bytes, uint64_t *at_least, char *err, size_t errlen);
void ds4_session_set_record_frontiers(ds4_session *s, int step, int after);
int ds4_session_record_step(ds4_session *s, int step);
int ds4_session_save_payload_within(ds4_session *s, FILE *fp, uint64_t max_bytes,
                                    uint64_t *at_least, char *err, size_t errlen);
int ds4_session_write_staged_payload(const ds4_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen);
void ds4_session_payload_file_free(ds4_session_payload_file *payload);
int ds4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
int ds4_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen);
int ds4_session_save_snapshot(ds4_session *s, ds4_session_snapshot *snap, char *err, size_t errlen);
int ds4_session_load_snapshot(ds4_session *s, const ds4_session_snapshot *snap, char *err, size_t errlen);
void ds4_session_snapshot_free(ds4_session_snapshot *snap);

uint64_t ds4_session_layer_payload_bytes(ds4_session *s,
                                         uint32_t layer_start,
                                         uint32_t layer_end);
int ds4_session_save_layer_payload(ds4_session *s, FILE *fp,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen);
int ds4_session_load_layer_payload(ds4_session *s, FILE *fp,
                                   uint64_t payload_bytes,
                                   const int *tokens, uint32_t n_tokens,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen);
uint64_t ds4_session_helper_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows);
int ds4_session_helper_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows, uint8_t *out,
                                    char *err, size_t errlen);
int ds4_session_helper_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                    const uint8_t *in, char *err, size_t errlen);
uint64_t ds4_session_helper_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                        uint32_t rows);
int ds4_session_helper_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                    uint32_t rows, uint8_t *out, char *err, size_t errlen);
int ds4_session_helper_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                    uint32_t rows, const uint8_t *in, char *err, size_t errlen);
uint64_t ds4_session_helper_sync_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                             uint32_t rows);
int ds4_session_helper_export_sync_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                         uint32_t rows, uint8_t *out, char *err, size_t errlen);
int ds4_session_helper_import_sync_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                         uint32_t rows, const uint8_t *in, char *err, size_t errlen);
uint64_t ds4_session_helper_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0);
int ds4_session_helper_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err,
                                   size_t errlen);
int ds4_session_helper_seat(ds4_session *s, const int *tokens, uint32_t first, uint32_t from, uint32_t pos0,
                            const uint8_t *lower, const uint8_t *tail, char *err, size_t errlen);
int ds4_session_helper_seat_range(ds4_session *s, const int *tokens, uint32_t layer_start, uint32_t first,
                                  uint32_t from, uint32_t pos0, const uint8_t *lower, const uint8_t *tail,
                                  char *err, size_t errlen);
void ds4_session_helper_read_ahead(ds4_session *s, uint32_t pos0, const int *tokens, uint32_t rows,
                                   uint32_t next_rows);
void ds4_session_slice_rows_halves(ds4_session *s, bool input_halves, bool output_halves);
bool ds4_session_slice_output_halves(const ds4_session *s);
bool ds4_session_helper_can_carry(ds4_session *s);
void ds4_session_helper_carry(ds4_session *s, uint32_t pos0, uint32_t rows, uint32_t first, const float *hidden,
                              bool halves, const uint8_t *lower);
void ds4_session_helper_carry_range(ds4_session *s, uint32_t pos0, uint32_t rows, uint32_t layer_start,
                                    uint32_t first, const float *hidden, bool halves, const uint8_t *lower);
uint32_t ds4_session_helper_seat_ring(ds4_session *s);
uint32_t ds4_session_helper_rows(ds4_session *s, uint32_t pos, uint32_t upto);
void ds4_session_helper_shape(ds4_session *s, uint32_t pos, uint32_t rows, uint32_t *piece, bool *wide,
                              bool *suffix_all);
uint32_t ds4_session_helper_max_rows(ds4_session *s);
bool ds4_session_helper_pieces(ds4_session *s);
void ds4_session_helper_shape_set(ds4_session *s, uint32_t pass_pos, uint32_t piece, bool wide, bool suffix_all);
uint32_t ds4_session_helper_generation(ds4_session *s);
int ds4_session_helper_pass_end(ds4_session *s, uint32_t pos0, uint32_t rows, char *err, size_t errlen);
void ds4_session_helper_shape_clear(ds4_session *s);
uint32_t ds4_engine_helper_fingerprint(ds4_engine *e, uint32_t *words, uint32_t cap);
uint32_t ds4_engine_helper_env(ds4_engine *e, uint32_t *hashes, uint32_t cap);
const char *const *ds4_engine_helper_env_names(uint32_t *count);
void ds4_session_helper_carry_pass(ds4_session *s, uint32_t pass_pos, uint32_t pass_rows, uint32_t piece);
void ds4_session_helper_carry_mask(ds4_session *s, uint32_t positions);
uint32_t ds4_session_helper_fingerprint(uint32_t *words, uint32_t cap);
void ds4_session_slice_next_token(ds4_session *s, int token);

#endif
