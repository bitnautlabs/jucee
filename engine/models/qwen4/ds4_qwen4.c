#include "ds4_internal.h"
#ifdef DS4_HAS_QWEN4_METAL
#include "ds4_qwen4_gpu.h"
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <sys/sysctl.h>
#endif

static bool ds4_qwen4_layer_is_linear(uint32_t il);
static bool ds4_qwen4_layer_is_ple(uint32_t il);
static uint32_t qwen4_tp_layer_gates(uint32_t il);
static bool ds4_qwen4_layer_is_nextn(uint32_t il);
static bool weights_qwen4_output_head(const ds4_weights *w);
static bool weights_qwen4_partial_output_head(const ds4_weights *w);
static bool weights_qwen4_layer_has_required(const ds4_layer_weights *l, uint32_t il);
static void weights_validate_qwen4_layout(
        const ds4_weights *w,
        uint32_t           layer_start,
        uint32_t           layer_end,
        bool               require_token_embd,
        bool               require_output);
static void qwen4_rope_configure(uint32_t native_ctx);
static void config_validate_qwen4_model(const ds4_model *m);
#ifndef DS4_NO_GPU
static uint64_t qwen4_vision_dense(const ds4_model *m, const char *name, uint64_t in_dim, uint64_t out_dim,
                                   uint32_t *type);
static void qwen4_vision_weights_bind(ds4_qwen4_vision_weights *w, const ds4_model *m);
#ifdef DS4_HAS_QWEN4_GPU
static void qwen4_vision_pos_embed(const float *table, uint32_t side, uint32_t n_embd,
                                   uint32_t grid_h, uint32_t grid_w, float *out);
#endif
#endif
static void weights_bind_qwen4_output(
        ds4_weights     *w,
        const ds4_model *m,
        bool             required,
        bool             optional);
static void weights_bind_qwen4_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il);
static int qwen4_cut_cmp(const void *a, const void *b);
#ifndef DS4_NO_GPU
static uint32_t qwen4_prefill_chunk_tokens(uint32_t ctx);
static ds4_context_memory qwen4_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                     bool ssd_streaming);
#endif
static void vocab_qwen4_markers(ds4_vocab *vocab, const ds4_model *model);
static void qwen4_chat_open(const ds4_vocab *vocab, const char *role, token_vec *out);
static void qwen4_chat_close(const ds4_vocab *vocab, token_vec *out);
static void qwen4_chat_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode, token_vec *out);
static void qwen4_chat_system(const ds4_vocab *vocab, const char *system, ds4_think_mode think_mode, token_vec *out);
static void qwen4_encode_chat_prompt(
        const ds4_vocab *vocab,
        const char      *system,
        const char      *prompt,
        ds4_think_mode   think_mode,
        token_vec       *out);
static void qwen4_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                                      const char *content);
static bool qwen4_ngram_read(const ds4_model *m, const uint32_t *rows, size_t count, float *out);
static const float *qwen4_span_row(const ds4_vision_span *spans, size_t n_spans, uint32_t p);
static const ds4_vision_span *qwen4_fake_spans(size_t *count);
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_graph_dense_ok(const ds4_tensor *t);
static bool qwen4_expert_type_has_mm(uint32_t type);
static bool qwen4_graph_expert_ok(const ds4_tensor *t);
static bool qwen4_graph_weights_supported(const ds4_weights *w);
static bool qwen4_state_pool_ensure(ds4_engine *e, uint32_t slots);
static int qwen4_state_pool_take(ds4_engine *e);
static void qwen4_graph_transfer_scratch(ds4_qwen4_gpu_graph *dst, ds4_qwen4_gpu_graph *src);
static uint64_t qwen4_graph_scratch_bytes(const ds4_qwen4_gpu_graph *g);
static ds4_gpu_tensor *qwen4_graph_alloc_f32(uint64_t n);
static bool qwen4_graph_alloc(ds4_qwen4_gpu_graph *g, const ds4_weights *w, uint32_t ctx_cap, uint32_t cap_tokens,
                              bool mtp, bool verify_snaps, const ds4_qwen4_gpu_graph *shared,
                              ds4_gpu_tensor *const *state_pool,
                              ds4_gpu_tensor *const *hist_pool, uint32_t slot,
                              uint32_t layer_start, uint32_t layer_end);
static bool qwen4_graph_load_steering(ds4_qwen4_gpu_graph *g,
                                      const char *path,
                                      float attn_scale,
                                      float ffn_scale);
static bool qwen4_graph_apply_steering_attn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static bool qwen4_graph_apply_steering_ffn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static void qwen4_graph_dump_last_ffn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static void qwen4_graph_dump_last_attn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static void qwen4_graph_reset_impl(ds4_qwen4_gpu_graph *g, bool keep_prefill_snaps);
static void qwen4_graph_reset(ds4_qwen4_gpu_graph *g);
static void qwen4_graph_reset_keep_prefill_snaps(ds4_qwen4_gpu_graph *g);
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
static void qwen4_slice_ahead_free(ds4_qwen4_gpu_graph *g);
#endif
static bool qwen4_gemv_rows(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                            const ds4_gpu_tensor *x, uint32_t n_tok, uint64_t rows);
static bool qwen4_gemv(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                       const ds4_gpu_tensor *x, uint32_t n_tok);
#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_session_wide_requested(void);
static bool qwen4_batch_arena_fits(const ds4_qwen4_gpu_graph *arena, uint32_t members, bool speculative);
static __thread bool g_qwen4_batch_q8_exact;
static __thread bool g_qwen4_fast_batch_moe;
#endif
static bool qwen4_graph_fused(const ds4_qwen4_gpu_graph *g, uint32_t T);
static uint32_t qwen4_mtp_draft_rows(void);
static int qwen4_idx_select(ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
                            uint32_t n_blocks, uint32_t n_tokens, uint32_t top_k);
static bool qwen4_graph_hc_mix(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                               const ds4_tensor *norm, const ds4_tensor *down,
                               const ds4_tensor *up, const ds4_tensor *inject, uint32_t T);
static bool qwen4_graph_out_proj(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w,
                                 const ds4_gpu_tensor *x, uint32_t T);
static bool qwen4_graph_linear_split_conv(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                          const ds4_layer_weights *l, uint32_t il,
                                          ds4_gpu_tensor *qk_part, ds4_gpu_tensor *v_part,
                                          uint32_t r0, uint32_t r1);
static bool qwen4_graph_linear_split(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t il, uint32_t T);
static bool qwen4_graph_linear(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                               uint32_t il, uint32_t T);
static bool qwen4_tp_attn_split_ok(const ds4_weights *w, uint32_t world);
static uint32_t qwen4_attn_heads(const ds4_qwen4_gpu_graph *g);
static uint32_t qwen4_attn_core_kv(const ds4_qwen4_gpu_graph *g);
static ds4_tensor qwen4_tensor_rows(const ds4_tensor *t, uint64_t row0, uint64_t rows);
static bool qwen4_graph_attention_core(ds4_qwen4_gpu_graph *g, uint32_t il,
                                       ds4_gpu_tensor *q_rows, ds4_gpu_tensor *gate_rows,
                                       ds4_gpu_tensor *iqn_rows, ds4_gpu_tensor *o_rows,
                                       uint32_t n_blocks_after, uint32_t cpos0, uint32_t cT);
static bool qwen4_graph_attention_tail(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                       uint32_t il, uint32_t pos0, uint32_t T);
static bool qwen4_graph_attention(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  uint32_t il, uint32_t pos0, uint32_t T);
static bool qwen4_moe_profile_boundary(bool enabled, double *last, double *elapsed);
static bool qwen4_graph_profile_routes(ds4_qwen4_gpu_graph *g, uint32_t T);
static ds4_gpu_tensor *qwen4_graph_tp_ffn_out(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static bool qwen4_graph_shared_dense(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t T, bool split);
static bool g_qwen4_ssd_streaming;
static bool g_qwen4_decode_static_map_ready;
static uint64_t g_qwen4_ssd_prefill_headroom_bytes;
static bool g_qwen4_prefill_stage_active;
static const ds4_weights *g_qwen4_stream_weights;

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool qwen4_stream_seed_moe(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il, uint32_t T,
                                  int32_t *ids_out, uint32_t *n_out) {
    const uint32_t K = DS4_N_EXPERT_USED, NE = DS4_N_EXPERT;
    if (n_out) *n_out = 0;
    if (!g_qwen4_ssd_streaming) return true;
    if (!g || !m || !l || T == 0 || K == 0 || NE == 0) return false;
    if (ds4_gpu_end_commands() == 0) return false;
    const size_t count = (size_t)T * K;
    int32_t *selected = malloc(count * sizeof(*selected));
    uint8_t *seen = calloc(NE, 1);
    int32_t *ids = malloc((size_t)NE * sizeof(*ids));
    bool ok = selected && seen && ids &&
              ds4_gpu_tensor_read(g->selected, 0, selected, count * sizeof(*selected)) != 0;
    uint32_t n = 0;
    for (size_t i = 0; ok && i < count; i++) {
        const int32_t id = selected[i];
        if (id < 0) continue;
        if ((uint32_t)id >= NE) { ok = false; break; }
        if (!seen[id]) { seen[id] = 1; ids[n++] = id; }
    }
    if (ok && ids_out && n_out) {
        memcpy(ids_out, ids, (size_t)n * sizeof(*ids));
        *n_out = n;
    }
    if (ok && n != 0) {
        const uint64_t gate_bytes = l->ffn_gate_exps->bytes / NE;
        const uint64_t down_bytes = l->ffn_down_exps->bytes / NE;
        const ds4_gpu_stream_expert_table table =
            graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
        ok = ds4_gpu_stream_expert_cache_seed_experts(&table, ids, NULL, n) != 0;
    }
    free(ids);
    free(seen);
    free(selected);
    if (!ds4_gpu_begin_commands()) ok = false;
    return ok;
}
#endif
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool qwen4_prefill_stage_submit(const ds4_model *m, const ds4_weights *w, uint32_t il) {
    if (!w || il >= DS4_N_LAYER || g_qwen4_ssd_prefill_headroom_bytes == 0) return false;
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) return false;
    const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
    const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
    const ds4_gpu_stream_expert_table table =
        graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
    if (!ds4_gpu_wait_committed()) return false;
    if (!glm_graph_begin_commands_if_needed()) return false;
    return ds4_gpu_ssd_prefill_stage_submit(&table, g_qwen4_ssd_prefill_headroom_bytes) != 0;
}

static bool qwen4_prefill_stage_seed_cache(const ds4_model *m, const ds4_weights *w, uint32_t il) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DS4_QWEN4_STAGE_CACHE_SEED");
        on = !(e && e[0] && strcmp(e, "0") == 0);
    }
    if (!on) return true;
    if (!m || !w || il >= DS4_N_LAYER) return false;
    const ds4_layer_weights *l = &w->layer[il];
    if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) return false;
    const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
    const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
    const ds4_gpu_stream_expert_table table =
        graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
    int32_t ids[DS4_N_EXPERT];
    for (uint32_t i = 0; i < DS4_N_EXPERT; i++) ids[i] = (int32_t)i;
    return ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, ids, NULL, DS4_N_EXPERT) != 0;
}

static bool qwen4_prefill_stage_prepare(const ds4_model *m, const ds4_weights *w, uint32_t il) {
    if (getenv("DS4_SSD_PREFILL_FORCE_FAIL")) return false;
    if (!ds4_gpu_ssd_prefill_stage_wait(il)) {
        if (!qwen4_prefill_stage_submit(m, w, il)) return false;
        if (!ds4_gpu_ssd_prefill_stage_wait(il)) return false;
    }
    if (!metal_graph_stream_map_layer_decode(m, w, il)) return false;
    ds4_gpu_ssd_prefill_stage stage;
    if (!ds4_gpu_ssd_prefill_stage_get(il, &stage)) return false;
    return qwen4_prefill_stage_seed_cache(m, w, il);
}

static int qwen4_prefill_stage_overlap_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on;
}

static void qwen4_prefill_stage_cleanup(int *active) {
    if (active && *active) {
        g_qwen4_prefill_stage_active = false;
        ds4_gpu_ssd_prefill_stage_release();
    }
}
#endif

static bool qwen4_graph_moe(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                            uint32_t il, uint32_t T);
static bool qwen4_graph_tp_exchange(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t gate, uint32_t T);
static bool qwen4_graph_tp_ffn_gate(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T);
static bool qwen4_graph_tp_ffn_gate_kick(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T,
                                         uint64_t *seq_out);
static bool qwen4_graph_tp_ffn_gate_finish(ds4_qwen4_gpu_graph *g, uint64_t seq, uint32_t T);
static uint32_t qwen4_graph_tp_prefill_half_min(void);
static void qwen4_graph_tp_world_alone(ds4_qwen4_gpu_graph *g, bool on);
static bool qwen4_mtp_prime_enabled(void);
static bool qwen4_tp_prefill_halves_env(void);
static ds4_gpu_tensor *qwen4_half_rows_view(ds4_gpu_tensor *whole, uint32_t row0, uint32_t rows,
                                       uint64_t row_elems);
static bool qwen4_half_views_set(ds4_qwen4_gpu_graph *g, qwen4_half_views *v, uint32_t row0, uint32_t rows);
static void qwen4_half_views_restore(ds4_qwen4_gpu_graph *g, qwen4_half_views *v);
static bool qwen4_graph_layer_halves(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     uint32_t il, uint32_t pos0, const uint32_t half_row0[2],
                                     const uint32_t half_n[2], uint64_t ffn_seq[2]);
static bool qwen4_graph_halves_finish(ds4_qwen4_gpu_graph *g, uint32_t il, const uint32_t half_row0[2],
                                      const uint32_t half_n[2], uint64_t ffn_seq[2]);
enum { QWEN4_ROWS_ALIGN = 32, QWEN4_ROWS_MIN = 32 };
enum { QWEN4_ROUND_ROWS = 4, QWEN4_ROUND_WORDS = 8, QWEN4_ROUND_BAD_WORD = 4, QWEN4_DRAFT_ON_GPU = -2 };
static bool qwen4_tp_row_split_env(void);
static bool qwen4_tp_rows_own_first_env(void);
static bool qwen4_tp_rows_skew_env(void);
static uint64_t qwen4_tp_rows_state_bytes(void);
static uint64_t qwen4_tp_rows_hist_bytes(void);
static uint64_t qwen4_tp_rows_ple_bytes(void);
static uint64_t qwen4_tp_rows_attn_bytes(uint32_t p0, uint32_t n);
#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_graph_tp_rows_alloc(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_tp_rows_table(const ds4_qwen4_gpu_graph *g, uint32_t T,
                                      uint32_t *row0, uint32_t *rows);
static uint64_t qwen4_graph_tp_peer_gate(uint32_t il, uint32_t peer, uint32_t rows,
                                         const ds4_gpu_tensor *out, uint64_t out_bytes,
                                         ds4_gpu_tensor *in, uint64_t in_bytes);
static bool qwen4_graph_tp_rows_trail(ds4_qwen4_gpu_graph *g, uint64_t seq, uint32_t il, uint32_t peer, uint32_t kind);
static bool qwen4_graph_tp_attn_pack(ds4_qwen4_gpu_graph *g, uint32_t il, ds4_gpu_tensor *buf, uint64_t off,
                                     uint32_t p0, uint32_t n, bool pack);
static bool qwen4_rows_views_set(ds4_qwen4_gpu_graph *g, qwen4_rows_views *v, uint32_t row0, uint32_t rows);
static void qwen4_rows_views_restore(ds4_qwen4_gpu_graph *g, qwen4_rows_views *v);
static bool qwen4_graph_rows_sum_own(ds4_qwen4_gpu_graph *g, const qwen4_half_views *v, uint32_t On,
                                     uint64_t *part_seq, bool after_ffn);
static bool qwen4_graph_linear_rows_scan(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t T, uint64_t wait_seq, const ds4_gpu_tensor *down);
static bool qwen4_graph_rows_state_pack(ds4_qwen4_gpu_graph *g, uint32_t il);
static bool qwen4_graph_attention_rows_own(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                           uint32_t il, uint32_t p0, uint32_t T, uint32_t *n_blocks_out);
static bool qwen4_graph_attention_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                       uint32_t il, uint32_t p0, uint32_t T, uint32_t chunk_pos0,
                                       const uint32_t *row0, const uint32_t *rows);
static bool qwen4_graph_layer_rows_skew(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                        uint32_t il, uint32_t pos0,
                                        const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq);
static bool qwen4_graph_rows_skew_finish(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                         uint32_t il_last, const uint32_t *row0, const uint32_t *rows,
                                         uint64_t *part_seq);
static bool qwen4_graph_rows_finish(ds4_qwen4_gpu_graph *g, uint32_t il_last, uint32_t pos0, uint32_t T,
                                    const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq);
#endif
#ifdef DS4_HAS_QWEN4_METAL
#else
static bool qwen4_graph_tp_rows_alloc(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_tp_rows_table(const ds4_qwen4_gpu_graph *g, uint32_t T, uint32_t *row0, uint32_t *rows);
static bool qwen4_tp_rows_every_rank_runs_experts(const ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_rows_finish(ds4_qwen4_gpu_graph *g, uint32_t il_last, uint32_t pos0, uint32_t T,
                                    const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq);
#endif
static bool qwen4_graph_tp_bind(ds4_qwen4_gpu_graph *g, const ds4_engine *e);
static bool qwen4_stream_bf16_wanted(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DS4_STREAM_BF16"); v = !(e && strcmp(e, "0") == 0); }
    return v != 0;
}

static bool qwen4_graph_stage_inputs(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     const int *tokens, uint32_t T, const float *input_hc, bool ple_rows,
                                     uint32_t *defer_ids, bool *deferred, bool *ple_gpu_bad);
static bool qwen4_graph_stage_ngrams(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const uint32_t *ids, uint32_t row0, uint32_t rows);
static bool qwen4_graph_argmax_rows(ds4_qwen4_gpu_graph *g, uint32_t rows);
static bool qwen4_graph_forward_tokens_select(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                              const ds4_weights *w, const int *tokens,
                                              uint32_t T, float *logits_out, bool all_rows,
                                              int32_t *argmax_out,
                                              const float *input_hc, float *output_hc, uint32_t first);
static bool qwen4_graph_forward_tokens(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                       const ds4_weights *w, const int *tokens,
                                       uint32_t T, float *logits_out, bool all_rows);
static bool qwen4_graph_forward_token(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                      int token, float *logits_out);
static bool qwen4_graph_state_copy_set(ds4_qwen4_gpu_graph *g, bool save,
                                       ds4_gpu_tensor **snap_state, ds4_gpu_tensor **snap_hist,
                                       ds4_gpu_tensor **snap_ple, int *snap_prev,
                                       uint32_t *snap_pos, int32_t *snap_mrope);
static bool qwen4_graph_state_copy(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_copy2(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_copy3(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_state_copy0(ds4_qwen4_gpu_graph *g, bool save);
static bool qwen4_graph_win_keep_inputs(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T, bool raw);
static void qwen4_graph_win_free(ds4_qwen4_gpu_graph *g);
static bool qwen4_prefill_snaps_enabled(void);
static bool qwen4_prefill_snap_entry_alloc(qwen4_prefill_snap_entry *e);
static void qwen4_prefill_snap_entry_free(qwen4_prefill_snap_entry *e);
static qwen4_prefill_snap_entry *qwen4_prefill_snap_slot(
        ds4_qwen4_gpu_graph *g, uint32_t pos);
static bool qwen4_prefill_snap_has_pos(ds4_qwen4_gpu_graph *g, uint32_t pos);
static void qwen4_prefill_snap_save(ds4_qwen4_gpu_graph *g, const float *logits,
                                    uint32_t pos, const ds4_gpu_tensor *frontier, uint32_t row);
static void qwen4_graph_prefill_snap_begin(ds4_qwen4_gpu_graph *g, uint32_t prompt_len);
static void qwen4_graph_prefill_snap_boundary(ds4_qwen4_gpu_graph *g,
                                              const float *logits, uint32_t pos,
                                              const ds4_gpu_tensor *frontier, uint32_t row);
static bool qwen4_mtp_wide_configured(const ds4_session *s);
static uint64_t qwen4_mtp_frontier_bytes(void);
static bool qwen4_graph_mtp_save_frontier(ds4_qwen4_gpu_graph *g, const ds4_gpu_tensor *R,
                                          uint32_t row, uint32_t pos);
static bool qwen4_graph_state_swap(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_ensure_snapshot(ds4_qwen4_gpu_graph *g,
                                        ds4_gpu_tensor **state, ds4_gpu_tensor **hist,
                                        ds4_gpu_tensor **ple);
static bool qwen4_graph_ensure_snap2(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_ensure_snap3(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_verify_begin(ds4_qwen4_gpu_graph *g, uint32_t T);
static void qwen4_graph_verify_end(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_ensure_snap0(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_state_swap2(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_state_swap3(ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_mtp_steps(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t row, const int *next_tokens, uint32_t T, uint32_t idx, bool want_logits,
                                 float *logits_out, int *draft_out);
static bool qwen4_graph_mtp_chain_step(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       int next_token, uint32_t idx, int *draft_out);
static bool qwen4_graph_mtp_step(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t row, int next_token, uint32_t idx, bool want_logits,
                                 float *logits_out, int *draft_out);
static int generate_qwen4_metal_argmax(
        const ds4_model   * model,
        const ds4_vocab   * vocab,
        const ds4_weights * weights,
        const token_vec   * prompt,
        int                 n_predict,
        int                 ctx_size,
        const char        * directional_steering_file,
        float               directional_steering_attn,
        float               directional_steering_ffn,
        ds4_token_emit_fn   emit,
        ds4_generation_done_fn done,
        void              * emit_ud,
        ds4_session_progress_fn progress,
        void              * progress_ud);
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_generate(
        const ds4_model   * model,
        const ds4_vocab   * vocab,
        const ds4_weights * weights,
        const token_vec   * prompt,
        int                 n_predict,
        int                 ctx_size,
        bool                quality,
        bool                ssd_streaming,
        bool                ssd_streaming_cold,
        uint32_t            ssd_streaming_preload_experts,
        uint64_t            ssd_streaming_cache_bytes,
        uint64_t            ssd_streaming_prefill_headroom_bytes,
        int                 power_percent,
        uint32_t            prefill_chunk,
        const char        * directional_steering_file,
        float               directional_steering_attn,
        float               directional_steering_ffn,
        ds4_token_emit_fn   emit,
        ds4_generation_done_fn done,
        void              * emit_ud,
        ds4_session_progress_fn progress,
        void              * progress_ud);
#endif
#endif
static size_t qwen4_family_tier_overhead(const ds4_engine *e);
static int qwen4_family_draft_tokens(ds4_engine *e);
static uint64_t qwen4_family_payload_bytes(ds4_session *s);
#ifdef DS4_HAS_QWEN4_GPU
static uint64_t qwen4_payload_lin_state_bytes(void);
static uint64_t qwen4_payload_lin_hist_bytes(void);
static uint64_t qwen4_payload_kv_bytes(uint32_t rows);
static uint64_t qwen4_payload_ik_bytes(uint32_t rows);
static uint64_t qwen4_payload_block_key_bytes(uint32_t rows);
static uint64_t qwen4_payload_ple_hist_bytes(void);
static uint64_t qwen4_payload_tensor_bytes(uint32_t rows, uint32_t mtp_rows);
static int qwen4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
static int qwen4_session_load_payload(ds4_session *s, FILE *fp, const uint32_t *h, uint64_t *remaining,
                                      char *err, size_t errlen);
#endif
static int qwen4_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
static int qwen4_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen);
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
static uint64_t qwen4_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end);
static int qwen4_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                           char *err, size_t errlen);
static int qwen4_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                           const int *tokens, uint32_t n_tokens,
                                           uint32_t layer_start, uint32_t layer_end,
                                           bool *changed, char *err, size_t errlen);
#endif
static void qwen4_ref_row(const ds4_model *m, const ds4_tensor *t, uint64_t row, float *out);
static void qwen4_ref_matvec_rows(
        const ds4_model *m, const ds4_tensor *w, uint64_t row0, uint64_t n_rows,
        const float *x, float *out);
static void qwen4_ref_matvec(const ds4_model *m, const ds4_tensor *w, const float *x, float *out);
static const float *qwen4_ref_f32(const ds4_model *m, const ds4_tensor *t);
static void qwen4_ref_rms(float *out, const float *x, const float *g, uint32_t n, float eps);
static void qwen4_ref_grouped_rms(float *out, const float *x, const float *g, uint32_t groups, uint32_t n, float eps);
static void qwen4_ref_l2norm(float *x, uint32_t n);
static void qwen4_ref_rope(float *x, uint32_t n_rot, const uint32_t *p3);
static float qwen4_ref_softplus(float x);
static void qwen4_ref_state_init(qwen4_ref_state *st, uint32_t cap);
static void qwen4_ref_state_free(qwen4_ref_state *st);
static void qwen4_ref_hc_mix(
        const ds4_model *m, const float *R,
        const ds4_tensor *norm, const ds4_tensor *down, const ds4_tensor *up, const ds4_tensor *inject,
        float *mixed, float *inj);
static void qwen4_ref_hc_combine(float *R, const float *out, const float *inj);
static bool qwen4_ple_step(int token, int *prev, uint32_t *rows);
static void qwen4_ref_ple(const ds4_model *m, const ds4_layer_weights *l,
                          qwen4_ref_state *st, int token, float *R);
static void qwen4_ref_linear(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                             qwen4_ref_state *st, const float *x, float *out);
static uint32_t qwen4_ref_select(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                                 qwen4_ref_state *st, const float *x, uint32_t pos, int32_t *sel);
static void qwen4_ref_attention(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                                qwen4_ref_state *st, const float *x, uint32_t pos, float *out);
static void qwen4_ref_moe(const ds4_model *m, const ds4_layer_weights *l, const float *x, float *out);
static void qwen4_ref_layer(const ds4_model *m, const ds4_weights *w, uint32_t il,
                            qwen4_ref_state *st, int token, uint32_t pos, float *R);
static void qwen4_ref_output(const ds4_model *m, const ds4_weights *w, const float *mixed, float *logits);
static void qwen4_ref_forward_token(const ds4_model *m, const ds4_weights *w, qwen4_ref_state *st,
                                    int token, uint32_t pos, float *logits, float *R_out, float *streams);
static void qwen4_ref_mtp(const ds4_model *m, const ds4_weights *w, qwen4_ref_state *st,
                          const float *R_pre, int next_token, uint32_t idx, float *logits, float *R_out);
static uint32_t qwen4_parse_token_list(const char *p, int *seq, uint32_t max);
static void qwen4_dump_f32(const char *path, const float *v, uint64_t n);
static int qwen4_first_token_test(const ds4_model *model, const ds4_vocab *vocab,
                                  const ds4_weights *weights, const ds4_tokens *prompt, bool metal);
static void qwen4_family_placement_caches(const ds4_engine *e, size_t *out);
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_residual_hash(ds4_session *s, uint64_t *hash);
#endif
#endif
static inline void qwen4_spec_reset_depth_state(ds4_session *s) {
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
    if (!s || !((s->engine && s->engine->tp.active) || s->qwen4_graph.tp_world > 1u)) return;
    s->qwen4_depth_window = 0;
    s->qwen4_depth_accepted = 0;
    s->qwen4_depth_cycles = 0;
    s->qwen4_second_window = 0;
    s->qwen4_second_samples = 0;
    s->qwen4_legacy_reject2_streak = 0;
    s->qwen4_depth_cooldown = 0;
    s->qwen4_depth3_engaged = false;
#else
    (void)s;
#endif
}

#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
static int qwen4_family_device_logits(ds4_session *s, float *row);
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size);
static void qwen4_family_release(ds4_session *s);
static bool qwen4_family_steering_loaded(ds4_session *s);
static void qwen4_family_set_steering_ffn(ds4_session *s, float scale);
#endif
static int qwen4_family_stage_reset(ds4_session *s, char *err, size_t errlen);
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_session_replay_if_stale(ds4_session *s, char *err, size_t errlen);
static bool qwen4_spec_trace(void);
static bool qwen4_spec_force_accept(void);
static void qwen4_session_extend_drafts(ds4_session *s, int depth, int draft, uint32_t idx);
static uint32_t qwen4_spec_env_u32(const char *name, uint32_t fallback,
                                   uint32_t lo, uint32_t hi);
static int qwen4_spec_depth(ds4_session *s);
static void qwen4_spec_note_first_draft(ds4_session *s, bool accepted_first);
static int ds4_session_qwen4_spec_cycle_base(ds4_session *s, int first_token, float temperature, int top_k,
                                             float top_p, float min_p, uint64_t *rng, bool exact_sampling,
                                             int *accepted, int accepted_cap,
                                             char *err, size_t errlen);
static void qwen4_session_extend_third_pending(ds4_session *s);
static int ds4_session_qwen4_spec_cycle(ds4_session *s, int first_token, float temperature, int top_k,
                                        float top_p, float min_p, uint64_t *rng, bool exact_sampling,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
static int qwen4_pipeline_cycle(ds4_session *s, int first_token, int *accepted, int accepted_cap,
                                char *err, size_t errlen);
static int ds4_session_qwen4_tp_leader_cycle(ds4_session *s, int first_token,
                                             float temperature, int top_k,
                                             float top_p, float min_p, uint64_t *rng,
                                             int *accepted, int accepted_cap,
                                             char *err, size_t errlen);
static int qwen4_family_worker_cycle(ds4_session *s, int token, int limit,
                                     char *err, size_t errlen);
#endif
static int qwen4_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen);
#endif
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen);
#endif
static void qwen4_family_vision_bind(ds4_engine *e);
#endif
static bool qwen4_family_check(ds4_engine *e, const ds4_engine_options *opt,
                               const ds4_gpu_config *gpu_cfg, const ds4_family_load *load);
static int qwen4_family_prepare(ds4_engine *e, const ds4_engine_options *opt,
                                const ds4_family_load *load);
static uint32_t qwen4_family_tp_own_shard(const ds4_engine *e, const ds4_engine_options *opt,
                                          uint32_t planned_rank, uint32_t *rank);
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard);
static bool qwen4_family_tp_vocab_split_now(const ds4_session *s);
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool qwen4_family_tp_auto_leader_tables(const ds4_engine *e, bool is_worker);
static int qwen4_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                                char *err, size_t errlen);
#endif
static void qwen4_family_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step,
                                          uint32_t *per_token,
                                          uint64_t mask[DS4_TP_GATE_MASK_WORDS]);
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_METAL
enum { QWEN4_SESSION_MEMBERS = 16, QWEN4_SESSION_EXACT_ROWS = 8,
       QWEN4_SESSION_MAX_SPAN = 3,
       QWEN4_SESSION_ROWS = DS4_TP_BATCH_MAX_ROWS,
       QWEN4_SESSION_PAIRS = (QWEN4_SESSION_ROWS + 1) / 2,
       QWEN4_SESSION_TILES = (QWEN4_SESSION_ROWS + QWEN4_SESSION_EXACT_ROWS - 1) / QWEN4_SESSION_EXACT_ROWS };

typedef struct {
    ds4_session *session;
    int tokens[QWEN4_SESSION_MAX_SPAN];
    uint32_t n;
    uint32_t row0;
} qwen4_wide_member;

static void qwen4_batch_rows_free(qwen4_batch_row *rows, int count);
static bool qwen4_batch_stage_embeddings(ds4_decode_item *items, int count,
                                         const ds4_model *m, const ds4_weights *w,
                                         ds4_qwen4_gpu_graph *g,
                                         uint32_t *ids);
static bool qwen4_batch_stage_ngrams(int count,
                                     const ds4_model *m, ds4_qwen4_gpu_graph *g,
                                     const uint32_t *ids);
static bool qwen4_batch_rows_pooled(ds4_decode_item *items, int count, uint32_t *slots);
static bool qwen4_batch_attention_entries(ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
                                          ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                          const ds4_layer_weights *l, uint32_t il);
static bool qwen4_graph_encode_native_session_batch(ds4_decode_item *items, int count,
                                                    ds4_qwen4_gpu_graph *g,
                                                    const ds4_model *m, const ds4_weights *w,
                                                    bool gpu_argmax);
static ds4_gpu_tensor *qwen4_rows_view(ds4_gpu_tensor *base, uint32_t row0, uint32_t n, uint64_t values);
static bool qwen4_batch_rows_build_ragged(qwen4_batch_row *rows, const qwen4_wide_member *mem, int count,
                                          const ds4_qwen4_gpu_graph *g, bool ple, bool linear, bool attn);
static bool qwen4_batch_stage_embeddings_ragged(const qwen4_wide_member *mem, int count, uint32_t N,
                                                const ds4_model *m, const ds4_weights *w,
                                                ds4_qwen4_gpu_graph *g, uint32_t *ids);
static bool qwen4_graph_encode_native_session_batch_ragged(const qwen4_wide_member *mem, int count, uint32_t N,
                                                           ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                                           const ds4_weights *w,
                                                           bool want_output, bool gpu_argmax);
static bool qwen4_graph_native_session_batch_check(ds4_decode_item *items, int count,
                                                   const ds4_engine *e, bool speculative);
static bool qwen4_graph_native_session_batch_supported(ds4_decode_item *items, int count,
                                                       const ds4_engine *e);
static bool qwen4_family_batch_supported(ds4_decode_item *items, int count,
                                         const ds4_engine *e);
static bool qwen4_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths);
static bool qwen4_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_batch_paths *paths);
#endif
#endif
#ifdef DS4_HAS_QWEN4_METAL
static float qwen4_ema(float avg, float sample, uint32_t n_prior);
static bool qwen4_batch_spec_next(const ds4_engine *e);
static int qwen4_family_batch_spec_argmax(ds4_decode_item *items, int count, ds4_engine *e,
                                          int *accepted, int stride, int *n_accepted,
                                          char *err, size_t errlen);
#endif
static int qwen4_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
        bool ignore_eos, ds4_think_mode think_mode, int *accepted, int accepted_cap,
        char *err, size_t errlen);
static int qwen4_family_verify(ds4_session *s, int first_token,
                              int max_tokens, int eos_token,
                              float temperature, int top_k,
                              float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap,
                              char *err, size_t errlen);
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_rewind_state(ds4_session *s, int pos);
#endif
#endif
#ifdef DS4_HAS_QWEN4_GPU
static bool g_qwen4_tp_leader_alone_bound = false;
static bool g_qwen4_tp_leader_alone_agreed = false;
static const char *qwen4_tp_leader_alone_refused(const ds4_qwen4_gpu_graph *g);
static bool qwen4_graph_tp_leader_alone_ok(const ds4_qwen4_gpu_graph *g) {
    if (g_qwen4_tp_leader_alone_bound && g && (g->tp_bound_world ? g->tp_bound_world : g->tp_world) >= 2u)
        return g_qwen4_tp_leader_alone_agreed;
    return ds4_tp_decode_leader() && qwen4_tp_leader_alone_refused(g) == NULL;
}
#endif
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
static bool qwen4_family_checkpoint_current(const ds4_session *s);
#endif

static bool ds4_qwen4_layer_is_linear(uint32_t il) {
    return ds4_model_is_qwen4() &&
           il + DS4_N_NEXTN_PREDICT < DS4_N_LAYER &&
           (il + 1u) % DS4_N_FULL_ATTN_INTERVAL != 0u;
}

static bool ds4_qwen4_layer_is_ple(uint32_t il) {
    return ds4_model_is_qwen4() && il == DS4_N_PLE_LAYER;
}

void qwen4_tp_expert_range(uint32_t rank, uint32_t world, uint32_t n_expert,
                                  uint32_t *first, uint32_t *count) {
    ds4_tp_expert_range(rank, world, n_expert, first, count);
}

static uint32_t qwen4_tp_layer_gates(uint32_t il) {
    uint32_t gates = 1u << DS4_TP_GATE_FFN;
    if (g_qwen4_tp_split_attn && !ds4_qwen4_layer_is_linear(il)) gates |= 1u << DS4_TP_GATE_ATTN;
    if (g_qwen4_tp_split_delta && ds4_qwen4_layer_is_linear(il)) gates |= 1u << DS4_TP_GATE_ATTN;
    return gates;
}

static bool ds4_qwen4_layer_is_nextn(uint32_t il) {
    return ds4_model_is_qwen4() && DS4_N_NEXTN_PREDICT != 0 &&
           il + DS4_N_NEXTN_PREDICT >= DS4_N_LAYER;
}

static bool weights_qwen4_output_head(const ds4_weights *w) {
    return w && w->output_hc_norm && w->output_hc_down && w->output_hc_up && w->output;
}

static bool weights_qwen4_partial_output_head(const ds4_weights *w) {
    return w && (w->output_hc_norm || w->output_hc_down || w->output_hc_up || w->output);
}

static bool weights_qwen4_layer_has_required(const ds4_layer_weights *l, uint32_t il) {
    if (!l) return false;
    if (!l->hc_attn_norm || !l->hc_attn_down || !l->hc_attn_up || !l->hc_attn_inject ||
        !l->hc_ffn_norm || !l->hc_ffn_down || !l->hc_ffn_up || !l->hc_ffn_inject) {
        return false;
    }
    if (ds4_qwen4_layer_is_linear(il)) {
        if (!l->lin_qkv || !l->lin_gate || !l->lin_conv || !l->lin_dt_bias ||
            !l->lin_a || !l->lin_beta || !l->lin_alpha || !l->lin_norm || !l->lin_out) {
            return false;
        }
    } else {
        if (!l->attn_q || !l->attn_k || !l->attn_v || !l->attn_output ||
            !l->attn_q_norm || !l->attn_k_norm ||
            !l->indexer_q_proj || !l->indexer_k_proj ||
            !l->indexer_q_norm || !l->indexer_k_norm) {
            return false;
        }
    }
    if (ds4_qwen4_layer_is_ple(il) &&
        (!l->ple_key || !l->ple_value || !l->ple_norm_key ||
         !l->ple_norm_query || !l->ple_norm_conv || !l->ple_conv)) {
        return false;
    }
    if (!l->ffn_gate_inp || !l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps ||
        !l->ffn_gate_inp_shexp || !l->ffn_gate_shexp || !l->ffn_up_shexp || !l->ffn_down_shexp) {
        return false;
    }
    if (ds4_qwen4_layer_is_nextn(il) &&
        (!l->nextn_eh_proj || !l->nextn_enorm || !l->nextn_hnorm ||
         !l->nextn_hc_head_norm || !l->nextn_hc_head_down || !l->nextn_hc_head_up)) {
        return false;
    }
    return true;
}

static void weights_validate_qwen4_layout(
        const ds4_weights *w,
        uint32_t           layer_start,
        uint32_t           layer_end,
        bool               require_token_embd,
        bool               require_output) {
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    const uint64_t q_dim = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t lin_k_dim = (uint64_t)DS4_N_LIN_K_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t lin_v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t index_q_dim = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;

    if (!w) ds4_die("internal error: missing weights while validating Qwen layout");
    if (layer_start >= DS4_N_LAYER) ds4_die("invalid first layer in Qwen weight layout validation");
    if (layer_end == UINT32_MAX) layer_end = DS4_N_LAYER - 1u;
    if (layer_end >= DS4_N_LAYER || layer_end < layer_start) {
        ds4_die("invalid layer range in Qwen weight layout validation");
    }

    if (require_token_embd && !w->token_embd) ds4_die("required token embedding tensor is missing");
    if (w->token_embd) {
        tensor_expect_qwen4_dense_layout(w->token_embd, 2, DS4_N_EMBD, DS4_N_VOCAB, 0);
    }
    if (require_token_embd && !w->ple_embd)
        ds4_die("Qwen GGUF lacks its n-grams; repack with gguf-tools/qwen4_native_ngrams.py");
    if (w->ple_embd) {
        const uint32_t t = w->ple_embd->type;
        if (t != DS4_TENSOR_BF16) {
            fprintf(stderr, "ds4: n-gram embeddings must use original BF16, got type %u\n", t);
            exit(1);
        }
        if (w->ple_embd->ndim != 2 || w->ple_embd->dim[0] != DS4_N_PLE_HEAD_DIM ||
            w->ple_embd->dim[1] < g_ds4_qwen4_ple.n_rows) {
            fprintf(stderr, "ds4: per_layer_token_embd layout [%" PRIu64 ", %" PRIu64 "] does not "
                    "cover %u x %" PRIu64 " hash rows\n",
                    w->ple_embd->dim[0], w->ple_embd->dim[1], DS4_N_PLE_HEAD_DIM,
                    g_ds4_qwen4_ple.n_rows);
            exit(1);
        }
    }

    const bool have_output = weights_have_output_head(w);
    if (require_output && !have_output) ds4_die("required output head tensors are missing");
    if (weights_have_partial_output_head(w) && !have_output) ds4_die("partial output head in GGUF");
    if (have_output) {
        tensor_expect_layout(w->output_hc_norm, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
        tensor_expect_qwen4_dense_layout(w->output_hc_down, 2, hc_dim, DS4_N_HC_LOWRANK, 0);
        tensor_expect_qwen4_dense_layout(w->output_hc_up, 2, DS4_N_HC_LOWRANK, hc_dim, 0);
        tensor_expect_qwen4_dense_layout(w->output, 2, DS4_N_EMBD, DS4_N_VOCAB, 0);
    }

    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!weights_qwen4_layer_has_required(l, il)) {
            fprintf(stderr, "ds4: required Qwen tensors for layer %u are missing\n", il);
            exit(1);
        }
        tensor_expect_layout(l->hc_attn_norm, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
        tensor_expect_qwen4_dense_layout(l->hc_attn_down, 2, hc_dim, DS4_N_HC_LOWRANK, 0);
        tensor_expect_qwen4_dense_layout(l->hc_attn_up, 2, DS4_N_HC_LOWRANK, hc_dim, 0);
        tensor_expect_qwen4_dense_layout(l->hc_attn_inject, 2, hc_dim, DS4_N_HC, 0);
        tensor_expect_layout(l->hc_ffn_norm, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
        tensor_expect_qwen4_dense_layout(l->hc_ffn_down, 2, hc_dim, DS4_N_HC_LOWRANK, 0);
        tensor_expect_qwen4_dense_layout(l->hc_ffn_up, 2, DS4_N_HC_LOWRANK, hc_dim, 0);
        tensor_expect_qwen4_dense_layout(l->hc_ffn_inject, 2, hc_dim, DS4_N_HC, 0);

        if (ds4_qwen4_layer_is_linear(il)) {
            tensor_expect_qwen4_dense_layout(l->lin_qkv, 2, DS4_N_EMBD, 2u * lin_k_dim + lin_v_dim, 0);
            tensor_expect_qwen4_dense_layout(l->lin_gate, 2, DS4_N_EMBD, lin_v_dim, 0);
            tensor_expect_layout(l->lin_conv, DS4_TENSOR_F32, 2, DS4_N_LIN_CONV, 2u * lin_k_dim + lin_v_dim, 0);
            tensor_expect_layout(l->lin_dt_bias, DS4_TENSOR_F32, 1, DS4_N_LIN_V_HEAD, 0, 0);
            tensor_expect_layout(l->lin_a, DS4_TENSOR_F32, 1, DS4_N_LIN_V_HEAD, 0, 0);
            tensor_expect_qwen4_dense_layout(l->lin_beta, 2, DS4_N_EMBD, DS4_N_LIN_V_HEAD, 0);
            tensor_expect_qwen4_dense_layout(l->lin_alpha, 2, DS4_N_EMBD, DS4_N_LIN_V_HEAD, 0);
            tensor_expect_layout(l->lin_norm, DS4_TENSOR_F32, 1, DS4_N_LIN_HEAD_DIM, 0, 0);
            tensor_expect_qwen4_dense_layout(l->lin_out, 2, lin_v_dim, DS4_N_EMBD, 0);
        } else {
            tensor_expect_qwen4_dense_layout(l->attn_q, 2, DS4_N_EMBD, 2u * q_dim, 0);
            tensor_expect_qwen4_dense_layout(l->attn_k, 2, DS4_N_EMBD, kv_dim, 0);
            tensor_expect_qwen4_dense_layout(l->attn_v, 2, DS4_N_EMBD, kv_dim, 0);
            tensor_expect_qwen4_dense_layout(l->attn_output, 2, q_dim, DS4_N_EMBD, 0);
            tensor_expect_layout(l->attn_q_norm, DS4_TENSOR_F32, 1, DS4_N_HEAD_DIM, 0, 0);
            tensor_expect_layout(l->attn_k_norm, DS4_TENSOR_F32, 1, DS4_N_HEAD_DIM, 0, 0);
            tensor_expect_qwen4_dense_layout(l->indexer_q_proj, 2, DS4_N_EMBD, index_q_dim, 0);
            tensor_expect_qwen4_dense_layout(l->indexer_k_proj, 2, DS4_N_EMBD, DS4_N_INDEXER_HEAD_DIM, 0);
            tensor_expect_layout(l->indexer_q_norm, DS4_TENSOR_F32, 1, DS4_N_INDEXER_HEAD_DIM, 0, 0);
            tensor_expect_layout(l->indexer_k_norm, DS4_TENSOR_F32, 1, DS4_N_INDEXER_HEAD_DIM, 0, 0);
        }
        if (ds4_qwen4_layer_is_ple(il)) {
            tensor_expect_qwen4_dense_layout(l->ple_key, 2, DS4_N_EMBD, hc_dim, 0);
            tensor_expect_qwen4_dense_layout(l->ple_value, 2, DS4_N_EMBD, DS4_N_EMBD, 0);
            tensor_expect_layout(l->ple_norm_key, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
            tensor_expect_layout(l->ple_norm_query, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
            tensor_expect_layout(l->ple_norm_conv, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
            tensor_expect_layout(l->ple_conv, l->ple_conv->type == DS4_TENSOR_F16 ? DS4_TENSOR_F16 : DS4_TENSOR_F32,
                                 2, DS4_N_PLE_CONV, hc_dim, 0);
        }
        tensor_expect_layout(l->ffn_gate_inp, DS4_TENSOR_F32, 2, DS4_N_EMBD, DS4_N_EXPERT, 0);
        tensor_expect_qwen4_expert_layout(l->ffn_gate_exps, DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EXPERT);
        tensor_expect_qwen4_expert_layout(l->ffn_up_exps,   DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EXPERT);
        const uint32_t down_width = l->ffn_down_exps->type == DS4_TENSOR_Q2_K ?
            (DS4_N_FF_EXP + 255u) / 256u * 256u : DS4_N_FF_EXP;
        tensor_expect_qwen4_expert_layout(l->ffn_down_exps, down_width, DS4_N_EMBD, DS4_N_EXPERT);
        if (l->ffn_gate_exps->type != l->ffn_up_exps->type) {
            fprintf(stderr, "ds4: routed gate/up experts use different quant types in layer %u\n", il);
            exit(1);
        }
        if (l->ffn_gate_inp_shexp->ndim == 1) {
            tensor_expect_layout(l->ffn_gate_inp_shexp, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
        } else {
            tensor_expect_layout(l->ffn_gate_inp_shexp, DS4_TENSOR_F32, 2, DS4_N_EMBD, 1, 0);
        }
        tensor_expect_qwen4_dense_layout(l->ffn_gate_shexp, 2, DS4_N_EMBD, DS4_N_FF_EXP, 0);
        tensor_expect_qwen4_dense_layout(l->ffn_up_shexp,   2, DS4_N_EMBD, DS4_N_FF_EXP, 0);
        tensor_expect_qwen4_dense_layout(l->ffn_down_shexp, 2, DS4_N_FF_EXP, DS4_N_EMBD, 0);
        if (ds4_qwen4_layer_is_nextn(il)) {
            tensor_expect_qwen4_dense_layout(l->nextn_eh_proj, 2, 2u * DS4_N_EMBD, DS4_N_EMBD, 0);
            tensor_expect_layout(l->nextn_enorm, DS4_TENSOR_F32, 1, DS4_N_EMBD, 0, 0);
            tensor_expect_layout(l->nextn_hnorm, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
            tensor_expect_layout(l->nextn_hc_head_norm, DS4_TENSOR_F32, 1, hc_dim, 0, 0);
            tensor_expect_qwen4_dense_layout(l->nextn_hc_head_down, 2, hc_dim, DS4_N_HC_LOWRANK, 0);
            tensor_expect_qwen4_dense_layout(l->nextn_hc_head_up, 2, DS4_N_HC_LOWRANK, hc_dim, 0);
        }
    }
}

static void qwen4_rope_configure(uint32_t native_ctx) {
    const uint32_t n_rot = DS4_N_ROT, half = n_rot / 2u;
    const double base = DS4_ROPE_FREQ_BASE;
    const char *env = getenv("DS4_QWEN4_YARN_FACTOR");
    const double factor = env ? atof(env) : 0.0;
    const bool yarn = factor > 1.0 && native_ctx > 0;
    double low = 0.0, high = 0.0;
    if (yarn) {
        low = fmax(0.0, floor(n_rot * log(native_ctx / (32.0 * 2.0 * M_PI)) / (2.0 * log(base))));
        high = fmin((double)n_rot - 1.0, ceil(n_rot * log(native_ctx / (2.0 * M_PI)) / (2.0 * log(base))));
        if (high == low) high += 0.001;
    }
    for (uint32_t i = 0; i < 32u; i++) {
        double f = i < half ? pow(base, -2.0 * (double)i / (double)n_rot) : 0.0;
        if (yarn && i < half) {
            const double extrap = 1.0 - fmin(1.0, fmax(0.0, ((double)i - low) / (high - low)));
            f = (f / factor) * (1.0 - extrap) + f * extrap;
        }
        g_qwen4_rope_freq[i] = (float)f;
    }
    g_qwen4_rope_mscale = yarn ? (float)(0.1 * log(factor) + 1.0) : 1.0f;
    g_qwen4_native_ctx = native_ctx;
    g_qwen4_rope_yarn = yarn;
    if (yarn) {
        fprintf(stderr, "ds4: Qwen3.8 YaRN factor %g over %u native tokens (pairs %g..%g blended, mscale %.4f)\n",
                factor, native_ctx, low, high, g_qwen4_rope_mscale);
    }
#ifdef DS4_HAS_QWEN4_GPU
    ds4_gpu_qwen4_set_rope(g_qwen4_rope_freq, half, g_qwen4_rope_mscale);
#endif
}

static void config_validate_qwen4_model(const ds4_model *m) {
    const uint32_t n_embd = required_u32(m, "qwen4exp.embedding_length");
    if (n_embd == DS4_SHAPE_QWEN4_EXP.n_embd) {
        g_ds4_shape = DS4_SHAPE_QWEN4_EXP;
    } else if (n_embd == DS4_SHAPE_QWEN4_MINI.n_embd) {
        g_ds4_shape = DS4_SHAPE_QWEN4_MINI;
    } else {
        fprintf(stderr, "ds4: unsupported qwen4exp embedding_length %u\n", n_embd);
        exit(1);
    }
    memset(g_ds4_compress_ratios, 0, sizeof(g_ds4_compress_ratios));
    memset(&g_ds4_qwen4_ple, 0, sizeof(g_ds4_qwen4_ple));

    uint32_t nextn = 0;
    (void)model_get_u32(m, "qwen4exp.nextn_predict_layers", &nextn);
    if (nextn > DS4_N_NEXTN_PREDICT) {
        fprintf(stderr, "ds4: qwen4exp.nextn_predict_layers %u exceeds %u\n",
                nextn, DS4_N_NEXTN_PREDICT);
        exit(1);
    }
    g_ds4_shape.n_layer -= DS4_N_NEXTN_PREDICT - nextn;
    g_ds4_shape.n_nextn_predict = nextn;

    config_expect_u32("block_count", required_u32(m, "qwen4exp.block_count"), DS4_N_LAYER);
    config_expect_u32("attention.head_count",
                      required_u32(m, "qwen4exp.attention.head_count"), DS4_N_HEAD);
    config_expect_u32("attention.head_count_kv",
                      required_u32(m, "qwen4exp.attention.head_count_kv"), DS4_N_HEAD_KV);
    config_expect_u32("attention.key_length",
                      required_u32(m, "qwen4exp.attention.key_length"), DS4_N_HEAD_DIM);
    config_expect_u32("attention.value_length",
                      required_u32(m, "qwen4exp.attention.value_length"), DS4_N_VALUE_DIM);
    config_expect_u32("rope.dimension_count",
                      required_u32(m, "qwen4exp.rope.dimension_count"), DS4_N_ROT);
    config_expect_f32("rope.freq_base", required_f32(m, "qwen4exp.rope.freq_base"),
                      DS4_ROPE_FREQ_BASE);
    qwen4_rope_configure(required_u32(m, "qwen4exp.context_length"));
    config_expect_epsilon("attention.layer_norm_rms_epsilon",
                          required_f32(m, "qwen4exp.attention.layer_norm_rms_epsilon"),
                          DS4_RMS_EPS);
    config_expect_u32("expert_count", required_u32(m, "qwen4exp.expert_count"), DS4_N_EXPERT);
    config_expect_u32("expert_used_count", required_u32(m, "qwen4exp.expert_used_count"),
                      DS4_N_EXPERT_USED);
    config_expect_u32("expert_feed_forward_length",
                      required_u32(m, "qwen4exp.expert_feed_forward_length"), DS4_N_FF_EXP);
    config_expect_u32("expert_shared_feed_forward_length",
                      required_u32(m, "qwen4exp.expert_shared_feed_forward_length"), DS4_N_FF_EXP);
    config_expect_u32("ssm.conv_kernel", required_u32(m, "qwen4exp.ssm.conv_kernel"), DS4_N_LIN_CONV);
    config_expect_u32("ssm.state_size", required_u32(m, "qwen4exp.ssm.state_size"), DS4_N_LIN_HEAD_DIM);
    config_expect_u32("ssm.group_count", required_u32(m, "qwen4exp.ssm.group_count"), DS4_N_LIN_K_HEAD);
    config_expect_u32("ssm.time_step_rank", required_u32(m, "qwen4exp.ssm.time_step_rank"),
                      DS4_N_LIN_V_HEAD);
    config_expect_u32("ssm.inner_size", required_u32(m, "qwen4exp.ssm.inner_size"),
                      DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM);
    config_expect_u32("full_attention_interval",
                      required_u32(m, "qwen4exp.full_attention_interval"), DS4_N_FULL_ATTN_INTERVAL);
    config_expect_u32("hyper_connection.count",
                      required_u32(m, "qwen4exp.hyper_connection.count"), DS4_N_HC);
    config_expect_u32("hyper_connection.low_rank",
                      required_u32(m, "qwen4exp.hyper_connection.low_rank"), DS4_N_HC_LOWRANK);
    config_expect_u32("attention.indexer.head_count",
                      required_u32(m, "qwen4exp.attention.indexer.head_count"), DS4_N_INDEXER_HEAD);
    config_expect_u32("attention.indexer.key_length",
                      required_u32(m, "qwen4exp.attention.indexer.key_length"),
                      DS4_N_INDEXER_HEAD_DIM);
    config_expect_u32("attention.indexer.top_k",
                      required_u32(m, "qwen4exp.attention.indexer.top_k"), DS4_N_INDEXER_TOP_K);

    {
        uint64_t ratios[DS4_MAX_LAYER];
        uint32_t n = 0;
        config_read_u64_array(m, "qwen4exp.attention.compress_ratios", NULL, ratios, DS4_MAX_LAYER, &n);
        if (n < DS4_N_LAYER) ds4_die("qwen4exp.attention.compress_ratios is shorter than the layer count");
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            const uint32_t expected = ds4_qwen4_layer_is_linear(il) ? 0u : 4u;
            if (ratios[il] != expected) {
                fprintf(stderr, "ds4: unexpected qwen4exp compress ratio at layer %u: got %" PRIu64
                        ", expected %u\n", il, ratios[il], expected);
                exit(1);
            }
            g_ds4_compress_ratios[il] = (uint32_t)ratios[il];
        }
    }

    {
        uint64_t vals[DS4_MAX_PLE_HEADS], sizes[DS4_MAX_PLE_HEADS];
        uint32_t n = 0;
        config_read_u64_array(m, "qwen4exp.ple.layers", NULL, vals, DS4_MAX_PLE_HEADS, &n);
        if (n != 1 || vals[0] != DS4_N_PLE_LAYER) {
            fprintf(stderr, "ds4: qwen4exp.ple.layers must be [%u]\n", DS4_N_PLE_LAYER);
            exit(1);
        }
        config_expect_u32("ple.ngram_size", required_u32(m, "qwen4exp.ple.ngram_size"), DS4_N_PLE_NGRAM);
        config_expect_u32("ple.heads_per_ngram", required_u32(m, "qwen4exp.ple.heads_per_ngram"),
                          DS4_N_PLE_HEADS_PER_NGRAM);
        config_expect_u32("ple.conv_kernel", required_u32(m, "qwen4exp.ple.conv_kernel"), DS4_N_PLE_CONV);
        config_expect_u32("ple.eos_token_id", required_u32(m, "qwen4exp.ple.eos_token_id"),
                          (uint32_t)DS4_PLE_EOS_ID);
        config_expect_u32("embedding_length_per_layer_input",
                          required_u32(m, "qwen4exp.embedding_length_per_layer_input"),
                          DS4_N_PLE_HEAD_DIM);
        const uint32_t n_heads = DS4_N_PLE_HEADS;
        if (n_heads > DS4_MAX_PLE_HEADS || DS4_N_PLE_NGRAM > DS4_MAX_PLE_NGRAM) {
            ds4_die("PLE head or n-gram count exceeds the compiled limit");
        }
        config_read_u64_array(m, "qwen4exp.ple.layer_multipliers", NULL, vals, DS4_MAX_PLE_HEADS, &n);
        if (n != DS4_N_PLE_NGRAM) ds4_die("qwen4exp.ple.layer_multipliers has the wrong length");
        for (uint32_t i = 0; i < n; i++) g_ds4_qwen4_ple.multiplier[i] = vals[i];
        config_read_u64_array(m, "qwen4exp.ple.head_offsets", NULL, vals, DS4_MAX_PLE_HEADS, &n);
        if (n != n_heads) ds4_die("qwen4exp.ple.head_offsets has the wrong length");
        config_read_u64_array(m, "qwen4exp.ple.head_vocab_sizes", NULL, sizes, DS4_MAX_PLE_HEADS, &n);
        if (n != n_heads) ds4_die("qwen4exp.ple.head_vocab_sizes has the wrong length");
        g_ds4_qwen4_ple.n_rows = config_engram_buckets("Qwen3.8's per-layer input", vals, sizes, n_heads,
                                                       g_ds4_qwen4_ple.head_offset, g_ds4_qwen4_ple.head_vocab);
        g_ds4_qwen4_ple.n_heads = n_heads;
    }
}
#ifndef DS4_NO_GPU
static uint64_t qwen4_vision_dense(const ds4_model *m, const char *name, uint64_t in_dim, uint64_t out_dim,
                                   uint32_t *type) {
    const ds4_tensor *t = required_tensor(m, name);
    uint64_t in = 1;
    for (uint32_t d = 0; d + 1 < t->ndim; d++) in *= t->dim[d];
    if ((t->type != DS4_TENSOR_F32 && t->type != DS4_TENSOR_F16 && t->type != DS4_TENSOR_Q8_0) ||
        t->ndim < 2 || in != in_dim || t->dim[t->ndim - 1] != out_dim) {
        fprintf(stderr, "ds4: vision tensor %s has type %s/shape [%" PRIu64 " x %" PRIu64 "], expected "
                "f32|f16|q8_0 [%" PRIu64 " x %" PRIu64 "]\n", name, tensor_type_name(t->type),
                in, t->ndim ? t->dim[t->ndim - 1] : 0, in_dim, out_dim);
        exit(1);
    }
    *type = (uint32_t)t->type;
    return t->abs_offset;
}

static void qwen4_vision_weights_bind(ds4_qwen4_vision_weights *w, const ds4_model *m) {
    ds4_str arch = {0}, proj = {0};
    if (!model_get_string(m, "general.architecture", &arch) || !ds4_streq(arch, "clip") ||
        !model_get_string(m, "clip.projector_type", &proj) || !ds4_streq(proj, "qwen3vl_merger")) {
        ds4_die("--vision file is not a Qwen3-VL mmproj GGUF (clip / qwen3vl_merger)");
    }
    memset(w, 0, sizeof(*w));
    w->n_embd = required_u32(m, "clip.vision.embedding_length");
    w->n_ff = required_u32(m, "clip.vision.feed_forward_length");
    w->n_head = required_u32(m, "clip.vision.attention.head_count");
    w->n_patch = required_u32(m, "clip.vision.patch_size");
    w->n_merge = required_u32(m, "clip.vision.spatial_merge_size");
    w->n_out = required_u32(m, "clip.vision.projection_dim");
    config_expect_u32("vision block_count", required_u32(m, "clip.vision.block_count"), DS4_QWEN4_VISION_LAYERS);
    config_expect_u32("vision embedding_length", w->n_embd, 1152u);
    config_expect_u32("vision head_count", w->n_head, 16u);
    config_expect_u32("vision patch_size", w->n_patch, 16u);
    config_expect_u32("vision spatial_merge_size", w->n_merge, 2u);
    w->eps = 1e-6f;
    (void)model_get_f32_compat(m, "clip.vision.attention.layer_norm_epsilon", &w->eps);
    const uint64_t E = w->n_embd, FF = w->n_ff, P = w->n_patch, ME = E * w->n_merge * w->n_merge, O = w->n_out;
    const uint64_t d_e[1] = { E }, d_ff[1] = { FF }, d_3e[1] = { 3u * E };
    const uint64_t d_me[1] = { ME };
    const ds4_tensor *pos = required_tensor(m, "v.position_embd.weight");
    if (pos->type != DS4_TENSOR_F32 || pos->ndim != 2 || pos->dim[0] != E) {
        ds4_die("vision tensor v.position_embd.weight must be f32 [embd, positions]");
    }
    w->n_pos_side = (uint32_t)sqrt((double)pos->dim[1]);
    if ((uint64_t)w->n_pos_side * w->n_pos_side != pos->dim[1] || w->n_pos_side < 2) {
        ds4_die("vision position table is not square");
    }
    w->pos_embd = pos->abs_offset;
    uint32_t patch_type1 = 0;
    w->patch_w0 = qwen4_vision_dense(m, "v.patch_embd.weight", 3u * P * P, E, &w->patch_type);
    w->patch_w1 = qwen4_vision_dense(m, "v.patch_embd.weight.1", 3u * P * P, E, &patch_type1);
    if (patch_type1 != w->patch_type || w->patch_type == DS4_TENSOR_Q8_0) ds4_die("vision patch weights must both be f32 or f16");
    w->patch_b = deepseek4_vision_required_offset(m, "v.patch_embd.bias", DS4_TENSOR_F32, 1, d_e);
    w->post_ln_w = deepseek4_vision_required_offset(m, "v.post_ln.weight", DS4_TENSOR_F32, 1, d_e);
    w->post_ln_b = deepseek4_vision_required_offset(m, "v.post_ln.bias", DS4_TENSOR_F32, 1, d_e);
    w->mm0_w = qwen4_vision_dense(m, "mm.0.weight", ME, ME, &w->mm0_type);
    w->mm0_b = deepseek4_vision_required_offset(m, "mm.0.bias", DS4_TENSOR_F32, 1, d_me);
    w->mm2_w = qwen4_vision_dense(m, "mm.2.weight", ME, O, &w->mm2_type);
    w->mm2_b = ds4_vision_bind_tensor(required_tensor(m, "mm.2.bias"), w->n_out, 0, NULL);
    for (uint32_t il = 0; il < DS4_QWEN4_VISION_LAYERS; il++) {
        ds4_qwen4_vision_layer_weights *l = &w->layer[il];
        char name[96];
#define VIS_NAME(suffix_) (snprintf(name, sizeof(name), "v.blk.%u.%s", il, suffix_), name)
        l->ln1_w = deepseek4_vision_required_offset(m, VIS_NAME("ln1.weight"), DS4_TENSOR_F32, 1, d_e);
        l->ln1_b = deepseek4_vision_required_offset(m, VIS_NAME("ln1.bias"), DS4_TENSOR_F32, 1, d_e);
        l->qkv_w = qwen4_vision_dense(m, VIS_NAME("attn_qkv.weight"), E, 3u * E, &l->qkv_type);
        l->qkv_b = deepseek4_vision_required_offset(m, VIS_NAME("attn_qkv.bias"), DS4_TENSOR_F32, 1, d_3e);
        l->out_w = qwen4_vision_dense(m, VIS_NAME("attn_out.weight"), E, E, &l->out_type);
        l->out_b = deepseek4_vision_required_offset(m, VIS_NAME("attn_out.bias"), DS4_TENSOR_F32, 1, d_e);
        l->ln2_w = deepseek4_vision_required_offset(m, VIS_NAME("ln2.weight"), DS4_TENSOR_F32, 1, d_e);
        l->ln2_b = deepseek4_vision_required_offset(m, VIS_NAME("ln2.bias"), DS4_TENSOR_F32, 1, d_e);
        l->up_w = qwen4_vision_dense(m, VIS_NAME("ffn_up.weight"), E, FF, &l->up_type);
        l->up_b = deepseek4_vision_required_offset(m, VIS_NAME("ffn_up.bias"), DS4_TENSOR_F32, 1, d_ff);
        l->down_w = qwen4_vision_dense(m, VIS_NAME("ffn_down.weight"), FF, E, &l->down_type);
        l->down_b = deepseek4_vision_required_offset(m, VIS_NAME("ffn_down.bias"), DS4_TENSOR_F32, 1, d_e);
#undef VIS_NAME
    }
}
#ifdef DS4_HAS_QWEN4_GPU
static void qwen4_vision_pos_embed(const float *table, uint32_t side, uint32_t n_embd,
                                   uint32_t grid_h, uint32_t grid_w, float *out) {
    size_t row = 0;
    for (uint32_t by = 0; by < grid_h / 2; by++) {
        for (uint32_t bx = 0; bx < grid_w / 2; bx++) {
            for (uint32_t my = 0; my < 2; my++) {
                for (uint32_t mx = 0; mx < 2; mx++, row++) {
                    const uint32_t y = by * 2 + my, x = bx * 2 + mx;
                    const double sy = grid_h > 1 ? (double)y * (side - 1) / (grid_h - 1) : 0.0;
                    const double sx = grid_w > 1 ? (double)x * (side - 1) / (grid_w - 1) : 0.0;
                    const uint32_t y0 = (uint32_t)sy, x0 = (uint32_t)sx;
                    const uint32_t y1 = y0 + 1 < side ? y0 + 1 : y0, x1 = x0 + 1 < side ? x0 + 1 : x0;
                    const float wy = (float)(sy - y0), wx = (float)(sx - x0);
                    const float *t00 = table + ((size_t)y0 * side + x0) * n_embd;
                    const float *t01 = table + ((size_t)y0 * side + x1) * n_embd;
                    const float *t10 = table + ((size_t)y1 * side + x0) * n_embd;
                    const float *t11 = table + ((size_t)y1 * side + x1) * n_embd;
                    float *dst = out + row * n_embd;
                    for (uint32_t d = 0; d < n_embd; d++) {
                        dst[d] = (1.0f - wy) * ((1.0f - wx) * t00[d] + wx * t01[d]) +
                                 wy * ((1.0f - wx) * t10[d] + wx * t11[d]);
                    }
                }
            }
        }
    }
}

uint32_t qwen4_vision_max_tokens(void) {
    const char *env = getenv("DS4_QWEN4_IMAGE_MAX_TOKENS");
    const long v = env ? atol(env) : 0;
    return v >= 64 && v <= 16383 ? (uint32_t)v : 1024u;
}

int qwen4_vision_encode_image(const ds4_model *vm, const ds4_qwen4_vision_weights *w, const ds4_image *image,
                                     uint32_t min_tokens, uint32_t max_tokens, float **out, ds4_image_patches *patches,
                                     char *error, size_t error_cap) {
    *out = NULL;
    if (!ds4_image_preprocess_qwen4(patches, image, min_tokens, max_tokens, error, error_cap)) return 0;
    const uint64_t n = patches->patch_count;
    float *pos = malloc((size_t)n * w->n_embd * sizeof(float));
    float *emb = malloc((size_t)patches->image_token_count * w->n_out * sizeof(float));
    int ok = pos && emb;
    if (ok) {
        qwen4_vision_pos_embed((const float *)((const char *)vm->map + w->pos_embd), w->n_pos_side, w->n_embd,
                               patches->grid_height, patches->grid_width, pos);
        ok = ds4_gpu_qwen4_vision_encode(emb, patches->patches, pos, patches->patch_count, patches->grid_width,
                                         vm->map, vm->size, w);
    }
    free(pos);
    if (!ok) {
        free(emb);
        if (error && error_cap) snprintf(error, error_cap, "Qwen3.8 vision inference failed");
        return 0;
    }
    *out = emb;
    return 1;
}
#endif
#endif
static void weights_bind_qwen4_output(
        ds4_weights     *w,
        const ds4_model *m,
        bool             required,
        bool             optional) {
    w->ple_embd = model_find_tensor(m, "per_layer_token_embd.weight");
    {
        if (required) {
            w->output_hc_norm = required_tensor(m, "output_hc_norm.weight");
            w->output_hc_down = required_tensor(m, "output_hc_down.weight");
            w->output_hc_up   = required_tensor(m, "output_hc_up.weight");
            w->output         = required_tensor(m, "output.weight");
        } else if (optional) {
            w->output_hc_norm = model_find_tensor(m, "output_hc_norm.weight");
            w->output_hc_down = model_find_tensor(m, "output_hc_down.weight");
            w->output_hc_up   = model_find_tensor(m, "output_hc_up.weight");
            w->output         = model_find_tensor(m, "output.weight");
        }
    }
}

static void weights_bind_qwen4_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il) {
    l->hc_attn_norm   = required_tensorf(m, "blk.%u.hc_attn_norm.weight", il);
    l->hc_attn_down   = required_tensorf(m, "blk.%u.hc_attn_down.weight", il);
    l->hc_attn_up     = required_tensorf(m, "blk.%u.hc_attn_up.weight", il);
    l->hc_attn_inject = required_tensorf(m, "blk.%u.hc_attn_inject.weight", il);
    l->hc_ffn_norm    = required_tensorf(m, "blk.%u.hc_ffn_norm.weight", il);
    l->hc_ffn_down    = required_tensorf(m, "blk.%u.hc_ffn_down.weight", il);
    l->hc_ffn_up      = required_tensorf(m, "blk.%u.hc_ffn_up.weight", il);
    l->hc_ffn_inject  = required_tensorf(m, "blk.%u.hc_ffn_inject.weight", il);
    if (ds4_qwen4_layer_is_linear(il)) {
        l->lin_qkv     = required_tensorf(m, "blk.%u.attn_qkv.weight", il);
        l->lin_gate    = required_tensorf(m, "blk.%u.attn_gate.weight", il);
        l->lin_conv    = required_tensorf(m, "blk.%u.ssm_conv1d.weight", il);
        l->lin_dt_bias = required_tensorf(m, "blk.%u.ssm_dt.bias", il);
        l->lin_a       = required_tensorf(m, "blk.%u.ssm_a", il);
        l->lin_beta    = required_tensorf(m, "blk.%u.ssm_beta.weight", il);
        l->lin_alpha   = required_tensorf(m, "blk.%u.ssm_alpha.weight", il);
        l->lin_norm    = required_tensorf(m, "blk.%u.ssm_norm.weight", il);
        l->lin_out     = required_tensorf(m, "blk.%u.ssm_out.weight", il);
    } else {
        l->attn_q         = required_tensorf(m, "blk.%u.attn_q.weight", il);
        l->attn_k         = required_tensorf(m, "blk.%u.attn_k.weight", il);
        l->attn_v         = required_tensorf(m, "blk.%u.attn_v.weight", il);
        l->attn_output    = required_tensorf(m, "blk.%u.attn_output.weight", il);
        l->attn_q_norm    = required_tensorf(m, "blk.%u.attn_q_norm.weight", il);
        l->attn_k_norm    = required_tensorf(m, "blk.%u.attn_k_norm.weight", il);
        l->indexer_q_proj = required_tensorf(m, "blk.%u.indexer.q_proj.weight", il);
        l->indexer_k_proj = required_tensorf(m, "blk.%u.indexer.k_proj.weight", il);
        l->indexer_q_norm = required_tensorf(m, "blk.%u.indexer.q_norm.weight", il);
        l->indexer_k_norm = required_tensorf(m, "blk.%u.indexer.k_norm.weight", il);
    }
    if (ds4_qwen4_layer_is_ple(il)) {
        l->ple_key        = required_tensorf(m, "blk.%u.ple_key.weight", il);
        l->ple_value      = required_tensorf(m, "blk.%u.ple_value.weight", il);
        l->ple_norm_key   = required_tensorf(m, "blk.%u.ple_norm_key.weight", il);
        l->ple_norm_query = required_tensorf(m, "blk.%u.ple_norm_query.weight", il);
        l->ple_norm_conv  = required_tensorf(m, "blk.%u.ple_norm_conv.weight", il);
        l->ple_conv       = required_tensorf(m, "blk.%u.ple_conv1d.weight", il);
    }
    l->ffn_gate_inp       = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", il);
    l->ffn_gate_exps      = required_tensorf(m, "blk.%u.ffn_gate_exps.weight", il);
    l->ffn_up_exps        = required_tensorf(m, "blk.%u.ffn_up_exps.weight", il);
    l->ffn_down_exps      = required_tensorf(m, "blk.%u.ffn_down_exps.weight", il);
    l->ffn_gate_inp_shexp = required_tensorf(m, "blk.%u.ffn_gate_inp_shexp.weight", il);
    l->ffn_gate_shexp     = required_tensorf(m, "blk.%u.ffn_gate_shexp.weight", il);
    l->ffn_up_shexp       = required_tensorf(m, "blk.%u.ffn_up_shexp.weight", il);
    l->ffn_down_shexp     = required_tensorf(m, "blk.%u.ffn_down_shexp.weight", il);
    if (ds4_qwen4_layer_is_nextn(il)) {
        l->nextn_eh_proj      = required_tensorf(m, "blk.%u.nextn.eh_proj.weight", il);
        l->nextn_enorm        = required_tensorf(m, "blk.%u.nextn.enorm.weight", il);
        l->nextn_hnorm        = required_tensorf(m, "blk.%u.nextn.hnorm.weight", il);
        l->nextn_hc_head_norm = required_tensorf(m, "blk.%u.nextn.hc_head_norm.weight", il);
        l->nextn_hc_head_down = required_tensorf(m, "blk.%u.nextn.hc_head_down.weight", il);
        l->nextn_hc_head_up   = required_tensorf(m, "blk.%u.nextn.hc_head_up.weight", il);
    }
}

static int qwen4_cut_cmp(const void *a, const void *b) {
    const qwen4_cut *x = a, *y = b;
    return x->lo < y->lo ? -1 : x->lo > y->lo ? 1 : 0;
}

DS4_MAYBE_UNUSED bool weights_model_map_qwen4_sharded_spans(
        const ds4_weights *w,
        const ds4_model   *m,
        uint32_t           first,
        uint32_t           count,
        ds4_model_map_span_vec *spans) {
    if (!w || !m || !spans || count == 0) return false;
    memset(spans, 0, sizeof(*spans));
    qwen4_cut *cuts = xcalloc((size_t)DS4_N_LAYER * 6u, sizeof(*cuts));
    uint32_t n = 0;
    for (uint32_t il = 0; il < (uint32_t)DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_tensor *exps[3] = { l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps };
        for (int t = 0; t < 3; t++) {
            const ds4_tensor *x = exps[t];
            if (!x || x->ndim != 3 || x->dim[2] == 0 || first + count > x->dim[2]) continue;
            const uint64_t eb = x->bytes / x->dim[2];
            const uint64_t lo = x->abs_offset + (uint64_t)first * eb;
            const uint64_t hi = lo + (uint64_t)count * eb;
            if (lo > x->abs_offset) cuts[n++] = (qwen4_cut){ x->abs_offset, lo };
            if (hi < x->abs_offset + x->bytes) cuts[n++] = (qwen4_cut){ hi, x->abs_offset + x->bytes };
        }
    }
    qsort(cuts, n, sizeof(*cuts), qwen4_cut_cmp);
    uint64_t cursor = m->tensor_data_pos;
    for (uint32_t i = 0; i < n; i++) {
        if (cuts[i].lo > cursor) model_map_span_vec_append(spans, cursor, cuts[i].lo, false);
        if (cuts[i].hi > cursor) cursor = cuts[i].hi;
    }
    if (m->size > cursor) model_map_span_vec_append(spans, cursor, m->size, false);
    free(cuts);
    spans->max_tensor_bytes = m->max_tensor_bytes;
    return model_map_span_vec_finish(spans);
}
#ifndef DS4_NO_GPU
static uint32_t qwen4_prefill_chunk_tokens(uint32_t ctx) {
    const char *env = getenv("DS4_QWEN4_PREFILL_CHUNK");
    const unsigned long v = env && env[0] ? strtoul(env, NULL, 10) : 8192ul;
    uint32_t chunk = v == 0 || v > 65536ul ? 8192u : (uint32_t)v;
    return chunk > ctx ? ctx : chunk;
}

static ds4_context_memory qwen4_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                     bool ssd_streaming) {
    (void)ssd_streaming;
    ds4_context_memory m = {0};
    const uint64_t T = prefill_chunk ? prefill_chunk : qwen4_prefill_chunk_tokens(ctx);
    const uint64_t blocks = ctx / 4u + 1u, E = DS4_N_EMBD, hc_dim = E * DS4_N_HC;
    const uint64_t kv_row = 2ull * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    uint32_t n_attn = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) n_attn += !ds4_qwen4_layer_is_linear(il);
    m.prefill_cap = (uint32_t)T;
    m.raw_cap = ctx;
    m.comp_cap = (uint32_t)blocks;
    m.raw_bytes = (uint64_t)n_attn * ctx * kv_row + (uint64_t)ctx * 16u;
    m.compressed_bytes = (uint64_t)n_attn * (ctx * DS4_N_INDEXER_HEAD_DIM * 4u + blocks * DS4_N_INDEXER_HEAD_DIM * 2u);
    m.shared_scratch_bytes = T * (12u * hc_dim + 24u * E +
                                  (uint64_t)(DS4_N_EXPERT_USED + 1u) * (E + 2u * DS4_N_FF_EXP) +
                                  2u * blocks) * 4u;
    m.scratch_bytes = m.shared_scratch_bytes + 3ull * (DS4_N_LAYER - n_attn) *
        ((uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM +
         (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM) * sizeof(float);
    m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
    return m;
}
#endif
static void vocab_qwen4_markers(ds4_vocab *vocab, const ds4_model *model) {
    (void)model;
    vocab->im_start_id = vocab_lookup(vocab, "<|im_start|>");
    vocab->im_end_id = vocab_lookup(vocab, "<|im_end|>");
    vocab->endoftext_id = vocab_lookup(vocab, "<|endoftext|>");
    vocab->bos_id = -1;
    vocab->eos_id = vocab->im_end_id;
    vocab->system_id = -1;
    vocab->user_id = -1;
    vocab->assistant_id = -1;
    vocab->observation_id = -1;
    vocab->sop_id = -1;
    vocab->think_start_id = vocab_lookup(vocab, "<think>");
    vocab->think_end_id = vocab_lookup(vocab, "</think>");
    vocab->tool_call_start_id = vocab_lookup_optional(vocab, "<tool_call>");
    vocab->tool_call_end_id = vocab_lookup_optional(vocab, "</tool_call>");
    vocab->tool_response_start_id = vocab_lookup_optional(vocab, "<tool_response>");
    vocab->tool_response_end_id = vocab_lookup_optional(vocab, "</tool_response>");
    vocab->arg_key_start_id = -1;
    vocab->arg_key_end_id = -1;
    vocab->arg_value_start_id = -1;
    vocab->arg_value_end_id = -1;
    vocab->dsml_id = -1;
}

static void qwen4_chat_open(const ds4_vocab *vocab, const char *role, token_vec *out) {
    token_vec_push(out, vocab->im_start_id);
    bpe_tokenize_text(vocab, role, out);
    bpe_tokenize_text(vocab, "\n", out);
}

static void qwen4_chat_close(const ds4_vocab *vocab, token_vec *out) {
    token_vec_push(out, vocab->im_end_id);
    bpe_tokenize_text(vocab, "\n", out);
}

static void qwen4_chat_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode, token_vec *out) {
    qwen4_chat_open(vocab, "assistant", out);
    token_vec_push(out, vocab->think_start_id);
    if (ds4_think_mode_enabled(think_mode)) {
        bpe_tokenize_text(vocab, "\n", out);
    } else {
        bpe_tokenize_text(vocab, "\n\n", out);
        token_vec_push(out, vocab->think_end_id);
        bpe_tokenize_text(vocab, "\n\n", out);
    }
}

static void qwen4_chat_system(const ds4_vocab *vocab, const char *system, ds4_think_mode think_mode, token_vec *out) {
    const char *instruction = ds4_qwen4_reasoning_effort_text(think_mode);
    const bool have_system = system && system[0];
    if (!instruction && !have_system) return;
    qwen4_chat_open(vocab, "system", out);
    if (instruction) {
        bpe_tokenize_text(vocab, instruction, out);
        if (have_system) bpe_tokenize_text(vocab, "\n\n", out);
    }
    if (have_system) bpe_tokenize_text(vocab, system, out);
    qwen4_chat_close(vocab, out);
}

static void qwen4_encode_chat_prompt(
        const ds4_vocab *vocab,
        const char      *system,
        const char      *prompt,
        ds4_think_mode   think_mode,
        token_vec       *out) {
    if (vocab->im_start_id < 0 || vocab->im_end_id < 0 ||
        vocab->think_start_id < 0 || vocab->think_end_id < 0) {
        ds4_die("this tokenizer does not provide the Qwen chat markers; use raw prompt tokenization");
    }
    qwen4_chat_system(vocab, system, think_mode, out);
    qwen4_chat_open(vocab, "user", out);
    bpe_tokenize_text(vocab, prompt, out);
    qwen4_chat_close(vocab, out);
    qwen4_chat_assistant_prefix(vocab, think_mode, out);
}

static void qwen4_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                                      const char *content) {
    if (!strcmp(role, "tool") || !strcmp(role, "function")) {
        qwen4_chat_open(vocab, "user", tokens);
        bpe_tokenize_text(vocab, "<tool_response>\n", tokens);
        bpe_tokenize_tool_response_text(vocab, content, tokens);
        bpe_tokenize_text(vocab, "\n</tool_response>", tokens);
    } else {
        const char *name = (!strcmp(role, "system") || !strcmp(role, "developer")) ? "system" :
                           !strcmp(role, "assistant") ? "assistant" : "user";
        qwen4_chat_open(vocab, name, tokens);
        if (!strcmp(name, "assistant")) {
            tokenize_rendered_chat_vocab(vocab, content, tokens);
        } else {
            bpe_tokenize_text(vocab, content, tokens);
        }
    }
    qwen4_chat_close(vocab, tokens);
}

uint32_t qwen4_accept_prefix(uint32_t verify_rows, uint32_t match_mask) {
    uint32_t accepted = 0u;
    const uint32_t drafts = verify_rows > 0u ? verify_rows - 1u : 0u;
    while (accepted < drafts && (match_mask & (1u << accepted))) accepted++;
    return accepted;
}

static bool qwen4_ngram_decode(const ds4_tensor *t, const uint8_t *raw, float *out) {
    for (size_t i = 0; i < t->dim[0]; i++) {
        uint32_t bits = ((uint32_t)raw[2*i] | ((uint32_t)raw[2*i+1] << 8)) << 16;
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            errno = EDOM;
            return false;
        }
        memcpy(out + i, &bits, sizeof(bits));
    }
    return true;
}

static inline bool qwen4_w10_on(void) {
    const char *e = getenv("DS4_QWEN4_W10");
    return !(e && e[0] && strcmp(e, "0") == 0);
}

static bool qwen4_ngram_decode_row(const uint8_t *raw, float *out, const void *ctx) {
    return qwen4_ngram_decode(ctx, raw, out);
}

#define QWEN4_NGRAM_CACHE_ENGINES 8u
#define QWEN4_NGRAM_CACHE_STRIPES 64u
#define QWEN4_NGRAM_CACHE_DEFAULT_MB 32u

typedef struct {
    const ds4_engine *engine;
    const ds4_model *model;
    int ngram_fd;
    const uint8_t *ngram_map;
    uint64_t abs_offset;
    uint32_t width;
    uint32_t n_rows;
    uint32_t n_slots;
    uint32_t active_readers;
    bool closing;
    bool locks_ready;
    uint32_t *tags;
    uint16_t *bf16_rows;
    pthread_mutex_t stripe_locks[QWEN4_NGRAM_CACHE_STRIPES];
} qwen4_ngram_engine_cache;

static pthread_mutex_t g_qwen4_ngram_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_qwen4_ngram_cache_cv = PTHREAD_COND_INITIALIZER;
static qwen4_ngram_engine_cache g_qwen4_ngram_caches[QWEN4_NGRAM_CACHE_ENGINES];

static inline uint32_t qwen4_ngram_cache_slot(uint32_t row_id, uint32_t n_slots) {
    uint32_t h = row_id * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (uint32_t)(((uint64_t)h * n_slots) >> 32);
}

static void qwen4_ngram_cache_free_slot_locked(qwen4_ngram_engine_cache *c) {
    c->closing = true;
    while (c->active_readers > 0u) {
        pthread_cond_wait(&g_qwen4_ngram_cache_cv, &g_qwen4_ngram_cache_mu);
    }
    if (c->locks_ready) {
        for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_STRIPES; i++) {
            pthread_mutex_destroy(&c->stripe_locks[i]);
        }
    }
    free(c->tags);
    free(c->bf16_rows);
    memset(c, 0, sizeof(*c));
}

static void qwen4_ngram_cache_unregister(const ds4_engine *e) {
    if (!e) return;
    pthread_mutex_lock(&g_qwen4_ngram_cache_mu);
    for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_ENGINES; i++) {
        qwen4_ngram_engine_cache *c = &g_qwen4_ngram_caches[i];
        if (c->engine == e) qwen4_ngram_cache_free_slot_locked(c);
    }
    pthread_mutex_unlock(&g_qwen4_ngram_cache_mu);
}

static void qwen4_ngram_cache_register(const ds4_engine *e) {
    const ds4_tensor *t = e ? e->model.ngram_tensor : NULL;
    if (!t || e->model.ngram_fd < 0 || t->type != DS4_TENSOR_BF16 || !t->dim[0] || t->dim[0] > 160u ||
        t->dim[1] == 0u || t->dim[1] > UINT32_MAX) {
        return;
    }
    pthread_mutex_lock(&g_qwen4_ngram_cache_mu);
    for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_ENGINES; i++) {
        qwen4_ngram_engine_cache *c = &g_qwen4_ngram_caches[i];
        if (c->engine == e || c->model == &e->model) qwen4_ngram_cache_free_slot_locked(c);
    }
    for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_ENGINES; i++) {
        qwen4_ngram_engine_cache *c = &g_qwen4_ngram_caches[i];
        if (!c->engine) {
            c->engine = e;
            c->model = &e->model;
            c->ngram_fd = e->model.ngram_fd;
            c->ngram_map = e->model.ngram_map;
            c->abs_offset = t->abs_offset;
            c->width = (uint32_t)t->dim[0];
            c->n_rows = (uint32_t)t->dim[1];
            break;
        }
    }
    pthread_mutex_unlock(&g_qwen4_ngram_cache_mu);
}

__attribute__((destructor)) static void qwen4_ngram_cache_teardown_all(void) {
    pthread_mutex_lock(&g_qwen4_ngram_cache_mu);
    for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_ENGINES; i++) {
        qwen4_ngram_engine_cache *c = &g_qwen4_ngram_caches[i];
        if (c->engine && c->active_readers == 0u) qwen4_ngram_cache_free_slot_locked(c);
    }
    pthread_mutex_unlock(&g_qwen4_ngram_cache_mu);
}

static uint32_t qwen4_ngram_cache_mb(void) {
    const char *env = getenv("DS4_QWEN4_NGRAM_CACHE_MB");
    if (!env || !env[0]) return QWEN4_NGRAM_CACHE_DEFAULT_MB;
    char *end = NULL;
    const unsigned long v = strtoul(env, &end, 10);
    if (end == env || *end != '\0') return QWEN4_NGRAM_CACHE_DEFAULT_MB;
    return v > 512ul ? 512u : (uint32_t)v;
}

static qwen4_ngram_engine_cache *qwen4_ngram_cache_acquire(const ds4_model *m) {
    const ds4_tensor *t = m ? m->ngram_tensor : NULL;
    if (!t || !qwen4_w10_on()) return NULL;
    const uint32_t mb = qwen4_ngram_cache_mb();
    if (mb == 0u) return NULL;
    pthread_mutex_lock(&g_qwen4_ngram_cache_mu);
    qwen4_ngram_engine_cache *found = NULL;
    for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_ENGINES; i++) {
        qwen4_ngram_engine_cache *c = &g_qwen4_ngram_caches[i];
        if (c->engine && !c->closing && c->model == m && c->ngram_fd == m->ngram_fd &&
            c->abs_offset == t->abs_offset &&
            c->width == (uint32_t)t->dim[0] && c->n_rows == (uint32_t)t->dim[1]) {
            if (c->n_slots == 0u && c->ngram_map == NULL && m->ngram_map != NULL) {
                c->ngram_map = m->ngram_map;
            }
            if (c->ngram_map == m->ngram_map) {
                found = c;
                break;
            }
        }
    }
    if (found && found->n_slots == 0u) {
        const size_t entry_bytes = sizeof(uint32_t) + (size_t)found->width * sizeof(uint16_t);
        const size_t slots = ((size_t)mb << 20) / entry_bytes;
        const uint32_t n_slots = slots > (size_t)UINT32_MAX / 2u ? (UINT32_MAX / 2u) : (uint32_t)slots;
        uint32_t *tags = n_slots >= 64u ? malloc((size_t)n_slots * sizeof(uint32_t)) : NULL;
        uint16_t *bf16 = tags ? malloc((size_t)n_slots * found->width * sizeof(uint16_t)) : NULL;
        if (!tags || !bf16) {
            free(tags);
            free(bf16);
            found = NULL;
        } else {
            memset(tags, 0xff, (size_t)n_slots * sizeof(uint32_t));
            for (uint32_t i = 0; i < QWEN4_NGRAM_CACHE_STRIPES; i++) {
                pthread_mutex_init(&found->stripe_locks[i], NULL);
            }
            found->tags = tags;
            found->bf16_rows = bf16;
            found->n_slots = n_slots;
            found->locks_ready = true;
        }
    }
    if (found) found->active_readers++;
    pthread_mutex_unlock(&g_qwen4_ngram_cache_mu);
    return found;
}

static void qwen4_ngram_cache_release(qwen4_ngram_engine_cache *c) {
    if (!c) return;
    pthread_mutex_lock(&g_qwen4_ngram_cache_mu);
    if (--c->active_readers == 0u && c->closing) {
        pthread_cond_broadcast(&g_qwen4_ngram_cache_cv);
    }
    pthread_mutex_unlock(&g_qwen4_ngram_cache_mu);
}

static inline void qwen4_ngram_expand_bf16(const uint16_t *src, float *dst, uint32_t width) {
    for (uint32_t k = 0; k < width; k++) {
        const uint32_t bits = (uint32_t)src[k] << 16;
        memcpy(&dst[k], &bits, sizeof(bits));
    }
}

static inline void qwen4_ngram_pack_bf16(const float *src, uint16_t *dst, uint32_t width) {
    for (uint32_t k = 0; k < width; k++) {
        uint32_t bits = 0;
        memcpy(&bits, &src[k], sizeof(bits));
        dst[k] = (uint16_t)(bits >> 16);
    }
}

static bool qwen4_ngram_cache_try_read_all(const ds4_model *m, const uint32_t *rows, size_t count, float *out) {
    if (count == 0u) return true;
    if (!rows || !out || ds4_disk_rows_leader() != NULL) return false;
    qwen4_ngram_engine_cache *c = qwen4_ngram_cache_acquire(m);
    if (!c) return false;
    const uint32_t width = c->width, n_slots = c->n_slots, n_rows = c->n_rows;
    bool all_hit = true;
    for (size_t i = 0; i < count; i++) {
        const uint32_t row_id = rows[i];
        if (row_id >= n_rows) { all_hit = false; break; }
        const uint32_t slot = qwen4_ngram_cache_slot(row_id, n_slots);
        pthread_mutex_t *lk = &c->stripe_locks[slot & (QWEN4_NGRAM_CACHE_STRIPES - 1u)];
        pthread_mutex_lock(lk);
        const bool hit = c->tags[slot] == row_id;
        if (hit) qwen4_ngram_expand_bf16(c->bf16_rows + (size_t)slot * width, out + i * width, width);
        pthread_mutex_unlock(lk);
        if (!hit) { all_hit = false; break; }
    }
    qwen4_ngram_cache_release(c);
    return all_hit;
}

static bool qwen4_ngram_read(const ds4_model *m, const uint32_t *rows, size_t count, float *out) {
    const ds4_tensor *t = m ? m->ngram_tensor : NULL;
    ds4_disk_rows_client *leader = ds4_disk_rows_leader();
    if (!t || (m->ngram_fd < 0 && !leader) || t->type != DS4_TENSOR_BF16 || !t->dim[0] || t->dim[0] > 160) {
        errno = EINVAL;
        return false;
    }
    const ds4_disk_rows_source src = {
        .table = {m->ngram_fd, t->abs_offset, (uint32_t)t->dim[1], (uint32_t)t->dim[0] * 2u},
        .map = leader ? NULL : m->ngram_map, .remote = leader,
        .out_width = (uint32_t)t->dim[0], .decode = qwen4_ngram_decode_row, .decode_ctx = t,
    };
    if (count == 0u) return true;
    const uint32_t width = (uint32_t)t->dim[0];
    if (!rows || !out || count > SIZE_MAX / ((size_t)width * sizeof(float))) {
        errno = EINVAL;
        return false;
    }
    qwen4_ngram_engine_cache *c = !leader ? qwen4_ngram_cache_acquire(m) : NULL;
    if (!c) {
        return ds4_disk_rows_read(&src, rows, count, out, QWEN4_NGRAM_READERS, 2);
    }
    const uint32_t n_slots = c->n_slots, n_rows = c->n_rows;
    uint32_t stack_miss_rows[256];
    size_t stack_miss_idx[256];
    uint32_t *miss_rows = count <= 256u ? stack_miss_rows : malloc(count * sizeof(*miss_rows));
    size_t *miss_idx = count <= 256u ? stack_miss_idx : malloc(count * sizeof(*miss_idx));
    if (!miss_rows || !miss_idx) {
        if (count > 256u) { free(miss_rows); free(miss_idx); }
        qwen4_ngram_cache_release(c);
        return ds4_disk_rows_read(&src, rows, count, out, QWEN4_NGRAM_READERS, 2);
    }
    size_t n_miss = 0;
    for (size_t i = 0; i < count; i++) {
        const uint32_t row_id = rows[i];
        if (row_id >= n_rows) {
            if (count > 256u) { free(miss_rows); free(miss_idx); }
            qwen4_ngram_cache_release(c);
            errno = EINVAL;
            return false;
        }
        const uint32_t slot = qwen4_ngram_cache_slot(row_id, n_slots);
        pthread_mutex_t *lk = &c->stripe_locks[slot & (QWEN4_NGRAM_CACHE_STRIPES - 1u)];
        pthread_mutex_lock(lk);
        const bool hit = c->tags[slot] == row_id;
        if (hit) qwen4_ngram_expand_bf16(c->bf16_rows + (size_t)slot * width, out + i * width, width);
        pthread_mutex_unlock(lk);
        if (!hit) {
            miss_rows[n_miss] = row_id;
            miss_idx[n_miss] = i;
            n_miss++;
        }
    }
    bool ok = true;
    if (n_miss > 0u) {
        float stack_miss_out[64 * 160];
        float *miss_out = n_miss <= 64u ? stack_miss_out : malloc(n_miss * (size_t)width * sizeof(float));
        if (!miss_out) {
            ok = ds4_disk_rows_read(&src, rows, count, out, QWEN4_NGRAM_READERS, 2);
        } else {
            ok = ds4_disk_rows_read(&src, miss_rows, n_miss, miss_out, QWEN4_NGRAM_READERS, 2);
            if (ok) {
                for (size_t m_i = 0; m_i < n_miss; m_i++) {
                    const uint32_t row_id = miss_rows[m_i];
                    const float *row_vals = miss_out + m_i * width;
                    memcpy(out + miss_idx[m_i] * width, row_vals, (size_t)width * sizeof(float));
                    const uint32_t slot = qwen4_ngram_cache_slot(row_id, n_slots);
                    pthread_mutex_t *lk = &c->stripe_locks[slot & (QWEN4_NGRAM_CACHE_STRIPES - 1u)];
                    pthread_mutex_lock(lk);
                    qwen4_ngram_pack_bf16(row_vals, c->bf16_rows + (size_t)slot * width, width);
                    c->tags[slot] = row_id;
                    pthread_mutex_unlock(lk);
                }
            }
            if (n_miss > 64u) free(miss_out);
        }
    }
    if (count > 256u) {
        free(miss_rows);
        free(miss_idx);
    }
    qwen4_ngram_cache_release(c);
    return ok;
}

static const float *qwen4_span_row(const ds4_vision_span *spans, size_t n_spans, uint32_t p) {
    const ds4_vision_span *sp = ds4_vision_span_at(spans, n_spans, p);
    return sp && sp->embedding.data ? sp->embedding.data + (uint64_t)(p - sp->token_start) * DS4_N_EMBD : NULL;
}

static const ds4_vision_span *qwen4_fake_spans(size_t *count) {
    static ds4_vision_span *spans = NULL;
    static size_t n = 0;
    static bool parsed = false;
    if (!parsed) {
        parsed = true;
        for (const char *p = getenv("DS4_QWEN4_FAKE_IMAGE"); p && *p; ) {
            unsigned start, cnt, gh, gw;
            if (sscanf(p, "%u:%u:%u:%u", &start, &cnt, &gh, &gw) != 4 || cnt == 0) break;
            spans = xrealloc(spans, (n + 1) * sizeof(*spans));
            ds4_vision_span *sp = &spans[n++];
            memset(sp, 0, sizeof(*sp));
            sp->token_start = start;
            sp->embedding.token_count = cnt;
            sp->embedding.grid_height = gh;
            sp->embedding.grid_width = gw;
            sp->embedding.data = xmalloc((size_t)cnt * DS4_N_EMBD * sizeof(float));
            for (uint64_t i = 0; i < (uint64_t)cnt * DS4_N_EMBD; i++) {
                uint32_t h = ((uint32_t)i + 1u) * 2654435761u ^ (start * 40503u);
                h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
                sp->embedding.data[i] = ((float)(h & 0xFFFFu) / 65535.0f - 0.5f) * 0.05f;
            }
            const char *next = strchr(p, ',');
            p = next ? next + 1 : NULL;
        }
    }
    *count = n;
    return spans;
}
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_graph_dense_ok(const ds4_tensor *t) {
    return t && (t->type == DS4_TENSOR_Q8_0 || t->type == DS4_TENSOR_F16 || t->type == DS4_TENSOR_F32 ||
                 t->type == DS4_TENSOR_BF16 || t->type == DS4_TENSOR_Q4_0 ||
                 t->type == DS4_TENSOR_Q4_K || t->type == DS4_TENSOR_Q5_K || t->type == DS4_TENSOR_Q6_K);
}

static bool qwen4_expert_type_has_mm(uint32_t type) {
    return type == DS4_TENSOR_Q8_0 || type == DS4_TENSOR_MXFP4 || type == DS4_TENSOR_Q4_K ||
           type == DS4_TENSOR_Q2_K || type == DS4_TENSOR_IQ2_XXS;
}

static bool qwen4_graph_expert_ok(const ds4_tensor *t) {
    return t && (t->type == DS4_TENSOR_Q8_0 || t->type == DS4_TENSOR_MXFP4 || t->type == DS4_TENSOR_Q4_0 ||
                 t->type == DS4_TENSOR_F16 || t->type == DS4_TENSOR_BF16 || t->type == DS4_TENSOR_F32 ||
                 ((t->type == DS4_TENSOR_Q4_K || t->type == DS4_TENSOR_Q2_K || t->type == DS4_TENSOR_IQ2_XXS) &&
                  (t->dim[0] % 256u) == 0));
}

static bool qwen4_graph_weights_supported(const ds4_weights *w) {
    const bool head_here = w->bound_layer_end + 1u == ds4_model_normal_layer_count();
    const bool head = weights_qwen4_partial_output_head(w);
    if ((w->token_embd && !qwen4_graph_dense_ok(w->token_embd)) ||
        (w->bound_layer_start == 0 && !w->token_embd) ||
        ((head || head_here) && (!qwen4_graph_dense_ok(w->output) ||
                                 !qwen4_graph_dense_ok(w->output_hc_down) ||
                                 !qwen4_graph_dense_ok(w->output_hc_up)))) {
        fprintf(stderr, "ds4: Qwen3.8 GPU graph needs Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/F16/BF16/F32 dense weights\n");
        return false;
    }
    if (!w->ple_embd || w->ple_embd->type != DS4_TENSOR_BF16) {
        fprintf(stderr, "ds4: Qwen3.8 requires original BF16 n-grams in the model GGUF\n");
        return false;
    }
    if (DS4_N_NEXTN_PREDICT != 0 && w->bound_nextn) {
        const ds4_layer_weights *l = &w->layer[DS4_N_LAYER - 1u];
        const bool head_ok = l->nextn_hc_head_down && l->nextn_hc_head_up &&
            qwen4_graph_dense_ok(l->nextn_hc_head_down) &&
            (l->nextn_hc_head_up->type == DS4_TENSOR_F16 || l->nextn_hc_head_up->type == DS4_TENSOR_F32 ||
             l->nextn_hc_head_up->type == DS4_TENSOR_Q8_0);
        if (!qwen4_graph_dense_ok(l->nextn_eh_proj) || !head_ok) {
            fprintf(stderr, "ds4: Qwen3.8 GPU graph: unsupported nextn weight types\n");
            return false;
        }
    }
    const uint32_t check_end = w->bound_nextn ? DS4_N_LAYER - 1u : w->bound_layer_end;
    for (uint32_t il = w->bound_layer_start; il <= check_end; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_tensor *hc[4] = { l->hc_attn_up, l->hc_attn_inject, l->hc_ffn_up, l->hc_ffn_inject };
        for (int i = 0; i < 4; i++) {
            if (hc[i]->type != DS4_TENSOR_F16 && hc[i]->type != DS4_TENSOR_F32 && hc[i]->type != DS4_TENSOR_Q8_0) {
                fprintf(stderr, "ds4: Qwen3.8 GPU graph needs F16/F32/Q8_0 hc up/inject weights (layer %u)\n", il);
                return false;
            }
        }
        if (l->ple_conv && l->ple_conv->type != DS4_TENSOR_F32 && l->ple_conv->type != DS4_TENSOR_F16) {
            fprintf(stderr, "ds4: Qwen3.8 GPU graph needs F32/F16 PLE conv taps\n");
            return false;
        }
        if (!qwen4_graph_dense_ok(l->hc_attn_down) || !qwen4_graph_dense_ok(l->hc_ffn_down)) {
            fprintf(stderr, "ds4: Qwen3.8 GPU graph: unsupported hc down weight type (layer %u)\n", il);
            return false;
        }
        if (ds4_qwen4_layer_is_linear(il) && l->lin_beta->type != l->lin_alpha->type) {
            fprintf(stderr, "ds4: Qwen3.8 GPU graph needs matching alpha/beta projection types (layer %u)\n", il);
            return false;
        }
        const ds4_tensor *dense[16] = {
            l->lin_qkv, l->lin_gate, l->lin_beta, l->lin_alpha, l->lin_out,
            l->attn_q, l->attn_k, l->attn_v, l->attn_output, l->indexer_q_proj, l->indexer_k_proj,
            l->ffn_gate_shexp, l->ffn_up_shexp, l->ffn_down_shexp, l->ple_key, l->ple_value };
        for (int i = 0; i < 16; i++) {
            if (dense[i] && !qwen4_graph_dense_ok(dense[i])) {
                fprintf(stderr, "ds4: Qwen3.8 GPU graph: unsupported dense weight type %u in layer %u\n",
                        dense[i]->type, il);
                return false;
            }
        }
        if (!qwen4_graph_expert_ok(l->ffn_gate_exps) || !qwen4_graph_expert_ok(l->ffn_up_exps) ||
            !qwen4_graph_expert_ok(l->ffn_down_exps)) {
            fprintf(stderr, "ds4: Qwen3.8 GPU graph: unsupported routed expert type in layer %u "
                    "(q8_0, mxfp4, q4_K, q2_K, iq2_xxs, f16, f32)\n", il);
            return false;
        }
    }
    return true;
}

static const ds4_qwen4_gpu_graph *g_qwen4_shared_user;

void qwen4_graph_free(ds4_qwen4_gpu_graph *g) {
    if (!g) return;
    if (g_qwen4_shared_user == g) g_qwen4_shared_user = NULL;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    qwen4_slice_ahead_free(g);
#endif
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor **packs[] = { &g->tp_rows_state_out[il], &g->tp_rows_state_down[il],
                                     &g->tp_rows_state_up[il], &g->tp_rows_attn_out[il],
                                     &g->tp_rows_attn_in[il] };
        for (size_t i = 0; i < sizeof(packs) / sizeof(packs[0]); i++) {
            ds4_gpu_tensor_free(*packs[i]);
            *packs[i] = NULL;
        }
    }
    ds4_gpu_tensor **all[] = {
        &g->ple_hist, &g->logits,
        &g->mtp_e, &g->mtp_cat, &g->mtp_proj, &g->mtp_R, &g->mtp_argmax, &g->mtp_argmax_tmp,
        &g->round_tok, &g->round_pos3,
        &g->mtp_prime_e, &g->mtp_prime_cat, &g->mtp_prime_proj, &g->mtp_prime_R, &g->mtp_prime_last_R,
        &g->mtp_prime_tok,
        &g->verify_argmax, &g->snap_logits, &g->sample_ids, &g->sample_values,
        &g->snap_ple_hist, &g->snap2_ple_hist, &g->snap3_ple_hist, &g->snap0_ple_hist, &g->snap0_logits, &g->pos3,
        &g->steer_dirs, &g->tp_bounce_out, &g->tp_bounce_in,
    };
    if (g->owns_scratch) {
        ds4_gpu_tensor **scratch[] = {
#define QWEN4_SCRATCH_PTR(field_) &g->field_,
            DS4_QWEN4_SCRATCH_FIELDS(QWEN4_SCRATCH_PTR)
#undef QWEN4_SCRATCH_PTR
        };
        for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++) {
            ds4_gpu_tensor_free(*scratch[i]);
            *scratch[i] = NULL;
        }
        ds4_gpu_tensor_free(g->batch_logits);
        ds4_gpu_tensor_free(g->batch_attn_rows);
        ds4_gpu_tensor_free(g->batch_attn_part);
        ds4_gpu_tensor_free(g->batch_head_x);
        ds4_gpu_tensor_free(g->batch_gdn_rows);
        g->batch_logits = g->batch_attn_rows = g->batch_attn_part = g->batch_head_x = g->batch_gdn_rows = NULL;
        free(g->host_row);
        free(g->host_ple_ids);
    }
    g->host_row = NULL;
    g->host_ple_ids = NULL;
    free(g->host_pos3);
    free(g->mtp_prime_host);
    g->mtp_prime_host = NULL;
    g->host_pos3 = NULL;
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        ds4_gpu_tensor_free(*all[i]);
        *all[i] = NULL;
    }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        if (g->tp_whole_state[il] && g->layer_lin_state[il] == g->tp_whole_state[il]) {
            g->layer_lin_state[il] = g->tp_slice_state[il];
            g->layer_lin_hist[il] = g->tp_slice_hist[il];
        }
        ds4_gpu_tensor_free(g->tp_whole_state[il]);
        ds4_gpu_tensor_free(g->tp_whole_hist[il]);
        g->tp_whole_state[il] = NULL;
        g->tp_whole_hist[il] = NULL;
        ds4_gpu_tensor_free(g->layer_lin_state[il]);
        ds4_gpu_tensor_free(g->layer_lin_hist[il]);
        g->layer_lin_state[il] = NULL;
        g->layer_lin_hist[il] = NULL;
        g->tp_slice_state[il] = NULL;
        g->tp_slice_hist[il] = NULL;
        ds4_gpu_tensor_free(g->layer_k_cache[il]);
        ds4_gpu_tensor_free(g->layer_v_cache[il]);
        ds4_gpu_tensor_free(g->layer_ik_cache[il]);
        ds4_gpu_tensor_free(g->layer_block_key[il]);
        ds4_gpu_tensor_free(g->snap_lin_state[il]);
        ds4_gpu_tensor_free(g->snap_lin_hist[il]);
        ds4_gpu_tensor_free(g->snap2_lin_state[il]);
        ds4_gpu_tensor_free(g->snap2_lin_hist[il]);
        ds4_gpu_tensor_free(g->snap3_lin_state[il]);
        ds4_gpu_tensor_free(g->snap3_lin_hist[il]);
        ds4_gpu_tensor_free(g->snap0_lin_state[il]);
        ds4_gpu_tensor_free(g->snap0_lin_hist[il]);
    }
    g->tp_whole_ready = false;
    qwen4_graph_win_free(g);
    if (g->seg_ws) {
        qwen4_graph_free((ds4_qwen4_gpu_graph *)g->seg_ws);
        free(g->seg_ws);
        g->seg_ws = NULL;
    }
    for (uint32_t i = 0; i < DS4_QWEN4_PREFILL_SNAP_RING_MAX; i++)
        qwen4_prefill_snap_entry_free(&g->prefill_snaps[i]);
    for (uint32_t i = 0; i < DS4_QWEN4_MTP_REWIND_ROWS; i++) ds4_gpu_tensor_free(g->mtp_rewind_R[i]);
    free(g->host_logits);
    memset(g, 0, sizeof(*g));
}

static bool qwen4_state_pool_ensure(ds4_engine *e, uint32_t slots) {
    if (e->qwen4_pool_slots) return true;
    if (slots < 2u || slots > 64u) return false;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t state_bytes = v_dim * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint64_t hist_bytes = (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM * sizeof(float);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!ds4_qwen4_layer_is_linear(il)) continue;
        e->qwen4_lin_state_pool[il] = ds4_gpu_tensor_alloc(state_bytes * slots);
        e->qwen4_lin_hist_pool[il] = ds4_gpu_tensor_alloc(hist_bytes * slots);
        if (!e->qwen4_lin_state_pool[il] || !e->qwen4_lin_hist_pool[il]) {
            for (uint32_t j = 0; j <= il; j++) {
                ds4_gpu_tensor_free(e->qwen4_lin_state_pool[j]);
                ds4_gpu_tensor_free(e->qwen4_lin_hist_pool[j]);
                e->qwen4_lin_state_pool[j] = NULL;
                e->qwen4_lin_hist_pool[j] = NULL;
            }
            return false;
        }
    }
    e->qwen4_pool_slots = slots;
    e->qwen4_pool_used = 0;
    return true;
}

static int qwen4_state_pool_take(ds4_engine *e) {
    for (uint32_t i = 0; i < e->qwen4_pool_slots; i++) {
        if (!(e->qwen4_pool_used & (UINT64_C(1) << i))) {
            e->qwen4_pool_used |= UINT64_C(1) << i;
            return (int)i;
        }
    }
    return -1;
}

void qwen4_state_pool_free(ds4_engine *e) {
    qwen4_ngram_cache_unregister(e);
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(e->qwen4_lin_state_pool[il]);
        ds4_gpu_tensor_free(e->qwen4_lin_hist_pool[il]);
        e->qwen4_lin_state_pool[il] = NULL;
        e->qwen4_lin_hist_pool[il] = NULL;
    }
    e->qwen4_pool_slots = 0;
    e->qwen4_pool_used = 0;
}

static void qwen4_graph_transfer_scratch(ds4_qwen4_gpu_graph *dst, ds4_qwen4_gpu_graph *src) {
    memset(dst, 0, sizeof(*dst));
    dst->cap_tokens = src->cap_tokens;
    dst->n_block_cap = src->n_block_cap;
    dst->k_blocks = src->k_blocks;
    dst->sel_stride = src->sel_stride;
#define QWEN4_TAKE(field_) dst->field_ = src->field_;
    DS4_QWEN4_SCRATCH_FIELDS(QWEN4_TAKE)
#undef QWEN4_TAKE
    dst->host_row = src->host_row;
    dst->host_ple_ids = src->host_ple_ids;
    dst->owns_scratch = true;
    src->owns_scratch = false;
}

static uint64_t qwen4_graph_scratch_bytes(const ds4_qwen4_gpu_graph *g) {
    uint64_t total = 0;
#define QWEN4_COUNT(field_) total += ds4_gpu_tensor_bytes(g->field_);
    DS4_QWEN4_SCRATCH_FIELDS(QWEN4_COUNT)
#undef QWEN4_COUNT
    return total;
}

static ds4_gpu_tensor *qwen4_graph_alloc_f32(uint64_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * sizeof(float));
    if (t) ds4_gpu_tensor_fill_f32(t, 0.0f, n);
    return t;
}

static bool qwen4_gpu_has_room(uint64_t bytes) {
#ifdef DS4_HAS_QWEN4_METAL
    if (bytes) {
        const uint64_t limit = ds4_gpu_memory_limit();
        return !limit || ds4_add_sat_u64(ds4_gpu_current_allocated_size(), bytes) <= limit;
    }
#else
    (void)bytes;
#endif
    return true;
}

#define QWEN4_ALLOC(field_, n_) do { g->field_ = qwen4_graph_alloc_f32(n_); ok = ok && g->field_; } while (0)
static bool qwen4_graph_scratch_alloc(ds4_qwen4_gpu_graph *g, uint64_t T) {
    const uint64_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t q_dim = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t iq_dim = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    bool ok = true;
    QWEN4_ALLOC(R, T * hc_dim);
    QWEN4_ALLOC(tok_ids, T + 1u);
    QWEN4_ALLOC(xn, T * hc_dim);
    QWEN4_ALLOC(lo, T * DS4_N_HC_LOWRANK);
    QWEN4_ALLOC(inj, T * hc * DS4_QWEN4_HC_CHUNKS * hc);
    QWEN4_ALLOC(inj_alt, T * hc * DS4_QWEN4_HC_CHUNKS * hc);
    QWEN4_ALLOC(mixed, T * E);
    QWEN4_ALLOC(xn_h, (T * hc_dim + 1u) / 2u);
    QWEN4_ALLOC(mixed_h, (T * E + 1u) / 2u);
    QWEN4_ALLOC(out_h, (T * v_dim + 1u) / 2u);
    QWEN4_ALLOC(blk, T * E);
    QWEN4_ALLOC(qkv, T * conv_dim);
    QWEN4_ALLOC(z, T * v_dim);
    QWEN4_ALLOC(ga, T * DS4_N_LIN_V_HEAD);
    QWEN4_ALLOC(gb, T * DS4_N_LIN_V_HEAD);
    QWEN4_ALLOC(lin_o, T * v_dim);
    QWEN4_ALLOC(ple_emb, T * E);
    QWEN4_ALLOC(ple_key, T * hc_dim);
    QWEN4_ALLOC(ple_val, T * E);
    QWEN4_ALLOC(ple_gated, T * hc_dim);
    QWEN4_ALLOC(ple_normed, T * hc_dim);
    QWEN4_ALLOC(qg, T * 2u * q_dim);
    QWEN4_ALLOC(kp, T * kv_dim);
    QWEN4_ALLOC(vp, T * kv_dim);
    QWEN4_ALLOC(iq, T * iq_dim);
    QWEN4_ALLOC(ik, T * DS4_N_INDEXER_HEAD_DIM);
    QWEN4_ALLOC(attn_part, ds4_gpu_core_gqa_attn_part_floats(DS4_SPEC_WINDOW_CHUNK, DS4_N_HEAD, DS4_N_HEAD_DIM));
    QWEN4_ALLOC(q, T * q_dim);
    QWEN4_ALLOC(gate, T * q_dim);
    QWEN4_ALLOC(iqn, T * iq_dim);
    QWEN4_ALLOC(attn_o, T * q_dim);
    QWEN4_ALLOC(score, T * g->n_block_cap);
    QWEN4_ALLOC(tile_max, T * (g->n_block_cap / 8u + 1u));
    QWEN4_ALLOC(sel_blocks, T * g->k_blocks);
    QWEN4_ALLOC(sel_tokens, T * g->sel_stride);
    QWEN4_ALLOC(n_sel, T);
    QWEN4_ALLOC(router, T * DS4_N_EXPERT);
    QWEN4_ALLOC(selected, T * DS4_N_EXPERT_USED);
    QWEN4_ALLOC(weights, T * DS4_N_EXPERT_USED);
    QWEN4_ALLOC(mid, T * (DS4_N_EXPERT_USED + 1u) * DS4_N_FF_EXP);
    QWEN4_ALLOC(part, T * (DS4_N_EXPERT_USED + 1u) * E);
    QWEN4_ALLOC(sh_gate_logit, T);
    QWEN4_ALLOC(moe_lists, (uint64_t)DS4_N_EXPERT * T);
    QWEN4_ALLOC(moe_counts, DS4_N_EXPERT);
    QWEN4_ALLOC(sh_gate, T * DS4_N_FF_EXP);
    QWEN4_ALLOC(sh_up, T * DS4_N_FF_EXP);
    QWEN4_ALLOC(sh_mid, T * DS4_N_FF_EXP);
    QWEN4_ALLOC(sh_out, T * E);
    QWEN4_ALLOC(hc_u, T * hc_dim);
    QWEN4_ALLOC(hc_lo_act, T * DS4_N_HC_LOWRANK);
    g->host_row = xmalloc(T * hc_dim * sizeof(float));
    g->host_ple_ids = xmalloc((size_t)T * DS4_MAX_PLE_HEADS * sizeof(uint32_t));
    return ok;
}

static bool qwen4_graph_alloc(ds4_qwen4_gpu_graph *g, const ds4_weights *w, uint32_t ctx_cap, uint32_t cap_tokens,
                              bool mtp, bool verify_snaps, const ds4_qwen4_gpu_graph *shared,
                              ds4_gpu_tensor *const *state_pool,
                              ds4_gpu_tensor *const *hist_pool, uint32_t slot,
                              uint32_t layer_start, uint32_t layer_end) {
    memset(g, 0, sizeof(*g));
    if (!qwen4_graph_weights_supported(w)) return false;
    if (layer_start > layer_end ||
        layer_end >= ds4_model_normal_layer_count()) return false;
    g->layer_start = layer_start;
    g->layer_end = layer_end;
    const uint32_t alloc_end = w->bound_nextn ? DS4_N_LAYER - 1u : layer_end;
    for (uint32_t il = layer_start; il <= alloc_end; il++) {
        if (ds4_qwen4_layer_is_ple(il)) g->owns_ple = true;
    }
    mtp = mtp && DS4_N_NEXTN_PREDICT != 0;
    if (mtp && !w->bound_nextn) {
        fprintf(stderr, "ds4: Qwen3.8 MTP needs the predictor blocks a layer slice does not map\n");
        return false;
    }
    const bool snaps = mtp || verify_snaps;
    const uint64_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc, T = cap_tokens;
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    g->ctx_cap = ctx_cap;
    g->cap_tokens = cap_tokens;
    g->k_blocks = DS4_N_INDEXER_TOP_K / 4u;
    g->n_logit_rows = mtp ? (ds4_spec_window_rows() ? DS4_SPEC_WINDOW_CHUNK : 4u) : 1u;
    g->n_block_cap = ctx_cap / 4u + 1u;
    static bool warned_ctx = false;
    if (!warned_ctx && g_qwen4_native_ctx && ctx_cap > g_qwen4_native_ctx && !g_qwen4_rope_yarn) {
        warned_ctx = true;
        fprintf(stderr, "ds4: context %u exceeds the native %u tokens; prompts past that need "
                "DS4_QWEN4_YARN_FACTOR (see README)\n", ctx_cap, g_qwen4_native_ctx);
    }
    g->sel_stride = g->k_blocks * 4u + 4u;

    bool ok = true;
    g->owns_scratch = shared == NULL;
    if (shared) {
#define QWEN4_BORROW(field_) g->field_ = shared->field_;
        DS4_QWEN4_SCRATCH_FIELDS(QWEN4_BORROW)
#undef QWEN4_BORROW
        g->host_row = shared->host_row;
        g->host_ple_ids = shared->host_ple_ids;
        goto private_state;
    }
    ok = qwen4_graph_scratch_alloc(g, T);

private_state:
    QWEN4_ALLOC(ple_hist, (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * hc_dim);
    QWEN4_ALLOC(logits, (uint64_t)g->n_logit_rows * DS4_N_VOCAB);
    if (mtp) {
        QWEN4_ALLOC(mtp_e, 4u * E);
        QWEN4_ALLOC(mtp_cat, 4u * (hc + 1u) * 2u * E);
        QWEN4_ALLOC(mtp_proj, 4u * (hc + 1u) * E);
        QWEN4_ALLOC(mtp_R, 4u * hc_dim);
        QWEN4_ALLOC(mtp_argmax, 1u);
        QWEN4_ALLOC(mtp_argmax_tmp, ((DS4_N_VOCAB + 4095u) / 4096u) * 2u);
        g->snap_logit_cap = g->n_logit_rows;
        QWEN4_ALLOC(verify_argmax, g->snap_logit_cap);
        QWEN4_ALLOC(snap_logits, (uint64_t)g->snap_logit_cap * DS4_N_VOCAB);
        QWEN4_ALLOC(sample_ids, DS4_COMPACT_SAMPLE_CAP);
        QWEN4_ALLOC(sample_values, DS4_COMPACT_SAMPLE_CAP);
    }
    if (snaps) {
        QWEN4_ALLOC(snap_ple_hist, (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * hc_dim);
    }
#undef QWEN4_ALLOC
    const uint64_t state_bytes = v_dim * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint64_t hist_bytes = (uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim * sizeof(float);
    for (uint32_t il = g->layer_start; il <= alloc_end && ok; il++) {
        if (ds4_qwen4_layer_is_linear(il)) {
            if (state_pool && hist_pool) {
                g->layer_lin_state[il] = ds4_gpu_tensor_view(state_pool[il],
                                                             (uint64_t)slot * state_bytes, state_bytes);
                g->layer_lin_hist[il] = ds4_gpu_tensor_view(hist_pool[il],
                                                            (uint64_t)slot * hist_bytes, hist_bytes);
            } else {
                g->layer_lin_state[il] = qwen4_graph_alloc_f32(v_dim * DS4_N_LIN_HEAD_DIM);
                g->layer_lin_hist[il] = qwen4_graph_alloc_f32((uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim);
            }
            ok = ok && g->layer_lin_state[il] && g->layer_lin_hist[il];
            if (ok && snaps) {
                g->snap_lin_state[il] = qwen4_graph_alloc_f32(v_dim * DS4_N_LIN_HEAD_DIM);
                g->snap_lin_hist[il] = qwen4_graph_alloc_f32((uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim);
                ok = g->snap_lin_state[il] && g->snap_lin_hist[il];
            }
        } else {
            g->layer_k_cache[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * kv_dim * 2u);
            g->layer_v_cache[il] = ds4_gpu_tensor_alloc((uint64_t)ctx_cap * kv_dim * 2u);
            g->layer_ik_cache[il] = qwen4_graph_alloc_f32((uint64_t)ctx_cap * DS4_N_INDEXER_HEAD_DIM);
            g->layer_block_key[il] = ds4_gpu_tensor_alloc((uint64_t)g->n_block_cap * DS4_N_INDEXER_HEAD_DIM * 2u);
            ok = ok && g->layer_k_cache[il] && g->layer_v_cache[il] && g->layer_ik_cache[il] && g->layer_block_key[il];
        }
    }
    g->pos3 = qwen4_graph_alloc_f32((uint64_t)ctx_cap * 4u);
    ok = ok && g->pos3;
    g->host_pos3 = xmalloc(T * 4u * sizeof(uint32_t));
    g->host_logits = xmalloc((uint64_t)g->n_logit_rows * DS4_N_VOCAB * sizeof(float));
    if (!ok) {
        fprintf(stderr, "ds4: Qwen3.8 graph allocation failed (ctx %u)\n", ctx_cap);
        qwen4_graph_free(g);
        return false;
    }
    return true;
}

static bool qwen4_graph_load_steering(ds4_qwen4_gpu_graph *g,
                                      const char *path,
                                      float attn_scale,
                                      float ffn_scale) {
    if (!g) return false;
    if (attn_scale == 0.0f && ffn_scale == 0.0f) return true;
    uint64_t n = 0;
    float *dirs = directional_steering_dirs_read(path, &n);
    if (!dirs) return false;
    g->steer_dirs = ds4_gpu_tensor_alloc(n * sizeof(dirs[0]));
    bool ok = g->steer_dirs != NULL &&
              ds4_gpu_tensor_write(g->steer_dirs, 0, dirs, n * sizeof(dirs[0])) != 0;
    free(dirs);
    if (!ok) {
        fprintf(stderr, "ds4: failed to load directional steering vectors from %s\n", path);
        return false;
    }
    g->steer_attn_scale = attn_scale;
    g->steer_ffn_scale = ffn_scale;
    fprintf(stderr, "ds4: Qwen3.8 directional steering enabled: %s attn=%g ffn=%g\n",
            path, (double)attn_scale, (double)ffn_scale);
    return true;
}

static bool qwen4_graph_apply_steering_attn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    if (!g || !g->steer_dirs || g->steer_attn_scale == 0.0f) return true;
    return ds4_gpu_directional_steering_project_tensor(
               g->blk, g->steer_dirs, il, DS4_N_EMBD, T, g->steer_attn_scale) != 0;
}

static bool qwen4_graph_apply_steering_ffn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    if (!g || !g->steer_dirs || g->steer_ffn_scale == 0.0f) return true;
    return ds4_gpu_directional_steering_project_tensor(
               g->R, g->steer_dirs, il, DS4_N_EMBD, T * DS4_N_HC, g->steer_ffn_scale) != 0;
}

static int qwen4_read_stream_f32(const ds4_gpu_tensor *t, uint64_t off, float *dst, uint64_t n) {
    if (!ds4_gpu_tensor_is_stream_bf16(t)) return ds4_gpu_tensor_read(t, off * sizeof(float), dst, n * sizeof(float));
    uint16_t *h = xmalloc((size_t)n * sizeof(h[0]));
    const int ok = ds4_gpu_tensor_read(t, off * sizeof(uint16_t), h, n * sizeof(uint16_t));
    if (ok != 0) {
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t u = (uint32_t)h[i] << 16;
            memcpy(&dst[i], &u, sizeof(u));
        }
    }
    free(h);
    return ok;
}

static void qwen4_graph_dump_last_ffn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    const char *prefix = metal_graph_debug_prefix_for("ffn_out", il, 0);
    if (!g || !g->R || T == 0 || !prefix) return;
    if (ds4_gpu_synchronize() == 0) return;
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    if (metal_graph_debug_hash_mode()) {
        const uint64_t n = (uint64_t)T * hc * E;
        float *all = xmalloc((size_t)n * sizeof(all[0]));
        if (qwen4_read_stream_f32(g->R, 0, all, n) != 0)
            metal_graph_debug_hash_line(prefix, "ffn_out", all, n, T, il, g->hash_pos0);
        free(all);
        (void)glm_graph_begin_commands_if_needed();
        return;
    }
    float *hc_row = xmalloc((size_t)hc * E * sizeof(hc_row[0]));
    if (qwen4_read_stream_f32(g->R, (uint64_t)(T - 1u) * hc * E, hc_row, (uint64_t)hc * E) != 0) {
        float *mean = xmalloc((size_t)E * sizeof(mean[0]));
        for (uint32_t i = 0; i < E; i++) {
            float s = 0.0f;
            for (uint32_t h = 0; h < hc; h++) s += hc_row[(uint64_t)h * E + i];
            mean[i] = s / (float)hc;
        }
        char path[1024];
        snprintf(path, sizeof(path), "%s_ffn_out-%u_pos0.bin", prefix, il);
        if (write_f32_binary_file(path, mean, E)) {
            fprintf(stderr, "ds4: dumped ffn_out layer %u last-token HC-mean to %s\n", il, path);
        }
        free(mean);
    }
    free(hc_row);
    (void)glm_graph_begin_commands_if_needed();
}

static void qwen4_graph_dump_last_attn(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    const char *prefix = metal_graph_debug_prefix_for("attn_out", il, 0);
    if (!g || !g->blk || T == 0 || !prefix) return;
    if (ds4_gpu_synchronize() == 0) return;
    float *row = xmalloc((size_t)DS4_N_EMBD * sizeof(row[0]));
    const uint64_t off = (uint64_t)(T - 1u) * DS4_N_EMBD * sizeof(float);
    if (ds4_gpu_tensor_read(g->blk, off, row, (uint64_t)DS4_N_EMBD * sizeof(float)) != 0) {
        char path[1024];
        snprintf(path, sizeof(path), "%s_attn_out-%u_pos0.bin", prefix, il);
        if (write_f32_binary_file(path, row, DS4_N_EMBD)) {
            fprintf(stderr, "ds4: dumped attn_out layer %u last-token to %s\n", il, path);
        }
    }
    free(row);
    (void)glm_graph_begin_commands_if_needed();
}

static void qwen4_graph_reset_impl(ds4_qwen4_gpu_graph *g, bool keep_prefill_snaps) {
    (void)ds4_gpu_synchronize();
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (g->layer_lin_state[il]) ds4_gpu_tensor_fill_f32(g->layer_lin_state[il], 0.0f, v_dim * DS4_N_LIN_HEAD_DIM);
        if (g->layer_lin_hist[il]) ds4_gpu_tensor_fill_f32(g->layer_lin_hist[il], 0.0f, (uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim);
    }
    ds4_gpu_tensor_fill_f32(g->ple_hist, 0.0f, (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC);
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) g->ple_prev[i] = DS4_PLE_EOS_ID;
    g->prefetched_ngrams = NULL;
    g->prefetched_ngram_tokens = 0;
    g->decode_fusions = false;
    g->pos = 0;
    g->mtp_pos = 0;
    g->mtp_last_rows = 0;
    g->mtp_prime_last_valid = false;
    g->mtp_prefix_unverified = false;
    g->mtp_tp_restore_pending = false;
    g->mtp_tp_workers_unverified = false;
    memset(g->mtp_rewind_pos, 0, sizeof(g->mtp_rewind_pos));
    g->mrope_delta = 0;
    g->snap_valid = false;
    g->snap2_valid = false;
    g->snap3_valid = false;
    g->snap0_valid = false;
    g->snap_logits_valid = false;
    g->snap_logit_rows = 0;
    g->snap_after_first = false;
    g->snap_after_second = false;
    g->snap_after_third = false;
    if (!keep_prefill_snaps) {
        g->prefill_snap_prompt_len = 0;
        g->prefill_snap_count = 0;
        for (uint32_t i = 0; i < DS4_QWEN4_PREFILL_SNAP_RING_MAX; i++)
            g->prefill_snaps[i].valid = false;
    }
}

static void qwen4_graph_reset(ds4_qwen4_gpu_graph *g) {
    qwen4_graph_reset_impl(g, false);
}

static void qwen4_graph_reset_keep_prefill_snaps(ds4_qwen4_gpu_graph *g) {
    qwen4_graph_reset_impl(g, true);
}

static bool qwen4_window_rows(uint32_t n_tok) {
#if defined(__APPLE__)
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
    return exact_cap > 4u && n_tok <= exact_cap;
#else
    (void)n_tok;
    return false;
#endif
}

static bool qwen4_f16_rows_dense(const ds4_tensor *w, uint32_t n_tok, uint64_t out_dim) {
#if defined(__APPLE__)
    return getenv("DS4_QWEN4_DENSE_MM_LEGACY") == NULL && !qwen4_window_rows(n_tok) &&
           n_tok > 3u && n_tok <= 64u && w->type == DS4_TENSOR_F16 && (out_dim <= 512u || n_tok > 8u) &&
           (w->dim[0] % 32u) == 0;
#else
    (void)w; (void)n_tok; (void)out_dim;
    return true;
#endif
}

static bool qwen4_gemv_rows(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                            const ds4_gpu_tensor *x, uint32_t n_tok, uint64_t rows) {
    const uint64_t in_dim = w->dim[0], full_dim = w->ndim >= 2 ? w->dim[1] : 1u;
    const uint64_t out_dim = rows && rows < full_dim ? rows : full_dim;
    int rc = 0;
#if defined(__APPLE__)
    if (n_tok == 1u && out_dim == full_dim && ds4_gpu_narrow_has(m->map, w->abs_offset))
        return ds4_gpu_matmul_narrow_tensor(out, m->map, w->abs_offset, in_dim, out_dim, x) != 0;
    static int rows16 = -1;
    if (rows16 < 0) { const char *e = getenv("DS4_QWEN4_ROUTER_ROWS16"); rows16 = !(e && strcmp(e, "0") == 0); }
    if (rows16 && n_tok >= 2u && n_tok <= 16u && out_dim == full_dim && ds4_gpu_narrow_has(m->map, w->abs_offset)) {
        if (n_tok <= 8u && ds4_gpu_matmul_narrow_rows_tensor(out, m->map, w->abs_offset, in_dim, out_dim, x, n_tok))
            return true;
        if (n_tok > 8u) {
            bool ok = true;
            for (uint32_t r = 0; ok && r < n_tok; r += 8u) {
                const uint32_t n = n_tok - r < 8u ? n_tok - r : 8u;
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)r * in_dim * sizeof(float),
                                                         (uint64_t)n * in_dim * sizeof(float));
                ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out, (uint64_t)r * out_dim * sizeof(float),
                                                         (uint64_t)n * out_dim * sizeof(float));
                ok = xv && ov && (n == 1u
                    ? ds4_gpu_matmul_narrow_tensor(ov, m->map, w->abs_offset, in_dim, out_dim, xv)
                    : ds4_gpu_matmul_narrow_rows_tensor(ov, m->map, w->abs_offset, in_dim, out_dim, xv, n));
                ds4_gpu_tensor_free(ov);
                ds4_gpu_tensor_free(xv);
            }
            if (ok) return true;
        }
    }
#endif
#if !defined(__APPLE__)
    if (in_dim <= UINT32_MAX && out_dim <= UINT32_MAX)
        rc = ds4_gpu_qwen4_dense_mm_tensor(out, x, m->map, m->size, w->abs_offset,
                                           w->type, n_tok, (uint32_t)in_dim, (uint32_t)out_dim);
#else

    const bool legacy = getenv("DS4_QWEN4_DENSE_MM_LEGACY") != NULL;
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
    const bool window_rows = qwen4_window_rows(n_tok);
    if (!legacy && n_tok >= 2u && exact_cap >= 2u && n_tok <= exact_cap && out_dim == full_dim &&
        (w->type == DS4_TENSOR_F32 || w->type == DS4_TENSOR_F16)) {
        const uint32_t exact_step = exact_cap < 8u ? exact_cap : 8u;
        for (uint32_t r = 0; r < n_tok; r += exact_step) {
            const uint32_t n = n_tok - r < exact_step ? n_tok - r : exact_step;
            ds4_gpu_tensor *xr = r == 0 && n == n_tok ? (ds4_gpu_tensor *)x
                : ds4_gpu_tensor_view(x, (uint64_t)r * in_dim * sizeof(float), (uint64_t)n * in_dim * sizeof(float));
            ds4_gpu_tensor *orr = r == 0 && n == n_tok ? out
                : ds4_gpu_tensor_view(out, (uint64_t)r * out_dim * sizeof(float), (uint64_t)n * out_dim * sizeof(float));
            bool chunk_ok = xr && orr;
            if (chunk_ok && n >= 2u && w->type == DS4_TENSOR_F32 &&
                ds4_gpu_matmul_f32_rows_exact_tensor(orr, m->map, m->size, w->abs_offset, in_dim, out_dim, xr, n)) {
                chunk_ok = true;
            } else if (chunk_ok && n >= 2u && w->type == DS4_TENSOR_F16 &&
                       ds4_gpu_matmul_f16_rows_exact_tensor(orr, (uint32_t)out_dim, m->map, m->size, w->abs_offset,
                                                            in_dim, out_dim, xr, n)) {
                chunk_ok = true;
            } else if (chunk_ok) {
                for (uint32_t t = 0; chunk_ok && t < n; t++) {
                    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xr, (uint64_t)t * in_dim * sizeof(float),
                                                             in_dim * sizeof(float));
                    ds4_gpu_tensor *ov = ds4_gpu_tensor_view(orr, (uint64_t)t * out_dim * sizeof(float),
                                                             out_dim * sizeof(float));
                    chunk_ok = xv && ov && (w->type == DS4_TENSOR_F32
                                            ? ds4_gpu_matmul_f32_tensor(ov, m->map, m->size, w->abs_offset, in_dim,
                                                                        out_dim, xv, 1)
                                            : ds4_gpu_matmul_f16_tensor(ov, m->map, m->size, w->abs_offset, in_dim,
                                                                        out_dim, xv, 1));
                    ds4_gpu_tensor_free(ov);
                    ds4_gpu_tensor_free(xv);
                }
            }
            if (orr && orr != out) ds4_gpu_tensor_free(orr);
            if (xr && xr != x) ds4_gpu_tensor_free(xr);
            if (!chunk_ok) return false;
        }
        return true;
    }
    const bool f16_batch = qwen4_f16_rows_dense(w, n_tok, out_dim);
    static int f32_core = -1;
    if (f32_core < 0) { const char *e = getenv("DS4_QWEN4_F32_CORE"); f32_core = !(e && strcmp(e, "0") == 0); }
    if (!legacy && f32_core && w->type == DS4_TENSOR_F32 && n_tok > 32u) {
        const uint64_t done = ds4_gpu_matmul_f32_rows_core_tensor(out, m->map, m->size, w->abs_offset,
                                                                  in_dim, out_dim, x, n_tok);
        if (done == n_tok) return true;
        if (done) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, done * in_dim * sizeof(float),
                                                     (n_tok - done) * in_dim * sizeof(float));
            ds4_gpu_tensor *orr = ds4_gpu_tensor_view(out, done * out_dim * sizeof(float),
                                                      (n_tok - done) * out_dim * sizeof(float));
            rc = xr && orr && ds4_gpu_qwen4_dense_mm_tensor(orr, xr, m->map, m->size, w->abs_offset, w->type,
                                                            (uint32_t)(n_tok - done), (uint32_t)in_dim,
                                                            (uint32_t)out_dim);
            ds4_gpu_tensor_free(orr);
            ds4_gpu_tensor_free(xr);
            if (rc) return true;
        }
    }
    if (((n_tok > 8u && w->type == DS4_TENSOR_F32) || f16_batch) &&
        (in_dim % 32) == 0) {
        rc = ds4_gpu_qwen4_dense_mm_tensor(out, x, m->map, m->size, w->abs_offset, w->type, n_tok,
                                           (uint32_t)in_dim, (uint32_t)out_dim);
        if (rc) return true;
    }
    const bool fast_q8_nax = g_qwen4_fast_batch_moe && exact_cap == 0u && !g_qwen4_batch_q8_exact &&
        (ds4_gpu_kernel_class() & DS4_GPU_CLASS_TENSOR_UNITS) != 0u;
    if (!legacy && !window_rows && !(fast_q8_nax && n_tok >= 8u) &&
        w->type == DS4_TENSOR_Q8_0 && n_tok >= 5u && n_tok <= 32u &&
        (in_dim % 32) == 0 && (out_dim % 32) == 0 && getenv("DS4_QWEN4_NO_BATCH_MM") == NULL &&
        ds4_gpu_tensor_bytes(x) >= 32u * in_dim * sizeof(float) &&
        ds4_gpu_tensor_bytes(out) >= 32u * out_dim * sizeof(float)) {
        const uint32_t first = n_tok <= 8u ? 8u : 16u;
        rc = ds4_gpu_qwen4_batch_mm_q8_tensor(out, x, m->map, m->size, w->abs_offset, first,
                                              (uint32_t)in_dim, (uint32_t)out_dim);
        if (rc && n_tok > 16u) {
            ds4_gpu_tensor *x2 = ds4_gpu_tensor_view(x, 16u * in_dim * sizeof(float), 16u * in_dim * sizeof(float));
            ds4_gpu_tensor *o2 = ds4_gpu_tensor_view(out, 16u * out_dim * sizeof(float), 16u * out_dim * sizeof(float));
            rc = x2 && o2 && ds4_gpu_qwen4_batch_mm_q8_tensor(o2, x2, m->map, m->size, w->abs_offset, 16u,
                                                              (uint32_t)in_dim, (uint32_t)out_dim);
            ds4_gpu_tensor_free(o2);
            ds4_gpu_tensor_free(x2);
        }
        if (rc) return true;
    }
    switch (w->type) {
    case DS4_TENSOR_Q8_0:
#ifdef DS4_HAS_QWEN4_METAL
        if (n_tok > 1u && window_rows && g_qwen4_batch_q8_exact) {
            rc = ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(out, m->map, m->size, w->abs_offset,
                                                             in_dim, out_dim, x, n_tok);
            break;
        }
        if (!fast_q8_nax && n_tok > 8u && n_tok <= 16u) {
            rc = ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, w->abs_offset,
                                                       in_dim, out_dim, x, n_tok);
            break;
        }
#endif
        rc = ds4_gpu_qwen4_matmul_q8_0_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, n_tok);
        break;
    case DS4_TENSOR_F16:  rc = ds4_gpu_matmul_f16_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, n_tok); break;
    case DS4_TENSOR_F32:  rc = ds4_gpu_matmul_f32_tensor(out, m->map, m->size, w->abs_offset, in_dim, out_dim, x, n_tok); break;
    case DS4_TENSOR_Q4_0:
    case DS4_TENSOR_Q4_K:
    case DS4_TENSOR_Q5_K:
    case DS4_TENSOR_Q6_K: rc = ds4_gpu_matmul_quant_tensor(out, m->map, m->size, w->abs_offset, w->type, in_dim, out_dim, x, n_tok); break;
    case DS4_TENSOR_BF16: {
        ds4_gpu_tensor *outs[1] = { out };
        const uint64_t offs[1] = { w->abs_offset };
        const uint32_t types[1] = { w->type };
        const uint32_t rows[1] = { (uint32_t)out_dim };
        rc = ds4_gpu_qwen4_multi_gemv_tensor(x, n_tok, (uint32_t)in_dim, 1, outs, m->map, m->size, offs, types, rows);
        break;
    }
    default: break;
    }
#endif
    if (!rc) {
        fprintf(stderr, "ds4: Qwen3.8 matmul failed for %.*s (type %u, %" PRIu64 "x%" PRIu64 ", %u tokens)\n",
                (int)w->name.len, w->name.ptr, w->type, in_dim, out_dim, n_tok);
    }
    return rc != 0;
}

static bool qwen4_gemv(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                       const ds4_gpu_tensor *x, uint32_t n_tok) {
    return qwen4_gemv_rows(out, m, w, x, n_tok, 0u);
}

#if defined(__APPLE__)
static uint32_t qwen4_hc_down_nr0_for(uint32_t T) {
    const char *e = getenv("DS4_METAL_QWEN4_HC_DOWN_NR0");
    int def_nr0 = 2;
#ifdef DS4_HAS_QWEN4_METAL
    if (ds4_gpu_qwen4_hc_down_prefer_nr4(T)) def_nr0 = 4;
#else
    (void)T;
#endif
    const int nr0 = getenv("DS4_QWEN4_DENSE_MM_LEGACY") != NULL || (e && strcmp(e, "1") == 0) ? 0 :
                    e && strcmp(e, "2") == 0 ? 2 :
                    e && strcmp(e, "4") == 0 ? 4 : def_nr0;
    static bool said;
    if (!said && nr0) {
        said = true;
        fprintf(stderr, "ds4: Qwen3.8 HC down projections at %u to 8 rows read the weight once with %d "
                        "outputs a threadgroup, each output's sum as the one-row kernel's "
                        "(DS4_METAL_QWEN4_HC_DOWN_NR0=1 takes the rows kernel's own grouping)\n",
                        nr0 == 4 ? 1u : 3u, nr0);
    }
    return (uint32_t)nr0;
}
#endif

static bool qwen4_hc_down(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                          const ds4_gpu_tensor *x, uint32_t T) {
#if defined(__APPLE__)
    if (T >= 1u && T <= 8u && w->type == DS4_TENSOR_F16 && w->ndim >= 2) {
        const uint32_t nr0 = qwen4_hc_down_nr0_for(T), exact_cap = ds4_gpu_verify_rows_exact();
#ifdef DS4_HAS_QWEN4_METAL
        if (nr0 == 4u && !ds4_gpu_narrow_has(m->map, w->abs_offset) &&
            ds4_gpu_qwen4_hc_down_f16_tensor(out, (uint32_t)w->dim[1], m->map, m->size, w->abs_offset,
                                             w->dim[0], w->dim[1], x, T))
            return true;
#endif
        if (T >= 3u && nr0 && T <= exact_cap && !ds4_gpu_narrow_has(m->map, w->abs_offset) &&
            ds4_gpu_matmul_f16_rows_exact_nr0_tensor(out, (uint32_t)w->dim[1], m->map, m->size, w->abs_offset,
                                                     w->dim[0], w->dim[1], x, T, nr0))
            return true;
    }
#endif
    return qwen4_gemv(out, m, w, x, T);
}

static pthread_mutex_t qwen4_draft_init_lock = PTHREAD_MUTEX_INITIALIZER;

static const ds4_draft_head *qwen4_mtp_draft_head(ds4_engine *e) {
    if (!e) return NULL;
    ds4_qwen4_draft *draft = &e->qwen4_draft;
    if (!atomic_load_explicit(&draft->gathered_ready, memory_order_acquire)) {
        pthread_mutex_lock(&qwen4_draft_init_lock);
        if (!atomic_load_explicit(&draft->gathered_ready, memory_order_relaxed)) {
            ds4_draft_head_load(&draft->gathered, &e->model, e->weights.output, &e->vocab,
                                getenv("DS4_QWEN4_MTP_DRAFT_VOCAB"), "Qwen3.8 MTP", qwen4_gpu_has_room);
            atomic_store_explicit(&draft->gathered_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&qwen4_draft_init_lock);
    }
    return draft->gathered.rows ? &draft->gathered : NULL;
}

static bool qwen4_graph_fused(const ds4_qwen4_gpu_graph *g, uint32_t T) {
    static int no_fuse = -1;
    if (no_fuse < 0) no_fuse = getenv("DS4_QWEN4_NO_FUSE") != NULL;
    if (no_fuse || T <= 2u) return T <= 2u && !no_fuse;
    return T <= g->verify_rows_exact;
}

enum {
    QWEN4_FUSE_ATTN_Q, QWEN4_FUSE_ATTN_ROWS, QWEN4_FUSE_MTP_ROWS, QWEN4_FUSE_FRONT_WINDOW, QWEN4_FUSE_ATTN_WINDOW,
    QWEN4_FUSE_PAIR_ROWS8, QWEN4_FUSE_ATTN_Q_ROWS8, QWEN4_FUSE_COUNT
};

static bool qwen4_fuse_on(unsigned which) {
    static const char *const switches[QWEN4_FUSE_COUNT] = {
        "DS4_QWEN4_ATTN_Q_JOIN", "DS4_QWEN4_ATTN_ROWS4", "DS4_QWEN4_MTP_STAGE_ROWS", "DS4_QWEN4_GDN_FRONT_WINDOW",
        "DS4_QWEN4_ATTN_ROWS8", "DS4_QWEN4_Q8_PAIR_ROWS8", "DS4_QWEN4_Q8_PAIR_ROWS8",
    };
    static const bool m5_default[QWEN4_FUSE_COUNT] = {
        [QWEN4_FUSE_PAIR_ROWS8] = true, [QWEN4_FUSE_ATTN_Q_ROWS8] = true,
    };
    static int on[QWEN4_FUSE_COUNT];
    if (!on[which]) {
        const char *e = getenv(switches[which]);
        on[which] = e && e[0] ? (strcmp(e, "0") == 0 ? -1 : 1)
                              : (!m5_default[which] || ds4_gpu_device_is_m5_apple_silicon() ? 1 : -1);
    }
    return on[which] > 0;
}

static bool qwen4_fuse_rows8(unsigned which, uint32_t T) {
    return T >= 5u && T <= 8u && qwen4_window_rows(T) && qwen4_fuse_on(which);
}

static void qwen4_fuse_say(unsigned which, uint32_t rows) {
    static const char *const paths[QWEN4_FUSE_COUNT] = {
        "attention projections run q in the k, v and indexer dispatch",
        "verify attention runs its rows as one block on the one-row kernels",
        "MTP drafter stages and combines its rows in one dispatch each",
        "delta-net front convolves a window's rows a channel at a time and gates and normalizes every row at once",
        "verify attention runs a window's five to eight rows as one block on the one-row kernels",
        "delta-net qkv and gate run a window's five to eight rows as one Q8_0 dispatch",
        "attention projections run q in the k, v and indexer dispatch at a window's five to eight rows",
    };
    static bool said[QWEN4_FUSE_COUNT];
    if (said[which]) return;
    said[which] = true;
    fprintf(stderr, "ds4: Qwen3.8 %s (first at %u row%s)\n", paths[which], rows, rows == 1u ? "" : "s");
}

static bool qwen4_down_reduce_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_DOWN_REDUCE"); on = !e || strcmp(e, "0") != 0; }
    return on != 0;
}

static bool qwen4_down_reduce_rows_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_QWEN4_DOWN_REDUCE_ROWS", true);
    return on != 0;
}

#ifdef DS4_HAS_QWEN4_METAL
static uint32_t qwen4_direct_rows_top(void) {
    static int top = -1;
    if (top < 0) {
        const char *e = getenv("DS4_QWEN4_MOE_DIRECT_ROWS");
        const long v = e && e[0] ? strtol(e, NULL, 10) : 3;
        top = v == 0 ? 0 : v >= 2 && v <= 8 ? (int)v : 3;
    }
    return (uint32_t)top;
}

static uint32_t qwen4_direct_rows_nr(void) {
    static int nr = -1;
    if (nr < 0) { const char *e = getenv("DS4_QWEN4_MOE_DIRECT_ROWS_NR"); nr = e && strcmp(e, "2") == 0 ? 2 : 1; }
    return (uint32_t)nr;
}
#endif

static void qwen4_rows_say(bool *said, uint32_t rows, const char *path) {
    if (*said) return;
    *said = true;
    fprintf(stderr, "ds4: Qwen3.8 rows: %s (first at %u rows)\n", path, rows);
}

static uint32_t qwen4_gdn_one_stage(const ds4_qwen4_gpu_graph *g, uint32_t T) {
    static int stage = -1;
    if (stage < 0) {
        const char *e = getenv("DS4_QWEN4_GDN_ONE");
        stage = e && strcmp(e, "0") == 0 ? 0 : e && strcmp(e, "1") == 0 ? 1 : 2;
    }
    return stage && T == 1u && g->tp_world < 2u && !g->win_rows && !g->snap_after_first && !g->snap_after_second &&
           !g->snap_after_third && qwen4_graph_fused(g, T) ? (uint32_t)stage : 0u;
}

static void qwen4_one_row_say(bool *said, const char *path) {
    if (*said) return;
    *said = true;
    fprintf(stderr, "ds4: Qwen3.8 one-row %s\n", path);
}

static uint32_t qwen4_mtp_draft_rows(void) {
    const char *env = getenv("DS4_QWEN4_MTP_DRAFT_ROWS");
    const long long v = env && env[0] ? strtoll(env, NULL, 10) : 0;
    return v > 0 && v < (long long)DS4_N_VOCAB ? (uint32_t)v : DS4_N_VOCAB;
}

static ds4_gpu_tensor *qwen4_mtp_draft_head_q4(ds4_engine *e) {
    if (!e || getenv("DS4_QWEN4_MTP_Q8_DRAFT_HEAD")) return NULL;
    ds4_qwen4_draft *draft = &e->qwen4_draft;
    if (!atomic_load_explicit(&draft->full_q4_ready, memory_order_acquire)) {
        pthread_mutex_lock(&qwen4_draft_init_lock);
        if (!atomic_load_explicit(&draft->full_q4_ready, memory_order_relaxed)) {
            const ds4_tensor *w = e->weights.output;
            if (w && w->type == DS4_TENSOR_Q8_0 && w->ndim >= 2u && w->dim[0] % 32u == 0 &&
                qwen4_gpu_has_room(w->dim[1] * (w->dim[0] / 32u) * 36u))
                draft->full_q4 = ds4_draft_head_q4(&e->model, w, "Qwen3.8 MTP");
            atomic_store_explicit(&draft->full_q4_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&qwen4_draft_init_lock);
    }
    return draft->full_q4;
}

enum qwen4_draft_kind {
    QWEN4_DRAFT_HOST,
    QWEN4_DRAFT_MAPPED,
    QWEN4_DRAFT_FULL_Q4,
    QWEN4_DRAFT_GATHERED_Q8,
    QWEN4_DRAFT_GATHERED_Q4,
};

typedef struct {
    uint64_t ids_hash;
    uint32_t chain, type, embd, vocab, kind, rows;
} qwen4_tp_draft_signature;

static bool qwen4_mtp_gpu_argmax_on(void) {
    const char *env = getenv("DS4_QWEN4_MTP_GPU_ARGMAX");
    return !env || strcmp(env, "0") != 0;
}

static bool qwen4_mtp_draft_choice(const ds4_qwen4_gpu_graph *g, const ds4_tensor *w,
                                  bool chain, ds4_qwen4_draft_choice *choice) {
    ds4_engine *e = g->draft_engine;
    ds4_engine_tp_state *tp = g->tp_world > 1u ? &e->tp : NULL;
    ds4_qwen4_draft_choice *saved = tp ? &tp->qwen4_draft_heads[chain] : NULL;
    if (saved && saved->rows) {
        *choice = *saved;
        return true;
    }
    if (tp && !ds4_gpu_wait_committed()) {
        if (tp->ctx) ds4_tp_mark_failed(tp->ctx);
        return false;
    }
    const bool gpu_argmax = chain || qwen4_mtp_gpu_argmax_on();
    const ds4_draft_head *gathered = gpu_argmax && (!chain || ds4_draft_vocab_spec())
        ? qwen4_mtp_draft_head(e) : NULL;
    *choice = (ds4_qwen4_draft_choice){
        !gpu_argmax ? QWEN4_DRAFT_HOST :
        gathered ? (gathered->q4 ? QWEN4_DRAFT_GATHERED_Q4 : QWEN4_DRAFT_GATHERED_Q8) :
        qwen4_mtp_draft_head_q4(e) ? QWEN4_DRAFT_FULL_Q4 : QWEN4_DRAFT_MAPPED,
        gathered ? gathered->n_rows : gpu_argmax ? qwen4_mtp_draft_rows() : DS4_N_VOCAB,
    };
    if (!tp) return true;

    if (gathered && !tp->qwen4_draft_ids_hash) {
        uint64_t hash = UINT64_C(0xcbf29ce484222325);
        for (uint32_t i = 0; i < gathered->n_rows; i++)
            hash = (hash ^ (uint32_t)gathered->ids[i]) * UINT64_C(0x100000001b3);
        tp->qwen4_draft_ids_hash = hash;
    }
    const qwen4_tp_draft_signature local = {
        .ids_hash = gathered ? tp->qwen4_draft_ids_hash : 0u,
        .chain = chain, .type = w->type, .embd = (uint32_t)w->dim[0], .vocab = (uint32_t)w->dim[1],
        .kind = choice->kind, .rows = choice->rows,
    };
    qwen4_tp_draft_signature peers[DS4_TP_SHARE_SLOTS] = {0};
    uint32_t gpu_ok = gpu_argmax;
    bool ok = tp->ctx && ds4_tp_agree_min_u32_carry(tp->ctx, &gpu_ok, &local, peers, sizeof(local));
    bool same = true;
    for (uint32_t r = 0; ok && r < g->tp_world; r++) {
        const qwen4_tp_draft_signature *p = &peers[r];
        ok = p->chain == local.chain && p->type == local.type && p->embd == local.embd && p->vocab == local.vocab;
        same = same && p->kind == local.kind && p->rows == local.rows && p->ids_hash == local.ids_hash;
    }
    if (!ok) {
        if (tp->ctx) ds4_tp_mark_failed(tp->ctx);
        fprintf(stderr, "ds4: Qwen3.8 TP could not agree on the draft output head\n");
        return false;
    }
    if (!same) {
        *choice = (ds4_qwen4_draft_choice){ gpu_ok ? QWEN4_DRAFT_MAPPED : QWEN4_DRAFT_HOST, DS4_N_VOCAB };
        if (g->tp_rank == 0u)
            fprintf(stderr, "ds4: Qwen3.8 TP %s draft heads differ; all ranks will score the mapped vocabulary\n",
                    chain ? "chained" : "first");
    }
    *saved = *choice;
    return true;
}

static const ds4_draft_head *qwen4_mtp_chosen_subset(const ds4_qwen4_gpu_graph *g, ds4_qwen4_draft_choice choice) {
    return choice.kind == QWEN4_DRAFT_GATHERED_Q8 || choice.kind == QWEN4_DRAFT_GATHERED_Q4
        ? &g->draft_engine->qwen4_draft.gathered : NULL;
}

static ds4_gpu_tensor *qwen4_mtp_chosen_q4(const ds4_qwen4_gpu_graph *g, ds4_qwen4_draft_choice choice) {
    return choice.kind == QWEN4_DRAFT_FULL_Q4 ? g->draft_engine->qwen4_draft.full_q4 : NULL;
}

static int qwen4_idx_select(ds4_gpu_tensor *sel, const ds4_gpu_tensor *score, const ds4_gpu_tensor *tile_max,
                            uint32_t n_blocks, uint32_t n_tokens, uint32_t top_k) {
    static int no_select = -1;
    if (no_select < 0) no_select = getenv("DS4_QWEN4_NO_IDX_SELECT") != NULL;
    return no_select ? ds4_gpu_indexer_topk_tensor(sel, score, n_blocks, n_tokens, top_k)
                     : ds4_gpu_core_indexer_topk_radix_tensor(sel, score, tile_max, n_blocks, n_tokens, top_k);
}

static void qwen4_mixed_bracket(const ds4_qwen4_gpu_graph *g, uint32_t T) {
    if (g->mixed_h_rows == T && T != 0u && g->mixed_h_for == g->mixed &&
        ds4_gpu_core_mm_rows_have_half(g->mixed, g->mixed_h, (uint64_t)T * DS4_N_EMBD))
        return;
    ds4_gpu_core_mm_same_input(1);
}

static bool qwen4_hc_gate_rows(uint32_t T, uint32_t weight_type) {
    const char *quad_env = getenv("DS4_QWEN4_HC_QUAD");
    return ((T == 3u || T == 4u) && weight_type == DS4_TENSOR_F16 &&
            (quad_env ? strcmp(quad_env, "0") != 0 : ds4_gpu_device_is_m5_apple_silicon())) ||
           ds4_gpu_qwen4_hc_mix_rows_takes(T, weight_type, DS4_N_HC_LOWRANK);
}

static bool qwen4_graph_hc_mix(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                               const ds4_tensor *norm, const ds4_tensor *down,
                               const ds4_tensor *up, const ds4_tensor *inject, uint32_t T) {
    const bool halves = T > 8u && (g->tp_world <= 1u || g->tp_rows_home_chunk) && g->xn_h && g->mixed_h;
    g->mixed_h_rows = 0;
    g->mixed_h_for = NULL;
    static int xn_half = -1;
    if (xn_half < 0) { const char *e = getenv("DS4_QWEN4_HC_XN_HALF"); xn_half = !(e && strcmp(e, "0") == 0); }
    const bool xn_half_only = halves && xn_half && down->type == DS4_TENSOR_F16;
    const bool down_reads_half = xn_half_only && !qwen4_f16_rows_dense(down, T, down->dim[1]);
    ds4_gpu_qwen4_hc_norm_half_rows(down_reads_half ? (uint32_t)ds4_gpu_matmul_half_rows(T) : 0u);
    bool ok = ds4_gpu_qwen4_hc_norm_tensor(g->xn, g->inj, g->R, m->map, m->size, norm->abs_offset,
                                           inject ? inject->abs_offset : 0, inject ? inject->type : DS4_TENSOR_F32,
                                           T, DS4_N_EMBD, DS4_N_HC, inject ? DS4_N_HC : 0u, DS4_RMS_EPS,
                                           halves ? g->xn_h : NULL);
    ds4_gpu_qwen4_hc_norm_half_rows(0u);
    if (ok && halves)
        ok = ds4_gpu_core_mm_rows_have_half(g->xn, g->xn_h, (uint64_t)T * DS4_N_EMBD * DS4_N_HC) != 0;
    ok = ok && qwen4_hc_down(g->lo, m, down, g->xn, T);
    if (halves) ds4_gpu_core_mm_same_input(0);
    if (T > 8u) {
        ok = ok && ds4_gpu_qwen4_hc_lo_act_tensor(g->hc_lo_act, g->lo, T, DS4_N_HC, DS4_N_HC_LOWRANK) &&
             qwen4_gemv(g->hc_u, m, up, g->hc_lo_act, T) &&
             (xn_half_only
                  ? ds4_gpu_qwen4_hc_mix_rows_half_tensor(g->mixed, g->hc_u, g->xn_h, T, DS4_N_EMBD, DS4_N_HC,
                                                          g->mixed_h)
                  : ds4_gpu_qwen4_hc_mix_rows_tensor(g->mixed, g->hc_u, g->xn, T, DS4_N_EMBD, DS4_N_HC,
                                                     halves ? g->mixed_h : NULL));
        if (ok && halves) {
            g->mixed_h_rows = T;
            g->mixed_h_for = g->mixed;
        }
        return ok;
    }
    const bool rows_kernel = qwen4_hc_gate_rows(T, up->type);
    if (T >= 3u && T <= g->verify_rows_exact && !rows_kernel) {
        if (!ok) return false;
        const uint64_t dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
        for (uint32_t sub0 = 0; sub0 < T; sub0 += 2u) {
            const uint32_t subT = T - sub0 > 2u ? 2u : T - sub0;
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(g->xn, (uint64_t)sub0 * dim * sizeof(float),
                                                     (uint64_t)subT * dim * sizeof(float));
            ds4_gpu_tensor *lv = ds4_gpu_tensor_view(g->lo,
                    (uint64_t)sub0 * DS4_N_HC_LOWRANK * sizeof(float),
                    (uint64_t)subT * DS4_N_HC_LOWRANK * sizeof(float));
            ds4_gpu_tensor *mv = ds4_gpu_tensor_view(g->mixed,
                    (uint64_t)sub0 * DS4_N_EMBD * sizeof(float),
                    (uint64_t)subT * DS4_N_EMBD * sizeof(float));
            const bool sub_ok = xv && lv && mv &&
                ds4_gpu_qwen4_hc_gate_mix_tensor(mv, xv, lv, m->map, m->size, up->abs_offset,
                                                 up->type, subT, DS4_N_EMBD, DS4_N_HC,
                                                 DS4_N_HC_LOWRANK);
            ds4_gpu_tensor_free(mv);
            ds4_gpu_tensor_free(lv);
            ds4_gpu_tensor_free(xv);
            if (!sub_ok) return false;
        }
        return true;
    }
    return ok && ds4_gpu_qwen4_hc_gate_mix_tensor(g->mixed, g->xn, g->lo, m->map, m->size, up->abs_offset,
                                                  up->type, T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK);
}

static bool qwen4_graph_out_proj(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w,
                                 const ds4_gpu_tensor *x, uint32_t T) {
#ifdef DS4_HAS_QWEN4_METAL
    if (g->out_combine) {
        return ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(g->blk, g->R, g->inj, m->map, m->size,
                                                           w->abs_offset, w->dim[0], w->dim[1], x, T,
                                                           DS4_N_HC) != 0;
    }
#endif
    return qwen4_gemv(g->blk, m, w, x, T);
}

static bool qwen4_out_half(const ds4_qwen4_gpu_graph *g, const ds4_tensor *w, uint32_t T) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DS4_QWEN4_OUT_HALF");
        on = !(e && strcmp(e, "0") == 0);
    }
    return on && T > 32u && (g->tp_world <= 1u || g->tp_rows_home_chunk) && g->out_h &&
           w->type == DS4_TENSOR_Q8_0;
}

static bool qwen4_graph_gated_out(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  uint32_t T) {
    const bool half = qwen4_out_half(g, l->lin_out, T);
    static bool said;
    if (half && !said) {
        said = true;
        fprintf(stderr, "ds4: Qwen3.8 prefill: the gated norm writes the out projection's half rows "
                        "(DS4_QWEN4_OUT_HALF=0 converts them)\n");
    }
    bool ok = ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset, T,
                                           DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_RMS_EPS,
                                           half ? g->out_h : NULL,
                                           half ? (uint32_t)ds4_gpu_matmul_half_rows(T) : 0u) != 0;
    if (ok && half)
        ok = ds4_gpu_core_mm_rows_have_half(g->lin_o, g->out_h,
                                            (uint64_t)T * DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM) != 0;
    ok = ok && qwen4_graph_out_proj(g, m, l->lin_out, g->lin_o, T);
    if (half) ds4_gpu_core_mm_same_input(0);
    return ok;
}

static bool qwen4_graph_linear_split_conv(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                          const ds4_layer_weights *l, uint32_t il,
                                          ds4_gpu_tensor *qk_part, ds4_gpu_tensor *v_part,
                                          uint32_t r0, uint32_t r1) {
    if (r1 <= r0) return true;
#ifdef DS4_HAS_QWEN4_METAL
    const uint32_t D = DS4_N_LIN_HEAD_DIM, qk = 2u * DS4_N_LIN_K_HEAD * D;
    const uint32_t vloc = g->tp_vheads * D;
    const uint64_t hist_rows = DS4_N_LIN_CONV - 1u;
    const uint64_t v_tap0 = (uint64_t)(qk + g->tp_vh0 * D) * DS4_N_LIN_CONV * sizeof(float);
    ds4_gpu_tensor *hist = g->layer_lin_hist[il];
    ds4_gpu_tensor *hqk = ds4_gpu_tensor_view(hist, 0, hist_rows * qk * sizeof(float));
    ds4_gpu_tensor *hv = ds4_gpu_tensor_view(hist, hist_rows * qk * sizeof(float),
                                             hist_rows * vloc * sizeof(float));
    ds4_gpu_tensor *xqk = ds4_gpu_tensor_view(qk_part, (uint64_t)r0 * qk * sizeof(float),
                                              (uint64_t)(r1 - r0) * qk * sizeof(float));
    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(v_part, (uint64_t)r0 * vloc * sizeof(float),
                                             (uint64_t)(r1 - r0) * vloc * sizeof(float));
    const bool ok = hqk && hv && xqk && xv &&
        ds4_gpu_qwen4_conv_stream_tensor(xqk, hqk, m->map, m->size, l->lin_conv->abs_offset,
                                         r1 - r0, qk, DS4_N_LIN_CONV, true) &&
        ds4_gpu_qwen4_conv_stream_tensor(xv, hv, m->map, m->size, l->lin_conv->abs_offset + v_tap0,
                                         r1 - r0, vloc, DS4_N_LIN_CONV, true);
    ds4_gpu_tensor_free(xv);
    ds4_gpu_tensor_free(xqk);
    ds4_gpu_tensor_free(hv);
    ds4_gpu_tensor_free(hqk);
    return ok;
#else
    (void)g; (void)m; (void)l; (void)il; (void)qk_part; (void)v_part;
    return false;
#endif
}

static bool qwen4_tp_opt_on(void) {
    static int on = -1;
    if (on < 0) on = ds4_env_flag("DS4_QWEN4_TP_OPT", true);
    return on != 0;
}

static uint32_t qwen4_tp_delta_align(void) {
    return qwen4_tp_opt_on() && DS4_N_LIN_HEAD_DIM >= 128u ? 2u : DS4_N_LIN_K_HEAD;
}

static bool qwen4_tp_quant_ok(const ds4_tensor *t, uint32_t align) {
    if (!t) return false;
    if (t->type == DS4_TENSOR_Q8_0) return true;
    return qwen4_tp_opt_on() &&
           (t->type == DS4_TENSOR_Q4_K || t->type == DS4_TENSOR_Q6_K) &&
           (t->dim[0] == 0u || (t->dim[0] % align) == 0u);
}

static ds4_tensor qwen4_tensor_rows(const ds4_tensor *t, uint64_t row0, uint64_t rows);

#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_tp_cols_proj(ds4_gpu_tensor *dst, const ds4_model *m, const ds4_tensor *w,
                               uint64_t k_off, uint64_t k_cnt, const ds4_gpu_tensor *x, uint32_t T) {
    if (w->type == DS4_TENSOR_Q8_0)
        return ds4_gpu_qwen4_matmul_q8_0_cols_tensor(dst, m->map, m->size, w->abs_offset,
                                                     w->dim[0], k_off, k_cnt, w->dim[1], x, T) != 0;
    return ds4_gpu_matmul_quant_kslice_rows_tensor(dst, m->map, m->size, w->abs_offset, w->type,
                                                   w->dim[0], k_off, k_cnt, w->dim[1], x, T) != 0;
}
#endif

static ds4_gpu_tensor *qwen4_graph_tp_attn_out(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    return T == 1u && !ds4_qwen4_layer_is_nextn(il)
        ? g->tp_out[il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_ATTN] : g->blk;
}

static bool qwen4_graph_linear_split(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t il, uint32_t T) {
#ifdef DS4_HAS_QWEN4_METAL
    const uint32_t K = DS4_N_LIN_K_HEAD, D = DS4_N_LIN_HEAD_DIM;
    const uint32_t nv = g->tp_vheads, vh0 = g->tp_vh0;
    const uint32_t qk = 2u * K * D, vloc = nv * D;
    ds4_tensor w_qk = qwen4_tensor_rows(l->lin_qkv, 0u, qk);
    ds4_tensor w_v = qwen4_tensor_rows(l->lin_qkv, (uint64_t)(qk + vh0 * D), vloc);
    ds4_tensor w_z = qwen4_tensor_rows(l->lin_gate, (uint64_t)vh0 * D, vloc);
    ds4_tensor w_a = qwen4_tensor_rows(l->lin_alpha, vh0, nv);
    ds4_tensor w_b = qwen4_tensor_rows(l->lin_beta, vh0, nv);
    ds4_gpu_tensor *qk_part = g->qg, *v_part = g->lin_o;
    const bool bracket_split = qwen4_w10_on();
    if (bracket_split) qwen4_mixed_bracket(g, T);
    bool ok = qwen4_gemv(qk_part, m, &w_qk, g->mixed, T) &&
              qwen4_gemv(v_part, m, &w_v, g->mixed, T) &&
              qwen4_gemv(g->z, m, &w_z, g->mixed, T);
    if (bracket_split) ds4_gpu_core_mm_same_input(0);
    ok = ok && qwen4_gemv(g->ga, m, &w_a, g->mixed, T) &&
               qwen4_gemv(g->gb, m, &w_b, g->mixed, T);
    ds4_gpu_tensor *snaps[3] = {
        g->snap_after_first ? g->snap_lin_hist[il] : NULL,
        g->snap_after_second ? g->snap2_lin_hist[il] : NULL,
        g->snap_after_third ? g->snap3_lin_hist[il] : NULL,
    };
    const uint64_t hist_bytes = (uint64_t)(DS4_N_LIN_CONV - 1u) * (qk + vloc) * sizeof(float);
    uint32_t done = 0;
    for (uint32_t r = 0; ok && r < 3u; r++) {
        if (!snaps[r] || r + 1u > T) continue;
        ok = qwen4_graph_linear_split_conv(g, m, l, il, qk_part, v_part, done, r + 1u) &&
             ds4_gpu_tensor_copy(snaps[r], 0, g->layer_lin_hist[il], 0, hist_bytes) != 0;
        done = r + 1u;
    }
    if (ok) ok = qwen4_graph_linear_split_conv(g, m, l, il, qk_part, v_part, done, T);
    if (ok) ok = ds4_gpu_core_concat_rows_tensor(g->qkv, qk_part, v_part, T, qk, vloc) != 0;
    if (ok) ok = ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size,
                                               l->lin_a->abs_offset + (uint64_t)vh0 * sizeof(float),
                                               l->lin_dt_bias->abs_offset + (uint64_t)vh0 * sizeof(float),
                                               T, K, nv, D);
    if (ok) {
        ds4_gpu_qwen4_set_gdn_vh0(vh0);
        ok = ds4_gpu_qwen4_gdn_scan_tensor(g->lin_o, g->layer_lin_state[il], g->qkv, g->ga, g->gb, T,
                                           K, nv, D,
                                           g->snap_after_first ? g->snap_lin_state[il] : NULL, 0u,
                                           g->snap_after_second ? g->snap2_lin_state[il] : NULL, 1u,
                                           g->snap_after_third ? g->snap3_lin_state[il] : NULL, 2u) != 0;
        ds4_gpu_qwen4_set_gdn_vh0(0u);
    }
    if (ok) ok = ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset,
                                              T, nv, D, DS4_RMS_EPS, NULL, 0u) != 0;
    if (ok) {
        ds4_gpu_tensor *dst = qwen4_graph_tp_attn_out(g, il, T);
        ok = qwen4_tp_cols_proj(dst, m, l->lin_out, (uint64_t)vh0 * D, vloc, g->lin_o, T);
    }
    return ok;
#else
    (void)g; (void)m; (void)l; (void)il; (void)T;
    return false;
#endif
}

static void qwen4_say_mtp_step_pair(void) {
    static bool said;
    if (said) return;
    said = true;
    fprintf(stderr, "ds4: Qwen3.8 one-token steps run the Q8 qkv+gate pair with the MTP head loaded\n");
}

static bool qwen4_graph_gdn_front(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  uint32_t il, uint32_t T, ds4_gpu_tensor *snap1, ds4_gpu_tensor *snap2,
                                  ds4_gpu_tensor *snap3) {
    const bool window = T >= 2u && qwen4_fuse_on(QWEN4_FUSE_FRONT_WINDOW);
    const bool ok = (window ? ds4_gpu_qwen4_gdn_front_window_tensor : ds4_gpu_qwen4_gdn_front_tensor)(
        g->qkv, g->layer_lin_hist[il], g->mixed, g->ga, g->gb, m->map, m->size, l->lin_conv->abs_offset,
        l->lin_alpha->abs_offset, l->lin_beta->abs_offset, l->lin_a->abs_offset, l->lin_dt_bias->abs_offset,
        l->lin_alpha->type, T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV, DS4_N_EMBD,
        snap1, 0u, snap2, 1u, snap3, 2u) != 0;
    if (ok && window) qwen4_fuse_say(QWEN4_FUSE_FRONT_WINDOW, T);
    return ok;
}

static bool qwen4_graph_linear(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                               uint32_t il, uint32_t T) {
    if (g->tp_delta_split) return qwen4_graph_linear_split(g, m, l, il, T);
    const uint32_t conv_dim = DS4_N_LIN_CONV_DIM;
    bool paired = false;
    if (T == 1u && (g->decode_fusions || (!g->mtp_R && ds4_gpu_qwen4_decode_fusions_enabled())) &&
        l->lin_qkv->type == DS4_TENSOR_Q8_0 && l->lin_gate->type == DS4_TENSOR_Q8_0) {
        paired = ds4_gpu_qwen4_q8_pair_tensor(g->qkv, g->z, m->map, m->size,
            l->lin_qkv->abs_offset, l->lin_gate->abs_offset, DS4_N_EMBD,
            l->lin_qkv->dim[1], l->lin_gate->dim[1], g->mixed, T) != 0;
        if (paired && g->mtp_R) qwen4_say_mtp_step_pair();
    }
    static int pair_rows = -1;
    if (pair_rows < 0) { const char *e = getenv("DS4_QWEN4_Q8_PAIR_ROWS"); pair_rows = !(e && strcmp(e, "0") == 0); }
    if (!paired && pair_rows && T >= 2u && (T <= 4u || qwen4_fuse_rows8(QWEN4_FUSE_PAIR_ROWS8, T)) &&
        l->lin_qkv->type == DS4_TENSOR_Q8_0 && l->lin_gate->type == DS4_TENSOR_Q8_0) {
        paired = ds4_gpu_qwen4_q8_pair_tensor(g->qkv, g->z, m->map, m->size,
            l->lin_qkv->abs_offset, l->lin_gate->abs_offset, DS4_N_EMBD,
            l->lin_qkv->dim[1], l->lin_gate->dim[1], g->mixed, T) != 0;
        if (paired && T > 4u) qwen4_fuse_say(QWEN4_FUSE_PAIR_ROWS8, T);
    }
    if (!paired) {
        qwen4_mixed_bracket(g, T);
        const int cg_lin = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok = qwen4_gemv(g->qkv, m, l->lin_qkv, g->mixed, T) &&
                        qwen4_gemv(g->z, m, l->lin_gate, g->mixed, T);
        ds4_gpu_concurrent_group_end(cg_lin);
        ds4_gpu_core_mm_same_input(0);
        if (!ok) return false;
    }
    bool ok = !g->win_rows || qwen4_graph_win_keep_inputs(g, il, T, true);
    if (!ok) return false;
    const uint32_t one = qwen4_gdn_one_stage(g, T);
    const bool joined = one && ds4_gpu_qwen4_gdn_one_tensor(
        g->qkv, g->layer_lin_hist[il], g->mixed, g->ga, g->gb, g->layer_lin_state[il], g->lin_o, g->z, m->map, m->size,
        l->lin_conv->abs_offset, l->lin_alpha->abs_offset, l->lin_beta->abs_offset, l->lin_a->abs_offset,
        l->lin_dt_bias->abs_offset, l->lin_norm->abs_offset, l->lin_alpha->type, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
        DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV, DS4_N_EMBD, DS4_RMS_EPS, one == 2u) != 0;
    if (joined) {
        static bool said[2];
        qwen4_one_row_say(&said[one - 1u], one == 2u
            ? "delta-net layers run the front, the scan and the gated norm in one dispatch a key head (DS4_QWEN4_GDN_ONE=0 for three)"
            : "delta-net layers run the front and the scan in one dispatch a key head (DS4_QWEN4_GDN_ONE=1)");
    } else if (qwen4_graph_fused(g, T)) {
        ok = qwen4_graph_gdn_front(g, m, l, il, T, g->snap_after_first ? g->snap_lin_hist[il] : NULL,
                                   g->snap_after_second ? g->snap2_lin_hist[il] : NULL,
                                   g->snap_after_third ? g->snap3_lin_hist[il] : NULL);
    } else {
        const int cg_ab = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        ok = qwen4_gemv(g->ga, m, l->lin_alpha, g->mixed, T) &&
             qwen4_gemv(g->gb, m, l->lin_beta, g->mixed, T) &&
             ds4_gpu_qwen4_conv_stream_tensor(g->qkv, g->layer_lin_hist[il], m->map, m->size, l->lin_conv->abs_offset,
                                              T, conv_dim, DS4_N_LIN_CONV, true);
        ds4_gpu_concurrent_group_end(cg_ab);
        ok = ok && ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size, l->lin_a->abs_offset,
                                                 l->lin_dt_bias->abs_offset, T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                                                 DS4_N_LIN_HEAD_DIM);
    }
    if (ok && g->win_rows) ok = qwen4_graph_win_keep_inputs(g, il, T, false);
    if (ok && !joined) {
        ok = ds4_gpu_qwen4_gdn_scan_tensor(g->lin_o, g->layer_lin_state[il], g->qkv, g->ga, g->gb, T,
                                           DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM,
                                           g->snap_after_first ? g->snap_lin_state[il] : NULL, 0u,
                                           g->snap_after_second ? g->snap2_lin_state[il] : NULL, 1u,
                                           g->snap_after_third ? g->snap3_lin_state[il] : NULL, 2u) != 0;
    }
    if (joined && one == 2u) return ok && qwen4_graph_out_proj(g, m, l->lin_out, g->lin_o, T);
    return ok && qwen4_graph_gated_out(g, m, l, T);
}

static void qwen4_tp_proportional_split_impl(uint32_t rank, uint32_t world, uint32_t units, uint32_t align,
                                             bool live_follow, uint32_t *first, uint32_t *count) {
    *first = *count = 0u;
    if (world == 0u || rank >= world || align == 0u || (units % align) != 0u) return;
    const uint32_t blocks = units / align;
    if (blocks < world) {
        ds4_tp_dense_split_by_shares(rank, world, units, align, first, count);
        return;
    }
    uint32_t weights[DS4_TP_SHARE_SLOTS] = {0};
    uint64_t total = 0;
    bool valid = world <= DS4_TP_SHARE_SLOTS;
    for (uint32_t r = 0; valid && r < world; r++) {
        uint32_t ef = 0, ec = 0;
        if (!live_follow || !ds4_tp_decode_experts(r, world, &ef, &ec) || ec == 0u)
            qwen4_tp_expert_range(r, world, DS4_N_EXPERT, &ef, &ec);
        if (ec == 0u) ec = 1u;
        weights[r] = ec;
        total += ec;
    }
    if (!valid || total == 0u) {
        ds4_tp_dense_split_by_shares(rank, world, units, align, first, count);
        return;
    }
    uint32_t b_first[DS4_TP_SHARE_SLOTS] = {0}, b_count[DS4_TP_SHARE_SLOTS] = {0};
    uint64_t cum = 0;
    uint32_t prev = 0;
    for (uint32_t r = 0; r < world; r++) {
        cum += weights[r];
        uint32_t end = r + 1u == world ? blocks
            : (uint32_t)((cum * blocks + total / 2u) / total);
        if (end <= prev) end = prev + 1u;
        const uint32_t max_end = blocks - (world - 1u - r);
        if (end > max_end) end = max_end;
        b_first[r] = prev;
        b_count[r] = end - prev;
        prev = end;
    }
    *first = b_first[rank] * align;
    *count = b_count[rank] * align;
}

static void qwen4_tp_proportional_split(uint32_t rank, uint32_t world, uint32_t units, uint32_t align,
                                        uint32_t *first, uint32_t *count) {
    qwen4_tp_proportional_split_impl(rank, world, units, align, true, first, count);
}

static void qwen4_tp_launch_proportional_split(uint32_t rank, uint32_t world, uint32_t units, uint32_t align,
                                               uint32_t *first, uint32_t *count) {
    qwen4_tp_proportional_split_impl(rank, world, units, align, false, first, count);
}

static bool qwen4_tp_attn_split_ok(const ds4_weights *w, uint32_t world) {
    const uint32_t H = DS4_N_HEAD, Hkv = DS4_N_HEAD_KV;
    if (world < 2u || Hkv == 0 || H % Hkv) return false;
    const uint32_t group = H / Hkv;
    if (Hkv >= world) {
        for (uint32_t r = 0; r < world; r++) {
            uint32_t h0 = 0, nh = 0;
            qwen4_tp_launch_proportional_split(r, world, H, group, &h0, &nh);
            if (nh == 0u || (h0 % group) != 0u || (nh % group) != 0u) return false;
        }
    } else {
        if (H % world) return false;
        const uint32_t heads = H / world;
        if (group % heads) return false;
    }
    for (uint32_t il = 0; il + DS4_N_NEXTN_PREDICT < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il)) continue;
        const ds4_layer_weights *l = &w->layer[il];
        if (!l->attn_q || !l->attn_output ||
            !qwen4_tp_quant_ok(l->attn_q, 256u) ||
            !qwen4_tp_quant_ok(l->attn_output, 256u) ||
            (l->attn_output->type != DS4_TENSOR_Q8_0 && (DS4_N_HEAD_DIM % 256u) != 0u))
            return false;
    }
    return true;
}

static uint32_t qwen4_attn_heads(const ds4_qwen4_gpu_graph *g) {
    return g->tp_attn_split ? g->tp_heads : DS4_N_HEAD;
}

static uint32_t qwen4_attn_core_kv(const ds4_qwen4_gpu_graph *g) {
    if (!g->tp_attn_split) return DS4_N_HEAD_KV;
    const uint32_t group = DS4_N_HEAD / DS4_N_HEAD_KV;
    return g->tp_heads >= group ? g->tp_heads / group : 1u;
}

static ds4_tensor qwen4_tensor_rows(const ds4_tensor *t, uint64_t row0, uint64_t rows) {
    ds4_tensor r = *t;
    const uint64_t row_bytes = t->dim[1] ? t->bytes / t->dim[1] : 0u;
    r.abs_offset = t->abs_offset + row0 * row_bytes;
    r.dim[1] = rows;
    r.bytes = rows * row_bytes;
    r.elements = rows * t->dim[0];
    return r;
}

static bool qwen4_graph_attention_core(ds4_qwen4_gpu_graph *g, uint32_t il,
                                       ds4_gpu_tensor *q_rows, ds4_gpu_tensor *gate_rows,
                                       ds4_gpu_tensor *iqn_rows, ds4_gpu_tensor *o_rows,
                                       uint32_t n_blocks_after, uint32_t cpos0, uint32_t cT) {
    const uint32_t ratio = 4u;
    const uint32_t q_dim = qwen4_attn_heads(g) * DS4_N_HEAD_DIM;
    const float scale = 1.0f / sqrtf((float)DS4_N_HEAD_DIM);
    const uint32_t sparse_pos = (g->k_blocks + 1u) * ratio - 1u;
    const uint32_t clast = cpos0 + cT - 1u;
    const bool decode_forms = cT <= 2u || (cT <= DS4_SPEC_WINDOW_CHUNK && cT <= g->verify_rows_exact);
    ds4_gpu_tensor *attn_part = cT <= DS4_SPEC_WINDOW_CHUNK ? g->attn_part : NULL;
    const uint32_t n_dense = clast < sparse_pos ? cT : (sparse_pos > cpos0 ? sparse_pos - cpos0 : 0u);
    if (n_dense > 0 &&
        !ds4_gpu_qwen4_attn_decode_tensor(o_rows, q_rows, gate_rows, g->layer_k_cache[il], g->layer_v_cache[il],
                                          g->sel_tokens, g->n_sel, attn_part, n_dense,
                                          qwen4_attn_heads(g), qwen4_attn_core_kv(g), DS4_N_HEAD_DIM, cpos0, false, g->sel_stride,
                                          scale)) {
        return false;
    }
    if (n_dense >= cT) return true;
    const uint32_t n_sparse = cT - n_dense;
    const uint32_t sp0 = cpos0 + n_dense;
    ds4_gpu_tensor *q = ds4_gpu_tensor_view(q_rows, (uint64_t)n_dense * q_dim * sizeof(float),
                                            (uint64_t)n_sparse * q_dim * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_view(gate_rows, (uint64_t)n_dense * q_dim * sizeof(float),
                                               (uint64_t)n_sparse * q_dim * sizeof(float));
    ds4_gpu_tensor *o = ds4_gpu_tensor_view(o_rows, (uint64_t)n_dense * q_dim * sizeof(float),
                                            (uint64_t)n_sparse * q_dim * sizeof(float));
    ds4_gpu_tensor *iqn = ds4_gpu_tensor_view(iqn_rows,
            (uint64_t)n_dense * DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float),
            (uint64_t)n_sparse * DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float));
    const bool ok = q && gate && o && iqn &&
        ds4_gpu_core_indexer_block_scores_tensor(g->score, n_sparse <= 2u || decode_forms ? g->tile_max : NULL, iqn,
                                                 g->layer_block_key[il], n_sparse, n_blocks_after,
                                                 DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, sp0, ratio) &&
        qwen4_idx_select(g->sel_blocks, g->score, n_sparse <= 2u || decode_forms ? g->tile_max : NULL,
                         n_blocks_after, n_sparse, g->k_blocks) &&
        ds4_gpu_core_expand_block_selection_tensor(g->sel_tokens, g->n_sel, g->sel_blocks, n_sparse, g->k_blocks,
                                                   ratio, sp0, g->sel_stride) &&
        ((g->sel_dump_sp0 = sp0), (g->sel_dump_rows = n_sparse), true) &&
        ds4_gpu_qwen4_attn_decode_tensor(o, q, gate, g->layer_k_cache[il], g->layer_v_cache[il],
                                         g->sel_tokens, g->n_sel, attn_part, n_sparse,
                                         qwen4_attn_heads(g), qwen4_attn_core_kv(g), DS4_N_HEAD_DIM, sp0, true, g->sel_stride,
                                         scale);
    ds4_gpu_tensor_free(iqn);
    ds4_gpu_tensor_free(o);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(q);
    return ok;
}

static bool qwen4_graph_attention_tail(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                       uint32_t il, uint32_t pos0, uint32_t T) {
    const uint32_t ratio = 4u;
    const uint32_t last = pos0 + T - 1u;
    const uint32_t q_dim = qwen4_attn_heads(g) * DS4_N_HEAD_DIM;
    if (!(ds4_gpu_qwen4_attn_prep_tensor(g->q, g->gate, g->layer_k_cache[il], g->layer_v_cache[il], g->iqn,
                                         g->layer_ik_cache[il], g->qg, g->kp, g->vp, g->iq, g->ik, g->pos3,
                                         m->map, m->size, l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                         l->indexer_q_norm->abs_offset, T, qwen4_attn_heads(g), DS4_N_HEAD_KV,
                                         DS4_N_HEAD_DIM, DS4_N_ROT, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                         pos0, g->ctx_cap, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS))) {
        return false;
    }
    const uint32_t first_block = pos0 / ratio;
    const uint32_t n_blocks_after = (last + 1u) / ratio;
    if (n_blocks_after > first_block &&
        !ds4_gpu_qwen4_idx_block_key_tensor(g->layer_block_key[il], g->layer_ik_cache[il], g->pos3, m->map, m->size,
                                            l->indexer_k_norm->abs_offset, first_block,
                                            n_blocks_after - first_block, ratio, DS4_N_INDEXER_HEAD_DIM,
                                            DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) {
        return false;
    }
    const bool exact_rows = T >= 3u && T <= g->verify_rows_exact;
    const unsigned block_fuse = T <= 4u ? QWEN4_FUSE_ATTN_ROWS : QWEN4_FUSE_ATTN_WINDOW;
    const bool one_block = exact_rows && T <= DS4_SPEC_WINDOW_CHUNK && qwen4_fuse_on(block_fuse);
    if (exact_rows && !one_block) {
        for (uint32_t sub0 = 0; sub0 < T; sub0 += 2u) {
            const uint32_t subT = T - sub0 > 2u ? 2u : T - sub0;
            ds4_gpu_tensor *q = sub0 ? ds4_gpu_tensor_view(g->q, (uint64_t)sub0 * q_dim * sizeof(float),
                                                            (uint64_t)subT * q_dim * sizeof(float)) : g->q;
            ds4_gpu_tensor *gate = sub0 ? ds4_gpu_tensor_view(g->gate, (uint64_t)sub0 * q_dim * sizeof(float),
                                                               (uint64_t)subT * q_dim * sizeof(float)) : g->gate;
            ds4_gpu_tensor *o = sub0 ? ds4_gpu_tensor_view(g->attn_o, (uint64_t)sub0 * q_dim * sizeof(float),
                                                           (uint64_t)subT * q_dim * sizeof(float)) : g->attn_o;
            ds4_gpu_tensor *iqn = sub0 ? ds4_gpu_tensor_view(g->iqn,
                    (uint64_t)sub0 * DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float),
                    (uint64_t)subT * DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float)) : g->iqn;
            const uint32_t nba_sub = (pos0 + sub0 + subT) / ratio;
            const bool ok = q && gate && o && iqn &&
                qwen4_graph_attention_core(g, il, q, gate, iqn, o, nba_sub, pos0 + sub0, subT);
            if (sub0) {
                ds4_gpu_tensor_free(iqn);
                ds4_gpu_tensor_free(o);
                ds4_gpu_tensor_free(gate);
                ds4_gpu_tensor_free(q);
            }
            if (!ok) return false;
        }
    } else if (!qwen4_graph_attention_core(g, il, g->q, g->gate, g->iqn, g->attn_o, n_blocks_after, pos0, T)) {
        return false;
    }
    if (one_block) qwen4_fuse_say(block_fuse, T);
    return true;
}

static bool qwen4_graph_attention(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  uint32_t il, uint32_t pos0, uint32_t T) {
    {
        const ds4_tensor q_rows = g->tp_attn_split
            ? qwen4_tensor_rows(l->attn_q, (uint64_t)g->tp_head0 * 2u * DS4_N_HEAD_DIM,
                                (uint64_t)g->tp_heads * 2u * DS4_N_HEAD_DIM)
            : *l->attn_q;
        qwen4_mixed_bracket(g, T);
        bool ok = true;
        if (qwen4_graph_fused(g, T)) {
            ds4_gpu_tensor *outs[4] = { g->kp, g->vp, g->iq, g->ik };
            const uint64_t offs[4] = { l->attn_k->abs_offset, l->attn_v->abs_offset,
                                       l->indexer_q_proj->abs_offset, l->indexer_k_proj->abs_offset };
            const uint32_t types[4] = { l->attn_k->type, l->attn_v->type, l->indexer_q_proj->type, l->indexer_k_proj->type };
            const uint32_t rows[4] = { (uint32_t)l->attn_k->dim[1], (uint32_t)l->attn_v->dim[1],
                                       (uint32_t)l->indexer_q_proj->dim[1], (uint32_t)l->indexer_k_proj->dim[1] };
            bool joined = false;
#ifdef DS4_HAS_QWEN4_METAL
            joined = (T <= 4u || qwen4_fuse_rows8(QWEN4_FUSE_ATTN_Q_ROWS8, T)) && qwen4_fuse_on(QWEN4_FUSE_ATTN_Q) &&
                q_rows.type == DS4_TENSOR_Q8_0 &&
                !ds4_gpu_narrow_has(m->map, q_rows.abs_offset) &&
                ds4_gpu_qwen4_q_multi_gemv_tensor(g->qg, q_rows.abs_offset, (uint32_t)q_rows.dim[1], g->mixed, T,
                                                  DS4_N_EMBD, 4, outs, m->map, m->size, offs, types, rows) != 0;
#endif
            if (joined) {
                qwen4_fuse_say(QWEN4_FUSE_ATTN_Q, T);
                if (T > 4u) qwen4_fuse_say(QWEN4_FUSE_ATTN_Q_ROWS8, T);
            } else {
                const int cg_aq = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
                ok = qwen4_gemv(g->qg, m, &q_rows, g->mixed, T) &&
                     ds4_gpu_qwen4_multi_gemv_tensor(g->mixed, T, DS4_N_EMBD, 4, outs, m->map, m->size, offs, types,
                                                     rows) != 0;
                ds4_gpu_concurrent_group_end(cg_aq);
            }
        } else {
            const int cg_aq = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
            ok = qwen4_gemv(g->qg, m, &q_rows, g->mixed, T) &&
                 qwen4_gemv(g->kp, m, l->attn_k, g->mixed, T) &&
                 qwen4_gemv(g->vp, m, l->attn_v, g->mixed, T) &&
                 qwen4_gemv(g->iq, m, l->indexer_q_proj, g->mixed, T) &&
                 qwen4_gemv(g->ik, m, l->indexer_k_proj, g->mixed, T);
            ds4_gpu_concurrent_group_end(cg_aq);
        }
        ds4_gpu_core_mm_same_input(0);
        if (!ok) return false;
    }
    if (!qwen4_graph_attention_tail(g, m, l, il, pos0, T)) return false;
    if (!g->tp_attn_split) return qwen4_graph_out_proj(g, m, l->attn_output, g->attn_o, T);
#ifdef DS4_HAS_QWEN4_METAL
    ds4_gpu_tensor *dst = qwen4_graph_tp_attn_out(g, il, T);
    return qwen4_tp_cols_proj(dst, m, l->attn_output,
                              (uint64_t)g->tp_head0 * DS4_N_HEAD_DIM,
                              (uint64_t)g->tp_heads * DS4_N_HEAD_DIM, g->attn_o, T);
#else
    return false;
#endif
}

static bool qwen4_moe_profile_boundary(bool enabled, double *last, double *elapsed) {
    if (!enabled) return true;
    if (!ds4_gpu_end_commands()) return false;
    const double now = now_sec();
    *elapsed = now - *last;
    *last = now;
    return glm_graph_begin_commands_if_needed();
}

static bool qwen4_graph_profile_routes(ds4_qwen4_gpu_graph *g, uint32_t T) {
    if (getenv("DS4_QWEN4_ROUTE_PROFILE") == NULL || T < 2u || T > 4u)
        return true;
    if (!ds4_gpu_end_commands()) return false;
    int32_t ids[4u * DS4_MAX_EXPERT_USED];
    const uint32_t n = T * DS4_N_EXPERT_USED;
    bool ok = n <= 4u * DS4_MAX_EXPERT_USED &&
        ds4_gpu_tensor_read(g->selected, 0, ids,
                            (uint64_t)n * sizeof(ids[0])) != 0;
    if (ok) {
        uint32_t unique = 0u;
        uint32_t pair_overlap = 0u;
        for (uint32_t i = 0; i < n; i++) {
            bool seen = false;
            for (uint32_t j = 0; j < i; j++) {
                if (ids[j] == ids[i]) { seen = true; break; }
            }
            if (!seen) unique++;
        }
        for (uint32_t a = 0; a < T; a++) {
            for (uint32_t b = a + 1u; b < T; b++) {
                for (uint32_t i = 0; i < DS4_N_EXPERT_USED; i++) {
                    const int32_t expert = ids[(uint64_t)a * DS4_N_EXPERT_USED + i];
                    for (uint32_t j = 0; j < DS4_N_EXPERT_USED; j++) {
                        if (expert == ids[(uint64_t)b * DS4_N_EXPERT_USED + j]) {
                            pair_overlap++;
                            break;
                        }
                    }
                }
            }
        }
        g->route_profile_layers[T]++;
        g->route_profile_choices[T] += n;
        g->route_profile_unique[T] += unique;
        g->route_profile_pair_overlap[T] += pair_overlap;
    }
    return glm_graph_begin_commands_if_needed() && ok;
}

static ds4_gpu_tensor *qwen4_graph_tp_ffn_out(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    return T == 1u && !ds4_qwen4_layer_is_nextn(il)
        ? g->tp_out[il * DS4_TP_GATES_PER_LAYER + DS4_TP_GATE_FFN] : g->blk;
}

static bool qwen4_graph_shared_dense(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t T, bool split) {
#ifdef DS4_HAS_QWEN4_METAL
    const bool try_fused_nax = T >= 17u && ds4_gpu_verify_rows_exact() == 0u &&
        !g_qwen4_batch_q8_exact && (DS4_N_EMBD % 32u) == 0u &&
        l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 &&
        ds4_env_flag("DS4_QWEN4_SHARED_MID_NAX", true);
#endif
    if (!split) {
#ifdef DS4_HAS_QWEN4_METAL
        if (try_fused_nax) {
            qwen4_mixed_bracket(g, T);
            const int mid_ok = ds4_gpu_qwen4_shared_mid_q8_0_tensor(
                g->sh_mid, g->sh_gate, g->mixed, m->map, m->size,
                l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                T, DS4_N_EMBD, DS4_N_FF_EXP);
            ds4_gpu_core_mm_same_input(0);
            if (mid_ok) {
                (void)ds4_gpu_core_mm_rows_have_half(g->sh_mid, g->sh_gate, (uint64_t)T * DS4_N_FF_EXP);
                const bool down_ok = qwen4_gemv(g->sh_out, m, l->ffn_down_shexp, g->sh_mid, T);
                ds4_gpu_core_mm_same_input(0);
                return down_ok;
            }
        }
#endif
        qwen4_mixed_bracket(g, T);
        const int cg_sh = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok = qwen4_gemv(g->sh_gate, m, l->ffn_gate_shexp, g->mixed, T) &&
                        qwen4_gemv(g->sh_up, m, l->ffn_up_shexp, g->mixed, T);
        ds4_gpu_concurrent_group_end(cg_sh);
        ds4_gpu_core_mm_same_input(0);
        return ok &&
               ds4_gpu_swiglu_tensor(g->sh_mid, g->sh_gate, g->sh_up,
                                     T * DS4_N_FF_EXP, 0.0f, 1.0f) &&
               qwen4_gemv(g->sh_out, m, l->ffn_down_shexp, g->sh_mid, T);
    }
    const uint32_t sh_align = l->ffn_down_shexp->type == DS4_TENSOR_Q8_0 ? 32u : 256u;
    uint32_t f0 = 0, nf = 0;
    qwen4_tp_proportional_split(g->tp_rank, g->tp_world, DS4_N_FF_EXP, sh_align, &f0, &nf);
    if (nf == 0) {
        return ds4_gpu_tensor_fill_f32(g->sh_out, 0.0f, (uint64_t)T * DS4_N_EMBD) != 0;
    }
    ds4_tensor gate = qwen4_tensor_rows(l->ffn_gate_shexp, f0, nf);
    ds4_tensor up = qwen4_tensor_rows(l->ffn_up_shexp, f0, nf);
#ifdef DS4_HAS_QWEN4_METAL
    if (try_fused_nax) {
        qwen4_mixed_bracket(g, T);
        const int mid_ok = ds4_gpu_qwen4_shared_mid_q8_0_tensor(
            g->sh_mid, NULL, g->mixed, m->map, m->size,
            gate.abs_offset, up.abs_offset, T, DS4_N_EMBD, nf);
        ds4_gpu_core_mm_same_input(0);
        if (mid_ok) {
            return l->ffn_down_shexp->type == DS4_TENSOR_Q8_0
                ? ds4_gpu_matmul_q8_0_kslice_rows_compact_tensor(
                      g->sh_out, m->map, m->size, l->ffn_down_shexp->abs_offset,
                      DS4_N_FF_EXP, DS4_N_EMBD, f0, nf, g->sh_mid, T) != 0
                : ds4_gpu_matmul_quant_kslice_rows_tensor(
                      g->sh_out, m->map, m->size, l->ffn_down_shexp->abs_offset,
                      l->ffn_down_shexp->type, DS4_N_FF_EXP, f0, nf, DS4_N_EMBD,
                      g->sh_mid, T) != 0;
        }
    }
#endif
    qwen4_mixed_bracket(g, T);
    const int cg_sh = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
    const bool gate_up = qwen4_gemv(g->sh_gate, m, &gate, g->mixed, T) &&
                         qwen4_gemv(g->sh_up, m, &up, g->mixed, T);
    ds4_gpu_concurrent_group_end(cg_sh);
    ds4_gpu_core_mm_same_input(0);
    return gate_up &&
           ds4_gpu_swiglu_tensor(g->sh_mid, g->sh_gate, g->sh_up,
                                 T * nf, 0.0f, 1.0f) &&
           (l->ffn_down_shexp->type == DS4_TENSOR_Q8_0
            ? ds4_gpu_matmul_q8_0_kslice_rows_compact_tensor(
                  g->sh_out, m->map, m->size, l->ffn_down_shexp->abs_offset,
                  DS4_N_FF_EXP, DS4_N_EMBD, f0, nf, g->sh_mid, T) != 0
            : ds4_gpu_matmul_quant_kslice_rows_tensor(
                  g->sh_out, m->map, m->size, l->ffn_down_shexp->abs_offset,
                  l->ffn_down_shexp->type, DS4_N_FF_EXP, f0, nf, DS4_N_EMBD,
                  g->sh_mid, T) != 0);
}

static uint32_t qwen4_moe_mm_min(void) {
#ifdef DS4_HAS_QWEN4_METAL
    static int env_val = -2;
    if (env_val == -2) {
        const char *e = getenv("DS4_QWEN4_MOE_MM_MIN");
        if (e && e[0]) {
            char *end = NULL;
            const unsigned long v = strtoul(e, &end, 10);
            env_val = (end != e && *end == '\0' && v <= 65536ul) ? (int)v : -1;
        } else {
            env_val = -1;
        }
    }
    if (env_val >= 0) return (uint32_t)env_val;
    return g_qwen4_fast_batch_moe ? 16u : 64u;
#else
    return 8u;
#endif
}

static bool qwen4_moe_takes_mm(const ds4_layer_weights *l, uint32_t T) {
    return T > qwen4_moe_mm_min() &&
           (DS4_N_EMBD % 64u) == 0 && (DS4_N_FF_EXP % 64u) == 0 &&
           qwen4_expert_type_has_mm(l->ffn_gate_exps->type) &&
           l->ffn_up_exps->type == l->ffn_gate_exps->type &&
           qwen4_expert_type_has_mm(l->ffn_down_exps->type) &&
           qwen4_graph_dense_ok(l->ffn_gate_shexp) && qwen4_graph_dense_ok(l->ffn_up_shexp) &&
           qwen4_graph_dense_ok(l->ffn_down_shexp);
}

static bool qwen4_graph_moe(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                            uint32_t il, uint32_t T) {
    const bool profile = getenv("DS4_QWEN4_MOE_PROFILE") != NULL;
    const bool tp = g->tp_world > 1u;
    const bool shared_split = tp && g_qwen4_tp_split_shared && !g->tp_rows_experts;
    const bool rows_home = tp && g->tp_rows_experts && ds4_tp_prefill_rows_home();
    const bool shared_here = !tp || g->tp_rank == 0u || shared_split || rows_home;
    double elapsed[7] = {0}, last = 0;
    if (!qwen4_moe_profile_boundary(profile, &last, &elapsed[0])) return false;
#ifdef DS4_HAS_QWEN4_METAL
    const bool split_shared = !tp && !profile && T == 1u &&
        !g_qwen4_ssd_streaming && !g->dump_prompt_rows &&
        !(g->draft_engine && g->draft_engine->tp.qwen4_shard_world > 1u && ds4_qwen4_layer_is_nextn(il)) &&
        l->ffn_gate_exps->type == DS4_TENSOR_Q4_K &&
        l->ffn_up_exps->type == DS4_TENSOR_Q4_K &&
        l->ffn_down_exps->type == DS4_TENSOR_MXFP4 &&
        l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_down_shexp->type == DS4_TENSOR_Q8_0 &&
        qwen4_down_reduce_on() &&
        ds4_env_flag("DS4_QWEN4_MOE_SPLIT_SHARED", true);
    if (split_shared) {
        qwen4_mixed_bracket(g, 1u);
        const int cg0 = ds4_gpu_concurrent_group_begin();
        bool ok_s = qwen4_gemv(g->router, m, l->ffn_gate_inp, g->mixed, 1u) &&
                    ds4_gpu_core_moe_mv_shared_mid_q8_t1_tensor(
                        g->sh_mid, g->mixed, m->map, m->size,
                        l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                        DS4_N_EMBD, DS4_N_FF_EXP) != 0;
        ds4_gpu_concurrent_group_end(cg0);
        ds4_gpu_core_mm_same_input(0);
        if (!ok_s) return false;
        const int cg1 = ds4_gpu_concurrent_group_begin();
        ok_s = ds4_gpu_qwen4_router_topk_tensor(
                   g->selected, g->weights, g->router, g->mixed, m->map, m->size,
                   l->ffn_gate_inp_shexp->abs_offset, l->ffn_gate_inp_shexp->type,
                   DS4_N_EMBD, g->sh_gate_logit, 1u, DS4_N_EXPERT, DS4_N_EXPERT_USED) != 0 &&
               ds4_gpu_core_moe_mv_shared_down_q8_t1_tensor(
                   g->sh_out, g->sh_mid, m->map, m->size,
                   l->ffn_down_shexp->abs_offset, DS4_N_FF_EXP, DS4_N_EMBD) != 0;
        ds4_gpu_concurrent_group_end(cg1);
        if (!ok_s || !qwen4_graph_profile_routes(g, 1u)) return false;
        if (!ds4_gpu_core_moe_mv_mid_tensor(
                g->mid, g->mixed, g->selected, m->map, m->size,
                l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type,
                DS4_N_EXPERT, 1u, DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP,
                0u, 0u, UINT32_MAX)) return false;
        if (ds4_gpu_core_moe_mv_down_reduce_sh_tensor(
                g->blk, g->R, g->mid, g->selected, g->weights, g->sh_gate_logit, g->sh_out, g->inj,
                m->map, m->size, l->ffn_down_exps->abs_offset, l->ffn_down_exps->type,
                DS4_N_EXPERT, 1u, DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD, DS4_N_HC) != 0) {
            return true;
        }
        return ds4_gpu_core_moe_mv_down_tensor(
                   g->part, g->mid, g->selected, m->map, m->size,
                   l->ffn_down_exps->abs_offset, l->ffn_down_exps->type,
                   DS4_N_EXPERT, 1u, DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD,
                   0u, UINT32_MAX) != 0 &&
               ds4_gpu_core_moe_reduce_tensor(
                   g->blk, g->part, g->weights, g->sh_gate_logit, g->sh_out, g->R, g->inj,
                   1u, DS4_N_EXPERT_USED, DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_HC) != 0;
    }
#endif
    qwen4_mixed_bracket(g, T);
    bool ok = qwen4_gemv(g->router, m, l->ffn_gate_inp, g->mixed, T);
    ds4_gpu_core_mm_same_input(0);
    ok = ok &&
              ds4_gpu_qwen4_router_topk_tensor(g->selected, g->weights, g->router, g->mixed, m->map, m->size,
                                               l->ffn_gate_inp_shexp->abs_offset, l->ffn_gate_inp_shexp->type,
                                               DS4_N_EMBD, g->sh_gate_logit, T, DS4_N_EXPERT, DS4_N_EXPERT_USED) &&
              qwen4_moe_profile_boundary(profile, &last, &elapsed[0]) &&
              qwen4_graph_profile_routes(g, T);
#ifdef DS4_HAS_QWEN4_METAL
    uint32_t own_first = 0u, own_count = DS4_N_EXPERT;
    bool masked_unowned = false;
    if (ok && tp && !rows_home) {
        own_first = g->tp_expert_first;
        own_count = g->tp_expert_count;
        if (g->tp_rows_experts) ds4_rows_follow_experts(g->tp_rank, g->tp_world, DS4_N_EXPERT, &own_first, &own_count);
        else if (!g->tp_prefill_chunk) (void)ds4_tp_decode_experts(g->tp_rank, g->tp_world, &own_first, &own_count);
        ok = ds4_gpu_core_moe_tp_owner_mask_tensor(g->selected, T * DS4_N_EXPERT_USED, own_first, own_count) != 0;
    } else if (ok && !tp && g->draft_engine && g->draft_engine->tp.qwen4_shard_world > 1u &&
               ds4_qwen4_layer_is_nextn(il)) {
        ds4_tp_expert_map_range(g->draft_engine->tp.qwen4_shard_rank,
                                g->draft_engine->tp.qwen4_shard_world, DS4_N_EXPERT, &own_first, &own_count);
        if (own_first != 0u || own_count != DS4_N_EXPERT) {
            ok = ds4_gpu_core_moe_tp_owner_mask_tensor(g->selected, T * DS4_N_EXPERT_USED, own_first, own_count) != 0;
            masked_unowned = ok;
        }
    }
#else
    if (tp) return false;
#endif
    int32_t stream_ids[DS4_N_EXPERT];
    uint32_t n_stream_ids = 0;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    metal_graph_selected_async_load async_load = {0};
    bool async_load_started = false;
    if (ok && g_qwen4_ssd_streaming && T == 1u &&
        weights_streaming_layer_experts_uniform(g_qwen4_stream_weights, il)) {
        const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
        const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
        uint64_t selected_event = 0;
        if (ds4_gpu_signal_selected_readback_ready(&selected_event) != 0)
            async_load_started = metal_graph_selected_async_load_start_tensor(
                &async_load, g->selected, m, l, il, selected_event, gate_bytes, down_bytes);
        if (async_load_started) ok = ds4_gpu_flush_commands() != 0;
        if (!async_load_started) ok = qwen4_stream_seed_moe(g, m, l, il, T, stream_ids, &n_stream_ids);
    } else if (ok && T != 1u && !g_qwen4_prefill_stage_active) {
        ok = qwen4_stream_seed_moe(g, m, l, il, T, stream_ids, &n_stream_ids);
    }
#endif
    const bool mm = qwen4_moe_takes_mm(l, T);
    if (mm) {
        if (ok) {
            ok = ds4_gpu_core_moe_build_lists_tensor(g->moe_lists, g->moe_counts, g->selected, T, DS4_N_EXPERT_USED,
                                                      DS4_N_EXPERT, g->cap_tokens) &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[1]);
            qwen4_mixed_bracket(g, T);
            const bool mm_sorted =
#ifdef DS4_HAS_QWEN4_METAL
                ds4_env_flag("DS4_QWEN4_MOE_MM_SORTED", true) &&
                ds4_env_flag("DS4_QWEN4_MOE_MID_NAXSG", true) &&
                ds4_env_flag("DS4_QWEN4_MOE_DOWN_NAXSG", true);
#else
                false;
#endif
            ok = ok && (mm_sorted ? ds4_gpu_core_moe_mm_mid_sorted_tensor : ds4_gpu_core_moe_mm_mid_tensor)(
                               g->mid, g->mixed, g->moe_lists, g->moe_counts, m->map, m->size,
                               l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                               l->ffn_gate_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED,
                               DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP, g->cap_tokens);
            ds4_gpu_core_mm_same_input(0);
            ok = ok && qwen4_moe_profile_boundary(profile, &last, &elapsed[2]);
        }
        if (ok && shared_here) ok = qwen4_graph_shared_dense(g, m, l, T, shared_split);
        if (ok) ok = qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
        if (ok && masked_unowned && qwen4_tp_opt_on()) {
            ok = ds4_gpu_tensor_fill_f32(g->part, 0.0f, (uint64_t)T * DS4_N_EXPERT_USED * DS4_N_EMBD) != 0;
        }
        if (ok) {
            ok = ds4_gpu_core_moe_mm_down_tensor(g->part, g->mid, g->moe_lists, g->moe_counts, m->map, m->size,
                                                  l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, DS4_N_EXPERT, T,
                                                  DS4_N_EXPERT_USED, DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD,
                                                  g->cap_tokens) &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        }
        if (ok) ok = qwen4_moe_profile_boundary(profile, &last, &elapsed[5]);
        if (ok && tp) {
#ifdef DS4_HAS_QWEN4_METAL
            ok = ds4_gpu_core_moe_reduce_owned_tensor(qwen4_graph_tp_ffn_out(g, il, T), g->part, g->weights,
                                                       shared_here ? g->sh_gate_logit : NULL, g->sh_out,
                                                       g->selected, T, DS4_N_EXPERT_USED, DS4_N_EXPERT_USED,
                                                       DS4_N_EMBD) != 0 &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[6]);
#endif
        } else if (ok) {
            ok = ds4_gpu_core_moe_reduce_tensor(g->blk, g->part, g->weights, g->sh_gate_logit, g->sh_out, g->R, g->inj,
                                                 T, DS4_N_EXPERT_USED, DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_HC) != 0 &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[6]);
        }
        if (profile) fprintf(stderr,
                "ds4: Qwen MoE ms pos=%u T=%u weight=%.*s ok=%d router=%.3f lists=%.3f mid=%.3f shared_mid=%.3f down=%.3f shared_down=%.3f reduce=%.3f\n",
                g->pos, T, (int)l->ffn_gate_exps->name.len, l->ffn_gate_exps->name.ptr, ok ? 1 : 0,
                elapsed[0] * 1e3, elapsed[1] * 1e3, elapsed[2] * 1e3, elapsed[3] * 1e3,
                elapsed[4] * 1e3, elapsed[5] * 1e3, elapsed[6] * 1e3);
        return ok;
    }
#ifdef DS4_HAS_QWEN4_METAL
    const bool streamed_moe = g_qwen4_ssd_streaming && !tp && !g_qwen4_prefill_stage_active &&
        weights_streaming_layer_experts_uniform(g_qwen4_stream_weights, il);
    const bool q4k_mxfp4 = l->ffn_gate_exps->type == DS4_TENSOR_Q4_K && l->ffn_up_exps->type == DS4_TENSOR_Q4_K &&
        l->ffn_down_exps->type == DS4_TENSOR_MXFP4;
    const bool direct_device = getenv("DS4_QWEN4_MOE_NO_DIRECT_VERIFY") == NULL &&
        (ds4_gpu_device_is_m5_apple_silicon() || getenv("DS4_QWEN4_MOE_DIRECT_VERIFY") != NULL);
    const bool direct_t4 = T == 4u && getenv("DS4_QWEN4_MOE_DIRECT_T4") != NULL;
    const bool direct_rows = T >= 2u && T <= qwen4_direct_rows_top() && q4k_mxfp4 && direct_device;
    const bool direct_verify = !tp && T >= 2u && (T <= 3u || direct_t4) && q4k_mxfp4 && direct_device;
    const bool direct_down_verify = direct_verify &&
        getenv("DS4_QWEN4_MOE_DIRECT_DOWN_VERIFY") != NULL;
    const bool grouped_verify = (!tp || qwen4_tp_opt_on()) && !direct_verify && !direct_rows &&
        T >= 2u && T <= 3u && getenv("DS4_QWEN4_MOE_GROUP_VERIFY") != NULL;
    const char *te = getenv("DS4_QWEN4_MOE_TILED_MIN");
    bool want_tiled = false;
    if (te && te[0]) {
        const long tv = strtol(te, NULL, 10);
        const uint32_t tiled_min = tv >= 2 && tv <= 16 ? (uint32_t)tv : 4u;
        want_tiled = T >= tiled_min && T <= 16u;
    } else {
        want_tiled = ds4_gpu_qwen4_moe_prefer_tiled(T) != 0;
    }
    const bool tiled = want_tiled && l->ffn_gate_exps->type == l->ffn_up_exps->type &&
        ds4_gpu_core_moe_mv_tiled_enabled() &&
        ds4_gpu_core_moe_mv_tiled_supported(l->ffn_gate_exps->type, l->ffn_down_exps->type,
                                            DS4_N_EXPERT, T, DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP);
    const bool shared_nax = g_qwen4_fast_batch_moe && T >= 8u && ds4_gpu_verify_rows_exact() == 0u &&
        !g_qwen4_batch_q8_exact && (ds4_gpu_kernel_class() & DS4_GPU_CLASS_TENSOR_UNITS) != 0u;
    const bool shared_dense = streamed_moe || shared_split ||
        (((T > 8u && !tiled) || shared_nax || grouped_verify) &&
         qwen4_graph_dense_ok(l->ffn_gate_shexp) && qwen4_graph_dense_ok(l->ffn_up_shexp) &&
         qwen4_graph_dense_ok(l->ffn_down_shexp));
#else
    const bool streamed_moe = false;
    const bool shared_dense = false;
#endif
    const bool shared_slot = !shared_dense && shared_here;
    if (ok && shared_dense && shared_here) {
        ok = qwen4_graph_shared_dense(g, m, l, T, shared_split) &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[1]);
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (async_load_started) {
        if (ok) ok = ds4_gpu_flush_commands() != 0;
        const bool finish_ok = metal_graph_selected_async_load_finish(&async_load);
        if (ok && finish_ok) {
            const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
            const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
            const ds4_gpu_stream_expert_table table =
                graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
            ok = ds4_gpu_stream_expert_cache_seed_experts(
                     &table, async_load.selected_ids, NULL, DS4_N_EXPERT_USED) != 0;
        } else {
            ok = false;
        }
        if (ok) {
            n_stream_ids = DS4_N_EXPERT_USED;
            memcpy(stream_ids, async_load.selected_ids, (size_t)n_stream_ids * sizeof(*stream_ids));
        }
    }
#endif
    bool reduced = false, down_done = false, mid_done = false;
#ifdef DS4_HAS_QWEN4_METAL
    if (ok && streamed_moe) {
        const uint64_t gate_bytes = l->ffn_gate_exps->bytes / DS4_N_EXPERT;
        const uint64_t down_bytes = l->ffn_down_exps->bytes / DS4_N_EXPERT;
        const ds4_gpu_stream_expert_table table =
            graph_stream_expert_table_make(m, l, il, gate_bytes, down_bytes);
        ok = n_stream_ids != 0 &&
            ds4_gpu_core_moe_mv_mid_streamed_tensor(g->mid, g->mixed, g->selected,
                &table, stream_ids, n_stream_ids, l->ffn_gate_exps->type, T,
                DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP) != 0;
        if (ok) ok = ds4_gpu_core_moe_mv_down_streamed_tensor(g->part, g->mid, g->selected,
                &table, stream_ids, n_stream_ids, l->ffn_down_exps->type, T,
                DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD) != 0;
        if (ok) { mid_done = true; down_done = true; }
        if (ok) ok = qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
    }
    if (ok && !streamed_moe && tiled) {
        ok = ds4_gpu_core_moe_mv_tiles_plan_tensor(g->selected, DS4_N_EXPERT, T, DS4_N_EXPERT_USED,
                                                   l->ffn_gate_exps->type, l->ffn_down_exps->type,
                                                   DS4_N_FF_EXP, DS4_N_EMBD, own_first, own_count) != 0 &&
             ds4_gpu_core_moe_mv_mid_tiled_tensor(g->mid, g->mixed, m->map, m->size,
                                                  l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                                  l->ffn_gate_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED,
                                                  DS4_N_EMBD, DS4_N_FF_EXP, 0.0f,
                                                  shared_slot ? l->ffn_gate_shexp->abs_offset : 0u,
                                                  shared_slot ? l->ffn_up_shexp->abs_offset : 0u,
                                                  shared_slot ? l->ffn_gate_shexp->type : UINT32_MAX) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
        if (ok) {
            ok = ds4_gpu_core_moe_mv_down_tiled_tensor(g->part, g->mid, m->map, m->size,
                                                       l->ffn_down_exps->abs_offset, l->ffn_down_exps->type,
                                                       DS4_N_EXPERT, T, DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD,
                                                       shared_slot ? l->ffn_down_shexp->abs_offset : 0u,
                                                       shared_slot ? l->ffn_down_shexp->type : UINT32_MAX) != 0 &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        }
        mid_done = down_done = true;
    }
    const bool grouped = (!tp || qwen4_tp_opt_on()) && !mid_done && shared_dense && q4k_mxfp4 &&
        getenv("DS4_QWEN4_MOE_NO_GROUP") == NULL;
    if (ok && grouped) {
        ok = ds4_gpu_core_moe_build_lists_tensor(g->moe_lists, g->moe_counts, g->selected, T, DS4_N_EXPERT_USED,
                                                  DS4_N_EXPERT, g->cap_tokens) &&
             ds4_gpu_core_moe_mv_mid_grouped_tensor(g->mid, g->mixed, g->selected, g->moe_lists, g->moe_counts,
                                                  g->cap_tokens, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                                  l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type, DS4_N_EXPERT, T,
                                                  DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP) &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
        if (ok) {
            ok = ds4_gpu_core_moe_mv_down_grouped_tensor(g->part, g->mid, g->selected, g->moe_lists, g->moe_counts,
                                                       g->cap_tokens, m->map, m->size, l->ffn_down_exps->abs_offset,
                                                       l->ffn_down_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED,
                                                       DS4_N_FF_EXP, DS4_N_EMBD) &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        }
        mid_done = down_done = true;
    }
    if (ok && !mid_done && direct_rows) {
        mid_done = ds4_gpu_core_moe_mv_mid_direct_rows_tensor(
            g->mid, g->mixed, g->selected, m->map, m->size, l->ffn_gate_exps->abs_offset,
            l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED, DS4_N_EMBD,
            DS4_N_FF_EXP, shared_slot ? l->ffn_gate_shexp->abs_offset : 0u,
            shared_slot ? l->ffn_up_shexp->abs_offset : 0u, shared_slot ? l->ffn_gate_shexp->type : UINT32_MAX,
            qwen4_direct_rows_nr()) != 0;
        static bool said[2];
        qwen4_rows_say(&said[mid_done], T, mid_done
            ? "routed gate/up runs each expert once for every row that picked it (DS4_QWEN4_MOE_DIRECT_ROWS=0 for "
              "the form before)"
            : "routed gate/up: the one-walk-an-expert form declined; the form before runs");
        if (mid_done) ok = qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
    }
    if (ok && !mid_done && direct_verify) {
        ok = ds4_gpu_core_moe_mv_mid_direct_tensor(g->mid, g->mixed, g->selected, m->map, m->size,
                                                 l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
                                                 l->ffn_gate_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED,
                                                 DS4_N_EMBD, DS4_N_FF_EXP, l->ffn_gate_shexp->abs_offset,
                                                 l->ffn_up_shexp->abs_offset, l->ffn_gate_shexp->type) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
        mid_done = true;
    }
    if (ok && !down_done && direct_down_verify) {
        ok = ds4_gpu_core_moe_mv_down_direct_tensor(g->part, g->mid, g->selected, m->map, m->size,
                                                  l->ffn_down_exps->abs_offset, l->ffn_down_exps->type,
                                                  DS4_N_EXPERT, T, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
                                                  DS4_N_EMBD, l->ffn_down_shexp->abs_offset,
                                                  l->ffn_down_shexp->type) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        down_done = true;
    }
#endif
    if (ok && !mid_done) {
        ok = ds4_gpu_core_moe_mv_mid_tensor(g->mid, g->mixed, g->selected, m->map, m->size, l->ffn_gate_exps->abs_offset,
                                          l->ffn_up_exps->abs_offset, l->ffn_gate_exps->type, DS4_N_EXPERT, T,
                                          DS4_N_EXPERT_USED, DS4_N_EMBD, DS4_N_FF_EXP,
                                          shared_slot ? l->ffn_gate_shexp->abs_offset : 0u,
                                          shared_slot ? l->ffn_up_shexp->abs_offset : 0u,
                                          shared_slot ? l->ffn_gate_shexp->type : UINT32_MAX) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[3]);
    }
    if (ok && !down_done) {
        const bool fuse = !tp && shared_slot && T <= 8u && (T == 1u ? qwen4_down_reduce_on() : qwen4_down_reduce_rows_on());
        reduced = fuse &&
            ds4_gpu_core_moe_mv_down_reduce_tensor(g->part, g->blk, g->R, g->mid, g->selected, g->weights,
                                                   g->sh_gate_logit, g->inj, m->map, m->size,
                                                   l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, DS4_N_EXPERT,
                                                   T, DS4_N_EXPERT_USED, DS4_N_FF_EXP, DS4_N_EMBD,
                                                   l->ffn_down_shexp->abs_offset, l->ffn_down_shexp->type,
                                                   DS4_N_HC) != 0;
        if (reduced && T == 1u) {
            static bool said;
            qwen4_one_row_say(&said, "routed experts run the down projection, the slot sum and the hyper-connection "
                                     "add in one dispatch (DS4_QWEN4_DOWN_REDUCE=0 for two)");
        } else if (fuse && T > 1u) {
            static bool said[2];
            qwen4_rows_say(&said[reduced], T, reduced
                ? "routed experts run the down projection, the slot sum and the hyper-connection add in one dispatch "
                  "(DS4_QWEN4_DOWN_REDUCE_ROWS=0 for two)"
                : "routed down+reduce: the one-dispatch form declined; the down and the reduce run as two dispatches");
        }
        if (reduced) {
            ok = qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        } else {
            ok = ds4_gpu_core_moe_mv_down_tensor(g->part, g->mid, g->selected, m->map, m->size, l->ffn_down_exps->abs_offset,
                                               l->ffn_down_exps->type, DS4_N_EXPERT, T, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
                                               DS4_N_EMBD, shared_slot ? l->ffn_down_shexp->abs_offset : 0u,
                                               shared_slot ? l->ffn_down_shexp->type : UINT32_MAX) != 0 &&
                 qwen4_moe_profile_boundary(profile, &last, &elapsed[4]);
        }
    }
    if (ok && tp) {
#ifdef DS4_HAS_QWEN4_METAL
        ok = ds4_gpu_core_moe_reduce_owned_tensor(qwen4_graph_tp_ffn_out(g, il, T), g->part, g->weights,
                                                   shared_here ? g->sh_gate_logit : NULL,
                                                   shared_dense ? g->sh_out : NULL, g->selected, T,
                                                   DS4_N_EXPERT_USED,
                                                   DS4_N_EXPERT_USED + (shared_slot ? 1u : 0u),
                                                   DS4_N_EMBD) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[5]);
#endif
    } else if (ok && !reduced) {
        ok = ds4_gpu_core_moe_reduce_tensor(g->blk, g->part, g->weights, g->sh_gate_logit,
                                             shared_dense ? g->sh_out : NULL, g->R, g->inj, T, DS4_N_EXPERT_USED,
                                             DS4_N_EXPERT_USED + (shared_dense ? 0u : 1u), DS4_N_EMBD, DS4_N_HC) != 0 &&
             qwen4_moe_profile_boundary(profile, &last, &elapsed[5]);
    }
    if (profile) {
        fprintf(stderr,
                "ds4: Qwen MoE decode ms pos=%u T=%u weight=%.*s ok=%d router=%.3f shared_mid=%.3f shared_down=%.3f routed_mid=%.3f routed_down=%.3f reduce=%.3f\n",
                g->pos, T, (int)l->ffn_gate_exps->name.len, l->ffn_gate_exps->name.ptr, ok ? 1 : 0,
                elapsed[0] * 1e3, elapsed[1] * 1e3, elapsed[2] * 1e3,
                elapsed[3] * 1e3, elapsed[4] * 1e3, elapsed[5] * 1e3);
    }
    return ok;
}

#ifdef DS4_HAS_QWEN4_METAL
typedef struct {
    ds4_gpu_tensor *R[2], *inj[2], *mixed, *blk;
    uint32_t rows;
} qwen4_session_moe_tile;

typedef struct {
    qwen4_session_moe_tile tile[4];
    uint32_t n_tiles;
} qwen4_session_moe_views;

static ds4_gpu_tensor *qwen4_session_moe_view(ds4_gpu_tensor *base, uint32_t row0, uint32_t rows, uint64_t stride) {
    return ds4_gpu_tensor_view(base, row0 * stride, rows * stride);
}

static void qwen4_session_moe_views_free(qwen4_session_moe_views *v) {
    for (uint32_t t = 1; t < v->n_tiles; t++) {
        const qwen4_session_moe_tile *tile = &v->tile[t];
        ds4_gpu_tensor_free(tile->R[0]);
        ds4_gpu_tensor_free(tile->R[1]);
        ds4_gpu_tensor_free(tile->inj[0]);
        ds4_gpu_tensor_free(tile->inj[1]);
        ds4_gpu_tensor_free(tile->mixed);
        ds4_gpu_tensor_free(tile->blk);
    }
    v->n_tiles = 0u;
}

static bool qwen4_session_moe_views_init(qwen4_session_moe_views *v, ds4_qwen4_gpu_graph *g, uint32_t T) {
    *v = (qwen4_session_moe_views){0};
    if (T <= 16u) return true;
    if (T > DS4_TP_BATCH_MAX_ROWS || T > g->cap_tokens) return false;

    v->n_tiles = (T + 15u) / 16u;
    const uint32_t width = T / v->n_tiles, extra = T % v->n_tiles;
    qwen4_session_moe_tile *base = &v->tile[0];
    *base = (qwen4_session_moe_tile){
        .R = {g->R, g->hc_u}, .inj = {g->inj, g->inj_alt},
        .mixed = g->mixed, .blk = g->blk, .rows = width + (extra != 0u),
    };
    const uint64_t emb = (uint64_t)DS4_N_EMBD * sizeof(float);
    const uint64_t inj = (uint64_t)DS4_N_HC * DS4_QWEN4_HC_CHUNKS * DS4_N_HC * sizeof(float);
    for (uint32_t t = 1, row0 = base->rows; t < v->n_tiles; t++) {
        qwen4_session_moe_tile *tile = &v->tile[t];
        const uint32_t rows = width + (t < extra);
        tile->rows = rows;
        for (uint32_t i = 0; i < 2u; i++) {
            if (i == 0u || base->R[i]) {
                const uint64_t elem = ds4_gpu_tensor_is_stream_bf16(base->R[i]) ? sizeof(uint16_t) : sizeof(float);
                tile->R[i] = qwen4_session_moe_view(base->R[i], row0, rows, (uint64_t)DS4_N_EMBD * DS4_N_HC * elem);
                if (!tile->R[i]) return false;
            }
            if (i == 0u || base->inj[i]) {
                tile->inj[i] = qwen4_session_moe_view(base->inj[i], row0, rows, inj);
                if (!tile->inj[i]) return false;
            }
        }
        tile->mixed = qwen4_session_moe_view(base->mixed, row0, rows, emb);
        tile->blk = qwen4_session_moe_view(base->blk, row0, rows, emb);
        if (!tile->mixed || !tile->blk) return false;
        row0 += rows;
    }
    return true;
}

static bool qwen4_session_moe(qwen4_session_moe_views *v, ds4_qwen4_gpu_graph *g, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t il, uint32_t T) {
    if (T <= 16u || !v || (T <= g->cap_tokens && qwen4_moe_takes_mm(l, T)))
        return qwen4_graph_moe(g, m, l, il, T);
    const qwen4_session_moe_tile *base = &v->tile[0];
    ds4_gpu_tensor *R = g->R, *inj = g->inj;
    const uint32_t ri = R != base->R[0], ii = inj != base->inj[0];
    bool ok = qwen4_graph_moe(g, m, l, il, base->rows);
    for (uint32_t t = 1; ok && t < v->n_tiles; t++) {
        const qwen4_session_moe_tile *tile = &v->tile[t];
        g->R = tile->R[ri];
        g->inj = tile->inj[ii];
        g->mixed = tile->mixed;
        g->blk = tile->blk;
        ok = qwen4_graph_moe(g, m, l, il, tile->rows);
    }
    g->R = R;
    g->inj = inj;
    g->mixed = base->mixed;
    g->blk = base->blk;
    return ok;
}
#endif

static bool qwen4_graph_tp_exchange(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t gate, uint32_t T) {
#ifdef DS4_HAS_QWEN4_METAL
    const uint32_t E = DS4_N_EMBD;
    bool ok;
    if (T == 1u && !ds4_qwen4_layer_is_nextn(il)) {
        const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
        ok = ds4_gpu_tp_gate_encode(il, gate) != 0;
        if (ok && g->tp_world == 2u) {
            ds4_gpu_tensor *first = g->tp_rank == 0u ? g->tp_out[slot] : g->tp_in[slot];
            ds4_gpu_tensor *second = g->tp_rank == 0u ? g->tp_in[slot] : g->tp_out[slot];
            ok = ds4_gpu_add_tensor(g->blk, first, second, E) != 0;
        } else if (ok) {
            ds4_gpu_tensor *sum = g->tp_rank == 0u ? g->tp_out[slot] : g->tp_in[slot];
            ok = ds4_tp_slot_copy(g->blk, sum, (uint64_t)E * sizeof(float)) != 0;
        }
    } else if (ds4_tp_rows_take_flag_gate(T) && g->tp_batch_out && g->tp_batch_in &&
               il < DS4_N_LAYER && g->tp_batch_out[ds4_tp_batch_slot(il, gate)] &&
               g->tp_batch_in[ds4_tp_batch_slot(il, gate)]) {
        const uint32_t bs = ds4_tp_batch_slot(il, gate);
        const uint64_t bytes = (uint64_t)T * E * sizeof(float);
        ok = ds4_tp_slot_copy(g->tp_batch_out[bs], g->blk, bytes) != 0 &&
             ds4_gpu_tp_batch_gate_encode(il, gate, T) != 0;
        if (ok && g->tp_world == 2u) {
            ds4_gpu_tensor *first = g->tp_rank == 0u ? g->tp_batch_out[bs] : g->tp_batch_in[bs];
            ds4_gpu_tensor *second = g->tp_rank == 0u ? g->tp_batch_in[bs] : g->tp_batch_out[bs];
            ok = ds4_gpu_add_tensor(g->blk, first, second, T * E) != 0;
        } else if (ok) {
            ds4_gpu_tensor *sum = g->tp_rank == 0u ? g->tp_batch_out[bs] : g->tp_batch_in[bs];
            ok = ds4_tp_slot_copy(g->blk, sum, bytes) != 0;
        }
    } else {
        const uint64_t bytes = (uint64_t)T * E * sizeof(float);
        ok = T <= g->cap_tokens &&
             ds4_tp_slot_copy(g->tp_bounce_out, g->blk, bytes) != 0 &&
             ds4_gpu_tp_big_gate_encode(il, T, g->tp_bounce_out, g->tp_bounce_in, bytes,
                                        DS4_TP_BIG_SHAPE_REDUCE) != 0;
        if (ok && g->tp_world == 2u) {
            ds4_gpu_tensor *first = g->tp_rank == 0u ? g->tp_bounce_out : g->tp_bounce_in;
            ds4_gpu_tensor *second = g->tp_rank == 0u ? g->tp_bounce_in : g->tp_bounce_out;
            ok = ds4_gpu_add_tensor(g->blk, first, second, T * E) != 0;
        } else if (ok) {
            ds4_gpu_tensor *sum = g->tp_rank == 0u ? g->tp_bounce_out : g->tp_bounce_in;
            ok = ds4_tp_slot_copy(g->blk, sum, bytes) != 0;
        }
    }
    if (!ok) {
        fprintf(stderr, "ds4: Qwen3.8 tensor-parallel %s gate failed (layer %u, %u rows)\n",
                gate == DS4_TP_GATE_ATTN ? "ATTN" : "FFN", il, T);
    }
    return ok;
#else
    (void)g; (void)il; (void)gate; (void)T;
    return false;
#endif
}

static bool qwen4_graph_tp_ffn_gate(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T) {
    return qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_FFN, T) &&
           ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) != 0;
}

#ifdef __APPLE__
static void qwen4_gate_prefetch_gemv(ds4_gate_prefetch *p, const ds4_model *m, const ds4_tensor *w) {
    if (w && !ds4_gpu_narrow_has(m->map, w->abs_offset)) ds4_gate_prefetch_tensor(p, w);
}
#endif

static void qwen4_gate_prefetch_plans(const ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                      uint32_t il, bool verify_rows, bool head, bool vocab_slice) {
#ifndef __APPLE__
    (void)g; (void)m; (void)w; (void)il; (void)verify_rows; (void)head; (void)vocab_slice;
    return;
#else
    if (g->tp_world <= 1u || !ds4_gpu_tp_gate_prefetch_on()) return;
    const ds4_layer_weights *l = &w->layer[il];
    if (ds4_qwen4_layer_is_linear(il) ? g->tp_delta_split : g->tp_attn_split) {
        ds4_gate_prefetch attn = {0};
        ds4_gate_prefetch_tensor(&attn, l->hc_ffn_inject);
        qwen4_gate_prefetch_gemv(&attn, m, l->hc_ffn_down);
        ds4_gate_prefetch_tensor(&attn, l->hc_ffn_up);
        qwen4_gate_prefetch_gemv(&attn, m, l->ffn_gate_inp);
        if (g_qwen4_tp_split_shared) {
            const uint32_t sh_align =
                l->ffn_down_shexp && l->ffn_down_shexp->type != DS4_TENSOR_Q8_0 ? 256u : 32u;
            uint32_t f0 = 0, nf = 0;
            qwen4_tp_proportional_split(g->tp_rank, g->tp_world, DS4_N_FF_EXP, sh_align, &f0, &nf);
            ds4_gate_prefetch_rows(&attn, l->ffn_gate_shexp, f0, nf);
            ds4_gate_prefetch_rows(&attn, l->ffn_up_shexp, f0, nf);
        } else if (g->tp_rank == 0u) {
            ds4_gate_prefetch_tensor(&attn, l->ffn_gate_shexp);
            ds4_gate_prefetch_tensor(&attn, l->ffn_up_shexp);
            ds4_gate_prefetch_tensor(&attn, l->ffn_down_shexp);
        }
        ds4_gate_prefetch_set(&attn, DS4_TP_GATE_ATTN, m, "Qwen3.8", verify_rows);
    }
    ds4_gate_prefetch ffn = {0};
    if (il < g->layer_end) {
        const ds4_layer_weights *n = &w->layer[il + 1u];
        if (ds4_qwen4_layer_is_ple(il + 1u)) {
            qwen4_gate_prefetch_gemv(&ffn, m, n->ple_key);
            qwen4_gate_prefetch_gemv(&ffn, m, n->ple_value);
            ds4_gate_prefetch_tensor(&ffn, n->ple_conv);
        }
        ds4_gate_prefetch_tensor(&ffn, n->hc_attn_inject);
        qwen4_gate_prefetch_gemv(&ffn, m, n->hc_attn_down);
        ds4_gate_prefetch_tensor(&ffn, n->hc_attn_up);
        if (ds4_qwen4_layer_is_linear(il + 1u) && g->tp_delta_split) {
            const uint64_t D = DS4_N_LIN_HEAD_DIM, qk = 2u * DS4_N_LIN_K_HEAD * D;
            ds4_gate_prefetch_rows(&ffn, n->lin_qkv, 0u, qk);
            ds4_gate_prefetch_rows(&ffn, n->lin_qkv, qk + g->tp_vh0 * D, g->tp_vheads * D);
            ds4_gate_prefetch_rows(&ffn, n->lin_gate, g->tp_vh0 * D, g->tp_vheads * D);
        } else if (ds4_qwen4_layer_is_linear(il + 1u)) {
            qwen4_gate_prefetch_gemv(&ffn, m, n->lin_qkv);
            qwen4_gate_prefetch_gemv(&ffn, m, n->lin_gate);
        } else {
            if (g->tp_attn_split)
                ds4_gate_prefetch_rows(&ffn, n->attn_q, (uint64_t)g->tp_head0 * 2u * DS4_N_HEAD_DIM,
                                       (uint64_t)g->tp_heads * 2u * DS4_N_HEAD_DIM);
            else
                qwen4_gate_prefetch_gemv(&ffn, m, n->attn_q);
            qwen4_gate_prefetch_gemv(&ffn, m, n->attn_k);
            qwen4_gate_prefetch_gemv(&ffn, m, n->attn_v);
            qwen4_gate_prefetch_gemv(&ffn, m, n->indexer_q_proj);
            qwen4_gate_prefetch_gemv(&ffn, m, n->indexer_k_proj);
        }
    } else if (head) {
        qwen4_gate_prefetch_gemv(&ffn, m, w->output_hc_down);
        ds4_gate_prefetch_tensor(&ffn, w->output_hc_up);
        if (vocab_slice) ds4_gate_prefetch_rows(&ffn, w->output, g->tp_vocab_v0, g->tp_vocab_nv);
        else qwen4_gate_prefetch_gemv(&ffn, m, w->output);
    }
    ds4_gate_prefetch_set(&ffn, DS4_TP_GATE_FFN, m, "Qwen3.8", verify_rows);
#endif
}

static bool qwen4_graph_tp_ffn_gate_kick(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T,
                                         uint64_t *seq_out) {
#ifdef DS4_HAS_QWEN4_METAL
    const uint64_t bytes = (uint64_t)T * DS4_N_EMBD * sizeof(float);
    if (!g->tp_bounce_out || !g->tp_bounce_in || T > g->cap_tokens || !seq_out) return false;
    if (!ds4_tp_slot_copy(g->tp_bounce_out, g->blk, bytes)) return false;
    *seq_out = ds4_gpu_tp_big_gate_publish_kind(il, DS4_TP_GATE_FFN, T, g->tp_bounce_out, bytes,
                                                g->tp_bounce_in, bytes, DS4_TP_BIG_SHAPE_REDUCE);
    return *seq_out != 0;
#else
    (void)g; (void)il; (void)T; (void)seq_out;
    return false;
#endif
}

static bool qwen4_graph_tp_ffn_gate_finish(ds4_qwen4_gpu_graph *g, uint64_t seq, uint32_t T) {
#ifdef DS4_HAS_QWEN4_METAL
    const uint32_t E = DS4_N_EMBD;
    const uint64_t bytes = (uint64_t)T * E * sizeof(float);
    if (seq == 0 || !ds4_gpu_tp_big_gate_wait_seq(seq)) return false;
    bool ok;
    if (g->tp_world == 2u) {
        ds4_gpu_tensor *first = g->tp_rank == 0u ? g->tp_bounce_out : g->tp_bounce_in;
        ds4_gpu_tensor *second = g->tp_rank == 0u ? g->tp_bounce_in : g->tp_bounce_out;
        ok = ds4_gpu_add_tensor(g->blk, first, second, T * E) != 0;
    } else {
        ds4_gpu_tensor *sum = g->tp_rank == 0u ? g->tp_bounce_out : g->tp_bounce_in;
        ok = ds4_tp_slot_copy(g->blk, sum, bytes) != 0;
    }
    return ok && ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, E, DS4_N_HC) != 0;
#else
    (void)g; (void)seq; (void)T;
    return false;
#endif
}

static uint32_t qwen4_graph_tp_prefill_half_min(void) {
    static uint32_t cached;
    if (!cached) {
        const char *env = getenv("DS4_QWEN4_TP_PREFILL_HALF_MIN");
        const long v = env && env[0] ? strtol(env, NULL, 10) : 0;
        cached = v > 0 && v < 1000000 ? (uint32_t)v : 1024u;
    }
    return cached;
}

static bool qwen4_tp_prefill_halves_env(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_QWEN4_TP_PREFILL_HALVES");
        on = !env || strcmp(env, "0") != 0;
    }
    return on != 0;
}

static ds4_gpu_tensor *qwen4_half_rows_view(ds4_gpu_tensor *whole, uint32_t row0, uint32_t rows,
                                       uint64_t row_elems) {
    if (!whole) return NULL;
    return ds4_gpu_tensor_view(whole, (uint64_t)row0 * row_elems * sizeof(float),
                               (uint64_t)rows * row_elems * sizeof(float));
}

static bool qwen4_half_views_set(ds4_qwen4_gpu_graph *g, qwen4_half_views *v, uint32_t row0, uint32_t rows) {
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    const uint64_t inj_dim = (uint64_t)DS4_N_HC * DS4_QWEN4_HC_CHUNKS * DS4_N_HC;
    v->R = g->R; v->inj = g->inj; v->blk = g->blk; v->bounce_out = g->tp_bounce_out;
    v->bounce_in = g->tp_bounce_in; v->ple_emb = g->ple_emb; v->mixed = g->mixed;
    v->vmixed = qwen4_half_rows_view(g->mixed, row0, rows, DS4_N_EMBD);
    const uint64_t stream_elem = ds4_gpu_tensor_is_stream_bf16(g->R) ? sizeof(uint16_t) : sizeof(float);
    v->vR = ds4_gpu_tensor_view(g->R, (uint64_t)row0 * hc_dim * stream_elem, (uint64_t)rows * hc_dim * stream_elem);
    v->vinj = qwen4_half_rows_view(g->inj, row0, rows, inj_dim);
    v->vblk = qwen4_half_rows_view(g->blk, row0, rows, DS4_N_EMBD);
    v->vout = g->tp_bounce_out ? qwen4_half_rows_view(g->tp_bounce_out, row0, rows, DS4_N_EMBD) : NULL;
    v->vin = g->tp_bounce_in ? qwen4_half_rows_view(g->tp_bounce_in, row0, rows, DS4_N_EMBD) : NULL;
    v->vple = g->ple_emb ? qwen4_half_rows_view(g->ple_emb, row0, rows, DS4_N_EMBD) : NULL;
    if (!v->vR || !v->vinj || !v->vblk || (g->tp_bounce_out && !v->vout) || (g->tp_bounce_in && !v->vin) ||
        !v->vmixed || (g->ple_emb && !v->vple)) return false;
    g->R = v->vR; g->inj = v->vinj; g->blk = v->vblk; if (g->tp_bounce_out) g->tp_bounce_out = v->vout;
    if (g->tp_bounce_in) g->tp_bounce_in = v->vin; g->mixed = v->vmixed; if (g->ple_emb) g->ple_emb = v->vple;
    return true;
}

static void qwen4_half_views_restore(ds4_qwen4_gpu_graph *g, qwen4_half_views *v) {
    g->R = v->R; g->inj = v->inj; g->blk = v->blk; g->tp_bounce_out = v->bounce_out;
    g->tp_bounce_in = v->bounce_in; g->ple_emb = v->ple_emb; g->mixed = v->mixed;
    ds4_gpu_tensor_free(v->vR); ds4_gpu_tensor_free(v->vinj); ds4_gpu_tensor_free(v->vblk);
    ds4_gpu_tensor_free(v->vout); ds4_gpu_tensor_free(v->vin); ds4_gpu_tensor_free(v->vple);
    ds4_gpu_tensor_free(v->vmixed);
    memset(v, 0, sizeof(*v));
}

static bool qwen4_graph_layer_halves(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     uint32_t il, uint32_t pos0, const uint32_t half_row0[2],
                                     const uint32_t half_n[2], uint64_t ffn_seq[2]) {
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t hc_dim = DS4_N_EMBD * DS4_N_HC;
    bool ok = true;
    for (int h = 0; ok && h < 2; h++) {
        qwen4_half_views v;
        const uint32_t T = half_n[h], p0 = pos0 + half_row0[h];
        if (!qwen4_half_views_set(g, &v, half_row0[h], T)) return false;
        if (ffn_seq[h]) {
            ok = qwen4_graph_tp_ffn_gate_finish(g, ffn_seq[h], T);
            ffn_seq[h] = 0;
            if (ok) ok = qwen4_graph_apply_steering_ffn(g, il - 1u, T);
            if (ok && h == 1 && g->dump_prompt_rows) qwen4_graph_dump_last_ffn(g, il - 1u, T);
        }
        if (ok && ds4_qwen4_layer_is_ple(il)) {
            const bool ple_same = qwen4_w10_on() && T > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = qwen4_gemv(g->ple_key, m, l->ple_key, g->ple_emb, T) &&
                 qwen4_gemv(g->ple_val, m, l->ple_value, g->ple_emb, T);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               T, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, m->map, m->size,
                                               l->ple_conv->abs_offset, l->ple_conv->type, T, hc_dim, DS4_N_PLE_CONV,
                                               DS4_N_PLE_NGRAM, NULL, 0u, NULL, 1u, NULL, 2u);
        }
        if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, T);
        if (ok) {
            ok = ds4_qwen4_layer_is_linear(il) ? qwen4_graph_linear(g, m, l, il, T)
                                               : qwen4_graph_attention(g, m, l, il, p0, T);
        }
        if (ok) ok = qwen4_graph_apply_steering_attn(g, il, T);
        if (ok && h == 1 && g->dump_prompt_rows) qwen4_graph_dump_last_attn(g, il, T);
        qwen4_half_views_restore(g, &v);
        if (!ok) fprintf(stderr, "ds4: Qwen3.8 prefill layer %u attention (half %d) encode failed\n", il, h);
    }
    for (int h = 0; ok && h < 2; h++) {
        qwen4_half_views v;
        const uint32_t T = half_n[h];
        if (!qwen4_half_views_set(g, &v, half_row0[h], T)) return false;
        ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) != 0;
        if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, T);
        if (ok) ok = qwen4_graph_moe(g, m, l, il, T);
        if (ok) ok = qwen4_graph_tp_ffn_gate_kick(g, il, T, &ffn_seq[h]);
        qwen4_half_views_restore(g, &v);
        if (!ok) fprintf(stderr, "ds4: Qwen3.8 prefill layer %u ffn (half %d) encode failed\n", il, h);
    }
    return ok;
}

static bool qwen4_graph_halves_finish(ds4_qwen4_gpu_graph *g, uint32_t il, const uint32_t half_row0[2],
                                      const uint32_t half_n[2], uint64_t ffn_seq[2]) {
    bool ok = true;
    for (int h = 0; ok && h < 2; h++) {
        if (!ffn_seq[h]) continue;
        qwen4_half_views v;
        if (!qwen4_half_views_set(g, &v, half_row0[h], half_n[h])) return false;
        ok = qwen4_graph_tp_ffn_gate_finish(g, ffn_seq[h], half_n[h]);
        ffn_seq[h] = 0;
        if (ok) ok = qwen4_graph_apply_steering_ffn(g, il, half_n[h]);
        if (ok && h == 1 && g->dump_prompt_rows) qwen4_graph_dump_last_ffn(g, il, half_n[h]);
        qwen4_half_views_restore(g, &v);
    }
    return ok;
}

static bool qwen4_tp_row_split_env(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_QWEN4_TP_ROW_SPLIT");
        on = !(env && strcmp(env, "0") == 0);
    }
    return on != 0;
}

static bool qwen4_tp_rows_own_first_env(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_QWEN4_TP_ROWS_OWN_FIRST");
        on = !(env && env[0] == '0');
    }
    return on != 0;
}

static bool qwen4_tp_rows_skew_env(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_QWEN4_TP_ROWS_SKEW");
        on = env && env[0] && env[0] != '0';
    }
    return on != 0;
}

static uint64_t qwen4_tp_rows_state_bytes(void) {
    return (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * sizeof(float);
}

static uint64_t qwen4_tp_rows_hist_bytes(void) {
    return (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM * sizeof(float);
}

static uint64_t qwen4_tp_rows_ple_bytes(void) {
    return (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC * sizeof(float);
}

static void qwen4_attn_rows_spans(uint32_t p0, uint32_t n, uint64_t off[4], uint64_t bytes[4]) {
    const uint64_t kvb = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
    const uint64_t ikb = (uint64_t)DS4_N_INDEXER_HEAD_DIM * sizeof(float);
    const uint64_t bkb = (uint64_t)DS4_N_INDEXER_HEAD_DIM * 2u;
    const uint64_t b0 = p0 / 4u, nb = (uint64_t)((p0 + n) / 4u) - b0;
    off[0] = off[1] = (uint64_t)p0 * kvb;
    off[2] = (uint64_t)p0 * ikb;
    off[3] = b0 * bkb;
    bytes[0] = bytes[1] = (uint64_t)n * kvb;
    bytes[2] = (uint64_t)n * ikb;
    bytes[3] = nb * bkb;
}

static uint64_t qwen4_tp_rows_attn_bytes(uint32_t p0, uint32_t n) {
    uint64_t off[4], bytes[4];
    qwen4_attn_rows_spans(p0, n, off, bytes);
    return bytes[0] + bytes[1] + bytes[2] + bytes[3];
}
#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_graph_tp_rows_alloc(ds4_qwen4_gpu_graph *g) {
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    const uint64_t sb = qwen4_tp_rows_state_bytes() + qwen4_tp_rows_hist_bytes();
    const uint64_t ab = qwen4_tp_rows_attn_bytes(0u, g->cap_tokens);
    bool ok = g->tp_world >= 2u && g->tp_world <= 8u && n_trunk <= DS4_MAX_LAYER;
    for (uint32_t il = 0; ok && il < n_trunk; il++) {
        if (ds4_qwen4_layer_is_linear(il)) {
            g->tp_rows_state_out[il] = ds4_gpu_tensor_alloc(sb);
            g->tp_rows_state_down[il] = ds4_gpu_tensor_alloc(sb);
            g->tp_rows_state_up[il] = ds4_gpu_tensor_alloc(sb);
            ok = g->tp_rows_state_out[il] && g->tp_rows_state_down[il] && g->tp_rows_state_up[il];
        } else {
            g->tp_rows_attn_out[il] = ds4_gpu_tensor_alloc(ab);
            g->tp_rows_attn_in[il] = ds4_gpu_tensor_alloc(ab * (g->tp_world - 1u));
            ok = g->tp_rows_attn_out[il] && g->tp_rows_attn_in[il];
        }
    }
    g->tp_rows_ready = ok;
    if (!ok) fprintf(stderr, "ds4: Qwen3.8 TP rows by rank: the hand-off buffers could not be allocated\n");
    return ok;
}

static bool qwen4_graph_tp_rows_table(const ds4_qwen4_gpu_graph *g, uint32_t T,
                                      uint32_t *row0, uint32_t *rows) {
    const uint32_t W = g->tp_world;
    if (W < 2u || W > 8u || T < 2u * QWEN4_ROWS_MIN) return false;
    if (!ds4_rows_table(W, T, QWEN4_ROWS_ALIGN, QWEN4_ROWS_MIN, row0, rows)) return false;
    const ds4_rows_plan *plan = ds4_rows_follow_plan(false);
    if (!plan) return true;
    uint32_t tail = W - 1u;
    if (ds4_rows_table_tail(W, T, QWEN4_ROWS_ALIGN, QWEN4_ROWS_MIN, plan, &tail, row0, rows)) return true;
    ds4_rows_follow_cut_by_launch(W, T, plan, "a rank under its rows floor");
    return ds4_rows_table(W, T, QWEN4_ROWS_ALIGN, QWEN4_ROWS_MIN, row0, rows);
}

static uint64_t qwen4_graph_tp_peer_gate(uint32_t il, uint32_t peer, uint32_t rows,
                                         const ds4_gpu_tensor *out, uint64_t out_bytes,
                                         ds4_gpu_tensor *in, uint64_t in_bytes) {
    return ds4_rows_peer_gate(il, peer, rows, out, out_bytes, in, in_bytes);
}

static bool qwen4_graph_tp_rows_trail(ds4_qwen4_gpu_graph *g, uint64_t seq, uint32_t il, uint32_t peer, uint32_t kind) {
    return ds4_rows_trail_push(&g->tp_rows_trail, seq, il, peer, kind);
}

static bool qwen4_graph_tp_attn_pack(ds4_qwen4_gpu_graph *g, uint32_t il, ds4_gpu_tensor *buf, uint64_t off,
                                     uint32_t p0, uint32_t n, bool pack) {
    ds4_gpu_tensor *caches[4] = { g->layer_k_cache[il], g->layer_v_cache[il], g->layer_ik_cache[il],
                                  g->layer_block_key[il] };
    uint64_t cache_off[4], bytes[4];
    qwen4_attn_rows_spans(p0, n, cache_off, bytes);
    for (int i = 0; i < 4; i++) {
        if (!bytes[i]) continue;
        const int ok = pack ? ds4_gpu_tensor_copy(buf, off, caches[i], cache_off[i], bytes[i])
                            : ds4_gpu_tensor_copy(caches[i], cache_off[i], buf, off, bytes[i]);
        if (!ok) return false;
        off += bytes[i];
    }
    return true;
}

static bool qwen4_rows_views_set(ds4_qwen4_gpu_graph *g, qwen4_rows_views *v, uint32_t row0, uint32_t rows) {
    v->mixed = g->mixed; v->blk = g->blk;
    v->vmixed = qwen4_half_rows_view(g->mixed, row0, rows, DS4_N_EMBD);
    v->vblk = qwen4_half_rows_view(g->blk, row0, rows, DS4_N_EMBD);
    if (!v->vmixed || !v->vblk) {
        ds4_gpu_tensor_free(v->vmixed); ds4_gpu_tensor_free(v->vblk);
        return false;
    }
    g->mixed = v->vmixed; g->blk = v->vblk;
    return true;
}

static void qwen4_rows_views_restore(ds4_qwen4_gpu_graph *g, qwen4_rows_views *v) {
    g->mixed = v->mixed; g->blk = v->blk;
    ds4_gpu_tensor_free(v->vmixed); ds4_gpu_tensor_free(v->vblk);
    memset(v, 0, sizeof(*v));
}

static bool qwen4_tp_rows_runs_experts(const ds4_qwen4_gpu_graph *g, uint32_t rank) {
    uint32_t first = 0, count = 0;
    ds4_tp_expert_prefill_range(rank, g->tp_world, DS4_N_EXPERT, &first, &count);
    return rank == 0u || g_qwen4_tp_split_shared || count != 0u;
}

static bool qwen4_tp_rows_every_rank_runs_experts(const ds4_qwen4_gpu_graph *g) {
    for (uint32_t r = 0; r < g->tp_world; r++)
        if (!qwen4_tp_rows_runs_experts(g, r)) return false;
    return true;
}

typedef struct {
    ds4_qwen4_gpu_graph *g;
    const ds4_model *m;
    const ds4_layer_weights *l;
    uint32_t il, own_rows;
    const uint32_t *row0, *rows;
    ds4_gpu_tensor *bounce_in;
} qwen4_rows_ffn_ctx;

static bool qwen4_rows_ffn_runs(void *ctx, uint32_t r) {
    return qwen4_tp_rows_runs_experts(((qwen4_rows_ffn_ctx *)ctx)->g, r);
}

static uint32_t qwen4_rows_ffn_rows(void *ctx, uint32_t r) {
    return ((qwen4_rows_ffn_ctx *)ctx)->rows[r];
}

static uint32_t qwen4_rows_ffn_gate_rows(void *ctx, uint32_t p, bool partial) {
    const qwen4_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    return !partial && p == (me == 0u ? 1u : 0u) ? c->own_rows : 1u;
}

static ds4_gpu_tensor *qwen4_rows_ffn_input(void *ctx, uint32_t r) {
    const qwen4_rows_ffn_ctx *c = ctx;
    return qwen4_half_rows_view(c->g->mixed, c->row0[r], c->rows[r], DS4_N_EMBD);
}

static bool qwen4_rows_ffn_experts(void *ctx, uint32_t r) {
    const qwen4_rows_ffn_ctx *c = ctx;
    qwen4_rows_views rv;
    if (!qwen4_rows_views_set(c->g, &rv, c->row0[r], c->rows[r])) return false;
    if (c->g->tp_rows_home_chunk && r == c->g->tp_rank && c->g->mixed_h_rows == c->rows[r])
        c->g->mixed_h_for = c->g->mixed;
    else c->g->mixed_h_rows = 0;
    const bool ok = qwen4_graph_moe(c->g, c->m, c->l, c->il, c->rows[r]);
    qwen4_rows_views_restore(c->g, &rv);
    if (!ok && r == c->g->tp_rank)
        fprintf(stderr, "ds4: Qwen3.8 prefill layer %u experts over rank %u's own rows encode failed\n", c->il, r);
    else if (!ok)
        fprintf(stderr, "ds4: Qwen3.8 prefill layer %u experts over rank %u's rows encode failed\n", c->il, r);
    return ok;
}

static ds4_gpu_tensor *qwen4_rows_ffn_partial_out(void *ctx, uint32_t r) {
    const qwen4_rows_ffn_ctx *c = ctx;
    return qwen4_half_rows_view(c->g->blk, c->row0[r], c->rows[r], DS4_N_EMBD);
}

static ds4_gpu_tensor *qwen4_rows_ffn_partial_in(void *ctx, uint32_t r) {
    const qwen4_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t row_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_view(c->bounce_in, (uint64_t)(r < me ? r : r - 1u) * c->g->cap_tokens * row_bytes,
                               (uint64_t)c->own_rows * row_bytes);
}

static ds4_rows_ffn_ops qwen4_rows_ffn_ops(qwen4_rows_ffn_ctx *c) {
    const uint64_t row_bytes = (uint64_t)DS4_N_EMBD * sizeof(float);
    return (ds4_rows_ffn_ops){
        .ctx = c, .world = c->g->tp_world, .me = c->g->tp_rank, .own_partial_without_experts = true,
        .rows_home = ds4_tp_prefill_rows_home(),
        .order = qwen4_tp_rows_own_first_env() ? DS4_ROWS_FFN_RANK_ORDER : DS4_ROWS_FFN_PEERS_FIRST,
        .input_row_bytes = row_bytes, .partial_row_bytes = row_bytes, .tail_min_rows = 32u,
        .runs_experts = qwen4_rows_ffn_runs, .rows_of = qwen4_rows_ffn_rows, .gate_rows = qwen4_rows_ffn_gate_rows,
        .input_view = qwen4_rows_ffn_input, .experts = qwen4_rows_ffn_experts,
        .partial_out = qwen4_rows_ffn_partial_out, .partial_in = qwen4_rows_ffn_partial_in,
    };
}

static bool qwen4_graph_rows_sum_own(ds4_qwen4_gpu_graph *g, const qwen4_half_views *v, uint32_t On,
                                     uint64_t *part_seq, bool after_ffn) {
    qwen4_rows_ffn_ctx c = {.g = g, .own_rows = On, .bounce_in = v->bounce_in};
    const ds4_rows_ffn_ops o = qwen4_rows_ffn_ops(&c);
    bool any = false;
    for (uint32_t p = 0; p < g->tp_world; p++) if (p != g->tp_rank && part_seq[p]) any = true;
    if (!any) return !(after_ffn && ds4_tp_prefill_rows_home()) ||
                  ds4_gpu_qwen4_hc_combine_tensor(v->vR, v->vblk, v->vinj, On, DS4_N_EMBD, DS4_N_HC) != 0;
    return ds4_rows_ffn_sum(&o, v->vblk, On * DS4_N_EMBD, part_seq) &&
           ds4_gpu_qwen4_hc_combine_tensor(v->vR, v->vblk, v->vinj, On, DS4_N_EMBD, DS4_N_HC) != 0;
}

static bool qwen4_graph_linear_rows_scan(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t T, uint64_t wait_seq, const ds4_gpu_tensor *down) {
    const uint32_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t sb = qwen4_tp_rows_state_bytes(), hb = qwen4_tp_rows_hist_bytes();
    const bool bracket = g->tp_rows_home_chunk || qwen4_w10_on();
    if (bracket) qwen4_mixed_bracket(g, T);
    const bool gated = qwen4_gemv(g->qkv, m, l->lin_qkv, g->mixed, T) && qwen4_gemv(g->z, m, l->lin_gate, g->mixed, T);
    if (bracket) ds4_gpu_core_mm_same_input(0);
    if (!gated) return false;
    const bool fused = qwen4_graph_fused(g, T);
    if (!fused && !(qwen4_gemv(g->ga, m, l->lin_alpha, g->mixed, T) && qwen4_gemv(g->gb, m, l->lin_beta, g->mixed, T)))
        return false;
    if (wait_seq) {
        if (!ds4_gpu_tp_big_gate_wait_seq(wait_seq)) return false;
        if (!ds4_gpu_tensor_copy(g->layer_lin_state[il], 0, down, 0, sb) ||
            !ds4_gpu_tensor_copy(g->layer_lin_hist[il], 0, down, sb, hb)) return false;
    }
    bool ok;
    if (fused) {
        ok = qwen4_graph_gdn_front(g, m, l, il, T, NULL, NULL, NULL);
    } else {
        ok = ds4_gpu_qwen4_conv_stream_tensor(g->qkv, g->layer_lin_hist[il], m->map, m->size, l->lin_conv->abs_offset,
                                              T, conv_dim, DS4_N_LIN_CONV, true) &&
             ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size, l->lin_a->abs_offset,
                                           l->lin_dt_bias->abs_offset, T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                                           DS4_N_LIN_HEAD_DIM);
    }
    if (ok) {
        ok = ds4_gpu_qwen4_gdn_scan_tensor(g->lin_o, g->layer_lin_state[il], g->qkv, g->ga, g->gb, T,
                                           DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM,
                                           NULL, 0u, NULL, 1u, NULL, 2u) != 0;
    }
    return ok;
}

static bool qwen4_graph_rows_state_pack(ds4_qwen4_gpu_graph *g, uint32_t il) {
    const uint64_t sb = qwen4_tp_rows_state_bytes(), hb = qwen4_tp_rows_hist_bytes();
    return ds4_gpu_tensor_copy(g->tp_rows_state_out[il], 0, g->layer_lin_state[il], 0, sb) != 0 &&
           ds4_gpu_tensor_copy(g->tp_rows_state_out[il], sb, g->layer_lin_hist[il], 0, hb) != 0;
}

static bool qwen4_attn_row_dots(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                const ds4_layer_weights *l, uint32_t T) {
    ds4_gpu_tensor *outs[4] = { g->kp, g->vp, g->iq, g->ik };
    const uint64_t offs[4] = { l->attn_k->abs_offset, l->attn_v->abs_offset,
                               l->indexer_q_proj->abs_offset, l->indexer_k_proj->abs_offset };
    const uint32_t types[4] = { l->attn_k->type, l->attn_v->type, l->indexer_q_proj->type, l->indexer_k_proj->type };
    const uint32_t nrows[4] = { (uint32_t)l->attn_k->dim[1], (uint32_t)l->attn_v->dim[1],
                                (uint32_t)l->indexer_q_proj->dim[1], (uint32_t)l->indexer_k_proj->dim[1] };
    return ds4_gpu_qwen4_multi_gemv_tensor(g->mixed, T, DS4_N_EMBD, 4, outs, m->map, m->size, offs, types, nrows) != 0;
}

static bool qwen4_attn_projections(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                   uint32_t T, bool row_dot) {
    if (!qwen4_gemv(g->qg, m, l->attn_q, g->mixed, T)) return false;
    if (!row_dot) {
        return qwen4_gemv(g->kp, m, l->attn_k, g->mixed, T) &&
               qwen4_gemv(g->vp, m, l->attn_v, g->mixed, T) &&
               qwen4_gemv(g->iq, m, l->indexer_q_proj, g->mixed, T) &&
               qwen4_gemv(g->ik, m, l->indexer_k_proj, g->mixed, T);
    }
    return qwen4_attn_row_dots(g, m, l, T);
}

static bool qwen4_graph_attention_rows_own(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                           uint32_t il, uint32_t p0, uint32_t T, uint32_t *n_blocks_out) {
    const bool bracket = g->tp_rows_home_chunk || qwen4_w10_on();
    if (bracket) qwen4_mixed_bracket(g, T);
    const bool ok = qwen4_attn_projections(g, m, l, T, qwen4_graph_fused(g, T));
    if (bracket) ds4_gpu_core_mm_same_input(0);
    if (!ok) return false;
    const uint32_t ratio = 4u, last = p0 + T - 1u;
    if (!ds4_gpu_qwen4_attn_prep_tensor(g->q, g->gate, g->layer_k_cache[il], g->layer_v_cache[il], g->iqn,
                                        g->layer_ik_cache[il], g->qg, g->kp, g->vp, g->iq, g->ik, g->pos3,
                                        m->map, m->size, l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                        l->indexer_q_norm->abs_offset, T, qwen4_attn_heads(g), DS4_N_HEAD_KV,
                                        DS4_N_HEAD_DIM, DS4_N_ROT, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                        p0, g->ctx_cap, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) {
        return false;
    }
    const uint32_t first_block = p0 / ratio;
    const uint32_t n_blocks_after = (last + 1u) / ratio;
    if (n_blocks_after > first_block &&
        !ds4_gpu_qwen4_idx_block_key_tensor(g->layer_block_key[il], g->layer_ik_cache[il], g->pos3, m->map, m->size,
                                            l->indexer_k_norm->abs_offset, first_block,
                                            n_blocks_after - first_block, ratio, DS4_N_INDEXER_HEAD_DIM,
                                            DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) {
        return false;
    }
    *n_blocks_out = n_blocks_after;
    return true;
}

static bool qwen4_graph_attention_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                       uint32_t il, uint32_t p0, uint32_t T, uint32_t chunk_pos0,
                                       const uint32_t *row0, const uint32_t *rows) {
    uint32_t n_blocks_after = 0;
    if (!qwen4_graph_attention_rows_own(g, m, l, il, p0, T, &n_blocks_after)) return false;
    const uint32_t W = g->tp_world, me = g->tp_rank;
    ds4_gpu_tensor *out = g->tp_rows_attn_out[il], *in = g->tp_rows_attn_in[il];
    const uint64_t in_cap = qwen4_tp_rows_attn_bytes(0u, g->cap_tokens);
    const uint64_t out_bytes = qwen4_tp_rows_attn_bytes(p0, T);
    if (!qwen4_graph_tp_attn_pack(g, il, out, 0, p0, T, true)) return false;
    uint64_t seqs[8] = { 0 };
    for (uint32_t p = 0; p < W; p++) {
        if (p == me) continue;
        const uint64_t at = (uint64_t)(p < me ? p : p - 1u) * in_cap;
        const uint64_t in_bytes = qwen4_tp_rows_attn_bytes(chunk_pos0 + row0[p], rows[p]);
        ds4_gpu_tensor *dst = ds4_gpu_tensor_view(in, at, in_bytes);
        if (!dst) return false;
        seqs[p] = qwen4_graph_tp_peer_gate(il, p, 1u, out, out_bytes, dst, in_bytes);
        ds4_gpu_tensor_free(dst);
        if (!seqs[p]) return false;
    }
    for (uint32_t p = 0; p < me; p++) {
        if (!ds4_gpu_tp_big_gate_wait_seq(seqs[p])) return false;
        if (!qwen4_graph_tp_attn_pack(g, il, in, (uint64_t)p * in_cap, chunk_pos0 + row0[p], rows[p], false))
            return false;
    }
    for (uint32_t p = me + 1u; p < W; p++)
        if (!qwen4_graph_tp_rows_trail(g, seqs[p], il, p, QWEN4_ROWS_TRAIL_ATTN)) return false;
    if (!qwen4_graph_attention_core(g, il, g->q, g->gate, g->iqn, g->attn_o, n_blocks_after, p0, T)) return false;
    return qwen4_graph_out_proj(g, m, l->attn_output, g->attn_o, T);
}

static bool qwen4_graph_rows_ffn(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                 uint32_t il, const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    qwen4_rows_ffn_ctx c = {.g = g, .m = m, .l = l, .il = il, .own_rows = rows[g->tp_rank],
                            .row0 = row0, .rows = rows, .bounce_in = g->tp_bounce_in};
    const ds4_rows_ffn_ops o = qwen4_rows_ffn_ops(&c);
    return ds4_rows_ffn(il, &o, part_seq);
}

bool qwen4_graph_layer_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   uint32_t il, uint32_t pos0,
                                   const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t W = g->tp_world, me = g->tp_rank, E = DS4_N_EMBD, hc_dim = E * DS4_N_HC;
    const uint32_t O0 = row0[me], On = rows[me], p0 = pos0 + O0;
    bool ok = true;
    qwen4_half_views v;
    if (!qwen4_half_views_set(g, &v, O0, On)) return false;
    ok = qwen4_graph_rows_sum_own(g, &v, On, part_seq, il > g->layer_start);
    if (ok && il > g->layer_start) {
        ok = qwen4_graph_apply_steering_ffn(g, il - 1u, On);
        if (ok && me == W - 1u && g->dump_prompt_rows) qwen4_graph_dump_last_ffn(g, il - 1u, On);
    }
    if (ok && ds4_qwen4_layer_is_ple(il)) {
        const uint64_t pb = qwen4_tp_rows_ple_bytes();
        if (me > 0u) {
            const uint64_t seq = qwen4_graph_tp_peer_gate(il, me - 1u, 1u, NULL, 0, g->ple_hist, pb);
            ok = seq != 0 && ds4_gpu_tp_big_gate_wait_seq(seq) != 0;
        }
        if (ok) {
            const bool ple_same = qwen4_w10_on() && On > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = qwen4_gemv(g->ple_key, m, l->ple_key, g->ple_emb, On) &&
                 qwen4_gemv(g->ple_val, m, l->ple_value, g->ple_emb, On);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               On, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, m->map, m->size,
                                               l->ple_conv->abs_offset, l->ple_conv->type, On, hc_dim, DS4_N_PLE_CONV,
                                               DS4_N_PLE_NGRAM, NULL, 0u, NULL, 1u, NULL, 2u);
        }
        if (ok && me + 1u < W) ok = qwen4_graph_tp_peer_gate(il, me + 1u, 1u, g->ple_hist, pb, NULL, 0) != 0;
        for (uint32_t p = 0; ok && p < W; p++) {
            if (p == me) continue;
            uint64_t seq = 0;
            if (me == W - 1u) seq = qwen4_graph_tp_peer_gate(il, p, 1u, g->ple_hist, pb, NULL, 0);
            else if (p == W - 1u) seq = qwen4_graph_tp_peer_gate(il, p, 1u, NULL, 0, g->ple_hist, pb);
            else continue;
            ok = qwen4_graph_tp_rows_trail(g, seq, il, p, QWEN4_ROWS_TRAIL_PLE);
        }
    }
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, On);
    if (ok) {
        if (ds4_qwen4_layer_is_linear(il)) {
            const uint64_t sb = qwen4_tp_rows_state_bytes(), hb = qwen4_tp_rows_hist_bytes();
            uint64_t down = 0;
            ok = ds4_rows_chain_receive(il, me, g->tp_rows_state_down[il], sb + hb, &down) &&
                 qwen4_graph_linear_rows_scan(g, m, l, il, On, down, g->tp_rows_state_down[il]) &&
                 qwen4_graph_rows_state_pack(g, il) &&
                 ds4_rows_chain_send(il, W, me, g->tp_rows_state_out[il], g->tp_rows_state_up[il], sb + hb,
                                     &g->tp_rows_trail, QWEN4_ROWS_TRAIL_STATE) &&
                 qwen4_graph_gated_out(g, m, l, On);
        } else {
            ok = qwen4_graph_attention_rows(g, m, l, il, p0, On, pos0, row0, rows);
        }
    }
    if (ok) ok = qwen4_graph_apply_steering_attn(g, il, On);
    if (ok && me == W - 1u && g->dump_prompt_rows) qwen4_graph_dump_last_attn(g, il, On);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, On, E, DS4_N_HC) != 0;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, On);
    qwen4_half_views_restore(g, &v);
    if (!ok) {
        fprintf(stderr, "ds4: Qwen3.8 prefill layer %u rows %u..%u (rank %u) encode failed\n", il, O0, O0 + On, me);
        return false;
    }
    g->tp_rows_experts = true;
    ok = qwen4_graph_rows_ffn(g, m, l, il, row0, rows, part_seq);
    g->tp_rows_experts = false;
    return ok;
}

static bool qwen4_graph_layer_rows_skew(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                        uint32_t il, uint32_t pos0,
                                        const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t me = g->tp_rank, E = DS4_N_EMBD, hc_dim = E * DS4_N_HC;
    const uint32_t O0 = row0[me], On = rows[me], p0 = pos0 + O0;
    const uint64_t row_bytes = (uint64_t)E * sizeof(float);
    const bool prev = il > g->layer_start, ple = ds4_qwen4_layer_is_ple(il), linear = ds4_qwen4_layer_is_linear(il);
    const uint64_t pb = qwen4_tp_rows_ple_bytes(), sb = qwen4_tp_rows_state_bytes(), hb = qwen4_tp_rows_hist_bytes();
    if (g->tp_world != 2u) return false;
    bool ok = true;
    uint64_t ple_down = 0, h_down = 0, mix0 = 0;
    qwen4_half_views v;
    if (me == 1u) {
        if (ple) ok = (ple_down = qwen4_graph_tp_peer_gate(il, 0u, 1u, NULL, 0, g->ple_hist, pb)) != 0;
        if (ok && linear) {
            ok = (h_down = qwen4_graph_tp_peer_gate(il, 0u, 1u, NULL, 0, g->tp_rows_state_down[il], sb + hb)) != 0;
        } else if (ok) {
            const uint64_t in_bytes = qwen4_tp_rows_attn_bytes(pos0 + row0[0], rows[0]);
            ds4_gpu_tensor *dst = ds4_gpu_tensor_view(g->tp_rows_attn_in[il], 0, in_bytes);
            h_down = dst ? qwen4_graph_tp_peer_gate(il, 0u, 1u, NULL, 0, dst, in_bytes) : 0;
            ds4_gpu_tensor_free(dst);
            ok = h_down != 0;
        }
        if (ok) {
            ds4_gpu_tensor *in = qwen4_half_rows_view(g->mixed, row0[0], rows[0], E);
            mix0 = in ? qwen4_graph_tp_peer_gate(il, 0u, 1u, NULL, 0, in, (uint64_t)rows[0] * row_bytes) : 0;
            ds4_gpu_tensor_free(in);
            ok = mix0 != 0;
        }
        if (ok && prev) {
            ds4_gpu_tensor *out = qwen4_half_rows_view(g->mixed, O0, On, E);
            ok = out && qwen4_graph_tp_peer_gate(il, 0u, On, out, (uint64_t)On * row_bytes, NULL, 0) != 0;
            ds4_gpu_tensor_free(out);
        }
        if (ok && prev) {
            ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->tp_bounce_in, 0, (uint64_t)On * row_bytes);
            part_seq[0] = in ? qwen4_graph_tp_peer_gate(il, 0u, 1u, NULL, 0, in, (uint64_t)On * row_bytes) : 0;
            ds4_gpu_tensor_free(in);
            ok = part_seq[0] != 0;
        }
        if (ok) ok = qwen4_half_views_set(g, &v, O0, On);
        if (ok) {
            ok = qwen4_graph_rows_sum_own(g, &v, On, part_seq, prev);
            if (ok && prev) ok = qwen4_graph_apply_steering_ffn(g, il - 1u, On);
            if (ok && prev && g->dump_prompt_rows) qwen4_graph_dump_last_ffn(g, il - 1u, On);
            qwen4_half_views_restore(g, &v);
        }
        if (ok) ok = ds4_gpu_tp_big_gate_wait_seq(mix0) != 0;
        if (ok) {
            qwen4_rows_views rv;
            ok = qwen4_rows_views_set(g, &rv, row0[0], rows[0]);
            if (ok) {
                ok = qwen4_graph_moe(g, m, l, il, rows[0]);
                qwen4_rows_views_restore(g, &rv);
            }
        }
        if (ok) {
            ds4_gpu_tensor *out = qwen4_half_rows_view(g->blk, row0[0], rows[0], E);
            ok = out && qwen4_graph_tp_peer_gate(il, 0u, 1u, out, (uint64_t)rows[0] * row_bytes, NULL, 0) != 0;
            ds4_gpu_tensor_free(out);
        }
        if (ok) ok = qwen4_half_views_set(g, &v, O0, On);
        if (!ok) return false;
        if (ple) {
            ok = ds4_gpu_tp_big_gate_wait_seq(ple_down) != 0;
            const bool ple_same = ok && qwen4_w10_on() && On > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = ok && qwen4_gemv(g->ple_key, m, l->ple_key, g->ple_emb, On) &&
                       qwen4_gemv(g->ple_val, m, l->ple_value, g->ple_emb, On);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               On, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, m->map, m->size,
                                               l->ple_conv->abs_offset, l->ple_conv->type, On, hc_dim, DS4_N_PLE_CONV,
                                               DS4_N_PLE_NGRAM, NULL, 0u, NULL, 1u, NULL, 2u);
            if (ok) ok = qwen4_graph_tp_peer_gate(il, 0u, 1u, g->ple_hist, pb, NULL, 0) != 0;
        }
        if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, On);
        if (ok && linear) {
            ok = qwen4_graph_linear_rows_scan(g, m, l, il, On, h_down, g->tp_rows_state_down[il]) &&
                 qwen4_graph_rows_state_pack(g, il) &&
                 qwen4_graph_tp_peer_gate(il, 0u, 1u, g->tp_rows_state_out[il], sb + hb, NULL, 0) != 0 &&
                 qwen4_graph_gated_out(g, m, l, On);
        } else if (ok) {
            uint32_t n_blocks_after = 0;
            ds4_gpu_tensor *out = g->tp_rows_attn_out[il];
            const uint64_t out_bytes = qwen4_tp_rows_attn_bytes(p0, On);
            ok = qwen4_graph_attention_rows_own(g, m, l, il, p0, On, &n_blocks_after) &&
                 qwen4_graph_tp_attn_pack(g, il, out, 0, p0, On, true) &&
                 ds4_gpu_tp_big_gate_wait_seq(h_down) != 0 &&
                 qwen4_graph_tp_attn_pack(g, il, g->tp_rows_attn_in[il], 0, pos0 + row0[0], rows[0], false) &&
                 qwen4_graph_attention_core(g, il, g->q, g->gate, g->iqn, g->attn_o, n_blocks_after, p0, On) &&
                 qwen4_graph_out_proj(g, m, l->attn_output, g->attn_o, On);
            if (ok) ok = qwen4_graph_tp_peer_gate(il, 0u, 1u, out, out_bytes, NULL, 0) != 0;
        }
    } else {
        ok = qwen4_half_views_set(g, &v, O0, On);
        if (!ok) return false;
        ok = qwen4_graph_rows_sum_own(g, &v, On, part_seq, prev);
        if (ok && prev) ok = qwen4_graph_apply_steering_ffn(g, il - 1u, On);
        if (ok && ple) {
            const bool ple_same = qwen4_w10_on() && On > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = qwen4_gemv(g->ple_key, m, l->ple_key, g->ple_emb, On) &&
                 qwen4_gemv(g->ple_val, m, l->ple_value, g->ple_emb, On);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               On, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, m->map, m->size,
                                               l->ple_conv->abs_offset, l->ple_conv->type, On, hc_dim, DS4_N_PLE_CONV,
                                               DS4_N_PLE_NGRAM, NULL, 0u, NULL, 1u, NULL, 2u);
            if (ok) ok = qwen4_graph_tp_peer_gate(il, 1u, 1u, g->ple_hist, pb, NULL, 0) != 0;
        }
        if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, On);
        if (ok && linear) {
            ok = qwen4_graph_linear_rows_scan(g, m, l, il, On, 0, NULL) &&
                 qwen4_graph_rows_state_pack(g, il) &&
                 qwen4_graph_tp_peer_gate(il, 1u, 1u, g->tp_rows_state_out[il], sb + hb, NULL, 0) != 0 &&
                 qwen4_graph_gated_out(g, m, l, On);
        } else if (ok) {
            uint32_t n_blocks_after = 0;
            ds4_gpu_tensor *out = g->tp_rows_attn_out[il];
            const uint64_t out_bytes = qwen4_tp_rows_attn_bytes(p0, On);
            ok = qwen4_graph_attention_rows_own(g, m, l, il, p0, On, &n_blocks_after) &&
                 qwen4_graph_tp_attn_pack(g, il, out, 0, p0, On, true);
            if (ok) ok = qwen4_graph_tp_peer_gate(il, 1u, 1u, out, out_bytes, NULL, 0) != 0;
            if (ok) ok = qwen4_graph_attention_core(g, il, g->q, g->gate, g->iqn, g->attn_o, n_blocks_after, p0, On) &&
                         qwen4_graph_out_proj(g, m, l->attn_output, g->attn_o, On);
        }
    }
    if (ok) ok = qwen4_graph_apply_steering_attn(g, il, On);
    if (ok && me == 1u && g->dump_prompt_rows) qwen4_graph_dump_last_attn(g, il, On);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, On, E, DS4_N_HC) != 0;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, On);
    qwen4_half_views_restore(g, &v);
    if (!ok) {
        fprintf(stderr, "ds4: Qwen3.8 skewed prefill layer %u rows %u..%u (rank %u) encode failed\n", il, O0, O0 + On, me);
        return false;
    }
    if (me == 0u) {
        ds4_gpu_tensor *out = qwen4_half_rows_view(g->mixed, O0, On, E);
        ok = out && qwen4_graph_tp_peer_gate(il, 1u, On, out, (uint64_t)On * row_bytes, NULL, 0) != 0;
        ds4_gpu_tensor_free(out);
    }
    if (ok) {
        qwen4_rows_views rv;
        ok = qwen4_rows_views_set(g, &rv, O0, On);
        if (ok) {
            ok = qwen4_graph_moe(g, m, l, il, On);
            qwen4_rows_views_restore(g, &rv);
        }
    }
    if (ok && me == 0u) {
        if (prev) {
            const ds4_layer_weights *lp = &w->layer[il - 1u];
            ds4_gpu_tensor *in = qwen4_half_rows_view(g->mixed, row0[1], rows[1], E);
            const uint64_t mix1 = in ? qwen4_graph_tp_peer_gate(il, 1u, 1u, NULL, 0, in, (uint64_t)rows[1] * row_bytes) : 0;
            ds4_gpu_tensor_free(in);
            ok = mix1 != 0 && ds4_gpu_tp_big_gate_wait_seq(mix1) != 0;
            if (ok) {
                qwen4_rows_views rv;
                ok = qwen4_rows_views_set(g, &rv, row0[1], rows[1]);
                if (ok) {
                    ok = qwen4_graph_moe(g, m, lp, il - 1u, rows[1]);
                    qwen4_rows_views_restore(g, &rv);
                }
            }
            if (ok) {
                ds4_gpu_tensor *out = qwen4_half_rows_view(g->blk, row0[1], rows[1], E);
                ok = out && qwen4_graph_tp_peer_gate(il, 1u, 1u, out, (uint64_t)rows[1] * row_bytes, NULL, 0) != 0;
                ds4_gpu_tensor_free(out);
            }
        }
        if (ok) {
            ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->tp_bounce_in, 0, (uint64_t)On * row_bytes);
            part_seq[1] = in ? qwen4_graph_tp_peer_gate(il, 1u, 1u, NULL, 0, in, (uint64_t)On * row_bytes) : 0;
            ds4_gpu_tensor_free(in);
            ok = part_seq[1] != 0;
        }
        if (ok && ple) {
            const uint64_t seq = qwen4_graph_tp_peer_gate(il, 1u, 1u, NULL, 0, g->ple_hist, pb);
            ok = qwen4_graph_tp_rows_trail(g, seq, il, 1u, QWEN4_ROWS_TRAIL_PLE);
        }
        if (ok && linear) {
            const uint64_t seq = qwen4_graph_tp_peer_gate(il, 1u, 1u, NULL, 0, g->tp_rows_state_up[il], sb + hb);
            ok = qwen4_graph_tp_rows_trail(g, seq, il, 1u, QWEN4_ROWS_TRAIL_STATE);
        } else if (ok) {
            const uint64_t in_cap = qwen4_tp_rows_attn_bytes(0u, g->cap_tokens);
            const uint64_t in_bytes = qwen4_tp_rows_attn_bytes(pos0 + row0[1], rows[1]);
            ds4_gpu_tensor *dst = ds4_gpu_tensor_view(g->tp_rows_attn_in[il], 0, in_bytes);
            const uint64_t seq = dst ? qwen4_graph_tp_peer_gate(il, 1u, 1u, NULL, 0, dst, in_bytes) : 0;
            ds4_gpu_tensor_free(dst);
            (void)in_cap;
            ok = qwen4_graph_tp_rows_trail(g, seq, il, 1u, QWEN4_ROWS_TRAIL_ATTN);
        }
    }
    if (!ok) fprintf(stderr, "ds4: Qwen3.8 skewed prefill layer %u (rank %u) experts or gates failed\n", il, me);
    return ok;
}

static bool qwen4_graph_rows_skew_finish(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                         uint32_t il_last, const uint32_t *row0, const uint32_t *rows,
                                         uint64_t *part_seq) {
    const uint32_t me = g->tp_rank, E = DS4_N_EMBD;
    const uint64_t row_bytes = (uint64_t)E * sizeof(float);
    const uint32_t O0 = row0[me], On = rows[me];
    bool ok = true;
    if (me == 1u) {
        ds4_gpu_tensor *out = qwen4_half_rows_view(g->mixed, O0, On, E);
        ok = out && qwen4_graph_tp_peer_gate(il_last, 0u, On, out, (uint64_t)On * row_bytes, NULL, 0) != 0;
        ds4_gpu_tensor_free(out);
        if (ok) {
            ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->tp_bounce_in, 0, (uint64_t)On * row_bytes);
            part_seq[0] = in ? qwen4_graph_tp_peer_gate(il_last, 0u, 1u, NULL, 0, in, (uint64_t)On * row_bytes) : 0;
            ds4_gpu_tensor_free(in);
            ok = part_seq[0] != 0;
        }
        return ok;
    }
    ds4_gpu_tensor *in = qwen4_half_rows_view(g->mixed, row0[1], rows[1], E);
    const uint64_t mix1 = in ? qwen4_graph_tp_peer_gate(il_last, 1u, 1u, NULL, 0, in, (uint64_t)rows[1] * row_bytes) : 0;
    ds4_gpu_tensor_free(in);
    ok = mix1 != 0 && ds4_gpu_tp_big_gate_wait_seq(mix1) != 0;
    if (ok) {
        qwen4_rows_views rv;
        ok = qwen4_rows_views_set(g, &rv, row0[1], rows[1]);
        if (ok) {
            ok = qwen4_graph_moe(g, m, &w->layer[il_last], il_last, rows[1]);
            qwen4_rows_views_restore(g, &rv);
        }
    }
    if (ok) {
        ds4_gpu_tensor *out = qwen4_half_rows_view(g->blk, row0[1], rows[1], E);
        ok = out && qwen4_graph_tp_peer_gate(il_last, 1u, 1u, out, (uint64_t)rows[1] * row_bytes, NULL, 0) != 0;
        ds4_gpu_tensor_free(out);
    }
    return ok;
}

static bool qwen4_graph_rows_finish(ds4_qwen4_gpu_graph *g, uint32_t il_last, uint32_t pos0, uint32_t T,
                                    const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    const uint32_t W = g->tp_world, me = g->tp_rank, hc_dim = DS4_N_EMBD * DS4_N_HC;
    const uint32_t O0 = row0[me], On = rows[me];
    qwen4_half_views v;
    if (!qwen4_half_views_set(g, &v, O0, On)) return false;
    bool ok = qwen4_graph_rows_sum_own(g, &v, On, part_seq, true);
    if (ok) ok = qwen4_graph_apply_steering_ffn(g, il_last, On);
    if (ok && me == W - 1u && g->dump_prompt_rows) qwen4_graph_dump_last_ffn(g, il_last, On);
    qwen4_half_views_restore(g, &v);
    const uint64_t sb = qwen4_tp_rows_state_bytes(), hb = qwen4_tp_rows_hist_bytes();
    const uint64_t in_cap = qwen4_tp_rows_attn_bytes(0u, g->cap_tokens);
    for (uint32_t i = 0; ok && i < g->tp_rows_trail.n; i++) {
        const uint32_t il = g->tp_rows_trail.item[i].il, p = g->tp_rows_trail.item[i].peer;
        ok = ds4_gpu_tp_big_gate_wait_seq(g->tp_rows_trail.item[i].seq) != 0;
        if (!ok) break;
        switch (g->tp_rows_trail.item[i].kind) {
        case QWEN4_ROWS_TRAIL_STATE:
            if (me != W - 1u)
                ok = ds4_gpu_tensor_copy(g->layer_lin_state[il], 0, g->tp_rows_state_up[il], 0, sb) != 0 &&
                     ds4_gpu_tensor_copy(g->layer_lin_hist[il], 0, g->tp_rows_state_up[il], sb, hb) != 0;
            break;
        case QWEN4_ROWS_TRAIL_ATTN:
            ok = qwen4_graph_tp_attn_pack(g, il, g->tp_rows_attn_in[il],
                                          (uint64_t)(p < me ? p : p - 1u) * in_cap,
                                          pos0 + row0[p], rows[p], false);
            break;
        default:
            break;
        }
    }
    g->tp_rows_trail.n = 0;
    if (!ok) return false;
    ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->R, (uint64_t)(T - 1u) * hc_dim * sizeof(float),
                                               (uint64_t)hc_dim * sizeof(float));
    if (!last) return false;
    for (uint32_t p = 0; ok && p < W; p++) {
        if (p == me) continue;
        uint64_t seq = 0;
        if (me == W - 1u) seq = qwen4_graph_tp_peer_gate(il_last, p, 1u, last, (uint64_t)hc_dim * sizeof(float), NULL, 0);
        else if (p == W - 1u) seq = qwen4_graph_tp_peer_gate(il_last, p, 1u, NULL, 0, last, (uint64_t)hc_dim * sizeof(float));
        else continue;
        ok = seq != 0 && ds4_gpu_tp_big_gate_wait_seq(seq) != 0;
    }
    ds4_gpu_tensor_free(last);
    return ok;
}
#endif
#ifdef DS4_HAS_QWEN4_METAL
#else
static bool qwen4_graph_tp_rows_alloc(ds4_qwen4_gpu_graph *g) { (void)g; return false; }

static bool qwen4_graph_tp_rows_table(const ds4_qwen4_gpu_graph *g, uint32_t T, uint32_t *row0, uint32_t *rows) {
    (void)g; (void)T; (void)row0; (void)rows; return false;
}

static bool qwen4_tp_rows_every_rank_runs_experts(const ds4_qwen4_gpu_graph *g) {
    (void)g; return true;
}

bool qwen4_graph_layer_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   uint32_t il, uint32_t pos0,
                                   const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    (void)g; (void)m; (void)w; (void)il; (void)pos0; (void)T; (void)row0; (void)rows; (void)part_seq; return false;
}

static bool qwen4_graph_rows_finish(ds4_qwen4_gpu_graph *g, uint32_t il_last, uint32_t pos0, uint32_t T,
                                    const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq) {
    (void)g; (void)il_last; (void)pos0; (void)T; (void)row0; (void)rows; (void)part_seq; return false;
}
#endif
static bool qwen4_graph_tp_bind(ds4_qwen4_gpu_graph *g, const ds4_engine *e) {
    if (!e->tp.active) return true;
    const uint32_t world = ds4_tp_world(e->tp.ctx);
    const uint32_t rank = (uint32_t)e->tp.rank;
    if (world < 2u || rank >= world) return false;
    if (e->tp.qwen4_shard_world &&
        (e->tp.qwen4_shard_world != world || e->tp.qwen4_shard_rank != rank)) {
        fprintf(stderr, "ds4: Qwen3.8 mapped the experts of rank %u of %u but was assigned rank %u of %u\n",
                e->tp.qwen4_shard_rank, e->tp.qwen4_shard_world, rank, world);
        return false;
    }
    if (g_qwen4_tp_plan_world && g_qwen4_tp_plan_world != world) {
        fprintf(stderr, "ds4: Qwen3.8 was planned for a tensor world of %u and joined one of %u; "
                        "start the worker with --tp-workers %u\n",
                g_qwen4_tp_plan_world, world, world);
        return false;
    }
    g->tp_world = world;
    g->tp_rank = rank;
    qwen4_tp_expert_range(rank, world, DS4_N_EXPERT, &g->tp_expert_first, &g->tp_expert_count);
    g->tp_attn_split = g_qwen4_tp_split_attn;
    if (g->tp_attn_split) {
        const uint32_t group = DS4_N_HEAD / DS4_N_HEAD_KV;
        if (DS4_N_HEAD_KV >= world) {
            qwen4_tp_launch_proportional_split(rank, world, DS4_N_HEAD, group, &g->tp_head0, &g->tp_heads);
            if (g->tp_heads == 0u || (g->tp_head0 % group) != 0u) return false;
        } else {
            g->tp_heads = DS4_N_HEAD / world;
            g->tp_head0 = rank * g->tp_heads;
        }
#ifdef DS4_HAS_QWEN4_METAL
        ds4_gpu_qwen4_set_attn_kv_window(g->tp_head0 / group, DS4_N_HEAD_KV);
#endif
    }
    if (e->tp.vocab_reduced) {
        g->tp_vocab_v0 = e->tp.vocab_first[rank];
        g->tp_vocab_nv = e->tp.vocab_count[rank];
    }
    g->tp_delta_split = g_qwen4_tp_split_delta;
    if (g->tp_delta_split) {
        const uint32_t v_align = qwen4_tp_delta_align();
        qwen4_tp_launch_proportional_split(rank, world, DS4_N_LIN_V_HEAD, v_align,
                                           &g->tp_vh0, &g->tp_vheads);
        if (g->tp_vheads == 0 || g->tp_vh0 % v_align != 0) return false;
    }
    g->tp_out = e->tp.out_views;
    g->tp_in = e->tp.in_views;
    g->tp_batch_out = e->tp.batch_out_views;
    g->tp_batch_in = e->tp.batch_in_views;
    const uint64_t bytes = (uint64_t)g->cap_tokens * DS4_N_EMBD * sizeof(float);
    const uint64_t in_bytes = world > 2u ?
        (uint64_t)(world - 1u) * bytes : bytes;
    g->tp_bounce_out = ds4_gpu_tensor_alloc(bytes);
    g->tp_bounce_in = ds4_gpu_tensor_alloc(in_bytes);
    if (qwen4_tp_row_split_env()) qwen4_graph_tp_rows_alloc(g);
    return g->tp_out && g->tp_in && g->tp_bounce_out && g->tp_bounce_in;
}

#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
static bool qwen4_cpu_is_m5_ultra;
static void qwen4_check_cpu_brand(void) {
    char brand[128] = {0};
    size_t bytes = sizeof(brand) - 1u;
    qwen4_cpu_is_m5_ultra = sysctlbyname("machdep.cpu.brand_string", brand, &bytes, NULL, 0) == 0 &&
        !strcmp(brand, "Apple M5 Ultra");
}

static bool qwen4_decode_trunk(const ds4_model *m, const ds4_weights *w) {
    if (!ds4_gpu_device_is_m5_apple_silicon()) return false;
    if (DS4_N_LAYER != 49u || DS4_N_NEXTN_PREDICT != 1u ||
        DS4_N_EMBD != 2560u || DS4_N_FF_EXP != 640u || DS4_N_EXPERT != 512u ||
        DS4_N_EXPERT_USED != 10u || DS4_N_PLE_LAYER != 1u || DS4_N_PLE_NGRAM != 3u ||
        DS4_N_PLE_HEADS != 16u || DS4_N_PLE_HEAD_DIM != 160u ||
        !m->ngram_tensor || m->ngram_tensor->type != DS4_TENSOR_BF16) return false;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!l->ffn_gate_exps || l->ffn_gate_exps->type != DS4_TENSOR_Q4_K ||
            !l->ffn_up_exps || l->ffn_up_exps->type != DS4_TENSOR_Q4_K ||
            !l->ffn_down_exps || l->ffn_down_exps->type != DS4_TENSOR_MXFP4) return false;
    }
    return true;
}

static bool qwen4_measured_trunk(const ds4_model *m, const ds4_weights *w) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    const char *tuning = getenv("DS4_QWEN4_M5_ULTRA_TUNING");
    if (tuning && strcmp(tuning, "0") == 0) return false;
    if (!ds4_gpu_device_is_m5_apple_silicon()) return false;
    pthread_once(&once, qwen4_check_cpu_brand);
    return qwen4_cpu_is_m5_ultra && qwen4_decode_trunk(m, w);
}

static bool qwen4_mtp_step_pair(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_Q8_PAIR_MTP"); on = e && strcmp(e, "1") == 0; }
    return on != 0;
}

static bool qwen4_graph_decode_fusions(const ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                       const ds4_weights *w, uint32_t T) {
    if (T != 1u || g->tp_world >= 2u || (g->mtp_R && !qwen4_mtp_step_pair())) return false;
    if (ds4_gpu_qwen4_decode_fusions_enabled()) return true;
    if (getenv("DS4_QWEN4_DECODE_FUSIONS") != NULL ||
        DS4_N_HC != 4u || DS4_N_HC_LOWRANK != 320u ||
        DS4_N_LIN_K_HEAD != 16u || DS4_N_LIN_V_HEAD != 48u ||
        DS4_N_LIN_HEAD_DIM != 128u || DS4_N_LIN_CONV != 4u) return false;
    if (qwen4_measured_trunk(m, w)) return true;
    const char *off = getenv("DS4_METAL_DISABLE_QWEN4_M5_DECODE_FUSIONS");
    if ((off && strcmp(off, "0") != 0) || !qwen4_decode_trunk(m, w)) return false;
    static int said;
    if (!g->mtp_R && !said++) fprintf(stderr, "ds4: Qwen3.8 one-token decode runs its fused regions on this M5\n");
    return true;
}

typedef struct {
    ds4_rows_ahead ahead;
    const ds4_model *model;
    const int *tokens;
    int prev[DS4_MAX_PLE_NGRAM];
    float *rows;
    int error;
} qwen4_ngram_prefetch_job;

static bool qwen4_ngram_prefetch_read(ds4_rows_ahead *ahead, void *context) {
    qwen4_ngram_prefetch_job *job = context;
    uint32_t ids[256 * DS4_MAX_PLE_HEADS];
    for (uint32_t t = 0; t < ahead->count; t++) {
        if (!qwen4_ple_step(job->tokens[t], job->prev, ids + (t % 256u) * DS4_N_PLE_HEADS)) {
            job->error = EINVAL;
            return false;
        }
        if (t % 256u == 255u || t + 1u == ahead->count) {
            const uint32_t start = t / 256u * 256u;
            if (ds4_rows_ahead_cancelled(ahead)) return false;
            if (!qwen4_ngram_read(job->model, ids, (t - start + 1u) * DS4_N_PLE_HEADS,
                                  job->rows + (uint64_t)start * DS4_N_EMBD)) {
                job->error = errno ? errno : EIO;
                return false;
            }
            ds4_rows_ahead_publish(ahead, t + 1u);
        }
    }
    return true;
}

static void qwen4_ngram_prefetch_start(qwen4_ngram_prefetch_job *job, const ds4_model *model,
                                       const int *tokens, uint32_t count, const int *prev) {
    job->model = model;
    job->tokens = tokens;
    memcpy(job->prev, prev, sizeof(job->prev));
    job->error = 0;
    if (!ds4_rows_ahead_start(&job->ahead, count, qwen4_ngram_prefetch_read, job)) job->error = EAGAIN;
}

static bool qwen4_ngram_prefetch_wait(qwen4_ngram_prefetch_job *job) {
    if (!ds4_rows_ahead_join(&job->ahead, false) && !job->error) job->error = EIO;
    return !job->error;
}

static void qwen4_ngram_prefetch_free(qwen4_ngram_prefetch_job jobs[2]) {
    for (unsigned i = 0; i < 2; i++) {
        ds4_rows_ahead_join(&jobs[i].ahead, true);
        free(jobs[i].rows);
    }
}

struct qwen4_slice_ahead {
    qwen4_ngram_prefetch_job jobs[2];
    int *tokens[2];
    uint32_t cap[2];
    ds4_rows_ahead_pair pair;
};

static void qwen4_slice_ahead_free(ds4_qwen4_gpu_graph *g) {
    struct qwen4_slice_ahead *a = g->slice_ahead;
    if (!a) return;
    ds4_rows_ahead_pair_join(&a->pair);
    for (unsigned j = 0; j < 2; j++) {
        free(a->jobs[j].rows);
        free(a->tokens[j]);
    }
    free(a);
    g->slice_ahead = NULL;
}

typedef struct {
    qwen4_ngram_prefetch_job *ready;
    qwen4_ngram_prefetch_job *next_job;
    const ds4_model *next_model;
    const int *next_tokens;
    uint32_t next_count;
    bool active;
} qwen4_chunk_ngram_defer;

static _Thread_local qwen4_chunk_ngram_defer g_qwen4_chunk_ngram_defer;

static bool qwen4_consume_chunk_ngram_defer(ds4_qwen4_gpu_graph *g, uint32_t T) {
    qwen4_chunk_ngram_defer d = g_qwen4_chunk_ngram_defer;
    g_qwen4_chunk_ngram_defer.active = false;
    if (!d.active || !d.ready || d.ready->ahead.count != T) return false;
    if (!qwen4_ngram_prefetch_wait(d.ready)) {
        fprintf(stderr, "ds4: n-gram prefetch failed: %s\n", strerror(d.ready->error));
        return false;
    }
    if (d.next_job && d.next_tokens && d.next_count) {
        qwen4_ngram_prefetch_start(d.next_job, d.next_model, d.next_tokens, d.next_count, d.ready->prev);
    }
    return ds4_gpu_tensor_write(g->ple_emb, 0, d.ready->rows,
                                (uint64_t)T * DS4_N_EMBD * sizeof(float)) != 0;
}
#endif

static bool qwen4_graph_write_input_rows(ds4_qwen4_gpu_graph *g, const float *input_hc, uint64_t n) {
    if (!g->rows_in_halves) return ds4_gpu_tensor_write_stream_f32(g->R, 0, input_hc, n) != 0;
    if (ds4_gpu_tensor_is_stream_bf16(g->R)) return ds4_gpu_tensor_write(g->R, 0, input_hc, n * sizeof(uint16_t)) != 0;
    float *wide = malloc((size_t)n * sizeof(float));
    if (!wide) return false;
    const uint16_t *halves = (const uint16_t *)input_hc;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t u = (uint32_t)halves[i] << 16;
        memcpy(&wide[i], &u, sizeof(u));
    }
    const bool ok = ds4_gpu_tensor_write(g->R, 0, wide, n * sizeof(float)) != 0;
    free(wide);
    return ok;
}

_Static_assert(DS4_MAX_PLE_NGRAM == DS4_GPU_QWEN4_PLE_NGRAM_MAX && DS4_MAX_PLE_HEADS == DS4_GPU_QWEN4_PLE_HEADS_MAX,
               "the GPU n-gram hash takes the host's history and head tables whole");

static uint64_t qwen4_ngram_map_bytes(const ds4_tensor *t) {
    const uint64_t page = (uint64_t)getpagesize();
    return (t->bytes + page - 1u) / page * page;
}

static bool qwen4_ngram_table_readable(const ds4_model *m) {
    const ds4_tensor *t = m->ngram_tensor;
    return t && m->ngram_map && m->ngram_map_delta == 0u && !ds4_disk_rows_leader() && t->type == DS4_TENSOR_BF16 &&
        t->dim[0] * DS4_N_PLE_HEADS == DS4_N_EMBD && g_ds4_qwen4_ple.n_rows <= t->dim[1];
}

static const uint8_t *g_qwen4_ngram_kept_map, *g_qwen4_ngram_refused_map;

static bool qwen4_ngram_gpu_table_ready(const ds4_engine *e) {
    const ds4_model *m = &e->model;
    return !e->gpu_table_refused && qwen4_ngram_table_readable(m) && g_qwen4_ngram_kept_map == m->ngram_map;
}

static bool qwen4_ngram_gpu_table(const ds4_engine *e) {
    const ds4_model *m = &e->model;
    const ds4_tensor *t = m->ngram_tensor;
    if (e->gpu_table_refused || !qwen4_ngram_table_readable(m)) return false;
    if (g_qwen4_ngram_kept_map == m->ngram_map) return true;
    if (g_qwen4_ngram_refused_map == m->ngram_map) return false;
    const double t0 = now_sec();
    uint64_t resident = 0, limit = 0;
    const int kept = ds4_gpu_keep_weight_map_resident(m->ngram_map, qwen4_ngram_map_bytes(t),
                                                      e->launch_session_bytes, &resident, &limit);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr, "ds4: Qwen3.8 n-gram table: %.1f GiB %s, %.1f GiB resident with it and the launch's sessions "
            "against %.1f GiB the GPU may hold (the working set less 2 GiB, or the memory ceiling) (%.1f ms)\n",
            (double)t->bytes / gib,
            kept == DS4_GPU_KEEP_RESIDENT ? "mapped for the GPU and kept resident"
            : kept == DS4_GPU_KEEP_TOO_BIG ? "not mapped for the GPU: it would pass what the GPU may hold"
            : kept == DS4_GPU_KEEP_NO_SET ? "not mapped for the GPU: this process keeps no weights residency set"
                                          : "not mapped for the GPU: Metal made no view of it",
            (double)resident / gib, (double)limit / gib, 1e3 * (now_sec() - t0));
    if (kept == DS4_GPU_KEEP_RESIDENT) g_qwen4_ngram_kept_map = m->ngram_map;
    else g_qwen4_ngram_refused_map = m->ngram_map;
    return kept == DS4_GPU_KEEP_RESIDENT;
}

static int g_qwen4_batch_ngram_gpu = -1;

static bool qwen4_batch_ngram_gpu_on(void) {
    if (g_qwen4_batch_ngram_gpu < 0) {
        const char *e = getenv("DS4_QWEN4_BATCH_NGRAM_GPU");
        g_qwen4_batch_ngram_gpu = !(e && strcmp(e, "0") == 0);
    }
    return g_qwen4_batch_ngram_gpu != 0;
}

static int g_qwen4_ngram_gpu = -1;

static bool qwen4_ngram_gpu_on(void) {
    if (g_qwen4_ngram_gpu < 0) {
        const char *e = getenv("DS4_QWEN4_NGRAM_GPU");
        g_qwen4_ngram_gpu = !(e && strcmp(e, "0") == 0);
    }
    return g_qwen4_ngram_gpu != 0;
}

#ifdef DS4_HAS_QWEN4_METAL
int ds4_gpu_qwen4_ple_gather_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *bad, const ds4_gpu_tensor *ids,
        const void *table_map, uint64_t table_map_bytes, uint64_t table_rows, uint32_t row_width,
        uint32_t n_heads, uint32_t n_rows);

static bool qwen4_graph_ngram_gather_gpu(const ds4_model *m, const ds4_gpu_tensor *ids, uint32_t n_rows,
                                         ds4_gpu_tensor *out, ds4_gpu_tensor *bad) {
    const ds4_tensor *t = m ? m->ngram_tensor : NULL;
    if (!t || !m->ngram_map || m->ngram_map_delta != 0u) return false;
    return ds4_gpu_qwen4_ple_gather_tensor(out, bad, ids, m->ngram_map, qwen4_ngram_map_bytes(t), t->dim[1],
                                           (uint32_t)t->dim[0], DS4_N_PLE_HEADS, n_rows) != 0;
}
#endif

static void qwen4_ple_hash_args(ds4_gpu_qwen4_ple_hash *h, const int *prev) {
    memset(h, 0, sizeof(*h));
    for (uint32_t i = 0; i < DS4_N_PLE_NGRAM; i++) h->mult[i] = g_ds4_qwen4_ple.multiplier[i];
    for (uint32_t i = 0; i < DS4_N_PLE_HEADS; i++) {
        h->head_offset[i] = g_ds4_qwen4_ple.head_offset[i];
        h->head_vocab[i] = g_ds4_qwen4_ple.head_vocab[i];
    }
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) h->prev[i] = prev[i];
    h->n_ngram = DS4_N_PLE_NGRAM;
    h->per = DS4_N_PLE_HEADS_PER_NGRAM;
    h->n_heads = DS4_N_PLE_HEADS;
    h->eos = DS4_PLE_EOS_ID;
}

static bool qwen4_graph_ngram_rows_gpu(const ds4_model *m, const int *prev, const ds4_gpu_tensor *tokens,
                                       uint32_t T, ds4_gpu_tensor *out, ds4_gpu_tensor *bad) {
    const ds4_tensor *t = m->ngram_tensor;
    if (!t || !m->ngram_map) return false;
    ds4_gpu_qwen4_ple_hash hash;
    qwen4_ple_hash_args(&hash, prev);
    return ds4_gpu_qwen4_ple_rows_tensor(out, bad, tokens, m->ngram_map, qwen4_ngram_map_bytes(t), t->dim[1],
                                         (uint32_t)t->dim[0], T, &hash) != 0;
}

static bool qwen4_round_tokens_reset(ds4_qwen4_gpu_graph *g, int first_token) {
    const int32_t head[QWEN4_ROUND_WORDS] = { first_token };
    return ds4_gpu_tensor_write(g->round_tok, 0, head, sizeof(head)) != 0;
}

static bool qwen4_graph_stage_round(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t T) {
    const ds4_tensor *te = w->token_embd;
    if (T > QWEN4_ROUND_ROWS || te->type != DS4_TENSOR_BF16) return false;
    for (uint32_t t = 0; t < T; t++) {
        ds4_vision_mrope_pos(NULL, 0, g->pos + t, &g->mrope_delta, g->host_pos3 + (uint64_t)t * 4u);
        g->host_pos3[(uint64_t)t * 4u + 3u] = 0;
        if (t == 0 && g->snap_after_first) g->snap_mrope_delta = g->mrope_delta;
        if (t == 1u && g->snap_after_second) g->snap2_mrope_delta = g->mrope_delta;
        if (t == 2u && g->snap_after_third) g->snap3_mrope_delta = g->mrope_delta;
    }
    ds4_gpu_tensor *bad = ds4_gpu_tensor_view(g->round_tok, QWEN4_ROUND_BAD_WORD * sizeof(int32_t), sizeof(int32_t));
    ds4_gpu_tensor_set_stream_bf16(g->R, 0);
    const bool ok = bad &&
        ds4_gpu_tensor_write_unwaited(g->round_pos3, 0, g->host_pos3, (uint64_t)T * 16u) &&
        glm_graph_begin_commands_if_needed() &&
        ds4_gpu_tensor_copy(g->pos3, (uint64_t)g->pos * 16u, g->round_pos3, 0, (uint64_t)T * 16u) &&
        ds4_gpu_embed_tokens_hc_bf16_tensor(g->R, g->round_tok, m->map, m->size, te->abs_offset,
                                            (uint32_t)te->dim[1], T, DS4_N_EMBD, DS4_N_HC) &&
        qwen4_graph_ngram_rows_gpu(m, g->ple_prev, g->round_tok, T, g->ple_emb, bad);
    ds4_gpu_tensor_free(bad);
    return ok;
}

static bool qwen4_tokens_in_vocab(const int32_t *tokens, uint32_t T) {
    for (uint32_t t = 0; t < T; t++)
        if (tokens[t] < 0 || (uint32_t)tokens[t] >= DS4_N_VOCAB) return false;
    return true;
}

static bool qwen4_graph_round_ple_steps(ds4_qwen4_gpu_graph *g, const int32_t *tokens, uint32_t T, uint32_t pos0,
                                        bool snap1, bool snap2, bool snap3) {
    uint32_t ids[DS4_MAX_PLE_HEADS];
    if (!qwen4_tokens_in_vocab(tokens, T)) return false;
    for (uint32_t t = 0; t < T; t++) {
        if (!qwen4_ple_step(tokens[t], g->ple_prev, ids)) return false;
        if (t == 0 && snap1) {
            memcpy(g->snap_ple_prev, g->ple_prev, sizeof(g->snap_ple_prev));
            g->snap_pos = pos0 + 1u;
        }
        if (t == 1u && snap2) {
            memcpy(g->snap2_ple_prev, g->ple_prev, sizeof(g->snap2_ple_prev));
            g->snap2_pos = pos0 + 2u;
        }
        if (t == 2u && snap3) {
            memcpy(g->snap3_ple_prev, g->ple_prev, sizeof(g->snap3_ple_prev));
            g->snap3_pos = pos0 + 3u;
        }
    }
    return true;
}

static bool qwen4_graph_stage_inputs(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     const int *tokens, uint32_t T, const float *input_hc, bool ple_rows,
                                     uint32_t *defer_ids, bool *deferred, bool *ple_gpu_bad) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    *deferred = false;
    if (ple_gpu_bad) *ple_gpu_bad = false;
    const bool allow_gpu_stage = ple_gpu_bad != NULL && (g->tp_world <= 1u || qwen4_tp_opt_on());
    bool tok_ids_written = false;
    float *row = g->host_row;
    const ds4_vision_span *spans = g->vis_spans;
    size_t n_spans = g->vis_span_count;
    if (!spans) spans = qwen4_fake_spans(&n_spans);
    if (input_hc) {
        for (uint32_t t = 0; t < T; t++) {
            ds4_vision_mrope_pos(spans, n_spans, g->pos + t, &g->mrope_delta, g->host_pos3 + (uint64_t)t * 4u);
            g->host_pos3[(uint64_t)t * 4u + 3u] = 0;
            if (t == 0 && g->snap_after_first) {
                g->snap_mrope_delta = g->mrope_delta;
                g->snap_pos = g->pos + 1u;
            }
            if (t == 1u && g->snap_after_second) {
                g->snap2_mrope_delta = g->mrope_delta;
                g->snap2_pos = g->pos + 2u;
            }
            if (t == 2u && g->snap_after_third) {
                g->snap3_mrope_delta = g->mrope_delta;
                g->snap3_pos = g->pos + 3u;
            }
        }
        if (!qwen4_graph_write_input_rows(g, input_hc, (uint64_t)T * hc_dim) ||
            !ds4_gpu_tensor_write(g->pos3, (uint64_t)g->pos * 16u, g->host_pos3, (uint64_t)T * 16u))
            return false;
        if (!g->owns_ple) return true;
    } else {
        static int gpu_embed = -1;
        if (gpu_embed < 0) { const char *e = getenv("DS4_QWEN4_GPU_EMBED"); gpu_embed = !(e && strcmp(e, "0") == 0); }
        bool gpu_rows = gpu_embed && (T >= 32u || allow_gpu_stage) && g->tok_ids && w->token_embd->type == DS4_TENSOR_BF16;
        for (uint32_t t = 0; gpu_rows && n_spans && t < T; t++)
            if (qwen4_span_row(spans, n_spans, g->pos + t)) gpu_rows = false;
        for (uint32_t t = 0; t < T; t++) {
            if (!gpu_rows) {
                float *dst = row + (uint64_t)t * hc_dim;
                const float *img = n_spans ? qwen4_span_row(spans, n_spans, g->pos + t) : NULL;
                if (img) memcpy(dst, img, E * sizeof(float));
                else qwen4_ref_row(m, w->token_embd, (uint64_t)tokens[t], dst);
                for (uint32_t s = 1; s < hc; s++) memcpy(dst + (uint64_t)s * E, dst, E * sizeof(float));
            }
            ds4_vision_mrope_pos(spans, n_spans, g->pos + t, &g->mrope_delta, g->host_pos3 + (uint64_t)t * 4u);
            g->host_pos3[(uint64_t)t * 4u + 3u] = 0;
            if (t == 0 && g->snap_after_first) g->snap_mrope_delta = g->mrope_delta;
            if (t == 1u && g->snap_after_second) g->snap2_mrope_delta = g->mrope_delta;
            if (t == 2u && g->snap_after_third) g->snap3_mrope_delta = g->mrope_delta;
            if (g->win_rows) g->win_mrope_delta[g->win_row0 + t] = g->mrope_delta;
        }
        if (!gpu_rows) ds4_gpu_tensor_set_stream_bf16(g->R, 0);
        if (!ds4_gpu_tensor_write(g->pos3, (uint64_t)g->pos * 16u, g->host_pos3, (uint64_t)T * 16u))
            return false;
        bool rows_ok = false;
        if (gpu_rows) {
            bool wrote_tok = false;
            if (T <= 256u && ds4_gpu_tensor_bytes(g->tok_ids) >= ((uint64_t)T + 1u) * sizeof(int32_t)) {
                int32_t tok_buf[257];
                memcpy(tok_buf, tokens, (size_t)T * sizeof(int32_t));
                tok_buf[T] = 0;
                wrote_tok = ds4_gpu_tensor_write(g->tok_ids, 0, tok_buf, ((uint64_t)T + 1u) * sizeof(int32_t)) != 0;
            } else {
                const uint32_t zero = 0u;
                wrote_tok = ds4_gpu_tensor_write(g->tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) != 0 &&
                    (ds4_gpu_tensor_bytes(g->tok_ids) < ((uint64_t)T + 1u) * sizeof(uint32_t) ||
                     ds4_gpu_tensor_write(g->tok_ids, (uint64_t)T * sizeof(uint32_t), &zero, sizeof(zero)) != 0);
            }
            tok_ids_written = wrote_tok;
            rows_ok = wrote_tok &&
                (!allow_gpu_stage || glm_graph_begin_commands_if_needed()) &&
                ds4_gpu_embed_tokens_hc_bf16_tensor(g->R, g->tok_ids, m->map, m->size, w->token_embd->abs_offset,
                                                    (uint32_t)w->token_embd->dim[1], T, E, hc);
        } else {
            rows_ok = ds4_gpu_tensor_write(g->R, 0, row, (uint64_t)T * hc_dim * sizeof(float)) != 0;
        }
        if (!rows_ok) return false;
    }
    uint32_t ids_own[256 * DS4_MAX_PLE_HEADS];
    const float *prefetched = g->prefetched_ngrams;
    if (prefetched && g->prefetched_ngram_tokens != T) return false;
    const bool chunk_defer =
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
        !prefetched && g_qwen4_chunk_ngram_defer.active;
#else
        false;
#endif
    const bool ple_gpu = ple_rows && !prefetched && !chunk_defer && allow_gpu_stage &&
        qwen4_ngram_gpu_on() && g->draft_engine && qwen4_ngram_gpu_table_ready(g->draft_engine) &&
        !ds4_disk_rows_leader() &&
        g->tok_ids && ds4_gpu_tensor_bytes(g->tok_ids) >= ((uint64_t)T + 1u) * sizeof(uint32_t);
    int prev0[DS4_MAX_PLE_NGRAM];
    if (ple_gpu) memcpy(prev0, g->ple_prev, sizeof(prev0));
    const bool defer = !prefetched && !ple_gpu && (chunk_defer || defer_ids != NULL);
    uint32_t *const ids = (!chunk_defer && defer) ? defer_ids : ids_own;
    if (!qwen4_tokens_in_vocab(tokens, T)) return false;
    for (uint32_t t = 0; t < T; t++) {
        if (!qwen4_ple_step(tokens[t], g->ple_prev, ids + ((!chunk_defer && defer) ? t : t % 256u) * DS4_N_PLE_HEADS))
            return false;
        if (t == 0 && g->snap_after_first) {
            memcpy(g->snap_ple_prev, g->ple_prev, sizeof(g->snap_ple_prev));
            g->snap_pos = g->pos + 1u;
        }
        if (t == 1u && g->snap_after_second) {
            memcpy(g->snap2_ple_prev, g->ple_prev, sizeof(g->snap2_ple_prev));
            g->snap2_pos = g->pos + 2u;
        }
        if (t == 2u && g->snap_after_third) {
            memcpy(g->snap3_ple_prev, g->ple_prev, sizeof(g->snap3_ple_prev));
            g->snap3_pos = g->pos + 3u;
        }
        if (g->win_rows) memcpy(g->win_ple_prev[g->win_row0 + t], g->ple_prev, sizeof(g->ple_prev));
        if (!defer && !ple_gpu && !prefetched && ple_rows && (t % 256u == 255u || t + 1 == T)) {
            const uint32_t start = t / 256u * 256u;
            const double read_at = ds4_tp_profile_enabled() ? now_sec() : 0.0;
            if (!qwen4_ngram_read(m, ids, (t-start+1u) * DS4_N_PLE_HEADS,
                                  row + (uint64_t)start * E)) {
                fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(errno));
                return false;
            }
            if (read_at > 0.0)
                ds4_tp_profile_note(DS4_TP_PROF_NGRAM_READ, (now_sec() - read_at) * 1000.0);
        }
    }
    if (!ple_rows) return true;
    if (ple_gpu) {
        if (!tok_ids_written) {
            const uint32_t zero = 0u;
            if (!ds4_gpu_tensor_write(g->tok_ids, 0, tokens, (uint64_t)T * sizeof(int32_t)) ||
                !ds4_gpu_tensor_write(g->tok_ids, (uint64_t)T * sizeof(uint32_t), &zero, sizeof(zero)))
                return false;
        }
        ds4_gpu_tensor *bad = ds4_gpu_tensor_view(g->tok_ids, (uint64_t)T * sizeof(uint32_t), sizeof(uint32_t));
        const bool ok = bad && glm_graph_begin_commands_if_needed() &&
            qwen4_graph_ngram_rows_gpu(m, prev0, g->tok_ids, T, g->ple_emb, bad);
        ds4_gpu_tensor_free(bad);
        if (ok && ple_gpu_bad) *ple_gpu_bad = true;
        return ok;
    }
    if (defer) {
        if (!chunk_defer && T <= 16u && qwen4_ngram_cache_try_read_all(m, ids, (size_t)T * DS4_N_PLE_HEADS, row)) {
            return ds4_gpu_tensor_write(g->ple_emb, 0, row, (uint64_t)T * E * sizeof(float)) != 0;
        }
        *deferred = true;
        return true;
    }
    return ds4_gpu_tensor_write(g->ple_emb, 0, prefetched ? prefetched : row,
                                (uint64_t)T * E * sizeof(float)) != 0;
}

static bool qwen4_graph_stage_ngrams(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const uint32_t *ids, uint32_t row0, uint32_t rows) {
    const double read_at = ds4_tp_profile_enabled() ? now_sec() : 0.0;
    if (!qwen4_ngram_read(m, ids + (size_t)row0 * DS4_N_PLE_HEADS, (size_t)rows * DS4_N_PLE_HEADS,
                          g->host_row)) {
        fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(errno));
        return false;
    }
    if (read_at > 0.0)
        ds4_tp_profile_note(DS4_TP_PROF_NGRAM_READ, (now_sec() - read_at) * 1000.0);
    return ds4_gpu_tensor_write(g->ple_emb, (uint64_t)row0 * DS4_N_EMBD * sizeof(float), g->host_row,
                                (uint64_t)rows * DS4_N_EMBD * sizeof(float)) != 0;
}

static bool qwen4_graph_argmax_rows(ds4_qwen4_gpu_graph *g, uint32_t rows) {
    if (!g || !g->verify_argmax || !g->logits || rows == 0 || rows > g->snap_logit_cap)
        return false;
#ifdef DS4_HAS_QWEN4_METAL
    if (ds4_gpu_rows_argmax_tensor(g->verify_argmax, g->logits, DS4_N_VOCAB, rows) != 0)
        return true;
    if (!g->mtp_argmax_tmp) return false;
    const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    for (uint32_t row = 0; row < rows; row++) {
        ds4_gpu_tensor *src = ds4_gpu_tensor_view(
            g->logits, (uint64_t)row * row_bytes, row_bytes);
        ds4_gpu_tensor *dst = ds4_gpu_tensor_view(
            g->verify_argmax, (uint64_t)row * sizeof(int32_t), sizeof(int32_t));
        const bool ok = src && dst &&
            ds4_gpu_core_argmax_tensor(dst, g->mtp_argmax_tmp, src,
                                        DS4_N_VOCAB) != 0;
        ds4_gpu_tensor_free(dst);
        ds4_gpu_tensor_free(src);
        if (!ok) return false;
    }
    return true;
#else
    return ds4_gpu_indexer_topk_tensor(g->verify_argmax, g->logits,
                                       DS4_N_VOCAB, rows, 1u) != 0;
#endif
}

static ds4_qwen4_gpu_graph *qwen4_graph_segment_ws(ds4_qwen4_gpu_graph *g, uint32_t rows) {
    ds4_qwen4_gpu_graph *ws = (ds4_qwen4_gpu_graph *)g->seg_ws;
    if (ws && ws->cap_tokens >= rows) return ws;
    if (ws) {
        qwen4_graph_free(ws);
        free(ws);
        g->seg_ws = NULL;
    }
    ws = xcalloc(1, sizeof(*ws));
    ws->cap_tokens = rows;
    ws->n_block_cap = g->n_block_cap;
    ws->k_blocks = g->k_blocks;
    ws->sel_stride = g->sel_stride;
    ws->owns_scratch = true;
    if (!qwen4_graph_scratch_alloc(ws, rows)) {
        qwen4_graph_free(ws);
        free(ws);
        fprintf(stderr, "ds4: Qwen3.8 prefill segments: no room for a second scratch of %u rows\n", rows);
        return NULL;
    }
    g->seg_ws = ws;
    fprintf(stderr, "ds4: Qwen3.8 prefill segments: a second scratch of %u rows, %.2f GiB\n", rows,
            (double)qwen4_graph_scratch_bytes(ws) / (1024.0 * 1024.0 * 1024.0));
    return ws;
}

static void qwen4_seg_swap(ds4_qwen4_gpu_graph *g, ds4_qwen4_gpu_graph *ws) {
#define QWEN4_SEG_SWAP(field_) { ds4_gpu_tensor *t_ = g->field_; g->field_ = ws->field_; ws->field_ = t_; }
    DS4_QWEN4_SCRATCH_FIELDS(QWEN4_SEG_SWAP)
    QWEN4_SEG_SWAP(R) QWEN4_SEG_SWAP(inj) QWEN4_SEG_SWAP(blk) QWEN4_SEG_SWAP(mixed) QWEN4_SEG_SWAP(ple_emb)
#undef QWEN4_SEG_SWAP
}

typedef struct {
    ds4_qwen4_gpu_graph *g;
    ds4_qwen4_gpu_graph *ws;
    const ds4_model *m;
    const ds4_weights *w;
    uint32_t pos0, row0, rows;
    uint32_t flush_layer, flush_every;
    qwen4_half_views v;
} qwen4_seg_ctx;

static bool qwen4_seg_wait_pre(void *vctx, uint32_t il) {
    (void)vctx;
    return ds4_qwen4_layer_is_ple(il);
}

static bool qwen4_seg_enter(void *vctx, uint32_t k, uint32_t row0, uint32_t rows) {
    qwen4_seg_ctx *c = vctx;
    if (!qwen4_half_views_set(c->g, &c->v, row0, rows)) return false;
    if (k > 0u) qwen4_seg_swap(c->g, c->ws);
    c->g->mixed_h_for = NULL;
    c->g->mixed_h_rows = 0;
    c->row0 = row0;
    c->rows = rows;
    return true;
}

static void qwen4_seg_leave(void *vctx, uint32_t k) {
    qwen4_seg_ctx *c = vctx;
    if (k > 0u) qwen4_seg_swap(c->g, c->ws);
    qwen4_half_views_restore(c->g, &c->v);
}

static bool qwen4_seg_pre(void *vctx, uint32_t k, uint32_t il) {
    qwen4_seg_ctx *c = vctx;
    ds4_qwen4_gpu_graph *g = c->g;
    const ds4_layer_weights *l = &c->w->layer[il];
    if (g_qwen4_ssd_streaming && !metal_graph_stream_map_layer(c->m, c->w, il)) return false;
    const uint32_t T = c->rows, hc_dim = DS4_N_EMBD * DS4_N_HC;
    (void)k;
    bool ok = true;
    if (ds4_qwen4_layer_is_ple(il)) {
        const bool ple_same = qwen4_w10_on() && T > 8u;
        if (ple_same) ds4_gpu_core_mm_same_input(1);
        ok = qwen4_gemv(g->ple_key, c->m, l->ple_key, g->ple_emb, T) &&
             qwen4_gemv(g->ple_val, c->m, l->ple_value, g->ple_emb, T);
        if (ple_same) ds4_gpu_core_mm_same_input(0);
        ok = ok &&
             ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                           c->m->map, c->m->size, l->ple_norm_key->abs_offset,
                                           l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                           T, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
             ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, c->m->map, c->m->size,
                                           l->ple_conv->abs_offset, l->ple_conv->type, T, hc_dim, DS4_N_PLE_CONV,
                                           DS4_N_PLE_NGRAM, NULL, 0u, NULL, 1u, NULL, 2u);
    }
    return ok && qwen4_graph_hc_mix(g, c->m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, T);
}

static bool qwen4_seg_mixer(void *vctx, uint32_t k, uint32_t il) {
    qwen4_seg_ctx *c = vctx;
    const ds4_layer_weights *l = &c->w->layer[il];
    (void)k;
    c->g->out_combine = false;
    return ds4_qwen4_layer_is_linear(il) ? qwen4_graph_linear(c->g, c->m, l, il, c->rows)
                                         : qwen4_graph_attention(c->g, c->m, l, il, c->pos0 + c->row0, c->rows);
}

static bool qwen4_seg_post(void *vctx, uint32_t k, uint32_t il) {
    qwen4_seg_ctx *c = vctx;
    ds4_qwen4_gpu_graph *g = c->g;
    const ds4_layer_weights *l = &c->w->layer[il];
    (void)k;
    return ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, c->rows, DS4_N_EMBD, DS4_N_HC) != 0 &&
           qwen4_graph_hc_mix(g, c->m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, c->rows) &&
           qwen4_graph_moe(g, c->m, l, il, c->rows);
}

static bool qwen4_seg_flush_after(void *vctx, uint32_t il) {
    const qwen4_seg_ctx *c = vctx;
    return il + 1u == c->flush_layer || ds4_core_commit_after(il, c->flush_layer, c->flush_every);
}

#define QWEN4_SHARED_BATCH ((const ds4_qwen4_gpu_graph *)(uintptr_t)1)

static bool qwen4_graph_claim_shared(const ds4_qwen4_gpu_graph *g) {
    if (!g || g->owns_scratch || g_qwen4_shared_user == g) return true;
    if (g_qwen4_shared_user && ds4_gpu_wait_committed() == 0) return false;
    g_qwen4_shared_user = g;
    return true;
}

static bool qwen4_graph_forward_done(ds4_qwen4_gpu_graph *g, uint32_t T, bool ok) {
    if (ok) g->pos += T;
    if (g->snap_after_first) {
        g->snap_valid = ok;
        g->snap_after_first = false;
    }
    if (g->snap_after_second) {
        g->snap2_valid = ok;
        g->snap_after_second = false;
    }
    if (g->snap_after_third) {
        g->snap3_valid = ok;
        g->snap_after_third = false;
    }
    return ok;
}

static bool qwen4_graph_forward_tokens_select(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                              const ds4_weights *w, const int *tokens,
                                              uint32_t T, float *logits_out, bool all_rows,
                                              int32_t *argmax_out,
                                              const float *input_hc, float *output_hc, uint32_t first) {
    if (!g || T == 0 || T > g->cap_tokens || g->pos + T > g->ctx_cap) return false;
    if (all_rows && T > g->n_logit_rows) return false;
    if (first < g->layer_start || first > g->layer_end || !first != !input_hc) return false;
    if (output_hc && g->layer_end + 1u == DS4_N_LAYER - DS4_N_NEXTN_PREDICT) return false;
    if ((logits_out || argmax_out) && g->layer_end + 1u != DS4_N_LAYER - DS4_N_NEXTN_PREDICT) return false;
    if (!tokens && !g->held_encode && !g->round_inputs) return false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (g_qwen4_ssd_streaming) {
        g_qwen4_stream_weights = w;
        if (T == 1u) {
            if (!g_qwen4_decode_static_map_ready) {
                if (!metal_graph_stream_map_decode_static_all(m, w)) return false;
                g_qwen4_decode_static_map_ready = true;
            }
        } else {
            g_qwen4_decode_static_map_ready = false;
            if (!metal_graph_stream_map_token(m, w)) return false;
        }
    }
#endif
    for (uint32_t t = 0; tokens && t < T; t++) {
        if (tokens[t] < 0 || tokens[t] >= (int)DS4_N_VOCAB) {
            fprintf(stderr, "ds4: Qwen3.8 token id %d is outside the vocabulary\n", tokens[t]);
            return false;
        }
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    int qwen4_prefill_stage __attribute__((cleanup(qwen4_prefill_stage_cleanup))) = 0;
    g_qwen4_prefill_stage_active = false;
    if (g_qwen4_ssd_streaming && T > 1u && g->tp_world < 2u &&
        g_qwen4_ssd_prefill_headroom_bytes != 0 && ds4_gpu_ssd_prefill_prefetch_enabled()) {
        if (qwen4_prefill_stage_submit(m, w, first)) {
            qwen4_prefill_stage = 1;
            g_qwen4_prefill_stage_active = true;
        } else {
            ds4_gpu_ssd_prefill_stage_release();
        }
    }
#endif
    if (g->tp_world > 1u) g->tp_stream_whole = false;
    g->tp_rows_home_chunk = false;
    const uint32_t pos0 = g->pos;
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    const uint32_t hc_dim = DS4_N_EMBD * DS4_N_HC;
    static int timing = -1;
    if (timing < 0) {
        const char *tv = getenv("DS4_QWEN4_TIMING");
        timing = tv ? (atoi(tv) >= 2 ? 2 : 1) : 0;
    }
    const char *flush_env = getenv("DS4_QWEN4_FLUSH_LAYER");
    const char *every_env = getenv("DS4_QWEN4_FLUSH_EVERY");
    const bool w10_solo_cb = qwen4_w10_on() && timing != 2 && n_trunk > 3u && !g->held_encode &&
        (!flush_env || !flush_env[0]) && (!every_env || !every_env[0]) &&
        T <= 32u && g->tp_world < 2u && !g_qwen4_ssd_streaming;
    uint32_t flush_layer = timing != 2 && n_trunk > 2u && !g->held_encode ? (w10_solo_cb ? 3u : 2u) : 0u;
    if (timing != 2 && !g->held_encode && flush_env && flush_env[0]) {
        char *end = NULL;
        const unsigned long layer = strtoul(flush_env, &end, 10);
        if (end != flush_env && *end == '\0' && layer < n_trunk) {
            flush_layer = (uint32_t)layer;
        }
    }
    uint32_t flush_every = flush_layer != 0u
        ? (T > 32u ? 4u : (g->tp_world < 2u && !g_qwen4_ssd_streaming ? 8u : 0u))
        : 0u;
    if (flush_layer != 0u && !g->held_encode && every_env && every_env[0])
        flush_every = (uint32_t)strtoul(every_env, NULL, 10);
#define QWEN4_FLUSH_AFTER(il_) \
    ((il_) < g->layer_end && \
     (w10_solo_cb \
      ? ((il_) + 1u == flush_layer || (il_) + 1u == flush_layer + 8u || (il_) + 1u == flush_layer + 24u) \
      : ((il_) + 1u == flush_layer || ds4_core_commit_after((il_), flush_layer, flush_every))))
    const double t0 = timing ? now_sec() : 0.0;
    static int ngram_overlap = -1;
    if (ngram_overlap < 0) {
        const char *v = getenv("DS4_QWEN4_NGRAM_OVERLAP");
        ngram_overlap = !(v && v[0] && strcmp(v, "0") == 0);
        if (ngram_overlap)
            fprintf(stderr, "ds4: Qwen3.8 reads an eval's n-gram rows behind the layers before the PLE layer\n");
    }
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    g->decode_fusions = qwen4_graph_decode_fusions(g, m, w, T);
#endif
    uint32_t defer_small[256 * DS4_MAX_PLE_HEADS];
    uint32_t *const defer_ids = T <= 256u ? defer_small : g->host_ple_ids;
    bool ngrams_deferred = false;
    bool ple_gpu_bad = false;
    const bool try_defer = (ngram_overlap || (g->tp_world > 1u && ds4_tp_prefill_rows_home() &&
                                              T >= 2u * qwen4_graph_tp_prefill_half_min())) &&
        timing != 2 && defer_ids && !g->held_encode &&
        first <= DS4_N_PLE_LAYER && DS4_N_PLE_LAYER <= g->layer_end;
    ds4_gpu_tensor_set_stream_bf16(g->R, 0);
    if (qwen4_stream_bf16_wanted() && T > 32u) {
        const bool rows_home_wanted = g->tp_world >= 2u && ds4_tp_prefill_rows_home() && g->tp_prefill_chunk &&
            qwen4_tp_row_split_env() && g->tp_rows_ready && T >= 2u * qwen4_graph_tp_prefill_half_min() &&
            !all_rows && !input_hc && !output_hc && !g->tp_attn_split && !g->tp_delta_split;
        const char *why = g->tp_world >= 2u && !rows_home_wanted ? "tensor parallelism"
            : timing == 2 ? "per-layer timing (DS4_QWEN4_TIMING=2)"
            : !g->hc_u ? "no stream scratch (hc_u)"
            : g->steer_dirs && (g->steer_attn_scale != 0.0f || g->steer_ffn_scale != 0.0f) ? "steering"
            : g->snap_after_first || g->snap_after_second || g->snap_after_third ? "a verify's snapshots"
            : NULL;
        if (!why) {
            ds4_gpu_tensor_set_stream_bf16(g->R, 1);
            static int said;
            if (!said++) fprintf(stderr, "ds4: Qwen3.8 prefill keeps its hyper-connection stream as bfloat (%u rows)\n", T);
        } else {
            static const char *said_why[8];
            int k = 0;
            while (k < 8 && said_why[k] && said_why[k] != why) k++;
            if (k < 8 && !said_why[k]) {
                said_why[k] = why;
                fprintf(stderr, "ds4: Qwen3.8 prefill keeps its hyper-connection stream as float (%u rows): %s\n", T, why);
            }
        }
    }
    if (!g->held_encode &&
        (!qwen4_graph_claim_shared(g) ||
         !(g->round_inputs
           ? qwen4_graph_stage_round(g, m, w, T)
           : qwen4_graph_stage_inputs(g, m, w, tokens, T, input_hc,
                                      first <= DS4_N_PLE_LAYER && DS4_N_PLE_LAYER <= g->layer_end,
                                      try_defer ? defer_ids : NULL, &ngrams_deferred, &ple_gpu_bad)))) {
        if (ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
        ds4_gpu_tensor_set_stream_bf16(g->R, 0);
        return false;
    }
    const double t1 = timing ? now_sec() : 0.0;
    bool tp_window = false;
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
    if (g->tp_world > 1u && T > 1u && ds4_tp_rows_take_flag_gate(T) &&
        first == 0u && g->layer_end + 1u == n_trunk &&
        g->tp_batch_out && g->tp_batch_in && g_tp_block_ctx) {
        uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
        const uint32_t n_slots = ds4_tp_window_slots(0u, n_trunk, qwen4_tp_layer_gates, slots);
        if (!ds4_tp_batch_block_begin(g_tp_block_ctx, T, slots, n_slots, DS4_TP_BLOCK_WHOLE_ROWS)) {
            if (ds4_gpu_commands_active()) (void)ds4_gpu_end_commands();
            fprintf(stderr, "ds4: Qwen3.8 tensor-parallel verify window setup failed (%u rows)\n", T);
            return false;
        }
        tp_window = true;
    }
#endif
    if (!glm_graph_begin_commands_if_needed()) return false;
    bool ok = true;
    double prof[6] = {0};
    const bool prof_on = timing == 2 && T > 1u;
    const char *plain_why = g->tp_world < 2u ? "one machine" :
                            T < 2u * qwen4_graph_tp_prefill_half_min() ? "too few rows for two halves" :
                            tp_window ? "a verify window" : all_rows ? "every row's output kept" :
                            prof_on ? "the timing run" : input_hc ? "an input hyper-connection state" :
                            output_hc ? "an output hyper-connection state" :
                            g->tp_attn_split ? "the attention split" : g->tp_delta_split ? "the delta split" :
                            (g->snap_after_first || g->snap_after_second || g->snap_after_third) ? "a snapshot" :
                            (g->steer_dirs && (g->steer_attn_scale != 0.0f || g->steer_ffn_scale != 0.0f)) ? "steering" :
                            NULL;
    uint32_t rows_row0[8] = { 0 }, rows_n[8] = { 0 };
    const bool rows_split = !plain_why && qwen4_tp_row_split_env() && g->tp_rows_ready &&
                            qwen4_graph_tp_rows_table(g, T, rows_row0, rows_n);
    const bool halves = !plain_why && qwen4_tp_prefill_halves_env() && !rows_split;
    const bool rows_skew = rows_split && g->tp_world == 2u && qwen4_tp_rows_skew_env() &&
                           !ds4_tp_prefill_rows_home() && qwen4_tp_rows_every_rank_runs_experts(g);
    const bool rows_home = rows_split && !rows_skew && ds4_tp_prefill_rows_home();
    if (g->tp_world >= 2u && !rows_home && ds4_gpu_tensor_is_stream_bf16(g->R)) {
        ok = ds4_gpu_stream_to_f32_tensor(g->hc_u, g->R, (uint64_t)T * hc_dim) != 0;
        ds4_gpu_tensor_set_stream_bf16(g->R, 0);
        if (ok) { ds4_gpu_tensor *swap = g->R; g->R = g->hc_u; g->hc_u = swap; }
    }
    g->tp_rows_home_chunk = rows_home;
    const uint32_t half_n[2] = { halves ? (uint32_t)(((T / 2u) + 31u) & ~31u) : T,
                                 halves ? T - (uint32_t)(((T / 2u) + 31u) & ~31u) : 0u };
    const uint32_t half_row0[2] = { 0u, half_n[0] };
    uint64_t ffn_seq[2] = { 0, 0 };
    uint64_t rows_seq[8] = { 0 };
    if (g->tp_world >= 2u && qwen4_tp_row_split_env() && T > 1u) {
        static unsigned said_rows;
        if (rows_split) {
            if (said_rows++ < 4u) {
                fprintf(stderr, "ds4: Qwen3.8 TP prefill chunk of %u rows by rank%s:", T,
                        rows_skew ? ", skewed a layer" : "");
                for (uint32_t r = 0; r < g->tp_world; r++)
                    fprintf(stderr, " rank %u rows %u..%u", r, rows_row0[r], rows_row0[r] + rows_n[r]);
                fprintf(stderr, "\n");
            }
        } else if (said_rows++ < 4u) {
            fprintf(stderr, "ds4: Qwen3.8 TP prefill chunk of %u rows not by rank: %s\n", T,
                    plain_why ? plain_why : !g->tp_rows_ready ? "no hand-off buffers" : "a rank with fewer than 32 rows");
        }
    }
    if (g->tp_world >= 2u && qwen4_tp_prefill_halves_env() && T > 1u && !rows_split) {
        static unsigned said;
        if (halves) {
            if (said++ < 4u) fprintf(stderr, "ds4: Qwen3.8 TP prefill chunk of %u rows in halves of %u and %u\n",
                                     T, half_n[0], half_n[1]);
        } else if (said++ < 4u) {
            fprintf(stderr, "ds4: Qwen3.8 TP prefill chunk of %u rows not in halves: %s\n", T, plain_why);
        }
    }
    double prof_last = prof_on ? now_sec() : 0.0;
#define QWEN4_PROF(idx_) do { \
        if (prof_on) { \
            ds4_gpu_end_commands(); \
            const double now_ = now_sec(); \
            prof[idx_] += now_ - prof_last; \
            prof_last = now_; \
            glm_graph_begin_commands_if_needed(); \
        } \
    } while (0)
    if (ok && ngrams_deferred && (rows_split || halves)) {
        ngrams_deferred = false;
        const bool own = rows_split && !rows_skew && ds4_tp_prefill_rows_home();
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
        if (g_qwen4_chunk_ngram_defer.active)
            ok = qwen4_consume_chunk_ngram_defer(g, T);
        else
#endif
        ok = qwen4_graph_stage_ngrams(g, m, defer_ids, own ? rows_row0[g->tp_rank] : 0u,
                                      own ? rows_n[g->tp_rank] : T);
    }
    int segmented = 0;
    const uint32_t seg_parts = g->tp_world < 2u && !g_qwen4_ssd_streaming && !tp_window && !all_rows &&
        !prof_on && !input_hc && !output_hc && !g->tp_attn_split && !g->tp_delta_split && !g->win_rows &&
        !(g->snap_after_first || g->snap_after_second || g->snap_after_third) &&
        !(g->steer_dirs && (g->steer_attn_scale != 0.0f || g->steer_ffn_scale != 0.0f)) &&
        !metal_graph_debug_hash_mode() && !metal_graph_debug_any()
        ? (ds4_segments_wanted(T) >= 2u ? 2u : 1u) : 1u;
    if (ok && seg_parts >= 2u) {
        ds4_qwen4_gpu_graph *ws = qwen4_graph_segment_ws(g, g->cap_tokens);
        if (ws) {
            if (ngrams_deferred) {
                ngrams_deferred = false;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
                if (g_qwen4_chunk_ngram_defer.active)
                    ok = qwen4_consume_chunk_ngram_defer(g, T);
                else
#endif
                ok = qwen4_graph_stage_ngrams(g, m, defer_ids, 0u, T);
            }
            qwen4_seg_ctx sc = { .g = g, .ws = ws, .m = m, .w = w, .pos0 = pos0,
                                 .flush_layer = flush_layer, .flush_every = flush_every };
            const ds4_segments_ops ops = {
                .ctx = &sc, .wait_pre = qwen4_seg_wait_pre, .enter = qwen4_seg_enter, .leave = qwen4_seg_leave,
                .pre = qwen4_seg_pre, .mixer = qwen4_seg_mixer, .post = qwen4_seg_post,
                .flush_after = qwen4_seg_flush_after,
            };
            if (ok) segmented = ds4_segments_drive(T, seg_parts, 32u, first, g->layer_end, &ops);
            if (segmented < 0) ok = false;
            static unsigned said_seg;
            if (said_seg++ < 4u)
                fprintf(stderr, "ds4: Qwen3.8 prefill chunk of %u rows %s\n", T,
                        segmented > 0 ? "in two staggered segments" : "as one: the runtime refused segments");
        }
    }
    const bool vocab_slice = g->tp_vocab_slice && g->tp_vocab_nv != 0 && !all_rows &&
        !argmax_out && logits_out && qwen4_tp_quant_ok(w->output, 256u);
    for (uint32_t il = first; il <= g->layer_end && ok && segmented == 0; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (ngrams_deferred && ds4_qwen4_layer_is_ple(il)) {
            ngrams_deferred = false;
            if (w10_solo_cb && flush_layer <= il + 1u) {
                flush_layer = il + 4u < n_trunk ? il + 4u : n_trunk;
            }
            ok = ds4_gpu_flush_commands() != 0 &&
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
                 (g_qwen4_chunk_ngram_defer.active
                  ? qwen4_consume_chunk_ngram_defer(g, T)
                  : qwen4_graph_stage_ngrams(g, m, defer_ids, 0u, T));
#else
                 qwen4_graph_stage_ngrams(g, m, defer_ids, 0u, T);
#endif
            if (!ok) break;
        }
        if (g_qwen4_ssd_streaming && T != 1u) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
            if (qwen4_prefill_stage) {
                if (!qwen4_prefill_stage_prepare(m, w, il)) {
                    ds4_gpu_ssd_prefill_stage_release();
                    qwen4_prefill_stage = 0;
                    g_qwen4_prefill_stage_active = false;
                    if (!metal_graph_stream_map_layer(m, w, il)) { ok = false; break; }
                } else if (qwen4_prefill_stage_overlap_on() && il < g->layer_end) {
                    (void)qwen4_prefill_stage_submit(m, w, il + 1u);
                }
            } else
#endif
            if (!metal_graph_stream_map_layer(m, w, il)) { ok = false; break; }
        }
        if (rows_split) {
            ok = rows_skew ? qwen4_graph_layer_rows_skew(g, m, w, il, pos0, rows_row0, rows_n, rows_seq)
                           : qwen4_graph_layer_rows(g, m, w, il, pos0, rows_row0, rows_n, rows_seq);
            if (ok && QWEN4_FLUSH_AFTER(il)) ok = ds4_gpu_flush_commands() != 0;
            continue;
        }
        if (halves) {
            ok = qwen4_graph_layer_halves(g, m, w, il, pos0, half_row0, half_n, ffn_seq);
            if (ok && QWEN4_FLUSH_AFTER(il)) ok = ds4_gpu_flush_commands() != 0;
            continue;
        }
        if (g->tp_world > 1u &&
            (T == 1u ? !ds4_qwen4_layer_is_nextn(il)
                     : ds4_tp_rows_take_flag_gate(T) && g->tp_batch_out && g->tp_batch_in))
            qwen4_gate_prefetch_plans(g, m, w, il, T > 1u, (logits_out || argmax_out) && g->layer_end + 1u == n_trunk,
                                      vocab_slice);
        if (ds4_qwen4_layer_is_ple(il)) {
            const bool ple_same = qwen4_w10_on() && T > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            const int cg_ple = T <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
            ok = qwen4_gemv(g->ple_key, m, l->ple_key, g->ple_emb, T) &&
                 qwen4_gemv(g->ple_val, m, l->ple_value, g->ple_emb, T);
            ds4_gpu_concurrent_group_end(cg_ple);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               T, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS) &&
                 ds4_gpu_qwen4_ple_conv_tensor(g->R, g->ple_gated, g->ple_normed, g->ple_hist, m->map, m->size,
                                               l->ple_conv->abs_offset, l->ple_conv->type, T, hc_dim, DS4_N_PLE_CONV,
                                               DS4_N_PLE_NGRAM, g->snap_after_first ? g->snap_ple_hist : NULL, 0u,
                                               g->snap_after_second ? g->snap2_ple_hist : NULL, 1u,
                                               g->snap_after_third ? g->snap3_ple_hist : NULL, 2u);
            if (ok && g->win_rows)
                ok = ds4_gpu_tensor_copy(g->win_ple, (uint64_t)g->win_row0 * hc_dim * sizeof(float), g->ple_normed,
                                         0, (uint64_t)T * hc_dim * sizeof(float)) != 0;
        }
        QWEN4_PROF(0);
        if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, T);
        QWEN4_PROF(1);
        const bool fused_mixer = T == 1u && !g->mtp_R && DS4_N_HC == 4u &&
            (g->decode_fusions || ds4_gpu_qwen4_decode_fusions_enabled()) && g->tp_world < 2u &&
            l->hc_ffn_inject->type == DS4_TENSOR_F16;
        const ds4_tensor *out_proj = ds4_qwen4_layer_is_linear(il) ? l->lin_out : l->attn_output;
#ifdef DS4_HAS_QWEN4_METAL
        g->out_combine = T == 1u && !fused_mixer && g->tp_world < 2u && !g->tp_attn_split &&
            !g->dump_prompt_rows && !(g->steer_dirs && g->steer_attn_scale != 0.0f) &&
            out_proj->type == DS4_TENSOR_Q8_0 && out_proj->dim[1] == DS4_N_EMBD;
#else
        (void)out_proj;
#endif
        if (ok) {
            ok = ds4_qwen4_layer_is_linear(il) ? qwen4_graph_linear(g, m, l, il, T)
                                               : qwen4_graph_attention(g, m, l, il, pos0, T);
        }
        if (ok) {
            if (g->dump_prompt_rows) qwen4_graph_dump_last_attn(g, il, T);
            ok = qwen4_graph_apply_steering_attn(g, il, T);
        }
        QWEN4_PROF(ds4_qwen4_layer_is_linear(il) ? 2 : 3);
        if (ok && ((g->tp_attn_split && !ds4_qwen4_layer_is_linear(il)) ||
                   (g->tp_delta_split && ds4_qwen4_layer_is_linear(il))))
            ok = qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_ATTN, T);
        if (fused_mixer) {
            if (ok) ok = ds4_gpu_qwen4_hc_combine_norm_tensor(g->hc_u, g->blk, g->inj,
                g->xn, g->inj_alt, g->R, m->map, m->size, l->hc_ffn_norm->abs_offset,
                l->hc_ffn_inject->abs_offset, l->hc_ffn_inject->type, T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC, DS4_RMS_EPS);
            if (ok) {
                ds4_gpu_tensor *swap = g->R; g->R = g->hc_u; g->hc_u = swap;
                swap = g->inj; g->inj = g->inj_alt; g->inj_alt = swap;
                ok = qwen4_gemv(g->lo, m, l->hc_ffn_down, g->xn, T) &&
                    ds4_gpu_qwen4_hc_gate_mix_tensor(g->mixed, g->xn, g->lo, m->map, m->size,
                        l->hc_ffn_up->abs_offset, l->hc_ffn_up->type, T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK);
            }
        } else {
            if (ok && !g->out_combine)
                ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) != 0;
            if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, T);
        }
        g->out_combine = false;
        QWEN4_PROF(4);
        if (ok) ok = qwen4_graph_moe(g, m, l, il, T);
        if (ok && g->tp_world > 1u) ok = qwen4_graph_tp_ffn_gate(g, il, T);
        if (ok && g->dump_prompt_rows)
            metal_graph_debug_dump_tensor("qwen_router", g->router,
                                           (uint64_t)T * DS4_N_EXPERT, il, pos0);
        if (ok && (g->dump_prompt_rows || metal_graph_debug_hash_mode())) {
            g->hash_pos0 = pos0;
            qwen4_graph_dump_last_ffn(g, il, T);
        }
        if (ok) ok = qwen4_graph_apply_steering_ffn(g, il, T);
        QWEN4_PROF(5);
        if (ok && QWEN4_FLUSH_AFTER(il)) ok = ds4_gpu_flush_commands() != 0;
    }
    g->tp_rows_home_chunk = false;
    const bool out_halves = ok && output_hc && g->rows_out_halves_ok && ds4_gpu_tensor_is_stream_bf16(g->R);
    if (ok && ds4_gpu_tensor_is_stream_bf16(g->R)) {
        ok = ds4_gpu_stream_to_f32_tensor(g->hc_u, g->R, (uint64_t)T * hc_dim) != 0;
        ds4_gpu_tensor_set_stream_bf16(g->R, 0);
        if (ok) { ds4_gpu_tensor *swap = g->R; g->R = g->hc_u; g->hc_u = swap; }
    }
    ds4_gpu_tensor_set_stream_bf16(g->R, 0);
    if (ok && halves) ok = qwen4_graph_halves_finish(g, g->layer_end, half_row0, half_n, ffn_seq);
    if (ok && rows_skew) ok = qwen4_graph_rows_skew_finish(g, m, w, g->layer_end, rows_row0, rows_n, rows_seq);
    if (ok && rows_split) ok = qwen4_graph_rows_finish(g, g->layer_end, pos0, T, rows_row0, rows_n, rows_seq);
    const bool leader_alone_ok = qwen4_graph_tp_leader_alone_ok(g);
    if (ok && rows_split && g->tp_world > 1u &&
        (leader_alone_ok || (g->mtp_R && qwen4_mtp_prime_enabled() && !all_rows && !input_hc && !output_hc))) {
        const uint32_t gather_to = leader_alone_ok ? 0u : g->tp_world;
        ok = ds4_rows_gather(g->layer_end, g->tp_world, g->tp_rank, gather_to, rows_row0, rows_n, g->R,
                             (uint64_t)DS4_N_HC * DS4_N_EMBD * sizeof(float));
        if (ok && (gather_to == g->tp_world || g->tp_rank == 0u)) g->tp_stream_whole = true;
    } else if (ok && g->tp_world > 1u && !rows_split && (!leader_alone_ok || g->tp_rank == 0u)) {
        g->tp_stream_whole = true;
    }
    if (prof_on) {
        fprintf(stderr, "ds4: Qwen3.8 prefill stage ms/chunk (pos=%u T=%u ok=%d): "
                "ple %.1f hc_attn %.1f gdn %.1f attn %.1f hc_ffn %.1f moe %.1f\n",
                pos0, T, ok ? 1 : 0, 1000.0 * prof[0], 1000.0 * prof[1],
                1000.0 * prof[2], 1000.0 * prof[3], 1000.0 * prof[4], 1000.0 * prof[5]);
    }
#undef QWEN4_PROF
#undef QWEN4_FLUSH_AFTER
    if (all_rows && !argmax_out) {
        g->snap_logits_valid = false;
        g->snap_logit_rows = 0;
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (ok && g_qwen4_ssd_streaming && T != 1u && (logits_out || argmax_out) &&
        !metal_graph_stream_map_output(m, w)) ok = false;
#endif
    if (ok && (logits_out || argmax_out) && all_rows && g->layer_end + 1u == n_trunk) {
        ok = qwen4_graph_hc_mix(g, m, w->output_hc_norm, w->output_hc_down, w->output_hc_up, NULL, T) &&
             qwen4_gemv(g->logits, m, w->output, g->mixed, T);
    } else if (ok && (logits_out || argmax_out) && g->layer_end + 1u == n_trunk) {
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->R, (uint64_t)(T - 1u) * hc_dim * sizeof(float),
                                                   (uint64_t)hc_dim * sizeof(float));
        ok = last != NULL;
        if (ok) {
            ds4_gpu_tensor *R_save = g->R;
            g->R = last;
            ok = qwen4_graph_hc_mix(g, m, w->output_hc_norm, w->output_hc_down, w->output_hc_up, NULL, 1);
            g->R = R_save;
            ds4_gpu_tensor_free(last);
        }
        if (ok && vocab_slice) {
            ds4_gpu_tensor *slice = ds4_gpu_tensor_view(
                    g->logits, (uint64_t)g->tp_vocab_v0 * sizeof(float),
                    (uint64_t)g->tp_vocab_nv * sizeof(float));
            if (w->output->type == DS4_TENSOR_Q8_0) {
                const uint64_t row_bytes = ((uint64_t)w->output->dim[0] / 32u) * 34u;
                ok = slice && ds4_gpu_qwen4_matmul_q8_0_tensor(
                        slice, m->map, m->size,
                        w->output->abs_offset + (uint64_t)g->tp_vocab_v0 * row_bytes,
                        w->output->dim[0], g->tp_vocab_nv, g->mixed, 1) != 0;
            } else {
                const ds4_tensor out_slice = qwen4_tensor_rows(w->output, g->tp_vocab_v0, g->tp_vocab_nv);
                ok = slice && qwen4_gemv(slice, m, &out_slice, g->mixed, 1);
            }
            ds4_gpu_tensor_free(slice);
        } else if (ok) {
            ok = qwen4_gemv(g->logits, m, w->output, g->mixed, 1);
        }
    }
    if (ok && argmax_out) {
        const uint32_t rows = all_rows ? T : 1u;
        const uint64_t bytes = (uint64_t)rows * DS4_N_VOCAB * sizeof(float);
        ok = g->verify_argmax && g->snap_logits && rows <= g->snap_logit_cap &&
             ds4_gpu_tensor_copy(g->snap_logits, 0, g->logits, 0, bytes) != 0 &&
             qwen4_graph_argmax_rows(g, rows);
        g->snap_logits_valid = ok;
        g->snap_logit_rows = ok ? rows : 0u;
    }
    if (g->held_encode) return ok;
    const double t2 = timing ? now_sec() : 0.0;
    if (!ds4_gpu_end_commands()) ok = false;
    if (ok && ple_gpu_bad) {
        uint32_t bad_word = 1u;
        if (!ds4_gpu_tensor_read(g->tok_ids, (uint64_t)T * sizeof(uint32_t), &bad_word, sizeof(bad_word))) {
            ok = false;
        } else if (bad_word != 0u) {
            fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(EDOM));
            ok = false;
        }
    }
    static const char *sel_dump = (const char *)-1;
    if (sel_dump == (const char *)-1) sel_dump = getenv("DS4_QWEN4_SEL_DUMP");
    if (ok && sel_dump && g->sel_dump_rows > 0u) {
        const uint64_t n = (uint64_t)g->sel_dump_rows * g->k_blocks;
        uint32_t *rows = malloc(n * sizeof(uint32_t));
        FILE *f = rows ? fopen(sel_dump, "ab") : NULL;
        if (f && ds4_gpu_tensor_read(g->sel_blocks, 0, rows, n * sizeof(uint32_t))) {
            const uint32_t head[3] = {g->sel_dump_sp0, g->sel_dump_rows, g->k_blocks};
            fwrite(head, sizeof(head), 1, f);
            fwrite(rows, sizeof(uint32_t), n, f);
        }
        if (f) fclose(f);
        free(rows);
        g->sel_dump_rows = 0u;
    }
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
    if (tp_window && !ds4_tp_batch_block_end(g_tp_block_ctx)) {
        fprintf(stderr, "ds4: Qwen3.8 tensor-parallel verify window did not close (%u rows)\n", T);
        ok = false;
    }
#else
    (void)tp_window;
#endif
    const double t3 = timing ? now_sec() : 0.0;
    if (ok && logits_out && vocab_slice) {
        ok = ds4_gpu_tensor_read(g->logits, (uint64_t)g->tp_vocab_v0 * sizeof(float),
                                 logits_out + g->tp_vocab_v0,
                                 (uint64_t)g->tp_vocab_nv * sizeof(float)) != 0;
    } else if (ok && logits_out) {
        const uint64_t rows = all_rows ? T : 1u;
        ok = ds4_gpu_tensor_read(g->logits, 0, logits_out, rows * DS4_N_VOCAB * sizeof(float)) != 0;
    }
    if (ok && argmax_out) {
        const uint64_t rows = all_rows ? T : 1u;
        ok = ds4_gpu_tensor_read(g->verify_argmax, 0, argmax_out,
                                 rows * sizeof(argmax_out[0])) != 0;
    }
    if (ok && output_hc) {
        ok = (out_halves ? ds4_gpu_tensor_read(g->hc_u, 0, output_hc, (uint64_t)T * hc_dim * sizeof(uint16_t))
                         : ds4_gpu_tensor_read_stream_f32(g->R, 0, output_hc, (uint64_t)T * hc_dim)) != 0;
        g->rows_out_halves = ok && out_halves;
    }
    if (timing) {
        static double acc[5][4];
        static uint32_t n_calls[5];
        const uint32_t bucket = T <= 4u ? T : 0u;
        acc[bucket][0] += t1 - t0;
        acc[bucket][1] += t2 - t1;
        acc[bucket][2] += t3 - t2;
        acc[bucket][3] += now_sec() - t3;
        if (++n_calls[bucket] % 50u == 0u) {
            fprintf(stderr, "ds4: Qwen3.8 forward(T=%u) avg ms: stage %.3f encode %.3f gpu %.3f read %.3f\n", T,
                    1e3 * acc[bucket][0] / 50, 1e3 * acc[bucket][1] / 50,
                    1e3 * acc[bucket][2] / 50, 1e3 * acc[bucket][3] / 50);
            memset(acc[bucket], 0, sizeof(acc[bucket]));
        }
    }
    return qwen4_graph_forward_done(g, T, ok);
}

static bool qwen4_graph_forward_tokens(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                       const ds4_weights *w, const int *tokens,
                                       uint32_t T, float *logits_out, bool all_rows) {
    return qwen4_graph_forward_tokens_select(g, m, w, tokens, T,
                                             logits_out, all_rows, NULL, NULL, NULL, g->layer_start);
}

static bool qwen4_graph_held_stage(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   const int *tokens, uint32_t T, int32_t *argmax_out, ds4_spec_held *held) {
    bool deferred = false;
    bool ok = qwen4_graph_claim_shared(g) && qwen4_graph_stage_inputs(g, m, w, tokens, T, NULL, true, NULL, &deferred, NULL);
    if (ok) ok = ds4_spec_held_commit(held);
    else ds4_spec_held_drop(held);
    ok = ok && ds4_gpu_synchronize() != 0 &&
         ds4_gpu_tensor_read(g->verify_argmax, 0, argmax_out, (uint64_t)T * sizeof(argmax_out[0])) != 0;
    static bool said;
    if (ok && !said) {
        said = true;
        fprintf(stderr, "ds4: Qwen3.8 encodes the next verify while the drafter runs\n");
    }
    return qwen4_graph_forward_done(g, T, ok);
}

#define QWEN4_WIDE_BATCH_LOGIT_TAG 0x80000000u

static bool qwen4_session_has_live_wide_logits(const ds4_qwen4_gpu_graph *g,
                                               const ds4_qwen4_gpu_graph *arena) {
    return g && arena && arena->batch_logits && !g->snap_logits_valid &&
           (g->snap_logit_rows & QWEN4_WIDE_BATCH_LOGIT_TAG) != 0u &&
           g->wide_logit_arena == arena && g->wide_logits_epoch == arena->wide_logits_epoch;
}

static void qwen4_arena_remove_wide_logit_owner(ds4_qwen4_gpu_graph *arena, const ds4_session *s) {
    if (!arena || !s) return;
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < arena->wide_logit_owner_count; i++) {
        if (arena->wide_logit_owners[i] != s) arena->wide_logit_owners[out++] = arena->wide_logit_owners[i];
    }
    arena->wide_logit_owner_count = out;
}

static bool qwen4_arena_evict_wide_logits(ds4_qwen4_gpu_graph *arena,
                                          ds4_session *const *keep, uint32_t keep_n) {
    if (!arena) return true;
    const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    bool ok = true;
    for (uint32_t idx = 0u; idx < arena->wide_logit_owner_count; idx++) {
        ds4_session *s = arena->wide_logit_owners[idx];
        if (!s) continue;
        bool kept = false;
        for (uint32_t k = 0u; k < keep_n; k++) {
            if (keep[k] == s) { kept = true; break; }
        }
        ds4_qwen4_gpu_graph *sg = &s->qwen4_graph;
        if (!qwen4_session_has_live_wide_logits(sg, arena)) continue;
        if (kept) {
            sg->snap_logit_rows = 0u;
            sg->wide_logit_arena = NULL;
            sg->wide_logit_span = 0u;
            continue;
        }
        const uint32_t row0 = sg->snap_logit_rows & ~QWEN4_WIDE_BATCH_LOGIT_TAG;
        const uint32_t span = sg->wide_logit_span;
        const uint64_t src_off = (uint64_t)row0 * row_bytes;
        const uint64_t copy_bytes = (uint64_t)span * row_bytes;
        if (span > 0u && sg->snap_logits && span <= sg->snap_logit_cap &&
            ds4_gpu_tensor_bytes(arena->batch_logits) >= src_off + copy_bytes) {
            const bool active = ds4_gpu_commands_active() != 0;
            if (!active && !ds4_gpu_begin_commands()) { ok = false; break; }
            const bool copied = ds4_gpu_tensor_copy(sg->snap_logits, 0,
                                                    arena->batch_logits, src_off, copy_bytes) != 0;
            if (!active && !ds4_gpu_end_commands()) { ok = false; break; }
            if (!copied) { ok = false; break; }
            if (s->qwen4_device_logits_valid &&
                s->qwen4_device_logits_row >= row0 &&
                s->qwen4_device_logits_row < row0 + span) {
                s->qwen4_device_logits_row -= row0;
            } else {
                s->qwen4_device_logits_valid = false;
            }
            sg->snap_logits_valid = true;
            sg->snap_logit_rows = span;
        } else {
            if (ds4_gpu_commands_active() && !ds4_gpu_flush_commands()) { ok = false; break; }
            if (s->qwen4_device_logits_valid) {
                const uint64_t doff = (uint64_t)s->qwen4_device_logits_row * row_bytes;
                if (ds4_gpu_tensor_bytes(arena->batch_logits) >= doff + row_bytes &&
                    ds4_gpu_tensor_read(arena->batch_logits, doff, s->logits, row_bytes)) {
                    s->qwen4_device_logits_materialized++;
                } else {
                    ok = false;
                }
                s->qwen4_device_logits_valid = false;
            }
            if (ok && span > 0u && (sg->snap_valid || sg->snap2_valid) &&
                ds4_gpu_tensor_bytes(arena->batch_logits) >= src_off + copy_bytes) {
                if (!s->qwen4_verify_logits)
                    s->qwen4_verify_logits = xmalloc(5u * (size_t)DS4_N_VOCAB * sizeof(float));
                if (!ds4_gpu_tensor_read(arena->batch_logits, src_off,
                                         s->qwen4_verify_logits, copy_bytes)) {
                    ok = false;
                }
            }
            sg->snap_logits_valid = false;
            sg->snap_logit_rows = 0u;
        }
        sg->wide_logit_arena = NULL;
        sg->wide_logit_span = 0u;
    }
    arena->wide_logit_owner_count = 0u;
    arena->wide_logits_epoch++;
    return ok;
}

bool qwen4_graph_read_saved_logit_row(ds4_qwen4_gpu_graph *g,
                                             uint32_t row, float *logits_out) {
    if (!g || !logits_out) return false;
    const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (qwen4_session_has_live_wide_logits(g, g->wide_logit_arena)) {
        const uint64_t src = (uint64_t)row * row_bytes;
        if (ds4_gpu_tensor_bytes(g->wide_logit_arena->batch_logits) < src + row_bytes) return false;
        return ds4_gpu_tensor_read(g->wide_logit_arena->batch_logits, src, logits_out, row_bytes) != 0;
    }
    if (!g->snap_logits_valid || row >= g->snap_logit_rows || !g->snap_logits) {
        return false;
    }
    return ds4_gpu_tensor_read(g->snap_logits, (uint64_t)row * row_bytes,
                               logits_out, row_bytes) != 0;
}

bool qwen4_graph_read_saved_topk(ds4_qwen4_gpu_graph *g,
                                        uint32_t row,
                                        uint32_t k,
                                        int32_t *ids,
                                        float *values) {
#ifdef DS4_HAS_QWEN4_METAL
    if (!g || !ids || !values ||
        !g->sample_ids || !g->sample_values || k == 0u ||
        k > DS4_COMPACT_SAMPLE_CAP || k > DS4_N_VOCAB) {
        return false;
    }
    const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    ds4_gpu_tensor *backing = NULL;
    if (qwen4_session_has_live_wide_logits(g, g->wide_logit_arena)) {
        if (ds4_gpu_tensor_bytes(g->wide_logit_arena->batch_logits) < (uint64_t)(row + 1u) * row_bytes)
            return false;
        backing = g->wide_logit_arena->batch_logits;
    } else if (g->snap_logits_valid && row < g->snap_logit_rows && g->snap_logits) {
        backing = g->snap_logits;
    } else {
        return false;
    }
    ds4_gpu_tensor *src = ds4_gpu_tensor_view(
        backing, (uint64_t)row * row_bytes, row_bytes);
    const bool began = src && ds4_gpu_begin_commands() != 0;
    bool ok = began;
    if (ok) {
        ok = ds4_gpu_topk_values_tensor(g->sample_ids, g->sample_values,
                                        src, DS4_N_VOCAB, k) != 0;
    }
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else if (began) (void)ds4_gpu_synchronize();
    ds4_gpu_tensor_free(src);
    if (ok) {
        ok = ds4_gpu_tensor_read(g->sample_ids, 0, ids,
                                 (uint64_t)k * sizeof(ids[0])) != 0 &&
             ds4_gpu_tensor_read(g->sample_values, 0, values,
                                 (uint64_t)k * sizeof(values[0])) != 0;
    }
    return ok;
#else
    (void)g; (void)row; (void)k; (void)ids; (void)values;
    return false;
#endif
}

static bool qwen4_graph_forward_token(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                      int token, float *logits_out) {
    return qwen4_graph_forward_tokens(g, m, w, &token, 1, logits_out, false);
}

static bool qwen4_graph_has_snapshot_set(const ds4_qwen4_gpu_graph *g,
                                         ds4_gpu_tensor *const *snap_state,
                                         const ds4_gpu_tensor *snap_ple) {
    if (g->ple_hist && !snap_ple) return false;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (g->layer_lin_state[il] && !snap_state[il]) return false;
    }
    return true;
}

static bool qwen4_graph_has_snap(const ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_has_snapshot_set(g, g->snap_lin_state, g->snap_ple_hist);
}

static bool qwen4_graph_has_snap2(const ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_has_snapshot_set(g, g->snap2_lin_state, g->snap2_ple_hist);
}

static bool qwen4_graph_state_copy_set_ex(ds4_qwen4_gpu_graph *g, bool save,
                                          ds4_gpu_tensor **snap_state, ds4_gpu_tensor **snap_hist,
                                          ds4_gpu_tensor **snap_ple, int *snap_prev,
                                          uint32_t *snap_pos, int32_t *snap_mrope, bool wait) {
    if (g->ple_hist && !*snap_ple) return false;
    const uint64_t v_heads = g->tp_delta_split ? g->tp_vheads : DS4_N_LIN_V_HEAD;
    const uint64_t conv_dim = g->tp_delta_split
        ? (2ull * DS4_N_LIN_K_HEAD + v_heads) * DS4_N_LIN_HEAD_DIM
        : DS4_N_LIN_CONV_DIM;
    const uint64_t v_dim = v_heads * DS4_N_LIN_HEAD_DIM;
    const uint64_t state_bytes = v_dim * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint64_t hist_bytes = (uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim * sizeof(float);
    if (!glm_graph_begin_commands_if_needed()) return false;
    bool ok = true, any = g->ple_hist != NULL;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        if (!snap_state[il] || !g->layer_lin_state[il]) continue;
        any = true;
        ds4_gpu_tensor *st = g->layer_lin_state[il], *ss = snap_state[il];
        ds4_gpu_tensor *ht = g->layer_lin_hist[il], *hs = snap_hist[il];
        ok = ds4_gpu_tensor_copy(save ? ss : st, 0, save ? st : ss, 0, state_bytes) != 0 &&
             ds4_gpu_tensor_copy(save ? hs : ht, 0, save ? ht : hs, 0, hist_bytes) != 0;
    }
    if (!any) ok = false;
    if (ok && g->ple_hist) {
        const uint64_t ple_bytes = ds4_gpu_tensor_bytes(g->ple_hist);
        ok = ds4_gpu_tensor_copy(save ? *snap_ple : g->ple_hist, 0,
                                 save ? g->ple_hist : *snap_ple, 0, ple_bytes) != 0;
    }
    if (wait && !ds4_gpu_end_commands()) ok = false;
    if (save) {
        memcpy(snap_prev, g->ple_prev, sizeof(g->ple_prev));
        *snap_pos = g->pos;
        *snap_mrope = g->mrope_delta;
    } else {
        memcpy(g->ple_prev, snap_prev, sizeof(g->ple_prev));
        g->pos = *snap_pos;
        g->mrope_delta = *snap_mrope;
    }
    return ok;
}

static bool qwen4_graph_state_copy_set(ds4_qwen4_gpu_graph *g, bool save,
                                       ds4_gpu_tensor **snap_state, ds4_gpu_tensor **snap_hist,
                                       ds4_gpu_tensor **snap_ple, int *snap_prev,
                                       uint32_t *snap_pos, int32_t *snap_mrope) {
    return qwen4_graph_state_copy_set_ex(g, save, snap_state, snap_hist, snap_ple, snap_prev, snap_pos, snap_mrope,
                                         true);
}

static bool qwen4_graph_state_copy(ds4_qwen4_gpu_graph *g, bool save) {
    return qwen4_graph_state_copy_set(g, save, g->snap_lin_state, g->snap_lin_hist,
                                      &g->snap_ple_hist, g->snap_ple_prev,
                                      &g->snap_pos, &g->snap_mrope_delta);
}

static bool qwen4_graph_state_save_stream(ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_state_copy_set_ex(g, true, g->snap_lin_state, g->snap_lin_hist, &g->snap_ple_hist,
                                         g->snap_ple_prev, &g->snap_pos, &g->snap_mrope_delta, false);
}

static bool qwen4_graph_state_copy2(ds4_qwen4_gpu_graph *g, bool save) {
    return qwen4_graph_state_copy_set(g, save, g->snap2_lin_state, g->snap2_lin_hist,
                                      &g->snap2_ple_hist, g->snap2_ple_prev,
                                      &g->snap2_pos, &g->snap2_mrope_delta);
}

static bool qwen4_graph_state_copy3(ds4_qwen4_gpu_graph *g, bool save) {
    return qwen4_graph_state_copy_set(g, save, g->snap3_lin_state, g->snap3_lin_hist,
                                      &g->snap3_ple_hist, g->snap3_ple_prev,
                                      &g->snap3_pos, &g->snap3_mrope_delta);
}

static bool qwen4_graph_state_copy0(ds4_qwen4_gpu_graph *g, bool save) {
    return qwen4_graph_state_copy_set(g, save, g->snap0_lin_state, g->snap0_lin_hist,
                                      &g->snap0_ple_hist, g->snap0_ple_prev,
                                      &g->snap0_pos, &g->snap0_mrope_delta);
}

static bool qwen4_graph_state_save0_stream(ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_state_copy_set_ex(g, true, g->snap0_lin_state, g->snap0_lin_hist, &g->snap0_ple_hist,
                                         g->snap0_ple_prev, &g->snap0_pos, &g->snap0_mrope_delta, false);
}

enum { QWEN4_PACKED_START_LOGIT_ROW = 2 };

static bool qwen4_session_snap0_logits_stream(ds4_session *s) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (s->qwen4_device_logits_valid) {
        if (!g->snap0_logits) return false;
        const ds4_qwen4_gpu_graph *arena = s->engine ? s->engine->qwen4_shared_workspace : NULL;
        if (qwen4_session_has_live_wide_logits(g, arena)) {
            const uint64_t src = (uint64_t)s->qwen4_device_logits_row * row_bytes;
            if (ds4_gpu_tensor_bytes(arena->batch_logits) < src + row_bytes) return false;
            if (!glm_graph_begin_commands_if_needed() ||
                !ds4_gpu_tensor_copy(g->snap0_logits, 0, arena->batch_logits, src, row_bytes)) return false;
            g->snap0_logits_gpu = true;
            return true;
        }
        if (!g->snap_logits_valid || s->qwen4_device_logits_row >= g->snap_logit_rows || !g->snap_logits) return false;
        if (!glm_graph_begin_commands_if_needed() ||
            !ds4_gpu_tensor_copy(g->snap0_logits, 0, g->snap_logits, (uint64_t)s->qwen4_device_logits_row * row_bytes,
                                 row_bytes)) return false;
        g->snap0_logits_gpu = true;
        return true;
    }
    if (!s->qwen4_verify_logits) s->qwen4_verify_logits = xmalloc(5u * (size_t)DS4_N_VOCAB * sizeof(float));
    memcpy(s->qwen4_verify_logits + (size_t)4u * DS4_N_VOCAB, s->logits, (size_t)row_bytes);
    return true;
}

static bool qwen4_prefill_snaps_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("DS4_QWEN4_PREFILL_SNAPS");
        enabled = (env && env[0] && strcmp(env, "0") == 0) ? 0 : 1;
    }
    return enabled != 0;
}

static bool qwen4_prefill_snap_entry_alloc(qwen4_prefill_snap_entry *e) {
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    e->ple_hist = qwen4_graph_alloc_f32(
        (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC);
    e->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    if (!e->ple_hist || !e->logits) return false;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!ds4_qwen4_layer_is_linear(il)) continue;
        e->lin_state[il] = qwen4_graph_alloc_f32(v_dim * DS4_N_LIN_HEAD_DIM);
        e->lin_hist[il] = qwen4_graph_alloc_f32((uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim);
        if (!e->lin_state[il] || !e->lin_hist[il]) return false;
    }
    return true;
}

static void qwen4_prefill_snap_entry_free(qwen4_prefill_snap_entry *e) {
    ds4_gpu_tensor_free(e->ple_hist);
    e->ple_hist = NULL;
    ds4_gpu_tensor_free(e->mtp_frontier);
    e->mtp_frontier = NULL;
    free(e->logits);
    e->logits = NULL;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(e->lin_state[il]);
        ds4_gpu_tensor_free(e->lin_hist[il]);
        e->lin_state[il] = e->lin_hist[il] = NULL;
    }
    e->valid = false;
}

static qwen4_prefill_snap_entry *qwen4_prefill_snap_slot(
        ds4_qwen4_gpu_graph *g, uint32_t pos) {
    if (g->prefill_snap_count < DS4_QWEN4_PREFILL_SNAP_RING_MAX)
        return &g->prefill_snaps[g->prefill_snap_count++];
    qwen4_prefill_snap_entry *best = &g->prefill_snaps[0];
    uint32_t dist = best->pos > pos ? best->pos - pos : pos - best->pos;
    for (uint32_t i = 1; i < g->prefill_snap_count; i++) {
        qwen4_prefill_snap_entry *e = &g->prefill_snaps[i];
        if (!e->valid) return e;
        const uint32_t d = e->pos > pos ? e->pos - pos : pos - e->pos;
        if (d < dist) { dist = d; best = e; }
    }
    return best;
}

static bool qwen4_prefill_snap_has_pos(ds4_qwen4_gpu_graph *g, uint32_t pos) {
    for (uint32_t i = 0; i < g->prefill_snap_count; i++)
        if (g->prefill_snaps[i].valid && g->prefill_snaps[i].pos == pos) return true;
    return false;
}

static void qwen4_prefill_snap_save(ds4_qwen4_gpu_graph *g, const float *logits,
                                    uint32_t pos, const ds4_gpu_tensor *frontier, uint32_t row) {
    if (frontier && (!pos || g->mtp_pos < pos - 1u)) return;
    if (qwen4_prefill_snap_has_pos(g, pos)) return;
    qwen4_prefill_snap_entry *e = qwen4_prefill_snap_slot(g, pos);
    qwen4_prefill_snap_entry_free(e);
    const uint64_t bytes = qwen4_mtp_frontier_bytes();
    if (!qwen4_prefill_snap_entry_alloc(e) ||
        (frontier && (!qwen4_gpu_has_room(bytes) ||
                      !(e->mtp_frontier = ds4_gpu_tensor_alloc(bytes))))) {
        qwen4_prefill_snap_entry_free(e);
        return;
    }
    bool ok = qwen4_graph_state_copy_set_ex(g, true, e->lin_state, e->lin_hist,
                                           &e->ple_hist, e->ple_prev, &e->pos, &e->mrope_delta, false);
    if (ok && frontier)
        ok = ds4_gpu_tensor_copy(e->mtp_frontier, 0, frontier, (uint64_t)row * bytes, bytes) != 0;
    if (!ds4_gpu_end_commands()) ok = false;
    if (!ok) return;
    memcpy(e->logits, logits, (size_t)DS4_N_VOCAB * sizeof(float));
    e->pos = pos;
    e->valid = true;
}

static void qwen4_graph_prefill_snap_begin(ds4_qwen4_gpu_graph *g, uint32_t prompt_len) {
    g->prefill_snap_prompt_len = qwen4_prefill_snaps_enabled() ? prompt_len : 0;
    g->prefill_snap_next_mark = 0;
    g->prefill_snap_next_down = 0;
}

static void qwen4_graph_prefill_snap_boundary(ds4_qwen4_gpu_graph *g,
                                              const float *logits, uint32_t pos,
                                              const ds4_gpu_tensor *frontier, uint32_t row) {
    const uint32_t L = g->prefill_snap_prompt_len;
    if (!L || pos < DS4_QWEN4_PREFILL_SNAP_MIN_POS) return;
    if (pos >= L) {
        qwen4_prefill_snap_save(g, logits, L, frontier, row);
        return;
    }
    bool claim = false;
    while (g->prefill_snap_next_mark < DS4_QWEN4_PREFILL_SNAP_UP_STEPS &&
           pos >= DS4_QWEN4_PREFILL_SNAP_MIN_POS << g->prefill_snap_next_mark) {
        g->prefill_snap_next_mark++;
        claim = true;
    }
    while (g->prefill_snap_next_down < DS4_QWEN4_PREFILL_SNAP_DOWN_STEPS &&
           L - (DS4_QWEN4_PREFILL_SNAP_MIN_POS << g->prefill_snap_next_down) > 0 &&
           pos >= L - (DS4_QWEN4_PREFILL_SNAP_MIN_POS << g->prefill_snap_next_down)) {
        g->prefill_snap_next_down++;
        claim = true;
    }
    if (claim) qwen4_prefill_snap_save(g, logits, pos, frontier, row);
}

uint32_t qwen4_graph_prefill_snap_best(ds4_session *s, uint32_t max_pos) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const bool need_frontier = qwen4_mtp_wide_configured(s);
    uint32_t best = 0;
    for (uint32_t i = 0; i < g->prefill_snap_count; i++) {
        const qwen4_prefill_snap_entry *e = &g->prefill_snaps[i];
        if (e->valid && (!need_frontier || e->mtp_frontier) && e->pos <= max_pos && e->pos > best)
            best = e->pos;
    }
    return best;
}

bool qwen4_graph_prefill_snap_restore(ds4_session *s, qwen4_prefill_snap_entry *e) {
    if (!e || !e->valid || !e->ple_hist || (qwen4_mtp_wide_configured(s) && !e->mtp_frontier))
        return false;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    g->mtp_prime_last_valid = false;
    bool ok = qwen4_graph_state_copy_set_ex(g, false, e->lin_state, e->lin_hist,
                                           &e->ple_hist, e->ple_prev, &e->pos, &e->mrope_delta, false);
    if (ok && e->mtp_frontier)
        ok = qwen4_graph_mtp_save_frontier(g, e->mtp_frontier, 0, e->pos - 1u);
    if (!ds4_gpu_end_commands()) ok = false;
    if (ok) {
        if (e->mtp_frontier) {
            g->mtp_pos = e->pos - 1u;
            g->mtp_prefix_unverified = false;
            if (!s->engine || !s->engine->tp.active) g->mtp_tp_workers_unverified = false;
            qwen4_spec_reset_depth_state(s);
        } else {
#ifdef DS4_HAS_QWEN4_METAL
            const bool wide = qwen4_session_wide_requested();
#else
            const bool wide = false;
#endif
            if (g->mtp_R && (wide || g->mtp_pos + 1u < e->pos))
                g->mtp_prefix_unverified = true;
        }
    }
    if (!ok) g->mtp_prime_last_valid = false;
    return ok;
}

qwen4_prefill_snap_entry *qwen4_graph_prefill_snap_entry_at(
        ds4_qwen4_gpu_graph *g, uint32_t pos) {
    for (uint32_t i = 0; i < g->prefill_snap_count; i++)
        if (g->prefill_snaps[i].valid && g->prefill_snaps[i].pos == pos)
            return &g->prefill_snaps[i];
    return NULL;
}

static bool qwen4_graph_state_swap(ds4_qwen4_gpu_graph *g) {
    if (!qwen4_graph_has_snap(g)) return false;
    if (g->tp_whole_ready) {
        if (!qwen4_graph_state_copy(g, false)) return false;
        g->snap_valid = false;
        return true;
    }
    const char *env = getenv("DS4_QWEN4_MTP_SWAP_RESTORE");
    if (env && env[0] && strcmp(env, "0") == 0) return qwen4_graph_state_copy(g, false);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->snap_lin_state[il]) continue;
        ds4_gpu_tensor *t = g->layer_lin_state[il];
        g->layer_lin_state[il] = g->snap_lin_state[il];
        g->snap_lin_state[il] = t;
        t = g->layer_lin_hist[il];
        g->layer_lin_hist[il] = g->snap_lin_hist[il];
        g->snap_lin_hist[il] = t;
    }
    if (g->ple_hist) {
        ds4_gpu_tensor *t = g->ple_hist;
        g->ple_hist = g->snap_ple_hist;
        g->snap_ple_hist = t;
    }
    memcpy(g->ple_prev, g->snap_ple_prev, sizeof(g->ple_prev));
    g->pos = g->snap_pos;
    g->mrope_delta = g->snap_mrope_delta;
    g->snap_valid = false;
    return true;
}

static bool qwen4_graph_ensure_snapshot(ds4_qwen4_gpu_graph *g,
                                        ds4_gpu_tensor **state, ds4_gpu_tensor **hist,
                                        ds4_gpu_tensor **ple) {
    if (qwen4_graph_has_snapshot_set(g, state, *ple)) return true;
    if (!qwen4_graph_has_snap(g)) return false;
    if (g->ple_hist && !*ple) {
        *ple = ds4_gpu_tensor_alloc(ds4_gpu_tensor_bytes(g->snap_ple_hist));
        if (!*ple) return false;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->snap_lin_state[il] || state[il]) continue;
        state[il] = ds4_gpu_tensor_alloc(ds4_gpu_tensor_bytes(g->snap_lin_state[il]));
        hist[il] = ds4_gpu_tensor_alloc(ds4_gpu_tensor_bytes(g->snap_lin_hist[il]));
        if (!state[il] || !hist[il]) {
            for (uint32_t j = 0; j <= il; j++) {
                ds4_gpu_tensor_free(state[j]);
                ds4_gpu_tensor_free(hist[j]);
                state[j] = hist[j] = NULL;
            }
            ds4_gpu_tensor_free(*ple);
            *ple = NULL;
            return false;
        }
    }
    return true;
}

static bool qwen4_graph_ensure_snap2(ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_ensure_snapshot(g, g->snap2_lin_state, g->snap2_lin_hist, &g->snap2_ple_hist);
}

static bool qwen4_graph_ensure_snap3(ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_ensure_snapshot(g, g->snap3_lin_state, g->snap3_lin_hist, &g->snap3_ple_hist);
}

static bool qwen4_graph_verify_begin(ds4_qwen4_gpu_graph *g, uint32_t T) {
    if (!g->snap_ple_hist || T < 2u || T > 4u) return false;
    if (T >= 3u && !g->snap2_ple_hist && !qwen4_graph_ensure_snap2(g)) return false;
    if (T >= 4u && !g->snap3_ple_hist && !qwen4_graph_ensure_snap3(g)) return false;
    g->snap_after_first = true;
    g->snap_after_second = T >= 3u;
    g->snap_after_third = T >= 4u;
    g->snap_valid = g->snap2_valid = g->snap3_valid = false;
    g->verify_rows_exact = T >= 3u ? 4u : 0u;
    ds4_gpu_set_verify_rows_exact(g->verify_rows_exact);
    return true;
}

static void qwen4_graph_verify_end(ds4_qwen4_gpu_graph *g) {
    ds4_gpu_set_verify_rows_exact(0u);
    g->verify_rows_exact = 0u;
    g->snap_after_first = g->snap_after_second = g->snap_after_third = false;
}

static bool qwen4_graph_ensure_snap0(ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_ensure_snapshot(g, g->snap0_lin_state, g->snap0_lin_hist, &g->snap0_ple_hist);
}

static bool qwen4_graph_state_swap2(ds4_qwen4_gpu_graph *g) {
    if (!qwen4_graph_has_snap2(g)) return false;
    if (g->tp_whole_ready) {
        if (!qwen4_graph_state_copy2(g, false)) return false;
        g->snap2_valid = false;
        return true;
    }
    const char *env = getenv("DS4_QWEN4_MTP_SWAP_RESTORE");
    if (env && env[0] && strcmp(env, "0") == 0) return qwen4_graph_state_copy2(g, false);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->snap2_lin_state[il]) continue;
        ds4_gpu_tensor *t = g->layer_lin_state[il];
        g->layer_lin_state[il] = g->snap2_lin_state[il];
        g->snap2_lin_state[il] = t;
        t = g->layer_lin_hist[il];
        g->layer_lin_hist[il] = g->snap2_lin_hist[il];
        g->snap2_lin_hist[il] = t;
    }
    if (g->ple_hist) {
        ds4_gpu_tensor *t = g->ple_hist;
        g->ple_hist = g->snap2_ple_hist;
        g->snap2_ple_hist = t;
    }
    memcpy(g->ple_prev, g->snap2_ple_prev, sizeof(g->ple_prev));
    g->pos = g->snap2_pos;
    g->mrope_delta = g->snap2_mrope_delta;
    g->snap2_valid = false;
    return true;
}

static bool qwen4_graph_state_swap3(ds4_qwen4_gpu_graph *g) {
    if (!g->snap3_ple_hist) return false;
    if (g->tp_whole_ready) {
        if (!qwen4_graph_state_copy3(g, false)) return false;
        g->snap3_valid = false;
        return true;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->snap3_lin_state[il]) continue;
        ds4_gpu_tensor *t = g->layer_lin_state[il];
        g->layer_lin_state[il] = g->snap3_lin_state[il];
        g->snap3_lin_state[il] = t;
        t = g->layer_lin_hist[il];
        g->layer_lin_hist[il] = g->snap3_lin_hist[il];
        g->snap3_lin_hist[il] = t;
    }
    ds4_gpu_tensor *t = g->ple_hist;
    g->ple_hist = g->snap3_ple_hist;
    g->snap3_ple_hist = t;
    memcpy(g->ple_prev, g->snap3_ple_prev, sizeof(g->ple_prev));
    g->pos = g->snap3_pos;
    g->mrope_delta = g->snap3_mrope_delta;
    g->snap3_valid = false;
    return true;
}

static void qwen4_graph_win_free(ds4_qwen4_gpu_graph *g) {
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(g->win_lin[il]);
        g->win_lin[il] = NULL;
    }
    ds4_gpu_tensor_free(g->win_ple);
    ds4_gpu_tensor_free(g->win_R);
    ds4_gpu_tensor_free(g->mtp_chain_tok);
    g->win_ple = g->win_R = g->mtp_chain_tok = NULL;
    g->win_ready = false;
    g->win_R_pending = false;
}

static bool qwen4_graph_win_ensure(ds4_qwen4_gpu_graph *g) {
    if (g->win_ready) return true;
    if (!g->snap_ple_hist || g->tp_delta_split || g->tp_world > 1u || g->layer_start != 0u) return false;
    const uint64_t C = DS4_N_LIN_CONV_DIM, V = DS4_N_LIN_V_HEAD, R = DS4_SPEC_WINDOW_MAX;
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    bool ok = true;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        if (!g->snap_lin_state[il]) continue;
        g->win_lin[il] = qwen4_graph_alloc_f32(R * (2u * C + 2u * V));
        ok = g->win_lin[il] != NULL;
    }
    if (ok) {
        g->win_ple = qwen4_graph_alloc_f32(R * hc_dim);
        g->win_R = qwen4_graph_alloc_f32(R * hc_dim);
        if (!g->mtp_chain_tok) g->mtp_chain_tok = qwen4_graph_alloc_f32(R);
        ok = g->win_ple && g->win_R && g->mtp_chain_tok;
    }
    if (!ok) {
        qwen4_graph_win_free(g);
        return false;
    }
    g->win_ready = true;
    return true;
}

static bool qwen4_graph_win_keep_inputs(ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t T, bool raw) {
    ds4_gpu_tensor *dst = g->win_lin[il];
    if (!dst || g->win_row0 + T > DS4_SPEC_WINDOW_MAX) return false;
    const uint64_t f = sizeof(float), C = DS4_N_LIN_CONV_DIM, V = DS4_N_LIN_V_HEAD, R = DS4_SPEC_WINDOW_MAX;
    const uint64_t r0 = g->win_row0;
    if (raw) return ds4_gpu_tensor_copy(dst, r0 * C * f, g->qkv, 0, (uint64_t)T * C * f) != 0;
    return ds4_gpu_tensor_copy(dst, (R * C + r0 * C) * f, g->qkv, 0, (uint64_t)T * C * f) != 0 &&
           ds4_gpu_tensor_copy(dst, (2u * R * C + r0 * V) * f, g->ga, 0, (uint64_t)T * V * f) != 0 &&
           ds4_gpu_tensor_copy(dst, (2u * R * C + R * V + r0 * V) * f, g->gb, 0, (uint64_t)T * V * f) != 0;
}

static bool qwen4_graph_win_keep_rows(ds4_qwen4_gpu_graph *g, uint32_t pos0, uint32_t n) {
    if (!g->win_ready || n == 0u || n > DS4_SPEC_WINDOW_MAX || !g->snap_ple_hist) return false;
    const uint64_t f = sizeof(float), C = DS4_N_LIN_CONV_DIM, V = DS4_N_LIN_V_HEAD, R = DS4_SPEC_WINDOW_MAX;
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    if (!glm_graph_begin_commands_if_needed()) return false;
    const uint32_t cap = ds4_gpu_verify_rows_exact();
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
    bool ok = true;
    for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++) {
        if (!g->win_lin[il] || !g->snap_lin_state[il]) continue;
        ds4_gpu_tensor *t = g->layer_lin_state[il];
        g->layer_lin_state[il] = g->snap_lin_state[il];
        g->snap_lin_state[il] = t;
        ok = ds4_gpu_history_after_rows_tensor(g->layer_lin_hist[il], g->snap_lin_hist[il], g->win_lin[il],
                                               DS4_N_LIN_CONV - 1u, C, n) != 0;
        ds4_gpu_tensor *qkv = ds4_gpu_tensor_view(g->win_lin[il], R * C * f, (uint64_t)n * C * f);
        ds4_gpu_tensor *ga = ds4_gpu_tensor_view(g->win_lin[il], 2u * R * C * f, (uint64_t)n * V * f);
        ds4_gpu_tensor *gb = ds4_gpu_tensor_view(g->win_lin[il], (2u * R * C + R * V) * f, (uint64_t)n * V * f);
        ok = ok && qkv && ga && gb &&
             ds4_gpu_qwen4_gdn_scan_tensor(g->lin_o, g->layer_lin_state[il], qkv, ga, gb, n,
                                           DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM,
                                           NULL, 0u, NULL, 1u, NULL, 2u) != 0;
        ds4_gpu_tensor_free(gb);
        ds4_gpu_tensor_free(ga);
        ds4_gpu_tensor_free(qkv);
    }
    if (ok) {
        ok = ds4_gpu_history_after_rows_tensor(g->ple_hist, g->snap_ple_hist, g->win_ple,
                                               (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM, hc_dim, n) != 0;
    }
    ds4_gpu_set_verify_rows_exact(cap);
    memcpy(g->ple_prev, g->win_ple_prev[n - 1u], sizeof(g->ple_prev));
    g->mrope_delta = g->win_mrope_delta[n - 1u];
    g->pos = pos0 + n;
    g->snap_valid = false;
    if (g->tp_whole_active) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            if (g->layer_lin_state[il]) g->tp_whole_state[il] = g->layer_lin_state[il];
            if (g->layer_lin_hist[il]) g->tp_whole_hist[il] = g->layer_lin_hist[il];
        }
    } else {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            if (g->tp_slice_state[il] && g->layer_lin_state[il]) g->tp_slice_state[il] = g->layer_lin_state[il];
            if (g->tp_slice_hist[il] && g->layer_lin_hist[il]) g->tp_slice_hist[il] = g->layer_lin_hist[il];
        }
    }
    return ok;
}

static bool qwen4_graph_mtp_steps_impl(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                      uint32_t row, const int *next_tokens, uint32_t T, uint32_t idx, bool want_logits,
                                      float *logits_out, int *draft_out, bool read_back) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint64_t source_rows = ds4_gpu_tensor_bytes(g->R) / ((uint64_t)E * hc * sizeof(float));
    if (!g->mtp_R || T == 0u || T > 4u || T > g->cap_tokens || idx > g->ctx_cap || T > g->ctx_cap - idx ||
        row > source_rows || T > source_rows - row) return false;
    ds4_qwen4_draft_choice choice = { QWEN4_DRAFT_HOST, DS4_N_VOCAB };
    const bool proposal = want_logits && (draft_out || !read_back) && !logits_out;
    if (g->tp_world > 1u && proposal && !qwen4_mtp_draft_choice(g, w->output, false, &choice)) return false;
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    for (uint32_t t = 0; t < T; t++) {
        if (next_tokens[t] < 0 || next_tokens[t] >= (int)DS4_N_VOCAB) return false;
        qwen4_ref_row(m, w->token_embd, (uint64_t)next_tokens[t], g->host_row + (uint64_t)t * E);
    }
    if (!ds4_gpu_tensor_write(g->mtp_e, 0, g->host_row, (uint64_t)T * E * sizeof(float)) ||
        !glm_graph_begin_commands_if_needed()) return false;
    ds4_gpu_tensor *R_save = g->R;
    bool ok = true;
    const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
    const uint64_t cat_bytes = (hc + 1u) * 2u * emb_bytes;
    const uint64_t proj_bytes = (hc + 1u) * emb_bytes;
    const bool rows_once = T >= 2u && qwen4_fuse_on(QWEN4_FUSE_MTP_ROWS);
    if (rows_once) {
        ds4_gpu_tensor *R_rows = ds4_gpu_tensor_view(R_save, (uint64_t)row * hc * emb_bytes,
                                                     (uint64_t)T * hc * emb_bytes);
        ok = R_rows && ds4_gpu_qwen4_mtp_stage_rows_tensor(g->mtp_cat, g->mtp_e, R_rows, m->map, m->size,
                                                           l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset,
                                                           E, hc, DS4_RMS_EPS, T);
        ds4_gpu_tensor_free(R_rows);
    }
    for (uint32_t t = 0; !rows_once && t < T && ok; t++) {
        ds4_gpu_tensor *e_row = ds4_gpu_tensor_view(g->mtp_e, t * emb_bytes, emb_bytes);
        ds4_gpu_tensor *R_row = ds4_gpu_tensor_view(R_save, (uint64_t)(row + t) * hc * emb_bytes, hc * emb_bytes);
        ds4_gpu_tensor *cat_row = ds4_gpu_tensor_view(g->mtp_cat, t * cat_bytes, cat_bytes);
        ok = e_row && R_row && cat_row &&
             ds4_gpu_qwen4_mtp_stage_tensor(cat_row, e_row, R_row, m->map, m->size,
                                             l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset,
                                             E, hc, DS4_RMS_EPS);
        ds4_gpu_tensor_free(cat_row);
        ds4_gpu_tensor_free(R_row);
        ds4_gpu_tensor_free(e_row);
    }
    if (ok) ok = qwen4_gemv(g->mtp_proj, m, l->nextn_eh_proj, g->mtp_cat, T * (hc + 1u));
    if (ok && rows_once) {
        ok = ds4_gpu_qwen4_mtp_combine_rows_tensor(g->mtp_R, g->mtp_proj, E, hc, T) != 0;
        if (ok) qwen4_fuse_say(QWEN4_FUSE_MTP_ROWS, T);
    }
    for (uint32_t t = 0; !rows_once && t < T && ok; t++) {
        ds4_gpu_tensor *proj_row = ds4_gpu_tensor_view(g->mtp_proj, t * proj_bytes, proj_bytes);
        ds4_gpu_tensor *R_row = ds4_gpu_tensor_view(g->mtp_R, t * hc * emb_bytes, hc * emb_bytes);
        ok = proj_row && R_row && ds4_gpu_qwen4_mtp_combine_tensor(R_row, proj_row, E, hc);
        ds4_gpu_tensor_free(R_row);
        ds4_gpu_tensor_free(proj_row);
    }
    g->R = g->mtp_R;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, T);
    if (ok) ok = qwen4_graph_attention(g, m, l, il, idx, T);
    if (ok && g->tp_attn_split) ok = qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_ATTN, T);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, E, hc) != 0;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, T);
    if (ok) ok = qwen4_graph_moe(g, m, l, il, T);
    if (ok && g->tp_world > 1u) ok = qwen4_graph_tp_ffn_gate(g, il, T);
    ds4_gpu_tensor *last = NULL;
    if (g->tp_world < 2u && proposal) (void)qwen4_mtp_draft_choice(g, w->output, false, &choice);
    const bool gpu_argmax = choice.kind != QWEN4_DRAFT_HOST;
    const ds4_draft_head *gathered = qwen4_mtp_chosen_subset(g, choice);
    const uint32_t head_rows = choice.rows;
    ds4_gpu_tensor *q4_head = qwen4_mtp_chosen_q4(g, choice);
    if (ok && want_logits) {
        last = ds4_gpu_tensor_view(g->mtp_R, (T - 1u) * hc * emb_bytes, hc * emb_bytes);
        g->R = last;
        ok = last && qwen4_graph_hc_mix(g, m, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL, 1) &&
             (gathered ? ds4_draft_head_argmax(gathered, g->mtp_argmax, g->logits, g->mtp_argmax_tmp,
                                               (uint32_t)w->output->dim[0], g->mixed)
              : q4_head ? ds4_gpu_core_matvec_q4_0_weights_tensor(g->logits, q4_head, (uint32_t)w->output->dim[0],
                                                                   head_rows, g->mixed) != 0
                        : qwen4_gemv_rows(g->logits, m, w->output, g->mixed, 1, head_rows));
    }
    g->R = R_save;
    if (ok && gpu_argmax && !gathered) ok = ds4_gpu_core_argmax_tensor(g->mtp_argmax, g->mtp_argmax_tmp,
                                                                       g->logits, head_rows) != 0;
    if (want_logits && read_back && !ds4_gpu_end_commands()) ok = false;
    ds4_gpu_tensor_free(last);
    if (!read_back) {
    } else if (ok && gpu_argmax) {
        int32_t token = -1;
        ok = ds4_gpu_tensor_read(g->mtp_argmax, 0, &token, sizeof(token)) != 0;
        if (ok && (token < 0 || token >= (int32_t)DS4_N_VOCAB)) ok = false;
        if (ok) *draft_out = token;
    } else if (ok && want_logits) {
        float *dst = logits_out ? logits_out : g->host_logits;
        ok = ds4_gpu_tensor_read(g->logits, 0, dst, (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
        if (ok && draft_out) *draft_out = sample_argmax(dst, DS4_N_VOCAB);
    }
    if (ok) {
        g->mtp_pos = idx + T;
        g->mtp_last_rows = T;
    }
    return ok;
}

static bool qwen4_graph_mtp_steps(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t row, const int *next_tokens, uint32_t T, uint32_t idx, bool want_logits,
                                 float *logits_out, int *draft_out) {
    return qwen4_graph_mtp_steps_impl(g, m, w, row, next_tokens, T, idx, want_logits, logits_out, draft_out, true);
}

static bool qwen4_mtp_prime_enabled(void) {
    const char *env = getenv("DS4_QWEN4_MTP_PRIME");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static void qwen4_graph_mtp_prime_scratch_free(ds4_qwen4_gpu_graph *g) {
    ds4_gpu_tensor **t[] = { &g->mtp_prime_e, &g->mtp_prime_cat, &g->mtp_prime_proj,
                             &g->mtp_prime_R, &g->mtp_prime_tok };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        ds4_gpu_tensor_free(*t[i]);
        *t[i] = NULL;
    }
    free(g->mtp_prime_host);
    g->mtp_prime_host = NULL;
    g->mtp_prime_rows_cap = 0;
    g->mtp_prime_sub = 0;
}

static uint32_t qwen4_graph_mtp_prime_eh(const ds4_qwen4_gpu_graph *g, uint32_t sub) {
    const uint32_t padded = (32u + DS4_N_HC) / (DS4_N_HC + 1u);
    const uint32_t floor = g->cap_tokens < padded ? g->cap_tokens : padded;
    return sub < floor ? floor : sub;
}

static uint64_t qwen4_graph_mtp_prime_bytes(const ds4_qwen4_gpu_graph *g, uint32_t rows) {
    const uint32_t sub = rows < 1024u ? rows : 1024u, hc = DS4_N_HC;
    const uint64_t values = (uint64_t)rows + (uint64_t)sub * hc +
        3u * (hc + 1u) * qwen4_graph_mtp_prime_eh(g, sub) + (rows > 1u ? rows : 0u);
    return values * DS4_N_EMBD * sizeof(float) + (uint64_t)rows * sizeof(int32_t);
}

static uint64_t qwen4_graph_mtp_prime_one_bytes(const ds4_qwen4_gpu_graph *g) {
    return qwen4_graph_mtp_prime_bytes(g, 1u);
}

static bool qwen4_graph_mtp_prime_alloc(ds4_qwen4_gpu_graph *g, uint32_t rows) {
    if (g->mtp_prime_rows_cap) qwen4_graph_mtp_prime_scratch_free(g);
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint32_t sub = rows < 1024u ? rows : 1024u;
    const uint32_t eh = qwen4_graph_mtp_prime_eh(g, sub);
    g->mtp_prime_e = ds4_gpu_tensor_alloc((uint64_t)rows * E * sizeof(float));
    g->mtp_prime_tok = ds4_gpu_tensor_alloc((uint64_t)rows * sizeof(int32_t));
    g->mtp_prime_cat = ds4_gpu_tensor_alloc((uint64_t)eh * (hc + 1u) * 2u * E * sizeof(float));
    g->mtp_prime_proj = ds4_gpu_tensor_alloc((uint64_t)eh * (hc + 1u) * E * sizeof(float));
    g->mtp_prime_R = ds4_gpu_tensor_alloc((uint64_t)sub * hc * E * sizeof(float));
    g->mtp_prime_host = rows > 1u ? malloc((size_t)rows * E * sizeof(float)) : NULL;
    if (!g->mtp_prime_e || !g->mtp_prime_cat || !g->mtp_prime_proj || !g->mtp_prime_R ||
        !(rows > 1u ? g->mtp_prime_host : g->host_row) || !g->mtp_prime_tok) {
        qwen4_graph_mtp_prime_scratch_free(g);
        return false;
    }
    g->mtp_prime_rows_cap = rows;
    g->mtp_prime_sub = sub;
    if (rows > 1u)
        fprintf(stderr, "ds4: Qwen3.8 MTP: the prefill primes the predictor's window (%u rows a pass)\n", sub);
    return true;
}

static bool qwen4_graph_mtp_prime_ensure(ds4_qwen4_gpu_graph *g, uint32_t rows) {
    if (rows > g->cap_tokens) return false;
    if (rows <= g->mtp_prime_rows_cap) return true;
    if (rows == 1u && !qwen4_gpu_has_room(qwen4_graph_mtp_prime_one_bytes(g))) return false;
    return (!g->mtp_prime_rows_cap || ds4_gpu_wait_committed()) && qwen4_graph_mtp_prime_alloc(g, rows);
}

static bool qwen4_graph_mtp_prefill_reserve(ds4_qwen4_gpu_graph *g, uint32_t rows, bool frontier) {
    const bool grow = rows > g->mtp_prime_rows_cap;
    const bool new_frontier = frontier && !g->mtp_prime_last_R;
    const uint64_t edge = new_frontier ? qwen4_mtp_frontier_bytes() : 0;
    uint64_t bytes = edge;
    if (grow) {
        const uint64_t held = ds4_gpu_tensor_bytes(g->mtp_prime_e) + ds4_gpu_tensor_bytes(g->mtp_prime_tok) +
            ds4_gpu_tensor_bytes(g->mtp_prime_cat) + ds4_gpu_tensor_bytes(g->mtp_prime_proj) +
            ds4_gpu_tensor_bytes(g->mtp_prime_R);
        bytes += qwen4_graph_mtp_prime_bytes(g, rows) - held;
    }
    if (!qwen4_gpu_has_room(bytes)) return false;
    ds4_gpu_tensor *pending = new_frontier ? ds4_gpu_tensor_alloc(edge) : NULL;
    if (new_frontier && !pending) return false;
    if (grow && !qwen4_graph_mtp_prime_alloc(g, rows)) {
        ds4_gpu_tensor_free(pending);
        return false;
    }
    if (pending) g->mtp_prime_last_R = pending;
    return true;
}

static bool qwen4_graph_mtp_copy_row(ds4_gpu_tensor **dst, const ds4_gpu_tensor *R, uint32_t row) {
    const uint64_t bytes = qwen4_mtp_frontier_bytes();
    if (!*dst && qwen4_gpu_has_room(bytes)) *dst = ds4_gpu_tensor_alloc(bytes);
    return *dst && glm_graph_begin_commands_if_needed() &&
           ds4_gpu_tensor_copy(*dst, 0, R, (uint64_t)row * bytes, bytes) != 0;
}

static bool qwen4_graph_mtp_save_frontier(ds4_qwen4_gpu_graph *g, const ds4_gpu_tensor *R,
                                          uint32_t row, uint32_t pos) {
    if (pos >= g->ctx_cap) return false;
    g->mtp_prime_last_pos = pos;
    g->mtp_prime_last_token = -1;
    g->mtp_prime_last_valid = qwen4_graph_mtp_copy_row(&g->mtp_prime_last_R, R, row);
    return g->mtp_prime_last_valid;
}

static bool qwen4_graph_mtp_save_rewind_start(ds4_qwen4_gpu_graph *g) {
    memset(g->mtp_rewind_pos, 0, sizeof(g->mtp_rewind_pos));
    const uint32_t pos = g->pos;
    if (!g->snap0_valid || !pos || !g->mtp_prime_last_valid || g->mtp_prime_last_pos != pos - 1u ||
        g->mtp_pos < pos - 1u) return true;
    if (!qwen4_graph_mtp_copy_row(&g->mtp_rewind_R[0], g->mtp_prime_last_R, 0u)) return false;
    g->mtp_rewind_pos[0] = pos;
    return true;
}

static bool qwen4_graph_mtp_save_rewind_rows(ds4_qwen4_gpu_graph *g, uint32_t pos,
                                              const ds4_gpu_tensor *R, uint32_t row0, uint32_t n) {
    for (uint32_t i = 1u; i < n; i++) {
        if (!qwen4_graph_mtp_copy_row(&g->mtp_rewind_R[i], R, row0 + i - 1u)) return false;
        g->mtp_rewind_pos[i] = pos + i;
    }
    return true;
}

static bool qwen4_graph_mtp_restore_rewind(ds4_qwen4_gpu_graph *g, uint32_t pos, uint32_t slot) {
    if (pos) {
        if (g->mtp_rewind_pos[slot] != pos || g->mtp_pos < pos - 1u) return false;
        const bool copied = qwen4_graph_mtp_save_frontier(g, g->mtp_rewind_R[slot], 0u, pos - 1u);
        if (!ds4_gpu_wait_committed() || !copied) return false;
        g->mtp_pos = pos - 1u;
    } else {
        g->mtp_pos = 0;
        g->mtp_prime_last_valid = false;
    }
    g->mtp_last_rows = 0;
    return true;
}

static bool qwen4_graph_attention_kv(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                     uint32_t il, uint32_t pos0, uint32_t T) {
    if (g->tp_attn_split) return false;
    const uint32_t ratio = 4u;
    const uint32_t last = pos0 + T - 1u;
    if (!qwen4_gemv(g->kp, m, l->attn_k, g->mixed, T) ||
        !qwen4_gemv(g->vp, m, l->attn_v, g->mixed, T) ||
        !qwen4_gemv(g->ik, m, l->indexer_k_proj, g->mixed, T)) return false;
    if (!ds4_gpu_qwen4_attn_prep_tensor(g->q, g->gate, g->layer_k_cache[il], g->layer_v_cache[il], g->iqn,
                                        g->layer_ik_cache[il], g->qg, g->kp, g->vp, g->iq, g->ik, g->pos3,
                                        m->map, m->size, l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                        l->indexer_q_norm->abs_offset, T, qwen4_attn_heads(g), DS4_N_HEAD_KV,
                                        DS4_N_HEAD_DIM, DS4_N_ROT, DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                        pos0, g->ctx_cap, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) return false;
    const uint32_t first_block = pos0 / ratio;
    const uint32_t n_blocks_after = (last + 1u) / ratio;
    return n_blocks_after <= first_block ||
           ds4_gpu_qwen4_idx_block_key_tensor(g->layer_block_key[il], g->layer_ik_cache[il], g->pos3, m->map, m->size,
                                              l->indexer_k_norm->abs_offset, first_block,
                                              n_blocks_after - first_block, ratio, DS4_N_INDEXER_HEAD_DIM,
                                              DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
}

static bool qwen4_graph_mtp_prime_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       ds4_gpu_tensor *R_src, uint32_t row0, const int *next_tokens,
                                       uint32_t T, uint32_t idx) {
    if (T == 0u) return true;
    if (!g->mtp_R || !R_src || idx != g->mtp_pos || idx > g->ctx_cap || T > g->ctx_cap - idx ||
        !qwen4_graph_mtp_prime_ensure(g, T)) return false;
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
    for (uint32_t t = 0; t < T; t++)
        if (next_tokens[t] < 0 || next_tokens[t] >= (int)DS4_N_VOCAB) return false;
    if (!ds4_gpu_tensor_write(g->mtp_prime_tok, 0, next_tokens, (uint64_t)T * sizeof(int32_t)) ||
        !glm_graph_begin_commands_if_needed()) return false;
    const ds4_tensor *te = w->token_embd;
    const bool gathered = te->type == DS4_TENSOR_BF16 ?
        ds4_gpu_embed_tokens_hc_bf16_tensor(g->mtp_prime_e, g->mtp_prime_tok, m->map, m->size, te->abs_offset,
                                            (uint32_t)te->dim[1], T, E, 1u) != 0 :
        te->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_embed_tokens_quant_tensor(g->mtp_prime_e, g->mtp_prime_tok, m->map, m->size, te->abs_offset,
                                          te->type, (uint32_t)te->dim[1], T, E) != 0;
    if (!gathered) {
        float *host = T == 1u ? g->host_row : g->mtp_prime_host;
        for (uint32_t t = 0; t < T; t++)
            qwen4_ref_row(m, w->token_embd, (uint64_t)next_tokens[t], host + (uint64_t)t * E);
        if (!ds4_gpu_tensor_write(g->mtp_prime_e, 0, host, (uint64_t)T * emb_bytes)) return false;
    }
    ds4_gpu_tensor *R_save = g->R;
    bool ok = true;
    for (uint32_t b0 = 0; ok && b0 < T; b0 += g->mtp_prime_sub) {
        const uint32_t n = T - b0 < g->mtp_prime_sub ? T - b0 : g->mtp_prime_sub;
        ds4_gpu_tensor *e_rows = ds4_gpu_tensor_view(g->mtp_prime_e, (uint64_t)b0 * emb_bytes, (uint64_t)n * emb_bytes);
        ds4_gpu_tensor *R_rows = ds4_gpu_tensor_view(R_src, (uint64_t)(row0 + b0) * hc * emb_bytes,
                                                     (uint64_t)n * hc * emb_bytes);
        ok = e_rows && R_rows &&
             ds4_gpu_qwen4_mtp_stage_rows_tensor(g->mtp_prime_cat, e_rows, R_rows, m->map, m->size,
                                                 l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset,
                                                 E, hc, DS4_RMS_EPS, n) &&
             qwen4_gemv(g->mtp_prime_proj, m, l->nextn_eh_proj, g->mtp_prime_cat, n * (hc + 1u)) &&
             ds4_gpu_qwen4_mtp_combine_rows_tensor(g->mtp_prime_R, g->mtp_prime_proj, E, hc, n);
        ds4_gpu_tensor_free(R_rows);
        ds4_gpu_tensor_free(e_rows);
        if (ok) {
            g->R = g->mtp_prime_R;
            ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, n) &&
                 qwen4_graph_attention_kv(g, m, l, il, idx + b0, n);
            g->R = R_save;
        }
    }
    if (ok) {
        g->mtp_pos = idx + T;
        g->mtp_prime_rows += T;
    }
    return ok;
}

static bool qwen4_graph_mtp_has_frontier(const ds4_qwen4_gpu_graph *g, uint32_t pos) {
    return g->mtp_pos < pos && pos - g->mtp_pos == 1u && g->mtp_prime_last_valid &&
           g->mtp_prime_last_pos == g->mtp_pos;
}

static uint32_t qwen4_graph_mtp_prefix_for(const ds4_qwen4_gpu_graph *g, uint32_t pos, int token) {
    const uint32_t prefix = g->mtp_pos < pos ? g->mtp_pos : pos;
    if (prefix == pos && pos > 0u && g->mtp_prime_last_valid &&
        g->mtp_prime_last_pos == pos - 1u && g->mtp_prime_last_token != token)
        return pos - 1u;
    return prefix;
}

static bool qwen4_graph_mtp_sync_frontier(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                           uint32_t pos, const int *token) {
    const uint32_t prefix = qwen4_graph_mtp_prefix_for(g, pos, *token);
    if (prefix == pos) return true;
    g->mtp_pos = prefix;
    return qwen4_graph_mtp_has_frontier(g, pos) &&
           qwen4_graph_mtp_prime_rows(g, m, w, g->mtp_prime_last_R, 0u, token, 1u, g->mtp_pos);
}

static bool qwen4_graph_mtp_keep_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       ds4_gpu_tensor *R, uint32_t pos, const int *tokens, uint32_t n) {
    if (!n || pos >= g->ctx_cap || n > g->ctx_cap - pos || !g->cap_tokens) return false;
    const uint32_t prior = qwen4_graph_mtp_prefix_for(g, pos, tokens[0]);
    const uint32_t chunk = g->cap_tokens < 4u ? g->cap_tokens : 4u;
    g->mtp_last_rows = 0;
    g->mtp_pos = prior;
    bool ok = qwen4_graph_mtp_sync_frontier(g, m, w, pos, tokens);
    for (uint32_t row = 0; ok && row + 1u < n; row += chunk) {
        if ((prior < pos || row > 0u) && !ds4_gpu_wait_committed()) { ok = false; break; }
        const uint32_t left = n - 1u - row;
        const uint32_t take = left < chunk ? left : chunk;
        ok = qwen4_graph_mtp_prime_rows(g, m, w, R, row, tokens + row + 1u, take, pos + row);
    }
    if (ok) ok = qwen4_graph_mtp_save_frontier(g, R, n - 1u, pos + n - 1u);
    if (!ds4_gpu_wait_committed()) ok = false;
    if (!ok) {
        g->mtp_pos = prior;
        g->mtp_prime_last_valid = false;
    }
    return ok;
}

static bool qwen4_mtp_embed_gpu_type_ok(uint32_t type) {
    return type == DS4_TENSOR_BF16 || type == DS4_TENSOR_Q8_0 ||
           type == DS4_TENSOR_Q4_0 || type == DS4_TENSOR_Q4_K;
}

static bool qwen4_mtp_embed_gpu_ok(const ds4_weights *w) {
    return w && w->token_embd && qwen4_mtp_embed_gpu_type_ok(w->token_embd->type);
}

static bool qwen4_graph_mtp_embed_gpu(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                      const ds4_gpu_tensor *tok) {
    const ds4_tensor *t = w->token_embd;
    if (t->type == DS4_TENSOR_BF16)
        return ds4_gpu_embed_tokens_hc_bf16_tensor(g->mtp_e, tok, m->map, m->size, t->abs_offset,
                                                   (uint32_t)t->dim[1], 1u, DS4_N_EMBD, 1u) != 0;
    if (qwen4_mtp_embed_gpu_type_ok(t->type))
        return ds4_gpu_embed_tokens_quant_tensor(g->mtp_e, tok, m->map, m->size, t->abs_offset, t->type,
                                                 (uint32_t)t->dim[1], 1u, DS4_N_EMBD) != 0;
    return false;
}

static bool qwen4_graph_mtp_chain_encode(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                         int next_token, const ds4_gpu_tensor *tok, uint32_t idx,
                                         ds4_gpu_tensor *argmax_out, uint32_t *head_rows, bool *gathered_out) {
    if (!g->mtp_R || g->mtp_last_rows == 0u || g->mtp_last_rows > 4u || !argmax_out ||
        idx >= g->ctx_cap || (!tok && (next_token < 0 || next_token >= (int)DS4_N_VOCAB))) return false;
    ds4_qwen4_draft_choice choice = { QWEN4_DRAFT_MAPPED, DS4_N_VOCAB };
    if (g->tp_world > 1u && !qwen4_mtp_draft_choice(g, w->output, true, &choice)) return false;
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
    const uint64_t cat_bytes = (hc + 1u) * 2u * emb_bytes;
    const uint64_t proj_bytes = (hc + 1u) * emb_bytes;
    if (tok) {
        if (!glm_graph_begin_commands_if_needed() || !qwen4_graph_mtp_embed_gpu(g, m, w, tok)) return false;
    } else {
        qwen4_ref_row(m, w->token_embd, (uint64_t)next_token, g->host_row);
        if (!ds4_gpu_tensor_write(g->mtp_e, 0, g->host_row, emb_bytes) ||
            !glm_graph_begin_commands_if_needed()) return false;
    }
    ds4_gpu_tensor *R_save = g->R;
    ds4_gpu_tensor *last = NULL;
    bool ok = true;
    {
        ds4_gpu_tensor *e_row = ds4_gpu_tensor_view(g->mtp_e, 0, emb_bytes);
        ds4_gpu_tensor *R_row = ds4_gpu_tensor_view(g->mtp_R,
                (uint64_t)(g->mtp_last_rows - 1u) * hc * emb_bytes, hc * emb_bytes);
        ds4_gpu_tensor *cat_row = ds4_gpu_tensor_view(g->mtp_cat, 0, cat_bytes);
        ok = e_row && R_row && cat_row &&
             ds4_gpu_qwen4_mtp_stage_tensor(cat_row, e_row, R_row, m->map, m->size,
                                             l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset,
                                             E, hc, DS4_RMS_EPS);
        ds4_gpu_tensor_free(cat_row);
        ds4_gpu_tensor_free(R_row);
        ds4_gpu_tensor_free(e_row);
    }
    if (ok) ok = qwen4_gemv(g->mtp_proj, m, l->nextn_eh_proj, g->mtp_cat, hc + 1u);
    if (ok) {
        ds4_gpu_tensor *proj_row = ds4_gpu_tensor_view(g->mtp_proj, 0, proj_bytes);
        ds4_gpu_tensor *R_row = ds4_gpu_tensor_view(g->mtp_R, 0, hc * emb_bytes);
        ok = proj_row && R_row && ds4_gpu_qwen4_mtp_combine_tensor(R_row, proj_row, E, hc);
        ds4_gpu_tensor_free(R_row);
        ds4_gpu_tensor_free(proj_row);
    }
    g->R = g->mtp_R;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, 1);
    if (ok) ok = qwen4_graph_attention(g, m, l, il, idx, 1);
    if (ok && g->tp_attn_split) ok = qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_ATTN, 1);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, 1, E, hc) != 0;
    if (ok) ok = qwen4_graph_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, 1);
    if (ok) ok = qwen4_graph_moe(g, m, l, il, 1);
    if (ok && g->tp_world > 1u) ok = qwen4_graph_tp_ffn_gate(g, il, 1);
    if (g->tp_world < 2u) (void)qwen4_mtp_draft_choice(g, w->output, true, &choice);
    const ds4_draft_head *gathered = qwen4_mtp_chosen_subset(g, choice);
    const uint32_t chain_head_rows = choice.rows;
    if (ok) {
        last = ds4_gpu_tensor_view(g->mtp_R, 0, hc * emb_bytes);
        g->R = last;
        ds4_gpu_tensor *q4_head = qwen4_mtp_chosen_q4(g, choice);
        ok = last && qwen4_graph_hc_mix(g, m, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL, 1) &&
             (gathered ? ds4_draft_head_argmax(gathered, argmax_out, g->logits, g->mtp_argmax_tmp,
                                               (uint32_t)w->output->dim[0], g->mixed)
              : q4_head ? ds4_gpu_core_matvec_q4_0_weights_tensor(g->logits, q4_head, (uint32_t)w->output->dim[0],
                                                                  chain_head_rows, g->mixed) != 0
                        : qwen4_gemv_rows(g->logits, m, w->output, g->mixed, 1, chain_head_rows));
    }
    g->R = R_save;
    if (ok && !gathered) ok = ds4_gpu_core_argmax_tensor(argmax_out, g->mtp_argmax_tmp, g->logits, chain_head_rows) != 0;
    ds4_gpu_tensor_free(last);
    *head_rows = gathered ? (uint32_t)DS4_N_VOCAB : chain_head_rows;
    *gathered_out = gathered != NULL;
    if (ok) {
        g->mtp_pos = idx + 1u;
        g->mtp_last_rows = 1u;
    }
    return ok;
}

static bool qwen4_graph_mtp_chain_step(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       int next_token, uint32_t idx, int *draft_out) {
    if (!draft_out) return false;
    uint32_t rows = 0;
    bool gathered = false;
    bool ok = qwen4_graph_mtp_chain_encode(g, m, w, next_token, NULL, idx, g->mtp_argmax, &rows, &gathered);
    if (!ds4_gpu_end_commands()) ok = false;
    if (ok) {
        int32_t token = -1;
        ok = ds4_gpu_tensor_read(g->mtp_argmax, 0, &token, sizeof(token)) != 0;
        if (ok && (token < 0 || (uint32_t)token >= rows)) ok = false;
        if (ok) *draft_out = token;
    }
    return ok;
}

static bool qwen4_graph_mtp_step(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                 uint32_t row, int next_token, uint32_t idx, bool want_logits,
                                 float *logits_out, int *draft_out) {
    return qwen4_graph_mtp_steps(g, m, w, row, &next_token, 1u, idx, want_logits, logits_out, draft_out);
}

static int generate_qwen4_metal_argmax(
        const ds4_model   * model,
        const ds4_vocab   * vocab,
        const ds4_weights * weights,
        const token_vec   * prompt,
        int                 n_predict,
        int                 ctx_size,
        const char        * directional_steering_file,
        float               directional_steering_attn,
        float               directional_steering_ffn,
        ds4_token_emit_fn   emit,
        ds4_generation_done_fn done,
        void              * emit_ud,
        ds4_session_progress_fn progress,
        void              * progress_ud) {
    if (!prompt || prompt->len <= 0 || prompt->len >= ctx_size) {
        fprintf(stderr, "ds4: prompt is empty or exceeds context size\n");
        return 1;
    }
    ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
    if (!qwen4_graph_alloc(g, weights, (uint32_t)ctx_size, qwen4_prefill_chunk_tokens((uint32_t)ctx_size), false, false, NULL, NULL, NULL, 0, 0, ds4_model_normal_layer_count() - 1u)) {
        free(g);
        return 1;
    }
    if (!qwen4_graph_load_steering(g, directional_steering_file,
                                  directional_steering_attn, directional_steering_ffn)) {
        qwen4_graph_free(g);
        free(g);
        return 1;
    }
    qwen4_graph_reset(g);
    float *logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(logits[0]));
    const double t_prefill0 = now_sec();
    bool ok = true;
    for (int i = 0; i < prompt->len && ok;) {
        uint32_t chunk = (uint32_t)(prompt->len - i);
        if (chunk > g->cap_tokens) chunk = g->cap_tokens;
        ok = qwen4_graph_forward_tokens(g, model, weights, prompt->v + i, chunk,
                                        i + (int)chunk == prompt->len ? logits : NULL, false);
        i += (int)chunk;
        if (progress) progress(progress_ud, "prefill_chunk", i, prompt->len);
    }
    const double t_prefill1 = now_sec();
    if (!ok) {
        fprintf(stderr, "ds4: Qwen3.8 prefill failed\n");
        free(logits);
        qwen4_graph_free(g);
        free(g);
        return 1;
    }
    int n_generated = 0;
    const double t_decode0 = now_sec();
    for (int i = 0; i < n_predict && g->pos < g->ctx_cap; i++) {
        const int token = sample_argmax(logits, DS4_N_VOCAB);
        if (vocab_token_is_generation_stop(vocab, token)) break;
        if (emit) emit(emit_ud, token);
        n_generated++;
        if (i == n_predict - 1 || g->pos + 1u >= g->ctx_cap) break;
        if (!qwen4_graph_forward_token(g, model, weights, token, logits)) {
            fprintf(stderr, "ds4: Qwen3.8 decode failed at position %u\n", g->pos);
            free(logits);
            qwen4_graph_free(g);
            free(g);
            return 1;
        }
    }
    const double t_decode1 = now_sec();
    if (done) done(emit_ud);
    const double prefill_s = t_prefill1 - t_prefill0;
    const double decode_s = t_decode1 - t_decode0;
    ds4_log(stderr, DS4_LOG_TIMING, "ds4: Qwen3.8 prefill: %.2f t/s, generation: %.2f t/s\n",
            prefill_s > 0.0 ? (double)prompt->len / prefill_s : 0.0,
            decode_s > 0.0 ? (double)n_generated / decode_s : 0.0);
    free(logits);
    qwen4_graph_free(g);
    free(g);
    return 0;
}
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_generate(
        const ds4_model   * model,
        const ds4_vocab   * vocab,
        const ds4_weights * weights,
        const token_vec   * prompt,
        int                 n_predict,
        int                 ctx_size,
        bool                quality,
        bool                ssd_streaming,
        bool                ssd_streaming_cold,
        uint32_t            ssd_streaming_preload_experts,
        uint64_t            ssd_streaming_cache_bytes,
        uint64_t            ssd_streaming_prefill_headroom_bytes,
        int                 power_percent,
        uint32_t            prefill_chunk,
        const char        * directional_steering_file,
        float               directional_steering_attn,
        float               directional_steering_ffn,
        ds4_token_emit_fn   emit,
        ds4_generation_done_fn done,
        void              * emit_ud,
        ds4_session_progress_fn progress,
        void              * progress_ud) {
    (void)quality; (void)ssd_streaming; (void)ssd_streaming_cold;
    (void)ssd_streaming_preload_experts; (void)ssd_streaming_cache_bytes;
    (void)ssd_streaming_prefill_headroom_bytes; (void)power_percent; (void)prefill_chunk;
    return generate_qwen4_metal_argmax(model, vocab, weights, prompt, n_predict, ctx_size,
                                       directional_steering_file,
                                       directional_steering_attn, directional_steering_ffn,
                                       emit, done, emit_ud, progress, progress_ud);
}
#endif
#endif
static bool qwen4_engine_shares_workspace(const ds4_engine *e) {
    return ds4_engine_session_workspace_allowed(e) ||
           (e && e->backend == DS4_BACKEND_METAL && e->tp.active && e->tp.rank != 0);
}

static size_t qwen4_family_tier_overhead(const ds4_engine *e) {
    const int ctx = e && e->placement_ctx_hint > 0 ?
        e->placement_ctx_hint : 4096;
    const ds4_context_memory mem = ds4_context_memory_estimate_with_prefill(
            DS4_BACKEND_CUDA, ctx, e ? e->prefill_chunk : 0);
    const uint64_t shared = e && qwen4_engine_shares_workspace(e) ? mem.shared_scratch_bytes : 0;
    const uint32_t sessions = engine_placement_session_count(e);
    uint64_t bytes = mem.total_bytes;
    if (sessions > 1)
        bytes = ds4_add_sat_u64(bytes, ds4_mul_sat_u64(mem.total_bytes - shared, sessions - 1u));
    return bytes > SIZE_MAX ? SIZE_MAX : (size_t)bytes;
}

static int qwen4_family_draft_tokens(ds4_engine *e) {
    return e->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && e->backend != DS4_BACKEND_CPU ? 2 : 0;
}

static uint64_t qwen4_mtp_frontier_bytes(void) {
    return (uint64_t)DS4_N_HC * DS4_N_EMBD * sizeof(float);
}

uint64_t ds4_qwen4_payload_frontier_bytes(uint32_t rows, uint32_t mtp_rows) {
    return DS4_N_NEXTN_PREDICT && rows && mtp_rows == rows - 1u ? qwen4_mtp_frontier_bytes() : 0;
}

#ifdef DS4_HAS_QWEN4_GPU
#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_graph_steering_active(const ds4_qwen4_gpu_graph *g) {
    return g->steer_attn_scale != 0.0f || g->steer_ffn_scale != 0.0f;
}
#endif

static bool qwen4_mtp_wide_configured_ex(const ds4_session *s, bool allow_tp_active, bool ignore_tp_restore) {
#ifdef DS4_HAS_QWEN4_METAL
    if (!s || !s->engine) return false;
    const char *batch = getenv("DS4_QWEN4_SESSION_BATCH");
    const bool tp_ok = !s->engine->tp.bound ||
                       (s->engine->tp.rank == 0 &&
                        (allow_tp_active ? (s->engine->tp.active || ds4_tp_decode_leader())
                                         : (!s->engine->tp.active && ds4_tp_decode_leader())));
    return (!batch || strcmp(batch, "0") != 0) &&
           s->engine->glm_mtp && s->engine->backend == DS4_BACKEND_METAL &&
           tp_ok && s->engine->distributed.role == DS4_DISTRIBUTED_NONE &&
           s->qwen4_graph.mtp_R && !s->qwen4_graph.owns_scratch &&
           !s->qwen4_graph.mtp_wide_memory_refused &&
           (ignore_tp_restore || !s->qwen4_graph.mtp_tp_restore_pending) &&
           !s->qwen4_graph.mtp_prefix_unverified && !qwen4_graph_steering_active(&s->qwen4_graph) &&
           qwen4_session_wide_requested() && qwen4_mtp_prime_enabled() &&
           qwen4_batch_arena_fits(s->engine->qwen4_shared_workspace, 5u, true);
#else
    (void)s;
    (void)allow_tp_active;
    (void)ignore_tp_restore;
    return false;
#endif
}

static bool qwen4_mtp_wide_configured(const ds4_session *s) {
    return qwen4_mtp_wide_configured_ex(s, false, false);
}

static bool qwen4_mtp_prefix_contiguous(const ds4_qwen4_gpu_graph *g, uint32_t pos) {
    return g->mtp_pos >= pos || qwen4_graph_mtp_has_frontier(g, pos);
}

static bool qwen4_mtp_wide_local_at(const ds4_session *s, uint32_t pos) {
    return qwen4_mtp_wide_configured(s) &&
           (!s->engine->tp.bound || qwen4_mtp_prefix_contiguous(&s->qwen4_graph, pos));
}

static bool qwen4_mtp_wide_local(const ds4_session *s) {
    return qwen4_mtp_wide_local_at(s, s->qwen4_graph.pos);
}

static bool qwen4_mtp_wide_batch_at(const ds4_session *s, uint32_t pos) {
    return qwen4_mtp_wide_configured_ex(s, true, false) &&
           (!s->engine->tp.bound || qwen4_mtp_prefix_contiguous(&s->qwen4_graph, pos));
}

static bool qwen4_mtp_wide_batch(const ds4_session *s) {
    return qwen4_mtp_wide_batch_at(s, s->qwen4_graph.pos);
}

#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_mtp_wide_can_consume_tp_restore(const ds4_session *s, uint32_t pos) {
    if (!qwen4_mtp_wide_configured_ex(s, true, true)) return false;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    return g->mtp_tp_restore_pending && g->mtp_prime_last_R && qwen4_graph_mtp_has_frontier(g, pos);
}

static bool qwen4_mtp_wide_consume_tp_restore(ds4_session *s, uint32_t pos) {
    if (!qwen4_mtp_wide_can_consume_tp_restore(s, pos)) return false;
    s->qwen4_graph.mtp_tp_restore_pending = false;
    if (s->engine->tp.active) s->qwen4_graph.mtp_tp_workers_unverified = true;
    return true;
}
#endif

static bool qwen4_mtp_wide_prepare(ds4_session *s, uint32_t rewind_rows) {
    if (!qwen4_mtp_wide_local(s)) return false;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (g->mtp_prime_last_R && (!rewind_rows || g->mtp_rewind_R[rewind_rows - 1u])) return true;
    const size_t n = 1u + rewind_rows;
    ds4_gpu_tensor **dst[1u + DS4_QWEN4_MTP_REWIND_ROWS] = { &g->mtp_prime_last_R };
    ds4_gpu_tensor *pending[1u + DS4_QWEN4_MTP_REWIND_ROWS] = {0};
    for (uint32_t i = 0; i < rewind_rows; i++) dst[1u + i] = &g->mtp_rewind_R[i];
    const uint64_t bytes = qwen4_mtp_frontier_bytes();
    uint64_t missing = 0;
    for (size_t i = 0; i < n; i++) missing += !*dst[i];
    if (qwen4_gpu_has_room(missing * bytes)) {
        for (size_t i = 0; i < n; i++) {
            if (*dst[i]) continue;
            pending[i] = ds4_gpu_tensor_alloc(bytes);
            if (!pending[i]) {
                while (i) ds4_gpu_tensor_free(pending[--i]);
                goto refused;
            }
        }
        for (size_t i = 0; i < n; i++) if (pending[i]) *dst[i] = pending[i];
        return true;
    }
refused:
    g->mtp_wide_memory_refused = true;
    return false;
}

static bool qwen4_mtp_prime_needed(const ds4_qwen4_gpu_graph *g, int token, bool may_verify) {
    return !g->mtp_prime_rows_cap &&
        (may_verify || qwen4_graph_mtp_prefix_for(g, g->pos, token) < g->pos);
}

static bool qwen4_mtp_wide_prepare_token(ds4_session *s, uint32_t rewind_rows, int token, bool may_verify) {
    if (!qwen4_mtp_wide_prepare(s, rewind_rows)) return false;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!qwen4_mtp_prime_needed(g, token, may_verify) || qwen4_graph_mtp_prime_ensure(g, 1u)) return true;
    g->mtp_wide_memory_refused = true;
    return false;
}

static bool qwen4_mtp_payload_frontier(const ds4_session *s, uint32_t rows) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    return rows && !g->mtp_prefix_unverified && g->mtp_prime_last_R && g->mtp_prime_last_valid &&
           g->mtp_prime_last_pos == rows - 1u && g->mtp_pos >= rows - 1u;
}

typedef enum {
    QWEN4_PRIME_ERROR,
    QWEN4_PRIME_REFUSED,
    QWEN4_PRIME_READY,
} qwen4_prime_status;

static qwen4_prime_status qwen4_prepare_pending_prime(ds4_qwen4_gpu_graph *g) {
    if (g->mtp_prime_rows_cap) return QWEN4_PRIME_READY;
    if (!ds4_gpu_wait_committed()) return QWEN4_PRIME_ERROR;
    return qwen4_graph_mtp_prime_ensure(g, 1u) ? QWEN4_PRIME_READY : QWEN4_PRIME_REFUSED;
}

int ds4_qwen4_tp_prepare_restore(ds4_session *s, char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    g->mtp_tp_restore_pending = false;
    g->mtp_tp_workers_unverified = false;
    qwen4_spec_reset_depth_state(s);
    if (!g->mtp_R || !g->pos) return 0;
    if (!qwen4_mtp_payload_frontier(s, g->pos))
        return DS4_TP_STATE_TARGET_ONLY;
    const qwen4_prime_status status = qwen4_prepare_pending_prime(g);
    if (status == QWEN4_PRIME_REFUSED) return DS4_TP_STATE_TARGET_ONLY;
    if (status == QWEN4_PRIME_ERROR) {
        s->checkpoint_valid = false;
        payload_set_err(err, errlen, "failed to synchronize Qwen3.8 predictor scratch for tensor restore");
        return 1;
    }
    g->mtp_pos = g->pos - 1u;
    g->mtp_prime_last_token = -1;
    g->mtp_tp_restore_pending = true;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = s->glm_mtp_have3 = false;
    s->spec_window.n = 0;
    ds4_spec_held_drop(&s->spec_held);
    return 0;
}

static void qwen4_drop_tp_restore_frontier(ds4_qwen4_gpu_graph *g) {
    if (!g->mtp_tp_restore_pending) return;
    g->mtp_tp_restore_pending = false;
    g->mtp_prime_last_valid = false;
    g->mtp_prefix_unverified = true;
}

static qwen4_prime_status qwen4_consume_pending_prime(ds4_session *s, int token, uint32_t pos) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const qwen4_prime_status status = qwen4_prepare_pending_prime(g);
    if (status != QWEN4_PRIME_READY) return status;
    const bool ok = qwen4_graph_claim_shared(g) &&
        qwen4_graph_mtp_sync_frontier(g, &s->engine->model, &s->engine->weights, pos, &token);
    if (!ds4_gpu_wait_committed() || !ok) return QWEN4_PRIME_ERROR;
    g->mtp_prime_last_token = token;
    return QWEN4_PRIME_READY;
}
#endif
static uint64_t qwen4_family_payload_bytes(ds4_session *s) {
    (void)s;
#ifndef DS4_HAS_QWEN4_GPU
    return 0;
#else
    if (!s->qwen4_graph_ready || !s->checkpoint_valid) return 0;
    if (s->qwen4_rewound || s->qwen4_graph.pos != (uint32_t)s->checkpoint.len) return 0;
    uint64_t bytes = (uint64_t)DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    bytes += (uint64_t)s->checkpoint.len * sizeof(uint32_t);
    bytes += (uint64_t)DS4_N_VOCAB * sizeof(float);
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    const bool frontier = qwen4_mtp_payload_frontier(s, rows);
    const uint32_t mtp_rows = frontier ? rows - 1u :
        (s->qwen4_graph.mtp_pos < rows ? s->qwen4_graph.mtp_pos : rows);
    bytes += qwen4_payload_tensor_bytes(rows, mtp_rows);
    if (frontier) bytes += qwen4_mtp_frontier_bytes();
    return bytes;
#endif
}

#ifdef DS4_HAS_QWEN4_GPU
static uint64_t qwen4_payload_lin_state_bytes(void) {
    return (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * sizeof(float);
}

static uint64_t qwen4_payload_lin_hist_bytes(void) {
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    return (uint64_t)(DS4_N_LIN_CONV - 1u) * conv_dim * sizeof(float);
}

static uint64_t qwen4_payload_kv_bytes(uint32_t rows) {
    return (uint64_t)rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
}

static uint64_t qwen4_payload_ik_bytes(uint32_t rows) {
    return (uint64_t)rows * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
}

static uint64_t qwen4_payload_block_key_bytes(uint32_t rows) {
    return (uint64_t)(rows / 4u) * DS4_N_INDEXER_HEAD_DIM * 2u;
}

static uint64_t qwen4_payload_ple_hist_bytes(void) {
    return (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC * sizeof(float);
}

static uint64_t qwen4_payload_tensor_bytes(uint32_t rows, uint32_t mtp_rows) {
    uint64_t bytes = sizeof(uint32_t);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il)) {
            bytes += qwen4_payload_lin_state_bytes() + qwen4_payload_lin_hist_bytes();
        } else {
            const uint32_t n = ds4_qwen4_layer_is_nextn(il) ? mtp_rows : rows;
            bytes += 2u * qwen4_payload_kv_bytes(n) + qwen4_payload_ik_bytes(n) + qwen4_payload_block_key_bytes(n);
        }
    }
    bytes += qwen4_payload_ple_hist_bytes();
    bytes += (uint64_t)DS4_MAX_PLE_NGRAM * sizeof(uint32_t);
    bytes += sizeof(uint32_t) + (uint64_t)rows * 16u;
    return bytes;
}

static uint64_t qwen4_split_state_bytes(uint32_t nv) {
    return (uint64_t)nv * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * sizeof(float);
}

static uint64_t qwen4_split_hist_v_bytes(uint32_t nv) {
    return (uint64_t)(DS4_N_LIN_CONV - 1u) * nv * DS4_N_LIN_HEAD_DIM * sizeof(float);
}

static uint64_t qwen4_split_qk_channels(void) {
    return 2u * (uint64_t)DS4_N_LIN_K_HEAD * DS4_N_LIN_HEAD_DIM;
}

typedef struct {
    uint32_t vh0, nv;
    const uint8_t *state, *hist_v;
} qwen4_lin_part;

static int qwen4_lin_part_order(const void *a, const void *b) {
    const qwen4_lin_part *x = a, *y = b;
    return (x->vh0 > y->vh0) - (x->vh0 < y->vh0);
}

static int qwen4_payload_write_lin_whole(ds4_session *s, ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t k,
                                         FILE *fp, char *err, size_t errlen) {
    const uint32_t world = s->engine->tp.ctx ? ds4_tp_world(s->engine->tp.ctx) : 1u;
    const uint64_t qk = qwen4_split_qk_channels();
    const uint64_t qk_hist = (uint64_t)(DS4_N_LIN_CONV - 1u) * qk * sizeof(float);
    const uint64_t own_state = qwen4_split_state_bytes(g->tp_vheads);
    const uint64_t own_hist = qk_hist + qwen4_split_hist_v_bytes(g->tp_vheads);
    uint8_t *mine = xmalloc((size_t)(own_state + own_hist));
    if (!ds4_gpu_tensor_read(g->layer_lin_state[il], 0, mine, own_state) ||
        !ds4_gpu_tensor_read(g->layer_lin_hist[il], 0, mine + own_state, own_hist)) {
        free(mine);
        payload_set_err(err, errlen, "failed to read this rank's delta-net state");
        return 1;
    }
    const uint8_t *qk_rows = mine + own_state;
    qwen4_lin_part parts[DS4_TP_SHARE_SLOTS];
    uint32_t n = 0;
    parts[n++] = (qwen4_lin_part){ g->tp_vh0, g->tp_vheads, mine, mine + own_state + qk_hist };
    for (uint32_t r = 1; r < world && r < DS4_TP_SHARE_SLOTS; r++) {
        const uint8_t *blob = s->tp_peer_state[r];
        const uint64_t bytes = s->tp_peer_state_bytes[r];
        uint32_t vh0 = 0, nv = 0;
        if (blob && bytes >= 8u) {
            vh0 = (uint32_t)blob[0] | (uint32_t)blob[1] << 8 | (uint32_t)blob[2] << 16 | (uint32_t)blob[3] << 24;
            nv = (uint32_t)blob[4] | (uint32_t)blob[5] << 8 | (uint32_t)blob[6] << 16 | (uint32_t)blob[7] << 24;
        }
        const uint64_t layer = qwen4_split_state_bytes(nv) + qwen4_split_hist_v_bytes(nv);
        const uint64_t at = 8u + (uint64_t)k * layer;
        if (!blob || nv == 0 || at + layer > bytes) {
            free(mine);
            if (errlen) snprintf(err, errlen, "rank %u sent no delta-net state for layer %u", r, il);
            return 1;
        }
        parts[n++] = (qwen4_lin_part){ vh0, nv, blob + at, blob + at + qwen4_split_state_bytes(nv) };
    }
    qsort(parts, n, sizeof(parts[0]), qwen4_lin_part_order);
    uint32_t next = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (parts[i].vh0 != next) break;
        next += parts[i].nv;
    }
    if (next != (uint32_t)DS4_N_LIN_V_HEAD) {
        free(mine);
        if (errlen) snprintf(err, errlen, "the ranks' delta-net v heads do not cover 0..%u (they reach %u)",
                             (uint32_t)DS4_N_LIN_V_HEAD, next);
        return 1;
    }
    int rc = 0;
    for (uint32_t i = 0; rc == 0 && i < n; i++)
        rc = payload_write_bytes(fp, parts[i].state, qwen4_split_state_bytes(parts[i].nv), err, errlen);
    for (uint32_t row = 0; rc == 0 && row + 1u < DS4_N_LIN_CONV; row++) {
        rc = payload_write_bytes(fp, qk_rows + (uint64_t)row * qk * sizeof(float), qk * sizeof(float), err, errlen);
        for (uint32_t i = 0; rc == 0 && i < n; i++) {
            const uint64_t w = (uint64_t)parts[i].nv * DS4_N_LIN_HEAD_DIM * sizeof(float);
            rc = payload_write_bytes(fp, parts[i].hist_v + (uint64_t)row * w, w, err, errlen);
        }
    }
    free(mine);
    return rc;
}

static int qwen4_payload_read_lin_slice(ds4_qwen4_gpu_graph *g, uint32_t il, FILE *fp,
                                        uint64_t *remaining, char *err, size_t errlen) {
    const uint64_t state_whole = qwen4_payload_lin_state_bytes();
    const uint64_t hist_whole = qwen4_payload_lin_hist_bytes();
    uint8_t *whole = xmalloc((size_t)(state_whole + hist_whole));
    int rc = payload_read_bytes(fp, whole, state_whole + hist_whole, remaining, err, errlen);
    const uint64_t qk = qwen4_split_qk_channels() * sizeof(float);
    const uint64_t row_whole = qk + (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint64_t vw = (uint64_t)g->tp_vheads * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint64_t vcol = qk + (uint64_t)g->tp_vh0 * DS4_N_LIN_HEAD_DIM * sizeof(float);
    const uint32_t rows = DS4_N_LIN_CONV - 1u;
    uint8_t *hist = xmalloc((size_t)(rows * (qk + vw)));
    for (uint32_t row = 0; rc == 0 && row < rows; row++) {
        const uint8_t *src = whole + state_whole + (uint64_t)row * row_whole;
        memcpy(hist + (uint64_t)row * qk, src, (size_t)qk);
        memcpy(hist + (uint64_t)rows * qk + (uint64_t)row * vw, src + vcol, (size_t)vw);
    }
    const uint8_t *state = whole + (uint64_t)g->tp_vh0 * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * sizeof(float);
    if (rc == 0 &&
        (!ds4_gpu_tensor_write(g->layer_lin_state[il], 0, state, qwen4_split_state_bytes(g->tp_vheads)) ||
         !ds4_gpu_tensor_write(g->layer_lin_hist[il], 0, hist, (uint64_t)rows * (qk + vw)))) {
        payload_set_err(err, errlen, "failed to write this rank's delta-net state");
        rc = 1;
    }
    free(hist);
    free(whole);
    return rc;
}

static bool qwen4_family_tp_state_split(const ds4_session *s) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    return s->qwen4_graph_ready && (g->tp_bound_world ? g->tp_bound_delta_split : g->tp_delta_split);
}

static int qwen4_family_tp_local_state(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    if (!s->qwen4_graph_ready || !s->qwen4_graph.tp_delta_split) return 0;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before the delta-net state");
        return 1;
    }
    int rc = payload_write_u32(fp, g->tp_vh0, err, errlen);
    if (rc == 0) rc = payload_write_u32(fp, g->tp_vheads, err, errlen);
    const uint64_t qk_hist = (uint64_t)(DS4_N_LIN_CONV - 1u) * qwen4_split_qk_channels() * sizeof(float);
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    for (uint32_t il = 0; rc == 0 && il < DS4_N_LAYER; il++) {
        if (!ds4_qwen4_layer_is_linear(il)) continue;
        rc = payload_write_tensor_span(fp, g->layer_lin_state[il], 0, qwen4_split_state_bytes(g->tp_vheads),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_lin_hist[il], qk_hist,
                                                    qwen4_split_hist_v_bytes(g->tp_vheads),
                                                    buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    free(buf);
    return rc;
}

static int qwen4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    if (!s->qwen4_graph_ready || s->qwen4_rewound ||
        s->qwen4_graph.pos != (uint32_t)s->checkpoint.len) {
        payload_set_err(err, errlen, "Qwen3.8 snapshot requires sync or eval after rewind");
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Qwen3.8 snapshot");
        return 1;
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    if (g->pos != rows) {
        payload_set_err(err, errlen, "Qwen3.8 graph position does not match the checkpoint");
        return 1;
    }
    uint32_t header[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC,
        DS4_SESSION_PAYLOAD_VERSION,
        (uint32_t)s->ctx_size,
        s->prefill_cap,
        g->ctx_cap,
        g->ctx_cap,
        (uint32_t)(DS4_N_EMBD * DS4_N_HC),
        rows,
        DS4_N_LAYER,
        DS4_N_HEAD_DIM,
        DS4_N_INDEXER_HEAD_DIM,
        DS4_N_VOCAB,
        DS4_QWEN4_PAYLOAD_TAG,
    };
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (payload_write_u32(fp, header[i], err, errlen) != 0) return 1;
    }
    for (int i = 0; i < s->checkpoint.len; i++) {
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen) != 0) return 1;
    }
    if (ds4_session_payload_write_logits(s, fp, err, errlen) != 0) return 1;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    const bool frontier = qwen4_mtp_payload_frontier(s, rows);
    const uint32_t mtp_rows = frontier ? rows - 1u : (g->mtp_pos < rows ? g->mtp_pos : rows);
    if (rc == 0) rc = payload_write_u32(fp, mtp_rows, err, errlen);
    uint32_t lin_k = 0;
    for (uint32_t il = 0; rc == 0 && il < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il) && g->tp_delta_split) {
            rc = qwen4_payload_write_lin_whole(s, g, il, lin_k++, fp, err, errlen);
        } else if (ds4_qwen4_layer_is_linear(il)) {
            rc = payload_write_tensor_span(fp, g->layer_lin_state[il], 0, qwen4_payload_lin_state_bytes(),
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0) {
                rc = payload_write_tensor_span(fp, g->layer_lin_hist[il], 0, qwen4_payload_lin_hist_bytes(),
                                               buf, DS4_SESSION_IO_CHUNK, err, errlen);
            }
        } else {
            const uint32_t n = ds4_qwen4_layer_is_nextn(il) ? mtp_rows : rows;
            rc = payload_write_tensor_span(fp, g->layer_k_cache[il], 0, qwen4_payload_kv_bytes(n),
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_v_cache[il], 0, qwen4_payload_kv_bytes(n),
                                                        buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_ik_cache[il], 0, qwen4_payload_ik_bytes(n),
                                                        buf, DS4_SESSION_IO_CHUNK, err, errlen);
            if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_block_key[il], 0, qwen4_payload_block_key_bytes(n),
                                                        buf, DS4_SESSION_IO_CHUNK, err, errlen);
        }
    }
    if (rc == 0) {
        rc = payload_write_tensor_span(fp, g->ple_hist, 0, qwen4_payload_ple_hist_bytes(),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    for (uint32_t i = 0; rc == 0 && i < DS4_MAX_PLE_NGRAM; i++) {
        rc = payload_write_u32(fp, (uint32_t)g->ple_prev[i], err, errlen);
    }
    if (rc == 0) rc = payload_write_u32(fp, (uint32_t)g->mrope_delta, err, errlen);
    if (rc == 0) {
        rc = payload_write_tensor_span(fp, g->pos3, 0, (uint64_t)rows * 16u,
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    if (rc == 0 && frontier)
        rc = payload_write_tensor_span(fp, g->mtp_prime_last_R, 0, qwen4_mtp_frontier_bytes(),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
    free(buf);
    return rc;
}

static int qwen4_payload_read_frontier(FILE *fp, ds4_qwen4_gpu_graph *g, uint64_t bytes,
                                        uint8_t *buf, uint64_t *remaining, char *err, size_t errlen) {
    if (g->mtp_R && !g->mtp_prime_last_R && qwen4_gpu_has_room(bytes))
        g->mtp_prime_last_R = ds4_gpu_tensor_alloc(bytes);
    if (!g->mtp_R || !g->mtp_prime_last_R)
        return payload_skip_bytes(fp, bytes, buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    const int rc = payload_read_tensor_span(fp, g->mtp_prime_last_R, 0, bytes,
                                            buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    g->mtp_prime_last_valid = rc == 0;
    return rc;
}

static int qwen4_session_load_payload(ds4_session *s, FILE *fp, const uint32_t *h, uint64_t *remaining,
                                      char *err, size_t errlen) {
    ds4_spec_held_drop(&s->spec_held);
    if (!s->qwen4_graph_ready) {
        payload_set_err(err, errlen, "Qwen3.8 graph is not ready for restore");
        return 1;
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t rows = h[7];
    if (h[12] != DS4_QWEN4_PAYLOAD_TAG || h[8] != DS4_N_LAYER || h[9] != DS4_N_HEAD_DIM ||
        h[10] != DS4_N_INDEXER_HEAD_DIM || h[11] != DS4_N_VOCAB || h[6] != DS4_N_EMBD * DS4_N_HC) {
        payload_set_err(err, errlen, "KV checkpoint was written by a different model family or shape");
        return 1;
    }
    if (rows > g->ctx_cap || rows > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "KV checkpoint is longer than this session's context");
        return 1;
    }
    token_vec new_checkpoint = {0};
    for (uint32_t i = 0; i < rows; i++) {
        uint32_t tok;
        if (payload_read_u32(fp, &tok, remaining, err, errlen) != 0) {
            token_vec_free(&new_checkpoint);
            return 1;
        }
        if (tok >= DS4_N_VOCAB) {
            token_vec_free(&new_checkpoint);
            payload_set_err(err, errlen, "KV checkpoint token id is outside the vocabulary");
            return 1;
        }
        token_vec_push(&new_checkpoint, (int)tok);
    }
    const uint64_t logits_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    uint32_t mtp_rows = 0;
    if (payload_read_bytes(fp, g->host_logits, logits_bytes, remaining, err, errlen) != 0 ||
        payload_read_u32(fp, &mtp_rows, remaining, err, errlen) != 0) {
        token_vec_free(&new_checkpoint);
        return 1;
    }
    if (mtp_rows > rows) {
        token_vec_free(&new_checkpoint);
        payload_set_err(err, errlen, "KV checkpoint MTP rows exceed the token count");
        return 1;
    }
    const uint64_t body = qwen4_payload_tensor_bytes(rows, mtp_rows) - sizeof(uint32_t);
    const uint64_t frontier_bytes = ds4_qwen4_payload_frontier_bytes(rows, mtp_rows);
    const bool pending = frontier_bytes && *remaining == body + frontier_bytes;
    if (!pending && *remaining != body) {
        token_vec_free(&new_checkpoint);
        payload_set_err(err, errlen, "KV checkpoint has an invalid Qwen3.8 payload size");
        return 1;
    }
    if (!ds4_gpu_synchronize()) {
        token_vec_free(&new_checkpoint);
        payload_set_err(err, errlen, "failed to synchronize accelerator before Qwen3.8 restore");
        return 1;
    }
    s->checkpoint_valid = false;
    s->logits_behind = true;
    s->mtp_draft_valid = false;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    s->spec_window.n = 0;
    ds4_session_discard_deferred_logits(s);
    g->snap_valid = g->snap2_valid = g->snap3_valid = g->snap0_valid = false;
    g->mtp_last_rows = 0;
    g->mtp_prime_last_valid = false;
    g->mtp_tp_restore_pending = false;
    g->mtp_tp_workers_unverified = false;
    qwen4_spec_reset_depth_state(s);
    int rc = 0;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    for (uint32_t il = 0; rc == 0 && il < DS4_N_LAYER; il++) {
        if (ds4_qwen4_layer_is_linear(il) && g->tp_delta_split) {
            rc = qwen4_payload_read_lin_slice(g, il, fp, remaining, err, errlen);
        } else if (ds4_qwen4_layer_is_linear(il)) {
            rc = payload_read_tensor_span(fp, g->layer_lin_state[il], 0, qwen4_payload_lin_state_bytes(),
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0) {
                rc = payload_read_tensor_span(fp, g->layer_lin_hist[il], 0, qwen4_payload_lin_hist_bytes(),
                                              buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            }
        } else {
            const uint32_t n = ds4_qwen4_layer_is_nextn(il) ? mtp_rows : rows;
            rc = payload_read_tensor_span(fp, g->layer_k_cache[il], 0, qwen4_payload_kv_bytes(n),
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_v_cache[il], 0, qwen4_payload_kv_bytes(n),
                                                       buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_ik_cache[il], 0, qwen4_payload_ik_bytes(n),
                                                       buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
            if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_block_key[il], 0, qwen4_payload_block_key_bytes(n),
                                                       buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        }
    }
    if (rc == 0) {
        rc = payload_read_tensor_span(fp, g->ple_hist, 0, qwen4_payload_ple_hist_bytes(),
                                      buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    }
    for (uint32_t i = 0; rc == 0 && i < DS4_MAX_PLE_NGRAM; i++) {
        uint32_t v;
        rc = payload_read_u32(fp, &v, remaining, err, errlen);
        if (rc == 0 && v >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV checkpoint n-gram history is outside the vocabulary");
            rc = 1;
        }
        if (rc == 0) g->ple_prev[i] = (int)v;
    }
    if (rc == 0) {
        uint32_t v;
        rc = payload_read_u32(fp, &v, remaining, err, errlen);
        if (rc == 0) g->mrope_delta = (int32_t)v;
    }
    if (rc == 0) {
        rc = payload_read_tensor_span(fp, g->pos3, 0, (uint64_t)rows * 16u,
                                      buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    }
    if (rc == 0 && pending)
        rc = qwen4_payload_read_frontier(fp, g, frontier_bytes, buf, remaining, err, errlen);
    free(buf);
    if (rc != 0) {
        token_vec_free(&new_checkpoint);
        qwen4_graph_reset(g);
        s->checkpoint.len = 0;
        return 1;
    }
    g->prefill_snap_count = 0;
    g->pos = rows;
    g->mtp_pos = mtp_rows;
    g->mtp_prime_last_pos = mtp_rows;
    g->mtp_prime_last_token = -1;
    g->mtp_prefix_unverified = g->mtp_R && rows && !g->mtp_prime_last_valid;
    memcpy(s->logits, g->host_logits, logits_bytes);
    s->logits_behind = ds4_payload_logits_missing(s->logits, DS4_N_VOCAB);
    token_vec_free(&s->checkpoint);
    s->checkpoint = new_checkpoint;
    s->checkpoint_valid = true;
    s->qwen4_rewound = false;
    return 0;
}
#endif
static int qwen4_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    (void)fp; (void)s;
#ifndef DS4_HAS_QWEN4_GPU
    payload_set_err(err, errlen, "graph backend support is not compiled in");
    return 1;
#else
    return qwen4_session_save_payload(s, fp, err, errlen);
#endif
}

static int qwen4_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen) {
    (void)fp; (void)h; (void)s;
    (void)remaining;
#ifndef DS4_HAS_QWEN4_GPU
    payload_set_err(err, errlen, "graph backend support is not compiled in");
    return 1;
#else
    return qwen4_session_load_payload(s, fp, h, &remaining, err, errlen);
#endif
}

uint64_t ds4_qwen4_payload_layer_bytes(uint32_t il, uint32_t rows, uint32_t mtp_rows) {
    if (ds4_qwen4_layer_is_linear(il)) {
        return (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM * sizeof(float) +
               (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM * sizeof(float);
    }
    const uint64_t n = ds4_qwen4_layer_is_nextn(il) ? mtp_rows : rows;
    return 2u * n * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u +
           n * DS4_N_INDEXER_HEAD_DIM * sizeof(float) +
           (n / 4u) * DS4_N_INDEXER_HEAD_DIM * 2u;
}

uint64_t ds4_qwen4_payload_ple_bytes(void) {
    return (uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * DS4_N_EMBD * DS4_N_HC * sizeof(float) +
           (uint64_t)DS4_MAX_PLE_NGRAM * sizeof(uint32_t);
}

uint64_t ds4_qwen4_payload_pos_bytes(uint32_t rows) {
    return sizeof(uint32_t) + (uint64_t)rows * 16u;
}

void ds4_qwen4_payload_header(uint32_t *h, uint32_t ctx,
                              uint32_t prefill_cap, uint32_t ctx_cap, uint32_t rows, uint32_t vocab) {
    const uint32_t v[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, ctx, prefill_cap, ctx_cap, ctx_cap,
        (uint32_t)(DS4_N_EMBD * DS4_N_HC), rows, DS4_N_LAYER, DS4_N_HEAD_DIM, DS4_N_INDEXER_HEAD_DIM,
        vocab, DS4_QWEN4_PAYLOAD_TAG,
    };
    memcpy(h, v, sizeof(v));
}

bool ds4_qwen4_payload_header_ok(const uint32_t *h, uint32_t vocab) {
    return h[0] == DS4_SESSION_PAYLOAD_MAGIC && h[1] == DS4_SESSION_PAYLOAD_VERSION &&
           h[12] == DS4_QWEN4_PAYLOAD_TAG && h[6] == (uint32_t)(DS4_N_EMBD * DS4_N_HC) &&
           h[8] == DS4_N_LAYER && h[9] == DS4_N_HEAD_DIM && h[10] == DS4_N_INDEXER_HEAD_DIM && h[11] == vocab;
}

uint32_t ds4_qwen4_ple_layer(void) { return DS4_N_PLE_LAYER; }
uint32_t ds4_qwen4_layer_count(void) { return DS4_N_LAYER; }

#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
static uint32_t qwen4_stage_nextn_layers(const ds4_qwen4_gpu_graph *g) {
    const uint32_t normal = ds4_model_normal_layer_count();
    if (normal == 0 || g->layer_end + 1u != normal || normal >= DS4_N_LAYER) return 0;
    for (uint32_t il = normal; il < DS4_N_LAYER; il++)
        if (!g->layer_k_cache[il]) return 0;
    return DS4_N_LAYER - normal;
}

static int qwen4_stage_write_layer(FILE *fp, ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t n,
                                   uint8_t *buf, char *err, size_t errlen) {
    if (ds4_qwen4_layer_is_linear(il)) {
        int rc = payload_write_tensor_span(fp, g->layer_lin_state[il], 0, qwen4_payload_lin_state_bytes(),
                                           buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_lin_hist[il], 0, qwen4_payload_lin_hist_bytes(),
                                                    buf, DS4_SESSION_IO_CHUNK, err, errlen);
        return rc;
    }
    int rc = payload_write_tensor_span(fp, g->layer_k_cache[il], 0, qwen4_payload_kv_bytes(n),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
    if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_v_cache[il], 0, qwen4_payload_kv_bytes(n),
                                                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_ik_cache[il], 0, qwen4_payload_ik_bytes(n),
                                                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    if (rc == 0) rc = payload_write_tensor_span(fp, g->layer_block_key[il], 0, qwen4_payload_block_key_bytes(n),
                                                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    return rc;
}

static int qwen4_stage_read_layer(FILE *fp, ds4_qwen4_gpu_graph *g, uint32_t il, uint32_t n,
                                  uint8_t *buf, uint64_t *remaining, char *err, size_t errlen) {
    if (ds4_qwen4_layer_is_linear(il)) {
        int rc = payload_read_tensor_span(fp, g->layer_lin_state[il], 0, qwen4_payload_lin_state_bytes(),
                                          buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_lin_hist[il], 0, qwen4_payload_lin_hist_bytes(),
                                                   buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
        return rc;
    }
    int rc = payload_read_tensor_span(fp, g->layer_k_cache[il], 0, qwen4_payload_kv_bytes(n),
                                      buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_v_cache[il], 0, qwen4_payload_kv_bytes(n),
                                               buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_ik_cache[il], 0, qwen4_payload_ik_bytes(n),
                                               buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    if (rc == 0) rc = payload_read_tensor_span(fp, g->layer_block_key[il], 0, qwen4_payload_block_key_bytes(n),
                                               buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    return rc;
}

static uint64_t qwen4_family_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                               uint32_t rows) {
    const ds4_qwen4_gpu_graph *g = s ? &s->qwen4_graph : NULL;
    if (!s || !s->qwen4_graph_ready || layer_start >= first || g->layer_start > layer_start ||
        first > g->layer_end + 1u || g->tp_world > 1u || rows == 0u ||
        pos0 > g->ctx_cap || rows > g->ctx_cap - pos0)
        return 0;
    uint64_t total = 0;
    for (uint32_t il = layer_start; il < first; il++)
        total += ds4_qwen4_layer_is_linear(il) ? qwen4_payload_lin_state_bytes() + qwen4_payload_lin_hist_bytes()
                                               : qwen4_tp_rows_attn_bytes(pos0, rows);
    if (DS4_N_PLE_LAYER >= layer_start && DS4_N_PLE_LAYER < first) total += qwen4_payload_ple_hist_bytes();
    return total;
}

static uint64_t qwen4_family_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return qwen4_family_stage_range_bytes(s, 0u, first, pos0, rows);
}

static int qwen4_stage_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                                uint8_t *buf, bool out, char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready || layer_start >= first || g->layer_start > layer_start ||
        first > g->layer_end + 1u || g->tp_world > 1u || rows == 0u ||
        pos0 > g->ctx_cap || rows > g->ctx_cap - pos0) {
        if (err && errlen)
            snprintf(err, errlen, "Qwen3.8 layers %u:%u are not inside this session's state", layer_start, first - 1u);
        return 1;
    }
    uint64_t attn_off[4], attn_bytes[4];
    qwen4_attn_rows_spans(pos0, rows, attn_off, attn_bytes);
    const uint64_t lin_off[2] = { 0, 0 };
    const uint64_t lin_bytes[2] = { qwen4_payload_lin_state_bytes(), qwen4_payload_lin_hist_bytes() };
    uint64_t at = 0;
    for (uint32_t il = layer_start; il < first; il++) {
        const bool linear = ds4_qwen4_layer_is_linear(il);
        ds4_gpu_tensor *t[4] = { g->layer_k_cache[il], g->layer_v_cache[il], g->layer_ik_cache[il],
                                 g->layer_block_key[il] };
        if (linear) {
            t[0] = g->layer_lin_state[il];
            t[1] = g->layer_lin_hist[il];
        }
        const uint64_t *off = linear ? lin_off : attn_off;
        const uint64_t *bytes = linear ? lin_bytes : attn_bytes;
        for (int i = 0; i < (linear ? 2 : 4); i++) {
            if (!bytes[i]) continue;
            const bool ok = out ? ds4_gpu_tensor_read(t[i], off[i], buf + at, bytes[i])
                                : ds4_gpu_tensor_write(t[i], off[i], buf + at, bytes[i]);
            if (!ok) {
                if (err && errlen) snprintf(err, errlen, "Qwen3.8 layer %u's rows %u..%u could not be %s", il, pos0,
                                            pos0 + rows, out ? "read" : "written");
                return 1;
            }
            at += bytes[i];
        }
    }
    if (DS4_N_PLE_LAYER >= layer_start && DS4_N_PLE_LAYER < first) {
        const bool ok = out ? ds4_gpu_tensor_read(g->ple_hist, 0, buf + at, qwen4_payload_ple_hist_bytes())
                            : ds4_gpu_tensor_write(g->ple_hist, 0, buf + at, qwen4_payload_ple_hist_bytes());
        if (!ok) {
            if (err && errlen) snprintf(err, errlen, "Qwen3.8 n-gram layer history could not be %s",
                                        out ? "read" : "written");
            return 1;
        }
    }
    if (!out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after Qwen3.8 lower layers' rows");
        return 1;
    }
    return 0;
}

static int qwen4_family_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                           uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return qwen4_stage_range_io(s, layer_start, first, pos0, rows, out, true, err, errlen);
}

static int qwen4_family_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                           uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return qwen4_stage_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static int qwen4_family_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                           uint8_t *out, char *err, size_t errlen) {
    return qwen4_stage_range_io(s, 0u, first, pos0, rows, out, true, err, errlen);
}

static int qwen4_family_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                           const uint8_t *in, char *err, size_t errlen) {
    return qwen4_stage_range_io(s, 0u, first, pos0, rows, (uint8_t *)in, false, err, errlen);
}

static uint64_t qwen4_seat_head_bytes(void) {
    return ((uint64_t)DS4_MAX_PLE_NGRAM + 1u) * sizeof(uint32_t);
}

static uint64_t qwen4_family_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s;
    return qwen4_seat_head_bytes() + (uint64_t)(pos0 - from) * 16u;
}

static int qwen4_family_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err,
                                          size_t errlen) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready || g->pos != pos0) {
        payload_set_err(err, errlen, "Qwen3.8 session is not at the position it hands the helper");
        return 1;
    }
    uint32_t head[DS4_MAX_PLE_NGRAM + 1];
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) head[i] = (uint32_t)g->ple_prev[i];
    head[DS4_MAX_PLE_NGRAM] = (uint32_t)g->mrope_delta;
    memcpy(out, head, sizeof(head));
    if (pos0 > from &&
        !ds4_gpu_tensor_read(g->pos3, (uint64_t)from * 16u, out + sizeof(head), (uint64_t)(pos0 - from) * 16u)) {
        payload_set_err(err, errlen, "Qwen3.8 positions could not be read for the helper");
        return 1;
    }
    return 0;
}

static int qwen4_family_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in, char *err,
                                   size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready || g->pos < from || pos0 > g->ctx_cap) {
        payload_set_err(err, errlen, "Qwen3.8 helper session is not at the position the main machine hands on from");
        return 1;
    }
    uint32_t head[DS4_MAX_PLE_NGRAM + 1];
    memcpy(head, in, sizeof(head));
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) {
        if (head[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "the main machine's n-gram history is outside the vocabulary");
            return 1;
        }
    }
    if (pos0 > from &&
        !ds4_gpu_tensor_write(g->pos3, (uint64_t)from * 16u, in + sizeof(head), (uint64_t)(pos0 - from) * 16u)) {
        payload_set_err(err, errlen, "Qwen3.8 positions from the main machine could not be written");
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after seating the Qwen3.8 helper");
        return 1;
    }
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) g->ple_prev[i] = (int)head[i];
    g->mrope_delta = (int32_t)head[DS4_MAX_PLE_NGRAM];
    g->pos = pos0;
    s->qwen4_rewound = false;
    return 0;
}

static bool qwen4_stage_frontier(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    return s->qwen4_graph_ready && s->checkpoint_valid && !s->qwen4_rewound && !g->tp_delta_split &&
           g->pos == (uint32_t)s->checkpoint.len &&
           layer_start == g->layer_start && layer_end == g->layer_end;
}

static uint64_t qwen4_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    if (!qwen4_stage_frontier(s, layer_start, layer_end)) return 0;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t rows = g->pos, nextn = qwen4_stage_nextn_layers(g);
    const bool frontier = nextn && qwen4_mtp_payload_frontier(s, rows);
    const uint32_t mtp_rows = !nextn ? 0u : frontier ? rows - 1u :
        (g->mtp_pos < rows ? g->mtp_pos : rows);
    uint64_t bytes = (uint64_t)DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    for (uint32_t il = layer_start; il <= layer_end; il++) bytes += ds4_qwen4_payload_layer_bytes(il, rows, 0);
    for (uint32_t k = 0; k < nextn; k++) bytes += ds4_qwen4_payload_layer_bytes(layer_end + 1u + k, rows, mtp_rows);
    return bytes + ds4_qwen4_payload_ple_bytes() + ds4_qwen4_payload_pos_bytes(rows) +
           (frontier ? qwen4_mtp_frontier_bytes() : 0);
}

static int qwen4_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                                           char *err, size_t errlen) {
    if (!qwen4_stage_frontier(s, layer_start, layer_end)) {
        const ds4_qwen4_gpu_graph *fg = &s->qwen4_graph;
        if (errlen)
            snprintf(err, errlen, "Qwen3.8 stage has no complete frontier for this layer snapshot "
                     "(ready %d, valid %d, rewound %d, delta split %d, graph at %u of %d tokens, "
                     "slice %u:%u asked %u:%u)",
                     s->qwen4_graph_ready, s->checkpoint_valid, s->qwen4_rewound, fg->tp_delta_split,
                     fg->pos, s->checkpoint.len, fg->layer_start, fg->layer_end, layer_start, layer_end);
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Qwen3.8 layer snapshot");
        return 1;
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t rows = g->pos, nextn = qwen4_stage_nextn_layers(g);
    const bool frontier = nextn && qwen4_mtp_payload_frontier(s, rows);
    const uint32_t mtp_rows = !nextn ? 0u : frontier ? rows - 1u :
        (g->mtp_pos < rows ? g->mtp_pos : rows);
    const uint32_t h[DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_LAYER_PAYLOAD_MAGIC, DS4_SESSION_LAYER_PAYLOAD_VERSION, DS4_QWEN4_PAYLOAD_TAG,
        (uint32_t)s->ctx_size, s->prefill_cap, g->ctx_cap, rows, mtp_rows, layer_start, layer_end, nextn,
        layer_start <= DS4_N_PLE_LAYER && DS4_N_PLE_LAYER <= layer_end,
    };
    for (uint32_t i = 0; i < DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = layer_start; rc == 0 && il <= layer_end; il++)
        rc = qwen4_stage_write_layer(fp, g, il, rows, buf, err, errlen);
    for (uint32_t k = 0; rc == 0 && k < nextn; k++)
        rc = qwen4_stage_write_layer(fp, g, layer_end + 1u + k, mtp_rows, buf, err, errlen);
    if (rc == 0) rc = payload_write_tensor_span(fp, g->ple_hist, 0, qwen4_payload_ple_hist_bytes(),
                                                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    for (uint32_t i = 0; rc == 0 && i < DS4_MAX_PLE_NGRAM; i++)
        rc = payload_write_u32(fp, (uint32_t)g->ple_prev[i], err, errlen);
    if (rc == 0) rc = payload_write_u32(fp, (uint32_t)g->mrope_delta, err, errlen);
    if (rc == 0) rc = payload_write_tensor_span(fp, g->pos3, 0, (uint64_t)rows * 16u,
                                                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    if (rc == 0 && frontier)
        rc = payload_write_tensor_span(fp, g->mtp_prime_last_R, 0, qwen4_mtp_frontier_bytes(),
                                       buf, DS4_SESSION_IO_CHUNK, err, errlen);
    free(buf);
    return rc;
}

static int qwen4_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                           const int *tokens, uint32_t n_tokens,
                                           uint32_t layer_start, uint32_t layer_end,
                                           bool *changed, char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready || g->tp_delta_split ||
        layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested Qwen3.8 KV shard does not match loaded slice");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    uint32_t h[DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_QWEN4_STAGE_PAYLOAD_U32_FIELDS; i++)
        if (payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    const uint32_t rows = h[6], mtp_rows = h[7], saved_nextn = h[10];
    const uint32_t normal = ds4_model_normal_layer_count();
    const uint32_t head_nextn = layer_end + 1u == normal ? DS4_N_LAYER - normal : 0u;
    const uint32_t local_nextn = qwen4_stage_nextn_layers(g);
    if (h[0] != DS4_SESSION_LAYER_PAYLOAD_MAGIC || h[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION ||
        h[2] != DS4_QWEN4_PAYLOAD_TAG || h[8] != layer_start || h[9] != layer_end ||
        rows == 0 || rows != n_tokens || rows > g->ctx_cap || rows >= (uint32_t)s->ctx_size ||
        mtp_rows > rows || (saved_nextn ? saved_nextn != head_nextn : mtp_rows != 0)) {
        payload_set_err(err, errlen, "Qwen3.8 KV shard does not match this stage or its context");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV shard token is outside vocabulary");
            return 1;
        }
    }
    *changed = true;
    s->checkpoint_valid = false;
    s->mtp_draft_valid = false;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    s->spec_window.n = 0;
    s->spec_pipe.n = 0;
    ds4_spec_held_drop(&s->spec_held);
    ds4_session_discard_deferred_logits(s);
    g->snap_valid = g->snap2_valid = g->snap3_valid = g->snap0_valid = false;
    g->mtp_last_rows = 0;
    g->mtp_prime_last_valid = false;
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before Qwen3.8 KV shard restore");
        return 1;
    }
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = layer_start; rc == 0 && il <= layer_end; il++)
        rc = qwen4_stage_read_layer(fp, g, il, rows, buf, &remaining, err, errlen);
    for (uint32_t k = 0; rc == 0 && k < saved_nextn; k++) {
        const uint32_t il = layer_end + 1u + k;
        rc = local_nextn ? qwen4_stage_read_layer(fp, g, il, mtp_rows, buf, &remaining, err, errlen) :
            payload_skip_bytes(fp, ds4_qwen4_payload_layer_bytes(il, rows, mtp_rows),
                               buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
    }
    if (rc == 0) rc = payload_read_tensor_span(fp, g->ple_hist, 0, qwen4_payload_ple_hist_bytes(),
                                               buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
    for (uint32_t i = 0; rc == 0 && i < DS4_MAX_PLE_NGRAM; i++) {
        uint32_t v;
        rc = payload_read_u32(fp, &v, &remaining, err, errlen);
        if (rc == 0 && v >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV shard n-gram history is outside the vocabulary");
            rc = 1;
        }
        if (rc == 0) g->ple_prev[i] = (int)v;
    }
    if (rc == 0) {
        uint32_t v;
        rc = payload_read_u32(fp, &v, &remaining, err, errlen);
        if (rc == 0) g->mrope_delta = (int32_t)v;
    }
    if (rc == 0) rc = payload_read_tensor_span(fp, g->pos3, 0, (uint64_t)rows * 16u,
                                               buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
    const uint64_t frontier_bytes = saved_nextn ? ds4_qwen4_payload_frontier_bytes(rows, mtp_rows) : 0;
    const bool pending = frontier_bytes && remaining == frontier_bytes;
    if (rc == 0 && pending)
        rc = qwen4_payload_read_frontier(fp, g, frontier_bytes, buf, &remaining, err, errlen);
    free(buf);
    if (rc == 0 && remaining != 0) {
        payload_set_err(err, errlen, "KV shard has trailing payload bytes");
        rc = 1;
    }
    if (rc == 0 && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after Qwen3.8 KV shard restore");
        rc = 1;
    }
    if (rc != 0) {
        qwen4_graph_reset(g);
        s->checkpoint.len = 0;
        return 1;
    }
    g->pos = rows;
    g->mtp_pos = local_nextn ? mtp_rows : 0u;
    g->mtp_prime_last_pos = g->mtp_pos;
    g->mtp_prime_last_token = -1;
    g->mtp_prefix_unverified = g->mtp_R && !g->mtp_prime_last_valid;
    qwen4_spec_reset_depth_state(s);
    token_vec_free(&s->checkpoint);
    memset(&s->checkpoint, 0, sizeof(s->checkpoint));
    for (uint32_t i = 0; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    s->qwen4_rewound = false;
    return 0;
}
#endif

static void qwen4_ref_row(const ds4_model *m, const ds4_tensor *t, uint64_t row, float *out) {
    const uint64_t n = t->dim[0];
    switch (t->type) {
    case DS4_TENSOR_F32:
        memcpy(out, (const float *)tensor_data(m, t) + row * n, n * sizeof(float));
        break;
    case DS4_TENSOR_F16: {
        const uint16_t *p = (const uint16_t *)tensor_data(m, t) + row * n;
        for (uint64_t i = 0; i < n; i++) out[i] = f16_to_f32(p[i]);
        break;
    }
    case DS4_TENSOR_BF16: {
        const uint16_t *p = (const uint16_t *)tensor_data(m, t) + row * n;
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t u = (uint32_t)p[i] << 16;
            memcpy(&out[i], &u, sizeof(float));
        }
        break;
    }
    case DS4_TENSOR_Q8_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 34u;
        for (uint64_t b = 0; b < blocks; b++, p += 34u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = f16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(p + 2);
            for (uint32_t j = 0; j < 32u; j++) out[b * 32u + j] = d * (float)qs[j];
        }
        break;
    }
    case DS4_TENSOR_Q4_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 18u;
        for (uint64_t b = 0; b < blocks; b++, p += 18u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = f16_to_f32(dh);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * ((float)(p[2 + j] & 0x0fu) - 8.0f);
                out[b * 32u + 16u + j] = d * ((float)(p[2 + j] >> 4) - 8.0f);
            }
        }
        break;
    }
    case DS4_TENSOR_Q4_1: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 20u;
        for (uint64_t b = 0; b < blocks; b++, p += 20u) {
            uint16_t dh, mh;
            memcpy(&dh, p, sizeof(dh));
            memcpy(&mh, p + 2, sizeof(mh));
            const float d = f16_to_f32(dh), mv = f16_to_f32(mh);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * (float)(p[4 + j] & 0x0fu) + mv;
                out[b * 32u + 16u + j] = d * (float)(p[4 + j] >> 4) + mv;
            }
        }
        break;
    }
    case DS4_TENSOR_Q4_K: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 144u;
        for (uint64_t b = 0; b < blocks; b++, p += 144u) {
            uint16_t dh, mh;
            memcpy(&dh, p, 2);
            memcpy(&mh, p + 2, 2);
            const float d = f16_to_f32(dh), dmin = f16_to_f32(mh);
            const uint8_t *sc = p + 4;
            for (uint32_t g = 0; g < 8u; g++) {
                uint32_t s, mn;
                if (g < 4u) { s = sc[g] & 63u; mn = sc[g + 4] & 63u; }
                else { s = (sc[g + 4] & 0xFu) | ((sc[g - 4] & 0xC0u) >> 2); mn = (sc[g + 4] >> 4) | ((sc[g] & 0xC0u) >> 2); }
                const float ds = d * (float)s, dm = dmin * (float)mn;
                const uint8_t *qs = p + 16 + (g >> 1) * 32u;
                const uint32_t shift = (g & 1u) * 4u;
                for (uint32_t j = 0; j < 32u; j++) out[b * 256u + g * 32u + j] = ds * (float)((qs[j] >> shift) & 0xFu) - dm;
            }
        }
        break;
    }
    case DS4_TENSOR_MXFP4: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 17u;
        for (uint64_t b = 0; b < blocks; b++, p += 17u) {
            const float d = ds4_e8m0_to_f32(p[0]);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * ds4_mxfp4_values[p[1 + j] & 0x0fu];
                out[b * 32u + 16u + j] = d * ds4_mxfp4_values[p[1 + j] >> 4];
            }
        }
        break;
    }
    case DS4_TENSOR_Q2_K: {
        const uint64_t blocks = n / 256u;
        const block_q2_K *p = (const block_q2_K *)((const uint8_t *)tensor_data(m, t) + row * blocks * 84u);
        for (uint64_t k = 0; k < blocks * 256u; k++) out[k] = q2_k_value_f32(p, (uint32_t)k);
        break;
    }
    case DS4_TENSOR_IQ2_XXS: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = (const uint8_t *)tensor_data(m, t) + row * blocks * 66u;
        for (uint64_t b = 0; b < blocks; b++, p += 66u) {
            uint16_t dh;
            memcpy(&dh, p, 2);
            const float d = f16_to_f32(dh);
            for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
                uint16_t q2[4];
                memcpy(q2, p + 2 + ib32 * 8u, 8);
                const uint32_t aux_g = (uint32_t)q2[0] | ((uint32_t)q2[1] << 16);
                const uint32_t aux_s = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
                const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
                for (uint32_t j = 0; j < 4u; j++) {
                    const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + ((aux_g >> (8u * j)) & 0xFFu));
                    const uint32_t signs = ksigns_iq2xs[(aux_s >> (7u * j)) & 127u];
                    for (uint32_t i = 0; i < 8u; i++) {
                        out[b * 256u + ib32 * 32u + j * 8u + i] = dl * (float)grid[i] * (((signs >> i) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        }
        break;
    }
    default:
        ds4_die("qwen4 reference: unsupported tensor type");
    }
}

static void qwen4_ref_matvec_rows(
        const ds4_model *m, const ds4_tensor *w, uint64_t row0, uint64_t n_rows,
        const float *x, float *out) {
    const uint64_t n = w->dim[0];
    float *row = xmalloc(n * sizeof(float));
    for (uint64_t r = 0; r < n_rows; r++) {
        qwen4_ref_row(m, w, row0 + r, row);
        double acc = 0.0;
        for (uint64_t i = 0; i < n; i++) acc += (double)row[i] * x[i];
        out[r] = (float)acc;
    }
    free(row);
}

static void qwen4_ref_matvec(const ds4_model *m, const ds4_tensor *w, const float *x, float *out) {
    qwen4_ref_matvec_rows(m, w, 0, w->ndim >= 2 ? w->dim[1] : 1u, x, out);
}

static const float *qwen4_ref_f32(const ds4_model *m, const ds4_tensor *t) {
    if (t->type != DS4_TENSOR_F32) ds4_die("qwen4 reference: expected an F32 tensor");
    return (const float *)tensor_data(m, t);
}

static void qwen4_ref_rms(float *out, const float *x, const float *g, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * scale * (g ? g[i] : 1.0f);
}

static void qwen4_ref_grouped_rms(float *out, const float *x, const float *g, uint32_t groups, uint32_t n, float eps) {
    for (uint32_t s = 0; s < groups; s++) {
        qwen4_ref_rms(out + (uint64_t)s * n, x + (uint64_t)s * n, g ? g + (uint64_t)s * n : NULL, n, eps);
    }
}

static void qwen4_ref_l2norm(float *x, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)ss + 1e-6f);
    for (uint32_t i = 0; i < n; i++) x[i] *= scale;
}

static void qwen4_ref_rope(float *x, uint32_t n_rot, const uint32_t *p3) {
    const uint32_t half = n_rot / 2u;
    for (uint32_t i = 0; i < half; i++) {
        const double theta = (double)p3[i % 3u] * (double)g_qwen4_rope_freq[i];
        const float c = (float)cos(theta) * g_qwen4_rope_mscale, s = (float)sin(theta) * g_qwen4_rope_mscale;
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

static float qwen4_ref_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

static void qwen4_ref_state_init(qwen4_ref_state *st, uint32_t cap) {
    const uint64_t L = DS4_N_LAYER;
    const uint64_t conv_dim = DS4_N_LIN_CONV_DIM;
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    memset(st, 0, sizeof(*st));
    st->cap = cap;
    st->lin_state = xcalloc(L * DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM * DS4_N_LIN_HEAD_DIM, sizeof(float));
    st->lin_hist = xcalloc(L * (DS4_N_LIN_CONV - 1u) * conv_dim, sizeof(float));
    st->ple_hist = xcalloc((uint64_t)(DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM * hc_dim, sizeof(float));
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) st->ple_prev[i] = DS4_PLE_EOS_ID;
    st->attn_k = xcalloc(L * cap * DS4_N_HEAD_KV * DS4_N_HEAD_DIM, sizeof(float));
    st->attn_v = xcalloc(L * cap * DS4_N_HEAD_KV * DS4_N_HEAD_DIM, sizeof(float));
    st->idx_k = xcalloc(L * cap * DS4_N_INDEXER_HEAD_DIM, sizeof(float));
    st->pos3 = xcalloc((uint64_t)cap * 3u, sizeof(uint32_t));
}

static void qwen4_ref_state_free(qwen4_ref_state *st) {
    free(st->lin_state);
    free(st->lin_hist);
    free(st->ple_hist);
    free(st->attn_k);
    free(st->attn_v);
    free(st->idx_k);
    free(st->pos3);
    memset(st, 0, sizeof(*st));
}

static void qwen4_ref_hc_mix(
        const ds4_model *m, const float *R,
        const ds4_tensor *norm, const ds4_tensor *down, const ds4_tensor *up, const ds4_tensor *inject,
        float *mixed, float *inj) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, rank = DS4_N_HC_LOWRANK;
    const uint32_t hc_dim = E * hc;
    float *xn = xmalloc(hc_dim * sizeof(float));
    float *lo = xmalloc(rank * sizeof(float));
    float *gate = xmalloc(hc_dim * sizeof(float));
    qwen4_ref_grouped_rms(xn, R, qwen4_ref_f32(m, norm), hc, E, DS4_RMS_EPS);
    qwen4_ref_matvec(m, down, xn, lo);
    for (uint32_t r = 0; r < rank; r++) lo[r] = silu(lo[r] / (float)hc);
    qwen4_ref_matvec(m, up, lo, gate);
    for (uint32_t d = 0; d < E; d++) {
        double acc = 0.0;
        for (uint32_t s = 0; s < hc; s++) {
            const uint32_t j = s * E + d;
            acc += (double)sigmoid_stable(gate[j]) * xn[j];
        }
        mixed[d] = (float)(acc / hc);
    }
    if (inject && inj) {
        qwen4_ref_matvec(m, inject, xn, inj);
        for (uint32_t s = 0; s < hc; s++) inj[s] = 2.0f * sigmoid_stable(inj[s] / (float)hc);
    }
    free(gate);
    free(lo);
    free(xn);
}

static void qwen4_ref_hc_combine(float *R, const float *out, const float *inj) {
    for (uint32_t s = 0; s < DS4_N_HC; s++) {
        float *dst = R + (uint64_t)s * DS4_N_EMBD;
        for (uint32_t d = 0; d < DS4_N_EMBD; d++) dst[d] += inj[s] * out[d];
    }
}

static bool qwen4_ple_step(int token, int *prev, uint32_t *rows) {
    const ds4_engram_shape shape = {
        .vocab_size = DS4_N_VOCAB, .compressed_vocab_size = DS4_N_VOCAB,
        .pad_id = (uint32_t)DS4_PLE_EOS_ID, .dead = DS4_PLE_EOS_ID, .cut = true,
        .layers = 1, .ngram = DS4_N_PLE_NGRAM, .heads = DS4_N_PLE_HEADS_PER_NGRAM,
        .multipliers = g_ds4_qwen4_ple.multiplier, .primes = g_ds4_qwen4_ple.head_vocab,
        .offsets = g_ds4_qwen4_ple.head_offset, .token_stride = DS4_N_PLE_HEADS, .layer_stride = DS4_N_PLE_HEADS,
    };
    return ds4_engram_hash(&shape, prev, DS4_MAX_PLE_NGRAM, &token, NULL, 1, rows);
}

static void qwen4_ref_ple(const ds4_model *m, const ds4_layer_weights *l,
                          qwen4_ref_state *st, int token, float *R) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint32_t n_heads = DS4_N_PLE_HEADS;
    const uint32_t hist_rows = (DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM;
    uint32_t rows[DS4_MAX_PLE_HEADS];
    if (!qwen4_ple_step(token, st->ple_prev, rows)) ds4_die("Qwen3.8's n-gram hash refused a token outside its vocabulary");

    float *emb = xmalloc(E * sizeof(float));
    if (!qwen4_ngram_read(m, rows, n_heads, emb))
        ds4_die_errno("cannot read Qwen n-grams", "GGUF");

    float *key = xmalloc(hc_dim * sizeof(float));
    float *keyn = xmalloc(hc_dim * sizeof(float));
    float *query = xmalloc(hc_dim * sizeof(float));
    float *value = xmalloc(E * sizeof(float));
    float *gated = xmalloc(hc_dim * sizeof(float));
    float *normed = xmalloc(hc_dim * sizeof(float));
    qwen4_ref_matvec(m, l->ple_key, emb, key);
    qwen4_ref_grouped_rms(keyn, key, qwen4_ref_f32(m, l->ple_norm_key), hc, E, DS4_RMS_EPS);
    qwen4_ref_grouped_rms(query, R, qwen4_ref_f32(m, l->ple_norm_query), hc, E, DS4_RMS_EPS);
    qwen4_ref_matvec(m, l->ple_value, emb, value);
    for (uint32_t s = 0; s < hc; s++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < E; d++) dot += (double)keyn[s * E + d] * query[s * E + d];
        float g = (float)(dot / sqrt((double)E));
        const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
        g = sigmoid_stable(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
        for (uint32_t d = 0; d < E; d++) gated[s * E + d] = g * value[d];
    }
    qwen4_ref_grouped_rms(normed, gated, qwen4_ref_f32(m, l->ple_norm_conv), hc, E, DS4_RMS_EPS);

    float *cw_f16 = NULL;
    const float *cw;
    if (l->ple_conv->type == DS4_TENSOR_F16) {
        cw_f16 = xmalloc((size_t)hc_dim * DS4_N_PLE_CONV * sizeof(float));
        for (uint32_t c = 0; c < hc_dim; c++) qwen4_ref_row(m, l->ple_conv, c, cw_f16 + (uint64_t)c * DS4_N_PLE_CONV);
        cw = cw_f16;
    } else {
        cw = qwen4_ref_f32(m, l->ple_conv);
    }
    for (uint32_t c = 0; c < hc_dim; c++) {
        double acc = 0.0;
        for (uint32_t k = 0; k < DS4_N_PLE_CONV; k++) {
            const uint32_t back = (DS4_N_PLE_CONV - 1u - k) * DS4_N_PLE_NGRAM;
            const float xk = back == 0 ? normed[c] : st->ple_hist[(uint64_t)(hist_rows - back) * hc_dim + c];
            acc += (double)cw[(uint64_t)c * DS4_N_PLE_CONV + k] * xk;
        }
        R[c] += gated[c] + silu((float)acc);
    }
    free(cw_f16);
    memmove(st->ple_hist, st->ple_hist + hc_dim, (uint64_t)(hist_rows - 1u) * hc_dim * sizeof(float));
    memcpy(st->ple_hist + (uint64_t)(hist_rows - 1u) * hc_dim, normed, hc_dim * sizeof(float));

    free(normed); free(gated); free(value); free(query); free(keyn); free(key); free(emb);
}

static void qwen4_ref_linear(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                             qwen4_ref_state *st, const float *x, float *out) {
    const uint32_t Hk = DS4_N_LIN_K_HEAD, Hv = DS4_N_LIN_V_HEAD, D = DS4_N_LIN_HEAD_DIM, K = DS4_N_LIN_CONV;
    const uint32_t k_dim = Hk * D, v_dim = Hv * D, conv_dim = 2u * k_dim + v_dim;
    float *qkv = xmalloc(conv_dim * sizeof(float));
    float *conv = xmalloc(conv_dim * sizeof(float));
    float *z = xmalloc(v_dim * sizeof(float));
    float *b = xmalloc(Hv * sizeof(float));
    float *a = xmalloc(Hv * sizeof(float));
    float *o = xmalloc(v_dim * sizeof(float));
    qwen4_ref_matvec(m, l->lin_qkv, x, qkv);
    qwen4_ref_matvec(m, l->lin_gate, x, z);
    qwen4_ref_matvec(m, l->lin_beta, x, b);
    qwen4_ref_matvec(m, l->lin_alpha, x, a);

    float *hist = st->lin_hist + (uint64_t)il * (K - 1u) * conv_dim;
    const float *cw = qwen4_ref_f32(m, l->lin_conv);
    for (uint32_t c = 0; c < conv_dim; c++) {
        double acc = (double)cw[(uint64_t)c * K + (K - 1u)] * qkv[c];
        for (uint32_t k = 0; k + 1u < K; k++) acc += (double)cw[(uint64_t)c * K + k] * hist[(uint64_t)k * conv_dim + c];
        conv[c] = silu((float)acc);
    }
    memmove(hist, hist + conv_dim, (uint64_t)(K - 2u) * conv_dim * sizeof(float));
    memcpy(hist + (uint64_t)(K - 2u) * conv_dim, qkv, conv_dim * sizeof(float));

    float *q = conv, *k = conv + k_dim, *v = conv + 2u * k_dim;
    const float qscale = 1.0f / sqrtf((float)D);
    for (uint32_t h = 0; h < Hk; h++) {
        qwen4_ref_l2norm(q + h * D, D);
        qwen4_ref_l2norm(k + h * D, D);
        for (uint32_t i = 0; i < D; i++) q[h * D + i] *= qscale;
    }
    const float *A = qwen4_ref_f32(m, l->lin_a);
    const float *dt = qwen4_ref_f32(m, l->lin_dt_bias);
    const float *nw = qwen4_ref_f32(m, l->lin_norm);
    for (uint32_t j = 0; j < Hv; j++) {
        const uint32_t kh = j % Hk;
        const float g = expf(A[j] * qwen4_ref_softplus(a[j] + dt[j]));
        const float beta = sigmoid_stable(b[j]);
        float *S = st->lin_state + ((uint64_t)il * Hv + j) * D * D;
        const float *qj = q + kh * D, *kj = k + kh * D, *vj = v + j * D;
        float *oj = o + j * D;
        for (uint32_t dv = 0; dv < D; dv++) {
            double kv = 0.0;
            for (uint32_t dk = 0; dk < D; dk++) {
                S[dk * D + dv] *= g;
                kv += (double)S[dk * D + dv] * kj[dk];
            }
            const float delta = (vj[dv] - (float)kv) * beta;
            double acc = 0.0;
            for (uint32_t dk = 0; dk < D; dk++) {
                S[dk * D + dv] += kj[dk] * delta;
                acc += (double)S[dk * D + dv] * qj[dk];
            }
            oj[dv] = (float)acc;
        }
        float tmp[DS4_MAX_KDA_HEAD_DIM];
        if (D > DS4_MAX_KDA_HEAD_DIM) ds4_die("Qwen3.8 reference: linear head dim exceeds 128");
        qwen4_ref_rms(tmp, oj, nw, D, DS4_RMS_EPS);
        for (uint32_t dv = 0; dv < D; dv++) oj[dv] = tmp[dv] * sigmoid_stable(z[j * D + dv]);
    }
    qwen4_ref_matvec(m, l->lin_out, o, out);
    free(o); free(a); free(b); free(z); free(conv); free(qkv);
}

static uint32_t qwen4_ref_select(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                                 qwen4_ref_state *st, const float *x, uint32_t pos, int32_t *sel) {
    const uint32_t ratio = 4u, Di = DS4_N_INDEXER_HEAD_DIM, Hi = DS4_N_INDEXER_HEAD;
    const uint32_t k_blocks = DS4_N_INDEXER_TOP_K / ratio;
    float *qi = xmalloc((uint64_t)Hi * Di * sizeof(float));
    float *kraw = st->idx_k + ((uint64_t)il * st->cap + pos) * Di;
    qwen4_ref_matvec(m, l->indexer_q_proj, x, qi);
    qwen4_ref_matvec(m, l->indexer_k_proj, x, kraw);

    const uint32_t n_vis = pos + 1u;
    const uint32_t n_blocks = n_vis / ratio;
    uint32_t n_sel = 0;
    if (n_blocks <= k_blocks) {
        for (uint32_t t = 0; t < n_vis; t++) sel[n_sel++] = (int32_t)t;
        free(qi);
        return n_sel;
    }
    const float *gq = qwen4_ref_f32(m, l->indexer_q_norm);
    const float *gk = qwen4_ref_f32(m, l->indexer_k_norm);
    for (uint32_t h = 0; h < Hi; h++) {
        float tmp[DS4_MAX_INDEXER_HEAD_DIM];
        qwen4_ref_rms(tmp, qi + h * Di, gq, Di, DS4_RMS_EPS);
        qwen4_ref_rope(tmp, DS4_N_ROT, st->pos3 + (uint64_t)pos * 3u);
        memcpy(qi + h * Di, tmp, Di * sizeof(float));
    }
    float *score = xmalloc(n_blocks * sizeof(float));
    float *pooled = xmalloc(Di * sizeof(float));
    float *key = xmalloc(Di * sizeof(float));
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (uint32_t d = 0; d < Di; d++) {
            double acc = 0.0;
            for (uint32_t t = 0; t < ratio; t++)
                acc += st->idx_k[((uint64_t)il * st->cap + b * ratio + t) * Di + d];
            pooled[d] = (float)(acc / ratio);
        }
        qwen4_ref_rms(key, pooled, gk, Di, DS4_RMS_EPS);
        qwen4_ref_rope(key, DS4_N_ROT, st->pos3 + (uint64_t)b * ratio * 3u);
        double sum = 0.0;
        for (uint32_t h = 0; h < Hi; h++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < Di; d++) dot += (double)qi[h * Di + d] * key[d];
            if (dot > 0.0) sum += dot;
        }
        score[b] = (float)sum;
    }
    bool *taken = xcalloc(n_blocks, sizeof(bool));
    for (uint32_t i = 0; i < k_blocks; i++) {
        int best = -1;
        for (uint32_t b = 0; b < n_blocks; b++) {
            if (taken[b]) continue;
            if (best < 0 || score[b] > score[best]) best = (int)b;
        }
        taken[best] = true;
    }
    for (uint32_t b = 0; b < n_blocks; b++) {
        if (!taken[b]) continue;
        for (uint32_t t = 0; t < ratio; t++) sel[n_sel++] = (int32_t)(b * ratio + t);
    }
    for (uint32_t t = n_blocks * ratio; t < n_vis; t++) sel[n_sel++] = (int32_t)t;
    free(taken); free(key); free(pooled); free(score); free(qi);
    return n_sel;
}

static void qwen4_ref_attention(const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                                qwen4_ref_state *st, const float *x, uint32_t pos, float *out) {
    const uint32_t H = DS4_N_HEAD, Hkv = DS4_N_HEAD_KV, D = DS4_N_HEAD_DIM;
    const uint32_t q_dim = H * D, kv_dim = Hkv * D;
    float *qg = xmalloc(2u * q_dim * sizeof(float));
    float *q = xmalloc(q_dim * sizeof(float));
    float *gate = xmalloc(q_dim * sizeof(float));
    float *o = xmalloc(q_dim * sizeof(float));
    float *kc = st->attn_k + ((uint64_t)il * st->cap + pos) * kv_dim;
    float *vc = st->attn_v + ((uint64_t)il * st->cap + pos) * kv_dim;
    qwen4_ref_matvec(m, l->attn_q, x, qg);
    qwen4_ref_matvec(m, l->attn_k, x, kc);
    qwen4_ref_matvec(m, l->attn_v, x, vc);
    const float *gqn = qwen4_ref_f32(m, l->attn_q_norm);
    const float *gkn = qwen4_ref_f32(m, l->attn_k_norm);
    for (uint32_t h = 0; h < H; h++) {
        qwen4_ref_rms(q + h * D, qg + (uint64_t)h * 2u * D, gqn, D, DS4_RMS_EPS);
        qwen4_ref_rope(q + h * D, DS4_N_ROT, st->pos3 + (uint64_t)pos * 3u);
        memcpy(gate + h * D, qg + (uint64_t)h * 2u * D + D, D * sizeof(float));
    }
    for (uint32_t h = 0; h < Hkv; h++) {
        float tmp[DS4_MAX_HEAD_DIM];
        qwen4_ref_rms(tmp, kc + h * D, gkn, D, DS4_RMS_EPS);
        qwen4_ref_rope(tmp, DS4_N_ROT, st->pos3 + (uint64_t)pos * 3u);
        memcpy(kc + h * D, tmp, D * sizeof(float));
    }

    int32_t *sel = xmalloc((uint64_t)(pos + 1u) * sizeof(int32_t));
    const uint32_t n_sel = qwen4_ref_select(m, l, il, st, x, pos, sel);
    float *p = xmalloc(n_sel * sizeof(float));
    const float scale = 1.0f / sqrtf((float)D);
    for (uint32_t h = 0; h < H; h++) {
        const uint32_t kvh = h / (H / Hkv);
        float mx = -FLT_MAX;
        for (uint32_t i = 0; i < n_sel; i++) {
            const float *kt = st->attn_k + ((uint64_t)il * st->cap + (uint32_t)sel[i]) * kv_dim + kvh * D;
            double dot = 0.0;
            for (uint32_t d = 0; d < D; d++) dot += (double)q[h * D + d] * kt[d];
            p[i] = (float)dot * scale;
            if (p[i] > mx) mx = p[i];
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < n_sel; i++) { p[i] = expf(p[i] - mx); sum += p[i]; }
        for (uint32_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < n_sel; i++) {
                const float *vt = st->attn_v + ((uint64_t)il * st->cap + (uint32_t)sel[i]) * kv_dim + kvh * D;
                acc += (double)p[i] * vt[d];
            }
            o[h * D + d] = (float)(acc / sum) * sigmoid_stable(gate[h * D + d]);
        }
    }
    qwen4_ref_matvec(m, l->attn_output, o, out);
    free(p); free(sel); free(o); free(gate); free(q); free(qg);
}

static void qwen4_ref_moe(const ds4_model *m, const ds4_layer_weights *l, const float *x, float *out) {
    const uint32_t E = DS4_N_EMBD, NE = DS4_N_EXPERT, K = DS4_N_EXPERT_USED, F = DS4_N_FF_EXP;
    float *logits = xmalloc(NE * sizeof(float));
    double *prob = xmalloc(NE * sizeof(double));
    const uint32_t down_width = (uint32_t)l->ffn_down_exps->dim[0];
    float *g = xcalloc(down_width, sizeof(float));
    float *u = xmalloc(F * sizeof(float));
    float *y = xmalloc(E * sizeof(float));
    qwen4_ref_matvec(m, l->ffn_gate_inp, x, logits);
    double mx = -DBL_MAX, sum = 0.0;
    for (uint32_t e = 0; e < NE; e++) if (logits[e] > mx) mx = logits[e];
    for (uint32_t e = 0; e < NE; e++) { prob[e] = exp((double)logits[e] - mx); sum += prob[e]; }
    for (uint32_t e = 0; e < NE; e++) prob[e] /= sum;
    int sel[DS4_MAX_EXPERT_USED];
    double wsum = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        int best = -1;
        for (uint32_t e = 0; e < NE; e++) {
            bool used = false;
            for (uint32_t j = 0; j < i; j++) used |= sel[j] == (int)e;
            if (!used && (best < 0 || prob[e] > prob[best])) best = (int)e;
        }
        if (best < 0) ds4_die("Qwen3.8 router selected more experts than available");
        sel[i] = best;
        wsum += prob[best];
    }
    for (uint32_t d = 0; d < E; d++) out[d] = 0.0f;
    for (uint32_t i = 0; i < K; i++) {
        const uint32_t e = (uint32_t)sel[i];
        const float wgt = (float)(prob[e] / wsum);
        qwen4_ref_matvec_rows(m, l->ffn_gate_exps, (uint64_t)e * F, F, x, g);
        qwen4_ref_matvec_rows(m, l->ffn_up_exps, (uint64_t)e * F, F, x, u);
        for (uint32_t f = 0; f < F; f++) g[f] = silu(g[f]) * u[f];
        qwen4_ref_matvec_rows(m, l->ffn_down_exps, (uint64_t)e * E, E, g, y);
        for (uint32_t d = 0; d < E; d++) out[d] += wgt * y[d];
    }
    qwen4_ref_matvec(m, l->ffn_gate_shexp, x, g);
    qwen4_ref_matvec(m, l->ffn_up_shexp, x, u);
    for (uint32_t f = 0; f < F; f++) g[f] = silu(g[f]) * u[f];
    qwen4_ref_matvec(m, l->ffn_down_shexp, g, y);
    float sg;
    qwen4_ref_matvec(m, l->ffn_gate_inp_shexp, x, &sg);
    sg = sigmoid_stable(sg);
    for (uint32_t d = 0; d < E; d++) out[d] += sg * y[d];
    free(y); free(u); free(g); free(prob); free(logits);
}

static void qwen4_ref_layer(const ds4_model *m, const ds4_weights *w, uint32_t il,
                            qwen4_ref_state *st, int token, uint32_t pos, float *R) {
    const ds4_layer_weights *l = &w->layer[il];
    float mixed[DS4_MAX_EMBD], blk[DS4_MAX_EMBD], inj[DS4_MAX_HC];

    if (ds4_qwen4_layer_is_ple(il)) qwen4_ref_ple(m, l, st, token, R);
    qwen4_ref_hc_mix(m, R, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, mixed, inj);
    if (ds4_qwen4_layer_is_linear(il)) qwen4_ref_linear(m, l, il, st, mixed, blk);
    else qwen4_ref_attention(m, l, il, st, mixed, pos, blk);
    qwen4_ref_hc_combine(R, blk, inj);
    qwen4_ref_hc_mix(m, R, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, mixed, inj);
    qwen4_ref_moe(m, l, mixed, blk);
    qwen4_ref_hc_combine(R, blk, inj);
}

static void qwen4_ref_output(const ds4_model *m, const ds4_weights *w, const float *mixed, float *logits) {
    qwen4_ref_matvec(m, w->output, mixed, logits);
}

static void qwen4_ref_forward_token(const ds4_model *m, const ds4_weights *w, qwen4_ref_state *st,
                                    int token, uint32_t pos, float *logits, float *R_out, float *streams) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    float *R = xmalloc(hc_dim * sizeof(float));
    float *mixed = xmalloc(E * sizeof(float));
    size_t n_fake = 0;
    const ds4_vision_span *fake = qwen4_fake_spans(&n_fake);
    const float *img = n_fake ? qwen4_span_row(fake, n_fake, pos) : NULL;
    if (img) memcpy(R, img, E * sizeof(float));
    else qwen4_ref_row(m, w->token_embd, (uint64_t)token, R);
    for (uint32_t s = 1; s < hc; s++) memcpy(R + (uint64_t)s * E, R, E * sizeof(float));
    ds4_vision_mrope_pos(fake, n_fake, pos, &st->mrope_delta, st->pos3 + (uint64_t)pos * 3u);
    for (uint32_t il = 0; il < n_trunk; il++) {
        qwen4_ref_layer(m, w, il, st, token, pos, R);
        if (streams) memcpy(streams + (uint64_t)il * hc_dim, R, hc_dim * sizeof(float));
    }
    if (R_out) memcpy(R_out, R, hc_dim * sizeof(float));
    if (logits) {
        qwen4_ref_hc_mix(m, R, w->output_hc_norm, w->output_hc_down, w->output_hc_up, NULL, mixed, NULL);
        qwen4_ref_output(m, w, mixed, logits);
    }
    free(mixed);
    free(R);
}

static void qwen4_ref_mtp(const ds4_model *m, const ds4_weights *w, qwen4_ref_state *st,
                          const float *R_pre, int next_token, uint32_t idx, float *logits, float *R_out) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    float *e = xmalloc(E * sizeof(float));
    float *en = xmalloc(E * sizeof(float));
    float *hn = xmalloc(hc_dim * sizeof(float));
    float *cat = xmalloc(2u * E * sizeof(float));
    float *R = xmalloc(hc_dim * sizeof(float));
    float *ep = xmalloc(E * sizeof(float));
    float mixed[DS4_MAX_EMBD], blk[DS4_MAX_EMBD], inj[DS4_MAX_HC];

    qwen4_ref_row(m, w->token_embd, (uint64_t)next_token, e);
    qwen4_ref_rms(en, e, qwen4_ref_f32(m, l->nextn_enorm), E, DS4_RMS_EPS);
    qwen4_ref_rms(hn, R_pre, qwen4_ref_f32(m, l->nextn_hnorm), hc_dim, DS4_RMS_EPS);
    memcpy(cat, en, E * sizeof(float));
    memset(cat + E, 0, E * sizeof(float));
    qwen4_ref_matvec(m, l->nextn_eh_proj, cat, ep);
    memset(cat, 0, E * sizeof(float));
    for (uint32_t s = 0; s < hc; s++) {
        memcpy(cat + E, hn + (uint64_t)s * E, E * sizeof(float));
        qwen4_ref_matvec(m, l->nextn_eh_proj, cat, R + (uint64_t)s * E);
        for (uint32_t d = 0; d < E; d++) R[(uint64_t)s * E + d] += ep[d];
    }

    {
        size_t n_fake = 0;
        const ds4_vision_span *fake = qwen4_fake_spans(&n_fake);
        ds4_vision_mrope_pos(fake, n_fake, idx, &st->mrope_delta, st->pos3 + (uint64_t)idx * 3u);
    }
    qwen4_ref_hc_mix(m, R, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, mixed, inj);
    qwen4_ref_attention(m, l, il, st, mixed, idx, blk);
    qwen4_ref_hc_combine(R, blk, inj);
    qwen4_ref_hc_mix(m, R, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject, mixed, inj);
    qwen4_ref_moe(m, l, mixed, blk);
    qwen4_ref_hc_combine(R, blk, inj);
    if (R_out) memcpy(R_out, R, hc_dim * sizeof(float));
    if (logits) {
        qwen4_ref_hc_mix(m, R, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL, mixed, NULL);
        qwen4_ref_output(m, w, mixed, logits);
    }
    free(ep); free(R); free(cat); free(hn); free(en); free(e);
}

static uint32_t qwen4_parse_token_list(const char *p, int *seq, uint32_t max) {
    uint32_t n = 0;
    while (*p && n < max) {
        seq[n++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }
    return n;
}

static void qwen4_dump_f32(const char *path, const float *v, uint64_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(v, sizeof(float), n, f);
    fclose(f);
}

static int qwen4_first_token_test(const ds4_model *model, const ds4_vocab *vocab,
                                  const ds4_weights *weights, const ds4_tokens *prompt, bool metal) {
    const char *ft_list = getenv("DS4_QWEN4_FT_LIST");
    if (ft_list && ft_list[0]) {
#ifdef DS4_HAS_QWEN4_GPU
        if (!metal || !getenv("DS4_QWEN4_GPU")) {
            fprintf(stderr, "ds4: DS4_QWEN4_FT_LIST needs a GPU backend with DS4_QWEN4_GPU set\n");
            return 1;
        }
        FILE *lf = fopen(ft_list, "r");
        if (!lf) {
            fprintf(stderr, "ds4: cannot open DS4_QWEN4_FT_LIST %s\n", ft_list);
            return 1;
        }
        ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
        if (!qwen4_graph_alloc(g, weights, 8192u, 128u, false, false, NULL, NULL, NULL, 0, 0, ds4_model_normal_layer_count() - 1u)) {
            free(g);
            fclose(lf);
            return 1;
        }
        ds4_gpu_tensor_free(g->logits);
        g->n_logit_rows = g->cap_tokens;
        g->logits = qwen4_graph_alloc_f32((uint64_t)g->n_logit_rows * DS4_N_VOCAB);
        if (!g->logits) {
            qwen4_graph_free(g); free(g); fclose(lf);
            return 1;
        }
        char *line = xmalloc(65536);
        int *lseq = xmalloc(4096 * sizeof(int));
        float *out = xmalloc((size_t)4096 * DS4_N_VOCAB * sizeof(float));
        while (fgets(line, 65536, lf)) {
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            char *out_path = tab + 1;
            out_path[strcspn(out_path, "\r\n")] = '\0';
            qwen4_graph_reset(g);
            char *bar = strchr(line, '|');
            if (bar) *bar = '\0';
            uint32_t p_len = qwen4_parse_token_list(line, lseq, 4096);
            uint32_t ln = p_len;
            if (bar) {
                ln = qwen4_parse_token_list(bar + 1, lseq + p_len, 4096 - p_len);
            }
            if (p_len == 0 || ln == 0) continue;
            bool fok = true;
            for (uint32_t p = 0; p < p_len && fok;) {
                const uint32_t n = p_len - p < g->cap_tokens ? p_len - p : g->cap_tokens;
                float *dst = bar ? (p + n == p_len ? out : NULL) :
                                   out + (uint64_t)p * DS4_N_VOCAB;
                fok = qwen4_graph_forward_tokens(g, model, weights, lseq + p, n,
                                                  dst, bar == NULL);
                if (!fok) fprintf(stderr, "ds4: FT_LIST chunk %u+%u failed (pos=%u cap=%u rows=%u)\n",
                                   p, n, g->pos, g->cap_tokens, g->n_logit_rows);
                p += n;
            }
            for (uint32_t t = 0; bar && t + 1u < ln && fok; t++) {
                fok = qwen4_graph_forward_tokens(g, model, weights, lseq + p_len + t, 1u,
                                                 out + (uint64_t)(t + 1u) * DS4_N_VOCAB, false);
            }
            if (!fok) {
                fprintf(stderr, "ds4: FT_LIST forward failed (%u tokens)\n", ln);
                free(out); free(lseq); free(line);
                qwen4_graph_free(g); free(g); fclose(lf);
                return 1;
            }
            FILE *of = fopen(out_path, "wb");
            if (!of || fwrite(out, sizeof(float), (size_t)ln * DS4_N_VOCAB, of) != (size_t)ln * DS4_N_VOCAB) {
                fprintf(stderr, "ds4: FT_LIST write failed: %s\n", out_path);
                if (of) fclose(of);
                free(out); free(lseq); free(line);
                qwen4_graph_free(g); free(g); fclose(lf);
                return 1;
            }
            fclose(of);
            printf("ft_list %u tokens -> %s\n", ln, out_path);
            fflush(stdout);
        }
        free(out); free(lseq); free(line);
        qwen4_graph_free(g); free(g); fclose(lf);
        return 0;
#else
        (void)model; (void)vocab; (void)weights; (void)prompt; (void)metal;
        fprintf(stderr, "ds4: DS4_QWEN4_FT_LIST needs GPU support\n");
        return 1;
#endif
    }
    int *seq = xmalloc(4096 * sizeof(int));
    uint32_t n_seq = 0;
    const char *seq_env = getenv("DS4_QWEN4_FT_TOKENS");
    if (seq_env && seq_env[0]) {
        n_seq = qwen4_parse_token_list(seq_env, seq, 4096);
    } else {
        for (int i = 0; i < prompt->len && n_seq < 4096; i++) seq[n_seq++] = prompt->v[i];
    }
    if (n_seq == 0) {
        free(seq);
        return 1;
    }
    const uint32_t V = DS4_N_VOCAB, hc_dim = DS4_N_EMBD * DS4_N_HC;
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    const char *hidden_out = getenv("DS4_QWEN4_FT_HIDDEN");
    float *logits = xmalloc((uint64_t)n_seq * V * sizeof(float));
    float *streams = xmalloc((uint64_t)n_seq * hc_dim * sizeof(float));
    float *layer_streams = hidden_out && hidden_out[0] ?
        xmalloc((uint64_t)n_seq * n_trunk * hc_dim * sizeof(float)) : NULL;

    const bool gpu_only = metal && getenv("DS4_QWEN4_GPU") && getenv("DS4_QWEN4_GPU_ONLY");
    memset(logits, 0, (uint64_t)n_seq * V * sizeof(float));
    qwen4_ref_state st;
    qwen4_ref_state_init(&st, n_seq);
    for (uint32_t t = 0; t < n_seq && !gpu_only; t++) {
        qwen4_ref_forward_token(model, weights, &st, seq[t], t,
                                logits + (uint64_t)t * V,
                                streams + (uint64_t)t * hc_dim,
                                layer_streams ? layer_streams + (uint64_t)t * n_trunk * hc_dim : NULL);
    }
    qwen4_ref_state_free(&st);

    const char *mtp_out = getenv("DS4_QWEN4_MTP_OUT");
    float *draft = NULL;
    if (mtp_out && mtp_out[0] && DS4_N_NEXTN_PREDICT != 0 && n_seq > 1) {
        draft = xcalloc((uint64_t)(n_seq - 1u) * V, sizeof(float));
        qwen4_ref_state mst;
        qwen4_ref_state_init(&mst, n_seq);
        for (uint32_t i = 0; i + 1u < n_seq && !gpu_only; i++) {
            qwen4_ref_mtp(model, weights, &mst, streams + (uint64_t)i * hc_dim, seq[i + 1u], i,
                          draft + (uint64_t)i * V, NULL);
        }
        qwen4_ref_state_free(&mst);
    }

#ifdef DS4_HAS_QWEN4_GPU
    if (metal && getenv("DS4_QWEN4_GPU")) {
        const char *chunk_env = getenv("DS4_QWEN4_GPU_CHUNK");
        uint32_t chunk = chunk_env ? (uint32_t)atoi(chunk_env) : 1u;
        if (chunk == 0) chunk = 1;
        if (chunk > n_seq) chunk = n_seq;
        const bool batch_check = getenv("DS4_QWEN4_MTP_BATCH_CHECK") != NULL;
        if (batch_check && (!draft || chunk < 2u || n_seq < 3u)) {
            fprintf(stderr, "ds4: MTP batch check needs MTP_OUT, GPU_CHUNK >= 2, and at least 3 tokens\n");
            free(draft); free(layer_streams); free(streams); free(logits); free(seq);
            return 1;
        }
        ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
        if (!qwen4_graph_alloc(g, weights, n_seq + 4u, chunk, draft != NULL, false, NULL, NULL, NULL, 0, 0, ds4_model_normal_layer_count() - 1u)) {
            free(g);
            return 1;
        }
        qwen4_graph_reset(g);
        float *gpu = xmalloc((uint64_t)V * sizeof(float));
        float worst = 0.0f, mtp_worst = 0.0f;
        uint32_t agree = 0, scored = 0, mtp_agree = 0, mtp_scored = 0;
        float batch_worst = 0.0f;
        uint32_t batch_scored = 0;
        for (uint32_t t0 = 0; t0 < n_seq; t0 += chunk) {
            const uint32_t n = t0 + chunk <= n_seq ? chunk : n_seq - t0;
            if (!qwen4_graph_forward_tokens(g, model, weights, seq + t0, n, gpu, false)) {
                fprintf(stderr, "ds4: Qwen3.8 GPU forward failed at token %u\n", t0);
                free(gpu);
                qwen4_graph_free(g);
                free(g);
                return 1;
            }
            const uint32_t t = t0 + n - 1u;
            float *cpu = logits + (uint64_t)t * V;
            float max_err = 0.0f;
            uint32_t cb = 0, gb = 0;
            for (uint32_t i = 0; i < V; i++) {
                const float d = fabsf(gpu[i] - cpu[i]);
                if (d > max_err) max_err = d;
                if (cpu[i] > cpu[cb]) cb = i;
                if (gpu[i] > gpu[gb]) gb = i;
            }
            if (cb == gb) agree++;
            scored++;
            if (max_err > worst) worst = max_err;
            printf("  pos %3u: max|gpu-cpu|=%g top1 cpu=%u gpu=%u%s\n", t, (double)max_err, cb, gb,
                   cb == gb ? "" : "  <-- MISMATCH");
            memcpy(cpu, gpu, (uint64_t)V * sizeof(float));
            for (uint32_t j = 0; draft && j < n && t0 + j + 1u < n_seq; j++) {
                const uint32_t idx = t0 + j;
                int dtok = -1;
                if (!qwen4_graph_mtp_step(g, model, weights, j, seq[idx + 1u], idx, true, gpu, &dtok)) {
                    fprintf(stderr, "ds4: Qwen3.8 GPU MTP step failed at %u\n", idx);
                    free(gpu);
                    qwen4_graph_free(g);
                    free(g);
                    return 1;
                }
                float *cpu_d = draft + (uint64_t)idx * V;
                float md = 0.0f;
                uint32_t cd = 0;
                for (uint32_t i = 0; i < V; i++) {
                    const float dd = fabsf(gpu[i] - cpu_d[i]);
                    if (dd > md) md = dd;
                    if (cpu_d[i] > cpu_d[cd]) cd = i;
                }
                if ((int)cd == dtok) mtp_agree++;
                mtp_scored++;
                if (md > mtp_worst) mtp_worst = md;
                printf("  mtp %3u: max|gpu-cpu|=%g top1 cpu=%u gpu=%d%s\n", idx, (double)md, cd, dtok,
                       (int)cd == dtok ? "" : "  <-- MISMATCH");
                memcpy(cpu_d, gpu, (uint64_t)V * sizeof(float));
                if (batch_check && (j & 1u)) {
                    const int next_tokens[2] = {seq[idx], seq[idx + 1u]};
                    int paired = -1;
                    bool bok = qwen4_graph_mtp_steps(g, model, weights, j - 1u, next_tokens,
                                                     2u, idx - 1u, true, gpu, &paired);
                    float err_max = 0.0f;
                    if (bok) for (uint32_t i = 0; i < V; i++) {
                        const float err_abs = fabsf(gpu[i] - cpu_d[i]);
                        if (!isfinite(gpu[i]) || !isfinite(cpu_d[i]) ||
                            err_abs > 2e-3f + 1e-4f * fabsf(cpu_d[i])) bok = false;
                        if (err_abs > err_max) err_max = err_abs;
                    }
                    if (err_max > batch_worst) batch_worst = err_max;
                    batch_scored++;
                    if (!bok || paired != dtok) {
                        fprintf(stderr, "ds4: MTP batch check failed at %u: max|diff|=%g top1 %d/%d\n",
                                idx, (double)err_max, dtok, paired);
                        free(gpu); qwen4_graph_free(g); free(g);
                        free(draft); free(layer_streams); free(streams); free(logits); free(seq);
                        return 1;
                    }
                }
            }
        }
        printf("Qwen3.8 GPU-vs-CPU: %u tokens (chunk %u), worst max|diff|=%g, top1 agree %u/%u\n",
               n_seq, chunk, (double)worst, agree, scored);
        if (draft) {
            printf("Qwen3.8 GPU-vs-CPU MTP: worst max|diff|=%g, top1 agree %u/%u\n",
                   (double)mtp_worst, mtp_agree, mtp_scored);
        }
        if (batch_check) {
            printf("Qwen3.8 MTP batch check: %u pairs passed, worst max|diff|=%g\n",
                   batch_scored, (double)batch_worst);
        }
        free(gpu);
        qwen4_graph_free(g);
        free(g);
    }
#else
    (void)metal;
#endif

    const char *out_env = getenv("DS4_QWEN4_FT_OUT");
    if (out_env && out_env[0]) qwen4_dump_f32(out_env, logits, (uint64_t)n_seq * V);
    if (layer_streams) qwen4_dump_f32(hidden_out, layer_streams, (uint64_t)n_seq * n_trunk * hc_dim);

    if (draft) {
        qwen4_dump_f32(mtp_out, draft, (uint64_t)(n_seq - 1u) * V);
        free(draft);
    }

    const float *last = logits + (uint64_t)(n_seq - 1u) * V;
    print_vec_stats("last-position logits", last, V);
    int best[8];
    for (int i = 0; i < 8; i++) best[i] = -1;
    for (uint32_t i = 0; i < V; i++) {
        for (int j = 0; j < 8; j++) {
            if (best[j] < 0 || last[i] > last[best[j]]) {
                for (int k = 7; k > j; k--) best[k] = best[k - 1];
                best[j] = (int)i;
                break;
            }
        }
    }
    printf("top logits after Qwen3.8 CPU pass over %u tokens:\n", n_seq);
    for (int i = 0; i < 8; i++) {
        const int id = best[i];
        if (id >= 0 && id < vocab->n_vocab) {
            printf("  %6d  %9.4f  %.*s\n", id, last[id], (int)vocab->token[id].len, vocab->token[id].ptr);
        } else {
            printf("  %6d  %9.4f\n", id, id >= 0 ? last[id] : 0.0f);
        }
    }
    free(layer_streams);
    free(streams);
    free(logits);
    free(seq);
    return 0;
}

static void qwen4_family_placement_caches(const ds4_engine *e, size_t *out) {
    out[0] = out[0] > SIZE_MAX - e->vision_model.size ?
        SIZE_MAX : out[0] + e->vision_model.size;
}

const char *ds4_qwen4_reasoning_effort_text(ds4_think_mode mode) {
    switch (mode) {
    case DS4_THINK_HIGH:
    case DS4_THINK_MAX:  return DS4_QWEN4_REASONING_XHIGH;
    case DS4_THINK_LOW:  return DS4_QWEN4_REASONING_LOW;
    case DS4_THINK_MEDIUM: return NULL;
    case DS4_THINK_NONE: return NULL;
    }
    return NULL;
}

static void qwen4_vision_turn_open(const ds4_vocab *vocab, bool tool, token_vec *out) {
    qwen4_chat_open(vocab, "user", out);
    if (tool) bpe_tokenize_text(vocab, "<tool_response>\n", out);
}

static void qwen4_vision_turn_close(const ds4_vocab *vocab, bool tool, token_vec *out) {
    if (tool) bpe_tokenize_text(vocab, "\n</tool_response>", out);
    qwen4_chat_close(vocab, out);
}

int ds4_qwen4_vision_dump(const char *vision_path, const char *image_path, const char *out_path,
                          uint32_t min_image_tokens, uint32_t max_image_tokens) {
#ifndef DS4_HAS_QWEN4_GPU
    (void)vision_path; (void)image_path; (void)out_path; (void)min_image_tokens; (void)max_image_tokens;
    fprintf(stderr, "ds4: this build does not include a GPU vision backend\n");
    return 0;
#else
    ds4_model vm;
    ds4_qwen4_vision_weights w;
    model_open(&vm, vision_path, true, false);
    qwen4_vision_weights_bind(&w, &vm);
    ds4_image image = {0};
    char err[256] = {0};
    if (!ds4_image_decode_file(&image, image_path, err, sizeof(err))) {
        fprintf(stderr, "ds4: %s\n", err);
        return 0;
    }
    int ok = ds4_gpu_init() && ds4_gpu_set_model_map_range(vm.map, vm.size, vm.tensor_data_pos,
                                                          vm.size - vm.tensor_data_pos, vm.max_tensor_bytes);
    float *emb = NULL;
    ds4_image_patches patches = {0};
    if (ok) ok = qwen4_vision_encode_image(&vm, &w, &image, min_image_tokens, max_image_tokens, &emb, &patches,
                                           err, sizeof(err));
    if (!ok) fprintf(stderr, "ds4: %s\n", err);
    FILE *fp = ok ? fopen(out_path, "wb") : NULL;
    if (fp) {
        const uint32_t hdr[4] = { patches.image_token_count, w.n_out, patches.grid_height / 2u, patches.grid_width / 2u };
        ok = fwrite(hdr, sizeof(hdr), 1, fp) == 1 &&
             fwrite(emb, sizeof(float), (size_t)patches.image_token_count * w.n_out, fp) ==
                 (size_t)patches.image_token_count * w.n_out;
        fclose(fp);
    } else if (ok) {
        ok = 0;
    }
    free(emb);
    ds4_image_patches_free(&patches);
    ds4_image_free(&image);
    return ok;
#endif
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_residual_hash(ds4_session *s, uint64_t *hash) {
    const uint64_t hc_bytes = (uint64_t)DS4_N_EMBD * DS4_N_HC * sizeof(float);
    return s->qwen4_graph_ready &&
        ds4_session_tp_hash_tensor(s->qwen4_graph.R, 0, hc_bytes, hash);
}
#endif
#endif
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
static int qwen4_family_device_logits(ds4_session *s, float *row) {
    if (!s->qwen4_device_logits_valid) return 0;
    return qwen4_graph_read_saved_logit_row(&s->qwen4_graph, s->qwen4_device_logits_row,
                                            row) ? 1 : -1;
}
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static uint64_t qwen4_family_gpu_table_bytes(const ds4_engine *e);

static void qwen4_ngram_gpu_table_prewarm(const ds4_engine *e) {
    if (!e || e->backend != DS4_BACKEND_METAL || e->gpu_table_refused) return;
    if (qwen4_family_gpu_table_bytes(e) == 0u) return;
    (void)qwen4_ngram_gpu_table(e);
}

static int qwen4_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    g_qwen4_ssd_streaming = e->ssd_streaming;
    g_qwen4_ssd_prefill_headroom_bytes = e->ssd_streaming_prefill_headroom_bytes;
    if (e->backend != DS4_BACKEND_METAL && e->backend != DS4_BACKEND_CUDA) {
        fprintf(stderr, "ds4: Qwen3.8 sessions require Metal\n");
        free(s);
        return 1;
    }
    const uint32_t normal_layers = ds4_model_normal_layer_count();
    uint32_t layer_start = 0, layer_end = 0;
    char why[160];
    if (!ds4_engine_layer_slice(e, normal_layers, &layer_start, &layer_end, why, sizeof(why))) {
        fprintf(stderr, "ds4: %s\n", why);
        free(s);
        return 1;
    }
    const bool distributed_slice = e->distributed.role != DS4_DISTRIBUTED_NONE;
    const bool helper_slice = !distributed_slice && layer_end + 1u < normal_layers;
    const uint32_t cap_tokens = e->prefill_chunk && e->prefill_chunk < (uint32_t)ctx_size ?
        e->prefill_chunk : qwen4_prefill_chunk_tokens((uint32_t)ctx_size);
    const uint32_t block_cap = (uint32_t)ctx_size / 4u + 1u;
    const bool share = qwen4_engine_shares_workspace(e);
    const bool head_slice = distributed_slice && e->distributed.layers.has_output;
    const bool mtp = e->glm_mtp && (!distributed_slice || head_slice) && !helper_slice;
    const bool verify_snaps = e->glm_mtp && (e->tp.active ? e->tp.rank > 0 : (distributed_slice && !head_slice));
    qwen4_ngram_gpu_table_prewarm(e);
    const bool arena_fits = e->qwen4_shared_workspace &&
        e->qwen4_shared_workspace->cap_tokens >= cap_tokens &&
        e->qwen4_shared_workspace->n_block_cap >= block_cap;
    if (share && e->qwen4_shared_workspace && !arena_fits &&
        e->qwen4_arena_users == 0) {
        qwen4_graph_free(e->qwen4_shared_workspace);
        free(e->qwen4_shared_workspace);
        e->qwen4_shared_workspace = NULL;
    }
    const ds4_qwen4_gpu_graph *shared =
        share && arena_fits ? e->qwen4_shared_workspace : NULL;
    s->qwen4_slot = -1;
    if (share && !distributed_slice && !helper_slice && !mtp && !e->tp.active &&
        getenv("DS4_QWEN4_NO_STATE_POOL") == NULL &&
        qwen4_state_pool_ensure(e, (uint32_t)(e->placement_session_count_hint > 0
                                              ? e->placement_session_count_hint : 0))) {
        s->qwen4_slot = qwen4_state_pool_take(e);
    }
    if (!qwen4_graph_alloc(&s->qwen4_graph, &e->weights, (uint32_t)ctx_size, cap_tokens,
                           mtp, verify_snaps, shared,
                           s->qwen4_slot >= 0 ? e->qwen4_lin_state_pool : NULL,
                           s->qwen4_slot >= 0 ? e->qwen4_lin_hist_pool : NULL,
                           s->qwen4_slot >= 0 ? (uint32_t)s->qwen4_slot : 0u,
                           layer_start, layer_end)) {
        if (s->qwen4_slot >= 0) e->qwen4_pool_used &= ~(UINT64_C(1) << s->qwen4_slot);
        free(s);
        return 1;
    }
    if (share && !e->qwen4_shared_workspace) {
        e->qwen4_shared_workspace = xcalloc(1, sizeof(*e->qwen4_shared_workspace));
        const uint64_t arena = qwen4_graph_scratch_bytes(&s->qwen4_graph);
        qwen4_graph_transfer_scratch(e->qwen4_shared_workspace, &s->qwen4_graph);
        e->qwen4_shared_workspace->draft_engine = e;
        fprintf(stderr,
                "ds4: shared Qwen3.8 session transients: cap=%u, %.2f GiB once; "
                "each further session costs its caches only\n",
                cap_tokens, (double)arena / (1024.0 * 1024.0 * 1024.0));
    }
    qwen4_graph_reset(&s->qwen4_graph);
    s->qwen4_graph.draft_engine = e;
    if (!qwen4_graph_load_steering(&s->qwen4_graph,
                                   e->directional_steering_file,
                                   e->directional_steering_attn_scale,
                                   e->directional_steering_ffn_scale)) {
        if (s->qwen4_slot >= 0) e->qwen4_pool_used &= ~(UINT64_C(1) << s->qwen4_slot);
        qwen4_graph_free(&s->qwen4_graph);
        free(s);
        return 1;
    }
    if (!qwen4_graph_tp_bind(&s->qwen4_graph, e)) {
        fprintf(stderr, "ds4: Qwen3.8 session could not join the tensor-parallel world\n");
        if (s->qwen4_slot >= 0) e->qwen4_pool_used &= ~(UINT64_C(1) << s->qwen4_slot);
        qwen4_graph_free(&s->qwen4_graph);
        free(s);
        return 1;
    }
    if (e->tp.active && e->qwen4_shared_workspace && !e->qwen4_shared_workspace->tp_world &&
        !qwen4_graph_tp_bind(e->qwen4_shared_workspace, e)) {
        fprintf(stderr, "ds4: the shared Qwen3.8 session workspace could not join the tensor-parallel world\n");
        if (s->qwen4_slot >= 0) e->qwen4_pool_used &= ~(UINT64_C(1) << s->qwen4_slot);
        qwen4_graph_free(&s->qwen4_graph);
        free(s);
        return 1;
    }
    s->qwen4_graph_ready = true;
    if (!s->qwen4_graph.owns_scratch) e->qwen4_arena_users++;
    s->prefill_cap = distributed_slice ? cap_tokens : (uint32_t)ctx_size;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->logits[0]));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(s->sample_probs[0]));
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static bool qwen4_round_log_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_ROUND_LOG"); on = e && strcmp(e, "1") == 0; }
    return on != 0;
}

static void qwen4_cycle_split_print(const ds4_session *s) {
    for (int r = 1; r >= 0; r--) {
        const ds4_qwen4_cycle_split *sp = &s->qwen4_cycle_split[r];
        if (!sp->cycles) continue;
        const double n = (double)sp->cycles;
        fprintf(stderr, "ds4: Qwen3.8 cycles %s: %" PRIu64 ", a cycle %.3f ms: GPU busy %.3f ms, GPU idle "
                "%.3f ms in %.2f gaps between command buffers, %.2f blocking host waits (%.3f ms to wake), "
                "%.2f commits\n",
                r ? "as GPU rounds" : "as before", sp->cycles, sp->wall_ms / n, sp->busy_ms / n,
                sp->idle_ms / n, (double)sp->gaps / n, (double)sp->waits / n, sp->wake_ms / n,
                (double)sp->commits / n);
    }
}

static void qwen4_family_draft_counts(const ds4_session *s, uint64_t *cycles, uint64_t *proposed) {
    *cycles = s->qwen4_spec_cycles;
    (void)proposed;
    if (qwen4_round_log_on()) qwen4_cycle_split_print(s);
}

static pthread_mutex_t g_qwen4_held_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_session *g_qwen4_held_owner;

static void qwen4_held_claim_owner(ds4_session *s, bool release_match) {
    pthread_mutex_lock(&g_qwen4_held_mu);
    if (release_match) {
        if (g_qwen4_held_owner == s) g_qwen4_held_owner = NULL;
    } else {
        if (g_qwen4_held_owner && g_qwen4_held_owner != s) {
            ds4_spec_held_drop(&g_qwen4_held_owner->spec_held);
        }
        g_qwen4_held_owner = s;
    }
    pthread_mutex_unlock(&g_qwen4_held_mu);
}

static void qwen4_family_release(ds4_session *s) {
    if (s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU) (void)ds4_gpu_wait_committed();
        if (s->engine && s->engine->glm_mtp_timing && s->qwen4_spec_cycles) {
            fprintf(stderr, "ds4: Qwen3.8 mtp: %" PRIu64 " verify cycles, %" PRIu64 " drafts accepted (%.1f%%)\n",
                    s->qwen4_spec_cycles, s->qwen4_spec_accepted,
                    100.0 * (double)s->qwen4_spec_accepted / (double)s->qwen4_spec_cycles);
            qwen4_cycle_split_print(s);
            fprintf(stderr,
                    "ds4: Qwen3.8 depth: T2=%" PRIu64 " T3=%" PRIu64 " T4=%" PRIu64
                    " second accepted=%" PRIu64 "/%" PRIu64
                    " (%.1f%%) T4 second=%" PRIu64 "/%" PRIu64
                    " third=%" PRIu64 "/%" PRIu64
                    " engage=%" PRIu64 " disengage=%" PRIu64 "\n",
                    s->qwen4_depth2_cycles, s->qwen4_depth3_cycles, s->qwen4_depth4_cycles,
                    s->qwen4_depth3_accept2, s->qwen4_depth3_cycles,
                    s->qwen4_depth3_cycles ?
                        100.0 * (double)s->qwen4_depth3_accept2 /
                            (double)s->qwen4_depth3_cycles : 0.0,
                    s->qwen4_depth4_accept2, s->qwen4_depth4_cycles,
                    s->qwen4_depth4_accept3, s->qwen4_depth4_cycles,
                    s->qwen4_depth3_engages, s->qwen4_depth3_disengages);
            ds4_spec_window_print(&s->spec_window, "Qwen3.8");
            if (s->qwen4_copy_cycles) {
                fprintf(stderr,
                        "ds4: Qwen3.8 context copy: cycles=%" PRIu64
                        " accepted=%" PRIu64 "/%" PRIu64
                        " (%.1f%%) full=%" PRIu64 "\n",
                        s->qwen4_copy_cycles, s->qwen4_copy_accepted,
                        s->qwen4_copy_proposed,
                        s->qwen4_copy_proposed ?
                            100.0 * (double)s->qwen4_copy_accepted /
                                (double)s->qwen4_copy_proposed : 0.0,
                        s->qwen4_copy_full);
            }
            for (uint32_t T = 2u; T <= 4u; T++) {
                const uint64_t layers = s->qwen4_graph.route_profile_layers[T];
                const uint64_t choices = s->qwen4_graph.route_profile_choices[T];
                const uint64_t unique = s->qwen4_graph.route_profile_unique[T];
                if (!layers || !choices) continue;
                fprintf(stderr,
                        "ds4: Qwen3.8 routes T=%u: layers=%" PRIu64
                        " choices=%" PRIu64 " unique=%" PRIu64
                        " reusable=%" PRIu64 " (%.2f%%) pair-overlap/layer=%.2f\n",
                        T, layers, choices, unique, choices - unique,
                        100.0 * (double)(choices - unique) / (double)choices,
                        (double)s->qwen4_graph.route_profile_pair_overlap[T] /
                            (double)layers);
            }
            if (s->qwen4_spec_gpu_select_cycles) {
                const uint64_t read_rows =
                    s->qwen4_spec_gpu_select_cycles -
                    s->qwen4_device_logits_deferred +
                    s->qwen4_device_logits_materialized;
                const uint64_t avoided_rows =
                    s->qwen4_spec_gpu_select_rows - read_rows;
                fprintf(stderr,
                        "ds4: Qwen3.8 Metal target select: %" PRIu64
                        " cycles, %" PRIu64 "/%" PRIu64
                        " logit rows read (avoided %" PRIu64 ", %.2f MiB)\n",
                        s->qwen4_spec_gpu_select_cycles, read_rows,
                        s->qwen4_spec_gpu_select_rows, avoided_rows,
                        (double)avoided_rows * DS4_N_VOCAB * sizeof(float) /
                            (1024.0 * 1024.0));
                fprintf(stderr,
                        "ds4: Qwen3.8 Metal live logits: %" PRIu64
                        " deferred, %" PRIu64 " later materialized\n",
                        s->qwen4_device_logits_deferred,
                        s->qwen4_device_logits_materialized);
                if (s->qwen4_compact_samples) {
                    fprintf(stderr,
                            "ds4: Qwen3.8 Metal compact sampling: %" PRIu64
                            " selections, %.1f candidates/selection\n",
                            s->qwen4_compact_samples,
                            (double)s->qwen4_compact_candidates /
                                (double)s->qwen4_compact_samples);
                }
            }
        }
        ds4_spec_held_print(&s->spec_held, "Qwen3.8");
        free(s->qwen4_verify_logits);
        qwen4_held_claim_owner(s, true);
        ds4_spec_held_free(&s->spec_held);
        if (s->engine && s->engine->qwen4_shared_workspace) {
            qwen4_arena_remove_wide_logit_owner(s->engine->qwen4_shared_workspace, s);
        }
        if (s->qwen4_slot >= 0 && s->engine) {
            s->engine->qwen4_pool_used &= ~(UINT64_C(1) << s->qwen4_slot);
        }
        if (s->qwen4_graph_ready && !s->qwen4_graph.owns_scratch && s->engine) s->engine->qwen4_arena_users--;
        qwen4_graph_free(&s->qwen4_graph);
}

static bool qwen4_family_steering_loaded(ds4_session *s) {
    if (s->qwen4_graph_ready) return s->qwen4_graph.steer_dirs != NULL;
    return v4_family_steering_loaded(s);
}

static void qwen4_family_set_steering_ffn(ds4_session *s, float scale) {
    if (s->qwen4_graph_ready) {
        s->qwen4_graph.steer_ffn_scale = scale;
        s->glm_mtp_have = 0;
        s->spec_window.n = 0;
    } else {
        v4_family_set_steering_ffn(s, scale);
    }
}
#endif
static int qwen4_family_stage_reset(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    struct qwen4_slice_ahead *ahead = s->qwen4_graph.slice_ahead;
    if (ahead) {
        ds4_rows_ahead_pair_join(&ahead->pair);
        ahead->pair.live[0] = ahead->pair.live[1] = false;
    }
#endif
    qwen4_graph_reset(&s->qwen4_graph);
    qwen4_spec_reset_depth_state(s);
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    s->qwen4_rewound = false;
    return 0;
}
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_session_replay_if_stale(ds4_session *s, char *err, size_t errlen) {
    if (!s->qwen4_graph_ready || s->qwen4_graph.pos == (uint32_t)s->checkpoint.len) return 0;
    if (s->checkpoint_image_count) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 image rewind requires multimodal sync");
        s->checkpoint_valid = false;
        return -1;
    }
    token_vec kept = {0};
    for (int i = 0; i < s->checkpoint.len; i++) token_vec_push(&kept, s->checkpoint.v[i]);
    s->checkpoint_valid = false;
    const int rc = kept.len ? ds4_session_sync(s, &kept, err, errlen) : 0;
    if (!kept.len) {
        qwen4_graph_reset(&s->qwen4_graph);
        qwen4_spec_reset_depth_state(s);
    }
    token_vec_free(&kept);
    return rc;
}

static bool qwen4_spec_trace(void) {
    static int v = -1;
    if (v < 0) v = getenv("DS4_QWEN4_SPEC_TRACE") != NULL;
    return v != 0;
}

static bool qwen4_spec_force_accept(void) {
    return getenv("DS4_QWEN4_SPEC_FORCE_ACCEPT") != NULL;
}

static void qwen4_session_extend_drafts(ds4_session *s, int depth, int draft, uint32_t idx) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    if (depth < 3 || idx >= g->ctx_cap) return;
    int draft2 = -1;
    if (!qwen4_graph_mtp_chain_step(g, m, w, draft, idx, &draft2)) return;
    s->glm_mtp_draft2 = draft2;
    s->glm_mtp_have2 = true;
    if (depth < 4 || idx + 1u >= g->ctx_cap) return;
    int draft3 = -1;
    if (!qwen4_graph_mtp_chain_step(g, m, w, draft2, idx + 1u, &draft3)) return;
    s->glm_mtp_draft3 = draft3;
    s->glm_mtp_have3 = true;
}

static uint32_t qwen4_spec_env_u32(const char *name, uint32_t fallback,
                                   uint32_t lo, uint32_t hi) {
    const char *env = getenv(name);
    if (!env || !env[0]) return fallback;
    char *end = NULL;
    const unsigned long v = strtoul(env, &end, 10);
    if (end == env || *end != '\0' || v < lo || v > hi) return fallback;
    return (uint32_t)v;
}

static int qwen4_spec_depth(ds4_session *s) {
    const char *env = getenv("DS4_QWEN4_MTP_DEPTH");
    const int v = env && env[0] ? atoi(env) : 0;
    if (v == 2 || v == 3 || v == 4) return v;
    const uint32_t window = s->qwen4_depth_window & 255u;
    uint32_t bits = 0;
    for (uint32_t i = 0; i < 8u; i++) bits += (window >> i) & 1u;
    if (getenv("DS4_QWEN4_MTP_LEGACY_POLICY") != NULL) {
        if (!s->qwen4_depth3_engaged) {
            if (bits >= 8u && s->qwen4_depth_cycles >= 8u &&
                s->qwen4_legacy_reject2_streak == 0u) {
                s->qwen4_depth3_engaged = true;
                s->qwen4_depth3_engages++;
            }
        } else if (bits < 6u || s->qwen4_legacy_reject2_streak >= 2u) {
            s->qwen4_depth3_engaged = false;
            s->qwen4_depth3_disengages++;
        }
        return s->qwen4_depth3_engaged ? 3 : 2;
    }
    const uint32_t engage_accepts = qwen4_spec_env_u32(
        "DS4_QWEN4_MTP_ENGAGE_ACCEPTS", 5u, 1u, 8u);
    const uint32_t keep_accepts = qwen4_spec_env_u32(
        "DS4_QWEN4_MTP_KEEP_ACCEPTS", 4u, 0u, 8u);
    const uint32_t keep_second = qwen4_spec_env_u32(
        "DS4_QWEN4_MTP_KEEP_SECOND", 3u, 0u, 8u);
    const uint32_t cooldown = qwen4_spec_env_u32(
        "DS4_QWEN4_MTP_COOLDOWN", 2u, 0u, 64u);
    const uint32_t engage4_second = qwen4_spec_env_u32(
        "DS4_QWEN4_MTP_ENGAGE4_SECOND", 5u, 1u, 8u);
    uint32_t second_bits = 0u;
    for (uint32_t i = 0; i < s->qwen4_second_samples; i++)
        second_bits += (s->qwen4_second_window >> i) & 1u;
    if (s->qwen4_depth3_engaged &&
        (bits < keep_accepts ||
         (s->qwen4_second_samples >= 8u && second_bits < keep_second))) {
        s->qwen4_depth3_engaged = false;
        s->qwen4_depth_cooldown = cooldown;
        s->qwen4_second_window = 0u;
        s->qwen4_second_samples = 0u;
        s->qwen4_depth3_disengages++;
    }
    if (!s->qwen4_depth3_engaged) {
        if (s->qwen4_depth_cooldown) {
            s->qwen4_depth_cooldown--;
        } else if (bits >= engage_accepts && s->qwen4_depth_cycles >= 4u) {
            s->qwen4_depth3_engaged = true;
            s->qwen4_second_window = 0u;
            s->qwen4_second_samples = 0u;
            s->qwen4_depth3_engages++;
        }
    }
    if (!s->qwen4_depth3_engaged) return 2;
    if (getenv("DS4_QWEN4_NO_DEPTH4") == NULL &&
        s->qwen4_second_samples >= 6u && second_bits >= engage4_second) {
        return 4;
    }
    return 3;
}

static void qwen4_spec_note_first_draft(ds4_session *s, bool accepted_first) {
    s->qwen4_depth_window = (s->qwen4_depth_window << 1u) | (accepted_first ? 1u : 0u);
    s->qwen4_depth_cycles++;
    if (accepted_first) s->qwen4_depth_accepted++;
}

static void qwen4_spec_note_second_draft(ds4_session *s, bool accepted_second) {
    if (accepted_second) s->qwen4_depth3_accept2++;
    s->qwen4_second_window = (s->qwen4_second_window << 1u) | (accepted_second ? 1u : 0u);
    if (s->qwen4_second_samples < 8u) s->qwen4_second_samples++;
}

static bool qwen4_cycle_start_snapshot(const ds4_session *s) {
    const ds4_engine *e = s->engine;
    if (e->tp.active && e->tp.rank != 0) return s->tp_start_snapshot;
    return e->dspark_exact_sampling && !s->spec_greedy_request;
}

static bool qwen4_held_round_on(void) {
    const char *e = getenv("DS4_QWEN4_HELD_ROUND");
    return e != NULL && strcmp(e, "1") == 0;
}

static bool qwen4_held_round_enabled_for(const ds4_engine *e, bool round_next) {
    const char *env = getenv("DS4_QWEN4_HELD_ROUND");
    if (env && env[0]) return strcmp(env, "1") == 0;
    return qwen4_w10_on() && !round_next && (!e || !qwen4_ngram_gpu_table_ready(e));
}

static bool qwen4_held_wanted_for(const ds4_session *s, bool sampled, bool host_verify_rows, bool round_next) {
    const ds4_engine *e = s->engine;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const char *depth = getenv("DS4_QWEN4_MTP_DEPTH");
    const bool allow_depth4 = qwen4_w10_on();
    return qwen4_held_round_enabled_for(e, round_next) && !sampled && !host_verify_rows &&
        e->backend == DS4_BACKEND_METAL &&
        !e->tp.active && !s->distributed && g->tp_world < 2u && g->layer_start == 0u &&
        g->layer_end + 1u == DS4_N_LAYER - DS4_N_NEXTN_PREDICT && !qwen4_cycle_start_snapshot(s) &&
        !g->win_rows && !g->dump_prompt_rows && ds4_spec_window_rows() == 0u &&
        !(g->steer_dirs && (g->steer_attn_scale != 0.0f || g->steer_ffn_scale != 0.0f)) &&
        !metal_graph_debug_hash_mode() && !metal_graph_debug_any() &&
        !getenv("DS4_METAL_ENCODER_TIMELINE") && !getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS") &&
        getenv("DS4_QWEN4_TIMING") == NULL && getenv("DS4_QWEN4_COPY_SPEC") == NULL &&
        getenv("DS4_QWEN4_CPU_SAMPLE_SELECT") == NULL && (allow_depth4 || !(depth && atoi(depth) == 4));
}

static int qwen4_spec_depth_peek(ds4_session *s, bool exact_sampling, int accepted_cap) {
    const bool engaged = s->qwen4_depth3_engaged;
    const uint32_t cooldown = s->qwen4_depth_cooldown;
    const uint32_t second_window = s->qwen4_second_window, second_samples = s->qwen4_second_samples;
    const uint64_t engages = s->qwen4_depth3_engages, disengages = s->qwen4_depth3_disengages;
    const bool no_batch = getenv("DS4_QWEN4_NO_MTP_BATCH") != NULL;
    if (!exact_sampling && accepted_cap >= 4 && !no_batch) (void)qwen4_spec_depth(s);
    const int depth = no_batch ? 2 : qwen4_spec_depth(s);
    s->qwen4_depth3_engaged = engaged;
    s->qwen4_depth_cooldown = cooldown;
    s->qwen4_second_window = second_window;
    s->qwen4_second_samples = second_samples;
    s->qwen4_depth3_engages = engages;
    s->qwen4_depth3_disengages = disengages;
    return depth;
}

static uint32_t qwen4_held_next_rows(ds4_session *s, bool have2, bool have3, bool exact_sampling, int accepted_cap) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint32_t pos = g->pos;
    if (accepted_cap < 2 || pos + 2u > g->ctx_cap || g->cap_tokens < 2u || !g->mtp_R || !qwen4_graph_fused(g, 2u))
        return 0u;
    const int requested = qwen4_spec_depth_peek(s, exact_sampling, accepted_cap);
    if (qwen4_w10_on() && requested == 4 && have2 && have3 && !exact_sampling && accepted_cap >= 4 &&
        pos + 4u <= g->ctx_cap && g->cap_tokens >= 4u) {
        if (!g->snap2_ple_hist) (void)qwen4_graph_ensure_snap2(g);
        if (!g->snap3_ple_hist) (void)qwen4_graph_ensure_snap3(g);
        if (g->snap2_ple_hist && g->snap3_ple_hist) return 4u;
    }
    const int depth = accepted_cap < 3 ? 2 : requested > 3 ? 3 : requested;
    if (depth == 3 && have2 && accepted_cap >= 3 && pos + 3u <= g->ctx_cap && g->cap_tokens >= 3u &&
        qwen4_w10_on() && !g->snap2_ple_hist) {
        (void)qwen4_graph_ensure_snap2(g);
    }
    const bool deep = depth == 3 && have2 && accepted_cap >= 3 && pos + 3u <= g->ctx_cap &&
        g->cap_tokens >= 3u && g->snap2_ple_hist != NULL;
    return deep ? 3u : 2u;
}

static void qwen4_held_encode_next(ds4_session *s, int next_first, uint32_t T) {
    if (T == 0u) return;
    qwen4_held_claim_owner(s, false);
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    ds4_qwen4_gpu_graph *h = ds4_spec_held_begin(&s->spec_held, s, g, sizeof(*g));
    if (!h) return;
    const bool deep = T >= 3u;
    h->snap0_valid = false;
    h->snap_after_first = h->snap_ple_hist != NULL;
    h->snap_valid = false;
    h->snap_after_second = deep && h->snap2_ple_hist != NULL;
    h->snap2_valid = false;
    h->snap_after_third = T >= 4u && h->snap3_ple_hist != NULL;
    h->snap3_valid = false;
    h->verify_rows_exact = deep ? 4u : 0u;
    h->held_encode = true;
    ds4_gpu_set_verify_rows_exact(h->verify_rows_exact);
    int32_t argmax[4];
    const bool ok = qwen4_graph_forward_tokens_select(h, &s->engine->model, &s->engine->weights, NULL, T,
                                                      NULL, true, argmax, NULL, NULL, h->layer_start);
    ds4_gpu_set_verify_rows_exact(0u);
    ds4_gpu_core_mm_same_input(0);
    h->held_encode = false;
    const bool staged_same = h->R == g->R && h->pos3 == g->pos3 && h->ple_emb == g->ple_emb;
    (void)ds4_spec_held_end(&s->spec_held, ok && staged_same, g->pos, T, next_first);
}

static bool qwen4_held_take(ds4_session *s, const int *toks, uint32_t T) {
    if (!s->spec_held.cb) return false;
    for (uint32_t t = 0; t < T; t++) {
        if (toks[t] < 0 || toks[t] >= (int)DS4_N_VOCAB) {
            ds4_spec_held_drop(&s->spec_held);
            return false;
        }
    }
    return ds4_spec_held_take(&s->spec_held, s, &s->qwen4_graph, s->qwen4_graph.pos, T, toks[0]);
}

static bool qwen4_held_read_token(ds4_qwen4_gpu_graph *g, uint32_t rows, int *token) {
    int32_t t = -1;
    if (!ds4_gpu_synchronize() || !ds4_gpu_tensor_read(g->mtp_argmax, 0, &t, sizeof(t)) ||
        t < 0 || (uint32_t)t >= rows) return false;
    *token = t;
    return true;
}

static int g_qwen4_round = -1;

static bool qwen4_round_on(void) {
    if (g_qwen4_round < 0) {
        const char *e = getenv("DS4_QWEN4_ROUND");
        g_qwen4_round = !(e && strcmp(e, "0") == 0);
    }
    return g_qwen4_round != 0;
}

static bool qwen4_mtp_gpu_chain_on(void);

static bool qwen4_drafts_read_on_host(void) {
    const char *argmax = getenv("DS4_QWEN4_MTP_GPU_ARGMAX");
    return !qwen4_mtp_gpu_chain_on() || (argmax && strcmp(argmax, "0") == 0);
}

static const char *qwen4_round_engine_declines(const ds4_engine *e) {
    const ds4_weights *w = &e->weights;
    const char *depth = getenv("DS4_QWEN4_MTP_DEPTH");
    if (!qwen4_round_on()) return "DS4_QWEN4_ROUND=0";
    if (!e->glm_mtp) return "no drafter";
    if (e->backend != DS4_BACKEND_METAL || getenv("DS4_QWEN4_CPU_VERIFY_SELECT") ||
        getenv("DS4_QWEN4_CPU_SAMPLE_SELECT")) return "the host selects from the verify rows' logits";
    if (e->tp.active || e->tp.planned_world > 1u) return "a tensor-parallel rank";
    if ((e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) ||
        w->bound_layer_start != 0u || w->bound_layer_end + 1u < ds4_model_normal_layer_count())
        return "a pipeline stage";
    if (ds4_spec_window_rows()) return "the verify window";
    if (getenv("DS4_QWEN4_COPY_SPEC") || (depth && atoi(depth) == 4)) return "the four-row cycle";
    if (qwen4_held_round_on()) return "held rounds (DS4_QWEN4_HELD_ROUND=1)";
    if (!w->token_embd || w->token_embd->type != DS4_TENSOR_BF16) return "token embeddings other than BF16";
    if (qwen4_drafts_read_on_host())
        return "drafts read on the host (DS4_QWEN4_MTP_GPU_CHAIN=0 or DS4_QWEN4_MTP_GPU_ARGMAX=0)";
    if (!qwen4_ngram_table_readable(&e->model) || !ds4_gpu_model_residency_planned())
        return "the n-gram table is not kept resident for the GPU";
    return NULL;
}

static bool qwen4_batch_ngram_gpu_engine_ok(const ds4_engine *e) {
#ifdef DS4_HAS_QWEN4_METAL
    const char *sb = getenv("DS4_QWEN4_SESSION_BATCH");
    if (!e || !qwen4_batch_ngram_gpu_on() || (sb && sb[0] && strcmp(sb, "0") == 0)) return false;
    if (e->backend != DS4_BACKEND_METAL || !qwen4_engine_shares_workspace(e)) return false;
    if ((e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) ||
        e->weights.bound_layer_start != 0u ||
        e->weights.bound_layer_end + 1u < ds4_model_normal_layer_count())
        return false;
    return qwen4_ngram_table_readable(&e->model) && ds4_gpu_model_residency_planned();
#else
    (void)e;
    return false;
#endif
}

static bool qwen4_ngram_gpu_engine_ok(const ds4_engine *e) {
#ifdef DS4_HAS_QWEN4_METAL
    if (!e || !qwen4_ngram_gpu_on() || e->backend != DS4_BACKEND_METAL || e->ssd_streaming) return false;
    if ((e->tp.active || e->tp.planned_world > 1u) && !qwen4_tp_opt_on()) return false;
    if ((e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set) ||
        e->weights.bound_layer_start != 0u ||
        e->weights.bound_layer_end + 1u < ds4_model_normal_layer_count())
        return false;
    if (!e->weights.token_embd || e->weights.token_embd->type != DS4_TENSOR_BF16) return false;
    return qwen4_ngram_table_readable(&e->model) && ds4_gpu_model_residency_planned();
#else
    (void)e;
    return false;
#endif
}

static uint64_t qwen4_family_gpu_table_bytes(const ds4_engine *e) {
    return (qwen4_round_engine_declines(e) && !qwen4_batch_ngram_gpu_engine_ok(e) &&
            !qwen4_ngram_gpu_engine_ok(e))
        ? 0 : qwen4_ngram_map_bytes(e->model.ngram_tensor);
}

static const char *qwen4_round_table_refusal(const ds4_engine *e) {
    static char why[128];
    snprintf(why, sizeof(why), "the n-gram table does not fit beside the launch's %u sessions under the memory ceiling",
             e->gpu_table_refused_sessions);
    return why;
}

static bool qwen4_spans_cover(const ds4_vision_span *spans, size_t n, uint32_t pos, uint32_t rows) {
    for (size_t i = 0; i < n; i++) {
        const uint64_t start = spans[i].token_start, end = start + spans[i].embedding.token_count;
        if (start < (uint64_t)pos + rows && end > pos) return true;
    }
    return false;
}

static const char *qwen4_round_declines(const ds4_session *s) {
    const ds4_engine *e = s->engine;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    size_t n_spans = g->vis_span_count;
    const ds4_vision_span *spans = g->vis_spans ? g->vis_spans : qwen4_fake_spans(&n_spans);
    const char *why = qwen4_round_engine_declines(e);
    if (why) return why;
    if (g->tp_world > 1u) return "a tensor-parallel rank";
    if (s->distributed || g->layer_start != 0u || g->layer_end + 1u != DS4_N_LAYER - DS4_N_NEXTN_PREDICT)
        return "a pipeline stage";
    if (g->win_rows) return "the verify window";
    if (qwen4_spans_cover(spans, n_spans, g->pos, 2u * QWEN4_ROUND_ROWS)) return "an image row among the verify rows";
    if (!g->mtp_R || !g->round_tok || !g->round_pos3) return "no drafter buffers";
    if (e->gpu_table_refused) return qwen4_round_table_refusal(e);
    if (!qwen4_ngram_gpu_table_ready(e)) return "the n-gram table is not kept resident for the GPU";
    return NULL;
}

static bool qwen4_round_wanted(ds4_session *s) {
    if (!qwen4_round_on()) return false;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (g->mtp_R && !g->round_tok) g->round_tok = qwen4_graph_alloc_f32(QWEN4_ROUND_WORDS);
    if (g->mtp_R && !g->round_pos3) g->round_pos3 = qwen4_graph_alloc_f32(QWEN4_ROUND_ROWS * 4u);
    const char *why = qwen4_round_declines(s);
    if (why) {
        static const char *said[16];
        uint32_t k = 0;
        while (k < 16u && said[k] && said[k] != why) k++;
        if (k < 16u && !said[k]) {
            said[k] = why;
            fprintf(stderr, "ds4: Qwen3.8 GPU round declined: %s; the cycle runs as before\n", why);
        }
    }
    return why == NULL;
}

static bool qwen4_round_read_drafts(const ds4_session *s, int32_t words[QWEN4_ROUND_ROWS]) {
    return ds4_gpu_tensor_read(s->qwen4_graph.round_tok, 0, words, QWEN4_ROUND_ROWS * sizeof(*words)) &&
           words[1] >= 0 && words[1] < (int32_t)DS4_N_VOCAB &&
           (!s->glm_mtp_have2 || (words[2] >= 0 && words[2] < (int32_t)DS4_N_VOCAB));
}

static bool qwen4_round_settle(ds4_session *s) {
    if (!s->glm_mtp_have || s->glm_mtp_draft != QWEN4_DRAFT_ON_GPU) return true;
    int32_t words[QWEN4_ROUND_ROWS];
    const bool ok = ds4_gpu_synchronize() && qwen4_round_read_drafts(s, words);
    if (!ok) {
        s->glm_mtp_have = 0;
        s->glm_mtp_have2 = false;
        return false;
    }
    s->glm_mtp_draft = words[1];
    if (s->glm_mtp_have2) s->glm_mtp_draft2 = words[2];
    return true;
}

static bool qwen4_round_draft(ds4_session *s, const int *next_tokens, uint32_t n, uint32_t idx, int parent,
                              bool chain, uint32_t chain_idx, bool sync) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    if (!qwen4_round_tokens_reset(g, parent) ||
        !qwen4_graph_mtp_steps_impl(g, m, w, 0, next_tokens, n, idx, true, NULL, NULL, false) ||
        !ds4_gpu_tensor_copy(g->round_tok, sizeof(int32_t), g->mtp_argmax, 0, sizeof(int32_t))) {
        (void)ds4_gpu_end_commands();
        return false;
    }
    bool chained = false;
    if (chain) {
        ds4_gpu_tensor *tok = ds4_gpu_tensor_view(g->round_tok, sizeof(int32_t), sizeof(int32_t));
        ds4_gpu_tensor *slot = ds4_gpu_tensor_view(g->round_tok, 2u * sizeof(int32_t), sizeof(int32_t));
        uint32_t rows = 0;
        bool gathered = false;
        chained = tok && slot && qwen4_graph_mtp_chain_encode(g, m, w, -1, tok, chain_idx, slot, &rows, &gathered);
        ds4_gpu_tensor_free(slot);
        ds4_gpu_tensor_free(tok);
    }
    if (!(sync ? ds4_gpu_end_commands() : ds4_gpu_end_commands_overlapped())) return false;
    s->qwen4_round_drafter_commits++;
    s->glm_mtp_draft = QWEN4_DRAFT_ON_GPU;
    s->glm_mtp_parent = parent;
    s->glm_mtp_have = 1;
    if (chained) {
        s->glm_mtp_draft2 = QWEN4_DRAFT_ON_GPU;
        s->glm_mtp_have2 = true;
    }
    return true;
}

static bool qwen4_graph_round_verify(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     uint32_t T, uint32_t drafted, float *rows_out, int32_t *argmax_out,
                                     int32_t *tokens_out) {
    const uint32_t pos0 = g->pos;
    const bool snap1 = g->snap_after_first, snap2 = g->snap_after_second, snap3 = g->snap_after_third;
    g->round_inputs = true;
    bool ok = qwen4_graph_forward_tokens_select(g, m, w, NULL, T, rows_out, true, argmax_out, NULL, NULL,
                                                g->layer_start);
    g->round_inputs = false;
    int32_t words[QWEN4_ROUND_WORDS];
    ok = ok && ds4_gpu_tensor_read(g->round_tok, 0, words, sizeof(words));
    if (ok && words[QWEN4_ROUND_BAD_WORD] != 0) {
        fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(EDOM));
        ok = false;
    }
    for (uint32_t t = 0; ok && t < drafted; t++) ok = words[t] >= 0 && words[t] < (int32_t)DS4_N_VOCAB;
    if (!ok) return false;
    if (!qwen4_graph_round_ple_steps(g, words, T, pos0, snap1, snap2, snap3)) return false;
    memcpy(tokens_out, words, (size_t)drafted * sizeof(words[0]));
    return true;
}

static bool qwen4_mtp_chain_tok_ensure(ds4_qwen4_gpu_graph *g) {
    if (!g || !g->mtp_R) return false;
    if (!g->mtp_chain_tok) g->mtp_chain_tok = qwen4_graph_alloc_f32(DS4_SPEC_WINDOW_MAX);
    return g->mtp_chain_tok != NULL;
}

static bool qwen4_mtp_gpu_chain_possible(ds4_qwen4_gpu_graph *g, const ds4_weights *w) {
    if (!qwen4_w10_on() || qwen4_drafts_read_on_host() || !qwen4_mtp_embed_gpu_ok(w) ||
        !qwen4_mtp_chain_tok_ensure(g)) {
        return false;
    }
    ds4_qwen4_draft_choice choice = { QWEN4_DRAFT_HOST, DS4_N_VOCAB };
    return qwen4_mtp_draft_choice(g, w->output, false, &choice) && choice.kind != QWEN4_DRAFT_HOST;
}

static bool qwen4_mtp_draft_gpu_chained(ds4_session *s, const int *next_tokens, uint32_t n, uint32_t idx,
                                        int parent, uint32_t n_drafts_want, uint32_t chain_idx,
                                        bool hold, bool exact_sampling, int accepted_cap, bool sync) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    const uint32_t mtp_pos0 = g->mtp_pos, mtp_last0 = g->mtp_last_rows;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    bool ok = qwen4_graph_mtp_steps_impl(g, m, w, 0, next_tokens, n, idx, true, NULL, NULL, false) &&
              ds4_gpu_tensor_copy(g->mtp_chain_tok, 0, g->mtp_argmax, 0, sizeof(int32_t)) != 0;
    uint32_t made = ok ? 1u : 0u;
    uint32_t rows_cap[3] = { (uint32_t)DS4_N_VOCAB, 0u, 0u };
    if (ok && n_drafts_want >= 2u && chain_idx < g->ctx_cap) {
        if (!ds4_gpu_flush_commands()) ok = false;
    }
    while (ok && made < n_drafts_want && made < 3u && chain_idx + (made - 1u) < g->ctx_cap) {
        ds4_gpu_tensor *tok = ds4_gpu_tensor_view(g->mtp_chain_tok, (uint64_t)(made - 1u) * sizeof(int32_t),
                                                  sizeof(int32_t));
        ds4_gpu_tensor *slot = ds4_gpu_tensor_view(g->mtp_chain_tok, (uint64_t)made * sizeof(int32_t),
                                                   sizeof(int32_t));
        uint32_t rows = 0;
        bool gathered = false;
        const bool step = tok && slot &&
            qwen4_graph_mtp_chain_encode(g, m, w, -1, tok, chain_idx + (made - 1u), slot, &rows, &gathered);
        ds4_gpu_tensor_free(slot);
        ds4_gpu_tensor_free(tok);
        if (!step) break;
        rows_cap[made] = rows;
        made++;
    }
    if (ok && hold) {
        ok = ds4_gpu_flush_commands() != 0;
        if (ok) {
            (void)qwen4_mtp_wide_prepare_token(s, DS4_QWEN4_MTP_REWIND_ROWS, parent, false);
            if (sync) g->mtp_prime_last_token = parent;
            const uint32_t next_T = qwen4_held_next_rows(s, made >= 2u, made >= 3u, exact_sampling, accepted_cap);
            qwen4_held_encode_next(s, parent, next_T);
        }
        if (!ds4_gpu_synchronize()) ok = false;
    } else if (!ds4_gpu_end_commands()) {
        ok = false;
    }
    int32_t got[3] = { -1, -1, -1 };
    if (ok && made > 0u) {
        ok = ds4_gpu_tensor_read(g->mtp_chain_tok, 0, got, (uint64_t)made * sizeof(int32_t)) != 0 &&
             got[0] >= 0 && (uint32_t)got[0] < rows_cap[0];
    }
    if (!ok) {
        ds4_spec_held_drop(&s->spec_held);
        g->mtp_pos = mtp_pos0;
        g->mtp_last_rows = mtp_last0;
        if (sync) g->mtp_prime_last_token = -1;
        return false;
    }
    if (sync) g->mtp_prime_last_token = parent;
    s->glm_mtp_draft = got[0];
    s->glm_mtp_parent = parent;
    s->glm_mtp_have = 1;
    if (made >= 2u) {
        if (got[1] >= 0 && (uint32_t)got[1] < rows_cap[1]) {
            s->glm_mtp_draft2 = got[1];
            s->glm_mtp_have2 = true;
            if (made >= 3u) {
                if (got[2] >= 0 && (uint32_t)got[2] < rows_cap[2]) {
                    s->glm_mtp_draft3 = got[2];
                    s->glm_mtp_have3 = true;
                } else {
                    ds4_spec_held_drop(&s->spec_held);
                    if (sync) g->mtp_pos = chain_idx + 1u;
                }
            }
        } else {
            ds4_spec_held_drop(&s->spec_held);
            if (sync) g->mtp_pos = chain_idx;
        }
    }
    return true;
}

static bool qwen4_cycle_draft_impl(ds4_session *s, const int *next_tokens, uint32_t n, uint32_t idx,
                                   int parent, bool chain, uint32_t chain_idx, bool hold, bool round,
                                   bool exact_sampling, int accepted_cap, bool sync) {
    if (round) return qwen4_round_draft(s, next_tokens, n, idx, parent, chain, chain_idx, sync);
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    if (qwen4_mtp_gpu_chain_possible(g, w) && (chain || hold)) {
        uint32_t want = chain ? 2u : 1u;
        if (chain && qwen4_w10_on() && !exact_sampling && accepted_cap >= 4 &&
            qwen4_spec_depth_peek(s, exact_sampling, accepted_cap) == 4 &&
            chain_idx + 1u < g->ctx_cap) {
            want = 3u;
        }
        return qwen4_mtp_draft_gpu_chained(s, next_tokens, n, idx, parent, want, chain_idx,
                                           hold, exact_sampling, accepted_cap, sync);
    }
    int draft = -1;
    bool ok;
    if (hold && !chain) {
        const uint32_t mtp_pos = g->mtp_pos, mtp_last_rows = g->mtp_last_rows;
        ok = qwen4_graph_mtp_steps_impl(g, m, w, 0, next_tokens, n, idx, true, NULL, NULL, false) &&
             ds4_gpu_flush_commands() != 0;
        if (ok) {
            (void)qwen4_mtp_wide_prepare_token(s, DS4_QWEN4_MTP_REWIND_ROWS, parent, false);
            if (sync) g->mtp_prime_last_token = parent;
            qwen4_held_encode_next(s, parent, qwen4_held_next_rows(s, false, false, exact_sampling, accepted_cap));
        }
        ok = qwen4_held_read_token(g, (uint32_t)DS4_N_VOCAB, &draft) && ok;
        if (!ok) {
            g->mtp_pos = mtp_pos;
            g->mtp_last_rows = mtp_last_rows;
            if (sync) g->mtp_prime_last_token = -1;
        }
    } else {
        ok = qwen4_graph_mtp_steps(g, m, w, 0, next_tokens, n, idx, true, NULL, &draft);
    }
    if (!ok) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    s->glm_mtp_draft = draft;
    s->glm_mtp_parent = parent;
    s->glm_mtp_have = 1;
    if (!chain) return true;
    int draft2 = -1;
    if (hold) {
        uint32_t rows = 0;
        bool gathered = false;
        ok = qwen4_graph_mtp_chain_encode(g, m, w, draft, NULL, chain_idx, g->mtp_argmax, &rows, &gathered) &&
             ds4_gpu_flush_commands() != 0;
        if (ok) {
            (void)qwen4_mtp_wide_prepare_token(s, DS4_QWEN4_MTP_REWIND_ROWS, parent, false);
            if (sync) g->mtp_prime_last_token = parent;
            qwen4_held_encode_next(s, parent, qwen4_held_next_rows(s, true, false, exact_sampling, accepted_cap));
        }
        ok = qwen4_held_read_token(g, rows, &draft2) && ok;
    } else {
        ok = qwen4_graph_mtp_chain_step(g, m, w, draft, chain_idx, &draft2);
    }
    if (!ok) {
        ds4_spec_held_drop(&s->spec_held);
        if (sync) g->mtp_pos = chain_idx;
        return true;
    }
    s->glm_mtp_draft2 = draft2;
    s->glm_mtp_have2 = true;
    return true;
}

static bool qwen4_cycle_draft(ds4_session *s, const int *next_tokens, uint32_t n, uint32_t idx,
                              int parent, bool chain, uint32_t chain_idx, bool hold, bool round,
                              bool exact_sampling, int accepted_cap, char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const bool sync = qwen4_mtp_wide_local_at(s, idx);
    if ((!sync || (qwen4_graph_mtp_save_rewind_rows(g, idx, g->R, 0u, n) &&
                   qwen4_graph_mtp_save_frontier(g, g->R, n - 1u, idx + n - 1u))) &&
        qwen4_cycle_draft_impl(s, next_tokens, n, idx, parent, chain, chain_idx, hold, round,
                               exact_sampling, accepted_cap, sync)) {
        if (sync) g->mtp_prime_last_token = parent;
        return true;
    }
    if (!sync) return true;
    (void)ds4_gpu_wait_committed();
    if (g->mtp_pos > idx) g->mtp_pos = idx;
    g->mtp_prime_last_valid = false;
    ds4_session_invalidate(s);
    if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: predictor update failed");
    return false;
}

static int ds4_session_qwen4_spec_cycle_base(ds4_session *s, int first_token, float temperature, int top_k,
                                             float top_p, float min_p, uint64_t *rng, bool exact_sampling,
                                             int *accepted, int accepted_cap,
                                             char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    if (qwen4_session_replay_if_stale(s, err, errlen) != 0) return -1;
    const uint32_t pos = g->pos;
    const uint32_t V = DS4_N_VOCAB;
    const bool sampled = (exact_sampling && temperature > 0.0f) || s->tp_leader_judges;
    const int requested_depth = sampled || getenv("DS4_QWEN4_NO_MTP_BATCH") != NULL
        ? 2 : qwen4_spec_depth(s);
    const int depth = accepted_cap < 3 ? 2 :
                      requested_depth > 3 ? 3 : requested_depth;
    (void)qwen4_mtp_wide_prepare_token(s, (uint32_t)depth, first_token, false);
    if (s->glm_mtp_have && first_token != s->glm_mtp_parent) s->glm_mtp_have = 0;
    if (qwen4_mtp_wide_local(s) && qwen4_graph_mtp_prefix_for(g, pos, first_token) < pos) {
        const uint32_t prior = qwen4_graph_mtp_prefix_for(g, pos, first_token);
        ds4_spec_held_drop(&s->spec_held);
        bool ok = qwen4_graph_claim_shared(g) &&
                  qwen4_graph_mtp_sync_frontier(g, m, w, pos, &first_token);
        if (!ds4_gpu_wait_committed()) ok = false;
        if (!ok) {
            g->mtp_pos = prior;
            ds4_session_invalidate(s);
            if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: predictor prefix sync failed");
            return -1;
        }
        g->mtp_prime_last_token = first_token;
    }
    const bool round_next = qwen4_round_wanted(s);
    const bool round = round_next && s->glm_mtp_have && s->glm_mtp_draft == QWEN4_DRAFT_ON_GPU;
    if (!round) (void)qwen4_round_settle(s);
    if (depth == 3 && s->glm_mtp_have && s->glm_mtp_have2 && !g->snap2_ple_hist &&
        accepted_cap >= 3 && pos + 3u <= g->ctx_cap && g->cap_tokens >= 3u) {
        (void)qwen4_graph_ensure_snap2(g);
    }
    const bool deep = depth == 3 && s->glm_mtp_have && s->glm_mtp_have2 &&
        accepted_cap >= 3 && pos + 3u <= g->ctx_cap && g->cap_tokens >= 3u &&
        g->mtp_R && g->snap2_ple_hist != NULL;
    const bool hold = qwen4_held_wanted_for(s, sampled, sampled || e->backend != DS4_BACKEND_METAL ||
                                                        getenv("DS4_QWEN4_CPU_VERIFY_SELECT") != NULL, round_next);
    if (!s->glm_mtp_have || accepted_cap < 2 || pos + 2u > g->ctx_cap ||
        g->cap_tokens < 2u || !g->mtp_R || !qwen4_graph_fused(g, 2u)) {
        ds4_spec_held_drop(&s->spec_held);
        s->glm_spec_inside = 1;
        const int rc = ds4_session_eval_internal(s, first_token, false, err, errlen);
        s->glm_spec_inside = 0;
        if (rc != 0) return -1;
        if (accepted_cap < 2) {
            if (qwen4_mtp_wide_local_at(s, pos) && !qwen4_graph_mtp_keep_rows(g, m, w, g->R, pos, &first_token, 1u)) {
                if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: predictor prefix sync failed");
                s->checkpoint_valid = false;
                return -1;
            }
            s->glm_mtp_have = 0;
            s->glm_mtp_have2 = false;
            s->glm_mtp_have3 = false;
            accepted[0] = first_token;
            return 1;
        }
        const int parent = sample_argmax(s->logits, V);
        s->glm_mtp_have2 = false;
        s->glm_mtp_have3 = false;
        if (!qwen4_mtp_wide_local_at(s, pos) && qwen4_graph_mtp_has_frontier(g, pos)) {
            const bool alone = g->tp_world > 1u;
            if (alone) qwen4_graph_tp_world_alone(g, true);
            const qwen4_prime_status prime = qwen4_consume_pending_prime(s, first_token, pos);
            if (alone) qwen4_graph_tp_world_alone(g, false);
            if (prime != QWEN4_PRIME_READY) {
                g->mtp_prime_last_valid = false;
                g->mtp_prefix_unverified = true;
                if (prime == QWEN4_PRIME_ERROR) {
                    payload_set_err(err, errlen, "Qwen3.8 MTP: predictor frontier prime failed");
                    s->checkpoint_valid = false;
                    return -1;
                }
                accepted[0] = first_token;
                return 1;
            }
        }
        g->mtp_prime_last_valid = false;
        if (!qwen4_cycle_draft(s, &parent, 1u, pos, parent, depth == 3 && pos + 2u <= g->ctx_cap, pos + 1u,
                               hold, round_next, exact_sampling, accepted_cap, err, errlen)) return -1;
        if (qwen4_spec_trace()) {
            fprintf(stderr, "ds4: spec pos %u token %d plain\n", pos, first_token);
        }
        accepted[0] = first_token;
        return 1;
    }
    const bool chained = s->glm_mtp_have2;
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    int d = s->glm_mtp_draft;
    int d2 = deep ? s->glm_mtp_draft2 : -1;
    int toks[3] = { first_token, d, d2 };
    const uint32_t T = deep ? 3u : 2u;
    const bool host_verify_rows =
        sampled ||
        e->backend != DS4_BACKEND_METAL ||
        getenv("DS4_QWEN4_CPU_VERIFY_SELECT") != NULL;
    float *rows = NULL;
    if (host_verify_rows) {
        if (!s->qwen4_verify_logits)
            s->qwen4_verify_logits = xmalloc(5u * (size_t)V * sizeof(float));
        rows = s->qwen4_verify_logits;
    }
    const bool held = hold && qwen4_held_take(s, toks, T);
    if (!held) ds4_spec_held_drop(&s->spec_held);
    const bool tp_worker = e->tp.active && e->tp.rank != 0;
    g->snap0_logits_gpu = false;
    if (round && qwen4_cycle_start_snapshot(s)) {
        if (!g->snap0_logits) g->snap0_logits = qwen4_graph_alloc_f32(DS4_N_VOCAB);
        g->snap0_valid = g->snap0_logits && qwen4_graph_ensure_snap0(g) && qwen4_graph_state_save0_stream(g) &&
                         qwen4_session_snap0_logits_stream(s);
    } else {
        g->snap0_valid = qwen4_cycle_start_snapshot(s) &&
            qwen4_graph_ensure_snap0(g) &&
            qwen4_graph_state_copy0(g, true);
        if (g->snap0_valid) {
            if (!tp_worker && !ds4_session_materialize_logits(s)) {
                if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: pre-verify logits read failed");
                s->checkpoint_valid = false;
                return -1;
            }
            if (!s->qwen4_verify_logits)
                s->qwen4_verify_logits = xmalloc(5u * (size_t)V * sizeof(float));
            memcpy(s->qwen4_verify_logits + (size_t)4u * V, s->logits,
                   (size_t)V * sizeof(float));
        }
    }
    if (qwen4_mtp_wide_local(s) && !qwen4_graph_mtp_save_rewind_start(g)) {
        (void)ds4_gpu_wait_committed();
        s->checkpoint_valid = false;
        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: pre-verify predictor snapshot failed");
        return -1;
    }
    ds4_session_discard_deferred_logits(s);
    g->snap_after_first = g->snap_ple_hist != NULL;
    g->snap_valid = false;
    g->snap_after_second = deep && g->snap2_ple_hist != NULL;
    g->snap2_valid = false;
    g->verify_rows_exact = deep ? 4u : 0u;
    ds4_gpu_set_verify_rows_exact(g->verify_rows_exact);
    const bool spec_trace = qwen4_spec_trace();
    const double verify_t0 = spec_trace ? now_sec() : 0.0;
    int32_t row_argmax[3] = {-1, -1, -1};
    int32_t round_toks[QWEN4_ROUND_ROWS] = {-1, -1, -1, -1};
    const bool ok = held
        ? qwen4_graph_held_stage(g, m, w, toks, T, row_argmax, &s->spec_held)
        : round
        ? qwen4_graph_round_verify(g, m, w, T, chained ? 3u : 2u, rows, host_verify_rows ? NULL : row_argmax,
                                   round_toks)
        : qwen4_graph_forward_tokens_select(g, m, w, toks, T, rows, true,
                                            host_verify_rows ? NULL : row_argmax, NULL, NULL, g->layer_start);
    const double verify_done = spec_trace ? now_sec() : 0.0;
    ds4_gpu_set_verify_rows_exact(0u);
    g->verify_rows_exact = 0u;
    g->snap_after_second = false;
    if (!ok) {
        g->snap_after_first = false;
        if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: verify failed");
        s->checkpoint_valid = false;
        return -1;
    }
    if (round) {
        d = toks[1] = s->glm_mtp_draft = round_toks[1];
        if (chained) s->glm_mtp_draft2 = round_toks[2];
        if (deep) d2 = toks[2] = round_toks[2];
        s->qwen4_round_cycles++;
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: Qwen3.8 runs its drafted cycle as one GPU round: the drafts, their embeddings "
                            "and n-gram rows stay on the GPU and the host reads the picks and drafts once a cycle "
                            "(DS4_QWEN4_ROUND=0 turns it off)\n");
        }
    }
    s->qwen4_spec_cycles++;
    s->qwen4_rewound = false;
    token_vec_push(&s->checkpoint, first_token);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    bool accept = (host_verify_rows ? sample_argmax(rows, V) : row_argmax[0]) == d ||
                  qwen4_spec_force_accept();
    bool accept2 = false;
    if (deep) {
        accept2 = accept &&
            ((host_verify_rows ? sample_argmax(rows + V, V) : row_argmax[1]) == d2 ||
             qwen4_spec_force_accept());
        s->qwen4_depth3_cycles++;
        if (accept2) s->qwen4_depth3_accept2++;
        s->qwen4_second_window =
            (s->qwen4_second_window << 1u) | (accept2 ? 1u : 0u);
        if (s->qwen4_second_samples < 8u) s->qwen4_second_samples++;
    } else {
        s->qwen4_depth2_cycles++;
    }
    int replacement = -1;
    if (sampled && e->tp.active) {
        uint32_t kept = 0;
        if (ds4_spec_tp_verdict(s, rows, V, toks, T, &kept, &replacement, err, errlen) != 0) {
            s->checkpoint_valid = false;
            return -1;
        }
        accept = kept == T;
    } else if (sampled) {
        if (!s->sample_probs) s->sample_probs = xmalloc((size_t)V * sizeof(s->sample_probs[0]));
        if (!rng || !sample_build_probabilities(rows, V, temperature, top_k, top_p, min_p, s->sample_probs)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: target distribution failed");
            s->checkpoint_valid = false;
            return -1;
        }
        accept = speculative_point_accept(s->sample_probs[d], 1.0f, rng);
        if (!accept) {
            replacement = speculative_point_replacement(s, d, rng);
            if (replacement < 0) {
                if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: replacement sampling failed");
                s->checkpoint_valid = false;
                return -1;
            }
        }
    }
    qwen4_spec_note_first_draft(s, accept);
    if (deep) {
        if (accept2) s->qwen4_legacy_reject2_streak = 0u;
        else if (accept) s->qwen4_legacy_reject2_streak++;
    }
    double live_read_ms = 0.0;
    uint32_t live_row = 0u;
    if (!host_verify_rows) {
        live_row = !accept ? 0u : (deep && !accept2 ? 1u : T - 1u);
        if (getenv("DS4_QWEN4_CPU_SAMPLE_SELECT") != NULL) {
            const double read_t0 = spec_trace ? now_sec() : 0.0;
            if (!qwen4_graph_read_saved_logit_row(g, live_row, s->logits)) {
                if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: selected logits read failed");
                s->checkpoint_valid = false;
                return -1;
            }
            if (spec_trace) live_read_ms = 1e3 * (now_sec() - read_t0);
        } else {
            s->qwen4_device_logits_valid = true;
            s->qwen4_device_logits_row = live_row;
            s->qwen4_device_logits_argmax = row_argmax[live_row];
            s->qwen4_device_logits_deferred++;
        }
        s->qwen4_spec_gpu_select_cycles++;
        s->qwen4_spec_gpu_select_rows += T;
    }
    if (spec_trace) {
        fprintf(stderr, "ds4: spec pos %u token %d draft %d %s%s select=%s "
                "read_rows=%u/%u target_ms=%.3f live_read_ms=%.3f\n",
                pos, first_token, d, accept ? "accept" : "reject",
                deep ? (accept2 ? " +accept2" : " +reject2") : "",
                host_verify_rows ? "cpu" :
                    (s->qwen4_device_logits_valid ? "gpu-lazy" : "gpu"),
                host_verify_rows ? T : (s->qwen4_device_logits_valid ? 0u : 1u), T,
                1e3 * (verify_done - verify_t0), live_read_ms);
    }
    if (accept && (!deep || accept2)) {
        token_vec_push(&s->checkpoint, d);
        if (deep) token_vec_push(&s->checkpoint, d2);
        if (host_verify_rows)
            memcpy(s->logits, rows + (T - 1u) * V, (size_t)V * sizeof(float));
        const int parent = host_verify_rows || !s->qwen4_device_logits_valid ?
            sample_argmax(s->logits, V) : row_argmax[live_row];
        const int next_tokens[3] = {d, deep ? d2 : parent, parent};
        if (!qwen4_cycle_draft(s, next_tokens, deep ? 3u : 2u, pos, parent, depth == 3 && g->pos + 1u < g->ctx_cap,
                               g->pos, hold, round_next, exact_sampling, accepted_cap, err, errlen)) return -1;
        s->qwen4_spec_accepted++;
        accepted[0] = first_token;
        accepted[1] = d;
        if (deep) accepted[2] = d2;
        return deep ? 3 : 2;
    }
    if (accept && deep) {
        if (!g->snap2_valid || !qwen4_graph_state_swap2(g)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: rejection restore failed");
            s->checkpoint_valid = false;
            return -1;
        }
        s->checkpoint.len = pos + 1;
        token_vec_push(&s->checkpoint, d);
        if (host_verify_rows)
            memcpy(s->logits, rows + V, (size_t)V * sizeof(float));
        const int parent = host_verify_rows || !s->qwen4_device_logits_valid ?
            sample_argmax(s->logits, V) : row_argmax[live_row];
        const int next_tokens[2] = {d, parent};
        if (!qwen4_cycle_draft(s, next_tokens, 2u, pos, parent, depth == 3 && g->pos + 1u < g->ctx_cap, g->pos,
                               hold, round_next, exact_sampling, accepted_cap, err, errlen)) return -1;
        s->qwen4_spec_accepted++;
        accepted[0] = first_token;
        accepted[1] = d;
        return 2;
    }
    if (!g->snap_valid || !qwen4_graph_state_swap(g)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: rejection restore failed");
        s->checkpoint_valid = false;
        return -1;
    }
    if (host_verify_rows) memcpy(s->logits, rows, (size_t)V * sizeof(float));
    const int parent = replacement >= 0 ? replacement :
        host_verify_rows || !s->qwen4_device_logits_valid ? sample_argmax(s->logits, V) : row_argmax[live_row];
    if (!qwen4_cycle_draft(s, &parent, 1u, pos, parent, depth == 3 && pos + 2u <= g->ctx_cap, pos + 1u,
                           hold, round_next, exact_sampling, accepted_cap, err, errlen)) return -1;
    if (replacement >= 0 && (!e->tp.active || e->tp.rank == 0)) ds4_spec_hold_next(s, replacement);
    accepted[0] = first_token;
    return 1;
}

static void qwen4_session_extend_third_pending(ds4_session *s) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!qwen4_round_settle(s) || !s->glm_mtp_have || !s->glm_mtp_have2 || s->glm_mtp_have3 ||
        g->mtp_pos >= g->ctx_cap) return;
    ds4_spec_held_drop(&s->spec_held);
    int draft3 = -1;
    if (qwen4_graph_mtp_chain_step(g, &s->engine->model, &s->engine->weights,
                                   s->glm_mtp_draft2, g->mtp_pos, &draft3)) {
        s->glm_mtp_draft3 = draft3;
        s->glm_mtp_have3 = true;
    }
}

typedef struct {
    ds4_session *s;
    ds4_gpu_tensor *R_src;
    uint32_t last_row0;
    uint32_t draft_end;
    int draft_parent;
    bool drafted, draft_ok;
} qwen4_window_ctx;

static bool qwen4_window_plain(void *vctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    qwen4_window_ctx *c = vctx;
    ds4_session *s = c->s;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    s->glm_spec_inside = 1;
    const int rc = ds4_session_eval_internal(s, token, false, err, errlen);
    s->glm_spec_inside = 0;
    if (rc != 0) return false;
    g->win_R_pending = false;
    *next = g->mtp_R ? sample_argmax(s->logits, DS4_N_VOCAB) : -1;
    if (qwen4_graph_mtp_has_frontier(g, pos)) {
        const qwen4_prime_status prime = qwen4_consume_pending_prime(s, token, pos);
        if (prime != QWEN4_PRIME_READY) {
            g->mtp_prefix_unverified = true;
            *next = -1;
            if (prime == QWEN4_PRIME_ERROR) {
                payload_set_err(err, errlen, "Qwen3.8 window: predictor frontier prime failed");
                s->checkpoint_valid = false;
                return false;
            }
        }
    }
    g->mtp_prime_last_valid = false;
    c->R_src = g->R;
    return true;
}

static bool qwen4_window_begin(void *vctx, uint32_t pos, uint32_t rows) {
    qwen4_window_ctx *c = vctx;
    (void)pos; (void)rows;
    if (!qwen4_graph_state_save_stream(&c->s->qwen4_graph)) return false;
    ds4_session_discard_deferred_logits(c->s);
    return true;
}

static bool qwen4_window_forward(void *vctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n,
                                 int32_t *argmax) {
    qwen4_window_ctx *c = vctx;
    ds4_session *s = c->s;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const uint64_t hc_bytes = (uint64_t)DS4_N_EMBD * DS4_N_HC * sizeof(float);
    (void)pos;
    if (g->win_R_pending) {
        g->win_R_pending = false;
        if (!ds4_gpu_end_commands()) return false;
    }
    g->win_row0 = row0;
    g->win_rows = n;
    g->verify_rows_exact = DS4_SPEC_WINDOW_CHUNK;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_CHUNK);
    bool ok = qwen4_graph_forward_tokens_select(g, &s->engine->model, &s->engine->weights, tokens, n, NULL, true,
                                                argmax, NULL, NULL, g->layer_start);
    g->win_rows = 0;
    g->verify_rows_exact = 0u;
    ds4_gpu_set_verify_rows_exact(0u);
    ok = ok && glm_graph_begin_commands_if_needed() &&
         ds4_gpu_tensor_copy(g->win_R, (uint64_t)row0 * hc_bytes, g->R, 0, (uint64_t)n * hc_bytes) != 0;
    g->win_R_pending = ok;
    c->last_row0 = row0;
    c->R_src = g->win_R;
    s->qwen4_spec_gpu_select_rows += n;
    return ok;
}

static bool qwen4_window_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    qwen4_window_ctx *c = vctx;
    ds4_session *s = c->s;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (kept < ran && !qwen4_graph_win_keep_rows(g, pos, kept)) return false;
    s->logits_behind = false;
    s->qwen4_device_logits_valid = true;
    s->qwen4_device_logits_row = kept - 1u - c->last_row0;
    s->qwen4_device_logits_argmax = next;
    s->qwen4_device_logits_deferred++;
    s->qwen4_spec_gpu_select_cycles++;
    s->qwen4_spec_cycles++;
    if (kept > 1u) s->qwen4_spec_accepted++;
    s->qwen4_rewound = false;
    s->mtp_draft_valid = false;
    return true;
}

static bool qwen4_mtp_gpu_chain_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_QWEN4_MTP_GPU_CHAIN");
        on = !(env && env[0] == '0');
    }
    return on != 0;
}

static uint32_t qwen4_window_draft(void *vctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts,
                                   uint32_t max) {
    qwen4_window_ctx *c = vctx;
    ds4_session *s = c->s;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    ds4_gpu_tensor *R_keep = g->R;
    c->drafted = true;
    c->draft_end = pos + n;
    c->draft_parent = next_tokens[n - 1u];
    bool gpu_chain = qwen4_mtp_gpu_chain_on() && g->mtp_chain_tok && qwen4_mtp_embed_gpu_ok(w);
    if (g->tp_world > 1u) {
        ds4_qwen4_draft_choice choice;
        if (!qwen4_mtp_draft_choice(g, w->output, false, &choice)) {
            g->win_R_pending = false;
            c->draft_ok = false;
            return 0;
        }
        gpu_chain = gpu_chain && choice.kind != QWEN4_DRAFT_HOST;
    }
    g->R = c->R_src;
    int draft = -1;
    bool ok = true;
    const uint32_t chunk = g->cap_tokens < 4u ? g->cap_tokens : 4u;
    for (uint32_t r0 = 0; ok && r0 < n; r0 += chunk) {
        const uint32_t k = n - r0 < chunk ? n - r0 : chunk;
        const bool last = r0 + k == n;
        ok = gpu_chain && last
            ? qwen4_graph_mtp_steps_impl(g, m, w, r0, next_tokens + r0, k, pos + r0, true, NULL, NULL, false)
            : qwen4_graph_mtp_steps(g, m, w, r0, next_tokens + r0, k, pos + r0, last, NULL, last ? &draft : NULL);
        if (ok && !last) ok = ds4_gpu_end_commands() != 0;
    }
    g->R = R_keep;
    if (gpu_chain) {
        uint32_t made = 0;
        if (ok && max > 0u) ok = ds4_gpu_tensor_copy(g->mtp_chain_tok, 0, g->mtp_argmax, 0, sizeof(int32_t)) != 0;
        if (ok && max > 0u) made = 1u;
        while (ok && made < max && g->mtp_pos < g->ctx_cap) {
            ds4_gpu_tensor *tok = ds4_gpu_tensor_view(g->mtp_chain_tok, (uint64_t)(made - 1u) * sizeof(int32_t),
                                                      sizeof(int32_t));
            ds4_gpu_tensor *slot = ds4_gpu_tensor_view(g->mtp_chain_tok, (uint64_t)made * sizeof(int32_t),
                                                       sizeof(int32_t));
            uint32_t rows = 0;
            bool gathered = false;
            const bool step = tok && slot &&
                qwen4_graph_mtp_chain_encode(g, m, w, -1, tok, g->mtp_pos, slot, &rows, &gathered);
            ds4_gpu_tensor_free(slot);
            ds4_gpu_tensor_free(tok);
            if (!step) break;
            made++;
        }
        if (!ds4_gpu_end_commands()) ok = false;
        g->win_R_pending = false;
        c->draft_ok = ok;
        int32_t got[DS4_SPEC_WINDOW_MAX];
        if (!ok || made == 0u ||
            !ds4_gpu_tensor_read(g->mtp_chain_tok, 0, got, (uint64_t)made * sizeof(int32_t))) return 0;
        for (uint32_t i = 0; i < made; i++) {
            if (got[i] < 0 || got[i] >= (int32_t)DS4_N_VOCAB) return i;
            drafts[i] = got[i];
        }
        return made;
    }
    g->win_R_pending = false;
    c->draft_ok = ok;
    if (!ok || max == 0u) return 0;
    uint32_t made = 0;
    drafts[made++] = draft;
    while (made < max && g->mtp_pos < g->ctx_cap) {
        int d = -1;
        if (!qwen4_graph_mtp_chain_step(g, m, w, drafts[made - 1u], g->mtp_pos, &d)) break;
        drafts[made++] = d;
    }
    return made;
}

static int ds4_session_qwen4_window_cycle(ds4_session *s, int first_token, uint32_t rows,
                                          int *accepted, int accepted_cap, char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (qwen4_session_replay_if_stale(s, err, errlen) != 0) return -1;
    const uint32_t pos = g->pos;
    const bool keep_mtp = qwen4_mtp_wide_prepare_token(s, 0, first_token, false);
    const uint32_t prior = qwen4_graph_mtp_prefix_for(g, pos, first_token);
    if (keep_mtp && prior < pos) {
        bool ok = qwen4_graph_claim_shared(g) &&
                  qwen4_graph_mtp_sync_frontier(g, &s->engine->model, &s->engine->weights, pos, &first_token);
        if (!ds4_gpu_wait_committed()) ok = false;
        if (!ok) {
            g->mtp_pos = prior;
            s->checkpoint_valid = false;
            if (errlen) snprintf(err, errlen, "Qwen3.8 window: predictor prefix sync failed");
            return -1;
        }
        g->mtp_prime_last_token = first_token;
    }
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    qwen4_window_ctx c = { .s = s, .R_src = g->R, .last_row0 = 0 };
    const uint32_t chunk = g->cap_tokens < DS4_SPEC_WINDOW_CHUNK ? g->cap_tokens : DS4_SPEC_WINDOW_CHUNK;
    const ds4_spec_window_ops ops = {
        .chunk = g->mtp_R && qwen4_graph_win_ensure(g) ? chunk : 0u,
        .plain = qwen4_window_plain,
        .begin = qwen4_window_begin,
        .forward = qwen4_window_forward,
        .keep = qwen4_window_keep,
        .draft = g->mtp_R ? qwen4_window_draft : NULL,
    };
    const int kept = ds4_spec_window_cycle(s, &s->spec_window, &ops, &c, first_token, pos, g->ctx_cap, rows,
                                          accepted, accepted_cap, err, errlen);
    if (!keep_mtp || kept <= 0) return kept;
    const uint32_t n = (uint32_t)kept;
    bool ok;
    if (c.drafted && c.draft_end == pos + n && c.draft_ok) {
        ok = qwen4_graph_mtp_save_frontier(g, c.R_src, n - 1u, pos + n - 1u);
        if (!ds4_gpu_wait_committed()) ok = false;
        if (ok) g->mtp_prime_last_token = c.draft_parent;
    } else {
        ok = ds4_gpu_wait_committed() && (!c.drafted || c.draft_ok) &&
             qwen4_graph_mtp_keep_rows(g, &s->engine->model, &s->engine->weights, c.R_src, pos, accepted, n);
    }
    g->win_R_pending = false;
    if (!ok) {
        if (g->mtp_pos > pos) g->mtp_pos = pos;
        s->checkpoint_valid = false;
        if (errlen) snprintf(err, errlen, "Qwen3.8 window: predictor prefix update failed");
        return -1;
    }
    return kept;
}

static int qwen4_spec_cycle_run(ds4_session *s, int first_token, float temperature, int top_k,
                                float top_p, float min_p, uint64_t *rng, bool exact_sampling,
                                int *accepted, int accepted_cap,
                                char *err, size_t errlen) {
    const uint32_t window = ds4_spec_window_rows();
    if (window && !exact_sampling && s->engine->backend == DS4_BACKEND_METAL &&
        getenv("DS4_QWEN4_CPU_VERIFY_SELECT") == NULL && getenv("DS4_QWEN4_CPU_SAMPLE_SELECT") == NULL) {
        return ds4_session_qwen4_window_cycle(s, first_token, window, accepted, accepted_cap, err, errlen);
    }
    int copy_drafts[3] = {-1, -1, -1};
    const uint32_t copy_match = qwen4_spec_env_u32(
        "DS4_QWEN4_COPY_MATCH", 12u, 4u, 64u);
    const bool copy4 = !exact_sampling && s->checkpoint_image_count == 0u &&
        getenv("DS4_QWEN4_COPY_SPEC") != NULL &&
        accepted_cap >= 4 &&
        context_copy_proposal(s->checkpoint.v, s->checkpoint.len, first_token,
                              (int)copy_match, copy_drafts, 3) == 3;
    const bool force4 = !copy4 && !exact_sampling && accepted_cap >= 4 &&
                        getenv("DS4_QWEN4_NO_MTP_BATCH") == NULL &&
                        qwen4_spec_depth(s) == 4;
    if (!force4 && !copy4) {
        return ds4_session_qwen4_spec_cycle_base(s, first_token, temperature, top_k, top_p,
                                                 min_p, rng, exact_sampling, accepted, accepted_cap,
                                                 err, errlen);
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    ds4_engine *e = s->engine;
    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    if (qwen4_session_replay_if_stale(s, err, errlen) != 0) return -1;
    (void)qwen4_mtp_wide_prepare_token(s, DS4_QWEN4_MTP_REWIND_ROWS, first_token, false);
    const uint32_t pos = g->pos;
    const uint32_t V = DS4_N_VOCAB;
    if (s->glm_mtp_have && first_token != s->glm_mtp_parent) {
        s->glm_mtp_have = 0;
        s->glm_mtp_have2 = false;
        s->glm_mtp_have3 = false;
    }
    (void)qwen4_round_settle(s);
    if ((copy4 || (s->glm_mtp_have && s->glm_mtp_have2 && s->glm_mtp_have3)) &&
        accepted_cap >= 4 && pos + 4u <= g->ctx_cap && g->cap_tokens >= 4u) {
        if (!g->snap2_ple_hist) (void)qwen4_graph_ensure_snap2(g);
        if (!g->snap3_ple_hist) (void)qwen4_graph_ensure_snap3(g);
    }
    const bool can4 = (copy4 || (s->glm_mtp_have && s->glm_mtp_have2 && s->glm_mtp_have3)) &&
        accepted_cap >= 4 && pos + 4u <= g->ctx_cap && g->cap_tokens >= 4u &&
        g->mtp_R && g->snap2_ple_hist && g->snap3_ple_hist;
    if (!can4) {
        const int rc = ds4_session_qwen4_spec_cycle_base(
            s, first_token, temperature, top_k, top_p, min_p, rng, exact_sampling,
            accepted, accepted_cap, err, errlen);
        if (rc >= 0 && force4) qwen4_session_extend_third_pending(s);
        return rc;
    }

    const int drafts[3] = {
        copy4 ? copy_drafts[0] : s->glm_mtp_draft,
        copy4 ? copy_drafts[1] : s->glm_mtp_draft2,
        copy4 ? copy_drafts[2] : s->glm_mtp_draft3,
    };
    const int toks[4] = { first_token, drafts[0], drafts[1], drafts[2] };
    s->glm_mtp_have = 0;
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    const bool host_verify_rows = e->backend != DS4_BACKEND_METAL ||
        getenv("DS4_QWEN4_CPU_VERIFY_SELECT") != NULL;
    const bool hold = !copy4 && qwen4_held_wanted_for(s, false, host_verify_rows, false);
    float *rows = NULL;
    if (host_verify_rows) {
        if (!s->qwen4_verify_logits)
            s->qwen4_verify_logits = xmalloc(5u * (size_t)V * sizeof(float));
        rows = s->qwen4_verify_logits;
    }
    const bool held = hold && qwen4_held_take(s, toks, 4u);
    if (!held) ds4_spec_held_drop(&s->spec_held);
    g->snap0_logits_gpu = false;
    g->snap0_valid = qwen4_cycle_start_snapshot(s) && qwen4_graph_ensure_snap0(g) &&
                     qwen4_graph_state_copy0(g, true);
    if (g->snap0_valid) {
        if (!(e->tp.active && e->tp.rank != 0) && !ds4_session_materialize_logits(s)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: pre-verify logits read failed");
            s->checkpoint_valid = false;
            return -1;
        }
        if (!s->qwen4_verify_logits)
            s->qwen4_verify_logits = xmalloc(5u * (size_t)V * sizeof(float));
        memcpy(s->qwen4_verify_logits + (size_t)4u * V, s->logits,
               (size_t)V * sizeof(float));
    }
    if (qwen4_mtp_wide_local(s) && !qwen4_graph_mtp_save_rewind_start(g)) {
        (void)ds4_gpu_wait_committed();
        s->checkpoint_valid = false;
        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: pre-verify predictor snapshot failed");
        return -1;
    }
    ds4_session_discard_deferred_logits(s);
    g->snap_after_first = g->snap_ple_hist != NULL;
    g->snap_after_second = true;
    g->snap_after_third = true;
    g->snap_valid = g->snap2_valid = g->snap3_valid = false;
    g->verify_rows_exact = 4u;
    ds4_gpu_set_verify_rows_exact(4u);
    const bool spec_trace = qwen4_spec_trace();
    const double verify_t0 = spec_trace ? now_sec() : 0.0;
    int32_t row_argmax[4] = {-1, -1, -1, -1};
    const bool ok = held
        ? qwen4_graph_held_stage(g, m, w, toks, 4u, row_argmax, &s->spec_held)
        : qwen4_graph_forward_tokens_select(
              g, m, w, toks, 4u, rows, true, host_verify_rows ? NULL : row_argmax, NULL, NULL, g->layer_start);
    const double verify_done = spec_trace ? now_sec() : 0.0;
    ds4_gpu_set_verify_rows_exact(0u);
    g->verify_rows_exact = 0u;
    g->snap_after_first = g->snap_after_second = g->snap_after_third = false;
    if (!ok) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: T=4 verify failed");
        s->checkpoint_valid = false;
        return -1;
    }

    s->qwen4_spec_cycles++;
    s->qwen4_depth4_cycles++;
    s->qwen4_rewound = false;
    token_vec_push(&s->checkpoint, first_token);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    const bool forced = qwen4_spec_force_accept();
    const bool a1 = (host_verify_rows ? sample_argmax(rows, V) : row_argmax[0]) == drafts[0] || forced;
    const bool a2 = a1 && ((host_verify_rows ? sample_argmax(rows + V, V) : row_argmax[1]) == drafts[1] || forced);
    const bool a3 = a2 && ((host_verify_rows ? sample_argmax(rows + 2u * V, V) : row_argmax[2]) == drafts[2] || forced);
    const uint32_t match_mask = (a1 ? 1u : 0u) | (a2 ? 2u : 0u) | (a3 ? 4u : 0u);
    const uint32_t n_drafts = qwen4_accept_prefix(4u, match_mask);
    if (copy4) {
        s->qwen4_copy_cycles++;
        s->qwen4_copy_proposed += 3u;
        s->qwen4_copy_accepted += n_drafts;
        if (n_drafts == 3u) s->qwen4_copy_full++;
    }
    if (a2) s->qwen4_depth4_accept2++;
    if (a3) s->qwen4_depth4_accept3++;
    if (!copy4) {
        s->qwen4_second_window = (s->qwen4_second_window << 1u) | (a2 ? 1u : 0u);
        if (s->qwen4_second_samples < 8u) s->qwen4_second_samples++;
        qwen4_spec_note_first_draft(s, a1);
        if (a2) s->qwen4_legacy_reject2_streak = 0u;
        else if (a1) s->qwen4_legacy_reject2_streak++;
    }

    const uint32_t live_row = n_drafts;
    double live_read_ms = 0.0;
    if (host_verify_rows) {
        memcpy(s->logits, rows + (size_t)live_row * V, (size_t)V * sizeof(float));
    } else if (getenv("DS4_QWEN4_CPU_SAMPLE_SELECT") != NULL) {
        const double read_t0 = spec_trace ? now_sec() : 0.0;
        if (!qwen4_graph_read_saved_logit_row(g, live_row, s->logits)) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: selected logits read failed");
            s->checkpoint_valid = false;
            return -1;
        }
        if (spec_trace) live_read_ms = 1e3 * (now_sec() - read_t0);
    } else {
        s->qwen4_device_logits_valid = true;
        s->qwen4_device_logits_row = live_row;
        s->qwen4_device_logits_argmax = row_argmax[live_row];
        s->qwen4_device_logits_deferred++;
    }
    if (!host_verify_rows) {
        s->qwen4_spec_gpu_select_cycles++;
        s->qwen4_spec_gpu_select_rows += 4u;
    }
    if (spec_trace) {
        fprintf(stderr, "ds4: spec pos %u token %d T=4 mode=%s drafts %d/%d/%d accepted=%u "
                "select=%s read_rows=%u/4 target_ms=%.3f live_read_ms=%.3f\n",
                pos, first_token, copy4 ? "copy" : "mtp",
                drafts[0], drafts[1], drafts[2], n_drafts,
                host_verify_rows ? "cpu" : (s->qwen4_device_logits_valid ? "gpu-lazy" : "gpu"),
                host_verify_rows ? 4u : (s->qwen4_device_logits_valid ? 0u : 1u),
                1e3 * (verify_done - verify_t0), live_read_ms);
    }

    if (n_drafts < 3u) {
        const bool restored = n_drafts == 0u ? (g->snap_valid && qwen4_graph_state_swap(g)) :
                              n_drafts == 1u ? (g->snap2_valid && qwen4_graph_state_swap2(g)) :
                                                 (g->snap3_valid && qwen4_graph_state_swap3(g));
        if (!restored) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: T=4 rejection restore failed");
            s->checkpoint_valid = false;
            return -1;
        }
        s->checkpoint.len = pos + 1;
    }
    for (uint32_t i = 0; i < n_drafts; i++) token_vec_push(&s->checkpoint, drafts[i]);
    const int parent = host_verify_rows || !s->qwen4_device_logits_valid ?
        sample_argmax(s->logits, V) : row_argmax[live_row];
    int next_tokens[4];
    for (uint32_t i = 0; i < n_drafts; i++) next_tokens[i] = drafts[i];
    next_tokens[n_drafts] = parent;
    const bool keep_mtp = qwen4_mtp_wide_local_at(s, pos);
    const uint32_t prior = qwen4_graph_mtp_prefix_for(g, pos, first_token);
    if (keep_mtp && prior < pos) {
        bool ok = qwen4_graph_mtp_sync_frontier(g, m, w, pos, toks);
        if (!ds4_gpu_wait_committed()) ok = false;
        if (!ok) {
            g->mtp_pos = prior;
            ds4_session_invalidate(s);
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: T=4 predictor prefix sync failed");
            return -1;
        }
    }
    if (keep_mtp && !qwen4_graph_mtp_save_rewind_rows(g, pos, g->R, 0u, n_drafts + 1u)) {
        (void)ds4_gpu_wait_committed();
        s->checkpoint_valid = false;
        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: predictor rewind snapshot failed");
        return -1;
    }
    const bool retained = !keep_mtp || qwen4_graph_mtp_save_frontier(g, g->R, n_drafts, pos + n_drafts);
    const int next_depth = copy4 ? (s->qwen4_depth3_engaged ? 3 : 2) : qwen4_spec_depth(s);
    const uint32_t want_drafts = next_depth >= 4 ? 3u : next_depth == 3 ? 2u : 1u;
    int next_draft = -1;
    if (retained && qwen4_mtp_gpu_chain_possible(g, w)) {
        if (!qwen4_mtp_draft_gpu_chained(s, next_tokens, n_drafts + 1u, pos, parent, want_drafts, g->pos,
                                         hold, exact_sampling, accepted_cap, keep_mtp) && keep_mtp) {
            for (uint32_t i = 1u; i <= n_drafts; i++) g->mtp_rewind_pos[i] = 0;
            if (!qwen4_graph_mtp_keep_rows(g, m, w, g->R, pos, toks, n_drafts + 1u)) {
                s->checkpoint_valid = false;
                if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: T=4 predictor prefix update failed");
                return -1;
            }
        }
    } else if (retained && qwen4_graph_mtp_steps(g, m, w, 0, next_tokens, n_drafts + 1u, pos, true, NULL, &next_draft)) {
        if (keep_mtp) g->mtp_prime_last_token = parent;
        s->glm_mtp_draft = next_draft;
        s->glm_mtp_parent = parent;
        s->glm_mtp_have = 1;
        qwen4_session_extend_drafts(s, next_depth, next_draft, g->pos);
    } else if (keep_mtp) {
        for (uint32_t i = 1u; i <= n_drafts; i++) g->mtp_rewind_pos[i] = 0;
        if (!qwen4_graph_mtp_keep_rows(g, m, w, g->R, pos, toks, n_drafts + 1u)) {
            s->checkpoint_valid = false;
            if (errlen) snprintf(err, errlen, "Qwen3.8 mtp: T=4 predictor prefix update failed");
            return -1;
        }
    }
    if (n_drafts) s->qwen4_spec_accepted++;
    accepted[0] = first_token;
    for (uint32_t i = 0; i < n_drafts; i++) accepted[i + 1u] = drafts[i];
    return (int)n_drafts + 1;
}

static int ds4_session_qwen4_spec_cycle(ds4_session *s, int first_token, float temperature, int top_k,
                                        float top_p, float min_p, uint64_t *rng, bool exact_sampling,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (g->mtp_tp_restore_pending) {
        if (accepted_cap > 1) {
            uint32_t status = qwen4_graph_mtp_has_frontier(g, g->pos) ?
                qwen4_consume_pending_prime(s, first_token, g->pos) : QWEN4_PRIME_ERROR;
            ds4_engine *e = s->engine;
            if (e->tp.active && !ds4_tp_agree_min_u32(e->tp.ctx, &status)) {
                ds4_tp_mark_failed(e->tp.ctx);
                status = QWEN4_PRIME_ERROR;
            }
            if (status == QWEN4_PRIME_READY) {
                g->mtp_tp_restore_pending = false;
            } else if (status == QWEN4_PRIME_ERROR) {
                qwen4_drop_tp_restore_frontier(g);
                payload_set_err(err, errlen, "Qwen3.8 MTP: tensor predictor frontier prime failed");
                s->checkpoint_valid = false;
                return -1;
            }
        }
        if (g->mtp_tp_restore_pending) {
            qwen4_drop_tp_restore_frontier(g);
            if (ds4_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
            accepted[0] = first_token;
            return 1;
        }
    }
    if (!s->engine->glm_mtp_timing && !qwen4_round_log_on())
        return qwen4_spec_cycle_run(s, first_token, temperature, top_k, top_p, min_p, rng, exact_sampling,
                                    accepted, accepted_cap, err, errlen);
    uint64_t gaps = 0, waits = 0;
    (void)ds4_gpu_take_busy_ms();
    (void)ds4_gpu_take_idle_ms(&gaps);
    (void)ds4_gpu_take_wake_ms(&waits);
    const uint64_t rounds = s->qwen4_round_cycles, commits = ds4_gpu_engine_commits(),
                   drafter = s->qwen4_round_drafter_commits;
    const double t0 = now_sec();
    const int rc = qwen4_spec_cycle_run(s, first_token, temperature, top_k, top_p, min_p, rng, exact_sampling,
                                        accepted, accepted_cap, err, errlen);
    ds4_qwen4_cycle_split *sp = &s->qwen4_cycle_split[s->qwen4_round_cycles != rounds];
    sp->cycles++;
    sp->wall_ms += 1e3 * (now_sec() - t0);
    sp->busy_ms += ds4_gpu_take_busy_ms();
    sp->idle_ms += ds4_gpu_take_idle_ms(&gaps);
    sp->gaps += gaps;
    sp->wake_ms += ds4_gpu_take_wake_ms(&waits);
    sp->waits += waits;
    sp->commits += ds4_gpu_engine_commits() - commits + s->qwen4_round_drafter_commits - drafter;
    return rc;
}

static int qwen4_pipeline_cycle(ds4_session *s, int first_token, int *accepted, int accepted_cap,
                                char *err, size_t errlen) {
    const int cap = accepted_cap > (int)DS4_QWEN4_MTP_MAX_DRAFTS + 1 ? (int)DS4_QWEN4_MTP_MAX_DRAFTS + 1
                                                                     : accepted_cap;
    const int rc = ds4_spec_pipeline_cycle(s, first_token, s->qwen4_graph.ctx_cap, accepted, cap, err, errlen);
    if (rc > 0) {
        s->mtp_draft_valid = false;
        s->qwen4_rewound = false;
    }
    return rc;
}
#endif
#endif
#ifdef DS4_HAS_QWEN4_GPU
bool ds4_session_qwen4_mtp_ready(const ds4_session *s) {
    return s && s->engine && ds4_session_is_qwen4(s) && s->qwen4_graph_ready &&
           s->engine->glm_mtp && DS4_N_NEXTN_PREDICT != 0 &&
           s->qwen4_graph.snap_ple_hist != NULL;
}

int ds4_session_qwen4_verify_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen) {
    if (!s || !ds4_session_is_qwen4(s) || !s->qwen4_graph_ready || !toks ||
        keep < 1u || keep > rows) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify commit: %u of %u rows is not a block", keep, rows);
        return 1;
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (rows != s->qwen4_dist_verify_rows) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify commit: %u rows were verified, %u committed",
                             s->qwen4_dist_verify_rows, rows);
        return 1;
    }
    s->qwen4_dist_verify_rows = 0;
    bool ok = true;
    if (keep < rows) {
        ok = keep == 1u ? (g->snap_valid && qwen4_graph_state_swap(g)) :
             keep == 2u ? (g->snap2_valid && qwen4_graph_state_swap2(g)) :
                          (g->snap3_valid && qwen4_graph_state_swap3(g));
    }
    if (ok && g->pos != pos + keep) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify commit: position %u after keeping %u of %u rows at %u",
                             g->pos, keep, rows, pos);
        ok = false;
    }
    if (!ok) {
        if (errlen && !err[0]) snprintf(err, errlen, "Qwen3.8 verify commit: putting back the state after %u of %u rows failed", keep, rows);
        s->checkpoint_valid = false;
        return 1;
    }
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    s->qwen4_rewound = false;
    qwen4_spec_note_first_draft(s, keep >= 2u);
    if (rows >= 3u) {
        s->qwen4_second_window = (s->qwen4_second_window << 1u) | (keep >= 3u ? 1u : 0u);
        if (s->qwen4_second_samples < 8u) s->qwen4_second_samples++;
    }
    return 0;
}

int ds4_session_qwen4_verify_judge(ds4_session *s, const int *toks, uint32_t rows,
                                   uint32_t *keep, int *parent, float *rows_buf, int vocab,
                                   char *err, size_t errlen) {
    if (!s || !ds4_session_is_qwen4(s) || !s->qwen4_graph_ready || !toks || !keep || !parent ||
        !rows_buf || rows < 2u || rows > 4u || vocab != (int)DS4_N_VOCAB ||
        !s->qwen4_verify_argmax_valid || s->qwen4_dist_verify_rows != rows) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify judge: no argmax of %u rows to judge", rows);
        return 1;
    }
    uint32_t a = 0;
    while (a + 1u < rows && toks[a + 1u] == s->qwen4_verify_argmax[a] &&
           !vocab_token_is_generation_stop(&s->engine->vocab, toks[a + 1u])) a++;
    *keep = a + 1u;
    *parent = s->qwen4_verify_argmax[a];
    if (*parent < 0 || *parent >= (int)DS4_N_VOCAB ||
        !qwen4_graph_read_saved_logit_row(&s->qwen4_graph, a, rows_buf + (size_t)a * (size_t)vocab)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify judge: the kept row's logits did not read");
        return 1;
    }
    s->qwen4_verify_argmax_valid = false;
    return 0;
}

int ds4_session_qwen4_stage_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                  int parent, int *drafts, uint32_t *n_drafts,
                                  char *err, size_t errlen) {
    if (n_drafts) *n_drafts = 0;
    if (!ds4_session_qwen4_mtp_ready(s) || s->qwen4_graph.mtp_R == NULL || !toks ||
        keep < 1u || keep > 4u || parent < 0 || parent >= (int)DS4_N_VOCAB || !drafts || !n_drafts) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 draft: this stage has no predictor");
        return 1;
    }
    ds4_engine *e = s->engine;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (g->mtp_prefix_unverified) return 0;
    if (!qwen4_graph_claim_shared(g)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 draft: waiting for the shared workspace failed");
        return 1;
    }
    const bool carry = qwen4_mtp_payload_frontier(s, pos);
    if (g->mtp_prime_last_valid && !carry) {
        g->mtp_prefix_unverified = true;
        g->mtp_prime_last_valid = false;
        return 0;
    }
    if (carry) {
        const qwen4_prime_status status = qwen4_prepare_pending_prime(g);
        if (status != QWEN4_PRIME_READY) {
            g->mtp_prime_last_valid = false;
            g->mtp_prefix_unverified = true;
            if (status == QWEN4_PRIME_REFUSED) return 0;
            payload_set_err(err, errlen, "Qwen3.8 draft: predictor scratch synchronization failed");
            return 1;
        }
    }
    g->mtp_prime_last_valid = carry;
    if (carry && (!qwen4_graph_mtp_sync_frontier(g, &e->model, &e->weights, pos, toks) ||
                  !qwen4_graph_mtp_save_frontier(g, g->R, keep - 1u, pos + keep - 1u))) {
        (void)ds4_gpu_wait_committed();
        g->mtp_prime_last_valid = false;
        g->mtp_prefix_unverified = true;
        if (errlen) snprintf(err, errlen, "Qwen3.8 draft: the predictor frontier update failed");
        return 1;
    }
    int next[4];
    for (uint32_t i = 0; i + 1u < keep; i++) next[i] = toks[i + 1u];
    next[keep - 1u] = parent;
    int draft = -1;
    if (!qwen4_graph_mtp_steps(g, &e->model, &e->weights, 0, next, keep, pos, true, NULL, &draft)) {
        if (carry) {
            (void)ds4_gpu_wait_committed();
            g->mtp_prime_last_valid = false;
            g->mtp_prefix_unverified = true;
        }
        if (errlen) snprintf(err, errlen, "Qwen3.8 draft: the predictor step failed");
        return 1;
    }
    if (carry) g->mtp_prime_last_token = parent;
    drafts[0] = draft;
    *n_drafts = 1;
    if (g->pos + 1u < g->ctx_cap) {
        int draft2 = -1;
        if (qwen4_graph_mtp_chain_step(g, &e->model, &e->weights, draft, g->pos, &draft2)) {
            drafts[1] = draft2;
            *n_drafts = 2;
            int draft3 = -1;
            if (g->pos + 2u < g->ctx_cap &&
                qwen4_graph_mtp_chain_step(g, &e->model, &e->weights, draft2, g->pos + 1u, &draft3)) {
                drafts[2] = draft3;
                *n_drafts = 3;
            }
        }
    }
    return 0;
}
#endif
#ifdef DS4_HAS_QWEN4_GPU
#else
bool ds4_session_qwen4_mtp_ready(const ds4_session *s) { (void)s; return false; }

int ds4_session_qwen4_verify_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen) {
    (void)s; (void)pos; (void)toks; (void)keep; (void)rows;
    if (errlen) snprintf(err, errlen, "Qwen3.8 GPU support is not compiled in");
    return 1;
}

int ds4_session_qwen4_verify_judge(ds4_session *s, const int *toks, uint32_t rows,
                                   uint32_t *keep, int *parent, float *rows_buf, int vocab,
                                   char *err, size_t errlen) {
    (void)s; (void)toks; (void)rows; (void)keep; (void)parent; (void)rows_buf; (void)vocab;
    if (errlen) snprintf(err, errlen, "Qwen3.8 GPU support is not compiled in");
    return 1;
}

int ds4_session_qwen4_stage_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                  int parent, int *drafts, uint32_t *n_drafts,
                                  char *err, size_t errlen) {
    (void)s; (void)pos; (void)toks; (void)keep; (void)parent; (void)drafts;
    if (n_drafts) *n_drafts = 0;
    if (errlen) snprintf(err, errlen, "Qwen3.8 GPU support is not compiled in");
    return 1;
}
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_tp_spec_failed(ds4_session *s, char *err, size_t errlen) {
    if (!ds4_tp_failed(s->engine->tp.ctx)) return false;
    s->checkpoint_valid = false;
    if (err && errlen) snprintf(err, errlen, "Qwen3.8 MTP: tensor-parallel transport or draft agreement failed");
    return true;
}

static int ds4_session_qwen4_tp_leader_cycle(ds4_session *s, int first_token,
                                             float temperature, int top_k,
                                             float top_p, float min_p, uint64_t *rng,
                                             int *accepted, int accepted_cap,
                                             char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    const bool sampled = e->dspark_exact_sampling && rng && temperature > 0.0f;
    const bool start_snapshot = qwen4_cycle_start_snapshot(s);
    int cap = accepted_cap > DS4_QWEN4_TP_SPEC_CAP ? DS4_QWEN4_TP_SPEC_CAP : accepted_cap;
    if (cap < 1) cap = 1;
    if (cap == 1 && s->qwen4_graph.mtp_tp_restore_pending) {
        if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    if (start_snapshot && !ds4_session_materialize_logits(s)) {
        snprintf(err, errlen, "tp: the workers' vocabulary slices did not arrive before a cycle");
        return -1;
    }
    const uint32_t flags = (sampled ? DS4_TP_SPEC_LEADER_JUDGES : 0u) |
                           (start_snapshot ? DS4_TP_SPEC_START_SNAPSHOT : 0u);
    if (ds4_session_tp_leader(s) &&
        !ds4_tp_send_glm_mtp(e->tp.ctx, s->tp_session_id, ++e->tp.eval_seq, first_token, cap, flags)) {
        snprintf(err, errlen, "tp: worker eval send failed");
        return -1;
    }
    const ds4_spec_sampling sp = {
        .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
    };
    if (sampled) s->spec_sampling = &sp;
    const int rc = ds4_session_qwen4_spec_cycle(s, first_token, temperature, top_k, top_p,
                                                min_p, rng, sampled, accepted, cap, err, errlen);
    s->spec_sampling = NULL;
    if (qwen4_tp_spec_failed(s, err, errlen)) return -1;
    return ds4_session_glm_tp_leader_confirm(s, rc, "Qwen3.8 MTP", err, errlen);
}

static int qwen4_family_worker_cycle(ds4_session *s, int token, int limit,
                                     char *err, size_t errlen) {
    if (s && s->engine && s->engine->tp.active && s->engine->tp.rank != 0 &&
        s->checkpoint_valid &&
        s->engine->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && s->qwen4_graph_ready &&
        !s->qwen4_graph.mtp_prefix_unverified &&
        token >= 0 && token < (int)DS4_N_VOCAB &&
        limit >= 1 && limit <= DS4_QWEN4_TP_SPEC_CAP) {
        int accepted[DS4_QWEN4_TP_SPEC_CAP];
        const int rc = ds4_session_qwen4_spec_cycle(s, token, 0.0f, 0, 0.0f, 0.0f, NULL, s->tp_leader_judges,
                                                    accepted, limit, err, errlen);
        return qwen4_tp_spec_failed(s, err, errlen) ? -1 : rc;
    }
    return -2;
}
#endif
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
static void qwen4_family_stage_read_ahead(ds4_session *s, uint32_t pos0, const int *tokens, uint32_t rows,
                                          uint32_t next_rows) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready || g->pos != pos0 || g->layer_start != 0u || !g->owns_ple ||
        next_rows > g->cap_tokens)
        return;
    struct qwen4_slice_ahead *a = g->slice_ahead;
    if (!a) {
        if (!(a = g->slice_ahead = calloc(1, sizeof(*a)))) return;
        ds4_rows_ahead_pair_bind(&a->pair, &a->jobs[0].ahead, &a->jobs[1].ahead);
    }
    const unsigned j = ds4_rows_ahead_pair_claim(&a->pair, pos0);
    if (a->cap[j] < next_rows) {
        float *grown_rows = realloc(a->jobs[j].rows, (size_t)next_rows * DS4_N_EMBD * sizeof(float));
        if (grown_rows) a->jobs[j].rows = grown_rows;
        int *grown_tokens = realloc(a->tokens[j], (size_t)next_rows * sizeof(int));
        if (grown_tokens) a->tokens[j] = grown_tokens;
        if (!grown_rows || !grown_tokens) return;
        a->cap[j] = next_rows;
    }
    int prev[DS4_MAX_PLE_NGRAM];
    uint32_t ids[DS4_MAX_PLE_HEADS];
    memcpy(prev, g->ple_prev, sizeof(prev));
    for (uint32_t t = 0; t < rows; t++)
        if (!qwen4_ple_step(tokens[t], prev, ids)) return;
    memcpy(a->tokens[j], tokens + rows, (size_t)next_rows * sizeof(int));
    qwen4_ngram_prefetch_start(&a->jobs[j], &s->engine->model, a->tokens[j], next_rows, prev);
    ds4_rows_ahead_pair_arm(&a->pair, j, pos0 + rows, a->jobs[j].error == 0);
}

static void qwen4_slice_ahead_take(ds4_qwen4_gpu_graph *g, uint32_t pos0, uint32_t rows) {
    struct qwen4_slice_ahead *a = g->slice_ahead;
    const unsigned taken = a ? ds4_rows_ahead_pair_take(&a->pair, pos0) : 0u;
    for (unsigned j = 0; j < 2; j++) {
        if (!(taken & (1u << j))) continue;
        if (a->jobs[j].ahead.count == rows && qwen4_ngram_prefetch_wait(&a->jobs[j])) {
            g->prefetched_ngrams = a->jobs[j].rows;
            g->prefetched_ngram_tokens = rows;
        } else {
            ds4_rows_ahead_join(&a->jobs[j].ahead, true);
        }
    }
}
#endif
static int qwen4_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->qwen4_graph_ready) {
        if (errlen) snprintf(err, errlen, "%s Qwen3.8 graph is not initialized",
                             ds4_backend_name(e->backend));
        return 1;
    }
    const bool upper = input_hc && layer_start > g->layer_start && layer_end == g->layer_end;
    if ((layer_start != g->layer_start && !upper) || layer_end != g->layer_end) {
        if (errlen) snprintf(err, errlen,
                             "requested Qwen3.8 layer slice %u:%u does not match loaded slice %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        s->checkpoint_valid = false;
        return 1;
    }
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen,
                             "Qwen3.8 layer-slice position mismatch: have %u want %u",
                             g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (n_tokens == 0) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 layer-slice chunk is empty");
        return 1;
    }
    if (s->slice_in_halves && n_tokens > s->prefill_cap) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 takes bfloat rows one chunk at a time");
        return 1;
    }
    g->rows_in_halves = s->slice_in_halves;
    g->rows_out_halves_ok = s->slice_out_halves_ok && n_tokens <= s->prefill_cap;
    g->rows_out_halves = false;
    g->vis_spans = s->sync_images;
    g->vis_span_count = s->sync_image_count;
    const uint32_t hc_dim = DS4_N_EMBD * DS4_N_HC;
    const bool verify = s->dist_verify_rows != 0 && s->dist_verify_rows == n_tokens &&
                        n_tokens >= 2u && n_tokens <= 4u && n_tokens <= s->prefill_cap;
    if (verify && !qwen4_graph_verify_begin(g, n_tokens)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 verify: saving the state failed");
        s->checkpoint_valid = false;
        return 1;
    }
    s->qwen4_dist_verify_rows = verify ? n_tokens : 0u;
    s->qwen4_verify_argmax_valid = false;
    const bool gpu_judge = verify && output_logits && g->verify_argmax && g->snap_logits &&
                           !s->dist_verify_sampled;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    if (layer_start == 0u && !input_hc && n_tokens <= s->prefill_cap) qwen4_slice_ahead_take(g, pos0, n_tokens);
#endif
    bool upper_prime = upper && !verify && !g->mtp_prefix_unverified && qwen4_mtp_prime_enabled() &&
        e->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && g->mtp_R &&
        (g->tp_world <= 1u || (g->tp_rank == 0u && qwen4_graph_tp_leader_alone_ok(g))) &&
        g->layer_start == 0u;
    if (upper_prime && pos0 > 0u) {
        const uint32_t prior = qwen4_graph_mtp_prefix_for(g, pos0, tokens[0]);
        g->mtp_pos = prior;
        g->mtp_last_rows = 0;
        bool synced = qwen4_graph_claim_shared(g) &&
                      qwen4_graph_mtp_sync_frontier(g, &e->model, &e->weights, pos0, tokens);
        if (!ds4_gpu_wait_committed()) synced = false;
        if (!synced) {
            g->mtp_pos = prior;
            g->mtp_prime_last_valid = false;
            g->mtp_prefix_unverified = true;
            upper_prime = false;
        } else if (g->mtp_prime_last_valid && g->mtp_prime_last_pos == pos0 - 1u) {
            g->mtp_prime_last_token = tokens[0];
        }
    }
    uint32_t done = 0;
    while (done < n_tokens) {
        const uint32_t remaining = n_tokens - done;
        const uint32_t chunk = remaining > s->prefill_cap ? s->prefill_cap : remaining;
        const uint32_t chunk_pos = pos0 + done;
        const int after = done + chunk < n_tokens ? tokens[done + chunk]
                        : s->slice_next_known ? s->slice_next_token : -1;
        const uint32_t prime_rows = after >= 0 ? chunk : (chunk > 0u ? chunk - 1u : 0u);
        bool do_prime = upper_prime && g->mtp_pos == chunk_pos;
        if (do_prime && prime_rows > g->mtp_prime_rows_cap && g->mtp_prime_rows_cap &&
            !ds4_gpu_wait_committed()) {
            g->rows_in_halves = g->rows_out_halves_ok = false;
            if (errlen) snprintf(err, errlen, "Qwen3.8 layer-slice: pending predictor work failed");
            s->checkpoint_valid = false;
            return 1;
        }
        if (do_prime && !qwen4_graph_mtp_prefill_reserve(g, prime_rows, true)) {
            g->mtp_prime_last_valid = false;
            g->mtp_prefix_unverified = true;
            do_prime = upper_prime = false;
        }
        const float *chunk_input = input_hc ? input_hc + (uint64_t)done * hc_dim : NULL;
        float *chunk_output = output_hc ? output_hc + (uint64_t)done * hc_dim : NULL;
        float *chunk_logits = (output_logits && done + chunk >= n_tokens && !gpu_judge) ? logits : NULL;
        const bool chunk_ok = qwen4_graph_forward_tokens_select(g, &e->model, &e->weights, tokens + done, chunk,
                                                                chunk_logits,
                                                                gpu_judge || (verify && chunk_logits != NULL),
                                                                gpu_judge ? s->qwen4_verify_argmax : NULL,
                                                                chunk_input, chunk_output, layer_start);
        g->prefetched_ngrams = NULL;
        g->prefetched_ngram_tokens = 0;
        if (!chunk_ok) {
            g->rows_in_halves = g->rows_out_halves_ok = false;
            if (verify) qwen4_graph_verify_end(g);
            if (errlen) snprintf(err, errlen, "%s Qwen3.8 layer-slice forward failed",
                                 ds4_backend_name(e->backend));
            s->checkpoint_valid = false;
            return 1;
        }
        if (do_prime) {
            bool pok = true;
            if (done + chunk < n_tokens) {
                pok = qwen4_graph_mtp_prime_rows(g, &e->model, &e->weights, g->R, 0u,
                                                 tokens + done + 1, chunk, chunk_pos) &&
                      qwen4_graph_mtp_save_frontier(g, g->R, chunk - 1u, chunk_pos + chunk - 1u);
                if (pok) g->mtp_prime_last_token = after;
            } else {
                if (chunk > 1u)
                    pok = qwen4_graph_mtp_prime_rows(g, &e->model, &e->weights, g->R, 0u,
                                                     tokens + done + 1, chunk - 1u, chunk_pos);
                if (pok)
                    pok = qwen4_graph_mtp_save_frontier(g, g->R, chunk - 1u, chunk_pos + chunk - 1u);
                if (pok && after >= 0) {
                    if (!ds4_gpu_wait_committed()) pok = false;
                    else {
                        pok = qwen4_graph_mtp_prime_rows(g, &e->model, &e->weights, g->mtp_prime_last_R, 0u,
                                                         &after, 1u, chunk_pos + chunk - 1u);
                        if (pok) g->mtp_prime_last_token = after;
                    }
                }
            }
            if (!ds4_gpu_wait_committed() || !pok) {
                g->mtp_pos = chunk_pos;
                g->mtp_prime_last_valid = false;
                g->rows_in_halves = g->rows_out_halves_ok = false;
                if (errlen) snprintf(err, errlen, "Qwen3.8 layer-slice: predictor prime failed");
                s->checkpoint_valid = false;
                return 1;
            }
        } else if (upper && !verify) {
            g->mtp_prime_last_valid = false;
            g->mtp_prefix_unverified = true;
        }
        done += chunk;
    }
    s->slice_out_halves = g->rows_out_halves;
    g->rows_in_halves = g->rows_out_halves_ok = false;
    if (verify) qwen4_graph_verify_end(g);
    s->qwen4_verify_argmax_valid = gpu_judge;
    g->vis_spans = NULL;
    g->vis_span_count = 0;
    ds4_session_slice_commit_timeline(s, tokens, n_tokens);
    return 0;
}
#endif
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    int start = 0;
    s->glm_mtp_have = 0;
    if (qwen4_round_log_on()) memset(s->qwen4_cycle_split, 0, sizeof(s->qwen4_cycle_split));
    s->glm_mtp_have2 = false;
    s->glm_mtp_have3 = false;
    if (s->checkpoint_valid &&
        s->qwen4_graph.pos == (uint32_t)s->checkpoint.len &&
        (!s->qwen4_rewound || prompt->len > s->checkpoint.len) &&
        prompt->len >= s->checkpoint.len &&
        ds4_tokens_starts_with(prompt, &s->checkpoint)) {
        start = s->checkpoint.len;
    } else {
        qwen4_graph_reset(&s->qwen4_graph);
        qwen4_spec_reset_depth_state(s);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
    }
    s->sync_start = start;
    qwen4_graph_prefill_snap_begin(&s->qwen4_graph, (uint32_t)prompt->len);
    for (int i = start; i < prompt->len; i++) {
        if (prompt->v[i] < 0 || prompt->v[i] >= (int)DS4_N_VOCAB) {
            snprintf(err, errlen, "token id %d at position %d is outside the vocabulary", prompt->v[i], i);
            return 1;
        }
    }
    ds4_qwen4_gpu_graph *pg = &s->qwen4_graph;
    bool keep_mtp = qwen4_mtp_wide_local(s);
    if (keep_mtp && start > 0 && start < prompt->len &&
        !qwen4_mtp_wide_prepare_token(s, 0, prompt->v[start], false)) {
        pg->mtp_prefix_unverified = true;
        keep_mtp = false;
    }
    const bool leader_prime = !pg->mtp_prefix_unverified && qwen4_mtp_prime_enabled() &&
        e->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && pg->mtp_R &&
        (pg->tp_world <= 1u || !qwen4_graph_tp_leader_alone_ok(pg) || pg->tp_rank == 0u) &&
        pg->layer_start == 0u;
    bool synced_frontier = false;
    if (keep_mtp && start > 0 && start < prompt->len) {
        const uint32_t pos = (uint32_t)start;
        const uint32_t prior = qwen4_graph_mtp_prefix_for(pg, pos, prompt->v[start]);
        pg->mtp_pos = prior;
        pg->mtp_last_rows = 0;
        bool ok = qwen4_graph_claim_shared(pg) &&
                  qwen4_graph_mtp_sync_frontier(pg, &e->model, &e->weights, pos, prompt->v + start);
        if (!ds4_gpu_wait_committed()) ok = false;
        if (!ok) {
            pg->mtp_pos = prior;
            if (errlen) snprintf(err, errlen, "Qwen3.8 prefill: predictor prefix sync failed");
            s->checkpoint_valid = false;
            return 1;
        }
        if (pg->mtp_prime_last_valid && pg->mtp_prime_last_pos == pos - 1u)
            pg->mtp_prime_last_token = prompt->v[start];
    } else if (!keep_mtp && start > 0 && start < prompt->len && leader_prime) {
        const uint32_t pos = (uint32_t)start;
        const uint32_t prior = qwen4_graph_mtp_prefix_for(pg, pos, prompt->v[start]);
        if (prior < pos && pos - prior == 1u && pg->mtp_prime_last_valid && pg->mtp_prime_last_pos == prior) {
            pg->mtp_pos = prior;
            pg->mtp_last_rows = 0;
            const bool alone = pg->tp_world > 1u;
            if (alone) qwen4_graph_tp_world_alone(pg, true);
            const qwen4_prime_status status = qwen4_consume_pending_prime(s, prompt->v[start], pos);
            if (alone) qwen4_graph_tp_world_alone(pg, false);
            if (status == QWEN4_PRIME_READY) {
                pg->mtp_tp_restore_pending = false;
                synced_frontier = true;
            } else if (status == QWEN4_PRIME_REFUSED) {
                qwen4_drop_tp_restore_frontier(pg);
                pg->mtp_prime_last_valid = false;
                pg->mtp_prefix_unverified = true;
            } else {
                pg->mtp_pos = prior;
                qwen4_drop_tp_restore_frontier(pg);
                pg->mtp_prime_last_valid = false;
                if (errlen) snprintf(err, errlen, "Qwen3.8 prefill: predictor prefix sync failed");
                s->checkpoint_valid = false;
                return 1;
            }
        } else if (prior == pos) {
            if (pg->mtp_tp_restore_pending) pg->mtp_tp_restore_pending = false;
            synced_frontier = pg->mtp_prime_last_valid && pg->mtp_prime_last_pos == pos - 1u;
        }
    }
    s->qwen4_graph.vis_spans = s->sync_images;
    s->qwen4_graph.vis_span_count = s->sync_image_count;
    if (!keep_mtp && start < prompt->len) {
        qwen4_drop_tp_restore_frontier(&s->qwen4_graph);
        if (!synced_frontier) s->qwen4_graph.mtp_prime_last_valid = false;
    }
    s->qwen4_graph.dump_prompt_rows = true;
    int prefill_rc = 0;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    qwen4_ngram_prefetch_job ngram_jobs[2] = {{0}};
    unsigned ngram_job = 0;
    const char *prefetch_env = getenv("DS4_QWEN4_NGRAM_PREFETCH");
    const uint32_t chunk_cap = s->qwen4_graph.cap_tokens;
    const uint32_t prompt_rem = prompt->len > start ? (uint32_t)(prompt->len - start) : 0u;
    const uint32_t first_count = prompt_rem < chunk_cap ? prompt_rem : chunk_cap;
    const bool tp_rows_home = s->qwen4_graph.tp_world > 1u && ds4_tp_prefill_rows_home();
    const bool prefetch_ngrams = !qwen4_ngram_gpu_table_ready(e) &&
        chunk_cap > 0u && s->qwen4_graph.layer_start == 0u &&
        s->qwen4_graph.owns_ple &&
        (prefetch_env ? !strcmp(prefetch_env, "1") :
         chunk_cap >= 1024u && (qwen4_decode_trunk(&e->model, &e->weights) ||
                                qwen4_measured_trunk(&e->model, &e->weights) ||
                                tp_rows_home)) &&
        (tp_rows_home ? prompt_rem > chunk_cap : prompt_rem >= 1024u);
    const bool first_chunk_ahead = prefetch_ngrams && !tp_rows_home;
    if (prefetch_ngrams) {
        if ((size_t)chunk_cap > SIZE_MAX / sizeof(float) / DS4_N_EMBD) {
            snprintf(err, errlen, "Qwen3.8 n-gram prefetch size overflow");
            prefill_rc = 1;
        }
        for (unsigned j = 0; !prefill_rc && j < 2; j++) {
            ngram_jobs[j].rows = malloc((size_t)chunk_cap * DS4_N_EMBD * sizeof(float));
            if (!ngram_jobs[j].rows) {
                snprintf(err, errlen, "Qwen3.8 n-gram prefetch allocation failed");
                prefill_rc = 1;
            }
        }
        if (prefill_rc) s->checkpoint_valid = false;
        else if (first_chunk_ahead && first_count > 0u)
            qwen4_ngram_prefetch_start(&ngram_jobs[0], &e->model, prompt->v + start,
                                       first_count, s->qwen4_graph.ple_prev);
    }
#endif
    for (int i = start; prefill_rc == 0 && i < prompt->len;) {
        if (ds4_session_cancelled(s)) {
            snprintf(err, errlen, "interrupted");
            s->checkpoint_valid = s->checkpoint.len > 0;
            prefill_rc = DS4_SESSION_SYNC_INTERRUPTED;
            break;
        }
        uint32_t chunk = (uint32_t)(prompt->len - i);
        if (chunk > s->qwen4_graph.cap_tokens) chunk = s->qwen4_graph.cap_tokens;
        ds4_qwen4_gpu_graph *cg = &s->qwen4_graph;
        const bool last = i + (int)chunk == prompt->len;
        const uint32_t prime_rows = last ? chunk - 1u : chunk;
        bool prime = !cg->mtp_prefix_unverified && qwen4_mtp_prime_enabled() &&
            e->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && cg->mtp_R &&
            (cg->tp_world <= 1u || !qwen4_graph_tp_leader_alone_ok(cg) || cg->tp_rank == 0u) &&
            cg->layer_start == 0u && cg->mtp_pos == (uint32_t)i;
        if (prime && prime_rows > cg->mtp_prime_rows_cap && cg->mtp_prime_rows_cap &&
            !ds4_gpu_wait_committed()) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 prefill: pending predictor work failed at token %d", i);
            s->checkpoint_valid = false;
            prefill_rc = 1;
            break;
        }
        if (prime && !qwen4_graph_mtp_prefill_reserve(cg, prime_rows, true)) {
            cg->mtp_prime_last_valid = false;
            cg->mtp_prefix_unverified = true;
            prime = keep_mtp = false;
        }
        s->checkpoint_valid = false;
        ds4_session_discard_deferred_logits(s);
#ifdef DS4_HAS_QWEN4_METAL
        if (s->qwen4_graph.tp_world > 1u && chunk >= 2u * QWEN4_ROWS_MIN && ds4_rows_follow_on()) {
            const ds4_rows_follow_family family = {
                .world = s->qwen4_graph.tp_world, .rank = s->qwen4_graph.tp_rank, .n_expert = DS4_N_EXPERT,
                .tail_rank = s->qwen4_graph.tp_world - 1u,
                .rank_floor_rows = QWEN4_ROWS_MIN + QWEN4_ROWS_ALIGN,
                .tail_floor_rows = QWEN4_ROWS_MIN + QWEN4_ROWS_ALIGN,
            };
            uint32_t agreed = chunk;
            if (!ds4_rows_follow_chunk(&family, &agreed) || agreed != chunk) {
                snprintf(err, errlen, "Qwen3.8 prefill plan was not agreed at token %d", i);
                prefill_rc = 1;
                break;
            }
        }
#endif
        ds4_helper_carried c;
        const bool carried = ds4_session_helper_take_carried(s, (uint32_t)i, chunk, cg->layer_start, cg->layer_end,
                                                             true, &c);
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
        g_qwen4_chunk_ngram_defer.active = false;
        if (prefetch_ngrams) {
            int prev[DS4_MAX_PLE_NGRAM];
            qwen4_ngram_prefetch_job *ready = &ngram_jobs[ngram_job];
            const int next = i + (int)chunk;
            uint32_t next_count = 0u;
            if (next < prompt->len) {
                next_count = (uint32_t)(prompt->len - next);
                if (next_count > chunk_cap) next_count = chunk_cap;
            }
            if (first_chunk_ahead && i == start && !carried && cg->tp_world <= 1u &&
                ready->ahead.count == chunk) {
                g_qwen4_chunk_ngram_defer = (qwen4_chunk_ngram_defer){
                    .ready = ready,
                    .next_job = next < prompt->len ? &ngram_jobs[ngram_job ^ 1u] : NULL,
                    .next_model = &e->model,
                    .next_tokens = next < prompt->len ? prompt->v + next : NULL,
                    .next_count = next_count,
                    .active = true,
                };
            } else if (first_chunk_ahead || i > start) {
                if (!qwen4_ngram_prefetch_wait(ready)) {
                    snprintf(err, errlen, "Qwen3.8 n-gram prefetch failed at token %d: %s",
                             i, strerror(ready->error));
                    prefill_rc = 1;
                    break;
                }
                memcpy(prev, ready->prev, sizeof(prev));
                s->qwen4_graph.prefetched_ngrams = ready->rows;
                s->qwen4_graph.prefetched_ngram_tokens = ready->ahead.count;
                if (next_count > 0u) {
                    qwen4_ngram_prefetch_start(&ngram_jobs[ngram_job ^ 1u], &e->model,
                                               prompt->v + next, next_count, prev);
                }
            } else {
                uint32_t ids[DS4_MAX_PLE_HEADS];
                memcpy(prev, s->qwen4_graph.ple_prev, sizeof(prev));
                bool hashed = true;
                for (uint32_t t = 0; hashed && t < chunk; t++) hashed = qwen4_ple_step(prompt->v[i + (int)t], prev, ids);
                if (!hashed) {
                    snprintf(err, errlen, "Qwen3.8 n-gram hash refused a token at %d: %s", i, strerror(EINVAL));
                    prefill_rc = 1;
                    break;
                }
                if (next_count > 0u) {
                    qwen4_ngram_prefetch_start(&ngram_jobs[ngram_job ^ 1u], &e->model,
                                               prompt->v + next, next_count, prev);
                }
            }
        }
#endif
        s->qwen4_graph.tp_prefill_chunk = chunk > 1u && !ds4_tp_rows_take_flag_gate(chunk);
        cg->rows_in_halves = carried && c.halves;
        const bool chunk_ok = carried
            ? qwen4_family_stage_import_lower(s, c.first, (uint32_t)i, chunk, c.lower, err, errlen) == 0 &&
              qwen4_graph_forward_tokens_select(cg, &e->model, &e->weights, prompt->v + i, chunk, s->logits, false,
                                                NULL, c.rows, NULL, c.first)
            : qwen4_graph_forward_tokens(cg, &e->model, &e->weights, prompt->v + i, chunk, s->logits, false);
        cg->rows_in_halves = false;
        s->qwen4_graph.tp_prefill_chunk = false;
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
        g_qwen4_chunk_ngram_defer.active = false;
        s->qwen4_graph.prefetched_ngrams = NULL;
        s->qwen4_graph.prefetched_ngram_tokens = 0;
        ngram_job ^= 1u;
#endif
        if (!chunk_ok) {
            cg->mtp_prime_last_valid = false;
            snprintf(err, errlen, "Qwen3.8 prefill failed at token %d", i);
            s->checkpoint_valid = false;
            prefill_rc = 1;
            break;
        }
        const bool primed = prime && (cg->tp_world <= 1u || cg->tp_stream_whole);
        if (primed) {
            const bool alone = cg->tp_world > 1u;
            if (alone) qwen4_graph_tp_world_alone(cg, true);
            bool pok = qwen4_graph_mtp_prime_rows(cg, &e->model, &e->weights, cg->R, 0u,
                                                 prompt->v + i + 1, prime_rows, (uint32_t)i);
            if (pok) {
                const uint32_t end = (uint32_t)i + chunk;
                pok = qwen4_graph_mtp_save_frontier(cg, cg->R, chunk - 1u, end - 1u);
                if (pok && !last) cg->mtp_prime_last_token = prompt->v[end];
            }
            if (alone) qwen4_graph_tp_world_alone(cg, false);
            if (!ds4_gpu_wait_committed() || !pok) {
                cg->mtp_pos = (uint32_t)i;
                cg->mtp_prime_last_valid = false;
                if (errlen) snprintf(err, errlen, "Qwen3.8 prefill: predictor prime failed at token %d", i);
                s->checkpoint_valid = false;
                prefill_rc = 1;
                break;
            }
        } else {
            cg->mtp_prime_last_valid = false;
        }
        for (uint32_t j = 0; j < chunk; j++) token_vec_push(&s->checkpoint, prompt->v[i + (int)j]);
        i += (int)chunk;
        s->checkpoint_valid = true;
        s->logits_behind = false;
        s->qwen4_rewound = false;
        s->mtp_draft_valid = false;
        qwen4_graph_prefill_snap_boundary(cg, s->logits, (uint32_t)i,
                                          (primed && qwen4_mtp_wide_configured(s)) ? cg->R : NULL, chunk - 1u);
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
    }
#if defined(__APPLE__) && defined(DS4_HAS_QWEN4_GPU)
    s->qwen4_graph.prefetched_ngrams = NULL;
    s->qwen4_graph.prefetched_ngram_tokens = 0;
    qwen4_ngram_prefetch_free(ngram_jobs);
#endif
    s->qwen4_graph.vis_spans = NULL;
    s->qwen4_graph.vis_span_count = 0;
    s->qwen4_graph.dump_prompt_rows = false;
    if (prefill_rc != 0) return prefill_rc;
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    return 0;
}
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static int qwen4_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    if (!s->qwen4_graph_ready) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 graph is not initialized");
        return 1;
    }
    if (qwen4_session_replay_if_stale(s, err, errlen) != 0) return 1;
    if (s->qwen4_graph.pos >= s->qwen4_graph.ctx_cap) {
        if (errlen) snprintf(err, errlen, "context is full");
        return 1;
    }
    bool keep_mtp_tp = false;
    if (!s->glm_spec_inside && qwen4_tp_opt_on() && e->tp.active && e->tp.rank == 0 &&
        qwen4_mtp_wide_batch(s)) {
        if (!s->qwen4_graph.mtp_prime_last_R && qwen4_gpu_has_room(qwen4_mtp_frontier_bytes()))
            s->qwen4_graph.mtp_prime_last_R = ds4_gpu_tensor_alloc(qwen4_mtp_frontier_bytes());
        keep_mtp_tp = s->qwen4_graph.mtp_prime_last_R != NULL &&
                      (!qwen4_mtp_prime_needed(&s->qwen4_graph, token, false) ||
                       qwen4_graph_mtp_prime_ensure(&s->qwen4_graph, 1u));
    }
    const bool keep_mtp = (!s->glm_spec_inside && qwen4_mtp_wide_prepare_token(s, 0, token, false)) ||
                          keep_mtp_tp;
    ds4_session_discard_deferred_logits(s);
    if (!s->glm_spec_inside) {
        s->glm_mtp_have = 0;
        s->glm_mtp_have2 = false;
        s->glm_mtp_have3 = false;
    }
    if (!qwen4_graph_forward_token(&s->qwen4_graph, &e->model, &e->weights, token, s->logits)) {
        if (errlen) snprintf(err, errlen, "Qwen3.8 decode failed");
        s->checkpoint_valid = false;
        return 1;
    }
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->glm_spec_inside) qwen4_drop_tp_restore_frontier(g);
    if (keep_mtp) {
        const bool alone = g->tp_world >= 2u;
        if (alone) qwen4_graph_tp_world_alone(g, true);
        const bool synced = qwen4_graph_mtp_keep_rows(g, &e->model, &e->weights, g->R, g->pos - 1u, &token, 1u);
        if (alone) qwen4_graph_tp_world_alone(g, false);
        if (!synced) {
            if (errlen) snprintf(err, errlen, "Qwen3.8 decode: predictor prefix sync failed");
            s->checkpoint_valid = false;
            return 1;
        }
        if (e->tp.active) g->mtp_tp_workers_unverified = true;
    }
    token_vec_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    s->logits_behind = false;
    s->qwen4_rewound = false;
    s->mtp_draft_valid = false;
    (void)probe_mtp;
    return 0;
}
#endif
static void qwen4_family_vision_bind(ds4_engine *e) {
    qwen4_vision_weights_bind(&e->qwen4_vision_weights, &e->vision_model);
    config_expect_u32("vision projection_dim", e->qwen4_vision_weights.n_out, DS4_N_EMBD);
    e->vision_kind = DS4_VISION_QWEN4;
}
#endif
static bool qwen4_family_check(ds4_engine *e, const ds4_engine_options *opt,
                               const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    const bool load_slice = load->slice;
    if (!opt->inspect_only) {
        const bool backend_ok =
#ifdef DS4_HAS_QWEN4_GPU
            e->backend == DS4_BACKEND_METAL || e->backend == DS4_BACKEND_CUDA ||
#endif
            (opt->first_token_test && e->backend == DS4_BACKEND_CPU);
        if (!backend_ok || opt->cuda_tensor_parallel ||
            (gpu_cfg && gpu_cfg->n_gpus > 1) ||
            opt->dspark || e->power_percent != 100 ||
            (opt->mtp_path && opt->mtp_path[0])) {
            fprintf(stderr, "ds4: Qwen3.8 requires Metal (or --cpu --first-token-test); "
                            "DSpark, "
                            "external MTP models and power throttling are not supported\n");
            return false;
        }

        const bool qwen4_tp = ds4_tp_enabled(&opt->tp);
        const char *qwen4_tp_refusal =
            !qwen4_tp ? NULL :
            e->backend != DS4_BACKEND_METAL ?
                "ds4: Qwen3.8 tensor parallelism runs on Metal only\n" :
            (getenv("DS4_QWEN4_MOE_PROFILE") || getenv("DS4_QWEN4_ROUTE_PROFILE") ||
             (getenv("DS4_QWEN4_TIMING") && atoi(getenv("DS4_QWEN4_TIMING")) >= 2)) ?
                "ds4: Qwen3.8 profiling that splits the command stream does not run "
                "under tensor parallelism\n" :
            NULL;
        if (qwen4_tp_refusal) {
            fputs(qwen4_tp_refusal, stderr);
            return false;
        }

        const bool qwen4_distributed = opt->distributed.role != DS4_DISTRIBUTED_NONE || load_slice;
        if (e->ssd_streaming &&
            (e->backend != DS4_BACKEND_METAL || qwen4_tp || qwen4_distributed || opt->glm_mtp)) {
            fprintf(stderr, "ds4: Qwen3.8 SSD streaming runs on one Metal Mac without tensor parallelism, "
                            "pipeline stages or built-in MTP\n");
            return false;
        }
        if (qwen4_distributed && !ds4_tp_enabled(&opt->tp) &&
            opt->vision_path && opt->vision_path[0] &&
            !(load_slice && load->layer_start == 0 &&
              opt->distributed.role == DS4_DISTRIBUTED_COORDINATOR)) {
            fprintf(stderr, "ds4: Qwen3.8 image input rides on the pipeline's "
                            "coordinator (the stage from layer 0); a later stage "
                            "never embeds and takes no vision encoder\n");
            return false;
        }
    }
    return true;
}

static int qwen4_family_prepare(ds4_engine *e, const ds4_engine_options *opt,
                                const ds4_family_load *load) {
    (void)load;
    if (opt->inspect_only) {
        return 1;
    }
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
    qwen4_ngram_cache_register(e);
#endif
    if (opt->first_token_test) {
        if (e->backend != DS4_BACKEND_CPU && e->backend != DS4_BACKEND_METAL && e->backend != DS4_BACKEND_CUDA) {
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
            qwen4_ngram_cache_unregister(e);
#endif
            fprintf(stderr, "ds4: Qwen3.8 first-token test needs CPU or Metal\n");
            return -1;
        }
#ifndef DS4_NO_GPU
        if (ds4_backend_uses_graph(e->backend)) {
            bool ready = ds4_gpu_init() &&
                ds4_gpu_set_model_map(e->model.map, e->model.size);
            if (ready && getenv("DS4_QWEN4_GPU")) {
                (void)ds4_gpu_set_model_fd_for_map(e->model.fd, e->model.map);
                ready = accelerator_cache_model_tensors(e->backend,
                                                         &e->model,
                                                         NULL, NULL, 0);
            }
            if (!ready) {
#ifdef DS4_HAS_QWEN4_GPU
                qwen4_ngram_cache_unregister(e);
#endif
                fprintf(stderr, "ds4: Qwen3.8 test model map setup failed\n");
                return -1;
            }
        }
#endif
        vocab_load(&e->vocab, &e->model);
        return 1;
    }
    return 0;
}

static uint32_t qwen4_family_tp_own_shard(const ds4_engine *e, const ds4_engine_options *opt,
                                          uint32_t planned_rank, uint32_t *rank) {
    uint32_t qwen4_shard_world = 0, qwen4_shard_rank = 0;
    if (opt->tp.role != DS4_TP_NONE && !e->ssd_streaming &&
        e->backend == DS4_BACKEND_METAL && getenv("DS4_QWEN4_TP_FULL_MAP") == NULL) {
        if (opt->tp.role != DS4_TP_WORKER) {
            qwen4_shard_world = ds4_tp_world_size(&opt->tp);
        } else if (planned_rank) {
            qwen4_shard_world = ds4_tp_world_size(&opt->tp);
            qwen4_shard_rank = planned_rank;
        }
    }
    *rank = qwen4_shard_rank;
    return qwen4_shard_world;
}
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_tp_open(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard) {
    (void)tp_shard;
    g_qwen4_tp_leader_alone_bound = false;
    g_qwen4_tp_leader_alone_agreed = false;
    g_qwen4_tp_plan_world = 0;
    g_qwen4_tp_split_attn = false;
    if (opt->tp.role != DS4_TP_NONE) {
        g_qwen4_tp_plan_world = opt->tp.role == DS4_TP_WORKER
            ? (opt->tp.workers ? opt->tp.workers : 2u)
            : ds4_tp_world_size(&opt->tp);
        const char *attn_env = getenv("DS4_QWEN4_TP_ATTN_SPLIT");
        g_qwen4_tp_split_attn = attn_env && attn_env[0] && strcmp(attn_env, "0") != 0 &&
                                qwen4_tp_attn_split_ok(&e->weights, g_qwen4_tp_plan_world);
    }
    g_qwen4_tp_split_shared = false;
    {
        const char *v = getenv("DS4_QWEN4_TP_SHARED_SPLIT");
        const bool asked = v && v[0] && strcmp(v, "0") != 0;
        const bool off = v && strcmp(v, "0") == 0;
        if (opt->tp.role != DS4_TP_NONE && !off &&
            (asked || (!e->ssd_streaming && e->backend == DS4_BACKEND_METAL))) {
            bool ok = (DS4_N_FF_EXP % 32u) == 0 && (DS4_N_EMBD % 32u) == 0;
            for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
                const ds4_layer_weights *lw = &e->weights.layer[il];
                if (!lw->ffn_gate_shexp || !lw->ffn_up_shexp || !lw->ffn_down_shexp) continue;
                const bool down_ok = lw->ffn_down_shexp->type == DS4_TENSOR_Q8_0 ||
                    (qwen4_tp_quant_ok(lw->ffn_down_shexp, 256u) && (DS4_N_FF_EXP % 256u) == 0u);
                ok = qwen4_tp_quant_ok(lw->ffn_gate_shexp, 256u) &&
                     qwen4_tp_quant_ok(lw->ffn_up_shexp, 256u) && down_ok;
            }
            if (!ok && asked) {
                fprintf(stderr, "ds4: DS4_QWEN4_TP_SHARED_SPLIT needs supported quantized shared experts\n");
                return false;
            }
            g_qwen4_tp_split_shared = ok;
        }
    }
    g_qwen4_tp_split_delta = false;
    {
        const char *v = getenv("DS4_QWEN4_TP_DELTA_SPLIT");
        if (opt->tp.role != DS4_TP_NONE && v && v[0] && strcmp(v, "0") != 0) {
            const uint32_t V = DS4_N_LIN_V_HEAD, K = DS4_N_LIN_K_HEAD;
            const uint32_t v_align = qwen4_tp_delta_align();
            const uint32_t world = g_qwen4_tp_plan_world;
            bool ok = K != 0 && V % K == 0 && v_align != 0 && V % v_align == 0 &&
                      world >= 2u && (DS4_N_EMBD % 32u) == 0;
            for (uint32_t r = 0; ok && r < world; r++) {
                uint32_t h0 = 0, nh = 0;
                qwen4_tp_launch_proportional_split(r, world, V, v_align, &h0, &nh);
                ok = nh != 0 && h0 % v_align == 0;
            }
            for (uint32_t il = 0; ok && il + DS4_N_NEXTN_PREDICT < DS4_N_LAYER; il++) {
                if (!ds4_qwen4_layer_is_linear(il)) continue;
                const ds4_layer_weights *lw = &e->weights.layer[il];
                ok = lw->lin_qkv && lw->lin_gate && lw->lin_out && lw->lin_alpha && lw->lin_beta &&
                     qwen4_tp_quant_ok(lw->lin_qkv, 256u) && qwen4_tp_quant_ok(lw->lin_gate, 256u) &&
                     qwen4_tp_quant_ok(lw->lin_out, 256u) && lw->lin_alpha->type == DS4_TENSOR_F32 &&
                     lw->lin_beta->type == DS4_TENSOR_F32;
            }
            if (!ok) {
                fprintf(stderr, "ds4: DS4_QWEN4_TP_DELTA_SPLIT gives every rank aligned groups of "
                                "%u v heads and needs quantized delta-net projections: the dense "
                                "shares at world %u leave a rank none, or the file's types differ\n",
                        v_align, world);
                return false;
            }
            g_qwen4_tp_split_delta = true;
        }
    }
    g_qwen4_tp_split_vocab = false;
    const char *qvocab_env = getenv("DS4_QWEN4_TP_VOCAB_SPLIT");
    const bool qvocab_asked = qvocab_env && qvocab_env[0] && strcmp(qvocab_env, "0") != 0;
    const bool qvocab_off = qvocab_env && strcmp(qvocab_env, "0") == 0;
    if (opt->tp.role != DS4_TP_NONE && !qvocab_off) {
        const bool ok = !e->ssd_streaming && e->backend == DS4_BACKEND_METAL &&
            qwen4_tp_quant_ok(e->weights.output, 256u);
        if (!ok && qvocab_asked) {
            fprintf(stderr, "ds4: DS4_QWEN4_TP_VOCAB_SPLIT needs a resident Metal run with a "
                            "supported quantized output head\n");
            return false;
        }
        g_qwen4_tp_split_vocab = ok;
    }
    return true;
}

static bool qwen4_family_tp_vocab_split_now(const ds4_session *s) {
    return g_qwen4_tp_split_vocab && s->qwen4_graph_ready &&
           s->qwen4_graph.tp_vocab_nv != 0;
}
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool qwen4_family_tp_auto_leader_tables(const ds4_engine *e, bool is_worker) {
#ifdef DS4_HAS_QWEN4_GPU
    if (!e || e->backend != DS4_BACKEND_METAL || e->ssd_streaming) return false;
    const ds4_model *m = &e->model;
    if (!m->ngram_tensor) return false;
    qwen4_ngram_gpu_table_prewarm(e);
    if (!is_worker) return qwen4_ngram_gpu_table_ready(e) || m->ngram_map != NULL;
    return !qwen4_ngram_gpu_table_ready(e);
#else
    (void)e;
    (void)is_worker;
    return false;
#endif
}

static int qwen4_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                                char *err, size_t errlen) {
    (void)tp;
    (void)err;
    (void)errlen;
    if (g_qwen4_tp_split_vocab) {
        e->tp.vocab_reduced = true;
        fprintf(stderr, "ds4: %s vocabulary rows %u..%u of %u on rank %d (reduced merge)\n",
                "Qwen3.8",
                e->tp.vocab_first[e->tp.rank],
                e->tp.vocab_first[e->tp.rank] + e->tp.vocab_count[e->tp.rank] - 1u,
                (unsigned)DS4_N_VOCAB, e->tp.rank);
    }
#ifdef DS4_HAS_QWEN4_GPU
    {
        const uint32_t world = (uint32_t)ds4_tp_world(tp);
        g_qwen4_tp_leader_alone_bound = false;
        g_qwen4_tp_leader_alone_agreed = false;
        if (world >= 2u) {
            uint32_t vote = 0u;
            if (ds4_tp_decode_leader()) {
                vote = ds4_tp_rank(tp) == 0 ?
                    (ds4_tp_leader_expert_window_refused(world) == NULL ? 1u : 0u) : 1u;
            }
            if (!ds4_tp_agree_min_u32(tp, &vote)) {
                if (err && errlen) snprintf(err, errlen, "Qwen3.8 ranks could not agree on leader-alone prefill");
                return 0;
            }
            g_qwen4_tp_leader_alone_agreed = vote != 0u;
            g_qwen4_tp_leader_alone_bound = true;
        }
    }
    if (ds4_tp_rank(tp) == 0 || !ds4_disk_rows_tables_remote())
        qwen4_ngram_gpu_table_prewarm(e);
#endif
    if (g_qwen4_tp_split_attn) ds4_tp_splits_add(splits, splits_cap, "Qwen3.8 attention heads");
    if (g_qwen4_tp_split_shared) ds4_tp_splits_add(splits, splits_cap, "Qwen3.8 shared expert");
    if (g_qwen4_tp_split_delta) ds4_tp_splits_add(splits, splits_cap, "Qwen3.8 delta-net heads");
    if (g_qwen4_tp_split_vocab) ds4_tp_splits_add(splits, splits_cap, "Qwen3.8 vocabulary");
    return 1;
}
#endif
static void qwen4_family_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step,
                                          uint32_t *per_token,
                                          uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    *start = 0;
    *step = 1;
    *per_token = ds4_tp_gate_mask(DS4_N_LAYER - DS4_N_NEXTN_PREDICT, qwen4_tp_layer_gates, mask);
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_METAL
static bool qwen4_session_wide_requested(void) {
    const char *wide = getenv("DS4_QWEN4_BATCH_WIDE16");
    return !(wide && strcmp(wide, "0") == 0);
}

#define QWEN4_BATCH_TILE_FIELDS(X) \
    X(R, hc_dim, combine) X(inj, inj_dim, combine) \
    X(hc_u, hc_dim, combine && swaps) X(inj_alt, inj_dim, combine && swaps) \
    X(xn, hc_dim, true) X(lo, DS4_N_HC_LOWRANK, true) X(mixed, E, true) X(blk, E, true) \
    X(qkv, DS4_N_LIN_CONV_DIM, !predictor) X(z, v_dim, !predictor) X(lin_o, v_dim, !predictor) \
    X(ga, DS4_N_LIN_V_HEAD, !predictor && !front) X(gb, DS4_N_LIN_V_HEAD, !predictor && !front) \
    X(ple_emb, E, !predictor) X(ple_key, hc_dim, !predictor) X(ple_val, E, !predictor) \
    X(qg, 2u * q_dim, true) X(kp, kv_dim, !row_dot) X(vp, kv_dim, !row_dot) X(iq, iq_dim, !row_dot) \
    X(ik, DS4_N_INDEXER_HEAD_DIM, !row_dot) X(attn_o, q_dim, true) X(batch_logits, vocab_dim, want_logits) \
    X(batch_head_x, E, predictor)

typedef struct {
#define QWEN4_BATCH_TILE_DECL(field, dim, use) ds4_gpu_tensor *field[QWEN4_SESSION_TILES];
    QWEN4_BATCH_TILE_FIELDS(QWEN4_BATCH_TILE_DECL)
#undef QWEN4_BATCH_TILE_DECL
    ds4_gpu_tensor *R0, *inj0;
    ds4_gpu_tensor *xn_pair[QWEN4_SESSION_PAIRS], *lo_pair[QWEN4_SESSION_PAIRS];
    ds4_gpu_tensor *mixed_pair[QWEN4_SESSION_PAIRS], *head_pair[QWEN4_SESSION_PAIRS];
} qwen4_batch_tiles;

static uint32_t qwen4_batch_tile_rows(uint32_t T, uint32_t row0) {
    const uint32_t rows = T - row0;
    return rows < QWEN4_SESSION_EXACT_ROWS ? rows : QWEN4_SESSION_EXACT_ROWS;
}

static bool qwen4_tp_batch_vocab_split_on(void) {
    const char *e = getenv("DS4_QWEN4_TP_BATCH_VOCAB_SPLIT");
    return !(e && e[0] && strcmp(e, "0") == 0);
}

static uint32_t qwen4_batch_vocab_rows(const ds4_qwen4_gpu_graph *g, uint32_t T) {
    if (!g || g->tp_world <= 1u || T < 2u || !g->tp_vocab_nv ||
        g->tp_vocab_v0 > DS4_N_VOCAB || g->tp_vocab_nv > DS4_N_VOCAB - g->tp_vocab_v0)
        return DS4_N_VOCAB;
    return (T > QWEN4_SESSION_EXACT_ROWS || qwen4_tp_batch_vocab_split_on())
        ? g->tp_vocab_nv : DS4_N_VOCAB;
}

static bool qwen4_batch_tiles_init_ex(qwen4_batch_tiles *v, const ds4_qwen4_gpu_graph *g, uint32_t T,
                                      bool predictor, bool front, bool swaps, bool combine,
                                      bool full_vocab, bool want_logits) {
    if (T <= QWEN4_SESSION_EXACT_ROWS) return true;
    const uint64_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint64_t inj_dim = hc * DS4_QWEN4_HC_CHUNKS * hc;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const uint64_t q_dim = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t iq_dim = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint64_t vocab_dim = full_vocab ? DS4_N_VOCAB : qwen4_batch_vocab_rows(g, T);
    const bool row_dot = qwen4_graph_fused(g, 1u);
    v->R0 = g->R;
    v->inj0 = g->inj;
    for (uint32_t row0 = 0, i = 0; row0 < T; row0 += QWEN4_SESSION_EXACT_ROWS, i++) {
        const uint32_t n = qwen4_batch_tile_rows(T, row0);
#define QWEN4_BATCH_TILE_VIEW(field, dim, use) \
        if ((use) && !(v->field[i] = qwen4_rows_view(g->field, row0, n, dim))) return false;
        QWEN4_BATCH_TILE_FIELDS(QWEN4_BATCH_TILE_VIEW)
#undef QWEN4_BATCH_TILE_VIEW
    }
    return true;
}

static bool qwen4_batch_tiles_init(qwen4_batch_tiles *v, const ds4_qwen4_gpu_graph *g, uint32_t T,
                                   bool predictor, bool front, bool swaps, bool combine) {
    return qwen4_batch_tiles_init_ex(v, g, T, predictor, front, swaps, combine, false, !predictor);
}

static void qwen4_batch_tiles_free(qwen4_batch_tiles *v) {
    for (uint32_t i = 0; i < QWEN4_SESSION_TILES; i++) {
#define QWEN4_BATCH_TILE_FREE(field, dim, use) ds4_gpu_tensor_free(v->field[i]);
        QWEN4_BATCH_TILE_FIELDS(QWEN4_BATCH_TILE_FREE)
#undef QWEN4_BATCH_TILE_FREE
    }
    for (uint32_t i = 0; i < QWEN4_SESSION_PAIRS; i++) {
        ds4_gpu_tensor_free(v->xn_pair[i]);
        ds4_gpu_tensor_free(v->lo_pair[i]);
        ds4_gpu_tensor_free(v->mixed_pair[i]);
        ds4_gpu_tensor_free(v->head_pair[i]);
    }
}
#undef QWEN4_BATCH_TILE_FIELDS

static bool qwen4_batch_project(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                               const ds4_gpu_tensor *x, uint32_t T,
                               ds4_gpu_tensor *const *out_tiles, ds4_gpu_tensor *const *x_tiles) {
    if (T <= 16u) return qwen4_gemv(out, m, w, x, T);
    if (g_qwen4_fast_batch_moe && !g_qwen4_batch_q8_exact && w->type == DS4_TENSOR_Q8_0 &&
        !ds4_gpu_narrow_has(m->map, w->abs_offset) &&
        ds4_env_flag("DS4_QWEN4_BATCH_PROJECT_MM", true)) {
        return ds4_gpu_qwen4_matmul_q8_0_tensor(out, m->map, m->size, w->abs_offset,
                                                w->dim[0], w->dim[1], x, T) != 0;
    }
    for (uint32_t row0 = 0, i = 0; row0 < T; row0 += QWEN4_SESSION_EXACT_ROWS, i++) {
        if (!qwen4_gemv(out_tiles[i], m, w, x_tiles[i], qwen4_batch_tile_rows(T, row0))) return false;
    }
    return true;
}

static bool qwen4_batch_hc_project(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *down,
                                  const ds4_tensor *up, uint32_t T, qwen4_batch_tiles *v, bool head,
                                  bool fused) {
    const bool fast_rows = g_qwen4_fast_batch_moe && T >= 8u && !ds4_gpu_quality_mode() &&
        ds4_gpu_verify_rows_exact() == 0u;
    if (g_qwen4_fast_batch_moe && (T > 16u || fast_rows) && !head &&
        (qwen4_tp_opt_on() || g->R == v->R0) && g->hc_u &&
        g->hc_u != g->R && g->hc_lo_act &&
        ds4_gpu_tensor_bytes(g->hc_lo_act) >= (uint64_t)T * DS4_N_HC_LOWRANK * sizeof(float) &&
        ds4_gpu_tensor_bytes(g->hc_u) >= (uint64_t)T * DS4_N_EMBD * DS4_N_HC * sizeof(float) &&
        ds4_env_flag("DS4_QWEN4_BATCH_HC_MM", true)) {
        const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
        ds4_gpu_set_verify_rows_exact(0u);
        const bool mm_ok = qwen4_hc_down(g->lo, m, down, g->xn, T) &&
                           ds4_gpu_qwen4_hc_lo_act_tensor(g->hc_lo_act, g->lo, T, DS4_N_HC, DS4_N_HC_LOWRANK) &&
                           qwen4_gemv(g->hc_u, m, up, g->hc_lo_act, T) &&
                           ds4_gpu_qwen4_hc_mix_rows_tensor(g->mixed, g->hc_u, g->xn, T, DS4_N_EMBD, DS4_N_HC, NULL);
        ds4_gpu_set_verify_rows_exact(exact_cap);
        if (mm_ok) return true;
    }
    if (g_qwen4_fast_batch_moe && T > QWEN4_SESSION_EXACT_ROWS && T <= QWEN4_SESSION_ROWS &&
        up->type == DS4_TENSOR_F16 && (DS4_N_HC_LOWRANK % 32u) == 0u &&
        (uint64_t)DS4_N_HC_LOWRANK * 8u * sizeof(float) <= 32768u &&
        ds4_env_flag("DS4_QWEN4_HC_MIX_VEC4", true) &&
        ds4_env_flag("DS4_QWEN4_HC_MIX_ROWS", true) &&
        !ds4_gpu_qwen4_rows_forms_disabled()) {
        ds4_gpu_tensor *dst = head ? g->batch_head_x : g->mixed;
        const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
        if (T > 16u) ds4_gpu_set_verify_rows_exact(0u);
        const bool vec_ok = qwen4_hc_down(g->lo, m, down, g->xn, T) &&
                            ds4_gpu_qwen4_hc_gate_mix_tensor(dst, g->xn, g->lo, m->map, m->size,
                                up->abs_offset, up->type, T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK);
        if (T > 16u) ds4_gpu_set_verify_rows_exact(exact_cap);
        if (vec_ok) return true;
    }
    ds4_gpu_tensor *const *mixed = head ? v->batch_head_x : v->mixed;
    ds4_gpu_tensor **pairs = head ? v->head_pair : v->mixed_pair;
    for (uint32_t row0 = 0, i = 0; row0 < T; row0 += QWEN4_SESSION_EXACT_ROWS, i++) {
        const uint32_t n = qwen4_batch_tile_rows(T, row0);
        if (!qwen4_hc_down(v->lo[i], m, down, v->xn[i], n)) return false;
        if (fused || n <= 2u || qwen4_hc_gate_rows(n, up->type)) {
            if (!ds4_gpu_qwen4_hc_gate_mix_tensor(mixed[i], v->xn[i], v->lo[i], m->map, m->size,
                    up->abs_offset, up->type, n, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK)) return false;
            continue;
        }
        for (uint32_t r = row0; r < row0 + n; r += 2u) {
            const uint32_t p = r / 2u, pn = r + 1u < row0 + n ? 2u : 1u;
            if (!v->xn_pair[p]) v->xn_pair[p] = qwen4_rows_view(g->xn, r, pn, DS4_N_EMBD * DS4_N_HC);
            if (!v->lo_pair[p]) v->lo_pair[p] = qwen4_rows_view(g->lo, r, pn, DS4_N_HC_LOWRANK);
            if (!pairs[p]) pairs[p] = qwen4_rows_view(g->mixed, r, pn, DS4_N_EMBD);
            if (!v->xn_pair[p] || !v->lo_pair[p] || !pairs[p] ||
                !ds4_gpu_qwen4_hc_gate_mix_tensor(pairs[p], v->xn_pair[p], v->lo_pair[p], m->map, m->size,
                    up->abs_offset, up->type, pn, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK)) return false;
        }
    }
    return true;
}

static bool qwen4_batch_hc_mix(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *norm,
                              const ds4_tensor *down, const ds4_tensor *up, const ds4_tensor *inject,
                              uint32_t T, qwen4_batch_tiles *v, bool head) {
    if (T <= QWEN4_SESSION_EXACT_ROWS) return qwen4_graph_hc_mix(g, m, norm, down, up, inject, T);
    g->mixed_h_rows = 0;
    g->mixed_h_for = NULL;
    return ds4_gpu_qwen4_hc_norm_tensor(g->xn, g->inj, g->R, m->map, m->size, norm->abs_offset,
            inject ? inject->abs_offset : 0u, inject ? inject->type : DS4_TENSOR_F32,
            T, DS4_N_EMBD, DS4_N_HC, inject ? DS4_N_HC : 0u, DS4_RMS_EPS, NULL) &&
           qwen4_batch_hc_project(g, m, down, up, T, v, head, false);
}

static bool qwen4_batch_proj_out(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *w,
                               const ds4_gpu_tensor *x, uint32_t T, bool combine, const qwen4_batch_tiles *v,
                               ds4_gpu_tensor *const *x_tiles) {
    if (!combine) return qwen4_batch_project(g->blk, m, w, x, T, v->blk, x_tiles);
    if (T <= QWEN4_SESSION_EXACT_ROWS)
        return ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(g->blk, g->R, g->inj, m->map, m->size,
                    w->abs_offset, w->dim[0], w->dim[1], x, T, DS4_N_HC) != 0;
    if (T <= 16u)
        return qwen4_gemv(g->blk, m, w, x, T) &&
               ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) != 0;
    if (g_qwen4_fast_batch_moe && !g_qwen4_batch_q8_exact && w->type == DS4_TENSOR_Q8_0 &&
        !ds4_gpu_narrow_has(m->map, w->abs_offset) &&
        ds4_env_flag("DS4_QWEN4_BATCH_PROJECT_MM", true)) {
        return ds4_gpu_qwen4_matmul_q8_0_tensor(g->blk, m->map, m->size, w->abs_offset,
                                                w->dim[0], w->dim[1], x, T) != 0 &&
               ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) != 0;
    }
    ds4_gpu_tensor *const *R = g->R == v->R0 ? v->R : v->hc_u;
    ds4_gpu_tensor *const *inj = g->inj == v->inj0 ? v->inj : v->inj_alt;
    for (uint32_t row0 = 0, i = 0; row0 < T; row0 += QWEN4_SESSION_EXACT_ROWS, i++) {
        if (!ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(v->blk[i], R[i], inj[i], m->map, m->size,
                w->abs_offset, w->dim[0], w->dim[1], x_tiles[i], qwen4_batch_tile_rows(T, row0), DS4_N_HC))
            return false;
    }
    return true;
}

static bool qwen4_batch_attn_projections(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                        const ds4_layer_weights *l, uint32_t T, const qwen4_batch_tiles *v) {
    const bool row_dot = qwen4_graph_fused(g, 1u);
    if (!g->tp_attn_split) {
        if (T <= QWEN4_SESSION_EXACT_ROWS) return qwen4_attn_projections(g, m, l, T, row_dot);
        if (!qwen4_batch_project(g->qg, m, l->attn_q, g->mixed, T, v->qg, v->mixed)) return false;
    } else {
        const ds4_tensor q_rows = qwen4_tensor_rows(l->attn_q, (uint64_t)g->tp_head0 * 2u * DS4_N_HEAD_DIM,
                                                    (uint64_t)g->tp_heads * 2u * DS4_N_HEAD_DIM);
        if (T > QWEN4_SESSION_ROWS || !qwen4_gemv(g->qg, m, &q_rows, g->mixed, T)) return false;
    }
    if (!row_dot) {
        return qwen4_batch_project(g->kp, m, l->attn_k, g->mixed, T, v->kp, v->mixed) &&
               qwen4_batch_project(g->vp, m, l->attn_v, g->mixed, T, v->vp, v->mixed) &&
               qwen4_batch_project(g->iq, m, l->indexer_q_proj, g->mixed, T, v->iq, v->mixed) &&
               qwen4_batch_project(g->ik, m, l->indexer_k_proj, g->mixed, T, v->ik, v->mixed);
    }
    return qwen4_attn_row_dots(g, m, l, T);
}

static ds4_gpu_tensor *qwen4_row_view(ds4_gpu_tensor *base, uint32_t row, uint64_t values) {
    return ds4_gpu_tensor_view(base, (uint64_t)row * values * sizeof(float),
                               values * sizeof(float));
}

static void qwen4_batch_rows_free(qwen4_batch_row *rows, int count) {
    for (int i = 0; i < count; i++) {
        ds4_gpu_tensor *all[] = {
            rows[i].R, rows[i].ple_gated, rows[i].ple_normed,
            rows[i].qkv, rows[i].ga, rows[i].gb, rows[i].lin_o,
            rows[i].qg, rows[i].kp, rows[i].vp, rows[i].iq, rows[i].ik,
            rows[i].q, rows[i].gate, rows[i].iqn, rows[i].attn_o,
        };
        for (size_t j = 0; j < sizeof(all) / sizeof(all[0]); j++) {
            if (all[j]) ds4_gpu_tensor_free(all[j]);
        }
    }
}

static bool qwen4_batch_attn_rows_on(bool plain, bool new_width) {
    if (DS4_N_HEAD_DIM != 128u && DS4_N_HEAD_DIM != 256u) return false;
    if (new_width && ds4_gpu_qwen4_rows_forms_disabled()) return false;
    return (!plain && !new_width) ||
           (getenv("DS4_QWEN4_NO_BATCH_ATTN") == NULL && getenv("DS4_QWEN4_NO_IDX_SELECT") == NULL);
}

static bool qwen4_batch_scan_rows_on(bool new_width) {
    return DS4_N_LIN_HEAD_DIM == 128u &&
           (!new_width || (!ds4_gpu_qwen4_rows_forms_disabled() &&
                           getenv("DS4_QWEN4_NO_BATCH_SCAN") == NULL && getenv("DS4_QWEN4_NO_GDN_R4") == NULL));
}

static bool qwen4_batch_row_build(qwen4_batch_row *a, const ds4_qwen4_gpu_graph *g,
                                 uint32_t row0, uint32_t n, bool ple, bool linear, bool attn) {
    const uint64_t hc_dim = (uint64_t)DS4_N_EMBD * DS4_N_HC;
    const uint64_t q_dim = (uint64_t)qwen4_attn_heads(g) * DS4_N_HEAD_DIM;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint64_t iq_dim = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    const uint32_t nv = g->tp_delta_split ? g->tp_vheads : DS4_N_LIN_V_HEAD;
    const uint64_t v_dim = (uint64_t)nv * DS4_N_LIN_HEAD_DIM;
    const uint64_t conv_dim = 2u * (uint64_t)DS4_N_LIN_K_HEAD * DS4_N_LIN_HEAD_DIM + v_dim;
    if (ple) {
        a->R = qwen4_rows_view(g->R, row0, n, hc_dim);
        a->ple_gated = qwen4_rows_view(g->ple_gated, row0, n, hc_dim);
        a->ple_normed = qwen4_rows_view(g->ple_normed, row0, n, hc_dim);
        if (!a->R || !a->ple_gated || !a->ple_normed) return false;
    }
    if (linear) {
        a->qkv = qwen4_rows_view(g->qkv, row0, n, conv_dim);
        a->ga = qwen4_rows_view(g->ga, row0, n, nv);
        a->gb = qwen4_rows_view(g->gb, row0, n, nv);
        a->lin_o = qwen4_rows_view(g->lin_o, row0, n, v_dim);
        if (!a->qkv || !a->ga || !a->gb || !a->lin_o) return false;
    }
    if (attn) {
        a->qg = qwen4_rows_view(g->qg, row0, n, 2u * q_dim);
        a->kp = qwen4_rows_view(g->kp, row0, n, kv_dim);
        a->vp = qwen4_rows_view(g->vp, row0, n, kv_dim);
        a->iq = qwen4_rows_view(g->iq, row0, n, iq_dim);
        a->ik = qwen4_rows_view(g->ik, row0, n, DS4_N_INDEXER_HEAD_DIM);
        a->q = qwen4_rows_view(g->q, row0, n, q_dim);
        a->gate = qwen4_rows_view(g->gate, row0, n, q_dim);
        a->iqn = qwen4_rows_view(g->iqn, row0, n, iq_dim);
        a->attn_o = qwen4_rows_view(g->attn_o, row0, n, q_dim);
        if (!a->qg || !a->kp || !a->vp || !a->iq || !a->ik ||
            !a->q || !a->gate || !a->iqn || !a->attn_o) return false;
    }
    return true;
}

static bool qwen4_batch_rows_build(qwen4_batch_row *rows, int count, const ds4_qwen4_gpu_graph *g,
                                  bool ple, bool linear, bool attn) {
    for (int i = 0; i < count; i++) {
        if (!qwen4_batch_row_build(&rows[i], g, (uint32_t)i, 1u, ple, linear, attn)) return false;
    }
    return true;
}

enum { QWEN4_BATCH_SCRATCH_SLOTS = 5 };

static void qwen4_batch_scratch_sizes(uint64_t bytes[QWEN4_BATCH_SCRATCH_SLOTS],
                                      bool gdn_rows, bool attn_rows) {
    bytes[0] = (uint64_t)(QWEN4_SESSION_ROWS + QWEN4_SESSION_MEMBERS) * DS4_N_VOCAB * sizeof(float);
    bytes[1] = (uint64_t)QWEN4_SESSION_ROWS * DS4_N_EMBD * sizeof(float);
    bytes[2] = gdn_rows ? (uint64_t)(DS4_N_LAYER + 1u) * QWEN4_BATCH_MAX_ROWS * DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES : 0;
    bytes[3] = attn_rows ? (uint64_t)DS4_N_LAYER * QWEN4_BATCH_MAX_ROWS * DS4_GPU_QWEN4_ATTN_ROW_BYTES : 0;
    bytes[4] = attn_rows ? ds4_gpu_core_gqa_attn_part_floats(QWEN4_SESSION_ROWS, DS4_N_HEAD, DS4_N_HEAD_DIM) *
                          sizeof(float) : 0;
}

static bool qwen4_batch_scratch_reserve(ds4_gpu_tensor **const dst[QWEN4_BATCH_SCRATCH_SLOTS],
                                       const uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS]) {
    ds4_gpu_tensor *pending[QWEN4_BATCH_SCRATCH_SLOTS] = {0};
    for (size_t i = 0; i < QWEN4_BATCH_SCRATCH_SLOTS; i++) {
        if (*dst[i] || !sizes[i]) continue;
        pending[i] = ds4_gpu_tensor_alloc(sizes[i]);
        if (!pending[i]) {
            while (i) ds4_gpu_tensor_free(pending[--i]);
            return false;
        }
    }
    for (size_t i = 0; i < QWEN4_BATCH_SCRATCH_SLOTS; i++)
        if (pending[i]) *dst[i] = pending[i];
    return true;
}

static bool qwen4_batch_stage_embeddings(ds4_decode_item *items, int count,
                                         const ds4_model *m, const ds4_weights *w,
                                         ds4_qwen4_gpu_graph *g,
                                         uint32_t *ids) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    float *row = g->host_row;
    for (int i = 0; i < count; i++) {
        ds4_qwen4_gpu_graph *rg = &items[i].session->qwen4_graph;
        float *dst = row + (uint64_t)i * hc_dim;
        qwen4_ref_row(m, w->token_embd, (uint64_t)items[i].token, dst);
        for (uint32_t s = 1; s < hc; s++) memcpy(dst + (uint64_t)s * E, dst, E * sizeof(float));
        uint32_t pos3[4];
        ds4_vision_mrope_pos(NULL, 0, rg->pos, &rg->mrope_delta, pos3);
        pos3[3] = 0;
        if (!ds4_gpu_tensor_write(rg->pos3, (uint64_t)rg->pos * 16u, pos3, 16u)) return false;
        if (!qwen4_ple_step(items[i].token, rg->ple_prev, ids + (uint64_t)i * DS4_N_PLE_HEADS)) return false;
    }
    return ds4_gpu_tensor_write(g->R, 0, row, (uint64_t)count * hc_dim * sizeof(float)) != 0;
}

static bool qwen4_batch_stage_ngrams(int count,
                                     const ds4_model *m, ds4_qwen4_gpu_graph *g,
                                     const uint32_t *ids) {
    float *row = g->host_row;
    if (!qwen4_ngram_read(m, ids, (size_t)count * DS4_N_PLE_HEADS, row)) {
        fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(errno));
        return false;
    }
    return ds4_gpu_tensor_write(g->ple_emb, 0, row,
                                (uint64_t)count * DS4_N_EMBD * sizeof(float)) != 0;
}

static uint64_t g_qwen4_batch_ngram_gpu_calls;

static bool qwen4_batch_ngram_gpu_wanted(const ds4_engine *e, const ds4_qwen4_gpu_graph *g) {
    if (!e || !g || !g->tok_ids || !g->ple_key || !g->ple_emb) return false;
    if (!qwen4_batch_ngram_gpu_on() || e->backend != DS4_BACKEND_METAL) return false;
    return qwen4_ngram_gpu_table_ready(e);
}

static bool qwen4_batch_stage_ngrams_gpu(const ds4_model *m, ds4_qwen4_gpu_graph *g,
                                         const uint32_t *ids, uint32_t n_rows) {
    const ds4_tensor *t = m ? m->ngram_tensor : NULL;
    if (!t || !m->ngram_map || !g || !g->ple_key || !g->ple_emb || !g->tok_ids || !ids || !n_rows ||
        DS4_N_PLE_HEADS == 0u ||
        (uint64_t)n_rows > UINT64_MAX / ((uint64_t)DS4_N_PLE_HEADS * sizeof(uint32_t))) {
        return false;
    }
    const uint64_t ids_bytes = (uint64_t)n_rows * DS4_N_PLE_HEADS * sizeof(uint32_t);
    if (ds4_gpu_tensor_bytes(g->ple_key) < ids_bytes) return false;
    ds4_gpu_tensor *bad = ds4_gpu_tensor_view(g->tok_ids, 0, sizeof(uint32_t));
    const bool ok = bad &&
        ds4_gpu_tensor_write(g->ple_key, 0, ids, ids_bytes) != 0 &&
        qwen4_graph_ngram_gather_gpu(m, g->ple_key, n_rows, g->ple_emb, bad);
    ds4_gpu_tensor_free(bad);
    if (ok) {
        g_qwen4_batch_ngram_gpu_calls++;
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: Qwen3.8 session batches gather n-gram rows on the GPU from the resident table "
                            "(DS4_QWEN4_BATCH_NGRAM_GPU=0 reads them on the host)\n");
        }
    }
    return ok;
}

static bool qwen4_batch_ngram_gpu_ok(const ds4_qwen4_gpu_graph *g) {
    if (!g || !g->tok_ids) return true;
    uint32_t bad = 0u;
    if (!ds4_gpu_tensor_read(g->tok_ids, 0, &bad, sizeof(bad))) return false;
    if (bad != 0u) {
        fprintf(stderr, "ds4: n-gram read failed: %s\n", strerror(EDOM));
        return false;
    }
    return true;
}

static bool qwen4_batch_rows_pooled(ds4_decode_item *items, int count, uint32_t *slots) {
    for (int i = 0; i < count; i++) {
        const int slot = items[i].session->qwen4_slot;
        if (slot < 0) return false;
        slots[i] = (uint32_t)slot;
    }
    return true;
}

static bool qwen4_ple_rows_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_PLE_ROWS"); on = !(e && strcmp(e, "0") == 0); }
    return on != 0 && !ds4_gpu_qwen4_rows_forms_disabled();
}

static bool qwen4_batch_ple_rows_snap2(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                       const ds4_gpu_qwen4_gdn_row *rows, const ds4_gpu_qwen4_gdn_snap2 *snap2,
                                       int count, uint32_t T) {
    const uint64_t entry0 = (uint64_t)DS4_N_LAYER * QWEN4_BATCH_MAX_ROWS;
    return ds4_gpu_qwen4_ple_rows_stage_snap2(g->batch_gdn_rows, entry0, rows, snap2, (uint32_t)count) &&
           ds4_gpu_qwen4_ple_conv_rows_tensor(g->R, g->ple_gated, g->ple_normed, m->map, m->size,
                                              l->ple_conv->abs_offset, l->ple_conv->type, g->batch_gdn_rows,
                                              entry0, rows, (uint32_t)count, T, DS4_N_EMBD * DS4_N_HC,
                                              DS4_N_PLE_CONV, DS4_N_PLE_NGRAM) != 0;
}

static bool qwen4_batch_ple_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                 const ds4_gpu_qwen4_gdn_row *rows, int count, uint32_t T) {
    return qwen4_batch_ple_rows_snap2(g, m, l, rows, NULL, count, T);
}

static bool qwen4_batch_lin_front(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  const ds4_gpu_qwen4_gdn_row *rows, int count, uint64_t entry0, uint32_t T) {
    return ds4_gpu_qwen4_gdn_front_rows_tensor(g->qkv, g->mixed, g->ga, g->gb, m->map, m->size,
                                               l->lin_conv->abs_offset, l->lin_alpha->abs_offset,
                                               l->lin_beta->abs_offset, l->lin_a->abs_offset,
                                               l->lin_dt_bias->abs_offset, l->lin_alpha->type, g->batch_gdn_rows,
                                               entry0, rows, (uint32_t)count, T, DS4_N_LIN_K_HEAD,
                                               DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV,
                                               DS4_N_EMBD) != 0;
}

static bool qwen4_batch_lin_scan_member_heads_snap2(const qwen4_batch_row *a, ds4_gpu_tensor *state,
                                                    ds4_gpu_tensor *snap_state, ds4_gpu_tensor *snap2_state,
                                                    uint32_t n, uint32_t nv) {
    return ds4_gpu_qwen4_gdn_scan_tensor(a->lin_o, state, a->qkv, a->ga, a->gb, n,
                                         DS4_N_LIN_K_HEAD, nv, DS4_N_LIN_HEAD_DIM,
                                         snap_state, 0u, snap2_state, 1u, NULL, 2u) != 0;
}

static bool qwen4_batch_lin_scan_member_heads(const qwen4_batch_row *a, ds4_gpu_tensor *state,
                                              ds4_gpu_tensor *snap_state, uint32_t n, uint32_t nv) {
    return qwen4_batch_lin_scan_member_heads_snap2(a, state, snap_state, NULL, n, nv);
}

static bool qwen4_batch_lin_scan_member_snap2(const qwen4_batch_row *a, ds4_gpu_tensor *state,
                                              ds4_gpu_tensor *snap_state, ds4_gpu_tensor *snap2_state,
                                              uint32_t n) {
    return qwen4_batch_lin_scan_member_heads_snap2(a, state, snap_state, snap2_state, n, DS4_N_LIN_V_HEAD);
}

static bool qwen4_batch_lin_scan_member(const qwen4_batch_row *a, ds4_gpu_tensor *state,
                                       ds4_gpu_tensor *snap_state, uint32_t n) {
    return qwen4_batch_lin_scan_member_heads(a, state, snap_state, n, DS4_N_LIN_V_HEAD);
}

static bool qwen4_batch_q8_pair(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1, const ds4_gpu_tensor *mixed,
                                const ds4_model *m, const ds4_tensor *w0, const ds4_tensor *w1, uint32_t T) {
    static int join = -1;
    if (join < 0) {
        const char *e = getenv("DS4_METAL_QWEN4_QKV_GATE_JOIN");
        join = e && e[0] ? strcmp(e, "0") != 0 : ds4_gpu_device_is_m5_apple_silicon() != 0;
        if (join)
            fprintf(stderr, "ds4: Qwen3.8 session batches project a delta-net layer's qkv and gate at 2 to 8 rows "
                            "in one Q8_0 dispatch, each the multi-token kernel's rows "
                            "(DS4_METAL_QWEN4_QKV_GATE_JOIN=0 makes two)\n");
    }
    if (join && T >= 2u && T <= 8u && w0->type == DS4_TENSOR_Q8_0 && w1->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_qwen4_q8_pair_tensor(out0, out1, m->map, m->size, w0->abs_offset, w1->abs_offset,
                                     DS4_N_EMBD, w0->dim[1], w1->dim[1], mixed, T))
        return true;
    return qwen4_gemv(out0, m, w0, mixed, T) && qwen4_gemv(out1, m, w1, mixed, T);
}

static bool qwen4_batch_qkv_gate(ds4_gpu_tensor *qkv, ds4_gpu_tensor *z, const ds4_gpu_tensor *mixed,
                                 const ds4_model *m, const ds4_layer_weights *l, uint32_t T) {
    return qwen4_batch_q8_pair(qkv, z, mixed, m, l->lin_qkv, l->lin_gate, T);
}

static bool qwen4_batch_split_rows2_on(const ds4_qwen4_gpu_graph *g) {
    return g->batch_gdn_rows != NULL && !ds4_gpu_qwen4_rows_forms_disabled();
}

static bool qwen4_batch_split_scan_rows_on(const ds4_qwen4_gpu_graph *g) {
    return qwen4_batch_split_rows2_on(g) && DS4_N_LIN_HEAD_DIM == 128u &&
           getenv("DS4_QWEN4_NO_BATCH_SCAN") == NULL && getenv("DS4_QWEN4_NO_GDN_R4") == NULL;
}

static bool qwen4_batch_linear_split_ragged(const qwen4_wide_member *mem, int count,
                                            const qwen4_batch_row *views,
                                            ds4_qwen4_gpu_graph *const *rowg,
                                            ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                            const ds4_layer_weights *l, uint32_t il, uint32_t T,
                                            bool *combined) {
    const uint32_t K = DS4_N_LIN_K_HEAD, D = DS4_N_LIN_HEAD_DIM;
    const uint32_t nv = g->tp_vheads, vh0 = g->tp_vh0;
    const uint32_t qk = 2u * K * D, vloc = nv * D, conv_loc = qk + vloc;
    const uint64_t hist_rows = DS4_N_LIN_CONV - 1u;
    const uint64_t v_tap0 = (uint64_t)(qk + vh0 * D) * DS4_N_LIN_CONV * sizeof(float);
    const uint32_t v_align = qwen4_tp_delta_align();
    if (count <= 0 || count > QWEN4_SESSION_MEMBERS || T == 0u || T > QWEN4_SESSION_ROWS ||
        (!mem && (uint32_t)count != T) ||
        2u * QWEN4_SESSION_MEMBERS > QWEN4_BATCH_MAX_ROWS ||
        K == 0u || v_align == 0u || nv == 0u || vh0 % v_align != 0u || nv % v_align != 0u ||
        vh0 > DS4_N_LIN_V_HEAD || nv > DS4_N_LIN_V_HEAD - vh0 ||
        ds4_gpu_tensor_bytes(g->qg) < (uint64_t)T * qk * sizeof(float))
        return false;

    const ds4_tensor w_qk = qwen4_tensor_rows(l->lin_qkv, 0u, qk);
    const ds4_tensor w_v = qwen4_tensor_rows(l->lin_qkv, (uint64_t)qk + (uint64_t)vh0 * D, vloc);
    const ds4_tensor w_z = qwen4_tensor_rows(l->lin_gate, (uint64_t)vh0 * D, vloc);
    const ds4_tensor w_a = qwen4_tensor_rows(l->lin_alpha, vh0, nv);
    const ds4_tensor w_b = qwen4_tensor_rows(l->lin_beta, vh0, nv);
    ds4_gpu_tensor *qk_part = g->qg, *v_part = g->lin_o;
    bool ok = qwen4_gemv(qk_part, m, &w_qk, g->mixed, T) &&
              qwen4_batch_q8_pair(v_part, g->z, g->mixed, m, &w_v, &w_z, T) &&
              qwen4_gemv(g->ga, m, &w_a, g->mixed, T) &&
              qwen4_gemv(g->gb, m, &w_b, g->mixed, T);
    if (!ok) return false;

    const bool use_rows2 = qwen4_batch_split_rows2_on(g);
    const bool scan_rows2 = qwen4_batch_split_scan_rows_on(g);
    const uint64_t entry0 = (uint64_t)il * QWEN4_BATCH_MAX_ROWS;
    ds4_gpu_qwen4_gdn_row grows_qk[QWEN4_SESSION_MEMBERS];
    ds4_gpu_qwen4_gdn_snap2 gsnap2_qk[QWEN4_SESSION_MEMBERS] = {{0}};
    if (use_rows2) {
        ds4_gpu_qwen4_gdn_row grows_v[QWEN4_SESSION_MEMBERS];
        ds4_gpu_qwen4_gdn_snap2 gsnap2_v[QWEN4_SESSION_MEMBERS] = {{0}};
        ds4_gpu_tensor *hv_views[QWEN4_SESSION_MEMBERS] = {0};
        ds4_gpu_tensor *shv_views[QWEN4_SESSION_MEMBERS] = {0};
        ds4_gpu_tensor *shv2_views[QWEN4_SESSION_MEMBERS] = {0};
        for (int i = 0; ok && i < count; i++) {
            const ds4_qwen4_gpu_graph *r = mem ? &mem[i].session->qwen4_graph : rowg[i];
            const uint32_t row0 = mem ? mem[i].row0 : (uint32_t)i;
            const uint32_t n_tok = mem ? mem[i].n : 1u;
            const bool snap1 = r->snap_after_first && r->snap_lin_state[il] && r->snap_lin_hist[il] && n_tok >= 2u;
            const bool snap2 = r->snap_after_second && r->snap2_lin_state[il] && r->snap2_lin_hist[il] && n_tok >= 3u;
            hv_views[i] = ds4_gpu_tensor_view(r->layer_lin_hist[il],
                                              hist_rows * qk * sizeof(float),
                                              hist_rows * vloc * sizeof(float));
            ok = hv_views[i] != NULL;
            if (ok && snap1) {
                shv_views[i] = ds4_gpu_tensor_view(r->snap_lin_hist[il],
                                                   hist_rows * qk * sizeof(float),
                                                   hist_rows * vloc * sizeof(float));
                ok = shv_views[i] != NULL;
            }
            if (ok && snap2) {
                shv2_views[i] = ds4_gpu_tensor_view(r->snap2_lin_hist[il],
                                                    hist_rows * qk * sizeof(float),
                                                    hist_rows * vloc * sizeof(float));
                ok = shv2_views[i] != NULL;
            }
            grows_qk[i] = (ds4_gpu_qwen4_gdn_row){ .state = r->layer_lin_state[il],
                                                   .hist = r->layer_lin_hist[il],
                                                   .snap_state = snap1 ? r->snap_lin_state[il] : NULL,
                                                   .snap_hist = snap1 ? r->snap_lin_hist[il] : NULL,
                                                   .row0 = row0, .n_tok = n_tok };
            gsnap2_qk[i] = (ds4_gpu_qwen4_gdn_snap2){ .snap2_state = snap2 ? r->snap2_lin_state[il] : NULL,
                                                      .snap2_hist = snap2 ? r->snap2_lin_hist[il] : NULL };
            grows_v[i] = (ds4_gpu_qwen4_gdn_row){ .state = r->layer_lin_state[il],
                                                  .hist = hv_views[i],
                                                  .snap_state = NULL,
                                                  .snap_hist = shv_views[i],
                                                  .row0 = row0, .n_tok = n_tok };
            gsnap2_v[i] = (ds4_gpu_qwen4_gdn_snap2){ .snap2_state = NULL,
                                                     .snap2_hist = shv2_views[i] };
        }
        if (ok) {
            ok = ds4_gpu_qwen4_gdn_rows_stage_snap2(g->batch_gdn_rows, entry0, grows_qk, gsnap2_qk, (uint32_t)count) &&
                 ds4_gpu_qwen4_gdn_rows_stage_snap2(g->batch_gdn_rows, entry0 + QWEN4_SESSION_MEMBERS,
                                                    grows_v, gsnap2_v, (uint32_t)count) &&
                 ds4_gpu_qwen4_conv_stream_rows2_tensor(qk_part, m->map, m->size, l->lin_conv->abs_offset,
                                                        g->batch_gdn_rows, entry0, grows_qk, (uint32_t)count,
                                                        T, qk, DS4_N_LIN_CONV, qk, 1) &&
                 ds4_gpu_qwen4_conv_stream_rows2_tensor(v_part, m->map, m->size, l->lin_conv->abs_offset + v_tap0,
                                                        g->batch_gdn_rows, entry0 + QWEN4_SESSION_MEMBERS,
                                                        grows_v, (uint32_t)count, T, vloc, DS4_N_LIN_CONV,
                                                        vloc, 1);
        }
        for (int i = 0; i < count; i++) {
            ds4_gpu_tensor_free(shv2_views[i]);
            ds4_gpu_tensor_free(shv_views[i]);
            ds4_gpu_tensor_free(hv_views[i]);
        }
    } else {
        for (int i = 0; ok && i < count; i++) {
            const ds4_qwen4_gpu_graph *r = mem ? &mem[i].session->qwen4_graph : rowg[i];
            const uint32_t row0 = mem ? mem[i].row0 : (uint32_t)i;
            const uint32_t n_tok = mem ? mem[i].n : 1u;
            const bool snap1 = r->snap_after_first && r->snap_lin_hist[il] && n_tok >= 2u;
            const bool snap2 = r->snap_after_second && r->snap2_lin_hist[il] && n_tok >= 3u;
            ds4_gpu_tensor *hist = r->layer_lin_hist[il];
            for (uint32_t tok = 0; ok && tok < n_tok; tok++) {
                ds4_gpu_tensor *hqk = ds4_gpu_tensor_view(hist, 0, hist_rows * qk * sizeof(float));
                ds4_gpu_tensor *hv = ds4_gpu_tensor_view(hist, hist_rows * qk * sizeof(float),
                                                         hist_rows * vloc * sizeof(float));
                ds4_gpu_tensor *xqk = ds4_gpu_tensor_view(qk_part, (uint64_t)(row0 + tok) * qk * sizeof(float),
                                                          (uint64_t)qk * sizeof(float));
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(v_part, (uint64_t)(row0 + tok) * vloc * sizeof(float),
                                                         (uint64_t)vloc * sizeof(float));
                ok = hqk && hv && xqk && xv &&
                     ds4_gpu_qwen4_conv_stream_tensor(xqk, hqk, m->map, m->size, l->lin_conv->abs_offset,
                                                      1u, qk, DS4_N_LIN_CONV, true) &&
                     ds4_gpu_qwen4_conv_stream_tensor(xv, hv, m->map, m->size, l->lin_conv->abs_offset + v_tap0,
                                                      1u, vloc, DS4_N_LIN_CONV, true);
                ds4_gpu_tensor_free(xv);
                ds4_gpu_tensor_free(xqk);
                ds4_gpu_tensor_free(hv);
                ds4_gpu_tensor_free(hqk);
                if (ok && tok == 0u && snap1) {
                    ok = ds4_gpu_tensor_copy(r->snap_lin_hist[il], 0, hist, 0,
                                             hist_rows * conv_loc * sizeof(float)) != 0;
                } else if (ok && tok == 1u && snap2) {
                    ok = ds4_gpu_tensor_copy(r->snap2_lin_hist[il], 0, hist, 0,
                                             hist_rows * conv_loc * sizeof(float)) != 0;
                }
            }
        }
    }
    if (ok) ok = ds4_gpu_core_concat_rows_tensor(g->qkv, qk_part, v_part, T, qk, vloc) != 0;
    if (ok) {
        ok = ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size,
                                           l->lin_a->abs_offset + (uint64_t)vh0 * sizeof(float),
                                           l->lin_dt_bias->abs_offset + (uint64_t)vh0 * sizeof(float),
                                           T, K, nv, D) != 0;
    }
    bool gdn_out_done = false;
    ds4_gpu_qwen4_set_gdn_vh0(vh0);
    if (ok && scan_rows2 && ds4_env_flag("DS4_QWEN4_GDN_SCAN_OUT", false)) {
        ok = ds4_gpu_qwen4_gdn_scan_out_rows_tensor(g->lin_o, g->qkv, g->ga, g->gb, g->z, m->map, m->size,
                                                    l->lin_norm->abs_offset, g->batch_gdn_rows, entry0,
                                                    grows_qk, (uint32_t)count, T, K, nv, D, conv_loc, vloc,
                                                    DS4_RMS_EPS) != 0;
        gdn_out_done = ok;
    } else if (ok && scan_rows2) {
        ok = ds4_gpu_qwen4_gdn_scan_rows2_tensor(g->lin_o, g->qkv, g->ga, g->gb, g->batch_gdn_rows, entry0,
                                                 grows_qk, (uint32_t)count, T, K, nv, D, conv_loc, vloc) != 0;
    } else {
        for (int i = 0; ok && i < count; i++) {
            const ds4_qwen4_gpu_graph *r = mem ? &mem[i].session->qwen4_graph : rowg[i];
            const uint32_t n_tok = mem ? mem[i].n : 1u;
            ds4_gpu_tensor *s1 = (r->snap_after_first && n_tok >= 2u) ? r->snap_lin_state[il] : NULL;
            ds4_gpu_tensor *s2 = (r->snap_after_second && n_tok >= 3u) ? r->snap2_lin_state[il] : NULL;
            ok = qwen4_batch_lin_scan_member_heads_snap2(&views[i], r->layer_lin_state[il], s1, s2, n_tok, nv);
        }
    }
    ds4_gpu_qwen4_set_gdn_vh0(0u);
    *combined = false;
    return ok &&
           (gdn_out_done ||
            ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset,
                                         T, nv, D, DS4_RMS_EPS, NULL, 0u) != 0) &&
           qwen4_tp_cols_proj(g->blk, m, l->lin_out, (uint64_t)vh0 * D, vloc, g->lin_o, T);
}

static bool qwen4_batch_linear_split(int count,
                                     const qwen4_batch_row *views,
                                     ds4_qwen4_gpu_graph *const *rowg,
                                     ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                     const ds4_layer_weights *l, uint32_t il, uint32_t T,
                                     bool *combined) {
    return qwen4_batch_linear_split_ragged(NULL, count, views, rowg, g, m, l, il, T, combined);
}

static bool qwen4_batch_linear(ds4_decode_item *items, int count,
                               const qwen4_batch_row *views,
                               ds4_qwen4_gpu_graph *const *rowg,
                               ds4_qwen4_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t T,
                               bool combine, bool *combined, const qwen4_batch_tiles *v) {
    if (g->tp_delta_split)
        return qwen4_batch_linear_split(count, views, rowg, g, m, l, il, T, combined);
    if (T <= 16u) {
        if (!qwen4_batch_qkv_gate(g->qkv, g->z, g->mixed, m, l, T)) return false;
    } else {
        for (uint32_t row0 = 0, i = 0; row0 < T; row0 += QWEN4_SESSION_EXACT_ROWS, i++) {
            if (!qwen4_batch_qkv_gate(v->qkv[i], v->z[i], v->mixed[i], m, l, qwen4_batch_tile_rows(T, row0)))
                return false;
        }
    }
    ds4_engine *e = items[0].session->engine;
    uint32_t slots[QWEN4_BATCH_MAX_ROWS];
    const bool pooled = e->qwen4_lin_state_pool[il] &&
        getenv("DS4_QWEN4_NO_BATCH_SCAN") == NULL &&
        qwen4_batch_rows_pooled(items, count, slots);
    const uint64_t hist_floats = (uint64_t)(DS4_N_LIN_CONV - 1u) * DS4_N_LIN_CONV_DIM;
    const bool front = qwen4_graph_fused(rowg[0], 1u) && !ds4_gpu_qwen4_rows_forms_disabled();
    const bool scan_rows = qwen4_batch_scan_rows_on(T > QWEN4_SESSION_EXACT_ROWS);
    const bool scan_rows2 = front && qwen4_batch_scan_rows_on(true);
    ds4_gpu_qwen4_gdn_row grows[QWEN4_BATCH_MAX_ROWS];
    const uint64_t entry0 = (uint64_t)il * QWEN4_BATCH_MAX_ROWS;
    if (front) {
        for (int i = 0; i < count; i++) {
            grows[i] = (ds4_gpu_qwen4_gdn_row){ .state = rowg[i]->layer_lin_state[il],
                                                .hist = rowg[i]->layer_lin_hist[il],
                                                .row0 = (uint32_t)i, .n_tok = 1u };
        }
        if (!ds4_gpu_qwen4_gdn_rows_stage(g->batch_gdn_rows, entry0, grows, (uint32_t)count)) return false;
        if (!qwen4_batch_lin_front(g, m, l, grows, count, entry0, T)) return false;
    } else {
        if (!qwen4_batch_project(g->ga, m, l->lin_alpha, g->mixed, T, v->ga, v->mixed) ||
            !qwen4_batch_project(g->gb, m, l->lin_beta, g->mixed, T, v->gb, v->mixed))
            return false;
        if (pooled) {
            if (ds4_gpu_qwen4_conv_stream_rows_tensor(
                    g->qkv, e->qwen4_lin_hist_pool[il], m->map, m->size, l->lin_conv->abs_offset,
                    slots, (uint32_t)count, DS4_N_LIN_CONV_DIM, DS4_N_LIN_CONV,
                    (uint32_t)hist_floats, DS4_N_LIN_CONV_DIM, 1) == 0) {
                return false;
            }
        } else {
            for (int i = 0; i < count; i++) {
                if (!ds4_gpu_qwen4_conv_stream_tensor(views[i].qkv, rowg[i]->layer_lin_hist[il],
                                                      m->map, m->size, l->lin_conv->abs_offset,
                                                      1u, DS4_N_LIN_CONV_DIM, DS4_N_LIN_CONV, true)) {
                    return false;
                }
            }
        }
        if (!ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size,
                                           l->lin_a->abs_offset, l->lin_dt_bias->abs_offset,
                                           T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                                           DS4_N_LIN_HEAD_DIM)) {
            return false;
        }
    }
    bool gdn_out_done = false;
    const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
    const bool scan_out_fused = front && scan_rows && (pooled || T >= 2u) &&
        getenv("DS4_QWEN4_NO_BATCH_SCAN") == NULL && getenv("DS4_QWEN4_NO_GDN_R4") == NULL &&
        ds4_env_flag("DS4_QWEN4_GDN_SCAN_OUT", false);
    if (scan_out_fused) {
        if (!ds4_gpu_qwen4_gdn_scan_out_rows_tensor(
                g->lin_o, g->qkv, g->ga, g->gb, g->z, m->map, m->size, l->lin_norm->abs_offset,
                g->batch_gdn_rows, entry0, grows, (uint32_t)count, T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV_DIM, (uint32_t)v_dim, DS4_RMS_EPS)) {
            return false;
        }
        gdn_out_done = true;
    } else if (pooled && scan_rows) {
        if (ds4_gpu_qwen4_gdn_scan_rows_tensor(
                g->lin_o, e->qwen4_lin_state_pool[il], g->qkv, g->ga, g->gb,
                slots, (uint32_t)count, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                DS4_N_LIN_HEAD_DIM, (uint32_t)(v_dim * DS4_N_LIN_HEAD_DIM),
                DS4_N_LIN_CONV_DIM, (uint32_t)v_dim) == 0) {
            return false;
        }
    } else if (scan_rows2) {
        if (!ds4_gpu_qwen4_gdn_scan_rows2_tensor(g->lin_o, g->qkv, g->ga, g->gb, g->batch_gdn_rows, entry0,
                grows, (uint32_t)count, T, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV_DIM, (uint32_t)v_dim)) return false;
    } else {
        for (int i = 0; i < count; i++) {
            if (!qwen4_batch_lin_scan_member(&views[i], rowg[i]->layer_lin_state[il], NULL, 1u)) return false;
        }
    }
    *combined = combine;
    return (gdn_out_done ||
            ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size,
                                         l->lin_norm->abs_offset, T, DS4_N_LIN_V_HEAD,
                                         DS4_N_LIN_HEAD_DIM, DS4_RMS_EPS, NULL, 0u) != 0) &&
           qwen4_batch_proj_out(g, m, l->lin_out, g->lin_o, T, combine, v, v->lin_o);
}

static bool qwen4_batch_attention_entries(ds4_gpu_qwen4_attn_row *rows, uint32_t n_rows,
                                          ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                          const ds4_layer_weights *l, uint32_t il) {
    const uint32_t ratio = 4u;
    const uint32_t n_head = qwen4_attn_heads(g);
    const uint32_t n_core_kv = qwen4_attn_core_kv(g);
    const float scale = 1.0f / sqrtf((float)DS4_N_HEAD_DIM);
    uint32_t n_block_stride = 0;
    bool any_sparse = false, any_block = false, distinct_ik = true;
    for (uint32_t i = 0; i < n_rows; i++) {
        const uint32_t n_blocks = (rows[i].pos + 1u) / ratio;
        if (n_blocks > n_block_stride) n_block_stride = n_blocks;
        any_sparse |= rows[i].use_sel != 0;
        if ((rows[i].pos + 1u) % ratio == 0u) {
            any_block = true;
            for (uint32_t j = 0; j < n_rows && distinct_ik; j++) {
                if (j != i && rows[j].ik_cache == rows[i].ik_cache) distinct_ik = false;
            }
        }
    }
    const uint64_t entry0 = (uint64_t)il * QWEN4_BATCH_MAX_ROWS;
    if (g->tp_attn_split)
        ds4_gpu_qwen4_set_attn_kv_window(g->tp_head0 / (DS4_N_HEAD / DS4_N_HEAD_KV), DS4_N_HEAD_KV);
    const bool fuse_block = any_block && distinct_ik && ds4_env_flag("DS4_QWEN4_ATTN_PREP_FAST", true);
    bool ok = ds4_gpu_qwen4_attn_rows_stage(g->batch_attn_rows, entry0, rows, n_rows, ratio) != 0;
    if (ok && fuse_block) {
        ok = ds4_gpu_qwen4_attn_prep_block_rows_tensor(
                g->q, g->gate, g->iqn, g->qg, g->kp, g->vp, g->iq, g->ik,
                g->batch_attn_rows, entry0, rows, n_rows, m->map, m->size,
                l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                l->indexer_q_norm->abs_offset, l->indexer_k_norm->abs_offset,
                ratio, n_head, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT,
                DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
    } else if (ok) {
        ok = ds4_gpu_qwen4_attn_prep_rows_tensor(g->q, g->gate, g->iqn, g->qg, g->kp, g->vp, g->iq, g->ik,
                                                 g->batch_attn_rows, entry0, rows, n_rows, m->map, m->size,
                                                 l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                                 l->indexer_q_norm->abs_offset, n_head, DS4_N_HEAD_KV,
                                                 DS4_N_HEAD_DIM, DS4_N_ROT, DS4_N_INDEXER_HEAD,
                                                 DS4_N_INDEXER_HEAD_DIM, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
        if (ok && any_block) {
            ok = ds4_gpu_qwen4_idx_block_key_rows_tensor(g->batch_attn_rows, entry0, rows, n_rows, m->map, m->size,
                                                         l->indexer_k_norm->abs_offset, ratio,
                                                         DS4_N_INDEXER_HEAD_DIM, DS4_N_ROT, DS4_ROPE_FREQ_BASE,
                                                         DS4_RMS_EPS) != 0;
        }
    }
    if (ok && any_sparse) {
        ok = ds4_gpu_qwen4_idx_score_rows_tensor(g->score, g->tile_max, g->iqn, g->batch_attn_rows, entry0,
                                                 rows, n_rows, n_block_stride, DS4_N_INDEXER_HEAD,
                                                 DS4_N_INDEXER_HEAD_DIM, ratio) &&
             ds4_gpu_qwen4_idx_select_rows_tensor(g->sel_blocks, g->score, g->tile_max, g->batch_attn_rows,
                                                  entry0, rows, n_rows, n_block_stride, g->k_blocks) &&
             ds4_gpu_qwen4_idx_expand_rows_tensor(g->sel_tokens, g->n_sel, g->sel_blocks, g->batch_attn_rows,
                                                  entry0, n_rows, g->k_blocks, ratio, g->sel_stride);
    }
    return ok && ds4_gpu_qwen4_attn_decode_rows_tensor(g->attn_o, g->q, g->gate, g->sel_tokens, g->n_sel,
                                                       g->batch_attn_part, g->batch_attn_rows, entry0, rows,
                                                       n_rows, n_head, n_core_kv, DS4_N_HEAD_DIM,
                                                       g->sel_stride, scale);
}

static ds4_gpu_qwen4_attn_row qwen4_batch_attention_row(const ds4_qwen4_gpu_graph *r, uint32_t il,
                                                       uint32_t pos, uint32_t sparse_pos) {
    return (ds4_gpu_qwen4_attn_row){
        .k_cache = r->layer_k_cache[il], .v_cache = r->layer_v_cache[il],
        .ik_cache = r->layer_ik_cache[il], .block_key = r->layer_block_key[il],
        .pos3 = r->pos3, .pos = pos, .use_sel = pos >= sparse_pos,
    };
}

static bool qwen4_batch_attention_member(ds4_qwen4_gpu_graph *r, const qwen4_batch_row *a,
                                         const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                                         uint32_t pos0, uint32_t n) {
    const bool nextn_alone = DS4_N_NEXTN_PREDICT > 0u && il >= DS4_N_LAYER - DS4_N_NEXTN_PREDICT && r->tp_world >= 2u;
    if (nextn_alone) qwen4_graph_tp_world_alone(r, true);
    const uint32_t ratio = 4u;
    if (!ds4_gpu_qwen4_attn_prep_tensor(a->q, a->gate, r->layer_k_cache[il],
                                         r->layer_v_cache[il], a->iqn, r->layer_ik_cache[il],
                                         a->qg, a->kp, a->vp, a->iq, a->ik, r->pos3,
                                         m->map, m->size, l->attn_q_norm->abs_offset,
                                         l->attn_k_norm->abs_offset, l->indexer_q_norm->abs_offset,
                                         n, qwen4_attn_heads(r), DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT,
                                         DS4_N_INDEXER_HEAD, DS4_N_INDEXER_HEAD_DIM,
                                         pos0, r->ctx_cap, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) {
        if (nextn_alone) qwen4_graph_tp_world_alone(r, false);
        return false;
    }
    const uint32_t first_block = pos0 / ratio;
    const uint32_t n_blocks_after = (pos0 + n) / ratio;
    if (n_blocks_after > first_block &&
        !ds4_gpu_qwen4_idx_block_key_tensor(r->layer_block_key[il], r->layer_ik_cache[il],
                                             r->pos3, m->map, m->size, l->indexer_k_norm->abs_offset,
                                             first_block, n_blocks_after - first_block, ratio,
                                             DS4_N_INDEXER_HEAD_DIM, DS4_N_ROT, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS)) {
        if (nextn_alone) qwen4_graph_tp_world_alone(r, false);
        return false;
    }
    if (r->tp_attn_split)
        ds4_gpu_qwen4_set_attn_kv_window(r->tp_head0 / (DS4_N_HEAD / DS4_N_HEAD_KV), DS4_N_HEAD_KV);
    const uint32_t sp0 = r->sel_dump_sp0, dump_rows = r->sel_dump_rows;
    const bool ok = qwen4_graph_attention_core(r, il, a->q, a->gate, a->iqn, a->attn_o, n_blocks_after, pos0, n);
    r->sel_dump_sp0 = sp0;
    r->sel_dump_rows = dump_rows;
    if (nextn_alone) qwen4_graph_tp_world_alone(r, false);
    return ok;
}

static bool qwen4_batch_attention_ragged(const qwen4_wide_member *mem, int count, uint32_t T,
                                         const uint32_t *positions, const qwen4_batch_row *views,
                                         ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                         const ds4_layer_weights *l, uint32_t il) {
    if (views) {
        for (int i = 0; i < count; i++) {
            ds4_qwen4_gpu_graph *r = &mem[i].session->qwen4_graph;
            const uint32_t pos0 = positions ? positions[i] : r->pos;
            if (!qwen4_batch_attention_member(r, &views[i], m, l, il, pos0, mem[i].n)) return false;
        }
        return true;
    }
    if (T > QWEN4_BATCH_MAX_ROWS) return false;
    ds4_gpu_qwen4_attn_row rows[QWEN4_BATCH_MAX_ROWS];
    const uint32_t sparse_pos = (g->k_blocks + 1u) * 4u - 1u;
    for (int i = 0; i < count; i++) {
        const ds4_qwen4_gpu_graph *r = &mem[i].session->qwen4_graph;
        const uint32_t pos0 = positions ? positions[i] : r->pos;
        if (pos0 > r->ctx_cap || mem[i].n > r->ctx_cap - pos0) return false;
        for (uint32_t t = 0; t < mem[i].n; t++)
            rows[mem[i].row0 + t] = qwen4_batch_attention_row(r, il, pos0 + t, sparse_pos);
    }
    return qwen4_batch_attention_entries(rows, T, g, m, l, il);
}

static bool qwen4_batch_attention_rows(int count, ds4_qwen4_gpu_graph *const *rowg,
                                       ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                       const ds4_layer_weights *l, uint32_t il) {
    const uint32_t sparse_pos = (g->k_blocks + 1u) * 4u - 1u;
    ds4_gpu_qwen4_attn_row rows[QWEN4_BATCH_MAX_ROWS];
    for (int i = 0; i < count; i++) {
        const ds4_qwen4_gpu_graph *r = rowg[i];
        rows[i] = qwen4_batch_attention_row(r, il, r->pos, sparse_pos);
        if (r->pos >= r->ctx_cap) return false;
    }
    return qwen4_batch_attention_entries(rows, (uint32_t)count, g, m, l, il);
}

static bool qwen4_batch_attn_proj_out(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                      const ds4_layer_weights *l, uint32_t T,
                                      bool combine, const qwen4_batch_tiles *v) {
    if (!g->tp_attn_split)
        return qwen4_batch_proj_out(g, m, l->attn_output, g->attn_o, T, combine, v, v->attn_o);
    return qwen4_tp_cols_proj(g->blk, m, l->attn_output,
                              (uint64_t)g->tp_head0 * DS4_N_HEAD_DIM,
                              (uint64_t)g->tp_heads * DS4_N_HEAD_DIM, g->attn_o, T);
}

static bool qwen4_batch_attention(int count, ds4_qwen4_gpu_graph *const *rowg, const qwen4_batch_row *views,
                                  ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il, uint32_t T,
                                  bool combine, bool *combined, const qwen4_batch_tiles *v) {
    *combined = false;
    bool ok = qwen4_batch_attn_projections(g, m, l, T, v);
    if (ok && qwen4_batch_attn_rows_on(true, T > QWEN4_SESSION_EXACT_ROWS)) {
        *combined = combine && !g->tp_attn_split;
        return qwen4_batch_attention_rows(count, rowg, g, m, l, il) &&
               qwen4_batch_attn_proj_out(g, m, l, T, *combined, v);
    }
    for (int i = 0; ok && i < count; i++)
        ok = qwen4_batch_attention_member(rowg[i], &views[i], m, l, il, rowg[i]->pos, 1u);
    *combined = combine && !g->tp_attn_split;
    return ok && qwen4_batch_attn_proj_out(g, m, l, T, *combined, v);
}

static bool qwen4_batch_ffn_mix(ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                const ds4_layer_weights *l, uint32_t T, bool combined,
                                bool fusions, qwen4_batch_tiles *v) {
    const bool fused = fusions && l->hc_ffn_inject->type == DS4_TENSOR_F16;
    if (!fused) {
        if (!combined &&
            ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, T, DS4_N_EMBD, DS4_N_HC) == 0)
            return false;
        return qwen4_batch_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up,
                                  l->hc_ffn_inject, T, v, false);
    }
    if (!ds4_gpu_qwen4_hc_combine_norm_tensor(g->hc_u, g->blk, g->inj, g->xn, g->inj_alt, g->R,
                                              m->map, m->size, l->hc_ffn_norm->abs_offset,
                                              l->hc_ffn_inject->abs_offset, l->hc_ffn_inject->type,
                                              T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC, DS4_RMS_EPS))
        return false;
    if (qwen4_tp_opt_on()) {
        ds4_gpu_tensor *swap = g->R; g->R = g->hc_u; g->hc_u = swap;
        swap = g->inj; g->inj = g->inj_alt; g->inj_alt = swap;
        if (T > QWEN4_SESSION_EXACT_ROWS)
            return qwen4_batch_hc_project(g, m, l->hc_ffn_down, l->hc_ffn_up, T, v, false, true);
    } else {
        if (T > QWEN4_SESSION_EXACT_ROWS &&
            !qwen4_batch_hc_project(g, m, l->hc_ffn_down, l->hc_ffn_up, T, v, false, true)) return false;
        ds4_gpu_tensor *swap = g->R; g->R = g->hc_u; g->hc_u = swap;
        swap = g->inj; g->inj = g->inj_alt; g->inj_alt = swap;
        if (T > QWEN4_SESSION_EXACT_ROWS) return true;
    }
    return qwen4_hc_down(g->lo, m, l->hc_ffn_down, g->xn, T) &&
        ds4_gpu_qwen4_hc_gate_mix_tensor(g->mixed, g->xn, g->lo, m->map, m->size,
                                         l->hc_ffn_up->abs_offset, l->hc_ffn_up->type,
                                         T, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_LOWRANK);
}

typedef struct {
    bool active;
    ds4_qwen4_gpu_graph *arena;
    int count;
    ds4_session *sessions[QWEN4_SESSION_MEMBERS];
    bool qual[QWEN4_SESSION_MEMBERS];
    bool primed[QWEN4_SESSION_MEMBERS];
    uint32_t pos0[QWEN4_SESSION_MEMBERS];
} qwen4_plain_mtp_sync_state;

static __thread qwen4_plain_mtp_sync_state g_qwen4_plain_mtp_sync;
static uint64_t g_qwen4_batch_mtp_sync_in_cb_calls;
static uint64_t g_qwen4_batch_mtp_sync_batched_waves;

static bool qwen4_batch_mtp_sync_fused_on(void) {
    const char *e = getenv("DS4_QWEN4_BATCH_MTP_SYNC_FUSED");
    return !(e && e[0] && strcmp(e, "0") == 0);
}

static bool qwen4_batch_mtp_proj(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                                 const ds4_gpu_tensor *x, uint32_t n) {
    if (w->type == DS4_TENSOR_Q8_0 && n <= QWEN4_SESSION_EXACT_ROWS && !ds4_gpu_narrow_has(m->map, w->abs_offset))
        return ds4_gpu_qwen4_matmul_q8_0_tensor(out, m->map, m->size, w->abs_offset, w->dim[0], w->dim[1], x, n) != 0;
    return qwen4_gemv(out, m, w, x, n);
}

static uint32_t qwen4_batch_mtp_prime_wave_chunk(const ds4_qwen4_gpu_graph *g, uint32_t P) {
    if (!g || P == 0u) return 0u;
    const uint64_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint64_t kv_dim = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint32_t max_chunk = P < QWEN4_SESSION_MEMBERS ? P : QWEN4_SESSION_MEMBERS;
    for (uint32_t pass = 0; pass < 2u; pass++) {
        const uint32_t chunk = pass == 0u ? max_chunk
            : (P < QWEN4_SESSION_EXACT_ROWS ? P : QWEN4_SESSION_EXACT_ROWS);
        if (pass == 1u && chunk == max_chunk) break;
        const uint64_t proj_bytes = (uint64_t)chunk * (hc + 1u) * E * sizeof(float);
        if (ds4_gpu_tensor_bytes(g->mid) >= proj_bytes &&
            ds4_gpu_tensor_bytes(g->part) >= 2u * proj_bytes &&
            ds4_gpu_tensor_bytes(g->xn) >= (uint64_t)chunk * hc * E * sizeof(float) &&
            ds4_gpu_tensor_bytes(g->lo) >= (uint64_t)chunk * DS4_N_HC_LOWRANK * sizeof(float) &&
            ds4_gpu_tensor_bytes(g->mixed) >= (uint64_t)chunk * E * sizeof(float) &&
            ds4_gpu_tensor_bytes(g->kp) >= (uint64_t)chunk * kv_dim * sizeof(float) &&
            ds4_gpu_tensor_bytes(g->vp) >= (uint64_t)chunk * kv_dim * sizeof(float) &&
            ds4_gpu_tensor_bytes(g->ik) >= (uint64_t)chunk * DS4_N_INDEXER_HEAD_DIM * sizeof(float))
            return chunk;
    }
    return 0u;
}

static bool qwen4_batch_mtp_prime_wave_can(const ds4_qwen4_gpu_graph *g, const ds4_weights *w,
                                           ds4_qwen4_gpu_graph *const *targets, const int *tokens,
                                           const uint32_t *pos, uint32_t P) {
    if (!g || !w || !targets || !tokens || !pos || P == 0u || P > QWEN4_SESSION_MEMBERS ||
        DS4_N_LAYER < 2u || DS4_N_NEXTN_PREDICT == 0u || g->tp_attn_split ||
        !g->hc_u || g->hc_u == g->R || !g->batch_head_x || !g->batch_attn_rows ||
        !qwen4_batch_attn_rows_on(true, false))
        return false;
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    if (!w->token_embd || !l->nextn_enorm || !l->nextn_hnorm || !l->nextn_eh_proj ||
        !l->hc_attn_norm || !l->hc_attn_down || !l->hc_attn_up ||
        !l->attn_k || !l->attn_v || !l->indexer_k_proj ||
        !l->attn_q_norm || !l->attn_k_norm || !l->indexer_q_norm || !l->indexer_k_norm)
        return false;
    const uint64_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint32_t chunk = qwen4_batch_mtp_prime_wave_chunk(g, P);
    const uint64_t head_x_need = ((uint64_t)QWEN4_SESSION_MEMBERS * E + P) * sizeof(float);
    if (!chunk ||
        ds4_gpu_tensor_bytes(g->batch_head_x) < head_x_need ||
        ds4_gpu_tensor_bytes(g->hc_u) < (uint64_t)P * hc * E * sizeof(float))
        return false;
    for (uint32_t k = 0; k < P; k++) {
        const ds4_qwen4_gpu_graph *tg = targets[k];
        if (!tg || tokens[k] < 0 || tokens[k] >= (int)DS4_N_VOCAB || pos[k] >= tg->ctx_cap ||
            !tg->layer_k_cache[il] || !tg->layer_v_cache[il] ||
            !tg->layer_ik_cache[il] || !tg->layer_block_key[il] || !tg->pos3)
            return false;
    }
    return true;
}

static bool qwen4_batch_mtp_prime_wave(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                       ds4_qwen4_gpu_graph *const *targets, const int *tokens,
                                       const uint32_t *pos, uint32_t P) {
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
    const ds4_tensor *te = w->token_embd;
    bool gathered = false;
    if (qwen4_mtp_embed_gpu_type_ok(te->type)) {
        int32_t ids[QWEN4_SESSION_MEMBERS];
        for (uint32_t k = 0; k < P; k++) ids[k] = tokens[k];
        ds4_gpu_tensor *tok_view = ds4_gpu_tensor_view(
            g->batch_head_x, (uint64_t)QWEN4_SESSION_MEMBERS * emb_bytes, (uint64_t)P * sizeof(int32_t));
        if (tok_view && ds4_gpu_tensor_write(tok_view, 0, ids, (uint64_t)P * sizeof(int32_t)) != 0) {
            gathered = te->type == DS4_TENSOR_BF16
                ? ds4_gpu_embed_tokens_hc_bf16_tensor(g->batch_head_x, tok_view, m->map, m->size,
                                                      te->abs_offset, (uint32_t)te->dim[1], P, E, 1u) != 0
                : ds4_gpu_embed_tokens_quant_tensor(g->batch_head_x, tok_view, m->map, m->size,
                                                    te->abs_offset, te->type, (uint32_t)te->dim[1], P, E) != 0;
        }
        ds4_gpu_tensor_free(tok_view);
    }
    if (!gathered) {
        for (uint32_t k = 0; k < P; k++)
            qwen4_ref_row(m, te, (uint64_t)tokens[k], g->host_row + (uint64_t)k * E);
        if (!ds4_gpu_tensor_write(g->batch_head_x, 0, g->host_row, (uint64_t)P * emb_bytes)) return false;
    }

    const uint32_t exact_cap = ds4_gpu_verify_rows_exact(), exact_own = g->verify_rows_exact;
    const bool q8_exact = g_qwen4_batch_q8_exact;
    g->verify_rows_exact = DS4_SPEC_WINDOW_MAX;
    ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
    g_qwen4_batch_q8_exact = false;
    ds4_gpu_tensor_set_stream_bf16(g->hc_u, 0);

    const uint32_t wave_chunk = qwen4_batch_mtp_prime_wave_chunk(g, P);
    const bool use_mm = ds4_env_flag("DS4_QWEN4_MTP_PRIME_MM", true);
    const bool k_multi = qwen4_graph_fused(g, 1u) &&
        !ds4_gpu_narrow_has(m->map, l->attn_k->abs_offset) &&
        !ds4_gpu_narrow_has(m->map, l->attn_v->abs_offset) &&
        !ds4_gpu_narrow_has(m->map, l->indexer_k_proj->abs_offset);
    bool ok = wave_chunk != 0u;
    for (uint32_t off = 0; ok && off < P; off += wave_chunk) {
        const uint32_t n = P - off < wave_chunk ? P - off : wave_chunk;
        ds4_gpu_tensor *e_chunk = qwen4_rows_view(g->batch_head_x, off, n, E);
        ds4_gpu_tensor *R_chunk = qwen4_rows_view(g->hc_u, off, n, hc_dim);
        ok = e_chunk && R_chunk &&
             ds4_gpu_qwen4_mtp_stage_rows_tensor(g->part, e_chunk, R_chunk, m->map, m->size,
                                                 l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset,
                                                 E, hc, DS4_RMS_EPS, n) != 0;
        const uint32_t eh_rows = n * (hc + 1u);
        if (ok && use_mm && eh_rows >= 32u &&
            l->nextn_eh_proj->type == DS4_TENSOR_Q8_0 &&
            !ds4_gpu_narrow_has(m->map, l->nextn_eh_proj->abs_offset)) {
            ds4_gpu_set_verify_rows_exact(0u);
            ok = qwen4_gemv(g->mid, m, l->nextn_eh_proj, g->part, eh_rows);
            ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
        } else {
            for (uint32_t r0 = 0; ok && r0 < eh_rows; r0 += QWEN4_SESSION_EXACT_ROWS) {
                const uint32_t rn = eh_rows - r0 < QWEN4_SESSION_EXACT_ROWS ? eh_rows - r0 : QWEN4_SESSION_EXACT_ROWS;
                ds4_gpu_tensor *cat = qwen4_rows_view(g->part, r0, rn, 2u * E);
                ds4_gpu_tensor *proj = qwen4_rows_view(g->mid, r0, rn, E);
                ok = cat && proj && qwen4_batch_mtp_proj(proj, m, l->nextn_eh_proj, cat, rn);
                ds4_gpu_tensor_free(proj);
                ds4_gpu_tensor_free(cat);
            }
        }
        if (ok) ok = ds4_gpu_qwen4_mtp_combine_rows_tensor(R_chunk, g->mid, E, hc, n) != 0;
        if (ok) {
            g->mixed_h_rows = 0;
            g->mixed_h_for = NULL;
            if (hc == 4u) {
                ok = ds4_gpu_qwen4_hc_norm_tensor(g->xn, NULL, R_chunk, m->map, m->size,
                                                  l->hc_attn_norm->abs_offset, 0u, DS4_TENSOR_F32,
                                                  n, E, hc, 0u, DS4_RMS_EPS, NULL) != 0;
                if (ok) {
                    if (use_mm && n >= 32u) ds4_gpu_set_verify_rows_exact(0u);
                    ok = qwen4_hc_down(g->lo, m, l->hc_attn_down, g->xn, n);
                    if (use_mm && n >= 32u) ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
                }
                if (ok) {
                    ok = ds4_gpu_qwen4_hc_gate_mix_tensor(g->mixed, g->xn, g->lo, m->map, m->size,
                                                          l->hc_attn_up->abs_offset, l->hc_attn_up->type,
                                                          n, E, hc, DS4_N_HC_LOWRANK) != 0;
                }
            } else {
                ds4_gpu_tensor *R_save = g->R;
                g->R = R_chunk;
                ok = qwen4_graph_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, NULL, n);
                g->R = R_save;
            }
        }
        if (ok) {
            ds4_gpu_tensor *kouts[3] = { g->kp, g->vp, g->ik };
            const uint64_t koffs[3] = { l->attn_k->abs_offset, l->attn_v->abs_offset, l->indexer_k_proj->abs_offset };
            const uint32_t ktypes[3] = { l->attn_k->type, l->attn_v->type, l->indexer_k_proj->type };
            const uint32_t krows[3] = { (uint32_t)l->attn_k->dim[1], (uint32_t)l->attn_v->dim[1],
                                        (uint32_t)l->indexer_k_proj->dim[1] };
            ok = (k_multi &&
                  ds4_gpu_qwen4_multi_gemv_tensor(g->mixed, n, E, 3u, kouts, m->map, m->size,
                                                  koffs, ktypes, krows) != 0) ||
                 (qwen4_batch_mtp_proj(g->kp, m, l->attn_k, g->mixed, n) &&
                  qwen4_batch_mtp_proj(g->vp, m, l->attn_v, g->mixed, n) &&
                  qwen4_batch_mtp_proj(g->ik, m, l->indexer_k_proj, g->mixed, n));
        }
        if (ok) {
            ds4_gpu_qwen4_attn_row arows[QWEN4_SESSION_MEMBERS];
            bool any_block = false;
            for (uint32_t k = 0; k < n; k++) {
                arows[k] = qwen4_batch_attention_row(targets[off + k], il, pos[off + k], UINT32_MAX);
                any_block |= (pos[off + k] + 1u) % 4u == 0u;
            }
            const uint64_t entry = (uint64_t)il * QWEN4_BATCH_MAX_ROWS + off;
            const bool fuse_block = any_block && ds4_env_flag("DS4_QWEN4_ATTN_PREP_FAST", true);
            ok = ds4_gpu_qwen4_attn_rows_stage(g->batch_attn_rows, entry, arows, n, 4u) != 0;
            if (ok && fuse_block) {
                ok = ds4_gpu_qwen4_attn_prep_block_rows_tensor(
                        g->q, g->gate, g->iqn, g->qg, g->kp, g->vp, g->iq, g->ik,
                        g->batch_attn_rows, entry, arows, n, m->map, m->size,
                        l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                        l->indexer_q_norm->abs_offset, l->indexer_k_norm->abs_offset,
                        4u, 0u, DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT,
                        0u, DS4_N_INDEXER_HEAD_DIM, DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
            } else if (ok) {
                ok = ds4_gpu_qwen4_attn_prep_rows_tensor(g->q, g->gate, g->iqn, g->qg, g->kp, g->vp, g->iq, g->ik,
                                                         g->batch_attn_rows, entry, arows, n, m->map, m->size,
                                                         l->attn_q_norm->abs_offset, l->attn_k_norm->abs_offset,
                                                         l->indexer_q_norm->abs_offset, 0u,
                                                         DS4_N_HEAD_KV, DS4_N_HEAD_DIM, DS4_N_ROT,
                                                         0u, DS4_N_INDEXER_HEAD_DIM,
                                                         DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
                if (ok && any_block) {
                    ok = ds4_gpu_qwen4_idx_block_key_rows_tensor(g->batch_attn_rows, entry, arows, n,
                                                                 m->map, m->size, l->indexer_k_norm->abs_offset,
                                                                 4u, DS4_N_INDEXER_HEAD_DIM, DS4_N_ROT,
                                                                 DS4_ROPE_FREQ_BASE, DS4_RMS_EPS) != 0;
                }
            }
        }
        ds4_gpu_tensor_free(R_chunk);
        ds4_gpu_tensor_free(e_chunk);
    }

    g_qwen4_batch_q8_exact = q8_exact;
    ds4_gpu_set_verify_rows_exact(exact_cap);
    g->verify_rows_exact = exact_own;
    if (ok) g_qwen4_batch_mtp_sync_batched_waves++;
    return ok;
}

static bool qwen4_batch_encode_plain_mtp_sync(ds4_decode_item *items, int count,
                                              ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                              const ds4_weights *w) {
    g_qwen4_plain_mtp_sync.active = false;
    if (!qwen4_batch_mtp_sync_fused_on() || count <= 0 || count > QWEN4_SESSION_MEMBERS) return true;
    const ds4_engine *e = items[0].session->engine;
    if (!e || !e->glm_mtp || !qwen4_session_wide_requested() || !g || !g->hc_u || g->hc_u == g->R ||
        ds4_gpu_tensor_is_stream_bf16(g->R))
        return true;

    qwen4_plain_mtp_sync_state st = {0};
    st.arena = g;
    st.count = count;
    ds4_qwen4_gpu_graph *p_targets[QWEN4_SESSION_MEMBERS];
    int p_tokens[QWEN4_SESSION_MEMBERS];
    uint32_t p_pos[QWEN4_SESSION_MEMBERS];
    ds4_gpu_qwen4_mtp_frontier_row frows[QWEN4_SESSION_MEMBERS];
    uint32_t P = 0, n_qual = 0;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        st.sessions[i] = s;
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) return true;
        }
        ds4_qwen4_gpu_graph *sg = &s->qwen4_graph;
        if (!qwen4_mtp_wide_can_consume_tp_restore(s, sg->pos) &&
            !qwen4_mtp_wide_batch_at(s, sg->pos))
            continue;
        const uint32_t pos = sg->pos;
        if (pos >= sg->ctx_cap || !sg->mtp_prime_last_R) return true;
        const uint32_t prior = qwen4_graph_mtp_prefix_for(sg, pos, items[i].token);
        uint32_t prime_slot = UINT32_MAX;
        if (prior < pos) {
            if (pos - prior != 1u || !sg->mtp_prime_last_valid || sg->mtp_prime_last_pos != prior) return true;
            prime_slot = P;
            p_targets[P] = sg;
            p_tokens[P] = items[i].token;
            p_pos[P] = prior;
            P++;
            st.primed[i] = true;
        }
        frows[n_qual] = (ds4_gpu_qwen4_mtp_frontier_row){
            .frontier = sg->mtp_prime_last_R, .r_row = (uint32_t)i, .prime_slot = prime_slot,
        };
        st.qual[i] = true;
        st.pos0[i] = pos;
        n_qual++;
    }
    if (n_qual == 0u) return true;
    const bool alone = g->tp_world >= 2u;
    if (alone) qwen4_graph_tp_world_alone(g, true);
    if (P > 0u && !qwen4_batch_mtp_prime_wave_can(g, w, p_targets, p_tokens, p_pos, P)) {
        if (alone) qwen4_graph_tp_world_alone(g, false);
        return true;
    }

    const uint64_t row_bytes = qwen4_mtp_frontier_bytes();
    const uint64_t swap_off = (((uint64_t)QWEN4_SESSION_MEMBERS * DS4_N_EMBD * sizeof(float) +
                                (uint64_t)QWEN4_SESSION_MEMBERS * sizeof(int32_t) + 15u) & ~UINT64_C(15));
    bool swapped = false;
    if (g->batch_head_x && ds4_env_flag("DS4_QWEN4_MTP_FRONTIER_SWAP", true)) {
        swapped = ds4_gpu_qwen4_mtp_frontier_swap_tensor(g->hc_u, g->R, g->batch_head_x, swap_off,
                                                         frows, n_qual, P, (uint32_t)count,
                                                         DS4_N_EMBD * DS4_N_HC) != 0;
    }
    bool ok = true;
    if (!swapped) {
        for (uint32_t k = 0; ok && k < P; k++) {
            ok = ds4_gpu_tensor_copy(g->hc_u, (uint64_t)k * row_bytes,
                                     p_targets[k]->mtp_prime_last_R, 0, row_bytes) != 0;
        }
        for (int i = 0; ok && i < count; i++) {
            if (!st.qual[i]) continue;
            ok = ds4_gpu_tensor_copy(items[i].session->qwen4_graph.mtp_prime_last_R, 0,
                                     g->R, (uint64_t)i * row_bytes, row_bytes) != 0;
        }
    }
    if (ok && P > 0u) ok = qwen4_batch_mtp_prime_wave(g, m, w, p_targets, p_tokens, p_pos, P);
    if (alone) qwen4_graph_tp_world_alone(g, false);
    if (ok) {
        for (int i = 0; i < count; i++) {
            if (!st.qual[i]) continue;
            ds4_session *s = items[i].session;
            (void)qwen4_mtp_wide_consume_tp_restore(s, st.pos0[i]);
            if (e->tp.active) s->qwen4_graph.mtp_tp_workers_unverified = true;
        }
        st.active = true;
        g_qwen4_plain_mtp_sync = st;
        g_qwen4_batch_mtp_sync_in_cb_calls++;
    }
    return ok;
}

static bool g_qwen4_tp_batch_window_armed;

static bool qwen4_tp_session_batch_window_begin(const ds4_qwen4_gpu_graph *g, uint32_t rows) {
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
    const char *env = getenv("DS4_TP_BATCH_COHERENT_GATES");
    if (env && strcmp(env, "0") == 0) return false;
    if (!g || g->tp_world < 2u || !g_tp_block_ctx || !g->tp_batch_out || !g->tp_batch_in ||
        g_qwen4_tp_batch_window_armed || rows < 2u || !ds4_tp_rows_take_flag_gate(rows)) {
        return false;
    }
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    uint32_t slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
    const uint32_t n_slots = ds4_tp_window_slots(0u, n_trunk, qwen4_tp_layer_gates, slots);
    if (n_slots == 0u) return false;
    for (uint32_t i = 0; i < n_slots; i++) {
        if (!g->tp_batch_out[slots[i]] || !g->tp_batch_in[slots[i]]) return false;
    }
    if (!ds4_tp_batch_block_begin(g_tp_block_ctx, rows, slots, n_slots, DS4_TP_BLOCK_WHOLE_ROWS)) {
        fprintf(stderr, "ds4: Qwen3.8 tensor-parallel session batch window setup failed (%u rows)\n", rows);
        return false;
    }
    g_qwen4_tp_batch_window_armed = true;
    return true;
#else
    (void)g;
    (void)rows;
    return false;
#endif
}

static bool qwen4_tp_session_batch_window_end(bool armed) {
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
    if (!armed) return true;
    g_qwen4_tp_batch_window_armed = false;
    (void)ds4_gpu_flush_commands();
    if (!ds4_tp_batch_block_end(g_tp_block_ctx)) {
        fprintf(stderr, "ds4: Qwen3.8 tensor-parallel session batch window did not close\n");
        return false;
    }
    return true;
#else
    (void)armed;
    return true;
#endif
}

static void qwen4_tp_session_batch_window_close_cb(bool tp_window, bool *ok) {
    if (!tp_window) return;
    const bool cmds_were_active = ds4_gpu_commands_active() != 0;
    if (cmds_were_active && !ds4_gpu_end_commands()) *ok = false;
    if (!*ok) (void)ds4_gpu_synchronize();
    if (!qwen4_tp_session_batch_window_end(true)) *ok = false;
    if (*ok && cmds_were_active && !ds4_gpu_begin_commands()) *ok = false;
}

static bool qwen4_batch_decode_fusions(const ds4_qwen4_gpu_graph *g, const ds4_qwen4_gpu_graph *sg,
                                       const ds4_model *m, const ds4_weights *w) {
    if (!g || !sg || DS4_N_HC != 4u || g->tp_attn_split || g->tp_delta_split ||
        sg->dump_prompt_rows || (sg->steer_dirs && sg->steer_attn_scale != 0.0f) ||
        !g->hc_u || g->hc_u == g->R || !g->inj_alt || g->inj_alt == g->inj ||
        ds4_gpu_tensor_is_stream_bf16(g->R) ||
        !ds4_env_flag("DS4_QWEN4_BATCH_FUSIONS", true))
        return false;
    if (ds4_gpu_qwen4_decode_fusions_enabled()) return true;
    if (getenv("DS4_QWEN4_DECODE_FUSIONS") != NULL ||
        DS4_N_HC_LOWRANK != 320u || DS4_N_LIN_K_HEAD != 16u || DS4_N_LIN_V_HEAD != 48u ||
        DS4_N_LIN_HEAD_DIM != 128u || DS4_N_LIN_CONV != 4u)
        return false;
    if (qwen4_measured_trunk(m, w)) return true;
    const char *off = getenv("DS4_METAL_DISABLE_QWEN4_M5_DECODE_FUSIONS");
    return !(off && strcmp(off, "0") != 0) && qwen4_decode_trunk(m, w);
}

static bool qwen4_graph_encode_native_session_batch(ds4_decode_item *items, int count,
                                                    ds4_qwen4_gpu_graph *g,
                                                    const ds4_model *m, const ds4_weights *w,
                                                    bool gpu_argmax) {
    const uint32_t T = (uint32_t)count;
    const uint32_t hc_dim = DS4_N_EMBD * DS4_N_HC;
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    g_qwen4_shared_user = QWEN4_SHARED_BATCH;
    ds4_gpu_tensor_set_stream_bf16(g->R, 0);
    if (g->hc_u) ds4_gpu_tensor_set_stream_bf16(g->hc_u, 0);
    const ds4_qwen4_gpu_graph *sg = &items[0].session->qwen4_graph;
    const bool fusions = qwen4_batch_decode_fusions(g, sg, m, w);
    const bool combine_ok = sg->tp_world < 2u && !sg->tp_attn_split && !sg->tp_delta_split &&
        !sg->dump_prompt_rows && !(sg->steer_dirs && sg->steer_attn_scale != 0.0f);

    qwen4_batch_row views[QWEN4_SESSION_MEMBERS] = {0};
    ds4_gpu_tensor *res_alt[QWEN4_SESSION_MEMBERS] = {0};
    ds4_qwen4_gpu_graph *rowg[QWEN4_SESSION_MEMBERS];
    for (int i = 0; i < count; i++) rowg[i] = &items[i].session->qwen4_graph;
    ds4_gpu_tensor *const R0 = g->R, *const inj0 = g->inj;
    const bool wide = T > QWEN4_SESSION_EXACT_ROWS;
    const bool ple_rows = qwen4_ple_rows_on();
    const bool front = qwen4_graph_fused(sg, 1u) && !ds4_gpu_qwen4_rows_forms_disabled();
    const bool lin_views = g->tp_delta_split ? !qwen4_batch_split_scan_rows_on(g)
        : !(front && qwen4_batch_scan_rows_on(true));
    const bool attn_views = !qwen4_batch_attn_rows_on(true, wide);
    const bool member_views = !ple_rows || lin_views || attn_views;
    qwen4_batch_tiles v = {0};
    qwen4_session_moe_views mv = {0};
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact(), exact_own = g->verify_rows_exact;
    const bool q8_exact = g_qwen4_batch_q8_exact;
    const bool prev_fast_moe = g_qwen4_fast_batch_moe;
    g_qwen4_batch_q8_exact = wide && getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL;
    const bool fast_batch_ok = (g->tp_world > 1u && qwen4_tp_opt_on())
        ? ds4_batch_gpu_argmax_env_enabled() : gpu_argmax;
    const uint32_t batch_exact = (fast_batch_ok && !ds4_gpu_quality_mode() && !g_qwen4_batch_q8_exact && T >= 8u)
        ? 0u : DS4_SPEC_WINDOW_MAX;
    g_qwen4_fast_batch_moe = (batch_exact == 0u);
    g->verify_rows_exact = batch_exact;
    ds4_gpu_set_verify_rows_exact(batch_exact);
    bool ok = qwen4_batch_tiles_init(&v, g, T, false, front, fusions, combine_ok) &&
        (!wide || qwen4_session_moe_views_init(&mv, g, T)) &&
        (!member_views || qwen4_batch_rows_build(views, count, g, !ple_rows, lin_views, attn_views));
    for (int i = 0; ok && fusions && !ple_rows && i < count; i++) {
        ok = (res_alt[i] = qwen4_row_view(g->hc_u, (uint32_t)i, hc_dim)) != NULL;
    }

    static int timing = -1;
    if (timing < 0) timing = getenv("DS4_QWEN4_BATCH_TIMING") != NULL;
    double prof[7] = {0};
    double prof_last = 0.0;
#define QWEN4_BATCH_PROF(idx_) do { \
        if (timing) { \
            ds4_gpu_end_commands(); \
            const double now_ = now_sec(); \
            prof[idx_] += now_ - prof_last; \
            prof_last = now_; \
            glm_graph_begin_commands_if_needed(); \
        } \
    } while (0)

    uint32_t *ple_ids = g->host_ple_ids;
    bool ngrams_staged = false;
    const uint32_t zero_bad = 0u;
    if (timing) prof_last = now_sec();
    if (ok && g->tok_ids) ok = ds4_gpu_tensor_write(g->tok_ids, 0, &zero_bad, sizeof(zero_bad)) != 0;
    if (ok) ok = qwen4_batch_stage_embeddings(items, count, m, w, g, ple_ids);
    if (ok && DS4_N_PLE_LAYER < n_trunk && qwen4_batch_ngram_gpu_wanted(items[0].session->engine, g)) {
        ok = qwen4_batch_stage_ngrams_gpu(m, g, ple_ids, T);
        ngrams_staged = ok;
    }
    if (ok && !ngrams_staged && g->tp_world > 1u && DS4_N_PLE_LAYER < n_trunk) {
        ngrams_staged = true;
        ok = qwen4_batch_stage_ngrams(count, m, g, ple_ids);
    }
    const bool tp_window = ok && qwen4_tp_session_batch_window_begin(g, T);
    QWEN4_BATCH_PROF(0);

    for (uint32_t il = 0; ok && il < n_trunk; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (!ngrams_staged && ds4_qwen4_layer_is_ple(il)) {
            ngrams_staged = true;
            ok = (tp_window || getenv("DS4_QWEN4_NO_NGRAM_OVERLAP") != NULL ||
                  ds4_gpu_flush_commands() != 0) &&
                 qwen4_batch_stage_ngrams(count, m, g, ple_ids);
            if (!ok) break;
        }
        if (ds4_qwen4_layer_is_ple(il)) {
            const bool ple_same = qwen4_w10_on() && T > QWEN4_SESSION_EXACT_ROWS;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = (T <= QWEN4_SESSION_EXACT_ROWS
                  ? qwen4_batch_q8_pair(g->ple_key, g->ple_val, g->ple_emb, m, l->ple_key, l->ple_value, T)
                  : (qwen4_batch_project(g->ple_key, m, l->ple_key, g->ple_emb, T, v.ple_key, v.ple_emb) &&
                     qwen4_batch_project(g->ple_val, m, l->ple_value, g->ple_emb, T, v.ple_val, v.ple_emb)));
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key,
                                               g->ple_val, m->map, m->size,
                                               l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset,
                                               l->ple_norm_conv->abs_offset,
                                               T, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS);
            if (ok && ple_rows) {
                ds4_gpu_qwen4_gdn_row prows[QWEN4_BATCH_MAX_ROWS];
                for (int i = 0; i < count; i++)
                    prows[i] = (ds4_gpu_qwen4_gdn_row){ .hist = rowg[i]->ple_hist, .row0 = (uint32_t)i, .n_tok = 1u };
                ok = qwen4_batch_ple_rows(g, m, l, prows, count, T);
            }
            for (int i = 0; ok && !ple_rows && i < count; i++) {
                ok = ds4_gpu_qwen4_ple_conv_tensor(g->R == R0 ? views[i].R : res_alt[i], views[i].ple_gated,
                                                   views[i].ple_normed,
                                                   rowg[i]->ple_hist, m->map, m->size,
                                                   l->ple_conv->abs_offset, l->ple_conv->type,
                                                   1u, hc_dim, DS4_N_PLE_CONV, DS4_N_PLE_NGRAM,
                                                   NULL, 0u, NULL, 1u, NULL, 2u);
            }
        }
        QWEN4_BATCH_PROF(1);
        if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down,
                                        l->hc_attn_up, l->hc_attn_inject, T, &v, false);
        QWEN4_BATCH_PROF(2);
        const ds4_tensor *out_proj = ds4_qwen4_layer_is_linear(il) ? l->lin_out : l->attn_output;
        const bool fused_mixer = fusions && l->hc_ffn_inject->type == DS4_TENSOR_F16;
        const bool combine = combine_ok && !fused_mixer &&
            out_proj->type == DS4_TENSOR_Q8_0 && out_proj->dim[1] == DS4_N_EMBD;
        bool combined = false;
        if (ok) {
            ok = ds4_qwen4_layer_is_linear(il)
                ? qwen4_batch_linear(items, count, views, rowg, g, m, l, il, T, combine, &combined, &v)
                : qwen4_batch_attention(count, rowg, views, g, m, l, il, T, combine, &combined, &v);
        }
        QWEN4_BATCH_PROF(ds4_qwen4_layer_is_linear(il) ? 3 : 4);
        if (ok && g->tp_world > 1u &&
            ((g->tp_attn_split && !ds4_qwen4_layer_is_linear(il)) ||
             (g->tp_delta_split && ds4_qwen4_layer_is_linear(il))))
            ok = qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_ATTN, T);
        if (ok) ok = qwen4_batch_ffn_mix(g, m, l, T, combined, fusions, &v);
        QWEN4_BATCH_PROF(5);
        if (ok) ok = qwen4_session_moe(wide ? &mv : NULL, g, m, l, il, T);
        if (ok && g->tp_world > 1u) ok = qwen4_graph_tp_ffn_gate(g, il, T);
        if (ok && il == 0u && g->tp_world <= 1u && !timing &&
            ds4_env_flag("DS4_QWEN4_BATCH_EARLY_FLUSH", true)) {
            ok = ds4_gpu_flush_commands() != 0;
        }
        QWEN4_BATCH_PROF(6);
    }
    if (ok) {
        const ds4_tensor *head = w->output;
        const uint32_t vocab_rows = qwen4_tp_quant_ok(head, 256u)
            ? qwen4_batch_vocab_rows(g, T) : DS4_N_VOCAB;
        ds4_tensor slice;
        if (vocab_rows != DS4_N_VOCAB) {
            slice = qwen4_tensor_rows(head, g->tp_vocab_v0, vocab_rows);
            head = &slice;
        }
        ok = qwen4_arena_evict_wide_logits(g, NULL, 0u) &&
             qwen4_batch_hc_mix(g, m, w->output_hc_norm, w->output_hc_down,
                               w->output_hc_up, NULL, T, &v, false) &&
             qwen4_batch_project(g->batch_logits, m, head, g->mixed, T, v.batch_logits, v.mixed);
        if (ok && gpu_argmax && vocab_rows == DS4_N_VOCAB) {
            ok = g->selected && ds4_gpu_tensor_bytes(g->selected) >= (uint64_t)T * sizeof(int32_t) &&
                 ds4_gpu_core_argmax_rows_tensor(g->selected, g->batch_logits, DS4_N_VOCAB, T) != 0;
        }
        if (ok) ok = qwen4_batch_encode_plain_mtp_sync(items, count, g, m, w);
    }
    qwen4_tp_session_batch_window_close_cb(tp_window, &ok);

    if (timing) {
        fprintf(stderr, "ds4: Qwen3.8 batch(T=%u) ms: stage %.1f ple %.1f hc_attn %.1f "
                "gdn %.1f attn %.1f hc_ffn %.1f moe %.1f\n", T,
                1e3 * prof[0], 1e3 * prof[1], 1e3 * prof[2], 1e3 * prof[3],
                1e3 * prof[4], 1e3 * prof[5], 1e3 * prof[6]);
    }
#undef QWEN4_BATCH_PROF
    g_qwen4_fast_batch_moe = prev_fast_moe;
    g_qwen4_batch_q8_exact = q8_exact;
    ds4_gpu_set_verify_rows_exact(exact_cap);
    g->verify_rows_exact = exact_own;
    if (member_views) qwen4_batch_rows_free(views, count);
    if (fusions && !ple_rows) {
        for (int i = 0; i < count; i++) ds4_gpu_tensor_free(res_alt[i]);
    }
    if (wide) {
        qwen4_session_moe_views_free(&mv);
        qwen4_batch_tiles_free(&v);
    }
    if (!ok && g->R != R0) {
        g->hc_u = g->R;
        g->R = R0;
        g->inj_alt = g->inj;
        g->inj = inj0;
    }
    return ok;
}

static ds4_gpu_tensor *qwen4_rows_view(ds4_gpu_tensor *base, uint32_t row0, uint32_t n, uint64_t values) {
    return ds4_gpu_tensor_view(base, (uint64_t)row0 * values * sizeof(float), (uint64_t)n * values * sizeof(float));
}

static bool qwen4_batch_rows_build_ragged(qwen4_batch_row *rows, const qwen4_wide_member *mem, int count,
                                          const ds4_qwen4_gpu_graph *g, bool ple, bool linear, bool attn) {
    for (int i = 0; i < count; i++) {
        if (!qwen4_batch_row_build(&rows[i], g, mem[i].row0, mem[i].n, ple, linear, attn)) return false;
    }
    return true;
}

static bool qwen4_batch_stage_embeddings_ragged(const qwen4_wide_member *mem, int count, uint32_t N,
                                                const ds4_model *m, const ds4_weights *w,
                                                ds4_qwen4_gpu_graph *g, uint32_t *ids) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC, hc_dim = E * hc;
    float *row = g->host_row;
    for (int i = 0; i < count; i++) {
        ds4_qwen4_gpu_graph *rg = &mem[i].session->qwen4_graph;
        for (uint32_t t = 0; t < mem[i].n; t++) {
            const uint32_t r = mem[i].row0 + t;
            float *dst = row + (uint64_t)r * hc_dim;
            qwen4_ref_row(m, w->token_embd, (uint64_t)mem[i].tokens[t], dst);
            for (uint32_t sidx = 1; sidx < hc; sidx++) memcpy(dst + (uint64_t)sidx * E, dst, E * sizeof(float));
            uint32_t pos3[4];
            ds4_vision_mrope_pos(NULL, 0, rg->pos + t, &rg->mrope_delta, pos3);
            pos3[3] = 0;
            if (!ds4_gpu_tensor_write(rg->pos3, (uint64_t)(rg->pos + t) * 16u, pos3, 16u)) return false;
            if (!qwen4_ple_step(mem[i].tokens[t], rg->ple_prev, ids + (uint64_t)r * DS4_N_PLE_HEADS)) return false;
            if (t == 0 && rg->snap_after_first) {
                memcpy(rg->snap_ple_prev, rg->ple_prev, sizeof(rg->snap_ple_prev));
                rg->snap_pos = rg->pos + 1u;
                rg->snap_mrope_delta = rg->mrope_delta;
            } else if (t == 1 && rg->snap_after_second) {
                memcpy(rg->snap2_ple_prev, rg->ple_prev, sizeof(rg->snap2_ple_prev));
                rg->snap2_pos = rg->pos + 2u;
                rg->snap2_mrope_delta = rg->mrope_delta;
            }
        }
    }
    return ds4_gpu_tensor_write(g->R, 0, row, (uint64_t)N * hc_dim * sizeof(float)) != 0;
}

static bool qwen4_graph_encode_native_session_batch_ragged(const qwen4_wide_member *mem, int count, uint32_t N,
                                                           ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                                           const ds4_weights *w, bool want_output, bool gpu_argmax) {
    const uint32_t T = N;
    const uint32_t hc_dim = DS4_N_EMBD * DS4_N_HC;
    const uint32_t n_trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    g_qwen4_shared_user = QWEN4_SHARED_BATCH;
    const ds4_qwen4_gpu_graph *sg = &mem[0].session->qwen4_graph;
    const bool wide = T > QWEN4_SESSION_EXACT_ROWS;
    const bool new_width = wide || (uint32_t)count * 2u > QWEN4_SESSION_EXACT_ROWS;
    const bool ple_rows = qwen4_ple_rows_on();
    const bool scan_rows = g->tp_delta_split ? qwen4_batch_split_scan_rows_on(g)
                                             : qwen4_batch_scan_rows_on(new_width);
    const bool attn_rows = qwen4_batch_attn_rows_on(false, new_width);
    const bool member_views = !ple_rows || !scan_rows || !attn_rows;
    const bool front = qwen4_graph_fused(sg, 1u) && !ds4_gpu_qwen4_rows_forms_disabled();
    const bool combine_ok = sg->tp_world < 2u && !sg->tp_attn_split && !sg->tp_delta_split &&
        !sg->dump_prompt_rows && !(sg->steer_dirs && sg->steer_attn_scale != 0.0f);
    ds4_gpu_tensor_set_stream_bf16(g->R, 0);
    if (g->hc_u) ds4_gpu_tensor_set_stream_bf16(g->hc_u, 0);
    qwen4_batch_row views[QWEN4_SESSION_MEMBERS] = {0};
    qwen4_batch_tiles v = {0};
    qwen4_session_moe_views mv = {0};
    uint32_t *ple_ids = g->host_ple_ids;
    const char *stage = "rows";
    uint32_t failed_layer = UINT32_MAX;
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact(), exact_own = g->verify_rows_exact;
    const bool q8_exact = g_qwen4_batch_q8_exact;
    const bool prev_fast_moe = g_qwen4_fast_batch_moe;
    g_qwen4_batch_q8_exact = new_width && getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL;
    const uint32_t batch_exact = (gpu_argmax && !ds4_gpu_quality_mode() && !g_qwen4_batch_q8_exact && T >= 8u)
        ? 0u : DS4_SPEC_WINDOW_MAX;
    g_qwen4_fast_batch_moe = (batch_exact == 0u);
    g->verify_rows_exact = batch_exact;
    ds4_gpu_set_verify_rows_exact(batch_exact);
    bool ok = !member_views || qwen4_batch_rows_build_ragged(views, mem, count, g, !ple_rows, !scan_rows, !attn_rows);
    if (ok) {
        stage = "scratch";
        ok = qwen4_batch_tiles_init_ex(&v, g, T, false, front, false, combine_ok, true, want_output) &&
             (!wide || qwen4_session_moe_views_init(&mv, g, T));
    }
    const uint32_t zero_bad = 0u;
    if (ok && g->tok_ids) ok = ds4_gpu_tensor_write(g->tok_ids, 0, &zero_bad, sizeof(zero_bad)) != 0;
    if (ok) stage = "embeddings";
    if (ok) ok = qwen4_batch_stage_embeddings_ragged(mem, count, N, m, w, g, ple_ids);
    bool ngrams_staged = false;
    if (ok && DS4_N_PLE_LAYER < n_trunk && qwen4_batch_ngram_gpu_wanted(mem[0].session->engine, g)) {
        stage = "ngrams";
        ok = qwen4_batch_stage_ngrams_gpu(m, g, ple_ids, N);
        ngrams_staged = ok;
    }
    if (ok && !ngrams_staged && g->tp_world > 1u && DS4_N_PLE_LAYER < n_trunk) {
        ngrams_staged = true;
        stage = "ngrams";
        ok = qwen4_batch_stage_ngrams((int)N, m, g, ple_ids);
    }
    const bool tp_window = ok && qwen4_tp_session_batch_window_begin(g, T);
    for (uint32_t il = 0; ok && il < n_trunk; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        failed_layer = il;
        if (!ngrams_staged && ds4_qwen4_layer_is_ple(il)) {
            ngrams_staged = true;
            stage = "ngrams";
            ok = (tp_window || getenv("DS4_QWEN4_NO_NGRAM_OVERLAP") != NULL || ds4_gpu_flush_commands() != 0) &&
                 qwen4_batch_stage_ngrams((int)N, m, g, ple_ids);
            if (!ok) break;
        }
        if (ds4_qwen4_layer_is_ple(il)) {
            stage = "ple";
            const bool ple_same = qwen4_w10_on() && T > 8u;
            if (ple_same) ds4_gpu_core_mm_same_input(1);
            ok = qwen4_batch_project(g->ple_key, m, l->ple_key, g->ple_emb, T, v.ple_key, v.ple_emb) &&
                 qwen4_batch_project(g->ple_val, m, l->ple_value, g->ple_emb, T, v.ple_val, v.ple_emb);
            if (ple_same) ds4_gpu_core_mm_same_input(0);
            ok = ok &&
                 ds4_gpu_qwen4_ple_gate_tensor(g->ple_gated, g->ple_normed, g->R, g->ple_key, g->ple_val,
                                               m->map, m->size, l->ple_norm_key->abs_offset,
                                               l->ple_norm_query->abs_offset, l->ple_norm_conv->abs_offset,
                                               T, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS);
            if (ok && ple_rows) {
                ds4_gpu_qwen4_gdn_row prows[QWEN4_SESSION_MEMBERS];
                ds4_gpu_qwen4_gdn_snap2 psnap2[QWEN4_SESSION_MEMBERS] = {{0}};
                for (int i = 0; i < count; i++) {
                    const ds4_qwen4_gpu_graph *r = &mem[i].session->qwen4_graph;
                    prows[i] = (ds4_gpu_qwen4_gdn_row){ .hist = r->ple_hist,
                        .snap_hist = (r->snap_after_first && mem[i].n >= 2u) ? r->snap_ple_hist : NULL,
                        .row0 = mem[i].row0, .n_tok = mem[i].n };
                    psnap2[i].snap2_hist = (r->snap_after_second && mem[i].n >= 3u) ? r->snap2_ple_hist : NULL;
                }
                ok = qwen4_batch_ple_rows_snap2(g, m, l, prows, psnap2, count, T);
            }
            for (int i = 0; ok && !ple_rows && i < count; i++) {
                const ds4_qwen4_gpu_graph *r = &mem[i].session->qwen4_graph;
                ok = ds4_gpu_qwen4_ple_conv_tensor(views[i].R, views[i].ple_gated, views[i].ple_normed,
                                                   r->ple_hist, m->map, m->size, l->ple_conv->abs_offset,
                                                   l->ple_conv->type, mem[i].n, hc_dim, DS4_N_PLE_CONV,
                                                   DS4_N_PLE_NGRAM,
                                                   (r->snap_after_first && mem[i].n >= 2u) ? r->snap_ple_hist : NULL, 0u,
                                                   (r->snap_after_second && mem[i].n >= 3u) ? r->snap2_ple_hist : NULL, 1u,
                                                   NULL, 2u);
            }
        }
        if (ok) stage = "hc_attn";
        if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down,
                                        l->hc_attn_up, l->hc_attn_inject, T, &v, false);
        if (ok) stage = ds4_qwen4_layer_is_linear(il) ? "delta net" : "attention";
        const ds4_tensor *out_proj = ds4_qwen4_layer_is_linear(il) ? l->lin_out : l->attn_output;
        const bool combine = combine_ok && out_proj->type == DS4_TENSOR_Q8_0 &&
            out_proj->dim[1] == DS4_N_EMBD;
        bool combined = false;
        if (ok && ds4_qwen4_layer_is_linear(il)) {
            if (g->tp_delta_split) {
                ok = qwen4_batch_linear_split_ragged(mem, count, views, NULL, g, m, l, il, T, &combined);
            } else {
                ok = qwen4_batch_project(g->qkv, m, l->lin_qkv, g->mixed, T, v.qkv, v.mixed) &&
                     qwen4_batch_project(g->z, m, l->lin_gate, g->mixed, T, v.z, v.mixed);
                ds4_gpu_qwen4_gdn_row grows[QWEN4_SESSION_MEMBERS];
                ds4_gpu_qwen4_gdn_snap2 gsnap2[QWEN4_SESSION_MEMBERS] = {{0}};
                for (int i = 0; i < count; i++) {
                    const ds4_qwen4_gpu_graph *r = &mem[i].session->qwen4_graph;
                    const bool snap = r->snap_after_first && r->snap_lin_state[il] && mem[i].n >= 2u;
                    const bool snap2 = r->snap_after_second && r->snap2_lin_state[il] && mem[i].n >= 3u;
                    grows[i].state = r->layer_lin_state[il];
                    grows[i].hist = r->layer_lin_hist[il];
                    grows[i].snap_state = snap ? r->snap_lin_state[il] : NULL;
                    grows[i].snap_hist = snap ? r->snap_lin_hist[il] : NULL;
                    grows[i].row0 = mem[i].row0;
                    grows[i].n_tok = mem[i].n;
                    gsnap2[i].snap2_state = snap2 ? r->snap2_lin_state[il] : NULL;
                    gsnap2[i].snap2_hist = snap2 ? r->snap2_lin_hist[il] : NULL;
                }
                const uint64_t entry0 = (uint64_t)il * QWEN4_BATCH_MAX_ROWS;
                const uint64_t v_dim = (uint64_t)DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM;
                if (ok) ok = ds4_gpu_qwen4_gdn_rows_stage_snap2(g->batch_gdn_rows, entry0, grows, gsnap2, (uint32_t)count);
                if (ok && front) {
                    ok = qwen4_batch_lin_front(g, m, l, grows, count, entry0, T);
                } else if (ok) {
                    ok = qwen4_batch_project(g->ga, m, l->lin_alpha, g->mixed, T, v.ga, v.mixed) &&
                         qwen4_batch_project(g->gb, m, l->lin_beta, g->mixed, T, v.gb, v.mixed) &&
                         ds4_gpu_qwen4_conv_stream_rows2_tensor(g->qkv, m->map, m->size, l->lin_conv->abs_offset,
                                                                g->batch_gdn_rows, entry0, grows, (uint32_t)count, T,
                                                                DS4_N_LIN_CONV_DIM, DS4_N_LIN_CONV, DS4_N_LIN_CONV_DIM,
                                                                1) &&
                         ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size, l->lin_a->abs_offset,
                                                       l->lin_dt_bias->abs_offset, T, DS4_N_LIN_K_HEAD,
                                                       DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM);
                }
                bool gdn_out_done = false;
                if (ok && scan_rows && ds4_env_flag("DS4_QWEN4_GDN_SCAN_OUT", false)) {
                    ok = ds4_gpu_qwen4_gdn_scan_out_rows_tensor(g->lin_o, g->qkv, g->ga, g->gb, g->z, m->map, m->size,
                                                                l->lin_norm->abs_offset, g->batch_gdn_rows, entry0,
                                                                grows, (uint32_t)count, T, DS4_N_LIN_K_HEAD,
                                                                DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV_DIM,
                                                                (uint32_t)v_dim, DS4_RMS_EPS) != 0;
                    gdn_out_done = ok;
                } else if (ok && scan_rows) {
                    ok = ds4_gpu_qwen4_gdn_scan_rows2_tensor(g->lin_o, g->qkv, g->ga, g->gb, g->batch_gdn_rows, entry0,
                                                             grows, (uint32_t)count, T, DS4_N_LIN_K_HEAD,
                                                             DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_N_LIN_CONV_DIM,
                                                             (uint32_t)v_dim) != 0;
                } else {
                    for (int i = 0; ok && i < count; i++)
                        ok = qwen4_batch_lin_scan_member_snap2(&views[i], grows[i].state, grows[i].snap_state,
                                                               gsnap2[i].snap2_state, grows[i].n_tok);
                }
                if (ok) {
                    combined = combine;
                    ok = (gdn_out_done ||
                          ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset, T,
                                                       DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_RMS_EPS, NULL, 0u) != 0) &&
                         qwen4_batch_proj_out(g, m, l->lin_out, g->lin_o, T, combine, &v, v.lin_o);
                }
            }
        } else if (ok) {
            combined = combine && !g->tp_attn_split;
            ok = qwen4_batch_attn_projections(g, m, l, T, &v) &&
                 qwen4_batch_attention_ragged(mem, count, T, NULL, attn_rows ? NULL : views, g, m, l, il) &&
                 qwen4_batch_attn_proj_out(g, m, l, T, combined, &v);
        }
        if (ok && g->tp_world > 1u &&
            ((g->tp_attn_split && !ds4_qwen4_layer_is_linear(il)) ||
             (g->tp_delta_split && ds4_qwen4_layer_is_linear(il)))) {
            stage = "tp_attn_gate";
            ok = qwen4_graph_tp_exchange(g, il, DS4_TP_GATE_ATTN, T);
        }
        if (ok) {
            stage = "hc_ffn";
            ok = qwen4_batch_ffn_mix(g, m, l, T, combined, false, &v);
        }
        if (ok) {
            stage = "moe";
            ok = qwen4_session_moe(wide ? &mv : NULL, g, m, l, il, T);
        }
        if (ok && g->tp_world > 1u) {
            stage = "tp_ffn_gate";
            ok = qwen4_graph_tp_ffn_gate(g, il, T);
        }
    }
    if (ok && want_output) {
        stage = "output";
        failed_layer = UINT32_MAX;
        ds4_session *keep_sessions[QWEN4_SESSION_MEMBERS];
        for (int i = 0; i < count; i++) keep_sessions[i] = mem[i].session;
        ok = qwen4_arena_evict_wide_logits(g, keep_sessions, (uint32_t)count) &&
             qwen4_batch_hc_mix(g, m, w->output_hc_norm, w->output_hc_down,
                                w->output_hc_up, NULL, T, &v, false) &&
             qwen4_batch_project(g->batch_logits, m, w->output, g->mixed, T, v.batch_logits, v.mixed);
        if (ok && gpu_argmax) {
            ok = g->selected && ds4_gpu_tensor_bytes(g->selected) >= (uint64_t)T * sizeof(int32_t) &&
                 ds4_gpu_core_argmax_rows_tensor(g->selected, g->batch_logits, DS4_N_VOCAB, T) != 0;
        }
    }
    qwen4_tp_session_batch_window_close_cb(tp_window, &ok);
    if (!ok)
        fprintf(stderr, "ds4: Qwen3.8 ragged session batch failed stage=%s layer=%d rows=%u sessions=%d\n",
                stage, failed_layer == UINT32_MAX ? -1 : (int)failed_layer, N, count);
    g_qwen4_fast_batch_moe = prev_fast_moe;
    g_qwen4_batch_q8_exact = q8_exact;
    ds4_gpu_set_verify_rows_exact(exact_cap);
    g->verify_rows_exact = exact_own;
    if (member_views) qwen4_batch_rows_free(views, count);
    if (wide) {
        qwen4_session_moe_views_free(&mv);
        qwen4_batch_tiles_free(&v);
    }
    return ok;
}

static bool qwen4_batch_mtp_head_argmax(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_tensor *head,
                                        const ds4_gpu_tensor *head_x, uint32_t count, uint32_t sel_off,
                                        uint32_t head_rows, bool new_width, bool gpu_argmax, bool fast_wide,
                                        const ds4_draft_head *gathered, ds4_gpu_tensor *q4_head,
                                        const qwen4_wide_member *mem) {
    const uint32_t in_dim = (uint32_t)head->dim[0];
    const uint64_t logit_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    const uint64_t draft_off = (uint64_t)QWEN4_SESSION_ROWS * logit_bytes;
    ds4_gpu_tensor *draft_logits =
        (fast_wide && ds4_gpu_tensor_bytes(g->batch_logits) >= draft_off + (uint64_t)count * logit_bytes)
        ? ds4_gpu_tensor_view(g->batch_logits, draft_off, (uint64_t)count * logit_bytes)
        : NULL;
    ds4_gpu_tensor *logits_buf = draft_logits ? draft_logits : g->batch_logits;
    if (!draft_logits && !qwen4_arena_evict_wide_logits(g, NULL, 0u)) return false;
    if (fast_wide && gpu_argmax && !gathered && !q4_head) {
        ds4_gpu_tensor *sel_view = ds4_gpu_tensor_view(g->selected,
                (uint64_t)sel_off * sizeof(int32_t), (uint64_t)count * sizeof(int32_t));
        const bool ok = sel_view &&
            qwen4_gemv_rows(logits_buf, m, head, head_x, count, head_rows) &&
            ds4_gpu_core_argmax_rows_tensor(sel_view, logits_buf, head_rows, count) != 0;
        ds4_gpu_tensor_free(sel_view);
        if (draft_logits) ds4_gpu_tensor_free(draft_logits);
        return ok;
    }
    bool ok = true;
    if (!new_width && !gpu_argmax)
        ok = qwen4_gemv(logits_buf, m, head, head_x, count);
    for (uint32_t i = 0; ok && i < count; i++) {
        ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
        ds4_gpu_tensor *dst_argmax = gpu_argmax
            ? ds4_gpu_tensor_view(g->selected, (uint64_t)(sel_off + i) * sizeof(int32_t), sizeof(int32_t))
            : sg->mtp_argmax;
        if (!new_width && !gpu_argmax) {
            ds4_gpu_tensor *scores = qwen4_rows_view(logits_buf, i, 1u, DS4_N_VOCAB);
            ok = scores && dst_argmax &&
                 ds4_gpu_core_argmax_tensor(dst_argmax, sg->mtp_argmax_tmp, scores, DS4_N_VOCAB) != 0;
            ds4_gpu_tensor_free(scores);
            if (gpu_argmax) ds4_gpu_tensor_free(dst_argmax);
            continue;
        }
        ds4_gpu_tensor *x = qwen4_rows_view((ds4_gpu_tensor *)head_x, i, 1u, in_dim);
        ds4_gpu_tensor *scores = gpu_argmax ? logits_buf :
            ds4_gpu_tensor_view(logits_buf, (uint64_t)i * logit_bytes, logit_bytes);
        ok = x && scores && dst_argmax &&
             (gathered ? ds4_draft_head_argmax(gathered, dst_argmax, scores, sg->mtp_argmax_tmp, in_dim, x)
              : q4_head ? ds4_gpu_core_matvec_q4_0_weights_tensor(scores, q4_head, in_dim, head_rows, x) != 0
                        : qwen4_gemv_rows(scores, m, head, x, 1u, head_rows));
        if (ok && gpu_argmax && !gathered)
            ok = ds4_gpu_core_argmax_tensor(dst_argmax, sg->mtp_argmax_tmp, scores, head_rows) != 0;
        if (gpu_argmax) ds4_gpu_tensor_free(dst_argmax);
        if (!gpu_argmax) ds4_gpu_tensor_free(scores);
        ds4_gpu_tensor_free(x);
    }
    if (draft_logits) ds4_gpu_tensor_free(draft_logits);
    return ok;
}

static bool qwen4_batch_mtp_step_layer(const qwen4_wide_member *dmem, int count, const uint32_t *idx0,
                                       uint32_t D, ds4_qwen4_gpu_graph *g, const ds4_model *m,
                                       const ds4_layer_weights *l, uint32_t il, bool new_width, bool fast_wide) {
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const bool wide = D > QWEN4_SESSION_EXACT_ROWS;
    qwen4_batch_tiles v = {0};
    qwen4_session_moe_views mv = {0};
    bool ok = qwen4_batch_tiles_init_ex(&v, g, D, true, false, false, false, true, false) &&
              (!wide || qwen4_session_moe_views_init(&mv, g, D));
    if (ok) {
        if (!fast_wide && !new_width) {
            const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
            const uint64_t row_bytes = (uint64_t)hc * E * sizeof(float);
            const uint64_t cat_bytes = (hc + 1u) * 2u * emb_bytes;
            const uint64_t proj_bytes = (hc + 1u) * emb_bytes;
            for (uint32_t t = 0; ok && t < D; t++) {
                ds4_gpu_tensor *emb = ds4_gpu_tensor_view(g->batch_head_x, t * emb_bytes, emb_bytes);
                ds4_gpu_tensor *R = ds4_gpu_tensor_view(g->R, t * row_bytes, row_bytes);
                ds4_gpu_tensor *cat = ds4_gpu_tensor_view(g->part, t * cat_bytes, cat_bytes);
                ok = emb && R && cat && ds4_gpu_qwen4_mtp_stage_tensor(cat, emb, R, m->map, m->size,
                        l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset, E, hc, DS4_RMS_EPS) != 0;
                ds4_gpu_tensor_free(cat);
                ds4_gpu_tensor_free(R);
                ds4_gpu_tensor_free(emb);
            }
            if (ok) {
                const uint32_t eh_rows = D * (hc + 1u);
                const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
                if (eh_rows > exact_cap) ds4_gpu_set_verify_rows_exact(eh_rows);
                ok = qwen4_gemv(g->mid, m, l->nextn_eh_proj, g->part, eh_rows);
                if (eh_rows > exact_cap) ds4_gpu_set_verify_rows_exact(exact_cap);
            }
            for (uint32_t t = 0; ok && t < D; t++) {
                ds4_gpu_tensor *proj = ds4_gpu_tensor_view(g->mid, t * proj_bytes, proj_bytes);
                ds4_gpu_tensor *R = ds4_gpu_tensor_view(g->R, t * row_bytes, row_bytes);
                ok = proj && R && ds4_gpu_qwen4_mtp_combine_tensor(R, proj, E, hc) != 0;
                ds4_gpu_tensor_free(R);
                ds4_gpu_tensor_free(proj);
            }
        } else {
            ok = ds4_gpu_qwen4_mtp_stage_rows_tensor(g->part, g->batch_head_x, g->R, m->map, m->size,
                            l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset, E, hc, DS4_RMS_EPS, D) != 0;
            if (ok) {
                const uint32_t eh_rows = D * (hc + 1u);
                if (fast_wide) {
                    const uint32_t exact_cap = ds4_gpu_verify_rows_exact();
                    if (eh_rows > QWEN4_SESSION_EXACT_ROWS) ds4_gpu_set_verify_rows_exact(0u);
                    ok = qwen4_gemv(g->mid, m, l->nextn_eh_proj, g->part, eh_rows);
                    if (eh_rows > QWEN4_SESSION_EXACT_ROWS) ds4_gpu_set_verify_rows_exact(exact_cap);
                } else {
                    for (int i = 0; ok && i < count; i++) {
                        const uint32_t row0 = dmem[i].row0 * (hc + 1u);
                        const uint32_t n = dmem[i].n * (hc + 1u);
                        ds4_gpu_tensor *cat = qwen4_rows_view(g->part, row0, n, 2u * E);
                        ds4_gpu_tensor *proj = qwen4_rows_view(g->mid, row0, n, E);
                        ok = cat && proj && qwen4_gemv(proj, m, l->nextn_eh_proj, cat, n);
                        ds4_gpu_tensor_free(proj);
                        ds4_gpu_tensor_free(cat);
                    }
                }
            }
            if (ok) ok = ds4_gpu_qwen4_mtp_combine_rows_tensor(g->R, g->mid, E, hc, D) != 0;
        }
    }
    if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject,
                                    D, &v, false);
    if (ok) ok = qwen4_batch_attn_projections(g, m, l, D, &v);
    if (ok && qwen4_batch_attn_rows_on(false, new_width)) {
        ok = qwen4_batch_attention_ragged(dmem, count, D, idx0, NULL, g, m, l, il);
    } else if (ok) {
        qwen4_batch_row views[QWEN4_SESSION_MEMBERS] = {0};
        ok = qwen4_batch_rows_build_ragged(views, dmem, count, g, false, false, true) &&
             qwen4_batch_attention_ragged(dmem, count, D, idx0, views, g, m, l, il);
        qwen4_batch_rows_free(views, count);
    }
    if (ok) ok = qwen4_batch_proj_out(g, m, l->attn_output, g->attn_o, D, false, &v, v.attn_o);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, D, E, hc) != 0;
    if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject,
                                    D, &v, false);
    if (ok) ok = qwen4_session_moe(wide ? &mv : NULL, g, m, l, il, D);
    if (wide) {
        qwen4_session_moe_views_free(&mv);
        qwen4_batch_tiles_free(&v);
    }
    return ok;
}

static bool qwen4_batch_mtp_drafts_exact(const qwen4_wide_member *mem, int count, const uint32_t *committed,
                                         const int *parents, const uint32_t *idx0,
                                         ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                         int *drafts, int *drafts2, bool retain_frontier, bool gpu_argmax,
                                         const ds4_draft_head *gathered, ds4_gpu_tensor *q4_head) {
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint64_t row_bytes = (uint64_t)hc * E * sizeof(float);
    int32_t ids[QWEN4_SESSION_ROWS];
    uint32_t N = 0;
    for (int i = 0; i < count; i++) {
        for (uint32_t t = 0; t < mem[i].n; t++)
            ids[mem[i].row0 + t] = t + 1u < committed[i] ? mem[i].tokens[t + 1u] : parents[i];
        N += mem[i].n;
    }
    if (N == 0u || N > QWEN4_SESSION_ROWS) return false;
    for (uint32_t t = 0; t < N; t++)
        qwen4_ref_row(m, w->token_embd, (uint64_t)ids[t], g->host_row + (uint64_t)t * E);
    if (!ds4_gpu_tensor_write(g->batch_head_x, 0, g->host_row, (uint64_t)N * E * sizeof(float)) ||
        !glm_graph_begin_commands_if_needed()) return false;
    if (retain_frontier) {
        for (int i = 0; i < count; i++) {
            const uint32_t last = committed[i] - 1u;
            if (!qwen4_graph_mtp_save_frontier(&mem[i].session->qwen4_graph, g->R,
                                               mem[i].row0 + last, idx0[i] + last)) return false;
        }
    }
    const bool alone = g->tp_world >= 2u;
    if (alone) qwen4_graph_tp_world_alone(g, true);
    const bool wide = N > QWEN4_SESSION_EXACT_ROWS;
    const bool new_width = (uint32_t)count * 2u > QWEN4_SESSION_EXACT_ROWS;
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact(), exact_own = g->verify_rows_exact;
    const bool q8_exact = g_qwen4_batch_q8_exact;
    const bool prev_fast_moe = g_qwen4_fast_batch_moe;
    g_qwen4_batch_q8_exact = false;
    g_qwen4_fast_batch_moe = false;
    qwen4_batch_tiles v = {0};
    qwen4_session_moe_views mv = {0};
    bool ok = qwen4_batch_tiles_init(&v, g, N, true, false, false, false) &&
              (!wide || qwen4_session_moe_views_init(&mv, g, N));
    if (new_width) {
        if (ok) ok = ds4_gpu_qwen4_mtp_stage_rows_tensor(g->part, g->batch_head_x, g->R, m->map, m->size,
                        l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset, E, hc, DS4_RMS_EPS, N) != 0;
        for (int i = 0; ok && i < count; i++) {
            for (uint32_t t = 0; ok && t < mem[i].n;) {
                const uint32_t row0 = (mem[i].row0 + t) * (hc + 1u);
                const uint32_t step = t == 0 ? committed[i] : 1u;
                const uint32_t n = step * (hc + 1u);
                ds4_gpu_tensor *cat = qwen4_rows_view(g->part, row0, n, 2u * E);
                ds4_gpu_tensor *proj = qwen4_rows_view(g->mid, row0, n, E);
                if (n > 8u) ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
                ok = cat && proj && qwen4_gemv(proj, m, l->nextn_eh_proj, cat, n);
                if (n > 8u) ds4_gpu_set_verify_rows_exact(exact_cap);
                ds4_gpu_tensor_free(proj);
                ds4_gpu_tensor_free(cat);
                t += step;
            }
        }
        if (ok) ok = ds4_gpu_qwen4_mtp_combine_rows_tensor(g->R, g->mid, E, hc, N) != 0;
        g->verify_rows_exact = DS4_SPEC_WINDOW_MAX;
        ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_MAX);
        g_qwen4_batch_q8_exact = getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL;
    } else {
        const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
        const uint64_t cat_bytes = (hc + 1u) * 2u * emb_bytes;
        const uint64_t proj_bytes = (hc + 1u) * emb_bytes;
        for (uint32_t t = 0; ok && t < N; t++) {
            ds4_gpu_tensor *emb = ds4_gpu_tensor_view(g->batch_head_x, t * emb_bytes, emb_bytes);
            ds4_gpu_tensor *R = ds4_gpu_tensor_view(g->R, t * row_bytes, row_bytes);
            ds4_gpu_tensor *cat = ds4_gpu_tensor_view(g->part, t * cat_bytes, cat_bytes);
            ok = emb && R && cat && ds4_gpu_qwen4_mtp_stage_tensor(cat, emb, R, m->map, m->size,
                    l->nextn_enorm->abs_offset, l->nextn_hnorm->abs_offset, E, hc, DS4_RMS_EPS);
            ds4_gpu_tensor_free(cat);
            ds4_gpu_tensor_free(R);
            ds4_gpu_tensor_free(emb);
        }
        if (ok) ok = qwen4_gemv(g->mid, m, l->nextn_eh_proj, g->part, N * (hc + 1u));
        for (uint32_t t = 0; ok && t < N; t++) {
            ds4_gpu_tensor *proj = ds4_gpu_tensor_view(g->mid, t * proj_bytes, proj_bytes);
            ds4_gpu_tensor *R = ds4_gpu_tensor_view(g->R, t * row_bytes, row_bytes);
            ok = proj && R && ds4_gpu_qwen4_mtp_combine_tensor(R, proj, E, hc);
            ds4_gpu_tensor_free(R);
            ds4_gpu_tensor_free(proj);
        }
    }
    if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject,
                                    N, &v, false);
    if (ok) ok = qwen4_batch_attn_projections(g, m, l, N, &v);
    if (ok && qwen4_batch_attn_rows_on(false, new_width)) {
        ok = qwen4_batch_attention_ragged(mem, count, N, idx0, NULL, g, m, l, il);
    } else if (ok) {
        qwen4_batch_row views[QWEN4_SESSION_MEMBERS] = {0};
        ok = qwen4_batch_rows_build_ragged(views, mem, count, g, false, false, true) &&
             qwen4_batch_attention_ragged(mem, count, N, idx0, views, g, m, l, il);
        qwen4_batch_rows_free(views, count);
    }
    if (ok) ok = qwen4_batch_proj_out(g, m, l->attn_output, g->attn_o, N, false, &v, v.attn_o);
    if (ok) ok = ds4_gpu_qwen4_hc_combine_tensor(g->R, g->blk, g->inj, N, E, hc) != 0;
    if (ok) ok = qwen4_batch_hc_mix(g, m, l->hc_ffn_norm, l->hc_ffn_down, l->hc_ffn_up, l->hc_ffn_inject,
                                    N, &v, false);
    if (ok) ok = qwen4_session_moe(wide ? &mv : NULL, g, m, l, il, N);
    for (int i = 0; ok && i < count; i++) {
        ok = ds4_gpu_tensor_copy(g->part, (uint64_t)i * row_bytes, g->R,
                                 (uint64_t)(mem[i].row0 + committed[i] - 1u) * row_bytes, row_bytes) != 0;
    }
    ds4_gpu_tensor *R_save = g->R, *mixed_save = g->mixed;
    g->R = g->part;
    g->mixed = g->batch_head_x;
    if (ok) ok = qwen4_batch_hc_mix(g, m, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL,
                                    (uint32_t)count, &v, true);
    g->R = R_save;
    g->mixed = mixed_save;
    const ds4_tensor *head = w->output;
    const uint32_t head_rows = gathered ? gathered->n_rows :
        new_width && gpu_argmax ? qwen4_mtp_draft_rows() : DS4_N_VOCAB;
    const uint32_t token_rows = gathered ? DS4_N_VOCAB : head_rows;
    const uint32_t in_dim = (uint32_t)head->dim[0];
    const uint64_t logit_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (ok && !new_width)
        ok = qwen4_gemv(g->batch_logits, m, head, g->batch_head_x, (uint32_t)count);
    for (int i = 0; ok && i < count; i++) {
        ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
        if (!new_width) {
            ds4_gpu_tensor *scores = qwen4_rows_view(g->batch_logits, (uint32_t)i, 1u, DS4_N_VOCAB);
            ok = scores && ds4_gpu_core_argmax_tensor(sg->mtp_argmax, sg->mtp_argmax_tmp, scores, DS4_N_VOCAB) != 0;
            ds4_gpu_tensor_free(scores);
            continue;
        }
        ds4_gpu_tensor *x = qwen4_rows_view(g->batch_head_x, (uint32_t)i, 1u, in_dim);
        ds4_gpu_tensor *scores = gpu_argmax ? g->batch_logits :
            ds4_gpu_tensor_view(g->batch_logits, (uint64_t)i * logit_bytes, logit_bytes);
        ok = x && scores &&
             (gathered ? ds4_draft_head_argmax(gathered, sg->mtp_argmax, scores, sg->mtp_argmax_tmp, in_dim, x)
              : q4_head ? ds4_gpu_core_matvec_q4_0_weights_tensor(scores, q4_head, in_dim, head_rows, x) != 0
                        : qwen4_gemv_rows(scores, m, head, x, 1u, head_rows));
        if (ok && gpu_argmax && !gathered)
            ok = ds4_gpu_core_argmax_tensor(sg->mtp_argmax, sg->mtp_argmax_tmp, scores, head_rows) != 0;
        if (!gpu_argmax) ds4_gpu_tensor_free(scores);
        ds4_gpu_tensor_free(x);
    }
    g_qwen4_fast_batch_moe = prev_fast_moe;
    g_qwen4_batch_q8_exact = q8_exact;
    if (new_width) {
        g->verify_rows_exact = exact_own;
        ds4_gpu_set_verify_rows_exact(exact_cap);
    }
    if (alone) qwen4_graph_tp_world_alone(g, false);
    if (wide) {
        qwen4_session_moe_views_free(&mv);
        qwen4_batch_tiles_free(&v);
    }
    if (!ds4_gpu_end_commands()) ok = false;
    for (int i = 0; ok && i < count; i++) {
        ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
        int32_t token = -1;
        if (gpu_argmax) {
            ok = ds4_gpu_tensor_read(sg->mtp_argmax, 0, &token, sizeof(token)) != 0;
        } else {
            ok = ds4_gpu_tensor_read(g->batch_logits, (uint64_t)i * logit_bytes, sg->host_logits, logit_bytes) != 0;
            if (ok) token = sample_argmax(sg->host_logits, DS4_N_VOCAB);
        }
        ok = ok && token >= 0 && (uint32_t)token < token_rows;
        if (ok) {
            drafts[i] = token;
            if (drafts2) drafts2[i] = -1;
        }
        if (retain_frontier || sg->mtp_pos >= idx0[i] || !mem[i].session->engine->tp.bound)
            sg->mtp_pos = idx0[i] + committed[i];
        sg->mtp_last_rows = 0;
    }
    return ok;
}

static bool qwen4_batch_mtp_drafts(const qwen4_wide_member *mem, int count, const uint32_t *committed,
                                   const int *parents, const uint32_t *idx0,
                                   ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   int *drafts, int *drafts2, bool retain_frontier, bool gpu_argmax,
                                   bool fast_wide,
                                   const ds4_draft_head *gathered, ds4_gpu_tensor *q4_head) {
    if (!fast_wide)
        return qwen4_batch_mtp_drafts_exact(mem, count, committed, parents, idx0, g, m, w,
                                            drafts, drafts2, retain_frontier, gpu_argmax, gathered, q4_head);
    const uint32_t il = DS4_N_LAYER - 1u;
    const ds4_layer_weights *l = &w->layer[il];
    const uint32_t E = DS4_N_EMBD, hc = DS4_N_HC;
    const uint64_t emb_bytes = (uint64_t)E * sizeof(float);
    const uint64_t row_bytes = (uint64_t)hc * E * sizeof(float);
    qwen4_wide_member dmem[QWEN4_SESSION_MEMBERS];
    int32_t ids[QWEN4_SESSION_ROWS];
    uint32_t D = 0;
    for (int i = 0; i < count; i++) {
        dmem[i] = mem[i];
        dmem[i].row0 = D;
        dmem[i].n = committed[i];
        for (uint32_t t = 0; t < committed[i]; t++)
            ids[D + t] = t + 1u < committed[i] ? mem[i].tokens[t + 1u] : parents[i];
        D += committed[i];
    }
    if (D == 0u || D > QWEN4_SESSION_ROWS) return false;
    const bool alone = g->tp_world >= 2u;
    if (alone) qwen4_graph_tp_world_alone(g, true);
    bool ok = glm_graph_begin_commands_if_needed();
    if (ok && retain_frontier) {
        for (int i = 0; ok && i < count; i++) {
            const uint32_t last = committed[i] - 1u;
            ok = qwen4_graph_mtp_save_frontier(&mem[i].session->qwen4_graph, g->R,
                                               mem[i].row0 + last, idx0[i] + last);
        }
    }
    bool compact_needed = false;
    for (int i = 0; i < count; i++) {
        if (mem[i].row0 != dmem[i].row0) { compact_needed = true; break; }
    }
    if (ok && compact_needed) {
        if (!g->hc_u || g->hc_u == g->R) ok = false;
        for (int i = 0; ok && i < count; i++) {
            ok = ds4_gpu_tensor_copy(g->hc_u, (uint64_t)dmem[i].row0 * row_bytes,
                                     g->R, (uint64_t)mem[i].row0 * row_bytes,
                                     (uint64_t)committed[i] * row_bytes) != 0;
        }
        if (ok) ok = ds4_gpu_tensor_copy(g->R, 0, g->hc_u, 0, (uint64_t)D * row_bytes) != 0;
    }
    const ds4_tensor *te = w->token_embd;
    bool embedded = false;
    if (ok && fast_wide && qwen4_mtp_embed_gpu_type_ok(te->type) &&
        ds4_gpu_tensor_bytes(g->tok_ids) >= (uint64_t)D * sizeof(int32_t)) {
        if (ds4_gpu_tensor_write(g->tok_ids, 0, ids, (uint64_t)D * sizeof(int32_t)) != 0) {
            embedded = te->type == DS4_TENSOR_BF16
                ? ds4_gpu_embed_tokens_hc_bf16_tensor(g->batch_head_x, g->tok_ids, m->map, m->size,
                                                      te->abs_offset, (uint32_t)te->dim[1], D, E, 1u) != 0
                : ds4_gpu_embed_tokens_quant_tensor(g->batch_head_x, g->tok_ids, m->map, m->size,
                                                    te->abs_offset, te->type, (uint32_t)te->dim[1], D, E) != 0;
        }
    }
    if (ok && !embedded) {
        for (uint32_t t = 0; t < D; t++)
            qwen4_ref_row(m, te, (uint64_t)ids[t], g->host_row + (uint64_t)t * E);
        ok = ds4_gpu_tensor_write(g->batch_head_x, 0, g->host_row, (uint64_t)D * emb_bytes) != 0;
    }

    const bool new_width = D > QWEN4_SESSION_EXACT_ROWS || (uint32_t)count * 2u > QWEN4_SESSION_EXACT_ROWS;
    const uint32_t exact_cap = ds4_gpu_verify_rows_exact(), exact_own = g->verify_rows_exact;
    const bool q8_exact = g_qwen4_batch_q8_exact;
    const bool prev_fast_moe = g_qwen4_fast_batch_moe;
    g_qwen4_batch_q8_exact = new_width && getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL;
    const uint32_t draft_exact = (fast_wide && gpu_argmax && !ds4_gpu_quality_mode() && !g_qwen4_batch_q8_exact && D >= 8u)
        ? 0u : QWEN4_SESSION_ROWS;
    g_qwen4_fast_batch_moe = (draft_exact == 0u);
    g->verify_rows_exact = draft_exact;
    ds4_gpu_set_verify_rows_exact(draft_exact);

    if (ok) ok = qwen4_batch_mtp_step_layer(dmem, count, idx0, D, g, m, l, il, new_width, fast_wide);
    for (int i = 0; ok && i < count; i++) {
        ok = ds4_gpu_tensor_copy(g->part, (uint64_t)i * row_bytes, g->R,
                                 (uint64_t)(dmem[i].row0 + committed[i] - 1u) * row_bytes, row_bytes) != 0;
    }
    qwen4_batch_tiles hv = {0};
    if (ok && (uint32_t)count > QWEN4_SESSION_EXACT_ROWS)
        ok = qwen4_batch_tiles_init_ex(&hv, g, (uint32_t)count, true, false, false, false, true, false);
    if (ok) {
        ds4_gpu_tensor *R_save = g->R, *mixed_save = g->mixed;
        g->R = g->part;
        g->mixed = g->batch_head_x;
        ok = qwen4_batch_hc_mix(g, m, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL,
                                (uint32_t)count, &hv, true);
        g->R = R_save;
        g->mixed = mixed_save;
    }
    const ds4_tensor *head = w->output;
    const uint32_t head_rows = gathered ? gathered->n_rows :
        new_width && gpu_argmax ? qwen4_mtp_draft_rows() : DS4_N_VOCAB;
    const uint32_t token_rows = gathered ? DS4_N_VOCAB : head_rows;
    const uint64_t logit_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (ok) ok = qwen4_batch_mtp_head_argmax(g, m, head, g->batch_head_x, (uint32_t)count, 0u,
                                             head_rows, new_width, gpu_argmax, fast_wide,
                                             gathered, q4_head, dmem);

    const bool can_chain2 = drafts2 != NULL && gpu_argmax && qwen4_mtp_embed_gpu_ok(w) &&
        ds4_gpu_tensor_bytes(g->tok_ids) >= (uint64_t)count * sizeof(int32_t) &&
        ds4_gpu_tensor_bytes(g->selected) >= (uint64_t)(2 * count) * sizeof(int32_t);
    if (ok && can_chain2) {
        const uint64_t d1_bytes = (uint64_t)count * sizeof(int32_t);
        qwen4_wide_member cmem[QWEN4_SESSION_MEMBERS];
        uint32_t cidx0[QWEN4_SESSION_MEMBERS];
        for (int i = 0; i < count; i++) {
            cmem[i] = dmem[i];
            cmem[i].row0 = (uint32_t)i;
            cmem[i].n = 1u;
            cidx0[i] = idx0[i] + committed[i];
            if (cidx0[i] >= cmem[i].session->qwen4_graph.ctx_cap) { ok = false; break; }
        }
        if (ok) ok = ds4_gpu_tensor_copy(g->tok_ids, 0, g->selected, 0, d1_bytes) != 0 &&
                     ds4_gpu_tensor_copy(g->R, 0, g->part, 0, (uint64_t)count * row_bytes) != 0;
        if (ok) {
            ds4_gpu_tensor *d1_toks = ds4_gpu_tensor_view(g->tok_ids, 0, d1_bytes);
            ok = d1_toks && (te->type == DS4_TENSOR_BF16
                ? ds4_gpu_embed_tokens_hc_bf16_tensor(g->batch_head_x, d1_toks, m->map, m->size,
                                                      te->abs_offset, (uint32_t)te->dim[1], (uint32_t)count, E, 1u) != 0
                : ds4_gpu_embed_tokens_quant_tensor(g->batch_head_x, d1_toks, m->map, m->size,
                                                    te->abs_offset, te->type, (uint32_t)te->dim[1], (uint32_t)count, E) != 0);
            ds4_gpu_tensor_free(d1_toks);
        }
        if (ok) ok = qwen4_batch_mtp_step_layer(cmem, count, cidx0, (uint32_t)count, g, m, l, il,
                                                (uint32_t)count > QWEN4_SESSION_EXACT_ROWS, fast_wide);
        if (ok) {
            ds4_gpu_tensor *mixed_save = g->mixed;
            g->mixed = g->batch_head_x;
            ok = qwen4_batch_hc_mix(g, m, l->nextn_hc_head_norm, l->nextn_hc_head_down, l->nextn_hc_head_up, NULL,
                                    (uint32_t)count, &hv, true);
            g->mixed = mixed_save;
        }
        if (ok) ok = qwen4_batch_mtp_head_argmax(g, m, head, g->batch_head_x, (uint32_t)count, (uint32_t)count,
                                                 head_rows, new_width, true, fast_wide,
                                                 gathered, q4_head, cmem) &&
                     ds4_gpu_tensor_copy(g->selected, 0, g->tok_ids, 0, d1_bytes) != 0;
    }

    if ((uint32_t)count > QWEN4_SESSION_EXACT_ROWS) qwen4_batch_tiles_free(&hv);
    g_qwen4_fast_batch_moe = prev_fast_moe;
    g_qwen4_batch_q8_exact = q8_exact;
    g->verify_rows_exact = exact_own;
    ds4_gpu_set_verify_rows_exact(exact_cap);
    if (alone) qwen4_graph_tp_world_alone(g, false);
    if (!ds4_gpu_end_commands()) ok = false;

    if (ok && gpu_argmax) {
        int32_t out_ids[2 * QWEN4_SESSION_MEMBERS];
        const uint32_t read_n = can_chain2 ? (uint32_t)(2 * count) : (uint32_t)count;
        ok = ds4_gpu_tensor_read(g->selected, 0, out_ids, (uint64_t)read_n * sizeof(int32_t)) != 0;
        for (int i = 0; ok && i < count; i++) {
            const int32_t t1 = out_ids[i];
            ok = t1 >= 0 && (uint32_t)t1 < token_rows;
            if (ok) drafts[i] = t1;
            if (ok && drafts2) {
                const int32_t t2 = can_chain2 ? out_ids[count + i] : -1;
                drafts2[i] = (can_chain2 && t2 >= 0 && (uint32_t)t2 < token_rows) ? t2 : -1;
            }
        }
    } else {
        for (int i = 0; ok && i < count; i++) {
            ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
            ok = ds4_gpu_tensor_read(g->batch_logits, (uint64_t)i * logit_bytes, sg->host_logits, logit_bytes) != 0;
            if (ok) {
                const int32_t token = sample_argmax(sg->host_logits, DS4_N_VOCAB);
                ok = token >= 0 && (uint32_t)token < token_rows;
                if (ok) drafts[i] = token;
                if (drafts2) drafts2[i] = -1;
            }
        }
    }
    for (int i = 0; ok && i < count; i++) {
        ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
        if (retain_frontier || sg->mtp_pos >= idx0[i] || !mem[i].session->engine->tp.bound)
            sg->mtp_pos = idx0[i] + committed[i];
        sg->mtp_last_rows = 0;
    }
    return ok;
}

static bool qwen4_batch_arena_fits_rows(const ds4_qwen4_gpu_graph *arena, uint32_t rows, bool speculative) {
    if (!arena || rows > arena->cap_tokens || rows > QWEN4_SESSION_ROWS) return false;
    if (!speculative) return true;
    const uint64_t projection = (uint64_t)rows * (DS4_N_HC + 1u) * DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_bytes(arena->mid) >= projection &&
           ds4_gpu_tensor_bytes(arena->part) >= 2u * projection;
}

static bool qwen4_batch_arena_fits(const ds4_qwen4_gpu_graph *arena, uint32_t members, bool speculative) {
    return qwen4_batch_arena_fits_rows(arena, speculative ? 2u * members : members, speculative);
}

static bool qwen4_tp_batch_split_enabled(void) {
    const char *env = getenv("DS4_QWEN4_TP_BATCH_SPLIT");
    return !(env && env[0] && strcmp(env, "0") == 0);
}

static bool qwen4_graph_native_session_batch_check_rows(ds4_decode_item *items, int count,
                                                        uint32_t total_rows, const ds4_engine *e,
                                                        bool speculative, bool require_mtp_head) {
    #define QWEN4_BATCH_NO(why) do { ds4_session_batch_refused("qwen3.8: " why); return false; } while (0)
    const char *env = getenv("DS4_QWEN4_SESSION_BATCH");
    if (env && env[0] && strcmp(env, "0") == 0) QWEN4_BATCH_NO("DS4_QWEN4_SESSION_BATCH=0");
    if (count < 2) return false;
    if (total_rows > QWEN4_BATCH_MAX_ROWS) QWEN4_BATCH_NO("more rows than QWEN4_BATCH_MAX_ROWS");
    if (total_rows > QWEN4_SESSION_EXACT_ROWS) {
        if (count > QWEN4_SESSION_MEMBERS || total_rows > QWEN4_SESSION_ROWS || !qwen4_session_wide_requested())
            QWEN4_BATCH_NO("more rows than the routed experts keep exact");
    }
    if (!e->qwen4_shared_workspace) QWEN4_BATCH_NO("no shared session workspace");
    const ds4_qwen4_gpu_graph *arena = e->qwen4_shared_workspace;
    if (!qwen4_tp_batch_split_enabled()) {
        if (g_qwen4_tp_split_delta || arena->tp_delta_split) QWEN4_BATCH_NO("the delta-net split");
        if (g_qwen4_tp_split_attn || arena->tp_attn_split) QWEN4_BATCH_NO("the attention split");
    } else {
        if (arena->tp_delta_split) {
            const uint32_t v_align = qwen4_tp_delta_align();
            if (arena->tp_vheads == 0u || DS4_N_LIN_K_HEAD == 0u || v_align == 0u ||
                arena->tp_vh0 % v_align != 0u || arena->tp_vheads % v_align != 0u ||
                arena->tp_vh0 > DS4_N_LIN_V_HEAD || arena->tp_vheads > DS4_N_LIN_V_HEAD - arena->tp_vh0 ||
                ds4_gpu_tensor_bytes(arena->qg) <
                    (uint64_t)total_rows * 2u * DS4_N_LIN_K_HEAD * DS4_N_LIN_HEAD_DIM * sizeof(float))
                QWEN4_BATCH_NO("the delta-net split shape does not fit the workspace");
        }
        if (arena->tp_attn_split) {
            const uint32_t group = DS4_N_HEAD_KV ? DS4_N_HEAD / DS4_N_HEAD_KV : 0u;
            const bool sub_group = group != 0u && arena->tp_heads <= group && (group % arena->tp_heads) == 0u &&
                arena->tp_head0 / group == (arena->tp_head0 + arena->tp_heads - 1u) / group;
            const bool multi_group = group != 0u && arena->tp_heads > group &&
                (arena->tp_head0 % group) == 0u && (arena->tp_heads % group) == 0u;
            if (arena->tp_heads == 0u || DS4_N_HEAD_KV == 0u || group == 0u ||
                DS4_N_HEAD % DS4_N_HEAD_KV != 0u ||
                arena->tp_head0 > DS4_N_HEAD ||
                arena->tp_heads > DS4_N_HEAD - arena->tp_head0 ||
                (!sub_group && !multi_group))
                QWEN4_BATCH_NO("the attention split shape does not fit the workspace");
        }
    }
    if (e->tp.active && (arena->tp_world < 2u || !arena->tp_bounce_out || !arena->tp_bounce_in))
        QWEN4_BATCH_NO("the shared workspace has not joined the tensor-parallel world");
    if (!qwen4_batch_arena_fits_rows(arena, total_rows, speculative)) {
        if (speculative) QWEN4_BATCH_NO("the workspace is short for a speculative batch");
        QWEN4_BATCH_NO("the shared workspace holds fewer rows");
    }
    for (int i = 0; i < count; i++) {
        const ds4_session *s = items[i].session;
        if (!s || s->engine != e || s->distributed || !s->checkpoint_valid ||
            !s->qwen4_graph_ready || ds4_session_is_cpu(s))
            QWEN4_BATCH_NO("a session is distributed, not ready or without a valid checkpoint");
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) QWEN4_BATCH_NO("a session appears twice");
        }
        const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
        if (g->owns_scratch) QWEN4_BATCH_NO("a session owns its scratch");
        if (!((g->R == arena->R && g->hc_u == arena->hc_u) ||
              (g->R == arena->hc_u && g->hc_u == arena->R)))
            QWEN4_BATCH_NO("a session's residual buffers are not the workspace's");
        if (g->tp_world != arena->tp_world || g->tp_rank != arena->tp_rank ||
            g->tp_attn_split != arena->tp_attn_split || g->tp_delta_split != arena->tp_delta_split ||
            (g->tp_attn_split && (g->tp_head0 != arena->tp_head0 || g->tp_heads != arena->tp_heads)) ||
            (g->tp_delta_split && (g->tp_vh0 != arena->tp_vh0 || g->tp_vheads != arena->tp_vheads)))
            QWEN4_BATCH_NO("a session's tensor-parallel split does not match the workspace's");
        if (g->n_block_cap > arena->n_block_cap) QWEN4_BATCH_NO("a session's block cap is past the workspace's");
        if (g->pos != (uint32_t)s->checkpoint.len) QWEN4_BATCH_NO("a session's graph position is not its checkpoint's");
        if (g->pos >= g->ctx_cap) QWEN4_BATCH_NO("a session is at its graph context limit");
        if (g->vis_span_count != 0) QWEN4_BATCH_NO("a session holds image spans");
        if (require_mtp_head && !g->mtp_R) QWEN4_BATCH_NO("a speculative row without an MTP head");
        if (require_mtp_head && g->mtp_prefix_unverified)
            QWEN4_BATCH_NO("a restored session has no proven predictor prefix");
        if (g->snap_after_first || g->snap_after_second || g->snap_after_third)
            QWEN4_BATCH_NO("a session holds an MTP verify snapshot");
        if (qwen4_graph_steering_active(g)) QWEN4_BATCH_NO("steering is on");
        if (g->dump_prompt_rows) QWEN4_BATCH_NO("a prompt dump is on");
    }
    #undef QWEN4_BATCH_NO
    return true;
}

static bool qwen4_graph_native_session_batch_check(ds4_decode_item *items, int count,
                                                   const ds4_engine *e, bool speculative) {
    const uint32_t rows = count > 0 ? (speculative ? 2u : 1u) * (uint32_t)count : 0u;
    return qwen4_graph_native_session_batch_check_rows(items, count, rows, e, speculative, speculative);
}

enum {
    QWEN4_BATCH_RESERVE_FRONTIER = 1u << 0,
    QWEN4_BATCH_RESERVE_REWIND0  = 1u << 1,
    QWEN4_BATCH_RESERVE_REWIND1  = 1u << 2,
    QWEN4_BATCH_RESERVE_PRIME    = 1u << 3,
    QWEN4_BATCH_RESERVE_SNAP0    = 1u << 4,
    QWEN4_BATCH_RESERVE_REWIND2  = 1u << 5,
    QWEN4_BATCH_RESERVE_SNAP2    = 1u << 6,
};

static uint64_t qwen4_batch_missing_snap0_bytes(const ds4_qwen4_gpu_graph *g) {
    uint64_t bytes = ds4_gpu_tensor_bytes(g->snap_ple_hist);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        bytes += ds4_gpu_tensor_bytes(g->snap_lin_state[il]) + ds4_gpu_tensor_bytes(g->snap_lin_hist[il]);
    return bytes;
}

static unsigned qwen4_batch_member_missing(const ds4_decode_item *item, bool verify, bool verify2, bool snap0) {
    const ds4_session *s = item->session;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    unsigned missing = snap0 && !qwen4_graph_has_snapshot_set(g, g->snap0_lin_state, g->snap0_ple_hist)
        ? QWEN4_BATCH_RESERVE_SNAP0 : 0;
    if (verify2 && !qwen4_graph_has_snap2(g)) missing |= QWEN4_BATCH_RESERVE_SNAP2;
    if (!qwen4_mtp_wide_batch(s)) return missing;
    if (!g->mtp_prime_last_R) missing |= QWEN4_BATCH_RESERVE_FRONTIER;
    if (verify && !g->mtp_rewind_R[0]) missing |= QWEN4_BATCH_RESERVE_REWIND0;
    if (verify && !g->mtp_rewind_R[1]) missing |= QWEN4_BATCH_RESERVE_REWIND1;
    if (verify2 && !g->mtp_rewind_R[2]) missing |= QWEN4_BATCH_RESERVE_REWIND2;
    if (qwen4_mtp_prime_needed(g, item->token, verify)) missing |= QWEN4_BATCH_RESERVE_PRIME;
    return missing;
}

static void qwen4_batch_member_release(ds4_qwen4_gpu_graph *g, unsigned missing) {
    if (missing & QWEN4_BATCH_RESERVE_FRONTIER) {
        ds4_gpu_tensor_free(g->mtp_prime_last_R);
        g->mtp_prime_last_R = NULL;
    }
    if (missing & QWEN4_BATCH_RESERVE_REWIND0) {
        ds4_gpu_tensor_free(g->mtp_rewind_R[0]);
        g->mtp_rewind_R[0] = NULL;
    }
    if (missing & QWEN4_BATCH_RESERVE_REWIND1) {
        ds4_gpu_tensor_free(g->mtp_rewind_R[1]);
        g->mtp_rewind_R[1] = NULL;
    }
    if (missing & QWEN4_BATCH_RESERVE_REWIND2) {
        ds4_gpu_tensor_free(g->mtp_rewind_R[2]);
        g->mtp_rewind_R[2] = NULL;
    }
    if (missing & QWEN4_BATCH_RESERVE_PRIME) qwen4_graph_mtp_prime_scratch_free(g);
    if (missing & QWEN4_BATCH_RESERVE_SNAP0) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            ds4_gpu_tensor_free(g->snap0_lin_state[il]);
            ds4_gpu_tensor_free(g->snap0_lin_hist[il]);
            g->snap0_lin_state[il] = g->snap0_lin_hist[il] = NULL;
        }
        ds4_gpu_tensor_free(g->snap0_ple_hist);
        g->snap0_ple_hist = NULL;
    }
    if (missing & QWEN4_BATCH_RESERVE_SNAP2) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            ds4_gpu_tensor_free(g->snap2_lin_state[il]);
            ds4_gpu_tensor_free(g->snap2_lin_hist[il]);
            g->snap2_lin_state[il] = g->snap2_lin_hist[il] = NULL;
        }
        ds4_gpu_tensor_free(g->snap2_ple_hist);
        g->snap2_ple_hist = NULL;
    }
}

static bool qwen4_batch_member_alloc(ds4_qwen4_gpu_graph *g, unsigned missing, uint64_t row) {
    return (!(missing & QWEN4_BATCH_RESERVE_FRONTIER) ||
                (g->mtp_prime_last_R = ds4_gpu_tensor_alloc(row))) &&
           (!(missing & QWEN4_BATCH_RESERVE_REWIND0) ||
                (g->mtp_rewind_R[0] = ds4_gpu_tensor_alloc(row))) &&
           (!(missing & QWEN4_BATCH_RESERVE_REWIND1) ||
                (g->mtp_rewind_R[1] = ds4_gpu_tensor_alloc(row))) &&
           (!(missing & QWEN4_BATCH_RESERVE_REWIND2) ||
                (g->mtp_rewind_R[2] = ds4_gpu_tensor_alloc(row))) &&
           (!(missing & QWEN4_BATCH_RESERVE_PRIME) || qwen4_graph_mtp_prime_alloc(g, 1u)) &&
           (!(missing & QWEN4_BATCH_RESERVE_SNAP0) || qwen4_graph_ensure_snap0(g)) &&
           (!(missing & QWEN4_BATCH_RESERVE_SNAP2) || qwen4_graph_ensure_snap2(g));
}

static void qwen4_native_session_batch_scratch_sizes(const ds4_session *s, uint32_t members, bool speculative,
                                                     uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS]) {
    const bool wide = (speculative ? 2u : 1u) * members > QWEN4_SESSION_EXACT_ROWS;
    const bool gdn_rows = speculative || qwen4_ple_rows_on() || s->qwen4_graph.tp_delta_split ||
        (qwen4_graph_fused(&s->qwen4_graph, 1u) && !ds4_gpu_qwen4_rows_forms_disabled());
    qwen4_batch_scratch_sizes(sizes, gdn_rows, qwen4_batch_attn_rows_on(!speculative, wide));
}

static bool qwen4_native_session_batch_reserve_ex(ds4_decode_item *items, uint32_t members,
                                                  const int *proposals, const int *proposals2,
                                                  const bool *start_snapshot) {
    const ds4_session *s = items[0].session;
    ds4_qwen4_gpu_graph *g = s->engine->qwen4_shared_workspace;
    const bool speculative = proposals != NULL;
    ds4_gpu_tensor **dst[QWEN4_BATCH_SCRATCH_SLOTS] = {
        &g->batch_logits, &g->batch_head_x, &g->batch_gdn_rows, &g->batch_attn_rows, &g->batch_attn_part,
    };
    uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS];
    qwen4_native_session_batch_scratch_sizes(s, members, speculative, sizes);
    uint64_t bytes = 0;
    for (size_t i = 0; i < QWEN4_BATCH_SCRATCH_SLOTS; i++)
        if (!*dst[i]) bytes += sizes[i];
    const uint64_t row = qwen4_mtp_frontier_bytes();
    unsigned missing[QWEN4_SESSION_MEMBERS];
    for (uint32_t i = 0; i < members; i++) {
        const ds4_qwen4_gpu_graph *m = &items[i].session->qwen4_graph;
        const bool v1 = speculative && proposals[i] >= 0;
        const bool v2 = v1 && proposals2 && proposals2[i] >= 0;
        const unsigned flags = missing[i] = qwen4_batch_member_missing(&items[i],
            v1, v2, speculative && start_snapshot && start_snapshot[i]);
        bytes += row * (!!(flags & QWEN4_BATCH_RESERVE_FRONTIER) +
                        !!(flags & QWEN4_BATCH_RESERVE_REWIND0) +
                        !!(flags & QWEN4_BATCH_RESERVE_REWIND1) +
                        !!(flags & QWEN4_BATCH_RESERVE_REWIND2));
        if (flags & QWEN4_BATCH_RESERVE_PRIME) bytes += qwen4_graph_mtp_prime_one_bytes(m);
        if (flags & QWEN4_BATCH_RESERVE_SNAP0) bytes += qwen4_batch_missing_snap0_bytes(m);
        if (flags & QWEN4_BATCH_RESERVE_SNAP2) bytes += qwen4_batch_missing_snap0_bytes(m);
    }
    if (qwen4_gpu_has_room(bytes)) {
        uint32_t attempted = 0;
        bool ready = true;
        while (ready && attempted < members) {
            const uint32_t i = attempted++;
            if (missing[i]) ready = qwen4_batch_member_alloc(&items[i].session->qwen4_graph, missing[i], row);
        }
        if (ready && qwen4_batch_scratch_reserve(dst, sizes)) return true;
        while (attempted) {
            const uint32_t i = --attempted;
            if (missing[i]) qwen4_batch_member_release(&items[i].session->qwen4_graph, missing[i]);
        }
    }
    ds4_session_batch_refused("qwen3.8: the batch workspace or member state does not fit");
    return false;
}

static bool qwen4_native_session_batch_reserve(ds4_decode_item *items, uint32_t members,
                                               const int *proposals, const bool *start_snapshot) {
    return qwen4_native_session_batch_reserve_ex(items, members, proposals, NULL, start_snapshot);
}

static bool qwen4_batch_group_contiguous_items(const ds4_decode_item *items, int count,
                                               qwen4_wide_member *mem, ds4_decode_item *unique_items,
                                               int *n_members_out, bool *has_repeats_out) {
    if (!items || count < 2 || count > QWEN4_SESSION_ROWS) return false;
    int m = 0;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!s || items[i].token < 0 || items[i].token >= (int)DS4_N_VOCAB) return false;
        if (m > 0 && mem[m - 1].session == s) {
            if (mem[m - 1].n >= QWEN4_SESSION_MAX_SPAN) return false;
            mem[m - 1].tokens[mem[m - 1].n++] = items[i].token;
            continue;
        }
        for (int j = 0; j < m; j++) {
            if (mem[j].session == s) return false;
        }
        if (m >= QWEN4_SESSION_MEMBERS) return false;
        mem[m] = (qwen4_wide_member){
            .session = s, .tokens = { items[i].token, -1, -1 }, .n = 1u, .row0 = (uint32_t)i,
        };
        if (unique_items) unique_items[m] = items[i];
        m++;
    }
    *n_members_out = m;
    *has_repeats_out = count > m;
    return m >= 1;
}

static bool qwen4_worker_repeated_batch_supported(ds4_decode_item *items, int count, const ds4_engine *e) {
    qwen4_wide_member mem[QWEN4_SESSION_MEMBERS];
    ds4_decode_item uniq[QWEN4_SESSION_MEMBERS];
    int n_mem = 0;
    bool repeats = false;
    if (!qwen4_batch_group_contiguous_items(items, count, mem, uniq, &n_mem, &repeats) || !repeats)
        return false;
    if (n_mem < 2) return false;
    if (!qwen4_graph_native_session_batch_check_rows(uniq, n_mem, (uint32_t)count, e, true, false))
        return false;
    int prop1[QWEN4_SESSION_MEMBERS], prop2[QWEN4_SESSION_MEMBERS];
    for (int i = 0; i < n_mem; i++) {
        const ds4_session *s = mem[i].session;
        const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
        if ((int)mem[i].n > s->ctx_size - s->checkpoint.len || mem[i].n > g->ctx_cap - g->pos)
            return false;
        if (mem[i].n >= 2u && !qwen4_graph_has_snap(g)) return false;
        prop1[i] = mem[i].n >= 2u ? mem[i].tokens[1] : -1;
        prop2[i] = mem[i].n >= 3u ? mem[i].tokens[2] : -1;
    }
    return qwen4_native_session_batch_reserve_ex(uniq, (uint32_t)n_mem, prop1, prop2, NULL);
}

static bool qwen4_graph_native_session_batch_supported(ds4_decode_item *items, int count,
                                                       const ds4_engine *e) {
    if (e && e->tp.active && e->tp.rank > 0) {
        qwen4_wide_member mem[QWEN4_SESSION_MEMBERS];
        int n_mem = 0;
        bool repeats = false;
        if (qwen4_batch_group_contiguous_items(items, count, mem, NULL, &n_mem, &repeats) && repeats)
            return qwen4_worker_repeated_batch_supported(items, count, e);
    }
    return qwen4_graph_native_session_batch_check(items, count, e, false) &&
           qwen4_native_session_batch_reserve(items, (uint32_t)count, NULL, NULL);
}

static bool qwen4_family_batch_supported(ds4_decode_item *items, int count,
                                         const ds4_engine *e) {
    if (items[0].session)
        return qwen4_graph_native_session_batch_supported(items, count, e);
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!s || s->engine != e || s->distributed ||
            ds4_session_is_cpu(s) || !s->checkpoint_valid) {
            return false;
        }
        if (!v4_family_batch_session_ok(s, e)) return false;
    }
    return true;
}

static bool qwen4_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths) {
    qwen4_held_claim_owner(NULL, false);
    for (int i = 0; i < count; i++) {
        if (items[i].session) ds4_spec_held_drop(&items[i].session->spec_held);
    }
    if (prefill) ds4_spec_held_drop(&prefill->spec_held);
    if (prefill)
        return v4_family_batch_encode(items, count, e, prefill, prefill_prompt, prefill_rows,
                                      paths);
    paths->native_rows = true;
    g_qwen4_plain_mtp_sync.active = false;
    if (e->tp.active && e->tp.rank > 0) {
        qwen4_wide_member mem[QWEN4_SESSION_MEMBERS];
        int n_mem = 0;
        bool repeats = false;
        if (!qwen4_batch_group_contiguous_items(items, count, mem, NULL, &n_mem, &repeats)) return false;
        if (repeats) {
            for (int i = 0; i < n_mem; i++) {
                ds4_qwen4_gpu_graph *rg = &mem[i].session->qwen4_graph;
                if (mem[i].n >= 3u && !qwen4_graph_has_snap2(rg) && !qwen4_graph_ensure_snap2(rg)) return false;
                rg->snap_valid = rg->snap2_valid = rg->snap3_valid = rg->snap0_valid = false;
                rg->snap_logits_valid = false;
                rg->snap_logit_rows = 0;
                rg->snap_after_first = mem[i].n >= 2u;
                rg->snap_after_second = mem[i].n >= 3u;
            }
            const char *argmax_env = getenv("DS4_QWEN4_MTP_GPU_ARGMAX");
            const bool fast_wide = (!argmax_env || strcmp(argmax_env, "0") != 0) &&
                ds4_env_flag("DS4_QWEN4_WIDE_ZERO_READBACK", true);
            const bool ok = qwen4_graph_encode_native_session_batch_ragged(
                mem, n_mem, (uint32_t)count, e->qwen4_shared_workspace, &e->model, &e->weights, false, fast_wide);
            for (int i = 0; i < n_mem; i++) {
                ds4_session *s = mem[i].session;
                ds4_qwen4_gpu_graph *rg = &s->qwen4_graph;
                rg->snap_valid = ok && rg->snap_after_first;
                rg->snap2_valid = ok && rg->snap_after_second;
                rg->snap_after_first = false;
                rg->snap_after_second = false;
                if (ok) {
                    rg->pos += mem[i].n;
                    qwen4_drop_tp_restore_frontier(rg);
                    s->qwen4_rewound = false;
                    s->glm_mtp_have = 0;
                    s->glm_mtp_have2 = false;
                    s->glm_mtp_have3 = false;
                }
            }
            if (ok) paths->decode_logits = DS4_BATCH_LOGITS_MISSING;
            return ok;
        }
    }
    if (count > QWEN4_SESSION_EXACT_ROWS) {
        static bool said_wide;
        qwen4_rows_say(&said_wide, (uint32_t)count, "DS4_QWEN4_BATCH_WIDE16 native plain session batch");
    }
    const uint32_t vocab_rows = qwen4_tp_quant_ok(e->weights.output, 256u)
        ? qwen4_batch_vocab_rows(e->qwen4_shared_workspace, (uint32_t)count) : DS4_N_VOCAB;
    bool gpu_argmax = false;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (vocab_rows == DS4_N_VOCAB && ds4_batch_gpu_argmax_wanted(items, count, e) &&
        e->qwen4_shared_workspace && e->qwen4_shared_workspace->selected &&
        ds4_gpu_tensor_bytes(e->qwen4_shared_workspace->selected) >= (uint64_t)count * sizeof(int32_t)) {
        gpu_argmax = true;
    }
#endif
    const bool ok = qwen4_graph_encode_native_session_batch(
            items, count, e->qwen4_shared_workspace, &e->model, &e->weights, gpu_argmax);
    if (ok) {
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        if (gpu_argmax) {
            paths->decode_gpu_argmax = true;
            paths->decode_logits = DS4_BATCH_LOGITS_FAMILY;
        } else
#endif
        {
            paths->decode_logits = vocab_rows != DS4_N_VOCAB ? DS4_BATCH_LOGITS_FAMILY : DS4_BATCH_LOGITS_HOST;
        }
    }
    return ok;
}

static bool qwen4_batch_mtp_sync(const qwen4_wide_member *mem, int count, const uint32_t *pos0,
                                 const uint32_t *committed, ds4_qwen4_gpu_graph *arena,
                                 const ds4_model *m, const ds4_weights *w, bool drafting, bool fast_wide) {
    uint32_t prior[QWEN4_SESSION_MEMBERS];
    for (int i = 0; i < count; i++) {
        const ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
        prior[i] = qwen4_graph_mtp_prefix_for(g, pos0[i], mem[i].tokens[0]);
    }
    const bool alone = arena && arena->tp_world >= 2u;
    if (alone) qwen4_graph_tp_world_alone(arena, true);
    bool try_batched = ds4_env_flag("DS4_QWEN4_BATCH_MTP_SYNC_WAVE", fast_wide) &&
        qwen4_batch_mtp_sync_fused_on() && count > 0 && count <= QWEN4_SESSION_MEMBERS &&
        arena && arena->hc_u && arena->hc_u != arena->R && !ds4_gpu_tensor_is_stream_bf16(arena->R);
    ds4_qwen4_gpu_graph *p1_targets[QWEN4_SESSION_MEMBERS], *p2_targets[QWEN4_SESSION_MEMBERS],
                        *p3_targets[QWEN4_SESSION_MEMBERS];
    int p1_tokens[QWEN4_SESSION_MEMBERS], p2_tokens[QWEN4_SESSION_MEMBERS], p3_tokens[QWEN4_SESSION_MEMBERS];
    uint32_t p1_pos[QWEN4_SESSION_MEMBERS], p2_pos[QWEN4_SESSION_MEMBERS], p2_row0[QWEN4_SESSION_MEMBERS];
    uint32_t p3_pos[QWEN4_SESSION_MEMBERS], p3_row0[QWEN4_SESSION_MEMBERS];
    uint32_t P1 = 0, P2 = 0, P3 = 0;
    for (int i = 0; try_batched && i < count; i++) {
        for (int j = 0; j < i; j++) {
            if (mem[j].session == mem[i].session) { try_batched = false; break; }
        }
        if (!try_batched) break;
        ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
        if (prior[i] < pos0[i]) {
            if (pos0[i] - prior[i] != 1u || !g->mtp_prime_last_valid || g->mtp_prime_last_pos != prior[i] ||
                !g->mtp_prime_last_R) {
                try_batched = false;
                break;
            }
            p1_targets[P1] = g;
            p1_tokens[P1] = mem[i].tokens[0];
            p1_pos[P1] = prior[i];
            P1++;
        }
        if (!drafting && committed[i] >= 2u) {
            p2_targets[P2] = g;
            p2_tokens[P2] = mem[i].tokens[1];
            p2_pos[P2] = pos0[i];
            p2_row0[P2] = mem[i].row0;
            P2++;
        }
        if (!drafting && committed[i] >= 3u) {
            p3_targets[P3] = g;
            p3_tokens[P3] = mem[i].tokens[2];
            p3_pos[P3] = pos0[i] + 1u;
            p3_row0[P3] = mem[i].row0 + 1u;
            P3++;
        }
    }
    if (try_batched && P1 > 0u && !qwen4_batch_mtp_prime_wave_can(arena, w, p1_targets, p1_tokens, p1_pos, P1))
        try_batched = false;
    if (try_batched && P2 > 0u && !qwen4_batch_mtp_prime_wave_can(arena, w, p2_targets, p2_tokens, p2_pos, P2))
        try_batched = false;
    if (try_batched && P3 > 0u && !qwen4_batch_mtp_prime_wave_can(arena, w, p3_targets, p3_tokens, p3_pos, P3))
        try_batched = false;
    if (try_batched) {
        if (drafting && P1 == 0u) {
            if (alone) qwen4_graph_tp_world_alone(arena, false);
            for (int i = 0; i < count; i++) {
                ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
                g->mtp_last_rows = 0;
                g->mtp_pos = pos0[i];
                g->mtp_prime_last_valid = false;
            }
            return true;
        }
        const uint64_t row_bytes = qwen4_mtp_frontier_bytes();
        bool ok = glm_graph_begin_commands_if_needed();
        if (ok && P1 > 0u) {
            for (uint32_t k = 0; ok && k < P1; k++) {
                ok = ds4_gpu_tensor_copy(arena->hc_u, (uint64_t)k * row_bytes,
                                         p1_targets[k]->mtp_prime_last_R, 0, row_bytes) != 0;
            }
            if (ok) ok = qwen4_batch_mtp_prime_wave(arena, m, w, p1_targets, p1_tokens, p1_pos, P1);
        }
        if (ok && P2 > 0u) {
            for (uint32_t k = 0; ok && k < P2; k++) {
                ok = ds4_gpu_tensor_copy(arena->hc_u, (uint64_t)k * row_bytes,
                                         arena->R, (uint64_t)p2_row0[k] * row_bytes, row_bytes) != 0;
            }
            if (ok) ok = qwen4_batch_mtp_prime_wave(arena, m, w, p2_targets, p2_tokens, p2_pos, P2);
        }
        if (ok && P3 > 0u) {
            for (uint32_t k = 0; ok && k < P3; k++) {
                ok = ds4_gpu_tensor_copy(arena->hc_u, (uint64_t)k * row_bytes,
                                         arena->R, (uint64_t)p3_row0[k] * row_bytes, row_bytes) != 0;
            }
            if (ok) ok = qwen4_batch_mtp_prime_wave(arena, m, w, p3_targets, p3_tokens, p3_pos, P3);
        }
        for (int i = 0; ok && !drafting && i < count; i++) {
            ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
            ok = qwen4_graph_mtp_save_frontier(g, arena->R, mem[i].row0 + committed[i] - 1u,
                                               pos0[i] + committed[i] - 1u);
        }
        if (alone) qwen4_graph_tp_world_alone(arena, false);
        if (!drafting && !ds4_gpu_wait_committed()) ok = false;
        if (ok) {
            for (int i = 0; i < count; i++) {
                ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
                g->mtp_last_rows = 0;
                if (prior[i] < pos0[i]) g->mtp_prime_rows++;
                if (drafting) {
                    g->mtp_pos = pos0[i];
                    g->mtp_prime_last_valid = false;
                } else {
                    g->mtp_pos = pos0[i] + committed[i] - 1u;
                    g->mtp_prime_rows += committed[i] - 1u;
                }
            }
            return true;
        }
        for (int i = 0; i < count; i++) {
            ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
            g->mtp_pos = prior[i];
            g->mtp_prime_last_valid = false;
        }
        return false;
    }
    if (alone) qwen4_graph_tp_world_alone(arena, false);

    bool ok = true;
    for (int i = 0; ok && i < count; i++) {
        ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
        const bool g_alone = g->tp_world >= 2u;
        if (g_alone) qwen4_graph_tp_world_alone(g, true);
        const uint32_t p = pos0[i], n = committed[i];
        g->mtp_pos = prior[i];
        g->mtp_last_rows = 0;
        const bool pending = qwen4_graph_mtp_has_frontier(g, p);
        ok = qwen4_graph_mtp_sync_frontier(g, m, w, p, mem[i].tokens);
        g->mtp_prime_last_valid = false;
        if (ok && !drafting) {
            if (n >= 2u) {
                if (pending && !ds4_gpu_wait_committed()) ok = false;
                if (ok) ok = qwen4_graph_mtp_prime_rows(g, m, w, arena->R, mem[i].row0,
                                                        mem[i].tokens + 1u, n - 1u, p);
            }
            if (ok) ok = qwen4_graph_mtp_save_frontier(g, arena->R, mem[i].row0 + n - 1u, p + n - 1u);
        }
        if (g_alone) qwen4_graph_tp_world_alone(g, false);
        if (!ok) break;
    }
    if (!ds4_gpu_wait_committed()) ok = false;
    if (!ok) {
        for (int i = 0; i < count; i++) {
            ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
            g->mtp_pos = prior[i];
            g->mtp_prime_last_valid = false;
        }
    }
    return ok;
}

static bool qwen4_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_batch_paths *paths) {
    if (!paths->native_rows) return v4_family_batch_read_logits(items, count, e, prefill, paths);
    ds4_qwen4_gpu_graph *g = e->qwen4_shared_workspace;
    if (paths->decode_logits == DS4_BATCH_LOGITS_MISSING && !prefill)
        return qwen4_batch_ngram_gpu_ok(g);
    bool ok = true;
#ifdef DS4_HAS_DEEPSEEK41_GPU
    if (ok && prefill)
        ok = ds4_gpu_tensor_read(prefill->ds41_graph.logits, 0, prefill->logits,
                                  (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
#endif
    const qwen4_plain_mtp_sync_state mtp_sync = g_qwen4_plain_mtp_sync;
    g_qwen4_plain_mtp_sync.active = false;
    bool in_cb_mtp = mtp_sync.active && mtp_sync.arena == g && mtp_sync.count == count;
    for (int i = 0; in_cb_mtp && i < count; i++) {
        if (mtp_sync.sessions[i] != items[i].session) in_cb_mtp = false;
    }
    if (ok) ok = qwen4_batch_ngram_gpu_ok(g);
    const uint32_t vocab_rows = qwen4_tp_quant_ok(e->weights.output, 256u)
        ? qwen4_batch_vocab_rows(g, (uint32_t)count) : DS4_N_VOCAB;
    const uint32_t vocab_first = vocab_rows != DS4_N_VOCAB ? g->tp_vocab_v0 : 0u;
    const uint64_t row_bytes = (uint64_t)vocab_rows * sizeof(float);
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    int32_t argmax_ids[QWEN4_SESSION_MEMBERS];
    const bool use_gpu_argmax = paths->decode_gpu_argmax && vocab_rows == DS4_N_VOCAB &&
        count > 0 && count <= QWEN4_SESSION_MEMBERS && g && g->selected;
    if (ok && use_gpu_argmax) {
        ok = ds4_gpu_tensor_read(g->selected, 0, argmax_ids, (uint64_t)count * sizeof(int32_t)) != 0;
    }
#endif
    for (int i = 0; ok && i < count; i++) {
        ds4_session *s = items[i].session;
        bool published_argmax = false;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        if (use_gpu_argmax) {
            published_argmax = ds4_session_publish_batch_argmax(s, argmax_ids[i]);
        }
#endif
        if (!published_argmax) {
            ok = ds4_gpu_tensor_read(g->batch_logits, (uint64_t)i * row_bytes,
                                     s->logits + vocab_first, row_bytes) != 0;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
            if (ok && use_gpu_argmax) ds4_session_publish_batch_host_logits(s);
#endif
        }
        if (ok) {
            s->qwen4_graph.pos++;
            if (in_cb_mtp || !e->glm_mtp || !qwen4_session_wide_requested())
                qwen4_drop_tp_restore_frontier(&s->qwen4_graph);
            s->qwen4_rewound = false;
            s->glm_mtp_have = 0;
            s->glm_mtp_have2 = false;
            s->glm_mtp_have3 = false;
        }
        if (ok && !published_argmax && vocab_rows != DS4_N_VOCAB) {
            char err[128];
            ds4_session_discard_deferred_logits(s);
            s->logits_behind = false;
            ok = ds4_session_tp_vocab_exchange(s, err, sizeof(err));
            if (!ok) fprintf(stderr, "ds4: %s\n", err);
        }
    }
    if (in_cb_mtp) {
        for (int i = 0; i < count; i++) {
            if (!mtp_sync.qual[i]) continue;
            ds4_qwen4_gpu_graph *sg = &items[i].session->qwen4_graph;
            if (ok) {
                sg->mtp_pos = mtp_sync.pos0[i];
                sg->mtp_last_rows = 0;
                sg->mtp_prime_last_pos = mtp_sync.pos0[i];
                sg->mtp_prime_last_token = -1;
                sg->mtp_prime_last_valid = true;
                if (mtp_sync.primed[i]) sg->mtp_prime_rows++;
            } else {
                sg->mtp_prime_last_valid = false;
            }
        }
    } else if (ok && e->glm_mtp && qwen4_session_wide_requested()) {
        qwen4_wide_member mem[QWEN4_SESSION_MEMBERS];
        uint32_t pos0[QWEN4_SESSION_MEMBERS], committed[QWEN4_SESSION_MEMBERS];
        int n = 0;
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            (void)qwen4_mtp_wide_consume_tp_restore(s, s->qwen4_graph.pos - 1u);
            qwen4_drop_tp_restore_frontier(&s->qwen4_graph);
            if (!qwen4_mtp_wide_batch_at(s, s->qwen4_graph.pos - 1u)) continue;
            if (e->tp.active) s->qwen4_graph.mtp_tp_workers_unverified = true;
            mem[n] = (qwen4_wide_member){ .session = s, .tokens = {items[i].token, -1, -1}, .n = 1u, .row0 = (uint32_t)i };
            pos0[n] = s->qwen4_graph.pos - 1u;
            committed[n++] = 1u;
        }
        if (n) ok = qwen4_batch_mtp_sync(mem, n, pos0, committed, g, &e->model, &e->weights, false, false);
    } else if (!in_cb_mtp) {
        for (int i = 0; i < count; i++)
            qwen4_drop_tp_restore_frontier(&items[i].session->qwen4_graph);
    }
    return ok;
}
#endif
#endif
#ifdef DS4_HAS_QWEN4_METAL
static float qwen4_ema(float avg, float sample, uint32_t n_prior) {
    return avg + (sample - avg) / (n_prior < 15u ? (float)(n_prior + 1u) : 16.0f);
}

static bool qwen4_batch_spec_next(const ds4_engine *e) {
    const uint32_t cycle = e->qwen4_batch_cycles;
    const float p = e->qwen4_batch_p, cp = e->qwen4_batch_ms[0], cs = e->qwen4_batch_ms[1];
    if (cp <= 0.0f || cs <= 0.0f) return cycle % 32u < 8u;
    return (1.0f + p) * cp > cs ? cycle % 128u >= 2u : cycle % 32u < 2u;
}

static bool qwen4_wide_depth2_wanted(const ds4_engine *e, const ds4_qwen4_gpu_graph *arena,
                                     int count, int stride, bool gpu_argmax) {
    if (!e || !arena || count <= 0 || stride < 3 || !gpu_argmax || !qwen4_mtp_embed_gpu_ok(&e->weights))
        return false;
    if (!qwen4_batch_arena_fits_rows(arena, 3u * (uint32_t)count, true)) return false;
    const char *env = getenv("DS4_QWEN4_WIDE_DEPTH");
    if (env && env[0]) {
        if (strcmp(env, "1") == 0) return false;
        if (strcmp(env, "2") == 0 || strcmp(env, "3") == 0) return true;
    }
    if (e->qwen4_batch_spec_cycles < 8u) return false;
    const float min_p = e->tp.active ? 0.80f : (3u * (uint32_t)count > 32u ? 0.78f : 0.72f);
    return e->qwen4_batch_p >= min_p;
}

static bool qwen4_batch_spec_sampled_enabled(void) {
    const char *v = getenv("DS4_BATCH_SPEC_SAMPLED");
    return !v || strcmp(v, "0") != 0;
}

static bool qwen4_batch_verify_member_token(ds4_session *s, const float *logits, int draft,
                                            const ds4_spec_sampling *sp, const ds4_decode_mask *mask,
                                            bool *accept_out, int *replacement_out,
                                            char *err, size_t errlen) {
    const uint32_t V = DS4_N_VOCAB;
    *accept_out = false;
    *replacement_out = -1;
    if (!s || !logits || V == 0u || draft < 0 || (uint32_t)draft >= V) {
        if (err && errlen) snprintf(err, errlen, "metal speculative batch: invalid draft token");
        return false;
    }
    const bool blocked = mask && ds4_spec_greedy_stop(s, mask, draft);
    if (sp && sp->rng && sp->temperature > 0.0f) {
        if (blocked) return true;
        if (!s->sample_probs) s->sample_probs = xmalloc((size_t)V * sizeof(s->sample_probs[0]));
        if (!sample_build_probabilities(logits, V, sp->temperature, sp->top_k, sp->top_p,
                                        sp->min_p, s->sample_probs)) {
            if (err && errlen) snprintf(err, errlen, "metal speculative batch: target distribution failed");
            return false;
        }
        const bool accept = speculative_point_accept(s->sample_probs[draft], 1.0f, sp->rng);
        *accept_out = accept;
        if (!accept) {
            const int replacement = speculative_point_replacement(s, draft, sp->rng);
            if (replacement < 0) {
                if (err && errlen) snprintf(err, errlen, "metal speculative batch: replacement sampling failed");
                return false;
            }
            *replacement_out = replacement;
        }
        return true;
    }
    *accept_out = !blocked && (sample_argmax(logits, V) == draft || qwen4_spec_force_accept());
    return true;
}

static void qwen4_batch_proposals(const ds4_decode_item *item, const ds4_decode_mask *mask, int stride,
                                  bool allow_depth2, int *p1_out, int *p2_out) {
    *p1_out = -1;
    *p2_out = -1;
    const ds4_session *s = item->session;
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (!s->glm_mtp_have || s->glm_mtp_parent != item->token ||
        s->ctx_size - s->checkpoint.len < 2 || g->ctx_cap - g->pos < 2u ||
        !g->snap_ple_hist || !g->mtp_R) return;
    if (mask && ds4_spec_greedy_stop(s, mask, item->token)) return;
    int d1 = -1, d2 = -1;
    if (s->glm_mtp_draft != QWEN4_DRAFT_ON_GPU) {
        d1 = s->glm_mtp_draft;
        if (allow_depth2 && stride >= 3 && s->glm_mtp_have2 && s->glm_mtp_draft2 >= 0 &&
            s->ctx_size - s->checkpoint.len >= 3 && g->ctx_cap - g->pos >= 3u) {
            d2 = s->glm_mtp_draft2;
        }
    } else {
        int32_t words[QWEN4_ROUND_ROWS];
        if (qwen4_round_read_drafts(s, words)) {
            d1 = words[1];
            if (allow_depth2 && stride >= 3 && s->glm_mtp_have2 && words[2] >= 0 &&
                s->ctx_size - s->checkpoint.len >= 3 && g->ctx_cap - g->pos >= 3u) {
                d2 = words[2];
            }
        }
    }
    if (d1 < 0 || d1 >= (int)DS4_N_VOCAB) return;
    *p1_out = d1;
    if (d2 >= 0 && d2 < (int)DS4_N_VOCAB && !(mask && ds4_spec_greedy_stop(s, mask, d1)))
        *p2_out = d2;
}

static bool qwen4_batch_snap0_save_logits(ds4_session *s, uint64_t row_bytes) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    ds4_gpu_tensor *dst = g->snap0_logits ? g->snap0_logits : g->snap_logits;
    const uint64_t off = g->snap0_logits ? 0u : QWEN4_PACKED_START_LOGIT_ROW * row_bytes;
    if (!s->qwen4_device_logits_valid) return ds4_gpu_tensor_write(dst, off, s->logits, row_bytes) != 0;
    const uint32_t row = s->qwen4_device_logits_row;
    const ds4_qwen4_gpu_graph *arena = s->engine ? s->engine->qwen4_shared_workspace : NULL;
    if (qwen4_session_has_live_wide_logits(g, arena)) {
        const uint64_t src = (uint64_t)row * row_bytes;
        if (ds4_gpu_tensor_bytes(arena->batch_logits) < src + row_bytes) return false;
        return ds4_gpu_tensor_copy(dst, off, arena->batch_logits, src, row_bytes) != 0;
    }
    if (!g->snap_logits_valid || row >= g->snap_logit_rows) return false;
    const uint64_t src = (uint64_t)row * row_bytes;
    return (dst == g->snap_logits && off == src) ||
           ds4_gpu_tensor_copy(dst, off, g->snap_logits, src, row_bytes) != 0;
}

static bool qwen4_wide_predraft_missing(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                        ds4_engine *e, bool want_depth2, bool gpu_argmax,
                                        const ds4_draft_head *gathered, ds4_gpu_tensor *q4_head,
                                        int *proposals, int *proposals2, int stride) {
    ds4_qwen4_gpu_graph *arena = e->qwen4_shared_workspace;
    qwen4_wide_member pmem[QWEN4_SESSION_MEMBERS];
    uint32_t pidx0[QWEN4_SESSION_MEMBERS], pcommitted[QWEN4_SESSION_MEMBERS];
    int pparents[QWEN4_SESSION_MEMBERS], pd1[QWEN4_SESSION_MEMBERS], pd2[QWEN4_SESSION_MEMBERS];
    int map_idx[QWEN4_SESSION_MEMBERS];
    int M = 0;
    for (int i = 0; i < count; i++) {
        if (proposals[i] >= 0) continue;
        ds4_session *s = items[i].session;
        ds4_qwen4_gpu_graph *sg = &s->qwen4_graph;
        if (s->ctx_size - s->checkpoint.len < 2 || sg->ctx_cap - sg->pos < 2u ||
            !sg->snap_ple_hist || !sg->mtp_R || !sg->mtp_prime_last_R ||
            !qwen4_graph_mtp_has_frontier(sg, sg->pos) ||
            (masks && ds4_spec_greedy_stop(s, &masks[i], items[i].token)))
            continue;
        pmem[M] = (qwen4_wide_member){
            .session = s, .tokens = { items[i].token, -1, -1 }, .n = 1u, .row0 = (uint32_t)M,
        };
        pidx0[M] = sg->pos - 1u;
        pcommitted[M] = 1u;
        pparents[M] = items[i].token;
        pd1[M] = pd2[M] = -1;
        map_idx[M] = i;
        M++;
    }
    if (M == 0) return true;
    bool d2_ok = want_depth2;
    for (int k = 0; d2_ok && k < M; k++) {
        const ds4_session *s = pmem[k].session;
        if (s->ctx_size - s->checkpoint.len < 3 || s->qwen4_graph.ctx_cap - s->qwen4_graph.pos < 3u)
            d2_ok = false;
    }
    const uint64_t fbytes = qwen4_mtp_frontier_bytes();
    if (!glm_graph_begin_commands_if_needed()) return false;
    for (int k = 0; k < M; k++) {
        if (!ds4_gpu_tensor_copy(arena->R, (uint64_t)k * fbytes,
                                 pmem[k].session->qwen4_graph.mtp_prime_last_R, 0, fbytes)) {
            (void)ds4_gpu_end_commands();
            return false;
        }
    }
    if (!qwen4_batch_mtp_drafts(pmem, M, pcommitted, pparents, pidx0, arena, &e->model, &e->weights,
                                pd1, d2_ok ? pd2 : NULL, false, gpu_argmax, gpu_argmax, gathered, q4_head)) {
        (void)ds4_gpu_end_commands();
        return false;
    }
    for (int k = 0; k < M; k++) {
        const int i = map_idx[k];
        ds4_session *s = items[i].session;
        s->qwen4_graph.mtp_prime_last_token = items[i].token;
        s->glm_mtp_parent = items[i].token;
        s->glm_mtp_draft = pd1[k];
        s->glm_mtp_have = 1;
        s->glm_mtp_draft2 = d2_ok ? pd2[k] : -1;
        s->glm_mtp_have2 = d2_ok && pd2[k] >= 0;
        qwen4_batch_proposals(&items[i], masks ? &masks[i] : NULL, stride, want_depth2,
                              &proposals[i], &proposals2[i]);
    }
    return true;
}

static int qwen4_batch_spec_refuse_undo(ds4_decode_item *items, int count,
                                        const bool *saved_pending, const bool *saved_workers,
                                        const uint32_t *saved_mtp_pos) {
    for (int i = 0; i < count; i++) {
        ds4_qwen4_gpu_graph *g = &items[i].session->qwen4_graph;
        if (g->mtp_pos == saved_mtp_pos[i]) {
            g->mtp_tp_restore_pending = saved_pending[i];
            g->mtp_tp_workers_unverified = saved_workers[i];
        }
    }
    return DS4_BATCH_ROWS_REFUSED;
}

static int qwen4_family_batch_spec_impl(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                        ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                        bool is_spec_wide, char *err, size_t errlen) {
    qwen4_held_claim_owner(NULL, false);
    for (int i = 0; i < count; i++) {
        if (items[i].session) ds4_spec_held_drop(&items[i].session->spec_held);
    }
    if (!(count >= 2 && count <= QWEN4_SESSION_MEMBERS && stride >= 2 && e->glm_mtp &&
          (!e->tp.active || (is_spec_wide && e->tp.rank == 0)) &&
          e->backend == DS4_BACKEND_METAL &&
          qwen4_graph_native_session_batch_check(items, count, e, true)))
        return DS4_BATCH_ROWS_REFUSED;
    bool any_sampled = false;
    for (int i = 0; i < count; i++) {
        if (items[i].session->block_limit != NULL) return DS4_BATCH_ROWS_REFUSED;
        const ds4_spec_sampling *sp = items[i].session->spec_sampling;
        if (sp && sp->rng && sp->temperature > 0.0f) {
            if (e->tp.active || !qwen4_batch_spec_sampled_enabled() || !e->dspark_exact_sampling) {
                ds4_session_batch_refused("qwen3.8: sampled speculative batch disabled");
                return DS4_BATCH_ROWS_REFUSED;
            }
            any_sampled = true;
        }
    }
    const bool new_width = is_spec_wide || (uint32_t)count * 2u > QWEN4_SESSION_EXACT_ROWS;
    bool saved_pending[QWEN4_SESSION_MEMBERS] = {false};
    bool saved_workers[QWEN4_SESSION_MEMBERS] = {false};
    uint32_t saved_mtp_pos[QWEN4_SESSION_MEMBERS] = {0};
    for (int i = 0; i < count; i++) {
        const ds4_qwen4_gpu_graph *g = &items[i].session->qwen4_graph;
        saved_pending[i] = g->mtp_tp_restore_pending;
        saved_workers[i] = g->mtp_tp_workers_unverified;
        saved_mtp_pos[i] = g->mtp_pos;
        if (new_width || e->tp.active)
            (void)qwen4_mtp_wide_consume_tp_restore(items[i].session, g->pos);
    }
    const bool sync_predictor = qwen4_mtp_wide_batch(items[0].session);
    if ((new_width || e->tp.active) && !sync_predictor) {
        ds4_session_batch_refused("qwen3.8: wide packed speculation requires DS4_QWEN4_MTP_PRIME");
        return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
    }
    if (sync_predictor) {
        for (int i = 0; i < count; i++) {
            const ds4_qwen4_gpu_graph *g = &items[i].session->qwen4_graph;
            if (g->mtp_pos < g->pos && !qwen4_graph_mtp_has_frontier(g, g->pos)) {
                ds4_session_batch_refused("qwen3.8: session has no contiguous predictor prefix");
                return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
            }
        }
    }
    for (int i = 0; i < count; i++) {
        if (sync_predictor != qwen4_mtp_wide_batch(items[i].session)) {
            ds4_session_batch_refused("qwen3.8: batch members disagree on predictor sync");
            return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
        }
        if (e->tp.active && items[i].session->tp_session_id == 0)
            return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
    }
    if (!ds4_gpu_wait_committed()) {
        for (int i = 0; i < count; i++) ds4_session_invalidate(items[i].session);
        if (err && errlen) snprintf(err, errlen, "metal speculative batch: pending GPU work failed");
        return 1;
    }

    ds4_qwen4_gpu_graph *arena = e->qwen4_shared_workspace;
    const char *argmax_env = new_width ? getenv("DS4_QWEN4_MTP_GPU_ARGMAX") : NULL;
    const bool gpu_argmax = !argmax_env || strcmp(argmax_env, "0") != 0;
    const bool draft_head = new_width && gpu_argmax && getenv("DS4_QWEN4_NO_BATCH_DRAFT") == NULL;
    const ds4_draft_head *gathered = draft_head ? qwen4_mtp_draft_head(e) : NULL;
    ds4_gpu_tensor *q4_head = draft_head && !gathered ? qwen4_mtp_draft_head_q4(e) : NULL;
    if (e->qwen4_batch_width != (uint32_t)count) {
        e->qwen4_batch_width = (uint32_t)count;
        e->qwen4_batch_cycles = e->qwen4_batch_spec_cycles = 0;
        e->qwen4_batch_p = e->qwen4_batch_ms[0] = e->qwen4_batch_ms[1] = 0;
    }
    const bool allow_depth2 = is_spec_wide && !any_sampled &&
        qwen4_wide_depth2_wanted(e, arena, count, stride, gpu_argmax);

    int proposals[QWEN4_SESSION_MEMBERS], proposals2[QWEN4_SESSION_MEMBERS];
    bool start_snapshot[QWEN4_SESSION_MEMBERS];
    for (int i = 0; i < count; i++) {
        qwen4_batch_proposals(&items[i], masks ? &masks[i] : NULL, stride, allow_depth2,
                              &proposals[i], &proposals2[i]);
        start_snapshot[i] = proposals[i] >= 0 && qwen4_cycle_start_snapshot(items[i].session);
    }

    int reserve_p1[QWEN4_SESSION_MEMBERS], reserve_p2[QWEN4_SESSION_MEMBERS];
    for (int i = 0; i < count; i++) {
        const bool may_predraft = is_spec_wide && sync_predictor && proposals[i] < 0 &&
            getenv("DS4_QWEN4_NO_BATCH_DRAFT") == NULL &&
            items[i].session->ctx_size - items[i].session->checkpoint.len >= 2 &&
            items[i].session->qwen4_graph.ctx_cap - items[i].session->qwen4_graph.pos >= 2u;
        reserve_p1[i] = may_predraft ? 0 : proposals[i];
        reserve_p2[i] = allow_depth2 && (proposals2[i] >= 0 || may_predraft) ? 0 : -1;
    }
    if (!qwen4_native_session_batch_reserve_ex(items, (uint32_t)count, reserve_p1, reserve_p2, start_snapshot))
        return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);

    if (is_spec_wide && sync_predictor && getenv("DS4_QWEN4_NO_BATCH_DRAFT") == NULL) {
        bool missing_any = false;
        for (int i = 0; i < count; i++) {
            if (proposals[i] < 0) { missing_any = true; break; }
        }
        if (missing_any && (is_spec_wide || e->tp.active || qwen4_batch_spec_next(e))) {
            if (!qwen4_wide_predraft_missing(items, masks, count, e, allow_depth2, gpu_argmax,
                                             gathered, q4_head, proposals, proposals2, stride)) {
                for (int i = 0; i < count; i++) ds4_session_invalidate(items[i].session);
                if (err && errlen) snprintf(err, errlen, "metal speculative batch: initial predictor draft failed");
                return 1;
            }
            for (int i = 0; i < count; i++)
                start_snapshot[i] = proposals[i] >= 0 && qwen4_cycle_start_snapshot(items[i].session);
        }
    }

    uint32_t preview_rows = 0;
    for (int i = 0; i < count; i++)
        preview_rows += 1u + (proposals[i] >= 0 ? 1u + (proposals2[i] >= 0 ? 1u : 0u) : 0u);
    if (preview_rows > QWEN4_SESSION_ROWS || !qwen4_batch_arena_fits_rows(arena, preview_rows, true)) {
        for (int i = 0; i < count; i++) proposals2[i] = -1;
        preview_rows = 0;
        for (int i = 0; i < count; i++) preview_rows += 1u + (proposals[i] >= 0 ? 1u : 0u);
    }
    if (!qwen4_graph_native_session_batch_check_rows(items, count, preview_rows, e, true, true))
        return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
    if (e->tp.active && preview_rows <= (uint32_t)count)
        return qwen4_batch_spec_refuse_undo(items, count, saved_pending, saved_workers, saved_mtp_pos);
    if (e->tp.active) {
        for (int i = 0; i < count; i++)
            items[i].session->qwen4_graph.mtp_tp_workers_unverified = true;
    }

    const ds4_model *m = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t V = DS4_N_VOCAB;
    const double t0 = now_sec();
    const uint64_t row_bytes = (uint64_t)V * sizeof(float);
    const bool zero_host_logits = is_spec_wide && !any_sampled && gpu_argmax &&
        ds4_env_flag("DS4_QWEN4_WIDE_ZERO_READBACK", true);

    qwen4_wide_member mem[QWEN4_SESSION_MEMBERS];
    uint32_t pos0[QWEN4_SESSION_MEMBERS], committed[QWEN4_SESSION_MEMBERS];
    int parents[QWEN4_SESSION_MEMBERS], drafts[QWEN4_SESSION_MEMBERS], drafts2[QWEN4_SESSION_MEMBERS];
    int replacements[QWEN4_SESSION_MEMBERS];
    uint32_t N = 0, n_draft = 0, n_acc = 0;
    for (int i = 0; i < count; i++) {
        replacements[i] = -1;
        drafts[i] = drafts2[i] = -1;
        ds4_session *s = items[i].session;
        mem[i].session = s;
        mem[i].tokens[0] = items[i].token;
        mem[i].tokens[1] = -1;
        mem[i].tokens[2] = -1;
        mem[i].n = 1u;
        mem[i].row0 = N;
        pos0[i] = s->qwen4_graph.pos;
        if (proposals[i] >= 0) {
            mem[i].tokens[1] = proposals[i];
            mem[i].n = 2u;
            if (proposals2[i] >= 0 && qwen4_graph_has_snap2(&s->qwen4_graph)) {
                mem[i].tokens[2] = proposals2[i];
                mem[i].n = 3u;
            }
        }
        N += mem[i].n;
    }

    if (e->tp.active) {
        ds4_tp_batch_item wire[QWEN4_SESSION_ROWS];
        uint32_t widx = 0;
        for (int i = 0; i < count; i++) {
            for (uint32_t t = 0; t < mem[i].n; t++) {
                wire[widx++] = (ds4_tp_batch_item){
                    .session_id = mem[i].session->tp_session_id,
                    .token = mem[i].tokens[t],
                };
            }
        }
        if (!ds4_tp_send_eval_batch(e->tp.ctx, wire, N)) {
            if (err && errlen) snprintf(err, errlen, "tp: worker wide verify batch send failed");
            return 1;
        }
    }

#if defined(__APPLE__)
    const bool session_batch_mode = e->tp.active &&
        !ds4_tp_batch_coherent_gates_wanted(NULL, (int)N, e, NULL,
                                            ds4_tp_batch_rows_descriptor(NULL, (int)N, e));
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(1);
#endif
    const bool began = ds4_gpu_begin_commands() != 0;
    bool ok = began;
    for (int i = 0; ok && i < count; i++) {
        ds4_session *s = items[i].session;
        ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
        s->spec_next_held = false;
        g->snap_valid = g->snap2_valid = g->snap3_valid = g->snap0_valid = false;
        g->snap0_logits_gpu = false;
        g->snap_after_first = mem[i].n >= 2u;
        g->snap_after_second = mem[i].n >= 3u;
        if (mem[i].n >= 2u && start_snapshot[i]) {
            ok = qwen4_batch_snap0_save_logits(s, row_bytes) && qwen4_graph_state_save0_stream(g);
            g->snap0_valid = g->snap0_logits_gpu = ok;
        }
        if (ok && sync_predictor) ok = qwen4_graph_mtp_save_rewind_start(g);
        else memset(g->mtp_rewind_pos, 0, sizeof(g->mtp_rewind_pos));
        s->glm_mtp_have = 0;
        s->glm_mtp_have2 = false;
        s->glm_mtp_have3 = false;
    }
    if (ok && new_width) {
        static bool said_wide;
        if (!said_wide) {
            fprintf(stderr, "ds4: Qwen3.8 WIDE48 native speculative batch "
                            "(first at %d sessions, %u rows%s)\n",
                    count, N, e->tp.active ? ", tensor-parallel" : "");
            said_wide = true;
        }
    }
    if (ok) ok = qwen4_graph_encode_native_session_batch_ragged(
                     mem, count, N, arena, m, w, true, zero_host_logits);
    for (int i = 0; ok && sync_predictor && i < count; i++)
        ok = qwen4_graph_mtp_save_rewind_rows(&items[i].session->qwen4_graph, pos0[i],
                                               arena->R, mem[i].row0, mem[i].n);
    if (!zero_host_logits) {
        for (int i = 0; ok && i < count; i++) {
            if (mem[i].n < 2u) continue;
            ds4_qwen4_gpu_graph *g = &mem[i].session->qwen4_graph;
            const uint32_t copy_rows = mem[i].n <= g->snap_logit_cap ? mem[i].n : g->snap_logit_cap;
            if (copy_rows >= 2u) {
                ok = ds4_gpu_tensor_copy(g->snap_logits, 0, arena->batch_logits,
                                         (uint64_t)mem[i].row0 * row_bytes,
                                         (uint64_t)copy_rows * row_bytes) != 0;
            }
        }
    }
    if (began && !ds4_gpu_end_commands()) ok = false;
#if defined(__APPLE__)
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(0);
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
    if (e->tp.active && ds4_gpu_tp_failed()) {
        ds4_tp_mark_failed(e->tp.ctx);
        if (ok && err && errlen) snprintf(err, errlen, "tp: wide batch gate transport failed");
        ok = false;
    }
#endif
    if (ok && e->tp.active) {
        ok = ds4_tp_leader_wait_command_ack(e->tp.ctx, 0, "qwen4 wide verify", err, errlen);
    }
    if (ok && !qwen4_batch_ngram_gpu_ok(arena)) ok = false;
    for (int i = 0; i < count; i++) {
        ds4_qwen4_gpu_graph *g = &items[i].session->qwen4_graph;
        g->snap_valid = ok && g->snap_after_first;
        g->snap2_valid = ok && g->snap_after_second;
        g->snap_after_first = false;
        g->snap_after_second = false;
        if (zero_host_logits) {
            g->snap_logits_valid = false;
            g->snap_logit_rows = ok ? (QWEN4_WIDE_BATCH_LOGIT_TAG | mem[i].row0) : 0u;
            g->wide_logit_arena = ok ? arena : NULL;
            g->wide_logits_epoch = ok ? arena->wide_logits_epoch : 0u;
            g->wide_logit_span = ok ? mem[i].n : 0u;
            if (ok && arena->wide_logit_owner_count < DS4_SESSION_BATCH_ROWS)
                arena->wide_logit_owners[arena->wide_logit_owner_count++] = items[i].session;
        } else {
            g->wide_logit_arena = NULL;
            g->wide_logit_span = 0u;
            const uint32_t copy_rows = mem[i].n <= g->snap_logit_cap ? mem[i].n : g->snap_logit_cap;
            g->snap_logits_valid = g->snap_valid && copy_rows >= 2u;
            g->snap_logit_rows = g->snap_logits_valid ? copy_rows : 0u;
        }
        if (!ok) g->snap0_valid = false;
    }
    if (!ok) {
        for (int i = 0; i < count; i++) ds4_session_invalidate(items[i].session);
        if (err && errlen && !err[0]) snprintf(err, errlen, "metal speculative batch failed");
        return 1;
    }

    if (zero_host_logits) {
        int32_t winners[QWEN4_SESSION_ROWS];
        if (!ds4_gpu_tensor_read(arena->selected, 0, winners, (uint64_t)N * sizeof(int32_t))) {
            for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
            if (err && errlen) snprintf(err, errlen, "metal speculative batch: GPU argmax read failed");
            return 1;
        }
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
            const ds4_decode_mask *mask = masks ? &masks[i] : NULL;
            token_vec_push(&s->checkpoint, mem[i].tokens[0]);
            committed[i] = 1u;
            if (mem[i].n >= 2u) {
                s->qwen4_spec_cycles++;
                if (mem[i].n >= 3u) s->qwen4_depth3_cycles++;
                else s->qwen4_depth2_cycles++;
                for (uint32_t d = 1u; d < mem[i].n; d++) {
                    const int draft = mem[i].tokens[d];
                    const int32_t win = winners[mem[i].row0 + d - 1u];
                    const bool blocked = mask && ds4_spec_greedy_stop(s, mask, draft);
                    const bool accept = !blocked && (win == draft || qwen4_spec_force_accept());
                    if (d == 1u) qwen4_spec_note_first_draft(s, accept);
                    else qwen4_spec_note_second_draft(s, accept);
                    n_draft++;
                    n_acc += accept;
                    if (!accept) break;
                    token_vec_push(&s->checkpoint, draft);
                    if (d == 1u) s->qwen4_spec_accepted++;
                    committed[i] = d + 1u;
                }
                if (committed[i] == mem[i].n) {
                    g->pos = pos0[i] + mem[i].n;
                } else if (committed[i] == 1u) {
                    g->snap2_valid = false;
                    if (!g->snap_valid || !qwen4_graph_state_swap(g)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: rejection restore failed");
                        return 1;
                    }
                } else {
                    if (!g->snap2_valid || !qwen4_graph_state_swap2(g)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: second-draft rejection restore failed");
                        return 1;
                    }
                }
            } else {
                g->pos = pos0[i] + 1u;
            }
            if (e->tp.active && committed[i] < mem[i].n) {
                if (!ds4_tp_send_rewind(e->tp.ctx, s->tp_session_id, (int)(pos0[i] + committed[i]))) {
                    for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                    if (err && errlen) snprintf(err, errlen, "tp: worker rewind after wide verify failed");
                    return 1;
                }
            }
            parents[i] = winners[mem[i].row0 + committed[i] - 1u];
            if (parents[i] < 0 || (uint32_t)parents[i] >= V) {
                for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                if (err && errlen) snprintf(err, errlen, "metal speculative batch: invalid GPU argmax winner");
                return 1;
            }
            ds4_session_discard_deferred_logits(s);
            s->checkpoint_valid = true;
            s->mtp_draft_valid = false;
            s->qwen4_rewound = false;
            s->spec_window.n = 0;
            s->logits_behind = false;
            s->qwen4_device_logits_valid = true;
            s->qwen4_device_logits_row = mem[i].row0 + committed[i] - 1u;
            s->qwen4_device_logits_argmax = parents[i];
            n_accepted[i] = (int)committed[i];
            for (int j = 0; j < stride; j++)
                accepted[(size_t)i * stride + j] = (uint32_t)j < committed[i] ? mem[i].tokens[j] : -1;
        }
    } else {
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
            const ds4_decode_mask *mask = masks ? &masks[i] : NULL;
            const uint64_t offset = (uint64_t)mem[i].row0 * row_bytes;
            if (!ds4_gpu_tensor_read(arena->batch_logits, offset, s->logits, row_bytes)) {
                for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                if (err && errlen) snprintf(err, errlen, "metal speculative batch: logits read failed");
                return 1;
            }
            token_vec_push(&s->checkpoint, mem[i].tokens[0]);
            committed[i] = 1u;
            if (mem[i].n >= 2u) {
                s->qwen4_spec_cycles++;
                if (mem[i].n >= 3u) s->qwen4_depth3_cycles++;
                else s->qwen4_depth2_cycles++;
                for (uint32_t d = 1u; d < mem[i].n; d++) {
                    bool accept = false;
                    if (!qwen4_batch_verify_member_token(s, s->logits, mem[i].tokens[d], s->spec_sampling,
                                                         mask, &accept, &replacements[i], err, errlen)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        return 1;
                    }
                    if (d == 1u) qwen4_spec_note_first_draft(s, accept);
                    else qwen4_spec_note_second_draft(s, accept);
                    n_draft++;
                    n_acc += accept;
                    if (!accept) break;
                    token_vec_push(&s->checkpoint, mem[i].tokens[d]);
                    if (!ds4_gpu_tensor_read(arena->batch_logits, offset + (uint64_t)d * row_bytes,
                                             s->logits, row_bytes)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        if (err && errlen) snprintf(err, errlen, "metal speculative batch: logits read failed");
                        return 1;
                    }
                    if (d == 1u) s->qwen4_spec_accepted++;
                    committed[i] = d + 1u;
                }
                if (committed[i] == mem[i].n) {
                    g->pos = pos0[i] + mem[i].n;
                } else if (committed[i] == 1u) {
                    g->snap2_valid = false;
                    if (!g->snap_valid || !qwen4_graph_state_swap(g)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: rejection restore failed");
                        return 1;
                    }
                } else {
                    if (!g->snap2_valid || !qwen4_graph_state_swap2(g)) {
                        for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                        if (err && errlen) snprintf(err, errlen, "Qwen3.8 mtp: second-draft rejection restore failed");
                        return 1;
                    }
                }
            } else {
                g->pos = pos0[i] + 1u;
            }
            if (e->tp.active && committed[i] < mem[i].n) {
                if (!ds4_tp_send_rewind(e->tp.ctx, s->tp_session_id, (int)(pos0[i] + committed[i]))) {
                    for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                    if (err && errlen) snprintf(err, errlen, "tp: worker rewind after wide verify failed");
                    return 1;
                }
            }
            parents[i] = replacements[i] >= 0 ? replacements[i] : sample_argmax(s->logits, V);
            s->checkpoint_valid = true;
            s->mtp_draft_valid = false;
            s->qwen4_rewound = false;
            s->spec_window.n = 0;
            s->logits_behind = false;
            ds4_session_discard_deferred_logits(s);
            n_accepted[i] = (int)committed[i];
            for (int j = 0; j < stride; j++)
                accepted[(size_t)i * stride + j] = (uint32_t)j < committed[i] ? mem[i].tokens[j] : -1;
        }
    }

    if (n_draft) {
        e->qwen4_batch_p = qwen4_ema(e->qwen4_batch_p, (float)n_acc / (float)n_draft, e->qwen4_batch_spec_cycles);
        e->qwen4_batch_spec_cycles++;
    }
    bool room = (is_spec_wide || e->tp.active || qwen4_batch_spec_next(e)) &&
                getenv("DS4_QWEN4_NO_BATCH_DRAFT") == NULL;
    for (int i = 0; room && i < count; i++) {
        const ds4_qwen4_gpu_graph *g = &items[i].session->qwen4_graph;
        room = g->ctx_cap - g->pos >= 2u;
    }
    if (sync_predictor && !qwen4_batch_mtp_sync(mem, count, pos0, committed, arena, m, w, room, is_spec_wide)) {
        for (int i = 0; i < count; i++) ds4_session_invalidate(items[i].session);
        if (err && errlen) snprintf(err, errlen, "metal speculative batch: predictor prefix sync failed");
        return 1;
    }
    if (!sync_predictor) {
        if (room) {
            for (int i = 0; i < count; i++) {
                ds4_session *s = items[i].session;
                ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
                if (!qwen4_graph_mtp_has_frontier(g, pos0[i])) {
                    qwen4_drop_tp_restore_frontier(g);
                    continue;
                }
                const qwen4_prime_status prime = qwen4_consume_pending_prime(s, mem[i].tokens[0], pos0[i]);
                g->mtp_prime_last_valid = false;
                if (prime == QWEN4_PRIME_ERROR) {
                    qwen4_drop_tp_restore_frontier(g);
                    for (int j = 0; j < count; j++) ds4_session_invalidate(items[j].session);
                    if (err && errlen) snprintf(err, errlen, "metal speculative batch: predictor frontier prime failed");
                    return 1;
                }
                if (prime != QWEN4_PRIME_READY) {
                    qwen4_drop_tp_restore_frontier(g);
                    g->mtp_prefix_unverified = true;
                    room = false;
                    break;
                }
                g->mtp_tp_restore_pending = false;
            }
            g_qwen4_shared_user = QWEN4_SHARED_BATCH;
        }
        if (!room) {
            for (int i = 0; i < count; i++) qwen4_drop_tp_restore_frontier(&items[i].session->qwen4_graph);
        }
    }
    if (room) {
        bool next_depth2 = is_spec_wide && !any_sampled &&
            qwen4_wide_depth2_wanted(e, arena, count, stride, gpu_argmax);
        for (int i = 0; next_depth2 && i < count; i++) {
            const ds4_session *s = items[i].session;
            if (s->ctx_size - s->checkpoint.len < 3 || s->qwen4_graph.ctx_cap - s->qwen4_graph.pos < 3u)
                next_depth2 = false;
        }
        if (!qwen4_batch_mtp_drafts(mem, count, committed, parents, pos0, arena, m, w,
                                    drafts, next_depth2 ? drafts2 : NULL,
                                    sync_predictor, gpu_argmax, zero_host_logits,
                                    gathered, q4_head)) {
            (void)ds4_gpu_end_commands();
            for (int i = 0; i < count; i++) ds4_session_invalidate(items[i].session);
            if (err && errlen) snprintf(err, errlen, "metal speculative batch: predictor failed");
            return 1;
        }
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (sync_predictor) s->qwen4_graph.mtp_prime_last_token = parents[i];
            s->glm_mtp_draft = drafts[i];
            s->glm_mtp_parent = parents[i];
            s->glm_mtp_have = 1;
            s->glm_mtp_draft2 = next_depth2 ? drafts2[i] : -1;
            s->glm_mtp_have2 = next_depth2 && drafts2[i] >= 0;
        }
    }
    for (int i = 0; i < count; i++) {
        if (replacements[i] >= 0) ds4_spec_hold_next(items[i].session, replacements[i]);
    }
    if ((n_draft > 0) == room) {
        float *c = &e->qwen4_batch_ms[n_draft > 0];
        *c = qwen4_ema(*c, (float)((now_sec() - t0) * 1e3), *c == 0.0f ? 0u : 16u);
    }
    if (qwen4_spec_trace()) {
        fprintf(stderr, "ds4: spec batch policy: cycle %u %s, p %.2f plain %.1f ms spec %.1f ms, next %s\n",
                e->qwen4_batch_cycles, n_draft ? "speculative" : "plain", (double)e->qwen4_batch_p,
                (double)e->qwen4_batch_ms[0], (double)e->qwen4_batch_ms[1], room ? "drafts" : "plain");
    }
    e->qwen4_batch_cycles++;
    return 0;
}

static int qwen4_family_batch_spec_argmax(ds4_decode_item *items, int count, ds4_engine *e,
                                          int *accepted, int stride, int *n_accepted,
                                          char *err, size_t errlen) {
    return qwen4_family_batch_spec_impl(items, NULL, count, e, accepted, stride, n_accepted, false, err, errlen);
}

static int qwen4_family_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                        ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                        char *err, size_t errlen) {
    return qwen4_family_batch_spec_impl(items, masks, count, e, accepted, stride, n_accepted, true, err, errlen);
}
#endif
static int qwen4_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
        bool ignore_eos, ds4_think_mode think_mode, int *accepted, int accepted_cap,
        char *err, size_t errlen) {
    (void)ignore_eos; (void)think_mode;
    (void)max_tokens;
    (void)eos_token;
    if (!accepted || accepted_cap <= 0) return 0;
#ifdef DS4_HAS_QWEN4_GPU
    if (s->engine->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && s->qwen4_graph_ready) {
        if (s->distributed)
            return qwen4_pipeline_cycle(s, first_token, accepted, accepted_cap, err, errlen);
        if (!s->qwen4_graph.mtp_prefix_unverified) {
            if (s->engine->tp.active) {
                if (!s->qwen4_graph.mtp_tp_workers_unverified)
                    return ds4_session_qwen4_tp_leader_cycle(s, first_token, 0.0f, 0, 0.0f, 0.0f, NULL,
                                                             accepted, accepted_cap, err, errlen);
            } else {
                return ds4_session_qwen4_spec_cycle(s, first_token, 0.0f, 0, 0.0f, 0.0f, NULL, false,
                                                    accepted, accepted_cap, err, errlen);
            }
        }
    }
#endif
    if (ds4_session_eval(s, first_token, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    return 1;
}

static int qwen4_family_verify(ds4_session *s, int first_token,
                              int max_tokens, int eos_token,
                              float temperature, int top_k,
                              float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap,
                              char *err, size_t errlen) {
    (void)min_p; (void)rng; (void)temperature; (void)top_k; (void)top_p;
    (void)max_tokens; (void)eos_token;
#ifdef DS4_HAS_QWEN4_GPU
    if (s->engine->glm_mtp && DS4_N_NEXTN_PREDICT != 0 && s->qwen4_graph_ready) {
        if (s->distributed) {
            const ds4_spec_sampling sp = {
                .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
            };
            if (s->engine->dspark_exact_sampling && rng && temperature > 0.0f) s->spec_sampling = &sp;
            const int rc = qwen4_pipeline_cycle(s, first_token, accepted, accepted_cap, err, errlen);
            s->spec_sampling = NULL;
            return rc;
        }
        if (!s->qwen4_graph.mtp_prefix_unverified) {
            if (s->engine->tp.active) {
                if (!s->qwen4_graph.mtp_tp_workers_unverified)
                    return ds4_session_qwen4_tp_leader_cycle(s, first_token, temperature, top_k, top_p,
                                                             min_p, rng, accepted, accepted_cap,
                                                             err, errlen);
            } else {
                return ds4_session_qwen4_spec_cycle(s, first_token, temperature, top_k, top_p, min_p, rng,
                                                    s->engine->dspark_exact_sampling,
                                                    accepted, accepted_cap, err, errlen);
            }
        }
    }
#endif
    return ds4_session_eval_speculative_argmax(
        s, first_token, max_tokens, eos_token,
        accepted, accepted_cap, err, errlen);
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
static bool qwen4_family_rewind_state(ds4_session *s, int pos) {
    ds4_spec_held_drop(&s->spec_held);
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    int logit_row = -1;
    const bool worker_swap = s->qwen4_slot < 0 && s->engine &&
                             s->engine->tp.active && s->engine->tp.rank > 0;
    if (g->snap_valid && g->snap_pos == (uint32_t)pos &&
        (worker_swap ? qwen4_graph_state_swap(g) : qwen4_graph_state_copy(g, false)))
        logit_row = 0;
    else if (g->snap2_valid && g->snap2_pos == (uint32_t)pos &&
             (worker_swap ? qwen4_graph_state_swap2(g) : qwen4_graph_state_copy2(g, false)))
        logit_row = 1;
    else if (g->snap3_valid && g->snap3_pos == (uint32_t)pos &&
             (worker_swap ? qwen4_graph_state_swap3(g) : qwen4_graph_state_copy3(g, false)))
        logit_row = 2;
    else if (g->snap0_valid && g->snap0_pos == (uint32_t)pos && qwen4_graph_state_copy0(g, false))
        logit_row = 4;
    if (logit_row >= 0) {
        bool logits_ok = false;
        if (logit_row < 4 && g->snap_logits_valid) {
            logits_ok = qwen4_graph_read_saved_logit_row(
                g, (uint32_t)logit_row, s->logits);
        } else if (logit_row < 3 &&
                   qwen4_session_has_live_wide_logits(g, s->engine ? s->engine->qwen4_shared_workspace : NULL)) {
            const ds4_qwen4_gpu_graph *arena = s->engine->qwen4_shared_workspace;
            const uint32_t row0 = g->snap_logit_rows & ~QWEN4_WIDE_BATCH_LOGIT_TAG;
            const uint64_t bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
            const uint64_t off = (uint64_t)(row0 + (uint32_t)logit_row) * bytes;
            if ((uint32_t)logit_row < g->wide_logit_span &&
                ds4_gpu_tensor_bytes(arena->batch_logits) >= off + bytes) {
                logits_ok = ds4_gpu_tensor_read(arena->batch_logits, off, s->logits, bytes) != 0;
            }
        } else if (logit_row == 4 && g->snap0_logits_gpu) {
            const uint64_t bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
            const ds4_gpu_tensor *src = g->snap0_logits ? g->snap0_logits : g->snap_logits;
            const uint64_t off = g->snap0_logits ? 0u : QWEN4_PACKED_START_LOGIT_ROW * bytes;
            logits_ok = ds4_gpu_tensor_read(src, off, s->logits, bytes) != 0;
        } else if (s->qwen4_verify_logits) {
            memcpy(s->logits,
                   s->qwen4_verify_logits + (size_t)logit_row * DS4_N_VOCAB,
                   (size_t)DS4_N_VOCAB * sizeof(float));
            logits_ok = true;
        } else if (s->engine && s->engine->tp.active && s->engine->tp.rank > 0) {
            s->logits_behind = true;
            logits_ok = true;
        }
        const uint32_t mtp_slot = logit_row == 4 ? 0u : (uint32_t)logit_row + 1u;
        if (logits_ok && (qwen4_mtp_wide_local_at(s, (uint32_t)pos) ||
                          (qwen4_mtp_wide_batch_at(s, (uint32_t)pos) &&
                           pos > 0 && g->mtp_rewind_pos[mtp_slot] == (uint32_t)pos)))
            logits_ok = qwen4_graph_mtp_restore_rewind(g, (uint32_t)pos, mtp_slot);
        if (logits_ok) {
            g->snap_valid = false;
            g->snap2_valid = false;
            g->snap3_valid = false;
            g->snap0_valid = false;
            g->snap_logit_rows = 0;
            g->wide_logit_arena = NULL;
            g->wide_logit_span = 0u;
            if (g->mtp_pos > (uint32_t)pos) g->mtp_pos = (uint32_t)pos;
            for (uint32_t i = 0; i < g->prefill_snap_count; i++)
                if (g->prefill_snaps[i].pos > (uint32_t)pos) g->prefill_snaps[i].valid = false;
        } else {
            logit_row = -1;
            qwen4_graph_reset_keep_prefill_snaps(g);
        }
    } else {
        qwen4_graph_reset_keep_prefill_snaps(g);
    }
    const bool state_ok = true;
    s->qwen4_rewound = logit_row < 0;
    ds4_session_discard_deferred_logits(s);
    return state_ok;
}
#endif
#endif
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
static bool qwen4_family_checkpoint_current(const ds4_session *s) {
    return s->qwen4_graph.pos == (uint32_t)s->checkpoint.len;
}
#endif
static void qwen4_family_narrow_each(const ds4_engine *e, void (*fn)(const ds4_tensor *t, void *ud), void *ud) {
    const uint32_t n = ds4_model_normal_layer_count();
    for (uint32_t il = e->weights.bound_layer_start; il <= e->weights.bound_layer_end && il < n; il++)
        fn(e->weights.layer[il].ffn_gate_inp, ud);
}

#ifdef DS4_HAS_QWEN4_GPU
static void qwen4_graph_tp_world_alone(ds4_qwen4_gpu_graph *g, bool on) {
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_rank = g->tp_rank;
        g->tp_bound_head0 = g->tp_head0;
        g->tp_bound_heads = g->tp_heads;
        g->tp_bound_vh0 = g->tp_vh0;
        g->tp_bound_vheads = g->tp_vheads;
        g->tp_bound_vocab_v0 = g->tp_vocab_v0;
        g->tp_bound_vocab_nv = g->tp_vocab_nv;
        g->tp_bound_attn_split = g->tp_attn_split;
        g->tp_bound_delta_split = g->tp_delta_split;
        g->tp_world = 1u;
        g->tp_rank = 0u;
        g->tp_head0 = 0u;
        g->tp_heads = DS4_N_HEAD;
        g->tp_vh0 = 0u;
        g->tp_vheads = DS4_N_LIN_V_HEAD;
        g->tp_vocab_v0 = 0u;
        g->tp_vocab_nv = 0u;
        g->tp_attn_split = false;
        g->tp_delta_split = false;
#ifdef DS4_HAS_QWEN4_METAL
        ds4_gpu_qwen4_set_attn_kv_window(0u, 0u);
#endif
    } else if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_rank = g->tp_bound_rank;
        g->tp_head0 = g->tp_bound_head0;
        g->tp_heads = g->tp_bound_heads;
        g->tp_vh0 = g->tp_bound_vh0;
        g->tp_vheads = g->tp_bound_vheads;
        g->tp_vocab_v0 = g->tp_bound_vocab_v0;
        g->tp_vocab_nv = g->tp_bound_vocab_nv;
        g->tp_attn_split = g->tp_bound_attn_split;
        g->tp_delta_split = g->tp_bound_delta_split;
        g->tp_bound_world = 0u;
#ifdef DS4_HAS_QWEN4_METAL
        ds4_gpu_qwen4_set_attn_kv_window(
            g->tp_attn_split ? g->tp_head0 / (DS4_N_HEAD / DS4_N_HEAD_KV) : 0u,
            g->tp_attn_split ? DS4_N_HEAD_KV : 0u);
#endif
    }
}

static const char *qwen4_tp_leader_alone_refused(const ds4_qwen4_gpu_graph *g) {
    return ds4_tp_leader_expert_window_refused(g->tp_bound_world ? g->tp_bound_world : g->tp_world);
}

static bool qwen4_tp_whole_alloc(ds4_qwen4_gpu_graph *g) {
    if (g->tp_whole_ready) return true;
    const uint64_t state = qwen4_payload_lin_state_bytes() / sizeof(float);
    const uint64_t hist = qwen4_payload_lin_hist_bytes() / sizeof(float);
    bool ok = true;
    for (uint32_t il = g->layer_start; il <= g->layer_end && ok; il++) {
        if (!ds4_qwen4_layer_is_linear(il)) continue;
        g->tp_whole_state[il] = qwen4_graph_alloc_f32(state);
        g->tp_whole_hist[il] = qwen4_graph_alloc_f32(hist);
        ok = g->tp_whole_state[il] && g->tp_whole_hist[il];
    }
    if (!ok) {
        for (uint32_t il = g->layer_start; il <= g->layer_end; il++) {
            ds4_gpu_tensor_free(g->tp_whole_state[il]);
            ds4_gpu_tensor_free(g->tp_whole_hist[il]);
            g->tp_whole_state[il] = NULL;
            g->tp_whole_hist[il] = NULL;
        }
        return false;
    }
    g->tp_whole_ready = true;
    return true;
}

static bool qwen4_tp_whole_park(ds4_qwen4_gpu_graph *g, bool on) {
    if (on) {
        if (!g->tp_delta_split) return true;
        if (!qwen4_tp_whole_alloc(g)) return false;
        for (uint32_t il = g->layer_start; il <= g->layer_end; il++) {
            if (!ds4_qwen4_layer_is_linear(il)) continue;
            if (!g->tp_slice_state[il]) {
                g->tp_slice_state[il] = g->layer_lin_state[il];
                g->tp_slice_hist[il] = g->layer_lin_hist[il];
            }
            g->layer_lin_state[il] = g->tp_whole_state[il];
            g->layer_lin_hist[il] = g->tp_whole_hist[il];
        }
        g->tp_whole_active = true;
        return true;
    }
    g->tp_whole_active = false;
    if (!g->tp_whole_ready) return true;
    for (uint32_t il = g->layer_start; il <= g->layer_end; il++) {
        if (!g->tp_slice_state[il]) continue;
        g->layer_lin_state[il] = g->tp_slice_state[il];
        g->layer_lin_hist[il] = g->tp_slice_hist[il];
    }
    return true;
}

static bool qwen4_tp_slice_sync(ds4_qwen4_gpu_graph *g) {
    if (!g->tp_delta_split || !g->tp_whole_ready) return true;
    const uint64_t D = DS4_N_LIN_HEAD_DIM;
    const uint64_t own_state = qwen4_split_state_bytes(g->tp_vheads);
    const uint64_t qk = qwen4_split_qk_channels() * sizeof(float);
    const uint64_t vw = (uint64_t)g->tp_vheads * D * sizeof(float);
    const uint32_t rows = DS4_N_LIN_CONV - 1u;
    const uint64_t own_hist = (uint64_t)rows * (qk + vw);
    const uint64_t whole_row = qk + (uint64_t)DS4_N_LIN_V_HEAD * D * sizeof(float);
    uint8_t *state = xmalloc((size_t)own_state);
    uint8_t *hist = xmalloc((size_t)own_hist);
    uint8_t *row = xmalloc((size_t)whole_row);
    bool ok = state && hist && row;
    for (uint32_t il = g->layer_start; ok && il <= g->layer_end; il++) {
        if (!ds4_qwen4_layer_is_linear(il)) continue;
        ds4_gpu_tensor *st = g->tp_slice_state[il], *sh = g->tp_slice_hist[il];
        if (!st || !sh) { ok = false; break; }
        const uint64_t at = (uint64_t)g->tp_vh0 * D * D * sizeof(float);
        ok = ds4_gpu_tensor_read(g->tp_whole_state[il], at, state, own_state) &&
             ds4_gpu_tensor_write(st, 0, state, own_state);
        for (uint32_t r = 0; ok && r < rows; r++) {
            ok = ds4_gpu_tensor_read(g->tp_whole_hist[il], (uint64_t)r * whole_row, row, whole_row);
            if (ok) {
                memcpy(hist + (uint64_t)r * qk, row, (size_t)qk);
                memcpy(hist + (uint64_t)rows * qk + (uint64_t)r * vw,
                       row + qk + (uint64_t)g->tp_vh0 * D * sizeof(float), (size_t)vw);
            }
        }
        if (ok) ok = ds4_gpu_tensor_write(sh, 0, hist, own_hist);
    }
    free(row);
    free(hist);
    free(state);
    return ok;
}

static bool qwen4_family_tp_leader_alone(ds4_session *s, bool on) {
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if (on) {
        if (g->tp_world < 2u) return false;
        if (!qwen4_tp_whole_park(g, true)) {
            fprintf(stderr, "ds4: Qwen3.8 could not allocate the whole delta-net state for the leader alone\n");
            return false;
        }
    }
    qwen4_graph_tp_world_alone(g, on);
    if (s->engine->qwen4_shared_workspace) qwen4_graph_tp_world_alone(s->engine->qwen4_shared_workspace, on);
    if (!on) qwen4_tp_whole_park(g, false);
    return true;
}

static const char *qwen4_family_tp_leader_alone_refused(const ds4_session *s) {
    const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    if ((g->tp_bound_world ? g->tp_bound_world : g->tp_world) < 2u) return "a world of one";
    return qwen4_tp_leader_alone_refused(g);
}

static bool qwen4_family_tp_rank_slice(ds4_session *s) {
    return qwen4_tp_slice_sync(&s->qwen4_graph);
}

static uint32_t qwen4_family_tp_lockstep_min_rows(void) {
    return 2u * qwen4_graph_tp_prefill_half_min();
}
#endif

static bool qwen4_stream_decode_experts(const ds4_weights *w, const ds4_layer_weights *l,
                                         uint32_t il) {
    (void)w; (void)l; (void)il;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    return g_qwen4_ssd_streaming;
#else
    return false;
#endif
}

static const ds4_disk_table_spec qwen4_disk_table_spec = {
    .tensor_type = DS4_TENSOR_BF16,
    .require_page_align = true,
    .layout_error = "Qwen requires original BF16 n-grams; repack with gguf-tools/qwen4_native_ngrams.py",
    .resident_error = "unsupported Qwen resident tensor type",
    .align_error = "Qwen n-grams must follow page-aligned weights; repack with gguf-tools/qwen4_native_ngrams.py",
    .changed_error = "Qwen GGUF changed while opening its n-grams",
};

static void qwen4_configure_disk_table(ds4_model *m, const char *path) {
    ds4_model_configure_disk_table_common(m, path, "Qwen3.8 n-gram table");
}

const ds4_family_ops ds4_family_qwen4 = {
    .name = "Qwen3.8",
    .load.validate_config = config_validate_qwen4_model,
    .load.disk_table = &qwen4_disk_table_spec,
    .load.configure_disk_table = qwen4_configure_disk_table,
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
    .session.draft_counts = qwen4_family_draft_counts,
    .decode = qwen4_family_decode,
    .release = qwen4_family_release,
#else
    .decode = DS4_FAMILY_DECODE(v4_family_decode),
    .release = DS4_FAMILY_RELEASE(v4_family_release),
#endif
#ifdef DS4_HAS_QWEN4_GPU
    .prefill = qwen4_family_prefill,
#else
    .prefill = DS4_FAMILY_PREFILL(v4_family_prefill),
#endif
    .verify = qwen4_family_verify,
#ifdef DS4_HAS_QWEN4_GPU
    .tp.open = qwen4_family_tp_open,
    .tp.vocab_split_now = qwen4_family_tp_vocab_split_now,
    .tp.leader_alone = qwen4_family_tp_leader_alone,
    .tp.leader_alone_refused = qwen4_family_tp_leader_alone_refused,
    .tp.rank_slice = qwen4_family_tp_rank_slice,
    .tp.lockstep_min_rows = qwen4_family_tp_lockstep_min_rows,
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .tp.bind = qwen4_family_tp_bind,
    .tp.disk_tables = ds4_model_ngram_disk_tables,
    .tp.auto_leader_tables = qwen4_family_tp_auto_leader_tables,
#endif
    .tp.gate_schedule = qwen4_family_tp_gate_schedule,
    .tp.coherent_gates = true,
    .tp.expert_slots_unused = "Qwen3.8's ranks own their experts by their own mask and map only them",
    .tp.prefill_expert_zero = true,
    .tp.prefill_rows_home = true,
    .tp.prefill_rows_switch = "DS4_QWEN4_TP_ROW_SPLIT",
    .tp.prefill_rows_default = true,
    .tp.prefill_dense_shares_unused = "Qwen3.8's prefill is cut by its rows table",
    .tp.decode_follow_experts = true,
    .load.check = qwen4_family_check,
    .load.vision_supported = ds4_family_takes_vision,
#ifndef DS4_NO_GPU
    .load.vision_bind = qwen4_family_vision_bind,
#endif
    .load.prepare = qwen4_family_prepare,
    .load.narrow_each = qwen4_family_narrow_each,
    .load.embedded_mtp = true,
    .load.no_cuda_derived_artifacts = true,
    .tp.own_shard = qwen4_family_tp_own_shard,
    .weights.bind_output = weights_bind_qwen4_output,
    .weights.bind_layer = weights_bind_qwen4_layer,
    .weights.layer_has_required = weights_qwen4_layer_has_required,
    .weights.validate_layout = weights_validate_qwen4_layout,
    .weights.output_head = weights_qwen4_output_head,
    .weights.partial_output_head = weights_qwen4_partial_output_head,
    .weights.nextn_apart = true,
    .weights.nextn_on_last_stage = true,
    .chat.tokenize = bpe_tokenize_text_qwen35,
    .chat.markers = vocab_qwen4_markers,
    .chat.think_prefix = deepseek4_chat_think_prefix,
    .chat.encode_prompt = qwen4_encode_chat_prompt,
    .chat.append_message = qwen4_chat_append_message,
    .chat.append_assistant_prefix = qwen4_chat_assistant_prefix,
    .chat.vision_turn_open = qwen4_vision_turn_open,
    .chat.vision_turn_close = qwen4_vision_turn_close,
#ifndef DS4_NO_GPU
    .memory.graph_context = qwen4_family_graph_context,
    .tools.graph_test = v4_family_graph_test,
#endif
#ifdef DS4_HAS_QWEN4_GPU
    .tools.generate = qwen4_family_generate,
#endif
    .memory.tier_overhead = qwen4_family_tier_overhead,
    .streaming.decode_experts_streamed = qwen4_stream_decode_experts,
    .memory.shares_workspace = qwen4_engine_shares_workspace,
    .memory.placement_caches = qwen4_family_placement_caches,
    .spec.draft_tokens = qwen4_family_draft_tokens,
    .tools.first_token_test = qwen4_first_token_test,
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
    .session.create = qwen4_family_session_create,
    .memory.gpu_table_bytes = qwen4_family_gpu_table_bytes,
    .session.steering_loaded = qwen4_family_steering_loaded,
    .session.set_steering_ffn = qwen4_family_set_steering_ffn,
    .stage.reset = qwen4_family_stage_reset,
    .tp.residual_hash = qwen4_family_residual_hash,
    .session.checkpoint_current = qwen4_family_checkpoint_current,
    .session.tp_local_state = qwen4_family_tp_local_state,
    .session.tp_state_split = qwen4_family_tp_state_split,
    .session.rewinds = true,
#elif !defined(DS4_NO_GPU)
    .session.create = v4_family_session_create,
    .session.steering_loaded = v4_family_steering_loaded,
    .session.set_steering_ffn = v4_family_set_steering_ffn,
    .stage.reset = qwen4_family_stage_reset,
    .tp.residual_hash = v4_family_residual_hash,
#endif
#ifndef DS4_NO_GPU
    .stage.output_head = v4_family_output_head,
#endif
    .session.cpu_refusal = "ds4: Qwen3.8 sessions require Metal\n",
    .session.set_power = v4_family_set_power,
    .session.payload_bytes = qwen4_family_payload_bytes,
    .session.save_payload = qwen4_family_save_payload,
    .session.load_payload = qwen4_family_load_payload,
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
    .stage.payload_bytes = qwen4_family_stage_payload_bytes,
    .stage.save_payload = qwen4_family_stage_save_payload,
    .stage.load_payload = qwen4_family_stage_load_payload,
    .stage.lower_bytes = qwen4_family_stage_lower_bytes,
    .stage.export_lower = qwen4_family_stage_export_lower,
    .stage.import_lower = qwen4_family_stage_import_lower,
    .stage.range_bytes = qwen4_family_stage_range_bytes,
    .stage.export_range = qwen4_family_stage_export_range,
    .stage.import_range = qwen4_family_stage_import_range,
    .stage.seat_bytes = qwen4_family_stage_seat_bytes,
    .stage.export_seat = qwen4_family_stage_export_seat,
    .stage.seat = qwen4_family_stage_seat,
#ifdef __APPLE__
    .stage.read_ahead = qwen4_family_stage_read_ahead,
    .stage.rows_halves = true,
    .stage.carries = true,
#endif
#else
    .stage.payload_bytes = v4_family_stage_payload_bytes,
    .stage.save_payload = v4_family_stage_save_payload,
    .stage.load_payload = v4_family_stage_load_payload,
#endif
#ifndef DS4_NO_GPU
    .stage.eval = qwen4_family_stage_eval,
    .stage.spec_ready = ds4_session_qwen4_mtp_ready,
    .stage.spec_judge = ds4_session_qwen4_verify_judge,
    .stage.spec_commit = ds4_session_qwen4_verify_commit,
    .stage.spec_draft = ds4_session_qwen4_stage_draft,
#endif
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
    .stage.image_spans = true,
    .session.rewind_state = qwen4_family_rewind_state,
#endif
    .spec.argmax_cycle = qwen4_family_argmax_cycle,
#if defined(DS4_HAS_QWEN4_GPU) && !defined(DS4_NO_GPU)
    .tp.worker_cycle = qwen4_family_worker_cycle,
    .session.device_logits = qwen4_family_device_logits,
#endif
#if defined(DS4_HAS_QWEN4_METAL) && !defined(DS4_NO_GPU)
    .batch.supported = qwen4_family_batch_supported,
    .batch.group_width = DS4_TP_BATCH_MAX_ROWS,
    .batch.checked_descriptor = ds4_tp_batch_rows_descriptor,
    .batch.encode = qwen4_family_batch_encode,
    .batch.read_logits = qwen4_family_batch_read_logits,
    .batch.spec_argmax = qwen4_family_batch_spec_argmax,
    .batch.spec_wide = qwen4_family_batch_spec_wide,
#elif !defined(DS4_NO_GPU)
    .batch.session_ok = v4_family_batch_session_ok,
    .batch.encode = v4_family_batch_encode,
    .batch.read_logits = v4_family_batch_read_logits,
#endif
#ifndef DS4_NO_GPU
    .batch.committed = v4_family_batch_committed,
#endif
    .batch.log_family = "qwen",
};
