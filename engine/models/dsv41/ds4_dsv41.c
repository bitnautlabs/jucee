#include "ds4_internal.h"

static DS4_MAYBE_UNUSED uint32_t ds41_kv_owner(uint32_t il);
static DS4_MAYBE_UNUSED uint32_t ds41_layer_comp_rows(uint32_t il, uint32_t pos);
static bool ds41_layer_payload_tensor_bytes(uint32_t il, uint32_t raw_live,
                                            uint32_t n_comp, uint32_t n_index,
                                            bool packed, uint64_t *out);
#define DS41_PAYLOAD_TAG_F32    0x413431u
#define DS41_PAYLOAD_TAG_PACKED 0x413432u
static uint32_t ds41_payload_tag(void);
static DS4_MAYBE_UNUSED bool ds41_slice_uses_owner(uint32_t start, uint32_t end, uint32_t owner);
static void config_validate_deepseek41_model(const ds4_model *m);
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static ds4_context_memory ds41_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                    bool ssd_streaming);
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static uint32_t ds41_prefill_limit(uint32_t ctx);
static uint32_t ds41_carry_words(uint32_t width, uint32_t format, bool compact);
static uint32_t ds41_carry_cap(uint32_t ctx);
static bool ds41_read_array(const ds4_model *m, const char *key, uint32_t type,
                            uint64_t count, void *out, size_t bytes);
static uint64_t ds41_graph_slice_bytes(uint32_t ctx, uint32_t start, uint32_t end);
static void ds41_workspace_release(ds41_gpu_graph *g, bool free_buffers);
static uint64_t ds41_e4m3_bytes(uint32_t start, uint32_t end);
static bool ds41_e4m3_enabled(void);
static int ds41_e4m3_build(const ds4_model *m, const ds4_tensor *w, uint64_t *f16_bytes);
static ds4_context_memory ds41_graph_memory(uint32_t ctx);
static bool ds41_bf16(ds4_gpu_tensor *x, uint32_t width);
static bool ds41_fuse(const ds41_gpu_graph *g, const char *name);
static bool ds41_matmul(ds4_gpu_tensor *out, const ds4_model *m,
                        const ds4_tensor *weight, const ds4_gpu_tensor *in, bool round);
static bool ds41_matmul_batch(ds4_gpu_tensor *out, const ds4_model *m,
                              const ds4_tensor *weight, const ds4_gpu_tensor *in,
                              uint32_t count, bool round);
static bool ds41_matmul_rows_batch(ds4_gpu_tensor *out, const ds4_model *m,
                             const ds4_tensor *weight, const ds4_gpu_tensor *in,
                             uint32_t first, uint32_t count, uint32_t rows);
static bool ds41_matmul_rows(ds4_gpu_tensor *out, const ds4_model *m,
                             const ds4_tensor *weight, const ds4_gpu_tensor *in,
                             uint32_t first, uint32_t count);
static bool ds41_output_projection(ds41_gpu_graph *g, ds4_gpu_tensor *out,
                                   const ds4_model *m, const ds4_weights *w,
                                   const ds4_gpu_tensor *in, uint32_t rows);
static void ds41_text_mask(const ds41_gpu_graph *g, uint32_t pos, uint32_t count, uint8_t *mask);
static bool ds41_hash_tokens(ds41_gpu_graph *g, ds4_engram_history *history,
                              const int *tokens, uint32_t count, uint32_t *ids);
static bool ds41_embed(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                        ds4_gpu_tensor *out, ds4_gpu_tensor *scratch, int token, uint32_t pos);
static bool ds41_sum_partial(ds41_gpu_graph *g, ds4_gpu_tensor *x,
                             uint32_t il, uint32_t gate);
static bool ds41_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                      const ds4_model *m, const ds4_tensor *weight);
static bool ds41_sum_partial_batch(ds41_gpu_graph *g, ds4_gpu_tensor *x,
                                   uint32_t il, uint32_t count, uint32_t gate);
static bool ds41_rope(ds4_gpu_tensor *x, uint32_t heads, uint32_t width,
                      uint32_t il, uint32_t pos, bool inverse);
static bool ds41_hc_mix(ds41_gpu_graph *g, const ds4_model *m,
                        const ds4_layer_weights *l, bool ffn);
static bool ds41_attention_low(ds41_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l);
static bool ds41_attention_output(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l);
static bool ds41_attention_publish(ds41_gpu_graph *g, const ds4_model *m,
                                   const ds4_layer_weights *l, uint32_t il);
static bool ds41_attention_candidates(ds41_gpu_graph *g, uint32_t il, bool masked);
static bool ds41_attention_pick(ds41_gpu_graph *g, uint32_t il, bool masked);
static bool ds41_attention_select_published(ds41_gpu_graph *g, const ds4_model *m,
                                            const ds4_layer_weights *l, uint32_t il, bool projected);
static bool ds41_index_select_rows(ds41_gpu_graph *g, ds41_gpu_graph *rowg, ds41_prefill_row *b,
                                   uint32_t il, uint32_t pos0, uint32_t rows, bool projected);
static bool ds41_attention_select(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il);
static bool ds41_attention_project(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_layer_weights *l);
static bool ds41_attention(ds41_gpu_graph *g, const ds4_model *m,
                           const ds4_layer_weights *l, uint32_t il, bool projected);
static bool ds41_moe_partial(ds41_gpu_graph *g, const ds4_model *m,
                     const ds4_layer_weights *l, uint32_t il, uint32_t token);
static bool ds41_moe_finish(ds41_gpu_graph *g, uint32_t il);
static bool ds41_moe(ds41_gpu_graph *g, const ds4_model *m,
                     const ds4_layer_weights *l, uint32_t il, uint32_t token);
static bool ds41_graph_logits_at(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_weights *w, float *logits, uint32_t hid_pos);
static bool ds41_graph_logits(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_weights *w, float *logits);
static bool ds41_graph_before_attention(ds41_gpu_graph *g, const ds4_model *m,
                                       const ds4_layer_weights *l, uint32_t il);
static bool ds41_graph_after_attention(ds41_gpu_graph *g, const ds4_model *m,
                                      const ds4_layer_weights *l);
static bool ds41_graph_before_moe(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_layer_weights *l, uint32_t il);
static bool ds41_norm_batch(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                            const ds4_model *m, const ds4_tensor *weight, uint32_t count);
static bool ds41_hc_mix_batch(ds41_prefill_row *b, const ds4_model *m,
                              const ds4_layer_weights *l, bool ffn, uint32_t count);
static bool ds41_before_attention_batch(ds41_gpu_graph *g, ds41_prefill_row *b,
                                         const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t count, uint32_t engram_count,
                                         const ds4_gpu_tensor *engram_inv, uint32_t engram_base);
static bool ds41_after_attention_batch(ds41_prefill_row *b, const ds4_model *m,
                                        const ds4_layer_weights *l, uint32_t count);
static bool ds41_rows_raw(ds41_gpu_graph *g, uint32_t il);
static bool ds41_rows_raw_publish(ds41_gpu_graph *g, uint32_t il);
static bool ds41_rows_raw_wait(ds41_gpu_graph *g, uint32_t il);
static bool ds41_tp_rows_requested(void);
static bool ds41_rows_take(const ds41_gpu_graph *g, uint32_t T);
static bool ds41_rows_bf16_partials(void);
static bool ds41_rows_cache(ds41_gpu_graph *g, uint32_t il);
static bool ds41_attention_project_batch(ds41_gpu_graph *g, const ds4_model *m,
                                         const ds4_layer_weights *l, uint32_t count);
static bool ds41_project_rows(ds4_gpu_tensor *out, const ds4_model *m,
                              const ds4_tensor *weight, const ds4_gpu_tensor *in,
                              uint32_t count, bool bf16);
static bool ds41_attention_publish_batch(ds41_gpu_graph *g, ds41_prefill_row *b,
                                         const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t start, uint32_t count);
static bool ds41_index_batch(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t count);
static bool ds41_attention_batch(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il, uint32_t count);
static bool ds41_graph_after_moe(ds41_gpu_graph *g, uint32_t il);
static bool ds41_xseam(const ds41_gpu_graph *g);
static bool ds41_ffn_expand(ds41_gpu_graph *g, const ds4_gpu_tensor *sum[2]);
static bool ds41_graph_layer(ds41_gpu_graph *g, const ds4_model *m,
                            const ds4_layer_weights *l, uint32_t il, int token);
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
static bool ds41_decode_island(ds41_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t island);
static bool ds41_graph_decode_layer(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_layer_weights *l, uint32_t il, int token);
#endif
static bool ds41_route_batch(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t count);
static bool ds41_moe_batch(ds41_gpu_graph *g, const ds4_model *m,
                           const ds4_layer_weights *l, uint32_t il, uint32_t count,
                           bool shared_owner);
static bool ds41_graph_owns_engram(const ds41_gpu_graph *g, uint32_t i);
static DS4_MAYBE_UNUSED bool ds41_graph_step_slice(ds41_gpu_graph *g, const ds4_model *m,
                                                   const ds4_weights *w, int token,
                                                   const float *input, float *output,
                                                   float *logits, uint32_t first_layer);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
typedef struct {
    uint64_t lo;
    uint64_t hi;
} ds41_prefill_cut;

static int ds41_prefill_cut_cmp(const void *a, const void *b) {
    const ds41_prefill_cut *ca = a;
    const ds41_prefill_cut *cb = b;
    if (ca->lo < cb->lo) return -1;
    if (ca->lo > cb->lo) return 1;
    if (ca->hi < cb->hi) return -1;
    if (ca->hi > cb->hi) return 1;
    return 0;
}


static bool ds41_prefill_prefetch_submit(const ds4_model *m,
                                        const ds4_weights *w,
                                        uint32_t il,
                                        uint64_t headroom_bytes) {
    if (!w || il >= DS4_N_LAYER || headroom_bytes == 0) return false;
    const ds4_layer_weights *l = &w->layer[il];
    const uint64_t gate_row = routed_expert_row_bytes(l->ffn_gate_exps);
    const uint64_t down_row = routed_expert_row_bytes(l->ffn_down_exps);
    if (!gate_row || !down_row) return false;
    const ds4_gpu_stream_expert_table table = graph_stream_expert_table_make(
        m, l, il, gate_row * DS4_N_FF_EXP, down_row * DS4_N_EMBD);
    return ds4_gpu_ssd_prefill_stage_submit(&table, headroom_bytes) != 0;
}
static int ds41_prefill_overlap_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_OVERLAP");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on;
}

static bool ds41_prefill_prefetch_layer(const ds4_model *m,
                                       const ds4_weights *w,
                                       uint32_t il,
                                       uint64_t headroom_bytes) {
    if (getenv("DS4_SSD_PREFILL_FORCE_FAIL")) return false;
    if (!w || il >= DS4_N_LAYER || headroom_bytes == 0) return false;
    const ds4_layer_weights *l = &w->layer[il];
    const uint64_t gate_row = routed_expert_row_bytes(l->ffn_gate_exps);
    const uint64_t down_row = routed_expert_row_bytes(l->ffn_down_exps);
    if (!gate_row || !down_row) return false;
    const ds4_gpu_stream_expert_table table = graph_stream_expert_table_make(
        m, l, il, gate_row * DS4_N_FF_EXP, down_row * DS4_N_EMBD);
    const double stage_t0 = now_sec() * 1000.0;
    if (!ds4_gpu_ssd_prefill_stage_wait(il)) {
        if (!ds41_prefill_prefetch_submit(m, w, il, headroom_bytes)) return false;
        if (!ds4_gpu_ssd_prefill_stage_wait(il)) return false;
    }
    const double stage_t1 = now_sec() * 1000.0;
    const uint32_t n_total = table.n_total_expert;
    if (n_total == 0 || table.gate_expert_bytes == 0 ||
        table.down_expert_bytes == 0 ||
        (uint64_t)n_total > UINT64_MAX / table.gate_expert_bytes ||
        (uint64_t)n_total > UINT64_MAX / table.down_expert_bytes) {
        return false;
    }
    const uint64_t gate_total = (uint64_t)n_total * table.gate_expert_bytes;
    const uint64_t down_total = (uint64_t)n_total * table.down_expert_bytes;
    if (gate_total > UINT64_MAX - table.gate_offset ||
        gate_total > UINT64_MAX - table.up_offset ||
        down_total > UINT64_MAX - table.down_offset) {
        return false;
    }
    ds41_prefill_cut cuts[3] = {
        { table.gate_offset, table.gate_offset + gate_total },
        { table.up_offset, table.up_offset + gate_total },
        { table.down_offset, table.down_offset + down_total },
    };
    qsort(cuts, 3, sizeof(cuts[0]), ds41_prefill_cut_cmp);
    uint32_t nc = 0;
    for (uint32_t i = 0; i < 3; i++) {
        if (cuts[i].hi <= cuts[i].lo) continue;
        if (nc && cuts[i].lo <= cuts[nc - 1].hi) {
            if (cuts[i].hi > cuts[nc - 1].hi) cuts[nc - 1].hi = cuts[i].hi;
        } else {
            cuts[nc++] = cuts[i];
        }
    }
    ds4_model_map_span_vec spans;
    if (!weights_model_map_spans(w, il, il, false, &spans)) return false;
    const uint64_t max_tensor_bytes = spans.max_tensor_bytes;
    const size_t cap = (size_t)spans.len * 4u + 16u;
    uint64_t *offsets = malloc(cap * sizeof(offsets[0]));
    uint64_t *sizes = malloc(cap * sizeof(sizes[0]));
    uint32_t nr = 0;
    if (offsets && sizes) {
        for (uint32_t i = 0; i < spans.len; i++) {
            const uint64_t hi = spans.v[i].end;
            uint64_t pos = spans.v[i].off;
            for (uint32_t j = 0; j < nc && pos < hi; j++) {
                if (cuts[j].hi <= pos) continue;
                if (cuts[j].lo >= hi) break;
                if (cuts[j].lo > pos) {
                    offsets[nr] = pos;
                    sizes[nr] = cuts[j].lo - pos;
                    nr++;
                }
                if (cuts[j].hi > pos) pos = cuts[j].hi;
            }
            if (pos < hi) {
                offsets[nr] = pos;
                sizes[nr] = hi - pos;
                nr++;
            }
        }
    }
    free(spans.v);
    bool ok = offsets != NULL && sizes != NULL;
    if (ok && nr != 0)
        ok = ds4_gpu_ssd_prefill_page_in_ranges(offsets, sizes, nr) != 0;
    const double page_t1 = now_sec() * 1000.0;
    if (ok && nr != 0)
        ok = ds4_gpu_set_model_map_spans(m->map, m->size,
                                         offsets, sizes, nr,
                                         max_tensor_bytes) != 0;
    free(offsets);
    free(sizes);
    static int debug = -1;
    if (debug < 0) debug = getenv("DS4_SSD_PREFILL_DEBUG") != NULL;
    if (debug)
        fprintf(stderr,
                "ds4: ssd prefill fetched layer=%u stage_ms=%.1f pagein_ms=%.1f\n",
                il, stage_t1 - stage_t0, page_t1 - stage_t1);
    return ok;
}
#endif

static bool ds41_prefill_seed(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t count);
static bool ds41_tp_batch_enabled(const ds41_gpu_graph *g);
static uint32_t ds41_prefill_count(const ds41_gpu_graph *g, uint32_t remaining);
static void ds41_encoder_release(ds41_gpu_graph *g, const ds4_model *m,
                                 ds41_encoder_residency *r);
static void ds41_encoder_acquire(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_weights *w, uint32_t remaining,
                                 ds41_encoder_residency *r,
                                 ds4_session_cancel_fn cancel, void *cancel_ud);
static bool ds41_carry_copy_masked(ds41_gpu_graph *g, uint32_t offset, uint32_t count,
                                   bool store, uint32_t mask);
static bool ds41_carry_copy(ds41_gpu_graph *g, uint32_t offset, uint32_t count, bool store);
static bool ds41_window_store(ds4_gpu_tensor *window, const ds4_gpu_tensor *rows, uint32_t pos, uint32_t count);
static bool ds41_decoder_prepare(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il,
                                  uint32_t initial_start, uint32_t offset, uint32_t rows,
                                  bool publish, bool split_pre, bool batch_attention,
                                  ds4_session_cancel_fn cancel, void *cancel_ud);
static bool ds41_engram_prefetch_start(ds41_engram_prefetch *p, ds41_gpu_graph *g, uint32_t table,
                                      uint32_t (*ids)[2][DS4_ENGRAM_COLS], uint32_t count,
                                      uint32_t piece, bool dedup);
static void ds41_engram_carry_drop(ds41_gpu_graph *g);
static uint32_t ds41_encoder_chunk_cap(const ds41_gpu_graph *g, uint32_t count);
static bool ds41_slice_rows_in(ds41_gpu_graph *g, const float *input, uint32_t count);
static bool ds41_slice_rows_out(ds41_gpu_graph *g, float *output, uint32_t count);
typedef struct {
    uint32_t layer_from, layer_to;
    uint32_t carry_base;
    uint32_t encoder_chunk;
    int32_t wide, suffix_all;
    bool partial, decoder_only;
} ds41_prefill_shape;
static void ds41_prefill_shape_for(const ds41_gpu_graph *g, uint32_t total_count, uint32_t first_layer,
                                   ds41_prefill_shape *shape);
static bool ds41_graph_prefill_piece_io(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              uint32_t first_layer, const ds41_prefill_shape *shape,
                              const float *input, float *output);
static bool ds41_graph_prefill_sweep_io(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              bool encoder_only, bool resume_encoder, uint32_t first_layer,
                              uint32_t piece_rows, const float *input, float *output);
static bool ds41_graph_prefill_sweep(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              bool encoder_only, bool resume_encoder);
static bool ds41_graph_prefill(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud);
static ds41_gpu_graph *ds41_batch_workspace(ds41_gpu_graph *const *graphs, int count);
static bool ds41_cuda_row_batch_supported(const ds41_gpu_graph *g, const ds4_weights *w);
static uint32_t ds41_short_prefill_count(const ds41_gpu_graph *g, const ds4_weights *w,
                                        uint32_t remaining);
static DS4_MAYBE_UNUSED bool ds41_graph_step_batch(ds41_gpu_graph *const *graphs, const int *tokens, int count,
                                   uint32_t prefill_rows,
                                   const ds4_model *model, const ds4_weights *weights);
static bool ds41_graph_short_prefill(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_weights *w, const int *tokens, uint32_t count);
#endif
static void ds41_chat_think_prefix(const ds4_vocab *vocab,
                                   ds4_think_mode   think_mode,
                                   token_vec       *out);
#ifdef DS4_HAS_DEEPSEEK41_GPU
static uint64_t ds41_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end);
static int ds41_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
        char *err, size_t errlen);
static int ds41_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
        const int *tokens, uint32_t n_tokens, uint32_t layer_start, uint32_t layer_end,
        bool *changed, char *err, size_t errlen);
static uint32_t ds41_state_spans(ds41_gpu_graph *g, uint32_t pos,
                                 ds41_state_span spans[54]);
static uint64_t ds41_payload_body_bytes(ds41_gpu_graph *g, uint32_t pos, uint32_t tag);
static int ds41_span_write(FILE *fp, const ds41_state_span *sp, uint32_t tag, uint8_t *buf,
                           char *err, size_t errlen);
static int ds41_span_read(FILE *fp, const ds41_state_span *sp, uint32_t tag, uint8_t *buf,
                          uint64_t *remaining, char *err, size_t errlen);
static bool ds41_graph_is_stage(const ds41_gpu_graph *g);
static int ds41_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
static int ds41_load_payload(ds4_session *s, FILE *fp, const uint32_t *h,
                              uint64_t remaining, char *err, size_t errlen);
static uint64_t ds41_family_payload_bytes(ds4_session *s);
static int ds41_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
static int ds41_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen);
#endif
#ifndef DS4_NO_GPU
static int ds41_family_collect_imatrix(ds4_engine *e, char *dataset, size_t dataset_len,
                                       const char *dataset_path, const char *output_path,
                                       int ctx_size, int max_prompts, int max_tokens,
                                       int min_expert_samples);
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_engine_is_stage(const ds4_engine *e);
static bool ds41_engine_shares_workspace(const ds4_engine *e);
static uint64_t ds41_engine_sessions_bytes(const ds4_engine *e, uint32_t ctx, uint32_t sessions);
static bool ds41_memory_admit_for_host(ds4_engine *e, uint64_t graph_bytes,
                                      bool fit_cache, uint64_t host,
                                      uint64_t recommended, uint64_t wired_limit);
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_family_residual_hash(ds4_session *s, uint64_t *hash);
static int ds41_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size);
static bool g_ds41_engram_remote_emitted[2];
#if defined(__APPLE__) && !defined(DS4_NO_GPU) && defined(DS4_HAS_DEEPSEEK41_GPU)
static int ds41_family_draft_tokens(ds4_engine *e);
static int ds41_tp_draft_tokens(const ds4_engine *e);
static bool ds41_tp_verifier(const ds4_engine *e);
static int ds41_alone_draft_tokens(const ds4_engine *e);
static void ds41_engram_gpu_prepare_admitted(const ds4_model *m, const ds41_gpu_graph *g);
static void ds41_engram_gpu_prepare_admitted_model(const ds4_model *m);
static void ds41_engram_gpu_prepare_model(const ds4_engine *e);
static const uint8_t *ds41_engram_resident_map(const ds4_model *m, uint32_t table, uint64_t offset, uint32_t rows);
#if defined(__APPLE__)
static int ds41_stage_verify(ds4_session *s, const int *tokens, uint32_t n, uint32_t pos0, uint32_t layer_start,
                             uint32_t layer_end, const float *input_hc, float *output_hc, bool output_logits,
                             float *logits, char *err, size_t errlen);
#endif
#endif
static void ds41_family_release(ds4_session *s);
#endif
#endif
static int ds41_family_set_power(ds4_session *s, int power_percent);
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_stage_reset(ds4_session *s, char *err, size_t errlen);
static int ds41_family_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                    float *logits, char *err, size_t errlen);
static int ds41_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen);
static int ds41_family_stage_set_position(ds4_session *s, uint32_t pos);
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static void ds41_family_sync_images(ds4_session *s, const ds4_vision_span *images,
                                    size_t image_count);
#endif
#ifdef DS4_NO_GPU
#else
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
#endif
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen);
#endif
static void ds41_family_vision_bind(ds4_engine *e);
#endif
static bool ds41_family_check(ds4_engine *e, const ds4_engine_options *opt,
                              const ds4_gpu_config *gpu_cfg, const ds4_family_load *load);
static bool ds41_family_check_weights(const ds4_engine *e);
static int ds41_family_prepare(ds4_engine *e, const ds4_engine_options *opt,
                               const ds4_family_load *load);
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_family_gpu_admit(ds4_engine *e, const ds4_engine_options *opt);
static int ds41_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                               char *err, size_t errlen);
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_sessions_batch_supported(ds4_decode_item *items, int count,
                                          const ds4_engine *e);
static bool ds41_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths);
static bool ds41_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_batch_paths *paths);
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
#else
static bool ds41_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths);
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_mixed_batch_supported(ds4_decode_item *items, int count,
                                       ds4_session *prefill, const ds4_tokens *prompt);
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_batch_mixed(ds4_decode_item *items, int count, ds4_session *prefill,
                                   const ds4_tokens *prefill_prompt, char *err, size_t errlen);
#endif
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_DEEPSEEK41_GPU)
static bool ds41_family_checkpoint_current(const ds4_session *s);
#endif

bool ds41_kv_source(uint32_t il) {
    return il == 2 || il == 8 || il == 14 || il == 20;
}

bool ds41_index_source(uint32_t il) {
    return ds41_kv_source(il) || il == 24 || il == 28 || il == 32 || il == 36;
}

bool ds41_engram_layer(uint32_t il) {
    return il == 1 || il == 14;
}

static DS4_MAYBE_UNUSED uint32_t ds41_kv_owner(uint32_t il) {
    return il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
}

bool ds41_stage_boundary(uint32_t il) {
    return il == 0 || il == 1 || il == 2 || il == 8 || il == 14 || il == 20;
}

static void ds41_tp_heads(uint32_t rank, uint32_t world, uint32_t *head0, uint32_t *n_heads) {
    *head0 = 0;
    *n_heads = DS4_N_HEAD;
    if (world <= 1u || rank >= world || ds4_tp_decode_heads(rank, world, head0, n_heads)) return;
    ds4_tp_dense_split_every_rank(rank, world, DS4_N_HEAD, DS4_N_HEAD / DS4_N_OUT_GROUP,
                                  head0, n_heads);
}

static DS4_MAYBE_UNUSED bool ds41_family_tp_attention_cut(const ds4_engine *e, uint32_t rank,
                                                          uint32_t world, uint32_t *head0,
                                                          uint32_t *n_heads, uint32_t *total,
                                                          uint32_t *block) {
    (void)e;
    if (world < 2u || rank >= world || DS4_N_OUT_GROUP == 0) return false;
    ds41_tp_heads(rank, world, head0, n_heads);
    *total = DS4_N_HEAD;
    *block = DS4_N_HEAD / DS4_N_OUT_GROUP;
    return true;
}

#ifdef DS4_HAS_DEEPSEEK41_GPU
static void ds41_family_tp_decode_heads_moved(ds4_session *s) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (s->ds41_graph_ready && g->tp_world > 1u)
        ds41_tp_heads(g->tp_rank, g->tp_world, &g->tp_head0, &g->tp_heads);
}
#endif

static DS4_MAYBE_UNUSED uint32_t ds41_layer_comp_rows(uint32_t il, uint32_t pos) {
    if (!ds41_kv_source(il)) return 0;
    return pos / (ds41_kv_owner(il) < 3 ? 2u : 1u);
}

static bool ds41_layer_payload_tensor_bytes(uint32_t il, uint32_t raw_live,
                                            uint32_t n_comp, uint32_t n_index,
                                            bool packed, uint64_t *out) {
#ifdef DS4_NO_GPU
    (void)packed;
    const uint64_t window_row = 512u * sizeof(float), comp_row = 512u * sizeof(float),
                   index_row = 128u * sizeof(float);
#else
    const uint64_t window_row = packed ? ds4_kvpack_row_bytes(DS4_GPU_ACT_FP8_E8M0, 512u) : 512u * sizeof(float);
    const uint64_t comp_row = packed ? ds4_kvpack_row_bytes(DS4_GPU_ACT_FP4_E4M3, 512u) : 512u * sizeof(float);
    const uint64_t index_row = packed ? ds4_kvpack_row_bytes(DS4_GPU_ACT_FP4_E8M0, 128u) : 128u * sizeof(float);
#endif
    uint64_t bytes = (uint64_t)raw_live * window_row;
    if (ds41_kv_source(il)) {
        bytes += (uint64_t)n_comp * comp_row;
        bytes += (uint64_t)n_index * index_row;
        if (ds41_kv_owner(il) < 3) bytes += 2u * 512u * sizeof(float);
    } else if (n_comp || n_index) {
        return false;
    }
    *out = bytes;
    return true;
}

static DS4_MAYBE_UNUSED bool ds41_slice_uses_owner(uint32_t start, uint32_t end, uint32_t owner) {
    for (uint32_t il = start < 2 ? 2 : start; il <= end; il++)
        if (ds41_kv_owner(il) == owner) return true;
    return false;
}

static void config_validate_deepseek41_model(const ds4_model *m) {
    g_ds4_shape = DS4_SHAPE_FLASH41;
    memset(g_ds4_compress_ratios, 0, sizeof(g_ds4_compress_ratios));
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        g_ds4_compress_ratios[il] = ds4_expected_layer_compress_ratio(il);
    const struct { const char *key; uint32_t value; } ints[] = {
        {"vocab_size", DS4_N_VOCAB}, {"hidden_size", DS4_N_EMBD},
        {"moe_intermediate_size", DS4_N_FF_EXP}, {"num_hidden_layers", DS4_N_LAYER},
        {"num_attention_heads", DS4_N_HEAD}, {"num_key_value_heads", DS4_N_HEAD_KV},
        {"head_dim", DS4_N_HEAD_DIM}, {"qk_rope_head_dim", DS4_N_ROT},
        {"q_lora_rank", DS4_N_LORA_Q}, {"o_lora_rank", DS4_N_LORA_O},
        {"o_groups", DS4_N_OUT_GROUP}, {"n_routed_experts", DS4_N_EXPERT},
        {"n_shared_experts", DS4_N_EXPERT_SHARED},
        {"num_experts_per_tok", DS4_N_EXPERT_USED},
        {"max_position_embeddings", 1048576}, {"sliding_window", DS4_N_SWA},
        {"index_n_heads", DS4_N_INDEXER_HEAD},
        {"index_head_dim", DS4_N_INDEXER_HEAD_DIM}, {"index_topk", DS4_N_INDEXER_TOP_K},
        {"candidate_source_layer_id", 20}, {"candidate_topk_blocks", 2048},
        {"candidate_block_size", 8}, {"hc_mult", DS4_N_HC},
        {"hc_sinkhorn_iters", DS4_N_HC_SINKHORN_ITER},
        {"rope_theta", 10000}, {"compress_rope_theta", 160000},
        {"engram.compressed_vocab_size", 99092},
    };
    for (size_t i = 0; i < sizeof(ints) / sizeof(ints[0]); i++) {
        char key[128];
        snprintf(key, sizeof(key), "deepseek41.%s", ints[i].key);
        config_expect_u32(key, required_u32(m, key), ints[i].value);
    }
    const struct { const char *key; float value; } floats[] = {
        {"rms_norm_eps", DS4_RMS_EPS}, {"hc_eps", DS4_HC_EPS},
        {"swiglu_limit", DS4_SWIGLU_CLAMP_EXP},
        {"routed_scaling_factor", DS4_EXPERT_WEIGHT_SCALE},
        {"rope_scaling.factor", DS4_ROPE_SCALE_FACTOR},
        {"rope_scaling.beta_fast", DS4_ROPE_YARN_BETA_FAST},
        {"rope_scaling.beta_slow", DS4_ROPE_YARN_BETA_SLOW},
        {"rope_scaling.original_max_position_embeddings", DS4_ROPE_ORIG_CTX},
    };
    for (size_t i = 0; i < sizeof(floats) / sizeof(floats[0]); i++) {
        char key[128];
        snprintf(key, sizeof(key), "deepseek41.%s", floats[i].key);
        config_expect_epsilon(key, required_f32(m, key), floats[i].value);
    }
    const struct { const char *key, *value; } strings[] = {
        {"deepseek41.scoring_func", "sqrtsoftplus"},
        {"deepseek41.hidden_act", "silu"},
        {"deepseek41.topk_method", "noaux_tc"},
        {"deepseek41.engram.encoding", "e4m3_e8m0_32_row264"},
    };
    for (size_t i = 0; i < sizeof(strings) / sizeof(strings[0]); i++) {
        ds4_str got = {0};
        if (!model_get_string(m, strings[i].key, &got) ||
            !ds4_streq(got, strings[i].value)) {
            fprintf(stderr, "ds4: unsupported %s\n", strings[i].key);
            exit(1);
        }
    }
    config_expect_bool("deepseek41.norm_topk_prob",
                       required_bool(m, "deepseek41.norm_topk_prob"), true);
    const uint32_t kv[] = {2, 8, 14, 20}, index[] = {2, 8, 14, 20, 24, 28, 32, 36};
    const uint32_t engram[] = {1, 14}, rows[] = {384006168, 384016682};
    config_expect_u32_array(m, "deepseek41.kv_source_layer_ids", kv, 4);
    config_expect_u32_array(m, "deepseek41.index_source_layer_ids", index, 8);
    config_expect_u32_array(m, "deepseek41.engram.layer_ids", engram, 2);
    config_expect_u32_array(m, "deepseek41.engram.rows", rows, 2);
    config_expect_u32_array(m, "deepseek41.compress_ratios", g_ds4_compress_ratios,
                            DS4_N_LAYER);
    for (uint32_t i = 0; i < 2; i++) {
        ds4_tensor *t = required_tensorf(m, "blk.%u.engram_embd.weight", engram[i]);
        tensor_expect_layout(t, DS4_TENSOR_I8, 2, 264, rows[i], 0);
        if (t->abs_offset < m->size) ds4_die("Engram table is still mapped");
    }
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static ds4_context_memory ds41_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                    bool ssd_streaming) {
    (void)prefill_chunk; (void)ssd_streaming;
    return ds41_graph_memory(ctx);
}
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
#define DS41_CARRY_ROWS(X) \
    X(residual, DS4_N_HC * DS4_N_EMBD, DS4_V41_CARRY_BF16) \
    X(pre, DS4_N_HC, DS4_V41_CARRY_F32) X(ffn_split, 24, DS4_V41_CARRY_F32) \
    X(selected_comp, DS4_N_INDEXER_TOP_K, DS4_V41_CARRY_F32) \
    X(block_mask, g->layer_end >= 20u ? (g->ctx + 7u) / 8u : 1u, DS4_V41_CARRY_MASK)

static uint32_t ds41_prefill_limit(uint32_t ctx) {
    const uint32_t limit = ctx < 8192u || getenv("DS4_METAL_DISABLE_V41_WIDE_CHUNK") ? 2048u :
        (ctx < 16384u || getenv("DS4_METAL_DISABLE_V41_8K_CHUNK")) ? 4096u : DS41_PREFILL_CAP;
    return ctx < limit ? ctx : limit;
}

static uint32_t ds41_carry_words(uint32_t width, uint32_t format, bool compact) {
    if (!compact || format == DS4_V41_CARRY_F32) return width;
    return format == DS4_V41_CARRY_BF16 ? (width + 1u) / 2u : (width + 31u) / 32u;
}

static uint32_t ds41_carry_cap(uint32_t ctx) {
    const bool compact = !getenv("DS4_METAL_DISABLE_V41_COMPACT_CARRY");
    const uint64_t row_bytes = ((uint64_t)ds41_carry_words(DS4_N_HC * DS4_N_EMBD,
        DS4_V41_CARRY_BF16, compact) + DS4_N_HC + 24u + DS4_N_INDEXER_TOP_K +
        ds41_carry_words((ctx + 7u) / 8u, DS4_V41_CARRY_MASK, compact)) * sizeof(float);
    uint64_t cap = (UINT64_C(3) << 30) / row_bytes;
    if (cap > 32768u) cap = 32768u;
    if (cap > ctx) cap = ctx;
    const uint32_t chunk = ds41_prefill_limit(ctx);
    if (!chunk) return 0;
    cap -= cap % 2048u;
    return cap > chunk ? (uint32_t)cap : 0;
}

static bool ds41_read_array(const ds4_model *m, const char *key, uint32_t type,
                            uint64_t count, void *out, size_t bytes) {
    ds4_array_ref arr;
    if (!model_get_array(m, key, &arr) || arr.type != type || arr.len != count) return false;
    ds4_cursor c = cursor_at(m, arr.data_pos);
    return cursor_read(&c, out, bytes);
}

enum { DS41_SESSION_MAX_ROWS = 48 };
_Static_assert(DS4_TP_BATCH_MAX_ROWS <= DS41_SESSION_MAX_ROWS,
               "V4.1 session batch limit must cover DS4_TP_BATCH_MAX_ROWS");

static uint64_t ds41_dspark_state_bytes(bool verify_rows) {
    const uint64_t D = DS4_N_HEAD_DIM, V = DS4_N_VOCAB;
    const uint64_t R = DS41_DSPARK_VERIFY_MAX;
    const uint64_t A = DS41_SESSION_MAX_ROWS > R ? DS41_SESSION_MAX_ROWS : R;
    const uint64_t verify = verify_rows ? (R * (46u * D + V) + A) * sizeof(float) : 0u;
    return sizeof(ds41_dspark_state) + verify;
}

static uint64_t ds41_dfly_state_bytes(const ds41_dfly_weights *dw) {
    if (!dw) return 0u;
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM, NH = DS4_N_HEAD, V = DS4_N_VOCAB;
    const uint64_t B = dw->block_size, R = DS41_DSPARK_VERIFY_MAX, F = sizeof(float);
    const uint64_t ctx_max = 128u + DS4_N_INDEXER_TOP_K;
    return sizeof(ds41_dfly_state) +
        R * E * F +
        DS41_DFLY_LAYERS * R * DS4_N_INDEXER_TOP_K * sizeof(int32_t) +
        ctx_max * D * sizeof(uint16_t) +
        B * D * F +
        B * E * F +
        (2u * E + 5u * E + DS4_N_LORA_Q + 2u * NH * D + DS4_N_OUT_GROUP * DS4_N_LORA_O + E + NH + V) * F +
        B * sizeof(int32_t) +
        B * sizeof(float) +
        16u +
        ((V + 4095u) / 4096u) * 16u;
}

static bool ds4_dsv41_w10_on(void) {
    const char *v = getenv("DS4_DSV41_W10");
    return !(v && v[0] && strcmp(v, "0") == 0);
}

typedef struct {
    const ds41_dfly_state *df;
    float *dst;
    const float *src;
    size_t bytes;
} ds41_w10_pending_logits;

static pthread_mutex_t g_ds41_w10_keep_lock = PTHREAD_MUTEX_INITIALIZER;
static ds41_w10_pending_logits g_ds41_w10_keep_slots[64];

static void ds41_w10_defer_keep_logits(const ds41_dfly_state *df, float *dst, const float *src, size_t bytes) {
    if (!df || !dst || !src || !bytes) return;
    pthread_mutex_lock(&g_ds41_w10_keep_lock);
    int slot = -1;
    for (int i = 0; i < 64; i++) {
        if (g_ds41_w10_keep_slots[i].df == df) { slot = i; break; }
        if (slot < 0 && !g_ds41_w10_keep_slots[i].df) slot = i;
    }
    if (slot >= 0) {
        g_ds41_w10_keep_slots[slot] = (ds41_w10_pending_logits){ .df = df, .dst = dst, .src = src, .bytes = bytes };
        pthread_mutex_unlock(&g_ds41_w10_keep_lock);
        return;
    }
    pthread_mutex_unlock(&g_ds41_w10_keep_lock);
    memcpy(dst, src, bytes);
}

static void ds41_w10_drain_keep_logits(const ds41_dfly_state *df, bool drop_only) {
    if (!df) return;
    ds41_w10_pending_logits pending = {0};
    pthread_mutex_lock(&g_ds41_w10_keep_lock);
    for (int i = 0; i < 64; i++) {
        if (g_ds41_w10_keep_slots[i].df == df) {
            pending = g_ds41_w10_keep_slots[i];
            memset(&g_ds41_w10_keep_slots[i], 0, sizeof(g_ds41_w10_keep_slots[i]));
            break;
        }
    }
    pthread_mutex_unlock(&g_ds41_w10_keep_lock);
    if (!drop_only && pending.dst && pending.src && pending.bytes) {
        memcpy(pending.dst, pending.src, pending.bytes);
    }
}

static void ds41_dfly_reset(ds41_dfly_state *df) {
    if (!df) return;
    ds41_w10_drain_keep_logits(df, false);
    if (df->keep_pending) {
        df->keep_pending = false;
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) (void)ds4_gpu_synchronize();
    }
    df->hid_pos0 = df->hid_rows = 0;
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
        df->sel_pos0[k] = 0;
        df->sel_rows[k] = 0;
        df->sel_top[k] = 0;
    }
    df->last_draft_rows = 0;
    memset(df->adapt_hist, 0, sizeof(df->adapt_hist));
    df->adapt_at = 0;
}

static void ds41_dfly_free(ds41_dfly_state *df) {
    if (!df) return;
    ds41_w10_drain_keep_logits(df, true);
    if (df->keep_pending) {
        df->keep_pending = false;
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) (void)ds4_gpu_synchronize();
    }
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) ds4_gpu_tensor_free(df->sel[k]);
    ds4_gpu_tensor *t[] = {
        df->prev_hidden, df->ctx_kv_f16, df->ac_block_kv, df->h_final, df->cat, df->ac_emb,
        df->ac_mlp_gate, df->ac_mlp_up, df->ac_mlp_mid, df->ac_mlp_out, df->ac_q_a, df->ac_q,
        df->ac_heads, df->ac_low, df->ac_attn_out, df->ac_gate, df->ac_chain, df->ac_probs,
        df->ac_stop, df->argmax_tmp, df->logits_one,
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
    if (df->draft_batch) {
#define DS41_DFLY_FREE(name, width) ds4_gpu_tensor_free(df->draft_batch->name);
        DS41_PREFILL_ROWS(DS41_DFLY_FREE)
#undef DS41_DFLY_FREE
        free(df->draft_batch);
    }
    free(df->draft_rows);
    free(df);
}

static ds41_dfly_state *ds41_dfly_alloc(const ds41_dfly_weights *dw, const ds4_model *dm) {
    if (!dw || !dm) return NULL;
    ds41_dfly_state *df = calloc(1, sizeof(*df));
    if (!df) return NULL;
    df->dw = dw;
    df->dm = dm;
    df->block = dw->block_size;
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM, NH = DS4_N_HEAD, V = DS4_N_VOCAB;
    const uint64_t B = dw->block_size, R = DS41_DSPARK_VERIFY_MAX, F = sizeof(float);
    const uint64_t ctx_max = 128u + DS4_N_INDEXER_TOP_K;
    bool ok = (df->prev_hidden = ds4_gpu_tensor_alloc(R * E * F)) != NULL &&
        (df->ctx_kv_f16 = ds4_gpu_tensor_alloc(ctx_max * D * sizeof(uint16_t))) != NULL &&
        (df->ac_block_kv = ds4_gpu_tensor_alloc(B * D * F)) != NULL &&
        (df->h_final = ds4_gpu_tensor_alloc(B * E * F)) != NULL &&
        (df->cat = ds4_gpu_tensor_alloc(2u * E * F)) != NULL &&
        (df->ac_emb = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_mlp_gate = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_mlp_up = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_mlp_mid = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_mlp_out = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_q_a = ds4_gpu_tensor_alloc(DS4_N_LORA_Q * F)) != NULL &&
        (df->ac_q = ds4_gpu_tensor_alloc(NH * D * F)) != NULL &&
        (df->ac_heads = ds4_gpu_tensor_alloc(NH * D * F)) != NULL &&
        (df->ac_low = ds4_gpu_tensor_alloc((uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O * F)) != NULL &&
        (df->ac_attn_out = ds4_gpu_tensor_alloc(E * F)) != NULL &&
        (df->ac_gate = ds4_gpu_tensor_alloc(NH * F)) != NULL &&
        (df->ac_chain = ds4_gpu_tensor_alloc(B * sizeof(int32_t))) != NULL &&
        (df->ac_probs = ds4_gpu_tensor_alloc(B * sizeof(float))) != NULL &&
        (df->ac_stop = ds4_gpu_tensor_alloc(16u)) != NULL &&
        (df->argmax_tmp = ds4_gpu_tensor_alloc(((V + 4095u) / 4096u) * 16u)) != NULL &&
        (df->logits_one = ds4_gpu_tensor_alloc(V * F)) != NULL;
    for (uint32_t k = 0; ok && k < DS41_DFLY_LAYERS; k++)
        ok = (df->sel[k] = ds4_gpu_tensor_alloc(R * DS4_N_INDEXER_TOP_K * sizeof(int32_t))) != NULL;
    if (!ok) {
        ds41_dfly_free(df);
        return NULL;
    }
    ds41_dfly_reset(df);
    return df;
}

static bool ds41_dfly_prepare_rows(ds41_gpu_graph *g) {
    ds41_dfly_state *df = g->dfly;
    if (!df) return true;
    const uint32_t rows = df->block;
    if (!rows || rows > g->prefill_cap) return true;
    if (rows > DS41_DSPARK_VERIFY_MAX) return false;
    df->draft_batch = calloc(1, sizeof(*df->draft_batch));
    df->draft_rows = calloc(rows, sizeof(*df->draft_rows));
    if (!df->draft_batch || !df->draft_rows) return false;
#define DS41_DFLY_VIEW(name, width) \
    if (!(df->draft_batch->name = ds4_gpu_tensor_view(g->batch.name, 0, \
            (uint64_t)rows * (width) * sizeof(float)))) return false; \
    for (uint32_t i = 0; i < rows; i++) df->draft_rows[i].name = g->rows_view[i].name;
    DS41_PREFILL_ROWS(DS41_DFLY_VIEW)
#undef DS41_DFLY_VIEW
    for (uint32_t i = 0; i < rows; i++) {
        ds41_gpu_graph *r = &df->draft_rows[i];
        r->ctx = g->ctx;
        r->layer_start = g->layer_start;
        r->layer_end = g->layer_end;
        r->defer_pre = true;
        r->tp_world = 1;
        r->tp_heads = DS4_N_HEAD;
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (rows >= 2u && df->dw && df->dm && df->dm->map && !g->quality && !g->streaming) {
        const ds4_layer_weights *l0 = &df->dw->block[0];
        if (l0->ffn_gate_exps && l0->ffn_up_exps && l0->ffn_down_exps &&
            df->dw->n_expert > 0u && df->dw->n_expert_used > 0u) {
            (void)ds4_gpu_tensor_fill_f32(df->draft_batch->selected, 0, rows * df->dw->n_expert_used);
            (void)ds4_gpu_tensor_fill_f32(df->draft_batch->route_weights, 0, rows * df->dw->n_expert_used);
            (void)ds4_gpu_tensor_fill_f32(df->draft_batch->norm, 0, rows * DS4_N_EMBD);
            (void)ds4_gpu_core_moe_tiled_tensor(df->draft_batch->routed, df->draft_batch->mid,
                df->dm->map, df->dm->size,
                l0->ffn_gate_exps->abs_offset, l0->ffn_up_exps->abs_offset, l0->ffn_down_exps->abs_offset,
                l0->ffn_gate_exps->type, l0->ffn_up_exps->type, l0->ffn_down_exps->type,
                DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, df->draft_batch->selected, df->draft_batch->route_weights,
                df->dw->n_expert, df->dw->n_expert_used, df->dw->clamp, 0u, df->draft_batch->norm, rows,
                DS4_GPU_MOE_SUM_F32);
            (void)ds4_gpu_synchronize();
        }
    }
#endif
    return true;
}

static int ds41_dfly_layer_slot(const ds41_dfly_state *df, uint32_t il) {
    if (!df || !df->dw) return -1;
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++)
        if (df->dw->target_layers[k] == il) return (int)k;
    return -1;
}

static bool ds41_dfly_capture_sel(ds41_gpu_graph *g, uint32_t il, const ds4_gpu_tensor *ids,
                                  uint32_t pos, uint32_t top) {
    ds41_dfly_state *df = g->dfly;
    const int k = ds41_dfly_layer_slot(df, il);
    if (k < 0 || !ids || !top || top > DS4_N_INDEXER_TOP_K) return true;
    uint32_t slot = 0u;
    if (g->dspark && g->dspark->verifying && pos >= g->dspark->verify_pos &&
        pos - g->dspark->verify_pos < DS41_DSPARK_VERIFY_MAX) {
        slot = pos - g->dspark->verify_pos;
        if (slot == 0u || df->sel_pos0[k] != g->dspark->verify_pos) {
            df->sel_pos0[k] = g->dspark->verify_pos;
            df->sel_rows[k] = 0u;
        }
        if (slot + 1u > df->sel_rows[k]) df->sel_rows[k] = slot + 1u;
    } else {
        df->sel_pos0[k] = pos;
        df->sel_rows[k] = 1u;
    }
    df->sel_top[k] = top;
    const uint64_t stride = (uint64_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t);
    return ds4_gpu_tensor_copy(df->sel[k], (uint64_t)slot * stride, ids, 0,
                               (uint64_t)top * sizeof(int32_t)) != 0;
}

static bool ds41_dfly_capture_sel_rows(ds41_gpu_graph *g, uint32_t il, const ds4_gpu_tensor *ids,
                                       uint32_t pos0, uint32_t rows) {
    ds41_dfly_state *df = g->dfly;
    const int k = ds41_dfly_layer_slot(df, il);
    if (k < 0 || !ids || !rows || rows > DS41_DSPARK_VERIFY_MAX) return true;
    uint32_t slot = 0u;
    if (g->dspark && g->dspark->verifying && pos0 >= g->dspark->verify_pos &&
        pos0 - g->dspark->verify_pos + rows <= DS41_DSPARK_VERIFY_MAX) {
        slot = pos0 - g->dspark->verify_pos;
        if (slot == 0u || df->sel_pos0[k] != g->dspark->verify_pos) {
            df->sel_pos0[k] = g->dspark->verify_pos;
            df->sel_rows[k] = 0u;
        }
        if (slot + rows > df->sel_rows[k]) df->sel_rows[k] = slot + rows;
    } else {
        df->sel_pos0[k] = pos0;
        df->sel_rows[k] = rows;
    }
    df->sel_top[k] = DS4_N_INDEXER_TOP_K;
    const uint64_t stride = (uint64_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t);
    return ds4_gpu_tensor_copy(df->sel[k], (uint64_t)slot * stride, ids, 0,
                               (uint64_t)rows * stride) != 0;
}

static bool ds41_dfly_capture_hidden(ds41_gpu_graph *g, const ds4_gpu_tensor *norm, uint32_t pos) {
    ds41_dfly_state *df = g->dfly;
    if (!df || !df->dw || !norm) return true;
    uint32_t slot = 0u;
    if (g->dspark && g->dspark->verifying && pos >= g->dspark->verify_pos &&
        pos - g->dspark->verify_pos < DS41_DSPARK_VERIFY_MAX) {
        slot = pos - g->dspark->verify_pos;
        if (slot == 0u || df->hid_pos0 != g->dspark->verify_pos) {
            df->hid_pos0 = g->dspark->verify_pos;
            df->hid_rows = 0u;
        }
        if (slot + 1u > df->hid_rows) df->hid_rows = slot + 1u;
    } else {
        df->hid_pos0 = pos;
        df->hid_rows = 1u;
    }
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_copy(df->prev_hidden, (uint64_t)slot * row, norm, 0, row) != 0;
}

static bool ds41_dfly_capture_hidden_rows(ds41_gpu_graph *g, const ds4_gpu_tensor *norm,
                                          uint32_t pos0, uint32_t rows) {
    ds41_dfly_state *df = g->dfly;
    if (!df || !df->dw || !norm || !rows || rows > DS41_DSPARK_VERIFY_MAX) return true;
    uint32_t slot = 0u;
    if (g->dspark && g->dspark->verifying && pos0 >= g->dspark->verify_pos &&
        pos0 - g->dspark->verify_pos + rows <= DS41_DSPARK_VERIFY_MAX) {
        slot = pos0 - g->dspark->verify_pos;
        if (slot == 0u || df->hid_pos0 != g->dspark->verify_pos) {
            df->hid_pos0 = g->dspark->verify_pos;
            df->hid_rows = 0u;
        }
        if (slot + rows > df->hid_rows) df->hid_rows = slot + rows;
    } else {
        df->hid_pos0 = pos0;
        df->hid_rows = rows;
    }
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_copy(df->prev_hidden, (uint64_t)slot * row, norm, 0,
                               (uint64_t)rows * row) != 0;
}

static void ds41_dspark_reset(ds41_dspark_state *ds) {
    if (!ds) return;
    ds->verifying = false;
    ds->save_rows = 0;
    ds->stage_rows = 0;
}

static void ds41_dspark_free(ds41_dspark_state *ds) {
    if (!ds) return;
    ds4_gpu_tensor *t[] = {ds->win_save, ds->pair_save, ds->verify_logits, ds->verify_argmax};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) ds4_gpu_tensor_free(t[i]);
    free(ds);
}

static ds41_dspark_state *ds41_dspark_alloc(bool verify_rows) {
    ds41_dspark_state *ds = calloc(1, sizeof(*ds));
    if (!ds) return NULL;
    if (!verify_rows) return ds;
    const uint64_t R = DS41_DSPARK_VERIFY_MAX, D = DS4_N_HEAD_DIM, V = DS4_N_VOCAB, F = sizeof(float);
    const uint64_t A = DS41_SESSION_MAX_ROWS > R ? DS41_SESSION_MAX_ROWS : R;
    if ((ds->win_save = ds4_gpu_tensor_alloc(40u * R * D * F)) &&
        (ds->pair_save = ds4_gpu_tensor_alloc(R * 3u * 2u * D * F)) &&
        (ds->verify_logits = ds4_gpu_tensor_alloc(R * V * F)) &&
        (ds->verify_argmax = ds4_gpu_tensor_alloc(A * sizeof(int32_t)))) return ds;
    ds41_dspark_free(ds);
    return NULL;
}

void ds41_graph_free(ds41_gpu_graph *g) {
    if (!g) return;
    ds41_engram_carry_drop(g);
    ds4_engram_reader_free(g->engram_reader);
    g->engram_reader = NULL;
    ds41_dspark_free(g->dspark);
    g->dspark = NULL;
    ds41_dfly_free(g->dfly);
    g->dfly = NULL;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    ds4_gpu_decode_graphs_invalidate();
#endif
    ds4_gpu_tensor_free(g->tp_logits_half);
    ds4_gpu_tensor_free(g->tp_bounce_in);
    ds4_gpu_tensor_free(g->steer.dirs);
    ds4_gpu_tensor_free(g->rows_raw_in);
    ds4_gpu_tensor_free(g->rows_end);
    ds4_gpu_tensor_free(g->rows_gather_out);
    ds4_gpu_tensor_free(g->rows_gather_in);
    ds4_gpu_tensor_free(g->rows_partial_in);
    ds4_gpu_tensor_free(g->rows_wire_out);
    ds4_gpu_tensor_free(g->rows_wire_in);
    for (uint32_t i = 0; i < 4; i++) {
        ds4_gpu_tensor_free(g->rows_cache_out[i]);
        ds4_gpu_tensor_free(g->rows_cache_in[i]);
    }
    free(g->rows_trail);
    for (uint32_t i = 0; g->rows_view && i < g->prefill_cap; i++) {
#define DS41_ROW_FREE(name, count) ds4_gpu_tensor_free(g->rows_view[i].name);
        DS41_PREFILL_ROWS(DS41_ROW_FREE)
#undef DS41_ROW_FREE
    }
    ds4_gpu_tensor_free(g->norm_h);
    ds4_gpu_tensor_free(g->qr_h);
    if (g->prefill_alias) {
#define DS41_ALIAS_FREE(name, count) ds4_gpu_tensor_free(g->batch.name); g->batch.name = NULL;
        DS41_PREFILL_ALIASES(DS41_ALIAS_FREE)
#undef DS41_ALIAS_FREE
    }
    ds41_workspace_release(g, !g->workspace_borrowed);
    for (uint32_t i = 0; i < 2; i++) {
        ds4_engram_table_close(&g->table[i]);
        ds4_gpu_tensor_free(g->engram_q_norm[i]);
        ds4_gpu_tensor_free(g->engram_k_norm[i]);
    }
    for (uint32_t i = 0; i < 40; i++) ds4_gpu_tensor_free(g->window[i]);
    for (uint32_t i = 0; i < 4; i++) {
        ds4_gpu_tensor_free(g->compressed[i]);
        ds4_gpu_tensor_free(g->index_cache[i]);
        ds4_gpu_tensor_free(g->previous_kv[i]);
        ds4_gpu_tensor_free(g->previous_score[i]);
    }
    for (uint32_t i = 0; i < 2; i++) ds4_gpu_tensor_free(g->engram_table_rows[i]);
#define DS41_FREE(name, count) ds4_gpu_tensor_free(g->name);
    DS41_SCRATCH(DS41_FREE)
#undef DS41_FREE
    free(g->token_map);
    free(g->prefill_ids);
    free(g->prefill_ids_next);
    free(g->rows_view);
    ds4_gpu_tensor_free(g->prefill_tokens);
    memset(g, 0, sizeof(*g));
    g->table[0].fd = g->table[1].fd = -1;
}

DS4_MAYBE_UNUSED static bool ds41_kv_packed(void) {
    static int packed = -1;
    if (packed < 0) {
        const char *e = getenv("DS4_METAL_V41_KV_F32");
        packed = !(e && e[0] && strcmp(e, "0") != 0);
    }
    return packed != 0;
}

DS4_MAYBE_UNUSED static uint32_t ds41_comp_format(void) {
    return ds41_kv_packed() ? DS4_GPU_COMP_KV_FP4_E4M3 : DS4_GPU_COMP_KV_F32;
}

DS4_MAYBE_UNUSED static uint32_t ds41_key_format(void) {
    return ds41_kv_packed() ? DS4_GPU_INDEX_KEYS_FP4_E8M0 : DS4_GPU_INDEX_KEYS_F32;
}

DS4_MAYBE_UNUSED static uint64_t ds41_comp_row_bytes(void) {
    return ds41_kv_packed() ? DS4_GPU_FP4_E4M3_ROW512_BYTES : 512u * sizeof(float);
}

DS4_MAYBE_UNUSED static uint64_t ds41_key_row_bytes(void) {
    return ds41_kv_packed() ? DS4_GPU_FP4_E8M0_ROW128_BYTES : 128u * sizeof(float);
}

static uint32_t ds41_comp_cap_rows(uint32_t ctx, uint32_t owner) {
    return ctx / (owner < 3u ? 2u : 1u) + 1u;
}

static uint32_t ds41_comp_f16_cap(void) {
    static uint32_t cap;
    if (!cap) {
        const char *e = getenv("DS4_METAL_V41_COMP_F16_ROWS");
        const unsigned long rows = e && *e ? strtoul(e, NULL, 10) : 0;
        cap = rows && rows < UINT32_MAX ? (uint32_t)rows : UINT32_MAX;
    }
    return cap;
}

DS4_MAYBE_UNUSED static uint32_t ds41_comp_f16_rows(const ds41_gpu_graph *g) {
    uint32_t rows = 0;
    for (uint32_t owner = 0; owner < 4; owner++)
        if (ds41_slice_uses_owner(g->layer_start, g->layer_end, owner) && rows < ds41_comp_cap_rows(g->ctx, owner))
            rows = ds41_comp_cap_rows(g->ctx, owner);
    return rows < ds41_comp_f16_cap() ? rows : ds41_comp_f16_cap();
}

DS4_MAYBE_UNUSED static bool ds41_store_rows(ds4_gpu_tensor *src, uint32_t width, uint32_t rows,
                                             ds4_gpu_activation_format format,
                                             ds4_gpu_tensor *dst, uint32_t first) {
    if (ds41_kv_packed()) return ds4_gpu_core_quantize_pack(src, width, rows, format, dst, first);
    return ds4_gpu_core_quantize(src, width, rows, format) &&
           ds4_gpu_tensor_copy(dst, (uint64_t)first * width * sizeof(float), src, 0,
                               (uint64_t)rows * width * sizeof(float));
}

static void ds41_shape_of(ds41_gpu_graph *g, uint32_t ctx, uint32_t start, uint32_t end) {
    g->ctx = ctx;
    g->layer_start = start;
    g->layer_end = end;
    g->prefill_cap = ds41_prefill_limit(ctx);
    g->carry_cap = ds41_carry_cap(ctx);
    g->compact_carry = !getenv("DS4_METAL_DISABLE_V41_COMPACT_CARRY");
    g->prefill_alias = !getenv("DS4_METAL_DISABLE_V41_PREFILL_ALIAS");
}

static uint64_t ds41_packed_bytes(uint32_t prefill_cap) {
    return prefill_cap >= 512 ? (prefill_cap > 4096u ? UINT64_C(512) : UINT64_C(256)) * 1024 * 1024 : 0;
}

static uint64_t ds41_engram_rows_cap(const ds41_gpu_graph *g) {
    return g->carry_cap ? g->carry_cap : g->prefill_cap;
}

static uint64_t ds41_workspace_bytes(const ds41_gpu_graph *g) {
    uint64_t floats = 0;
#define DS41_WS_COUNT(name, count) floats += (uint64_t)(count) * g->prefill_cap;
    DS41_PREFILL_STORAGE(DS41_WS_COUNT)
    if (!g->prefill_alias) { DS41_PREFILL_ALIASES(DS41_WS_COUNT) }
#undef DS41_WS_COUNT
#define DS41_WS_CARRY_COUNT(name, count, format) \
    floats += (uint64_t)ds41_carry_words(count, format, g->compact_carry) * g->carry_cap;
    DS41_CARRY_ROWS(DS41_WS_CARRY_COUNT)
#undef DS41_WS_CARRY_COUNT
    floats += ds41_engram_rows_cap(g) * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM + ds41_engram_rows_cap(g);
    return floats * sizeof(float) + ds41_packed_bytes(g->prefill_cap);
}

static uint64_t ds41_workspace_slice_bytes(uint32_t ctx, uint32_t start, uint32_t end) {
    ds41_gpu_graph shape = {.ctx = ctx};
    ds41_shape_of(&shape, ctx, start, end);
    return ds41_workspace_bytes(&shape);
}

static bool ds41_workspace_fits(const ds41_gpu_graph *ws, uint32_t ctx, uint32_t start, uint32_t end) {
    ds41_gpu_graph shape = {.ctx = ctx}, *g = &shape;
    ds41_shape_of(g, ctx, start, end);
    bool fits = ws->prefill_alias == g->prefill_alias && ws->compact_carry == g->compact_carry &&
        (!g->carry_cap || ws->carry_cap);
#define DS41_WS_FITS(name, count) \
    fits = fits && ds4_gpu_tensor_bytes(ws->batch.name) >= (uint64_t)(count) * g->prefill_cap * sizeof(float);
    DS41_PREFILL_STORAGE(DS41_WS_FITS)
    if (!g->prefill_alias) { DS41_PREFILL_ALIASES(DS41_WS_FITS) }
#undef DS41_WS_FITS
#define DS41_WS_CARRY_FITS(name, count, format) \
    fits = fits && (!g->carry_cap || ds4_gpu_tensor_bytes(ws->carry.name) >= \
        (uint64_t)ds41_carry_words(count, format, g->compact_carry) * g->carry_cap * sizeof(float));
    DS41_CARRY_ROWS(DS41_WS_CARRY_FITS)
#undef DS41_WS_CARRY_FITS
    return fits &&
        ds4_gpu_tensor_bytes(ws->engram_prefetch) >=
            ds41_engram_rows_cap(g) * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float) &&
        ds4_gpu_tensor_bytes(ws->engram_inv) >= ds41_engram_rows_cap(g) * sizeof(float);
}

static void ds41_workspace_release(ds41_gpu_graph *g, bool free_buffers) {
#define DS41_WS_RELEASE(name, count) \
    if (free_buffers) ds4_gpu_tensor_free(g->batch.name); \
    g->batch.name = NULL;
    DS41_PREFILL_STORAGE(DS41_WS_RELEASE)
    if (!g->prefill_alias) { DS41_PREFILL_ALIASES(DS41_WS_RELEASE) }
#undef DS41_WS_RELEASE
#define DS41_WS_CARRY_RELEASE(name, count, format) \
    if (free_buffers) ds4_gpu_tensor_free(g->carry.name); \
    g->carry.name = NULL;
    DS41_CARRY_ROWS(DS41_WS_CARRY_RELEASE)
#undef DS41_WS_CARRY_RELEASE
    if (free_buffers) {
        ds4_gpu_tensor_free(g->engram_prefetch);
        ds4_gpu_tensor_free(g->engram_inv);
    }
    g->engram_prefetch = NULL;
    g->engram_inv = NULL;
}

static void ds41_workspace_take(ds41_gpu_graph *dst, const ds41_gpu_graph *src) {
#define DS41_WS_TAKE(name, count) dst->batch.name = src->batch.name;
    DS41_PREFILL_STORAGE(DS41_WS_TAKE)
    if (!src->prefill_alias) { DS41_PREFILL_ALIASES(DS41_WS_TAKE) }
#undef DS41_WS_TAKE
#define DS41_WS_CARRY_TAKE(name, count, format) dst->carry.name = src->carry.name;
    DS41_CARRY_ROWS(DS41_WS_CARRY_TAKE)
#undef DS41_WS_CARRY_TAKE
    dst->engram_prefetch = src->engram_prefetch;
    dst->engram_inv = src->engram_inv;
}

static uint64_t ds41_graph_slice_bytes(uint32_t ctx, uint32_t start, uint32_t end) {
    ds41_gpu_graph shape = {.ctx = ctx};
    ds41_shape_of(&shape, ctx, start, end);
    const ds41_gpu_graph *g = &shape;
    uint64_t floats = (uint64_t)(end - start + 1u) * 128 * 512, cache_bytes = 0;
    for (uint32_t i = 0; i < 4; i++)
        if (ds41_slice_uses_owner(start, end, i)) {
            const uint64_t cap = ds41_comp_cap_rows(ctx, i);
            floats += 2u * 512u;
            cache_bytes += cap * (ds41_comp_row_bytes() + ds41_key_row_bytes());
        }
    for (uint32_t il = start; il <= end; il++)
        if (ds41_engram_layer(il)) floats += (uint64_t)2 * DS4_N_EMBD * DS4_N_HC;
#define DS41_COUNT(name, count) floats += (count);
    DS41_SCRATCH(DS41_COUNT)
#undef DS41_COUNT
#define DS41_BATCH_COUNT(name, count) floats += (uint64_t)(count) * g->prefill_cap;
    DS41_PREFILL_STORAGE(DS41_BATCH_COUNT)
    if (!g->prefill_alias) { DS41_PREFILL_ALIASES(DS41_BATCH_COUNT) }
#undef DS41_BATCH_COUNT
#define DS41_CARRY_COUNT(name, count, format) \
    floats += (uint64_t)ds41_carry_words(count, format, g->compact_carry) * g->carry_cap;
    DS41_CARRY_ROWS(DS41_CARRY_COUNT)
#undef DS41_CARRY_COUNT
    floats += (uint64_t)g->prefill_cap * 512u;
    floats += (uint64_t)(g->carry_cap ? g->carry_cap : g->prefill_cap) * 2u * DS4_ENGRAM_COLS;
    if (g->carry_cap > g->prefill_cap)
        floats += (uint64_t)(g->carry_cap - g->prefill_cap) * 2u * DS4_ENGRAM_COLS;
    const uint64_t sort = (uint64_t)DS41_INDEX_BATCH * ctx * 2u * sizeof(uint32_t);
    return floats * sizeof(float) + cache_bytes + sizeof(*g) + (uint64_t)DS4_N_VOCAB * 4u +
        ds41_packed_bytes(g->prefill_cap) + sort;
}

uint64_t ds41_graph_bytes(uint32_t ctx) {
    return ds41_graph_slice_bytes(ctx, 0, DS4_N_LAYER - 1u);
}

static ds4_context_memory ds41_layers_context(uint32_t ctx, uint32_t start, uint32_t end) {
    ds4_context_memory m = {.prefill_cap = ds41_prefill_limit(ctx),
                           .raw_cap = 128, .comp_cap = ctx + 1u};
    m.raw_bytes = (uint64_t)(end - start + 1u) * 128u * 512u * sizeof(float);
    for (uint32_t i = 0; i < 4; i++)
        if (ds41_slice_uses_owner(start, end, i))
            m.compressed_bytes += (uint64_t)ds41_comp_cap_rows(ctx, i) *
                                  (ds41_comp_row_bytes() + ds41_key_row_bytes());
    m.total_bytes = ds41_graph_slice_bytes(ctx, start, end);
    m.scratch_bytes = m.total_bytes - m.raw_bytes - m.compressed_bytes;
    m.shared_scratch_bytes = ds41_workspace_slice_bytes(ctx, start, end);
    return m;
}

static ds4_context_memory ds41_graph_memory(uint32_t ctx) {
    return ds41_layers_context(ctx, 0, DS4_N_LAYER - 1u);
}

void ds41_graph_reset(ds41_gpu_graph *g) {
    ds41_engram_carry_drop(g);
    g->engram_next = NULL;
    g->engram_next_count = 0;
    g->pos = 0;
    g->valid = true;
    g->seam_mix_pending = NULL;
    g->carried_pass_pos = g->carried_pass_n = g->carried_piece = 0;
    g->selection_imported = false;
    ds4_engram_history_reset(&g->history);
    if (g->streaming) ds41_dspark_reset(g->dspark);
    ds41_dfly_reset(g->dfly);
}

static bool ds41_graph_make(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w, const char *path,
                            uint32_t ctx, bool streaming, uint32_t layer_start, uint32_t layer_end,
                            const ds41_gpu_graph *shared, uint32_t local_engram_mask) {
    memset(g, 0, sizeof(*g));
    const char *fail_why = "an allocation or a weight table";
    g->table[0].fd = g->table[1].fd = -1;
    if (!ctx || ctx > 1048576 || DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_DEEPSEEK41) return false;
    if (layer_start > layer_end || layer_end >= DS4_N_LAYER) return false;
    ds41_shape_of(g, ctx, layer_start, layer_end);
    g->workspace_borrowed = shared != NULL;
    g->allocation_bytes = ds41_graph_slice_bytes(ctx, layer_start, layer_end) -
        (shared ? ds41_workspace_bytes(g) : 0u);
    g->streaming = streaming;
    g->tp_world = 1;
    g->tp_head0 = 0;
    g->tp_heads = DS4_N_HEAD;
    g->token_map = malloc((size_t)DS4_N_VOCAB * sizeof(uint32_t));
    g->prefill_ids = malloc((size_t)(g->carry_cap ? g->carry_cap : g->prefill_cap) *
                            sizeof(*g->prefill_ids));
    g->prefill_ids_next = malloc((size_t)(g->carry_cap ? g->carry_cap : g->prefill_cap) *
                                 sizeof(*g->prefill_ids_next));
    g->rows_view = calloc(g->prefill_cap, sizeof(*g->rows_view));
    g->prefill_tokens = ds4_gpu_tensor_alloc((uint64_t)g->prefill_cap * sizeof(int32_t));
    if (!g->token_map || !g->prefill_ids || !g->prefill_ids_next || !g->rows_view || !g->prefill_tokens) goto fail;
    g->engram.token_map = g->token_map;
    g->engram.vocab_size = DS4_N_VOCAB;
    g->engram.compressed_vocab_size = required_u32(m, "deepseek41.engram.compressed_vocab_size");
    g->engram.pad_id = required_u32(m, "deepseek41.engram.pad_id");
    if (!ds41_read_array(m, "deepseek41.engram.token_map", GGUF_VALUE_UINT32,
                         DS4_N_VOCAB, g->token_map, (size_t)DS4_N_VOCAB * 4) ||
        !ds41_read_array(m, "deepseek41.engram.rows", GGUF_VALUE_UINT32, 2,
                         g->engram.rows, sizeof(g->engram.rows)) ||
        !ds41_read_array(m, "deepseek41.engram.primes", GGUF_VALUE_UINT32, 48,
                         g->engram.primes, sizeof(g->engram.primes)) ||
        !ds41_read_array(m, "deepseek41.engram.multipliers", GGUF_VALUE_UINT64, 8,
                         g->engram.multipliers, sizeof(g->engram.multipliers)) ||
        !ds4_engram_layout_valid(&g->engram)) goto fail;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    ds41_engram_gpu_prepare_admitted_model(m);
#endif
    for (uint32_t i = 0; i < 2; i++) {
        const uint32_t il = i ? 14u : 1u;
        if (il < layer_start || il > layer_end) continue;
        const ds4_tensor *table = required_tensorf(m, "blk.%u.engram_embd.weight", il);
        bool from_leader = false;
        ds4_disk_rows_client *remote_rows = ds4_disk_rows_remote_for(i, &from_leader);
        if (remote_rows) {
            if (!ds4_engram_table_open_remote(&g->table[i], remote_rows, i, g->engram.rows[i])) goto fail;
            if (!g_ds41_engram_remote_emitted[i]) {
                g_ds41_engram_remote_emitted[i] = true;
                ds4_disk_table_emit_status("V4.1 Engram table",
                                           (uint64_t)g->engram.rows[i] * DS4_ENGRAM_ROW_BYTES,
                                           from_leader ? "leader" : "peer");
            }
        } else {
            if ((local_engram_mask & (1u << i)) == 0u) {
                fail_why = "a sliced V4.1 Engram table without a peer server";
                goto fail;
            }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
            const uint8_t *rmap = ds41_engram_resident_map(m, i, table->abs_offset, g->engram.rows[i]);
#else
            const uint8_t *rmap = NULL;
#endif
            if (rmap) {
                if (!ds4_engram_table_open_mapped(&g->table[i], path, table->abs_offset,
                                                  g->engram.rows[i], rmap, "V4.1 Engram table")) goto fail;
            } else {
                if (!ds4_engram_table_open(&g->table[i], path, table->abs_offset, g->engram.rows[i])) goto fail;
            }
            struct stat weights_stat, rows_stat;
            if (fstat(m->fd, &weights_stat) || fstat(g->table[i].fd, &rows_stat) ||
                weights_stat.st_dev != rows_stat.st_dev || weights_stat.st_ino != rows_stat.st_ino)
                goto fail;
        }
        const uint64_t bytes = (uint64_t)DS4_N_EMBD * DS4_N_HC * 4;
        g->engram_q_norm[i] = ds4_gpu_tensor_alloc(bytes);
        g->engram_k_norm[i] = ds4_gpu_tensor_alloc(bytes);
        if (!g->engram_q_norm[i] || !g->engram_k_norm[i] ||
            !ds4_gpu_tensor_write(g->engram_q_norm[i], 0, tensor_data(m, w->layer[il].engram_q_norm), bytes) ||
            !ds4_gpu_tensor_write(g->engram_k_norm[i], 0, tensor_data(m, w->layer[il].engram_k_norm), bytes)) goto fail;
    }
    for (uint32_t i = layer_start; i <= layer_end; i++) {
        g->window[i] = ds4_gpu_tensor_alloc(128u * 512u * sizeof(float));
        if (!g->window[i]) goto fail;
    }
    for (uint32_t i = 0; i < 4; i++) {
        if (!ds41_slice_uses_owner(layer_start, layer_end, i)) continue;
        const uint64_t cap = ds41_comp_cap_rows(ctx, i);
        g->compressed[i] = ds4_gpu_tensor_alloc(cap * ds41_comp_row_bytes());
        g->index_cache[i] = ds4_gpu_tensor_alloc(cap * ds41_key_row_bytes());
        g->previous_kv[i] = ds4_gpu_tensor_alloc(512u * sizeof(float));
        g->previous_score[i] = ds4_gpu_tensor_alloc(512u * sizeof(float));
        if (!g->compressed[i] || !g->index_cache[i] || !g->previous_kv[i] || !g->previous_score[i]) goto fail;
    }
#define DS41_ALLOC(name, count) \
    if (shared && (!strcmp(#name, "engram_prefetch") || !strcmp(#name, "engram_inv"))) g->name = shared->name; \
    else if (!(g->name = (!strcmp(#name, "engram_prefetch") || !strcmp(#name, "engram_inv") || \
                     !strcmp(#name, "image_text_mask") ? \
            ds4_gpu_tensor_alloc_managed : ds4_gpu_tensor_alloc)( \
                (uint64_t)((count) != 0 ? (count) : 1u) * sizeof(float)))) goto fail;
    DS41_SCRATCH(DS41_ALLOC)
#undef DS41_ALLOC
    for (uint32_t i = 0; i < 2; i++)
        if (!(g->engram_table_rows[i] = ds4_gpu_tensor_view(g->engram_rows,
                (uint64_t)i * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float),
                (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float)))) goto fail;
#define DS41_BATCH_ALLOC(name, count) \
    if (shared) g->batch.name = shared->batch.name; \
    else if (!(g->batch.name = (!strcmp(#name, "engram_rows") || !strcmp(#name, "selected_comp") ? \
            ds4_gpu_tensor_alloc_managed : ds4_gpu_tensor_alloc)( \
                (uint64_t)(count) * g->prefill_cap * 4u))) goto fail;
    DS41_PREFILL_STORAGE(DS41_BATCH_ALLOC)
    if (g->prefill_alias) {
#define DS41_BATCH_ALIAS(name, count, parent, offset) \
        if (!(g->batch.name = ds4_gpu_tensor_view(g->batch.parent, \
            (uint64_t)(offset) * g->prefill_cap * 4u, \
            (uint64_t)(count) * g->prefill_cap * 4u))) goto fail;
        DS41_BATCH_ALIAS(engram_kv, (DS4_N_HC + 1u) * DS4_N_EMBD, q, 0)
        DS41_BATCH_ALIAS(flat_norm, DS4_N_HC * DS4_N_EMBD, q, 0)
        DS41_BATCH_ALIAS(experts, DS4_N_EXPERT_USED * DS4_N_EMBD, q, 0)
        DS41_BATCH_ALIAS(gate, DS4_N_EXPERT_USED * DS4_N_FF_EXP, heads, 0)
        DS41_BATCH_ALIAS(up, DS4_N_EXPERT_USED * DS4_N_FF_EXP, heads,
                         DS4_N_EXPERT_USED * DS4_N_FF_EXP)
        DS41_BATCH_ALIAS(shared_gate, DS4_N_FF_EXP, low, 0)
        DS41_BATCH_ALIAS(shared_up, DS4_N_FF_EXP, low, DS4_N_FF_EXP)
        DS41_BATCH_ALIAS(shared_mid, DS4_N_FF_EXP, low, 2u * DS4_N_FF_EXP)
        DS41_BATCH_ALIAS(shared, DS4_N_EMBD, x, 0)
        DS41_BATCH_ALIAS(routed, DS4_N_EMBD, block, 0)
#undef DS41_BATCH_ALIAS
    } else { DS41_PREFILL_ALIASES(DS41_BATCH_ALLOC) }
#undef DS41_BATCH_ALLOC
#define DS41_BATCH_VIEW(name, count) \
    for (uint32_t i = 0; i < g->prefill_cap; i++) \
        if (!(g->rows_view[i].name = ds4_gpu_tensor_view(g->batch.name, \
                (uint64_t)i * (count) * 4u, (uint64_t)(count) * 4u))) goto fail;
    DS41_PREFILL_ROWS(DS41_BATCH_VIEW)
#undef DS41_BATCH_VIEW
    if (!(g->norm_h = ds4_gpu_tensor_view(g->batch.heads, 0,
            (uint64_t)g->prefill_cap * DS4_N_EMBD * sizeof(uint16_t))) ||
        !(g->qr_h = ds4_gpu_tensor_view(g->batch.heads,
            (uint64_t)g->prefill_cap * DS4_N_EMBD * sizeof(uint16_t),
            (uint64_t)g->prefill_cap * DS4_N_LORA_Q * sizeof(uint16_t)))) goto fail;
    const uint32_t batch_mask_cols = g->layer_end >= 20u ? (g->ctx + 7u) / 8u : 1u;
    if (!shared && !ds4_gpu_tensor_fill_f32(g->batch.block_mask, 0,
        (uint64_t)g->prefill_cap * batch_mask_cols)) {
        fail_why = "the per-row block-mask fill";
        goto fail;
    }
#define DS41_CARRY_ALLOC(name, count, format) \
    if (g->carry_cap && shared) g->carry.name = shared->carry.name; \
    else if (g->carry_cap && !(g->carry.name = ds4_gpu_tensor_alloc( \
            (uint64_t)ds41_carry_words(count, format, g->compact_carry) * g->carry_cap * sizeof(float)))) goto fail;
    DS41_CARRY_ROWS(DS41_CARRY_ALLOC)
#undef DS41_CARRY_ALLOC
    {
        uint32_t built = 0, tried = 0;
        uint64_t f16 = 0;
        for (uint32_t il = layer_start; il <= layer_end; il++) {
            tried++; built += ds41_e4m3_build(m, w->layer[il].ffn_gate_inp, &f16);
            if (ds41_engram_layer(il)) { tried++; built += ds41_e4m3_build(m, w->layer[il].engram_kv, &f16); }
            if (ds41_index_source(il)) { tried++; built += ds41_e4m3_build(m, w->layer[il].indexer_attn_q_b, &f16); }
        }
        if (ds41_e4m3_enabled() && tried && f16)
            fprintf(stderr, "ds4: V4.1 decode reads %u of %u weights the file widened at their checkpoint's "
                            "precision (%.1f MB of the file's at half)\n", built, tried, (double)f16 / 1.0e6);
    }
    if (!getenv("DS4_METAL_DISABLE_V41_ENGRAM_OVERLAP")) g->engram_reader = ds4_engram_reader_create();
    static bool said_engram_reader;
    if (g->engram_reader && !said_engram_reader) {
        said_engram_reader = true;
        fprintf(stderr, "ds4: V4.1 reads a step's Engram rows on a thread while its layers encode\n");
    }
    ds41_graph_reset(g);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    ds41_engram_gpu_prepare_admitted(m, g);
#endif
    if (layer_start || layer_end + 1u != DS4_N_LAYER)
        fprintf(stderr, "ds4: V4.1 stage %u:%u static context buffers %.2f MiB (ctx=%u)%s, Engram disk-only\n",
                layer_start, layer_end, (double)g->allocation_bytes / 1048576.0, ctx,
                shared ? " beside the shared prefill workspace" : "");
    else
        fprintf(stderr, "ds4: V4.1 static context buffers %.2f MiB (ctx=%u)%s, Engram disk-only\n",
                (double)g->allocation_bytes / 1048576.0, ctx,
                shared ? " beside the shared prefill workspace" : "");
    return true;
fail:
    fprintf(stderr, "ds4: V4.1 graph %u:%u could not be made at ctx %u: %s\n",
            layer_start, layer_end, ctx, fail_why);
    ds41_graph_free(g);
    return false;
}

DS4_MAYBE_UNUSED bool ds41_graph_alloc(ds41_gpu_graph *g, const ds4_model *m,
                                              const ds4_weights *w, const char *path,
                                              uint32_t ctx, bool streaming,
                                              uint32_t layer_start, uint32_t layer_end) {
    return ds41_graph_make(g, m, w, path, ctx, streaming, layer_start, layer_end, NULL, 3u);
}

static bool ds41_bf16(ds4_gpu_tensor *x, uint32_t width) {
    return ds4_gpu_core_quantize(x, width, 1, DS4_GPU_ACT_BF16) != 0;
}

#define DS41_ROUNDED(call, x, width) \
    (ds4_gpu_core_store_bf16_begin(), (call) ? \
        (ds4_gpu_core_store_bf16_end() || ds41_bf16((x), (width))) : \
        (ds4_gpu_core_store_bf16_end(), false))

static struct {
    uint32_t folded, passes;
    bool said;
} g_ds41_rows_stores;

static void ds41_rows_store_open(void) {
    if (ds4_gpu_core_bf16_store_fold()) ds4_gpu_core_store_bf16_begin();
}

static bool ds41_rows_store_close(bool ok, ds4_gpu_tensor *x, uint64_t floats) {
    const bool taken = ds4_gpu_core_store_bf16_end() != 0;
    if (!ok) return false;
    if (taken) g_ds41_rows_stores.folded++;
    else g_ds41_rows_stores.passes++;
    return taken || ds41_bf16(x, (uint32_t)floats);
}

#define DS41_ROWS_ROUNDED(call, x, floats) \
    (ds41_rows_store_open(), ds41_rows_store_close((call) != 0, (x), (floats)))

static void ds41_rows_stores_tell(uint32_t il, uint32_t rows) {
    if (!g_ds41_rows_stores.said && g_ds41_rows_stores.folded) {
        g_ds41_rows_stores.said = true;
        fprintf(stderr, "ds4: V4.1 prefill rounds %u of its %u bf16 stores in the producing kernels "
                "(layer %u, %u rows)\n", g_ds41_rows_stores.folded,
                g_ds41_rows_stores.folded + g_ds41_rows_stores.passes, il, rows);
    }
    g_ds41_rows_stores.folded = g_ds41_rows_stores.passes = 0;
}

static bool ds41_matmul(ds4_gpu_tensor *out, const ds4_model *m,
                        const ds4_tensor *weight, const ds4_gpu_tensor *in, bool round) {
    if (!round)
        return metal_graph_matmul_plain_tensor(out, m, weight, weight->dim[0], weight->dim[1], in, 1);
    return DS41_ROUNDED(metal_graph_matmul_plain_tensor(out, m, weight, weight->dim[0],
                                                        weight->dim[1], in, 1),
                        out, (uint32_t)weight->dim[1]);
}

static bool ds41_fuse_enabled(const ds41_gpu_graph *g) {
    static int disabled = -1;
    if (disabled < 0) disabled = getenv("DS4_METAL_DISABLE_V41_DECODE_FUSE") != NULL;
    return !disabled && !g->imatrix && !g->quality && !g->steer.dirs && !metal_graph_debug_get_config()->prefix;
}

static bool ds41_steer(ds41_gpu_graph *g, ds4_gpu_tensor *x, uint32_t il, uint32_t rows, bool attn) {
    return ds4_steering_apply(&g->steer, x, il, rows, attn, true);
}

static bool ds41_fuse(const ds41_gpu_graph *g, const char *name) {
    if (!ds41_fuse_enabled(g)) return false;
    static int read;
    static const char *off;
    if (!read) { read = 1; off = getenv("DS4_METAL_V41_FUSE_OFF"); }
    if (!off || !*off) return true;
    const size_t n = strlen(name);
    for (const char *p = off; (p = strstr(p, name)) != NULL; p += n)
        if ((p == off || p[-1] == ',') && (p[n] == '\0' || p[n] == ',')) return false;
    return true;
}

static bool ds41_fused_decode(const ds41_gpu_graph *g, const char *name) {
    return ds41_fuse(g, name) && g->tp_world <= 1;
}

static bool ds41_fuse_check(const char *name) {
    static int read;
    static const char *on;
    if (!read) { read = 1; on = getenv("DS4_METAL_V41_FUSE_CHECK"); }
    if (!on || !*on) return false;
    const size_t n = strlen(name);
    for (const char *p = on; (p = strstr(p, name)) != NULL; p += n)
        if ((p == on || p[-1] == ',') && (p[n] == '\0' || p[n] == ',')) return true;
    return false;
}

static bool ds41_trace(ds41_gpu_graph *g, uint32_t il, const char *where) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_METAL_V41_TRACE") != NULL;
    if (!on) return true;
    const bool batch = ds4_gpu_commands_active() != 0;
    if (batch ? !ds4_gpu_end_commands() : !ds4_gpu_synchronize()) return false;
    const struct { const char *name; const ds4_gpu_tensor *t; uint32_t n; } outs[] = {
        {"residual", g->residual, DS4_N_HC * DS4_N_EMBD}, {"pre", g->pre, DS4_N_HC},
        {"ffn_split", g->ffn_split, 24}, {"block", g->block, DS4_N_EMBD},
        {"shared", g->shared, DS4_N_EMBD}, {"routed", g->routed, DS4_N_EMBD}};
    static float *buf;
    if (!buf) buf = malloc((size_t)DS4_N_HC * DS4_N_EMBD * sizeof(float));
    if (!buf) return false;
    fprintf(stderr, "ds4: V4.1 trace %s pos %u layer %u", where, g->pos, il);
    for (size_t k = 0; k < sizeof(outs) / sizeof(*outs); k++) {
        uint64_t h = UINT64_C(1469598103934665603);
        if (outs[k].t && ds4_gpu_tensor_read(outs[k].t, 0, buf, (uint64_t)outs[k].n * 4)) {
            const unsigned char *p = (const unsigned char *)buf;
            for (uint64_t i = 0; i < (uint64_t)outs[k].n * 4; i++) { h ^= p[i]; h *= UINT64_C(1099511628211); }
        }
        fprintf(stderr, " %s=%016llx", outs[k].name, (unsigned long long)h);
    }
    fprintf(stderr, "\n");
    return !batch || ds4_gpu_begin_commands();
}

static bool ds41_hash_stream(const ds4_gpu_tensor *stream, uint32_t rows, uint32_t il, uint32_t pos) {
    if (!metal_graph_debug_hash_mode() || !stream || rows == 0) return true;
    const char *prefix = metal_graph_debug_prefix_for("ffn_out", il, pos);
    if (!prefix) return true;
    const bool batch = ds4_gpu_commands_active() != 0;
    if (batch ? !ds4_gpu_end_commands() : !ds4_gpu_synchronize()) return false;
    const uint64_t n = (uint64_t)rows * DS4_N_HC * DS4_N_EMBD;
    float *buf = malloc((size_t)n * sizeof(float));
    bool ok = buf != NULL;
    if (ok && ds4_gpu_tensor_is_stream_bf16(stream)) {
        uint16_t *h = malloc((size_t)n * sizeof(uint16_t));
        ok = h && ds4_gpu_tensor_read(stream, 0, h, n * sizeof(uint16_t));
        for (uint64_t i = 0; ok && i < n; i++) {
            const uint32_t u = (uint32_t)h[i] << 16;
            memcpy(&buf[i], &u, sizeof(u));
        }
        free(h);
    } else if (ok) {
        ok = ds4_gpu_tensor_read(stream, 0, buf, n * sizeof(float));
    }
    if (ok) metal_graph_debug_hash_line(prefix, "ffn_out", buf, n, rows, il, pos);
    free(buf);
    if (!ok) fprintf(stderr, "ds4: V4.1 layer %u's stream hash at position %u failed\n", il, pos);
    return ok && (!batch || ds4_gpu_begin_commands());
}

static ds4_gpu_tensor *ds41_check_scratch(uint32_t i, uint64_t bytes) {
    static ds4_gpu_tensor *t[6];
    static uint64_t cap[6];
    if (i >= 6) return NULL;
    if (!t[i] || cap[i] < bytes) {
        ds4_gpu_tensor_free(t[i]);
        t[i] = ds4_gpu_tensor_alloc(bytes);
        cap[i] = t[i] ? bytes : 0;
    }
    return t[i];
}

static bool ds41_check_report(const char *what, uint32_t il, uint32_t pos,
                              const ds4_gpu_tensor *fused, const ds4_gpu_tensor *ref, uint32_t n,
                              const ds4_gpu_tensor *const *inputs, const uint32_t *input_n,
                              const char *const *input_names, uint32_t n_inputs) {
    static unsigned reports, checks, parted;
    const bool batch = ds4_gpu_commands_active() != 0;
    if (batch ? !ds4_gpu_end_commands() : !ds4_gpu_synchronize()) return false;
    float *a = malloc((size_t)n * 4), *b = malloc((size_t)n * 4);
    bool ok = a && b && ds4_gpu_tensor_read(fused, 0, a, (uint64_t)n * 4) &&
              ds4_gpu_tensor_read(ref, 0, b, (uint64_t)n * 4);
    checks++;
    uint32_t first = n, count = 0;
    for (uint32_t i = 0; ok && i < n; i++)
        if (memcmp(a + i, b + i, 4)) { if (first == n) first = i; count++; }
    if (ok && count) {
        parted++;
        if (reports < 40) {
            reports++;
            uint32_t x, y; memcpy(&x, a + first, 4); memcpy(&y, b + first, 4);
            fprintf(stderr, "ds4: V4.1 fuse check %s layer %u pos %u: %u of %u differ, first %u: "
                            "fused 0x%08x (%.9g) separate 0x%08x (%.9g)",
                    what, il, pos, count, n, first, x, a[first], y, b[first]);
            for (uint32_t k = 0; k < n_inputs; k++) {
                const uint32_t m = input_n[k];
                float *v = malloc((size_t)m * 4);
                if (v && ds4_gpu_tensor_read(inputs[k], 0, v, (uint64_t)m * 4)) {
                    fprintf(stderr, "; %s", input_names[k]);
                    const uint32_t at = first < m ? first : 0;
                    for (uint32_t j = at; j < m && j < at + 2; j++) {
                        uint32_t bits; memcpy(&bits, v + j, 4);
                        fprintf(stderr, " [%u]=0x%08x", j, bits);
                    }
                    if (m <= 24) {
                        fprintf(stderr, " all:");
                        for (uint32_t j = 0; j < m; j++) { uint32_t bits; memcpy(&bits, v + j, 4); fprintf(stderr, " %08x", bits); }
                    }
                }
                free(v);
            }
            fprintf(stderr, "\n");
        }
    }
    if (checks % 2000 == 0)
        fprintf(stderr, "ds4: V4.1 fuse check: %u checks, %u parted\n", checks, parted);
    free(a); free(b);
    return ok && (!batch || ds4_gpu_begin_commands());
}

static struct { void *map; uint64_t bytes; bool tried; } g_ds41_engram_q8[2];

static bool ds41_engram_q8_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *v = getenv("DS4_METAL_V41_ENGRAM_Q8");
        enabled = v && v[0] && strcmp(v, "0") != 0;
    }
    return enabled;
}

static bool ds41_e4m3_enabled(void) {
    return ds4_gpu_narrow_enabled() != 0;
}

static uint64_t ds41_e4m3_bytes(uint32_t start, uint32_t end) {
    const uint64_t engram_cols = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM;
    const uint64_t engram_rows = (uint64_t)(DS4_N_HC + 1u) * DS4_N_EMBD;
    const uint64_t qb_cols = DS4_N_LORA_Q, qb_rows = (uint64_t)DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM;
    uint64_t bytes = 0;
    for (uint32_t il = start; il <= end && il < DS4_N_LAYER; il++) {
        bytes += ds4_gpu_narrow_bytes(1, DS4_N_EMBD, DS4_N_EXPERT);
        if (ds41_engram_layer(il)) bytes += ds4_gpu_narrow_bytes(0, engram_cols, engram_rows);
        if (ds41_index_source(il)) bytes += ds4_gpu_narrow_bytes(0, qb_cols, qb_rows);
    }
    return bytes;
}

static void ds41_family_narrow_each(const ds4_engine *e, void (*fn)(const ds4_tensor *t, void *ud), void *ud) {
    if (!e || !fn) return;
    for (uint32_t il = e->weights.bound_layer_start; il <= e->weights.bound_layer_end && il < DS4_N_LAYER; il++) {
        fn(e->weights.layer[il].ffn_gate_inp, ud);
        if (ds41_engram_layer(il)) fn(e->weights.layer[il].engram_kv, ud);
        if (ds41_index_source(il)) fn(e->weights.layer[il].indexer_attn_q_b, ud);
    }
}

static int ds41_e4m3_build(const ds4_model *m, const ds4_tensor *w, uint64_t *file_bytes) {
    if (!w || (w->type != DS4_TENSOR_F16 && w->type != DS4_TENSOR_F32)) return 0;
    return ds4_gpu_narrow_build(m->map, m->size, w->abs_offset, w->type == DS4_TENSOR_F32,
                                (uint64_t)w->dim[0], (uint64_t)w->dim[1], file_bytes);
}

static bool ds41_matmul_narrow(ds4_gpu_tensor *out, const ds4_model *m,
                               const ds4_tensor *weight, const ds4_gpu_tensor *in) {
    if (!ds4_gpu_narrow_has(m->map, weight->abs_offset)) return ds41_matmul(out, m, weight, in, true);
    const uint32_t width = (uint32_t)weight->dim[1];
    return DS41_ROUNDED(ds4_gpu_matmul_narrow_tensor(out, m->map, weight->abs_offset,
        (uint64_t)weight->dim[0], width, in), out, width);
}

static const void *ds41_engram_q8_map(const ds4_model *m, const ds4_tensor *weight, uint32_t table,
                                      uint64_t *bytes) {
    if (!ds41_engram_q8_enabled() || table > 1u || weight->type != DS4_TENSOR_F16) return NULL;
    const uint64_t cols = (uint64_t)weight->dim[0], rows = (uint64_t)weight->dim[1];
    if ((cols % 32u) != 0) return NULL;
    if (!g_ds41_engram_q8[table].tried) {
        g_ds41_engram_q8[table].tried = true;
        const uint64_t page = (uint64_t)getpagesize();
        const uint64_t want = rows * (cols / 32u) * 34u;
        const uint64_t alloc = (want + page - 1u) / page * page;
        void *map = NULL;
        if (weight->abs_offset > m->size || rows * cols * 2u > m->size - weight->abs_offset ||
            posix_memalign(&map, page, alloc) != 0) return NULL;
        memset((uint8_t *)map + want, 0, alloc - want);
        const uint16_t *src = (const uint16_t *)((const uint8_t *)m->map + weight->abs_offset);
        for (uint64_t r = 0; r < rows; r++) {
            const uint16_t *x = src + r * cols;
            uint8_t *y = (uint8_t *)map + r * (cols / 32u) * 34u;
            for (uint64_t b = 0; b < cols / 32u; b++) {
                float v[32], amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    v[j] = f16_to_f32(x[b * 32u + (uint64_t)j]);
                    amax = fmaxf(amax, fabsf(v[j]));
                }
                const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                const uint16_t dh = f32_to_f16(d);
                memcpy(y + b * 34u, &dh, 2);
                for (int j = 0; j < 32; j++) y[b * 34u + 2u + (uint64_t)j] = (uint8_t)(int8_t)roundf(v[j] * id);
            }
        }
        g_ds41_engram_q8[table].map = map;
        g_ds41_engram_q8[table].bytes = alloc;
        fprintf(stderr, "ds4: V4.1 Engram table %u projection in Q8_0 (%.1f MB for %.1f MB of F16)\n",
                table, (double)want / 1.0e6, (double)(rows * cols * 2u) / 1.0e6);
    }
    if (!g_ds41_engram_q8[table].map ||
        !ds4_gpu_add_weight_map(g_ds41_engram_q8[table].map, g_ds41_engram_q8[table].bytes)) return NULL;
    *bytes = g_ds41_engram_q8[table].bytes;
    return g_ds41_engram_q8[table].map;
}

static bool ds41_engram_project(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *weight,
                                uint32_t table, const ds4_gpu_tensor *in, uint32_t rows, bool batch) {
    uint64_t q8_bytes = 0;
    const void *q8 = ds41_engram_q8_map(m, weight, table, &q8_bytes);
    if (!q8) {
        return batch ? ds41_matmul_batch(out, m, weight, in, rows, true) :
            ds41_matmul_narrow(out, m, weight, in);
    }
    const uint32_t width = (uint32_t)weight->dim[1];
    if (!batch)
        return DS41_ROUNDED(ds4_gpu_matmul_q8_0_tensor(out, q8, q8_bytes, 0, (uint64_t)weight->dim[0],
                                                       width, in, 1), out, width);
    return DS41_ROWS_ROUNDED(ds4_gpu_matmul_q8_0_tensor(out, q8, q8_bytes, 0, (uint64_t)weight->dim[0], width,
                                                        in, rows),
                             out, (uint64_t)width * rows);
}

static bool ds41_engram_project_class(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *weight,
                                      const ds4_gpu_tensor *in, uint32_t rows, uint32_t class_rows) {
    return weight->type == DS4_TENSOR_F16 &&
        ds4_gpu_matmul_f16_tensor_class(out, m->map, m->size, weight->abs_offset, (uint64_t)weight->dim[0],
                                        (uint64_t)weight->dim[1], in, rows, class_rows) &&
        ds4_gpu_core_quantize(out, (uint32_t)weight->dim[1], rows, DS4_GPU_ACT_BF16) != 0;
}

enum { DS41_ENGRAM_IDS_SLOT_BYTES = DS41_SESSION_MAX_ROWS * DS4_ENGRAM_COLS * 4 };
_Static_assert(DS41_DSPARK_VERIFY_MAX <= DS41_SESSION_MAX_ROWS,
               "V4.1 verify rows must fit inside the Engram GPU id scratch slot");
_Static_assert(DS41_ENGRAM_IDS_SLOT_BYTES == DS41_SESSION_MAX_ROWS * DS4_ENGRAM_COLS * sizeof(uint32_t),
               "V4.1 Engram GPU id scratch slot size must match uint32_t ids");

typedef struct {
    bool tried;
    bool resident;
    const void *model_map;
    uint64_t offset;
    uint32_t rows;
    void *map;
    uint64_t map_bytes;
    uint32_t delta;
} ds41_engram_gpu_table;

static int g_ds41_engram_gpu_switch = -1;
static ds41_engram_gpu_table g_ds41_engram_gpu[2];
static ds4_engram_table g_ds41_engram_ram[2] = {{.fd = -1}, {.fd = -1}};
static const uint8_t *g_ds41_engram_ram_model[2];
static uint32_t g_ds41_engram_tp_own_mask;
static uint64_t g_ds41_engram_gpu_calls[2];
static const ds4_engine *g_ds41_admit_engine;
static uint32_t g_ds41_admit_ctx;
static uint64_t g_ds41_admit_ceiling;

static bool ds41_engram_gpu_on(void) {
    if (g_ds41_engram_gpu_switch < 0) {
        const char *v = getenv("DS4_V41_ENGRAM_GPU");
        g_ds41_engram_gpu_switch = !(v && strcmp(v, "0") == 0);
    }
    if (!g_ds41_engram_gpu_switch) return false;
    const char *cache = getenv("DS4_DISK_TABLE_CACHE");
    if (cache && (!strcmp(cache, "0") || !strcmp(cache, "touched"))) return false;
    return true;
}

static uint64_t ds41_engram_map_bytes(uint64_t offset, uint32_t rows) {
    const uint64_t page = (uint64_t)getpagesize();
    if (!page || !rows) return 0;
    const uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
    const uint64_t delta = offset % page;
    if (bytes > UINT64_MAX - delta || bytes + delta > UINT64_MAX - (page - 1u)) return 0;
    return (bytes + delta + page - 1u) / page * page;
}

static uint64_t ds41_engram_gpu_residency_cap(uint64_t limit_bytes, uint64_t working_set, int distributed) {
    if (working_set == 0u) return limit_bytes;
    const uint64_t approach = distributed ? (working_set / 5u) * 4u : (working_set / 25u) * 21u;
    if (approach == 0u) return limit_bytes;
    const uint64_t keep_on_queue = approach - 1u;
    return (limit_bytes == 0u || keep_on_queue < limit_bytes) ? keep_on_queue : limit_bytes;
}

static uint32_t ds41_engram_gpu_admit_tables_ordered(const uint64_t table_bytes[2], uint64_t base_bytes,
                                                     uint64_t limit_bytes, uint32_t preferred_first,
                                                     uint64_t *budget_bytes_out) {
    uint32_t mask = 0;
    uint64_t used = base_bytes, added = 0;
    const uint32_t first = preferred_first & 1u;
    if (limit_bytes != 0 && used <= limit_bytes) {
        for (uint32_t k = 0; k < 2u; k++) {
            const uint32_t i = first ^ k;
            if (!table_bytes[i]) continue;
            if (table_bytes[i] <= limit_bytes - used) {
                mask |= 1u << i;
                used += table_bytes[i];
                added += table_bytes[i];
            }
        }
    }
    if (budget_bytes_out) *budget_bytes_out = added;
    return mask;
}

static uint32_t ds41_engram_gpu_admit_tables(const uint64_t table_bytes[2], uint64_t base_bytes,
                                             uint64_t limit_bytes, uint64_t *budget_bytes_out) {
    return ds41_engram_gpu_admit_tables_ordered(table_bytes, base_bytes, limit_bytes, 0u, budget_bytes_out);
}

void ds41_engram_gpu_reset(void) {
    for (uint32_t i = 0; i < 2u; i++) {
        if (g_ds41_engram_gpu[i].map && g_ds41_engram_gpu[i].map_bytes)
            munmap(g_ds41_engram_gpu[i].map, (size_t)g_ds41_engram_gpu[i].map_bytes);
        memset(&g_ds41_engram_gpu[i], 0, sizeof(g_ds41_engram_gpu[i]));
        ds4_engram_table_close(&g_ds41_engram_ram[i]);
        g_ds41_engram_ram_model[i] = NULL;
        g_ds41_engram_remote_emitted[i] = false;
    }
    g_ds41_engram_tp_own_mask = 0u;
    g_ds41_admit_engine = NULL;
    g_ds41_admit_ctx = 0;
    g_ds41_admit_ceiling = 0;
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static const uint8_t *ds41_engram_resident_map(const ds4_model *m, uint32_t table,
                                               uint64_t offset, uint32_t rows) {
    if (table > 1u || !rows) return NULL;
    if (m && m->map && g_ds41_engram_gpu[table].resident && g_ds41_engram_gpu[table].map &&
        g_ds41_engram_gpu[table].model_map == m->map &&
        g_ds41_engram_gpu[table].offset == offset && g_ds41_engram_gpu[table].rows == rows) {
        return (const uint8_t *)g_ds41_engram_gpu[table].map + g_ds41_engram_gpu[table].delta;
    }
    if (m && m->map && g_ds41_engram_ram[table].map &&
        g_ds41_engram_ram_model[table] == m->map &&
        g_ds41_engram_ram[table].offset == offset && g_ds41_engram_ram[table].rows == rows) {
        return g_ds41_engram_ram[table].map;
    }
    return NULL;
}
#endif

static bool ds41_engram_gpu_scratch_ok(const ds41_gpu_graph *g) {
    return g && g->engram_kv && g->engram_inv &&
        ds4_gpu_tensor_bytes(g->engram_kv) >= 2u * (uint64_t)DS41_ENGRAM_IDS_SLOT_BYTES &&
        ds4_gpu_tensor_bytes(g->engram_inv) >= sizeof(uint32_t);
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static void ds41_engram_gpu_mark_refused(const ds4_model *m, const ds4_engram_table *t, uint32_t table) {
    if (!m || !m->map || !t || table > 1u || t->fd < 0 || t->remote || !t->rows) return;
    ds41_engram_gpu_table *slot = &g_ds41_engram_gpu[table];
    if (slot->resident && slot->map) return;
    *slot = (ds41_engram_gpu_table){
        .tried = true, .resident = false, .model_map = m->map, .offset = t->offset, .rows = t->rows,
    };
}

static const ds41_engram_gpu_table *ds41_engram_gpu_for(const ds4_model *m, const ds4_engram_table *t,
                                                        uint32_t table, uint64_t reserve_bytes, bool allow_pin) {
    if (!ds41_engram_gpu_on() || !m || !m->map || !t || table > 1u || t->fd < 0 || t->remote || !t->rows)
        return NULL;
    ds41_engram_gpu_table *slot = &g_ds41_engram_gpu[table];
    if (slot->tried && slot->model_map == m->map && slot->offset == t->offset && slot->rows == t->rows)
        return slot->resident ? slot : NULL;
    if (!allow_pin || !ds4_gpu_model_residency_planned()) return NULL;
    if (slot->resident && slot->map) return NULL;
    struct stat st;
    const uint64_t table_bytes = (uint64_t)t->rows * DS4_ENGRAM_ROW_BYTES;
    const uint64_t map_bytes = ds41_engram_map_bytes(t->offset, t->rows);
    const uint64_t page = (uint64_t)getpagesize();
    if (!page || !map_bytes || fstat(t->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        t->offset > (uint64_t)st.st_size || table_bytes > (uint64_t)st.st_size - t->offset) {
        *slot = (ds41_engram_gpu_table){
            .tried = true, .resident = false, .model_map = m->map, .offset = t->offset, .rows = t->rows,
        };
        return NULL;
    }
    const uint64_t floor = t->offset & ~(page - 1u);
    const uint32_t delta = (uint32_t)(t->offset - floor);
    void *map = mmap(NULL, (size_t)map_bytes, PROT_READ, MAP_SHARED, t->fd, (off_t)floor);
    if (map == MAP_FAILED) {
        fprintf(stderr, "ds4: V4.1 Engram table %u not mapped (%s); its rows are read on the host\n",
                table, strerror(errno));
        *slot = (ds41_engram_gpu_table){
            .tried = true, .resident = false, .model_map = m->map, .offset = t->offset, .rows = t->rows,
        };
        return NULL;
    }
    const double t0 = now_sec();
    uint64_t resident = 0, limit = 0;
    const int kept = ds4_gpu_keep_weight_map_resident(map, map_bytes, reserve_bytes, &resident, &limit);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    fprintf(stderr, "ds4: V4.1 Engram table %u: %.1f GiB %s, %.1f GiB resident with it and the launch's sessions "
            "against %.1f GiB the GPU may hold (the working set less 2 GiB, or the memory ceiling) (%.1f ms)\n",
            table, (double)table_bytes / gib,
            kept == DS4_GPU_KEEP_RESIDENT ? "mapped for the GPU and kept resident"
            : kept == DS4_GPU_KEEP_TOO_BIG ? "not mapped for the GPU: it would pass what the GPU may hold"
            : kept == DS4_GPU_KEEP_NO_SET ? "not mapped for the GPU: this process keeps no weights residency set"
                                          : "not mapped for the GPU: Metal made no view of it",
            (double)resident / gib, (double)limit / gib, 1e3 * (now_sec() - t0));
    if (kept != DS4_GPU_KEEP_RESIDENT) {
        munmap(map, (size_t)map_bytes);
        *slot = (ds41_engram_gpu_table){
            .tried = true, .resident = false, .model_map = m->map, .offset = t->offset, .rows = t->rows,
        };
        return NULL;
    }
    *slot = (ds41_engram_gpu_table){
        .tried = true, .resident = true, .model_map = m->map, .offset = t->offset, .rows = t->rows,
        .map = map, .map_bytes = map_bytes, .delta = delta,
    };
    return slot;
}

static bool ds41_engram_gpu_ready_for(const ds4_model *m, const ds4_engram_table *t, uint32_t table) {
    return ds41_engram_gpu_for(m, t, table, 0u, false) != NULL;
}

static bool ds41_engram_gpu_dispatch(ds4_gpu_tensor *out, ds4_gpu_tensor *bad_tensor,
                                     ds4_gpu_tensor *ids_scratch, uint32_t table,
                                     const ds41_engram_gpu_table *slot, uint32_t n_rows) {
    if (!out || !bad_tensor || !ids_scratch || !slot || !slot->resident || !slot->map ||
        table > 1u || !n_rows || n_rows > DS41_SESSION_MAX_ROWS) return false;
    const uint64_t ids_off = (uint64_t)table * DS41_ENGRAM_IDS_SLOT_BYTES;
    const uint64_t ids_bytes = (uint64_t)n_rows * DS4_ENGRAM_COLS * sizeof(uint32_t);
    ds4_gpu_tensor *ids_view = ds4_gpu_tensor_view(ids_scratch, ids_off, ids_bytes);
    ds4_gpu_tensor *bad_view = ds4_gpu_tensor_view(bad_tensor, 0, sizeof(uint32_t));
    const bool ok = ids_view && bad_view &&
        ds4_gpu_dsv41_engram_gather(out, bad_view, ids_view, slot->map, slot->map_bytes,
                                    slot->delta, slot->rows, DS4_ENGRAM_COLS, n_rows) != 0;
    ds4_gpu_tensor_free(bad_view);
    ds4_gpu_tensor_free(ids_view);
    if (ok) {
        g_ds41_engram_gpu_calls[table]++;
        static bool said[2];
        if (!said[table]) {
            said[table] = true;
            fprintf(stderr, "ds4: V4.1 gathers Engram table %u rows on the GPU from the resident table "
                            "(DS4_V41_ENGRAM_GPU=0 reads them on the host)\n", table);
        }
    }
    return ok;
}

static bool ds41_engram_gpu_bad_ok(const ds41_gpu_graph *g) {
    if (!g || !g->engram_inv || ds4_gpu_tensor_bytes(g->engram_inv) < sizeof(uint32_t)) return true;
    uint32_t bad = 0u;
    if (!ds4_gpu_tensor_read(g->engram_inv, 0, &bad, sizeof(bad))) return false;
    if (bad != 0u) {
        fprintf(stderr, "ds4: V4.1 Engram GPU gather failed: %s\n", strerror(EDOM));
        return false;
    }
    return true;
}
#else
static const ds41_engram_gpu_table *ds41_engram_gpu_for(const ds4_model *m, const ds4_engram_table *t,
                                                        uint32_t table, uint64_t reserve_bytes, bool allow_pin) {
    (void)m; (void)t; (void)table; (void)reserve_bytes; (void)allow_pin;
    return NULL;
}
static bool ds41_engram_gpu_dispatch(ds4_gpu_tensor *out, ds4_gpu_tensor *bad_tensor,
                                     ds4_gpu_tensor *ids_scratch, uint32_t table,
                                     const ds41_engram_gpu_table *slot, uint32_t n_rows) {
    (void)out; (void)bad_tensor; (void)ids_scratch; (void)table; (void)slot; (void)n_rows;
    return false;
}
static bool ds41_engram_gpu_bad_ok(const ds41_gpu_graph *g) {
    (void)g;
    return true;
}
#endif

static bool g_ds41_session_batch_rows = false;

static bool ds41_q8_exact_rows_on(void) {
    const char *v = getenv("DS4_V41_Q8_EXACT_ROWS");
    return !(v && strcmp(v, "0") == 0);
}

static bool ds41_matmul_batch(ds4_gpu_tensor *out, const ds4_model *m,
                              const ds4_tensor *weight, const ds4_gpu_tensor *in,
                              uint32_t count, bool round) {
    const uint32_t width = (uint32_t)weight->dim[0], outputs = (uint32_t)weight->dim[1];
    const uint32_t batch_max = g_ds41_session_batch_rows ? DS41_SESSION_MAX_ROWS : DS4_TP_BATCH_MAX_ROWS;
    bool ok;
    static int rows_grid = -1;
    if (rows_grid < 0) rows_grid = getenv("DS4_METAL_V41_BATCH_ROWS_GRID") != NULL;
    const bool q8_exact = ds41_q8_exact_rows_on();
    if (count >= 2 && count <= batch_max &&
#ifdef __APPLE__
        (outputs != DS4_N_VOCAB || count > 8u || q8_exact) &&
#endif
        weight->type == DS4_TENSOR_Q8_0) {
        if (rows_grid)
            ok = ds4_gpu_matmul_q8_0_decode_rows_exact_untabled_tensor(out, m->map, m->size,
                weight->abs_offset, width, outputs, in, count);
        else if (count > 8u && round && outputs != DS4_N_VOCAB)
            return DS41_ROUNDED(ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, weight->abs_offset, width,
                                                                      outputs, in, count),
                                out, outputs * count);
        else if (count > 8u)
            ok = ds4_gpu_matmul_q8_0_batch_rows_tensor(out, m->map, m->size, weight->abs_offset, width,
                                                       outputs, in, count);
        else if (round)
            return DS41_ROUNDED(ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, weight->abs_offset, width,
                                                           outputs, in, count),
                                out, outputs * count);
        else if (q8_exact)
            ok = ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(out, m->map, m->size, weight->abs_offset, width,
                                                              outputs, in, count);
        else
            ok = ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size, weight->abs_offset, width, outputs, in, count);
    } else if (count >= 2 && count <= batch_max && weight->type == DS4_TENSOR_F16) {
        ok = ds4_gpu_dsv41_projection_rows(out, m->map, m->size,
            weight->abs_offset, width, outputs, count, in);
    } else if (count >= 2 && count <= batch_max && weight->type == DS4_TENSOR_F32) {
        if (count <= 8u) {
            ok = ds4_gpu_matmul_f32_rows_exact_tensor(out, m->map, m->size, weight->abs_offset,
                                                      width, outputs, in, count) != 0;
        } else {
            ok = true;
            for (uint32_t off = 0, n = 0; ok && off < count; off += n) {
                n = count - off;
                if (n > 8u) n = n == 9u ? 5u : 8u;
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view((ds4_gpu_tensor *)in,
                    (uint64_t)off * width * sizeof(float), (uint64_t)n * width * sizeof(float));
                ds4_gpu_tensor *yv = ds4_gpu_tensor_view(out,
                    (uint64_t)off * outputs * sizeof(float), (uint64_t)n * outputs * sizeof(float));
                ok = xv && yv && ds4_gpu_matmul_f32_rows_exact_tensor(yv, m->map, m->size,
                    weight->abs_offset, width, outputs, xv, n) != 0;
                ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(yv);
            }
        }
        if (!ok) {
            ok = true;
            for (uint32_t i = 0; ok && i < count; i++) {
                ds4_gpu_tensor *x = ds4_gpu_tensor_view((ds4_gpu_tensor *)in,
                    (uint64_t)i * width * sizeof(float), (uint64_t)width * sizeof(float));
                ds4_gpu_tensor *y = ds4_gpu_tensor_view(out,
                    (uint64_t)i * outputs * sizeof(float), (uint64_t)outputs * sizeof(float));
                ok = x && y && ds41_matmul(y, m, weight, x, false);
                ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y);
            }
        }
    } else if (count == 1 && round) {
        return DS41_ROUNDED(metal_graph_matmul_plain_tensor(out, m, weight, width, outputs, in, 1),
                            out, outputs);
    } else if (round) {
        return DS41_ROWS_ROUNDED(metal_graph_matmul_plain_tensor(out, m, weight, width, outputs, in, count),
                                 out, (uint64_t)outputs * count);
    } else {
        ok = metal_graph_matmul_plain_tensor(out, m, weight, width, outputs, in, count);
    }
    return ok && (!round || ds4_gpu_core_quantize(out, outputs, count, DS4_GPU_ACT_BF16));
}

static bool ds41_qkv_project_rows(const ds41_gpu_graph *g, ds41_prefill_row *b, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t rows) {
    static int rows_grid = -1;
    if (rows_grid < 0) rows_grid = getenv("DS4_METAL_V41_BATCH_ROWS_GRID") != NULL;
    if (rows >= 2u && rows <= 8u && !rows_grid && ds41_fuse(g, "qkv") &&
        l->attn_q_a->dim[0] == l->attn_kv->dim[0] &&
        ds4_gpu_matmul_q8_0_pair_rbf16_tensor(b->qr, b->kv, m->map, m->size, l->attn_q_a->abs_offset,
            l->attn_kv->abs_offset, (uint64_t)l->attn_q_a->dim[0], (uint64_t)l->attn_q_a->dim[1],
            (uint64_t)l->attn_kv->dim[1], b->norm, rows))
        return true;
    return ds41_matmul_batch(b->qr, m, l->attn_q_a, b->norm, rows, true) &&
        ds41_matmul_batch(b->kv, m, l->attn_kv, b->norm, rows, true);
}

static void ds41_mm_reads_half(const ds4_gpu_tensor *x, const ds4_gpu_tensor *x_h, uint64_t floats);

static bool ds41_shared_gate_up_batch_ex(ds41_prefill_row *b, const ds4_model *m,
                                         const ds4_layer_weights *l,
                                         const ds4_gpu_tensor *norm_h, uint32_t count) {
    if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
    else ds4_gpu_core_mm_same_input(1);
    const bool ok = ds41_matmul_batch(b->shared_gate, m, l->ffn_gate_shexp, b->norm, count, true) &&
                    ds41_matmul_batch(b->shared_up, m, l->ffn_up_shexp, b->norm, count, true);
    ds4_gpu_core_mm_same_input(0);
    return ok;
}

static bool ds41_shared_gate_up_batch(ds41_prefill_row *b, const ds4_model *m,
                                      const ds4_layer_weights *l, uint32_t count) {
    return ds41_shared_gate_up_batch_ex(b, m, l, NULL, count);
}

static bool ds41_matmul_rows_batch(ds4_gpu_tensor *out, const ds4_model *m,
                             const ds4_tensor *weight, const ds4_gpu_tensor *in,
                             uint32_t first, uint32_t count, uint32_t rows) {
    uint64_t row_bytes;
    if (first > weight->dim[1] || count > weight->dim[1] - first ||
        !tensor_nbytes(weight->type, weight->dim[0], &row_bytes)) return false;
    ds4_tensor slice = *weight;
    slice.abs_offset += (uint64_t)first * row_bytes;
    slice.dim[1] = count;
    return ds41_matmul_batch(out, m, &slice, in, rows, true);
}

static bool ds41_matmul_rows(ds4_gpu_tensor *out, const ds4_model *m,
                             const ds4_tensor *weight, const ds4_gpu_tensor *in,
                             uint32_t first, uint32_t count) {
    return ds41_matmul_rows_batch(out, m, weight, in, first, count, 1);
}

static bool ds41_output_projection(ds41_gpu_graph *g, ds4_gpu_tensor *out,
                                   const ds4_model *m, const ds4_weights *w,
                                   const ds4_gpu_tensor *in, uint32_t rows) {
    ds4_tensor head = *w->output;
    if (g->tp_logits_half) {
        uint64_t row_bytes;
        if (!tensor_nbytes(head.type, head.dim[0], &row_bytes)) return false;
        head.dim[1] /= 2u;
        head.abs_offset += (uint64_t)g->tp_rank * head.dim[1] * row_bytes;
    }
    return ds41_matmul_batch(out, m, &head, in, rows, false);
}

static void ds41_text_mask(const ds41_gpu_graph *g, uint32_t pos, uint32_t count, uint8_t *mask) {
    memset(mask, 1, count);
    for (size_t i = 0; i < g->image_count; i++) {
        const ds4_vision_span *span = &g->images[i];
        const uint64_t end = (uint64_t)span->token_start + span->embedding.token_count;
        const uint64_t first = span->token_start > pos ? span->token_start : pos;
        const uint64_t last = end < (uint64_t)pos + count ? end : (uint64_t)pos + count;
        if (first < last) memset(mask + first - pos, 0, (size_t)(last - first));
    }
}

static bool ds41_hash_tokens(ds41_gpu_graph *g, ds4_engram_history *history,
                              const int *tokens, uint32_t count, uint32_t *ids) {
    uint8_t *mask = NULL;
    if (g->image_count) {
        mask = malloc(count);
        if (!mask) return false;
        ds41_text_mask(g, g->pos, count, mask);
    }
    const ds4_engram_shape shape = ds4_engram_layout_shape(&g->engram);
    const bool ok = ds4_engram_hash(&shape, history->tail, DS4_ENGRAM_NGRAM - 1, tokens, mask, count, ids);
    free(mask);
    return ok;
}

static bool ds41_embed(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                        ds4_gpu_tensor *out, ds4_gpu_tensor *scratch, int token, uint32_t pos) {
    const ds4_vision_span *image = ds4_vision_span_at(g->images, g->image_count, pos);
    if (!image) return ds4_gpu_embed_token_hc_tensor(out, m->map, m->size,
        w->token_embd->abs_offset, DS4_N_VOCAB, (uint32_t)token, DS4_N_EMBD, DS4_N_HC);
    if (!image->embedding.data) return false;
    const float *data = image->embedding.data + (uint64_t)(pos - image->token_start) * DS4_N_EMBD;
    return ds4_gpu_tensor_write(scratch, 0, data, (uint64_t)DS4_N_EMBD * sizeof(float)) &&
        ds4_gpu_repeat_hc_tensor(out, scratch, DS4_N_EMBD, DS4_N_HC);
}

static bool ds41_embed_rows(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                            const int *tokens, uint32_t start, uint32_t count, bool queued) {
    const float initial_pre[] = {1, 0, 0, 0};
    if (g->image_count || getenv("DS4_METAL_DISABLE_V41_BATCH_EMBED")) {
        for (uint32_t t = 0; t < count; t++)
            if (!ds4_gpu_tensor_write(g->rows_view[t].pre, 0, initial_pre, sizeof(initial_pre)) ||
                !ds41_embed(g, m, w, g->rows_view[t].residual, g->rows_view[t].x, tokens[t], start + t))
                return false;
        return true;
    }
    for (uint32_t t = 0; t < count; t++)
        if (tokens[t] < 0 || (uint32_t)tokens[t] >= DS4_N_VOCAB) return false;
    float *pre = calloc((size_t)count * DS4_N_HC, sizeof(float));
    if (!pre) return false;
    for (uint32_t t = 0; t < count; t++) pre[(size_t)t * DS4_N_HC] = 1;
    const uint64_t pre_bytes = (uint64_t)count * DS4_N_HC * sizeof(float);
    const bool ok = (queued ? ds4_gpu_tensor_write_queued(g->batch.pre, 0, pre, pre_bytes) :
                              ds4_gpu_tensor_write(g->batch.pre, 0, pre, pre_bytes)) &&
        ds4_gpu_embed_tokens_hc_rows_tensor(g->batch.residual, g->batch.x, g->prefill_tokens,
            m->map, m->size, w->token_embd->abs_offset, DS4_N_VOCAB, count, DS4_N_EMBD, DS4_N_HC);
    free(pre);
    static bool said;
    if (ok && !said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 prefill embeds a chunk's %u rows in one gather and one expand "
                        "(DS4_METAL_DISABLE_V41_BATCH_EMBED=1 embeds a row at a time)\n", count);
    }
    return ok;
}

static bool ds41_tp_shared_owner(const ds41_gpu_graph *g) {
    return g->tp_world > 1 && !getenv("DS4_METAL_DISABLE_V41_TP_SHARED_OWNER");
}

static bool ds41_tp_runs_shared(const ds41_gpu_graph *g, uint32_t il) {
    if (!ds41_tp_shared_owner(g)) return true;
    const uint32_t group_heads = DS4_N_OUT_GROUP ? DS4_N_HEAD / DS4_N_OUT_GROUP : 0u;
    if (DS4_N_OUT_GROUP == 8u && group_heads > 0u && g->tp_heads < DS4_N_HEAD &&
        (g->tp_head0 % group_heads) == 0u && (g->tp_heads % group_heads) == 0u) {
        const uint32_t slot = (((il & 1u) << 2) | (il & 2u) | ((il >> 2) & 1u)) * group_heads;
        return slot >= g->tp_head0 && slot < g->tp_head0 + g->tp_heads;
    }
    return g->tp_rank == il % g->tp_world;
}

static void ds41_gate_prefetch_plans(const ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                     uint32_t il, bool verify_rows, bool head) {
#ifndef __APPLE__
    (void)g; (void)m; (void)w; (void)il; (void)verify_rows; (void)head;
    return;
#else
    if (g->tp_world <= 1 || g->streaming || !ds4_gpu_tp_gate_prefetch_on()) return;
    const ds4_layer_weights *l = &w->layer[il];
    ds4_gate_prefetch attn = {0}, ffn = {0};
    ds4_gate_prefetch_tensor(&attn, l->hc_ffn_fn);
    if (!ds4_gpu_narrow_w16(m->map, l->ffn_gate_inp->abs_offset) &&
        !(verify_rows && ds4_gpu_narrow_has(m->map, l->ffn_gate_inp->abs_offset)))
        ds4_gate_prefetch_tensor(&attn, l->ffn_gate_inp);
    if (ds41_tp_runs_shared(g, il)) {
        ds4_gate_prefetch_tensor(&attn, l->ffn_gate_shexp);
        ds4_gate_prefetch_tensor(&attn, l->ffn_up_shexp);
        ds4_gate_prefetch_tensor(&attn, l->ffn_down_shexp);
    }
    ds4_gate_prefetch_set(&attn, DS4_TP_GATE_ATTN, m, "V4.1", verify_rows);
    if (il < g->layer_end) {
        const ds4_layer_weights *n = &w->layer[il + 1u];
        const uint32_t group_heads = DS4_N_HEAD / DS4_N_OUT_GROUP;
        ds4_gate_prefetch_tensor(&ffn, n->hc_attn_fn);
        ds4_gate_prefetch_tensor(&ffn, n->attn_q_a);
        ds4_gate_prefetch_tensor(&ffn, n->attn_kv);
        ds4_gate_prefetch_rows(&ffn, n->attn_q_b, (uint64_t)g->tp_head0 * DS4_N_HEAD_DIM,
                               (uint64_t)g->tp_heads * DS4_N_HEAD_DIM);
        if (ds41_kv_source(il + 1u)) {
            ds4_gate_prefetch_tensor(&ffn, n->attn_compressor_kv);
            if (ds4_layer_compress_ratio(il + 1u) == 2)
                ds4_gate_prefetch_tensor(&ffn, n->attn_compressor_gate);
        }
        if (ds41_index_source(il + 1u)) ds4_gate_prefetch_tensor(&ffn, n->indexer_proj);
        ds4_gate_prefetch_rows(&ffn, n->attn_output_a, (uint64_t)(g->tp_head0 / group_heads) * DS4_N_LORA_O,
                               (uint64_t)(g->tp_heads / group_heads) * DS4_N_LORA_O);
    } else if (head) {
        const uint64_t half = w->output->dim[1] / 2u;
        ds4_gate_prefetch_rows(&ffn, w->output, g->tp_logits_half ? g->tp_rank * half : 0u,
                               g->tp_logits_half ? half : w->output->dim[1]);
    }
    ds4_gate_prefetch_set(&ffn, DS4_TP_GATE_FFN, m, "V4.1", verify_rows);
#endif
}

static bool ds41_sum_partial(ds41_gpu_graph *g, ds4_gpu_tensor *x,
                             uint32_t il, uint32_t gate) {
    if (g->tp_world <= 1) return true;
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    if (!ds4_tp_slot_copy(g->tp_out[slot], x, (uint64_t)DS4_N_EMBD * 4u) ||
        !ds4_gpu_tp_gate_encode(il, gate)) return false;
    if (g->tp_world > 2)
        return ds4_tp_slot_copy(x, g->tp_rank ? g->tp_in[slot] : g->tp_out[slot],
                                (uint64_t)DS4_N_EMBD * 4u);
    ds4_gpu_tensor *first = g->tp_rank ? g->tp_in[slot] : g->tp_out[slot];
    ds4_gpu_tensor *second = g->tp_rank ? g->tp_out[slot] : g->tp_in[slot];
    return ds4_gpu_add_tensor(x, first, second, DS4_N_EMBD) != 0;
}

static bool ds41_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                      const ds4_model *m, const ds4_tensor *weight) {
    return DS41_ROUNDED(ds4_gpu_rms_norm_weight_tensor(out, in, m->map, m->size,
        weight->abs_offset, (uint32_t)weight->dim[0], DS4_RMS_EPS), out, (uint32_t)weight->dim[0]);
}

static bool ds41_gate_into_expand(const ds41_gpu_graph *g) {
    static int no_bracket = -1;
    if (no_bracket < 0) no_bracket = getenv("DS4_METAL_DISABLE_STORE_BF16") != NULL;
    return g->tp_world > 1 && !no_bracket && ds41_fuse(g, "gatesum");
}

static bool ds41_gate_deferred(ds41_gpu_graph *g, ds4_gpu_tensor *x, uint32_t il, uint32_t gate,
                               const ds4_gpu_tensor *sum[2]) {
    const uint32_t slot = il * DS4_TP_GATES_PER_LAYER + gate;
    if (!ds4_tp_slot_copy(g->tp_out[slot], x, (uint64_t)DS4_N_EMBD * 4u) ||
        !ds4_gpu_tp_gate_encode(il, gate)) return false;
    sum[0] = g->tp_rank ? g->tp_in[slot] : g->tp_out[slot];
    sum[1] = g->tp_world > 2 ? NULL : g->tp_rank ? g->tp_out[slot] : g->tp_in[slot];
    return true;
}

static bool ds41_expand_sum(ds41_gpu_graph *g, ds4_gpu_tensor *out, const ds4_gpu_tensor *sum[2],
                            const ds4_gpu_tensor *residual, const ds4_gpu_tensor *split) {
    ds4_gpu_core_store_bf16_begin();
    bool ok = sum[1] ? ds4_gpu_hc_expand_add_split_tensor(out, sum[0], sum[1], residual, split, DS4_N_EMBD, DS4_N_HC)
                     : ds4_gpu_hc_expand_split_tensor(out, sum[0], residual, split, DS4_N_EMBD, DS4_N_HC);
    const bool taken = ds4_gpu_core_store_bf16_end();
    if (ok && !taken)
        ok = (sum[1] ? ds4_gpu_add_tensor(g->block, sum[0], sum[1], DS4_N_EMBD)
                     : ds4_tp_slot_copy(g->block, sum[0], (uint64_t)DS4_N_EMBD * 4u)) &&
             ds41_bf16(g->block, DS4_N_EMBD) &&
             DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(out, g->block, residual, split, DS4_N_EMBD, DS4_N_HC),
                          out, DS4_N_EMBD * DS4_N_HC);
    sum[0] = sum[1] = NULL;
    return ok;
}

static void ds41_batch_gate_said(uint32_t rows) {
    static bool said;
    if (said) return;
    said = true;
    fprintf(stderr, "ds4: V4.1 sums a tensor world's few-row partials through the batched gate "
                    "(%u rows; DS4_TP_BIG_GATE_ROWS=1 takes the big gate)\n", rows);
}

static bool ds41_gate_rows_into_expand(const ds41_gpu_graph *g, const ds41_gpu_graph *row,
                                       uint32_t il, uint32_t gate, uint32_t rows) {
    if (!ds41_gate_into_expand(g) || !ds41_fuse(row, "gatesum") || row->steer.dirs) return false;
    if (il >= DS4_N_LAYER || !ds4_tp_rows_take_flag_gate(rows)) return false;
    const uint32_t bs = ds4_tp_batch_slot(il, gate);
    return g->tp_batch_out && g->tp_batch_in && g->tp_batch_out[bs] && g->tp_batch_in[bs];
}

static ds4_gpu_tensor *ds41_gate_rows_slot(const ds41_gpu_graph *g, uint32_t il, uint32_t gate,
                                           uint32_t rows) {
    return ds4_gpu_tensor_view(g->tp_batch_out[ds4_tp_batch_slot(il, gate)], 0,
                               (uint64_t)rows * DS4_N_EMBD * sizeof(float));
}

static bool ds41_gate_rows_deferred(ds41_gpu_graph *g, uint32_t il, uint32_t gate, uint32_t rows,
                                    ds4_gpu_tensor *sum[2]) {
    const uint32_t bs = ds4_tp_batch_slot(il, gate);
    const uint64_t bytes = (uint64_t)rows * DS4_N_EMBD * sizeof(float);
    if (!ds4_gpu_tp_batch_gate_encode(il, gate, rows)) return false;
    ds41_batch_gate_said(rows);
    sum[0] = ds4_gpu_tensor_view(g->tp_rank ? g->tp_batch_in[bs] : g->tp_batch_out[bs], 0, bytes);
    if (!sum[0]) return false;
    if (g->tp_world > 2) return true;
    sum[1] = ds4_gpu_tensor_view(g->tp_rank ? g->tp_batch_out[bs] : g->tp_batch_in[bs], 0, bytes);
    if (!sum[1]) {
        ds4_gpu_tensor_free(sum[0]);
        sum[0] = NULL;
        return false;
    }
    return true;
}

static void ds41_gate_rows_sums_free(ds4_gpu_tensor *sum[2]) {
    ds4_gpu_tensor_free(sum[0]);
    ds4_gpu_tensor_free(sum[1]);
    sum[0] = sum[1] = NULL;
}

static bool ds41_gate_rows_materialize(ds41_prefill_row *b, ds4_gpu_tensor *const sum[2],
                                       uint32_t rows) {
    return sum[0] &&
        (sum[1] ? ds4_gpu_add_tensor(b->block, sum[0], sum[1], rows * DS4_N_EMBD) :
                  ds4_tp_slot_copy(b->block, sum[0], (uint64_t)rows * DS4_N_EMBD * sizeof(float))) &&
        ds41_bf16(b->block, rows * DS4_N_EMBD);
}

static bool ds41_expand_rows_sum(ds41_prefill_row *b, ds4_gpu_tensor *out, ds4_gpu_tensor *sum[2],
                                 const ds4_gpu_tensor *residual, const ds4_gpu_tensor *split,
                                 uint32_t rows) {
    ds4_gpu_core_store_bf16_begin();
    bool ok = sum[1] ? ds4_gpu_hc_expand_add_split_tensor(out, sum[0], sum[1], residual, split,
                                                          DS4_N_EMBD, DS4_N_HC)
                     : ds4_gpu_hc_expand_split_tensor(out, sum[0], residual, split, DS4_N_EMBD, DS4_N_HC);
    const bool taken = ds4_gpu_core_store_bf16_end();
    if (ok && !taken)
        ok = ds41_gate_rows_materialize(b, sum, rows) &&
             DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(out, b->block, residual, split, DS4_N_EMBD,
                                                         DS4_N_HC),
                          out, rows * DS4_N_EMBD * DS4_N_HC);
    return ok;
}

static uint32_t ds41_tp_both_gates(uint32_t il) {
    (void)il;
    return (1u << DS4_TP_GATE_ATTN) | (1u << DS4_TP_GATE_FFN);
}

static bool ds41_sum_partial_batch(ds41_gpu_graph *g, ds4_gpu_tensor *x,
                                   uint32_t il, uint32_t count, uint32_t gate) {
    if (g->tp_world <= 1) return true;
    if (ds4_tp_rows_take_flag_gate(count) && g->tp_batch_out && g->tp_batch_in && il < DS4_N_LAYER) {
        const uint32_t bs = ds4_tp_batch_slot(il, gate);
        if (g->tp_batch_out[bs] && g->tp_batch_in[bs]) {
            ds41_batch_gate_said(count);
            const uint64_t bytes = (uint64_t)count * DS4_N_EMBD * sizeof(float);
            if (!ds4_tp_slot_copy(g->tp_batch_out[bs], x, bytes) ||
                !ds4_gpu_tp_batch_gate_encode(il, gate, count)) return false;
            if (g->tp_world == 2)
                return ds4_gpu_add_tensor(x, g->tp_rank ? g->tp_batch_in[bs] : g->tp_batch_out[bs],
                                          g->tp_rank ? g->tp_batch_out[bs] : g->tp_batch_in[bs],
                                          count * DS4_N_EMBD) != 0;
            return ds4_tp_slot_copy(x, g->tp_rank == 0 ? g->tp_batch_out[bs] : g->tp_batch_in[bs], bytes) != 0;
        }
    }
    ds4_gpu_tensor *peer = g->batch.q;
    const uint64_t bytes = (uint64_t)count * DS4_N_EMBD * sizeof(float);
    if (g->tp_world > 2) {
        const uint64_t in_bytes = (uint64_t)(g->tp_world - 1u) * bytes;
        if (ds4_gpu_tensor_bytes(peer) < in_bytes) {
            if (!g->tp_bounce_in || ds4_gpu_tensor_bytes(g->tp_bounce_in) < in_bytes) {
                if (!ds4_gpu_tp_pending_release_block()) return false;
                ds4_gpu_tensor_free(g->tp_bounce_in);
                g->tp_bounce_in = ds4_gpu_tensor_alloc(in_bytes);
            }
            peer = g->tp_bounce_in;
            if (!peer) return false;
        }
        return ds4_gpu_tp_big_gate_encode_kind(il, gate, count, x, bytes, peer, bytes, DS4_TP_BIG_SHAPE_REDUCE) &&
            (g->tp_rank == 0 || ds4_tp_slot_copy(x, peer, bytes));
    }
    if (!ds4_gpu_tp_big_gate_encode_kind(il, gate, count, x, bytes, peer, bytes,
                                         DS4_TP_BIG_SHAPE_REDUCE)) return false;
    return ds4_gpu_add_tensor(x, g->tp_rank ? peer : x,
        g->tp_rank ? x : peer, count * DS4_N_EMBD) != 0;
}

static bool ds41_rope(ds4_gpu_tensor *x, uint32_t heads, uint32_t width,
                      uint32_t il, uint32_t pos, bool inverse) {
    return ds4_gpu_dsv41_rope(x, width, heads, 1, pos,
                              ds4_layer_compress_ratio(il) != 0, inverse);
}

static bool ds41_hc_mix(ds41_gpu_graph *g, const ds4_model *m,
                        const ds4_layer_weights *l, bool ffn) {
    const ds4_gpu_tensor *residual = ffn ? g->after_attn : g->residual;
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
    const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
    return ds4_gpu_rms_norm_plain_tensor(g->flat_norm, residual,
               DS4_N_HC * DS4_N_EMBD, DS4_RMS_EPS) &&
           ds41_matmul(g->mix, m, fn, g->flat_norm, false) &&
           ds4_gpu_hc_split_sinkhorn_tensor(ffn ? g->ffn_split : g->attn_split,
               g->mix, m->map, m->size, scale->abs_offset, base->abs_offset,
               DS4_N_HC, DS4_N_HC_SINKHORN_ITER, DS4_HC_EPS);
}

static bool ds41_seam_folds(const ds41_gpu_graph *g, const ds4_layer_weights *l, bool ffn) {
    if (!g->seam_fold || g->seam_mix_pending || !ds41_fuse(g, "seamfold")) return false;
    if (!ffn) return l->attn_q_b->type == DS4_TENSOR_Q8_0;
    return ds41_fuse(g, "rmid") && ds41_tp_runs_shared(g, g->seam_fold_il) &&
        l->ffn_gate_inp->type == DS4_TENSOR_F32 && l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0;
}

static ds4_gpu_seam_mix ds41_seam_mix_of(ds41_gpu_graph *g, const ds4_layer_weights *l, bool ffn) {
    return (ds4_gpu_seam_mix) {
        .mix = g->mix,
        .split = ffn ? g->ffn_split : g->attn_split,
        .residual_hc = ffn ? g->after_attn : g->residual,
        .mix_weight_offset = (ffn ? l->hc_ffn_fn : l->hc_attn_fn)->abs_offset,
        .scale_offset = (ffn ? l->hc_ffn_scale : l->hc_attn_scale)->abs_offset,
        .base_offset = (ffn ? l->hc_ffn_base : l->hc_attn_base)->abs_offset,
        .n_embd = DS4_N_EMBD,
        .n_hc = DS4_N_HC,
        .sinkhorn_iters = DS4_N_HC_SINKHORN_ITER,
        .eps = DS4_RMS_EPS,
        .hc_eps = DS4_HC_EPS,
    };
}

static bool ds41_seam_mix_flush(ds41_gpu_graph *g, const ds4_model *m) {
    const ds4_layer_weights *l = g->seam_mix_pending;
    if (!l) return true;
    const bool ffn = g->seam_mix_ffn;
    g->seam_mix_pending = NULL;
    const ds4_tensor *norm = ffn ? l->ffn_norm : l->attn_norm;
    return ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(g->mix, g->x, g->norm, ffn ? g->ffn_split : g->attn_split,
        ffn ? g->after_attn : g->residual, ffn ? g->attn_split : g->pre_in ? g->pre_in : g->pre, m->map, m->size,
        (ffn ? l->hc_ffn_fn : l->hc_attn_fn)->abs_offset, (ffn ? l->hc_ffn_scale : l->hc_attn_scale)->abs_offset,
        (ffn ? l->hc_ffn_base : l->hc_attn_base)->abs_offset, norm->abs_offset, DS4_N_EMBD, DS4_N_HC,
        DS4_N_HC_SINKHORN_ITER, DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS, 2) > 0;
}

static bool ds41_seam(ds41_gpu_graph *g, const ds4_model *m,
                      const ds4_layer_weights *l, bool ffn) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    const ds4_tensor *norm = ffn ? l->ffn_norm : l->attn_norm;
    if (ds41_fuse(g, "seam") && fn->type == DS4_TENSOR_F16) {
        const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
        const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
        if (ds41_seam_folds(g, l, ffn)) {
            const ds4_gpu_tensor *res_hc = ffn ? g->after_attn : g->residual;
            const ds4_gpu_tensor *pre_p = ffn ? g->attn_split : g->pre_in ? g->pre_in : g->pre;
            int rc = 0;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
            rc = ds4_gpu_dsv41_hc_prev_pre_collapse_rbf16(g->x, g->norm, res_hc, pre_p,
                m->map, m->size, norm->abs_offset, DS4_N_EMBD, DS4_N_HC, DS4_RMS_EPS);
#endif
            if (rc == 0) {
                rc = ds4_gpu_hc_seam_prev_pre_part_rbf16_tensor(g->mix, g->x, g->norm,
                    ffn ? g->ffn_split : g->attn_split, res_hc, pre_p, m->map, m->size, fn->abs_offset,
                    scale->abs_offset, base->abs_offset, norm->abs_offset, DS4_N_EMBD, DS4_N_HC,
                    DS4_N_HC_SINKHORN_ITER, DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS, 1);
            }
            if (rc != 0) {
                if (rc > 0) {
                    g->seam_mix_pending = l;
                    g->seam_mix_ffn = ffn;
                }
                return rc > 0;
            }
        }
        const int rc = ds4_gpu_hc_seam_prev_pre_rbf16_tensor(g->mix, g->x, g->norm,
            ffn ? g->ffn_split : g->attn_split, ffn ? g->after_attn : g->residual,
            ffn ? g->attn_split : g->pre_in ? g->pre_in : g->pre, m->map, m->size, fn->abs_offset,
            scale->abs_offset,
            base->abs_offset, norm->abs_offset, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_SINKHORN_ITER,
            DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS);
        if (rc != 0) return rc > 0;
    }
    return ds41_hc_mix(g, m, l, ffn) &&
        DS41_ROUNDED(ffn ? ds4_gpu_hc_weighted_sum_split_tensor(g->x, g->after_attn, g->attn_split,
                                                                DS4_N_EMBD, DS4_N_HC)
                         : ds4_gpu_hc_weighted_sum_tensor(g->x, g->residual, g->pre_in ? g->pre_in : g->pre,
                                                          DS4_N_EMBD, DS4_N_HC),
                     g->x, DS4_N_EMBD) &&
        ds41_norm(g->norm, g->x, m, norm);
}

static bool ds41_attention_low(ds41_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l) {
    const uint32_t group_heads = DS4_N_HEAD / DS4_N_OUT_GROUP;
    const uint32_t groups = g->tp_heads / group_heads;
    const uint32_t group0 = g->tp_head0 / group_heads;
    uint64_t output_row;
    return tensor_nbytes(l->attn_output_a->type, 4096, &output_row) &&
        DS41_ROUNDED(ds4_gpu_attention_output_low_q8_tensor(g->low, m->map, m->size,
            l->attn_output_a->abs_offset + (uint64_t)group0 * 1024u * output_row,
            4096, 1024, groups, g->heads), g->low, groups * DS4_N_LORA_O);
}

static bool ds41_attention_output(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l) {
    const uint32_t group_heads = DS4_N_HEAD / DS4_N_OUT_GROUP;
    const uint32_t groups = g->tp_heads / group_heads;
    const uint32_t group0 = g->tp_head0 / group_heads;
    if (!ds41_attention_low(g, m, l)) return false;
    if (g->tp_world > 1)
        return metal_graph_matmul_dense_quant_kslice(g->block, m, l->attn_output_b,
            8192, (uint64_t)group0 * 1024u,
            (uint64_t)groups * 1024u, DS4_N_EMBD, g->low, 0);
    if (ds41_fused_decode(g, "outb") && l->attn_output_b->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_matmul_q8_0_hc_expand_rbf16_tensor(g->after_attn, g->block, m->map, m->size,
            l->attn_output_b->abs_offset, (uint64_t)groups * 1024u, DS4_N_EMBD, g->low,
            g->residual, g->attn_split, DS4_N_EMBD, DS4_N_HC)) {
        g->attn_expanded = true;
        return true;
    }
    return ds41_matmul(g->block, m, l->attn_output_b, g->low, true);
}

static bool ds41_attention_publish_compressed(ds41_gpu_graph *g, const ds4_model *m,
                                              const ds4_layer_weights *l, uint32_t il) {
    const uint32_t pos = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (pos + 1u) / ratio : 0u;
    const uint32_t rope_pos = pos + 1u - ratio;
    return ds41_norm(g->latent, g->latent, m, l->attn_compressor_norm) &&
        ds41_matmul(g->index_k, m, l->indexer_attn_k, g->latent, true) &&
        ds41_norm(g->index_k, g->index_k, m, l->indexer_k_norm) &&
        ds41_rope(g->index_k, 1, DS4_N_INDEXER_HEAD_DIM, il, rope_pos, false) &&
        ds41_store_rows(g->index_k, 128, 1, DS4_GPU_ACT_FP4_E8M0, g->index_cache[owner], n_comp - 1u) &&
        ds41_rope(g->latent, 1, 512, il, rope_pos, false) &&
        ds41_store_rows(g->latent, 512, 1, DS4_GPU_ACT_FP4_E4M3, g->compressed[owner], n_comp - 1u);
}

static bool ds41_attention_publish(ds41_gpu_graph *g, const ds4_model *m,
                                   const ds4_layer_weights *l, uint32_t il) {
    const uint32_t pos = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    if (ds41_kv_source(il) && !g->publish_done) {
        if (!g->rows_projected && !ds41_matmul(g->pool_kv, m, l->attn_compressor_kv, g->norm, ratio == 1)) return false;
        if (ratio == 2) {
            if ((!g->rows_projected && !ds41_matmul(g->pool_score, m, l->attn_compressor_gate, g->norm, false)) ||
                !ds4_gpu_dsv41_pool2(g->latent, g->pool_kv, g->pool_score,
                    g->previous_kv[owner], g->previous_score[owner], 512, 1, pos)) return false;
        } else if (!g->rows_projected && !ds4_gpu_tensor_copy(g->latent, 0, g->pool_kv, 0, 512u * 4u)) return false;
        if ((pos + 1u) % ratio == 0 && !ds41_attention_publish_compressed(g, m, l, il)) return false;
    }
    return true;
}

static bool ds41_attention_candidates(ds41_gpu_graph *g, uint32_t il, bool masked) {
    const uint32_t pos = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t n_comp = ratio ? (pos + 1u) / ratio : 0u;
    if (n_comp && ds41_index_source(il)) {
        if (il == 20) {
            const uint32_t blocks = (n_comp + 7u) / 8u, top = blocks < 2048u ? blocks : 2048u;
            if (!ds4_gpu_dsv41_candidate_blocks(g->block_scores, g->index_scores, n_comp, 1, pos, ratio) ||
                !ds4_gpu_indexer_topk_tensor(g->block_selected, g->block_scores, blocks, 1, top) ||
                !ds4_gpu_core_topk_mask_tensor(g->block_mask, g->block_selected, blocks, 1, top)) return false;
        } else if (il > 20 && !masked &&
            !ds4_gpu_dsv41_candidate_filter(g->index_scores, g->block_mask, n_comp, 1, pos, ratio)) return false;
    }
    return true;
}

static bool ds41_attention_pick(ds41_gpu_graph *g, uint32_t il, bool masked) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const uint32_t n_comp = ratio ? (g->pos + 1u) / ratio : 0;
    const uint32_t top = n_comp < DS4_N_INDEXER_TOP_K ? n_comp : DS4_N_INDEXER_TOP_K;
    if (!ds41_attention_candidates(g, il, masked)) return false;
    if (!n_comp || !ds41_index_source(il)) return true;
    bool picked = false;
#ifdef __APPLE__
    if (n_comp >= 16384u && top == DS4_N_INDEXER_TOP_K)
        picked = ds4_gpu_core_indexer_topk_select_tensor(g->selected_comp, g->index_scores, n_comp, 1, top) != 0;
#endif
    return (picked || ds4_gpu_indexer_topk_tensor(g->selected_comp, g->index_scores, n_comp, 1, top)) &&
        ds41_dfly_capture_sel(g, il, g->selected_comp, g->pos, top);
}

static bool ds41_attention_select_published(ds41_gpu_graph *g, const ds4_model *m,
                                            const ds4_layer_weights *l, uint32_t il, bool projected) {
    const uint32_t pos = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (pos + 1u) / ratio : 0u;
    bool masked = false;
    if (n_comp && ds41_index_source(il)) {
        if ((!projected &&
             (!ds41_matmul_narrow(g->index_q, m, l->indexer_attn_q_b, g->qr) ||
              !ds41_rope(g->index_q, DS4_N_INDEXER_HEAD, 128, il, pos, false) ||
              !ds4_gpu_core_quantize(g->index_q, 128, DS4_N_INDEXER_HEAD, DS4_GPU_ACT_FP4_E8M0) ||
              !ds41_matmul(g->index_weights, m, l->indexer_proj, g->norm, true))) ||
#ifdef __APPLE__
            !((masked = il > 20 && ds41_fuse(g, "candidates") &&
                ds4_gpu_core_indexer_score_one_masked_tensor(g->index_scores, g->index_q,
                    g->index_weights, g->index_cache[owner], n_comp, DS4_N_INDEXER_HEAD, 128,
                    1.0f / 64.0f, ds41_key_format(), g->block_mask, 8)) ||
              ds4_gpu_core_indexer_score_one_tensor(g->index_scores, g->index_q, g->index_weights,
                g->index_cache[owner], n_comp, DS4_N_INDEXER_HEAD, 128, 1.0f / 64.0f,
                ds41_key_format()))) return false;
#else
            !ds4_gpu_dsv41_indexer_scores_batch(g->index_scores, g->index_q, g->index_weights,
                g->index_cache[owner], ds41_key_format(), n_comp, 1, pos, ratio)) return false;
#endif
    }
    return ds41_attention_pick(g, il, masked);
}

static bool ds41_attention_select(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il) {
    return ds41_attention_publish(g, m, l, il) &&
        ds41_attention_select_published(g, m, l, il, g->rows_projected);
}

static bool ds41_index_select_rows(ds41_gpu_graph *g, ds41_gpu_graph *rowg, ds41_prefill_row *b,
                                   uint32_t il, uint32_t pos0, uint32_t rows, bool projected) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (pos0 + rows) / ratio : 0u;
    if (!projected || !n_comp || !ds41_index_source(il) || rows == 0 || rows > 8u) return false;
    const uint32_t stride = (g->ctx + 7u) / 8u;
    const uint32_t first_visible = (pos0 + 1u) / ratio;
    ds4_gpu_tensor *scores = g->index_scores;
    if (!scores || !b->index_q || !b->index_weights || !b->selected_comp || !b->block_mask ||
        ds4_gpu_tensor_bytes(scores) < (uint64_t)rows * n_comp * sizeof(float) ||
        ds4_gpu_tensor_bytes(b->selected_comp) <
            (uint64_t)rows * DS4_N_INDEXER_TOP_K * sizeof(int32_t)) return false;
    bool masked = false;
    if (il > 20u && ds41_fuse(&rowg[0], "candidates"))
        masked = ds4_gpu_core_indexer_score_rows_q_tensor(scores, b->index_q, b->index_weights,
            g->index_cache[owner], n_comp, rows, pos0, ratio, ds41_key_format(), 1.0f / 64.0f,
            b->block_mask, stride) != 0;
    if (!masked && !ds4_gpu_core_indexer_score_rows_q_tensor(scores, b->index_q, b->index_weights,
            g->index_cache[owner], n_comp, rows, pos0, ratio, ds41_key_format(), 1.0f / 64.0f,
            NULL, 0)) return false;
    if (!masked && il > 20u &&
        !ds4_gpu_dsv41_candidate_filter_rows(scores, b->block_mask, n_comp, rows, pos0, ratio,
                                             stride)) return false;
    if (il == 20u) {
        const uint32_t blocks = (n_comp + 7u) / 8u;
        const uint32_t top = blocks < 2048u ? blocks : 2048u;
        if (!ds4_gpu_dsv41_candidate_blocks(g->block_scores, scores, n_comp, rows, pos0, ratio) ||
            !ds4_gpu_indexer_topk_tensor(g->block_selected, g->block_scores, blocks, rows, top) ||
            !ds4_gpu_core_topk_mask_rows_tensor(b->block_mask, g->block_selected, blocks, rows,
                                                top, stride)) return false;
    }
    bool picked = false;
    if (first_visible >= 1024u)
        picked = ds4_gpu_dsv41_indexer_topk_batch(b->selected_comp, scores, n_comp, rows, pos0,
                                                  ratio) != 0;
    else
        picked = ds4_gpu_indexer_topk_rows_tensor(b->selected_comp, scores, n_comp, rows,
                                                  DS4_N_INDEXER_TOP_K, pos0, ratio) != 0;
    for (uint32_t i = 0; !picked && i < rows; i++) {
        const uint32_t visible = (pos0 + i + 1u) / ratio;
        ds4_gpu_tensor *row_scores = ds4_gpu_tensor_view(scores,
            (uint64_t)i * n_comp * sizeof(float), (uint64_t)visible * sizeof(float));
        const uint32_t top = visible < DS4_N_INDEXER_TOP_K ? visible : DS4_N_INDEXER_TOP_K;
        const bool ok = row_scores && ds4_gpu_indexer_topk_tensor(rowg[i].selected_comp, row_scores,
                                                                 visible, 1, top);
        ds4_gpu_tensor_free(row_scores);
        if (!ok) return false;
    }
    if (!ds41_dfly_capture_sel_rows(g, il, b->selected_comp, pos0, rows)) return false;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1's verify rows pick their compressed rows in one indexer pass a layer\n");
    }
    return true;
}

static bool ds41_q_b(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t q_dim) {
    if (g->seam_mix_pending && !g->seam_mix_ffn) {
        const ds4_gpu_seam_mix seam = ds41_seam_mix_of(g, g->seam_mix_pending, false);
        uint64_t row_bytes;
        const int rc = tensor_nbytes(l->attn_q_b->type, l->attn_q_b->dim[0], &row_bytes) ?
            ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(g->q, m->map, m->size,
                l->attn_q_b->abs_offset + (uint64_t)g->tp_head0 * DS4_N_HEAD_DIM * row_bytes,
                (uint64_t)l->attn_q_b->dim[0], q_dim, g->qr, &seam) : 0;
        if (rc != 0) {
            g->seam_mix_pending = NULL;
            static bool said;
            if (!said && rc > 0) {
                said = true;
                fprintf(stderr, "ds4: V4.1's attention seam runs its mix in q_b's dispatch\n");
            }
            return rc > 0;
        }
        if (!ds41_seam_mix_flush(g, m)) return false;
    }
    return ds41_matmul_rows(g->q, m, l->attn_q_b, g->qr, g->tp_head0 * DS4_N_HEAD_DIM, q_dim);
}

static bool ds41_attention_project(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_layer_weights *l) {
    const uint32_t q_dim = g->tp_heads * DS4_N_HEAD_DIM;
    if (ds41_fuse(g, "qkv") && l->attn_q_a->type == DS4_TENSOR_Q8_0 &&
        l->attn_kv->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_matmul_q8_0_pair_rbf16_tensor(g->qr, g->kv, m->map, m->size,
            l->attn_q_a->abs_offset, l->attn_kv->abs_offset, (uint64_t)l->attn_q_a->dim[0],
            (uint64_t)l->attn_q_a->dim[1], (uint64_t)l->attn_kv->dim[1], g->norm, 1) &&
        ds4_gpu_core_qkv_rms_norm_rbf16_tensor(g->qr, g->qr, m->map, m->size,
            l->attn_q_a_norm->abs_offset, (uint32_t)l->attn_q_a_norm->dim[0], g->kv, g->kv,
            l->attn_kv_a_norm->abs_offset, (uint32_t)l->attn_kv_a_norm->dim[0], DS4_RMS_EPS))
        return ds41_q_b(g, m, l, q_dim);
    return ds41_matmul(g->qr, m, l->attn_q_a, g->norm, true) &&
        ds41_norm(g->qr, g->qr, m, l->attn_q_a_norm) &&
        ds41_q_b(g, m, l, q_dim) &&
        ds41_matmul(g->kv, m, l->attn_kv, g->norm, true) &&
        ds41_norm(g->kv, g->kv, m, l->attn_kv_a_norm);
}

static bool ds41_attn_nax_on(const ds41_gpu_graph *g) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (!g || g->quality) return false;
    const char *v = getenv("DS4_V41_ATTN_NAX");
    if (v && strcmp(v, "0") == 0) return false;
    return ds4_gpu_dsv41_tensor_ops_available() != 0;
#else
    (void)g;
    return false;
#endif
}

static bool ds41_attention_heads(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_layer_weights *l, uint32_t il) {
    const uint32_t pos = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (pos + 1u) / ratio : 0u;
    const uint32_t heads = g->tp_heads;
    const uint32_t head0 = g->tp_head0;
    const bool compressed = ratio != 0;
    const uint32_t attended = n_comp < DS4_N_INDEXER_TOP_K ? n_comp : DS4_N_INDEXER_TOP_K;
    const uint32_t n_raw = pos + 1u < 128u ? pos + 1u : 128u;
    const uint32_t raw_start = (pos + 1u - n_raw) % 128u;
    bool nax_done = false, back_done = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (ds41_attn_nax_on(g) && ds41_fuse(g, "gather")) {
        const bool nax_back = ds41_fuse(g, "reduceback") && !ds41_fuse_check("back");
        ds4_gpu_tensor *raw_arr[1] = { g->window[il] };
        ds4_gpu_tensor *comp_arr[1] = { n_comp ? g->compressed[owner] : NULL };
        ds4_gpu_tensor *ids_arr[1] = { n_comp ? g->selected_comp : NULL };
        const uint32_t n_raw_arr[1] = { n_raw }, start_arr[1] = { raw_start };
        const uint32_t cr_arr[1] = { n_comp }, nc_arr[1] = { attended };
        const uint32_t brow_arr[1] = { 0u }, pos_arr[1] = { pos };
        const int nax_rc = ds4_gpu_dsv41_attention_nax_sessions(
            g->heads, m->map, m->size, l->attn_sinks->abs_offset + (uint64_t)head0 * sizeof(float),
            g->q, raw_arr, n_raw_arr, 128u, start_arr,
            comp_arr, ds41_comp_format(), cr_arr, ids_arr, nc_arr,
            NULL, NULL, brow_arr, pos_arr, heads, 1u, compressed, nax_back);
        if (nax_rc < 0) return false;
        if (nax_rc > 0) {
            static bool said_nax;
            if (!said_nax) {
                said_nax = true;
                fprintf(stderr, "ds4: V4.1 decode attention runs on the Metal 4 tensor units\n");
            }
            nax_done = true;
            back_done = nax_back;
            if (back_done) return true;
        }
    }
#endif
    const bool back_in_reduce = !nax_done && ds41_fuse(g, "reduceback") &&
        ds4_gpu_dsv41_reduce_heads_back(DS4_N_HEAD_DIM, heads, pos, compressed);
    const bool staged_gather = !nax_done && n_comp && ds41_fuse(g, "gather") &&
        ds4_gpu_attention_decode_heads_gather_tensor(g->heads, m->map, m->size,
            l->attn_sinks->abs_offset + (uint64_t)head0 * sizeof(float),
            g->q, g->window[il], n_raw, 128, raw_start,
            g->compressed[owner], ds41_comp_format(), n_comp, g->selected_comp, attended,
            heads, DS4_N_HEAD_DIM);
    if (!nax_done && !staged_gather && n_comp && !ds4_gpu_dsv41_gather_kv(g->selected_kv, g->compressed[owner],
                                         ds41_comp_format(), g->selected_comp, n_comp,
                                         attended)) return false;
    if (!nax_done && !staged_gather && !ds4_gpu_attention_decode_heads_tensor(g->heads, m->map, m->size,
            l->attn_sinks->abs_offset + (uint64_t)head0 * sizeof(float),
            g->q, g->window[il], n_raw, 128, raw_start,
            g->selected_kv, 0, attended, NULL, 0,
            heads, DS4_N_HEAD_DIM)) { ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0); return false; }
    if (!nax_done) {
        back_done = back_in_reduce && ds4_gpu_attention_decode_reduce_epilogue_used();
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
    }
    static bool said_gather, said_back;
    if (staged_gather && !said_gather) {
        said_gather = true;
        fprintf(stderr, "ds4: V4.1 decode attention gathers its selected rows in its staging\n");
    }
    if (back_done && !said_back) {
        said_back = true;
        fprintf(stderr, "ds4: V4.1 decode attention runs the heads' back in its reduce\n");
    }
    const uint64_t heads_bytes = (uint64_t)heads * DS4_N_HEAD_DIM * sizeof(float);
    ds4_gpu_tensor *check_in = ds41_fuse(g, "back") && ds41_fuse_check("back") ?
        ds41_check_scratch(0, heads_bytes) : NULL;
    if (check_in && !ds4_gpu_tensor_copy(check_in, 0, g->heads, 0, heads_bytes)) return false;
    const int back = back_done ? 1 : ds41_fuse(g, "back") ?
        ds4_gpu_dsv41_heads_round_unrope(g->heads, DS4_N_HEAD_DIM, heads, pos, compressed) : 0;
    if (back < 0 ||
        (!back && (!ds41_bf16(g->heads, heads * DS4_N_HEAD_DIM) ||
                   !ds41_rope(g->heads, heads, DS4_N_HEAD_DIM, il, pos, true)))) return false;
    if (check_in && back > 0 && !back_done) {
        ds4_gpu_tensor *ref = ds41_check_scratch(1, heads_bytes);
        const ds4_gpu_tensor *in[] = {check_in};
        const uint32_t in_n[] = {heads * DS4_N_HEAD_DIM};
        const char *names[] = {"heads in"};
        if (!ref || !ds4_gpu_tensor_copy(ref, 0, check_in, 0, heads_bytes) ||
            !ds41_bf16(ref, heads * DS4_N_HEAD_DIM) ||
            !ds41_rope(ref, heads, DS4_N_HEAD_DIM, il, pos, true) ||
            !ds41_check_report("back", il, pos, g->heads, ref, heads * DS4_N_HEAD_DIM, in, in_n, names, 1))
            return false;
    }
    return true;
}

static bool ds41_matmul_conc(ds4_gpu_tensor *out, const ds4_model *m,
                             const ds4_tensor *weight, const ds4_gpu_tensor *in,
                             bool round, bool *need_bf16) {
    if (!round)
        return metal_graph_matmul_plain_tensor(out, m, weight, weight->dim[0], weight->dim[1], in, 1);
    ds4_gpu_core_store_bf16_begin();
    const bool ok = metal_graph_matmul_plain_tensor(out, m, weight, weight->dim[0], weight->dim[1], in, 1);
    const bool folded = ds4_gpu_core_store_bf16_end() != 0;
    if (ok && !folded) *need_bf16 = true;
    return ok;
}

static bool ds41_matmul_narrow_conc(ds4_gpu_tensor *out, const ds4_model *m,
                                    const ds4_tensor *weight, const ds4_gpu_tensor *in,
                                    bool *need_bf16) {
    if (!ds4_gpu_narrow_has(m->map, weight->abs_offset))
        return ds41_matmul_conc(out, m, weight, in, true, need_bf16);
    ds4_gpu_core_store_bf16_begin();
    const bool ok = ds4_gpu_matmul_narrow_tensor(out, m->map, weight->abs_offset,
                                                 (uint64_t)weight->dim[0], (uint32_t)weight->dim[1], in) != 0;
    const bool folded = ds4_gpu_core_store_bf16_end() != 0;
    if (ok && !folded) *need_bf16 = true;
    return ok;
}

static bool ds41_attention(ds41_gpu_graph *g, const ds4_model *m,
                           const ds4_layer_weights *l, uint32_t il, bool projected) {
    const uint32_t pos = g->pos;
    const uint32_t heads = g->tp_heads;
    if (!projected && !ds41_attention_project(g, m, l)) return false;
    if (g->seam_mix_pending && !g->seam_mix_ffn && !ds41_seam_mix_flush(g, m)) return false;
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const bool compressed = ratio != 0;
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (pos + 1u) / ratio : 0u;
    const bool do_front = !g->front_done && ds41_fuse(g, "front");
    const bool do_kv_proj = !g->rows_projected && ds41_kv_source(il) && !g->publish_done;
    const bool do_idx_proj = !g->rows_projected && n_comp && ds41_index_source(il);
    int front = g->front_done ? 1 : 0;
    bool need_pkv_bf16 = false, need_iq_bf16 = false, need_iw_bf16 = false, need_dummy = false;
    bool ok = true;
    const int cg_a1 = (do_front || do_kv_proj || do_idx_proj) ? ds4_gpu_concurrent_group_begin() : 0;
    if (do_front) {
        front = ds4_gpu_dsv41_rope_qkv_fp8_store(g->q, heads, g->kv, g->window[il],
            (uint64_t)(pos % 128u) * 512u * 4u, DS4_N_HEAD_DIM, pos, compressed);
        if (front < 0) ok = false;
    }
    if (ok && do_kv_proj) {
        ok = ds41_matmul_conc(g->pool_kv, m, l->attn_compressor_kv, g->norm, ratio == 1, &need_pkv_bf16);
        if (ok && ratio == 2)
            ok = ds41_matmul_conc(g->pool_score, m, l->attn_compressor_gate, g->norm, false, &need_dummy);
    }
    if (ok && do_idx_proj) {
        ok = ds41_matmul_narrow_conc(g->index_q, m, l->indexer_attn_q_b, g->qr, &need_iq_bf16) &&
             ds41_matmul_conc(g->index_weights, m, l->indexer_proj, g->norm, true, &need_iw_bf16);
    }
    ds4_gpu_concurrent_group_end(cg_a1);
    if (!ok) return false;
    if (need_pkv_bf16 || need_iq_bf16 || need_iw_bf16) {
        const int cg_bf = ds4_gpu_concurrent_group_begin();
        if (need_pkv_bf16) ok = ok && ds41_bf16(g->pool_kv, (uint32_t)l->attn_compressor_kv->dim[1]);
        if (need_iq_bf16) ok = ok && ds41_bf16(g->index_q, (uint32_t)l->indexer_attn_q_b->dim[1]);
        if (need_iw_bf16) ok = ok && ds41_bf16(g->index_weights, (uint32_t)l->indexer_proj->dim[1]);
        ds4_gpu_concurrent_group_end(cg_bf);
        if (!ok) return false;
    }
    if (!front) {
        const int cg_rq = ds4_gpu_concurrent_group_begin();
        ok = ds41_rope(g->q, heads, DS4_N_HEAD_DIM, il, pos, false) &&
             ds41_rope(g->kv, 1, DS4_N_HEAD_DIM, il, pos, false);
        ds4_gpu_concurrent_group_end(cg_rq);
        if (!ok ||
            !ds4_gpu_core_quantize(g->kv, DS4_N_HEAD_DIM, 1, DS4_GPU_ACT_FP8_E8M0) ||
            !ds4_gpu_tensor_copy(g->window[il], (uint64_t)(pos % 128u) * 512u * 4u,
                                 g->kv, 0, 512u * 4u))
            return false;
    }
    if (do_kv_proj || do_idx_proj) {
        if (do_kv_proj && ratio == 2 && do_idx_proj) {
            const int cg_a2 = ds4_gpu_concurrent_group_begin();
            ok = ds4_gpu_dsv41_pool2(g->latent, g->pool_kv, g->pool_score,
                    g->previous_kv[owner], g->previous_score[owner], 512, 1, pos) != 0 &&
                 ds41_rope(g->index_q, DS4_N_INDEXER_HEAD, 128, il, pos, false);
            ds4_gpu_concurrent_group_end(cg_a2);
            if (!ok) return false;
        } else {
            if (do_kv_proj) {
                if (ratio == 2) {
                    if (!ds4_gpu_dsv41_pool2(g->latent, g->pool_kv, g->pool_score,
                            g->previous_kv[owner], g->previous_score[owner], 512, 1, pos))
                        return false;
                } else if (!ds4_gpu_tensor_copy(g->latent, 0, g->pool_kv, 0, 512u * 4u)) {
                    return false;
                }
            }
            if (do_idx_proj && !ds41_rope(g->index_q, DS4_N_INDEXER_HEAD, 128, il, pos, false))
                return false;
        }
        if (do_idx_proj &&
            !ds4_gpu_core_quantize(g->index_q, 128, DS4_N_INDEXER_HEAD, DS4_GPU_ACT_FP4_E8M0))
            return false;
        if (do_kv_proj && (pos + 1u) % ratio == 0 && !ds41_attention_publish_compressed(g, m, l, il))
            return false;
        if (!do_kv_proj && !ds41_attention_publish(g, m, l, il))
            return false;
        if (!ds41_attention_select_published(g, m, l, il, g->rows_projected || do_idx_proj))
            return false;
    } else if (!ds41_attention_select(g, m, l, il)) {
        return false;
    }
    if (!g->heads_rows && !ds41_attention_heads(g, m, l, il)) return false;
    if (projected) return true;
    return ds41_attention_output(g, m, l) &&
           (g->tp_world <= 1 ||
            (ds41_gate_into_expand(g) ? ds41_gate_deferred(g, g->block, il, DS4_TP_GATE_ATTN, g->attn_sum) :
             DS41_ROUNDED(ds41_sum_partial(g, g->block, il, DS4_TP_GATE_ATTN), g->block, DS4_N_EMBD)));
}

static bool ds41_shared_mid(ds41_gpu_graph *g, const ds4_model *m,
                            const ds4_layer_weights *l) {
    if (ds41_fuse(g, "smid") && l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 &&
        ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(g->shared_mid, m->map, m->size,
            l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset, DS4_N_EMBD,
            DS4_N_FF_EXP, g->norm, DS4_SWIGLU_CLAMP_EXP)) return true;
    return ds41_matmul(g->shared_gate, m, l->ffn_gate_shexp, g->norm, true) &&
        ds41_matmul(g->shared_up, m, l->ffn_up_shexp, g->norm, true) &&
        DS41_ROUNDED(ds4_gpu_swiglu_tensor(g->shared_mid, g->shared_gate, g->shared_up,
                     DS4_N_FF_EXP, DS4_SWIGLU_CLAMP_EXP, 1.0f), g->shared_mid, DS4_N_FF_EXP);
}

static bool ds41_moe_partial(ds41_gpu_graph *g, const ds4_model *m,
                     const ds4_layer_weights *l, uint32_t il, uint32_t token) {
    uint64_t gate_row = 0, down_row = 0;
    if (!tensor_nbytes(l->ffn_gate_exps->type, DS4_N_EMBD, &gate_row) ||
        !tensor_nbytes(l->ffn_down_exps->type, DS4_N_FF_EXP, &down_row)) return false;
    const bool shared_owner = ds41_tp_shared_owner(g);
    ds4_gpu_tensor *routed = shared_owner ? g->block : g->routed;
    const ds4_tensor *bias = ds4_vision_span_at(g->images, g->image_count, g->pos) ? l->ffn_exp_probs_vl
                                                                                  : l->ffn_exp_probs_b;
    if (!bias) return false;
    const bool shared_here = ds41_tp_runs_shared(g, il);
    bool router_mid_done = false;
    const ds4_gpu_tensor *router16 = ds4_gpu_narrow_w16(m->map, l->ffn_gate_inp->abs_offset);
    const bool mix_here = g->seam_mix_pending && g->seam_mix_ffn;
    const ds4_gpu_seam_mix seam = mix_here ? ds41_seam_mix_of(g, g->seam_mix_pending, true) : (ds4_gpu_seam_mix){0};
    if (ds41_fuse(g, "rmid") && shared_here && l->ffn_gate_inp->type == DS4_TENSOR_F32 &&
        l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 && l->ffn_up_shexp->type == DS4_TENSOR_Q8_0) {
        const int rc = router16 ?
            (mix_here ?
             ds4_gpu_router_bf16w_shared_mid_select_rbf16_seam_mix_tensor(router16, g->selected, g->route_weights,
                g->route_probs, g->route_logits, g->shared_mid, m->map, m->size,
                bias->abs_offset, true, l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                DS4_N_EMBD, DS4_N_EXPERT, DS4_N_FF_EXP, g->norm, DS4_SWIGLU_CLAMP_EXP, DS4_EXPERT_WEIGHT_SCALE,
                &seam) :
             ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(router16, g->selected, g->route_weights,
                g->route_probs, g->route_logits, g->shared_mid, m->map, m->size,
                bias->abs_offset, true, l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                DS4_N_EMBD, DS4_N_EXPERT, DS4_N_FF_EXP, g->norm, DS4_SWIGLU_CLAMP_EXP, DS4_EXPERT_WEIGHT_SCALE)) :
            (mix_here ?
             ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(g->selected, g->route_weights,
                g->route_probs, g->route_logits, g->shared_mid, m->map, m->size, l->ffn_gate_inp->abs_offset,
                bias->abs_offset, true, l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                DS4_N_EMBD, DS4_N_EXPERT, DS4_N_FF_EXP, g->norm, DS4_SWIGLU_CLAMP_EXP, DS4_EXPERT_WEIGHT_SCALE,
                &seam) :
             ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(g->selected, g->route_weights,
                g->route_probs, g->route_logits, g->shared_mid, m->map, m->size, l->ffn_gate_inp->abs_offset,
                bias->abs_offset, true, l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
                DS4_N_EMBD, DS4_N_EXPERT, DS4_N_FF_EXP, g->norm, DS4_SWIGLU_CLAMP_EXP, DS4_EXPERT_WEIGHT_SCALE));
        if (rc < 0) return false;
        router_mid_done = rc > 0;
        if (router_mid_done && mix_here) {
            g->seam_mix_pending = NULL;
            static bool said;
            if (!said) {
                said = true;
                fprintf(stderr, "ds4: V4.1's FFN seam runs its mix in the router and shared mid's dispatch\n");
            }
        }
    }
    if (g->seam_mix_pending && g->seam_mix_ffn && !ds41_seam_mix_flush(g, m)) return false;
    if (!router_mid_done &&
        (!(router16 ? ds4_gpu_matmul_bf16w_tensor(g->route_logits, router16, DS4_N_EMBD, DS4_N_EXPERT, g->norm)
                    : ds41_matmul(g->route_logits, m, l->ffn_gate_inp, g->norm, false)) ||
         !ds4_gpu_router_select_tensor(g->selected, g->route_weights, g->route_probs,
            m->map, m->size, bias->abs_offset, 0, 0, token,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_EXPERT_WEIGHT_SCALE, 0, 0, true, false,
            g->route_logits))) return false;
    bool shared_queued = false;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    if (shared_owner && shared_here &&
        l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_down_shexp->type == DS4_TENSOR_Q8_0) {
        const int rc = ds4_gpu_dsv41_shared_start(g->shared, g->shared_gate,
            g->shared_up, g->shared_mid, g->norm, m->map, m->size,
            l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset,
            l->ffn_down_shexp->abs_offset, DS4_N_EMBD, DS4_N_FF_EXP,
            DS4_SWIGLU_CLAMP_EXP);
        if (rc < 0) return false;
        shared_queued = rc > 0;
    }
#endif
    const bool spair = (g->tp_world <= 1 || shared_owner) && shared_here && !shared_queued && router_mid_done &&
        !g->streaming && ds41_fuse(g, "spair") &&
        l->ffn_down_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_gate_exps->type == DS4_TENSOR_IQ2_XXS && l->ffn_up_exps->type == DS4_TENSOR_IQ2_XXS &&
        l->ffn_down_exps->type == DS4_TENSOR_Q2_K &&
        ds4_gpu_routed_moe_shared_down_q8_0_next(g->shared, m->map, m->size, l->ffn_down_shexp->abs_offset,
            DS4_N_FF_EXP, DS4_N_EMBD, g->shared_mid);
    const bool spair_block = spair && g->tp_world <= 1;
    const bool defer_down = !spair && !shared_owner && ds41_fused_decode(g, "sdown") &&
        l->ffn_down_shexp->type == DS4_TENSOR_Q8_0;
    if (shared_here && !shared_queued &&
        ((!router_mid_done && !ds41_shared_mid(g, m, l)) ||
        (!defer_down && !spair && !ds41_matmul(g->shared, m, l->ffn_down_shexp, g->shared_mid, true)))) return false;
    g->shared_down_deferred = shared_here && !shared_queued && defer_down;
    bool routed_ok;
#ifndef __APPLE__
    if (g->tp_world == 2) {
        routed_ok = ds4_gpu_routed_moe_batch_owned_tensor(routed, g->gate, g->up, g->mid, g->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, g->selected, g->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, g->tp_rank * (DS4_N_EXPERT / 2u),
            DS4_N_EXPERT / 2u, DS4_SWIGLU_CLAMP_EXP, g->norm, il, 1, NULL);
    } else
#endif
    if (spair_block) ds4_gpu_core_store_bf16_begin();
    routed_ok = ds4_gpu_routed_moe_one_tensor(spair_block ? g->block : routed, g->gate, g->up, g->mid, g->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, g->selected, g->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, g->norm, spair ? g->shared : NULL, il,
            !g->streaming);
    if (spair_block) {
        const bool rounded = ds4_gpu_core_store_bf16_end() != 0;
        if (routed_ok && !rounded && !ds41_bf16(g->block, DS4_N_EMBD)) return false;
        g->moe_block_done = routed_ok;
    }
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    if (shared_queued && !ds4_gpu_dsv41_shared_join()) return false;
#endif
    if (!routed_ok) return false;
    if (shared_owner && shared_here && !spair &&
        !ds4_gpu_add_tensor(routed, routed, g->shared, DS4_N_EMBD)) return false;
    return true;
}

static bool ds41_moe_finish(ds41_gpu_graph *g, uint32_t il) {
    if (g->moe_block_done) { g->moe_block_done = false; return true; }
    const bool shared_owner = ds41_tp_shared_owner(g);
    ds4_gpu_tensor *routed = shared_owner ? g->block : g->routed;
    if (shared_owner)
        return ds41_gate_into_expand(g) ? ds41_gate_deferred(g, routed, il, DS4_TP_GATE_FFN, g->ffn_sum) :
            DS41_ROUNDED(ds41_sum_partial(g, routed, il, DS4_TP_GATE_FFN), g->block, DS4_N_EMBD);
    return ds41_sum_partial(g, routed, il, DS4_TP_GATE_FFN) &&
        DS41_ROUNDED(ds4_gpu_add_tensor(g->block, routed, g->shared, DS4_N_EMBD), g->block, DS4_N_EMBD);
}

static bool ds41_moe(ds41_gpu_graph *g, const ds4_model *m,
                     const ds4_layer_weights *l, uint32_t il, uint32_t token) {
    if (!ds41_moe_partial(g, m, l, il, token)) return false;
    if (!g->shared_down_deferred) return ds41_moe_finish(g, il);
    g->shared_down_deferred = false;
    if (ds4_gpu_shared_down_add_q8_0_rbf16_tensor(g->block, g->shared, m->map, m->size,
            l->ffn_down_shexp->abs_offset, DS4_N_FF_EXP, DS4_N_EMBD, g->shared_mid, g->routed)) {
        if (ds41_fuse_check("sdown")) {
            const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(float);
            ds4_gpu_tensor *shared = ds41_check_scratch(2, row), *block = ds41_check_scratch(3, row);
            const ds4_gpu_tensor *in[] = {g->routed, g->shared, shared};
            const uint32_t in_n[] = {DS4_N_EMBD, DS4_N_EMBD, DS4_N_EMBD};
            const char *names[] = {"routed", "shared fused", "shared separate"};
            if (!shared || !block ||
                !ds41_matmul(shared, m, l->ffn_down_shexp, g->shared_mid, true) ||
                !ds4_gpu_add_tensor(block, g->routed, shared, DS4_N_EMBD) ||
                !ds41_bf16(block, DS4_N_EMBD) ||
                !ds41_check_report("sdown shared", il, g->pos, g->shared, shared, DS4_N_EMBD,
                                   in, in_n, names, 3) ||
                !ds41_check_report("sdown block", il, g->pos, g->block, block, DS4_N_EMBD,
                                   in, in_n, names, 3)) return false;
        }
        return true;
    }
    return ds41_matmul(g->shared, m, l->ffn_down_shexp, g->shared_mid, true) &&
        ds41_moe_finish(g, il);
}

static bool ds41_graph_logits_at(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_weights *w, float *logits, uint32_t hid_pos) {
    if (!g->valid || !logits ||
        (!ds4_gpu_commands_active() && !ds4_gpu_begin_commands())) return false;
    bool ok = DS41_ROUNDED(ds4_gpu_hc_weighted_sum_tensor(g->x, g->residual, g->pre, DS4_N_EMBD, DS4_N_HC),
                           g->x, DS4_N_EMBD) && ds41_norm(g->norm, g->x, m, w->output_norm) &&
              ds41_dfly_capture_hidden(g, g->norm, hid_pos) &&
              ds41_output_projection(g, g->tp_logits_half ? g->tp_logits_half : g->logits,
                                      m, w, g->norm, 1);
    if (!ds4_gpu_end_commands()) ok = false;
    return ok && ds4_gpu_tensor_read(g->logits, 0, logits,
                                     (uint64_t)DS4_N_VOCAB * sizeof(float));
}

static bool ds41_graph_logits(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_weights *w, float *logits) {
    return ds41_graph_logits_at(g, m, w, logits, g->pos ? g->pos - 1u : 0u);
}

static bool ds41_expand_seam(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l, bool ffn,
                             const ds4_gpu_tensor *block, const ds4_gpu_tensor *add) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    if (!ds41_fuse(g, "seam") || fn->type != DS4_TENSOR_F16) return false;
    const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
    const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
    const ds4_tensor *norm = ffn ? l->ffn_norm : l->attn_norm;
    return ds4_gpu_hc_expand_seam_prev_pre_rbf16_tensor(g->mix, g->x, g->norm,
        ffn ? g->ffn_split : g->attn_split, ffn ? g->after_attn : g->residual,
        block, add, ffn ? g->residual : g->after_attn, ffn ? g->attn_split : g->ffn_split,
        ffn ? g->attn_split : g->pre_in ? g->pre_in : g->pre, m->map, m->size, fn->abs_offset,
        scale->abs_offset, base->abs_offset, norm->abs_offset, DS4_N_EMBD, DS4_N_HC, DS4_N_HC_SINKHORN_ITER,
        DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS) == 1;
}

static bool ds41_graph_before_attention(ds41_gpu_graph *g, const ds4_model *m,
                                       const ds4_layer_weights *l, uint32_t il) {
    if (g->seam_mix_pending && !ds41_seam_mix_flush(g, m)) return false;
    if (ds41_engram_layer(il) && !ds4_vision_span_at(g->images, g->image_count, g->pos)) {
        const uint32_t i = il == 1 ? 0 : 1;
        if (!ds41_engram_project(g->engram_kv, m, l->engram_kv, i,
                                 g->engram_in ? g->engram_in : g->engram_rows, 1, false) ||
            !ds4_gpu_dsv41_engram_add(g->residual, g->engram_kv,
                g->engram_q_norm[i], g->engram_k_norm[i], NULL, NULL, 0, 1, DS4_N_EMBD, 1, DS4_RMS_EPS))
            return false;
    }
    if (g->expand_pending) {
        g->expand_pending = false;
        const ds4_gpu_tensor *sum[2] = {g->expand_sum[0], g->expand_sum[1]};
        g->expand_sum[0] = g->expand_sum[1] = NULL;
        if (ds41_expand_seam(g, m, l, false, sum[0] ? sum[0] : g->block, sum[0] ? sum[1] : NULL))
            return true;
        if (!ds41_ffn_expand(g, sum)) return false;
    }
    return ds41_seam(g, m, l, false);
}

static bool ds41_graph_after_attention(ds41_gpu_graph *g, const ds4_model *m,
                                      const ds4_layer_weights *l) {
    const bool expanded = g->attn_expanded;
    g->attn_expanded = false;
    if (!expanded && ds41_xseam(g) &&
        ds41_expand_seam(g, m, l, true, g->attn_sum[0] ? g->attn_sum[0] : g->block,
                         g->attn_sum[0] ? g->attn_sum[1] : NULL)) {
        g->attn_sum[0] = g->attn_sum[1] = NULL;
        return true;
    }
    return (expanded ||
            (g->attn_sum[0] ? ds41_expand_sum(g, g->after_attn, g->attn_sum, g->residual, g->attn_split) :
             DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(g->after_attn, g->block, g->residual, g->attn_split,
                                                        DS4_N_EMBD, DS4_N_HC),
                          g->after_attn, DS4_N_EMBD * DS4_N_HC))) &&
        ds41_seam(g, m, l, true);
}

static bool ds41_graph_before_moe(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_layer_weights *l, uint32_t il) {
    return ds41_graph_before_attention(g, m, l, il) && ds41_attention(g, m, l, il, false) &&
        ds41_steer(g, g->block, il, 1, true) && ds41_graph_after_attention(g, m, l);
}

static bool ds41_norm_batch(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                            const ds4_model *m, const ds4_tensor *weight, uint32_t count) {
    return DS41_ROWS_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(out, in, m->map, m->size,
        weight->abs_offset, (uint32_t)weight->dim[0], count, DS4_RMS_EPS),
        out, (uint64_t)weight->dim[0] * count);
}

static bool ds41_norm_half_batch(ds4_gpu_tensor *out, ds4_gpu_tensor *out_h, const ds4_gpu_tensor *in,
                                 const ds4_model *m, const ds4_tensor *weight, uint32_t count,
                                 uint32_t *half_rows) {
    static int off = -1;
    if (off < 0) off = getenv("DS4_METAL_DISABLE_V41_NORM_HALF") != NULL;
    *half_rows = 0;
    if (off || !out_h) return ds41_norm_batch(out, in, m, weight, count);
    const uint64_t floats = (uint64_t)weight->dim[0] * count;
    ds41_rows_store_open();
    const bool ran = ds4_gpu_rms_norm_weight_rows_half_tensor(out, out_h, in, m->map, m->size,
        weight->abs_offset, (uint32_t)weight->dim[0], count, DS4_RMS_EPS) != 0;
    const bool rounded = ds4_gpu_core_store_bf16_end() != 0;
    if (!ran) return false;
    if (rounded) g_ds41_rows_stores.folded++;
    else g_ds41_rows_stores.passes++;
    if (!rounded) return ds41_bf16(out, (uint32_t)floats);
    *half_rows = count;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 prefill's norms store the half copy q_a, kv and q_b read, %u rows "
                        "(DS4_METAL_DISABLE_V41_NORM_HALF=1 converts in the matmuls)\n", count);
    }
    return true;
}

static void ds41_mm_reads_half(const ds4_gpu_tensor *x, const ds4_gpu_tensor *x_h, uint64_t floats) {
    if (!x_h || !ds4_gpu_core_mm_rows_have_half(x, x_h, floats)) ds4_gpu_core_mm_same_input(0);
}

static bool ds41_hc_mix_batch(ds41_prefill_row *b, const ds4_model *m,
                              const ds4_layer_weights *l, bool ffn, uint32_t count) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
    const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
    const ds4_gpu_tensor *input = ffn ? b->after_attn : b->residual;
    const bool projected =
#ifdef __APPLE__
        fn->type == DS4_TENSOR_F16 && count > DS4_TP_BATCH_MAX_ROWS ?
        ds4_gpu_hc_rms_scale_project_f16_tensor(b->mix, b->flat_norm,
            m->map, m->size, fn->abs_offset, DS4_N_HC * DS4_N_EMBD, 24u,
            input, count, DS4_RMS_EPS) :
#endif
        ds4_gpu_rms_norm_plain_rows_tensor(b->flat_norm, input,
            DS4_N_HC * DS4_N_EMBD, count, DS4_RMS_EPS) &&
        ds41_matmul_batch(b->mix, m, fn, b->flat_norm, count, false);
    return projected &&
        ds4_gpu_hc_split_sinkhorn_tensor(ffn ? b->ffn_split : b->attn_split, b->mix,
            m->map, m->size, scale->abs_offset, base->abs_offset,
            DS4_N_HC, DS4_N_HC_SINKHORN_ITER, DS4_HC_EPS);
}

static bool ds41_before_attention_batch(ds41_gpu_graph *g, ds41_prefill_row *b,
                                         const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t count, uint32_t engram_count,
                                         const ds4_gpu_tensor *engram_inv, uint32_t engram_base) {
    if (ds41_engram_layer(il)) {
        const uint32_t i = il == 1 ? 0 : 1;
        const bool packed = engram_inv && engram_count < count;
        if (!(packed ?
              ds41_engram_project_class(b->engram_kv, m, l->engram_kv, b->engram_rows, engram_count, count) :
              ds41_engram_project(b->engram_kv, m, l->engram_kv, i, b->engram_rows, count, true)) ||
            !ds4_gpu_dsv41_engram_add(b->residual, b->engram_kv,
                g->engram_q_norm[i], g->engram_k_norm[i], g->image_count ? g->image_text_mask : NULL,
                packed ? engram_inv : NULL, packed ? engram_base : 0u, packed ? engram_count : count,
                DS4_N_EMBD, count, DS4_RMS_EPS))
            return false;
    }
    if (!ds41_hc_mix_batch(b, m, l, false, count)) return false;
    const bool mixed = DS41_ROWS_ROUNDED(il ?
        ds4_gpu_hc_weighted_sum_split_tensor(b->x, b->residual, b->ffn_split, DS4_N_EMBD, DS4_N_HC) :
        ds4_gpu_hc_weighted_sum_tensor(b->x, b->residual, b->pre, DS4_N_EMBD, DS4_N_HC),
        b->x, (uint64_t)DS4_N_EMBD * count);
    return mixed &&
        ds41_norm_half_batch(b->norm, g->norm_h, b->x, m, l->attn_norm, count, &g->norm_h_rows);
}

static __thread const ds41_gpu_graph *g_ds41_w10_qr_h_graph;
static __thread uint32_t g_ds41_w10_qr_h_rows;

static bool ds41_after_attention_batch_expanded_ex(ds41_gpu_graph *g, ds41_prefill_row *b, const ds4_model *m,
                                                   const ds4_layer_weights *l, uint32_t count, bool expanded) {
    const bool half_ok = g && ds4_dsv41_w10_on() && !g->quality;
    if (g) g->norm_h_rows = 0;
    return (expanded || DS41_ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->after_attn, b->block, b->residual,
        b->attn_split, DS4_N_EMBD, DS4_N_HC), b->after_attn, (uint64_t)DS4_N_EMBD * DS4_N_HC * count)) &&
        ds41_hc_mix_batch(b, m, l, true, count) &&
        DS41_ROWS_ROUNDED(ds4_gpu_hc_weighted_sum_split_tensor(b->x, b->after_attn, b->attn_split,
            DS4_N_EMBD, DS4_N_HC), b->x, (uint64_t)DS4_N_EMBD * count) &&
        (half_ok ? ds41_norm_half_batch(b->norm, g->norm_h, b->x, m, l->ffn_norm, count, &g->norm_h_rows)
                 : ds41_norm_batch(b->norm, b->x, m, l->ffn_norm, count));
}

static bool ds41_after_attention_batch_expanded(ds41_prefill_row *b, const ds4_model *m,
                                                 const ds4_layer_weights *l, uint32_t count, bool expanded) {
    return ds41_after_attention_batch_expanded_ex(NULL, b, m, l, count, expanded);
}

static bool ds41_after_attention_batch(ds41_prefill_row *b, const ds4_model *m,
                                        const ds4_layer_weights *l, uint32_t count) {
    return ds41_after_attention_batch_expanded(b, m, l, count, false);
}

static bool ds41_attention_project_q(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                     const ds4_gpu_tensor *norm_h, uint32_t count) {
    ds41_prefill_row *b = &g->batch;
    uint32_t qr_h_rows = 0;
    g_ds41_w10_qr_h_graph = NULL;
    g_ds41_w10_qr_h_rows = 0;
    ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
    if (!ds41_matmul_batch(b->qr, m, l->attn_q_a, b->norm, count, true) ||
        !ds41_norm_half_batch(b->qr, g->qr_h, b->qr, m, l->attn_q_a_norm, count, &qr_h_rows)) return false;
    if (ds4_dsv41_w10_on() && qr_h_rows == count) {
        g_ds41_w10_qr_h_graph = g;
        g_ds41_w10_qr_h_rows = count;
    }
    ds41_mm_reads_half(b->qr, qr_h_rows == count ? g->qr_h : NULL, (uint64_t)DS4_N_LORA_Q * count);
    return ds41_matmul_rows_batch(b->q, m, l->attn_q_b, b->qr, g->tp_head0 * DS4_N_HEAD_DIM,
                                  g->tp_heads * DS4_N_HEAD_DIM, count);
}

static bool ds41_attention_project_kv(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                      const ds4_gpu_tensor *norm_h, uint32_t count) {
    ds41_prefill_row *b = &g->batch;
    ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
    return ds41_matmul_batch(b->kv, m, l->attn_kv, b->norm, count, true);
}

static bool ds41_attention_kv_norm(ds41_prefill_row *b, const ds4_model *m, const ds4_layer_weights *l,
                                   uint32_t count) {
    return DS41_ROWS_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(b->kv, b->kv, m->map, m->size,
        l->attn_kv_a_norm->abs_offset, DS4_N_HEAD_DIM, count, DS4_RMS_EPS),
        b->kv, (uint64_t)DS4_N_HEAD_DIM * count);
}

static bool ds41_attention_project_batch(ds41_gpu_graph *g, const ds4_model *m,
                                         const ds4_layer_weights *l, uint32_t count) {
    const ds4_gpu_tensor *norm_h = g->norm_h_rows == count ? g->norm_h : NULL;
    if (!ds4_dsv41_w10_on() || !norm_h) g->norm_h_rows = 0;
    const bool ok = ds41_attention_project_q(g, m, l, norm_h, count) &&
        ds41_attention_project_kv(g, m, l, norm_h, count);
    ds4_gpu_core_mm_same_input(0);
    if (!ok) {
        g->norm_h_rows = 0;
        g_ds41_w10_qr_h_rows = 0;
    }
    return ok && ds41_attention_kv_norm(&g->batch, m, l, count);
}

static bool ds41_attention_project_rows(ds41_gpu_graph *g, const ds4_model *m,
                                        const ds4_layer_weights *l, uint32_t il, uint32_t count) {
    ds41_prefill_row *b = &g->batch;
    const ds4_gpu_tensor *norm_h = g->norm_h_rows == count ? g->norm_h : NULL;
    g->norm_h_rows = 0;
    const bool ok = ds41_attention_project_kv(g, m, l, norm_h, count) && ds41_attention_kv_norm(b, m, l, count) &&
        ds4_gpu_dsv41_rope(b->kv, DS4_N_HEAD_DIM, 1, count, g->pos, ds4_layer_compress_ratio(il) != 0, false) &&
        ds4_gpu_core_quantize(b->kv, DS4_N_HEAD_DIM, count, DS4_GPU_ACT_FP8_E8M0) &&
        ds41_rows_raw_publish(g, il) && ds41_attention_project_q(g, m, l, norm_h, count);
    ds4_gpu_core_mm_same_input(0);
    g_ds41_w10_qr_h_rows = 0;
    g->rows_kv_done = ok;
    return ok;
}

static bool ds41_project_rows(ds4_gpu_tensor *out, const ds4_model *m,
                              const ds4_tensor *weight, const ds4_gpu_tensor *in,
                              uint32_t count, bool bf16) {
    if (weight->type == DS4_TENSOR_F16 && bf16)
        return DS41_ROWS_ROUNDED(ds4_gpu_dsv41_projection_prefill_rows(out, m->map, m->size, weight->abs_offset,
            (uint32_t)weight->dim[0], (uint32_t)weight->dim[1], count, in),
            out, (uint64_t)weight->dim[1] * count);
    if (weight->type == DS4_TENSOR_F16)
        return ds4_gpu_dsv41_projection_prefill_rows(out, m->map, m->size, weight->abs_offset,
            (uint32_t)weight->dim[0], (uint32_t)weight->dim[1], count, in);
    return ds41_matmul_batch(out, m, weight, in, count, bf16);
}

static bool ds41_attention_publish_batch(ds41_gpu_graph *g, ds41_prefill_row *b,
                                         const ds4_model *m, const ds4_layer_weights *l,
                                         uint32_t il, uint32_t start, uint32_t count) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t first = start / ratio, rows = (start + count) / ratio - first;
    const bool w10 = ds4_dsv41_w10_on();
    const ds4_gpu_tensor *norm_h = (w10 && b == &g->batch && g->norm_h_rows == count) ? g->norm_h : NULL;
    if (ratio == 2u) {
        if (w10) {
            if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
            else ds4_gpu_core_mm_same_input(1);
        }
        const bool ok_proj = ds41_project_rows(b->pool_kv, m, l->attn_compressor_kv, b->norm, count, false) &&
            ds41_project_rows(b->pool_score, m, l->attn_compressor_gate, b->norm, count, false);
        if (w10) ds4_gpu_core_mm_same_input(0);
        if (!ok_proj ||
            !ds4_gpu_dsv41_pool2(b->latent, b->pool_kv, b->pool_score,
                g->previous_kv[owner], g->previous_score[owner], DS4_N_HEAD_DIM, count, start))
            return false;
    } else {
        if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
        const bool ok_proj = ds41_project_rows(b->latent, m, l->attn_compressor_kv, b->norm, count, true);
        if (norm_h) ds4_gpu_core_mm_same_input(0);
        if (!ok_proj) return false;
    }
    if (!rows) return true;
    return ds41_norm_batch(b->latent, b->latent, m, l->attn_compressor_norm, rows) &&
        ds41_project_rows(b->index_k, m, l->indexer_attn_k, b->latent, rows, true) &&
        ds41_norm_batch(b->index_k, b->index_k, m, l->indexer_k_norm, rows) &&
        ds4_gpu_dsv41_rope_stride(b->index_k, DS4_N_INDEXER_HEAD_DIM, 1, rows,
                                  first * ratio, ratio, true, false) &&
        ds41_store_rows(b->index_k, DS4_N_INDEXER_HEAD_DIM, rows, DS4_GPU_ACT_FP4_E8M0,
                        g->index_cache[owner], first) &&
        ds4_gpu_dsv41_rope_stride(b->latent, DS4_N_HEAD_DIM, 1, rows,
                                  first * ratio, ratio, true, false) &&
        ds41_store_rows(b->latent, DS4_N_HEAD_DIM, rows, DS4_GPU_ACT_FP4_E4M3,
                        g->compressed[owner], first);
}

static bool ds41_topk_rows(ds41_gpu_graph *g, uint32_t n_comp, uint32_t off, uint32_t rows,
                           uint32_t pos, uint32_t ratio) {
    const uint64_t id_bytes = DS4_N_INDEXER_TOP_K * sizeof(int32_t);
    ds4_gpu_tensor *ids = ds4_gpu_tensor_view(g->batch.selected_comp, off * id_bytes, rows * id_bytes);
    const bool one = ids && ds4_gpu_indexer_topk_rows_tensor(ids, g->index_scores, n_comp, rows,
                                                             DS4_N_INDEXER_TOP_K, pos, ratio);
    ds4_gpu_tensor_free(ids);
    static bool said;
    if (one && !said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 prefill selects the top-k of %u rows under 1,024 compressed rows in one "
                        "dispatch (DS4_METAL_DISABLE_V41_ROWS_TOPK=1 selects a row at a time)\n", rows);
    }
    for (uint32_t t = 0; !one && t < rows; t++) {
        const uint32_t visible = (pos + t + 1u) / ratio;
        if (!visible) continue;
        ds4_gpu_tensor *scores = ds4_gpu_tensor_view(g->index_scores,
            (uint64_t)t * n_comp * sizeof(float), (uint64_t)n_comp * sizeof(float));
        const bool ok = scores && ds4_gpu_indexer_topk_tensor(g->rows_view[off + t].selected_comp, scores,
            visible, 1, visible < DS4_N_INDEXER_TOP_K ? visible : DS4_N_INDEXER_TOP_K);
        ds4_gpu_tensor_free(scores);
        if (!ok) return false;
    }
    return true;
}

static bool ds41_index_batch(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t count) {
    const uint32_t start = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = (start + count) / ratio;
    ds41_prefill_row *b = &g->batch;
    if (!n_comp) return true;
    if (getenv("DS4_METAL_DISABLE_V41_BATCH_INDEX_PROJ")) {
        for (uint32_t t = 0; t < count; t++) {
            ds41_prefill_row *r = &g->rows_view[t];
            if (!ds41_matmul(r->index_q, m, l->indexer_attn_q_b, r->qr, true) ||
                !ds41_rope(r->index_q, DS4_N_INDEXER_HEAD, 128, il, start + t, false) ||
                !ds4_gpu_core_quantize(r->index_q, 128, DS4_N_INDEXER_HEAD, DS4_GPU_ACT_FP4_E8M0) ||
                !ds41_matmul(r->index_weights, m, l->indexer_proj, r->norm, true)) return false;
        }
    } else {
        const bool w10 = ds4_dsv41_w10_on();
        const ds4_gpu_tensor *qr_h = (w10 && g_ds41_w10_qr_h_graph == g && g_ds41_w10_qr_h_rows == count)
            ? g->qr_h : NULL;
        const ds4_gpu_tensor *norm_h = (w10 && g->norm_h_rows == count) ? g->norm_h : NULL;
        if (qr_h) ds41_mm_reads_half(b->qr, qr_h, (uint64_t)DS4_N_LORA_Q * count);
        const bool ok_qb = ds41_project_rows(b->index_q, m, l->indexer_attn_q_b, b->qr, count, true);
        if (qr_h) ds4_gpu_core_mm_same_input(0);
        if (!ok_qb ||
            !ds4_gpu_dsv41_rope(b->index_q, DS4_N_INDEXER_HEAD_DIM, DS4_N_INDEXER_HEAD,
                                count, start, true, false) ||
            !ds4_gpu_core_quantize(b->index_q, DS4_N_INDEXER_HEAD_DIM,
                count * DS4_N_INDEXER_HEAD, DS4_GPU_ACT_FP4_E8M0))
            return false;
        if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
        const bool ok_proj = ds41_project_rows(b->index_weights, m, l->indexer_proj, b->norm, count, true);
        if (norm_h) ds4_gpu_core_mm_same_input(0);
        if (!ok_proj) return false;
    }
    ds41_gpu_graph row = *g;
    const bool packed = count >= 8u && ds4_gpu_dsv41_tensor_ops_available() &&
        !getenv("DS4_METAL_DISABLE_V41_PACKED_INDEX");
    if (packed && !ds4_gpu_dsv41_indexer_pack(g->index_packed, b->index_q,
        g->index_cache[owner], ds41_key_format(), n_comp, count)) return false;
    for (uint32_t off = 0; off < count; off += DS41_INDEX_BATCH) {
        const uint32_t rows = count - off < DS41_INDEX_BATCH ? count - off : DS41_INDEX_BATCH;
        const uint64_t q_bytes = DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM * sizeof(float);
        const uint64_t w_bytes = DS4_N_INDEXER_HEAD * sizeof(float);
        ds4_gpu_tensor *q = ds4_gpu_tensor_view(b->index_q, off * q_bytes, rows * q_bytes);
        ds4_gpu_tensor *weights = ds4_gpu_tensor_view(b->index_weights, off * w_bytes, rows * w_bytes);
        bool ok = q && weights && (packed ?
            ds4_gpu_dsv41_indexer_scores_packed(g->index_scores, q, weights,
                g->index_cache[owner], ds41_key_format(), g->index_packed, n_comp, rows, start + off,
                ratio, count, off) :
            ds4_gpu_dsv41_indexer_scores_batch(g->index_scores,
                q, weights, g->index_cache[owner], ds41_key_format(), n_comp, rows, start + off, ratio));
        ds4_gpu_tensor_free(weights);
        ds4_gpu_tensor_free(q);
        const bool batch_topk = (start + off + 1u) / ratio >= 1024u &&
            !getenv("DS4_METAL_DISABLE_V41_BATCH_TOPK");
        const bool rows_topk = !batch_topk && !getenv("DS4_METAL_DISABLE_V41_ROWS_TOPK");
        const uint32_t blocks = (n_comp + 7u) / 8u;
        const bool w10_filter = ds4_dsv41_w10_on() && rows_topk && (il > 20u || blocks <= 2048u);
        const bool batch_rows = (batch_topk || w10_filter) && il >= 20u &&
            !getenv("DS4_METAL_DISABLE_V41_BATCH_FILTER");
        if (ok && batch_rows) {
            const uint32_t stride = (g->ctx + 7u) / 8u;
            ds4_gpu_tensor *mask = ds4_gpu_tensor_view(b->block_mask, (uint64_t)off * stride * sizeof(float),
                ((uint64_t)(rows - 1u) * stride + blocks) * sizeof(float));
            const uint32_t top = blocks < 2048u ? blocks : 2048u;
            ok = mask && (il == 20u ?
                ds4_gpu_dsv41_candidate_blocks(g->block_scores, g->index_scores, n_comp, rows,
                    start + off, ratio) &&
                ds4_gpu_indexer_topk_tensor(g->block_selected, g->block_scores, blocks, rows, top) &&
                ds4_gpu_core_topk_mask_rows_tensor(mask, g->block_selected, blocks, rows, top, stride) :
                ds4_gpu_dsv41_candidate_filter_rows(g->index_scores, mask, n_comp, rows,
                    start + off, ratio, stride));
            ds4_gpu_tensor_free(mask);
        }
        for (uint32_t t = 0; ok && !batch_rows && (il >= 20u || (!batch_topk && !rows_topk)) && t < rows; t++) {
            row.pos = start + off + t;
            row.selected_comp = g->rows_view[off + t].selected_comp;
            row.block_mask = g->rows_view[off + t].block_mask;
            row.index_scores = ds4_gpu_tensor_view(g->index_scores,
                (uint64_t)t * n_comp * sizeof(float), (uint64_t)n_comp * sizeof(float));
            ok = row.index_scores && (batch_topk || rows_topk ? ds41_attention_candidates(&row, il, false) :
                                                                ds41_attention_pick(&row, il, false));
            ds4_gpu_tensor_free(row.index_scores);
        }
        if (ok && rows_topk) ok = ds41_topk_rows(g, n_comp, off, rows, start + off, ratio);
        if (ok && batch_topk) {
            const uint64_t id_bytes = DS4_N_INDEXER_TOP_K * sizeof(int32_t);
            ds4_gpu_tensor *ids = ds4_gpu_tensor_view(b->selected_comp, off * id_bytes, rows * id_bytes);
            ok = ids && ds4_gpu_dsv41_indexer_topk_batch(ids, g->index_scores,
                                                       n_comp, rows, start + off, ratio);
            ds4_gpu_tensor_free(ids);
        }
        if (!ok) return false;
    }
    return true;
}

static bool ds41_comp_f16_pays(uint32_t chunk_rows, uint32_t heads, uint32_t cache_rows) {
    return (uint64_t)chunk_rows * heads * DS41_COMP_F16_SAVED_NS_A_CHUNK_ROW >
           (uint64_t)cache_rows * DS4_N_HEAD * DS41_COMP_F16_UNPACK_NS_A_CACHE_ROW;
}

static bool ds41_comp_f16(const ds41_gpu_graph *g, uint32_t chunk_rows, uint32_t cache_rows) {
    if (!cache_rows || !ds41_kv_packed() || cache_rows > ds41_comp_f16_rows(g) || !ds41_fuse(g, "compf16"))
        return false;
    if (cache_rows <= DS41_COMP_F16_ROWS) return true;
    if (!ds41_comp_f16_pays(chunk_rows, g->tp_heads, cache_rows)) return false;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 prefill unpacks its packed compressed rows to F16 past %u rows: %u cache rows "
                        "for a chunk of %u rows, %u heads (DS4_METAL_V41_COMP_F16_ROWS=%u keeps the cap, "
                        "DS4_METAL_V41_FUSE_OFF=compf16 the packed rows)\n",
                DS41_COMP_F16_ROWS, cache_rows, chunk_rows, g->tp_heads, DS41_COMP_F16_ROWS);
    }
    return true;
}

static bool ds41_attention_batch(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il, uint32_t count) {
    const uint32_t start = g->pos, ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t n_comp = ratio ? (start + count) / ratio : 0;
    const uint32_t previous = start < 127u ? start : 127u;
    const uint32_t raw_start = (start - previous) % 128u;
    const uint32_t first = previous < 128u - raw_start ? previous : 128u - raw_start;
    const uint32_t n_raw = previous + count;
    const uint64_t row_bytes = DS4_N_HEAD_DIM * sizeof(float);
    const uint32_t heads = g->tp_heads;
    const uint64_t sinks = l->attn_sinks->abs_offset +
        (uint64_t)g->tp_head0 * sizeof(float);
    ds41_prefill_row *b = &g->batch;
    if (g->rows_kv_done) {
        if (!ds4_gpu_dsv41_rope(b->q, DS4_N_HEAD_DIM, heads, count, start, ratio != 0, false)) return false;
        g->rows_kv_done = false;
        if (!ds41_rows_raw_wait(g, il)) return false;
    } else {
        const int cg_rb = count <= 8u ? ds4_gpu_concurrent_group_begin() : 0;
        const bool ok_rb = ds4_gpu_dsv41_rope(b->q, DS4_N_HEAD_DIM, heads, count, start, ratio != 0, false) != 0 &&
                           ds4_gpu_dsv41_rope(b->kv, DS4_N_HEAD_DIM, 1, count, start, ratio != 0, false) != 0;
        ds4_gpu_concurrent_group_end(cg_rb);
        if (!ok_rb || !ds4_gpu_core_quantize(b->kv, DS4_N_HEAD_DIM, count, DS4_GPU_ACT_FP8_E8M0))
            return false;
    }
    if (first && !ds4_gpu_tensor_copy(g->raw_prefill, 0, g->window[il],
                                     raw_start * row_bytes, first * row_bytes)) return false;
    if (previous > first && !ds4_gpu_tensor_copy(g->raw_prefill, first * row_bytes,
            g->window[il], 0, (previous - first) * row_bytes)) return false;
    if (!ds4_gpu_tensor_copy(g->raw_prefill, previous * row_bytes, b->kv, 0, count * row_bytes))
        return false;
    ds41_gpu_graph row = *g;
    const bool batch_index = ds41_index_source(il) &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_INDEX");
    const bool batch_publish = ds41_kv_source(il) &&
#ifdef __APPLE__
        (ratio == 2u || !getenv("DS4_METAL_DISABLE_V41_BATCH_COMPRESS_R1")) &&
#endif
        !getenv("DS4_METAL_DISABLE_V41_BATCH_COMPRESS");
    if (batch_publish && !g->rows_publish_done && !ds41_attention_publish_batch(g, b, m, l, il, start, count))
        return false;
    if (batch_publish && g->rows_cache_now && !ds41_rows_cache(g, il)) return false;
    for (uint32_t t = 0; (!batch_index || !batch_publish) && t < count; t++) {
        row.pos = start + t;
#define DS41_SELECT_ROW(name, width) row.name = g->rows_view[t].name;
        DS41_PREFILL_ROWS(DS41_SELECT_ROW)
#undef DS41_SELECT_ROW
        if (!batch_publish && !g->rows_publish_done && !ds41_attention_publish(&row, m, l, il)) return false;
        if (!batch_index && !ds41_attention_select_published(&row, m, l, il, false)) return false;
    }
    if (batch_index && !ds41_index_batch(g, m, l, il, count)) {
        g->norm_h_rows = 0;
        g_ds41_w10_qr_h_rows = 0;
        ds4_gpu_core_mm_same_input(0);
        return false;
    }
    g->norm_h_rows = 0;
    g_ds41_w10_qr_h_rows = 0;
    ds4_gpu_core_mm_same_input(0);
    if (ds41_index_source(il) && n_comp && count) {
        const uint32_t last_pos = start + count - 1u;
        const uint32_t last_vis = (last_pos + 1u) / ratio;
        const uint32_t last_top = last_vis < DS4_N_INDEXER_TOP_K ? last_vis : DS4_N_INDEXER_TOP_K;
        if (last_top && !ds41_dfly_capture_sel(g, il, g->rows_view[count - 1u].selected_comp, last_pos, last_top))
            return false;
    }
    const ds4_gpu_tensor *comp = g->compressed[owner];
    uint32_t comp_format = ds41_comp_format();
    if (ds41_comp_f16(g, count, n_comp)) {
        if (!ds4_gpu_comp_rows_to_f16_tensor(g->comp_f16, comp, DS4_GPU_COMP_KV_FP4_E4M3, n_comp)) return false;
        comp = g->comp_f16;
        comp_format = DS4_GPU_COMP_KV_F16;
    }
    bool ok;
    if (!n_comp) {
        ok = true;
        const uint64_t q_row = (uint64_t)heads * DS4_N_HEAD_DIM * sizeof(float);
        for (uint32_t off = 0; ok && off < count; off += 2048u) {
            const uint32_t rows = count - off < 2048u ? count - off : 2048u;
            const uint32_t past = start + off < 127u ? start + off : 127u;
            const uint32_t raw_offset = previous + off - past;
            ds4_gpu_tensor *q = ds4_gpu_tensor_view(b->q, off * q_row, rows * q_row);
            ds4_gpu_tensor *out = ds4_gpu_tensor_view(b->heads, off * q_row, rows * q_row);
            ds4_gpu_tensor *raw = ds4_gpu_tensor_view(g->raw_prefill,
                raw_offset * row_bytes, (past + rows) * row_bytes);
            ok = q && out && raw && DS41_ROWS_ROUNDED(ds4_gpu_attention_decode_raw_batch_heads_tensor(out,
                m->map, m->size, sinks, q, raw, rows, start + off,
                past + rows, past + rows, 0, 128, heads, DS4_N_HEAD_DIM),
                out, (uint64_t)rows * heads * DS4_N_HEAD_DIM);
            ds4_gpu_tensor_free(raw);
            ds4_gpu_tensor_free(out);
            ds4_gpu_tensor_free(q);
        }
    } else if (n_comp < DS4_N_INDEXER_TOP_K) {
        ok = DS41_ROWS_ROUNDED(ds4_gpu_attention_decode_mixed_batch_heads_tensor(b->heads, m->map, m->size,
            sinks, b->q, g->raw_prefill, comp, comp_format, NULL, 0,
            count, start, n_raw, g->prefill_cap + 128u, 0, n_comp, 128, ratio,
            heads, DS4_N_HEAD_DIM), b->heads, (uint64_t)count * heads * DS4_N_HEAD_DIM);
    } else {
        ok = DS41_ROWS_ROUNDED(ds4_gpu_attention_indexed_mixed_batch_heads_tensor(b->heads, m->map, m->size,
            sinks, b->q, g->raw_prefill, comp, comp_format,
            b->selected_comp, count, start, n_raw, g->prefill_cap + 128u, 0, n_comp,
            DS4_N_INDEXER_TOP_K, 128, ratio, heads, DS4_N_HEAD_DIM),
            b->heads, (uint64_t)count * heads * DS4_N_HEAD_DIM);
    }
    if (!ok || !ds4_gpu_dsv41_rope(b->heads, DS4_N_HEAD_DIM, heads, count, start, ratio != 0, true))
        return false;
    return ds41_window_store(g->window[il], g->raw_prefill, start - previous, n_raw);
}

static bool ds41_window_store(ds4_gpu_tensor *window, const ds4_gpu_tensor *rows, uint32_t pos, uint32_t count) {
    const uint64_t row_bytes = DS4_N_HEAD_DIM * sizeof(float);
    const uint32_t kept = count < 128u ? count : 128u;
    const uint32_t slot = (pos + count - kept) % 128u;
    const uint32_t part = kept < 128u - slot ? kept : 128u - slot;
    return ds4_gpu_tensor_copy(window, slot * row_bytes, rows, (count - kept) * row_bytes, part * row_bytes) &&
        (kept == part || ds4_gpu_tensor_copy(window, 0, rows, (count - kept + part) * row_bytes,
                                             (kept - part) * row_bytes));
}

static bool ds41_xseam(const ds41_gpu_graph *g) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_METAL_V41_XSEAM") != NULL && getenv("DS4_METAL_V41_TRACE") == NULL &&
                     !metal_graph_debug_hash_mode();
    return on && ds41_fuse(g, "xseam");
}

static bool ds41_ffn_expand(ds41_gpu_graph *g, const ds4_gpu_tensor *sum[2]) {
    return sum[0] ? ds41_expand_sum(g, g->residual, sum, g->after_attn, g->ffn_split) :
        DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(g->residual, g->block, g->after_attn, g->ffn_split,
                                                    DS4_N_EMBD, DS4_N_HC),
                     g->residual, DS4_N_EMBD * DS4_N_HC);
}

static bool ds41_graph_after_moe(ds41_gpu_graph *g, uint32_t il) {
    if (ds41_xseam(g) && il < g->layer_end && !ds41_engram_layer(il + 1)) {
        g->expand_sum[0] = g->ffn_sum[0]; g->expand_sum[1] = g->ffn_sum[1];
        g->ffn_sum[0] = g->ffn_sum[1] = NULL;
        g->expand_pending = true;
    } else if (!ds41_ffn_expand(g, g->ffn_sum)) return false;
    return g->defer_pre || ds4_gpu_tensor_copy(g->pre, 0, g->ffn_split, 0, DS4_N_HC * sizeof(float));
}

static bool ds41_graph_layer(ds41_gpu_graph *g, const ds4_model *m,
                            const ds4_layer_weights *l, uint32_t il, int token) {
    return ds41_graph_before_moe(g, m, l, il) && ds41_moe(g, m, l, il, (uint32_t)token) &&
        ds41_steer(g, g->block, il, 1, false) &&
        ds41_graph_after_moe(g, il) && ds41_trace(g, il, "row") && ds41_hash_stream(g->residual, 1, il, g->pos);
}
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
static bool ds41_decode_island(ds41_gpu_graph *g, const ds4_model *m,
                               const ds4_layer_weights *l, uint32_t il, uint32_t island) {
    const ds4_decode_graph_key key = {
        .il = il, .island = island, .variant = 41,
        .cur_hc = g->residual, .after_attn_hc = g->after_attn,
        .after_ffn_hc = g->norm, .attn_norm = (void *)m->map,
    };
    for (;;) {
        const int state = ds4_gpu_decode_graph_begin(&key);
        if (state == 1) return true;
        const bool ok = island == 0 ?
            ds41_graph_before_attention(g, m, l, il) && ds41_attention_project(g, m, l) :
            island == 2 ? ds41_attention_output(g, m, l) :
            ds41_graph_after_attention(g, m, l) && ds41_moe_partial(g, m, l, il, 0);
        if (state != 0) return ok;
        if (!ok) ds4_gpu_decode_graph_abort(&key);
        else if (ds4_gpu_decode_graph_end(&key) == 0) return true;
    }
}

static bool ds41_graph_decode_layer(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_layer_weights *l, uint32_t il, int token) {
    if (g->tp_world != 2 || g->streaming || g->quality || g->imatrix ||
        g->image_count || getenv("DS4_METAL_DISABLE_V41_TP_SHARED_OWNER") ||
        g_expert_profile.active || getenv("DS4_CUDA_MOE_PROFILE") ||
        metal_graph_debug_get_config()->prefix ||
        !ds4_gpu_decode_graphs_supported())
        return ds41_graph_layer(g, m, l, il, token);
    return ds41_decode_island(g, m, l, il, 0) &&
        ds41_attention(g, m, l, il, true) && ds41_decode_island(g, m, l, il, 2) &&
        ds41_sum_partial(g, g->block, il, DS4_TP_GATE_ATTN) &&
        ds41_bf16(g->block, DS4_N_EMBD) &&
        ds41_decode_island(g, m, l, il, 1) &&
        ds41_moe_finish(g, il) && ds41_graph_after_moe(g, il);
}
#endif
static bool ds41_route_batch(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t count) {
    ds41_prefill_row *b = &g->batch;
    if (!g->image_count) return ds4_gpu_router_select_batch_tensor(
        b->selected, b->route_weights, b->route_probs, m->map, m->size,
        l->ffn_exp_probs_b->abs_offset, 0, 0, 0, 0, true, false,
        b->route_logits, g->prefill_tokens, DS4_N_EXPERT, DS4_N_EXPERT_USED,
        DS4_EXPERT_WEIGHT_SCALE, count);
    for (uint32_t first = 0; first < count;) {
        const bool image = ds4_vision_span_at(g->images, g->image_count, g->pos + first) != NULL;
        uint32_t end = first + 1;
        while (end < count && (ds4_vision_span_at(g->images, g->image_count, g->pos + end) != NULL) == image) end++;
        const ds4_tensor *bias = image ? l->ffn_exp_probs_vl : l->ffn_exp_probs_b;
        ds4_gpu_tensor *views[5] = {0};
        ds4_gpu_tensor *buffers[] = {b->selected, b->route_weights, b->route_probs,
                                     b->route_logits, g->prefill_tokens};
        const uint32_t width[] = {DS4_N_EXPERT_USED, DS4_N_EXPERT_USED, DS4_N_EXPERT, DS4_N_EXPERT, 1};
        bool ok = bias != NULL;
        for (unsigned i = 0; ok && i < 5; i++) {
            views[i] = ds4_gpu_tensor_view(buffers[i], (uint64_t)first * width[i] * 4u,
                                           (uint64_t)(end - first) * width[i] * 4u);
            ok = views[i] != NULL;
        }
        if (ok) ok = ds4_gpu_router_select_batch_tensor(views[0], views[1], views[2],
            m->map, m->size, bias->abs_offset, 0, 0, 0, 0, true, false, views[3], views[4],
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_EXPERT_WEIGHT_SCALE, end - first);
        for (unsigned i = 0; i < 5; i++) ds4_gpu_tensor_free(views[i]);
        if (!ok) return false;
        first = end;
    }
    return true;
}


static bool ds41_tile_experts_requested(void) {
    static int on = -1;
    if (on < 0) {
        const char *v41 = getenv("DS4_V41_TILE_EXPERTS");
        const char *all = getenv("DS4_METAL_TILE_EXPERTS");
        on = !(v41 && strcmp(v41, "0") == 0) && !(all && strcmp(all, "0") == 0);
    }
    return on != 0;
}

static bool ds41_tile_experts_said(void) {
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: DeepSeek V4.1's routed experts run the core's expert-grouped NAX tiles\n");
    }
    return true;
}

static __thread bool g_ds41_wide_exact_sampling;

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool ds41_core_moe_mm_try(ds4_gpu_tensor *out, const ds41_prefill_row *b, const ds4_model *m,
                                 const ds4_layer_weights *l, uint64_t gate_row, uint64_t down_row,
                                 uint32_t count, bool tp, uint32_t il) {
    if (count < 8u || !ds41_tile_experts_requested()) return false;
    const ds4_gpu_tensor *sel = b->selected;
    if (tp && ds4_gpu_tp_expert_slots_on()) {
        if (count > DS4_TP_BATCH_MAX_ROWS) return false;
        sel = ds4_gpu_tp_slot_masked_ids(b->selected, count, DS4_N_EXPERT_USED);
        if (!sel) return false;
    }
    const void *model_map = m->map;
    uint64_t model_size = m->size;
    uint64_t gate_offset = l->ffn_gate_exps->abs_offset;
    uint64_t up_offset = l->ffn_up_exps->abs_offset;
    uint64_t down_offset = l->ffn_down_exps->abs_offset;
    ds4_gpu_ssd_prefill_stage stage;
    const int staged = ds4_gpu_ssd_prefill_stage_get(il, &stage);
    if (staged) {
        model_map = stage.model_map;
        model_size = stage.model_size;
        gate_offset = stage.gate_offset;
        up_offset = stage.up_offset;
        down_offset = stage.down_offset;
    }
    const int rc = ds4_gpu_core_moe_mm_tensor(out, model_map, model_size, gate_offset,
               up_offset, down_offset, l->ffn_gate_exps->type,
               l->ffn_up_exps->type, l->ffn_down_exps->type, gate_row * DS4_N_FF_EXP, gate_row,
               gate_row * DS4_N_FF_EXP, down_row * DS4_N_EMBD, down_row, DS4_N_EMBD, DS4_N_FF_EXP,
               DS4_N_EMBD, sel, b->route_weights, DS4_N_EXPERT, DS4_N_EXPERT_USED,
               DS4_SWIGLU_CLAMP_EXP, b->norm, count);
    static int debug = -1;
    if (debug < 0) debug = getenv("DS4_SSD_PREFILL_DEBUG") != NULL;
    if (debug)
        fprintf(stderr, "ds4: ssd prefill core-moe layer=%u count=%u staged=%d rc=%d\n",
                il, count, staged, rc);
    return rc != 0 && ds41_tile_experts_said();
}
#endif
static bool ds41_router_batch(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t count) {
    if (g->plan_rows > count && count > DS4_TP_BATCH_MAX_ROWS && l->ffn_gate_inp->type == DS4_TENSOR_F32)
        return ds4_gpu_matmul_f32_plan_tensor(g->batch.route_logits, m->map, m->size,
            l->ffn_gate_inp->abs_offset, DS4_N_EMBD, DS4_N_EXPERT, g->batch.norm, count, g->plan_rows) != 0;
    return ds41_matmul_batch(g->batch.route_logits, m, l->ffn_gate_inp, g->batch.norm, count, false);
}

static bool ds41_moe_batch(ds41_gpu_graph *g, const ds4_model *m,
                           const ds4_layer_weights *l, uint32_t il, uint32_t count,
                           bool shared_owner) {
    ds41_prefill_row *b = &g->batch;
    const uint64_t gate_row = routed_expert_row_bytes(l->ffn_gate_exps);
    const uint64_t down_row = routed_expert_row_bytes(l->ffn_down_exps);
    const void *batch_map = m->map;
    uint64_t batch_size = m->size;
    uint64_t batch_gate_offset = l->ffn_gate_exps->abs_offset;
    uint64_t batch_up_offset = l->ffn_up_exps->abs_offset;
    uint64_t batch_down_offset = l->ffn_down_exps->abs_offset;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    ds4_gpu_ssd_prefill_stage batch_stage;
    if (ds4_gpu_ssd_prefill_stage_get(il, &batch_stage)) {
        batch_map = batch_stage.model_map;
        batch_size = batch_stage.model_size;
        batch_gate_offset = batch_stage.gate_offset;
        batch_up_offset = batch_stage.up_offset;
        batch_down_offset = batch_stage.down_offset;
    }
#endif
    bool mid_f16 = false;
    const ds4_gpu_tensor *norm_h = (ds4_dsv41_w10_on() && g->norm_h_rows == count) ? g->norm_h : NULL;
    g->norm_h_rows = 0;
#ifndef __APPLE__
    uint32_t own_first = 0, own_count = DS4_N_EXPERT;
    if (g->tp_world > 1u) ds4_tp_expert_range(g->tp_rank, g->tp_world, DS4_N_EXPERT, &own_first, &own_count);
#endif
    if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
    const bool ok_router = ds41_router_batch(g, m, l, count);
    if (norm_h) ds4_gpu_core_mm_same_input(0);
    if (!ok_router || !ds41_route_batch(g, m, l, count)) return false;
    if (!(shared_owner && !ds41_tp_runs_shared(g, il))) {
        if (!ds41_shared_gate_up_batch_ex(b, m, l, norm_h, count) ||
            !DS41_ROWS_ROUNDED(ds4_gpu_swiglu_tensor(b->shared_mid, b->shared_gate, b->shared_up,
                count * DS4_N_FF_EXP, DS4_SWIGLU_CLAMP_EXP, 1.0f), b->shared_mid, (uint64_t)DS4_N_FF_EXP * count) ||
            !ds41_matmul_batch(b->shared, m, l->ffn_down_shexp, b->shared_mid, count, true))
            return false;
    }
    bool routed_ok = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (norm_h) ds41_mm_reads_half(b->norm, norm_h, (uint64_t)DS4_N_EMBD * count);
    routed_ok = ds41_core_moe_mm_try(b->routed, b, m, l, gate_row, down_row, count, g->tp_world > 1u, il);
    if (norm_h) ds4_gpu_core_mm_same_input(0);
#else
    routed_ok = (ds41_tile_experts_requested() && g->tp_world <= 1u &&
         ds4_gpu_core_moe_mm_tensor(b->routed, m->map, m->size, l->ffn_gate_exps->abs_offset,
            l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type,
            l->ffn_up_exps->type, l->ffn_down_exps->type, gate_row * DS4_N_FF_EXP, gate_row,
            gate_row * DS4_N_FF_EXP, down_row * DS4_N_EMBD, down_row, DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD,
            b->selected, b->route_weights, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, b->norm,
            count) && ds41_tile_experts_said()) ||
        (g->tp_world > 1u &&
         ds4_gpu_routed_moe_batch_owned_tensor(b->routed, b->gate, b->up, b->mid, b->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, own_first,
            own_count, DS4_SWIGLU_CLAMP_EXP, b->norm, il, count, &mid_f16));
#endif
    if (!routed_ok) {
        routed_ok = ds4_gpu_routed_moe_batch_tensor(b->routed, b->gate, b->up, b->mid, b->experts,
            batch_map, batch_size, batch_gate_offset, batch_up_offset,
            batch_down_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, b->norm,
            il, count, &mid_f16, true) != 0;
    }
    return routed_ok &&
        (!shared_owner || !ds41_tp_runs_shared(g, il) ||
            ds4_gpu_add_tensor(b->routed, b->routed, b->shared, count * DS4_N_EMBD)) &&
        ds41_sum_partial_batch(g, b->routed, il, count, DS4_TP_GATE_FFN);
}

static bool ds41_graph_owns_engram(const ds41_gpu_graph *g, uint32_t i) {
    const uint32_t il = i ? 14u : 1u;
    return il >= g->layer_start && il <= g->layer_end;
}

static bool ds41_first_owns_engram(const ds41_gpu_graph *g, uint32_t first_layer, uint32_t i) {
    const uint32_t il = i ? 14u : 1u;
    return first_layer <= il && ds41_graph_owns_engram(g, i);
}

static DS4_MAYBE_UNUSED bool ds41_graph_step_slice(ds41_gpu_graph *g, const ds4_model *m,
                                                   const ds4_weights *w, int token,
                                                   const float *input, float *output,
                                                   float *logits, uint32_t first_layer) {
    if (!g || !g->valid || g->pos >= g->ctx || token < 0 || (uint32_t)token >= DS4_N_VOCAB) return false;
    const bool last = g->layer_end + 1u == DS4_N_LAYER;
    if ((first_layer > 0) != (input != NULL) || first_layer < g->layer_start ||
        first_layer > g->layer_end || (output && last) || (logits && !last)) return false;
    static int layer_profile_state = -1;
    if (layer_profile_state < 0)
        layer_profile_state = getenv("DS4_DIST_DECODE_PROFILE") != NULL;
    const bool layer_profile = layer_profile_state;
    static double layer_ms[DS4_MAX_LAYER];
    static double layer_busy_ms[DS4_MAX_LAYER];
    static double step_layer_ms[DS4_MAX_LAYER], step_layer_busy_ms[DS4_MAX_LAYER];
    static double step_pre_ms, step_engram_ms, step_out_ms, step_busy_ms;
    static uint32_t layer_steps;
    double step_t0 = layer_profile ? now_sec() : 0.0;
    if (layer_profile) {
        memset(step_layer_ms, 0, sizeof(step_layer_ms));
        memset(step_layer_busy_ms, 0, sizeof(step_layer_busy_ms));
    }
    double this_engram = 0.0, this_pre = 0.0;
    uint32_t ids[2][DS4_ENGRAM_COLS];
    ds4_engram_history next_history = g->history;
    if (!ds41_hash_tokens(g, &next_history, &token, 1, &ids[0][0])) return false;
    const bool reads_engram = !ds4_vision_span_at(g->images, g->image_count, g->pos);
    const bool owned[2] = {reads_engram && ds41_first_owns_engram(g, first_layer, 0),
                           reads_engram && ds41_first_owns_engram(g, first_layer, 1)};
    const ds41_engram_gpu_table *gpu_slot[2] = {NULL, NULL};
    bool gpu_ok[2] = {false, false};
    if (!g->streaming && ds41_engram_gpu_scratch_ok(g)) {
        for (uint32_t i = 0; i < 2; i++) {
            if (!owned[i]) continue;
            gpu_slot[i] = ds41_engram_gpu_for(m, &g->table[i], i, 0u, false);
            gpu_ok[i] = gpu_slot[i] != NULL;
        }
    }
    const bool cpu_owned[2] = {owned[0] && !gpu_ok[0], owned[1] && !gpu_ok[1]};
    const bool overlap_engram = g->engram_reader && (cpu_owned[0] || cpu_owned[1]);
    for (uint32_t i = 0; !overlap_engram && i < 2; i++) {
        if (!cpu_owned[i]) continue;
#ifdef __APPLE__
        if (!ds4_engram_read_batch(&g->table[i], ids[i], 1, DS4_ENGRAM_COLS, g->rows[i]))
            return false;
#else
        if (!ds4_engram_read(&g->table[i], ids[i], DS4_ENGRAM_COLS, g->rows[i])) return false;
#endif
    }
    if (layer_profile) {
        this_engram = (now_sec() - step_t0) * 1000.0;
        step_engram_ms += this_engram;
    }
    const float initial_pre[] = {1, 0, 0, 0};
    const uint64_t residual_bytes = (uint64_t)DS4_N_HC * DS4_N_EMBD * sizeof(float);
    if (!(input ?
          ds4_gpu_tensor_write(g->residual, 0, input, residual_bytes) &&
          ds4_gpu_tensor_write(g->pre, 0, input + (uint64_t)DS4_N_HC * DS4_N_EMBD,
                               DS4_N_HC * sizeof(float)) :
          ds4_gpu_tensor_write(g->pre, 0, initial_pre, sizeof(initial_pre)))) return false;
    for (uint32_t i = 0; !overlap_engram && i < 2; i++)
        if (cpu_owned[i] && !ds4_gpu_tensor_write(g->engram_table_rows[i], 0, g->rows[i], sizeof(g->rows[i])))
            return false;
    if (gpu_ok[0] || gpu_ok[1]) {
        const uint32_t zero = 0u;
        if (!ds4_gpu_tensor_write(g->engram_inv, 0, &zero, sizeof(zero))) return false;
        for (uint32_t i = 0; i < 2; i++)
            if (gpu_ok[i] &&
                !ds4_gpu_tensor_write(g->engram_kv, (uint64_t)i * DS41_ENGRAM_IDS_SLOT_BYTES,
                                      ids[i], sizeof(ids[i])))
                return false;
    }
    if (!ds4_gpu_begin_commands()) return false;
    const uint32_t *const step_ids[2] = {ids[0], ids[1]};
    float *const step_rows[2] = {g->rows[0], g->rows[1]};
    bool ok = (!overlap_engram || ds4_engram_reader_start(g->engram_reader, g->table, cpu_owned, step_ids, 1, step_rows)) &&
        (input ? true : ds41_embed(g, m, w, g->residual, g->x, token, g->pos));
    for (uint32_t i = 0; ok && i < 2; i++)
        if (gpu_ok[i])
            ok = ds41_engram_gpu_dispatch(g->engram_table_rows[i], g->engram_inv, g->engram_kv,
                                          i, gpu_slot[i], 1u);
    const bool layer_resident = g->streaming && g->quality;
    if (layer_resident && !ds4_gpu_end_commands()) ok = false;
    if (layer_profile) {
        this_pre = (now_sec() - step_t0) * 1000.0 - this_engram;
        step_pre_ms += this_pre;
    }
    const bool queue_layers = !layer_resident && !g->imatrix &&
        !getenv("DS4_METAL_DISABLE_V41_TP_DECODE_QUEUE");
    const char *step_flush_env = getenv("DS4_METAL_V41_STEP_FLUSH");
    const bool step_flush_set = step_flush_env && step_flush_env[0];
    int step_flush = step_flush_set ? atoi(step_flush_env) : 4;
    if (step_flush < 0) step_flush = 0;
    const bool w10_step_coalesce = ds4_dsv41_w10_on() && !step_flush_set &&
        queue_layers && g->tp_world <= 1 && !layer_profile;
    const uint32_t commit_every = (!w10_step_coalesce && queue_layers && g->tp_world <= 1 && !layer_profile)
        ? (uint32_t)step_flush : 0u;
    for (uint32_t il = first_layer; ok && il <= g->layer_end; il++) {
        const double layer_t0 = layer_profile ? now_sec() : 0.0;
        const ds4_layer_weights *l = &w->layer[il];
        if (layer_resident)
            ok = metal_graph_stream_map_layer(m, w, il) && ds4_gpu_begin_commands();
        if (ok && ds41_engram_layer(il)) {
            const unsigned table = il == 1 ? 0 : 1;
            if (overlap_engram && cpu_owned[table]) {
                const double wait_t0 = layer_profile ? now_sec() : 0.0;
                ok = ds4_engram_reader_wait(g->engram_reader, table) &&
                    ds4_gpu_tensor_write_unwaited(g->engram_table_rows[table], 0, g->rows[table],
                                                  sizeof(g->rows[table]));
                if (layer_profile) {
                    const double waited = (now_sec() - wait_t0) * 1000.0;
                    this_engram += waited;
                    step_engram_ms += waited;
                }
            }
            if (ok) g->engram_in = g->engram_table_rows[table];
        }
        const bool chain_pre = !layer_profile && ds41_fuse(g, "prechain");
        g->pre_in = chain_pre && il != first_layer ? g->ffn_split : NULL;
        g->defer_pre = chain_pre && il != g->layer_end;
        if (ok) ds41_gate_prefetch_plans(g, m, w, il, false, logits != NULL && !g->tp_head_unread);
        if (ok) {
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
            ok = ds41_graph_decode_layer(g, m, l, il, token);
#else
            g->seam_fold = true;
            g->seam_fold_il = il;
            ok = ds41_graph_layer(g, m, l, il, token);
            if (ok && g->seam_mix_pending) ok = ds41_seam_mix_flush(g, m);
            g->seam_fold = false;
            g->seam_mix_pending = NULL;
#endif
        }
        g->engram_in = NULL;
        g->pre_in = NULL;
        g->defer_pre = false;
        const bool drain = !queue_layers ||
            (il == g->layer_end && (!logits || layer_profile));
        if (drain && !ds4_gpu_end_commands()) ok = false;
        if (layer_profile && drain) {
            const double busy = ds4_gpu_take_busy_ms();
            layer_busy_ms[il] += busy;
            step_busy_ms += busy;
            step_layer_busy_ms[il] = busy;
        }
        if (g->tp_world > 1 && ds4_gpu_tp_failed()) ok = false;
        if (ok && g->imatrix)
            ok = imatrix_collect_tensor_batch(g->imatrix, g->norm, g->mid,
                                               g->selected, false, il, 1);
        if (!ok) fprintf(stderr, "ds4: V4.1 layer %u failed at position %u\n", il, g->pos);
        if (ok && drain && !layer_resident && il < g->layer_end)
            ok = ds4_gpu_begin_commands() != 0;
        if (ok && w10_step_coalesce && !drain && il < g->layer_end) {
            const bool engram_waits = overlap_engram && (cpu_owned[0] || cpu_owned[1]);
            const bool want_commit = engram_waits
                ? ((cpu_owned[0] && il == 0u) || (cpu_owned[1] && il == 13u))
                : (il == first_layer + 3u || il == first_layer + 19u);
            if (want_commit) ok = ds4_gpu_commit_point() != 0;
        } else if (ok && commit_every && !drain && il < g->layer_end &&
            (il + 1u - first_layer) % commit_every == 0u)
            ok = ds4_gpu_commit_point() != 0;
        if (layer_profile) {
            const double layer_wall = (now_sec() - layer_t0) * 1000.0;
            layer_ms[il] += layer_wall;
            step_layer_ms[il] = layer_wall;
        }
    }
    if (overlap_engram && !ds4_engram_reader_join(g->engram_reader)) ok = false;
    const bool head_joins = ok && logits && queue_layers && !layer_profile;
    if (!head_joins && ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    if (layer_resident && !metal_graph_stream_map_decode_static_all(m, w)) ok = false;
    if (!head_joins && g->tp_world > 1 && ds4_gpu_tp_failed()) ok = false;
    if (ok && output)
        ok = ds4_gpu_tensor_read(g->residual, 0, output, residual_bytes) &&
             ds4_gpu_tensor_read(g->pre, 0, output + (uint64_t)DS4_N_HC * DS4_N_EMBD,
                                 DS4_N_HC * sizeof(float));
    if (ok && logits)
        ok = g->tp_head_unread ? !ds4_gpu_commands_active() || ds4_gpu_end_commands() != 0 :
            ds41_graph_logits_at(g, m, w, logits, g->pos);
    if (head_joins && g->tp_world > 1 && ds4_gpu_tp_failed()) ok = false;
    if (ok && (gpu_ok[0] || gpu_ok[1]) && !ds41_engram_gpu_bad_ok(g)) ok = false;
    if (layer_profile)
        step_out_ms += (now_sec() - step_t0) * 1000.0 - this_engram - this_pre;
    if (layer_profile) {
        const double step_total = (now_sec() - step_t0) * 1000.0;
        if (step_total > 150.0) {
            fprintf(stderr,
                    "ds4: dist decode profile: slow step %u:%u total=%.1fms engram=%.1f pre=%.1f",
                    first_layer, g->layer_end, step_total, this_engram, this_pre);
            for (uint32_t il = first_layer; il <= g->layer_end; il++)
                if (step_layer_ms[il] > 1.0)
                    fprintf(stderr, " %u=%.1f/%.1f", il, step_layer_ms[il],
                            step_layer_busy_ms[il]);
            fprintf(stderr, "\n");
            fflush(stderr);
        }
    }
    if (!ok) {
        g->valid = false;
        return false;
    }
    g->history_before_step = g->history;
    g->history_after_step = next_history;
    g->history = next_history;
    g->pos++;
    if (layer_profile && ++layer_steps % 64u == 0u) {
        fprintf(stderr,
                "ds4: dist decode profile: stage layers %u:%u n=64 pre=%.3f engram=%.3f out=%.3f gpu=%.3f",
                first_layer, g->layer_end,
                step_pre_ms / 64.0, step_engram_ms / 64.0, step_out_ms / 64.0,
                step_busy_ms / 64.0);
        uint32_t worst = first_layer;
        for (uint32_t il = first_layer; il <= g->layer_end; il++) {
            fprintf(stderr, " %u=%.3f/%.3f", il, layer_ms[il] / 64.0,
                    layer_busy_ms[il] / 64.0);
            if (layer_ms[il] > layer_ms[worst]) worst = il;
        }
        fprintf(stderr, " worst=%u:%.3f\n", worst, layer_ms[worst] / 64.0);
        fflush(stderr);
        memset(layer_ms, 0, sizeof(layer_ms));
        memset(layer_busy_ms, 0, sizeof(layer_busy_ms));
        step_pre_ms = step_engram_ms = step_out_ms = step_busy_ms = 0.0;
    }
    return true;
}

DS4_MAYBE_UNUSED bool ds41_graph_step(ds41_gpu_graph *g, const ds4_model *m,
                                             const ds4_weights *w, int token, float *logits) {
    return ds41_graph_step_slice(g, m, w, token, NULL, NULL, logits, g->layer_start);
}

static bool ds41_prefill_seed(ds41_gpu_graph *g, const ds4_model *m,
                             const ds4_layer_weights *l, uint32_t il, uint32_t count) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (!g->streaming || getenv("DS4_METAL_DISABLE_STREAMING_PREFILL_CACHE_SEED")) return true;
    uint32_t own_first = 0, own_count = DS4_N_EXPERT;
    if (g->tp_world > 1u) ds4_tp_expert_range(g->tp_rank, g->tp_world, DS4_N_EXPERT, &own_first, &own_count);
    uint32_t target = ds4_gpu_stream_expert_cache_configured_count() / DS4_N_LAYER;
    if (target > own_count) target = own_count;
    if (!target) return true;
    const int32_t *selected = ds4_gpu_tensor_contents(g->batch.selected);
    if (!selected) return false;
    uint32_t frequency[DS4_MAX_EXPERT] = {0};
    const uint32_t recent = count < 32u ? count : 32u;
    for (uint32_t t = 0; t < count; t++) {
        for (uint32_t j = 0; j < DS4_N_EXPERT_USED; j++) {
            const int32_t id = selected[t * DS4_N_EXPERT_USED + j];
            if (id < 0) {
                if (g->tp_world > 1u) continue;
                return false;
            }
            if ((uint32_t)id >= DS4_N_EXPERT) return false;
            if (g->tp_world > 1u && ((uint32_t)id < own_first || (uint32_t)id >= own_first + own_count)) continue;
            frequency[id] += 1u + (t >= count - recent ? count * DS4_N_EXPERT_USED : 0u);
        }
    }
    int32_t experts[DS4_MAX_EXPERT];
    uint32_t priority[DS4_MAX_EXPERT], n = 0;
    while (n < target) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < DS4_N_EXPERT; i++)
            if (frequency[i] > frequency[best]) best = i;
        if (!frequency[best]) break;
        experts[n] = (int32_t)best;
        priority[n] = metal_graph_streaming_builtin_hotness(target - n, target);
        n++;
        frequency[best] = 0;
    }
    if (!n) return true;
    ds4_gpu_stream_expert_table table = graph_stream_expert_table_make(m, l, il,
        routed_expert_row_bytes(l->ffn_gate_exps) * DS4_N_FF_EXP,
        routed_expert_row_bytes(l->ffn_down_exps) * DS4_N_EMBD);
    ds4_gpu_ssd_prefill_stage seed_stage;
    if (ds4_gpu_ssd_prefill_stage_get(il, &seed_stage)) {
        table.model_map = seed_stage.model_map;
        table.model_size = seed_stage.model_size;
        table.gate_offset = seed_stage.gate_offset;
        table.up_offset = seed_stage.up_offset;
        table.down_offset = seed_stage.down_offset;
    }
    if (!ds4_gpu_begin_commands()) return false;
    const bool ok = ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, experts, priority, n) != 0;
    const bool ended = ds4_gpu_end_commands() != 0;
    return ended && ok;
#else
    (void)g; (void)m; (void)l; (void)il; (void)count;
    return true;
#endif
}

static bool ds41_tp_batch_enabled(const ds41_gpu_graph *g) {
    return g->tp_world == 1 || (g->tp_world > 1 &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_ATTN") &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_CORE") &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_MOE") &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_HC"));
}

static bool ds41_short_sweep_off(void) {
    static int off = -1;
    if (off < 0) off = getenv("DS4_METAL_DISABLE_V41_SHORT_SWEEP") != NULL;
    return off;
}

static uint32_t ds41_rows_pass(const ds41_gpu_graph *g, uint32_t remaining) {
    if (g->streaming || g->tp_world < 2u || !ds41_tp_rows_requested() || remaining <= g->prefill_cap) return 0;
    const uint32_t passes = (remaining + g->prefill_cap - 1u) / g->prefill_cap;
    return (remaining + passes - 1u) / passes;
}

static uint32_t ds41_prefill_count(const ds41_gpu_graph *g, uint32_t remaining) {
    if (!ds41_tp_batch_enabled(g) || g->imatrix ||
        getenv("DS4_METAL_DISABLE_V41_LAYER_PREFILL")) return 1;
    uint32_t minimum = 256u;
#ifdef __APPLE__
    minimum = g->tp_world > 1 &&
        !getenv("DS4_METAL_DISABLE_V41_TP_SMALL_PREFILL") ? 32u : 256u;
#endif
    if (!g->streaming && g->tp_world == 1) minimum = 8u;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (g->streaming && g->pos && g->tp_world == 1 &&
        ds4_gpu_stream_expert_cache_configured_count() >= DS4_N_LAYER * DS4_N_EXPERT / 2u)
        minimum = 1024u;
#endif
    if (remaining < minimum) return 1;
#ifndef DS4_NO_GPU
    if (!g->streaming && g->tp_world >= 2u && ds41_tp_rows_requested() && remaining <= g->prefill_cap &&
        ds41_rows_take(g, remaining)) return remaining;
#endif
    const uint32_t by_rank = ds41_rows_pass(g, remaining);
    if (by_rank) return by_rank;
    if (g->carry_cap && remaining >= (ds41_short_sweep_off() ? 4096u : 3072u) &&
        !getenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL")) {
        const uint32_t count = remaining < g->carry_cap ? remaining : g->carry_cap;
        const uint32_t tail = count % 2048u;
        return remaining < 8192u && !ds41_short_sweep_off() && (!tail || tail >= minimum) ?
            count : count - tail;
    }
    const uint32_t tail_cap = g->prefill_cap < 2048u ? g->prefill_cap : 2048u;
    return remaining < tail_cap ? remaining : tail_cap;
}

static void ds41_encoder_release(ds41_gpu_graph *g, const ds4_model *m,
                                 ds41_encoder_residency *r) {
    if (!r->cache_budget) return;
    for (uint32_t i = 0; i < 60; i++) {
        if (!r->span[i].locked) continue;
        void *ptr = (void *)(m->map + r->span[i].off);
        if (munlock(ptr, (size_t)r->span[i].locked) != 0)
            ds4_die("cannot release V4.1 encoder pages safely before restoring the expert cache");
        (void)madvise(ptr, (size_t)r->span[i].locked, MADV_DONTNEED);
        r->span[i].locked = 0;
    }
    g->encoder_resident = false;
    ds4_gpu_set_streaming_expert_cache_budget(r->cache_budget);
    r->cache_budget = 0;
}

static bool ds41_encoder_may_reside(const ds41_gpu_graph *g, uint32_t remaining) {
#ifndef __APPLE__
    (void)g; (void)remaining;
    return false;
#else
    return g->streaming && g->tp_world == 1 && !g->imatrix && remaining >= 16384u &&
        !getenv("DS4_METAL_DISABLE_V41_LAYER_PREFILL") &&
        !getenv("DS4_METAL_DISABLE_V41_ENCODER_RESIDENCY") &&
        !(g->carry_cap && !getenv("DS4_METAL_DISABLE_V41_WIDE_PREFILL"));
#endif
}

static void ds41_encoder_acquire(ds41_gpu_graph *g, const ds4_model *m,
                                 const ds4_weights *w, uint32_t remaining,
                                 ds41_encoder_residency *r,
                                 ds4_session_cancel_fn cancel, void *cancel_ud) {
#ifndef __APPLE__
    (void)g; (void)m; (void)w; (void)remaining; (void)r; (void)cancel; (void)cancel_ud;
    return;
#else
    if (!ds41_encoder_may_reside(g, remaining)) return;
    const uint32_t cache = ds4_gpu_stream_expert_cache_configured_count();
    uint64_t expert_bytes = 0, bytes = 0;
    if (!ds4_streaming_routed_expert_bytes(w, &expert_bytes)) return;
    const uint64_t page = (uint64_t)getpagesize();
    for (uint32_t il = 0; il < 20; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_tensor *tensor[] = {l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps};
        for (uint32_t j = 0; j < 3; j++) {
            const ds4_tensor *t = tensor[j];
            if (!t || t->abs_offset % page || t->bytes % page ||
                t->abs_offset > m->size || t->bytes > m->size - t->abs_offset ||
                t->bytes > UINT64_MAX - bytes) return;
            r->span[il * 3u + j].off = t->abs_offset;
            r->span[il * 3u + j].bytes = t->bytes;
            bytes += t->bytes;
        }
    }
    if (!expert_bytes || bytes > (uint64_t)cache * expert_bytes || !ds4_gpu_synchronize()) return;
    r->cache_budget = cache;
    ds4_gpu_set_streaming_expert_cache_budget(0);
    fprintf(stderr, "ds4: V4.1 prefill loading %.2f GiB encoder experts in place of the decode cache\n",
            (double)bytes / 1073741824.0);
    for (uint32_t i = 0; i < 60; i++) {
        while (r->span[i].locked < r->span[i].bytes) {
            uint64_t n = r->span[i].bytes - r->span[i].locked;
            if (n > (UINT64_C(256) << 20)) n = UINT64_C(256) << 20;
            if (cancel && cancel(cancel_ud)) {
                ds41_encoder_release(g, m, r);
                return;
            }
            if (mlock(m->map + r->span[i].off + r->span[i].locked, (size_t)n) != 0) {
                fprintf(stderr, "ds4: V4.1 encoder residency unavailable (%s); using two-layer prefill\n",
                        strerror(errno));
                ds41_encoder_release(g, m, r);
                return;
            }
            r->span[i].locked += n;
        }
    }
    g->encoder_resident = true;
    fprintf(stderr, "ds4: V4.1 prefill keeps %.2f GiB encoder experts resident in place of the decode cache\n",
            (double)bytes / 1073741824.0);
#endif
}

static uint32_t ds41_carry_mask_cols(uint32_t positions) {
    if (getenv("DS4_METAL_DISABLE_V41_CARRY_MASK_BOUND")) return 0;
    const uint64_t blocks = ((uint64_t)positions + 7u) / 8u;
    return (uint32_t)((blocks + 31u) / 32u * 32u);
}

enum {
    DS41_CARRY_STATE = 1u,
    DS41_CARRY_SEL = 2u,
    DS41_CARRY_BITMASK = 4u,
    DS41_CARRY_ALL = 7u
};

static bool ds41_carry_copy_masked(ds41_gpu_graph *g, uint32_t offset, uint32_t count,
                                   bool store, uint32_t mask) {
    if (offset > g->carry_cap || count > g->carry_cap - offset) return false;
    if (getenv("DS4_METAL_DISABLE_V41_SELECTIVE_CARRY")) mask = DS41_CARRY_ALL;
    bool ok = true;
#define DS41_CARRY_BIT(name) (!strcmp(#name, "selected_comp") ? DS41_CARRY_SEL : \
                              !strcmp(#name, "block_mask") ? DS41_CARRY_BITMASK : DS41_CARRY_STATE)
#define DS41_CARRY_COPY(name, width, format) \
    if (ok && (mask & DS41_CARRY_BIT(name)) && g->compact_carry && (format) != DS4_V41_CARRY_F32) { \
        const uint32_t cols = (format) == DS4_V41_CARRY_MASK && g->carry_mask_cols && \
            g->carry_mask_cols < (width) ? g->carry_mask_cols : (width); \
        ok = ds4_gpu_dsv41_carry_copy(g->carry.name, offset, g->batch.name, width, cols, count, format, store); \
        static bool said_##name; \
        if (ok && cols < (width) && !said_##name) { \
            said_##name = true; \
            fprintf(stderr, "ds4: V4.1 prefill carries %u of a row's %u block-mask columns, the ones its prompt's " \
                    "rows can read (DS4_METAL_DISABLE_V41_CARRY_MASK_BOUND=1 carries them all)\n", cols, (width)); \
        } \
    } else if (ok && (mask & DS41_CARRY_BIT(name))) { \
        const uint64_t bytes = (uint64_t)(width) * sizeof(float); \
        ok = store ? ds4_gpu_tensor_copy(g->carry.name, offset * bytes, g->batch.name, 0, count * bytes) : \
                     ds4_gpu_tensor_copy(g->batch.name, 0, g->carry.name, offset * bytes, count * bytes); \
    }
    DS41_CARRY_ROWS(DS41_CARRY_COPY)
#undef DS41_CARRY_COPY
#undef DS41_CARRY_BIT
    return ok;
}

static bool ds41_carry_copy(ds41_gpu_graph *g, uint32_t offset, uint32_t count, bool store) {
    return ds41_carry_copy_masked(g, offset, count, store, DS41_CARRY_ALL);
}

static bool ds41_decoder_prepare(ds41_gpu_graph *g, const ds4_model *m,
                                  const ds4_layer_weights *l, uint32_t il,
                                  uint32_t initial_start, uint32_t offset, uint32_t rows,
                                  bool publish, bool split_pre, bool batch_attention,
                                  ds4_session_cancel_fn cancel, void *cancel_ud) {
    ds41_gpu_graph row = *g;
    bool ok = true;
    const bool batch_publish = publish && batch_attention &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_PUBLISH");
    const uint32_t chunk = g->prefill_cap < 2048u ? g->prefill_cap : 2048u;
    for (uint32_t off = offset; ok && off < offset + rows; off += chunk) {
        if (cancel && cancel(cancel_ud)) return false;
        const uint32_t count = offset + rows - off < chunk ? offset + rows - off : chunk;
        ds41_prefill_row active = {0};
#define DS41_DECODER_VIEW(name, width) \
        if (ok) ok = (active.name = ds4_gpu_tensor_view(g->batch.name, 0, \
            (uint64_t)count * (width) * sizeof(float))) != NULL;
        DS41_PREFILL_ROWS(DS41_DECODER_VIEW)
#undef DS41_DECODER_VIEW
        if (ok) ok = ds4_gpu_begin_commands() != 0;
        if (ok) ok = ds41_carry_copy_masked(g, off, count, false, DS41_CARRY_STATE);
        if (ok && batch_attention) ok = DS41_ROWS_ROUNDED(split_pre ?
            ds4_gpu_hc_weighted_sum_split_tensor(active.x, active.residual, active.ffn_split,
                                                DS4_N_EMBD, DS4_N_HC) :
            ds4_gpu_hc_weighted_sum_tensor(active.x, active.residual, active.pre, DS4_N_EMBD, DS4_N_HC),
            active.x, (uint64_t)DS4_N_EMBD * count) &&
            ds41_norm_batch(active.norm, active.x, m, l->attn_norm, count);
        if (ok && batch_publish)
            ok = ds41_attention_publish_batch(g, &active, m, l, il, initial_start + off, count);
        if (ok && !publish && batch_attention)
            ok = ds41_matmul_batch(active.kv, m, l->attn_kv, active.norm, count, true) &&
                ds41_norm_batch(active.kv, active.kv, m, l->attn_kv_a_norm, count) &&
                ds4_gpu_dsv41_rope(active.kv, DS4_N_HEAD_DIM, 1, count,
                                   initial_start + off, true, false) &&
                ds4_gpu_core_quantize(active.kv, DS4_N_HEAD_DIM, count, DS4_GPU_ACT_FP8_E8M0);
        const bool ring_rows = !publish && !getenv("DS4_METAL_DISABLE_V41_WINDOW_ROWS");
        for (uint32_t t = 0; ok && !batch_publish && !(ring_rows && batch_attention) && t < count; t++) {
            row.pos = initial_start + off + t;
            row.norm = g->rows_view[t].norm;
            row.kv = g->rows_view[t].kv;
            if (!batch_attention) {
                row.residual = g->rows_view[t].residual;
                row.pre = g->rows_view[t].pre;
                ok = ds41_graph_before_attention(&row, m, l, il);
            }
            if (ok && publish) {
                ok = ds41_attention_publish(&row, m, l, il);
            } else if (ok) {
                if (!batch_attention)
                    ok = ds41_matmul(row.kv, m, l->attn_kv, row.norm, true) &&
                        ds41_norm(row.kv, row.kv, m, l->attn_kv_a_norm) &&
                        ds41_rope(row.kv, 1, DS4_N_HEAD_DIM, il, row.pos, false) &&
                        ds4_gpu_core_quantize(row.kv, DS4_N_HEAD_DIM, 1, DS4_GPU_ACT_FP8_E8M0);
                if (ok && !ring_rows) ok = ds4_gpu_tensor_copy(g->window[il],
                    (uint64_t)(row.pos % 128u) * DS4_N_HEAD_DIM * sizeof(float),
                    row.kv, 0, DS4_N_HEAD_DIM * sizeof(float));
            }
        }
        if (ok && ring_rows) {
            ok = ds41_window_store(g->window[il], active.kv, initial_start + off, count);
            static bool said;
            if (ok && !said) {
                said = true;
                fprintf(stderr, "ds4: V4.1 prefill stores a decoder chunk's %u window rows in at most two copies "
                                "(DS4_METAL_DISABLE_V41_WINDOW_ROWS=1 copies a row at a time)\n", count);
            }
        }
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
#define DS41_DECODER_FREE(name, width) ds4_gpu_tensor_free(active.name);
        DS41_PREFILL_ROWS(DS41_DECODER_FREE)
#undef DS41_DECODER_FREE
    }
    return ok;
}

static uint32_t ds41_engram_tuple_hash(const uint32_t *ids) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    for (uint32_t i = 0; i < DS4_ENGRAM_COLS; i++) h = (h ^ ids[i]) * UINT64_C(0x100000001b3);
    return (uint32_t)(h ^ (h >> 32));
}

static uint32_t ds41_engram_dedup_piece(const uint32_t *ids, uint32_t count, uint32_t *slots,
                                       uint32_t slot_mask, uint32_t *unique, uint32_t *local) {
    memset(slots, 0, ((size_t)slot_mask + 1u) * sizeof(*slots));
    uint32_t n = 0;
    for (uint32_t t = 0; t < count; t++) {
        const uint32_t *tuple = ids + (size_t)t * 2u * DS4_ENGRAM_COLS;
        for (uint32_t s = ds41_engram_tuple_hash(tuple) & slot_mask;; s = (s + 1u) & slot_mask) {
            if (!slots[s]) {
                slots[s] = n + 1u;
                memcpy(unique + (size_t)n * DS4_ENGRAM_COLS, tuple, DS4_ENGRAM_COLS * sizeof(uint32_t));
                local[t] = n++;
                break;
            }
            if (!memcmp(unique + (size_t)(slots[s] - 1u) * DS4_ENGRAM_COLS, tuple,
                        DS4_ENGRAM_COLS * sizeof(uint32_t))) {
                local[t] = slots[s] - 1u;
                break;
            }
        }
    }
    return n;
}

static bool ds41_engram_prefetch_read(ds4_rows_ahead *ahead, void *job) {
    ds41_engram_prefetch *p = job;
    const uint32_t piece = p->piece ? p->piece : 2048u;
    uint32_t slot_count = 1u;
    while (slot_count < 2u * piece) slot_count <<= 1;
    uint32_t *unique = NULL, *local = NULL, *slots = NULL;
    if (p->dedup) {
        unique = malloc((size_t)piece * DS4_ENGRAM_COLS * sizeof(*unique));
        local = malloc((size_t)piece * sizeof(*local));
        slots = malloc((size_t)slot_count * sizeof(*slots));
    }
    bool ok = !p->dedup || (unique && local && slots && p->inv);
    uint32_t rows = 0;
    for (uint32_t off = 0, k = 0; ok && off < ahead->count; off += piece, k++) {
        const uint32_t count = ahead->count - off < piece ? ahead->count - off : piece;
        const uint32_t *ids = p->ids + (size_t)off * 2u * DS4_ENGRAM_COLS;
        uint32_t n = count;
        if (p->dedup && count > 8u) {
            n = ds41_engram_dedup_piece(ids, count, slots, slot_count - 1u, unique, local);
            if (!ds4_gpu_matmul_f16_class_holds(n, count)) n = count;
        }
        const bool packed = n < count;
        const uint32_t *source = packed ? unique : ids;
        const size_t stride = packed ? DS4_ENGRAM_COLS : 2u * DS4_ENGRAM_COLS;
        for (uint32_t b = 0; ok && b < n; b += 2048u) {
            const uint32_t m = n - b < 2048u ? n - b : 2048u;
            ok = !ds4_rows_ahead_cancelled(ahead) &&
                ds4_engram_read_batch(p->table, source + (size_t)b * stride, m, stride,
                    p->out + (size_t)(rows + b) * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM);
        }
        if (!ok) break;
        for (uint32_t t = 0; p->inv && t < count; t++) p->inv[off + t] = rows + (packed ? local[t] : t);
        rows += n;
        if (p->row_base) p->row_base[k + 1u] = rows;
        ds4_rows_ahead_publish(ahead, off + count);
    }
    free(unique); free(local); free(slots);
    return ok;
}

static bool ds41_engram_prefetch_start(ds41_engram_prefetch *p, ds41_gpu_graph *g, uint32_t table,
                                      uint32_t (*ids)[2][DS4_ENGRAM_COLS], uint32_t count,
                                      uint32_t piece, bool dedup) {
    free(p->row_base);
    *p = (ds41_engram_prefetch){.table = &g->table[table], .ids = ids[0][table],
        .out = ds4_gpu_tensor_contents(g->engram_prefetch), .inv = ds4_gpu_tensor_contents(g->engram_inv),
        .row_base = piece ? calloc(count / piece + 2u, sizeof(uint32_t)) : NULL, .piece = piece, .dedup = dedup};
    return p->out && p->inv && p->row_base && ds4_rows_ahead_start(&p->ahead, count, ds41_engram_prefetch_read, p);
}

static void ds41_engram_carry_drop(ds41_gpu_graph *g) {
    ds4_rows_ahead_join(&g->engram_read.ahead, true);
    free(g->engram_read.row_base);
    g->engram_read.row_base = NULL;
    g->engram_carry_count = 0;
    g->engram_carry_total = 0;
    g->engram_carry_row0 = 0;
}

static bool ds41_engram_carry_start(ds41_gpu_graph *g, const int *tokens, uint32_t count, uint32_t pos,
                                    uint32_t row0, uint32_t rows, const ds4_engram_history *history, bool dedup) {
    ds4_engram_history next = *history;
    const uint32_t piece = row0 == 0u && rows == count ? ds41_encoder_chunk_cap(g, count) : rows;
    if (!ds41_hash_tokens(g, &next, tokens, count, &g->prefill_ids_next[0][0][0]) ||
        !ds41_engram_prefetch_start(&g->engram_read, g, 0, g->prefill_ids_next + row0, rows, piece, dedup)) {
        ds41_engram_carry_drop(g);
        return false;
    }
    g->engram_carry_pos = pos;
    g->engram_carry_total = count;
    g->engram_carry_row0 = row0;
    g->engram_carry_count = rows;
    return true;
}

static bool ds41_engram_dedup_enabled(const ds4_weights *w) {
    return !getenv("DS4_METAL_DISABLE_V41_ENGRAM_DEDUP") && !ds41_engram_q8_enabled() &&
        w->layer[1].engram_kv && w->layer[14].engram_kv &&
        w->layer[1].engram_kv->type == DS4_TENSOR_F16 && w->layer[14].engram_kv->type == DS4_TENSOR_F16;
}

static uint32_t ds41_forced_encoder_chunk(void) {
    static uint32_t forced = UINT32_MAX;
    if (forced == UINT32_MAX) {
        const char *s = getenv("DS4_METAL_V41_ENCODER_CHUNK");
        const long rows = s ? strtol(s, NULL, 10) : 0;
        forced = rows == 2048 || rows == 4096 || rows == 8192 ? (uint32_t)rows : 0u;
    }
    return forced;
}

static uint32_t ds41_encoder_chunk_cap(const ds41_gpu_graph *g, uint32_t count) {
    const uint32_t forced = ds41_forced_encoder_chunk();
    if (forced) return forced < g->prefill_cap ? forced : g->prefill_cap;
    const uint32_t cap = count < 16384u && g->prefill_cap > 2048u
        ? (g->prefill_cap < 4096u ? g->prefill_cap : 4096u)
        : g->prefill_cap;
    return cap;
}

static uint32_t ds41_agreed_chunk, ds41_agreed_carry, ds41_agreed_prefill;
static bool ds41_agreed_chunk_valid, ds41_agreed_carry_valid, ds41_agreed_prefill_valid;

static bool ds41_tp_agree_rows(ds41_gpu_graph *g, uint32_t *rows, uint32_t *agreed, bool *valid) {
    if (g->tp_world <= 1u) {
        *valid = false;
        return true;
    }
    if (!ds4_gpu_tp_agree_min_u32(rows)) return false;
    *agreed = *rows;
    *valid = true;
    return true;
}

static bool ds41_prefill_pipelined(const ds41_gpu_graph *g, bool profiled) {
    return !profiled && g->tp_world == 1 && !g->streaming &&
        !getenv("DS4_METAL_DISABLE_V41_PREFILL_PIPELINE");
}

static bool ds41_prefill_commit(bool pipelined) {
    if (!ds4_gpu_commands_active()) return true;
    if (!pipelined) return ds4_gpu_end_commands() != 0;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 prefill commits each layer chunk's command batch without waiting "
                        "and encodes the next while it runs\n");
    }
    return ds4_gpu_end_commands_overlapped() != 0;
}

static bool ds41_prefill_settle(bool pipelined) {
    return !pipelined || ds4_gpu_wait_committed() != 0;
}

static bool ds41_slice_rows_in(ds41_gpu_graph *g, const float *input, uint32_t count) {
    const uint64_t residual = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    float *pre = calloc((size_t)count * DS4_N_HC, sizeof(float));
    float *split = calloc((size_t)count * 24u, sizeof(float));
    int32_t *selection = ds4_gpu_tensor_contents(g->batch.selected_comp);
    bool ok = pre && split && selection;
    for (uint32_t t = 0; ok && t < count; t++) {
        const float *row = input + (uint64_t)t * DS41_HIDDEN_FLOATS;
        ok = ds4_gpu_tensor_write(g->batch.residual, (uint64_t)t * residual * sizeof(float),
                                  row, residual * sizeof(float)) != 0;
        memcpy(pre + (uint64_t)t * DS4_N_HC, row + residual, DS4_N_HC * sizeof(float));
        memcpy(split + (uint64_t)t * 24u, row + residual, DS4_N_HC * sizeof(float));
    }
    if (ok) ok = ds4_gpu_tensor_write(g->batch.pre, 0, pre,
                                      (uint64_t)count * DS4_N_HC * sizeof(float)) &&
                 ds4_gpu_tensor_write(g->batch.ffn_split, 0, split,
                                      (uint64_t)count * 24u * sizeof(float));
    const bool sel_imported = g->selection_imported;
    g->selection_imported = false;
    if (ok && !sel_imported) memset(selection, 0xff, (size_t)count * DS4_N_INDEXER_TOP_K * sizeof(int32_t));
    free(pre);
    free(split);
    return ok;
}

static bool ds41_slice_rows_out(ds41_gpu_graph *g, float *output, uint32_t count) {
    const uint64_t residual = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    float *split = malloc((size_t)count * 24u * sizeof(float));
    bool ok = split && ds4_gpu_tensor_read(g->batch.ffn_split, 0, split,
                                           (uint64_t)count * 24u * sizeof(float));
    for (uint32_t t = 0; ok && t < count; t++) {
        float *row = output + (uint64_t)t * DS41_HIDDEN_FLOATS;
        ok = ds4_gpu_tensor_read(g->batch.residual, (uint64_t)t * residual * sizeof(float),
                                 row, residual * sizeof(float)) != 0;
        memcpy(row + residual, split + (uint64_t)t * 24u, DS4_N_HC * sizeof(float));
    }
    free(split);
    return ok;
}

#define DS41_STAGE_CUT(note) do { \
        if (ok && stage_profile) { \
            ok = ds4_gpu_end_commands() != 0; \
            const double now = now_sec(), stage_ms = (now - stage_start) * 1000; \
            note; \
            stage_start = now; \
            if (ok) ok = ds4_gpu_begin_commands() != 0; \
        } \
    } while (0)

static bool ds41_graph_prefill_sweep_heads_io(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              bool encoder_only, bool resume_encoder, uint32_t first_layer,
                              const ds41_prefill_shape *shape, const float *input, float *output) {
    const int *const carry_tokens = g->engram_next;
    const uint32_t carry_count = g->engram_next_count;
    g->engram_next = NULL;
    g->engram_next_count = 0;
    const bool partial = shape && shape->partial;
    const bool decoder_only = shape && shape->decoder_only;
    const uint32_t layer_from = shape ? shape->layer_from : first_layer;
    const uint32_t layer_to = shape ? shape->layer_to : g->layer_end;
    const uint32_t carry_base = shape ? shape->carry_base : 0u;
    uint32_t encoder_chunk = shape && shape->encoder_chunk ? shape->encoder_chunk :
        ds41_encoder_chunk_cap(g, total_count);
    if (!shape && g->tp_world > 1u && ds41_agreed_chunk_valid) {
        if (encoder_chunk != ds41_agreed_chunk)
            fprintf(stderr, "ds4: TP prefill chunk agreed at %u rows; this rank measured %u\n",
                    ds41_agreed_chunk, encoder_chunk);
        encoder_chunk = ds41_agreed_chunk;
    }
    static int suffix_all_off = -1;
    if (suffix_all_off < 0) suffix_all_off = getenv("DS4_METAL_DISABLE_V41_SUFFIX_ALL") != NULL;
    uint32_t carry_cap = g->carry_cap;
    if (g->tp_world > 1u && ds41_agreed_carry_valid && ds41_agreed_carry < carry_cap)
        carry_cap = ds41_agreed_carry;
    const bool suffix_all = shape && shape->suffix_all >= 0 ? shape->suffix_all != 0 :
        (!suffix_all_off && !ds41_short_sweep_off() && !g->quality &&
        !g->streaming && !g->image_count && total_count >= 512u && total_count < 8192u &&
        total_count <= carry_cap && g->layer_end + 1u == DS4_N_LAYER && g->layer_start <= 20u);
    const bool wide = shape && shape->wide >= 0 ? shape->wide != 0 : (total_count > encoder_chunk || suffix_all);
    const bool spill_encoder = partial && layer_to == 19u && layer_to < g->layer_end;
    const uint32_t ids_cap = g->carry_cap ? g->carry_cap : g->prefill_cap;
    const bool whole = !g->layer_start && g->layer_end + 1u == DS4_N_LAYER;
    if ((!g->valid && !resume_encoder && !partial && !decoder_only) || !total_count || total_count > ids_cap ||
        !encoder_chunk || (total_count > g->prefill_cap && encoder_chunk > g->prefill_cap) ||
        (!wide && total_count > encoder_chunk) ||
        ((wide || decoder_only || spill_encoder) && (carry_base > carry_cap || total_count > carry_cap - carry_base)) ||
        g->pos > g->ctx || total_count > g->ctx - g->pos || g->imatrix || !ds41_tp_batch_enabled(g))
        return false;
    if (((first_layer > 0) != (input != NULL) && !(decoder_only && first_layer > 0 && input == NULL)) ||
        first_layer < g->layer_start || first_layer > g->layer_end ||
        layer_from < g->layer_start || layer_to > g->layer_end || layer_from > layer_to ||
        (output && g->layer_end + 1u == DS4_N_LAYER) ||
        ((encoder_only || resume_encoder) && !whole))
        return false;
    const bool profile = getenv("DS4_METAL_GRAPH_PREFILL_PROFILE") != NULL;
    const bool stage_profile = getenv("DS4_METAL_V41_STAGE_PROFILE") != NULL;
    const bool batch_moe = !getenv("DS4_METAL_DISABLE_V41_BATCH_MOE");
    const bool batch_attention = !getenv("DS4_METAL_DISABLE_V41_BATCH_ATTN");
    const bool batch_core = batch_attention && !getenv("DS4_METAL_DISABLE_V41_BATCH_CORE");
    const bool batch_hc = batch_attention && batch_moe &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_HC");
    const bool pipelined = ds41_prefill_pipelined(g, profile || stage_profile);
    const uint32_t suffix_rows = ds41_short_sweep_off() ? 8192u : 1u + (DS4_N_LAYER - 20u) * 127u;
    const bool decoder_suffix = !partial && (suffix_all || (wide && total_count >= suffix_rows &&
        g->layer_end + 1u == DS4_N_LAYER && g->layer_start <= 20u &&
        !getenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX")));
    if ((encoder_only || resume_encoder) && !decoder_suffix) return false;
    if (decoder_suffix && total_count < 8192u)
        fprintf(stderr, "ds4: V4.1 prefill sweep of %u rows at position %u prunes its decoder suffix from layer 20 "
                        "(%s)\n", total_count, g->pos,
                suffix_all ? "inside the plain schedule's chunks" : "in whole tiles");
    if (wide)
        fprintf(stderr, "ds4: V4.1 prefill sweep of %u rows at position %u runs %u-row encoder chunks\n",
                total_count, g->pos, encoder_chunk);
    uint32_t (*ids)[2][DS4_ENGRAM_COLS] = g->prefill_ids;
    ds4_engram_history next_history = g->history;
    if (!decoder_only && !ds41_hash_tokens(g, &next_history, tokens, total_count, &ids[0][0][0]))
        return false;
    const uint32_t initial_start = g->pos;
    if (!partial) g->valid = false;
    if (!partial) g->carry_mask_cols = ds41_carry_mask_cols(initial_start + total_count);
    ds41_gpu_graph row = *g;
    row.streaming = false;
    ds41_engram_prefetch *const engram_prefetch = &g->engram_read;
    const bool overlap_engram = total_count >= 1024u &&
        !getenv("DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH") &&
        !getenv("DS4_METAL_DISABLE_V41_BATCH_ENGRAM");
    const bool pipeline_engram = overlap_engram &&
        !getenv("DS4_METAL_DISABLE_V41_ENGRAM_PIPELINE");
    const bool engram_dedup = batch_hc && ds41_engram_dedup_enabled(w);
    const bool carry = carry_tokens && carry_count >= 1024u && whole && !g->streaming && !g->image_count &&
        carry_count <= (g->carry_cap ? g->carry_cap : g->prefill_cap) &&
        !getenv("DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH") && !getenv("DS4_METAL_DISABLE_V41_BATCH_ENGRAM") &&
        !getenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY");
    bool carry_started = false, engram_carried = false, engram_read[2] = {false, false};
    uint32_t engram_unique[2] = {0, 0};
    double engram_waited[2] = {0, 0};
    bool engram_prefetched = overlap_engram && ds41_first_owns_engram(g, first_layer, 0) &&
        engram_prefetch->ahead.active &&
        g->engram_carry_row0 == 0u && g->engram_carry_count == total_count && g->engram_carry_pos == initial_start &&
        engram_prefetch->piece == encoder_chunk && engram_prefetch->dedup == engram_dedup &&
        engram_prefetch->table == &g->table[0] &&
        !memcmp(g->prefill_ids_next, ids, (size_t)total_count * sizeof(*ids));
    g->engram_carry_count = 0;
    g->engram_carry_total = 0;
    g->engram_carry_row0 = 0;
    if (engram_prefetched) {
        g->engram_carries++;
        engram_carried = true;
    } else {
        ds4_rows_ahead_join(&engram_prefetch->ahead, true);
        engram_prefetched = overlap_engram && ds41_first_owns_engram(g, first_layer, 0) &&
            ds41_engram_prefetch_start(engram_prefetch, g, 0, ids, total_count, encoder_chunk, engram_dedup);
    }
    bool ok = !g->streaming || metal_graph_stream_map_token(m, w);
    const uint32_t second_engram_at = first_layer > 2u ? first_layer : 2u;
    if (ok && wide && input) {
        for (uint32_t off = 0; ok && off < total_count; off += encoder_chunk) {
            const uint32_t count = total_count - off < encoder_chunk ? total_count - off : encoder_chunk;
            ok = ds41_slice_rows_in(g, input + (uint64_t)off * DS41_HIDDEN_FLOATS, count) &&
                 ds4_gpu_begin_commands() && ds41_carry_copy(g, carry_base + off, count, true);
            if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        }
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    int ssd_prefill_prefetch = g->streaming &&
        g->prefill_prefetch_headroom_bytes != 0 &&
        ds4_gpu_ssd_prefill_prefetch_enabled();
#else
    const int ssd_prefill_prefetch = 0;
#endif
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    const int ssd_prefill_prefetch_used = ssd_prefill_prefetch;
    if (ok && ssd_prefill_prefetch && ds41_prefill_overlap_on() &&
        !ds41_prefill_prefetch_submit(m, w, layer_from,
                                      g->prefill_prefetch_headroom_bytes)) {
        ds4_gpu_ssd_prefill_stage_release();
        ssd_prefill_prefetch = 0;
    }
#else
    const int ssd_prefill_prefetch_used = 0;
#endif
    metal_graph_stream_prepare_slot prepare = {0};
    for (uint32_t il = layer_from; ok && il <= layer_to; il++) {
        if (cancel && cancel(cancel_ud)) { ok = false; break; }
        if (encoder_only && il == 20u) {
            if (g->streaming) ok = metal_graph_stream_map_layer_decode(m, w, il);
            if (ok) ok = ds41_decoder_prepare(g, m, &w->layer[il], il, initial_start,
                0, total_count, true, batch_hc, batch_attention, cancel, cancel_ud);
            break;
        }
        if (il == second_engram_at) {
            if (overlap_engram && !ds41_prefill_settle(pipelined)) ok = false;
            engram_prefetched = ok && overlap_engram && ds41_first_owns_engram(g, first_layer, 1) &&
                ds41_engram_prefetch_start(engram_prefetch, g, 1, ids, total_count, encoder_chunk, engram_dedup);
        }
        const double t0 = profile ? now_sec() : 0;
        if (g->streaming) {
#ifdef __APPLE__
            const uint32_t first_count = total_count < encoder_chunk ? total_count : encoder_chunk;
            if (!ssd_prefill_prefetch && (!g->encoder_resident || il >= 20))
                ok = metal_graph_stream_prepare_join_layer(NULL, m, w, il, first_count,
                        false, true, false, false, &prepare, 1);
#endif
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
            if (ok && ssd_prefill_prefetch &&
                !ds41_prefill_prefetch_layer(m, w, il,
                                              g->prefill_prefetch_headroom_bytes)) {
                ds4_gpu_ssd_prefill_stage_release();
                ssd_prefill_prefetch = 0;
                if ((!g->encoder_resident || il >= 20) &&
                    !metal_graph_stream_prepare_join_layer(NULL, m, w, il, first_count,
                        false, true, false, false, &prepare, 1)) {
                    ok = false;
                }
            }
            if (ok && !ssd_prefill_prefetch)
                ok = metal_graph_stream_map_layer(m, w, il);
            if (ok && ssd_prefill_prefetch && ds41_prefill_overlap_on() &&
                il + 1u <= layer_to &&
                il + 1u < (encoder_only ? 20u : DS4_N_LAYER) &&
                !ds41_prefill_prefetch_submit(m, w, il + 1u,
                                               g->prefill_prefetch_headroom_bytes)) {
                ssd_prefill_prefetch = 0;
            }
#else
            if (ok) ok = metal_graph_stream_map_layer(m, w, il);
#endif
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
            if (ok && total_count >= 2048u) {
                const ds4_gpu_stream_expert_table current = graph_stream_expert_table_make(m,
                    &w->layer[il], il,
                    routed_expert_row_bytes(w->layer[il].ffn_gate_exps) * DS4_N_FF_EXP,
                    routed_expert_row_bytes(w->layer[il].ffn_down_exps) * DS4_N_EMBD);
                ds4_gpu_stream_expert_table next = {0};
                const bool more = il + 1u < (encoder_only ? 20u : DS4_N_LAYER);
                if (more) next = graph_stream_expert_table_make(m, &w->layer[il + 1u], il + 1u,
                    routed_expert_row_bytes(w->layer[il + 1u].ffn_gate_exps) * DS4_N_FF_EXP,
                    routed_expert_row_bytes(w->layer[il + 1u].ffn_down_exps) * DS4_N_EMBD);
                (void)ds4_gpu_stream_expert_cache_prefetch(&current, more ? &next : NULL);
            }
#endif
#ifdef __APPLE__
            if (!ssd_prefill_prefetch && ok &&
                il + 1u < (encoder_only ? 20u : DS4_N_LAYER) &&
                (!g->encoder_resident || il + 1u >= 20))
                ok = metal_graph_stream_prepare_start_if_needed(NULL, m, w, il + 1u, first_count,
                        false, true, false, false, &prepare, 1);
#endif
        }
        const double t_map = profile ? now_sec() : 0;
        const uint32_t chunk = wide && il >= 20u && encoder_chunk > 2048u ? 2048u : encoder_chunk;
        uint32_t first = 0;
        if (ok && decoder_suffix && il >= 20u) {
            if (il == 20u)
                ok = ds41_decoder_prepare(g, m, &w->layer[il], il, initial_start,
                    0, total_count, true, batch_hc, batch_attention, cancel, cancel_ud);
            const uint32_t needed = 1u + (DS4_N_LAYER - 1u - il) * 127u;
            first = needed < total_count ? total_count - needed : 0u;
            if (suffix_all) {
                const uint32_t cs = first - first % chunk;
                const uint32_t ce = total_count - cs < chunk ? total_count : cs + chunk;
                if (ce - first < 256u) first = ce - cs > 256u ? ce - 256u : cs;
                const uint32_t over = (initial_start + first) % 128u;
                first = first - cs >= over ? first - over : cs;
            }
            const bool short_sweep = total_count < 8192u && !ds41_short_sweep_off() && !suffix_all;
            if (short_sweep) first -= first % 2048u;
            uint32_t warm = short_sweep ? 128u : 127u;
            if (warm > first) warm = first;
            if (ok && first) ok = ds41_decoder_prepare(g, m, &w->layer[il], il, initial_start,
                first - warm, warm, false, batch_hc, batch_attention, cancel, cancel_ud);
        }
        for (uint32_t off = first; ok && off < total_count;
             off += suffix_all ? chunk - off % chunk : chunk) {
            if (cancel && cancel(cancel_ud)) { ok = false; break; }
            const uint32_t span = suffix_all ? chunk - off % chunk : chunk;
            const uint32_t count = total_count - off < span ? total_count - off : span;
            const uint32_t chunk_rows = total_count - (off - off % chunk) < chunk ?
                total_count - (off - off % chunk) : chunk;
            g->plan_rows = suffix_all ? chunk_rows : 0u;
            const uint32_t start = initial_start + off;
            g->pos = start;
            ds41_prefill_row active = {0};
            ds4_gpu_tensor *engram_inv = NULL;
            if (batch_hc) {
#define DS41_ACTIVE_VIEW(name, width) \
                if (ok) ok = (active.name = ds4_gpu_tensor_view(g->batch.name, 0, \
                    (uint64_t)count * (width) * sizeof(float))) != NULL;
                DS41_PREFILL_ROWS(DS41_ACTIVE_VIEW)
#undef DS41_ACTIVE_VIEW
            }
            if (ok && !pipelined) ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, tokens + off,
                                                            (uint64_t)count * sizeof(int32_t));
            if (ok && g->image_count) {
                uint8_t *mask = ds4_gpu_tensor_contents(g->image_text_mask);
                ok = mask != NULL && ds41_prefill_settle(pipelined);
                if (ok) ds41_text_mask(g, start, count, mask);
            }
            if (ok && il == first_layer && !input && batch_core) {
                const bool sel_imported = g->selection_imported;
                g->selection_imported = false;
                if (!sel_imported) {
                    void *selection = ds4_gpu_tensor_contents(g->batch.selected_comp);
                    if (!selection || !ds41_prefill_settle(pipelined)) ok = false;
                    else memset(selection, 0xff, (size_t)count * DS4_N_INDEXER_TOP_K * sizeof(int32_t));
                }
            }
            if (ok) ok = ds4_gpu_begin_commands() != 0;
            if (ok && pipelined) ok = ds4_gpu_tensor_write_queued(g->prefill_tokens, 0, tokens + off,
                                                                  (uint64_t)count * sizeof(int32_t));
            if (!il) {
                if (ok) ok = ds41_embed_rows(g, m, w, tokens + off, start, count, pipelined);
            } else if (wide || (decoder_only && il == first_layer)) {
                const uint32_t load_ratio = ds4_layer_compress_ratio(il);
                const bool need_sel_load = il >= 2u &&
                    (!ds41_index_source(il) || (load_ratio && start < DS4_N_INDEXER_TOP_K * load_ratio));
                const uint32_t load_mask = DS41_CARRY_STATE |
                    (need_sel_load ? DS41_CARRY_SEL : 0u) |
                    ((il > 20u && ds41_index_source(il)) ? DS41_CARRY_BITMASK : 0u);
                if (ok) ok = ds41_carry_copy_masked(g, carry_base + off, count, false, load_mask);
            } else if (il == first_layer && input) {
                if (ok) ok = ds41_prefill_settle(pipelined) &&
                    ds41_slice_rows_in(g, input + (uint64_t)off * DS41_HIDDEN_FLOATS, count);
            }
            if (!pipelined && ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            const double t_ready = profile ? now_sec() : 0;
            uint32_t engram_count = count, engram_base = 0;
            if (ok && ds41_engram_layer(il)) {
                const uint32_t engram = il == 1 ? 0 : 1;
                if (engram_prefetched) {
                    const double wait_at = now_sec();
                    ok = pipeline_engram ?
                        ds4_rows_ahead_wait(&engram_prefetch->ahead, off + count, cancel, cancel_ud) :
                        ds4_rows_ahead_join(&engram_prefetch->ahead, false);
                    engram_waited[engram] += now_sec() - wait_at;
                    if (ok) {
                        const uint32_t piece = off / encoder_chunk;
                        engram_base = engram_prefetch->row_base[piece];
                        engram_count = engram_prefetch->row_base[piece + 1u] - engram_base;
                    }
                    if (ok && engram_count < count)
                        ok = (engram_inv = ds4_gpu_tensor_view(g->engram_inv, (uint64_t)off * sizeof(uint32_t),
                                                               (uint64_t)count * sizeof(uint32_t))) != NULL;
                } else if (!ds41_prefill_settle(pipelined)) {
                    ok = false;
                } else if (getenv("DS4_METAL_DISABLE_V41_BATCH_ENGRAM")) {
                    for (uint32_t t = 0; ok && t < count; t++)
                        ok = ds4_engram_read(&g->table[engram], ids[off + t][engram], DS4_ENGRAM_COLS,
                                             ds4_gpu_tensor_contents(g->rows_view[t].engram_rows));
                } else {
                    ok = ds4_engram_read_batch(&g->table[engram], ids[off][engram], count,
                        2u * DS4_ENGRAM_COLS, ds4_gpu_tensor_contents(g->batch.engram_rows));
                }
            }
            const double t_engram = profile ? now_sec() : 0;
            double stage_start = stage_profile ? now_sec() : 0;
#define DS41_STAGE(label) DS41_STAGE_CUT(fprintf(stderr, "ds4: V4.1 stage layer=%u pos=%u rows=%u %s=%.3f ms\n", \
                il, start, count, (label), stage_ms))
            if (ok && !ds4_gpu_commands_active()) ok = ds4_gpu_begin_commands() != 0;
            if (ok && engram_prefetched && ds41_engram_layer(il)) {
                const uint64_t bytes = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float);
                ok = ds4_gpu_tensor_copy(g->batch.engram_rows, 0, g->engram_prefetch,
                                         engram_base * bytes, engram_count * bytes) != 0;
            }
            if (ok && batch_hc)
                ok = ds41_before_attention_batch(g, &active, m, &w->layer[il], il, count,
                                                 engram_count, engram_inv, engram_base);
            DS41_STAGE("hc/engram");
            for (uint32_t t = 0; ok && !batch_hc && t < count; t++) {
                row.pos = start + t;
#define DS41_USE_ROW(name, width) row.name = g->rows_view[t].name;
                DS41_PREFILL_ROWS(DS41_USE_ROW)
#undef DS41_USE_ROW
                ok = batch_attention ? ds41_graph_before_attention(&row, m, &w->layer[il], il) :
                    batch_moe ? ds41_graph_before_moe(&row, m, &w->layer[il], il) :
                    ds41_graph_layer(&row, m, &w->layer[il], il, tokens[off + t]);
            }
            if (ok && batch_attention) {
                const ds4_layer_weights *l = &w->layer[il];
                ok = ds41_attention_project_batch(g, m, l, count);
                DS41_STAGE("attention projections");
                if (ok && batch_core) ok = ds41_attention_batch(g, m, l, il, count);
                for (uint32_t t = 0; ok && !batch_core && t < count; t++) {
                    row.pos = start + t;
#define DS41_USE_ATTN_ROW(name, width) row.name = g->rows_view[t].name;
                    DS41_PREFILL_ROWS(DS41_USE_ATTN_ROW)
#undef DS41_USE_ATTN_ROW
                    ok = ds41_attention(&row, m, l, il, true);
                }
                DS41_STAGE("attention core/index");
                if (ok && g->tp_world > 1) {
                    ok = ds4_gpu_dsv41_attention_output_tp_batch(g->batch.block, g->batch.low,
                        m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_b->abs_offset,
                        g->batch.heads, count, g->tp_head0 / (DS4_N_HEAD / DS4_N_OUT_GROUP),
                        g->tp_heads / (DS4_N_HEAD / DS4_N_OUT_GROUP)) &&
                        ds41_sum_partial_batch(g, g->batch.block, il, count, DS4_TP_GATE_ATTN) &&
                        ds4_gpu_core_quantize(g->batch.block, DS4_N_EMBD, count, DS4_GPU_ACT_BF16);
                } else if (ok && l->attn_output_b->type == DS4_TENSOR_Q8_0) {
                    ok = DS41_ROWS_ROUNDED(ds4_gpu_dsv41_attention_output_batch(g->batch.block, g->batch.low,
                        m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_b->abs_offset,
                        g->batch.heads, count), g->batch.block, (uint64_t)DS4_N_EMBD * count);
                } else if (ok) {
                    for (uint32_t t = 0; ok && t < count; t++) {
                        row.heads = g->rows_view[t].heads;
                        row.low = g->rows_view[t].low;
                        ok = ds41_attention_low(&row, m, l);
                    }
                    if (ok) ok = ds41_matmul_batch(g->batch.block, m, l->attn_output_b,
                                                   g->batch.low, count, true);
                }
                DS41_STAGE("attention output");
                if (ok) ok = ds41_steer(g, g->batch.block, il, count, true);
                if (ok && batch_hc)
                    ok = ds41_after_attention_batch_expanded_ex(batch_moe ? g : NULL, &active, m, l, count, false);
                DS41_STAGE("hc/ffn norm");
                for (uint32_t t = 0; ok && !batch_hc && t < count; t++) {
                    row.pos = start + t;
#define DS41_USE_FFN_ROW(name, width) row.name = g->rows_view[t].name;
                    DS41_PREFILL_ROWS(DS41_USE_FFN_ROW)
#undef DS41_USE_FFN_ROW
                    ok = ds41_graph_after_attention(&row, m, l);
                    if (ok && !batch_moe) ok = ds41_moe(&row, m, l, il, (uint32_t)tokens[off + t]) &&
                        ds41_steer(&row, row.block, il, 1, false) &&
                        ds41_graph_after_moe(&row, UINT32_MAX) && ds41_trace(&row, il, "prompt row");
                }
            }
            if (ok && batch_moe) {
                ok = ds41_moe_batch(g, m, &w->layer[il], il, count, false);
                DS41_STAGE("shared/routed ffn");
                if (ok && batch_hc) {
                    ok = DS41_ROWS_ROUNDED(ds4_gpu_add_tensor(active.block, active.routed, active.shared,
                            count * DS4_N_EMBD), active.block, (uint64_t)DS4_N_EMBD * count) &&
                        ds41_steer(g, active.block, il, count, false) &&
                        DS41_ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(active.residual, active.block,
                            active.after_attn, active.ffn_split, DS4_N_EMBD, DS4_N_HC),
                            active.residual, (uint64_t)DS4_N_EMBD * DS4_N_HC * count);
                }
                for (uint32_t t = 0; ok && !batch_hc && t < count; t++) {
#define DS41_USE_MOE_ROW(name, width) row.name = g->rows_view[t].name;
                    DS41_PREFILL_ROWS(DS41_USE_MOE_ROW)
#undef DS41_USE_MOE_ROW
                    ok = DS41_ROWS_ROUNDED(ds4_gpu_add_tensor(row.block, row.routed, row.shared, DS4_N_EMBD),
                            row.block, DS4_N_EMBD) && ds41_steer(&row, row.block, il, 1, false) &&
                        ds41_graph_after_moe(&row, UINT32_MAX);
                }
            }
            DS41_STAGE("hc expand");
            if (ok) ds41_rows_stores_tell(il, count);
#undef DS41_STAGE
            if (ok && ((wide && il < g->layer_end) || (spill_encoder && il == layer_to))) {
                const bool store_sel = ds41_index_source(il) || (il == 0u && start < DS4_N_INDEXER_TOP_K * 2u);
                const uint32_t store_mask = (!wide && spill_encoder) ? DS41_CARRY_ALL :
                    (DS41_CARRY_STATE | (store_sel ? DS41_CARRY_SEL : 0u) |
                     (il == 20u ? DS41_CARRY_BITMASK : 0u));
                ok = ds41_carry_copy_masked(g, carry_base + off, count, true, store_mask);
            }
            const double t_encoded = profile ? now_sec() : 0;
            if (!ds41_prefill_commit(pipelined)) ok = false;
            if (g->tp_world > 1 && ds4_gpu_tp_failed()) ok = false;
            if (ok) ok = ds41_hash_stream(g->batch.residual, count, il, start);
            if (ok && output && il == layer_to)
                ok = ds41_slice_rows_out(g, output + (uint64_t)off * DS41_HIDDEN_FLOATS, count);
            const double t_done = profile ? now_sec() : 0;
            if (ok && !encoder_only && off + count == total_count)
                ok = ds41_prefill_seed(g, m, &w->layer[il], il, count);
            if (engram_prefetched && ds41_engram_layer(il) && off + count == total_count) {
                if (!ds4_rows_ahead_join(&engram_prefetch->ahead, !ok)) ok = false;
                if (ok) {
                    const uint32_t table = il == 1 ? 0u : 1u;
                    engram_read[table] = true;
                    engram_unique[table] = engram_prefetch->row_base[(total_count + encoder_chunk - 1u) / encoder_chunk];
                }
                if (ok && carry && il == 14u) {
                    if (!ds41_prefill_settle(pipelined)) ok = false;
                    else carry_started = ds41_engram_carry_start(g, carry_tokens, carry_count,
                                                                 initial_start + total_count, 0u, carry_count,
                                                                 &next_history, engram_dedup);
                }
            }
            if (profile)
                fprintf(stderr, "ds4: V4.1 prefill layer=%u pos=%u rows=%u encoder_resident=%u "
                        "map=%.3f engram=%.3f encode=%.3f drain=%.3f seed=%.3f ms\n",
                        il, start, count, g->encoder_resident,
                        (off == first ? t_map - t0 : 0) * 1000, (t_engram - t_ready) * 1000,
                        (t_encoded - t_engram) * 1000, (t_done - t_encoded) * 1000,
                        (now_sec() - t_done) * 1000);
            if (!ok) fprintf(stderr, "ds4: V4.1 layer-major prefill failed at layer %u\n", il);
            if (ok && progress && !partial) {
                const uint32_t layers = layer_to - layer_from + 1u;
                const uint32_t after = (total_count * (il - layer_from) + off + count) / layers;
                progress(progress_ud, "prefill_display", (int)(initial_start + after), total);
            }
            if (batch_hc) {
#define DS41_ACTIVE_FREE(name, width) ds4_gpu_tensor_free(active.name);
                DS41_PREFILL_ROWS(DS41_ACTIVE_FREE)
#undef DS41_ACTIVE_FREE
            }
            ds4_gpu_tensor_free(engram_inv);
            if (batch_hc && il == layer_to && off + count == total_count) {
                row.residual = g->rows_view[count - 1u].residual;
                row.pre = g->rows_view[count - 1u].ffn_split;
            }
        }
    }
    if (pipelined && !ds41_prefill_settle(true)) ok = false;
    if (carry_started && !ok) ds41_engram_carry_drop(g);
    else if (!carry_started && !ds4_rows_ahead_join(&engram_prefetch->ahead, !ok)) ok = false;
    if (ok && (engram_read[0] || engram_read[1])) {
        char part[2][48];
        for (uint32_t t = 0; t < 2; t++) {
            if (engram_read[t]) snprintf(part[t], sizeof(part[t]), "%u unique tuples", engram_unique[t]);
            else snprintf(part[t], sizeof(part[t]), "not read");
        }
        fprintf(stderr, "ds4: V4.1 Engram pass of %u rows at position %u: table 0 %s, table 1 %s (dedup %s), "
                        "its table-0 read %s, %.1f ms waited at layer 1 for table 0's rows and %.1f ms for table 1's\n",
                total_count, initial_start, part[0], part[1],
                engram_dedup ? "on" : "off", engram_carried ? "carried" : "read fresh",
                engram_waited[0] * 1e3, engram_waited[1] * 1e3);
    }
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    if (g->streaming) ds4_gpu_stream_expert_cache_prefetch_finish(true);
#endif
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (ssd_prefill_prefetch_used) ds4_gpu_ssd_prefill_stage_release();
#endif
    if (!metal_graph_stream_prepare_join_all(&prepare, 1)) ok = false;
    if (g->streaming && !metal_graph_stream_map_decode_static_all(m, w)) ok = false;
    if (ok && !encoder_only && !partial) {
        ok = ds4_gpu_begin_commands() &&
             ds4_gpu_tensor_copy(g->residual, 0, row.residual, 0, (uint64_t)DS4_N_HC * DS4_N_EMBD * 4u) &&
             ds4_gpu_tensor_copy(g->pre, 0, row.pre, 0, DS4_N_HC * 4u);
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    }
    g->pos = initial_start;
    if (ok) { g->pos += total_count; g->history = next_history; g->valid = !encoder_only && !partial; }
    return ok;
}


enum { DS41_ROWS_TRAIL_CACHE = 1, DS41_ROWS_ALIGN = 32, DS41_ROWS_MIN = 128 };

static const char *ds41_tp_leader_alone_refused(const ds4_session *s) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    if (g->tp_world < 2u) return "a world of one";
    if (g->table[0].remote || g->table[1].remote) return "Engram tables are served by another rank";
    if (g->streaming) return NULL;
    return ds4_tp_leader_expert_window_refused(g->tp_world);
}

static void ds41_graph_tp_world_alone(ds41_gpu_graph *g, bool on) {
    if (on && g->tp_world >= 2u) {
        g->tp_bound_world = g->tp_world;
        g->tp_bound_rank = g->tp_rank;
        g->tp_bound_head0 = g->tp_head0;
        g->tp_bound_heads = g->tp_heads;
        g->tp_bound_logits_half = g->tp_logits_half;
        g->tp_bound_head_unread = g->tp_head_unread;
        g->tp_world = 1u;
        g->tp_rank = 0u;
        g->tp_head0 = 0u;
        g->tp_heads = DS4_N_HEAD;
        g->tp_logits_half = NULL;
        g->tp_head_unread = false;
    } else if (!on && g->tp_bound_world) {
        g->tp_world = g->tp_bound_world;
        g->tp_rank = g->tp_bound_rank;
        g->tp_head0 = g->tp_bound_head0;
        g->tp_heads = g->tp_bound_heads;
        g->tp_logits_half = g->tp_bound_logits_half;
        g->tp_head_unread = g->tp_bound_head_unread;
        g->tp_bound_world = 0u;
    }
}

static bool ds41_family_tp_leader_alone(ds4_session *s, bool on) {
    ds41_graph_tp_world_alone(&s->ds41_graph, on);
    return true;
}

static uint32_t ds41_family_tp_lockstep_min_rows(void) {
    return 2u * (DS41_ROWS_MIN + DS41_ROWS_ALIGN);
}


static bool ds41_tp_rows_requested(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_V41_TP_ROWS");
        on = !(env && strcmp(env, "0") == 0);
    }
    return on != 0;
}

static uint32_t ds41_rows_needed(uint32_t il) {
    return 1u + (DS4_N_LAYER - 1u - il) * 127u;
}

static uint32_t ds41_rows_owner(uint32_t il) {
    return il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
}

static bool ds41_rows_split_suffix(void) {
    const char *v = getenv("DS4_V41_TP_ROWS_SPLIT_SUFFIX");
    return !(v && strcmp(v, "0") == 0);
}

static uint32_t ds41_rows_suffix_floor(void) {
    return ds41_rows_needed(20) + 127u;
}

static uint32_t ds41_rows_first(const ds41_gpu_graph *g, uint32_t il) {
    const uint32_t T = g->rows_row0[g->rows_tail] + g->rows_n[g->rows_tail];
    return il >= 20u && T > ds41_rows_needed(il) ? T - ds41_rows_needed(il) : 0u;
}

static uint32_t ds41_rows_active(const ds41_gpu_graph *g, uint32_t il, uint32_t r, uint32_t *a0) {
    const uint32_t first = ds41_rows_first(g, il), hi = g->rows_row0[r] + g->rows_n[r];
    *a0 = g->rows_row0[r] > first ? g->rows_row0[r] : first;
    return hi > *a0 ? hi - *a0 : 0u;
}

static uint32_t ds41_rows_warm_rows(const ds41_gpu_graph *g, uint32_t il, uint32_t r, uint32_t *w0) {
    const uint32_t first = ds41_rows_first(g, il), R0 = g->rows_row0[r], hi = R0 + g->rows_n[r];
    const uint32_t end = first < R0 ? R0 : first < hi ? first : hi;
    *w0 = first > R0 + 127u ? first - 127u : R0;
    return end > *w0 ? end - *w0 : 0u;
}

static uint32_t ds41_rows_raw_rows(const ds41_gpu_graph *g, uint32_t il, uint32_t r) {
    uint32_t a0 = 0;
    const uint32_t R0 = g->rows_row0[r];
    return R0 && ds41_rows_active(g, il, r, &a0) && a0 < R0 + 127u ? R0 + 127u - a0 : 0u;
}

static uint64_t ds41_rows_end_sel_offset(void) {
    return (uint64_t)DS4_N_HC * DS4_N_EMBD * 4u + DS4_N_HC * 4u + 6u * 512u * 4u +
           (uint64_t)DS4_N_LAYER * 128u * 512u * 4u;
}

static uint64_t ds41_rows_end_bytes(void) {
    return ds41_rows_end_sel_offset() + (uint64_t)DS41_DFLY_LAYERS * DS4_N_INDEXER_TOP_K * sizeof(int32_t);
}

static bool ds41_rows_alloc(ds41_gpu_graph *g) {
    if (g->rows_ready) return true;
    const uint64_t pooled = (uint64_t)(g->prefill_cap + 2u) * (ds41_comp_row_bytes() + ds41_key_row_bytes());
    bool ok = (g->rows_trail = calloc(1, sizeof(*g->rows_trail))) != NULL &&
              (g->rows_raw_in = ds4_gpu_tensor_alloc(127u * DS4_N_HEAD_DIM * sizeof(float))) != NULL &&
              (g->rows_end = ds4_gpu_tensor_alloc(ds41_rows_end_bytes())) != NULL &&
              (g->rows_gather_out = ds4_gpu_tensor_alloc((uint64_t)g->prefill_cap * DS4_N_EMBD * 2u)) != NULL &&
              (g->rows_gather_in = ds4_gpu_tensor_alloc((uint64_t)g->prefill_cap * DS4_N_EMBD * 2u)) != NULL &&
              (g->rows_partial_in = ds4_gpu_tensor_alloc((uint64_t)(g->tp_world > 1u ? g->tp_world - 1u : 1u) *
                                                         g->prefill_cap * DS4_N_EMBD * sizeof(float))) != NULL &&
              (!ds41_rows_bf16_partials() ||
               ((g->rows_wire_out = ds4_gpu_tensor_alloc((uint64_t)g->prefill_cap * DS4_N_EMBD * sizeof(uint16_t))) != NULL &&
                (g->rows_wire_in = ds4_gpu_tensor_alloc((uint64_t)(g->tp_world > 1u ? g->tp_world - 1u : 1u) *
                                                        g->prefill_cap * DS4_N_EMBD * sizeof(uint16_t))) != NULL));
    for (uint32_t i = 0; ok && i < 4; i++)
        ok = (g->rows_cache_out[i] = ds4_gpu_tensor_alloc(pooled)) != NULL &&
             (g->rows_cache_in[i] = ds4_gpu_tensor_alloc(pooled)) != NULL;
    g->rows_ready = ok;
    if (!ok) fprintf(stderr, "ds4: V4.1 TP prefill by rank: the hand-off buffers could not be allocated\n");
    return ok;
}

static bool ds41_rows_raw_publish(ds41_gpu_graph *g, uint32_t il) {
    const uint32_t me = g->tp_rank, W = g->tp_world, R0 = g->rows_row0[me], hi = R0 + g->rows_n[me];
    const uint64_t row_bytes = DS4_N_HEAD_DIM * sizeof(float);
    bool ok = true, kicked = false;
    g->rows_raw_seq = 0;
    for (uint32_t p = 0; ok && p < W; p++) {
        if (p == me) continue;
        if (g->rows_row0[p] + g->rows_n[p] == R0) {
            const uint32_t n = ds41_rows_raw_rows(g, il, me);
            if (!n) continue;
            g->rows_raw_seq = ds4_rows_peer_gate(il, p, n, NULL, 0, g->rows_raw_in, n * row_bytes);
            ok = kicked = g->rows_raw_seq != 0;
        } else if (hi == g->rows_row0[p]) {
            const uint32_t n = ds41_rows_raw_rows(g, il, p);
            if (!n) continue;
            ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->rows_kv, (uint64_t)(g->rows_n[me] - n) * row_bytes,
                                                       n * row_bytes);
            ok = kicked = last && ds4_rows_peer_gate(il, p, n, last, n * row_bytes, NULL, 0) != 0;
            ds4_gpu_tensor_free(last);
        }
    }
    return ok && (!kicked || ds4_gpu_commit_point() != 0);
}

static bool ds41_rows_raw_wait(ds41_gpu_graph *g, uint32_t il) {
    const uint64_t seq = g->rows_raw_seq;
    if (!seq) return true;
    g->rows_raw_seq = 0;
    const uint32_t R0 = g->rows_row0[g->tp_rank], n = ds41_rows_raw_rows(g, il, g->tp_rank);
    return ds4_gpu_tp_big_gate_wait_seq(seq) &&
        ds41_window_store(g->window[il], g->rows_raw_in, g->rows_start + R0 - n, n);
}

static bool ds41_rows_raw(ds41_gpu_graph *g, uint32_t il) {
    return ds41_rows_raw_publish(g, il) && ds41_rows_raw_wait(g, il);
}

static void ds41_rows_pooled(const ds41_gpu_graph *g, uint32_t il, uint32_t r, uint32_t *first, uint32_t *n) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const uint32_t p0 = g->rows_start + g->rows_row0[r];
    *first = p0 / ratio;
    *n = (p0 + g->rows_n[r]) / ratio - *first;
}

static bool ds41_rows_cache_unpack(ds41_gpu_graph *g, uint32_t il, uint32_t p) {
    const uint32_t owner = ds41_rows_owner(il), base = g->rows_start / ds4_layer_compress_ratio(il);
    const uint64_t cb = ds41_comp_row_bytes(), kb = ds41_key_row_bytes();
    uint32_t first, n;
    ds41_rows_pooled(g, il, p, &first, &n);
    if (!n) return true;
    const uint64_t at = (uint64_t)(first - base) * (cb + kb);
    return ds4_gpu_tensor_copy(g->compressed[owner], (uint64_t)first * cb, g->rows_cache_in[owner], at,
                               (uint64_t)n * cb) &&
           ds4_gpu_tensor_copy(g->index_cache[owner], (uint64_t)first * kb, g->rows_cache_in[owner],
                               at + (uint64_t)n * cb, (uint64_t)n * kb);
}

static bool ds41_rows_cache(ds41_gpu_graph *g, uint32_t il) {
    const uint32_t owner = ds41_rows_owner(il), me = g->tp_rank, W = g->tp_world;
    const uint32_t base = g->rows_start / ds4_layer_compress_ratio(il);
    const uint64_t cb = ds41_comp_row_bytes(), kb = ds41_key_row_bytes();
    uint32_t first_me, n_me;
    ds41_rows_pooled(g, il, me, &first_me, &n_me);
    bool ok = !n_me ||
        (ds4_gpu_tensor_copy(g->rows_cache_out[owner], 0, g->compressed[owner], (uint64_t)first_me * cb,
                             (uint64_t)n_me * cb) &&
         ds4_gpu_tensor_copy(g->rows_cache_out[owner], (uint64_t)n_me * cb, g->index_cache[owner],
                             (uint64_t)first_me * kb, (uint64_t)n_me * kb));
    for (uint32_t p = 0; ok && p < W; p++) {
        if (p == me) continue;
        uint32_t first_p, n_p;
        ds41_rows_pooled(g, il, p, &first_p, &n_p);
        if (!n_me && !n_p) continue;
        ds4_gpu_tensor *in = n_p ? ds4_gpu_tensor_view(g->rows_cache_in[owner],
            (uint64_t)(first_p - base) * (cb + kb), (uint64_t)n_p * (cb + kb)) : NULL;
        const uint64_t seq = (n_p && !in) ? 0 : ds4_rows_peer_gate(il, p, 1u,
            n_me ? g->rows_cache_out[owner] : NULL, (uint64_t)n_me * (cb + kb),
            in, (uint64_t)n_p * (cb + kb));
        ds4_gpu_tensor_free(in);
        if (!seq) { ok = false; break; }
        if (g->rows_row0[p] < g->rows_row0[me])
            ok = ds4_gpu_tp_big_gate_wait_seq(seq) && ds41_rows_cache_unpack(g, il, p);
        else
            ok = ds4_rows_trail_push(g->rows_trail, seq, il, p, DS41_ROWS_TRAIL_CACHE);
    }
    return ok;
}

static bool ds41_rows_split_experts(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_V41_TP_ROWS_SPLIT_EXPERTS");
        on = !(env && strcmp(env, "0") == 0);
    }
    return on != 0;
}

static bool ds41_rows_bf16_partials(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_V41_TP_ROWS_BF16_PARTIALS");
        on = !(env && strcmp(env, "0") == 0);
    }
    return on != 0;
}

static bool ds41_rows_f32_gather(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_V41_TP_ROWS_F32_GATHER") != NULL;
    return on != 0;
}

typedef struct {
    ds41_gpu_graph *g;
    const ds4_model *m;
    const ds4_layer_weights *l;
    uint32_t il, total;
    const uint32_t *an;
    uint32_t at[DS4_ROWS_MAX_WORLD + 1], an_all[DS4_ROWS_MAX_WORLD + 1], slot[DS4_ROWS_MAX_WORLD];
    bool half, one_pass;
} ds41_rows_ffn_ctx;

typedef struct {
    ds41_prefill_row batch;
    ds4_gpu_tensor *tokens;
    ds4_gpu_tensor *view[7];
} ds41_rows_ffn_swap;

static void ds41_rows_ffn_unswap(ds41_gpu_graph *g, ds41_rows_ffn_swap *s) {
    g->batch = s->batch;
    g->prefill_tokens = s->tokens;
    for (uint32_t i = 0; i < 7; i++) ds4_gpu_tensor_free(s->view[i]);
}

static bool ds41_rows_ffn_swapped(ds41_rows_ffn_ctx *c, uint32_t r, ds41_rows_ffn_swap *s) {
    ds41_gpu_graph *g = c->g;
    ds41_prefill_row *b = &g->batch;
    *s = (ds41_rows_ffn_swap){.batch = *b, .tokens = g->prefill_tokens};
    struct { ds4_gpu_tensor **field; uint32_t width; } f[7] = {
        {&b->norm, DS4_N_EMBD}, {&b->route_logits, DS4_N_EXPERT}, {&b->route_probs, DS4_N_EXPERT},
        {&b->selected, DS4_N_EXPERT_USED}, {&b->route_weights, DS4_N_EXPERT_USED}, {&b->routed, DS4_N_EMBD},
        {&g->prefill_tokens, 1u}};
    for (uint32_t i = 0; i < 7; i++) {
        s->view[i] = ds4_gpu_tensor_view(*f[i].field, (uint64_t)c->at[r] * f[i].width * 4u,
                                         (uint64_t)c->an_all[r] * f[i].width * 4u);
        if (!s->view[i]) { ds41_rows_ffn_unswap(g, s); return false; }
    }
    for (uint32_t i = 0; i < 7; i++) *f[i].field = s->view[i];
    return true;
}

static bool ds41_rows_ffn_runs(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    uint32_t first = 0, count = 0;
    ds4_tp_expert_prefill_range(r, c->g->tp_world, DS4_N_EXPERT, &first, &count);
    return count != 0u;
}

static uint32_t ds41_rows_ffn_rows(void *ctx, uint32_t r) {
    return ((ds41_rows_ffn_ctx *)ctx)->an[r];
}

static uint32_t ds41_rows_ffn_gate_rows(void *ctx, uint32_t p, bool partial) {
    (void)p; (void)partial;
    return ((ds41_rows_ffn_ctx *)ctx)->total;
}

static ds4_gpu_tensor *ds41_rows_ffn_input(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t row = DS4_N_EMBD * sizeof(float), wire = DS4_N_EMBD * sizeof(uint16_t);
    if (!c->half) return ds4_gpu_tensor_view(c->g->batch.norm, (uint64_t)c->at[r] * row, (uint64_t)c->an[r] * row);
    return r == me ? ds4_gpu_tensor_view(c->g->rows_gather_out, 0, (uint64_t)c->an[me] * wire) :
        ds4_gpu_tensor_view(c->g->rows_gather_in, (uint64_t)(c->at[r] - c->an[me]) * wire, (uint64_t)c->an[r] * wire);
}

static bool ds41_rows_ffn_input_ready(void *ctx) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    return !c->half || !c->an[me] ||
        ds4_gpu_tensor_copy_f32_high_half(c->g->rows_gather_out, 0, c->g->batch.norm, 0,
                                          (uint64_t)c->an[me] * DS4_N_EMBD);
}

static bool ds41_rows_ffn_input_arrived(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    return !c->half ||
        ds4_gpu_tensor_copy_high_half_f32(c->g->batch.norm, (uint64_t)c->at[r] * DS4_N_EMBD * sizeof(float),
                                          c->g->rows_gather_in,
                                          (uint64_t)(c->at[r] - c->an[me]) * DS4_N_EMBD * sizeof(uint16_t),
                                          (uint64_t)c->an[r] * DS4_N_EMBD);
}

static bool ds41_rows_ffn_route(ds41_rows_ffn_ctx *c, uint32_t r) {
    ds41_rows_ffn_swap s;
    if (!ds41_rows_ffn_swapped(c, r, &s)) return false;
    const bool ok = ds41_router_batch(c->g, c->m, c->l, c->an_all[r]) &&
        ds41_route_batch(c->g, c->m, c->l, c->an_all[r]);
    ds41_rows_ffn_unswap(c->g, &s);
    return ok;
}

static bool ds41_rows_ffn_own_early(void *ctx) {
    ds41_rows_ffn_ctx *c = ctx;
    ds41_prefill_row *b = &c->g->batch;
    const uint32_t n = c->an[c->g->tp_rank];
    return !n ||
        ((c->one_pass || ds41_rows_ffn_route(c, c->g->tp_rank)) &&
         ds41_shared_gate_up_batch(b, c->m, c->l, n) &&
         DS41_ROWS_ROUNDED(ds4_gpu_swiglu_tensor(b->shared_mid, b->shared_gate, b->shared_up,
             n * DS4_N_FF_EXP, DS4_SWIGLU_CLAMP_EXP, 1.0f), b->shared_mid, (uint64_t)DS4_N_FF_EXP * n) &&
         ds41_matmul_batch(b->shared, c->m, c->l->ffn_down_shexp, b->shared_mid, n, true));
}

static bool ds41_rows_ffn_experts(void *ctx, uint32_t r) {
    ds41_rows_ffn_ctx *c = ctx;
    const ds4_layer_weights *l = c->l;
    if (!c->an_all[r]) return true;
    if ((c->one_pass || r != c->g->tp_rank) && !ds41_rows_ffn_route(c, r)) return false;
    const uint64_t gate_row = routed_expert_row_bytes(l->ffn_gate_exps);
    const uint64_t down_row = routed_expert_row_bytes(l->ffn_down_exps);
    ds41_rows_ffn_swap s;
    if (!ds41_rows_ffn_swapped(c, r, &s)) return false;
    const ds41_prefill_row *b = &c->g->batch;
    bool mid_f16 = false;
    const bool ok = ds4_gpu_routed_moe_batch_tensor(b->routed, b->gate, b->up, b->mid, b->experts,
            c->m->map, c->m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, b->norm,
            c->il, c->an_all[r], &mid_f16, true);
    ds41_rows_ffn_unswap(c->g, &s);
    return ok;
}

static ds4_gpu_tensor *ds41_rows_ffn_partial_out(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint64_t row = DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_view(c->g->batch.routed, (uint64_t)c->at[r] * row, (uint64_t)c->an[r] * row);
}

static ds4_gpu_tensor *ds41_rows_ffn_partial_in(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t row = DS4_N_EMBD * sizeof(float);
    return ds4_gpu_tensor_view(c->g->rows_partial_in, (uint64_t)c->slot[r] * c->an[me] * row, (uint64_t)c->an[me] * row);
}

static bool ds41_rows_ffn_wire_ready(void *ctx, uint32_t p) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    ds4_gpu_tensor *rows = ds4_gpu_tensor_view(c->g->batch.routed, (uint64_t)c->at[p] * DS4_N_EMBD * sizeof(float),
                                               (uint64_t)c->an[p] * DS4_N_EMBD * sizeof(float));
    const bool ok = rows && ds4_gpu_core_quantize(rows, DS4_N_EMBD, c->an[p], DS4_GPU_ACT_BF16) &&
        ds4_gpu_tensor_copy_f32_high_half(c->g->rows_wire_out,
            (uint64_t)(c->at[p] - c->an[me]) * DS4_N_EMBD * sizeof(uint16_t), c->g->batch.routed,
            (uint64_t)c->at[p] * DS4_N_EMBD * sizeof(float), (uint64_t)c->an[p] * DS4_N_EMBD);
    ds4_gpu_tensor_free(rows);
    return ok;
}

static ds4_gpu_tensor *ds41_rows_ffn_wire_out(void *ctx, uint32_t p) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t wire = DS4_N_EMBD * sizeof(uint16_t);
    return ds4_gpu_tensor_view(c->g->rows_wire_out, (uint64_t)(c->at[p] - c->an[me]) * wire, (uint64_t)c->an[p] * wire);
}

static ds4_gpu_tensor *ds41_rows_ffn_wire_in(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t wire = DS4_N_EMBD * sizeof(uint16_t);
    return ds4_gpu_tensor_view(c->g->rows_wire_in, (uint64_t)c->slot[r] * c->an[me] * wire, (uint64_t)c->an[me] * wire);
}

static bool ds41_rows_ffn_wire_arrived(void *ctx, uint32_t r) {
    const ds41_rows_ffn_ctx *c = ctx;
    const uint32_t me = c->g->tp_rank;
    const uint64_t at = (uint64_t)c->slot[r] * c->an[me] * DS4_N_EMBD;
    return ds4_gpu_tensor_copy_high_half_f32(c->g->rows_partial_in, at * sizeof(float), c->g->rows_wire_in,
                                             at * sizeof(uint16_t), (uint64_t)c->an[me] * DS4_N_EMBD) != 0;
}

static bool ds41_rows_ffn(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                          const uint32_t *an) {
    const uint32_t me = g->tp_rank, W = g->tp_world;
    ds41_rows_ffn_ctx c = {.g = g, .m = m, .l = l, .il = il, .an = an, .half = !ds41_rows_f32_gather(),
                           .one_pass = !ds41_rows_split_experts()};
    c.total = an[me];
    for (uint32_t p = 0, slots = 0; p < W; p++) {
        c.an_all[p] = an[p];
        if (p == me) continue;
        c.at[p] = c.total;
        c.total += an[p];
        if (an[me] || an[p]) c.slot[p] = slots++;
    }
    c.an_all[W] = c.total;
    if (!c.total) return true;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 TP prefill by rank gathers the experts' input rows %s\n",
                c.half ? "as their bf16 high halves (the rows are bf16-rounded, so the copy is exact)" : "as f32");
    }
    const ds4_rows_ffn_ops o = {
        .ctx = &c, .world = W, .me = me, .order = DS4_ROWS_FFN_PEERS_FIRST, .one_pass = c.one_pass,
        .input_row_bytes = c.half ? DS4_N_EMBD * sizeof(uint16_t) : DS4_N_EMBD * sizeof(float),
        .partial_row_bytes = ds41_rows_bf16_partials() ? DS4_N_EMBD * sizeof(uint16_t) : DS4_N_EMBD * sizeof(float),
        .tail_min_rows = ds41_rows_split_suffix() ? DS41_ROWS_MIN : ds41_rows_needed(20) + 1024u,
        .runs_experts = ds41_rows_ffn_runs, .rows_of = ds41_rows_ffn_rows, .gate_rows = ds41_rows_ffn_gate_rows,
        .input_view = ds41_rows_ffn_input, .input_ready = ds41_rows_ffn_input_ready,
        .own_early = ds41_rows_ffn_own_early, .input_arrived = ds41_rows_ffn_input_arrived,
        .experts = ds41_rows_ffn_experts,
        .partial_out = ds41_rows_bf16_partials() ? ds41_rows_ffn_wire_out : ds41_rows_ffn_partial_out,
        .partial_in = ds41_rows_bf16_partials() ? ds41_rows_ffn_wire_in : ds41_rows_ffn_partial_in,
        .partial_ready = ds41_rows_bf16_partials() ? ds41_rows_ffn_wire_ready : NULL,
        .partial_arrived = ds41_rows_bf16_partials() ? ds41_rows_ffn_wire_arrived : NULL,
        .partial_sum = ds41_rows_bf16_partials() ? ds41_rows_ffn_partial_in : NULL,
    };
    uint64_t part_seq[DS4_ROWS_MAX_WORLD] = {0};
    if (!ds4_rows_ffn(il, &o, part_seq)) return false;
    ds4_gpu_tensor *own = an[me] ? ds4_gpu_tensor_view(g->batch.routed, 0, (uint64_t)an[me] * DS4_N_EMBD * sizeof(float)) : NULL;
    const bool ok = (!an[me] || own) && ds4_rows_ffn_sum(&o, own, an[me] * DS4_N_EMBD, part_seq);
    ds4_gpu_tensor_free(own);
    return ok;
}

static bool ds41_rows_views(ds41_gpu_graph *g, const ds41_prefill_row *whole, ds41_prefill_row *whole_view,
                            uint32_t base) {
#define DS41_ROWS_FREE(name, width) if (g->batch.name != whole->name) ds4_gpu_tensor_free(g->batch.name);
    DS41_PREFILL_ROWS(DS41_ROWS_FREE)
#undef DS41_ROWS_FREE
    g->batch = *whole;
    g->rows_view = whole_view;
    if (!base) return true;
    bool ok = true;
#define DS41_ROWS_AT(name, width) \
    if (ok) ok = (g->batch.name = ds4_gpu_tensor_view(whole->name, (uint64_t)base * (width) * 4u, \
        (uint64_t)(g->prefill_cap - base) * (width) * 4u)) != NULL;
    DS41_PREFILL_ROWS(DS41_ROWS_AT)
#undef DS41_ROWS_AT
    g->rows_view = whole_view + base;
    return ok;
}

static bool ds41_rows_warm(ds41_gpu_graph *g, const ds41_prefill_row *whole, const ds4_model *m,
                           const ds4_layer_weights *l, uint32_t il, uint32_t row0, uint32_t pos, uint32_t n) {
    ds4_gpu_tensor *res = ds4_gpu_tensor_view(whole->residual, (uint64_t)row0 * DS4_N_HC * DS4_N_EMBD * 4u,
                                              (uint64_t)n * DS4_N_HC * DS4_N_EMBD * 4u);
    ds4_gpu_tensor *split = ds4_gpu_tensor_view(whole->ffn_split, (uint64_t)row0 * 24u * 4u, (uint64_t)n * 24u * 4u);
    ds4_gpu_tensor *x = ds4_gpu_tensor_view(whole->x, (uint64_t)row0 * DS4_N_EMBD * 4u, (uint64_t)n * DS4_N_EMBD * 4u);
    ds4_gpu_tensor *norm = ds4_gpu_tensor_view(whole->norm, (uint64_t)row0 * DS4_N_EMBD * 4u, (uint64_t)n * DS4_N_EMBD * 4u);
    ds4_gpu_tensor *kv = ds4_gpu_tensor_view(whole->kv, (uint64_t)row0 * DS4_N_HEAD_DIM * 4u, (uint64_t)n * DS4_N_HEAD_DIM * 4u);
    const bool ok = res && split && x && norm && kv &&
        DS41_ROWS_ROUNDED(ds4_gpu_hc_weighted_sum_split_tensor(x, res, split, DS4_N_EMBD, DS4_N_HC),
                          x, (uint64_t)DS4_N_EMBD * n) &&
        ds41_norm_batch(norm, x, m, l->attn_norm, n) &&
        ds41_matmul_batch(kv, m, l->attn_kv, norm, n, true) &&
        ds41_norm_batch(kv, kv, m, l->attn_kv_a_norm, n) &&
        ds4_gpu_dsv41_rope(kv, DS4_N_HEAD_DIM, 1, n, pos, true, false) &&
        ds4_gpu_core_quantize(kv, DS4_N_HEAD_DIM, n, DS4_GPU_ACT_FP8_E8M0) &&
        ds41_window_store(g->window[il], kv, pos, n);
    ds4_gpu_tensor_free(res); ds4_gpu_tensor_free(split); ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(norm); ds4_gpu_tensor_free(kv);
    return ok;
}

static bool ds41_rows_publish_all(ds41_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                                  uint32_t il, uint32_t count) {
    ds41_prefill_row v = g->batch;
    bool ok = true;
#define DS41_ROWS_V(name, width) \
    if (ok) ok = (v.name = ds4_gpu_tensor_view(g->batch.name, 0, (uint64_t)count * (width) * 4u)) != NULL;
    DS41_ROWS_V(residual, DS4_N_HC * DS4_N_EMBD) DS41_ROWS_V(ffn_split, 24) DS41_ROWS_V(x, DS4_N_EMBD)
    DS41_ROWS_V(norm, DS4_N_EMBD) DS41_ROWS_V(latent, DS4_N_HEAD_DIM) DS41_ROWS_V(index_k, DS4_N_INDEXER_HEAD_DIM)
    DS41_ROWS_V(pool_kv, DS4_N_HEAD_DIM) DS41_ROWS_V(pool_score, DS4_N_HEAD_DIM)
#undef DS41_ROWS_V
    ok = ok &&
        DS41_ROWS_ROUNDED(ds4_gpu_hc_weighted_sum_split_tensor(v.x, v.residual, v.ffn_split, DS4_N_EMBD, DS4_N_HC),
                          v.x, (uint64_t)DS4_N_EMBD * count) &&
        ds41_norm_batch(v.norm, v.x, m, l->attn_norm, count) &&
        ds41_attention_publish_batch(g, &v, m, l, il, g->rows_start + g->rows_row0[g->tp_rank], count);
#define DS41_ROWS_VFREE(name) if (v.name != g->batch.name) ds4_gpu_tensor_free(v.name);
    DS41_ROWS_VFREE(residual) DS41_ROWS_VFREE(ffn_split) DS41_ROWS_VFREE(x) DS41_ROWS_VFREE(norm)
    DS41_ROWS_VFREE(latent) DS41_ROWS_VFREE(index_k) DS41_ROWS_VFREE(pool_kv) DS41_ROWS_VFREE(pool_score)
#undef DS41_ROWS_VFREE
    return ok;
}

static bool ds41_rows_end_copy(ds41_gpu_graph *g, bool pack) {
    uint64_t off = 0;
    bool ok = true;
#define DS41_END(t, bytes) do { \
        if (ok) ok = pack ? ds4_gpu_tensor_copy(g->rows_end, off, (t), 0, (bytes)) != 0 : \
                            ds4_gpu_tensor_copy((t), 0, g->rows_end, off, (bytes)) != 0; \
        off += (bytes); \
    } while (0)
    DS41_END(g->residual, (uint64_t)DS4_N_HC * DS4_N_EMBD * 4u);
    DS41_END(g->pre, (uint64_t)DS4_N_HC * 4u);
    for (uint32_t i = 0; i < 3; i++) {
        DS41_END(g->previous_kv[i], 512u * 4u);
        DS41_END(g->previous_score[i], 512u * 4u);
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) DS41_END(g->window[il], 128u * 512u * 4u);
#undef DS41_END
    return ok;
}

static const char *ds41_rows_refusal(const ds41_gpu_graph *g, uint32_t T, bool resume_encoder) {
    if (g->tp_world < 2u || g->tp_world > DS4_ROWS_MAX_WORLD) return "a world of one or of more than eight";
    if (g->layer_start || g->layer_end + 1u != DS4_N_LAYER) return "a slice of the layers";
    if (g->streaming) return "SSD streaming";
    if (g->image_count) return "images in the prompt";
    if (g->imatrix) return "the imatrix collector";
    if (!ds41_tp_batch_enabled(g)) return "the batch prefill switched off";
    if (!g->valid && !resume_encoder) return "no valid session";
    if (T > g->prefill_cap) return "more rows than one chunk holds";
    if (T > g->ctx - g->pos) return "rows past the context";
    if (getenv("DS4_METAL_DISABLE_V41_BATCH_ATTN") || getenv("DS4_METAL_DISABLE_V41_BATCH_MOE") ||
        getenv("DS4_METAL_DISABLE_V41_BATCH_CORE") || getenv("DS4_METAL_DISABLE_V41_BATCH_HC") ||
        getenv("DS4_METAL_DISABLE_V41_BATCH_COMPRESS") || getenv("DS4_METAL_DISABLE_V41_BATCH_INDEX") ||
        getenv("DS4_METAL_DISABLE_V41_BATCH_PUBLISH") || getenv("DS4_METAL_DISABLE_V41_BATCH_ENGRAM"))
        return "a batch path switched off";
    return NULL;
}

static bool ds41_rows_cut(ds41_gpu_graph *g, uint32_t T, const ds4_rows_plan *plan, const char **why) {
    const uint32_t W = g->tp_world;
    const bool split = ds41_rows_split_suffix();
    uint32_t tail = split ? 0u : UINT32_MAX;
    if (!ds4_rows_table_tail(W, T, DS41_ROWS_ALIGN, DS41_ROWS_MIN, plan, &tail, g->rows_row0, g->rows_n)) {
        *why = "a rank under 128 rows";
        return false;
    }
    for (uint32_t r = 0; r < W; r++) {
        if (!g->rows_row0[r] || !((g->pos + g->rows_row0[r]) & 1u)) continue;
        for (uint32_t q = 0; q < W; q++)
            if (g->rows_row0[q] + g->rows_n[q] == g->rows_row0[r]) g->rows_n[q]++;
        g->rows_row0[r]++;
        g->rows_n[r]--;
    }
    for (uint32_t r = 0; r < W; r++)
        if (g->rows_n[r] < DS41_ROWS_MIN) { *why = "a rank under 128 rows"; return false; }
    if (!split && g->rows_n[tail] < ds41_rows_needed(20) + 1024u) {
        *why = "the tail rank's rows do not hold the decoder suffix";
        return false;
    }
    g->rows_tail = tail;
    return true;
}

static bool ds41_rows_table(ds41_gpu_graph *g, uint32_t T, const ds4_rows_plan *plan, const char **why) {
    if (!ds41_rows_cut(g, T, NULL, why)) return false;
    const char *planned_why = NULL;
    if (!plan || ds41_rows_cut(g, T, plan, &planned_why)) return true;
    ds4_rows_follow_cut_by_launch(g->tp_world, T, plan, planned_why);
    return ds41_rows_cut(g, T, NULL, why);
}

static int ds41_graph_prefill_sweep_rows_io(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                            const int *tokens, uint32_t T,
                                            ds4_session_progress_fn progress, void *progress_ud,
                                            int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                                            bool encoder_only, bool resume_encoder) {
    static unsigned said_no, said_by_rank;
    const char *why = ds41_rows_refusal(g, T, resume_encoder);
    if (!why) (void)ds41_rows_table(g, T, ds4_rows_follow_plan(false), &why);
    if (why) {
        if (said_no++ < 4u) fprintf(stderr, "ds4: V4.1 TP prefill of %u rows not by rank: %s\n", T, why);
        return -1;
    }
    if (!ds41_rows_alloc(g)) return 0;
    const int *const carry_tokens = g->engram_next;
    const uint32_t carry_count = g->engram_next_count;
    g->engram_next = NULL;
    g->engram_next_count = 0;
    const uint32_t W = g->tp_world, me = g->tp_rank, R0 = g->rows_row0[me], Rn = g->rows_n[me];
    if (said_by_rank++ < 8u) {
        fprintf(stderr, "ds4: V4.1 TP prefill of %u rows at position %u by rank:", T, g->pos);
        for (uint32_t r = 0; r < W; r++)
            fprintf(stderr, " rank %u rows %u..%u", r, g->rows_row0[r], g->rows_row0[r] + g->rows_n[r]);
        const uint32_t first = ds41_rows_first(g, 20u);
        uint32_t from = g->rows_tail;
        for (uint32_t r = 0; r < W; r++)
            if (g->rows_row0[r] <= first && first < g->rows_row0[r] + g->rows_n[r]) from = r;
        if (from == g->rows_tail) fprintf(stderr, "; layers 20-39 on rank %u\n", g->rows_tail);
        else fprintf(stderr, "; layers 20-39 start in rank %u's rows and end in rank %u's\n", from, g->rows_tail);
    }
    uint32_t (*ids)[2][DS4_ENGRAM_COLS] = g->prefill_ids;
    ds4_engram_history next_history = g->history;
    if (!ds41_hash_tokens(g, &next_history, tokens, T, &ids[0][0][0])) return 0;
    int32_t *gathered = malloc((size_t)T * sizeof(int32_t));
    if (!gathered) return 0;
    const uint32_t carried_row0 = g->engram_carry_row0;
    const bool engram_carried = g->engram_read.ahead.active && g->engram_carry_pos == g->pos &&
        g->engram_carry_total == T && carried_row0 <= R0 && R0 + Rn <= carried_row0 + g->engram_carry_count &&
        g->engram_read.table == &g->table[0] && !g->engram_read.dedup &&
        !memcmp(g->prefill_ids_next, ids, (size_t)T * sizeof(*ids));
    g->engram_carry_count = 0;
    g->engram_carry_total = 0;
    g->engram_carry_row0 = 0;
    if (!engram_carried) (void)ds4_rows_ahead_join(&g->engram_read.ahead, true);
    const bool engram_ahead = engram_carried || (!getenv("DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH") &&
        ds41_engram_prefetch_start(&g->engram_read, g, 0, ids + R0, Rn, Rn, false));
    const bool engram_carry = engram_ahead && carry_tokens && carry_count > 1u &&
        carry_count <= (g->carry_cap ? g->carry_cap : g->prefill_cap) &&
        !getenv("DS4_METAL_DISABLE_V41_ENGRAM_CARRY");
    const uint32_t initial_start = g->pos;
    const bool stage_profile = getenv("DS4_METAL_V41_STAGE_PROFILE") != NULL;
    g->valid = false;
    g->rows_start = initial_start;
    g->rows_trail->n = 0;
    const uint32_t head0 = g->tp_head0, heads = g->tp_heads;
    g->tp_head0 = 0;
    g->tp_heads = DS4_N_HEAD;
    const ds41_prefill_row whole = g->batch;
    g->rows_kv = whole.kv;
    g->rows_raw_seq = 0;
    ds41_prefill_row *const whole_view = g->rows_view;
    uint32_t base = 0;
    bool ok = true;
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        if (cancel && cancel(cancel_ud)) { ok = false; break; }
        const ds4_layer_weights *l = &w->layer[il];
        uint32_t a0[DS4_ROWS_MAX_WORLD] = {0}, an[DS4_ROWS_MAX_WORLD] = {0};
        for (uint32_t r = 0; r < W; r++) an[r] = ds41_rows_active(g, il, r, &a0[r]);
        g->rows_cache_now = il < 20u && ds41_kv_source(il);
        g->rows_publish_done = il == 20u;
        const uint32_t want = an[me] ? a0[me] - R0 : 0u;
        if (want != base || il == 0) {
            ok = ds41_rows_views(g, &whole, whole_view, want);
            base = want;
        }
        uint32_t k = 0;
        for (uint32_t t = 0; t < an[me]; t++) gathered[k++] = tokens[a0[me] + t];
        for (uint32_t p = 0; p < W; p++)
            if (p != me) for (uint32_t t = 0; t < an[p]; t++) gathered[k++] = tokens[a0[p] + t];
        if (ok && k) ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, gathered, (uint64_t)k * sizeof(int32_t)) != 0;
        if (ok && il == 0) {
            void *selection = ds4_gpu_tensor_contents(g->batch.selected_comp);
            ok = selection != NULL;
            if (ok) memset(selection, 0xff, (size_t)Rn * DS4_N_INDEXER_TOP_K * sizeof(int32_t));
        }
        if (ok && engram_ahead && il == 2u)
            ok = ds41_prefill_settle(true) &&
                ds41_engram_prefetch_start(&g->engram_read, g, 1, ids + R0, Rn, Rn, false);
        if (ok && engram_carry && il > 2u && ds41_engram_layer(il - 1u)) {
            ok = ds41_prefill_settle(true) && ds4_rows_ahead_join(&g->engram_read.ahead, false);
            if (ok) {
                ds41_gpu_graph next = *g;
                next.pos = initial_start + T;
                const char *next_why = ds41_rows_refusal(&next, carry_count, true);
                uint32_t next_row0 = 0, next_rows = carry_count;
                if (!next_why && ds41_rows_table(&next, carry_count, ds4_rows_follow_plan(true), &next_why)) {
                    next_row0 = next.rows_row0[me];
                    next_rows = next.rows_n[me];
                }
                const bool started = ds41_engram_carry_start(g, carry_tokens, carry_count, initial_start + T,
                                                             next_row0, next_rows, &next_history, false);
                static unsigned said_carry;
                if (said_carry++ < 16u)
                    fprintf(stderr, "ds4: V4.1 TP prefill by rank at %u: the next chunk's rows %u..%u of %u %s "
                                    "from layer %u%s%s\n",
                            initial_start, next_row0, next_row0 + next_rows, carry_count,
                            started ? "are read" : "could not be read ahead", il,
                            next_why ? ", all of them: it will not run by rank: " : "", next_why ? next_why : "");
            }
        }
        if (ok && an[me] && ds41_engram_layer(il)) {
            const uint32_t e = il == 1 ? 0u : 1u;
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            ok = engram_ahead ? ds4_rows_ahead_join(&g->engram_read.ahead, false) :
                ds4_engram_read_batch(&g->table[e], ids[a0[me]][e], an[me], 2u * DS4_ENGRAM_COLS,
                                      ds4_gpu_tensor_contents(g->batch.engram_rows));
            clock_gettime(CLOCK_MONOTONIC, &t1);
            static unsigned said_engram;
            if (said_engram++ < 32u)
                fprintf(stderr, "ds4: V4.1 TP prefill by rank at %u: table %u's %u Engram rows %s, %.1f ms waited at layer %u\n",
                        initial_start, e, an[me], engram_carried && e == 0u ? "carried from the chunk before" :
                        engram_ahead ? "read ahead in this chunk" : "read at the layer",
                        (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6, il);
        }
        struct { double before, project, raw_gate, attention, after, ffn, sum; } spent = {0};
        double stage_start = stage_profile ? now_sec() : 0;
        if (ok) ok = ds4_gpu_begin_commands() != 0;
        if (ok && engram_ahead && an[me] && ds41_engram_layer(il))
            ok = ds4_gpu_tensor_copy(g->batch.engram_rows, 0, g->engram_prefetch,
                                     (uint64_t)(engram_carried && il == 1u ? a0[me] - carried_row0 : 0u) *
                                         DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float),
                                     (uint64_t)an[me] * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float)) != 0;
        g->pos = initial_start + (an[me] ? a0[me] : R0);
        if (ok && il == 0) ok = ds41_embed_rows(g, m, w, tokens + R0, g->pos, Rn, false);
        if (ok && il == 20u) {
            ok = ds41_rows_views(g, &whole, whole_view, 0);
            if (ok) ok = ds41_rows_publish_all(g, m, l, il, Rn);
            DS41_STAGE_CUT(spent.before += stage_ms);
            if (ok) ok = ds41_rows_cache(g, il);
            DS41_STAGE_CUT(spent.raw_gate += stage_ms);
            if (ok && want) ok = ds41_rows_views(g, &whole, whole_view, want);
        }
        if (encoder_only && il == 20u) {
            if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            if (ds4_gpu_tp_failed()) ok = false;
            break;
        }
        uint32_t w0 = 0;
        const uint32_t wn = ds41_rows_warm_rows(g, il, me, &w0);
        if (ok && wn) ok = ds41_rows_warm(g, &whole, m, l, il, w0 - R0, initial_start + w0, wn);
        if (ok && !an[me]) {
            DS41_STAGE_CUT(spent.before += stage_ms);
            ok = ok && ds41_rows_raw(g, il);
            DS41_STAGE_CUT(spent.raw_gate += stage_ms);
        }
        ds41_prefill_row active = {0};
        const uint32_t count = an[me];
        if (ok && count) {
#define DS41_ROWS_ACTIVE(name, width) \
            if (ok) ok = (active.name = ds4_gpu_tensor_view(g->batch.name, 0, \
                (uint64_t)count * (width) * sizeof(float))) != NULL;
            DS41_PREFILL_ROWS(DS41_ROWS_ACTIVE)
#undef DS41_ROWS_ACTIVE
            ok = ok && ds41_before_attention_batch(g, &active, m, l, il, count, count, NULL, 0);
            DS41_STAGE_CUT(spent.before += stage_ms);
            ok = ok && ds41_attention_project_rows(g, m, l, il, count);
            DS41_STAGE_CUT(spent.project += stage_ms);
            if (stage_profile) {
                ok = ok && ds41_rows_raw_wait(g, il);
                DS41_STAGE_CUT(spent.raw_gate += stage_ms);
                if (g->rows_cache_now) {
                    ok = ok && ds41_attention_publish_batch(g, &g->batch, m, l, il, g->pos, count);
                    DS41_STAGE_CUT(spent.attention += stage_ms);
                    ok = ok && ds41_rows_cache(g, il);
                    DS41_STAGE_CUT(spent.raw_gate += stage_ms);
                    g->rows_publish_done = true;
                    g->rows_cache_now = false;
                }
            }
            ok = ok && ds41_attention_batch(g, m, l, il, count);
            if (ok && me == g->rows_tail && (il == 28u || il == 32u || il == 36u)) {
                const uint32_t slot = (il - 28u) / 4u;
                const uint64_t sel_bytes = (uint64_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t);
                ok = ds4_gpu_tensor_copy(g->rows_end, ds41_rows_end_sel_offset() + (uint64_t)slot * sel_bytes,
                                         g->rows_view[count - 1u].selected_comp, 0, sel_bytes) != 0;
            }
            DS41_STAGE_CUT(spent.attention += stage_ms);
            if (ok && l->attn_output_b->type == DS4_TENSOR_Q8_0) {
                ok = DS41_ROWS_ROUNDED(ds4_gpu_dsv41_attention_output_batch(g->batch.block, g->batch.low,
                    m->map, m->size, l->attn_output_a->abs_offset, l->attn_output_b->abs_offset,
                    g->batch.heads, count), g->batch.block, (uint64_t)DS4_N_EMBD * count);
            } else if (ok) {
                ds41_gpu_graph row = *g;
                for (uint32_t t = 0; ok && t < count; t++) {
                    row.heads = g->rows_view[t].heads;
                    row.low = g->rows_view[t].low;
                    ok = ds41_attention_low(&row, m, l);
                }
                if (ok) ok = ds41_matmul_batch(g->batch.block, m, l->attn_output_b, g->batch.low, count, true);
            }
            ok = ok && ds41_steer(g, g->batch.block, il, count, true) &&
                ds41_after_attention_batch(&active, m, l, count);
            DS41_STAGE_CUT(spent.after += stage_ms);
        }
        if (ok) ok = ds41_rows_ffn(g, m, l, il, an);
        DS41_STAGE_CUT(spent.ffn += stage_ms);
        if (ok && count) {
            ok = DS41_ROWS_ROUNDED(ds4_gpu_add_tensor(active.block, active.routed, active.shared,
                    count * DS4_N_EMBD), active.block, (uint64_t)DS4_N_EMBD * count) &&
                ds41_steer(g, active.block, il, count, false) &&
                DS41_ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(active.residual, active.block,
                    active.after_attn, active.ffn_split, DS4_N_EMBD, DS4_N_HC),
                    active.residual, (uint64_t)DS4_N_EMBD * DS4_N_HC * count);
            if (ok) ds41_rows_stores_tell(il, count);
            DS41_STAGE_CUT(spent.sum += stage_ms);
        }
        if (ok && stage_profile)
            fprintf(stderr, "ds4: V4.1 rows stage rank=%u layer=%u pos=%u rows=%u of %u before=%.3f project=%.3f "
                            "raw_gate=%.3f attention=%.3f after=%.3f ffn=%.3f sum=%.3f ms\n",
                    me, il, initial_start, count, T, spent.before, spent.project, spent.raw_gate, spent.attention,
                    spent.after, spent.ffn, spent.sum);
#define DS41_ROWS_ACTIVE_FREE(name, width) ds4_gpu_tensor_free(active.name);
        DS41_PREFILL_ROWS(DS41_ROWS_ACTIVE_FREE)
#undef DS41_ROWS_ACTIVE_FREE
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        if (ds4_gpu_tp_failed()) ok = false;
        if (ok && count) ok = ds41_hash_stream(g->batch.residual, count, il, g->pos);
        if (!ok) fprintf(stderr, "ds4: V4.1 TP prefill by rank failed at layer %u\n", il);
        if (ok && progress)
            progress(progress_ud, "prefill_display", (int)(initial_start + (T * (il + 1u)) / DS4_N_LAYER), total);
    }
    if (!ok) (void)ds4_rows_ahead_join(&g->engram_read.ahead, true);
    g->rows_cache_now = g->rows_publish_done = g->rows_kv_done = false;
    g->rows_raw_seq = 0;
    g->rows_kv = NULL;
    if (!ds41_rows_views(g, &whole, whole_view, 0)) ok = false;
    if (ok) ok = ds4_gpu_begin_commands() != 0;
    if (ok && me == g->rows_tail && !encoder_only)
        ok = ds4_gpu_tensor_copy(g->residual, 0, whole_view[Rn - 1u].residual, 0,
                                 (uint64_t)DS4_N_HC * DS4_N_EMBD * 4u) &&
             ds4_gpu_tensor_copy(g->pre, 0, whole_view[Rn - 1u].ffn_split, 0, DS4_N_HC * 4u);
    for (uint32_t i = 0; ok && i < g->rows_trail->n; i++)
        ok = ds4_gpu_tp_big_gate_wait_seq(g->rows_trail->item[i].seq) &&
             ds41_rows_cache_unpack(g, g->rows_trail->item[i].il, g->rows_trail->item[i].peer);
    if (ok && me == g->rows_tail) {
        ok = ds41_rows_end_copy(g, true);
        for (uint32_t p = 0; ok && p < W; p++)
            if (p != me) ok = ds4_rows_peer_gate(DS4_N_LAYER - 1u, p, 1u, g->rows_end, ds41_rows_end_bytes(),
                                                 NULL, 0) != 0;
    } else if (ok) {
        const uint64_t seq = ds4_rows_peer_gate(DS4_N_LAYER - 1u, g->rows_tail, 1u, NULL, 0,
                                                g->rows_end, ds41_rows_end_bytes());
        ok = seq && ds4_gpu_tp_big_gate_wait_seq(seq) && ds41_rows_end_copy(g, false);
        if (ok && g->dfly && !encoder_only) {
            const uint32_t last_pos = initial_start + T - 1u;
            const uint32_t last_top = last_pos + 1u < DS4_N_INDEXER_TOP_K ? last_pos + 1u : DS4_N_INDEXER_TOP_K;
            const uint64_t sel_bytes = (uint64_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t);
            for (uint32_t k = 0; ok && k < DS41_DFLY_LAYERS; k++) {
                ok = ds4_gpu_tensor_copy(g->dfly->sel[k], 0, g->rows_end,
                                         ds41_rows_end_sel_offset() + (uint64_t)k * sel_bytes,
                                         (uint64_t)last_top * sizeof(int32_t)) != 0;
                g->dfly->sel_pos0[k] = last_pos;
                g->dfly->sel_rows[k] = 1u;
                g->dfly->sel_top[k] = last_top;
            }
        }
    }
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    if (ds4_gpu_tp_failed()) ok = false;
    g->rows_trail->n = 0;
    g->tp_head0 = head0;
    g->tp_heads = heads;
    free(gathered);
    g->pos = initial_start;
    if (ok) { g->pos += T; g->history = next_history; g->valid = !encoder_only; }
    return ok ? 1 : 0;
}

static bool ds41_tp_agree_pass_cap(ds41_gpu_graph *g, uint32_t *rows) {
    if (g->tp_world <= 1u || !ds4_rows_follow_on())
        return ds41_tp_agree_rows(g, rows, &ds41_agreed_prefill, &ds41_agreed_prefill_valid);
    const bool split = ds41_rows_split_suffix();
    const ds4_rows_follow_family family = {
        .world = g->tp_world, .rank = g->tp_rank, .n_expert = DS4_N_EXPERT,
        .tail_rank = split ? 0u : UINT32_MAX,
        .rank_floor_rows = DS41_ROWS_MIN + DS41_ROWS_ALIGN,
        .tail_floor_rows = (split ? DS41_ROWS_MIN : ds41_rows_needed(20) + 1024u) + DS41_ROWS_ALIGN,
    };
    if (!ds4_rows_follow_chunk(&family, rows)) return false;
    ds41_agreed_prefill = *rows;
    ds41_agreed_prefill_valid = true;
    return true;
}

static void ds41_prefill_shape_for(const ds41_gpu_graph *g, uint32_t total_count, uint32_t first_layer,
                                   ds41_prefill_shape *shape) {
    static int suffix_all_off = -1;
    if (suffix_all_off < 0) suffix_all_off = getenv("DS4_METAL_DISABLE_V41_SUFFIX_ALL") != NULL;
    const uint32_t encoder_chunk = ds41_encoder_chunk_cap(g, total_count);
    const uint32_t carry_cap = g->carry_cap;
    const bool suffix_all = !suffix_all_off && !ds41_short_sweep_off() && !g->quality &&
        !g->streaming && !g->image_count && total_count >= 512u && total_count < 8192u &&
        total_count <= carry_cap && g->layer_end + 1u == DS4_N_LAYER && g->layer_start <= 20u;
    const bool wide = total_count > encoder_chunk || suffix_all;
    *shape = (ds41_prefill_shape){ .layer_from = first_layer,
        .layer_to = g->layer_end < 19u ? g->layer_end : 19u,
        .carry_base = 0u, .encoder_chunk = encoder_chunk,
        .wide = wide ? 1 : 0, .suffix_all = suffix_all ? 1 : 0, .partial = true, .decoder_only = false };
}

static bool ds41_graph_prefill_piece_io(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              uint32_t first_layer, const ds41_prefill_shape *shape,
                              const float *input, float *output) {
    return ds41_graph_prefill_sweep_heads_io(g, m, w, tokens, total_count, progress, progress_ud,
                                             total, cancel, cancel_ud, false, false, first_layer, shape,
                                             input, output);
}

static bool ds41_graph_carry_rows_in(ds41_gpu_graph *g, const int *tokens, uint32_t count,
                                     const ds41_prefill_shape *shape, const float *input) {
    g->engram_next = NULL;
    g->engram_next_count = 0;
    const uint32_t chunk = shape->encoder_chunk ? shape->encoder_chunk : ds41_encoder_chunk_cap(g, count);
    ds4_engram_history next_history = g->history;
    if (!input || !count || !chunk || count > g->prefill_cap || g->pos > g->ctx || count > g->ctx - g->pos ||
        shape->carry_base > g->carry_cap || count > g->carry_cap - shape->carry_base ||
        !ds41_hash_tokens(g, &next_history, tokens, count, &g->prefill_ids[0][0][0]))
        return false;
    bool ok = true;
    for (uint32_t off = 0; ok && off < count; off += chunk) {
        const uint32_t n = count - off < chunk ? count - off : chunk;
        ok = ds41_slice_rows_in(g, input + (uint64_t)off * DS41_HIDDEN_FLOATS, n) &&
             ds4_gpu_begin_commands() && ds41_carry_copy(g, shape->carry_base + off, n, true);
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    }
    if (ok) {
        g->valid = false;
        g->pos += count;
        g->history = next_history;
    }
    return ok;
}

static bool ds41_graph_prefill_sweep_io(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              bool encoder_only, bool resume_encoder, uint32_t first_layer,
                              uint32_t piece_rows, const float *input, float *output) {
    if (piece_rows > 0u) {
        if (g->tp_world > 1u || !total_count) return false;
        ds41_prefill_shape pass;
        ds41_prefill_shape_for(g, total_count, first_layer, &pass);
        if (!pass.encoder_chunk) return false;
        const uint32_t piece = piece_rows < total_count ? piece_rows : total_count;
        const uint32_t initial_start = g->pos;
        g->valid = false;
        g->carry_mask_cols = ds41_carry_mask_cols(initial_start + total_count);
        for (uint32_t off = 0; off < total_count; off += piece) {
            const uint32_t count = total_count - off < piece ? total_count - off : piece;
            ds41_prefill_shape shape = pass;
            shape.carry_base = off;
            shape.layer_from = first_layer;
            shape.layer_to = g->layer_end < 19u ? g->layer_end : 19u;
            const float *in = input ? input + (uint64_t)off * DS41_HIDDEN_FLOATS : NULL;
            float *out = output ? output + (uint64_t)off * DS41_HIDDEN_FLOATS : NULL;
            if (!ds41_graph_prefill_piece_io(g, m, w, tokens + off, count, NULL, NULL, 0,
                                             cancel, cancel_ud, first_layer, &shape, in, out))
                return false;
            if (progress) progress(progress_ud, "prefill_display", (int)(initial_start + off + count), total);
        }
        if (g->layer_end >= 20u) {
            ds41_prefill_shape shape = pass;
            shape.layer_from = 20u;
            shape.layer_to = g->layer_end;
            shape.carry_base = 0u;
            shape.partial = false;
            shape.decoder_only = true;
            g->pos = initial_start;
            g->valid = true;
            if (!ds41_graph_prefill_piece_io(g, m, w, tokens, total_count, NULL, NULL, 0,
                                             cancel, cancel_ud, 20u, &shape, NULL, NULL))
                return false;
        } else {
            g->pos = initial_start + total_count;
            g->valid = true;
        }
        g->plan_rows = g->carry_mask_cols = 0;
        return true;
    }
    const bool tp = g->tp_world > 1u;
    uint32_t encoder_chunk = tp ? ds41_encoder_chunk_cap(g, total_count) : total_count;
    if (!ds41_tp_agree_rows(g, &encoder_chunk, &ds41_agreed_chunk, &ds41_agreed_chunk_valid)) return false;
    uint32_t carry_rows = g->carry_cap;
    if (!ds41_tp_agree_rows(g, &carry_rows, &ds41_agreed_carry, &ds41_agreed_carry_valid)) return false;
    uint32_t pass_cap = tp ? g->prefill_cap : total_count;
    if (!ds41_tp_agree_pass_cap(g, &pass_cap)) return false;
    if (tp && total_count > pass_cap && ds41_tp_rows_requested() && !input && !output) {
        static unsigned said_budget;
        if (said_budget++ < 4u)
            fprintf(stderr, "ds4: V4.1 TP prefill of %u rows not by rank: past the agreed pass cap of %u rows\n",
                    total_count, pass_cap);
    }
    if (tp && ds41_tp_rows_requested() && !input && !output && total_count <= pass_cap) {
        const int phase = g_tp_dense_phase_prefill;
        g_tp_dense_phase_prefill = 1;
        ds4_gpu_tp_set_expert_phase(1);
        const int rows = ds41_graph_prefill_sweep_rows_io(g, m, w, tokens, total_count, progress, progress_ud,
                                                          total, cancel, cancel_ud, encoder_only, resume_encoder);
        ds4_gpu_tp_set_expert_phase(0);
        g_tp_dense_phase_prefill = phase;
        if (rows >= 0) return rows == 1;
    }
    const bool prefill_experts = tp && total_count >= 32u;
    if (tp) {
        const int phase = g_tp_dense_phase_prefill;
        g_tp_dense_phase_prefill = 1;
        ds41_tp_heads(g->tp_rank, g->tp_world, &g->tp_head0, &g->tp_heads);
        g_tp_dense_phase_prefill = phase;
    }
    if (prefill_experts) ds4_gpu_tp_set_expert_phase(1);
    const bool ok = ds41_graph_prefill_sweep_heads_io(g, m, w, tokens, total_count, progress, progress_ud,
                                                      total, cancel, cancel_ud, encoder_only, resume_encoder,
                                                      first_layer, NULL, input, output);
    if (prefill_experts) ds4_gpu_tp_set_expert_phase(0);
    if (tp) ds41_tp_heads(g->tp_rank, g->tp_world, &g->tp_head0, &g->tp_heads);
    g->plan_rows = g->carry_mask_cols = 0;
    return ok;
}

static bool ds41_graph_prefill_sweep(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t total_count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud,
                              bool encoder_only, bool resume_encoder) {
    return ds41_graph_prefill_sweep_io(g, m, w, tokens, total_count, progress, progress_ud,
                                      total, cancel, cancel_ud, encoder_only, resume_encoder,
                                      g->layer_start, 0u, NULL, NULL);
}

static bool ds41_graph_prefill(ds41_gpu_graph *g, const ds4_model *m,
                              const ds4_weights *w, const int *tokens, uint32_t count,
                              ds4_session_progress_fn progress, void *progress_ud,
                              int total, ds4_session_cancel_fn cancel, void *cancel_ud) {
    return ds41_graph_prefill_sweep(g, m, w, tokens, count, progress, progress_ud,
                                   total, cancel, cancel_ud, false, false);
}

static ds41_gpu_graph *ds41_batch_workspace(ds41_gpu_graph *const *graphs, int count) {
    if (!graphs || count < 2 || count > DS41_SESSION_MAX_ROWS) return NULL;
    ds41_gpu_graph *largest = NULL;
    for (int i = 0; i < count; i++) {
        ds41_gpu_graph *g = graphs[i];
        if (!g) return NULL;
        if (!largest || g->ctx > largest->ctx ||
            (g->ctx == largest->ctx && g->prefill_cap > largest->prefill_cap)) largest = g;
    }
    return largest->prefill_cap >= (uint32_t)count ? largest : NULL;
}

static bool ds41_cuda_row_batch_supported(const ds41_gpu_graph *g, const ds4_weights *w) {
#ifndef __APPLE__
    const bool placement = (g->streaming && g->tp_world == 1) ||
        (!g->streaming && g->tp_world == 2);
    if (!placement || g->quality || g->imatrix || g->image_count ||
        !ds4_env_flag("DS4_CUDA_SESSION_BATCH_MOE", true) ||
        getenv("DS4_CUDA_MOE_NO_DIRECT_DOWN_SUM6")) return false;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (l->ffn_gate_exps->type != DS4_TENSOR_IQ2_XXS ||
            l->ffn_up_exps->type != DS4_TENSOR_IQ2_XXS ||
            l->ffn_down_exps->type != DS4_TENSOR_Q2_K) return false;
    }
    return true;
#else
    (void)g; (void)w;
    return false;
#endif
}

static uint32_t ds41_short_prefill_count(const ds41_gpu_graph *g, const ds4_weights *w,
                                        uint32_t remaining) {
    static int rows_test = -1;
    if (rows_test < 0)
        rows_test = getenv("DS4_METAL_V41_SHORT_ROWS") || getenv("DS4_METAL_V41_SHORT_ONE_ROW");
    if (remaining < 2u || remaining >= 256u ||
        getenv("DS4_METAL_DISABLE_V41_LAYER_PREFILL") ||
        !(ds41_cuda_row_batch_supported(g, w) || (rows_test && g->tp_world <= 1)))
        return 0;
    if (g->tp_world > 1 && (!ds41_tp_batch_enabled(g) ||
        getenv("DS4_METAL_DISABLE_V41_TP_SMALL_PREFILL"))) return 0;
    return remaining < DS4_TP_BATCH_MAX_ROWS ? remaining : DS4_TP_BATCH_MAX_ROWS;
}

static bool ds41_seam_rows(ds41_prefill_row *b, const ds4_model *m, const ds4_layer_weights *l, bool ffn,
                           const ds4_gpu_tensor *pre_prev, uint32_t pre_stride, uint32_t rows) {
    const ds4_tensor *fn = ffn ? l->hc_ffn_fn : l->hc_attn_fn;
    const ds4_tensor *scale = ffn ? l->hc_ffn_scale : l->hc_attn_scale;
    const ds4_tensor *base = ffn ? l->hc_ffn_base : l->hc_attn_base;
    const ds4_tensor *norm = ffn ? l->ffn_norm : l->attn_norm;
    ds4_gpu_tensor *split = ffn ? b->ffn_split : b->attn_split;
    const ds4_gpu_tensor *stream = ffn ? b->after_attn : b->residual;
    if (fn->type == DS4_TENSOR_F16)
        return ds4_gpu_hc_seam_prev_pre_rbf16_rows_tensor(b->mix, b->x, b->norm, split, stream, pre_prev,
            pre_stride, m->map, m->size, fn->abs_offset, scale->abs_offset, base->abs_offset, norm->abs_offset,
            DS4_N_EMBD, DS4_N_HC, DS4_N_HC_SINKHORN_ITER, DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS, rows) == 1;
    if (fn->type == DS4_TENSOR_F32)
        return ds4_gpu_hc_seam_prev_pre_rbf16_w32_tensor(b->mix, b->x, b->norm, split, stream, pre_prev,
            pre_stride, m->map, m->size, fn->abs_offset, scale->abs_offset, base->abs_offset, norm->abs_offset,
            DS4_N_EMBD, DS4_N_HC, DS4_N_HC_SINKHORN_ITER, DS4_RMS_EPS, DS4_HC_EPS, DS4_RMS_EPS, rows) == 1;
    return false;
}

static bool ds41_dspark_pair_save(const ds41_gpu_graph *r, uint32_t il, bool from_row) {
    ds41_dspark_state *ds = r->dspark;
    if (!ds || !ds->verifying || !ds41_kv_source(il) || ds4_layer_compress_ratio(il) != 2 || (r->pos & 1u))
        return true;
    const uint32_t owner = ds41_kv_owner(il), row = r->pos - ds->verify_pos;
    const uint64_t bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(float);
    return owner < 3u && row < DS41_DSPARK_VERIFY_MAX &&
        ds4_gpu_tensor_copy(ds->pair_save, ((uint64_t)(row * 3u + owner) * 2u) * bytes,
                            from_row ? r->pool_kv : r->previous_kv[owner], 0, bytes) &&
        ds4_gpu_tensor_copy(ds->pair_save, ((uint64_t)(row * 3u + owner) * 2u + 1u) * bytes,
                            from_row ? r->pool_score : r->previous_score[owner], 0, bytes);
}

static bool ds41_f16_rows_exact(const ds41_gpu_graph *g, const ds4_model *m, const ds4_tensor *w,
                                uint32_t rows) {
    return w && w->type == DS4_TENSOR_F16 && rows >= 2u && rows <= DS41_SESSION_MAX_ROWS && ds41_fuse(g, "rowsloops") &&
        !ds4_gpu_narrow_has(m->map, w->abs_offset);
}

static int ds41_f16_rows(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                         const ds4_gpu_tensor *in, uint32_t rows) {
    return ds4_gpu_dsv41_projection_rows(out, m->map, m->size, w->abs_offset, (uint32_t)w->dim[0],
                                         (uint32_t)w->dim[1], rows, in);
}

static bool ds41_norm_rows_rounded(ds4_gpu_tensor *x, const ds4_model *m, const ds4_tensor *weight,
                                   uint32_t rows) {
    const uint32_t n = (uint32_t)weight->dim[0];
    return DS41_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(x, x, m->map, m->size, weight->abs_offset, n,
                                                            rows, DS4_RMS_EPS), x, n * rows);
}

static bool ds41_publish_rows_takes(const ds41_gpu_graph *rowg, const ds4_model *m,
                                    const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    if (!ds41_kv_source(il) || (ratio != 1u && ratio != 2u) ||
        !ds41_f16_rows_exact(&rowg[0], m, l->attn_compressor_kv, rows) ||
        (ratio == 2u && !ds41_f16_rows_exact(&rowg[0], m, l->attn_compressor_gate, rows)) ||
        !ds41_f16_rows_exact(&rowg[0], m, l->indexer_attn_k, rows)) return false;
    const uint32_t owner = ds41_kv_owner(il);
    for (uint32_t i = 1; i < rows; i++)
        if (rowg[i].pos != rowg[0].pos + i || rowg[i].previous_kv[owner] != rowg[0].previous_kv[owner] ||
            rowg[i].previous_score[owner] != rowg[0].previous_score[owner] ||
            rowg[i].index_cache[owner] != rowg[0].index_cache[owner] ||
            rowg[i].compressed[owner] != rowg[0].compressed[owner]) return false;
    return true;
}

static bool ds41_attention_publish_rows(ds41_gpu_graph *g, ds41_prefill_row *b, const ds4_model *m,
                                        const ds4_layer_weights *l, uint32_t il, uint32_t start,
                                        uint32_t count) {
    const uint32_t ratio = ds4_layer_compress_ratio(il), owner = ds41_kv_owner(il);
    const uint32_t first = start / ratio, rows = (start + count) / ratio - first;
    const uint32_t D = DS4_N_HEAD_DIM, K = DS4_N_INDEXER_HEAD_DIM;
    if (ratio == 2u) {
        if (!ds41_f16_rows(b->pool_kv, m, l->attn_compressor_kv, b->norm, count) ||
            !ds41_f16_rows(b->pool_score, m, l->attn_compressor_gate, b->norm, count) ||
            !ds4_gpu_dsv41_pool2(b->latent, b->pool_kv, b->pool_score, g->previous_kv[owner],
                                 g->previous_score[owner], D, count, start)) return false;
    } else if (!DS41_ROUNDED(ds41_f16_rows(b->latent, m, l->attn_compressor_kv, b->norm, count),
                             b->latent, D * count)) return false;
    if (!rows) return true;
    return ds41_norm_rows_rounded(b->latent, m, l->attn_compressor_norm, rows) &&
        DS41_ROUNDED(ds41_f16_rows(b->index_k, m, l->indexer_attn_k, b->latent, rows), b->index_k, K * rows) &&
        ds41_norm_rows_rounded(b->index_k, m, l->indexer_k_norm, rows) &&
        ds4_gpu_dsv41_rope_stride(b->index_k, K, 1, rows, first * ratio, ratio, true, false) &&
        ds41_store_rows(b->index_k, K, rows, DS4_GPU_ACT_FP4_E8M0, g->index_cache[owner], first) &&
        ds4_gpu_dsv41_rope_stride(b->latent, D, 1, rows, first * ratio, ratio, true, false) &&
        ds41_store_rows(b->latent, D, rows, DS4_GPU_ACT_FP4_E4M3, g->compressed[owner], first);
}

static bool ds41_index_weights_rows(const ds41_gpu_graph *g, ds41_prefill_row *b, const ds4_model *m,
                                    const ds4_tensor *w, uint32_t rows) {
    if (w->type == DS4_TENSOR_Q8_0) return ds41_matmul_batch(b->index_weights, m, w, b->norm, rows, true);
    if (ds41_f16_rows_exact(g, m, w, rows))
        return DS41_ROUNDED(ds41_f16_rows(b->index_weights, m, w, b->norm, rows), b->index_weights,
                            (uint32_t)w->dim[1] * rows);
    bool ok = true;
    for (uint32_t i = 0; ok && i < rows; i++) {
        ds4_gpu_tensor *x = ds4_gpu_tensor_view(b->norm,
            (uint64_t)i * DS4_N_EMBD * sizeof(float), (uint64_t)DS4_N_EMBD * sizeof(float));
        ds4_gpu_tensor *y = ds4_gpu_tensor_view(b->index_weights,
            (uint64_t)i * DS4_N_INDEXER_HEAD * sizeof(float), (uint64_t)DS4_N_INDEXER_HEAD * sizeof(float));
        ok = x && y && ds41_matmul(y, m, w, x, true);
        ds4_gpu_tensor_free(x);
        ds4_gpu_tensor_free(y);
    }
    return ok;
}

static int ds41_narrow_rows(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                            uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows) {
    if (rows <= 8u)
        return ds4_gpu_matmul_narrow_rows_tensor(out, model_map, offset, in_dim, out_dim, x, rows);
    const uint64_t in_row = in_dim * sizeof(float), out_row = out_dim * sizeof(float);
    for (uint32_t off = 0, n = 0; off < rows; off += n) {
        n = rows - off;
        if (n > 8u) n = n == 9u ? 5u : 8u;
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view((ds4_gpu_tensor *)x, (uint64_t)off * in_row, (uint64_t)n * in_row);
        ds4_gpu_tensor *yv = ds4_gpu_tensor_view(out, (uint64_t)off * out_row, (uint64_t)n * out_row);
        const int rc = xv && yv && ds4_gpu_matmul_narrow_rows_tensor(yv, model_map, offset, in_dim, out_dim, xv, n);
        ds4_gpu_tensor_free(xv);
        ds4_gpu_tensor_free(yv);
        if (!rc) return 0;
    }
    return 1;
}

static bool ds41_attn_out_low_rows(ds4_gpu_tensor *low, const ds4_model *m, uint64_t out_a_offset,
                                   const ds4_gpu_tensor *heads, uint32_t rows) {
    const uint64_t low_stride = (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O;
    if (rows <= 8u)
        return DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_tensor(low, m->map, m->size, out_a_offset,
            4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, heads, rows), low, rows * (uint32_t)low_stride);
    const uint64_t heads_stride = (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM;
    for (uint32_t off = 0, n = 0; off < rows; off += n) {
        n = rows - off;
        if (n > 8u) n = n == 9u ? 5u : 8u;
        ds4_gpu_tensor *low_v = ds4_gpu_tensor_view(low, (uint64_t)off * low_stride * sizeof(float),
                                                    (uint64_t)n * low_stride * sizeof(float));
        const bool ok = low_v &&
            DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_range_tensor(low, (uint64_t)off * low_stride,
                DS4_N_OUT_GROUP, m->map, m->size, out_a_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP,
                0, DS4_N_OUT_GROUP, heads, (uint64_t)off * heads_stride, heads_stride, n),
                low_v, n * (uint32_t)low_stride);
        ds4_gpu_tensor_free(low_v);
        if (!ok) return false;
    }
    return true;
}

static bool ds41_tp_attn_out_rows(ds4_gpu_tensor *low, ds4_gpu_tensor *attn_slot, const ds4_model *m,
                                  const ds4_layer_weights *l, const ds4_gpu_tensor *heads,
                                  uint32_t group0, uint32_t groups, uint64_t q_dim, uint32_t rows) {
    const uint64_t low_cols = (uint64_t)groups * DS4_N_LORA_O;
    if (rows <= 8u) {
        return DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_range_tensor(low, 0, groups, m->map, m->size,
                l->attn_output_a->abs_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, group0, groups,
                heads, 0, q_dim, rows), low, rows * (uint32_t)low_cols) &&
            ds4_gpu_matmul_q8_0_kslice_tok_tensor(attn_slot, m->map, m->size, l->attn_output_b->abs_offset,
                (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O, (uint64_t)group0 * DS4_N_LORA_O, low_cols,
                DS4_N_EMBD, low, 0, low_cols, rows);
    }
    for (uint32_t off = 0, n = 0; off < rows; off += n) {
        n = rows - off;
        if (n > 8u) n = n == 9u ? 5u : 8u;
        ds4_gpu_tensor *low_v = ds4_gpu_tensor_view(low, (uint64_t)off * low_cols * sizeof(float),
                                                    (uint64_t)n * low_cols * sizeof(float));
        ds4_gpu_tensor *slot_v = ds4_gpu_tensor_view(attn_slot, (uint64_t)off * DS4_N_EMBD * sizeof(float),
                                                     (uint64_t)n * DS4_N_EMBD * sizeof(float));
        const bool ok = low_v && slot_v &&
            DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_range_tensor(low, (uint64_t)off * low_cols, groups,
                m->map, m->size, l->attn_output_a->abs_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, group0, groups,
                heads, (uint64_t)off * q_dim, q_dim, n), low_v, n * (uint32_t)low_cols) &&
            ds4_gpu_matmul_q8_0_kslice_tok_tensor(slot_v, m->map, m->size, l->attn_output_b->abs_offset,
                (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O, (uint64_t)group0 * DS4_N_LORA_O, low_cols,
                DS4_N_EMBD, low, (uint64_t)off * low_cols, low_cols, n);
        ds4_gpu_tensor_free(low_v);
        ds4_gpu_tensor_free(slot_v);
        if (!ok) return false;
    }
    return true;
}

static ds4_gpu_tensor *ds41_batch_logits_storage(const ds41_gpu_graph *g, uint64_t bytes) {
    if (!g) return NULL;
    if (g->batch.mid && ds4_gpu_tensor_bytes(g->batch.mid) >= bytes) return g->batch.mid;
    if (g->batch.q && ds4_gpu_tensor_bytes(g->batch.q) >= bytes) return g->batch.q;
    return NULL;
}

static bool ds41_index_project_rows(const ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_model *m,
                                    const ds4_layer_weights *l, uint32_t il, uint32_t rows, bool *ok_out) {
    const ds4_tensor *qb = l->indexer_attn_q_b;
    if (rows > DS41_SESSION_MAX_ROWS || !ds4_gpu_narrow_has(m->map, qb->abs_offset)) return false;
    const uint32_t width = (uint32_t)qb->dim[1];
    uint32_t pos[DS41_SESSION_MAX_ROWS];
    for (uint32_t i = 0; i < rows; i++) pos[i] = rowg[i].pos;
    *ok_out = DS41_ROUNDED(ds41_narrow_rows(b->index_q, m->map, qb->abs_offset,
                                            (uint64_t)qb->dim[0], width, b->qr, rows),
                           b->index_q, width * rows) &&
        ds4_gpu_dsv41_rope_rows_at(b->index_q, 128, DS4_N_INDEXER_HEAD, rows, pos,
                                   ds4_layer_compress_ratio(il) != 0, false) &&
        ds4_gpu_core_quantize(b->index_q, 128, DS4_N_INDEXER_HEAD * rows, DS4_GPU_ACT_FP4_E8M0) &&
        ds41_index_weights_rows(&rowg[0], b, m, l->indexer_proj, rows);
    return true;
}

static bool ds41_verify_index_rows(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_V41_VERIFY_INDEX_ROWS");
        on = !(v && strcmp(v, "0") == 0);
    }
    return on != 0;
}

enum { DS41_ROWS_EMBED, DS41_ROWS_FRONT, DS41_ROWS_HEADS, DS41_ROWS_PUBLISH, DS41_ROWS_STEPS };

static const char *const g_ds41_rows_step_names[DS41_ROWS_STEPS] = {"EMBED", "FRONT", "HEADS", "PUBLISH"};

static bool ds41_rows_step(int step) {
    static int on[DS41_ROWS_STEPS];
    if (!on[step]) {
        char name[64];
        snprintf(name, sizeof(name), "DS4_METAL_V41_ROWS_%s", g_ds41_rows_step_names[step]);
        const char *v = getenv(name);
        on[step] = v && v[0] && strcmp(v, "0") != 0 ? 1 : -1;
    }
    return on[step] > 0;
}

static void ds41_rows_steps_say(int count) {
    static bool said;
    if (said) return;
    said = true;
    fprintf(stderr, "ds4: V4.1's session batch runs its %d rows on the one-row step's kernels, the dense weights "
                    "read once; each stage that runs as one dispatch for every row says so once\n", count);
}

static void ds41_rows_step_ran(int step) {
    static bool said[DS41_ROWS_STEPS];
    if (said[step]) return;
    said[step] = true;
    fprintf(stderr, "ds4: V4.1's session batch ran its %s stage as one dispatch for every row "
                    "(DS4_METAL_V41_ROWS_%s=1)\n",
            g_ds41_rows_step_names[step], g_ds41_rows_step_names[step]);
}

static bool ds41_batch_rows(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_METAL_DISABLE_V41_BATCH_ROWS");
        on = !v || !v[0] || !strcmp(v, "0");
    }
    return on;
}

static bool ds41_rows_own_state(const ds41_gpu_graph *rowg, uint32_t rows, uint32_t il) {
    for (uint32_t i = 0; i < rows; i++) {
        if (rowg[i].seam_mix_pending) return false;
        for (uint32_t j = 0; j < i; j++)
            if (rowg[j].window[il] == rowg[i].window[il]) return false;
    }
    return true;
}

static bool ds41_tp_select_rows_on(void) {
    const char *v = getenv("DS4_V41_TP_SELECT_ROWS");
    return !(v && strcmp(v, "0") == 0);
}

static bool ds41_select_rows(ds41_prefill_row *b, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
                             const ds41_gpu_graph *rowg, uint32_t rows, bool *ok_out) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const bool tp_ok = (rowg[0].tp_world <= 1 && rowg[0].tp_head0 == 0) || ds41_tp_select_rows_on();
    if (!ds41_index_source(il) || !ratio || !tp_ok ||
        !ds41_fuse(&rowg[0], "rowsloops") || !ds41_rows_own_state(rowg, rows, il)) return false;
    for (uint32_t i = 0; i < rows; i++)
        if ((rowg[i].pos + 1u) / ratio == 0u) return false;
    if (!ds41_index_project_rows(rowg, b, m, l, il, rows, ok_out)) return false;
    if (*ok_out && ds41_kv_source(il))
        *ok_out = ds41_matmul_batch(b->pool_kv, m, l->attn_compressor_kv, b->norm, rows, ratio == 1) &&
            (ratio == 2 ? ds41_matmul_batch(b->pool_score, m, l->attn_compressor_gate, b->norm, rows, false) :
             ds4_gpu_tensor_copy(b->latent, 0, b->pool_kv, 0, (uint64_t)rows * DS4_N_HEAD_DIM * sizeof(float)));
    return true;
}

static bool ds41_attention_rows(ds41_gpu_graph *g, ds41_gpu_graph *rowg, ds41_prefill_row *b,
                                const ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t rows,
                                bool *ok_out) {
    static int off = -1, tp_on = -1;
    if (off < 0) off = getenv("DS4_METAL_DISABLE_V41_ATTN_ROWS") != NULL;
    if (tp_on < 0) { const char *v = getenv("DS4_METAL_TP_ATTN_ROWS"); tp_on = !(v && strcmp(v, "0") == 0); }
    const uint32_t ratio = ds4_layer_compress_ratio(il), pos0 = rowg[0].pos;
    const bool tp = rowg[0].tp_world > 1 || rowg[0].tp_head0 != 0;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    const bool raw_nax_ok = ratio == 0u && ds4_dsv41_w10_on() &&
        ds41_attn_nax_on(&rowg[0]) && ds41_fuse(&rowg[0], "gather") &&
        ds41_fuse(&rowg[0], "reduceback");
#else
    const bool raw_nax_ok = false;
#endif
    if (off || rows < 2u || rows > 8u || (!ratio && !raw_nax_ok) ||
        (ratio ? (pos0 + 1u < 128u) : false) || (tp && !tp_on) ||
        !ds41_fuse(&rowg[0], "front") || (ratio && !ds41_fuse(&rowg[0], "gather")) ||
        ds41_fuse_check("back")) return false;
    for (uint32_t i = 1; i < rows; i++)
        if (rowg[i].pos != pos0 + i || rowg[i].window[il] != rowg[0].window[il] ||
            rowg[i].compressed[0] != rowg[0].compressed[0]) return false;
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    const uint32_t first = ratio ? (pos0 + 1u) / ratio : 0u;
    const uint32_t attended = first < DS4_N_INDEXER_TOP_K ? first : DS4_N_INDEXER_TOP_K;
    for (uint32_t i = 0; ratio && i < rows; i++) {
        const uint32_t n_comp = (pos0 + i + 1u) / ratio;
        if (!n_comp || (n_comp < DS4_N_INDEXER_TOP_K ? n_comp : DS4_N_INDEXER_TOP_K) != attended) return false;
    }
    const uint32_t heads = rowg[0].tp_heads, D = DS4_N_HEAD_DIM;
    const uint64_t row_bytes = (uint64_t)D * sizeof(float);
    const bool compressed = ratio != 0u;
    bool ok = ds4_gpu_dsv41_rope_qkv_fp8_rows(b->q, heads, b->kv, NULL, D, pos0, rows, compressed) > 0;
    const bool index_rows = ratio && ds41_verify_index_rows();
    bool projected = false;
    if (ok && ratio && (index_rows || !tp) && ds41_index_source(il) &&
        !getenv("DS4_METAL_DISABLE_V41_INDEX_ROWS"))
        projected = ds41_index_project_rows(rowg, b, m, l, il, rows, &ok);
    const bool select_rows = ok && index_rows && projected && ds41_index_source(il) &&
        !getenv("DS4_METAL_DISABLE_INDEXER_ROWS_DECODE");
    const bool publish_rows = ok && ratio && ds41_publish_rows_takes(rowg, m, l, il, rows);
    if (publish_rows) ok = ds41_attention_publish_rows(&rowg[0], b, m, l, il, pos0, rows);
    for (uint32_t i = 0; ok && ratio && i < rows; i++)
        ok = (publish_rows || ds41_attention_publish(&rowg[i], m, l, il)) &&
            (select_rows || ds41_attention_select_published(&rowg[i], m, l, il, projected)) &&
            ds41_dspark_pair_save(&rowg[i], il, publish_rows);
    if (ok && select_rows && !ds41_index_select_rows(g, rowg, b, il, pos0, rows, projected))
        for (uint32_t i = 0; ok && i < rows; i++)
            ok = ds41_attention_select_published(&rowg[i], m, l, il, projected);
    int rc = 0;
    bool back_done = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (ok && ds41_attn_nax_on(&rowg[0]) && ds41_fuse(&rowg[0], "reduceback")) {
        ds4_gpu_tensor *raw_arr[DS41_SESSION_MAX_ROWS];
        ds4_gpu_tensor *comp_arr[DS41_SESSION_MAX_ROWS];
        ds4_gpu_tensor *ids_arr[DS41_SESSION_MAX_ROWS];
        uint32_t n_raw_arr[DS41_SESSION_MAX_ROWS], start_arr[DS41_SESSION_MAX_ROWS];
        uint32_t cr_arr[DS41_SESSION_MAX_ROWS], nc_arr[DS41_SESSION_MAX_ROWS];
        uint32_t nkc_arr[DS41_SESSION_MAX_ROWS], brow_arr[DS41_SESSION_MAX_ROWS], pos_arr[DS41_SESSION_MAX_ROWS];
        for (uint32_t i = 0; i < rows; i++) {
            const uint32_t p_i = pos0 + i;
            raw_arr[i] = g->window[il];
            comp_arr[i] = ratio ? g->compressed[owner] : g->window[il];
            ids_arr[i] = rowg[i].selected_comp;
            n_raw_arr[i] = p_i + 1u < 128u ? p_i + 1u : 128u;
            start_arr[i] = p_i + 1u <= 128u ? 0u : ((p_i + 1u) % 128u);
            cr_arr[i] = ratio ? (p_i + 1u) / ratio : 0u;
            nc_arr[i] = ratio ? attended : 0u;
            nkc_arr[i] = i + 1u;
            brow_arr[i] = i;
            pos_arr[i] = p_i;
        }
        rc = ds4_gpu_dsv41_attention_nax_sessions(
            b->heads, m->map, m->size, l->attn_sinks->abs_offset + (uint64_t)rowg[0].tp_head0 * sizeof(float),
            b->q, raw_arr, n_raw_arr, 128u, start_arr,
            comp_arr, ds41_comp_format(), cr_arr, ids_arr, nc_arr,
            b->kv, nkc_arr, brow_arr, pos_arr, heads, rows, compressed, true);
        if (rc < 0) ok = false;
        else if (rc == 1) back_done = true;
    }
#endif
    if (ok && rc == 0 && ratio) {
        const bool back_rows = ds41_fuse(&rowg[0], "reduceback") &&
            ds4_gpu_dsv41_reduce_heads_back_rows(D, heads, pos0, rows, true);
        rc = ds4_gpu_attention_decode_heads_gather_rows_tensor(b->heads, m->map, m->size,
            l->attn_sinks->abs_offset + (uint64_t)rowg[0].tp_head0 * sizeof(float), b->q, g->window[il], 128u, 128u,
            pos0, b->kv, g->compressed[owner],
            ds41_comp_format(), (pos0 + rows) / ratio, b->selected_comp, DS4_N_INDEXER_TOP_K, attended, heads, D, rows);
        if (rc < 0) ok = false;
        back_done = rc == 1 && back_rows && ds4_gpu_attention_decode_reduce_epilogue_used();
        ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
    }
    if (ok && rc == 1) {
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: V4.1's verify rows attend in one rows attention a layer\n");
        }
        for (uint32_t i = 0; ok && !back_done && i < rows; i++) {
            ds41_gpu_graph *r = &rowg[i];
            const int back = ds41_fuse(r, "back") ?
                ds4_gpu_dsv41_heads_round_unrope(r->heads, D, heads, r->pos, true) : 0;
            ok = back > 0 || (back == 0 && ds41_bf16(r->heads, heads * D) &&
                              ds41_rope(r->heads, heads, D, il, r->pos, true));
        }
        for (uint32_t i = 0; ok && i < rows;) {
            const uint32_t slot = (pos0 + i) % 128u;
            uint32_t n = 128u - slot;
            if (n > rows - i) n = rows - i;
            ok = ds4_gpu_tensor_copy(g->window[il], (uint64_t)slot * row_bytes, b->kv,
                                     (uint64_t)i * row_bytes, (uint64_t)n * row_bytes);
            i += n;
        }
    } else {
        for (uint32_t i = 0; ok && i < rows; i++) {
            ds41_gpu_graph *r = &rowg[i];
            ok = ds4_gpu_tensor_copy(g->window[il], (uint64_t)(r->pos % 128u) * row_bytes, r->kv, 0, row_bytes) &&
                ds41_attention_heads(r, m, l, il);
        }
    }
    *ok_out = ok;
    return true;
}

static bool ds41_engram_rows(const ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_gpu_tensor *in,
                             const ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t rows,
                             bool *ok_out) {
    const ds4_tensor *w = l->engram_kv;
    const uint32_t table = il == 1 ? 0u : 1u, width = (uint32_t)w->dim[1];
    if (rows < 2u || rows > DS41_SESSION_MAX_ROWS || ds41_engram_q8_enabled() || !ds4_gpu_narrow_has(m->map, w->abs_offset))
        return false;
    bool one_session = true;
    for (uint32_t i = 0; i < rows; i++) {
        if (ds4_vision_span_at(rowg[i].images, rowg[i].image_count, rowg[i].pos)) return false;
        one_session = one_session && rowg[i].engram_q_norm[table] == rowg[0].engram_q_norm[table] &&
            rowg[i].engram_k_norm[table] == rowg[0].engram_k_norm[table];
    }
    if (!one_session && !ds41_batch_rows()) return false;
    *ok_out = in &&
        DS41_ROUNDED(ds41_narrow_rows(b->engram_kv, m->map, w->abs_offset,
                                      (uint64_t)w->dim[0], width, in, rows),
                     b->engram_kv, width * rows) &&
        ds4_gpu_dsv41_engram_add(b->residual, b->engram_kv, rowg[0].engram_q_norm[table],
                                 rowg[0].engram_k_norm[table], NULL, NULL, 0, rows, DS4_N_EMBD, rows,
                                 DS4_RMS_EPS) != 0;
    return true;
}

static bool ds41_before_attention_rows(ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_gpu_tensor *engram_in,
                                       ds4_gpu_tensor *const *engram_row_in, const ds4_model *m,
                                       const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    bool ok = true;
    const bool first = il == rowg[0].layer_start;
    const bool seam_fused = ds41_fuse(&rowg[0], "seam") && l->hc_attn_fn->type == DS4_TENSOR_F16;
    const bool engram_rows = ds41_engram_layer(il) && seam_fused &&
        ds41_engram_rows(rowg, b, engram_in, m, l, il, rows, &ok);
    const bool seam_rows = ok && (engram_rows || !ds41_engram_layer(il)) && seam_fused &&
        ds41_seam_rows(b, m, l, false, first ? b->pre : b->ffn_split, first ? DS4_N_HC : 24u, rows);
    for (uint32_t i = 0; ok && !seam_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        r->engram_in = ds41_engram_layer(il) ? engram_row_in[i] : NULL;
        r->pre_in = first ? NULL : r->ffn_split;
        ok = engram_rows ? ds41_seam(r, m, l, false) :
            ds41_graph_before_attention(r, m, l, il);
        r->engram_in = NULL;
    }
    return ok;
}

static bool ds41_batch_tapes(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_METAL_DISABLE_V41_BATCH_TAPES");
        on = ds41_batch_rows() && (!v || !v[0] || !strcmp(v, "0"));
    }
    return on;
}

static bool ds41_front_rows_ex(ds41_gpu_graph *rowg, ds41_prefill_row *b, uint32_t il, uint32_t rows,
                               bool force, bool *ok_out) {
    const bool tp_ok = (rowg[0].tp_world <= 1 && rowg[0].tp_head0 == 0 && rowg[0].tp_heads == DS4_N_HEAD) ||
        (ds41_tp_select_rows_on() && rowg[0].tp_heads > 0u);
    if ((!force && !ds41_rows_step(DS41_ROWS_FRONT)) || !ds41_batch_rows() || rows < 2u || rows > DS41_SESSION_MAX_ROWS ||
        !tp_ok || !ds41_fuse(&rowg[0], "front") || !ds41_rows_own_state(rowg, rows, il)) return false;
    ds4_gpu_tensor *windows[DS41_SESSION_MAX_ROWS];
    uint32_t pos[DS41_SESSION_MAX_ROWS];
    for (uint32_t i = 0; i < rows; i++) {
        if (rowg[i].tp_heads != rowg[0].tp_heads) return false;
        windows[i] = rowg[i].window[il];
        pos[i] = rowg[i].pos;
    }
    const int front = ds4_gpu_dsv41_rope_qkv_fp8_store_sessions(b->q, rowg[0].tp_heads, b->kv, windows, pos,
                                                                DS4_N_HEAD_DIM, rows,
                                                                ds4_layer_compress_ratio(il) != 0);
    if (front == 0) return false;
    *ok_out = front > 0;
    for (uint32_t i = 0; i < rows; i++) rowg[i].front_done = front > 0;
    if (front > 0 && ds41_rows_step(DS41_ROWS_FRONT)) ds41_rows_step_ran(DS41_ROWS_FRONT);
    return true;
}

static DS4_MAYBE_UNUSED bool ds41_front_rows(ds41_gpu_graph *rowg, ds41_prefill_row *b, uint32_t il, uint32_t rows, bool *ok_out) {
    return ds41_front_rows_ex(rowg, b, il, rows, false, ok_out);
}

static ds4_gpu_tensor *ds41_publish_scratch(void) {
    static ds4_gpu_tensor *scratch;
    if (!scratch)
        scratch = ds4_gpu_tensor_alloc((uint64_t)DS41_SESSION_MAX_ROWS *
                                       (DS4_N_HEAD_DIM + DS4_N_INDEXER_HEAD_DIM) * sizeof(float));
    return scratch;
}

static bool ds41_publish_rows_ex(ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_model *m,
                                 const ds4_layer_weights *l, uint32_t il, uint32_t rows, bool projected,
                                 bool force, bool *ok_out) {
    enum { R = DS41_SESSION_MAX_ROWS, D = 512, K = 128 };
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const bool tp_ok = (rowg[0].tp_world <= 1 && rowg[0].tp_head0 == 0) || ds41_tp_select_rows_on();
    if ((!force && !ds41_rows_step(DS41_ROWS_PUBLISH)) || !ds41_batch_rows() || !projected || !ds41_kv_source(il) ||
        DS4_N_HEAD_DIM != D || DS4_N_INDEXER_HEAD_DIM != K ||
        (ratio != 1u && ratio != 2u) || rows < 2u || rows > R || !tp_ok ||
        !ds41_kv_packed() || !ds41_f16_rows_exact(&rowg[0], m, l->indexer_attn_k, rows) ||
        !ds41_rows_own_state(rowg, rows, il)) return false;
    const uint32_t owner = ds41_kv_owner(il);
    ds4_gpu_tensor *scratch = ds41_publish_scratch();
    ds4_gpu_tensor *lat = scratch ? ds4_gpu_tensor_view(scratch, 0, (uint64_t)rows * D * sizeof(float)) : NULL;
    ds4_gpu_tensor *ik = scratch ? ds4_gpu_tensor_view(scratch, (uint64_t)R * D * sizeof(float),
                                                       (uint64_t)rows * K * sizeof(float)) : NULL;
    if (!lat || !ik) {
        ds4_gpu_tensor_free(lat);
        ds4_gpu_tensor_free(ik);
        return false;
    }
    uint32_t pos[R], rope_pos[R], src_row[2 * R], width[2 * R], dst_row[2 * R], n = 0;
    ds4_gpu_tensor *kept_kv[R], *kept_score[R], *dst[2 * R], *copy[2 * R];
    for (uint32_t i = 0; i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        pos[i] = r->pos;
        rope_pos[i] = r->pos + 1u >= ratio ? r->pos + 1u - ratio : 0u;
        kept_kv[i] = r->previous_kv[owner];
        kept_score[i] = r->previous_score[owner];
        if ((r->pos + 1u) % ratio) continue;
        const uint32_t last = (r->pos + 1u) / ratio - 1u;
        src_row[n] = R * D / K + i; width[n] = K; dst[n] = r->index_cache[owner]; dst_row[n] = last;
        copy[n++] = r->index_k;
        src_row[n] = i; width[n] = D; dst[n] = r->compressed[owner]; dst_row[n] = last;
        copy[n++] = r->latent;
    }
    const int pooled = ratio != 2u ? 1 :
        ds4_gpu_dsv41_pool2_sessions(b->latent, b->pool_kv, b->pool_score, kept_kv, kept_score, D, pos, rows);
    if (pooled == 0) {
        ds4_gpu_tensor_free(lat);
        ds4_gpu_tensor_free(ik);
        return false;
    }
    bool ok = pooled > 0;
    int packed = 0;
    if (ok && n &&
        DS41_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(lat, b->latent, m->map, m->size,
            l->attn_compressor_norm->abs_offset, D, rows, DS4_RMS_EPS), lat, D * rows) &&
        DS41_ROUNDED(ds41_f16_rows(ik, m, l->indexer_attn_k, lat, rows), ik, K * rows) &&
        ds41_norm_rows_rounded(ik, m, l->indexer_k_norm, rows) &&
        ds4_gpu_dsv41_rope_rows_at(ik, K, 1, rows, rope_pos, true, false) &&
        ds4_gpu_dsv41_rope_rows_at(lat, D, 1, rows, rope_pos, true, false)) {
        packed = 1;
        for (uint32_t off = 0; packed > 0 && off < n; off += DS4_GPU_BIND_ROWS_MAX) {
            const uint32_t chunk = n - off < DS4_GPU_BIND_ROWS_MAX ? n - off : DS4_GPU_BIND_ROWS_MAX;
            const int rc = ds4_gpu_core_quantize_pack_sessions(scratch, src_row + off, width + off,
                                                               dst + off, dst_row + off, copy + off, chunk);
            if (rc <= 0) packed = rc;
        }
    }
    if (packed < 0) ok = false;
    for (uint32_t i = 0; ok && n && packed == 0 && i < rows; i++)
        ok = (rowg[i].pos + 1u) % ratio != 0u || ds41_attention_publish_compressed(&rowg[i], m, l, il);
    ds4_gpu_tensor_free(lat);
    ds4_gpu_tensor_free(ik);
    for (uint32_t i = 0; i < rows; i++) rowg[i].publish_done = true;
    *ok_out = ok;
    if (ok && ds41_rows_step(DS41_ROWS_PUBLISH) && (ratio == 2u || packed > 0)) ds41_rows_step_ran(DS41_ROWS_PUBLISH);
    return true;
}

static DS4_MAYBE_UNUSED bool ds41_publish_rows(ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_model *m,
                              const ds4_layer_weights *l, uint32_t il, uint32_t rows, bool projected, bool *ok_out) {
    return ds41_publish_rows_ex(rowg, b, m, l, il, rows, projected, false, ok_out);
}

static uint32_t ds41_heads_rows_take(ds41_gpu_graph *rowg, uint32_t il, uint32_t rows) {
    if (!ds41_rows_step(DS41_ROWS_HEADS) || !ds41_batch_rows() || rows < 2u || rows > DS41_SESSION_MAX_ROWS ||
        rowg[0].tp_world > 1 || rowg[0].tp_head0 != 0 || rowg[0].tp_heads != DS4_N_HEAD ||
        !ds41_fuse(&rowg[0], "gather") || !ds41_fuse(&rowg[0], "reduceback") || ds41_fuse_check("back") ||
        !ds41_rows_own_state(rowg, rows, il)) return 0;
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    uint32_t taken = 0;
    for (uint32_t i = 0; i < rows; i++) {
        rowg[i].heads_rows = ratio && (rowg[i].pos + 1u) / ratio != 0u;
        taken += rowg[i].heads_rows;
    }
    return taken;
}

static uint32_t ds41_nax_heads_rows_take(ds41_gpu_graph *rowg, uint32_t il, uint32_t rows) {
    if (!ds41_attn_nax_on(&rowg[0]) || !ds41_batch_rows() || rows < 2u || rows > DS41_SESSION_MAX_ROWS ||
        !rowg[0].tp_heads || !ds41_fuse(&rowg[0], "gather") || !ds41_fuse(&rowg[0], "reduceback") ||
        ds41_fuse_check("back") || !ds41_rows_own_state(rowg, rows, il)) return 0;
    for (uint32_t i = 1; i < rows; i++)
        if (rowg[i].tp_heads != rowg[0].tp_heads || rowg[i].tp_head0 != rowg[0].tp_head0) return 0;
    for (uint32_t i = 0; i < rows; i++) rowg[i].heads_rows = true;
    return rows;
}

static bool ds41_heads_rows(ds41_gpu_graph *rowg, ds41_prefill_row *b, const ds4_model *m,
                            const ds4_layer_weights *l, uint32_t il, uint32_t rows, uint32_t *groups_out) {
    const uint32_t ratio = ds4_layer_compress_ratio(il);
    const uint32_t owner = il < 8 ? 0u : il < 14 ? 1u : il < 20 ? 2u : 3u;
    ds4_gpu_tensor *windows[DS41_SESSION_MAX_ROWS], *comps[DS41_SESSION_MAX_ROWS], *ids[DS41_SESSION_MAX_ROWS];
    uint32_t n_raw[DS41_SESSION_MAX_ROWS], start[DS41_SESSION_MAX_ROWS], comp_rows[DS41_SESSION_MAX_ROWS];
    uint32_t attended[DS41_SESSION_MAX_ROWS], row_of[DS41_SESSION_MAX_ROWS], pos[DS41_SESSION_MAX_ROWS], n = 0;
    for (uint32_t i = 0; i < rows; i++) {
        const ds41_gpu_graph *r = &rowg[i];
        if (!r->heads_rows) continue;
        const uint32_t n_comp = ratio ? (r->pos + 1u) / ratio : 0u;
        n_raw[n] = r->pos + 1u < 128u ? r->pos + 1u : 128u;
        start[n] = (r->pos + 1u - n_raw[n]) % 128u;
        comp_rows[n] = n_comp;
        attended[n] = n_comp < DS4_N_INDEXER_TOP_K ? n_comp : DS4_N_INDEXER_TOP_K;
        windows[n] = r->window[il];
        comps[n] = n_comp ? r->compressed[owner] : NULL;
        ids[n] = n_comp ? r->selected_comp : NULL;
        row_of[n] = i;
        pos[n++] = r->pos;
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (n && ds41_attn_nax_on(&rowg[0])) {
        const int nax_rc = ds4_gpu_dsv41_attention_nax_sessions(
            b->heads, m->map, m->size, l->attn_sinks->abs_offset + (uint64_t)rowg[0].tp_head0 * sizeof(float),
            b->q, windows, n_raw, 128u, start,
            comps, ds41_comp_format(), comp_rows, ids, attended,
            NULL, NULL, row_of, pos, rowg[0].tp_heads, n, ratio != 0, true);
        if (nax_rc != 0) {
            *groups_out = nax_rc > 0 ? 1u : 0u;
            if (nax_rc > 0 && ds41_rows_step(DS41_ROWS_HEADS)) ds41_rows_step_ran(DS41_ROWS_HEADS);
            return nax_rc > 0;
        }
    }
#endif
    bool can_gather_sessions = rowg[0].tp_world <= 1 && rowg[0].tp_head0 == 0 &&
        rowg[0].tp_heads == DS4_N_HEAD && ratio != 0;
    for (uint32_t k = 0; can_gather_sessions && k < n; k++)
        if (!comps[k] || !ids[k] || !attended[k]) can_gather_sessions = false;
    uint32_t groups = 0;
    const int rc = can_gather_sessions &&
        ds4_gpu_dsv41_reduce_heads_back_sessions(DS4_N_HEAD_DIM, DS4_N_HEAD, pos, n, ratio != 0) ?
        ds4_gpu_attention_decode_heads_gather_sessions_tensor(b->heads, m->map, m->size, l->attn_sinks->abs_offset,
            b->q, windows, n_raw, 128u, start, comps, ds41_comp_format(), comp_rows, ids, attended, row_of,
            DS4_N_HEAD, DS4_N_HEAD_DIM, n, &groups) : 0;
    ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
    *groups_out = rc > 0 ? groups : 0u;
    bool ok = rc > 0;
    for (uint32_t i = 0; rc == 0 && i < rows; i++) {
        ok = !rowg[i].heads_rows || ds41_attention_heads(&rowg[i], m, l, il);
        if (!ok) break;
    }
    if (rc > 0) ds41_rows_step_ran(DS41_ROWS_HEADS);
    return ok;
}

typedef struct {
    ds41_gpu_graph *rowg;
    const ds4_model *m;
    const ds4_layer_weights *l;
    uint32_t il;
    bool projected;
} ds41_taped_rows;

static bool ds41_attention_tape_row(void *ctx, uint32_t i) {
    ds41_taped_rows *t = ctx;
    t->rowg[i].rows_projected = t->projected;
    const bool ok = ds41_attention(&t->rowg[i], t->m, t->l, t->il, true);
    t->rowg[i].rows_projected = false;
    return ok;
}

static bool ds41_attention_taped(ds41_gpu_graph *rowg, const ds4_model *m, const ds4_layer_weights *l,
                                 uint32_t il, uint32_t rows, bool projected) {
    if (!ds41_batch_tapes() || rows < 2u || rows > DS41_SESSION_MAX_ROWS ||
        (ds41_index_source(il) && !projected) || !ds41_fuse(&rowg[0], "front") || !ds41_kv_packed() ||
        ds41_fuse_check("back") || !ds41_rows_own_state(rowg, rows, il)) return false;
    ds41_taped_rows taped = {rowg, m, l, il, projected};
    ds4_gpu_set_verify_concurrent(1);
    const bool replayed = ds4_rows_taped(rows, ds41_attention_tape_row, &taped) == DS4_ROWS_TAPED_REPLAYED;
    ds4_gpu_set_verify_concurrent(0);
    static bool said;
    if (replayed && !said) {
        said = true;
        fprintf(stderr, "ds4: V4.1's session batch records each row's attention and replays its %u rows "
                        "side by side\n", rows);
    }
    return replayed;
}

static bool ds41_session_rows_layer(ds41_gpu_graph *g, ds41_gpu_graph *rowg, ds41_prefill_row *b,
                                    const ds4_gpu_tensor *engram1, ds4_gpu_tensor *const *engram1_rows,
                                    const int *tokens, uint32_t rows, bool allow_nax_moe,
                                    const ds4_model *m, const ds4_layer_weights *l, uint32_t il) {
    ds4_gpu_tensor *engram0_rows[DS41_SESSION_MAX_ROWS] = {0};
    for (uint32_t i = 0; il == 1 && i < rows; i++) engram0_rows[i] = g->rows_view[i].engram_rows;
    bool ok = ds41_before_attention_rows(rowg, b, il == 1 ? b->engram_rows : engram1,
                                         il == 1 ? engram0_rows : engram1_rows, m, l, il, rows);
    const bool project_rows = l->attn_q_a->type == DS4_TENSOR_Q8_0 &&
        l->attn_kv->type == DS4_TENSOR_Q8_0 && l->attn_q_b->type == DS4_TENSOR_Q8_0;
    if (ok && project_rows)
        ok = ds41_qkv_project_rows(&rowg[0], b, m, l, rows);
    const bool norm_rows = ok && project_rows && ds41_fuse(&rowg[0], "qkv") &&
        ds4_gpu_core_qkv_rms_norm_rows_rbf16_tensor(b->qr, b->qr, m->map, m->size,
            l->attn_q_a_norm->abs_offset, (uint32_t)l->attn_q_a_norm->dim[0], b->kv, b->kv,
            l->attn_kv_a_norm->abs_offset, (uint32_t)l->attn_kv_a_norm->dim[0], rows, DS4_RMS_EPS) != 0;
    for (uint32_t i = 0; ok && project_rows && !norm_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        ok = ds41_fuse(r, "qkv") ?
            ds4_gpu_core_qkv_rms_norm_rbf16_tensor(r->qr, r->qr, m->map, m->size,
                l->attn_q_a_norm->abs_offset, (uint32_t)l->attn_q_a_norm->dim[0], r->kv, r->kv,
                l->attn_kv_a_norm->abs_offset, (uint32_t)l->attn_kv_a_norm->dim[0], DS4_RMS_EPS) != 0 :
            ds41_norm(r->qr, r->qr, m, l->attn_q_a_norm) && ds41_norm(r->kv, r->kv, m, l->attn_kv_a_norm);
    }
    const bool tp = rowg[0].tp_world > 1;
    const uint32_t q_dim = rowg[0].tp_heads * DS4_N_HEAD_DIM;
    if (ok && project_rows)
        ok = tp ? ds41_matmul_rows_batch(b->q, m, l->attn_q_b, b->qr, rowg[0].tp_head0 * DS4_N_HEAD_DIM,
                                         q_dim, rows) :
            ds41_matmul_batch(b->q, m, l->attn_q_b, b->qr, rows, true);
    bool attn_ok = true;
    const bool attn_rows = ok && project_rows && ds41_attention_rows(g, rowg, b, m, l, il, rows, &attn_ok);
    if (attn_rows) ok = attn_ok;
    bool projected_ok = true;
    const bool projected = ok && !attn_rows && project_rows && ds41_batch_rows() &&
        ds41_select_rows(b, m, l, il, rowg, rows, &projected_ok);
    if (projected) ok = projected_ok;
    const bool nax_rows = ds41_attn_nax_on(&rowg[0]);
    bool front_ok = true;
    const bool front_rows = ok && !attn_rows && project_rows &&
        ds41_front_rows_ex(rowg, b, il, rows, nax_rows, &front_ok);
    if (front_rows) ok = front_ok;
    bool publish_ok = true;
    const bool publish_rows = ok && !attn_rows && project_rows &&
        ds41_publish_rows_ex(rowg, b, m, l, il, rows, projected, nax_rows, &publish_ok);
    if (publish_rows) ok = publish_ok;
    uint32_t heads_taken = ok && !attn_rows && project_rows ? ds41_heads_rows_take(rowg, il, rows) : 0u;
    if (ok && !attn_rows && project_rows && !heads_taken && nax_rows)
        heads_taken = ds41_nax_heads_rows_take(rowg, il, rows);
    const bool heads_rows = heads_taken != 0u;
    const bool attn_done = front_rows && !ds41_index_source(il) && heads_taken == rows;
    const bool taped = ok && !attn_rows && !attn_done && project_rows &&
        ds41_attention_taped(rowg, m, l, il, rows, projected);
    for (uint32_t i = 0; ok && !attn_rows && !attn_done && i < rows; i++) {
        rowg[i].rows_projected = projected;
        ok = (taped || ((project_rows || ds41_attention_project(&rowg[i], m, l)) &&
                        ds41_attention(&rowg[i], m, l, il, true))) &&
            ds41_dspark_pair_save(&rowg[i], il, false);
        rowg[i].rows_projected = false;
    }
    uint32_t heads_groups = 0;
    if (ok && heads_rows) ok = ds41_heads_rows(rowg, b, m, l, il, rows, &heads_groups);
    for (uint32_t i = 0; i < rows; i++) rowg[i].front_done = rowg[i].heads_rows = rowg[i].publish_done = false;
    if (ok && tp) {
        const uint32_t group_heads = DS4_N_HEAD / DS4_N_OUT_GROUP;
        const uint32_t groups = rowg[0].tp_heads / group_heads, group0 = rowg[0].tp_head0 / group_heads;
        const bool seam_ffn_rows = !ds41_xseam(&rowg[0]) && ds41_fuse(&rowg[0], "seam") &&
            l->hc_ffn_fn->type == DS4_TENSOR_F16;
        const bool tp_out_rows = l->attn_output_a->type == DS4_TENSOR_Q8_0 &&
            l->attn_output_b->type == DS4_TENSOR_Q8_0;
        const bool attn_fold = tp_out_rows && seam_ffn_rows &&
            ds41_gate_rows_into_expand(g, &rowg[0], il, DS4_TP_GATE_ATTN, rows);
        ds4_gpu_tensor *attn_slot = attn_fold ? ds41_gate_rows_slot(g, il, DS4_TP_GATE_ATTN, rows) : b->block;
        ds4_gpu_tensor *attn_sum[2] = {NULL, NULL};
        if (tp_out_rows) {
            ok = attn_slot && ds41_tp_attn_out_rows(b->low, attn_slot, m, l, b->heads, group0, groups, q_dim, rows);
        } else {
            for (uint32_t i = 0; ok && i < rows; i++) ok = ds41_attention_output(&rowg[i], m, l);
        }
        ok = ok &&
            (attn_fold ? ds41_gate_rows_deferred(g, il, DS4_TP_GATE_ATTN, rows, attn_sum)
                       : ds41_sum_partial_batch(g, b->block, il, rows, DS4_TP_GATE_ATTN)) &&
            (attn_fold || (ds41_bf16(b->block, rows * DS4_N_EMBD) &&
                           ds41_steer(&rowg[0], b->block, il, rows, true)));
        if (attn_fold) ds4_gpu_tensor_free(attn_slot);
        const bool tp_ffn_rows = ok && seam_ffn_rows &&
            (attn_fold ? ds41_expand_rows_sum(b, b->after_attn, attn_sum, b->residual, b->attn_split, rows)
                       : DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->after_attn, b->block, b->residual,
                                                                     b->attn_split, DS4_N_EMBD, DS4_N_HC),
                                      b->after_attn, rows * DS4_N_EMBD * DS4_N_HC)) &&
            ds41_seam_rows(b, m, l, true, b->attn_split, 24u, rows);
        if (attn_fold && ok && !tp_ffn_rows) ok = ds41_gate_rows_materialize(b, attn_sum, rows);
        ds41_gate_rows_sums_free(attn_sum);
        for (uint32_t i = 0; ok && !tp_ffn_rows && i < rows; i++) ok = ds41_graph_after_attention(&rowg[i], m, l);
    }
    const bool out_rows = !tp && rows <= DS41_SESSION_MAX_ROWS && ds41_fused_decode(g, "outb") &&
        l->attn_output_a->type == DS4_TENSOR_Q8_0 && l->attn_output_b->type == DS4_TENSOR_Q8_0;
    bool expanded = false;
    if (ok && out_rows) {
        ok = ds41_attn_out_low_rows(b->low, m, l->attn_output_a->abs_offset, b->heads, rows);
        const bool fast_out_b = rows >= 6u && rows <= 8u && allow_nax_moe && !rowg[0].quality &&
            !rowg[0].steer.dirs && getenv("DS4_METAL_V41_TRACE") == NULL;
        if (ok && fast_out_b) {
            expanded = DS41_ROUNDED(ds4_gpu_matmul_q8_0_batch_rows_tensor(b->block, m->map, m->size,
                l->attn_output_b->abs_offset, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O, DS4_N_EMBD, b->low, rows),
                b->block, rows * DS4_N_EMBD) &&
                DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->after_attn, b->block, b->residual,
                    b->attn_split, DS4_N_EMBD, DS4_N_HC), b->after_attn, rows * DS4_N_EMBD * DS4_N_HC);
            ok = expanded;
        }
        if (ok && !expanded) {
            expanded = rows <= 8u && ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(b->after_attn, b->block,
                m->map, m->size, l->attn_output_b->abs_offset, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O,
                DS4_N_EMBD, b->low, b->residual, b->attn_split, DS4_N_EMBD, DS4_N_HC, rows);
        }
        if (ok && !expanded) {
            ok = ds41_matmul_batch(b->block, m, l->attn_output_b, b->low, rows, true);
            if (ok && rows > 8u) {
                expanded = ds41_steer(&rowg[0], b->block, il, rows, true) &&
                    DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->after_attn, b->block, b->residual,
                        b->attn_split, DS4_N_EMBD, DS4_N_HC), b->after_attn, rows * DS4_N_EMBD * DS4_N_HC);
                ok = expanded;
            }
        }
    }
    const bool ffn_seam_rows = ok && out_rows && expanded && ds41_fuse(&rowg[0], "seam") &&
        l->hc_ffn_fn->type == DS4_TENSOR_F16 && ds41_seam_rows(b, m, l, true, b->attn_split, 24u, rows);
    for (uint32_t i = 0; ok && !tp && !ffn_seam_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        if (out_rows) r->attn_expanded = expanded;
        ok = (out_rows || (ds41_attention_output(r, m, l) && ds41_steer(r, r->block, il, 1, true))) &&
            ds41_graph_after_attention(r, m, l);
    }
    const ds4_gpu_tensor *router16 = ds4_gpu_narrow_w16(m->map, l->ffn_gate_inp->abs_offset);
    const bool logits_rows = ok && (router16 ?
        ds4_gpu_matmul_bf16w_rows_tensor(b->route_logits, router16, DS4_N_EMBD, DS4_N_EXPERT, b->norm, rows) :
        ds4_gpu_narrow_has(m->map, l->ffn_gate_inp->abs_offset) &&
        ds41_narrow_rows(b->route_logits, m->map, l->ffn_gate_inp->abs_offset, DS4_N_EMBD,
                         DS4_N_EXPERT, b->norm, rows));
    bool rows_logits_made = logits_rows;
    for (uint32_t i = 0; ok && !logits_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        ok = router16 ? ds4_gpu_matmul_bf16w_tensor(r->route_logits, router16, DS4_N_EMBD, DS4_N_EXPERT, r->norm) != 0 :
                        ds41_matmul(r->route_logits, m, l->ffn_gate_inp, r->norm, false);
        rows_logits_made = ok;
    }
    const bool select_rows = ok && rows_logits_made && (
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        (ds4_dsv41_w10_on() &&
         ds4_gpu_dsv41_router_select_rows(b->selected, b->route_weights, b->route_probs, m->map, m->size,
             l->ffn_exp_probs_b->abs_offset, true, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_EXPERT_WEIGHT_SCALE,
             b->route_logits, rows) != 0) ||
#endif
        ds4_gpu_router_select_rows_tensor(b->selected, b->route_weights, b->route_probs, m->map, m->size,
            l->ffn_exp_probs_b->abs_offset, true, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_EXPERT_WEIGHT_SCALE,
            b->route_logits, rows));
    if (ok && !select_rows && rowg[0].held_encode) ok = false;
    for (uint32_t i = 0; ok && !select_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        ok = (rows_logits_made || (router16 ?
                  ds4_gpu_matmul_bf16w_tensor(r->route_logits, router16, DS4_N_EMBD, DS4_N_EXPERT, r->norm) :
                  ds41_matmul(r->route_logits, m, l->ffn_gate_inp, r->norm, false))) &&
            ds4_gpu_router_select_tensor(r->selected, r->route_weights, r->route_probs,
                m->map, m->size, l->ffn_exp_probs_b->abs_offset, 0, 0, (uint32_t)tokens[i],
                DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_EXPERT_WEIGHT_SCALE, 0, 0, true, false,
                r->route_logits);
    }
    const bool shared_here = !tp || ds41_tp_runs_shared(&rowg[0], il);
    const bool shared_rows = l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 && l->ffn_down_shexp->type == DS4_TENSOR_Q8_0;
    const bool mid_rows = ok && shared_here && shared_rows && ds41_fuse(&rowg[0], "rmid") &&
        ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(b->shared_mid, m->map, m->size,
            l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset, DS4_N_EMBD, DS4_N_FF_EXP, b->norm,
            DS4_SWIGLU_CLAMP_EXP, rows) != 0;
    if (mid_rows) {
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: V4.1's verify rows run the shared expert's gate, up and SwiGLU in one dispatch\n");
        }
    }
    if (ok && shared_here && shared_rows && !mid_rows)
        ok = ds41_matmul_batch(b->shared_gate, m, l->ffn_gate_shexp, b->norm, rows, true) &&
            ds41_matmul_batch(b->shared_up, m, l->ffn_up_shexp, b->norm, rows, true) &&
            DS41_ROUNDED(ds4_gpu_swiglu_tensor(b->shared_mid, b->shared_gate, b->shared_up,
                rows * DS4_N_FF_EXP, DS4_SWIGLU_CLAMP_EXP, 1.0f), b->shared_mid, rows * DS4_N_FF_EXP);
    for (uint32_t i = 0; ok && shared_here && !shared_rows && i < rows; i++)
        ok = ds41_shared_mid(&rowg[i], m, l) &&
            ds41_matmul(rowg[i].shared, m, l->ffn_down_shexp, rowg[i].shared_mid, true);
    uint64_t gate_row = 0, down_row = 0;
    if (ok) ok = tensor_nbytes(l->ffn_gate_exps->type, DS4_N_EMBD, &gate_row) &&
        tensor_nbytes(l->ffn_down_exps->type, DS4_N_FF_EXP, &down_row);
    const bool shared_owner = tp && ds41_tp_shared_owner(&rowg[0]);
    const bool ffn_fold = ok && shared_owner && ds41_gate_rows_into_expand(g, &rowg[0], il, DS4_TP_GATE_FFN, rows);
    ds4_gpu_tensor *ffn_sum[2] = {NULL, NULL};
    ds4_gpu_tensor *slot = ffn_fold ? ds41_gate_rows_slot(g, il, DS4_TP_GATE_FFN, rows) : b->block;
    const char *fused_exp_env = getenv("DS4_V41_FUSED_FFN_EXPAND");
    const bool fused_exp_on = !(fused_exp_env && strcmp(fused_exp_env, "0") == 0);
    const bool q2_exps = l->ffn_gate_exps->type == DS4_TENSOR_IQ2_XXS &&
        l->ffn_up_exps->type == DS4_TENSOR_IQ2_XXS && l->ffn_down_exps->type == DS4_TENSOR_Q2_K;
    int routed_rows = 0;
    bool shared_done = false;
    bool ffn_expanded = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (ok && !routed_rows && allow_nax_moe && rows >= 9u && !rowg[0].streaming && !rowg[0].quality &&
        ds41_core_moe_mm_try(b->routed, b, m, l, gate_row, down_row, rows, tp, il))
        routed_rows = 1;
    const char *tiled_env = getenv("DS4_V41_BATCH_MOE_TILED");
    uint32_t tiled_min = UINT32_MAX;
    if (tiled_env && tiled_env[0]) {
        const int v = atoi(tiled_env);
        if (v == 1) tiled_min = 12u;
        else if (v >= 2) tiled_min = (uint32_t)v;
    }
    if (ok && !routed_rows && rows >= tiled_min && rows <= DS41_SESSION_MAX_ROWS && !rowg[0].streaming &&
        !rowg[0].quality && q2_exps) {
        const bool tiled_shared = shared_here && shared_rows;
        const bool tiled_expand = tiled_shared && !tp && fused_exp_on &&
            !rowg[0].steer.dirs && getenv("DS4_METAL_V41_TRACE") == NULL;
        if (ds4_gpu_dsv41_moe_tiled(b->routed, b->mid, b->experts, m->map, m->size,
                l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
                DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, il, b->norm, rows,
                tiled_shared ? l->ffn_down_shexp->abs_offset : UINT64_MAX,
                tiled_shared ? b->shared_mid : NULL, tiled_shared ? b->shared : NULL,
                tiled_expand ? b->after_attn : NULL, tiled_expand ? b->ffn_split : NULL,
                tiled_expand ? b->residual : NULL)) {
            routed_rows = 1;
            shared_done = tiled_shared;
            ffn_expanded = tiled_expand;
        }
    }
#endif
    const bool spair = ok && !routed_rows && slot && mid_rows && (!tp || shared_owner) &&
        !rowg[0].streaming && ds41_fuse(&rowg[0], "spair") && q2_exps &&
        ds4_gpu_routed_moe_shared_down_q8_0_rows_next(b->shared, m->map, m->size, l->ffn_down_shexp->abs_offset,
            DS4_N_FF_EXP, DS4_N_EMBD, b->shared_mid, rows);
    if (spair && !tp) ds4_gpu_core_store_bf16_begin();
    const int spair_rows = spair ?
        ds4_gpu_routed_moe_rows_tensor(slot, b->gate, b->up, b->mid, b->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, b->norm, b->shared, il, true, rows) : 0;
    if (spair && !tp && !ds4_gpu_core_store_bf16_end() && spair_rows) ok = ds41_bf16(b->block, rows * DS4_N_EMBD);
    if (spair_rows) {
        routed_rows = spair_rows;
        shared_done = true;
    }
    if (ok && shared_here && shared_rows && !shared_done)
        ok = ds41_matmul_batch(b->shared, m, l->ffn_down_shexp, b->shared_mid, rows, true);
    if (!routed_rows && ok && !rowg[0].streaming && !q2_exps && rows >= 2u) {
        routed_rows = ds4_gpu_core_moe_tiled_tensor(b->routed, b->mid, m->map, m->size,
            l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
            l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, il, b->norm, rows, DS4_GPU_MOE_SUM_F32);
    }
    if (!routed_rows && ok && !rowg[0].streaming)
        routed_rows = ds4_gpu_routed_moe_rows_tensor(b->routed, b->gate, b->up, b->mid, b->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, b->norm, NULL, il, true, rows);
    for (uint32_t i = 0; ok && !routed_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        ok = ds4_gpu_routed_moe_one_tensor(r->routed, r->gate, r->up, r->mid, r->experts,
            m->map, m->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, r->selected, r->route_weights,
            DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_SWIGLU_CLAMP_EXP, r->norm, NULL, il, !r->streaming) != 0;
    }
    const bool fused_ffn_expand = fused_exp_on && !ffn_expanded &&
        !ffn_fold && !spair_rows && (!tp || !shared_owner) &&
        !rowg[0].steer.dirs && getenv("DS4_METAL_V41_TRACE") == NULL;
    if (ok && tp && shared_owner) {
        ok = slot && (spair_rows ||
                      (shared_here ? ds4_gpu_add_tensor(slot, b->routed, b->shared, rows * DS4_N_EMBD) :
                                     ds4_gpu_tensor_copy(slot, 0, b->routed, 0,
                                                         (uint64_t)rows * DS4_N_EMBD * sizeof(float)))) &&
            (ffn_fold ? ds41_gate_rows_deferred(g, il, DS4_TP_GATE_FFN, rows, ffn_sum)
                      : ds41_sum_partial_batch(g, b->block, il, rows, DS4_TP_GATE_FFN)) &&
            (ffn_fold || ds41_bf16(b->block, rows * DS4_N_EMBD));
    } else if (ok && ffn_expanded) {
    } else if (ok && fused_ffn_expand) {
        if (tp) ok = ds41_sum_partial_batch(g, b->routed, il, rows, DS4_TP_GATE_FFN);
        if (ok) {
            ds4_gpu_core_store_bf16_begin();
            const bool rc = ds4_gpu_hc_expand_add_split_tensor(b->residual, b->routed, b->shared,
                b->after_attn, b->ffn_split, DS4_N_EMBD, DS4_N_HC) != 0;
            ffn_expanded = rc && ds4_gpu_core_store_bf16_end();
            if (!ffn_expanded)
                ok = DS41_ROUNDED(ds4_gpu_add_tensor(b->block, b->routed, b->shared, rows * DS4_N_EMBD),
                                  b->block, rows * DS4_N_EMBD);
        }
    } else if (ok && tp) {
        ok = ds41_sum_partial_batch(g, b->routed, il, rows, DS4_TP_GATE_FFN) &&
            DS41_ROUNDED(ds4_gpu_add_tensor(b->block, b->routed, b->shared, rows * DS4_N_EMBD),
                         b->block, rows * DS4_N_EMBD);
    } else if (ok && !spair_rows) {
        ok = DS41_ROUNDED(ds4_gpu_add_tensor(b->block, b->routed, b->shared, rows * DS4_N_EMBD),
                          b->block, rows * DS4_N_EMBD);
    }
    if (ffn_fold) ds4_gpu_tensor_free(slot);
    if (ok && !ffn_fold && !ffn_expanded) ok = ds41_steer(&rowg[0], b->block, il, rows, false);
    if (ok && !ffn_expanded) ok = ffn_fold ? ds41_expand_rows_sum(b, b->residual, ffn_sum, b->after_attn, b->ffn_split, rows)
                          : DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->residual, b->block, b->after_attn,
                                b->ffn_split, DS4_N_EMBD, DS4_N_HC), b->residual, rows * DS4_N_EMBD * DS4_N_HC);
    ds41_gate_rows_sums_free(ffn_sum);
    for (uint32_t i = 0; ok && i < rows; i++) ok = ds41_trace(&rowg[i], il, "row");
    if (ok) ok = ds41_hash_stream(b->residual, rows, il, rowg[0].pos);
    return ok;
}

static double g_ds41_rows_clock[3];
static double g_ds41_rows_table0_wait;
static bool g_ds41_tp_block_defer, g_ds41_tp_block_open;

static bool ds41_engram_read_profiled(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_DIST_DECODE_PROFILE") != NULL;
    return on;
}

static void ds41_engram_read_note(double ms, int rows) {
    static double total_ms;
    static uint32_t steps;
    total_ms += ms;
    if (++steps % 64u) return;
    fprintf(stderr, "ds4: dist decode profile: batch engram read=%.3f ms a step over 64 steps, %d rows the last\n",
            total_ms / 64.0, rows);
    total_ms = 0.0;
}

static bool ds41_batch_table1_write(ds41_gpu_graph *const *graphs, ds41_gpu_graph *g, int count,
                                    uint32_t staged_rows, float (*engram)[2][DS4_ENGRAM_COLS * DS4_ENGRAM_DIM],
                                    float (*table1_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM],
                                    ds4_gpu_tensor *engram1) {
    if (!ds4_engram_reader_wait(g->engram_reader, 1)) return false;
    const uint64_t row_bytes = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float);
    for (int i = 0; i < count; i++) {
        float *rows = engram && (uint32_t)i < staged_rows ? engram[i][1] : graphs[i]->rows[1];
        memcpy(rows, table1_rows[i], row_bytes);
        if (!ds4_gpu_tensor_write_unwaited(engram1, (uint64_t)i * row_bytes, rows, row_bytes)) return false;
    }
    return true;
}

static bool ds41_batch_table0_write(ds41_gpu_graph *const *graphs, ds41_gpu_graph *g, int count,
                                    uint32_t staged_rows, float (*engram)[2][DS4_ENGRAM_COLS * DS4_ENGRAM_DIM],
                                    float (*table0_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM]) {
    const double wait_at = now_sec();
    const bool taken = ds4_engram_reader_wait(g->engram_reader, 0);
    g_ds41_rows_table0_wait = now_sec() - wait_at;
    if (!taken) return false;
    const uint64_t row_bytes = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float);
    for (int i = 0; i < count; i++) {
        float *rows = engram && (uint32_t)i < staged_rows ? engram[i][0] : graphs[i]->rows[0];
        memcpy(rows, table0_rows[i], row_bytes);
        if (!ds4_gpu_tensor_write_unwaited(g->rows_view[i].engram_rows, 0, rows, row_bytes)) return false;
    }
    return true;
}

static bool ds41_engram_batch_overlap_on(void) {
    const char *v = getenv("DS4_V41_ENGRAM_BATCH_OVERLAP");
    return !(v && strcmp(v, "0") == 0);
}

static bool ds41_engram_same_table(const ds4_engram_table *a, const ds4_engram_table *b,
                                   bool allow_diff_fd) {
    if (!a || !b || a->offset != b->offset || a->rows != b->rows) return false;
    if (a->remote || b->remote)
        return a->remote && a->remote == b->remote && a->remote_table == b->remote_table;
    if (a->fd < 0 || b->fd < 0) return false;
    if (a->fd == b->fd) return true;
    if (!allow_diff_fd) return false;
    struct stat sa, sb;
    return fstat(a->fd, &sa) == 0 && fstat(b->fd, &sb) == 0 &&
        sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static void ds41_engram_batch_tables_match(ds41_gpu_graph *const *graphs, int count,
                                           bool same_gpu[2], bool same_cpu[2]) {
    const bool allow_diff_fd = ds41_engram_batch_overlap_on();
    same_gpu[0] = same_gpu[1] = true;
    same_cpu[0] = same_cpu[1] = true;
    for (int i = 0; i < count; i++) {
        for (unsigned table = 0; table < 2u; table++) {
            const ds4_engram_table *t0 = &graphs[0]->table[table];
            const ds4_engram_table *ti = &graphs[i]->table[table];
            const bool local_ok = !graphs[i]->streaming && ti->fd >= 0 && !ti->remote;
            same_gpu[table] = same_gpu[table] && local_ok &&
                (i == 0 || ds41_engram_same_table(t0, ti, true));
            same_cpu[table] = same_cpu[table] &&
                (i == 0 ? (ti->fd >= 0 || ti->remote != NULL)
                        : ds41_engram_same_table(t0, ti, allow_diff_fd));
        }
    }
}

static bool ds41_tp_session_rows_on(void) {
    const char *v = getenv("DS4_V41_TP_SESSION_ROWS");
    return !(v && strcmp(v, "0") == 0);
}

static bool ds41_step_batch_uses_session_rows(ds41_gpu_graph *const *graphs, int count,
                                              uint32_t prefill_rows, bool same_session_rows) {
    if (!graphs || count < 2 || count > DS41_SESSION_MAX_ROWS) return false;
    const uint32_t rows = (uint32_t)count;
    if (!(prefill_rows <= 1u || (same_session_rows && prefill_rows == rows)) ||
        getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") != NULL)
        return false;
    const bool tp_rows = same_session_rows && prefill_rows == rows;
    const bool tp_session_rows = ds41_tp_session_rows_on();
    for (int i = 0; i < count; i++) {
        if (!graphs[i]) return false;
        if (graphs[i]->tp_world <= 1u) continue;
        if (tp_rows) continue;
        if (!tp_session_rows || graphs[i]->tp_logits_half ||
            graphs[i]->tp_world != graphs[0]->tp_world ||
            graphs[i]->tp_rank != graphs[0]->tp_rank ||
            graphs[i]->tp_head0 != graphs[0]->tp_head0 ||
            graphs[i]->tp_heads != graphs[0]->tp_heads ||
            graphs[i]->tp_head_unread != graphs[0]->tp_head_unread)
            return false;
    }
    return true;
}

static bool ds41_graph_step_batch_impl_ex(ds41_gpu_graph *const *graphs, const int *tokens, int count,
                                          uint32_t prefill_rows, bool same_session_rows, bool packed_spans,
                                          ds4_gpu_tensor *row_logits, const float *input_hc,
                                          const ds4_model *model, const ds4_weights *weights,
                                          bool want_argmax, bool *argmax_done) {
    if (argmax_done) *argmax_done = false;
    if (!graphs || !tokens || count < 2 || count > DS41_SESSION_MAX_ROWS ||
        prefill_rows > (uint32_t)count) return false;
    ds41_gpu_graph *g = ds41_batch_workspace(graphs, count);
    if (!g) return false;
    const uint32_t first_layer = graphs[0]->layer_start, last_layer = graphs[0]->layer_end;
    for (int i = 1; i < count; i++)
        if (graphs[i]->layer_start != first_layer || graphs[i]->layer_end != last_layer) return false;
    if (first_layer != 0u && !input_hc) return false;
    const bool sliced = first_layer != 0u || last_layer + 1u != DS4_N_LAYER;
    const uint32_t rows = (uint32_t)count;
    const bool prefill_only = prefill_rows == rows;
    uint32_t staged_rows = prefill_rows;
    for (int i = 1; packed_spans && i < count; i++) if (graphs[i] == graphs[i - 1]) {
        staged_rows = rows;
        break;
    }
    const bool shared_owner = ds41_tp_shared_owner(g);
    const bool was_session_batch_rows = g_ds41_session_batch_rows;
    g_ds41_session_batch_rows = true;
    ds41_prefill_row active = {0};
    ds4_engram_history history[DS41_SESSION_MAX_ROWS];
    uint32_t positions[DS41_SESSION_MAX_ROWS];
    float (*engram)[2][DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] = staged_rows > 1 ?
        malloc(staged_rows * sizeof(*engram)) : NULL;
    ds4_gpu_tensor *queries[DS41_SESSION_MAX_ROWS] = {0};
    ds4_gpu_tensor *heads[DS41_SESSION_MAX_ROWS] = {0};
    bool ok = rows <= g->prefill_cap && (staged_rows <= 1 || engram);
#define DS41_SESSION_VIEW(name, width) \
    if (ok) ok = (active.name = ds4_gpu_tensor_view(g->batch.name, 0, \
        (uint64_t)rows * (width) * sizeof(float))) != NULL;
    DS41_PREFILL_ROWS(DS41_SESSION_VIEW)
#undef DS41_SESSION_VIEW
    const uint64_t head_bytes = (uint64_t)g->tp_heads * DS4_N_HEAD_DIM * sizeof(float);
    for (int i = 0; ok && i < count; i++) {
        queries[i] = ds4_gpu_tensor_view(g->batch.q, (uint64_t)i * head_bytes, head_bytes);
        heads[i] = ds4_gpu_tensor_view(g->batch.heads, (uint64_t)i * head_bytes, head_bytes);
        ok = queries[i] && heads[i];
    }
    g_ds41_rows_clock[0] = now_sec();
    g_ds41_rows_table0_wait = 0.0;
    const float initial_pre[] = {1, 0, 0, 0};
    const bool held = graphs[0]->held_encode;
    const bool tp_rows = same_session_rows && prefill_rows == rows;
    const bool session_rows = ds41_step_batch_uses_session_rows(graphs, count, prefill_rows, same_session_rows);
    const bool rows_setup = !held && session_rows && ds41_fuse(graphs[0], "rowsetup");
    const bool embed_rows = rows_setup && !input_hc &&
        (tp_rows || ds41_rows_step(DS41_ROWS_EMBED) || ds41_attn_nax_on(graphs[0]));
    uint32_t row_ids[DS41_SESSION_MAX_ROWS][2][DS4_ENGRAM_COLS];
    for (int i = 0; ok && i < count; i++) {
        ds41_gpu_graph *s = graphs[i];
        const bool continued = i > 0 && (packed_spans ? s == graphs[i - 1] : (uint32_t)i < prefill_rows);
        positions[i] = continued ? positions[i - 1] + 1u : s->pos;
        history[i] = continued ? history[i - 1] : s->history;
        if (held) continue;
        const ds4_engram_shape shape = ds4_engram_layout_shape(&s->engram);
        ok = ds4_engram_hash(&shape, history[i].tail, DS4_ENGRAM_NGRAM - 1, &tokens[i], NULL, 1, &row_ids[i][0][0]);
        if (ok && !input_hc) ok = ds4_gpu_tensor_write(g->rows_view[i].pre, 0, initial_pre, sizeof(initial_pre)) &&
            (embed_rows || ds4_gpu_embed_token_hc_tensor(g->rows_view[i].residual, model->map, model->size,
                weights->token_embd->abs_offset, DS4_N_VOCAB, (uint32_t)tokens[i], DS4_N_EMBD, DS4_N_HC));
    }
    if (ok && embed_rows) ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, tokens, rows * sizeof(int)) != 0;
    if (ok && (held || embed_rows))
        ok = !input_hc && ds4_gpu_embed_tokens_hc_tensor(active.residual, g->prefill_tokens, model->map, model->size,
            weights->token_embd->abs_offset, DS4_N_VOCAB, rows, DS4_N_EMBD, DS4_N_HC) != 0;
    if (ok && embed_rows && !tp_rows && ds41_rows_step(DS41_ROWS_EMBED)) ds41_rows_step_ran(DS41_ROWS_EMBED);
    if (ok && input_hc) ok = ds41_slice_rows_in(g, input_hc, rows);
    bool same_gpu_table[2], same_cpu_table[2];
    ds41_engram_batch_tables_match(graphs, count, same_gpu_table, same_cpu_table);
    const ds41_engram_gpu_table *gpu_slot[2] = {NULL, NULL};
    bool gpu_ok[2] = {false, false};
    if (ok && ds41_engram_gpu_scratch_ok(g)) {
        for (unsigned table = 0; table < 2u; table++) {
            if (!ds41_graph_owns_engram(graphs[0], table) || !same_gpu_table[table]) continue;
            gpu_slot[table] = ds41_engram_gpu_for(model, &graphs[0]->table[table], table, 0u, false);
            gpu_ok[table] = gpu_slot[table] != NULL;
        }
    }
    const bool cpu_need[2] = {ds41_graph_owns_engram(graphs[0], 0) && !gpu_ok[0],
                              ds41_graph_owns_engram(graphs[0], 1) && !gpu_ok[1]};
    const bool overlap_base = ok && !held && g->engram_reader;
    const bool overlap_table0 = overlap_base && same_cpu_table[0] && rows_setup && first_layer == 0u && cpu_need[0];
    const bool overlap_table1 = overlap_base && same_cpu_table[1] && first_layer < 14u && cpu_need[1];
    const bool need_batch_rows = ok && !held &&
        ((cpu_need[0] && same_cpu_table[0]) || (cpu_need[1] && same_cpu_table[1]));
    float (*batch_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] = need_batch_rows ?
        malloc((size_t)count * (overlap_table1 ? 2u : 1u) * sizeof(*batch_rows)) : NULL;
    float (*const table0_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] = overlap_table0 ? batch_rows : NULL;
    float (*const table1_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] =
        overlap_table1 && batch_rows ? batch_rows + count : NULL;
    if (overlap_table1 && !batch_rows) ok = false;
    if (table0_rows || table1_rows) {
        uint32_t flat[2][DS41_SESSION_MAX_ROWS * DS4_ENGRAM_COLS];
        for (int i = 0; i < count; i++)
            for (unsigned table = 0; table < 2; table++)
                memcpy(&flat[table][(size_t)i * DS4_ENGRAM_COLS], row_ids[i][table], sizeof(row_ids[i][table]));
        const bool owned[2] = {table0_rows != NULL, table1_rows != NULL};
        const uint32_t *const ids[2] = {flat[0], flat[1]};
        float *const out[2] = {table0_rows ? &table0_rows[0][0] : NULL, table1_rows ? &table1_rows[0][0] : NULL};
        ok = ds4_engram_reader_start(g->engram_reader, graphs[0]->table, owned, ids, (size_t)count, out);
    }
    const bool table0_started = table0_rows && ok;
    const bool table1_started = table1_rows && ok;
    bool table0_written = false, table1_written = false;
    const double engram_read_at = ds41_engram_read_profiled() ? now_sec() : 0.0;
    for (unsigned table = 0; ok && !held && table < 2; table++) {
        if (!cpu_need[table] || (table ? table1_started : table0_started)) continue;
        const bool use_batch = batch_rows != NULL && same_cpu_table[table] && !table0_started;
        uint32_t flat[DS41_SESSION_MAX_ROWS * DS4_ENGRAM_COLS];
        for (int i = 0; use_batch && i < count; i++)
            memcpy(&flat[(size_t)i * DS4_ENGRAM_COLS], row_ids[i][table], sizeof(row_ids[i][table]));
        if (use_batch)
            ok = ds4_engram_read_batch(&graphs[0]->table[table], flat, (size_t)count, DS4_ENGRAM_COLS,
                                       &batch_rows[0][0]);
        for (int i = 0; ok && i < count; i++) {
            ds41_gpu_graph *s = graphs[i];
            float (*disk_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] =
                engram && (uint32_t)i < staged_rows ? engram[i] : s->rows;
            if (use_batch) memcpy(disk_rows[table], batch_rows[i], sizeof(batch_rows[i]));
            else ok = ds4_engram_read_batch(&s->table[table], row_ids[i][table], 1, DS4_ENGRAM_COLS,
                                            disk_rows[table]);
        }
    }
    if (!table0_started && !table1_started) free(batch_rows);
    if (engram_read_at > 0.0) ds41_engram_read_note((now_sec() - engram_read_at) * 1000.0, count);
    if (ok && !held && !embed_rows) ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, tokens, rows * sizeof(int));
    if (ok && !held && g->engram_inv && ds4_gpu_tensor_bytes(g->engram_inv) >= sizeof(uint32_t)) {
        const uint32_t zero = 0u;
        ok = ds4_gpu_tensor_write(g->engram_inv, 0, &zero, sizeof(zero)) != 0;
    }
    const uint64_t engram_row_bytes = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float);
    ds4_gpu_tensor *engram1 = ok ? ds4_gpu_tensor_view(g->engram_prefetch, 0, rows * engram_row_bytes) : NULL;
    ok = ok && engram1 && ds4_gpu_tensor_bytes(g->engram_prefetch) >= rows * engram_row_bytes;
    for (int i = 0; ok && !held && i < count; i++) {
        ds41_gpu_graph *s = graphs[i];
        const bool own = engram && (uint32_t)i < staged_rows;
        ok = (table0_started || !cpu_need[0] ||
              ds4_gpu_tensor_write(g->rows_view[i].engram_rows, 0, own ? engram[i][0] : s->rows[0],
                                   sizeof(s->rows[0]))) &&
            (table1_started || !cpu_need[1] ||
             ds4_gpu_tensor_write(engram1, (uint64_t)i * engram_row_bytes, own ? engram[i][1] : s->rows[1],
                                  sizeof(s->rows[1])));
    }
    ds4_gpu_tensor *const engram0 = active.engram_rows;
    for (unsigned table = 0; ok && table < 2u; table++) {
        if (!gpu_ok[table]) continue;
        if (!held) {
            uint32_t flat[DS41_SESSION_MAX_ROWS * DS4_ENGRAM_COLS];
            for (int i = 0; i < count; i++)
                memcpy(&flat[(size_t)i * DS4_ENGRAM_COLS], row_ids[i][table], sizeof(row_ids[i][table]));
            ok = ds4_gpu_tensor_write(g->engram_kv, (uint64_t)table * DS41_ENGRAM_IDS_SLOT_BYTES,
                                      flat, (uint64_t)rows * DS4_ENGRAM_COLS * sizeof(uint32_t)) != 0;
        }
        if (ok) ok = ds41_engram_gpu_dispatch(table == 0u ? engram0 : engram1, g->engram_inv, g->engram_kv,
                                              table, gpu_slot[table], rows);
    }
    if ((sliced || held) && !session_rows) ok = false;
    ds41_gpu_graph *rowg = session_rows ? malloc((size_t)count * sizeof(*rowg)) : NULL;
    ds4_gpu_tensor *engram1_rows[DS41_SESSION_MAX_ROWS] = {0};
    if (session_rows && !rowg) ok = false;
    for (int i = 0; ok && session_rows && i < count; i++) {
        ds41_gpu_graph *r = &rowg[i];
        *r = *graphs[i];
        r->pos = positions[i];
#define DS41_SESSION_ROW(name, width) r->name = g->rows_view[i].name;
        DS41_PREFILL_ROWS(DS41_SESSION_ROW)
#undef DS41_SESSION_ROW
        if (r->tp_world > 1) {
            r->q = queries[i];
            r->heads = heads[i];
        }
        r->attn_expanded = r->shared_down_deferred = r->moe_block_done = r->expand_pending = false;
        r->attn_sum[0] = r->attn_sum[1] = r->ffn_sum[0] = r->ffn_sum[1] = NULL;
        r->expand_sum[0] = r->expand_sum[1] = NULL;
        r->defer_pre = true;
        engram1_rows[i] = ds4_gpu_tensor_view(engram1, (uint64_t)i * engram_row_bytes, engram_row_bytes);
        ok = engram1_rows[i] != NULL;
    }
    if (ok && session_rows) ds41_rows_steps_say(count);
    const char *rows_flush_env = getenv("DS4_METAL_V41_ROWS_FLUSH");
    const bool rows_flush_set = rows_flush_env && rows_flush_env[0];
    int flush_every = rows_flush_set ? atoi(rows_flush_env) : 4;
    if (flush_every < 0) flush_every = 0;
    uint32_t il = first_layer;
    g_ds41_rows_clock[1] = now_sec();
    const bool tp_block = ok && session_rows && g->tp_world > 1 && g_tp_block_ctx &&
        g->tp_batch_out && g->tp_batch_in && ds4_tp_rows_take_flag_gate(rows);
    if (tp_block) {
        uint32_t block_slots[DS4_TP_GATES_PER_LAYER * DS4_MAX_LAYER];
        const uint32_t n_slots = ds4_tp_window_slots(first_layer, last_layer - first_layer + 1u,
                                                     ds41_tp_both_gates, block_slots);
        ok = ds4_tp_batch_block_begin(g_tp_block_ctx, rows, block_slots, n_slots, DS4_TP_BLOCK_WHOLE_ROWS) != 0;
        if (!ok) fprintf(stderr, "ds4: V4.1 tensor verify window setup failed (%u rows)\n", rows);
    }
    const bool rows_flag_gates = g->tp_batch_out && g->tp_batch_in && ds4_tp_rows_take_flag_gate(rows);
    const bool w10_rows_coalesce = ds4_dsv41_w10_on() && !rows_flush_set && g->tp_world <= 1 && !rows_flag_gates;
    bool defer_table0 = table0_started && g->tp_world <= 1 && !rows_flag_gates &&
        !g->streaming && !g->quality && ds4_gpu_commands_active() &&
        getenv("DS4_METAL_SYNC") == NULL && getenv("DS4_METAL_PROFILE") == NULL &&
        getenv("DS4_GPU_DUMP") == NULL && getenv("DS4_METAL_TIMELINE") == NULL &&
        getenv("DS4_METAL_V41_TRACE") == NULL && getenv("DS4_METAL_V41_HASH_STREAM") == NULL &&
        getenv("DS4_V41_FUSE_CHECK") == NULL;
    for (int i = 0; defer_table0 && i < count; i++)
        if (graphs[i]->streaming || graphs[i]->quality || graphs[i]->steer.dirs)
            defer_table0 = false;
    for (; ok && session_rows && il <= last_layer; il++) {
        if (table0_started && !table0_written && il == 1u && !defer_table0) {
            ok = ds41_batch_table0_write(graphs, g, count, staged_rows, engram, table0_rows);
            table0_written = true;
            if (!ok) break;
        }
        if (table1_started && !table1_written && il == 14u) {
            ok = ds41_batch_table1_write(graphs, g, count, staged_rows, engram, table1_rows, engram1);
            table1_written = true;
            if (!ok) break;
        }
        if (rows_flag_gates)
            ds41_gate_prefetch_plans(graphs[0], model, weights, il, true,
                                     (!prefill_only || row_logits) && last_layer + 1u == DS4_N_LAYER &&
                                     !graphs[0]->tp_head_unread);
        const bool allow_nax_moe = (packed_spans || same_session_rows) && !g_ds41_wide_exact_sampling;
        ok = ds41_session_rows_layer(g, rowg, &active, engram1, engram1_rows, tokens, rows, allow_nax_moe,
                                     model, &weights->layer[il], il);
        const bool table0_commit = table0_started && il == 0u && (g->tp_world <= 1 || rows_flag_gates);
        const bool want_commit = w10_rows_coalesce
            ? ((table0_started || table1_started)
                ? (table0_commit || (table1_started && il == 13u) || (!table1_started && il == first_layer + 19u))
                : (il == first_layer + 3u || il == first_layer + 19u))
            : (table0_commit || ds4_core_commit_after(il, first_layer, (uint32_t)flush_every));
        if (ok && il < last_layer && want_commit) {
            if (defer_table0 && !table0_written && il >= 1u) {
                ok = ds41_batch_table0_write(graphs, g, count, staged_rows, engram, table0_rows);
                table0_written = true;
            }
            if (ok) ok = ds4_gpu_commit_point() != 0;
        }
    }
    if (ok && defer_table0 && !table0_written && last_layer >= 1u) {
        ok = ds41_batch_table0_write(graphs, g, count, staged_rows, engram, table0_rows);
        table0_written = true;
    }
    if (tp_block && g_ds41_tp_block_defer) {
        g_ds41_tp_block_open = true;
        if (ok) ok = ds4_gpu_commit_point() != 0;
    } else if (tp_block) {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        if (!ds4_tp_batch_block_end(g_tp_block_ctx)) {
            fprintf(stderr, "ds4: V4.1 tensor verify window did not close (%u rows)\n", rows);
            ok = false;
        }
        if (ok && !ds4_gpu_begin_commands()) ok = false;
    }
    g_ds41_rows_clock[2] = now_sec();
    for (; ok && !session_rows && il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &weights->layer[il];
        if (table1_started && !table1_written && il == 14u) {
            ok = ds41_batch_table1_write(graphs, g, count, staged_rows, engram, table1_rows, engram1);
            table1_written = true;
            if (!ok) break;
        }
        active.engram_rows = il == 14 ? engram1 : engram0;
        if (ok) ok = ds41_before_attention_batch(g, &active, model, l, il, rows, rows, NULL, 0) &&
            ds41_attention_project_batch(g, model, l, rows);
        const bool out_rows = g->tp_world <= 1 && rows <= 8u && ds41_fused_decode(g, "outb") &&
            l->attn_output_a->type == DS4_TENSOR_Q8_0 && l->attn_output_b->type == DS4_TENSOR_Q8_0;
        bool expanded = false;
        for (int i = 0; ok && i < count; i++) {
            ds41_gpu_graph row = *graphs[i];
            row.pos = positions[i];
#define DS41_SESSION_ROW(name, width) row.name = g->rows_view[i].name;
            DS41_PREFILL_ROWS(DS41_SESSION_ROW)
#undef DS41_SESSION_ROW
            row.q = queries[i];
            row.heads = heads[i];
            ok = ds41_attention(&row, model, l, il, true) &&
                (out_rows || ds41_attention_output(&row, model, l));
        }
        if (ok && out_rows) {
            ok = DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_tensor(active.low, model->map, model->size,
                    l->attn_output_a->abs_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, active.heads, rows),
                    active.low, rows * DS4_N_OUT_GROUP * DS4_N_LORA_O);
            expanded = ok && ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(active.after_attn, active.block,
                model->map, model->size, l->attn_output_b->abs_offset, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O,
                DS4_N_EMBD, active.low, active.residual, active.attn_split, DS4_N_EMBD, DS4_N_HC, rows);
            if (ok && !expanded) ok = ds41_matmul_batch(active.block, model, l->attn_output_b, active.low, rows, true);
            static bool said;
            if (expanded && !said) {
                said = true;
                fprintf(stderr, "ds4: V4.1's session batch runs the attention output over its %u rows at once\n", rows);
            }
        }
        if (ok) ok = ds41_sum_partial_batch(g, active.block, il, rows, DS4_TP_GATE_ATTN);
        if (ok) ok = ds4_gpu_core_quantize(active.block, DS4_N_EMBD, rows, DS4_GPU_ACT_BF16) &&
            (expanded || ds41_steer(g, active.block, il, rows, true)) &&
            ds41_after_attention_batch_expanded_ex(g, &active, model, l, rows, expanded) &&
            ds41_moe_batch(g, model, l, il, rows, shared_owner) &&
            DS41_ROWS_ROUNDED(shared_owner ? ds4_gpu_tensor_copy(active.block, 0, active.routed, 0,
                (uint64_t)rows * DS4_N_EMBD * sizeof(float)) :
                ds4_gpu_add_tensor(active.block, active.routed, active.shared, rows * DS4_N_EMBD),
                active.block, (uint64_t)DS4_N_EMBD * rows) &&
            ds41_steer(g, active.block, il, rows, false) &&
            DS41_ROWS_ROUNDED(ds4_gpu_hc_expand_split_tensor(active.residual, active.block, active.after_attn,
                active.ffn_split, DS4_N_EMBD, DS4_N_HC), active.residual, (uint64_t)DS4_N_EMBD * DS4_N_HC * rows);
    }
    if (table0_started || table1_started) {
        if (!ds4_engram_reader_join(g->engram_reader)) ok = false;
        free(batch_rows);
    }
    active.engram_rows = engram0;
    for (int i = 0; i < count; i++) ds4_gpu_tensor_free(engram1_rows[i]);
    free(rowg);
    ds4_gpu_tensor_free(engram1);
    const uint64_t logits_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float) /
                                  (g->tp_logits_half ? 2u : 1u);
    const bool every_head = row_logits != NULL;
    if (ok && every_head && last_layer + 1u != DS4_N_LAYER) ok = false;
    if (ok && every_head && ds4_gpu_tensor_bytes(row_logits) < rows * logits_bytes) ok = false;
    const bool head_rows = (!prefill_only || every_head) && last_layer + 1u == DS4_N_LAYER &&
        !graphs[0]->tp_head_unread;
    ds4_gpu_tensor *batch_logits = head_rows && every_head ? row_logits : NULL;
    ds4_gpu_tensor *logits_store = ok && head_rows && !every_head && !getenv("DS4_METAL_DISABLE_V41_BATCH_HEAD")
        ? ds41_batch_logits_storage(g, rows * logits_bytes) : NULL;
    if (logits_store)
        batch_logits = ds4_gpu_tensor_view(logits_store, 0, rows * logits_bytes);
    const int first_output = (!prefill_only || every_head) ? 0 : count - 1;
    const bool prelude_rows = ok && head_rows && batch_logits && rows <= DS41_SESSION_MAX_ROWS &&
        ds41_fuse(graphs[0], "rowsloops") && weights->output_norm->dim[0] == DS4_N_EMBD;
    if (prelude_rows)
        ok = DS41_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(active.x, (uint64_t)DS4_N_EMBD * sizeof(float),
                active.residual, active.ffn_split, 24u * sizeof(float), DS4_N_EMBD, DS4_N_HC, rows),
                active.x, DS4_N_EMBD * rows) &&
            DS41_ROUNDED(ds4_gpu_rms_norm_weight_rows_tensor(active.norm, active.x, model->map, model->size,
                weights->output_norm->abs_offset, DS4_N_EMBD, rows, DS4_RMS_EPS), active.norm, DS4_N_EMBD * rows);
    if (ok && prelude_rows) {
        bool same_dfly = graphs[0]->dfly != NULL;
        for (int i = 1; same_dfly && i < count; i++)
            same_dfly = graphs[i]->dfly == graphs[0]->dfly && positions[i] == positions[0] + (uint32_t)i;
        if (same_dfly) {
            ok = ds41_dfly_capture_hidden_rows(graphs[0], active.norm, positions[0], rows);
        } else {
            for (int i = 0; ok && i < count; i++)
                if (graphs[i]->dfly) ok = ds41_dfly_capture_hidden(graphs[i], g->rows_view[i].norm, positions[i]);
        }
    }
    for (int i = first_output; ok && i < count; i++) {
        ds41_gpu_graph *s = graphs[i];
        bool later = false;
        for (int j = i + 1; (prelude_rows || !head_rows) && j < count; j++) later = later || graphs[j] == s;
        if (later) continue;
        ok = ds4_gpu_tensor_copy(s->residual, 0, g->rows_view[i].residual, 0,
                                 (uint64_t)DS4_N_HC * DS4_N_EMBD * sizeof(float)) &&
            ds4_gpu_tensor_copy(s->pre, 0, g->rows_view[i].ffn_split, 0, DS4_N_HC * sizeof(float));
        if (!ok || !head_rows || prelude_rows) continue;
        ok = ds4_gpu_hc_weighted_sum_tensor(s->x, s->residual, s->pre, DS4_N_EMBD, DS4_N_HC) &&
            ds41_bf16(s->x, DS4_N_EMBD) && ds41_norm(s->norm, s->x, model, weights->output_norm) &&
            ds41_dfly_capture_hidden(s, s->norm, positions[i]);
        if (ok) ok = batch_logits ?
            ds4_gpu_tensor_copy(g->rows_view[i].norm, 0, s->norm, 0, DS4_N_EMBD * sizeof(float)) :
            ds41_output_projection(s, s->tp_logits_half ? s->tp_logits_half : s->logits,
                                    model, weights, s->norm, 1);
    }
    if (ok && batch_logits)
        ok = ds41_output_projection(g, batch_logits, model, weights, active.norm, rows);
    const bool did_argmax = ok && batch_logits && !every_head && want_argmax && prefill_rows == 0u &&
        !g->tp_logits_half && g->prefill_tokens &&
        ds4_gpu_tensor_bytes(g->prefill_tokens) >= (uint64_t)rows * sizeof(int32_t) &&
        ds4_gpu_rows_argmax_tensor(g->prefill_tokens, batch_logits, DS4_N_VOCAB, rows) != 0;
    if (argmax_done) *argmax_done = did_argmax;
    for (int i = first_output; ok && i < count; i++) {
        ds41_gpu_graph *s = graphs[i];
        if (batch_logits && !every_head && !did_argmax)
            ok = ds4_gpu_tensor_copy(s->tp_logits_half ? s->tp_logits_half : s->logits,
                0, batch_logits, (uint64_t)i * logits_bytes, logits_bytes);
        if (ok) { s->history = history[i]; s->pos = positions[i] + 1u; }
    }
    if (!every_head) ds4_gpu_tensor_free(batch_logits);
    if (!ok) fprintf(stderr, "ds4: V4.1 session batch failed at layer %u (%d rows)\n", il, count);
#define DS41_SESSION_FREE(name, width) ds4_gpu_tensor_free(active.name);
    DS41_PREFILL_ROWS(DS41_SESSION_FREE)
#undef DS41_SESSION_FREE
    for (int i = 0; i < count; i++) {
        ds4_gpu_tensor_free(queries[i]);
        ds4_gpu_tensor_free(heads[i]);
    }
    free(engram);
    g_ds41_session_batch_rows = was_session_batch_rows;
    return ok;
}

static bool ds41_graph_step_batch_impl(ds41_gpu_graph *const *graphs, const int *tokens, int count,
                                       uint32_t prefill_rows, bool same_session_rows, bool packed_spans,
                                       ds4_gpu_tensor *row_logits, const float *input_hc,
                                       const ds4_model *model, const ds4_weights *weights) {
    return ds41_graph_step_batch_impl_ex(graphs, tokens, count, prefill_rows, same_session_rows, packed_spans,
                                         row_logits, input_hc, model, weights, false, NULL);
}

static DS4_MAYBE_UNUSED bool ds41_graph_step_batch(ds41_gpu_graph *const *graphs, const int *tokens, int count,
                                   uint32_t prefill_rows,
                                   const ds4_model *model, const ds4_weights *weights) {
    return ds41_graph_step_batch_impl_ex(graphs, tokens, count, prefill_rows, false, false, NULL, NULL,
                                         model, weights, false, NULL);
}

static bool ds41_graph_short_prefill(ds41_gpu_graph *g, const ds4_model *m,
                                    const ds4_weights *w, const int *tokens, uint32_t count) {
    if (!g->valid || count < 2u || count > DS4_TP_BATCH_MAX_ROWS ||
        g->pos > g->ctx || count > g->ctx - g->pos) return false;
    ds41_gpu_graph *graphs[DS4_TP_BATCH_MAX_ROWS];
    for (uint32_t i = 0; i < count; i++) graphs[i] = g;
    static int rows_test = -1;
    if (rows_test < 0) rows_test = getenv("DS4_METAL_V41_SHORT_ROWS") != NULL;
    bool ok = ds4_gpu_begin_commands() && ds41_graph_step_batch_impl(graphs, tokens,
        (int)count, count, rows_test != 0, false, NULL, NULL, m, w);
    if (ok) ok = ds4_gpu_end_commands() != 0;
    else (void)ds4_gpu_synchronize();
    if (ok && !ds41_engram_gpu_bad_ok(g)) ok = false;
    if (!ok) g->valid = false;
    return ok;
}


#if defined(__APPLE__)

static void ds41_held_encode_next(ds4_session *s, uint32_t pos, uint32_t rows, int first_token);

static uint32_t ds41_draft_head_mode(void) {
    const char *v = getenv("DS4_V41_DRAFT_HEAD_Q4");
    if (!v || !v[0]) return 1u;
    if (strcmp(v, "0") == 0) return 0u;
    if (strcmp(v, "2") == 0) return 2u;
    return 1u;
}

static bool ds41_dfly_fuse_on(void) {
    const char *v = getenv("DS4_V41_DFLY_FUSE");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool ds41_dfly_ac_q4_on(void) {
    const char *v = getenv("DS4_V41_DFLY_AC_Q4");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static float ds41_dfly_conf_tau(void) {
    const char *v = getenv("DS4_V41_DFLY_CONF");
    if (!v || !v[0]) return 0.55f;
    const float tau = (float)atof(v);
    return isfinite(tau) && tau > 0.0f && tau <= 1.0f ? tau : 0.0f;
}

static float ds41_dfly_conf_keep_tau(float tau) {
    const char *v = getenv("DS4_V41_DFLY_CONF_KEEP");
    float keep = 0.30f;
    if (v && v[0]) {
        const float parsed = (float)atof(v);
        keep = isfinite(parsed) && parsed >= 0.0f ? parsed : 0.0f;
    }
    return keep < tau ? keep : tau;
}

static bool ds41_dfly_by_cost_on(void) {
    const char *v = getenv("DS4_V41_DFLY_POLICY");
    if (!v || !v[0]) return ds41_dfly_conf_tau() <= 0.0f;
    return strcmp(v, "0") == 0;
}

static __thread const ds4_session *g_ds41_held_arm_session;

static bool ds41_dfly_held_on_for(const ds4_session *s) {
    const char *v = getenv("DS4_V41_DFLY_HELD");
    if (v && v[0]) return strcmp(v, "0") != 0;
    return s != NULL && s == g_ds41_held_arm_session;
}

static bool ds41_dfly_gpu_stop_on(void) {
    const char *v = getenv("DS4_V41_DFLY_GPU_STOP");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool ds41_dfly_gpu_stop_all_on(void) {
    const char *v = getenv("DS4_V41_DFLY_GPU_STOP_ALL");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool ds41_dfly_fuse_keep_on(void) {
    const char *v = getenv("DS4_V41_DFLY_FUSE_KEEP");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool ds41_dfly_adapt_rows_on(void) {
    const char *v = getenv("DS4_V41_DFLY_ADAPT_ROWS");
    return !v || !v[0] || strcmp(v, "0") != 0;
}

static bool ds41_dfly_flush_keep(ds41_gpu_graph *g) {
    if (!g || !g->dfly) return true;
    ds41_w10_drain_keep_logits(g->dfly, false);
    if (!g->dfly->keep_pending) return true;
    g->dfly->keep_pending = false;
    bool ok = true;
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    if (!ok) (void)ds4_gpu_synchronize();
    return ok;
}

static pthread_mutex_t ds41_draft_init_lock = PTHREAD_MUTEX_INITIALIZER;

static ds4_gpu_tensor *ds41_draft_head_q4(ds4_engine *e) {
    if (!e || !e->model.map || !e->weights.output) return NULL;
    if (!atomic_load_explicit(&e->ds41_draft_q4_ready, memory_order_acquire)) {
        pthread_mutex_lock(&ds41_draft_init_lock);
        if (!atomic_load_explicit(&e->ds41_draft_q4_ready, memory_order_relaxed)) {
            e->ds41_draft_q4 = ds4_draft_head_q4(&e->model, e->weights.output, "DeepSeek V4.1 DFly2");
            atomic_store_explicit(&e->ds41_draft_q4_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&ds41_draft_init_lock);
    }
    return e->ds41_draft_q4;
}

static const ds4_draft_head *ds41_draft_head_sub(ds4_engine *e) {
    if (!e || !e->model.map || !e->weights.output) return NULL;
    if (!atomic_load_explicit(&e->ds41_draft_head_ready, memory_order_acquire)) {
        pthread_mutex_lock(&ds41_draft_init_lock);
        if (!atomic_load_explicit(&e->ds41_draft_head_ready, memory_order_relaxed)) {
            (void)ds4_draft_head_load(&e->ds41_draft_head, &e->model, e->weights.output, &e->vocab, NULL,
                                      "DeepSeek V4.1 DFly2", NULL);
            atomic_store_explicit(&e->ds41_draft_head_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&ds41_draft_init_lock);
    }
    return e->ds41_draft_head.rows ? &e->ds41_draft_head : NULL;
}

enum {
    DS41_AC_Q4_GATE = 0,
    DS41_AC_Q4_UP = 1,
    DS41_AC_Q4_DOWN = 2,
    DS41_AC_Q4_Q_IN = 3,
    DS41_AC_Q4_Q_B = 4,
    DS41_AC_Q4_KV_IN = 5,
    DS41_AC_Q4_OUT_B = 6,
    DS41_AC_Q4_OUT_A = 7,
    DS41_AC_Q4_COUNT = 8,
};

static bool ds41_dfly_ac_q4_prepare(ds4_engine *e, const ds4_model *dm, const ds41_dfly_weights *dw) {
    if (!e || !dm || !dm->map || !dw) return false;
    if (!atomic_load_explicit(&e->ds41_dfly_ac_q4_ready, memory_order_acquire)) {
        pthread_mutex_lock(&ds41_draft_init_lock);
        if (!atomic_load_explicit(&e->ds41_dfly_ac_q4_ready, memory_order_relaxed)) {
            const ds4_tensor *src[DS41_AC_Q4_COUNT] = {
                dw->fix_gate, dw->fix_up, dw->fix_down, dw->ac_q_in, dw->ac_q_b, dw->ac_kv_in, dw->ac_out_b,
                dw->ac_out_a,
            };
            bool ok = true;
            for (int i = 0; ok && i < DS41_AC_Q4_COUNT; i++) {
                e->ds41_dfly_ac_q4[i] = ds4_draft_head_q4(dm, src[i], "DeepSeek V4.1 DFly2 AC");
                ok = e->ds41_dfly_ac_q4[i] != NULL;
            }
            if (!ok) {
                for (int i = 0; i < DS41_AC_Q4_COUNT; i++) {
                    ds4_gpu_tensor_free(e->ds41_dfly_ac_q4[i]);
                    e->ds41_dfly_ac_q4[i] = NULL;
                }
            }
            atomic_store_explicit(&e->ds41_dfly_ac_q4_ready, true, memory_order_release);
        }
        pthread_mutex_unlock(&ds41_draft_init_lock);
    }
    return e->ds41_dfly_ac_q4[0] != NULL;
}

static bool ds41_dfly_ac_matvec(ds4_gpu_tensor *out, const ds4_model *dm, const ds4_tensor *w,
                                const ds4_gpu_tensor *q4_w, const ds4_gpu_tensor *x, bool round,
                                const ds4_gpu_tensor *stop_flag) {
    if (q4_w)
        return ds4_gpu_core_matvec_q4_0_weights_gated_tensor(out, q4_w, (uint32_t)w->dim[0], (uint32_t)w->dim[1], x,
                                                             stop_flag) != 0;
    return ds41_matmul(out, dm, w, x, round);
}

static bool ds41_dfly_layer(ds41_gpu_graph *g, ds41_gpu_graph *rowg, ds41_prefill_row *b, uint32_t rows,
                            const ds41_dfly_state *df, uint32_t blk, uint32_t P, uint32_t n_raw, uint32_t raw_start,
                            uint32_t attended, const ds4_gpu_tensor *sel_row) {
    const ds41_dfly_weights *dw = df->dw;
    const ds4_model *dm = df->dm;
    const ds4_layer_weights *l = &dw->block[blk];
    const uint32_t target_il = dw->target_layers[blk];
    const uint64_t D = DS4_N_HEAD_DIM;
    bool ok = true;
    const bool seam_rows = ds41_fuse(&rowg[0], "seam") &&
        ds41_seam_rows(b, dm, l, false, blk ? b->ffn_split : b->pre, blk ? 24u : DS4_N_HC, rows);
    for (uint32_t i = 0; ok && !seam_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        r->pre_in = blk ? r->ffn_split : NULL;
        ok = ds41_seam(r, dm, l, false);
    }
    const bool project_rows = l->attn_q_a->type == DS4_TENSOR_Q8_0 &&
        l->attn_kv->type == DS4_TENSOR_Q8_0 && l->attn_q_b->type == DS4_TENSOR_Q8_0;
    if (ok && project_rows)
        ok = ds41_qkv_project_rows(&rowg[0], b, dm, l, rows);
    const bool norm_rows = ok && project_rows && ds41_fuse(&rowg[0], "qkv") &&
        ds4_gpu_core_qkv_rms_norm_rows_rbf16_tensor(b->qr, b->qr, dm->map, dm->size,
            l->attn_q_a_norm->abs_offset, (uint32_t)l->attn_q_a_norm->dim[0], b->kv, b->kv,
            l->attn_kv_a_norm->abs_offset, (uint32_t)l->attn_kv_a_norm->dim[0], rows, DS4_RMS_EPS) != 0;
    for (uint32_t i = 0; ok && project_rows && !norm_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        ok = ds41_norm(r->qr, r->qr, dm, l->attn_q_a_norm) && ds41_norm(r->kv, r->kv, dm, l->attn_kv_a_norm);
    }
    if (ok && project_rows) ok = ds41_matmul_batch(b->q, dm, l->attn_q_b, b->qr, rows, true);
    for (uint32_t i = 0; ok && !project_rows && i < rows; i++)
        ok = ds41_attention_project(&rowg[i], dm, l);
    if (ok)
        ok = ds4_gpu_dsv41_rope(b->q, (uint32_t)D, DS4_N_HEAD, rows, P, true, false) &&
             ds4_gpu_dsv41_rope(b->kv, (uint32_t)D, 1, rows, P, true, false);
    const bool back_rows = ok && ds41_fuse(&rowg[0], "reduceback") &&
        ds4_gpu_dsv41_reduce_heads_back_rows((uint32_t)D, DS4_N_HEAD, P, rows, true);
    const int rc = ok ? ds4_gpu_attention_decode_heads_gather_block_rows_tensor(b->heads, dm->map, dm->size,
        l->attn_sinks->abs_offset, b->q, g->window[target_il], n_raw, 128u, raw_start,
        g->compressed[3], ds41_comp_format(), P, sel_row, attended, b->kv, rows,
        blk + 1u == DS41_DFLY_LAYERS ? df->ctx_kv_f16 : NULL, DS4_N_HEAD, (uint32_t)D, rows) : 0;
    const bool back_done = rc == 1 && back_rows && ds4_gpu_attention_decode_reduce_epilogue_used();
    ds4_gpu_attention_decode_reduce_epilogue(NULL, NULL, 0);
    ok = ok && rc == 1;
    if (ok && !back_done) {
        const bool unrope_rows = ds41_fuse(&rowg[0], "back") &&
            ds4_gpu_dsv41_heads_round_unrope_rows(b->heads, (uint32_t)D, DS4_N_HEAD, P, rows, true) > 0;
        if (!unrope_rows)
            ok = ds41_bf16(b->heads, rows * DS4_N_HEAD * (uint32_t)D) &&
                 ds4_gpu_dsv41_rope(b->heads, (uint32_t)D, DS4_N_HEAD, rows, P, true, true);
    }
    const bool out_rows = rows <= 8u && ds41_fused_decode(&rowg[0], "outb") &&
        l->attn_output_a->type == DS4_TENSOR_Q8_0 && l->attn_output_b->type == DS4_TENSOR_Q8_0;
    bool expanded = false;
    if (ok && out_rows) {
        ok = DS41_ROUNDED(ds4_gpu_attention_output_low_q8_rows_tensor(b->low, dm->map, dm->size,
                l->attn_output_a->abs_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, b->heads, rows),
                b->low, rows * DS4_N_OUT_GROUP * DS4_N_LORA_O);
        if (ok && rows >= 6u && rows <= 8u && !rowg[0].quality) {
            expanded = DS41_ROUNDED(ds4_gpu_matmul_q8_0_batch_rows_tensor(b->block, dm->map, dm->size,
                l->attn_output_b->abs_offset, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O, DS4_N_EMBD, b->low, rows),
                b->block, rows * DS4_N_EMBD) &&
                DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->after_attn, b->block, b->residual,
                    b->attn_split, DS4_N_EMBD, DS4_N_HC), b->after_attn, rows * DS4_N_EMBD * DS4_N_HC);
            ok = expanded;
        }
        if (ok && !expanded) {
            expanded = ds4_gpu_matmul_q8_0_hc_expand_rows_rbf16_tensor(b->after_attn, b->block,
                dm->map, dm->size, l->attn_output_b->abs_offset, (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O,
                DS4_N_EMBD, b->low, b->residual, b->attn_split, DS4_N_EMBD, DS4_N_HC, rows);
        }
        if (ok && !expanded) ok = ds41_matmul_batch(b->block, dm, l->attn_output_b, b->low, rows, true);
    }
    const bool ffn_seam_rows = ok && out_rows && expanded && ds41_fuse(&rowg[0], "seam") &&
        ds41_seam_rows(b, dm, l, true, b->attn_split, 24u, rows);
    for (uint32_t i = 0; ok && !ffn_seam_rows && i < rows; i++) {
        ds41_gpu_graph *r = &rowg[i];
        if (out_rows) r->attn_expanded = expanded;
        ok = (out_rows || ds41_attention_output(r, dm, l)) && ds41_graph_after_attention(r, dm, l);
    }
    if (ok) {
        ok = ds4_gpu_matmul_f32_tensor(b->route_logits, dm->map, dm->size, l->ffn_gate_inp->abs_offset,
                DS4_N_EMBD, dw->n_expert, b->norm, rows) &&
             ds4_gpu_router_select_batch_tensor(b->selected, b->route_weights, b->route_probs,
                dm->map, dm->size, l->ffn_exp_probs_b->abs_offset, 0, 0, 0, 0, true, false,
                b->route_logits, g->prefill_tokens, dw->n_expert, dw->n_expert_used, dw->expert_scale, rows);
    }
    if (ok) {
        const bool mid_rows = l->ffn_gate_shexp->type == DS4_TENSOR_Q8_0 &&
            l->ffn_up_shexp->type == DS4_TENSOR_Q8_0 && ds41_fuse(&rowg[0], "rmid") &&
            ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(b->shared_mid, dm->map, dm->size,
                l->ffn_gate_shexp->abs_offset, l->ffn_up_shexp->abs_offset, DS4_N_EMBD, DS4_N_FF_EXP,
                b->norm, dw->clamp, rows) != 0;
        ok = (mid_rows ||
              (ds41_shared_gate_up_batch(b, dm, l, rows) &&
               DS41_ROUNDED(ds4_gpu_swiglu_tensor(b->shared_mid, b->shared_gate, b->shared_up,
                   rows * DS4_N_FF_EXP, dw->clamp, 1.0f), b->shared_mid, rows * DS4_N_FF_EXP))) &&
             ds41_matmul_batch(b->shared, dm, l->ffn_down_shexp, b->shared_mid, rows, true);
    }
    uint64_t gate_row = 0, down_row = 0;
    if (ok) ok = tensor_nbytes(l->ffn_gate_exps->type, DS4_N_EMBD, &gate_row) &&
        tensor_nbytes(l->ffn_down_exps->type, DS4_N_FF_EXP, &down_row);
    bool mid_f16 = false;
    int routed_ok = 0;
    if (ok && rows >= 2u && !rowg[0].quality)
        routed_ok = ds4_gpu_core_moe_tiled_tensor(b->routed, b->mid, dm->map, dm->size,
            l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
            l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            dw->n_expert, dw->n_expert_used, dw->clamp, 0u, b->norm, rows, DS4_GPU_MOE_SUM_F32);
    if (ok && !routed_ok)
        routed_ok = ds4_gpu_routed_moe_batch_tensor(b->routed, b->gate, b->up, b->mid, b->experts,
            dm->map, dm->size, l->ffn_gate_exps->abs_offset, l->ffn_up_exps->abs_offset,
            l->ffn_down_exps->abs_offset, l->ffn_gate_exps->type, l->ffn_down_exps->type,
            gate_row * DS4_N_FF_EXP, gate_row, down_row * DS4_N_EMBD, down_row,
            DS4_N_EMBD, DS4_N_FF_EXP, DS4_N_EMBD, b->selected, b->route_weights,
            dw->n_expert, dw->n_expert_used, dw->clamp, b->norm, 0, rows, &mid_f16, true);
    ok = ok && routed_ok != 0;
    if (ok)
        ok = DS41_ROUNDED(ds4_gpu_add_tensor(b->block, b->routed, b->shared, rows * DS4_N_EMBD),
                          b->block, rows * DS4_N_EMBD) &&
             DS41_ROUNDED(ds4_gpu_hc_expand_split_tensor(b->residual, b->block, b->after_attn, b->ffn_split,
                          DS4_N_EMBD, DS4_N_HC), b->residual, rows * DS4_N_EMBD * DS4_N_HC);
    return ok;
}

static uint32_t ds41_dfly_draft(ds4_session *s, int token, uint32_t P, int *drafts, uint32_t max, bool hold) {
    ds4_engine *e = s->engine;
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dfly_state *df = g->dfly;
    if (!df || !df->dw || max == 0u || token < 0 || (uint32_t)token >= DS4_N_VOCAB || P == 0u) {
        (void)ds41_dfly_flush_keep(g);
        return 0u;
    }
    const ds41_dfly_weights *dw = df->dw;
    const ds4_model *dm = df->dm;
    const float conf_tau = ds41_dfly_conf_tau();
    const float keep_tau = ds41_dfly_conf_keep_tau(conf_tau);
    const bool use_conf = conf_tau > 0.0f;
    uint32_t want = max < dw->block_size - 1u ? max : dw->block_size - 1u;
    if (use_conf && ds41_dfly_adapt_rows_on() && df->last_draft_rows > 0u) {
        uint32_t max_recent = 0u;
        for (uint32_t i = 0; i < 4u; i++)
            if (df->adapt_hist[i] > max_recent) max_recent = df->adapt_hist[i];
        uint32_t cap_w = max_recent + 1u;
        if (cap_w < 2u) cap_w = 2u;
        if (cap_w < want) want = cap_w;
    }
    const uint32_t rows = want + 1u;
    if (rows < 2u || P + rows > g->ctx || rows > g->prefill_cap || rows > DS4_TP_BATCH_MAX_ROWS) {
        (void)ds41_dfly_flush_keep(g);
        return 0u;
    }
    for (uint32_t i = 0; i < rows; i++) {
        if (ds4_vision_span_at(g->images, g->image_count, P + i) != NULL) {
            (void)ds41_dfly_flush_keep(g);
            return 0u;
        }
    }
    if (df->hid_rows == 0u || P - 1u < df->hid_pos0 || P - 1u - df->hid_pos0 >= df->hid_rows) {
        (void)ds41_dfly_flush_keep(g);
        return 0u;
    }
    const uint32_t hid_slot = P - 1u - df->hid_pos0;
    uint32_t sel_slot[DS41_DFLY_LAYERS];
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
        if (df->sel_rows[k] == 0u || P - 1u < df->sel_pos0[k] || P - 1u - df->sel_pos0[k] >= df->sel_rows[k]) {
            (void)ds41_dfly_flush_keep(g);
            return 0u;
        }
        sel_slot[k] = P - 1u - df->sel_pos0[k];
    }
    const ds4_tensor *embd = e->weights.token_embd;
    if (!embd || !e->weights.output) {
        (void)ds41_dfly_flush_keep(g);
        return 0u;
    }
    const bool use_rowg = df->draft_rows && rows <= df->block;
    const bool use_batch = use_rowg && df->draft_batch && rows == df->block;
    ds41_gpu_graph *rowg = use_rowg ? df->draft_rows : malloc((size_t)rows * sizeof(*rowg));
    if (!rowg) {
        (void)ds41_dfly_flush_keep(g);
        return 0u;
    }
    ds41_prefill_row active = {0};
    ds41_prefill_row *const batch = use_batch ? df->draft_batch : &active;
    const uint32_t dh_mode = ds41_draft_head_mode();
    const ds4_draft_head *sub_head = dh_mode == 2u ? ds41_draft_head_sub(e) : NULL;
    ds4_gpu_tensor *q4_head = !sub_head && dh_mode != 0u ? ds41_draft_head_q4(e) : NULL;
    const bool ac_q4 = !g->quality && ds41_dfly_ac_q4_on() && ds41_dfly_ac_q4_prepare(e, dm, dw);
    const bool ac_fuse = !g->quality && ds41_dfly_fuse_on();
    const bool gpu_stop = use_conf && ds41_dfly_gpu_stop_on();
    const bool gpu_stop_all = gpu_stop && ds41_dfly_gpu_stop_all_on();
    const bool tp_leader = g->tp_world > 1;
    if (tp_leader) ds4_gpu_tp_suspend_expert_sharding(1);
    const uint64_t E = DS4_N_EMBD, D = DS4_N_HEAD_DIM, F = sizeof(float);
    const uint32_t n_raw = P < 128u ? P : 128u;
    const uint32_t raw_start = (P - n_raw) % 128u;
    const uint32_t max_att = P < dw->topk ? P : dw->topk;
    uint32_t layer_att[DS41_DFLY_LAYERS];
    for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++) {
        uint32_t a = df->sel_top[k] ? df->sel_top[k] : max_att;
        if (a > max_att) a = max_att;
        layer_att[k] = a;
    }
    const uint32_t n_ctx_keys = n_raw + layer_att[DS41_DFLY_LAYERS - 1u];
    const char *fail_step = NULL;
    const bool had_keep = df->keep_pending;
    df->keep_pending = false;
    bool ok = (had_keep && ds4_gpu_commands_active()) ? true : (ds4_gpu_begin_commands() != 0);
    if (!ok) fail_step = "command batch";
#define DS41_DFLY_VIEW_ACT(name, width) \
    if (ok && !use_batch) ok = (active.name = ds4_gpu_tensor_view(g->batch.name, 0, \
        (uint64_t)rows * (width) * sizeof(float))) != NULL;
    DS41_PREFILL_ROWS(DS41_DFLY_VIEW_ACT)
#undef DS41_DFLY_VIEW_ACT
    if (!ok && !fail_step) fail_step = "active views";
    int32_t tok_ids[DS41_DSPARK_VERIFY_MAX];
    tok_ids[0] = token;
    for (uint32_t i = 1; i < rows; i++) tok_ids[i] = (int32_t)dw->mask_token;
    const float initial_pre[] = {1, 0, 0, 0};
    if (ok)
        ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, tok_ids, (uint64_t)rows * sizeof(int32_t)) != 0 &&
             ds4_gpu_tensor_write(df->ac_chain, 0, &tok_ids[0], sizeof(int32_t)) != 0 &&
             ds4_gpu_embed_tokens_hc_tensor(df->ac_emb, g->prefill_tokens, e->model.map, e->model.size,
                 embd->abs_offset, DS4_N_VOCAB, 1, DS4_N_EMBD, 1) != 0 &&
             ds4_gpu_embed_tokens_hc_tensor(batch->residual, g->prefill_tokens, e->model.map, e->model.size,
                 embd->abs_offset, DS4_N_VOCAB, rows, DS4_N_EMBD, DS4_N_HC) != 0;
    if (!ok && !fail_step) fail_step = "embed";
    for (uint32_t i = 0; ok && i < rows; i++) {
        ok = ds4_gpu_tensor_write(g->rows_view[i].pre, 0, initial_pre, sizeof(initial_pre)) != 0;
        ds41_gpu_graph *r = &rowg[i];
        if (!use_rowg) *r = *g;
        r->pos = P + i;
        if (!use_rowg) {
#define DS41_DFLY_ROW(name, width) r->name = g->rows_view[i].name;
            DS41_PREFILL_ROWS(DS41_DFLY_ROW)
#undef DS41_DFLY_ROW
        } else {
            r->quality = g->quality;
            r->steer = g->steer;
            r->imatrix = g->imatrix;
            r->seam_mix_pending = NULL;
            r->seam_mix_ffn = false;
        }
        r->attn_expanded = r->shared_down_deferred = r->moe_block_done = r->expand_pending = false;
        r->attn_sum[0] = r->attn_sum[1] = r->ffn_sum[0] = r->ffn_sum[1] = NULL;
        r->expand_sum[0] = r->expand_sum[1] = NULL;
        r->engram_in = NULL;
        r->pre_in = NULL;
        r->defer_pre = true;
        r->streaming = false;
        r->dspark = NULL;
        r->dfly = NULL;
        r->tp_world = 1;
        r->tp_rank = 0;
        r->tp_head0 = 0;
        r->tp_heads = DS4_N_HEAD;
    }
    ds4_gpu_tensor *cat_lo = ok ? ds4_gpu_tensor_view(df->cat, 0, E * F) : NULL;
    ds4_gpu_tensor *cat_hi = ok ? ds4_gpu_tensor_view(df->cat, E * F, E * F) : NULL;
    ds4_gpu_tensor *prev_h = ok ? ds4_gpu_tensor_view(df->prev_hidden, (uint64_t)hid_slot * E * F, E * F) : NULL;
    if (ok) {
        ok = cat_lo && cat_hi && prev_h &&
             ds41_norm(cat_lo, df->ac_emb, dm, dw->fuse_enorm) &&
             ds41_norm(cat_hi, prev_h, dm, dw->fuse_hnorm) &&
             ds41_matmul(df->ac_mlp_out, dm, dw->fuse_eh_proj, df->cat, true) &&
             DS41_ROUNDED(ds4_gpu_add_tensor(df->ac_mlp_out, df->ac_emb, df->ac_mlp_out, DS4_N_EMBD),
                          df->ac_mlp_out, DS4_N_EMBD);
        for (uint32_t c = 0; ok && c < DS4_N_HC; c++)
            ok = ds4_gpu_tensor_copy(g->rows_view[0].residual, (uint64_t)c * E * F, df->ac_mlp_out, 0, E * F) != 0;
    }
    if (!ok && !fail_step) fail_step = "mtp fusion";
    ds4_gpu_tensor_free(prev_h);
    for (uint32_t b = 0; ok && b < DS41_DFLY_LAYERS; b++) {
        ds4_gpu_tensor *sel_row = ds4_gpu_tensor_view(df->sel[b],
            (uint64_t)sel_slot[b] * DS4_N_INDEXER_TOP_K * sizeof(int32_t),
            (uint64_t)DS4_N_INDEXER_TOP_K * sizeof(int32_t));
        ok = sel_row && ds41_dfly_layer(g, rowg, batch, rows, df, b, P, n_raw, raw_start, layer_att[b], sel_row);
        ds4_gpu_tensor_free(sel_row);
        if (!ok && !fail_step) fail_step = b == 0u ? "layer 0" : b == 1u ? "layer 1" : "layer 2";
    }
    if (ok) {
        ok = DS41_ROUNDED(ds4_gpu_hc_weighted_sum_rows_tensor(df->h_final, E * F, batch->residual,
                 batch->ffn_split, 24u * F, DS4_N_EMBD, DS4_N_HC, rows), df->h_final, rows * DS4_N_EMBD) &&
             ds41_norm_batch(df->h_final, df->h_final, dm, dw->output_norm, rows);
        if (!ok && !fail_step) fail_step = "final norm";
    }
    if (ok) {
        ds4_gpu_tensor *h0 = ds4_gpu_tensor_view(df->h_final, 0, E * F);
        ds4_gpu_tensor *kv0 = ds4_gpu_tensor_view(df->ac_block_kv, 0, D * F);
        ok = h0 && kv0 &&
             ds41_norm(cat_lo, h0, dm, dw->fix_hnorm) &&
             ds41_norm(cat_hi, df->ac_emb, dm, dw->fix_enorm) &&
             ds41_dfly_ac_matvec(kv0, dm, dw->ac_kv_in, ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_KV_IN] : NULL,
                 df->cat, true, NULL) &&
             ds41_norm(kv0, kv0, dm, dw->ac_kv_norm) &&
             ds4_gpu_dsv41_rope(kv0, (uint32_t)D, 1, 1, P, true, false);
        ds4_gpu_tensor_free(h0);
        ds4_gpu_tensor_free(kv0);
        if (!ok && !fail_step) fail_step = "ac slot0 kv";
    }
    typedef struct { float cum; uint32_t stopped; uint32_t produced; uint32_t pad; } ds41_conf_state;
    const ds41_conf_state init_stop = { 1.0f, 0u, 0u, 0u };
    ds4_gpu_tensor *stop_flag = ok && gpu_stop ? ds4_gpu_tensor_view(df->ac_stop, sizeof(float), sizeof(uint32_t)) : NULL;
    if (ok && gpu_stop) {
        ok = stop_flag && ds4_gpu_tensor_write(df->ac_stop, 0, &init_stop, sizeof(init_stop)) != 0;
        if (!ok && !fail_step) fail_step = "ac stop init";
    }
    for (uint32_t k = 1; ok && k < rows; k++) {
        ds4_gpu_tensor *hk = ds4_gpu_tensor_view(df->h_final, (uint64_t)k * E * F, E * F);
        ds4_gpu_tensor *kvk = ds4_gpu_tensor_view(df->ac_block_kv, (uint64_t)k * D * F, D * F);
        ds4_gpu_tensor *prev_tok = k > 1u ?
            ds4_gpu_tensor_view(df->ac_chain, (uint64_t)(k - 1u) * sizeof(int32_t), sizeof(int32_t)) : NULL;
        ds4_gpu_tensor *pick = ds4_gpu_tensor_view(df->ac_chain, (uint64_t)k * sizeof(int32_t), sizeof(int32_t));
        ds4_gpu_tensor *prob_k = use_conf ?
            ds4_gpu_tensor_view(df->ac_probs, (uint64_t)k * sizeof(float), sizeof(float)) : NULL;
        const ds4_gpu_tensor *gate_stop = gpu_stop && k > 1u ? stop_flag : NULL;
        ok = hk && kvk && pick && (!use_conf || prob_k) && (k == 1u || (prev_tok &&
             ds4_gpu_embed_tokens_hc_tensor(df->ac_emb, prev_tok, e->model.map, e->model.size,
                 embd->abs_offset, DS4_N_VOCAB, 1, DS4_N_EMBD, 1) != 0 &&
             ds41_norm(cat_hi, df->ac_emb, dm, dw->fix_enorm)));
        if (ok)
            ok = ds41_norm(cat_lo, hk, dm, dw->fix_hnorm) &&
                 (ac_fuse
                     ? (ac_q4
                         ? ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(df->ac_mlp_mid,
                               e->ds41_dfly_ac_q4[DS41_AC_Q4_GATE], e->ds41_dfly_ac_q4[DS41_AC_Q4_UP],
                               (uint32_t)(2u * E), (uint32_t)E, df->cat, gate_stop) != 0
                         : ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(df->ac_mlp_mid, dm->map, dm->size,
                               dw->fix_gate->abs_offset, dw->fix_up->abs_offset, 2u * E, E, df->cat, 0.0f) != 0)
                     : ds41_dfly_ac_matvec(df->ac_mlp_gate, dm, dw->fix_gate,
                           ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_GATE] : NULL, df->cat, true, gate_stop) &&
                       ds41_dfly_ac_matvec(df->ac_mlp_up, dm, dw->fix_up,
                           ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_UP] : NULL, df->cat, true, gate_stop) &&
                       DS41_ROUNDED(ds4_gpu_swiglu_tensor(df->ac_mlp_mid, df->ac_mlp_gate, df->ac_mlp_up,
                           DS4_N_EMBD, 0.0f, 1.0f), df->ac_mlp_mid, DS4_N_EMBD)) &&
                 ds41_dfly_ac_matvec(df->ac_mlp_out, dm, dw->fix_down,
                     ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_DOWN] : NULL, df->ac_mlp_mid, true, gate_stop) &&
                 (ac_fuse
                     ? (ac_q4
                         ? ds4_gpu_core_matvec_q4_0_pair_gated_tensor(df->ac_q_a, kvk,
                               e->ds41_dfly_ac_q4[DS41_AC_Q4_Q_IN], e->ds41_dfly_ac_q4[DS41_AC_Q4_KV_IN],
                               (uint32_t)(2u * E), DS4_N_LORA_Q, (uint32_t)D, df->cat, gate_stop) != 0
                         : ds4_gpu_matmul_q8_0_pair_rbf16_tensor(df->ac_q_a, kvk, dm->map, dm->size,
                               dw->ac_q_in->abs_offset, dw->ac_kv_in->abs_offset, 2u * E, DS4_N_LORA_Q, D,
                               df->cat, 1) != 0)
                     : ds41_dfly_ac_matvec(df->ac_q_a, dm, dw->ac_q_in,
                           ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_Q_IN] : NULL, df->cat, true, gate_stop) &&
                       ds41_dfly_ac_matvec(kvk, dm, dw->ac_kv_in,
                           ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_KV_IN] : NULL, df->cat, true, gate_stop)) &&
                 ds41_norm(df->ac_q_a, df->ac_q_a, dm, dw->ac_q_norm) &&
                 ds41_dfly_ac_matvec(df->ac_q, dm, dw->ac_q_b,
                     ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_Q_B] : NULL, df->ac_q_a, true, gate_stop) &&
                 ds4_gpu_dsv41_rope(df->ac_q, (uint32_t)D, DS4_N_HEAD, 1, P + k, true, false) &&
                 ds41_norm(kvk, kvk, dm, dw->ac_kv_norm) &&
                 ds4_gpu_dsv41_rope(kvk, (uint32_t)D, 1, 1, P + k, true, false) &&
                 ds41_matmul(df->ac_gate, dm, dw->ac_block_gate, df->cat, false) &&
                 (n_ctx_keys == 0u || ds4_gpu_attention_decode_heads_f16_staged_tensor(df->ac_heads,
                     dm->map, dm->size, dw->ac_sinks->abs_offset, df->ac_q, df->ctx_kv_f16,
                     n_ctx_keys, DS4_N_HEAD, (uint32_t)D) != 0) &&
                 (gpu_stop_all && gate_stop
                     ? ds4_gpu_dsv41_dfly_block_attn_add_gated(df->ac_heads, df->ac_q, df->ac_block_kv, df->ac_gate,
                           dm->map, dm->size, dw->ac_block_rel_bias->abs_offset, dw->ac_block_sink->abs_offset,
                           dw->ac_block_gate_bias->abs_offset, (uint32_t)D, DS4_N_HEAD, k, dw->max_slots,
                           P + k, n_ctx_keys > 0u, gate_stop) != 0
                     : ds4_gpu_dsv41_dfly_block_attn_add(df->ac_heads, df->ac_q, df->ac_block_kv, df->ac_gate,
                           dm->map, dm->size, dw->ac_block_rel_bias->abs_offset, dw->ac_block_sink->abs_offset,
                           dw->ac_block_gate_bias->abs_offset, (uint32_t)D, DS4_N_HEAD, k, dw->max_slots,
                           P + k, n_ctx_keys > 0u) != 0) &&
                 (ac_q4
                     ? ds4_gpu_core_matvec_q4_0_grouped_gated_tensor(df->ac_low,
                           e->ds41_dfly_ac_q4[DS41_AC_Q4_OUT_A], 4096u, DS4_N_LORA_O, DS4_N_OUT_GROUP,
                           df->ac_heads, gate_stop) != 0
                     : DS41_ROUNDED(ds4_gpu_attention_output_low_q8_tensor(df->ac_low, dm->map, dm->size,
                           dw->ac_out_a->abs_offset, 4096, DS4_N_LORA_O, DS4_N_OUT_GROUP, df->ac_heads),
                           df->ac_low, DS4_N_OUT_GROUP * DS4_N_LORA_O)) &&
                 ds41_dfly_ac_matvec(df->ac_attn_out, dm, dw->ac_out_b,
                     ac_q4 ? e->ds41_dfly_ac_q4[DS41_AC_Q4_OUT_B] : NULL, df->ac_low, true, gate_stop) &&
                 DS41_ROUNDED(ds4_gpu_add_tensor(df->ac_mlp_out, df->ac_mlp_out, df->ac_attn_out, DS4_N_EMBD),
                     df->ac_mlp_out, DS4_N_EMBD) &&
                 DS41_ROUNDED(ds4_gpu_add_tensor(df->ac_mlp_out, hk, df->ac_mlp_out, DS4_N_EMBD),
                     df->ac_mlp_out, DS4_N_EMBD) &&
                 (sub_head
                     ? (use_conf
                         ? ds4_draft_head_argmax_prob(sub_head, pick, prob_k, df->logits_one, df->argmax_tmp,
                               DS4_N_EMBD, df->ac_mlp_out, gate_stop)
                         : ds4_draft_head_argmax(sub_head, pick, df->logits_one, df->argmax_tmp,
                               DS4_N_EMBD, df->ac_mlp_out))
                     : ((q4_head
                         ? ds4_gpu_core_matvec_q4_0_weights_gated_tensor(df->logits_one, q4_head, DS4_N_EMBD,
                               DS4_N_VOCAB, df->ac_mlp_out, gate_stop) != 0
                         : ds41_matmul(df->logits_one, &e->model, e->weights.output, df->ac_mlp_out, false)) &&
                        (use_conf
                         ? (gpu_stop_all && gate_stop
                             ? ds4_gpu_core_argmax_prob_gated_tensor(pick, prob_k, df->argmax_tmp, df->logits_one,
                                   DS4_N_VOCAB, gate_stop) != 0
                             : ds4_gpu_core_argmax_prob_tensor(pick, prob_k, df->argmax_tmp, df->logits_one,
                                   DS4_N_VOCAB) != 0)
                         : ds4_gpu_core_argmax_tensor(pick, df->argmax_tmp, df->logits_one,
                               DS4_N_VOCAB) != 0))) &&
                 (!gpu_stop || ds4_gpu_core_conf_update_tensor(df->ac_stop, prob_k, conf_tau, keep_tau) != 0);
        if (!ok && !fail_step) fail_step = "ac chain";
        ds4_gpu_tensor_free(hk);
        ds4_gpu_tensor_free(kvk);
        ds4_gpu_tensor_free(prev_tok);
        ds4_gpu_tensor_free(pick);
        ds4_gpu_tensor_free(prob_k);
    }
    ds4_gpu_tensor_free(stop_flag);
    ds4_gpu_tensor_free(cat_lo);
    ds4_gpu_tensor_free(cat_hi);
    if (ok && hold) {
        ok = ds4_gpu_flush_commands() != 0;
        if (ok) ds41_held_encode_next(s, P, 1u + want, token);
        ds41_w10_drain_keep_logits(df, false);
        ok = ds4_gpu_synchronize() != 0 && ok;
        if (!ok && !fail_step) fail_step = "command batch hold";
    } else if (ok && ds4_dsv41_w10_on() && ds4_gpu_commands_active()) {
        ok = ds4_gpu_flush_commands() != 0;
        ds41_w10_drain_keep_logits(df, false);
        ok = ds4_gpu_synchronize() != 0 && ok;
        if (!ok && !fail_step) fail_step = "command batch end";
    } else if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) {
        ok = false;
        if (!fail_step) fail_step = "command batch end";
    }
    ds41_w10_drain_keep_logits(df, false);
    if (!ok) (void)ds4_gpu_synchronize();
    if (tp_leader) ds4_gpu_tp_suspend_expert_sharding(0);
#define DS41_DFLY_FREE_ACT(name, width) ds4_gpu_tensor_free(active.name);
    DS41_PREFILL_ROWS(DS41_DFLY_FREE_ACT)
#undef DS41_DFLY_FREE_ACT
    if (!use_rowg) free(rowg);
    int32_t picks[DS41_DSPARK_VERIFY_MAX];
    float probs[DS41_DSPARK_VERIFY_MAX];
    ds41_conf_state stop_out = { 0.0f, 0u, 0u, 0u };
    if (ok && (!ds4_gpu_tensor_read(df->ac_chain, sizeof(int32_t), picks, (uint64_t)want * sizeof(int32_t)) ||
               (gpu_stop && !ds4_gpu_tensor_read(df->ac_stop, 0, &stop_out, sizeof(stop_out))) ||
               (use_conf && !gpu_stop &&
                !ds4_gpu_tensor_read(df->ac_probs, sizeof(float), probs, (uint64_t)want * sizeof(float))))) {
        ok = false;
        if (!fail_step) fail_step = "draft read";
    }
    if (!ok) {
        if (hold) ds4_spec_held_drop(&s->spec_held);
        static bool said;
        if (!said) {
            said = true;
            fprintf(stderr, "ds4: DeepSeek V4.1 DFly2 draft failed at %s (pos=%u rows=%u)\n",
                    fail_step ? fail_step : "unknown", P, rows);
        }
        return 0u;
    }
    const uint32_t limit = gpu_stop && stop_out.produced < want ? stop_out.produced : want;
    float cum = 1.0f;
    uint32_t produced = 0u;
    for (uint32_t i = 0; i < limit; i++) {
        if (picks[i] < 0 || (uint32_t)picks[i] >= DS4_N_VOCAB) break;
        if (use_conf && !gpu_stop) {
            cum *= probs[i];
            if (cum >= keep_tau) drafts[produced++] = picks[i];
            if (cum < conf_tau) break;
        } else {
            drafts[produced++] = picks[i];
        }
    }
    df->last_draft_rows = 1u + produced;
    df->adapt_hist[df->adapt_at & 3u] = produced;
    df->adapt_at++;
    if (hold && produced != want) ds4_spec_held_drop(&s->spec_held);
    return produced;
}
#endif

#undef DS41_CARRY_ROWS
#endif
const char *ds4_deepseek41_reasoning_effort_text(ds4_think_mode mode) {
    int level = ds4_think_mode_level(mode);
    if (mode == DS4_THINK_HIGH) level = 75;
    if (mode == DS4_THINK_MAX) level = 100;
    if (level <= 0) return NULL;
    static __thread char text[128];
    snprintf(text, sizeof(text), "Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", level);
    return text;
}

static void ds41_chat_think_prefix(const ds4_vocab *vocab,
                                   ds4_think_mode   think_mode,
                                   token_vec       *out) {
    const char *effort = ds4_deepseek41_reasoning_effort_text(think_mode);
    if (effort) {
        token_vec_push(out, vocab->system_id);
        bpe_tokenize_text(vocab, effort, out);
    }
}

void ds41_chat_system_marker(const ds4_vocab *vocab, ds4_tokens *tokens) {
    bool has_system = false;
    for (int i = 0; i < tokens->len; i++) {
        if (tokens->v[i] == vocab->user_id || tokens->v[i] == vocab->assistant_id) {
            token_vec_push(tokens, vocab->system_id);
            return;
        }
        if (tokens->v[i] == vocab->system_id) has_system = true;
    }
    if (!has_system) token_vec_push(tokens, vocab->system_id);
}
#ifdef DS4_HAS_DEEPSEEK41_GPU
static uint64_t ds41_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    if (!ds41_family_checkpoint_current(s) || layer_start != g->layer_start || layer_end != g->layer_end)
        return 0;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const uint32_t raw_live = pos < 128u ? pos : 128u;
    const uint32_t n_layers = layer_end - layer_start + 1u;
    uint64_t bytes = (uint64_t)DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS * sizeof(uint32_t);
    bytes += (uint64_t)n_layers * 2u * sizeof(uint32_t);
    for (uint32_t il = layer_start; il <= layer_end; il++) {
        const uint32_t rows = ds41_layer_comp_rows(il, pos);
        uint64_t layer_bytes = 0;
        if (!ds41_layer_payload_tensor_bytes(il, raw_live, rows, rows,
                                             ds41_payload_tag() == DS41_PAYLOAD_TAG_PACKED, &layer_bytes) ||
            !payload_u64_add(&bytes, layer_bytes))
            return 0;
    }
    return bytes;
}

static int ds41_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
        char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!ds41_family_checkpoint_current(s) || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "V4.1 stage has no complete frontier for this layer snapshot");
        return 1;
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before V4.1 layer snapshot");
        return 1;
    }
    const uint32_t pos = g->pos;
    const uint32_t raw_live = pos < 128u ? pos : 128u;
    const bool packed = ds41_payload_tag() == DS41_PAYLOAD_TAG_PACKED;
    const uint32_t header[DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_LAYER_PAYLOAD_MAGIC,
        packed ? DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED : DS4_SESSION_LAYER_PAYLOAD_VERSION,
        (uint32_t)s->ctx_size, s->prefill_cap, 128u, 128u, g->ctx + 1u, pos,
        DS4_N_LAYER, 512u, 128u, layer_start, layer_end, raw_live,
    };
    for (uint32_t i = 0; i < DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, header[i], err, errlen) != 0) return 1;
    for (uint32_t pass = 0; pass < 2; pass++)
        for (uint32_t il = layer_start; il <= layer_end; il++)
            if (payload_write_u32(fp, ds41_layer_comp_rows(il, pos), err, errlen) != 0) return 1;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = layer_start; rc == 0 && il <= layer_end; il++) {
        for (uint32_t r = 0; rc == 0 && r < raw_live; r++) {
            const uint32_t p = pos - raw_live + r;
            const uint64_t off = (uint64_t)(p % 128u) * 512u * sizeof(float);
            rc = packed ? payload_write_tensor_span_packed(fp, g->window[il], off, 1, 512u, DS4_GPU_ACT_FP8_E8M0,
                                                           buf, DS4_SESSION_IO_CHUNK, err, errlen) :
                payload_write_tensor_span(fp, g->window[il], off, 512u * sizeof(float),
                                          buf, DS4_SESSION_IO_CHUNK, err, errlen);
        }
        if (rc != 0 || !ds41_kv_source(il)) continue;
        const uint32_t o = ds41_kv_owner(il), rows = ds41_layer_comp_rows(il, pos);
        const uint32_t tag = packed ? DS41_PAYLOAD_TAG_PACKED : DS41_PAYLOAD_TAG_F32;
        const ds41_state_span comp = {g->compressed[o], (uint64_t)rows * ds41_comp_row_bytes(),
                                      DS4_GPU_ACT_FP4_E4M3, 512u, ds41_kv_packed()};
        const ds41_state_span keys = {g->index_cache[o], (uint64_t)rows * ds41_key_row_bytes(),
                                      DS4_GPU_ACT_FP4_E8M0, 128u, ds41_kv_packed()};
        rc = ds41_span_write(fp, &comp, tag, buf, err, errlen);
        if (rc == 0) rc = ds41_span_write(fp, &keys, tag, buf, err, errlen);
        if (rc == 0 && o < 3)
            rc = payload_write_tensor_span(fp, g->previous_kv[o], 0, 512u * sizeof(float),
                buf, DS4_SESSION_IO_CHUNK, err, errlen);
        if (rc == 0 && o < 3)
            rc = payload_write_tensor_span(fp, g->previous_score[o], 0, 512u * sizeof(float),
                buf, DS4_SESSION_IO_CHUNK, err, errlen);
    }
    free(buf);
    return rc;
}

static int ds41_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
        const int *tokens, uint32_t n_tokens, uint32_t layer_start, uint32_t layer_end,
        bool *changed, char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || layer_start != g->layer_start || layer_end != g->layer_end) {
        payload_set_err(err, errlen, "requested V4.1 KV shard does not match loaded slice");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    uint32_t h[DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS; i++)
        if (payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    const uint32_t pos = h[7];
    const uint32_t raw_live = pos < 128u ? pos : 128u;
    const bool packed = h[1] == DS4_SESSION_LAYER_PAYLOAD_VERSION_PACKED;
    if (h[0] != DS4_SESSION_LAYER_PAYLOAD_MAGIC ||
        (h[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION && !packed) ||
        h[4] != 128u || h[5] != 128u || h[8] != DS4_N_LAYER || h[9] != 512u || h[10] != 128u ||
        h[11] != layer_start || h[12] != layer_end || h[13] != raw_live ||
        pos != n_tokens || pos >= g->ctx || h[2] > (uint32_t)s->ctx_size) {
        payload_set_err(err, errlen, "V4.1 KV shard does not match this stage or its context");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "KV shard token is outside vocabulary");
            return 1;
        }
    }
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t il = layer_start; il <= layer_end; il++) {
            uint32_t rows = 0;
            if (payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
            if (rows != ds41_layer_comp_rows(il, pos)) {
                payload_set_err(err, errlen, "V4.1 KV shard row count does not match its token count");
                return 1;
            }
        }
    }
    if (ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before V4.1 KV shard restore");
        return 1;
    }
    *changed = true;
    s->checkpoint_valid = false;
    ds41_graph_reset(g);
    g->valid = false;
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t il = layer_start; rc == 0 && il <= layer_end; il++) {
        for (uint32_t r = 0; rc == 0 && r < raw_live; r++) {
            const uint32_t p = pos - raw_live + r;
            const uint64_t off = (uint64_t)(p % 128u) * 512u * sizeof(float);
            rc = packed ? payload_read_tensor_span_packed(fp, g->window[il], off, 1, 512u, DS4_GPU_ACT_FP8_E8M0,
                                                          buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen) :
                payload_read_tensor_span(fp, g->window[il], off, 512u * sizeof(float),
                                         buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
        }
        if (rc != 0 || !ds41_kv_source(il)) continue;
        const uint32_t o = ds41_kv_owner(il), rows = ds41_layer_comp_rows(il, pos);
        const uint32_t tag = packed ? DS41_PAYLOAD_TAG_PACKED : DS41_PAYLOAD_TAG_F32;
        const ds41_state_span comp = {g->compressed[o], (uint64_t)rows * ds41_comp_row_bytes(),
                                      DS4_GPU_ACT_FP4_E4M3, 512u, ds41_kv_packed()};
        const ds41_state_span keys = {g->index_cache[o], (uint64_t)rows * ds41_key_row_bytes(),
                                      DS4_GPU_ACT_FP4_E8M0, 128u, ds41_kv_packed()};
        rc = ds41_span_read(fp, &comp, tag, buf, &remaining, err, errlen);
        if (rc == 0) rc = ds41_span_read(fp, &keys, tag, buf, &remaining, err, errlen);
        if (rc == 0 && o < 3)
            rc = payload_read_tensor_span(fp, g->previous_kv[o], 0, 512u * sizeof(float),
                buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
        if (rc == 0 && o < 3)
            rc = payload_read_tensor_span(fp, g->previous_score[o], 0, 512u * sizeof(float),
                buf, DS4_SESSION_IO_CHUNK, &remaining, err, errlen);
    }
    free(buf);
    if (rc == 0 && remaining != 0) {
        payload_set_err(err, errlen, "KV shard has trailing payload bytes");
        rc = 1;
    }
    if (rc == 0 && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after V4.1 KV shard restore");
        rc = 1;
    }
    if (rc == 0) {
        for (uint32_t i = 0; i < 3 && i < pos; i++)
            g->history.tail[i] = (int32_t)g->token_map[tokens[pos - 1u - i]];
        g->pos = pos;
        g->valid = true;
        token_vec_free(&s->checkpoint);
        memset(&s->checkpoint, 0, sizeof(s->checkpoint));
        for (uint32_t i = 0; i < n_tokens; i++) token_vec_push(&s->checkpoint, tokens[i]);
        s->checkpoint_valid = true;
        s->helper_generation++;
    }
    return rc;
}

static uint32_t ds41_state_spans(ds41_gpu_graph *g, uint32_t pos,
                                 ds41_state_span spans[54]) {
    uint32_t n = 0;
    const uint32_t raw = pos < 128u ? pos : 128u;
    for (uint32_t il = 0; il < 40; il++)
        spans[n++] = (ds41_state_span){g->window[il], (uint64_t)raw * 512u * 4u, DS4_GPU_ACT_FP8_E8M0, 512u, false};
    for (uint32_t i = 0; i < 4; i++) {
        const uint32_t live = pos / (i < 3 ? 2u : 1u);
        spans[n++] = (ds41_state_span){g->compressed[i], (uint64_t)live * ds41_comp_row_bytes(),
                                       DS4_GPU_ACT_FP4_E4M3, 512u, ds41_kv_packed()};
        spans[n++] = (ds41_state_span){g->index_cache[i], (uint64_t)live * ds41_key_row_bytes(),
                                       DS4_GPU_ACT_FP4_E8M0, 128u, ds41_kv_packed()};
        if (i < 3 && (pos & 1u)) {
            spans[n++] = (ds41_state_span){g->previous_kv[i], 512u * 4u, -1, 512u, false};
            spans[n++] = (ds41_state_span){g->previous_score[i], 512u * 4u, -1, 512u, false};
        }
    }
    return n;
}

static uint32_t ds41_payload_tag(void) {
    static int f32 = -1;
    if (f32 < 0) f32 = getenv("DS4_V41_PAYLOAD_F32") != NULL;
    return f32 ? DS41_PAYLOAD_TAG_F32 : DS41_PAYLOAD_TAG_PACKED;
}

static uint64_t ds41_span_rows(const ds41_state_span *sp) {
    return sp->bytes / (sp->packed ? ds4_kvpack_row_bytes(sp->format, sp->width) : (uint64_t)sp->width * 4u);
}

static uint64_t ds41_span_payload_bytes(const ds41_state_span *sp, uint32_t tag) {
    if (sp->format < 0) return sp->bytes;
    return ds41_span_rows(sp) * (tag == DS41_PAYLOAD_TAG_PACKED ?
        ds4_kvpack_row_bytes(sp->format, sp->width) : (uint64_t)sp->width * 4u);
}

static int ds41_span_write(FILE *fp, const ds41_state_span *sp, uint32_t tag, uint8_t *buf,
                           char *err, size_t errlen) {
    const bool packed = tag == DS41_PAYLOAD_TAG_PACKED;
    if (sp->format < 0 || packed == sp->packed)
        return payload_write_tensor_span(fp, sp->tensor, 0, sp->bytes, buf, DS4_SESSION_IO_CHUNK, err, errlen);
    return packed ?
        payload_write_tensor_span_packed(fp, sp->tensor, 0, ds41_span_rows(sp), sp->width, sp->format,
                                         buf, DS4_SESSION_IO_CHUNK, err, errlen) :
        payload_write_packed_tensor_rows_f32(fp, sp->tensor, 0, ds41_span_rows(sp), sp->width, sp->format,
                                             buf, DS4_SESSION_IO_CHUNK, err, errlen);
}

static int ds41_span_read(FILE *fp, const ds41_state_span *sp, uint32_t tag, uint8_t *buf,
                          uint64_t *remaining, char *err, size_t errlen) {
    const bool packed = tag == DS41_PAYLOAD_TAG_PACKED;
    if (sp->format < 0 || packed == sp->packed)
        return payload_read_tensor_span(fp, sp->tensor, 0, sp->bytes, buf, DS4_SESSION_IO_CHUNK,
                                        remaining, err, errlen);
    return packed ?
        payload_read_tensor_span_packed(fp, sp->tensor, 0, ds41_span_rows(sp), sp->width, sp->format,
                                        buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen) :
        payload_read_f32_into_packed_tensor_rows(fp, sp->tensor, 0, ds41_span_rows(sp), sp->width,
                                                 sp->format, buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
}

static uint64_t ds41_payload_body_bytes(ds41_gpu_graph *g, uint32_t pos, uint32_t tag) {
    ds41_state_span spans[54];
    const uint32_t n = ds41_state_spans(g, pos, spans);
    uint64_t bytes = ((uint64_t)pos + DS4_N_VOCAB) * sizeof(float);
    for (uint32_t i = 0; i < n; i++) bytes += ds41_span_payload_bytes(&spans[i], tag);
    return bytes;
}

static bool ds41_graph_is_stage(const ds41_gpu_graph *g) {
    return g->layer_start || g->layer_end + 1u != DS4_N_LAYER;
}

static int ds41_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (ds41_graph_is_stage(g)) {
        payload_set_err(err, errlen, "V4.1 pipeline stages do not save session snapshots yet");
        return 1;
    }
#if defined(__APPLE__)
    ds4_spec_held_drop(&s->spec_held);
    if (!ds41_dfly_flush_keep(g)) {
        payload_set_err(err, errlen, "V4.1 DFly2 kept state failed to flush before save");
        return 1;
    }
#endif
    if (!ds41_family_checkpoint_current(s) || !ds4_gpu_synchronize()) {
        payload_set_err(err, errlen, "V4.1 graph has no complete frontier to save");
        return 1;
    }
    const uint32_t tag = ds41_payload_tag();
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION,
        g->ctx, 1, 128, 128, g->ctx + 1u, g->pos, 40, 512, 128, DS4_N_VOCAB, tag
    };
    for (uint32_t i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, h[i], err, errlen)) return 1;
    for (int i = 0; i < s->checkpoint.len; i++)
        if (payload_write_u32(fp, (uint32_t)s->checkpoint.v[i], err, errlen)) return 1;
    if (ds4_session_payload_write_logits(s, fp, err, errlen)) return 1;
    ds41_state_span spans[54];
    const uint32_t n = ds41_state_spans(g, g->pos, spans);
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    int rc = 0;
    for (uint32_t i = 0; i < n && !rc; i++) rc = ds41_span_write(fp, &spans[i], tag, buf, err, errlen);
    free(buf);
    return rc;
}

static int ds41_load_payload(ds4_session *s, FILE *fp, const uint32_t *h,
                              uint64_t remaining, char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (ds41_graph_is_stage(g)) {
        payload_set_err(err, errlen, "V4.1 pipeline stages do not load session snapshots yet");
        return 1;
    }
#if defined(__APPLE__)
    ds4_spec_held_drop(&s->spec_held);
    (void)ds41_dfly_flush_keep(g);
#endif
    const uint32_t pos = h[7];
    if (!s->ds41_graph_ready || !pos || pos >= g->ctx || pos >= h[2] || h[2] > 1048576u ||
        h[3] != 1 || h[4] != 128 || h[5] != 128 || h[6] != h[2] + 1u ||
        h[8] != 40 || h[9] != 512 || h[10] != 128 || h[11] != DS4_N_VOCAB ||
        (h[12] != DS41_PAYLOAD_TAG_F32 && h[12] != DS41_PAYLOAD_TAG_PACKED) ||
        remaining != ds41_payload_body_bytes(g, pos, h[12])) {
        payload_set_err(err, errlen, "invalid V4.1 snapshot dimensions or size");
        return 1;
    }
    ds4_tokens tokens = {0};
    int rc = 0;
    for (uint32_t i = 0; i < pos; i++) {
        uint32_t token;
        if (payload_read_u32(fp, &token, &remaining, err, errlen) || token >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "invalid V4.1 snapshot token");
            rc = 1;
            break;
        }
        token_vec_push(&tokens, (int)token);
    }
    if (!rc && !ds4_gpu_synchronize()) rc = 1;
    if (!rc) {
        s->checkpoint_valid = false;
        g->valid = false;
        rc = ds4_session_payload_read_logits(s, fp, &remaining, err, errlen);
        ds41_state_span spans[54];
        const uint32_t n = ds41_state_spans(g, pos, spans);
        uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
        for (uint32_t i = 0; i < n && !rc; i++)
            rc = ds41_span_read(fp, &spans[i], h[12], buf, &remaining, err, errlen);
        free(buf);
        if (!rc) {
            ds41_graph_reset(g);
            for (uint32_t i = 0; i < 3 && i < pos; i++)
                g->history.tail[i] = (int32_t)g->token_map[tokens.v[pos - 1u - i]];
            g->pos = pos;
            ds4_tokens_copy(&s->checkpoint, &tokens);
            s->checkpoint_valid = true;
        }
    }
    ds4_tokens_free(&tokens);
    return rc;
}

static uint64_t ds41_family_payload_bytes(ds4_session *s) {
    if (!ds41_family_checkpoint_current(s) || ds41_graph_is_stage(&s->ds41_graph)) return 0;
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) +
           ds41_payload_body_bytes(&s->ds41_graph, (uint32_t)s->checkpoint.len, ds41_payload_tag());
}

static int ds41_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    return ds41_save_payload(s, fp, err, errlen);
}

static int ds41_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen) {
    const int rc = ds41_load_payload(s, fp, h, remaining, err, errlen);
    if (rc == 0) s->helper_generation++;
    return rc;
}
#endif
#ifndef DS4_NO_GPU
static int ds41_family_collect_imatrix(ds4_engine *e, char *dataset, size_t dataset_len,
                                       const char *dataset_path, const char *output_path,
                                       int ctx_size, int max_prompts, int max_tokens,
                                       int min_expert_samples) {
    return ds4_engine_collect_sequential_imatrix(e, dataset, dataset_len, dataset_path,
                                                 output_path, ctx_size, max_prompts,
                                                 max_tokens, min_expert_samples, true);
}
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_engine_is_stage(const ds4_engine *e) {
    return e->weights.bound_layer_start ||
        e->weights.bound_layer_end + 1u != DS4_N_LAYER;
}

static bool ds41_engine_shares_workspace(const ds4_engine *e) {
    return ds4_engine_session_workspace_allowed(e);
}

static uint64_t ds41_streamed_workspace(const ds4_engine *e, int ctx, bool *borrow) {
    *borrow = ds41_engine_shares_workspace(e) && e->ds41_shared_workspace &&
        ds41_workspace_fits(e->ds41_shared_workspace, (uint32_t)ctx, e->weights.bound_layer_start,
                            e->weights.bound_layer_end);
    return *borrow || e->ds41_workspace_users ? e->ds41_shared_bytes : 0;
}

void ds41_shared_workspace_free(ds4_engine *e) {
    if (!e || !e->ds41_shared_workspace) return;
    ds41_workspace_release(e->ds41_shared_workspace, true);
    free(e->ds41_shared_workspace);
    e->ds41_shared_workspace = NULL;
    e->ds41_shared_bytes = 0;
}

static void ds41_shared_workspace_adopt(ds4_engine *e, ds41_gpu_graph *g) {
    ds41_gpu_graph *holder = calloc(1, sizeof(*holder));
    if (!holder) return;
    holder->ctx = g->ctx;
    holder->layer_start = g->layer_start;
    holder->layer_end = g->layer_end;
    holder->prefill_cap = g->prefill_cap;
    holder->carry_cap = g->carry_cap;
    holder->compact_carry = g->compact_carry;
    holder->prefill_alias = g->prefill_alias;
    ds41_workspace_take(holder, g);
    g->workspace_borrowed = true;
    e->ds41_shared_bytes = ds41_workspace_bytes(holder);
    g->allocation_bytes -= e->ds41_shared_bytes;
    e->ds41_shared_workspace = holder;
    fprintf(stderr, "ds4: shared V4.1 session prefill workspace: %u rows, %u carried, %.2f GiB once; each further "
                    "session costs its caches and its own buffers\n",
            holder->prefill_cap, holder->carry_cap, ds4_bytes_to_gib(e->ds41_shared_bytes));
}

static bool ds41_dfly_on(const ds4_engine *e) {
    return e && e->dflash && e->support_kind == DS4_SUPPORT_DFLASH && e->ds41_dfly.ready;
}

static bool ds41_spec_stage_on(const ds4_engine *e) {
    return e && e->dflash && e->backend == DS4_BACKEND_METAL &&
        e->distributed.role != DS4_DISTRIBUTED_NONE && e->distributed.layers.set && !e->tp.active;
}

static bool ds41_streamed_drafter_here(const ds4_engine *e) {
    return e->ssd_streaming && !e->tp.planned_worker && !(e->tp.active && e->tp.rank != 0) && ds41_dfly_on(e);
}

static bool ds41_streamed_drafter_compatible(const ds4_engine *e) {
    if (!ds41_streamed_drafter_here(e)) return true;
    const uint32_t block = e->ds41_dfly.block_size;
    if (block > DS4_TP_BATCH_MAX_ROWS) {
        fprintf(stderr, "ds4: V4.1 streamed drafter takes a draft block of at most %u rows, not %u\n",
                DS4_TP_BATCH_MAX_ROWS, block);
        return false;
    }
    return true;
}

static bool ds41_plan_dfly_here(const ds4_engine *e) {
#if defined(__APPLE__)
    if (!e) return false;
    if (e->ssd_streaming) return ds41_streamed_drafter_here(e) && e->dflash;
    const bool stage = ds41_spec_stage_on(e);
    const bool tp = e->tp.active || e->tp.planned_world > 1u;
    const bool tp_worker = e->tp.active ? e->tp.rank != 0 : e->tp.planned_worker;
    return ds41_dfly_on(e) && e->backend == DS4_BACKEND_METAL &&
        (stage ? e->distributed.layers.has_output
               : (!tp || (!tp_worker && !e->tp.vocab_split)));
#else
    (void)e;
    return false;
#endif
}

static bool ds41_plan_drafts(const ds4_engine *e) {
#if defined(__APPLE__)
    if (!e || e->ssd_streaming || e->backend != DS4_BACKEND_METAL) return false;
    if (ds41_plan_dfly_here(e) || ds41_spec_stage_on(e)) return true;
    const bool tp = e->tp.active || e->tp.planned_world > 1u;
    const bool tp_worker = e->tp.active ? e->tp.rank != 0 : e->tp.planned_worker;
    return tp && e->dflash && !e->tp.vocab_split && e->distributed.role == DS4_DISTRIBUTED_NONE &&
        (tp_worker || e->support_kind == DS4_SUPPORT_DFLASH);
#else
    (void)e;
    return false;
#endif
}

static uint64_t ds41_session_spec_bytes(const ds4_engine *e) {
#if defined(__APPLE__)
    const bool dfly_here = ds41_plan_dfly_here(e);
    const bool drafts = ds41_plan_drafts(e);
    const uint64_t dspark_bytes = drafts ? ds41_dspark_state_bytes(true) : 0u;
    const uint64_t dfly_bytes = dfly_here ?
        ds41_dfly_state_bytes(&e->ds41_dfly) +
        (uint64_t)e->ds41_dfly.block_size * sizeof(ds41_gpu_graph) + sizeof(ds41_prefill_row) : 0u;
    return ds4_add_sat_u64(dspark_bytes, dfly_bytes);
#else
    (void)e;
    return 0u;
#endif
}

static uint64_t ds41_q4_tensor_bytes(const ds4_tensor *w) {
    if (!w || (w->type != DS4_TENSOR_Q8_0 && w->type != DS4_TENSOR_BF16) ||
        w->ndim < 2 || (w->dim[0] % 32u) != 0)
        return 0u;
    return (uint64_t)w->dim[1] * ((uint64_t)w->dim[0] / 32u) * 18u;
}

static uint64_t ds41_dfly_q4_bytes(const ds4_engine *e) {
#if defined(__APPLE__)
    if (!ds41_plan_dfly_here(e) || !e->weights.output) return 0u;
    uint64_t bytes = 0u;
    if (ds41_draft_head_mode() != 0u) bytes = ds4_add_sat_u64(bytes, ds41_q4_tensor_bytes(e->weights.output));
    if (!e->quality && ds41_dfly_ac_q4_on()) {
        const ds41_dfly_weights *dw = &e->ds41_dfly;
        const ds4_tensor *src[DS41_AC_Q4_COUNT] = {
            dw->fix_gate, dw->fix_up, dw->fix_down, dw->ac_q_in, dw->ac_q_b, dw->ac_kv_in, dw->ac_out_b,
            dw->ac_out_a,
        };
        for (int i = 0; i < DS41_AC_Q4_COUNT; i++)
            bytes = ds4_add_sat_u64(bytes, ds41_q4_tensor_bytes(src[i]));
    }
    return bytes;
#else
    (void)e;
    return 0u;
#endif
}

static bool ds41_family_slice_context(const ds4_engine *e, int ctx_size, ds4_context_memory *out) {
    uint32_t ls = 0, le = 0;
    if (!e || !out || e->distributed.role == DS4_DISTRIBUTED_NONE || !e->distributed.layers.set || ctx_size <= 0 ||
        !ds4_engine_layer_slice(e, DS4_N_LAYER, &ls, &le, NULL, 0))
        return false;
    *out = ds41_layers_context((uint32_t)ctx_size, ls, le);
    return true;
}

static uint32_t ds41_streaming_min_cache_experts(const ds4_engine *e, const ds4_context_memory *mem) {
    (void)e;
    (void)mem;
    return 1u;
}

static uint64_t ds41_streamed_private_bytes(const ds4_engine *e) {
    if (!e->ssd_streaming) return 0;
    uint64_t bytes = 2u * (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (e->directional_steering_file) bytes += (uint64_t)DS4_N_LAYER * DS4_N_EMBD * sizeof(float);
    return bytes;
}

static void ds41_family_session_context(const ds4_engine *e, ds4_context_memory *mem) {
    const uint64_t own = ds4_add_sat_u64(ds41_session_spec_bytes(e), ds41_streamed_private_bytes(e));
    if (own) ds4_context_memory_add_scratch(mem, own, 0);
    const uint64_t q4 = ds41_dfly_q4_bytes(e);
    if (q4) {
        ds4_context_memory_add_scratch(mem, q4, 0);
        mem->process_scratch_bytes = ds4_add_sat_u64(mem->process_scratch_bytes, q4);
    }
}

static uint64_t ds41_engine_sessions_bytes(const ds4_engine *e, uint32_t ctx, uint32_t sessions) {
    const uint32_t start = e->weights.bound_layer_start, end = e->weights.bound_layer_end;
    const uint64_t each = ds4_add_sat_u64(ds41_graph_slice_bytes(ctx, start, end),
                                          ds4_add_sat_u64(ds41_session_spec_bytes(e),
                                                          ds41_streamed_private_bytes(e)));
    if (sessions < 2u) return each;
    const uint64_t shared = ds41_engine_shares_workspace(e) ? ds41_workspace_slice_bytes(ctx, start, end) : 0u;
    return ds4_add_sat_u64(each, ds4_mul_sat_u64(each - shared, sessions - 1u));
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static uint32_t ds41_engram_gpu_plan_mask_for(const ds4_engine *e, uint32_t preferred_first, uint64_t *bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!e || !ds41_engram_gpu_on() || e->backend != DS4_BACKEND_METAL || e->ssd_streaming ||
        e->gpu_table_refused || ds4_disk_rows_tables_remote() || ds4_disk_rows_leader() ||
        !ds4_gpu_model_residency_planned() || e->model.fd < 0)
        return 0;
    uint64_t table_bytes[2] = {0, 0};
    const uint32_t start = e->weights.bound_layer_start, end = e->weights.bound_layer_end;
    for (uint32_t i = 0; i < 2u; i++) {
        const uint32_t il = i ? 14u : 1u;
        if (il < start || il > end) continue;
        const ds4_tensor *t = model_find_tensor(&e->model, i ? "blk.14.engram_embd.weight" : "blk.1.engram_embd.weight");
        if (!t || t->ndim != 2 || t->type != 24 || t->dim[0] != DS4_ENGRAM_ROW_BYTES ||
            !t->dim[1] || t->dim[1] > UINT32_MAX) continue;
        table_bytes[i] = ds41_engram_map_bytes(t->abs_offset, (uint32_t)t->dim[1]);
    }
    if (!table_bytes[0] && !table_bytes[1]) return 0;
    const uint64_t room = ds4_gpu_resident_limit();
    const uint64_t ceiling = (e == g_ds41_admit_engine && g_ds41_admit_ceiling != 0)
        ? g_ds41_admit_ceiling : ds4_gpu_memory_ceiling();
    uint64_t limit = ceiling != 0 && (room == 0 || ceiling < room) ? ceiling : room;
    const int dist = e->tp.active || e->tp.ctx != NULL || e->tp.planned_worker ||
                     e->tp.preshard_world > 1u || e->distributed.role != DS4_DISTRIBUTED_NONE ||
                     ds41_engine_is_stage(e);
    limit = ds41_engram_gpu_residency_cap(limit, ds4_gpu_recommended_working_set_size(), dist);
    uint64_t base = e->startup_model_span_bytes;
    if (!base && e->model.size > e->model.tensor_data_pos)
        base = e->model.size - e->model.tensor_data_pos;
    base = ds4_add_sat_u64(base, ds41_e4m3_bytes(start, end));
    base = ds4_add_sat_u64(base, e->tp.packed_bytes);
    base = ds4_add_sat_u64(base, ds41_dfly_q4_bytes(e));
    if (!e->tp.planned_worker && e->mtp_model.size > e->mtp_model.tensor_data_pos)
        base = ds4_add_sat_u64(base, e->mtp_model.size - e->mtp_model.tensor_data_pos);
    if (e->vision_model.size > e->vision_model.tensor_data_pos)
        base = ds4_add_sat_u64(base, e->vision_model.size - e->vision_model.tensor_data_pos);
    base = ds4_add_sat_u64(base, e->vision_cache_bytes);
    const uint32_t ctx = (e == g_ds41_admit_engine && g_ds41_admit_ctx > 0) ? g_ds41_admit_ctx : 4096u;
    const uint64_t session_bytes = e->launch_session_bytes != 0
        ? e->launch_session_bytes
        : ds41_engine_sessions_bytes(e, ctx, engine_placement_session_count(e));
    base = ds4_add_sat_u64(base, session_bytes);
    return ds41_engram_gpu_admit_tables_ordered(table_bytes, base, limit, preferred_first, bytes_out);
}

static uint32_t ds41_engram_gpu_plan_mask(const ds4_engine *e, uint64_t *bytes_out) {
    return ds41_engram_gpu_plan_mask_for(e, 0u, bytes_out);
}

static uint64_t ds41_family_gpu_table_bytes(const ds4_engine *e) {
    uint64_t bytes = 0;
    (void)ds41_engram_gpu_plan_mask(e, &bytes);
    return bytes;
}

static void ds41_engram_gpu_prepare_engine(const ds4_engine *e, const ds41_gpu_graph *g) {
    if (!e || !g || e->tp.ctx || !ds41_engram_gpu_on()) return;
    const uint32_t plan_mask = ds41_engram_gpu_plan_mask(e, NULL);
    for (uint32_t table = 0; table < 2u; table++) {
        if (!ds41_graph_owns_engram(g, table)) continue;
        if ((plan_mask & (1u << table)) != 0u) {
            if (ds41_engram_gpu_for(&e->model, &g->table[table], table, e->launch_session_bytes, true))
                ds4_disk_table_note_mapped(e->model.fd, g->table[table].offset,
                                           (uint64_t)g->table[table].rows * DS4_ENGRAM_ROW_BYTES);
        } else {
            ds41_engram_gpu_mark_refused(&e->model, &g->table[table], table);
        }
    }
}

static void ds41_engram_gpu_prepare_admitted(const ds4_model *m, const ds41_gpu_graph *g) {
    if (m && g && g_ds41_admit_engine && g_ds41_admit_engine->model.map == m->map && !g_ds41_admit_engine->tp.ctx)
        ds41_engram_gpu_prepare_engine(g_ds41_admit_engine, g);
}

static uint32_t ds41_engram_file_avail_mask(const ds4_engine *e) {
    return (e && e->tp_engram_local_mask_set) ? (e->tp_engram_local_mask & 3u) : 3u;
}

static uint32_t ds41_engram_rank_caps(const ds4_engine *e, uint32_t *fits_mask_out) {
    if (fits_mask_out) *fits_mask_out = 0u;
    if (!e || e->backend != DS4_BACKEND_METAL || e->ssd_streaming || e->model.fd < 0) return 0u;
    const uint32_t avail = ds41_engram_file_avail_mask(e);
    if (avail == 0u) return 0u;
    const uint32_t gpu_m0 = ds41_engram_gpu_plan_mask_for(e, 0u, NULL) & avail;
    const uint32_t gpu_m1 = ds41_engram_gpu_plan_mask_for(e, 1u, NULL) & avail;
    const uint32_t gpu_cap = ((gpu_m0 & 1u) ? 1u : 0u) + ((gpu_m0 & 2u) ? 1u : 0u);
    uint64_t raw[2] = {0u, 0u};
    const uint32_t start = e->weights.bound_layer_start, end = e->weights.bound_layer_end;
    uint32_t fits_mask = ((gpu_m0 & 1u) | (gpu_m1 & 2u)) & avail;
    for (uint32_t i = 0; i < 2u; i++) {
        if ((avail & (1u << i)) == 0u) continue;
        const uint32_t il = i ? 14u : 1u;
        if (il < start || il > end) continue;
        const ds4_tensor *t = model_find_tensor(&e->model, i ? "blk.14.engram_embd.weight" : "blk.1.engram_embd.weight");
        if (!t || t->ndim != 2 || t->type != 24 || t->dim[0] != DS4_ENGRAM_ROW_BYTES ||
            !t->dim[1] || t->dim[1] > UINT32_MAX) continue;
        raw[i] = (uint64_t)(uint32_t)t->dim[1] * DS4_ENGRAM_ROW_BYTES;
        if (ds4_disk_table_fits_ram_strict(raw[i])) fits_mask |= 1u << i;
    }
    const uint32_t ram_cap = ds4_disk_table_ram_capacity(raw[0], raw[1]);
    const uint32_t max_avail = ((avail & 1u) ? 1u : 0u) + ((avail & 2u) ? 1u : 0u);
    uint32_t cap = ram_cap > gpu_cap ? ram_cap : gpu_cap;
    if (cap > max_avail) cap = max_avail;
    if (fits_mask_out) *fits_mask_out = fits_mask & avail;
    return cap;
}

static void ds41_engram_prepare_model_for(const ds4_engine *e, uint32_t preferred_first,
                                          uint32_t max_tables, uint32_t *own_mask_out) {
    if (own_mask_out) *own_mask_out = 0u;
    if (!e || e->backend != DS4_BACKEND_METAL || e->ssd_streaming ||
        ds4_disk_rows_tables_remote() || ds4_disk_rows_leader() || e->model.fd < 0)
        return;
    const uint32_t avail = ds41_engram_file_avail_mask(e);
    if (avail == 0u || max_tables == 0u) return;
    const uint32_t plan_mask = ds41_engram_gpu_plan_mask_for(e, preferred_first, NULL) & avail;
    const uint32_t start = e->weights.bound_layer_start, end = e->weights.bound_layer_end;
    const uint32_t first = preferred_first & 1u;
    uint32_t own_mask = 0u, owned_count = 0u;
    for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t table = first ^ k;
        if ((avail & (1u << table)) == 0u) continue;
        const uint32_t il = table ? 14u : 1u;
        if (il < start || il > end) continue;
        const ds4_tensor *t = model_find_tensor(&e->model,
                                                table ? "blk.14.engram_embd.weight" : "blk.1.engram_embd.weight");
        if (!t || t->ndim != 2 || t->type != 24 || t->dim[0] != DS4_ENGRAM_ROW_BYTES ||
            !t->dim[1] || t->dim[1] > UINT32_MAX)
            continue;
        const uint32_t rows = (uint32_t)t->dim[1];
        const uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
        const ds4_engram_table tbl = {.fd = e->model.fd, .offset = t->abs_offset, .rows = rows};
        bool pinned = false;
        if (owned_count < max_tables && (plan_mask & (1u << table)) != 0u) {
            if (ds41_engram_gpu_for(&e->model, &tbl, table, e->launch_session_bytes, true) != NULL) {
                ds4_disk_table_note_mapped(e->model.fd, t->abs_offset, bytes);
                pinned = true;
                own_mask |= 1u << table;
                owned_count++;
            }
        } else {
            ds41_engram_gpu_mark_refused(&e->model, &tbl, table);
        }
        if (!pinned && owned_count < max_tables && e->model_path && e->model_path[0]) {
            if (g_ds41_engram_ram[table].map &&
                g_ds41_engram_ram_model[table] == e->model.map &&
                g_ds41_engram_ram[table].offset == t->abs_offset &&
                g_ds41_engram_ram[table].rows == rows) {
                own_mask |= 1u << table;
                owned_count++;
            } else if (ds4_disk_table_fits_ram(bytes)) {
                ds4_engram_table opened = {.fd = -1};
                if (ds4_engram_table_open_ram(&opened, e->model_path, t->abs_offset, rows)) {
                    if (opened.map) {
                        ds4_engram_table_close(&g_ds41_engram_ram[table]);
                        g_ds41_engram_ram[table] = opened;
                        g_ds41_engram_ram_model[table] = e->model.map;
                        own_mask |= 1u << table;
                        owned_count++;
                    } else {
                        ds4_engram_table_close(&opened);
                    }
                }
            }
        }
    }
    if (own_mask_out) *own_mask_out = own_mask;
}

static void ds41_engram_gpu_prepare_model(const ds4_engine *e) {
    ds41_engram_prepare_model_for(e, 0u, 2u, NULL);
}

static void ds41_engram_gpu_prepare_admitted_model(const ds4_model *m) {
    if (m && g_ds41_admit_engine && g_ds41_admit_engine->model.map == m->map && !g_ds41_admit_engine->tp.ctx)
        ds41_engram_prepare_model_for(g_ds41_admit_engine, 0u, 2u, NULL);
}
#endif

typedef struct {
    uint64_t budget;
    uint64_t fixed;
    uint64_t expert;
    const char *source;
} ds41_memory_law;

static bool ds41_memory_law_for_host(ds4_engine *e, uint64_t host, uint64_t recommended,
                                     uint64_t wired_limit, ds41_memory_law *law) {
    const uint64_t gib = UINT64_C(1073741824);
    memset(law, 0, sizeof(*law));
    if (!host || (!wired_limit && !recommended)) return false;
    law->budget = host / 8u * 7u;
    law->source = "7/8 of RAM";
    if (law->budget > recommended) { law->budget = recommended; law->source = "Metal's recommended working set"; }
    if (wired_limit) {
        law->budget = wired_limit < host ? wired_limit : host;
        law->source = "iogpu.wired_limit_mb";
    }
    const uint64_t ceiling = ds4_gpu_memory_ceiling();
    if (ceiling && ceiling < law->budget) {
        law->budget = ceiling;
        law->source = "memory ceiling";
    }
    uint64_t weights = g_tp_shard_model_bytes ? g_tp_shard_model_bytes : e->model.size;
    if (!g_tp_shard_model_bytes && ds41_engine_is_stage(e)) {
        ds4_model_map_span_vec spans;
        if (weights_model_map_spans(&e->weights, e->weights.bound_layer_start,
                                    e->weights.bound_layer_end,
                                    weights_have_output_head(&e->weights), &spans)) {
            weights = model_map_span_vec_total_bytes(&spans);
            free(spans.v);
        }
    }
    if (e->ssd_streaming) {
        if (e->ssd_drafter_static_bytes) weights = e->ssd_drafter_static_bytes;
        else if (!weights_streaming_non_routed_bytes(&e->weights, &weights)) return false;
    }
    weights = ds4_add_sat_u64(weights, e->vision_model.size);
    if (e->ssd_streaming) weights = ds4_add_sat_u64(weights, e->ssd_drafter_weight_bytes);
    else if (e->support_kind == DS4_SUPPORT_DFLASH && e->dflash)
        weights = ds4_add_sat_u64(weights, e->mtp_model.size);
    weights = ds4_add_sat_u64(weights, ds41_e4m3_bytes(e->weights.bound_layer_start, e->weights.bound_layer_end));
    weights = ds4_add_sat_u64(weights, ds41_dfly_q4_bytes(e));
    law->fixed = ds4_add_sat_u64(weights, 2u * gib + e->ssd_streaming_prefill_headroom_bytes);
    if (e->ssd_streaming && e->tp.planned_world > 1u) {
        const bool mesh_or_leader = !e->tp.planned_worker ||
            (e->tp.planned_world > 2u && e->tp.planned_world <= 8u);
        const uint64_t tp_slab = ds4_add_sat_u64(
            ds4_tp_slab_bytes((uint32_t)DS4_N_LAYER, (uint32_t)DS4_N_EMBD,
                              e->tp.planned_world, mesh_or_leader),
            (uint64_t)DS4_N_EMBD * sizeof(float));
        law->fixed = ds4_add_sat_u64(law->fixed, tp_slab);
    }
    if (e->ssd_streaming && !ds4_streaming_routed_expert_bytes(&e->weights, &law->expert)) return false;
    return true;
}

static bool ds41_memory_law_holds(const ds41_memory_law *law, uint64_t graph_bytes) {
    const uint64_t fixed = ds4_add_sat_u64(law->fixed, graph_bytes);
    return fixed < law->budget && !(law->expert && law->budget - fixed < law->expert);
}

static bool ds41_memory_admit_for_host(ds4_engine *e, uint64_t graph_bytes,
                                      bool fit_cache, uint64_t host,
                                      uint64_t recommended, uint64_t wired_limit) {
    ds41_memory_law law;
    if (!ds41_memory_law_for_host(e, host, recommended, wired_limit, &law)) {
        if (!law.source) fprintf(stderr, "ds4: cannot determine a safe V4.1 memory budget\n");
        return false;
    }
    const uint64_t budget = law.budget, expert = law.expert;
    const uint64_t fixed = ds4_add_sat_u64(law.fixed, graph_bytes);
    if (!ds41_memory_law_holds(&law, graph_bytes)) {
        fprintf(stderr, "ds4: V4.1 needs %.2f GiB before the expert cache; safe budget %.2f GiB (%s). "
                        "Use --ssd-streaming or a smaller context.\n",
                ds4_bytes_to_gib(fixed), ds4_bytes_to_gib(budget), law.source);
        return false;
    }
    if (expert && e->ssd_streaming_cache_experts > (budget - fixed) / expert) {
        if (!fit_cache) {
            fprintf(stderr, "ds4: no room for another V4.1 session; reduce context or the SSD expert cache\n");
            return false;
        }
        const uint32_t count = (uint32_t)((budget - fixed) / expert);
        fprintf(stderr, "ds4: V4.1 SSD cache fitted from %u to %u experts for context/runtime headroom\n",
                e->ssd_streaming_cache_experts, count);
        e->ssd_streaming_cache_experts = count;
        e->ssd_streaming_cache_bytes = (uint64_t)count * expert;
    }
    return true;
}

static uint64_t ds41_host_memory_bytes(void) {
    uint64_t host = glm_graph_host_memory_bytes();
#ifdef __linux__
    const long pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0 && (uint64_t)pages <= UINT64_MAX / (uint64_t)page_size)
        host = (uint64_t)pages * (uint64_t)page_size;
#endif
    return host;
}

bool ds41_memory_admit(ds4_engine *e, uint64_t graph_bytes, bool fit_cache) {
    return ds41_memory_admit_for_host(e, graph_bytes, fit_cache,
        ds41_host_memory_bytes(), ds4_gpu_recommended_working_set_size(), glm_graph_wired_limit_bytes());
}

static bool ds41_sessions_admit(ds4_engine *e, uint32_t ctx) {
    const uint32_t asked = e->placement_session_count_hint > 0 ?
        (uint32_t)e->placement_session_count_hint : 1;
    if (e->ssd_streaming) return ds41_memory_admit(e, ds41_engine_sessions_bytes(e, ctx, asked), true);
    uint32_t fit = asked;
    ds41_memory_law law;
    if (asked > 1 && ds41_memory_law_for_host(e, ds41_host_memory_bytes(),
                                              ds4_gpu_recommended_working_set_size(),
                                              glm_graph_wired_limit_bytes(), &law)) {
        while (fit > 1 && !ds41_memory_law_holds(&law, ds41_engine_sessions_bytes(e, ctx, fit))) fit--;
        if (fit < asked) {
            const uint64_t first = ds41_engine_sessions_bytes(e, ctx, 1);
            fprintf(stderr,
                    "ds4: memory guard: %u batched sessions asked, %u fit: V4.1 needs %.2f GiB for the first "
                    "beside %.2f GiB, each further %.2f GiB, and its budget is %.2f GiB (%s)\n",
                    asked, fit, ds4_bytes_to_gib(first), ds4_bytes_to_gib(law.fixed),
                    ds4_bytes_to_gib(ds41_engine_sessions_bytes(e, ctx, 2) - first),
                    ds4_bytes_to_gib(law.budget), law.source);
            e->placement_session_count_hint = (int)fit;
        }
    }
    return ds41_memory_admit(e, ds41_engine_sessions_bytes(e, ctx, fit), true);
}
#endif
bool ds4_engine_ds41_layer_payload_bytes(ds4_engine *e,
                                         uint32_t layer,
                                         uint32_t raw_live,
                                         uint32_t comp_live,
                                         uint32_t index_live,
                                         bool packed,
                                         uint64_t *out) {
    (void)e;
    if (!out || layer >= DS4_N_LAYER || raw_live > 128u) return false;
    return ds41_layer_payload_tensor_bytes(layer, raw_live, comp_live, index_live, packed, out);
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_family_residual_hash(ds4_session *s, uint64_t *hash) {
    const uint64_t hc_bytes = (uint64_t)DS4_N_EMBD * DS4_N_HC * sizeof(float);
    return s->ds41_graph_ready &&
        ds4_session_tp_hash_tensor(s->ds41_graph.residual, 0, hc_bytes, hash);
}

static int ds41_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size) {
    uint32_t layer_start = 0, layer_end = 0;
    char why[160];
    if (!ds4_engine_layer_slice(e, DS4_N_LAYER, &layer_start, &layer_end, why, sizeof(why))) {
        fprintf(stderr, "ds4: %s\n", why);
        free(s);
        return 1;
    }
    if (e->distributed.role == DS4_DISTRIBUTED_NONE && !weights_layers_bound(&e->weights, layer_start, layer_end)) {
        fprintf(stderr, "ds4: a V4.1 layer slice runs as a pipeline stage (--role)\n");
        free(s);
        return 1;
    }
#if defined(__APPLE__)
    const bool stage = ds41_spec_stage_on(e);
    const bool dfly_here = e->ssd_streaming ? (ds41_streamed_drafter_here(e) && e->dflash) :
        (ds41_dfly_on(e) &&
         (ds41_alone_draft_tokens(e) > 1 || (stage && e->distributed.layers.has_output) ||
          ds41_tp_draft_tokens(e) > 1));
    const bool drafts = !e->ssd_streaming && (dfly_here || stage || ds41_tp_verifier(e));
    const uint64_t dspark_bytes = drafts ? ds41_dspark_state_bytes(true) : 0u;
    const uint64_t dfly_bytes = dfly_here ?
        ds41_dfly_state_bytes(&e->ds41_dfly) +
        (uint64_t)e->ds41_dfly.block_size * sizeof(ds41_gpu_graph) + sizeof(ds41_prefill_row) : 0u;
    const uint64_t spec_bytes = ds4_add_sat_u64(dspark_bytes, dfly_bytes);
#else
    const bool dfly_here = false;
    const bool drafts = false;
    const uint64_t spec_bytes = 0u;
#endif
    if (ctx_size <= 0 || ctx_size > 1048576) {
        free(s);
        return 1;
    }
    const bool share = ds41_engine_shares_workspace(e);
    const ds41_gpu_graph *shared = NULL;
    if (share && e->ds41_shared_workspace) {
        if (ds41_workspace_fits(e->ds41_shared_workspace, (uint32_t)ctx_size, layer_start, layer_end)) {
            shared = e->ds41_shared_workspace;
        } else if (!e->ds41_workspace_users) {
            fprintf(stderr, "ds4: the shared V4.1 prefill workspace (%u rows at ctx %u) is too small for this "
                            "session and no session holds it: it is made again\n",
                    e->ds41_shared_workspace->prefill_cap, e->ds41_shared_workspace->ctx);
            ds41_shared_workspace_free(e);
        } else {
            fprintf(stderr, "ds4: this V4.1 session keeps its own prefill workspace: the shared one (%u rows at ctx "
                            "%u) is too small for ctx %d\n",
                    e->ds41_shared_workspace->prefill_cap, e->ds41_shared_workspace->ctx, ctx_size);
        }
    }
    const uint64_t graph_bytes = ds41_graph_slice_bytes((uint32_t)ctx_size, layer_start, layer_end) -
        (shared ? ds41_workspace_slice_bytes((uint32_t)ctx_size, layer_start, layer_end) : 0u);
    if (!ds41_memory_admit(e, ds4_add_sat_u64(ds4_add_sat_u64(e->ds41_session_bytes, e->ds41_shared_bytes),
            ds4_add_sat_u64(graph_bytes, spec_bytes)), false) ||
        !ds41_graph_make(&s->ds41_graph, &e->model, &e->weights,
                         e->model_path, (uint32_t)ctx_size, e->ssd_streaming,
                         layer_start, layer_end, shared,
                         (e->tp_engram_local_mask_set ? (e->tp_engram_local_mask & 3u) : 3u))) {
        free(s);
        return 1;
    }
    s->ds41_graph.prefill_prefetch_headroom_bytes =
        e->ssd_streaming_prefill_headroom_bytes;
    if (drafts) {
        s->ds41_graph.dspark = ds41_dspark_alloc(!e->ssd_streaming);
        if (!s->ds41_graph.dspark) {
            fprintf(stderr, "ds4: V4.1 verify session state could not be allocated (%.1f MiB)\n",
                    (double)spec_bytes / 1048576.0);
            ds41_graph_free(&s->ds41_graph);
            free(s);
            return 1;
        }
    }
    if (dfly_here) {
        s->ds41_graph.dfly = ds41_dfly_alloc(&e->ds41_dfly, &e->mtp_model);
        if (!s->ds41_graph.dfly || !ds41_dfly_prepare_rows(&s->ds41_graph)) {
            fprintf(stderr, "ds4: V4.1 DFly2's session state could not be allocated (%.1f MiB)\n",
                    (double)spec_bytes / 1048576.0);
            ds41_graph_free(&s->ds41_graph);
            free(s);
            return 1;
        }
#if defined(__APPLE__)
        if (e->model.map && e->weights.output) {
            const uint32_t dh_mode = ds41_draft_head_mode();
            const bool sub_ok = dh_mode == 2u && ds41_draft_head_sub(e) != NULL;
            if (dh_mode != 0u && !sub_ok) (void)ds41_draft_head_q4(e);
            if (!e->quality && ds41_dfly_ac_q4_on())
                (void)ds41_dfly_ac_q4_prepare(e, &e->mtp_model, &e->ds41_dfly);
        }
#endif
    }
    if (drafts || dfly_here) s->ds41_graph.allocation_bytes += spec_bytes;
    if (share && !e->ds41_shared_workspace) ds41_shared_workspace_adopt(e, &s->ds41_graph);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    ds41_engram_gpu_prepare_engine(e, &s->ds41_graph);
#endif
    s->ds41_graph_ready = true;
    s->ds41_graph.quality = e->quality;
    if (ds4_steering_load(&s->ds41_graph.steer, e, "V4.1")) {
        ds41_graph_free(&s->ds41_graph);
        free(s);
        return 1;
    }
    if (e->tp.active) {
        const uint32_t world = (uint32_t)ds4_tp_world(e->tp.ctx);
        if (world < 2u || (world != 2u && e->backend != DS4_BACKEND_METAL)) {
            ds4_log(stderr, DS4_LOG_ERROR,
                    "DeepSeek V4.1 runs tensor parallelism above two machines on Metal only; "
                    "a world of %u is refused\n", (unsigned)world);
            ds41_graph_free(&s->ds41_graph);
            free(s);
            return 1;
        }
        s->ds41_graph.tp_world = world;
        s->ds41_graph.tp_rank = (uint32_t)e->tp.rank;
        ds41_tp_heads((uint32_t)e->tp.rank, world, &s->ds41_graph.tp_head0, &s->ds41_graph.tp_heads);
        s->ds41_graph.tp_out = e->tp.out_views;
        s->ds41_graph.tp_in = e->tp.in_views;
        s->ds41_graph.tp_batch_out = e->tp.batch_out_views;
        s->ds41_graph.tp_batch_in = e->tp.batch_in_views;
        s->ds41_graph.tp_head_unread = !ds4_engine_tp_head_read(e);
        if (e->tp.vocab_split) {
            const uint64_t half_bytes = (uint64_t)DS4_N_VOCAB / 2u * sizeof(float);
            s->ds41_graph.tp_logits_half = ds4_gpu_tensor_view(s->ds41_graph.logits,
                (uint64_t)e->tp.rank * half_bytes, half_bytes);
            if (!s->ds41_graph.tp_logits_half ||
                !ds4_gpu_tensor_fill_f32(s->ds41_graph.logits, 0, DS4_N_VOCAB)) {
                ds41_graph_free(&s->ds41_graph);
                free(s);
                return 1;
            }
        }
    }
    s->prefill_cap = s->ds41_graph.prefill_cap;
    s->logits = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    s->sample_probs = xmalloc((size_t)DS4_N_VOCAB * sizeof(float));
    e->ds41_session_bytes += s->ds41_graph.allocation_bytes;
    if (s->ds41_graph.workspace_borrowed) e->ds41_workspace_users++;
    s->ssd_drafter_workspace_borrowed = s->ds41_graph.workspace_borrowed;
    if (!ds4_session_tp_register(s)) {
        ds4_session_free(s);
        return 1;
    }
    *out = s;
    return 0;
}

static void ds41_family_release(ds4_session *s) {
    ds4_spec_held_print(&s->spec_held, "V4.1");
    ds4_spec_held_free(&s->spec_held);
    if (s->ds41_graph_ready) {
        (void)ds41_dfly_flush_keep(&s->ds41_graph);
        s->engine->ds41_session_bytes -= s->ds41_graph.allocation_bytes;
        if (s->ds41_graph.workspace_borrowed && s->engine->ds41_workspace_users)
            s->engine->ds41_workspace_users--;
        ds41_graph_free(&s->ds41_graph);
    } else {
        metal_graph_free(&s->graph);
    }
}

static ds4_steering *ds41_family_steering(ds4_session *s) {
    return &s->ds41_graph.steer;
}

static bool ds41_family_steering_loaded(ds4_session *s) {
    return s->ds41_graph_ready ? ds4_steering_session_loaded(s) : v4_family_steering_loaded(s);
}

static void ds41_family_set_steering_ffn(ds4_session *s, float scale) {
    if (s->ds41_graph_ready) ds4_steering_session_set_ffn(s, scale);
    else v4_family_set_steering_ffn(s, scale);
}

static float ds41_family_steering_ffn(ds4_session *s) {
    return s->ds41_graph_ready ? ds4_steering_session_ffn(s) : s->graph.directional_steering_ffn_scale;
}
#endif
#endif
static int ds41_family_set_power(ds4_session *s, int power_percent) {
    (void)s;
    if (power_percent == 100) return 0;
    fprintf(stderr, "ds4: session power throttling is not supported for DeepSeek V4.1\n");
    return 1;
}
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_stage_reset(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
#if defined(__APPLE__)
    ds4_spec_held_drop(&s->spec_held);
#endif
    if (s->ds41_graph_ready) {
#if defined(__APPLE__)
        (void)ds41_dfly_flush_keep(&s->ds41_graph);
#endif
        ds41_graph_reset(&s->ds41_graph);
    }
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    s->helper_generation++;
    return 0;
}

static int ds41_family_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                    float *logits, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    (void)hidden_dim;
    ds41_gpu_graph *g = &s->ds41_graph;
    const uint64_t residual = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    const bool ok = s->ds41_graph_ready &&
        ds4_gpu_tensor_write(g->residual, 0, last_hc, residual * sizeof(float)) &&
        ds4_gpu_tensor_write(g->pre, 0, last_hc + residual, DS4_N_HC * sizeof(float)) &&
        ds41_graph_logits(g, &e->model, &e->weights, logits);
    if (!ok) {
        if (errlen) snprintf(err, errlen, "%s V4.1 output-head hidden-state evaluation failed",
                             ds4_backend_name(e->backend));
        return 1;
    }
    return 0;
}

static int ds41_family_stage_set_position(ds4_session *s, uint32_t pos) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || !g->valid || pos > g->ctx) return 1;
    if (pos + 1u == g->pos) {
        g->history = g->history_before_step;
    } else if (pos == g->pos + 1u) {
        g->history = g->history_after_step;
    } else {
        return 1;
    }
    g->pos = pos;
    return 0;
}

static int ds41_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready) {
        if (errlen) snprintf(err, errlen, "%s V4.1 graph is not initialized",
                             ds4_backend_name(e->backend));
        return 1;
    }
    if (layer_end != g->layer_end || layer_start < g->layer_start ||
        (layer_start != g->layer_start && !(g->layer_start == 0u && g->layer_end + 1u == DS4_N_LAYER))) {
        if (errlen) snprintf(err, errlen,
                             "requested V4.1 layer slice %u:%u does not match loaded slice %u:%u",
                             layer_start, layer_end, g->layer_start, g->layer_end);
        s->checkpoint_valid = false;
        return 1;
    }
    if (g->pos != pos0) {
        if (errlen) snprintf(err, errlen, "V4.1 layer-slice position mismatch: have %u want %u",
                             g->pos, pos0);
        s->checkpoint_valid = false;
        return 1;
    }
    if (n_tokens == 0) {
        if (errlen) snprintf(err, errlen, "V4.1 layer-slice chunk is empty");
        return 1;
    }
    if (n_tokens < 2u && layer_start > g->layer_start && !s->helper_shape_valid) {
        if (errlen) snprintf(err, errlen, "V4.1 upper layer slice %u:%u needs at least two rows",
                             layer_start, layer_end);
        return 1;
    }
    if (s->helper_shape_valid &&
        (n_tokens > s->helper_piece || n_tokens > g->prefill_cap || pos0 < s->helper_pass_pos)) {
        if (errlen) snprintf(err, errlen, "V4.1 helped layer-slice chunk does not fit its pass");
        s->checkpoint_valid = false;
        return 1;
    }
#if defined(__APPLE__)
    if (layer_start == g->layer_start && g->dspark && ds4_session_stage_verifies(s, n_tokens))
        return ds4_session_stage_verify(s, tokens, n_tokens, pos0, layer_start, layer_end, input_hc, output_hc,
                                        output_logits, logits, err, errlen);
#endif
    bool ok = true;
    for (uint32_t done = 0; ok && done < n_tokens;) {
        uint32_t count = s->helper_shape_valid ? n_tokens - done : ds41_prefill_count(g, n_tokens - done);
        if (count == 0 || count > n_tokens - done) count = n_tokens - done;
        const float *in = input_hc ? input_hc + (uint64_t)done * DS41_HIDDEN_FLOATS : NULL;
        float *out = output_hc ? output_hc + (uint64_t)done * DS41_HIDDEN_FLOATS : NULL;
        if (s->helper_shape_valid) {
            ds41_prefill_shape shape = {
                .layer_from = layer_start,
                .layer_to = layer_start > g->layer_start ? 19u : g->layer_end,
                .carry_base = pos0 + done - s->helper_pass_pos,
                .encoder_chunk = s->helper_piece,
                .wide = s->helper_wide ? 1 : 0,
                .suffix_all = s->helper_suffix_all ? 1 : 0,
                .partial = true,
                .decoder_only = false,
            };
            ok = layer_start == 20u && layer_start > g->layer_start ?
                ds41_graph_carry_rows_in(g, tokens + done, count, &shape, in) :
                ds41_graph_prefill_piece_io(g, &e->model, &e->weights, tokens + done, count,
                    NULL, NULL, 0, s->cancel, s->cancel_ud, layer_start, &shape, in, out);
        } else {
            ok = count > 1u ?
                ds41_graph_prefill_sweep_io(g, &e->model, &e->weights, tokens + done, count,
                    NULL, NULL, 0, s->cancel, s->cancel_ud, false, false, layer_start, 0u, in, out) :
                ds41_graph_step_slice(g, &e->model, &e->weights, tokens[done], in, out, NULL, layer_start);
        }
        done += count;
    }
    g->selection_imported = false;
    if (ok && output_logits) ok = ds41_graph_logits(g, &e->model, &e->weights, logits);
    if (!ok) {
        if (errlen) snprintf(err, errlen, "%s V4.1 layer-slice forward failed at layers %u:%u",
                             ds4_backend_name(e->backend), layer_start, layer_end);
        s->checkpoint_valid = false;
        return 1;
    }
    ds4_session_slice_commit_timeline(s, tokens, n_tokens);
    return 0;
}
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static void ds41_family_sync_images(ds4_session *s, const ds4_vision_span *images,
                                    size_t image_count) {
    s->ds41_graph.images = images;
    s->ds41_graph.image_count = image_count;
}
#endif
#ifdef DS4_NO_GPU
#else
#ifdef DS4_HAS_DEEPSEEK41_GPU
#define DS41_SEAT_MAGIC 0x44533431u

static uint32_t ds41_lower_window_start(uint32_t end) {
    return end > 128u ? end - 128u : 0u;
}

static uint64_t ds41_lower_window_row_bytes(void) {
    return ds41_kv_packed() ? ds4_kvpack_row_bytes(DS4_GPU_ACT_FP8_E8M0, 512u) : 512u * sizeof(float);
}

static uint32_t ds41_lower_comp_rows(uint32_t pos0, uint32_t rows) {
    return (pos0 + rows) / 2u - pos0 / 2u;
}

static uint32_t ds41_selection_source(uint32_t first) {
    if (first > 2u && first <= 7u) return 2u;
    if (first > 8u && first <= 13u) return 8u;
    if (first > 14u && first <= 19u) return 14u;
    return 0u;
}

static uint64_t ds41_selection_bytes(uint32_t rows) {
    return (uint64_t)rows * DS4_N_INDEXER_TOP_K * sizeof(int32_t);
}

static bool ds41_range_ok(const ds41_gpu_graph *g, uint32_t layer_start, uint32_t first, uint32_t pos0,
                          uint32_t rows) {
    const bool start_ok = layer_start == 0u || layer_start == 2u || layer_start == 8u || layer_start == 14u;
    return start_ok && layer_start < first && first <= 20u && g->layer_start <= layer_start &&
           first <= g->layer_end + 1u && g->tp_world <= 1u && !g->streaming && rows > 0u &&
           pos0 <= g->ctx && rows <= g->ctx - pos0;
}

static uint64_t ds41_range_bytes_impl(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                      uint32_t rows, bool with_selection) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || !ds41_range_ok(g, layer_start, first, pos0, rows)) return 0;
    const uint32_t end = pos0 + rows;
    const uint32_t wn = end - ds41_lower_window_start(end);
    uint64_t bytes = (uint64_t)(first - layer_start) * wn * ds41_lower_window_row_bytes();
    for (uint32_t o = 0; o < 3u; o++) {
        if (!ds41_slice_uses_owner(layer_start, first - 1u, o)) continue;
        const uint32_t n = ds41_lower_comp_rows(pos0, rows);
        bytes += (uint64_t)n * ds41_comp_row_bytes();
        bytes += (uint64_t)n * ds41_key_row_bytes();
        bytes += 2u * 512u * sizeof(float);
    }
    const uint32_t selection_source = ds41_selection_source(first);
    if (with_selection && selection_source != 0u && selection_source >= layer_start) {
        if (!g->batch.selected_comp || rows > g->prefill_cap) return 0;
        bytes += ds41_selection_bytes(rows);
    }
    return bytes;
}

static uint64_t ds41_family_stage_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                              uint32_t rows) {
    return ds41_range_bytes_impl(s, layer_start, first, pos0, rows, true);
}

static uint64_t ds41_family_stage_sync_range_bytes(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                                   uint32_t rows) {
    return ds41_range_bytes_impl(s, layer_start, first, pos0, rows, false);
}

static uint64_t ds41_family_stage_lower_bytes(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows) {
    return ds41_family_stage_range_bytes(s, 0u, first, pos0, rows);
}

static int ds41_range_io(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                         uint8_t *buf, bool out, bool with_selection, char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || !ds41_range_ok(g, layer_start, first, pos0, rows)) {
        payload_set_err(err, errlen, "V4.1 lower-layer state range does not match this session");
        return 1;
    }
    const uint32_t selection_source = ds41_selection_source(first);
    const bool has_selection = with_selection && selection_source != 0u && selection_source >= layer_start;
    if (has_selection && (!g->batch.selected_comp || rows > g->prefill_cap)) {
        payload_set_err(err, errlen, "V4.1 indexer selection range exceeds prefill capacity");
        return 1;
    }
    if (out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator before V4.1 lower-layer rows");
        return 1;
    }
    if (!out) g->valid = false;
    const uint32_t end = pos0 + rows;
    const uint32_t wstart = ds41_lower_window_start(end);
    const uint32_t wn = end - wstart;
    const bool packed = ds41_kv_packed();
    const uint64_t window_row = ds41_lower_window_row_bytes();
    uint64_t at = 0;
    float row[512];
    for (uint32_t il = layer_start; il < first; il++) {
        for (uint32_t r = 0; r < wn; r++) {
            const uint32_t p = wstart + r;
            const uint64_t off = (uint64_t)(p % 128u) * 512u * sizeof(float);
            if (packed) {
                if (out) {
                    if (!ds4_gpu_tensor_read(g->window[il], off, row, sizeof(row)) ||
                        !ds4_kvpack_rows(DS4_GPU_ACT_FP8_E8M0, 512u, 1u, row, buf + at, false)) {
                        payload_set_err(err, errlen, "V4.1 window row could not be read");
                        return 1;
                    }
                } else {
                    if (!ds4_kvpack_rows(DS4_GPU_ACT_FP8_E8M0, 512u, 1u, row, buf + at, true) ||
                        !ds4_gpu_tensor_write(g->window[il], off, row, sizeof(row))) {
                        payload_set_err(err, errlen, "V4.1 window row could not be written");
                        return 1;
                    }
                }
            } else if (out ? !ds4_gpu_tensor_read(g->window[il], off, buf + at, window_row)
                           : !ds4_gpu_tensor_write(g->window[il], off, buf + at, window_row)) {
                payload_set_err(err, errlen, "V4.1 window row could not be transferred");
                return 1;
            }
            at += window_row;
        }
    }
    for (uint32_t o = 0; o < 3u; o++) {
        if (!ds41_slice_uses_owner(layer_start, first - 1u, o)) continue;
        const uint32_t n = ds41_lower_comp_rows(pos0, rows);
        const uint64_t comp_off = (uint64_t)(pos0 / 2u) * ds41_comp_row_bytes();
        const uint64_t key_off = (uint64_t)(pos0 / 2u) * ds41_key_row_bytes();
        const uint64_t comp_bytes = (uint64_t)n * ds41_comp_row_bytes();
        const uint64_t key_bytes = (uint64_t)n * ds41_key_row_bytes();
        if (comp_bytes && (out ? !ds4_gpu_tensor_read(g->compressed[o], comp_off, buf + at, comp_bytes)
                              : !ds4_gpu_tensor_write(g->compressed[o], comp_off, buf + at, comp_bytes))) {
            payload_set_err(err, errlen, "V4.1 compressed rows could not be transferred");
            return 1;
        }
        at += comp_bytes;
        if (key_bytes && (out ? !ds4_gpu_tensor_read(g->index_cache[o], key_off, buf + at, key_bytes)
                             : !ds4_gpu_tensor_write(g->index_cache[o], key_off, buf + at, key_bytes))) {
            payload_set_err(err, errlen, "V4.1 indexer rows could not be transferred");
            return 1;
        }
        at += key_bytes;
        const uint64_t pair = 512u * sizeof(float);
        if (out ? !ds4_gpu_tensor_read(g->previous_kv[o], 0, buf + at, pair)
                : !ds4_gpu_tensor_write(g->previous_kv[o], 0, buf + at, pair)) {
            payload_set_err(err, errlen, "V4.1 pooled pair could not be transferred");
            return 1;
        }
        at += pair;
        if (out ? !ds4_gpu_tensor_read(g->previous_score[o], 0, buf + at, pair)
                : !ds4_gpu_tensor_write(g->previous_score[o], 0, buf + at, pair)) {
            payload_set_err(err, errlen, "V4.1 pooled score could not be transferred");
            return 1;
        }
        at += pair;
    }
    const uint64_t selection_bytes = has_selection ? ds41_selection_bytes(rows) : 0u;
    if (selection_bytes && (out ? !ds4_gpu_tensor_read(g->batch.selected_comp, 0, buf + at, selection_bytes)
                                : !ds4_gpu_tensor_write(g->batch.selected_comp, 0, buf + at, selection_bytes))) {
        payload_set_err(err, errlen, "V4.1 indexer selection could not be transferred");
        return 1;
    }
    at += selection_bytes;
    if (!out && has_selection) g->selection_imported = true;
    if (!out && ds4_gpu_synchronize() == 0) {
        payload_set_err(err, errlen, "failed to synchronize accelerator after V4.1 lower-layer rows");
        return 1;
    }
    return 0;
}

static int ds41_family_stage_export_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return ds41_range_io(s, layer_start, first, pos0, rows, out, true, true, err, errlen);
}

static int ds41_family_stage_import_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                          uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return ds41_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, true, err, errlen);
}

static int ds41_family_stage_export_sync_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                               uint32_t rows, uint8_t *out, char *err, size_t errlen) {
    return ds41_range_io(s, layer_start, first, pos0, rows, out, true, false, err, errlen);
}

static int ds41_family_stage_import_sync_range(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                               uint32_t rows, const uint8_t *in, char *err, size_t errlen) {
    return ds41_range_io(s, layer_start, first, pos0, rows, (uint8_t *)in, false, false, err, errlen);
}

static int ds41_family_stage_export_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          uint8_t *out, char *err, size_t errlen) {
    return ds41_range_io(s, 0u, first, pos0, rows, out, true, true, err, errlen);
}

static int ds41_family_stage_import_lower(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows,
                                          const uint8_t *in, char *err, size_t errlen) {
    return ds41_range_io(s, 0u, first, pos0, rows, (uint8_t *)in, false, true, err, errlen);
}

static uint64_t ds41_family_stage_seat_bytes(ds4_session *s, uint32_t from, uint32_t pos0) {
    (void)s; (void)from; (void)pos0;
    return 4u * sizeof(uint32_t);
}

static int ds41_family_stage_export_seat(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err,
                                         size_t errlen) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    (void)from;
    if (!s->ds41_graph_ready || !g->valid || g->pos != pos0) {
        payload_set_err(err, errlen, "V4.1 session is not at the position it hands the helper");
        return 1;
    }
    uint32_t head[4] = { DS41_SEAT_MAGIC, (uint32_t)g->history.tail[0], (uint32_t)g->history.tail[1],
                         (uint32_t)g->history.tail[2] };
    memcpy(out, head, sizeof(head));
    return 0;
}

static int ds41_family_stage_seat(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in, char *err,
                                  size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || g->pos < from || pos0 > g->ctx) {
        payload_set_err(err, errlen, "V4.1 helper session is not at the position the main machine hands on from");
        return 1;
    }
    uint32_t head[4];
    memcpy(head, in, sizeof(head));
    if (head[0] != DS41_SEAT_MAGIC || head[1] >= DS4_N_VOCAB || head[2] >= DS4_N_VOCAB || head[3] >= DS4_N_VOCAB) {
        payload_set_err(err, errlen, "the main machine's V4.1 Engram history is outside the vocabulary");
        return 1;
    }
    g->history.tail[0] = (int32_t)head[1];
    g->history.tail[1] = (int32_t)head[2];
    g->history.tail[2] = (int32_t)head[3];
    g->history_before_step = g->history;
    g->history_after_step = g->history;
    g->pos = pos0;
    g->valid = true;
    g->decoder_owed = false;
    g->selection_imported = false;
    g->engram_next = NULL;
    g->engram_next_count = 0;
    ds41_engram_carry_drop(g);
    return 0;
}

static void ds41_family_stage_read_ahead(ds4_session *s, uint32_t pos0, const int *tokens, uint32_t rows,
                                         uint32_t next_rows) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || g->pos != pos0 || g->layer_start != 0u || !tokens || !rows || !next_rows) return;
    g->engram_next = tokens + rows;
    g->engram_next_count = next_rows;
}

static uint32_t ds41_family_stage_seat_ring(ds4_session *s) {
    return s && s->ds41_graph_ready ? 128u : 0u;
}

typedef struct {
    uint32_t count;
    uint32_t short_count;
    bool one_row;
    bool defer_decoder;
} ds41_prefill_pass;

static uint32_t ds41_rows_last_pass(const ds41_gpu_graph *g, uint32_t remaining) {
    uint32_t pass = ds41_rows_pass(g, remaining);
    while (pass && remaining > pass) {
        remaining -= pass;
        const uint32_t next = ds41_rows_pass(g, remaining);
        if (!next) return remaining;
        pass = next;
    }
    return remaining;
}

static bool ds41_rows_take_at(const ds41_gpu_graph *g, uint32_t pos, uint32_t T) {
    ds41_gpu_graph at = *g;
    at.pos = pos;
    const char *why = ds41_rows_refusal(&at, T, true);
    if (!why) (void)ds41_rows_table(&at, T, NULL, &why);
    return !why;
}

static bool ds41_rows_take(const ds41_gpu_graph *g, uint32_t T) {
    return ds41_rows_take_at(g, g->pos, T);
}

static ds41_prefill_pass ds41_prefill_pass_at(const ds41_gpu_graph *g, const ds4_weights *w,
                                              uint32_t remaining, bool decoder_pending) {
    static int one_row_tail = -1;
    if (one_row_tail < 0) one_row_tail = getenv("DS4_METAL_V41_SHORT_ONE_ROW") != NULL;
    ds41_prefill_pass p = {0};
    const uint32_t short_rows = decoder_pending ? 0u : ds41_short_prefill_count(g, w, remaining);
    p.one_row = one_row_tail && short_rows != 0;
    p.short_count = p.one_row ? 0u : short_rows;
    p.count = p.one_row ? 1u : p.short_count ? p.short_count : g->encoder_resident ?
        (remaining - 512u < g->prefill_cap ? remaining - 512u : g->prefill_cap) :
        ds41_prefill_count(g, remaining);
    p.defer_decoder = !g->encoder_resident && p.count >= 16384u &&
        remaining - p.count >= 8192u &&
        !getenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX") &&
        !getenv("DS4_METAL_DISABLE_V41_DEFER_DECODER");
    const uint32_t last = ds41_rows_last_pass(g, remaining);
    if (!p.defer_decoder && remaining > p.count && ds41_rows_pass(g, remaining) == p.count &&
        last >= ds41_rows_suffix_floor() && ds41_rows_take(g, p.count) &&
        ds41_rows_take_at(g, g->pos + remaining - last, last) &&
        !getenv("DS4_METAL_DISABLE_V41_DEFER_DECODER"))
        p.defer_decoder = true;
    return p;
}

static uint32_t ds41_family_tp_alone_pass_rows(ds4_session *s, uint32_t from, uint32_t remaining) {
    if (!s->ds41_graph_ready) return 0;
    ds41_gpu_graph at = s->ds41_graph;
    ds41_graph_tp_world_alone(&at, true);
    at.pos = from;
    return ds41_prefill_pass_at(&at, &s->engine->weights, remaining, false).count;
}

static int ds41_family_prefill_frontier(ds4_session *s, int start, int end) {
    if (!s->ds41_graph_ready || start < 0 || end <= start) return 0;
    if (s->ds41_graph.encoder_resident ||
        ds41_encoder_may_reside(&s->ds41_graph, (uint32_t)(end - start))) return 0;
    ds41_gpu_graph at = s->ds41_graph;
    int frontier = 0;
    bool decoder_pending = false;
    for (int i = start; i < end;) {
        at.pos = (uint32_t)i;
        const ds41_prefill_pass pass = ds41_prefill_pass_at(&at, &s->engine->weights,
                                                            (uint32_t)(end - i), decoder_pending);
        i += (int)pass.count;
        decoder_pending = pass.defer_decoder;
        if (!decoder_pending && i < end) frontier = i;
    }
    return frontier;
}

static uint32_t ds41_family_stage_helper_rows(ds4_session *s, uint32_t pos, uint32_t upto) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || g->streaming || pos >= upto) return 0u;
    ds41_gpu_graph at = *g;
    at.pos = pos;
    const ds41_prefill_pass pass = ds41_prefill_pass_at(&at, &s->engine->weights, upto - pos, false);
    return pass.count;
}

static void ds41_family_stage_helper_shape(ds4_session *s, uint32_t pos, uint32_t rows, uint32_t *piece,
                                           bool *wide, bool *suffix_all) {
    ds41_gpu_graph *g = &s->ds41_graph;
    (void)pos;
    ds41_prefill_shape shape;
    ds41_prefill_shape_for(g, rows, g->layer_start, &shape);
    if (piece) *piece = shape.encoder_chunk;
    if (wide) *wide = shape.wide != 0;
    if (suffix_all) *suffix_all = shape.suffix_all != 0;
}

static uint32_t ds41_family_stage_helper_max_rows(ds4_session *s) {
    return s && s->ds41_graph_ready && s->ds41_graph.carry_cap ? s->ds41_graph.carry_cap : 0u;
}

static int ds41_family_stage_helped_pass_end(ds4_session *s, uint32_t pos0, uint32_t rows, char *err,
                                             size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready || !rows || pos0 > g->ctx || rows > g->ctx - pos0 || g->pos != pos0 + rows ||
        g->layer_end < 20u) {
        if (errlen) snprintf(err, errlen, "V4.1 helped pass does not end where its decoder starts");
        return 1;
    }
    if ((uint32_t)s->checkpoint.len != pos0 + rows) {
        if (errlen) snprintf(err, errlen, "V4.1 helped pass has not committed its tokens");
        return 1;
    }
    ds41_prefill_shape shape;
    ds41_prefill_shape_for(g, rows, 20u, &shape);
    shape.layer_from = 20u;
    shape.layer_to = g->layer_end;
    shape.carry_base = 0u;
    shape.partial = false;
    shape.decoder_only = true;
    g->pos = pos0;
    const bool ok = ds41_graph_prefill_piece_io(g, &s->engine->model, &s->engine->weights,
                                                s->checkpoint.v + pos0, rows, NULL, NULL, 0,
                                                s->cancel, s->cancel_ud, 20u, &shape, NULL, NULL);
    g->plan_rows = g->carry_mask_cols = 0;
    s->helper_shape_valid = false;
    if (!ok) {
        g->valid = false;
        s->checkpoint_valid = false;
        if (errlen)
            snprintf(err, errlen, "V4.1 helped pass decoder failed at position %u over %u rows (graph %s, ends at %u, ctx %u)",
                     pos0, rows, g->valid ? "valid" : "not valid", g->pos, g->ctx);
        return 1;
    }
    s->checkpoint_valid = true;
    s->logits_behind = true;
    return 0;
}

static void ds41_family_stage_carry_pass(ds4_session *s, uint32_t pass_pos, uint32_t pass_rows,
                                         uint32_t piece) {
    ds41_gpu_graph *g = &s->ds41_graph;
    g->carried_pass_pos = pass_pos;
    g->carried_pass_n = pass_rows;
    g->carried_piece = piece;
}

static void ds41_family_stage_carry_mask(ds4_session *s, uint32_t positions) {
    s->ds41_graph.carry_mask_cols = ds41_carry_mask_cols(positions);
}

static const char *const ds41_helper_env_names[] = {
    "DS4_METAL_V41_KV_F32", "DS4_METAL_V41_ENCODER_CHUNK", "DS4_METAL_V41_FUSE_OFF",
    "DS4_METAL_V41_ENGRAM_Q8", "DS4_METAL_DISABLE_V41_COMPACT_CARRY",
    "DS4_METAL_DISABLE_V41_SUFFIX_ALL", "DS4_METAL_DISABLE_V41_DECODER_SUFFIX",
    "DS4_METAL_DISABLE_V41_BATCH_ATTN", "DS4_METAL_DISABLE_V41_BATCH_CORE",
    "DS4_METAL_DISABLE_V41_BATCH_MOE", "DS4_METAL_DISABLE_V41_BATCH_HC",
    "DS4_METAL_DISABLE_V41_ENGRAM_PREFETCH", "DS4_METAL_DISABLE_V41_ENGRAM_PIPELINE",
    "DS4_METAL_DISABLE_V41_WIDE_PREFILL", "DS4_METAL_DISABLE_V41_WIDE_CHUNK",
    "DS4_METAL_DISABLE_V41_8K_CHUNK", "DS4_METAL_DISABLE_V41_ENGRAM_CARRY",
    "DS4_DEBUG_HASH", "DS4_METAL_GRAPH_HASH", "DS4_METAL_GRAPH_DUMP_PREFIX",
    "DS4_METAL_GRAPH_DUMP_NAME", "DS4_METAL_GRAPH_DUMP_LAYER", "DS4_METAL_GRAPH_DUMP_POS",
};

static uint32_t ds41_helper_env_hash(const char *name) {
    uint32_t h = 2166136261u;
    for (const char *p = name; *p; p++) { h ^= (unsigned char)*p; h *= 16777619u; }
    h ^= '='; h *= 16777619u;
    const char *v = getenv(name);
    for (const char *p = v ? v : ""; *p; p++) { h ^= (unsigned char)*p; h *= 16777619u; }
    return h;
}

static uint32_t ds41_family_stage_helper_fingerprint(uint32_t *words, uint32_t cap) {
    if (!words || cap < 2u) return 0u;
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < sizeof(ds41_helper_env_names) / sizeof(ds41_helper_env_names[0]); i++) {
        for (const char *p = ds41_helper_env_names[i]; *p; p++) { h ^= (unsigned char)*p; h *= UINT64_C(1099511628211); }
        h ^= '='; h *= UINT64_C(1099511628211);
        const char *v = getenv(ds41_helper_env_names[i]);
        for (const char *p = v ? v : ""; *p; p++) { h ^= (unsigned char)*p; h *= UINT64_C(1099511628211); }
        h ^= ';'; h *= UINT64_C(1099511628211);
    }
    words[0] = (uint32_t)h;
    words[1] = (uint32_t)(h >> 32);
    return 2u;
}

static uint32_t ds41_family_stage_helper_env(uint32_t *hashes, uint32_t cap) {
    const uint32_t n = (uint32_t)(sizeof(ds41_helper_env_names) / sizeof(ds41_helper_env_names[0]));
    const uint32_t take = cap < n ? cap : n;
    for (uint32_t i = 0; i < take; i++) hashes[i] = ds41_helper_env_hash(ds41_helper_env_names[i]);
    return n;
}

static const char *const *ds41_family_stage_helper_env_names(uint32_t *count) {
    if (count) *count = (uint32_t)(sizeof(ds41_helper_env_names) / sizeof(ds41_helper_env_names[0]));
    return ds41_helper_env_names;
}

static bool ds41_cold_store_walk(ds41_gpu_graph *g, const ds4_weights *w, uint32_t start,
                                 uint32_t end, bool *suffix_owed) {
    bool decoder_pending = false;
    for (uint32_t i = start; i < end;) {
        g->pos = i;
        const ds41_prefill_pass pass = ds41_prefill_pass_at(g, w, end - i, decoder_pending);
        if (!pass.count || pass.count > end - i) return false;
        if (!ds41_rows_take(g, pass.count)) return false;
        i += pass.count;
        decoder_pending = pass.defer_decoder;
    }
    *suffix_owed = decoder_pending;
    return true;
}

static int ds41_family_cold_store_len(ds4_session *s, int prompt_len, int store_len) {
    if (!s->ds41_graph_ready || prompt_len <= 0 || store_len <= 0 ||
        store_len >= prompt_len) return 0;
    ds41_gpu_graph at = s->ds41_graph;
    if (at.tp_world < 2u || !ds41_tp_rows_requested()) return 0;
    const ds4_weights *w = &s->engine->weights;
    for (int store = store_len - store_len % 2048; store > 0; store -= 2048) {
        bool suffix_owed = false;
        if (!ds41_cold_store_walk(&at, w, 0, (uint32_t)store, &suffix_owed) ||
            suffix_owed) continue;
        if (!ds41_cold_store_walk(&at, w, (uint32_t)store, (uint32_t)prompt_len,
                                  &suffix_owed)) continue;
        return store;
    }
    return 0;
}

static int ds41_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    if (ds4_session_is_cpu(s)) return ds4_session_prefill_cpu(s, prompt, err, errlen);
#if defined(__APPLE__) && !defined(DS4_NO_GPU) && defined(DS4_HAS_DEEPSEEK41_GPU)
    ds4_spec_held_drop(&s->spec_held);
    if (s->ds41_graph_ready && !ds41_dfly_flush_keep(&s->ds41_graph)) {
        snprintf(err, errlen, "V4.1 DFly2 kept state failed to flush before prefill");
        return 1;
    }
#endif
    ds4_engine *e = s->engine;
    const char *backend_name = ds4_backend_name(e->backend);
    (void)backend_name; (void)e;
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!s->ds41_graph_ready) {
        snprintf(err, errlen, "V4.1 graph is not initialized");
        return 1;
    }
    const bool owed = s->tp_drop_resume && g->decoder_owed && !s->checkpoint_valid && s->checkpoint.len > 0 &&
        g->pos == (uint32_t)s->checkpoint.len && prompt->len > s->checkpoint.len &&
        ds4_tokens_starts_with(prompt, &s->checkpoint);
    g->decoder_owed = false;
    ds4_helper_carried c;
    const bool carried = ds4_session_helper_take_carried(s, (uint32_t)s->checkpoint.len, s->helper_carried.n,
                                                         g->layer_start, g->layer_end, true, &c) && c.n;
    if (!owed && !carried && (!s->checkpoint_valid || !g->valid || g->pos != (uint32_t)s->checkpoint.len ||
                  !ds4_tokens_starts_with(prompt, &s->checkpoint))) {
        ds41_graph_reset(g);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        s->helper_generation++;
    }
    if (carried) {
        if (ds4_session_helper_import_range(s, c.layer_start, c.first, c.pos, c.n, c.lower, err, errlen) != 0) {
            s->checkpoint_valid = false;
            return 1;
        }
        ds41_prefill_shape shape = {
            .layer_from = c.first,
            .layer_to = 19u,
            .carry_base = c.pos - g->carried_pass_pos,
            .encoder_chunk = s->helper_piece ? s->helper_piece : c.n,
            .wide = s->helper_wide ? 1 : 0,
            .suffix_all = s->helper_suffix_all ? 1 : 0,
            .partial = true,
            .decoder_only = false,
        };
        g->pos = c.pos;
        const bool piece_ok = c.first == 20u
            ? ds41_graph_carry_rows_in(g, prompt->v + c.pos, c.n, &shape, c.rows)
            : ds41_graph_prefill_piece_io(g, &e->model, &e->weights, prompt->v + c.pos,
                                          c.n, NULL, NULL, 0, s->cancel, s->cancel_ud,
                                          c.first, &shape, c.rows, NULL);
        g->selection_imported = false;
        if (!piece_ok) {
            s->checkpoint_valid = false;
            snprintf(err, errlen, "V4.1 carried piece's upper layers failed at position %u", c.pos);
            return 1;
        }
        for (uint32_t t = 0; t < c.n; t++)
            token_vec_push(&s->checkpoint, prompt->v[c.pos + t]);
        s->checkpoint_valid = false;
        s->logits_behind = true;
        if (c.pos + c.n == g->carried_pass_pos + g->carried_pass_n &&
            ds4_session_helper_pass_end(s, g->carried_pass_pos, g->carried_pass_n, err, errlen) != 0)
            return 1;
        s->helper_shape_valid = false;
    }
    s->sync_start = s->checkpoint.len;
    bool pending_logits = carried && s->checkpoint_valid;
    bool interrupted = false, decoder_pending = owed;
    ds41_encoder_residency encoder = {0};
    ds41_encoder_acquire(g, &e->model, &e->weights,
        (uint32_t)(prompt->len - s->checkpoint.len), &encoder, s->cancel, s->cancel_ud);
    for (int i = s->checkpoint.len; i < prompt->len;) {
        if (ds4_session_cancelled(s)) {
            interrupted = true;
            break;
        }
        const uint32_t remaining = (uint32_t)(prompt->len - i);
        if (g->encoder_resident && remaining < 768u)
            ds41_encoder_release(g, &e->model, &encoder);
        const ds41_prefill_pass pass = ds41_prefill_pass_at(g, &e->weights, remaining, decoder_pending);
        const uint32_t count = pass.count;
        const bool defer_decoder = pass.defer_decoder;
        const bool layer_major = count > 1u;
        if (!layer_major || pass.short_count) ds41_engram_carry_drop(g);
        else if (remaining > count) {
            ds41_gpu_graph at = *g;
            at.pos = (uint32_t)i + count;
            if (at.encoder_resident && remaining - count < 768u) at.encoder_resident = false;
            const ds41_prefill_pass next = ds41_prefill_pass_at(&at, &e->weights, remaining - count, defer_decoder);
            if (next.count > 1u && !next.short_count) {
                g->engram_next = prompt->v + i + (int)count;
                g->engram_next_count = next.count;
            }
        }
        const bool ok = pass.short_count ?
            ds41_graph_short_prefill(g, &e->model, &e->weights, prompt->v + i, count) :
            layer_major ?
            (defer_decoder || decoder_pending ?
             ds41_graph_prefill_sweep(g, &e->model, &e->weights, prompt->v + i, count,
                s->progress, s->progress_ud, prompt->len, s->cancel, s->cancel_ud,
                defer_decoder, decoder_pending) :
             ds41_graph_prefill(g, &e->model, &e->weights, prompt->v + i, count,
                s->progress, s->progress_ud, prompt->len, s->cancel, s->cancel_ud)) :
            ds41_graph_step(g, &e->model, &e->weights, prompt->v[i], NULL);
        if (!ok) {
            ds41_engram_carry_drop(g);
            ds41_encoder_release(g, &e->model, &encoder);
            s->checkpoint_valid = false;
            if (ds4_session_cancelled(s)) {
                snprintf(err, errlen, "interrupted");
                return DS4_SESSION_SYNC_INTERRUPTED;
            }
            snprintf(err, errlen, "V4.1 prefill failed at position %d", i);
            return 1;
        }
        for (uint32_t t = 0; t < count; t++)
            token_vec_push(&s->checkpoint, prompt->v[i + (int)t]);
        i += (int)count;
        decoder_pending = defer_decoder;
        pending_logits = true;
        s->checkpoint_valid = !decoder_pending && g->valid;
        s->logits_behind = true;
        if (s->progress)
            s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
    }
    ds41_engram_carry_drop(g);
    ds41_encoder_release(g, &e->model, &encoder);
    if (decoder_pending) {
        s->checkpoint_valid = false;
        g->valid = false;
        g->decoder_owed = interrupted;
        snprintf(err, errlen, "interrupted");
        return DS4_SESSION_SYNC_INTERRUPTED;
    }
    if (pending_logits) {
        if (!ds41_graph_logits(g, &e->model, &e->weights, s->logits)) {
            s->checkpoint_valid = false;
            g->valid = false;
            snprintf(err, errlen, "V4.1 prefill output head failed");
            return 1;
        }
        s->checkpoint_valid = true;
        s->logits_behind = false;
        if (s->progress)
            s->progress(s->progress_ud, "prefill_chunk", s->checkpoint.len, prompt->len);
    }
    if (interrupted) {
        snprintf(err, errlen, "interrupted");
        return DS4_SESSION_SYNC_INTERRUPTED;
    }
    return 0;
}
#endif
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    (void)probe_mtp;
#if defined(__APPLE__)
    ds4_spec_held_drop(&s->spec_held);
#endif
    if (!s->ds41_graph_ready ||
        !ds41_dfly_flush_keep(&s->ds41_graph) ||
        (!s->checkpoint_valid && s->checkpoint.len != 0) ||
        s->ds41_graph.pos != (uint32_t)s->checkpoint.len ||
        !ds41_graph_step(&s->ds41_graph, &e->model, &e->weights, token, s->logits)) {
        s->checkpoint_valid = false;
        if (errlen) snprintf(err, errlen, "V4.1 decode failed at position %d", s->checkpoint.len);
        return 1;
    }
    token_vec_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    s->logits_behind = s->ds41_graph.tp_head_unread;
    return 0;
}

#if defined(__APPLE__)
typedef struct {
    ds4_session *s;
} ds41_window_ctx;

static bool ds41_dspark_window_slots(ds41_gpu_graph *g, uint32_t pos, uint32_t r0, uint32_t r1, bool restore) {
    ds41_dspark_state *ds = g->dspark;
    const uint64_t row = (uint64_t)DS4_N_HEAD_DIM * sizeof(float);
    bool ok = true;
    for (uint32_t r = r0; ok && r < r1;) {
        const uint32_t slot = (pos + r) % 128u;
        uint32_t n = 128u - slot;
        if (n > r1 - r) n = r1 - r;
        for (uint32_t il = g->layer_start; ok && il <= g->layer_end && il < 40u; il++) {
            const uint64_t save = ((uint64_t)il * DS41_DSPARK_VERIFY_MAX + r) * row;
            ok = restore ?
                ds4_gpu_tensor_copy(g->window[il], (uint64_t)slot * row, ds->win_save, save, (uint64_t)n * row) :
                ds4_gpu_tensor_copy(ds->win_save, save, g->window[il], (uint64_t)slot * row, (uint64_t)n * row);
        }
        r += n;
    }
    return ok;
}

static bool ds41_window_plain(void *vctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    (void)pos;
    ds4_spec_held_drop(&s->spec_held);
    if (!ds41_dfly_flush_keep(&s->ds41_graph)) {
        if (errlen) snprintf(err, errlen, "V4.1 verify: flushing kept state failed");
        return false;
    }
    if (ds41_family_decode(s, token, false, err, errlen) != 0) return false;
    *next = ds4_session_argmax(s);
    return *next >= 0;
}

static void ds41_window_begin_state(ds41_dspark_state *ds, const ds41_gpu_graph *g, uint32_t pos, uint32_t rows) {
    ds->verify_pos = pos;
    ds->verify_history = g->history;
    ds->verifying = true;
    ds->save_rows = rows;
}

static bool ds41_window_begin(void *vctx, uint32_t pos, uint32_t rows) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds || rows > DS41_DSPARK_VERIFY_MAX || g->pos != pos || !g->valid) return false;
    ds41_window_begin_state(ds, g, pos, rows);
    return true;
}

static bool ds41_window_saves(ds41_gpu_graph *g, uint32_t pos) {
    ds41_dspark_state *ds = g->dspark;
    const uint32_t rows = ds->save_rows;
    ds->save_rows = 0;
    return rows < 2u || ds41_dspark_window_slots(g, pos, 1u, rows, false);
}

static bool ds41_held_wanted(const ds4_session *s) {
    const ds41_gpu_graph *g = &s->ds41_graph;
    return g->dfly && ds41_dfly_held_on_for(s) && !s->spec_sampling &&
        !s->engine->dspark_exact_sampling &&
        (!g->workspace_borrowed || s->engine->ds41_workspace_users <= 1u) &&
        !s->engine->tp.active && g->tp_world <= 1u &&
        g->dspark && !g->image_count && !g->streaming && !g->quality &&
        g->layer_start == 0u && g->layer_end + 1u == DS4_N_LAYER && !metal_graph_debug_hash_mode() &&
        !metal_graph_debug_any() && getenv("DS4_METAL_V41_TRACE") == NULL &&
        getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") == NULL;
}

static void ds41_held_encode_next(ds4_session *s, uint32_t pos, uint32_t rows, int first_token) {
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds || rows < 2u || rows > DS41_DSPARK_VERIFY_MAX || g->pos != pos || !g->valid) return;
    ds41_gpu_graph *h = ds4_spec_held_begin(&s->spec_held, s, g, sizeof(*g));
    if (!h) return;
    const ds41_dspark_state before_begin = *ds;
    ds41_window_begin_state(ds, g, pos, rows);
    bool ok = ds4_spec_held_also(&s->spec_held, ds, sizeof(*ds)) &&
        (!g->dfly || ds4_spec_held_also(&s->spec_held, g->dfly, offsetof(ds41_dfly_state, keep_pending)));
    const uint64_t V = (uint64_t)DS4_N_VOCAB * sizeof(float);
    ds4_gpu_tensor *rl = ds4_gpu_tensor_view(ds->verify_logits, 0, (uint64_t)rows * V);
    ds4_gpu_tensor *am = ds4_gpu_tensor_view(ds->verify_argmax, 0, (uint64_t)rows * sizeof(int32_t));
    ds41_gpu_graph *graphs[DS41_DSPARK_VERIFY_MAX];
    for (uint32_t i = 0; i < rows; i++) graphs[i] = h;
    const int unstaged[DS41_DSPARK_VERIFY_MAX] = {0};
    const bool prev_wide_exact = g_ds41_wide_exact_sampling;
    g_ds41_wide_exact_sampling = s->engine->dspark_exact_sampling || s->spec_sampling != NULL;
    h->held_encode = true;
    ok = ok && rl && am && ds41_window_saves(h, pos) &&
        ds41_graph_step_batch_impl(graphs, unstaged, (int)rows, rows, true, false, rl, NULL,
                                   &s->engine->model, &s->engine->weights) &&
        ds4_gpu_rows_argmax_tensor(am, rl, DS4_N_VOCAB, rows);
    h->held_encode = false;
    g_ds41_wide_exact_sampling = prev_wide_exact;
    ds4_gpu_tensor_free(rl);
    ds4_gpu_tensor_free(am);
    const bool staged_same = h->prefill_tokens == g->prefill_tokens && h->rows_view == g->rows_view &&
        h->engram_prefetch == g->engram_prefetch && h->engram_kv == g->engram_kv && h->engram_inv == g->engram_inv;
    (void)ds4_spec_held_end(&s->spec_held, ok && staged_same, pos, rows, first_token);
    ds->verify_pos = before_begin.verify_pos;
    ds->verify_history = before_begin.verify_history;
    ds->verifying = before_begin.verifying;
    ds->save_rows = before_begin.save_rows;
}

static bool ds41_held_stage(ds41_gpu_graph *g, const ds4_model *m, const int *tokens, uint32_t rows,
                            ds4_engram_history history) {
    const float initial_pre[] = {1, 0, 0, 0};
    uint32_t ids[DS41_DSPARK_VERIFY_MAX][2][DS4_ENGRAM_COLS];
    bool ok = true;
    const ds4_engram_shape shape = ds4_engram_layout_shape(&g->engram);
    for (uint32_t i = 0; ok && i < rows; i++)
        ok = ds4_engram_hash(&shape, history.tail, DS4_ENGRAM_NGRAM - 1, &tokens[i], NULL, 1, &ids[i][0][0]) &&
            ds4_gpu_tensor_write(g->rows_view[i].pre, 0, initial_pre, sizeof(initial_pre));
    bool gpu_ok[2] = {false, false};
    if (ok && !g->streaming && ds41_engram_gpu_scratch_ok(g)) {
        for (unsigned table = 0; table < 2u; table++)
            gpu_ok[table] = ds41_graph_owns_engram(g, table) &&
                ds41_engram_gpu_ready_for(m, &g->table[table], table);
    }
    if (ok && g->engram_inv && ds4_gpu_tensor_bytes(g->engram_inv) >= sizeof(uint32_t)) {
        const uint32_t zero = 0u;
        ok = ds4_gpu_tensor_write(g->engram_inv, 0, &zero, sizeof(zero)) != 0;
    }
    const bool need_cpu0 = ds41_graph_owns_engram(g, 0) && !gpu_ok[0];
    const bool need_cpu1 = ds41_graph_owns_engram(g, 1) && !gpu_ok[1];
    const bool need_cpu = need_cpu0 || need_cpu1;
    const bool parallel_cpu = ds4_dsv41_w10_on() && need_cpu0 && need_cpu1 && g->engram_reader != NULL;
    const uint64_t row_bytes = (uint64_t)DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(float);
    float (*table_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] = ok && need_cpu
        ? malloc((size_t)rows * (parallel_cpu ? 2u : 1u) * row_bytes) : NULL;
    if (need_cpu) ok = ok && table_rows;
    if (ok && parallel_cpu) {
        uint32_t flat0[DS41_DSPARK_VERIFY_MAX * DS4_ENGRAM_COLS];
        uint32_t flat1[DS41_DSPARK_VERIFY_MAX * DS4_ENGRAM_COLS];
        for (uint32_t i = 0; i < rows; i++) {
            memcpy(&flat0[(size_t)i * DS4_ENGRAM_COLS], ids[i][0], sizeof(ids[i][0]));
            memcpy(&flat1[(size_t)i * DS4_ENGRAM_COLS], ids[i][1], sizeof(ids[i][1]));
        }
        float (*const table1_rows)[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM] = table_rows + rows;
        const bool reader_owned[2] = {false, true};
        const uint32_t *const reader_ids[2] = {NULL, flat1};
        float *const reader_out[2] = {NULL, &table1_rows[0][0]};
        const bool reader_started = ds4_engram_reader_start(g->engram_reader, g->table, reader_owned,
                                                            reader_ids, rows, reader_out);
        ok = reader_started && ds4_engram_read_batch(&g->table[0], flat0, rows, DS4_ENGRAM_COLS, &table_rows[0][0]);
        for (uint32_t i = 0; ok && i < rows; i++)
            ok = ds4_gpu_tensor_write(g->rows_view[i].engram_rows, 0, table_rows[i], row_bytes);
        if (reader_started) {
            const bool t1_ok = ds4_engram_reader_wait(g->engram_reader, 1) &&
                               ds4_engram_reader_join(g->engram_reader);
            ok = ok && t1_ok;
        }
        if (ok) ok = ds4_gpu_tensor_write(g->engram_prefetch, 0, table1_rows, (uint64_t)rows * row_bytes);
    } else {
        for (unsigned table = 0; ok && table < 2; table++) {
            if (!ds41_graph_owns_engram(g, table)) continue;
            uint32_t flat[DS41_DSPARK_VERIFY_MAX * DS4_ENGRAM_COLS];
            for (uint32_t i = 0; i < rows; i++)
                memcpy(&flat[(size_t)i * DS4_ENGRAM_COLS], ids[i][table], sizeof(ids[i][table]));
            if (gpu_ok[table]) {
                ok = ds4_gpu_tensor_write(g->engram_kv, (uint64_t)table * DS41_ENGRAM_IDS_SLOT_BYTES,
                                          flat, (uint64_t)rows * DS4_ENGRAM_COLS * sizeof(uint32_t)) != 0;
            } else {
                ok = ds4_engram_read_batch(&g->table[table], flat, rows, DS4_ENGRAM_COLS, &table_rows[0][0]);
                for (uint32_t i = 0; ok && table == 0 && i < rows; i++)
                    ok = ds4_gpu_tensor_write(g->rows_view[i].engram_rows, 0, table_rows[i], row_bytes);
                if (ok && table == 1)
                    ok = ds4_gpu_tensor_write(g->engram_prefetch, 0, table_rows, (uint64_t)rows * row_bytes);
            }
        }
    }
    free(table_rows);
    if (ok) ok = ds4_gpu_tensor_write(g->prefill_tokens, 0, tokens, rows * sizeof(int));
    if (ok) g->history = history;
    return ok;
}

static bool ds41_held_take(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    if (!s->spec_held.cb || !ds41_held_wanted(s)) return false;
    for (uint32_t i = 0; i < n; i++)
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) return false;
    return ds4_spec_held_take(&s->spec_held, s, &s->ds41_graph, pos, n, tokens[0]);
}

static bool ds41_held_verify(ds4_session *s, const int *tokens, uint32_t n, ds4_engram_history history,
                             int32_t *argmax) {
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    bool ok = ds41_held_stage(g, &s->engine->model, tokens, n, history);
    if (ok) ok = ds4_spec_held_commit(&s->spec_held);
    else ds4_spec_held_drop(&s->spec_held);
    int32_t got[DS41_DSPARK_VERIFY_MAX];
    ok = ok && ds4_gpu_synchronize() != 0 && ds41_engram_gpu_bad_ok(g) &&
        ds4_gpu_tensor_read(ds->verify_argmax, 0, got, (uint64_t)n * sizeof(int32_t)) != 0;
    if (!ok) {
        (void)ds4_gpu_synchronize();
        g->valid = false;
        return false;
    }
    for (uint32_t i = 0; i < n; i++) argmax[i] = got[i];
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: V4.1 encodes the next verify while %s drafts\n", g->dfly ? "DFly2" : "DSpark");
    }
    return true;
}

static bool ds41_window_forward(void *vctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n,
                                int32_t *argmax) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    ds4_engine *e = s->engine;
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds41_dfly_flush_keep(g)) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    if (!ds || n == 0 || row0 + n > DS41_DSPARK_VERIFY_MAX || g->pos != pos + row0) {
        ds4_spec_held_drop(&s->spec_held);
        return false;
    }
    const ds4_engram_history history = g->history;
    const bool held = n >= 2u && row0 == 0u && ds41_held_take(s, tokens, pos, n);
    if (!held) ds4_spec_held_drop(&s->spec_held);
    for (uint32_t i = 0; i < n; i++) ds->verify_tokens[row0 + i] = tokens[i];
    if (held) return ds41_held_verify(s, tokens, n, history, argmax);
    const uint64_t V = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (n == 1) {
        if (ds->save_rows) {
            bool ok = ds4_gpu_begin_commands() != 0 && ds41_window_saves(g, pos);
            if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
            if (!ok) return false;
        }
        if (!ds41_graph_step(g, &e->model, &e->weights, tokens[0], s->logits) ||
            !ds4_gpu_tensor_write(ds->verify_logits, (uint64_t)row0 * V, s->logits, V)) return false;
        uint32_t best = 0;
        for (uint32_t v = 1; v < DS4_N_VOCAB; v++) if (s->logits[v] > s->logits[best]) best = v;
        argmax[0] = (int32_t)best;
        return true;
    }
    ds41_gpu_graph *graphs[DS41_DSPARK_VERIFY_MAX];
    for (uint32_t i = 0; i < n; i++) graphs[i] = g;
    const bool head = !g->tp_head_unread;
    ds4_gpu_tensor *rl = head ? ds4_gpu_tensor_view(ds->verify_logits, (uint64_t)row0 * V, (uint64_t)n * V) : NULL;
    ds4_gpu_tensor *am = head ? ds4_gpu_tensor_view(ds->verify_argmax, (uint64_t)row0 * sizeof(int32_t),
                                                    (uint64_t)n * sizeof(int32_t)) : NULL;
    const double f0 = now_sec();
    const bool prev_wide_exact = g_ds41_wide_exact_sampling;
    g_ds41_wide_exact_sampling = e->dspark_exact_sampling || s->spec_sampling != NULL;
    g_ds41_tp_block_defer = true;
    bool ok = (!head || (rl && am)) && ds4_gpu_begin_commands() && ds41_window_saves(g, pos) &&
        ds41_graph_step_batch_impl(graphs, tokens, (int)n, n, true, false, rl, NULL, &e->model, &e->weights) &&
        (!head || ds4_gpu_rows_argmax_tensor(am, rl, DS4_N_VOCAB, n));
    g_ds41_tp_block_defer = false;
    g_ds41_wide_exact_sampling = prev_wide_exact;
    const double f1 = now_sec();
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    if (g_ds41_tp_block_open) {
        g_ds41_tp_block_open = false;
        if (!ok) (void)ds4_gpu_synchronize();
        if (!ds4_tp_batch_block_end(g_tp_block_ctx)) {
            fprintf(stderr, "ds4: V4.1 tensor verify window did not close (%u rows)\n", n);
            ok = false;
        }
    }
    if (ok && !ds41_engram_gpu_bad_ok(g)) ok = false;
    static int trace = -1;
    if (trace < 0) trace = getenv("DS4_SPEC_WINDOW_TRACE") != NULL;
    if (trace)
        fprintf(stderr, "ds4: V4.1 verify host rows=%u: before the rows %.2f ms, the rows' setup %.2f, their layers' "
                "encode %.2f, the head's %.2f, the wait after %.2f, table 0's rows waited for at layer 1 %.2f\n", n,
                (g_ds41_rows_clock[0] - f0) * 1000.0, (g_ds41_rows_clock[1] - g_ds41_rows_clock[0]) * 1000.0,
                (g_ds41_rows_clock[2] - g_ds41_rows_clock[1]) * 1000.0, (f1 - g_ds41_rows_clock[2]) * 1000.0,
                (now_sec() - f1) * 1000.0, g_ds41_rows_table0_wait * 1000.0);
    if (!ok) {
        (void)ds4_gpu_synchronize();
        g->valid = false;
    }
    int32_t got[DS41_DSPARK_VERIFY_MAX];
    if (ok && head) ok = ds4_gpu_tensor_read(am, 0, got, (uint64_t)n * sizeof(int32_t)) != 0;
    for (uint32_t i = 0; ok && head && i < n; i++) argmax[i] = got[i];
    ds4_gpu_tensor_free(rl);
    ds4_gpu_tensor_free(am);
    return ok;
}

static bool ds41_verify_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran, bool logits);

static bool ds41_window_logits(void *vctx, uint32_t row, float *out) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    ds41_dspark_state *ds = s->ds41_graph.dspark;
    const uint64_t V = (uint64_t)DS4_N_VOCAB * sizeof(float);
    return ds && row < DS41_DSPARK_VERIFY_MAX &&
        ds4_gpu_tensor_read(ds->verify_logits, (uint64_t)row * V, out, V) != 0;
}

static bool ds41_window_keep(void *vctx, uint32_t pos, uint32_t kept, uint32_t ran, int next) {
    (void)next;
    return ds41_verify_keep(((ds41_window_ctx *)vctx)->s, pos, kept, ran, true);
}

static bool ds41_verify_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran, bool logits) {
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds || !ds41_dfly_flush_keep(g)) return false;
    ds->verifying = false;
    ds->save_rows = 0;
    if (kept == 0 || kept > ran || ran > DS41_DSPARK_VERIFY_MAX) return false;
    const uint64_t V = (uint64_t)DS4_N_VOCAB * sizeof(float);
    const bool fuse = g->dfly && ds41_dfly_fuse_keep_on() && !s->spec_sampling &&
                      s->engine->distributed.role == DS4_DISTRIBUTED_NONE;
    bool ok = true;
    const float *defer_src = NULL;
    if (fuse && logits && ds4_dsv41_w10_on() && getenv("DS4_METAL_ENCODER_TIMELINE") == NULL) {
        const float *base_ptr = ds4_gpu_tensor_contents(ds->verify_logits);
        if (base_ptr) defer_src = base_ptr + (size_t)(kept - 1u) * DS4_N_VOCAB;
    }
    if (fuse && logits && !defer_src)
        ok = ds4_gpu_tensor_read(ds->verify_logits, (uint64_t)(kept - 1u) * V, s->logits, V) != 0;
    if (ok) ok = ds4_gpu_begin_commands() != 0;
    if (kept < ran) {
        ok = ok && ds41_dspark_window_slots(g, pos, kept, ran, true);
        if (ok && ((pos + kept) & 1u)) {
            const uint64_t bytes = (uint64_t)DS4_N_HEAD_DIM * sizeof(float);
            const uint32_t r = kept - 1u;
            for (uint32_t o = 0; ok && o < 3u; o++)
                if (g->previous_kv[o] && g->previous_score[o])
                ok = ds4_gpu_tensor_copy(g->previous_kv[o], 0, ds->pair_save,
                                         ((uint64_t)(r * 3u + o) * 2u) * bytes, bytes) &&
                    ds4_gpu_tensor_copy(g->previous_score[o], 0, ds->pair_save,
                                        ((uint64_t)(r * 3u + o) * 2u + 1u) * bytes, bytes);
        }
        if (g->dfly) {
            if (g->dfly->hid_pos0 == pos && g->dfly->hid_rows > kept) g->dfly->hid_rows = kept;
            for (uint32_t k = 0; k < DS41_DFLY_LAYERS; k++)
                if (g->dfly->sel_pos0[k] == pos && g->dfly->sel_rows[k] > kept) g->dfly->sel_rows[k] = kept;
        }
    }
    if (logits) ok = ok && ds4_gpu_tensor_copy(g->logits, 0, ds->verify_logits, (uint64_t)(kept - 1u) * V, V);
    if (fuse && ok) {
        g->dfly->keep_pending = true;
        if (defer_src) ds41_w10_defer_keep_logits(g->dfly, s->logits, defer_src, (size_t)V);
    } else {
        if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
        if (!ok) (void)ds4_gpu_synchronize();
        if (ok && logits && defer_src) memcpy(s->logits, defer_src, (size_t)V);
        else if (!fuse && logits)
            ok = ok && ds4_gpu_tensor_read(ds->verify_logits, (uint64_t)(kept - 1u) * V, s->logits, V) != 0;
    }
    if (ok && kept < ran) {
        ds4_engram_history h = ds->verify_history;
        uint32_t ids[2][DS4_ENGRAM_COLS];
        const ds4_engram_shape shape = ds4_engram_layout_shape(&g->engram);
        for (uint32_t i = 0; ok && i < kept; i++)
            ok = ds4_engram_hash(&shape, h.tail, DS4_ENGRAM_NGRAM - 1, &ds->verify_tokens[i], NULL, 1, &ids[0][0]);
        if (ok) {
            g->history = h;
            g->pos = pos + kept;
        }
    }
    if (ok) {
        s->logits_behind = !logits;
        ds->cycles++;
        ds->drafted += ran - 1u;
        ds->kept += kept - 1u;
    } else {
        g->valid = false;
    }
    return ok;
}

static uint32_t ds41_window_draft(void *vctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts,
                                  uint32_t max) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    return ds41_dfly_draft(s, next_tokens[n - 1u], pos + n, drafts, max, ds41_held_wanted(s));
}

static int ds41_alone_draft_tokens(const ds4_engine *e) {
    if (!e || e->backend != DS4_BACKEND_METAL || e->distributed.role != DS4_DISTRIBUTED_NONE || e->tp.active)
        return 0;
    if (ds41_dfly_on(e)) return (int)e->ds41_dfly.block_size - 1;
    return 0;
}

static bool ds41_tp_verifier(const ds4_engine *e) {
    return e && !e->ssd_streaming && e->dflash && e->backend == DS4_BACKEND_METAL &&
        e->distributed.role == DS4_DISTRIBUTED_NONE &&
        e->tp.active && !e->tp.vocab_split &&
        (e->tp.rank != 0 || e->support_kind == DS4_SUPPORT_DFLASH);
}

static int ds41_tp_draft_tokens(const ds4_engine *e) {
    if (!ds41_tp_verifier(e) || e->tp.rank != 0) return 0;
    if (ds41_dfly_on(e)) return (int)e->ds41_dfly.block_size - 1;
    return 0;
}

static int ds41_stage_verify(ds4_session *s, const int *tokens, uint32_t n, uint32_t pos0, uint32_t layer_start,
                             uint32_t layer_end, const float *input_hc, float *output_hc, bool output_logits,
                             float *head_logits, char *err, size_t errlen) {
    (void)layer_start; (void)layer_end;
    float *logits = output_logits ? head_logits : NULL;
    ds4_engine *e = s->engine;
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    const bool head = g->layer_end + 1u == DS4_N_LAYER;
    ds41_window_ctx c = { .s = s };
    if (!ds || n < 2u || n > DS41_DSPARK_VERIFY_MAX || n > g->prefill_cap || (head && !logits) ||
        (g->layer_start != 0u && !input_hc) || !ds41_window_begin(&c, pos0, n)) {
        if (errlen) snprintf(err, errlen, "V4.1 verify of %u rows at %u: this stage cannot verify them", n, pos0);
        return 1;
    }
    for (uint32_t i = 0; i < n; i++) ds->verify_tokens[i] = tokens[i];
    ds->stage_rows = n;
    ds41_gpu_graph *graphs[DS41_DSPARK_VERIFY_MAX];
    for (uint32_t i = 0; i < n; i++) graphs[i] = g;
    const uint64_t V = (uint64_t)DS4_N_VOCAB * sizeof(float);
    ds4_gpu_tensor *rl = head ? ds4_gpu_tensor_view(ds->verify_logits, 0, (uint64_t)n * V) : NULL;
    bool ok = (!head || rl) && ds4_gpu_begin_commands() && ds41_window_saves(g, pos0) &&
        ds41_graph_step_batch_impl(graphs, tokens, (int)n, n, true, false, rl, g->layer_start ? input_hc : NULL,
                                   &e->model, &e->weights);
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
    if (ok && !ds41_engram_gpu_bad_ok(g)) ok = false;
    const uint64_t residual = (uint64_t)DS4_N_HC * DS4_N_EMBD;
    for (uint32_t i = 0; ok && output_hc && i < n; i++)
        ok = ds4_gpu_tensor_read(g->rows_view[i].residual, 0, output_hc + (uint64_t)i * DS41_HIDDEN_FLOATS,
                                 residual * sizeof(float)) &&
            ds4_gpu_tensor_read(g->rows_view[i].ffn_split, 0,
                                output_hc + (uint64_t)i * DS41_HIDDEN_FLOATS + residual, DS4_N_HC * sizeof(float));
    if (ok && head) ok = ds4_gpu_tensor_read(ds->verify_logits, 0, logits, (uint64_t)n * V) != 0;
    ds4_gpu_tensor_free(rl);
    if (!ok) {
        ds->verifying = false;
        ds->stage_rows = 0;
        g->valid = false;
        if (errlen) snprintf(err, errlen, "V4.1 verify of %u rows at %u failed at layers %u:%u", n, pos0,
                             g->layer_start, g->layer_end);
        return 1;
    }
    return 0;
}

static bool ds41_stage_spec_ready(const ds4_session *s) {
    return s && s->ds41_graph_ready && s->ds41_graph.dspark && ds41_spec_stage_on(s->engine);
}

static bool ds41_stage_spec_drafts(const ds4_session *s) {
    return ds41_stage_spec_ready(s) && s->ds41_graph.dfly != NULL;
}

static int ds41_stage_spec_commit(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                                  char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds || !toks || ds->stage_rows != rows || ds->verify_pos != pos || keep < 1u || keep > rows) {
        if (errlen) snprintf(err, errlen, "V4.1 verify commit: %u of %u rows at %u is not the verify this stage ran",
                             keep, rows, pos);
        s->checkpoint_valid = false;
        return 1;
    }
    ds->stage_rows = 0;
    if (!ds41_verify_keep(s, pos, keep, rows, g->layer_end + 1u == DS4_N_LAYER) || g->pos != pos + keep) {
        if (errlen) snprintf(err, errlen, "V4.1 verify commit: putting back the rows after %u of %u failed", keep, rows);
        s->checkpoint_valid = false;
        return 1;
    }
    s->checkpoint.len = (int)pos;
    for (uint32_t i = 0; i < keep; i++) token_vec_push(&s->checkpoint, toks[i]);
    s->checkpoint_valid = true;
    return 0;
}

static int ds41_stage_spec_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, int parent,
                                 int *drafts, uint32_t *n_drafts, char *err, size_t errlen) {
    (void)toks;
    *n_drafts = 0;
    if (!ds41_stage_spec_drafts(s) || parent < 0 || (uint32_t)parent >= DS4_N_VOCAB || !drafts) {
        if (errlen) snprintf(err, errlen, "V4.1 draft: this stage has no drafter");
        return 1;
    }
    if (s->ds41_graph.dfly) {
        uint32_t max = s->ds41_graph.dfly->block - 1u;
        if (max > DS4_SPEC_PIPE_MAX_DRAFTS) max = DS4_SPEC_PIPE_MAX_DRAFTS;
        if (max > DS41_DSPARK_VERIFY_MAX - 1u) max = DS41_DSPARK_VERIFY_MAX - 1u;
        *n_drafts = ds41_dfly_draft(s, parent, pos + keep, drafts, max, false);
        return 0;
    }
    return 0;
}

static int ds41_family_draft_tokens(ds4_engine *e) {
    if (ds41_spec_stage_on(e) && e->distributed.role == DS4_DISTRIBUTED_COORDINATOR)
        return 5;
    if (e && ds41_streamed_drafter_here(e) && e->distributed.role == DS4_DISTRIBUTED_NONE)
        return (int)e->ds41_dfly.block_size - 1;
    if (e && e->tp.active) return ds41_tp_draft_tokens(e);
    return ds41_alone_draft_tokens(e);
}

static bool ds41_window_plain_tp(void *vctx, int token, uint32_t pos, int *next, char *err, size_t errlen) {
    ds4_session *s = ((ds41_window_ctx *)vctx)->s;
    (void)pos;
    if (!ds41_dfly_flush_keep(&s->ds41_graph)) {
        if (errlen) snprintf(err, errlen, "V4.1 verify: flushing kept state failed");
        return false;
    }
    if (ds4_session_eval(s, token, err, errlen) != 0) return false;
    *next = ds4_session_argmax(s);
    return *next >= 0;
}

static bool ds41_worker_run(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n) {
    ds41_window_ctx c = { .s = s };
    int32_t argmax[DS41_DSPARK_VERIFY_MAX];
    return ds41_window_begin(&c, pos, n) && ds41_window_forward(&c, tokens, pos, 0, n, argmax);
}

static bool ds41_worker_keep(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran) {
    return ds41_verify_keep(s, pos, kept, ran, !s->ds41_graph.tp_head_unread);
}

static int ds41_family_worker_verify(ds4_session *s, const int *tokens, int n, char *err, size_t errlen) {
    ds4_engine *e = s ? s->engine : NULL;
    if (!e || !ds41_tp_verifier(e) || e->tp.rank == 0 || !s->ds41_graph_ready || !s->ds41_graph.dspark)
        return -2;
    return ds4_spec_tp_worker_verify(s, tokens, n, s->ds41_graph.pos, s->ds41_graph.ctx, DS41_DSPARK_VERIFY_MAX,
                                     "V4.1", ds41_worker_run, ds41_worker_keep, err, errlen);
}

static uint32_t ds41_prefill_draft_tail(const ds4_session *s) {
    (void)s;
    return 0u;
}

static int ds41_streamed_cycle(ds4_session *s, int first_token, int *accepted, int accepted_cap,
                               char *err, size_t errlen) {
    ds41_gpu_graph *g = &s->ds41_graph;
    if (!accepted || accepted_cap <= 0) return 0;
    if (!ds41_dfly_flush_keep(g)) {
        if (errlen) snprintf(err, errlen, "V4.1 streamed verify: flushing kept state failed");
        return -1;
    }
    int toks[DS41_DSPARK_VERIFY_MAX];
    toks[0] = first_token;
    uint32_t cap = accepted_cap < (int)DS41_DSPARK_VERIFY_MAX ? (uint32_t)accepted_cap :
        DS41_DSPARK_VERIFY_MAX;
    if (g->pos >= g->ctx) return ds4_spec_check_steps(s, toks, 1u, accepted, err, errlen);
    if (cap > g->ctx - g->pos) cap = g->ctx - g->pos;
    const double t0 = now_sec();
    const uint32_t drafted = ds41_dfly_draft(s, first_token, g->pos, toks + 1, cap - 1u, false);
    const uint32_t n = 1u + drafted;
    const uint32_t limit = ds4_spec_block_rows(s, toks, n);
    const uint32_t rows = limit > 0u ? limit : 1u;
    const double t1 = now_sec();
    const int keep = ds4_spec_check_steps(s, toks, rows, accepted, err, errlen);
    if (keep < 1) return -1;
    ds4_gpu_ssd_profile_note_verify(rows, (uint32_t)keep);
    ds4_spec_window *win = &s->spec_window;
    if (rows > 1u) {
        win->cycles++;
        win->drafted += rows - 1u;
        win->kept += (uint32_t)keep - 1u;
        win->draft_s += t1 - t0;
        win->verify_s += now_sec() - t1;
    } else {
        win->plain++;
    }
    return keep;
}

static ds4_spec_window_ops ds41_alone_window_ops(const ds4_session *s) {
    const bool has_dfly = s->ds41_graph.dfly != NULL;
    const bool dfly_by_cost = has_dfly && ds41_dfly_by_cost_on();
    const bool dfly_conf = has_dfly && !dfly_by_cost;
    return (ds4_spec_window_ops){
        .chunk = getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") ? 0u : DS41_DSPARK_VERIFY_MAX,
        .holds = false,
        .steps_alone = !dfly_conf,
        .by_cost = dfly_by_cost,
        .full_depth = dfly_conf,
        .block_drafts = dfly_by_cost && !ds41_held_wanted(s),
        .guard = dfly_by_cost,
        .plain = ds41_window_plain,
        .begin = ds41_window_begin,
        .forward = ds41_window_forward,
        .keep = ds41_window_keep,
        .draft = ds41_window_draft,
        .logits = ds41_window_logits,
    };
}

static bool ds41_spec_image_clear(const ds41_gpu_graph *g, bool dfly) {
    if (!dfly) return !g->image_count;
    return ds4_vision_span_at(g->images, g->image_count, g->pos) == NULL;
}

static int ds41_family_argmax_cycle(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                    bool ignore_eos, ds4_think_mode think_mode,
                                    int *accepted, int accepted_cap, char *err, size_t errlen) {
    (void)max_tokens; (void)eos_token; (void)ignore_eos; (void)think_mode;
    ds41_gpu_graph *g = &s->ds41_graph;
    const bool has_dfly = g->dfly != NULL;
    const bool pipe_dfly = s->engine->dflash && ds41_stage_spec_ready(s);
    const bool img_ok = ds41_spec_image_clear(g, has_dfly || pipe_dfly);
    if (g->streaming && has_dfly && img_ok)
        return ds41_streamed_cycle(s, first_token, accepted, accepted_cap, err, errlen);
    if (s->distributed && ds41_stage_spec_ready(s) && img_ok)
        return ds4_spec_pipeline_cycle(s, first_token, g->ctx, accepted, accepted_cap, err, errlen);
    const uint32_t win_rows = has_dfly ? g->dfly->block : 0u;
    if (g->tp_world > 1 && s->ds41_graph_ready && g->dspark && img_ok &&
        ds41_tp_draft_tokens(s->engine) >= 2 && win_rows >= 2u && win_rows <= DS41_DSPARK_VERIFY_MAX &&
        getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS") == NULL) {
        ds41_window_ctx c = { .s = s };
        const bool dfly_by_cost = has_dfly && ds41_dfly_by_cost_on();
        const bool dfly_conf = has_dfly && !dfly_by_cost;
        const ds4_spec_window_ops ops = {
            .chunk = DS41_DSPARK_VERIFY_MAX,
            .steps_alone = !dfly_conf,
            .by_cost = dfly_by_cost,
            .full_depth = dfly_conf,
            .block_drafts = dfly_by_cost,
            .guard = dfly_by_cost,
            .plain = ds41_window_plain_tp,
            .begin = ds41_window_begin,
            .ranks = true,
            .forward = ds41_window_forward,
            .keep = ds41_window_keep,
            .draft = ds41_window_draft,
            .logits = ds41_window_logits,
        };
        const int rc = ds4_spec_window_cycle(s, &s->spec_window, &ops, &c, first_token, g->pos, g->ctx,
                                             win_rows, accepted, accepted_cap, err, errlen);
        if (!ds41_dfly_flush_keep(g)) {
            if (errlen && !err[0]) snprintf(err, errlen, "V4.1 DFly2: flushing kept state failed");
            s->checkpoint_valid = false;
            return -1;
        }
        return rc;
    }
    if (!s->ds41_graph_ready || !g->dspark || !img_ok || g->tp_world > 1 ||
        ds41_alone_draft_tokens(s->engine) < 2 || win_rows < 2u || win_rows > DS41_DSPARK_VERIFY_MAX) {
        if (ds41_family_decode(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    ds41_window_ctx c = { .s = s };
    const ds4_session *prev_held_arm = g_ds41_held_arm_session;
    if (!s->spec_sampling && !s->engine->dspark_exact_sampling &&
        (!g->workspace_borrowed || s->engine->ds41_workspace_users <= 1u)) {
        g_ds41_held_arm_session = s;
    } else if (s->spec_held.cb) {
        ds4_spec_held_drop(&s->spec_held);
    }
    const ds4_spec_window_ops ops = ds41_alone_window_ops(s);
    const int rc = ds4_spec_window_cycle(s, &s->spec_window, &ops, &c, first_token, g->pos, g->ctx,
                                         win_rows, accepted, accepted_cap, err, errlen);
    g_ds41_held_arm_session = prev_held_arm;
    if (!ds41_dfly_flush_keep(g)) {
        if (errlen && !err[0]) snprintf(err, errlen, "V4.1 DFly2: flushing kept state failed");
        s->checkpoint_valid = false;
        return -1;
    }
    return rc;
}

static int ds41_family_verify(ds4_session *s, int first_token, int max_tokens, int eos_token,
                              float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap, char *err, size_t errlen) {
    const ds4_engine *e = s->engine;
    const ds41_gpu_graph *g = &s->ds41_graph;
    const bool has_dfly = g->dfly != NULL;
    const bool dfly_mode = has_dfly || (e->dflash && ds41_stage_spec_ready(s));
    const bool img_ok = ds41_spec_image_clear(g, dfly_mode);
    if (g->streaming && has_dfly && img_ok) {
        const ds4_spec_sampling sp = {
            .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
        };
        s->spec_sampling = rng && temperature > 0.0f ? &sp : NULL;
        const int rc = ds41_streamed_cycle(s, first_token, accepted, accepted_cap, err, errlen);
        s->spec_sampling = NULL;
        return rc;
    }
    const bool exact_alone = g->dspark && s->ds41_graph_ready && !s->distributed &&
        g->tp_world <= 1 && ds41_alone_draft_tokens(e) >= 2;
    const bool exact_pipe = s->distributed && ds41_stage_spec_ready(s);
    const bool exact_tp = g->dspark && s->ds41_graph_ready && g->tp_world > 1 &&
        ds41_tp_draft_tokens(e) >= 2;
    if ((dfly_mode || e->dspark_exact_sampling) && rng && temperature > 0.0f &&
        (exact_alone || exact_pipe || exact_tp) && img_ok && !e->dspark_strict && !e->quality) {
        const ds4_spec_sampling sp = {
            .temperature = temperature, .top_k = top_k, .top_p = top_p, .min_p = min_p, .rng = rng,
        };
        s->spec_sampling = &sp;
        const int rc = ds41_family_argmax_cycle(s, first_token, max_tokens, eos_token, false, DS4_THINK_HIGH,
                                                accepted, accepted_cap, err, errlen);
        s->spec_sampling = NULL;
        return rc;
    }
    if ((g->dspark || has_dfly) && ds41_family_draft_tokens(s->engine) > 1 && !e->dspark_strict &&
        !e->dspark_exact_sampling && !e->quality && (!dfly_mode || !rng || temperature <= 0.0f))
        return ds4_session_eval_speculative_argmax(s, first_token, max_tokens, eos_token,
                                                   accepted, accepted_cap, err, errlen);
    return v4_family_verify(s, first_token, max_tokens, eos_token, temperature, top_k, top_p, min_p, rng,
                            accepted, accepted_cap, err, errlen);
}
#endif
#endif
static void ds41_family_vision_bind(ds4_engine *e) {
    ds4_str variant = {0};
    if (!model_get_string(&e->vision_model, "deepseek4-vision.checkpoint_variant", &variant) ||
        !ds4_streq(variant, "v4.1-flash")) {
        ds4_die("DeepSeek V4.1 vision sidecar does not match the language checkpoint");
    }
    v4_family_vision_bind(e);
    e->vision_start_token = e->vision_image_token = e->vision_end_token = 129264;
}
#endif
static bool ds41_family_check(ds4_engine *e, const ds4_engine_options *opt,
                              const ds4_gpu_config *gpu_cfg, const ds4_family_load *load) {
    const bool load_slice = load->slice;
    const uint32_t load_layer_start = load->layer_start;
    const uint32_t load_layer_end = load->layer_end;
    (void)gpu_cfg;
    if (opt->vision_path && opt->vision_path[0] && e->backend != DS4_BACKEND_METAL) {
        fprintf(stderr, "ds4: V4.1 vision requires Metal\n");
        return false;
    }
    if (opt->tp.role != DS4_TP_NONE && e->backend != DS4_BACKEND_METAL &&
        (opt->tp.role != DS4_TP_WORKER || opt->tp.workers != 0) &&
        ds4_tp_world_size(&opt->tp) != 2u) {
        fprintf(stderr, "ds4: DeepSeek V4.1 runs tensor parallelism above two machines on Metal only: "
                        "its CUDA paths own the experts and the vocabulary in halves\n");
        return false;
    }
    if (!opt->inspect_only) {
        const bool v41_stage = opt->distributed.role != DS4_DISTRIBUTED_NONE || load_slice;
        if (v41_stage) {
            const char *why = NULL;
            char bounds[160];
            if (!load_slice) {
                why = "V4.1 distributed inference requires a layer slice (--layers)";
            } else if (e->backend != DS4_BACKEND_METAL) {
                why = "V4.1 pipeline stages require Metal";
            } else if (opt->tp.role != DS4_TP_NONE || opt->cuda_tensor_parallel) {
                why = "V4.1 runs network tensor parallelism or pipeline stages, not both";
            } else if (e->ssd_streaming) {
                why = "V4.1 pipeline stages hold their layers resident; SSD streaming is single-host";
            } else if (opt->vision_path && opt->vision_path[0] &&
                       !(load_layer_start == 0 &&
                         opt->distributed.role == DS4_DISTRIBUTED_COORDINATOR)) {
                why = "V4.1 image input rides on the pipeline's coordinator "
                      "(the stage from layer 0); a later stage never embeds and "
                      "takes no vision encoder";
            } else if (opt->distributed.role != DS4_DISTRIBUTED_NONE &&
                       (!ds41_stage_boundary(load_layer_start) ||
                       (load_layer_end != UINT32_MAX && load_layer_end + 1u < DS4_N_LAYER &&
                        !ds41_stage_boundary(load_layer_end + 1u)) ||
                       (load_layer_end != UINT32_MAX && load_layer_end < load_layer_start))) {
                char end[16];
                if (load_layer_end == UINT32_MAX) snprintf(end, sizeof(end), "output");
                else snprintf(end, sizeof(end), "%u", load_layer_end);
                snprintf(bounds, sizeof(bounds),
                         "V4.1 pipeline stages begin and end at layers 1, 2, 8, 14 or 20, "
                         "where the attention caches are owned (got %u:%s)",
                         load_layer_start, end);
                why = bounds;
            }
            if (why) {
                fprintf(stderr, "ds4: %s\n", why);
                return false;
            }
        }
        const bool has_drafter = opt->mtp_path && opt->mtp_path[0];
        const bool spec_stage = opt->distributed.role != DS4_DISTRIBUTED_NONE && opt->distributed.layers.set;
        const bool spec_tp = opt->tp.role != DS4_TP_NONE && opt->distributed.role == DS4_DISTRIBUTED_NONE &&
            (opt->tp.role == DS4_TP_WORKER || has_drafter);
        const bool spec_place_ok = e->backend == DS4_BACKEND_METAL &&
            (opt->tp.role != DS4_TP_NONE ? spec_tp :
             spec_stage ? (has_drafter || !opt->distributed.layers.has_output)
                        : has_drafter && opt->distributed.role == DS4_DISTRIBUTED_NONE);
        const bool dfly_ok = !opt->dspark && (!opt->dflash || spec_place_ok);
        const bool supported = (e->backend == DS4_BACKEND_METAL ||
#if defined(DS4_HAS_DEEPSEEK41_GPU) && !defined(__APPLE__)
                (e->backend == DS4_BACKEND_CUDA && !opt->cuda_tensor_parallel &&
                 (!gpu_cfg || gpu_cfg->n_gpus <= 1)) ||
#endif
                 false) &&
            dfly_ok && !opt->glm_mtp &&
            !opt->first_token_test && !opt->metal_graph_test &&
            (!opt->directional_steering_file || !opt->directional_steering_file[0] ||
             e->backend == DS4_BACKEND_METAL) &&
            e->power_percent == 100 && opt->context_size <= 1048576;
        if (!supported) {
            fprintf(stderr, "ds4: V4.1 requires Metal (optional network tensor parallelism, "
                            "or pipeline stages); "
                            "DFly2 drafts on one Metal machine, a pipeline's head stage or a tensor leader "
                            "with its drafter (--dflash --mtp-model; a stage without the head, or a tensor "
                            "worker, takes --dflash alone); "
                            "steering runs on Metal alone and legacy diagnostics are not supported "
                            "(maximum context 1048576)\n");
            return false;
        }
        e->model_path = realpath(opt->model_path, NULL);
        if (!e->model_path) {
            fprintf(stderr, "ds4: cannot resolve V4.1 model path: %s\n", strerror(errno));
            return false;
        }
    }
    return true;
}

static bool ds41_dspark_tensor(const ds4_model *m, const char *name, uint32_t type,
                               uint64_t d0, uint64_t d1, uint64_t d2, ds4_tensor **out,
                               char *why, size_t whylen) {
    ds4_tensor *t = model_find_tensor(m, name);
    if (!t) {
        snprintf(why, whylen, "the drafter has no %s", name);
        return false;
    }
    const uint64_t want[3] = {d0, d1, d2};
    const uint32_t nd = d2 ? 3u : d1 ? 2u : 1u;
    bool shape = t->ndim == nd;
    for (uint32_t i = 0; shape && i < nd; i++) shape = t->dim[i] == want[i];
    if (!shape || (type != UINT32_MAX && t->type != type)) {
        snprintf(why, whylen, "the drafter's %s is %s [%llu, %llu, %llu]; V4.1 runs it as %s [%llu, %llu, %llu]",
                 name, tensor_type_name(t->type), (unsigned long long)t->dim[0],
                 (unsigned long long)(t->ndim > 1 ? t->dim[1] : 0), (unsigned long long)(t->ndim > 2 ? t->dim[2] : 0),
                 type == UINT32_MAX ? "any type" : tensor_type_name(type), (unsigned long long)d0,
                 (unsigned long long)d1, (unsigned long long)d2);
        return false;
    }
    *out = t;
    return true;
}

static bool ds41_dspark_key(const ds4_model *m, const char *key, uint32_t want, char *why, size_t whylen) {
    uint32_t v = 0;
    if (!model_get_u32(m, key, &v)) {
        snprintf(why, whylen, "the drafter has no %s", key);
        return false;
    }
    if (v != want) {
        snprintf(why, whylen, "the drafter's %s is %u; the target's is %u", key, v, want);
        return false;
    }
    return true;
}

static bool ds41_dfly_bind(ds41_dfly_weights *dw, const ds4_model *m, char *why, size_t whylen) {
    memset(dw, 0, sizeof(*dw));
    ds4_str arch = {0}, target = {0}, fuse_mode = {0}, block_mode = {0};
    if (!model_get_string(m, "general.architecture", &arch) || !ds4_streq(arch, "dfly2") ||
        !model_get_string(m, "dfly2.target_architecture", &target) || !ds4_streq(target, "deepseek41")) {
        snprintf(why, whylen, "the DFly2 drafter is not for DeepSeek V4.1");
        return false;
    }
    if (!ds41_dspark_key(m, "dfly2.block_count", DS41_DFLY_LAYERS, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.embedding_length", DS4_N_EMBD, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.attention.head_count", DS4_N_HEAD, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.attention.head_dim", DS4_N_HEAD_DIM, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.attention.q_lora_rank", DS4_N_LORA_Q, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.attention.o_lora_rank", DS4_N_LORA_O, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.attention.o_groups", DS4_N_OUT_GROUP, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.rope.dimension_count", DS4_N_ROT, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.expert_feed_forward_length", DS4_N_FF_EXP, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.expert_shared_count", 1, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.hc_mult", DS4_N_HC, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.vocab_size", DS4_N_VOCAB, why, whylen) ||
        !ds41_dspark_key(m, "dfly2.target_layer_count", DS4_N_LAYER, why, whylen))
        return false;
    dw->n_block = DS41_DFLY_LAYERS;
    float eps = 0.0f, freq_base = 0.0f;
    if (!model_get_f32_compat(m, "dfly2.rope.freq_base", &freq_base) || freq_base != 160000.0f ||
        (model_get_f32_compat(m, "dfly2.attention.layer_norm_rms_epsilon", &eps) && eps != DS4_RMS_EPS)) {
        snprintf(why, whylen, "the DFly2 drafter's RoPE base %g or norm epsilon %g does not match V4.1",
                 (double)freq_base, (double)eps);
        return false;
    }
    if (!model_get_u32(m, "dfly2.block_size", &dw->block_size) || dw->block_size < 2u ||
        dw->block_size > DS41_DSPARK_VERIFY_MAX) {
        snprintf(why, whylen, "the DFly2 drafter's block_size is %u; V4.1 runs 2 to %u",
                 dw->block_size, DS41_DSPARK_VERIFY_MAX);
        return false;
    }
    if (!model_get_u32(m, "dfly2.expert_count", &dw->n_expert) ||
        !model_get_u32(m, "dfly2.expert_used_count", &dw->n_expert_used) || !dw->n_expert ||
        !dw->n_expert_used || dw->n_expert > DS4_N_EXPERT || dw->n_expert_used > DS4_N_EXPERT_USED) {
        snprintf(why, whylen, "the DFly2 drafter uses %u of %u experts; V4.1 holds %u of %u",
                 dw->n_expert_used, dw->n_expert, DS4_N_EXPERT_USED, DS4_N_EXPERT);
        return false;
    }
    if (!model_get_f32_compat(m, "dfly2.expert_weights_scale", &dw->expert_scale) || !(dw->expert_scale > 0.0f) ||
        !model_get_f32_compat(m, "dfly2.swiglu_limit", &dw->clamp) || !(dw->clamp > 0.0f)) {
        snprintf(why, whylen, "the DFly2 drafter has no valid expert_weights_scale or swiglu_limit");
        return false;
    }
    if (!model_get_u32(m, "dfly2.mask_token_id", &dw->mask_token) || dw->mask_token >= DS4_N_VOCAB ||
        !model_get_u32(m, "dfly2.target_index_topk", &dw->topk) || dw->topk != DS4_N_INDEXER_TOP_K) {
        snprintf(why, whylen, "the DFly2 drafter's mask_token_id (%u) or topk (%u) is unsupported",
                 dw->mask_token, dw->topk);
        return false;
    }
    bool causal = true, hc_on = false, ac_on = false, bk_on = false;
    if (!model_get_bool(m, "dfly2.attention.causal", &causal) || causal ||
        !model_get_bool(m, "dfly2.hidden_correction", &hc_on) || !hc_on ||
        !model_get_bool(m, "dfly2.attentive_correction", &ac_on) || !ac_on ||
        !model_get_bool(m, "dfly2.attentive_correction.block_keys", &bk_on) || !bk_on ||
        !model_get_string(m, "dfly2.attentive_correction.block_mode", &block_mode) || !ds4_streq(block_mode, "gated") ||
        !model_get_string(m, "dfly2.mtp_fusion", &fuse_mode) || !ds4_streq(fuse_mode, "slot0")) {
        snprintf(why, whylen, "the DFly2 drafter uses an unsupported attention, fusion or correction mode");
        return false;
    }
    static const char *const kv_keys[] = {"dfly2.target_kv_layers"};
    static const char *const idx_keys[] = {"dfly2.target_index_layers"};
    uint32_t idx_layers[DS41_DFLY_LAYERS] = {0}, n_kv = 0, n_idx = 0;
    if (!model_get_u32_array_any(m, kv_keys, 1, dw->target_layers, DS41_DFLY_LAYERS, &n_kv) ||
        !model_get_u32_array_any(m, idx_keys, 1, idx_layers, DS41_DFLY_LAYERS, &n_idx) ||
        n_kv != DS41_DFLY_LAYERS || n_idx != DS41_DFLY_LAYERS) {
        snprintf(why, whylen, "the DFly2 drafter must name %u target KV and index layers", DS41_DFLY_LAYERS);
        return false;
    }
    static const uint32_t expected_layers[DS41_DFLY_LAYERS] = {28u, 32u, 36u};
    for (uint32_t i = 0; i < DS41_DFLY_LAYERS; i++) {
        if (dw->target_layers[i] != idx_layers[i] || dw->target_layers[i] != expected_layers[i]) {
            snprintf(why, whylen, "the DFly2 drafter's target layer %u must be %u",
                     dw->target_layers[i], expected_layers[i]);
            return false;
        }
    }
    const uint64_t E = DS4_N_EMBD, HC = DS4_N_HC, MIX = 2u * DS4_N_HC + (uint64_t)DS4_N_HC * DS4_N_HC;
    const uint64_t NX = dw->n_expert, FF = DS4_N_FF_EXP;
    const uint64_t group_in = (uint64_t)DS4_N_HEAD_DIM * DS4_N_HEAD / DS4_N_OUT_GROUP;
    const uint64_t low = (uint64_t)DS4_N_OUT_GROUP * DS4_N_LORA_O;
    char name[96];
    for (uint32_t b = 0; b < DS41_DFLY_LAYERS; b++) {
        ds4_layer_weights *l = &dw->block[b];
        struct { const char *suffix; uint32_t type; uint64_t d0, d1, d2; ds4_tensor **out; } t[] = {
            {"hc_attn_fn.weight", UINT32_MAX, HC * E, MIX, 0, &l->hc_attn_fn},
            {"hc_attn_scale.weight", DS4_TENSOR_F32, 3, 0, 0, &l->hc_attn_scale},
            {"hc_attn_base.weight", DS4_TENSOR_F32, MIX, 0, 0, &l->hc_attn_base},
            {"attn_norm.weight", DS4_TENSOR_F32, E, 0, 0, &l->attn_norm},
            {"attn_q_a.weight", UINT32_MAX, E, DS4_N_LORA_Q, 0, &l->attn_q_a},
            {"attn_q_a_norm.weight", DS4_TENSOR_F32, DS4_N_LORA_Q, 0, 0, &l->attn_q_a_norm},
            {"attn_q_b.weight", UINT32_MAX, DS4_N_LORA_Q, (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, 0, &l->attn_q_b},
            {"attn_kv.weight", UINT32_MAX, E, DS4_N_HEAD_DIM, 0, &l->attn_kv},
            {"attn_kv_a_norm.weight", DS4_TENSOR_F32, DS4_N_HEAD_DIM, 0, 0, &l->attn_kv_a_norm},
            {"attn_sinks.weight", DS4_TENSOR_F32, DS4_N_HEAD, 0, 0, &l->attn_sinks},
            {"attn_output_a.weight", UINT32_MAX, group_in, low, 0, &l->attn_output_a},
            {"attn_output_b.weight", UINT32_MAX, low, E, 0, &l->attn_output_b},
            {"hc_ffn_fn.weight", UINT32_MAX, HC * E, MIX, 0, &l->hc_ffn_fn},
            {"hc_ffn_scale.weight", DS4_TENSOR_F32, 3, 0, 0, &l->hc_ffn_scale},
            {"hc_ffn_base.weight", DS4_TENSOR_F32, MIX, 0, 0, &l->hc_ffn_base},
            {"ffn_norm.weight", DS4_TENSOR_F32, E, 0, 0, &l->ffn_norm},
            {"ffn_gate_inp.weight", DS4_TENSOR_F32, E, NX, 0, &l->ffn_gate_inp},
            {"exp_probs_b.bias", DS4_TENSOR_F32, NX, 0, 0, &l->ffn_exp_probs_b},
            {"ffn_gate_exps.weight", UINT32_MAX, E, FF, NX, &l->ffn_gate_exps},
            {"ffn_up_exps.weight", UINT32_MAX, E, FF, NX, &l->ffn_up_exps},
            {"ffn_down_exps.weight", UINT32_MAX, FF, E, NX, &l->ffn_down_exps},
            {"ffn_gate_shexp.weight", UINT32_MAX, E, FF, 0, &l->ffn_gate_shexp},
            {"ffn_up_shexp.weight", UINT32_MAX, E, FF, 0, &l->ffn_up_shexp},
            {"ffn_down_shexp.weight", UINT32_MAX, FF, E, 0, &l->ffn_down_shexp},
        };
        for (size_t k = 0; k < sizeof(t) / sizeof(t[0]); k++) {
            snprintf(name, sizeof(name), "blk.%u.%s", b, t[k].suffix);
            if (!ds41_dspark_tensor(m, name, t[k].type, t[k].d0, t[k].d1, t[k].d2, t[k].out, why, whylen))
                return false;
        }
        const bool exp_type_ok =
            (l->ffn_gate_exps->type == DS4_TENSOR_MXFP4 || l->ffn_gate_exps->type == DS4_TENSOR_Q8_0 ||
             l->ffn_gate_exps->type == DS4_TENSOR_Q4_0 || l->ffn_gate_exps->type == DS4_TENSOR_IQ2_XXS ||
             l->ffn_gate_exps->type == DS4_TENSOR_Q2_K || l->ffn_gate_exps->type == DS4_TENSOR_Q4_K ||
             l->ffn_gate_exps->type == DS4_TENSOR_BF16) &&
            (l->ffn_down_exps->type == DS4_TENSOR_MXFP4 || l->ffn_down_exps->type == DS4_TENSOR_Q8_0 ||
             l->ffn_down_exps->type == DS4_TENSOR_Q4_0 || l->ffn_down_exps->type == DS4_TENSOR_IQ2_XXS ||
             l->ffn_down_exps->type == DS4_TENSOR_Q2_K || l->ffn_down_exps->type == DS4_TENSOR_Q4_K ||
             l->ffn_down_exps->type == DS4_TENSOR_BF16);
        if ((l->hc_attn_fn->type != DS4_TENSOR_F32 && l->hc_attn_fn->type != DS4_TENSOR_F16) ||
            (l->hc_ffn_fn->type != DS4_TENSOR_F32 && l->hc_ffn_fn->type != DS4_TENSOR_F16) ||
            l->ffn_gate_exps->type != l->ffn_up_exps->type || !exp_type_ok) {
            snprintf(why, whylen, "the DFly2 drafter's block %u mixes unsupported tensor types", b);
            return false;
        }
    }
    ds4_tensor *outn = NULL, *fe = NULL, *fh = NULL, *feh = NULL;
    ds4_tensor *xh = NULL, *xe = NULL, *xg = NULL, *xu = NULL, *xd = NULL;
    ds4_tensor *aqi = NULL, *aqn = NULL, *aqb = NULL, *ask = NULL, *aoa = NULL, *aob = NULL;
    ds4_tensor *akvi = NULL, *akvn = NULL, *abs = NULL, *arb = NULL, *abg = NULL, *abgb = NULL;
    const uint64_t slots = DS41_DFLY_MAX_SLOTS;
    if (!ds41_dspark_tensor(m, "output_norm.weight", DS4_TENSOR_F32, E, 0, 0, &outn, why, whylen) ||
        !ds41_dspark_tensor(m, "mtp_fusion.enorm.weight", DS4_TENSOR_F32, E, 0, 0, &fe, why, whylen) ||
        !ds41_dspark_tensor(m, "mtp_fusion.hnorm.weight", DS4_TENSOR_F32, E, 0, 0, &fh, why, whylen) ||
        !ds41_dspark_tensor(m, "mtp_fusion.eh_proj.weight", DS4_TENSOR_Q8_0, 2u * E, E, 0, &feh, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.hidden_norm.weight", DS4_TENSOR_F32, E, 0, 0, &xh, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.embed_norm.weight", DS4_TENSOR_F32, E, 0, 0, &xe, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.gate.weight", DS4_TENSOR_Q8_0, 2u * E, E, 0, &xg, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.up.weight", DS4_TENSOR_Q8_0, 2u * E, E, 0, &xu, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.down.weight", DS4_TENSOR_Q8_0, E, E, 0, &xd, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.q_in.weight", DS4_TENSOR_Q8_0, 2u * E, DS4_N_LORA_Q, 0,
                            &aqi, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.q_norm.weight", DS4_TENSOR_F32, DS4_N_LORA_Q, 0, 0,
                            &aqn, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.q_b.weight", DS4_TENSOR_Q8_0, DS4_N_LORA_Q,
                            (uint64_t)DS4_N_HEAD * DS4_N_HEAD_DIM, 0, &aqb, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.sinks.weight", DS4_TENSOR_F32, DS4_N_HEAD, 0, 0,
                            &ask, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.output_a.weight", DS4_TENSOR_Q8_0, group_in, low, 0,
                            &aoa, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.output_b.weight", DS4_TENSOR_Q8_0, low, E, 0,
                            &aob, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.kv_in.weight", DS4_TENSOR_Q8_0, 2u * E, DS4_N_HEAD_DIM, 0,
                            &akvi, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.kv_norm.weight", DS4_TENSOR_F32, DS4_N_HEAD_DIM, 0, 0,
                            &akvn, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.block_sink.weight", DS4_TENSOR_F32, DS4_N_HEAD, 0, 0,
                            &abs, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.block_rel_bias.weight", DS4_TENSOR_F32, slots, DS4_N_HEAD, 0,
                            &arb, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.block_gate.weight", DS4_TENSOR_Q8_0, 2u * E, DS4_N_HEAD, 0,
                            &abg, why, whylen) ||
        !ds41_dspark_tensor(m, "hidden_correction.attn.block_gate_bias.weight", DS4_TENSOR_F32, slots, DS4_N_HEAD, 0,
                            &abgb, why, whylen))
        return false;
    dw->max_slots = DS41_DFLY_MAX_SLOTS;
    dw->output_norm = outn;
    dw->fuse_enorm = fe; dw->fuse_hnorm = fh; dw->fuse_eh_proj = feh;
    dw->fix_hnorm = xh; dw->fix_enorm = xe; dw->fix_gate = xg; dw->fix_up = xu; dw->fix_down = xd;
    dw->ac_q_in = aqi; dw->ac_q_norm = aqn; dw->ac_q_b = aqb; dw->ac_sinks = ask;
    dw->ac_out_a = aoa; dw->ac_out_b = aob; dw->ac_kv_in = akvi; dw->ac_kv_norm = akvn;
    dw->ac_block_sink = abs; dw->ac_block_rel_bias = arb; dw->ac_block_gate = abg; dw->ac_block_gate_bias = abgb;
    dw->ready = true;
    snprintf(why, whylen, "V4.1 DFly2 drafter (layers=%u block=%u target_layers=%u,%u,%u topk=%u experts=%u used=%u)",
             dw->n_block, dw->block_size, dw->target_layers[0], dw->target_layers[1], dw->target_layers[2],
             dw->topk, dw->n_expert, dw->n_expert_used);
    return true;
}

static bool ds41_family_drafter_bind(ds4_engine *e, char *why, size_t whylen) {
    return ds41_dfly_bind(&e->ds41_dfly, &e->mtp_model, why, whylen);
}

static bool ds41_family_check_weights(const ds4_engine *e) {
    if (e->vision_ready) {
        for (uint32_t il = e->weights.bound_layer_start;
             il <= e->weights.bound_layer_end; il++) {
            if (!e->weights.layer[il].ffn_exp_probs_vl) {
                fprintf(stderr, "ds4: V4.1 vision requires visual router biases in the "
                                "language GGUF (layer %u)\n", il);
                return false;
            }
        }
    }
    return true;
}

static int ds41_family_prepare(ds4_engine *e, const ds4_engine_options *opt,
                               const ds4_family_load *load) {
    (void)load;
#ifdef DS4_HAS_DEEPSEEK41_GPU
    ds41_engram_gpu_reset();
    if (!opt->inspect_only) {
        const uint32_t ctx = opt->context_size > 0 ? (uint32_t)opt->context_size : 4096;
        if (!ds41_sessions_admit(e, ctx)) return -1;
        if (engine_warm_full_model(opt)) model_warm_weights(&e->model);
    }
#else
    (void)e; (void)opt;
#endif
    return 0;
}
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_family_gpu_admit(ds4_engine *e, const ds4_engine_options *opt) {
    const uint32_t ctx = opt->context_size > 0 ? (uint32_t)opt->context_size : 4096;
    g_ds41_admit_engine = e;
    g_ds41_admit_ctx = ctx;
    g_ds41_admit_ceiling = opt->memory_ceiling_bytes;
    return ds41_sessions_admit(e, ctx);
}

static bool ds41_family_disk_tables(ds4_engine *e, ds4_disk_rows_server *server) {
    bool opened_here[2] = {false, false};
    for (uint32_t i = 0; i < 2; i++) {
        const ds4_tensor *t = required_tensorf(&e->model, "blk.%u.engram_embd.weight", i ? 14u : 1u);
        const uint32_t rows = (uint32_t)t->dim[1];
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
        const uint8_t *rmap = ds41_engram_resident_map(&e->model, i, t->abs_offset, rows);
        if (rmap) {
            server->table[i] = (ds4_disk_rows_table){-1, t->abs_offset, rows, DS4_ENGRAM_ROW_BYTES};
            server->map[i] = rmap;
            continue;
        }
        ds4_engram_table opened = {.fd = -1};
        if (!ds4_engram_table_open_ram(&opened, e->model_path, t->abs_offset, rows)) {
            for (uint32_t j = 0; j < i; j++)
                if (opened_here[j]) ds4_engram_table_close(&g_ds41_engram_ram[j]);
            return false;
        }
        ds4_engram_table_close(&g_ds41_engram_ram[i]);
        g_ds41_engram_ram[i] = opened;
        g_ds41_engram_ram_model[i] = e->model.map;
        opened_here[i] = true;
        server->table[i] = (ds4_disk_rows_table){g_ds41_engram_ram[i].fd, g_ds41_engram_ram[i].offset,
                                                 g_ds41_engram_ram[i].rows, DS4_ENGRAM_ROW_BYTES};
        server->map[i] = g_ds41_engram_ram[i].map;
#else
        ds4_engram_table table;
        if (!ds4_engram_table_open(&table, e->model_path, t->abs_offset, rows)) {
            for (uint32_t j = 0; j < i; j++)
                if (opened_here[j] && server->table[j].fd >= 0) close(server->table[j].fd);
            return false;
        }
        opened_here[i] = true;
        server->table[i] = (ds4_disk_rows_table){table.fd, table.offset, table.rows, DS4_ENGRAM_ROW_BYTES};
        server->map[i] = NULL;
#endif
    }
    server->count = 2;
    return true;
}

static void ds41_family_tp_unbind(void) {
    g_ds41_engram_remote_emitted[0] = false;
    g_ds41_engram_remote_emitted[1] = false;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    g_ds41_engram_tp_own_mask = 0u;
#endif
}

static bool ds41_family_tp_auto_leader_tables(const ds4_engine *e, bool is_worker) {
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (!e || e->backend != DS4_BACKEND_METAL || e->ssd_streaming) return false;
    if (e->tp.ctx && ds4_tp_world(e->tp.ctx) >= 2u && ds4_tp_world(e->tp.ctx) <= 8u) return false;
    return !is_worker ? g_ds41_engram_tp_own_mask == 3u : g_ds41_engram_tp_own_mask != 3u;
#else
    (void)e; (void)is_worker;
    return false;
#endif
}

static int ds41_engram_tp_owner_for(const uint32_t *masks, uint32_t world, uint32_t requester, uint32_t table) {
    const uint32_t bit = 1u << table;
    uint32_t holders[8], nh = 0u;
    for (uint32_t r = 0; r < world && r < 8u; r++) {
        if (r != requester && (masks[r] & bit) != 0u) holders[nh++] = r;
    }
    if (nh == 0u) return -1;
    return (int)holders[(requester + table) % nh];
}

static void ds41_engram_tp_assign_plan(const uint32_t *infos, uint32_t world, bool forced_ram,
                                       uint32_t rank, uint32_t *preferred_first_out,
                                       uint32_t *max_tables_out) {
    uint32_t cap[8] = {0}, fits[8] = {0}, avail[8] = {0};
    int both_holder = -1;
    for (uint32_t r = 0; r < world && r < 8u; r++) {
        avail[r] = (infos[r] & 0x800u) ? ((infos[r] >> 2) & 3u) : 3u;
        cap[r] = (infos[r] >> 4) & 0x3fu;
        fits[r] = (infos[r] & 3u) & avail[r];
        const uint32_t max_av = ((avail[r] & 1u) ? 1u : 0u) + ((avail[r] & 2u) ? 1u : 0u);
        if (cap[r] > max_av) cap[r] = max_av;
        if (both_holder < 0 && cap[r] >= 2u && (fits[r] & 3u) == 3u) both_holder = (int)r;
    }
    if (both_holder >= 0) {
        uint32_t single_ord = 0u;
        for (uint32_t r = 0; r < rank && r < world; r++)
            if (cap[r] == 1u) single_ord++;
        *preferred_first_out = cap[rank] == 1u
            ? ((fits[rank] & 1u) && !(fits[rank] & 2u) ? 0u
               : (fits[rank] & 2u) && !(fits[rank] & 1u) ? 1u
               : (single_ord & 1u))
            : (rank & 1u);
        *max_tables_out = cap[rank] >= 2u ? 2u : cap[rank];
        return;
    }
    uint32_t eff_cap[8] = {0}, eff_fits[8] = {0};
    uint32_t positive_caps = 0u;
    for (uint32_t r = 0; r < world && r < 8u; r++)
        if (cap[r] > 0u) positive_caps++;
    for (uint32_t r = 0; r < world && r < 8u; r++) {
        eff_cap[r] = cap[r] > 0u ? cap[r] : (forced_ram && avail[r] != 0u && positive_caps < 2u ? 1u : 0u);
        eff_fits[r] = (fits[r] ? fits[r] : (eff_cap[r] ? 3u : 0u)) & avail[r];
        if (eff_fits[r] == 0u) eff_cap[r] = 0u;
    }
    int owner0 = -1, owner1 = -1;
    for (uint32_t r0 = 0; r0 < world && owner0 < 0; r0++) {
        if (!eff_cap[r0] || !(eff_fits[r0] & 1u)) continue;
        for (uint32_t r1 = 0; r1 < world; r1++) {
            if (r1 == r0 || !eff_cap[r1] || !(eff_fits[r1] & 2u)) continue;
            owner0 = (int)r0;
            owner1 = (int)r1;
            break;
        }
    }
    if (owner0 >= 0 && owner1 >= 0) {
        if ((int)rank == owner0) {
            *preferred_first_out = 0u;
            *max_tables_out = 1u;
        } else if ((int)rank == owner1) {
            *preferred_first_out = 1u;
            *max_tables_out = 1u;
        } else if (cap[rank] >= 1u) {
            *preferred_first_out = (fits[rank] & 1u) && !(fits[rank] & 2u) ? 0u
                                 : (fits[rank] & 2u) && !(fits[rank] & 1u) ? 1u
                                 : (rank & 1u);
            *max_tables_out = 1u;
        } else {
            *preferred_first_out = rank & 1u;
            *max_tables_out = 0u;
        }
        return;
    }
    *preferred_first_out = (eff_fits[rank] & 2u) && !(eff_fits[rank] & 1u) ? 1u : 0u;
    *max_tables_out = eff_cap[rank] ? 1u : 0u;
}

static int ds41_family_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                               char *err, size_t errlen) {
    (void)splits; (void)splits_cap;
    if (ds4_tp_world(tp) != 2 && e->backend != DS4_BACKEND_METAL) {
        snprintf(err, errlen, "DeepSeek V4.1 runs tensor parallelism above two machines on Metal only: "
                 "its CUDA paths own the experts and the vocabulary in halves");
        return 0;
    }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    const char *leader_tbl_env = getenv("DS4_TP_TABLES_FROM_LEADER");
    const bool tbl_disabled = leader_tbl_env && strcmp(leader_tbl_env, "0") == 0;
    const bool explicit_tbl = ds4_disk_rows_from_leader_wanted();
    const char *cache_env = getenv("DS4_DISK_TABLE_CACHE");
    const bool forced_ram = cache_env && cache_env[0] &&
        strcmp(cache_env, "0") != 0 && strcmp(cache_env, "touched") != 0;
    const int rank = ds4_tp_rank(tp);
    const uint32_t world = ds4_tp_world(tp);
    const uint32_t my_avail = ds41_engram_file_avail_mask(e);
    uint32_t preferred_first = (my_avail & 2u) && !(my_avail & 1u) ? 1u : ((uint32_t)rank & 1u);
    uint32_t max_tables = ((my_avail & 1u) ? 1u : 0u) + ((my_avail & 2u) ? 1u : 0u);
    if (!tbl_disabled && !explicit_tbl && !e->ssd_streaming && e->backend == DS4_BACKEND_METAL &&
        world >= 2u && world <= 8u) {
        uint32_t my_fits = 0u;
        const uint32_t my_cap = ds41_engram_rank_caps(e, &my_fits);
        uint32_t my_info = 0x800u | ((my_cap & 0x3fu) << 4) | ((my_avail & 3u) << 2) | (my_fits & 3u);
        uint32_t infos[8] = {0u};
        uint32_t agree = 1u;
        if (ds4_tp_agree_min_u32_carry(tp, &agree, &my_info, infos, sizeof(my_info))) {
            ds41_engram_tp_assign_plan(infos, world, forced_ram, (uint32_t)rank,
                                       &preferred_first, &max_tables);
        }
    }
    uint32_t own_mask = 0u;
    if (!(explicit_tbl && rank > 0)) {
        ds41_engram_prepare_model_for(e, preferred_first, max_tables, &own_mask);
    }
    g_ds41_engram_tp_own_mask = own_mask;
    if (!tbl_disabled && !explicit_tbl && !e->ssd_streaming && e->backend == DS4_BACKEND_METAL &&
        world >= 2u && world <= 8u) {
        uint32_t masks[8] = {0u};
        uint32_t agree = 1u;
        if (!ds4_tp_agree_min_u32_carry(tp, &agree, &own_mask, masks, sizeof(own_mask))) {
            snprintf(err, errlen, "the ranks could not agree on V4.1 Engram RAM table ownership");
            return 0;
        }
        uint32_t serve_mask = 0u;
        for (uint32_t q = 0; q < world; q++) {
            if (q == (uint32_t)rank) continue;
            for (uint32_t t_idx = 0; t_idx < 2u; t_idx++) {
                if ((masks[q] & (1u << t_idx)) != 0u) continue;
                if (ds41_engram_tp_owner_for(masks, world, q, t_idx) == rank)
                    serve_mask |= 1u << t_idx;
            }
        }
        uint32_t serve_ok = 1u;
        if (serve_mask != 0u) {
            static ds4_disk_rows_server peer_server;
            peer_server = (ds4_disk_rows_server){0};
            for (uint32_t i = 0; i < 2u; i++) {
                const ds4_tensor *t = model_find_tensor(&e->model, i ? "blk.14.engram_embd.weight"
                                                                     : "blk.1.engram_embd.weight");
                if (!t || !t->dim[1] || t->dim[1] > UINT32_MAX) continue;
                const uint32_t rows = (uint32_t)t->dim[1];
                const uint8_t *rmap = ds41_engram_resident_map(&e->model, i, t->abs_offset, rows);
                peer_server.table[i] = (ds4_disk_rows_table){-1, t->abs_offset, rows, DS4_ENGRAM_ROW_BYTES};
                peer_server.map[i] = (serve_mask & (1u << i)) ? rmap : NULL;
                if ((serve_mask & (1u << i)) && !rmap) serve_ok = 0u;
            }
            peer_server.count = 2u;
            if (serve_ok && !ds4_tp_side_serve(tp, ds4_disk_rows_serve, &peer_server)) serve_ok = 0u;
            if (serve_ok) {
                fprintf(stderr, "ds4: rank %d serves V4.1 Engram table(s) 0x%x from RAM on the side channel\n",
                        rank, serve_mask);
            }
        }
        if (!ds4_tp_agree_min_u32(tp, &serve_ok)) {
            snprintf(err, errlen, "the ranks could not synchronize V4.1 Engram side-channel setup");
            return 0;
        }
        if (serve_ok) {
            int owners[2] = {-1, -1};
            for (uint32_t t_idx = 0; t_idx < 2u; t_idx++) {
                if ((own_mask & (1u << t_idx)) != 0u) continue;
                const int owner = ds41_engram_tp_owner_for(masks, world, (uint32_t)rank, t_idx);
                if (owner < 0) continue;
                owners[t_idx] = owner;
                ds4_disk_rows_client *client = NULL;
                if (t_idx == 1u && owners[0] == owner && e->tp.disk_rows_peers[0]) {
                    client = e->tp.disk_rows_peers[0];
                } else {
                    char side_err[256] = "";
                    const int fd = owner == 0
                        ? ds4_tp_side_connect(tp, side_err, sizeof(side_err))
                        : ds4_tp_side_connect_peer(tp, (uint32_t)owner, side_err, sizeof(side_err));
                    client = fd >= 0 ? ds4_disk_rows_client_open(fd) : NULL;
                    if (!client && fd >= 0) close(fd);
                    if (!client) {
                        fprintf(stderr, "ds4: rank %d could not connect to rank %d for V4.1 Engram table %u (%s); "
                                        "reading locally\n",
                                rank, owner, t_idx, side_err[0] ? side_err : "error");
                    }
                }
                if (client) {
                    e->tp.disk_rows_peers[t_idx] = client;
                    ds4_disk_rows_use_peer_table(t_idx, client, owner == 0 && rank > 0);
                    fprintf(stderr, "ds4: rank %d reads V4.1 Engram table %u from rank %d's RAM on the side channel\n",
                            rank, t_idx, owner);
                }
            }
        }
    }
    for (uint32_t t_idx = 0; t_idx < 2u; t_idx++) {
        if ((my_avail & (1u << t_idx)) == 0u && !ds4_disk_rows_remote_for(t_idx, NULL)) {
            snprintf(err, errlen,
                     "rank %d's model slice omits V4.1 Engram table %u and no peer serves it from RAM",
                     rank, t_idx);
            return 0;
        }
    }
#endif
    return 1;
}
#endif
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_sessions_batch_supported(ds4_decode_item *items, int count,
                                          const ds4_engine *e) {
    if (!items || count < 2 || count > DS41_SESSION_MAX_ROWS || !e) return false;
    const bool cuda = e->backend == DS4_BACKEND_CUDA;
    const bool drafter = !cuda && e->support_kind == DS4_SUPPORT_DFLASH;
    if (e->support_kind != DS4_SUPPORT_NONE && !drafter) return false;
    if (cuda ? !ds4_env_flag("DS4_CUDA_SESSION_BATCH_MOE", true) :
        (e->backend != DS4_BACKEND_METAL || getenv("DS4_METAL_DISABLE_V41_SESSION_BATCH")))
        return false;
    const char *sb = getenv("DS4_METAL_V41_SESSION_BATCH");
    const bool tp_batch_on = !(sb && strcmp(sb, "0") == 0);
    const bool asked = !drafter && sb && sb[0] && strcmp(sb, "0") != 0;
    const bool tp_worker_verify = !cuda && e->tp.active && e->tp.rank > 0 && drafter;
    ds41_gpu_graph *graphs[DS41_SESSION_MAX_ROWS];
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        if (!s || s->engine != e || !s->ds41_graph_ready || !s->checkpoint_valid || s->distributed ||
            (cuda ? !ds41_cuda_row_batch_supported(&s->ds41_graph, &e->weights) : s->ds41_graph.streaming) ||
            s->ds41_graph.imatrix || s->ds41_graph.quality ||
            !s->ds41_graph.valid || s->ds41_graph.image_count ||
            s->ds41_graph.pos != (uint32_t)s->checkpoint.len) return false;
        const ds41_gpu_graph *g0 = &items[0].session->ds41_graph;
        const uint32_t w_cur = s->ds41_graph.tp_world > 1u ? s->ds41_graph.tp_world : 1u;
        const uint32_t w_first = g0->tp_world > 1u ? g0->tp_world : 1u;
        if (w_cur != w_first) return false;
        int span_start = i;
        while (span_start > 0 && items[span_start - 1].session == s) span_start--;
        const uint32_t span_pos = (uint32_t)(i - span_start);
        if (s->ds41_graph.tp_world > 1) {
            if (s->ds41_graph.tp_world > DS4_ROWS_MAX_WORLD ||
                s->ds41_graph.tp_rank != g0->tp_rank ||
                s->ds41_graph.tp_head0 != g0->tp_head0 ||
                s->ds41_graph.tp_heads != g0->tp_heads)
                return false;
            if (count > DS4_TP_BATCH_MAX_ROWS) return false;
            if (cuda) {
                if (count < 5) return false;
                for (int k = 0; k < i; k++)
                    if (items[k].session == s) return false;
            } else {
                if (!tp_batch_on || getenv("DS4_METAL_V41_SESSION_TURNS")) return false;
                if (drafter && (!ds41_tp_session_rows_on() || getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS")))
                    return false;
                if (span_pos > 0u && !asked) {
                    if (!tp_worker_verify || !s->ds41_graph.dspark ||
                        span_pos >= DS41_DSPARK_VERIFY_MAX ||
                        s->ds41_graph.pos + span_pos >= s->ds41_graph.ctx)
                        return false;
                }
                for (int k = 0; !asked && k < span_start; k++)
                    if (items[k].session == s) return false;
            }
        } else if (!cuda) {
            if (getenv("DS4_METAL_V41_SESSION_TURNS")) return false;
            if (!asked && getenv("DS4_METAL_DISABLE_V41_SESSION_ROWS")) return false;
            for (int k = 0; !asked && k < i; k++)
                if (items[k].session == s) return false;
        }
        graphs[i] = &s->ds41_graph;
        if (!graphs[i]->steer.dirs != !graphs[0]->steer.dirs ||
            graphs[i]->steer.attn_scale != graphs[0]->steer.attn_scale ||
            graphs[i]->steer.ffn_scale != graphs[0]->steer.ffn_scale) return false;
    }
    return ds41_batch_workspace(graphs, count) != NULL;
}

#if defined(__APPLE__)
enum { DS41_WIDE_MEMBERS = 2 * DS4_TP_BATCH_MAX_ROWS };

typedef struct {
    ds41_window_ctx ctx;
    ds4_spec_greedy_round round;
    int32_t argmax[DS41_DSPARK_VERIFY_MAX];
    uint32_t done;
    uint64_t shared_rows;
    double target_s;
} ds41_wide_member;

typedef struct {
    ds41_wide_member *member;
    uint32_t rows;
} ds41_wide_span;

#ifdef DS4_TEST_HOOKS
static uint64_t g_ds41_wide_native_groups, g_ds41_wide_native_proposals, g_ds41_wide_native_kept;
#endif

static bool ds41_wide_group(const ds41_wide_span *spans, uint32_t count, uint32_t rows,
                            ds4_gpu_tensor *logits, ds4_gpu_tensor *argmax, char *err, size_t errlen) {
    ds4_engine *e = spans[0].member->ctx.s->engine;
    const bool tp_mirror = e->tp.active && e->tp.rank == 0;
    ds41_gpu_graph *graphs[DS4_TP_BATCH_MAX_ROWS];
    int tokens[DS4_TP_BATCH_MAX_ROWS];
    ds4_tp_batch_item wire[DS4_TP_BATCH_MAX_ROWS];
    uint32_t row = 0;
    for (uint32_t i = 0; i < count; i++) {
        ds41_wide_member *m = spans[i].member;
        ds41_gpu_graph *g = &m->ctx.s->ds41_graph;
        for (uint32_t j = 0; j < spans[i].rows; j++) {
            const int tok = m->round.tokens[m->done + j];
            graphs[row] = g;
            tokens[row] = tok;
            wire[row] = (ds4_tp_batch_item){ .session_id = m->ctx.s->tp_session_id, .token = (int32_t)tok };
            row++;
        }
    }
    if (tp_mirror && !ds4_tp_send_eval_batch(e->tp.ctx, wire, rows)) {
        if (err && errlen) snprintf(err, errlen, "tp: V4.1 spec_wide worker batch send failed");
        return false;
    }
#if defined(__APPLE__)
    const uint32_t tp_exec = tp_mirror ? ds4_tp_batch_rows_descriptor(NULL, (int)rows, e) : 0u;
    const bool session_batch_mode = tp_mirror &&
        !ds4_tp_batch_coherent_gates_wanted(NULL, (int)rows, e, NULL, tp_exec);
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(1);
#endif
    bool ok = (!tp_mirror || ds4_gpu_wait_committed() != 0) && ds4_gpu_begin_commands() != 0;
    for (uint32_t i = 0; ok && i < count; i++) {
        ds41_wide_member *m = spans[i].member;
        ds41_gpu_graph *g = &m->ctx.s->ds41_graph;
        if (!m->done && m->round.rows > 1u) ok = ds41_window_saves(g, m->round.pos);
    }
    ok = ok && ds41_graph_step_batch_impl(graphs, tokens, (int)rows, 0u, false, true, logits, NULL,
                                          &e->model, &e->weights) &&
        ds4_gpu_rows_argmax_tensor(argmax, logits, DS4_N_VOCAB, rows);
    const uint64_t v = (uint64_t)DS4_N_VOCAB * sizeof(float);
    row = 0;
    for (uint32_t i = 0; ok && i < count; i++) {
        const ds41_wide_member *m = spans[i].member;
        const ds41_gpu_graph *g = &m->ctx.s->ds41_graph;
        ds4_gpu_tensor *out = m->round.rows == 1u ? g->logits : g->dspark->verify_logits;
        ok = ds4_gpu_tensor_copy(out, m->done * v, logits, row * v, spans[i].rows * v) != 0;
        row += spans[i].rows;
    }
    if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = false;
#if defined(__APPLE__)
    if (session_batch_mode) ds4_gpu_tp_set_session_batch_mode(0);
#endif
    if (e->tp.active && ds4_gpu_tp_failed()) {
        ds4_tp_mark_failed(e->tp.ctx);
        if (ok && err && errlen) snprintf(err, errlen, "tp: V4.1 spec_wide gate transport failed");
        ok = false;
    }
    if (ok && !ds41_engram_gpu_bad_ok(ds41_batch_workspace(graphs, (int)rows))) {
        for (uint32_t i = 0; i < count; i++) spans[i].member->ctx.s->ds41_graph.valid = false;
        ok = false;
    }
    int32_t winners[DS4_TP_BATCH_MAX_ROWS];
    ok = ok && ds4_gpu_tensor_read(argmax, 0, winners, sizeof(*winners) * rows) != 0;
    row = 0;
    for (uint32_t i = 0; ok && i < count; i++) {
        ds41_wide_member *m = spans[i].member;
        ds4_session *s = m->ctx.s;
        memcpy(m->argmax + m->done, winners + row, sizeof(*winners) * spans[i].rows);
        if (m->round.rows == 1u) ok = ds4_gpu_tensor_read(s->ds41_graph.logits, 0, s->logits, v) != 0;
        row += spans[i].rows;
    }
    if (ok && tp_mirror)
        ok = ds4_tp_leader_wait_command_ack(e->tp.ctx, 0, "V4.1 spec_wide verify", err, errlen);
    return ok;
}

static int ds41_spec_wide_min_members(void) {
    const char *v = getenv("DS4_V41_SPEC_WIDE_SMALL");
    return (v && strcmp(v, "0") == 0) ? DS4_TP_BATCH_MAX_ROWS + 1 : 2;
}

static bool ds41_spec_wide_admit_ex(ds4_decode_item *items, int count, const ds4_engine *e,
                                    ds4_gpu_tensor **logits_base_out, uint32_t *group_limit_out) {
    enum { R = DS4_TP_BATCH_MAX_ROWS };
    if (logits_base_out) *logits_base_out = NULL;
    if (group_limit_out) *group_limit_out = 0u;
    const char *wide_env = getenv("DS4_V41_SPEC_WIDE");
    if (wide_env && strcmp(wide_env, "0") == 0) return false;
    const bool tp_leader = e && e->tp.active;
    if (tp_leader && (e->tp.rank != 0 || !ds41_tp_verifier(e) || !e->tp.ctx ||
                      !g_tp_block_ctx || ds4_tp_failed(e->tp.ctx)))
        return false;
    const int min_count = ds41_spec_wide_min_members();
    const int drafts = tp_leader ? ds41_tp_draft_tokens(e) : ds41_alone_draft_tokens(e);
    const bool batch_ok = count >= min_count && count <= DS41_WIDE_MEMBERS &&
        (count <= R ? ds41_sessions_batch_supported(items, count, e)
                    : (ds41_sessions_batch_supported(items, (count + 1) / 2, e) &&
                       ds41_sessions_batch_supported(items + (count + 1) / 2, count / 2, e)));
    if (!batch_ok || drafts < 2 || drafts >= (int)DS41_DSPARK_VERIFY_MAX ||
        getenv("DS4_METAL_DISABLE_V41_BATCH_HEAD") || getenv("DS4_METAL_V41_TRACE") ||
        metal_graph_debug_hash_mode() || metal_graph_debug_any())
        return false;
    const uint32_t block_rows = (uint32_t)drafts + 1u;
    const uint32_t min_group = tp_leader ? block_rows + 2u : block_rows;
    if (min_group > R) return false;
    const uint64_t row_logits_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
    const uint64_t min_logits_bytes = (uint64_t)min_group * row_logits_bytes;
    ds4_gpu_tensor *logits_base = NULL;
    uint64_t best_logits_bytes = 0u;
    uint32_t cap_limit = R;
    const ds41_gpu_graph *g0 = items[0].session ? &items[0].session->ds41_graph : NULL;
    const uint32_t tp_world0 = g0 ? g0->tp_world : 0u;
    if (tp_leader && (tp_world0 < 2u || tp_world0 > DS4_ROWS_MAX_WORLD)) return false;
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        for (int j = 0; j < i; j++)
            if (items[j].session == s) return false;
        ds41_gpu_graph *g = &s->ds41_graph;
        const ds41_dspark_state *ds = g->dspark;
        const uint32_t win_drafts = g->dfly ? g->dfly->block - 1u : 0u;
        if (s->spec_held.cb && !ds41_held_wanted(s)) ds4_spec_held_drop(&s->spec_held);
        if (!ds || win_drafts != (uint32_t)drafts || ds->verifying || g->prefill_cap < min_group ||
            g->pos >= g->ctx || g->tp_head_unread || g->tp_logits_half ||
            g->layer_start || g->layer_end + 1u != DS4_N_LAYER || g->steer.dirs ||
            s->spec_sampling || s->spec_next_held || s->spec_held.cb || ds41_held_wanted(s))
            return false;
        if (tp_leader) {
            if (g->tp_world != tp_world0 || g->tp_rank != 0u ||
                g->tp_head0 != g0->tp_head0 || g->tp_heads != g0->tp_heads ||
                s->tp_session_id == 0 || s->tp_workers_behind || s->tp_alone_whole ||
                !g->tp_batch_out || !g->tp_batch_in)
                return false;
        } else if (g->tp_world > 1u) {
            return false;
        }
        if (g->prefill_cap < cap_limit) cap_limit = g->prefill_cap;
        ds4_gpu_tensor *cand = ds41_batch_logits_storage(g, min_logits_bytes);
        if (cand) {
            const uint64_t cb = ds4_gpu_tensor_bytes(cand);
            if (!logits_base || cb > best_logits_bytes) {
                logits_base = cand;
                best_logits_bytes = cb;
            }
        }
    }
    const ds41_dspark_state *ds0 = items[0].session->ds41_graph.dspark;
    if (!logits_base || !ds0) return false;
    const uint64_t max_logit_rows = best_logits_bytes / row_logits_bytes;
    if (max_logit_rows < cap_limit) cap_limit = (uint32_t)max_logit_rows;
    if (ds0->verify_argmax) {
        const uint64_t max_argmax_rows = ds4_gpu_tensor_bytes(ds0->verify_argmax) / sizeof(int32_t);
        if (max_argmax_rows < cap_limit) cap_limit = (uint32_t)max_argmax_rows;
    }
    if (e->dspark_exact_sampling && cap_limit > 16u) cap_limit = 16u;
    if (cap_limit < min_group || (tp_leader && !ds4_tp_rows_take_flag_gate(cap_limit))) return false;
    if (logits_base_out) *logits_base_out = logits_base;
    if (group_limit_out) *group_limit_out = cap_limit;
    return true;
}

static DS4_MAYBE_UNUSED bool ds41_spec_wide_admit(ds4_decode_item *items, int count, const ds4_engine *e,
                                                  ds4_gpu_tensor **logits_base_out) {
    return ds41_spec_wide_admit_ex(items, count, e, logits_base_out, NULL);
}

static uint32_t ds41_wide_pack_group_ex(ds41_wide_member *members, int first, int count, uint32_t remaining,
                                        uint32_t group_limit, bool whole_members, ds41_wide_span *spans,
                                        uint32_t *n_out, uint32_t *proposals_out) {
    const uint32_t R = group_limit;
    const uint32_t limit = remaining == R + 1u ? R - 1u : R;
    uint32_t rows = 0, n = 0, proposals = 0;
    for (int i = first; i < count && rows < limit; i++) {
        ds41_wide_member *m = &members[i];
        uint32_t take = m->round.rows - m->done;
        if (!take) continue;
        if (whole_members) {
            if (rows > 0u && rows + take > limit) break;
            if (remaining > limit && remaining - (rows + take) == 1u && rows >= 2u) break;
            if (remaining > limit && rows > n && take > 1u) {
                const uint32_t rem_after = remaining - (rows + take);
                uint32_t rem_multi = 0u;
                for (int k = i + 1; k < count; k++) {
                    if (members[k].round.rows - members[k].done > 1u) rem_multi++;
                }
                const uint32_t min_rem_groups = (rem_after + R - 1u) / R;
                if (rem_after > 0u && rem_multi < min_rem_groups) break;
            }
        } else {
            uint32_t room = limit - rows;
            if (!rows && i + 1 < count) {
                const uint32_t next = members[i + 1].round.rows - members[i + 1].done;
                room -= next < R / 2u ? next : R / 2u;
            }
            if (take > room) take = room;
        }
        spans[n++] = (ds41_wide_span){m, take};
        rows += take;
        if (m->round.rows > 1u) proposals += take - (m->done == 0u);
    }
    *n_out = n;
    if (proposals_out) *proposals_out = proposals;
    return rows;
}

static DS4_MAYBE_UNUSED uint32_t ds41_wide_pack_group(ds41_wide_member *members, int first, int count,
                                                      uint32_t remaining, ds41_wide_span *spans,
                                                      uint32_t *n_out, uint32_t *proposals_out) {
    return ds41_wide_pack_group_ex(members, first, count, remaining, DS4_TP_BATCH_MAX_ROWS, false,
                                   spans, n_out, proposals_out);
}

static int ds41_family_batch_spec_wide(ds4_decode_item *items, const ds4_decode_mask *masks, int count,
                                       ds4_engine *e, int *accepted, int stride, int *n_accepted,
                                       char *err, size_t errlen) {
    enum { R = DS4_TP_BATCH_MAX_ROWS };
    ds4_gpu_tensor *logits_base = NULL;
    uint32_t group_limit = 0u;
    if (!ds41_spec_wide_admit_ex(items, count, e, &logits_base, &group_limit)) return DS4_BATCH_ROWS_REFUSED;
    const uint64_t logits_bytes = (uint64_t)group_limit * DS4_N_VOCAB * sizeof(float);
    ds4_gpu_tensor *logits = ds4_gpu_tensor_view(logits_base, 0, logits_bytes);
    if (!logits) return DS4_BATCH_ROWS_REFUSED;
    ds4_gpu_tensor *argmax = items[0].session->ds41_graph.dspark->verify_argmax;
    if (!argmax || ds4_gpu_tensor_bytes(argmax) < (uint64_t)group_limit * sizeof(int32_t)) {
        ds4_gpu_tensor_free(logits);
        return DS4_BATCH_ROWS_REFUSED;
    }
    const bool tp_mirror = e->tp.active && e->tp.rank == 0;
    const ds4_spec_window_ops ops = ds41_alone_window_ops(items[0].session);
    ds41_wide_member members[DS41_WIDE_MEMBERS] = {0};
    ds4_spec_window saved_win[DS41_WIDE_MEMBERS];
    uint32_t native_groups = 0, native_proposals = 0, remaining = 0, n_multi = 0;
    const uint32_t fair_rows = e->dspark_exact_sampling
        ? (tp_mirror ? group_limit : UINT32_MAX)
        : ((uint32_t)count > 0u && group_limit >= 2u * (uint32_t)count
           ? group_limit / (uint32_t)count : 2u);
    for (int i = 0; i < count; i++) {
        ds41_wide_member *m = &members[i];
        ds4_session *s = items[i].session;
        ds41_gpu_graph *g = &s->ds41_graph;
        saved_win[i] = s->spec_window;
        m->ctx.s = s;
        const uint32_t win_rows = g->dfly->block < fair_rows ? g->dfly->block : fair_rows;
        ds4_spec_greedy_prepare(s, &ops, &m->ctx, items[i].token, g->pos, g->ctx, win_rows,
                                stride, &m->round);
        remaining += m->round.rows;
        if (m->round.rows > 1u) n_multi++;
    }
    if (tp_mirror && (remaining <= (uint32_t)count ||
                      n_multi < (remaining + group_limit - 1u) / group_limit)) {
        for (int i = 0; i < count; i++) items[i].session->spec_window = saved_win[i];
        ds4_gpu_tensor_free(logits);
        return DS4_BATCH_ROWS_REFUSED;
    }
    const bool prev_wide_exact = g_ds41_wide_exact_sampling;
    g_ds41_wide_exact_sampling = e->dspark_exact_sampling;
    bool ok = true;
    for (int i = 0; ok && i < count; i++) {
        ds41_wide_member *m = &members[i];
        ds41_gpu_graph *g = &items[i].session->ds41_graph;
        if (m->round.rows > 1u) {
            ok = ds41_window_begin(&m->ctx, m->round.pos, m->round.rows);
            memcpy(g->dspark->verify_tokens, m->round.tokens, m->round.rows * sizeof(int));
        }
    }
    for (int first = 0; ok && first < count;) {
        ds41_wide_span spans[R];
        uint32_t n = 0, proposals = 0;
        const uint32_t rows = ds41_wide_pack_group_ex(members, first, count, remaining, group_limit,
                                                      tp_mirror, spans, &n, &proposals);
        if (n == 0u || rows < 2u || rows > group_limit || (tp_mirror && rows <= n)) {
            ok = false;
            break;
        }
        const double started = now_sec();
        ok = ds41_wide_group(spans, n, rows, logits, argmax, err, errlen);
        const double elapsed = now_sec() - started;
        remaining -= rows;
        if (ok && n > 1u) {
            native_groups++;
            native_proposals += proposals;
#ifdef DS4_TEST_HOOKS
            g_ds41_wide_native_groups++;
#endif
        }
        for (uint32_t i = 0; ok && i < n; i++) {
            ds41_wide_member *m = spans[i].member;
            if (n > 1u) m->shared_rows |= ((UINT64_C(1) << spans[i].rows) - 1u) << m->done;
            m->done += spans[i].rows;
            m->round.forwards++;
            m->target_s += elapsed;
        }
        while (ok && first < count && members[first].done == members[first].round.rows) first++;
    }
    g_ds41_wide_exact_sampling = prev_wide_exact;
    ds4_gpu_tensor_free(logits);
    uint32_t kept = 0, native_kept = 0;
    for (int i = 0; ok && i < count; i++) {
        ds41_wide_member *m = &members[i];
        ds4_session *s = m->ctx.s;
        if (m->round.rows == 1u) {
            token_vec_push(&s->checkpoint, m->round.tokens[0]);
            s->checkpoint_valid = true;
            s->mtp_draft_valid = false;
            s->logits_behind = false;
            ds4_session_discard_deferred_logits(s);
        }
        int *out = accepted + (size_t)i * (size_t)stride;
        m->round.started = now_sec() - m->target_s;
        const int got = ds4_spec_greedy_finish(s, &ops, &m->ctx, &m->round, m->argmax,
                                               masks ? &masks[i] : NULL, out, err, errlen);
        ok = ds41_dfly_flush_keep(&s->ds41_graph) && got > 0;
        if (ok && tp_mirror && s->checkpoint.len < (int)(m->round.pos + m->round.rows)) {
            if (!ds4_tp_send_rewind(e->tp.ctx, s->tp_session_id, s->checkpoint.len)) {
                s->checkpoint_valid = false;
                if (err && errlen && !err[0]) snprintf(err, errlen, "tp: V4.1 spec_wide worker rewind send failed");
                ok = false;
            }
        }
        if (ok) {
            n_accepted[i] = got;
            kept += (uint32_t)(got - 1);
            native_kept += (uint32_t)__builtin_popcountll(m->shared_rows & ((UINT64_C(1) << got) - 2u));
            for (int j = got; j < stride; j++) out[j] = -1;
        }
    }
    if (!ok) {
        for (int i = 0; i < count; i++) (void)ds41_dfly_flush_keep(&items[i].session->ds41_graph);
        (void)ds4_gpu_synchronize();
        for (int i = 0; i < count; i++) {
            ds41_dspark_state *ds = items[i].session->ds41_graph.dspark;
            ds->verifying = false;
            ds->save_rows = 0;
        }
        if (err && errlen && !err[0]) snprintf(err, errlen, "V4.1 DSpark packed verify failed");
        return 1;
    }
#ifdef DS4_TEST_HOOKS
    g_ds41_wide_native_proposals += native_proposals;
    g_ds41_wide_native_kept += native_kept;
#endif
    if (getenv("DS4_METAL_SESSION_BATCH_LOG"))
        fprintf(stderr, "ds4: V4.1 DSpark packed verify members=%d native_groups=%u native_proposals=%u "
                        "kept=%u native_kept=%u\n", count, native_groups, native_proposals, kept, native_kept);
    return 0;
}
#endif

static bool ds41_family_batch_support_ok(const ds4_engine *e) {
    return e->backend == DS4_BACKEND_METAL && e->support_kind == DS4_SUPPORT_DFLASH;
}

static bool ds41_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths) {
    paths->native_rows = true;
    paths->skip_dspark_capture_note = true;
    ds41_gpu_graph *graphs[DS41_SESSION_MAX_ROWS];
    int tokens[DS41_SESSION_MAX_ROWS];
    for (uint32_t i = 0; i < prefill_rows; i++) {
        graphs[i] = &prefill->ds41_graph;
        tokens[i] = prefill_prompt->v[prefill->checkpoint.len + i];
    }
    bool packed_spans = false;
    for (int i = 0; i < count; i++) {
        graphs[prefill_rows + i] = &items[i].session->ds41_graph;
        tokens[prefill_rows + i] = items[i].token;
        if (i > 0 && items[i].session == items[i - 1].session) packed_spans = true;
    }
    bool prep_ok = true;
#if defined(__APPLE__)
    for (int i = 0; i < count; i++) {
        ds4_session *si = items[i].session;
        if (si->spec_held.cb) ds4_spec_held_drop(&si->spec_held);
        if (!ds41_dfly_flush_keep(&si->ds41_graph)) prep_ok = false;
        ds41_dspark_state *ds = si->ds41_graph.dspark;
        if (ds) {
            ds->verifying = false;
            ds->save_rows = 0;
            ds->stage_rows = 0;
        }
    }
    if (packed_spans) {
        if (prefill_rows != 0u || !e->tp.active || e->tp.rank == 0) return false;
        for (int i = 0; prep_ok && i < count;) {
            ds4_session *s = items[i].session;
            int j = i + 1;
            while (j < count && items[j].session == s) j++;
            const uint32_t span_rows = (uint32_t)(j - i);
            if (span_rows > 1u) {
                ds41_window_ctx c = { .s = s };
                ds41_gpu_graph *g = &s->ds41_graph;
                prep_ok = g->dspark && span_rows <= DS41_DSPARK_VERIFY_MAX &&
                    ds41_window_begin(&c, g->pos, span_rows);
                if (prep_ok) {
                    for (uint32_t r = 0; r < span_rows; r++)
                        g->dspark->verify_tokens[r] = items[i + (int)r].token;
                    prep_ok = ds41_window_saves(g, g->pos);
                    g->dspark->stage_rows = span_rows;
                }
            }
            i = j;
        }
    }
#else
    if (packed_spans) return false;
#endif
    bool want_argmax = false, argmax_done = false;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    want_argmax = !packed_spans && prefill_rows == 0u && ds4_batch_gpu_argmax_wanted(items, count, e);
#endif
    const bool prev_wide_exact = g_ds41_wide_exact_sampling;
    if (packed_spans) g_ds41_wide_exact_sampling = e->dspark_exact_sampling;
    const bool ok = prep_ok &&
        ds41_graph_step_batch_impl_ex(graphs, tokens, count + (int)prefill_rows,
                                      prefill_rows, false, packed_spans, NULL, NULL,
                                      &e->model, &e->weights, want_argmax, &argmax_done);
    g_ds41_wide_exact_sampling = prev_wide_exact;
#if defined(__APPLE__)
    if (packed_spans) {
        for (int i = 0; i < count; i++) {
            ds41_dspark_state *ds = items[i].session->ds41_graph.dspark;
            if (!ds) continue;
            ds->verifying = false;
            ds->save_rows = 0;
            if (!ok) ds->stage_rows = 0;
        }
    }
#endif
    if (ok) {
        const bool have_head = graphs[0]->layer_end + 1u == DS4_N_LAYER && !graphs[0]->tp_head_unread;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
        if (have_head && argmax_done) {
            paths->decode_gpu_argmax = true;
            paths->decode_logits = DS4_BATCH_LOGITS_FAMILY;
        } else
#endif
        {
            paths->decode_logits = have_head ? DS4_BATCH_LOGITS_HOST : DS4_BATCH_LOGITS_MISSING;
            if (prefill_rows) paths->prefill_logits = paths->decode_logits;
        }
    }
    return ok;
}

static bool ds41_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_batch_paths *paths) {
    (void)e;
    ds41_gpu_graph *graphs[DS41_SESSION_MAX_ROWS];
    int ng = 0;
    if (prefill && ng < DS41_SESSION_MAX_ROWS) graphs[ng++] = &prefill->ds41_graph;
    for (int i = 0; i < count && ng < DS41_SESSION_MAX_ROWS; i++) graphs[ng++] = &items[i].session->ds41_graph;
    ds41_gpu_graph *ws = ds41_batch_workspace(graphs, ng);
    bool ok = ds41_engram_gpu_bad_ok(ws);
    if (!ok) {
        if (prefill) prefill->ds41_graph.valid = false;
        for (int i = 0; i < count; i++) items[i].session->ds41_graph.valid = false;
        return false;
    }
    if (paths && paths->decode_logits == DS4_BATCH_LOGITS_MISSING) return true;
#ifdef DS4_HAS_BATCH_GPU_ARGMAX
    if (paths && paths->decode_gpu_argmax) {
        int32_t ids[DS41_SESSION_MAX_ROWS];
        const uint64_t row_bytes = (uint64_t)DS4_N_VOCAB * sizeof(float);
        ds4_gpu_tensor *logits_store = ds41_batch_logits_storage(ws, (uint64_t)count * row_bytes);
        if (!ws || !ws->prefill_tokens || !logits_store || count < 1 || count > DS41_SESSION_MAX_ROWS ||
            !ds4_gpu_tensor_read(ws->prefill_tokens, 0, ids, (uint64_t)count * sizeof(int32_t)))
            return false;
        for (int i = 0; i < count; i++) {
            ds4_session *s = items[i].session;
            if (ds4_session_publish_batch_argmax(s, (int)ids[i])) continue;
            if (!s->logits || !ds4_gpu_tensor_read(logits_store, (uint64_t)i * row_bytes, s->logits, row_bytes))
                return false;
            ds4_session_publish_batch_host_logits(s);
        }
        return true;
    }
#endif
    if (ok && prefill)
        ok = ds4_gpu_tensor_read(prefill->ds41_graph.logits, 0, prefill->logits,
                                  (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
    for (int i = 0; ok && i < count; i++) {
        ds4_session *s = items[i].session;
        ok = ds4_gpu_tensor_read(s->ds41_graph.logits,
                                 0,
                                 s->logits,
                                 (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
    }
    return ok;
}
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
#else
static bool ds41_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths) {
    (void)items; (void)count; (void)e; (void)prefill; (void)prefill_prompt;
    (void)prefill_rows;
    paths->native_rows = true;
    paths->skip_dspark_capture_note = true;
    return false;
}
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static bool ds41_mixed_batch_supported(ds4_decode_item *items, int count,
                                       ds4_session *prefill, const ds4_tokens *prompt) {
    const int rows = prompt->len - prefill->checkpoint.len;
    if (count < 1 || rows < 1 || count >= DS41_SESSION_MAX_ROWS ||
        rows > DS41_SESSION_MAX_ROWS - count || ds4_session_cancelled(prefill)) return false;
    ds4_decode_item combined[DS41_SESSION_MAX_ROWS];
    for (int i = 0; i < rows; i++)
        combined[i] = (ds4_decode_item){prefill, prompt->v[prefill->checkpoint.len + i]};
    for (int i = 0; i < count; i++) {
        if (ds4_session_cancelled(items[i].session)) return false;
        combined[rows + i] = items[i];
    }
    if (prefill->engine->backend == DS4_BACKEND_CUDA)
        return ds4_env_flag("DS4_CUDA_MIXED_PREFILL_DECODE", true) &&
            ds41_sessions_batch_supported(combined, rows + count, prefill->engine);
    return ds4_sessions_eval_batch_metal_supported(combined, rows + count, prefill->engine);
}
#endif
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
static int ds41_family_batch_mixed(ds4_decode_item *items, int count, ds4_session *prefill,
                                   const ds4_tokens *prefill_prompt, char *err, size_t errlen) {
    if (ds41_mixed_batch_supported(items, count, prefill, prefill_prompt))
        return ds4_sessions_eval_batch_native(items, count, prefill->engine,
                                              prefill, prefill_prompt, err, errlen);
    return -2;
}
#endif
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_DEEPSEEK41_GPU)
static bool ds41_family_checkpoint_current(const ds4_session *s) {
    return s->ds41_graph_ready && s->ds41_graph.valid &&
           s->ds41_graph.pos == (uint32_t)s->checkpoint.len;
}

#if defined(__APPLE__)
static bool ds41_family_drafts_rewind_in_place(const ds4_session *s) {
    (void)s;
    return false;
}

static bool ds41_family_rewind_state(ds4_session *s, int pos) {
    if (!s || !s->ds41_graph_ready || pos <= 0) return false;
    ds4_spec_held_drop(&s->spec_held);
    ds41_gpu_graph *g = &s->ds41_graph;
    ds41_dspark_state *ds = g->dspark;
    if (!ds || !g->valid || ds->stage_rows <= 1u || ds->verify_pos + ds->stage_rows != g->pos)
        return false;
    if ((uint32_t)pos <= ds->verify_pos || (uint32_t)pos >= g->pos) return false;
    const uint32_t ran = ds->stage_rows;
    const uint32_t kept = (uint32_t)pos - ds->verify_pos;
    ds->stage_rows = 0;
    return ds41_verify_keep(s, ds->verify_pos, kept, ran, false) && g->pos == (uint32_t)pos;
}
#endif
#endif
static void ds41_unmap_engram(ds4_model *m) {
    ds4_str encoding = {0};
    if (!model_get_string(m, "deepseek41.engram.encoding", &encoding) ||
        !ds4_streq(encoding, "e4m3_e8m0_32_row264"))
        ds4_die("unsupported V4.1 Engram row encoding");
    const ds4_tensor *tables[2] = {NULL, NULL};
    uint64_t resident_end = m->tensor_data_pos;
    m->max_tensor_bytes = 0;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        int index = ds4_streq(t->name, "blk.1.engram_embd.weight") ? 0 :
                    ds4_streq(t->name, "blk.14.engram_embd.weight") ? 1 : -1;
        if (index >= 0) {
            if (tables[index] || t->ndim != 2 || t->type != 24 ||
                t->dim[0] != 264 || !t->dim[1] || t->dim[1] > UINT32_MAX)
                ds4_die("invalid or duplicate V4.1 Engram tensor");
            tables[index] = t;
        } else {
            if (!t->bytes) ds4_die("unsupported V4.1 resident tensor type");
            if (t->abs_offset + t->bytes > resident_end)
                resident_end = t->abs_offset + t->bytes;
            if (t->bytes > m->max_tensor_bytes) m->max_tensor_bytes = t->bytes;
        }
    }
    if (!tables[0] || !tables[1]) ds4_die("V4.1 GGUF is missing Engram tables");
    const uint64_t start = tables[0]->abs_offset;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || resident_end > start ||
        tables[1]->abs_offset < start + tables[0]->bytes)
        ds4_die("V4.1 Engram tables must follow the main weights");
    const uint64_t unmap_from = (start + (uint64_t)page - 1) / (uint64_t)page * (uint64_t)page;
    if (unmap_from < m->size &&
        munmap((void *)(m->map + unmap_from), (size_t)(m->size - unmap_from)) != 0)
        ds4_die_errno("cannot unmap disk-only region", "Engram");
    m->size = start;
    ds4_disk_table_note_resident(start);
}

const ds4_family_ops ds4_family_deepseek41 = {
    .name = "DeepSeek V4.1",
    .load.validate_config = config_validate_deepseek41_model,
    .load.unmap_engram = ds41_unmap_engram,
#if defined(DS4_HAS_DEEPSEEK41_GPU) && !defined(DS4_NO_GPU)
    .decode = ds41_family_decode,
    .prefill = ds41_family_prefill,
    .session.prefill_frontier = ds41_family_prefill_frontier,
    .tp.alone_pass_rows = ds41_family_tp_alone_pass_rows,
    .session.cold_store_len = ds41_family_cold_store_len,
    .release = ds41_family_release,
#else
    .decode = DS4_FAMILY_DECODE(v4_family_decode),
    .prefill = DS4_FAMILY_PREFILL(v4_family_prefill),
    .release = DS4_FAMILY_RELEASE(v4_family_release),
#endif
#if defined(DS4_HAS_DEEPSEEK41_GPU) && !defined(DS4_NO_GPU) && defined(__APPLE__)
    .verify = ds41_family_verify,
    .session.draft_counts = ds4_spec_window_draft_counts,
    .spec.draft_tokens = ds41_family_draft_tokens,
    .spec.argmax_cycle = ds41_family_argmax_cycle,
    .spec.prefill_draft_tail = ds41_prefill_draft_tail,
    .stage.spec_ready = ds41_stage_spec_ready,
    .stage.spec_drafts = ds41_stage_spec_drafts,
    .stage.spec_commit = ds41_stage_spec_commit,
    .stage.spec_draft = ds41_stage_spec_draft,
#else
    .verify = DS4_FAMILY_VERIFY(v4_family_verify),
#endif
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .tp.bind = ds41_family_tp_bind,
    .tp.unbind = ds41_family_tp_unbind,
    .tp.worker_verify = ds41_family_worker_verify,
    .tp.worker_head_unread = true,
    .tp.disk_tables = ds41_family_disk_tables,
    .tp.auto_leader_tables = ds41_family_tp_auto_leader_tables,
    .tp.decode_follow_experts = true,
    .tp.decode_follow_heads = true,
    .tp.decode_heads_moved = ds41_family_tp_decode_heads_moved,
    .tp.leader_alone = ds41_family_tp_leader_alone,
    .tp.leader_alone_refused = ds41_tp_leader_alone_refused,
    .tp.lockstep_min_rows = ds41_family_tp_lockstep_min_rows,
#endif
    .tp.attention_cut = ds41_family_tp_attention_cut,
    .tp.coherent_gates = true,
    .tp.cuda = true,
    .tp.prefill_dense_shares_note = "; V4.1's query heads, the KV every rank's whole",
    .tp.prefill_rows_switch = "DS4_V41_TP_ROWS",
    .tp.prefill_rows_default = true,
    .load.check = ds41_family_check,
    .load.vision_supported = ds4_family_takes_vision,
#ifndef DS4_NO_GPU
    .load.vision_bind = ds41_family_vision_bind,
#endif
    .load.check_weights = ds41_family_check_weights,
    .load.prepare = ds41_family_prepare,
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .load.narrow_each = ds41_family_narrow_each,
    .load.gpu_admit = ds41_family_gpu_admit,
#endif
    .load.warm_after_admit = true,
    .load.ssd_static_decode_spans = true,
    .weights.bind_output = weights_bind_norm_output,
    .weights.output_head = weights_norm_output_head,
    .weights.partial_output_head = weights_norm_partial_output_head,
    .weights.bind_layer = weights_bind_deepseek4_layer,
    .weights.layer_has_required = weights_deepseek4_layer_has_required,
    .weights.validate_layout = weights_validate_deepseek4_layout,
    .weights.compress_ratios = true,
    .chat.tokenize = bpe_tokenize_text_deepseek4,
    .chat.markers = vocab_deepseek4_markers,
    .chat.encode_prompt = deepseek4_encode_chat_prompt,
    .chat.append_message = deepseek4_chat_append_message,
    .chat.append_assistant_prefix = deepseek4_chat_assistant_prefix,
    .chat.think_prefix = ds41_chat_think_prefix,
    .chat.fullwidth_system = true,
    .chat.think_levels = true,
    .chat.think_max_any_context = true,
    .chat.joyai_split_arm = true,
#if defined(DS4_HAS_DEEPSEEK41_GPU)
    .memory.graph_context = ds41_family_graph_context,
    .memory.slice_context = ds41_family_slice_context,
    .memory.session_context = ds41_family_session_context,
    .memory.shares_workspace = ds41_engine_shares_workspace,
    .memory.streamed_workspace = ds41_streamed_workspace,
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    .memory.gpu_table_bytes = ds41_family_gpu_table_bytes,
#endif
    .streaming.drafter_weights_here = ds41_streamed_drafter_here,
    .streaming.drafter_compatible = ds41_streamed_drafter_compatible,
    .streaming.min_cache_experts = ds41_streaming_min_cache_experts,
#elif !defined(DS4_NO_GPU)
    .memory.graph_context = v4_family_graph_context,
#endif
#ifndef DS4_NO_GPU
    .tools.graph_test = v4_family_graph_test,
#endif
    .tools.first_token_test = v4_family_first_token_test,
    .tools.no_legacy_graph_tests = true,
#ifndef DS4_NO_GPU
    .tools.collect_imatrix = ds41_family_collect_imatrix,
#endif
    .tools.generate_by_session = true,
    .streaming.cuda_auto_cache = true,
    .streaming.drafter_kind = DS4_SUPPORT_DFLASH,
    .drafter.bind = ds41_family_drafter_bind,
    .drafter.head_embeds = true,
    .stage.mixer_weights = true,
#if defined(DS4_HAS_DEEPSEEK41_GPU)
    .session.create = ds41_family_session_create,
    .stage.reset = ds41_family_stage_reset,
    .stage.output_head = ds41_family_output_head,
    .tp.residual_hash = ds41_family_residual_hash,
    .session.checkpoint_current = ds41_family_checkpoint_current,
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    .session.drafts_rewind_in_place = ds41_family_drafts_rewind_in_place,
    .session.rewind_state = ds41_family_rewind_state,
#endif
#elif !defined(DS4_NO_GPU)
    .session.create = v4_family_session_create,
    .stage.reset = v4_family_stage_reset,
    .stage.output_head = v4_family_output_head,
    .tp.residual_hash = v4_family_residual_hash,
#endif
#if defined(DS4_HAS_DEEPSEEK41_GPU) && !defined(DS4_NO_GPU)
    .session.steering_loaded = ds41_family_steering_loaded,
    .session.set_steering_ffn = ds41_family_set_steering_ffn,
    .session.steering_ffn = ds41_family_steering_ffn,
    .session.steering = ds41_family_steering,
#elif !defined(DS4_NO_GPU)
    .session.steering_loaded = v4_family_steering_loaded,
    .session.set_steering_ffn = v4_family_set_steering_ffn,
#endif
    .session.set_power = ds41_family_set_power,
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .session.payload_bytes = ds41_family_payload_bytes,
    .session.save_payload = ds41_family_save_payload,
    .session.load_payload = ds41_family_load_payload,
    .session.packed_records = true,
    .stage.image_spans = true,
    .stage.payload_bytes = ds41_family_stage_payload_bytes,
    .stage.save_payload = ds41_family_stage_save_payload,
    .stage.load_payload = ds41_family_stage_load_payload,
    .stage.eval = ds41_family_stage_eval,
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    .stage.verify = ds41_stage_verify,
#endif
    .stage.set_position = ds41_family_stage_set_position,
    .stage.lower_bytes = ds41_family_stage_lower_bytes,
    .stage.export_lower = ds41_family_stage_export_lower,
    .stage.import_lower = ds41_family_stage_import_lower,
    .stage.range_bytes = ds41_family_stage_range_bytes,
    .stage.export_range = ds41_family_stage_export_range,
    .stage.import_range = ds41_family_stage_import_range,
    .stage.sync_range_bytes = ds41_family_stage_sync_range_bytes,
    .stage.export_sync_range = ds41_family_stage_export_sync_range,
    .stage.import_sync_range = ds41_family_stage_import_sync_range,
    .stage.seat_bytes = ds41_family_stage_seat_bytes,
    .stage.export_seat = ds41_family_stage_export_seat,
    .stage.seat = ds41_family_stage_seat,
    .stage.read_ahead = ds41_family_stage_read_ahead,
    .stage.helper_rows = ds41_family_stage_helper_rows,
    .stage.helper_shape = ds41_family_stage_helper_shape,
    .stage.helper_max_rows = ds41_family_stage_helper_max_rows,
    .stage.helped_pass_end = ds41_family_stage_helped_pass_end,
    .stage.carry_pass = ds41_family_stage_carry_pass,
    .stage.carry_mask = ds41_family_stage_carry_mask,
    .stage.helper_fingerprint = ds41_family_stage_helper_fingerprint,
    .stage.helper_env = ds41_family_stage_helper_env,
    .stage.helper_env_names = ds41_family_stage_helper_env_names,
    .stage.carries = true,
    .stage.seat_ring = ds41_family_stage_seat_ring,
#else
    .session.payload_bytes = v4_family_payload_bytes,
    .session.save_payload = v4_family_save_payload,
    .session.load_payload = v4_family_load_payload,
    .session.packed_records = true,
    .stage.payload_bytes = v4_family_stage_payload_bytes,
    .stage.save_payload = v4_family_stage_save_payload,
    .stage.load_payload = v4_family_stage_load_payload,
#ifndef DS4_NO_GPU
    .stage.eval = v4_family_stage_eval,
#endif
#endif
    .spec.argmax_by_eval = true,
    .load.vision_placeholders = true,
    .load.vision_patches = ds4_image_preprocess_deepseek41,
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .session.sync_images = ds41_family_sync_images,
#endif
#ifndef DS4_NO_GPU
#if defined(__APPLE__)
    .batch.supported = ds41_sessions_batch_supported,
    .batch.spec_wide = ds41_family_batch_spec_wide,
    .batch.group_width = DS4_TP_BATCH_MAX_ROWS,
    .batch.checked_descriptor = ds4_tp_batch_rows_descriptor,
#else
    .batch.session_ok = v4_family_batch_session_ok,
#endif
    .batch.encode = ds41_family_batch_encode,
    .batch.count_native_eval_hooks = true,
#ifdef DS4_HAS_DEEPSEEK41_GPU
    .batch.read_logits = ds41_family_batch_read_logits,
    .batch.mixed = ds41_family_batch_mixed,
    .batch.support_ok = ds41_family_batch_support_ok,
    .batch.cuda_supported = ds41_sessions_batch_supported,
#else
    .batch.read_logits = v4_family_batch_read_logits,
#endif
#endif
};
