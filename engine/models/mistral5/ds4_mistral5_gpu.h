#ifndef DS4_MISTRAL5_GPU_H
#define DS4_MISTRAL5_GPU_H

#if !defined(DS4_NO_GPU)
int ds4_gpu_m5_wide_mix_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *streams,
                             const void *model_map, uint64_t model_size, uint64_t read_logit_offset,
                             uint64_t weight_offset, uint32_t n_tokens, uint32_t n_embd,
                             uint32_t n_streams, float eps);
int ds4_gpu_m5_wide_mix_norm2(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                              const ds4_gpu_tensor *streams, const void *model_map,
                              uint64_t model_size, uint64_t read_logit_offset0,
                              uint64_t weight_offset0, uint64_t read_logit_offset1,
                              uint64_t weight_offset1, uint32_t n_tokens, uint32_t n_embd,
                              uint32_t n_streams, float eps);
int ds4_gpu_m5_wide_write(ds4_gpu_tensor *streams, const ds4_gpu_tensor *update,
                          const void *model_map, uint64_t model_size, uint64_t write_logit_offset,
                          uint64_t retention_offset, uint32_t n_tokens, uint32_t n_embd,
                          uint32_t n_streams, float max_forget);
int ds4_gpu_m5_wide_write_mix_norm(ds4_gpu_tensor *out, ds4_gpu_tensor *streams, const ds4_gpu_tensor *update,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t write_logit_offset, uint64_t retention_offset,
                                   uint64_t read_logit_offset, uint64_t norm_weight_offset,
                                   uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams,
                                   float eps, float max_forget);
int ds4_gpu_m5_add_wide_write(ds4_gpu_tensor *streams, const ds4_gpu_tensor *in0, const ds4_gpu_tensor *in1,
                              const void *model_map, uint64_t model_size,
                              uint64_t write_logit_offset, uint64_t retention_offset,
                              uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams, float max_forget);
int ds4_gpu_m5_wide_write_mix_norm_ex(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1, ds4_gpu_tensor *streams,
                                      const ds4_gpu_tensor *in0, const ds4_gpu_tensor *in1,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t write_logit_offset, uint64_t retention_offset,
                                      uint64_t read_logit_offset0, uint64_t norm_weight_offset0,
                                      uint64_t read_logit_offset1, uint64_t norm_weight_offset1,
                                      uint32_t n_tokens, uint32_t n_embd, uint32_t n_streams,
                                      float eps, float max_forget);
int ds4_gpu_m5_idx_scores_rows(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
                               const ds4_gpu_tensor *keys, uint32_t n_tokens, uint32_t n_keys,
                               uint32_t n_heads, uint32_t head_dim, uint32_t pos0, float scale);
int ds4_gpu_m5_moe_gate_latent_mv(ds4_gpu_tensor *out_f32, ds4_gpu_tensor *out_q8, const ds4_gpu_tensor *x,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t f32_weight_offset, uint32_t n_f32_out,
                                  uint64_t q8_weight_offset, uint32_t n_q8_out,
                                  uint32_t n_tokens, uint32_t in_dim);
int ds4_gpu_m5_clamped_relu2(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n, float scale);
int ds4_gpu_m5_gdp_conv3_silu(ds4_gpu_tensor *out0, ds4_gpu_tensor *state0, const ds4_gpu_tensor *x0,
                              ds4_gpu_tensor *out1, ds4_gpu_tensor *state1, const ds4_gpu_tensor *x1,
                              ds4_gpu_tensor *out2, ds4_gpu_tensor *state2, const ds4_gpu_tensor *x2,
                              const void *model_map, uint64_t model_size,
                              uint64_t woff0, uint64_t woff1, uint64_t woff2,
                              uint32_t n_tokens, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t conv);
int ds4_gpu_m5_gdp_conv3_silu_snap(ds4_gpu_tensor *out0, ds4_gpu_tensor *state0, const ds4_gpu_tensor *x0,
                                   ds4_gpu_tensor *out1, ds4_gpu_tensor *state1, const ds4_gpu_tensor *x1,
                                   ds4_gpu_tensor *out2, ds4_gpu_tensor *state2, const ds4_gpu_tensor *x2,
                                   ds4_gpu_tensor *snap,
                                   const void *model_map, uint64_t model_size,
                                   uint64_t woff0, uint64_t woff1, uint64_t woff2,
                                   uint32_t n_tokens, uint32_t c0, uint32_t c1, uint32_t c2,
                                   uint32_t conv, uint32_t snap_tokens);
int ds4_gpu_m5_gdp_conv_silu(ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *x,
                             const void *model_map, uint64_t model_size, uint64_t weight_offset,
                             uint32_t n_tokens, uint32_t channels, uint32_t conv);
int ds4_gpu_m5_gdp_gates(ds4_gpu_tensor *g_out, ds4_gpu_tensor *beta_out,
                         const ds4_gpu_tensor *decay_logits, const ds4_gpu_tensor *beta_logits,
                         const void *model_map, uint64_t model_size, uint64_t a_log_offset,
                         uint64_t dt_bias_offset, uint32_t n_tokens, uint32_t n_heads,
                         uint32_t householder, uint32_t clamped, float lower_bound);
int ds4_gpu_m5_gdp_scan(ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *q_conv,
                        const ds4_gpu_tensor *k_conv, const ds4_gpu_tensor *v_conv,
                        const ds4_gpu_tensor *g, const ds4_gpu_tensor *beta, uint32_t n_tokens,
                        uint32_t n_heads, uint32_t house, uint32_t key_dim, uint32_t value_dim);
int ds4_gpu_m5_gdp_scan_snap(ds4_gpu_tensor *out, ds4_gpu_tensor *state, ds4_gpu_tensor *state_snap,
                             const ds4_gpu_tensor *q_conv, const ds4_gpu_tensor *k_conv,
                             const ds4_gpu_tensor *v_conv, const ds4_gpu_tensor *g,
                             const ds4_gpu_tensor *beta, uint32_t n_tokens, uint32_t n_heads,
                             uint32_t house, uint32_t key_dim, uint32_t value_dim, uint32_t snap_tokens);
int ds4_gpu_m5_gdp_norm_gate(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *gate,
                             const void *model_map, uint64_t model_size, uint64_t weight_offset,
                             uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim, float eps);
int ds4_gpu_m5_gdp_decode_fused(ds4_gpu_tensor *out, ds4_gpu_tensor *conv_state,
                                ds4_gpu_tensor *ssm_state, const ds4_gpu_tensor *qraw,
                                const ds4_gpu_tensor *kraw, const ds4_gpu_tensor *vraw,
                                const ds4_gpu_tensor *gate_proj, const ds4_gpu_tensor *decay_logits,
                                const ds4_gpu_tensor *beta_logits, const void *model_map,
                                uint64_t model_size, uint64_t wq_off, uint64_t wk_off,
                                uint64_t wv_off, uint64_t a_log_off, uint64_t dt_bias_off,
                                uint64_t o_norm_off, uint32_t n_heads, uint32_t conv,
                                uint32_t clamped, float lower_bound, float eps);
int ds4_gpu_m5_idx_scores_block(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights,
                                const ds4_gpu_tensor *keys, uint32_t n_tokens, uint32_t n_keys,
                                uint32_t n_heads, uint32_t head_dim, uint32_t pos0, float scale);
int ds4_gpu_m5_sel_counts(ds4_gpu_tensor *n_sel, uint32_t n_tokens, uint32_t pos0, uint32_t topk);
int ds4_gpu_m5_sel_identity(ds4_gpu_tensor *sel, uint32_t n_tokens, uint32_t pos0, uint32_t topk);
int ds4_gpu_m5_router_topk(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
                           const ds4_gpu_tensor *logits, const void *model_map, uint64_t model_size,
                           uint64_t bias_offset, uint32_t n_tokens, uint32_t n_expert,
                           uint32_t n_used, uint32_t bias_logit, float routed_scale);
int ds4_gpu_m5_layernorm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                         const void *model_map, uint64_t model_size,
                         uint64_t weight_offset, uint64_t bias_offset,
                         uint32_t n_tokens, uint32_t width, float eps);
int ds4_gpu_m5_moe_gather(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *idx,
                          uint32_t n_rows, uint32_t dim);
int ds4_gpu_m5_moe_scatter(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, const ds4_gpu_tensor *idx,
                           uint32_t n_rows, uint32_t dim);
int ds4_gpu_m5_concat2(ds4_gpu_tensor *out, const ds4_gpu_tensor *x0, const ds4_gpu_tensor *x1,
                       uint32_t n_rows, uint32_t dim);
int ds4_gpu_m5_weighted_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                            const ds4_gpu_tensor *weights, uint32_t n_tokens, uint32_t n_used,
                            uint32_t width);
int ds4_gpu_m5_weighted_sum_masked(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                                   const ds4_gpu_tensor *weights, const ds4_gpu_tensor *selected,
                                   uint32_t n_tokens, uint32_t n_used, uint32_t width);
int ds4_gpu_m5_weighted_sum_masked_i64(ds4_gpu_tensor *out_i64, const ds4_gpu_tensor *parts,
                                       const ds4_gpu_tensor *weights, const ds4_gpu_tensor *selected,
                                       uint32_t n_tokens, uint32_t n_used, uint32_t width);
int ds4_gpu_m5_f32_to_exact_i64(ds4_gpu_tensor *out_i64, const ds4_gpu_tensor *in_f32, uint32_t n);
int ds4_gpu_m5_weighted_sum_rms_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *parts,
                                     const ds4_gpu_tensor *weights, const void *model_map,
                                     uint64_t model_size, uint64_t norm_weight_offset,
                                     uint32_t n_tokens, uint32_t n_used, uint32_t width,
                                     float eps);
int ds4_gpu_m5_join6_q8_mv(uint32_t count, ds4_gpu_tensor *const *outs,
                           const uint64_t *weight_offsets, const uint64_t *out_dims,
                           const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size,
                           uint32_t n_tokens, uint32_t in_dim);
int ds4_gpu_m5_q8_0_relu2_mv(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                             uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                             const ds4_gpu_tensor *x, uint32_t n_tokens, float clamp_scale);
int ds4_gpu_m5_read_synced_tensor_unwaited(const ds4_gpu_tensor *tensor, uint64_t offset,
                                           void *data, uint64_t bytes);
#endif

#endif
