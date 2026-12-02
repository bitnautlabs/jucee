#include "../ds4_unity.c"
#include "model_header.h"
#include <math.h>

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_sym(uint32_t *state, float scale) {
    return ((float)(xorshift32(state) & 0xffffu) / 32767.5f - 1.0f) * scale;
}

static int check_acorr_kernel(void) {
    const uint32_t H = 64, D = 512, STRIDE = 16;
    const float scale = 1.0f / sqrtf(256.0f);
    uint32_t rng = 0x53d1f201u;

    const size_t hd_n = (size_t)H * D;
    const size_t blk_n = (size_t)GLM_DFLY_BLOCK * D;
    const size_t bias_n = (size_t)H * STRIDE;
    float *ctx_init = calloc(hd_n, sizeof(float));
    float *q_abs = calloc(hd_n, sizeof(float));
    float *blks = calloc(blk_n, sizeof(float));
    float *glog = calloc(H, sizeof(float));
    float *weights = calloc(2u * bias_n + H, sizeof(float));
    float *got = calloc(hd_n, sizeof(float));
    float *ref = calloc(hd_n, sizeof(float));
    if (!ctx_init || !q_abs || !blks || !glog || !weights || !got || !ref) return 1;

    float *gbias = weights;
    float *rbias = weights + bias_n;
    float *sink = weights + 2u * bias_n;
    for (size_t i = 0; i < hd_n; i++) {
        ctx_init[i] = rand_sym(&rng, 0.5f);
        q_abs[i] = rand_sym(&rng, 0.4f);
    }
    for (size_t i = 0; i < blk_n; i++) blks[i] = rand_sym(&rng, 0.4f);
    for (uint32_t h = 0; h < H; h++) {
        glog[h] = rand_sym(&rng, 1.5f);
        sink[h] = rand_sym(&rng, 2.0f);
        for (uint32_t s = 0; s < STRIDE; s++) {
            gbias[h * STRIDE + s] = rand_sym(&rng, 0.8f);
            rbias[h * STRIDE + s] = rand_sym(&rng, 1.2f);
        }
    }

    const uint64_t w_bytes = (uint64_t)(2u * bias_n + H) * sizeof(float);
    const uint64_t gb_off = 0;
    const uint64_t rb_off = (uint64_t)bias_n * sizeof(float);
    const uint64_t sk_off = (uint64_t)(2u * bias_n) * sizeof(float);

    ds4_gpu_tensor *t_ctx = ds4_gpu_tensor_alloc(hd_n * sizeof(float));
    ds4_gpu_tensor *t_q = ds4_gpu_tensor_alloc(hd_n * sizeof(float));
    ds4_gpu_tensor *t_blk = ds4_gpu_tensor_alloc(blk_n * sizeof(float));
    ds4_gpu_tensor *t_gl = ds4_gpu_tensor_alloc(H * sizeof(float));
    if (!t_ctx || !t_q || !t_blk || !t_gl) return 1;
    if (!ds4_gpu_tensor_write(t_q, 0, q_abs, hd_n * sizeof(float)) ||
        !ds4_gpu_tensor_write(t_blk, 0, blks, blk_n * sizeof(float)) ||
        !ds4_gpu_tensor_write(t_gl, 0, glog, H * sizeof(float)))
        return 1;

    int failures = 0;
    float max_err = 0.0f;
    for (uint32_t slot = 1u; slot < GLM_DFLY_BLOCK; slot++) {
        if (!ds4_gpu_tensor_fill_f32(t_ctx, NAN, (uint32_t)hd_n) ||
            !ds4_gpu_tensor_write(t_ctx, 0, ctx_init, hd_n * sizeof(float))) {
            fprintf(stderr, "FAIL acorr slot %u: poison/write failed\n", slot);
            return 1;
        }
        if (!ds4_gpu_glm53_dfly_acorr_block_add_tensor(
                t_ctx, t_q, t_blk, t_gl, weights, w_bytes, gb_off, rb_off, sk_off,
                H, D, slot, STRIDE, scale)) {
            fprintf(stderr, "FAIL acorr slot %u: kernel launch failed\n", slot);
            return 1;
        }
        if (!ds4_gpu_tensor_read(t_ctx, 0, got, hd_n * sizeof(float))) {
            fprintf(stderr, "FAIL acorr slot %u: readback failed\n", slot);
            return 1;
        }
        for (uint32_t h = 0; h < H; h++) {
            double logits[16];
            double m = (double)sink[h];
            for (uint32_t k = 0; k <= slot; k++) {
                double dot = 0.0;
                for (uint32_t j = 0; j < D; j++)
                    dot += (double)q_abs[h * D + j] * (double)blks[k * D + j];
                logits[k] = dot * (double)scale + (double)rbias[h * STRIDE + (slot - k)];
                if (logits[k] > m) m = logits[k];
            }
            double denom = exp((double)sink[h] - m);
            double w[16];
            for (uint32_t k = 0; k <= slot; k++) {
                w[k] = exp(logits[k] - m);
                denom += w[k];
            }
            const double g = tanh((double)glog[h] + (double)gbias[h * STRIDE + slot]);
            for (uint32_t j = 0; j < D; j++) {
                double acc = 0.0;
                for (uint32_t k = 0; k <= slot; k++) acc += (w[k] / denom) * (double)blks[k * D + j];
                ref[h * D + j] = (float)((double)ctx_init[h * D + j] + g * acc);
            }
        }
        for (size_t i = 0; i < hd_n; i++) {
            const float err = fabsf(got[i] - ref[i]);
            if (!isfinite(got[i]) || err > 1e-5f) {
                fprintf(stderr, "FAIL acorr slot %u idx %zu: got=%g ref=%g err=%g\n",
                        slot, i, got[i], ref[i], err);
                failures++;
                break;
            }
            if (err > max_err) max_err = err;
        }
    }
    ds4_gpu_tensor_free(t_gl);
    ds4_gpu_tensor_free(t_blk);
    ds4_gpu_tensor_free(t_q);
    ds4_gpu_tensor_free(t_ctx);
    free(ref);
    free(got);
    free(weights);
    free(glog);
    free(blks);
    free(q_abs);
    free(ctx_init);
    printf("{\"acorr_kernel_max_err\":%.3e,\"failures\":%d}\n", (double)max_err, failures);
    return failures ? 1 : 0;
}

static int same_dims(const ds4_tensor *a, const ds4_tensor *b) {
    if (a->ndim != b->ndim) return 0;
    for (uint32_t i = 0; i < a->ndim; i++)
        if (a->dim[i] != b->dim[i]) return 0;
    return 1;
}

static int check_like_target(const ds4_model *target, uint32_t il, const char *suffix, const ds4_tensor *draft) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    const ds4_tensor *t = model_find_tensor(target, name);
    if (t && same_dims(t, draft)) return 0;
    fprintf(stderr, "FAIL %s: drafter tensor shape differs from target layer %u's %s\n",
            suffix, il, t ? "tensor" : "missing tensor");
    return 1;
}

int main(int argc, char **argv) {
    if (check_acorr_kernel()) return 1;
    if (argc == 1) return 0;
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s [GLM53_MODEL DFLY2_GGUF [ORIGINAL_MODEL_BYTES]]\n", argv[0]);
        return 2;
    }
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return 1;
    model_open_header(&e->model, argv[1], argc == 4 ? strtoull(argv[3], NULL, 10) : 0);
    config_validate_model(&e->model);
    if (g_ds4_family != &ds4_family_glm53) {
        fprintf(stderr, "FAIL target: %s is not a GLM-5.3 model\n", argv[1]);
        return 1;
    }
    model_open_header(&e->mtp_model, argv[2], 0);
    e->backend = DS4_BACKEND_METAL;
    e->dflash = true;
    char what[256] = "";
    if (!g_ds4_family->drafter.bind(e, what, sizeof(what))) {
        fprintf(stderr, "FAIL bind: %s\n", what);
        return 1;
    }
    const glm_dfly_weights *w = &g_glm_dfly;
    const ds4_tensor *bound[GLM_DFLY_LAYERS * 24u + 21u];
    uint32_t n = 0, failures = 0;
    for (uint32_t i = 0; i < GLM_DFLY_LAYERS; i++) {
        const glm_dfly_layer *l = &w->layer[i];
        const ds4_tensor *layer[] = {
            l->hc_attn_fn, l->hc_attn_scale, l->hc_attn_base,
            l->hc_ffn_fn, l->hc_ffn_scale, l->hc_ffn_base,
            l->attn_norm, l->attn_q_a, l->attn_q_a_norm, l->attn_q_b,
            l->attn_kv_a_mqa, l->attn_kv_a_norm, l->attn_k_b, l->attn_v_b, l->attn_output,
            l->ffn_norm, l->ffn_gate_inp, l->ffn_exp_probs_b,
            l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps,
            l->ffn_gate_shexp, l->ffn_up_shexp, l->ffn_down_shexp,
        };
        for (size_t k = 0; k < sizeof(layer) / sizeof(layer[0]); k++) bound[n++] = layer[k];
        const uint32_t il = w->kv_layer[i];
        failures += check_like_target(&e->model, il, "hc_attn_fn.weight", l->hc_attn_fn);
        failures += check_like_target(&e->model, il, "hc_attn_base.weight", l->hc_attn_base);
        failures += check_like_target(&e->model, il, "attn_q_a.weight", l->attn_q_a);
        failures += check_like_target(&e->model, il, "attn_v_b.weight", l->attn_v_b);
        failures += check_like_target(&e->model, il, "attn_output.weight", l->attn_output);
        failures += check_like_target(&e->model, il, "ffn_gate_shexp.weight", l->ffn_gate_shexp);
        if (l->ffn_gate_inp->dim[0] != DS4_N_EMBD || l->ffn_gate_inp->dim[1] != GLM_DFLY_EXPERTS ||
            l->ffn_gate_exps->dim[0] != DS4_N_EMBD || l->ffn_gate_exps->dim[1] != GLM_DFLY_FF_EXP ||
            l->ffn_gate_exps->dim[2] != GLM_DFLY_EXPERTS) {
            fprintf(stderr, "FAIL moe shape at draft layer %u\n", i);
            failures++;
        }
    }
    const ds4_tensor *globals[] = {
        w->output_norm, w->fuse_enorm, w->fuse_hnorm, w->fuse_eh_proj,
        w->hc_hnorm, w->hc_enorm, w->hc_gate, w->hc_up, w->hc_down,
        w->ac_q_in, w->ac_q_a_norm, w->ac_q_b,
        w->ac_kv_in, w->ac_kv_a_norm, w->ac_k_b, w->ac_v_b, w->ac_o_proj,
        w->ac_block_gate, w->ac_block_gate_bias, w->ac_block_rel_bias, w->ac_block_sink,
    };
    for (size_t k = 0; k < sizeof(globals) / sizeof(globals[0]); k++) bound[n++] = globals[k];
    for (uint32_t a = 0; a < n; a++)
        for (uint32_t b = a + 1u; b < n; b++)
            if (bound[a] == bound[b]) {
                fprintf(stderr, "FAIL bind: %.*s is bound twice\n", (int)bound[a]->name.len, bound[a]->name.ptr);
                failures++;
            }
    for (uint64_t t = 0; t < e->mtp_model.n_tensors; t++) {
        const ds4_tensor *x = &e->mtp_model.tensors[t];
        bool read = false;
        for (uint32_t k = 0; k < n && !read; k++) read = bound[k] == x;
        if (!read) {
            fprintf(stderr, "FAIL file: %.*s is not bound\n", (int)x->name.len, x->name.ptr);
            failures++;
        }
    }
    if (e->mtp_model.n_tensors != (uint64_t)n) {
        fprintf(stderr, "FAIL file: %llu tensors, engine binds %u\n",
                (unsigned long long)e->mtp_model.n_tensors, n);
        failures++;
    }
    printf("{\"drafter\":\"%s\",\"bound\":%u,\"tensors\":%llu,\"block\":%u,\"mask\":%u,"
           "\"index_layers\":[%u,%u,%u],\"failures\":%u}\n",
           what, n, (unsigned long long)e->mtp_model.n_tensors, w->block, w->mask,
           w->index_layer[0], w->index_layer[1], w->index_layer[2], failures);
    return failures ? 1 : 0;
}
