#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
#include "ds4.h"
#include "ds4_qwen_lifecycle.h"
#include "ds4_spec_prefill.h"

struct ds4_qwen_lifecycle {
    ds4_qwen_lifecycle_options opt;
    char *owned_model_path;
    char *owned_delimiter;
    ds4_qwen_runtime *runtime;
    uint32_t capacity;
    uint32_t stable_tokens;
};

ds4_qwen_lifecycle *ds4_qwen_lifecycle_open(const ds4_qwen_lifecycle_options *opt) {
    if (!opt || !opt->model_path || !opt->model_path[0]) return NULL;
    ds4_qwen_lifecycle *lc = calloc(1, sizeof(*lc));
    if (!lc) return NULL;
    lc->opt = *opt;
    lc->owned_model_path = strdup(opt->model_path);
    if (!lc->owned_model_path) { free(lc); return NULL; }
    lc->opt.model_path = lc->owned_model_path;
    if (opt->delimiter && opt->delimiter[0]) {
        lc->owned_delimiter = strdup(opt->delimiter);
        if (!lc->owned_delimiter) { free(lc->owned_model_path); free(lc); return NULL; }
        lc->opt.delimiter = lc->owned_delimiter;
    } else {
        lc->opt.delimiter = "[...]";
    }
    lc->capacity = 0;
    lc->runtime = NULL;
    return lc;
}

void ds4_qwen_lifecycle_close(ds4_qwen_lifecycle *lc) {
    if (!lc) return;
    ds4_qwen_runtime_close(lc->runtime);
    free(lc->owned_model_path);
    free(lc->owned_delimiter);
    free(lc);
}

void ds4_qwen_request_free(ds4_qwen_request *req) {
    if (!req) return;
    ds4_qwen_score_result_free(&req->score);
    ds4_qwen_parsed_free(&req->parsed);
    ds4_qwen_selection_free(&req->selection);
    free(req->draft_ids);
    free(req->draft_token_starts);
    free(req->draft_token_ends);
    free(req->rendered_draft);
    free(req->lookahead_text);
    memset(req, 0, sizeof(*req));
}

void ds4_qwen_lifecycle_invalidate(ds4_qwen_lifecycle *lc) {
    if (!lc) return;
    ds4_qwen_runtime_invalidate_prefix(lc->runtime);
    lc->stable_tokens = 0;
}

static uint32_t lifecycle_bucket(const ds4_qwen_lifecycle *lc, uint32_t need) {
    const uint32_t gran = (lc->opt.align_to_chunk && lc->opt.prefill_chunk)
        ? lc->opt.prefill_chunk : 1024u;
    uint32_t cap = (need + gran - 1u) / gran * gran;
    if (lc->capacity > 0 && lc->capacity < 0x40000000u) {
        const uint32_t doubled = lc->capacity * 2u;
        if (doubled > cap) cap = doubled;
    }
    if (lc->opt.context_limit && need <= lc->opt.context_limit &&
        cap > lc->opt.context_limit)
        cap = lc->opt.context_limit;
    return cap;
}

static int lifecycle_grow(ds4_qwen_lifecycle *lc, uint32_t need) {
    uint32_t cap = lifecycle_bucket(lc, need);
    if (lc->runtime && lc->capacity) {
        if (ds4_qwen_runtime_grow(lc->runtime, cap)) {
            lc->capacity = cap;
            return 1;
        }
        fprintf(stderr,
                "[sp-native] in-place grow to %u unavailable; "
                "reopening cold\n", cap);
    } else {
        fprintf(stderr,
                "[sp-native] draft context %u %s capacity %u; "
                "opening runtime for %u tokens (cold)\n",
                need, lc->capacity ? "exceeds" : "sizes", lc->capacity, cap);
    }
    ds4_qwen_runtime_close(lc->runtime);
    lc->runtime = NULL;
    lc->capacity = cap;
    lc->stable_tokens = 0;
    ds4_qwen_runtime_options ro = {0};
    ro.prefill_chunk = lc->opt.prefill_chunk;
    ro.context_capacity = cap;
    ro.context_limit = lc->opt.context_limit;
    ro.stable_tokens = 0;
    lc->runtime = ds4_qwen_runtime_open(lc->opt.model_path, &ro);
    return lc->runtime != NULL;
}

ds4_qwen_lifecycle_result ds4_qwen_lifecycle_request(
        ds4_qwen_lifecycle *lc,
        const char *prompt,
        const char *system,
        ds4_qwen_syntax syntax,
        size_t protect_prefix_bytes,
        const size_t *protected_starts,
        const size_t *protected_ends,
        size_t protected_count,
        ds4_qwen_cancel_fn cancelled,
        void *cancel_opaque,
        ds4_qwen_request *req) {
    if (!lc || !prompt || !req) return DS4_QWEN_LIFECYCLE_ERROR;
    memset(req, 0, sizeof(*req));

    if (cancelled && cancelled(cancel_opaque))
        return DS4_QWEN_LIFECYCLE_CANCELLED;

    if (ds4_qwen_parse_target(prompt, system ? system : "", syntax,
                              &req->parsed) != 0) {
        fprintf(stderr, "[sp-native] unsupported target transcript; failing open\n");
        return DS4_QWEN_LIFECYCLE_ERROR;
    }

    if (lc->opt.exclude_system_from_draft && req->parsed.system) {
        free(req->parsed.system);
        req->parsed.system = calloc(1, 1);
        if (!req->parsed.system) return DS4_QWEN_LIFECYCLE_ERROR;
    }
    int rc = ds4_qwen_draft_map(lc->opt.model_path, prompt, &req->parsed,
                                &req->draft_ids, &req->n_draft_ids,
                                &req->stable_tokens, &req->rendered_draft,
                                &req->draft_token_starts,
                                &req->draft_token_ends);
    if (rc != 0) {
        fprintf(stderr, "[sp-native] draft token mapping failed; failing open\n");
        return DS4_QWEN_LIFECYCLE_ERROR;
    }
    if (req->n_draft_ids <= 0) return DS4_QWEN_LIFECYCLE_ERROR;

    if (protect_prefix_bytes > 0) {
        const size_t capped = ds4_qwen_commit_boundary(
            &req->parsed, req->draft_token_ends, req->n_draft_ids,
            protect_prefix_bytes);
        if (capped < req->stable_tokens) {
            fprintf(stderr,
                    "[sp-native] commit boundary capped to %zu (map said %zu) "
                    "at the protected prefix %zu bytes\n",
                    capped, (size_t)req->stable_tokens, protect_prefix_bytes);
            req->stable_tokens = capped;
        }
    }

    const uint32_t need = (uint32_t)req->n_draft_ids + lc->opt.lookahead;
    if (lc->opt.context_limit && need > lc->opt.context_limit) {
        fprintf(stderr,
                "[sp-native] skipped: draft prompt %d + lookahead %u exceeds "
                "draft context limit %u\n",
                req->n_draft_ids, lc->opt.lookahead, lc->opt.context_limit);
        return DS4_QWEN_LIFECYCLE_ERROR;
    }
    if (need > lc->capacity && !lifecycle_grow(lc, need))
        return DS4_QWEN_LIFECYCLE_ERROR;

    ds4_qwen_runtime_set_cancel(lc->runtime, cancelled, cancel_opaque);
    const uint32_t stable = lc->opt.reuse ? (uint32_t)req->stable_tokens : 0u;
    int src = ds4_qwen_runtime_score_stable(lc->runtime, req->draft_ids,
                                            (uint32_t)req->n_draft_ids,
                                            lc->opt.lookahead ? lc->opt.lookahead : 1u,
                                            stable, &req->score);
    if (src == DS4_QWEN_RUN_CANCELLED) return DS4_QWEN_LIFECYCLE_CANCELLED;
    if (src != DS4_QWEN_RUN_OK) {
        fprintf(stderr, "[sp-native] draft scoring failed (%d); failing open\n",
                src);
        return DS4_QWEN_LIFECYCLE_ERROR;
    }
    req->reuse_hit = req->score.reused_tokens > 0;
    req->prefill_seconds = req->score.prefill_seconds;
    req->lookahead_seconds = req->score.lookahead_seconds;
    lc->stable_tokens = (uint32_t)req->stable_tokens;
    const uint32_t evaluated =
        req->score.prompt_tokens > req->score.reused_tokens ?
        req->score.prompt_tokens - req->score.reused_tokens : 0;
    fprintf(stderr,
            "[sp-native] lifecycle: stable=%zu reused=%u (%s) "
            "prefill=%.3fs (%.1f tok/s over %u) lookahead=%.3fs\n",
            req->stable_tokens, req->score.reused_tokens,
            req->reuse_hit ? "warm" : "cold",
            req->prefill_seconds,
            req->prefill_seconds > 0.0 ?
                (double)evaluated / req->prefill_seconds : 0.0,
            evaluated,
            req->lookahead_seconds);

    if (ds4_decode_text_file(lc->opt.model_path, req->score.lookahead_ids,
                             (int)req->score.n_lookahead,
                             &req->lookahead_text) != 0)
        return DS4_QWEN_LIFECYCLE_ERROR;

    if (ds4_qwen_select(prompt, &req->parsed, req->draft_token_starts,
                        req->draft_token_ends, req->score.importance,
                        req->n_draft_ids, protect_prefix_bytes,
                        protected_starts, protected_ends, protected_count,
                        lc->opt.last_message_only, lc->opt.pool,
                        lc->opt.chunk_size, lc->opt.keep, lc->opt.delimiter,
                        &req->selection) != 0) {
        fprintf(stderr, "[sp-native] selection failed; failing open\n");
        return DS4_QWEN_LIFECYCLE_ERROR;
    }
    return DS4_QWEN_LIFECYCLE_OK;
}

typedef struct {
    ds4_spec_prefill_cancel_fn fn;
    void *ud;
} spec_cancel_ctx;

static int spec_cancel_thunk(void *opaque) {
    const spec_cancel_ctx *c = (const spec_cancel_ctx *)opaque;
    return c->fn(c->ud) ? 1 : 0;
}

static void *native_open(const ds4_spec_prefill_options *o,
                         char *err, size_t errlen) {
    ds4_qwen_lifecycle_options lo;
    memset(&lo, 0, sizeof(lo));
    lo.model_path = o->draft_model;
    lo.prefill_chunk = (uint32_t)o->draft_batch;
    lo.lookahead = (uint32_t)o->lookahead;
    lo.context_limit = (uint32_t)o->draft_context;
    lo.align_to_chunk = false;
    lo.pool = o->pool;
    lo.chunk_size = o->chunk;
    lo.keep = (float)o->keep;
    lo.delimiter = o->delimiter;
    lo.last_message_only = o->last_message_only;
    lo.exclude_system_from_draft = o->exclude_system_from_draft;
    lo.reuse = true;
    ds4_qwen_lifecycle *lc = ds4_qwen_lifecycle_open(&lo);
    if (!lc && errlen)
        snprintf(err, errlen, "failed to open Qwen3.5 native draft runtime");
    return lc;
}

static ds4_spec_prefill_result native_run(void *backend,
                                          const ds4_spec_prefill_options *o,
                                          const char *prompt,
                                          const char *system,
                                          char **compressed,
                                          ds4_spec_prefill_stats *stats,
                                          char *err, size_t errlen) {
    (void)stats;
    ds4_qwen_request req;
    memset(&req, 0, sizeof(req));
    spec_cancel_ctx cctx;
    cctx.fn = o->cancel;
    cctx.ud = o->cancel_ud;
    ds4_qwen_cancel_fn probe = o->cancel ? spec_cancel_thunk : NULL;
    void *probe_ud = o->cancel ? &cctx : NULL;
    size_t *protected_starts = NULL;
    size_t *protected_ends = NULL;
    if (o->protected_range_count) {
        if (o->protected_range_count > SIZE_MAX / sizeof(size_t)) {
            if (errlen) snprintf(err, errlen, "too many protected prompt ranges");
            return DS4_SPEC_PREFILL_ERROR;
        }
        protected_starts = malloc(o->protected_range_count * sizeof(size_t));
        protected_ends = malloc(o->protected_range_count * sizeof(size_t));
        if (!protected_starts || !protected_ends) {
            free(protected_starts);
            free(protected_ends);
            if (errlen) snprintf(err, errlen, "unable to allocate protected prompt ranges");
            return DS4_SPEC_PREFILL_ERROR;
        }
        for (size_t i = 0; i < o->protected_range_count; i++) {
            protected_starts[i] = o->protected_ranges[i].start;
            protected_ends[i] = o->protected_ranges[i].end;
        }
    }
    _Static_assert(DS4_SPEC_PREFILL_SYNTAX_AUTO == (int)DS4_QWEN_SYNTAX_AUTO &&
                   DS4_SPEC_PREFILL_SYNTAX_DEEPSEEK == (int)DS4_QWEN_SYNTAX_DEEPSEEK &&
                   DS4_SPEC_PREFILL_SYNTAX_GLM == (int)DS4_QWEN_SYNTAX_GLM &&
                   DS4_SPEC_PREFILL_SYNTAX_QWEN == (int)DS4_QWEN_SYNTAX_QWEN &&
                   DS4_SPEC_PREFILL_SYNTAX_HY4 == (int)DS4_QWEN_SYNTAX_HY4,
                   "the spec prefill syntax is cast to the scorer syntax");
    ds4_qwen_lifecycle_result rc = ds4_qwen_lifecycle_request(
        (ds4_qwen_lifecycle *)backend, prompt, system,
        (ds4_qwen_syntax)o->syntax, o->protect_prefix_bytes,
        protected_starts, protected_ends, o->protected_range_count,
        probe, probe_ud,
        &req);
    free(protected_starts);
    free(protected_ends);
    if (rc == DS4_QWEN_LIFECYCLE_CANCELLED) {
        ds4_qwen_request_free(&req);
        if (errlen) snprintf(err, errlen, "interrupted");
        return DS4_SPEC_PREFILL_CANCELLED;
    }
    if (rc != DS4_QWEN_LIFECYCLE_OK) {
        ds4_qwen_request_free(&req);
        if (errlen) snprintf(err, errlen, "native draft scoring failed");
        return DS4_SPEC_PREFILL_ERROR;
    }
    char *out = req.selection.compressed
        ? strdup(req.selection.compressed) : NULL;
    ds4_qwen_request_free(&req);
    if (!out) {
        if (errlen) snprintf(err, errlen, "native draft produced no prompt");
        return DS4_SPEC_PREFILL_ERROR;
    }
    *compressed = out;
    return DS4_SPEC_PREFILL_OK;
}

static void native_invalidate(void *backend) {
    ds4_qwen_lifecycle_invalidate((ds4_qwen_lifecycle *)backend);
}

static void native_close(void *backend) {
    ds4_qwen_lifecycle_close((ds4_qwen_lifecycle *)backend);
}

static const ds4_spec_prefill_backend_ops ds4_qwen_native_ops = {
    DS4_SPEC_NATIVE_ABI_VERSION,
    native_open, native_run, native_invalidate, native_close,
};

const ds4_spec_prefill_backend_ops *ds4_spec_prefill_native_backend(void) {
    return &ds4_qwen_native_ops;
}

#else

#include "ds4_qwen_lifecycle.h"

ds4_qwen_lifecycle *ds4_qwen_lifecycle_open(const ds4_qwen_lifecycle_options *opt) {
    (void)opt;
    return NULL;
}
void ds4_qwen_lifecycle_close(ds4_qwen_lifecycle *lc) { (void)lc; }
void ds4_qwen_request_free(ds4_qwen_request *req) { (void)req; }
void ds4_qwen_lifecycle_invalidate(ds4_qwen_lifecycle *lc) { (void)lc; }

ds4_qwen_lifecycle_result ds4_qwen_lifecycle_request(
        ds4_qwen_lifecycle *lc, const char *prompt, const char *system,
        ds4_qwen_syntax syntax, size_t protect_prefix_bytes,
        const size_t *protected_starts, const size_t *protected_ends,
        size_t protected_count,
        ds4_qwen_cancel_fn cancelled, void *cancel_opaque,
        ds4_qwen_request *req) {
    (void)lc; (void)prompt; (void)system; (void)syntax;
    (void)protect_prefix_bytes; (void)protected_starts;
    (void)protected_ends; (void)protected_count;
    (void)cancelled; (void)cancel_opaque;
    if (req) memset(req, 0, sizeof(*req));
    return DS4_QWEN_LIFECYCLE_ERROR;
}

#endif
