#include "../ds4_tp.c"
#ifndef DS4_NO_GPU
#define DS4_NO_GPU
#endif
#include "../ds4_internal.h"
#include "../ds4_dflash_proof.h"
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>

typedef struct {
    ds4_tp tp;
    const float *vals;
    uint32_t count;
    int ok;
} star_logits_peer;

static void *star_logits_run(void *ud) {
    star_logits_peer *p = ud;
    p->ok = ds4_tp_send_logits_slice(&p->tp, p->vals, p->count);
    return NULL;
}

static void check_tp_vocab_remainder(void) {
    const uint32_t world = 4, vocab = 14;
    const uint32_t slice = vocab / world, last = vocab - (world - 1u) * slice;
    int cf[3][2], df[3][2];
    for (uint32_t k = 0; k < 3; k++) {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf[k]) == 0);
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, df[k]) == 0);
    }
    ds4_tp leader = {.control_fd = cf[0][0], .data_fd = df[0][0], .rank = 0,
                     .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker1 = {.control_fd = cf[0][1], .data_fd = df[0][1], .rank = 1,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker2 = {.control_fd = cf[1][1], .data_fd = df[1][1], .rank = 2,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp worker3 = {.control_fd = cf[2][1], .data_fd = df[2][1], .rank = 3,
                      .world = world, .gate_timeout_ms = 3000};
    ds4_tp p1 = {.control_fd = cf[1][0], .data_fd = df[1][0], .rank = 2,
                 .world = world, .gate_timeout_ms = 3000};
    ds4_tp p2 = {.control_fd = cf[2][0], .data_fd = df[2][0], .rank = 3,
                 .world = world, .gate_timeout_ms = 3000};
    ds4_tp *peer_ptrs[2] = {&p1, &p2};
    leader.n_peers = world - 2;
    leader.peers = peer_ptrs;
    float vals[14], buf[14];
    for (uint32_t i = 0; i < vocab; i++) vals[i] = (float)i;
    memset(buf, 0, sizeof(buf));
    memcpy(buf, vals, (size_t)slice * sizeof(float));
    const uint32_t n1 = 1u == world - 1u ? last : slice;
    const uint32_t n2 = 2u == world - 1u ? last : slice;
    const uint32_t n3 = 3u == world - 1u ? last : slice;
    star_logits_peer lw1 = {worker1, vals + slice, n1, 0};
    star_logits_peer lw2 = {worker2, vals + 2u * slice, n2, 0};
    star_logits_peer lw3 = {worker3, vals + (world - 1u) * slice, n3, 0};
    pthread_t t1, t2, t3;
    assert(pthread_create(&t1, NULL, star_logits_run, &lw1) == 0);
    assert(pthread_create(&t2, NULL, star_logits_run, &lw2) == 0);
    assert(pthread_create(&t3, NULL, star_logits_run, &lw3) == 0);
    assert(ds4_tp_leader_recv_logits_slices(&leader, buf, slice, last));
    assert(pthread_join(t1, NULL) == 0 && pthread_join(t2, NULL) == 0 &&
           pthread_join(t3, NULL) == 0);
    assert(lw1.ok && lw2.ok && lw3.ok);
    assert(!memcmp(buf, vals, (size_t)vocab * sizeof(float)));
    close(cf[0][0]); close(cf[0][1]); close(df[0][0]); close(df[0][1]);
    close(cf[1][0]); close(cf[1][1]); close(df[1][0]); close(df[1][1]);
    close(cf[2][0]); close(cf[2][1]); close(df[2][0]); close(df[2][1]);
}

typedef struct {
    ds4_tp *tp;
    const ds4_tp_identity *id;
    char err[256];
    int ok;
} hello_side;

static void *hello_exchange_run(void *ud) {
    hello_side *s = ud;
    s->ok = tp_hello_exchange(s->tp, s->id, tp_hello_schedule_for_model(s->id->model_id),
                              0, s->err, sizeof(s->err));
    return NULL;
}

static void check_tp_world_adoption(void) {
    ds4_tp_identity id = {.gguf_bytes = 1024, .model_id = 7,
                          .n_layer = 1, .n_embd = 64, .n_vocab = 128,
                          .quant_bits = 16, .ctx_size = 4096,
                          .gate_slot_start = 0, .gate_slot_step = 1,
                          .gates_per_token = 1,
                          .gate_slot_mask = {1}};
    ds4_tp_options lopt = {.role = DS4_TP_LEADER,
                           .transport = DS4_TP_TRANSPORT_TCP,
                           .workers = 4};
    ds4_tp_options wopt = {.role = DS4_TP_WORKER,
                           .transport = DS4_TP_TRANSPORT_TCP};
    int cf[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf) == 0);
    ds4_tp leader = {.opt = lopt, .control_fd = cf[0], .rank = 0, .world = 4,
                     .n_peers = 0};
    ds4_tp worker = {.opt = wopt, .control_fd = cf[1], .rank = 1, .world = 0};
    hello_side hs = {&worker, &id, {0}, 0};
    pthread_t th;
    assert(pthread_create(&th, NULL, hello_exchange_run, &hs) == 0);
    char err[256] = "";
    const ds4_tp_hello_schedule schedule = tp_hello_schedule_for_model(id.model_id);
    assert(tp_hello_exchange(&leader, &id, schedule, 0, err, sizeof(err)));
    assert(pthread_join(th, NULL) == 0 && hs.ok);
    assert(leader.world == 4 && leader.rank == 0);
    assert(worker.world == 4 && worker.rank == 1);
    close(cf[0]); close(cf[1]);

    int cf2[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, cf2) == 0);
    ds4_tp_options wopt2 = {.role = DS4_TP_WORKER,
                            .transport = DS4_TP_TRANSPORT_TCP,
                            .workers = 2};
    ds4_tp leader2 = {.opt = lopt, .control_fd = cf2[0], .rank = 0, .world = 4,
                      .n_peers = 0};
    ds4_tp worker2 = {.opt = wopt2, .control_fd = cf2[1], .rank = 1, .world = 2};
    hello_side hs2 = {&worker2, &id, {0}, 0};
    assert(pthread_create(&th, NULL, hello_exchange_run, &hs2) == 0);
    memset(err, 0, sizeof(err));
    assert(!tp_hello_exchange(&leader2, &id, schedule, 0, err, sizeof(err)));
    assert(pthread_join(th, NULL) == 0 && !hs2.ok);
    assert(strstr(err, "world mismatch") && strstr(hs2.err, "world mismatch"));
    close(cf2[0]); close(cf2[1]);
}

static void check_tp_transport_report(void) {
    ds4_tp peer = {.rdma_active = true};
    ds4_tp *peers[1] = {&peer};
    ds4_tp leader = {.rdma_active = true, .n_peers = 1, .peers = peers};
    assert(ds4_tp_is_rdma(&leader));
    peer.rdma_active = false;
    assert(!ds4_tp_is_rdma(&leader));
    leader.rdma_active = false;
    assert(!ds4_tp_is_rdma(&leader));
}

typedef struct {
    uint32_t layer_start;
    uint32_t layer_end;
    int has_output;
} test_pp_worker;
extern int ds4_dist_test_plan_route(
        const test_pp_worker *workers, uint32_t n,
        uint32_t local_start, uint32_t local_end, uint32_t n_layers,
        uint32_t *path, uint32_t *path_len, uint32_t *missing);

extern void ds4_dist_test_restore_routes(bool pp3, bool output_first, ds4_restore_route_snapshot snapshots[5]);
extern bool ds4_dist_test_pinned_restore_route(ds4_restore_route_snapshot snapshots[7]);

static void check_restore_routes(bool pp3, bool output_first) {
    ds4_restore_route_snapshot route[5];
    ds4_dist_test_restore_routes(pp3, output_first, route);
    for (unsigned i = 0; i < 5; i++) assert(!route[i].busy);
    const unsigned last = pp3 ? 1u : 0u;
    assert(route[0].generation == 0 && route[0].count == 0);
    assert(route[1].generation == 1 && route[1].count == (pp3 ? 0u : 1u));
    assert(route[2].generation == last + 1u && route[2].count == last + 1u);
    assert(route[3].generation == route[2].generation + 1u && route[3].count == 0);
    assert(route[4].generation == route[3].generation + 1u && route[4].count == last + 1u);
    for (unsigned i = 0; i <= last; i++) {
        const ds4_restore_route_rank *a = &route[2].ranks[i], *b = &route[4].ranks[i];
        assert(a->first_layer == 60u + i && a->last_layer == (i == last ? 61u : 60u));
        assert(a->has_output == (i == last));
        assert(a->first_layer == b->first_layer && a->last_layer == b->last_layer && a->has_output == b->has_output);
        assert(a->registration_tag && b->registration_tag &&
               (a->registration_tag == b->registration_tag) == (i != last));
    }
}

static void check_pinned_restore_route(void) {
    ds4_restore_route_snapshot route[7];
    assert(ds4_dist_test_pinned_restore_route(route));
    assert(route[0].generation == 2 && route[0].count == 2);
    assert(route[1].generation == 3 && route[1].count == 2);
    for (unsigned i = 0; i < 2; i++)
        assert(route[0].ranks[i].registration_tag == route[1].ranks[i].registration_tag);
    assert(route[2].generation == 3 && route[2].count == 1);
    assert(route[2].ranks[0].first_layer == 60 && route[2].ranks[0].last_layer == 61 &&
           route[2].ranks[0].has_output);
    assert(route[3].generation == 4 && route[3].count == 1 &&
           route[3].ranks[0].registration_tag == route[2].ranks[0].registration_tag);
    assert(route[4].generation == 5 && route[4].count == 0);
    assert(route[5].busy && route[5].generation == 0 && route[5].count == 0);
    assert(route[6].generation == 6 && route[6].count == 2 &&
           route[6].ranks[0].registration_tag == route[0].ranks[0].registration_tag &&
           route[6].ranks[1].registration_tag != route[0].ranks[1].registration_tag);
    for (unsigned i = 0; i < 7; i++) assert(route[i].busy == (i == 5));
}

static void check_pp_even_split(void) {
    const uint32_t n_layers = 32;
    test_pp_worker w[4] = {
        {.layer_start = 8,  .layer_end = 15, .has_output = 0},
        {.layer_start = 16, .layer_end = 23, .has_output = 0},
        {.layer_start = 24, .layer_end = 31, .has_output = 1},
        {.layer_start = 0,  .layer_end = 7,  .has_output = 0},
    };
    uint32_t path[4], missing = 0;
    uint32_t path_len = 0;
    assert(ds4_dist_test_plan_route(w, 4, 0, 7, n_layers,
                                    path, &path_len, &missing));
    assert(path_len == 3);
    assert(path[0] == 0 && path[1] == 1 && path[2] == 2);
}

static void check_pp_overlap_split(void) {
    const uint32_t n_layers = 24;
    test_pp_worker w[3] = {
        {.layer_start = 6,  .layer_end = 17, .has_output = 0},
        {.layer_start = 18, .layer_end = 23, .has_output = 1},
        {.layer_start = 0,  .layer_end = 5,  .has_output = 0},
    };
    uint32_t path[3], missing = 0;
    uint32_t path_len = 0;
    assert(ds4_dist_test_plan_route(w, 3, 0, 5, n_layers,
                                    path, &path_len, &missing));
    assert(path_len == 2);
    assert(path[0] == 0 && path[1] == 1);
}

static void check_pp_missing_coverage(void) {
    const uint32_t n_layers = 24;
    test_pp_worker w[3] = {
        {.layer_start = 6,  .layer_end = 9,  .has_output = 0},
        {.layer_start = 12, .layer_end = 23, .has_output = 1},
        {.layer_start = 0,  .layer_end = 5,  .has_output = 0},
    };
    uint32_t path[3], missing = 0;
    uint32_t path_len = 0;
    assert(!ds4_dist_test_plan_route(w, 3, 0, 5, n_layers,
                                     path, &path_len, &missing));
    assert(missing == 10);
}

static void check_pp_final_no_output(void) {
    const uint32_t n_layers = 16;
    test_pp_worker w[2] = {
        {.layer_start = 4,  .layer_end = 15, .has_output = 0},
        {.layer_start = 0,  .layer_end = 3,  .has_output = 0},
    };
    uint32_t path[2], missing = 0;
    uint32_t path_len = 0;
    assert(ds4_dist_test_plan_route(w, 2, 0, 3, n_layers,
                                    path, &path_len, &missing));
    assert(path_len == 1 && path[0] == 0);
}

uint8_t *ds4_dist_test_work_frame(uint32_t layer_start, uint32_t layer_end, uint32_t next_end,
                                  const int *tokens, uint32_t n_tokens,
                                  const ds4_vision_span *images, size_t image_count, uint32_t *bytes);
int ds4_dist_test_split_images(const void *payload, uint32_t bytes, uint32_t ctx, uint32_t *body,
                               ds4_vision_span **spans, uint32_t *count, char *err, size_t errlen);
size_t ds4_dist_test_stage_images(bool family_spans, const ds4_vision_span *images, size_t image_count);
int ds4_dist_test_run_worker(const uint8_t *frame, uint32_t bytes, bool family_spans,
                         uint32_t layer_start, uint32_t layer_end,
                         char *msg, size_t msglen, size_t *bound_after);
uint8_t *ds4_dist_test_forward(const int *tokens, uint32_t n_tokens,
                               const ds4_vision_span *images, size_t image_count, uint32_t *bytes);
int ds4_dist_test_stage_join(FILE **shard_fps, const uint32_t *ends, uint32_t count, uint32_t rows, FILE *out,
                             char *err, size_t errlen);
int ds4_dist_test_stage_split(FILE *in, uint64_t bytes, const uint32_t *ends, uint32_t count, uint32_t rows,
                              FILE **shard_fps, char *err, size_t errlen);
void ds4_dist_test_settle_logits(float *logits, uint32_t vocab, bool unknown);
int ds4_dist_test_coordinator_session(int listen_port, uint32_t layer_end, uint32_t *local_start,
                                      uint32_t *local_end);
int ds4_dist_test_hello_kv(uint32_t model_id, uint32_t worker_bits, bool *accepted, bool *joined,
                            char *err, size_t errlen);

enum { PP_FLAGS_WORD = 13, PP_TABLE_BYTES = (1 + 2 * 5) * 4 };

static uint32_t pp_flags(const uint8_t *frame) {
    uint32_t flags = 0;
    memcpy(&flags, frame + PP_FLAGS_WORD * sizeof(uint32_t), sizeof(flags));
    return ntohl(flags);
}

static void pp_check_table(const uint8_t *frame, uint32_t bytes, uint32_t body_want,
                           const ds4_vision_span *spans) {
    char err[128];
    uint32_t body = 0, count = 0;
    ds4_vision_span *got = NULL;
    assert(ds4_dist_test_split_images(frame, bytes, 64, &body, &got, &count, err, sizeof(err)) == 0);
    assert(body == body_want && count == 2);
    for (uint32_t i = 0; i < 2; i++) {
        assert(got[i].token_start == spans[i].token_start);
        assert(got[i].embedding.token_count == spans[i].embedding.token_count);
        assert(got[i].embedding.layout == spans[i].embedding.layout);
        assert(got[i].embedding.grid_width == spans[i].embedding.grid_width);
        assert(got[i].embedding.grid_height == spans[i].embedding.grid_height);
        assert(got[i].embedding.data == NULL);
    }
    free(got);
}

static struct {
    size_t binds, count;
    ds4_vision_span spans[2];
} g_pp_bound;

static void pp_record_images(ds4_session *s, const ds4_vision_span *images, size_t image_count) {
    if (ds4_family_hy4.session.sync_images) ds4_family_hy4.session.sync_images(s, images, image_count);
    if (!image_count) return;
    g_pp_bound.binds++;
    g_pp_bound.count = image_count;
    memset(g_pp_bound.spans, 0, sizeof(g_pp_bound.spans));
    memcpy(g_pp_bound.spans, images, (image_count < 2 ? image_count : 2) * sizeof(*images));
}

static void check_pp_image_table(void) {
    const int tokens[] = {5, 9, 9, 9, 9, 6};
    float rows[4] = {1, 2, 3, 4};
    char err[128];
    uint32_t plain = 0, with = 0, body = 0, count = 0;
    ds4_vision_span *got = NULL;

    uint8_t *plain_frame = ds4_dist_test_work_frame(10, 20, 30, tokens, 6, NULL, 0, &plain);
    assert(plain_frame);
    assert(ds4_dist_test_split_images(plain_frame, plain, 64, &body, &got, &count, err, sizeof(err)) == 0);
    assert(body == plain && count == 0 && !got);
    assert(pp_flags(plain_frame) == 1u);

    ds4_vision_span spans[2];
    memset(spans, 0, sizeof(spans));
    spans[0].token_start = 1;
    spans[0].embedding = (ds4_vision_embedding){.data = rows, .token_count = 2, .layout = 1,
                                                .grid_width = 2, .grid_height = 1, .width = 28};
    spans[1].token_start = 3;
    spans[1].embedding = (ds4_vision_embedding){.data = rows, .token_count = 2, .grid_width = 1,
                                                .grid_height = 2, .height = 28};
    uint8_t *frame = ds4_dist_test_work_frame(10, 20, 30, tokens, 6, spans, 2, &with);
    assert(frame && with == plain + PP_TABLE_BYTES);
    assert(pp_flags(frame) == (1u | 0x400u));
    assert(memcmp(frame, plain_frame, PP_FLAGS_WORD * sizeof(uint32_t)) == 0);
    assert(memcmp(frame + (PP_FLAGS_WORD + 1) * sizeof(uint32_t), plain_frame + (PP_FLAGS_WORD + 1) * sizeof(uint32_t),
                  plain - (PP_FLAGS_WORD + 1) * sizeof(uint32_t)) == 0);
    pp_check_table(frame, with, plain, spans);
    assert(ds4_dist_test_split_images(frame, with, 4, &body, &got, &count, err, sizeof(err)) != 0 && !got);
    assert(ds4_dist_test_split_images(frame, with - 4u, 64, &body, &got, &count, err, sizeof(err)) != 0 && !got);

    ds4_family_ops hy4 = ds4_family_hy4;
    hy4.session.sync_images = pp_record_images;
    const ds4_family_ops *was = g_ds4_family;
    g_ds4_family = &hy4;
    memset(&g_pp_bound, 0, sizeof(g_pp_bound));
    assert(ds4_dist_test_stage_images(false, spans, 2) == 0);
    assert(ds4_dist_test_stage_images(hy4.stage.image_spans, spans, 2) == 2);
    memset(&g_pp_bound, 0, sizeof(g_pp_bound));

    char msg[160];
    size_t bound = 9;
    assert(ds4_dist_test_run_worker(frame, with, false, 10, 20, msg, sizeof(msg), &bound) == 1);
    assert(!strcmp(msg, "this model's pipeline stages take no image spans") && bound == 0);
    assert(g_pp_bound.binds == 0);
    assert(ds4_dist_test_run_worker(frame, with, hy4.stage.image_spans, 10, 20, msg, sizeof(msg), &bound) == 1);
    assert(strstr(msg, "requested layer slice 10:20 is not loaded") && bound == 0);
    assert(g_pp_bound.binds == 1 && g_pp_bound.count == 2);
    for (uint32_t i = 0; i < 2; i++) {
        const ds4_vision_span *b = &g_pp_bound.spans[i];
        assert(b->token_start == spans[i].token_start);
        assert(b->embedding.token_count == spans[i].embedding.token_count);
        assert(b->embedding.layout == spans[i].embedding.layout);
        assert(b->embedding.grid_width == spans[i].embedding.grid_width);
        assert(b->embedding.grid_height == spans[i].embedding.grid_height);
        assert(b->embedding.data == NULL);
    }
    assert(ds4_dist_test_run_worker(plain_frame, plain, hy4.stage.image_spans, 10, 20, msg, sizeof(msg), &bound) == 1);
    assert(strstr(msg, "requested layer slice 10:20 is not loaded") && bound == 0);
    assert(g_pp_bound.binds == 1);
    uint32_t head_bytes = 0;
    uint8_t *head = ds4_dist_test_work_frame(0, 20, 30, tokens, 6, spans, 2, &head_bytes);
    assert(head && ds4_dist_test_run_worker(head, head_bytes, hy4.stage.image_spans, 0, 20, msg, sizeof(msg), &bound) == 1);
    assert(!strcmp(msg, "image rows stay on the coordinator, the stage that holds layer 0"));
    assert(g_pp_bound.binds == 1);
    free(head);
    g_ds4_family = was;

    uint32_t passed_bytes = 0;
    uint8_t *passed = ds4_dist_test_forward(tokens, 6, spans, 2, &passed_bytes);
    assert(passed && passed_bytes == with);
    pp_check_table(passed, passed_bytes, plain, spans);
    free(passed);
    free(frame);

    spans[1].embedding.grid_height = 3;
    frame = ds4_dist_test_work_frame(10, 20, 30, tokens, 6, spans, 2, &with);
    assert(frame);
    assert(ds4_dist_test_split_images(frame, with, 64, &body, &got, &count, err, sizeof(err)) != 0 && !got);
    free(frame);
    spans[1].embedding.grid_height = 2;

    spans[1].token_start = 2;
    frame = ds4_dist_test_work_frame(10, 20, 30, tokens, 6, spans, 2, &with);
    assert(frame);
    assert(ds4_dist_test_split_images(frame, with, 64, &body, &got, &count, err, sizeof(err)) != 0 && !got);
    free(frame);
    free(plain_frame);
}

enum { STAGE_TAG = 0x7e57u, STAGE_STATE = 40u, STAGE_HEADER = 36u, STAGE_ROWS = 5u, STAGE_LAYERS = 8u };

static uint32_t stage_word(uint32_t il, uint32_t r) {
    return 0x51000000u | il << 8 | r;
}

static size_t stage_single(uint8_t *out) {
    for (uint32_t i = 0; i < STAGE_STATE; i++) out[i] = (uint8_t)(0xA0u + i);
    size_t at = STAGE_STATE;
    for (uint32_t il = 0; il < STAGE_LAYERS; il++)
        for (uint32_t r = 0; r < STAGE_ROWS; r++, at += 4) {
            const uint32_t w = stage_word(il, r);
            memcpy(out + at, &w, 4);
        }
    return at;
}

static FILE *stage_shard(uint32_t layer_start, uint32_t layer_end, uint8_t state_fill) {
    FILE *fp = tmpfile();
    assert(fp);
    const uint32_t h[9] = {0, 0, STAGE_TAG, 0, 0, 0, STAGE_ROWS, layer_start, layer_end};
    assert(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
    uint8_t state[STAGE_STATE];
    for (uint32_t i = 0; i < STAGE_STATE; i++) state[i] = state_fill ? state_fill : (uint8_t)(0xA0u + i);
    assert(fwrite(state, 1, sizeof(state), fp) == sizeof(state));
    for (uint32_t il = layer_start; il <= layer_end; il++)
        for (uint32_t r = 0; r < STAGE_ROWS; r++) {
            const uint32_t w = stage_word(il, r);
            assert(fwrite(&w, 1, 4, fp) == 4);
        }
    assert(fflush(fp) == 0);
    return fp;
}

static size_t stage_slurp(FILE *fp, uint8_t *out, size_t cap) {
    assert(fflush(fp) == 0 && fseeko(fp, 0, SEEK_SET) == 0);
    const size_t n = fread(out, 1, cap, fp);
    assert(fgetc(fp) == EOF);
    return n;
}

static void stage_join_matches_single(const uint32_t *ends, uint32_t count, const uint8_t *single, size_t bytes) {
    FILE *fps[STAGE_LAYERS];
    for (uint32_t i = 0; i < count; i++)
        fps[i] = stage_shard(i ? ends[i - 1] + 1u : 0, ends[i], i ? (uint8_t)(0x10u * i) : 0);
    FILE *out = tmpfile();
    char err[128] = "";
    assert(out && ds4_dist_test_stage_join(fps, ends, count, STAGE_ROWS, out, err, sizeof(err)) == 0);
    uint8_t got[2048];
    assert(stage_slurp(out, got, sizeof(got)) == bytes && memcmp(got, single, bytes) == 0);
    fclose(out);
    for (uint32_t i = 0; i < count; i++) fclose(fps[i]);
}

static void check_pp_stage_payload_split(void) {
    uint8_t single[2048];
    const size_t bytes = stage_single(single);
    const uint32_t two[2] = {2, 7}, three[3] = {0, 4, 7}, one[1] = {7};
    stage_join_matches_single(one, 1, single, bytes);
    stage_join_matches_single(two, 2, single, bytes);
    stage_join_matches_single(three, 3, single, bytes);

    const uint32_t moved[2] = {5, 7};
    FILE *in = tmpfile();
    assert(in && fwrite(single, 1, bytes, in) == bytes && fflush(in) == 0 && fseeko(in, 0, SEEK_SET) == 0);
    FILE *fps[2] = {NULL, NULL};
    char err[128] = "";
    assert(ds4_dist_test_stage_split(in, bytes, moved, 2, STAGE_ROWS, fps, err, sizeof(err)) == 0);
    for (uint32_t i = 0; i < 2; i++) {
        const uint32_t ls = i ? moved[i - 1] + 1u : 0, le = moved[i];
        uint8_t got[2048];
        const size_t n = stage_slurp(fps[i], got, sizeof(got));
        assert(n == STAGE_HEADER + STAGE_STATE + (size_t)(le - ls + 1u) * STAGE_ROWS * 4u);
        uint32_t h[9];
        memcpy(h, got, sizeof(h));
        assert(h[0] == DS4_SESSION_LAYER_PAYLOAD_MAGIC && h[1] == DS4_SESSION_LAYER_PAYLOAD_VERSION &&
               h[2] == STAGE_TAG && h[6] == STAGE_ROWS && h[7] == ls && h[8] == le);
        rewind(fps[i]);
        ds4_stage_shard_header parsed;
        uint64_t remaining = n;
        assert(ds4_stage_shard_read(fps[i], &parsed, &remaining, err, sizeof(err)) == 0 &&
               ds4_stage_shard_matches(&parsed, STAGE_TAG, STAGE_ROWS, ls, le) &&
               remaining == n - STAGE_HEADER);
        assert(memcmp(got + STAGE_HEADER, single, STAGE_STATE) == 0);
        assert(memcmp(got + STAGE_HEADER + STAGE_STATE, single + STAGE_STATE + (size_t)ls * STAGE_ROWS * 4u,
                      n - STAGE_HEADER - STAGE_STATE) == 0);
    }
    FILE *out = tmpfile();
    assert(out && ds4_dist_test_stage_join(fps, moved, 2, STAGE_ROWS, out, err, sizeof(err)) == 0);
    uint8_t back[2048];
    assert(stage_slurp(out, back, sizeof(back)) == bytes && memcmp(back, single, bytes) == 0);
    fclose(out);
    fclose(fps[0]);
    fclose(fps[1]);
    rewind(in);
    assert(ds4_dist_test_stage_split(in, bytes + 4u, moved, 2, STAGE_ROWS, fps, err, sizeof(err)) != 0);
    assert(strstr(err, "trailing bytes"));
    for (uint32_t i = 0; i < 2; i++) if (fps[i]) fclose(fps[i]);
    fclose(in);
}

static void check_pp_save_logits_behind(void) {
    float logits[6] = {1.0f, -2.0f, 0.5f, 3.0f, 0.0f, 7.0f};
    const float kept[6] = {1.0f, -2.0f, 0.5f, 3.0f, 0.0f, 7.0f};
    ds4_dist_test_settle_logits(logits, 6, false);
    assert(memcmp(logits, kept, sizeof(kept)) == 0);
    ds4_dist_test_settle_logits(logits, 6, true);
    for (uint32_t i = 0; i < 6; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &logits[i], sizeof(bits));
        assert(bits == 0x7fc00000u);
    }
}

static int free_local_port(void) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t len = sizeof(addr);
    assert(bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(getsockname(fd, (struct sockaddr *)&addr, &len) == 0);
    close(fd);
    return ntohs(addr.sin_port);
}

static void expect_pp_hello_kv(uint32_t model_id, uint32_t worker_bits, bool expected, const char *reason) {
    bool accepted = !expected, joined = !expected;
    char err[256] = "";
    assert(ds4_dist_test_hello_kv(model_id, worker_bits, &accepted, &joined, err, sizeof(err)) == 0);
    assert(accepted == expected);
    if (worker_bits) assert(joined == expected);
    if (reason) assert(strstr(err, reason));
}

static void check_pp_coordinator_session_route(void) {
    const char *const kv_settings[] = {NULL, "0", "true", "1"};
    for (size_t i = 0; i < sizeof(kv_settings) / sizeof(*kv_settings); i++) {
        const pid_t child = fork();
        assert(child >= 0);
        if (!child) {
            const char *kv = kv_settings[i];
            assert((kv ? setenv("DS4_HY4_KV_F32", kv, 1) : unsetenv("DS4_HY4_KV_F32")) == 0);
            assert(setenv("DS4_HY4_TOPK_RADIX", "0", 1) == 0);
            const uint64_t radix_bit = UINT64_C(1) << 46;
            assert((tp_split_flags(true) & radix_bit) != 0u);
            assert((tp_split_flags(false) & radix_bit) == 0u);
            const uint32_t same = i < 2u ? 16u : 32u, other = i < 2u ? 32u : 16u;
            expect_pp_hello_kv(DS4_VARIANT_HY4, same, true, NULL);
            expect_pp_hello_kv(DS4_VARIANT_HY4, other, false, "DS4_HY4_KV_F32");
            bool accepted = false, joined = false;
            char err[256] = "";
            assert(ds4_dist_test_hello_kv(DS4_VARIANT_HY4, same | (1u << 8),
                                         &accepted, &joined, err, sizeof(err)) != 0);
            assert(!accepted && !joined && strstr(err, "invalid HY4-Flash HELLO KV precision"));
            expect_pp_hello_kv(DS4_VARIANT_HY4, 0, false, "requires pipeline HELLO v2");
            expect_pp_hello_kv(DS4_VARIANT_FLASH, 0, true, NULL);
            _exit(0);
        }
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    uint32_t start = 99, end = 99;
    assert(ds4_dist_test_coordinator_session(free_local_port(), 20, &start, &end) == 0);
    assert(start == 0 && end == 20);
}

int ds4_dist_test_replay_images(const int *tokens, int n_tokens, int next_token, bool checkpoint_valid,
                                const ds4_vision_span *held, size_t held_count,
                                ds4_vision_replay_fn source, void *ud,
                                ds4_vision_identity *bound, size_t *bound_count, size_t *bound_after,
                                size_t *held_after, char *err, size_t errlen);
int ds4_dist_test_replay_restores(const int *tokens, int n_tokens, int next_token,
                                  const ds4_vision_span *held, size_t held_count,
                                  ds4_vision_replay_fn source, void *ud,
                                  size_t *bound_during, ds4_vision_identity *restored, size_t *held_after,
                                  size_t *bound_after, char *err, size_t errlen);

typedef struct {
    const ds4_vision_span *have;
    size_t count;
    int asked;
    bool corrupt;
} replay_source;

static bool replay_source_rows(void *ud, const ds4_vision_identity *id, ds4_vision_embedding *out,
                               char *err, size_t errlen) {
    replay_source *src = ud;
    src->asked++;
    for (size_t i = 0; i < src->count; i++) {
        const ds4_vision_embedding *e = &src->have[i].embedding;
        if (memcmp(e->fingerprint, id->fingerprint, sizeof(id->fingerprint)) != 0) continue;
        *out = *e;
        out->data = malloc((size_t)e->token_count * sizeof(float));
        memcpy(out->data, e->data, (size_t)e->token_count * sizeof(float));
        if (src->corrupt) out->fingerprint[3] ^= 1;
        return true;
    }
    snprintf(err, errlen, "not in the cache and not in the request");
    return false;
}

static void check_pp_replay_rebinds_images(void) {
    const int tokens[] = {5, 9, 9, 6, 9, 9, 9, 7};
    float rows[3] = {1, 2, 3};
    ds4_vision_span held[2];
    memset(held, 0, sizeof(held));
    held[0].token_start = 1;
    held[0].embedding = (ds4_vision_embedding){.data = rows, .token_count = 2, .fingerprint = {0x5a}};
    held[1].token_start = 4;
    held[1].embedding = (ds4_vision_embedding){.data = rows, .token_count = 3, .fingerprint = {0x6b}};
    ds4_vision_identity bound[8];
    size_t bound_count = 9, bound_after = 9, held_after = 9;
    char err[256];

    for (int valid = 1; valid >= 0; valid--) {
        replay_source src = {held, 2, 0, false};
        int rc = ds4_dist_test_replay_images(tokens, 8, 11, valid != 0, held, 2, replay_source_rows, &src,
                                             bound, &bound_count, &bound_after, &held_after, err, sizeof(err));
        assert(rc == 1 && strstr(err, "no prefill capacity"));
        assert(src.asked == 2 && bound_count == 2 && bound_after == 0 && held_after == 2);
        assert(bound[0].token_start == 1 && bound[0].token_count == 2 && bound[0].fingerprint[0] == 0x5a);
        assert(bound[1].token_start == 4 && bound[1].token_count == 3 && bound[1].fingerprint[0] == 0x6b);
    }

    replay_source missing = {held, 1, 0, false};
    int rc = ds4_dist_test_replay_images(tokens, 8, 11, true, held, 2, replay_source_rows, &missing,
                                         bound, &bound_count, &bound_after, &held_after, err, sizeof(err));
    assert(rc == 1 && bound_count == 0 && missing.asked == 2);
    assert(!strcmp(err, "image 2 of the replay at token 4: not in the cache and not in the request"));

    replay_source corrupt = {held, 2, 0, true};
    rc = ds4_dist_test_replay_images(tokens, 8, 11, true, held, 2, replay_source_rows, &corrupt,
                                     bound, &bound_count, &bound_after, &held_after, err, sizeof(err));
    assert(rc == 1 && bound_count == 0 && corrupt.asked == 1);
    assert(strstr(err, "do not match the image the session holds"));

    rc = ds4_dist_test_replay_images(tokens, 8, 11, true, held, 2, NULL, NULL,
                                     bound, &bound_count, &bound_after, &held_after, err, sizeof(err));
    assert(rc == 1 && bound_count == 0);
    assert(strstr(err, "has no source for their rows"));

    replay_source text = {held, 2, 0, false};
    rc = ds4_dist_test_replay_images(tokens, 8, 11, true, NULL, 0, replay_source_rows, &text,
                                     bound, &bound_count, &bound_after, &held_after, err, sizeof(err));
    assert(rc == 1 && strstr(err, "no prefill capacity") && text.asked == 0 && bound_count == 0);

    replay_source ok = {held, 2, 0, false};
    size_t during = 0;
    ds4_vision_identity restored[8];
    memset(restored, 0, sizeof(restored));
    rc = ds4_dist_test_replay_restores(tokens, 8, 11, held, 2, replay_source_rows, &ok,
                                       &during, restored, &held_after, &bound_after, err, sizeof(err));
    assert(rc == 0 && ok.asked == 2 && during == 2);
    assert(held_after == 2 && bound_after == 0);
    assert(restored[0].token_start == 1 && restored[0].token_count == 2 && restored[0].fingerprint[0] == 0x5a);
    assert(restored[1].token_start == 4 && restored[1].token_count == 3 && restored[1].fingerprint[0] == 0x6b);
}

enum {
    PP_CHUNK = 2048,
    PP_PREFIX = 4096,
    PP_FRONTIER = 6144,
    PP_PROMPT = 8192,
    PP_CAPTURE_PROMPT = 12288,
    PP_CAPTURE_RING = 4096,
    PP_TIMEOUT_SEC = 5,
    PP_RESET = 0x04u,
    PP_ACK_ONLY = 0x08u,
    PP_CAPTURES = 0x10u,
    PP_KEEP_SHARD = 0x80u,
    PP_CHECKED_FLAGS = PP_RESET | PP_ACK_ONLY | PP_CAPTURES | PP_KEEP_SHARD,
};

extern int ds4_dist_test_prefill(
        ds4_session *owner, const ds4_tokens *checkpoint, const ds4_tokens *prompt,
        uint32_t chunk, uint32_t keep_step, uint32_t keep_after, uint32_t stages,
        const int *fds,
        int (*eval)(ds4_session *, const int *, uint32_t, uint32_t, float *, char *, size_t),
        void (*before_frontier_wait)(ds4_session *),
        uint32_t capture_ring,
        int (*commit_captures)(ds4_session *, uint32_t, uint32_t, const float *),
        int (*save_local_shard)(ds4_session *, FILE *, uint32_t, uint32_t, char *, size_t),
        bool delayed_reconnect, int decode_token,
        float *logits, char *err, size_t errlen);
extern int ds4_dist_test_recv_work(int fd, uint32_t *pos, uint32_t *rows,
                                   uint32_t *flags, uint64_t *request, uint64_t *hash);
extern int ds4_dist_test_reply_work(int fd, uint32_t flags, uint32_t rows, uint64_t request,
                                    uint64_t hash, bool missing_prefix, float logit);
extern uint32_t ds4_dist_test_capture_prefill_rows(uint32_t rows, uint32_t chunk_cap, uint32_t ring);
extern bool ds4_dist_test_pending_route(bool unrelated_registration, bool replace_rank, bool new_timeline);
extern int ds4_dist_test_retained_shard(bool reset, bool restore, bool publish_b);
extern void ds4_dist_test_worker_session(ds4_engine *engine, ds4_session *owner, bool prefetch,
                                        void (*exercise)(void *, ds4_session *));
extern int ds4_dist_test_worker_load(void *fixture, const int fds[2], uint64_t request, int token,
                                    bool ordered, bool silent_probe, bool unsupported_probe,
                                    bool interrupt, void (*before_payload)(void *, ds4_session *));
extern int ds4_dist_test_worker_work(void *fixture, const int fds[2], uint64_t request,
                                    const int *prefix, uint32_t pos, int token, bool reset);

typedef struct {
    int fd;
    ds4_session *owner;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool release_ack;
    bool cold;
    bool began_save;
    uint64_t acknowledged_hash;
    bool saw_exact_frontier;
    bool capture_prefill;
    uint32_t capture_commits;
} pp_frontier;

typedef struct {
    uint32_t flags;
    uint64_t request;
    uint64_t hash;
} pp_work;

static pp_work pp_expect_work(int fd, uint32_t expected_pos, uint32_t expected_flags) {
    pp_work work;
    uint32_t pos, rows;
    assert(ds4_dist_test_recv_work(fd, &pos, &rows, &work.flags, &work.request, &work.hash) == 0);
    assert(pos == expected_pos && rows == PP_CHUNK);
    assert((work.flags & PP_CHECKED_FLAGS) == expected_flags);
    return work;
}

static void pp_reply_work(int fd, pp_work work, bool missing_prefix, float logit) {
    assert(ds4_dist_test_reply_work(fd, work.flags, PP_CHUNK, work.request, work.hash, missing_prefix, logit) == 0);
}

static void pp_release_frontier_ack(ds4_session *owner) {
    pp_frontier *f = owner->progress_ud;
    if (f->cold && ds4_session_pos(owner) == PP_FRONTIER) {
        char err[128];
        assert(!ds4_session_payload_begin(owner, err, sizeof(err)));
    }
    assert(pthread_mutex_lock(&f->mu) == 0);
    f->release_ack = true;
    assert(pthread_cond_signal(&f->cv) == 0);
    assert(pthread_mutex_unlock(&f->mu) == 0);
}

static void pp_record_frontier(void *ud, const char *event, int current, int total) {
    pp_frontier *f = ud;
    assert(total == PP_PROMPT);
    if (strcmp(event, "prefill_chunk") || current != PP_FRONTIER) return;
    f->saw_exact_frontier |= ds4_session_pos(f->owner) == current;
    if (!f->cold || f->began_save) return;
    assert(f->saw_exact_frontier);
    char err[128];
    ds4_session_payload_pending *pending = ds4_session_payload_begin(f->owner, err, sizeof(err));
    if (!pending) fprintf(stderr, "cold frontier deferred save: %s\n", err);
    assert(pending && ds4_session_payload_pending_tokens(pending) == current);
    assert(pthread_mutex_lock(&f->mu) == 0);
    assert(ds4_session_payload_pending_token_hash(pending) == f->acknowledged_hash);
    assert(pthread_mutex_unlock(&f->mu) == 0);
    ds4_session_payload_pending_free(pending);
    f->began_save = true;
}

static int pp_save_local_shard(ds4_session *owner, FILE *fp, uint32_t start, uint32_t end,
                               char *err, size_t errlen) {
    (void)err;
    (void)errlen;
    const int pos = ds4_session_pos(owner);
    assert(start == 0 && end == 0 && pos == PP_FRONTIER);
    return fwrite(&pos, sizeof(pos), 1, fp) == 1 ? 0 : 1;
}

static int pp_eval_local(ds4_session *owner, const int *tokens, uint32_t rows, uint32_t pos,
                         float *hidden, char *err, size_t errlen) {
    (void)err;
    (void)errlen;
    assert(ds4_session_pos(owner) == (int)pos);
    pp_frontier *f = owner->progress_ud;
    if (f && f->cold && pos == PP_FRONTIER) assert(f->began_save);
    if (f && f->capture_prefill && pos == PP_PROMPT + PP_CHUNK)
        assert(f->capture_commits == 1u);
    memset(hidden, 0, rows * sizeof(*hidden));
    ds4_session_slice_commit_timeline(owner, tokens, rows);
    if (f && !f->cold && !f->capture_prefill && pos == PP_FRONTIER)
        pp_release_frontier_ack(owner);
    return 0;
}

static void *pp_frontier_worker(void *ud) {
    pp_frontier *f = ud;
    if (f->cold) {
        pp_reply_work(f->fd, pp_expect_work(f->fd, 0, PP_RESET | PP_ACK_ONLY), false, 0.0f);
        pp_reply_work(f->fd, pp_expect_work(f->fd, PP_CHUNK, PP_ACK_ONLY), false, 0.0f);
    }
    const pp_work first = pp_expect_work(f->fd, PP_PREFIX, PP_ACK_ONLY | PP_KEEP_SHARD);
    struct timespec deadline;
    assert(clock_gettime(CLOCK_REALTIME, &deadline) == 0);
    deadline.tv_sec += PP_TIMEOUT_SEC;
    assert(pthread_mutex_lock(&f->mu) == 0);
    while (!f->release_ack)
        assert(pthread_cond_timedwait(&f->cv, &f->mu, &deadline) == 0);
    pp_reply_work(f->fd, first, false, 0.0f);
    f->acknowledged_hash = first.hash;
    assert(pthread_mutex_unlock(&f->mu) == 0);
    pp_reply_work(f->fd, pp_expect_work(f->fd, PP_FRONTIER, PP_KEEP_SHARD), false, 0.0f);
    return NULL;
}

static void *pp_error_worker(void *ud) {
    const int fd = *(const int *)ud;
    const pp_work first = pp_expect_work(fd, PP_PREFIX, PP_ACK_ONLY);
    const pp_work second = pp_expect_work(fd, PP_FRONTIER, 0);
    assert(second.request == first.request + 1);
    pp_reply_work(fd, first, true, 0.0f);
    return NULL;
}

static void *pp_replay_worker(void *ud) {
    const int fd = *(const int *)ud;
    for (uint32_t pos = 0; pos < PP_PROMPT; pos += PP_CHUNK) {
        uint32_t flags = pos == 0 ? PP_RESET : 0;
        if (pos + PP_CHUNK < PP_PROMPT) flags |= PP_ACK_ONLY;
        pp_reply_work(fd, pp_expect_work(fd, pos, flags), false, 0.0f);
    }
    return NULL;
}

static void *pp_optional_replay_worker(void *ud) {
    const int fd = *(const int *)ud;
    char byte;
    const ssize_t n = recv(fd, &byte, sizeof(byte), MSG_PEEK);
    assert(n >= 0);
    return n == 0 ? NULL : pp_replay_worker(ud);
}

static void *pp_capture_worker(void *ud) {
    const int fd = *(const int *)ud;
    const pp_work first = pp_expect_work(fd, PP_PREFIX, PP_ACK_ONLY);
    const pp_work second = pp_expect_work(fd, PP_FRONTIER, PP_ACK_ONLY);
    pp_reply_work(fd, first, false, 1.0f);
    pp_reply_work(fd, second, false, 2.0f);
    pp_reply_work(fd, pp_expect_work(fd, PP_PROMPT, PP_CAPTURES), false, 3.0f);
    pp_reply_work(fd, pp_expect_work(fd, PP_PROMPT + PP_CHUNK, PP_CAPTURES), false, 4.0f);
    return NULL;
}

static int pp_capture_commit(ds4_session *owner, uint32_t pos, uint32_t rows, const float *remote) {
    pp_frontier *f = owner->progress_ud;
    assert(f->capture_prefill && f->capture_commits < 2u);
    assert(pos == PP_PROMPT + f->capture_commits * PP_CHUNK && rows == PP_CHUNK);
    assert(ds4_session_pos(owner) == (int)(pos + rows));
    const float expected = 3.0f + (float)f->capture_commits;
    for (uint32_t i = 0; i < rows; i++) assert(remote[i] == expected);
    f->capture_commits++;
    return 0;
}

static void pp_prefill_socketpair(int fds[2]) {
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    const struct timeval tv = {.tv_sec = PP_TIMEOUT_SEC};
    for (int i = 0; i < 2; i++) {
#ifdef SO_NOSIGPIPE
        const int no_sigpipe = 1;
        assert(setsockopt(fds[i], SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe)) == 0);
#endif
        assert(setsockopt(fds[i], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);
        assert(setsockopt(fds[i], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0);
    }
}

typedef enum {
    PP_FRONTIER_ACK,
    PP_COLD_FRONTIER_SAVE,
    PP_REPLACE_REGISTERED_HOP,
    PP_RECONNECT_SINGLE_HOP,
    PP_CAPTURE_TAIL,
    PP_IMAGE_REWIND_ZERO,
    PP_IMAGE_REWIND_RETAINED,
    PP_TEXT_ROUTE_LOST,
    PP_IMAGE_ROUTE_LOST,
} pp_prefill_case;

static void check_pp_prefill_case(pp_prefill_case scenario) {
    const bool delayed = scenario == PP_RECONNECT_SINGLE_HOP;
    const bool image_route_lost = scenario == PP_IMAGE_ROUTE_LOST;
    const bool decode = image_route_lost || scenario == PP_TEXT_ROUTE_LOST;
    const bool replace = scenario == PP_REPLACE_REGISTERED_HOP;
    const bool retry = delayed || replace;
    const bool retained_image = scenario == PP_IMAGE_REWIND_RETAINED;
    const bool rewound_image = retained_image || scenario == PP_IMAGE_REWIND_ZERO;
    const bool capture = scenario == PP_CAPTURE_TAIL;
    const bool cold = scenario == PP_COLD_FRONTIER_SAVE;
    const bool frontier = cold || scenario == PP_FRONTIER_ACK;
    const uint32_t prompt_len = capture ? PP_CAPTURE_PROMPT : PP_PROMPT;
    int active[2], spare[2] = {-1, -1};
    pp_prefill_socketpair(active);
    if (retry || decode) pp_prefill_socketpair(spare);
    const int fds[] = {active[0], spare[0]};

    ds4_engine *engine = calloc(1, sizeof(*engine));
    ds4_session *owner = calloc(1, sizeof(*owner));
    assert(engine && owner);
    engine->backend = DS4_BACKEND_CPU;
    engine->vocab.n_vocab = (int)DS4_N_VOCAB;
    owner->engine = engine;
    owner->prefill_cap = PP_CHUNK;
    owner->ctx_size = (int)prompt_len + 1;
    int tokens[PP_CAPTURE_PROMPT] = {0};
    const ds4_vision_span image = {.token_start = 1, .embedding.token_count = 2};
    const ds4_tokens prompt = { .v = tokens, .len = (int)prompt_len, .cap = PP_CAPTURE_PROMPT };
    const int prefix_len = decode ? (int)prompt_len - 1 : PP_PREFIX;
    const ds4_tokens checkpoint = { .v = tokens, .len = prefix_len, .cap = prefix_len };
    if (!cold) ds4_session_slice_commit_timeline(owner, checkpoint.v, (uint32_t)checkpoint.len);
    if (rewound_image || image_route_lost) ds4_session_set_test_images(owner, &image, 1);
    if (rewound_image) {
        const int pos = retained_image ? 4 : 0;
        assert(ds4_session_rewind(owner, pos) ==
               (retained_image ? DS4_REWIND_FROM_ZERO : DS4_REWIND_KEPT));
        assert(!ds4_session_checkpoint_valid(owner));
        if (retained_image) {
            ds4_vision_identity identity;
            assert(ds4_session_pos(owner) == pos &&
                   ds4_session_vision_identity_at(owner, 0, &identity) &&
                   identity.token_start == 1 && identity.token_count == 2);
        }
        tokens[3] = 1;
    }

    pp_frontier f = {
        .fd = active[1],
        .owner = owner,
        .mu = PTHREAD_MUTEX_INITIALIZER,
        .cv = PTHREAD_COND_INITIALIZER,
        .cold = cold,
        .capture_prefill = capture,
    };
    pthread_t first, second;
    if (decode) {
        assert(pthread_create(&second, NULL, pp_optional_replay_worker, &spare[1]) == 0);
    } else if (retry) {
        assert(pthread_create(&first, NULL, pp_error_worker, &active[1]) == 0);
        assert(pthread_create(&second, NULL, pp_replay_worker, &spare[1]) == 0);
    } else if (capture) {
        ds4_session_set_progress(owner, NULL, &f);
        assert(pthread_create(&first, NULL, pp_capture_worker, &active[1]) == 0);
    } else if (rewound_image) {
        assert(pthread_create(&first, NULL, pp_replay_worker, &active[1]) == 0);
    } else {
        ds4_session_set_progress(owner, pp_record_frontier, &f);
        assert(pthread_create(&first, NULL, pp_frontier_worker, &f) == 0);
    }
    float logits[] = {-1.0f, -1.0f};
    owner->logits = logits;
    char err[256] = {0};
    const int rc = ds4_dist_test_prefill(owner, cold || rewound_image ? NULL : &checkpoint, &prompt, PP_CHUNK,
                                        frontier ? PP_CHUNK : 0, PP_PREFIX,
                                        replace ? 3 : 2, fds,
                                        pp_eval_local, frontier ? pp_release_frontier_ack : NULL,
                                        capture ? PP_CAPTURE_RING : 0, capture ? pp_capture_commit : NULL,
                                        cold ? pp_save_local_shard : NULL, delayed,
                                        decode ? tokens[prefix_len] : -1, logits, err, sizeof(err));
    if (image_route_lost) {
        assert(rc != 0 && strcmp(err, "distributed checkpoint replay needs the original image rows") == 0);
        assert(logits[0] == -1.0f && logits[1] == -1.0f && ds4_session_pos(owner) == prefix_len);
        assert(shutdown(spare[0], SHUT_WR) == 0);
    } else {
        if (rc != 0) fprintf(stderr, "pipeline request: %s\n", err);
        const float expected = capture ? 4.0f : 0.0f;
        assert(rc == 0 && logits[0] == expected && logits[1] == expected &&
               ds4_session_pos(owner) == (int)prompt_len);
        if (rewound_image) assert(ds4_session_vision_identity_count(owner) == 0);
    }
    assert(!owner->distributed);
    if (!decode) assert(ds4_session_sync_start(owner) == (cold || retry || rewound_image ? 0 : PP_PREFIX));
    if (!decode) assert(pthread_join(first, NULL) == 0);
    if (retry || decode) assert(pthread_join(second, NULL) == 0);
    else if (capture) assert(f.capture_commits == 2u);
    else if (frontier) assert(f.saw_exact_frontier && (!cold || f.began_save));
    assert(pthread_cond_destroy(&f.cv) == 0);
    assert(pthread_mutex_destroy(&f.mu) == 0);
    close(active[0]); close(active[1]);
    if (retry || decode) { close(spare[0]); close(spare[1]); }
    ds4_session_set_test_images(owner, NULL, 0);
    ds4_tokens_free(&owner->checkpoint);
    kv_cache_free(&owner->cpu_cache);
    free(owner);
    free(engine);
}

static void check_pp_prefill(void) {
    assert(unsetenv("DS4_DIST_DISABLE_PREFILL_PIPELINE") == 0);
    assert(unsetenv("DS4_DIST_DISABLE_PREFILL_ACK_ONLY") == 0);
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape.n_embd = g_ds4_shape.n_hc = 1;
    g_ds4_shape.n_vocab = 2;
    g_ds4_shape.n_head_dim = g_ds4_shape.n_indexer_head_dim = 1;
    check_pp_prefill_case(PP_REPLACE_REGISTERED_HOP);
    check_pp_prefill_case(PP_RECONNECT_SINGLE_HOP);
    check_pp_prefill_case(PP_FRONTIER_ACK);
    check_pp_prefill_case(PP_COLD_FRONTIER_SAVE);
    check_pp_prefill_case(PP_IMAGE_REWIND_ZERO);
    check_pp_prefill_case(PP_IMAGE_REWIND_RETAINED);
    check_pp_prefill_case(PP_TEXT_ROUTE_LOST);
    check_pp_prefill_case(PP_IMAGE_ROUTE_LOST);
    assert(setenv("DS4_DIST_ENABLE_CAPTURE_PREFILL_PIPELINE", "1", 1) == 0);
    check_pp_prefill_case(PP_CAPTURE_TAIL);
    assert(unsetenv("DS4_DIST_ENABLE_CAPTURE_PREFILL_PIPELINE") == 0);
    g_ds4_shape = saved_shape;
}

static void check_pp_capture_prefill_threshold(void) {
    const char *enable = "DS4_DIST_ENABLE_CAPTURE_PREFILL_PIPELINE";
    const char *disable = "DS4_DIST_DISABLE_PREFILL_PIPELINE";
    assert(unsetenv(enable) == 0);
    assert(ds4_dist_test_capture_prefill_rows(10240, 4096, 2048) == 0);
    assert(setenv(enable, "1", 1) == 0);
    assert(ds4_dist_test_capture_prefill_rows(8192, 4096, 2048) == 0);
    assert(ds4_dist_test_capture_prefill_rows(10239, 4096, 2048) == 0);
    assert(ds4_dist_test_capture_prefill_rows(10240, 4096, 2048) == 8192);
    assert(ds4_dist_test_capture_prefill_rows(10241, 4096, 2048) == 8192);
    assert(setenv(disable, "0", 1) == 0);
    assert(ds4_dist_test_capture_prefill_rows(10240, 4096, 2048) == 0);
    assert(unsetenv(disable) == 0);
    assert(unsetenv(enable) == 0);
}

#define STAGE_RUN_ID "00000000000000000000000000000001"

static void check_pp_worker_restore(bool prefetch, bool refuse_staging);
static const struct stat *owned_stage_dir;

static void check_staged_payload(ds4_session *s, bool anonymous) {
    ds4_session_payload_file staged = {0};
    char err[128], path[PATH_MAX] = "";
    assert(ds4_session_stage_payload(s, &staged, err, sizeof(err)) == 0);
    assert(staged.bytes > 0 && (staged.stream != NULL) == anonymous && (staged.path == NULL) == anonymous);
    struct stat st;
    if (anonymous) {
        assert(fstat(fileno(staged.stream), &st) == 0 && st.st_nlink == 0);
        assert(owned_stage_dir && st.st_dev == owned_stage_dir->st_dev);
    } else {
        static const char prefix[] = "/tmp/ds4-session-payload.";
        const int n = snprintf(path, sizeof(path), "%s", staged.path);
        assert(n > 0 && (size_t)n < sizeof(path) && !strncmp(path, prefix, sizeof(prefix) - 1));
        assert(stat(path, &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size == staged.bytes);
    }
    FILE *expected = tmpfile(), *copied = tmpfile();
    assert(expected && copied && ds4_session_save_payload(s, expected, err, sizeof(err)) == 0);
    assert((uint64_t)ftello(expected) == staged.bytes);
    assert(ds4_session_write_staged_payload(&staged, copied, err, sizeof(err)) == 0);
    assert(fseeko(expected, 0, SEEK_SET) == 0 && fseeko(copied, 0, SEEK_SET) == 0);
    for (uint64_t i = 0; i < staged.bytes; i++) {
        const int byte = fgetc(expected);
        assert(byte != EOF && fgetc(copied) == byte);
    }
    assert(fgetc(copied) == EOF && !ferror(copied));
    assert(fclose(expected) == 0 && fclose(copied) == 0);
    ds4_session_payload_file_free(&staged);
    assert(!staged.stream && !staged.path && !staged.bytes);
    if (path[0]) assert(access(path, F_OK) == -1 && errno == ENOENT);
}

static void check_refused_staging(ds4_session *s, const char *trace) {
    char file[PATH_MAX], saved[PATH_MAX];
    const int file_len = snprintf(file, sizeof(file), "%s/restore-proof-%ld.jsonl", trace, (long)getpid());
    const int saved_len = snprintf(saved, sizeof(saved), "%s.receipt", trace);
    assert(file_len > 0 && (size_t)file_len < sizeof(file) &&
           saved_len > 0 && (size_t)saved_len < sizeof(saved));
    assert(rename(file, saved) == 0 && rmdir(trace) == 0 && mkdir(trace, 0700) == 0);
    assert(rename(saved, file) == 0);
    FILE *ordinary = tmpfile();
    assert(ordinary && fclose(ordinary) == 0);
    ds4_session_payload_file staged = {0};
    char err[128] = "";
    assert(ds4_session_stage_payload(s, &staged, err, sizeof(err)) != 0 && err[0]);
    assert(!staged.stream && !staged.path && !staged.bytes);
    check_pp_worker_restore(false, true);
    check_pp_worker_restore(true, true);
}

static void staged_payload_child(const char *trace, bool fail_trace) {
    struct stat trace_dir;
    assert(unsetenv("DS4_RESTORE_DIAG_RUN_ID") == 0 && unsetenv("DS4_RESTORE_DIAG_DIR") == 0 &&
           unsetenv("DS4_RESTORE_DIAG_PARENT_PID") == 0);
    if (trace) {
        assert(setenv("DS4_RESTORE_DIAG_RUN_ID", STAGE_RUN_ID, 1) == 0);
        assert(setenv("DS4_RESTORE_DIAG_DIR", trace, 1) == 0);
        char parent[32];
        const int n = snprintf(parent, sizeof(parent), "%ld", (long)getppid());
        assert(n > 0 && (size_t)n < sizeof(parent) && setenv("DS4_RESTORE_DIAG_PARENT_PID", parent, 1) == 0);
        assert(stat(trace, &trace_dir) == 0);
        owned_stage_dir = &trace_dir;
    }
    assert(ds4_restore_diag_init());
    assert(ds4_restore_diag_owned_launch() == (trace != NULL));
    assert(ds4_restore_diag_enabled() == (trace != NULL));
    g_ds4_shape = (ds4_shape){.family = DS4_MODEL_FAMILY_DEEPSEEK4, .variant = DS4_VARIANT_FLASH,
                              .n_layer = 1, .n_vocab = 8, .n_head_dim = 4, .n_swa = 8};
    g_ds4_family = &ds4_family_deepseek4;
    g_ds4_compress_ratios[0] = 0;
    ds4_engine *engine = calloc(1, sizeof(*engine));
    ds4_session *s = calloc(1, sizeof(*s));
    assert(engine && s);
    engine->backend = DS4_BACKEND_CPU;
    s->engine = engine;
    s->ctx_size = 8;
    s->prefill_cap = 1;
    s->checkpoint_valid = true;
    float logits[8] = {0};
    s->logits = logits;
    kv_cache_init(&s->cpu_cache, 8, 0);
    if (trace) {
        assert(ds4_restore_diag_bind(STAGE_RUN_ID "-store-b", 0));
        ds4_restore_diag_note("\"kind\":\"stage-fixture\"");
        check_staged_payload(s, true);
        if (fail_trace) {
            ds4_restore_diag_fail();
            ds4_restore_diag_unbind();
        } else {
            ds4_restore_diag_unbind();
            assert(ds4_restore_diag_seal());
        }
        assert(!ds4_restore_diag_enabled() && ds4_restore_diag_owned_launch());
        check_staged_payload(s, true);
        check_pp_worker_restore(false, false);
        check_pp_worker_restore(true, false);
        check_refused_staging(s, trace);
    } else {
        check_staged_payload(s, false);
    }
    kv_cache_free(&s->cpu_cache);
    free(s);
    free(engine);
    _exit(0);
}

static void check_coordinator_staging(void) {
    char tmp[] = "/tmp/ds4-stage-test.XXXXXX";
    char root[PATH_MAX], dirs[6][PATH_MAX];
    assert(mkdtemp(tmp) && realpath(tmp, root));
    const char *parts[] = {".jucee", "restore-check", STAGE_RUN_ID, "generations", STAGE_RUN_ID, STAGE_RUN_ID};
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        const int n = snprintf(dirs[i], sizeof(dirs[i]), "%s/%s", i ? dirs[i - 1] : root, parts[i]);
        assert(n > 0 && (size_t)n < sizeof(dirs[i]) && mkdir(dirs[i], 0700) == 0);
    }
    for (int scenario = 0; scenario < 3; scenario++) {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (!pid) staged_payload_child(scenario ? dirs[5] : NULL, scenario == 2);
        int status;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        char file[PATH_MAX];
        const int n = snprintf(file, sizeof(file), "%s/restore-proof-%ld.jsonl", dirs[5], (long)pid);
        assert(n > 0 && (size_t)n < sizeof(file));
        assert(scenario ? unlink(file) == 0 : access(file, F_OK) == -1 && errno == ENOENT);
    }
    for (int i = 5; i >= 0; i--) assert(rmdir(dirs[i]) == 0);
    assert(rmdir(root) == 0);
}

static void check_pp_pending_snapshot(void) {
    assert(ds4_dist_test_pending_route(false, false, false));
    assert(ds4_dist_test_pending_route(true, false, false));
    assert(!ds4_dist_test_pending_route(false, true, false));
    assert(!ds4_dist_test_pending_route(false, false, true));

    const int old = ds4_dist_test_retained_shard(false, false, false);
    assert(old > 0);
    assert(ds4_dist_test_retained_shard(true, false, false) == 0);
    assert(ds4_dist_test_retained_shard(false, true, false) == 0);
    const int reset = ds4_dist_test_retained_shard(true, false, true);
    const int restored = ds4_dist_test_retained_shard(false, true, true);
    assert(reset > 0 && reset == restored && reset != old);
}

typedef enum {
    PP_RESTORE_LEGACY,
    PP_RESTORE_ORDERED,
    PP_RESTORE_SILENT_PROBE,
    PP_RESTORE_UNSUPPORTED_PROBE,
    PP_RESTORE_INTERRUPTED,
} pp_restore_protocol;

static int pp_wire_load(void *fixture, uint64_t request, int token, pp_restore_protocol protocol,
                        void (*before_payload)(void *, ds4_session *)) {
    int fds[2];
    pp_prefill_socketpair(fds);
    const int rc = ds4_dist_test_worker_load(fixture, fds, request, token,
        protocol != PP_RESTORE_LEGACY, protocol == PP_RESTORE_SILENT_PROBE,
        protocol == PP_RESTORE_UNSUPPORTED_PROBE, protocol == PP_RESTORE_INTERRUPTED, before_payload);
    close(fds[0]);
    close(fds[1]);
    return rc;
}

static int pp_wire_work(void *fixture, ds4_session *owner, uint64_t request,
                        const int *prefix, uint32_t pos, int token, bool reset) {
    int fds[2];
    pp_prefill_socketpair(fds);
    const ds4_backend backend = owner->engine->backend;
    if (reset) owner->engine->backend = DS4_BACKEND_CPU;
    const int rc = ds4_dist_test_worker_work(fixture, fds, request, prefix, pos, token, reset);
    owner->engine->backend = backend;
    close(fds[0]);
    close(fds[1]);
    return rc;
}

static void pp_wire_reset_before_payload(void *fixture, ds4_session *owner) {
    assert(pp_wire_work(fixture, owner, 8, NULL, 0, 4, true) == 0);
}

static void pp_check_wire_restore(void *fixture, ds4_session *owner) {
    const uint64_t legacy = UINT64_C(1) << 63;
    const int loaded = 2, replayed = 4, replaced = 6;
    assert(pp_wire_load(fixture, 0, 1, PP_RESTORE_LEGACY, NULL) == 1);
    assert(pp_wire_load(fixture, legacy + 1, loaded, PP_RESTORE_LEGACY, NULL) == 0);
    assert(pp_wire_load(fixture, legacy, 1, PP_RESTORE_LEGACY, NULL) == 1);
    assert(pp_wire_work(fixture, owner, 1, &loaded, 1, 3, false) == 0);

    assert(pp_wire_load(fixture, UINT64_MAX, 1, PP_RESTORE_LEGACY, NULL) == 1);
    assert(owner->checkpoint.len == 2 && owner->checkpoint.v[0] == loaded && owner->checkpoint.v[1] == 3);
    assert(pp_wire_work(fixture, owner, 2, NULL, 0, replayed, true) == 0);
    assert(pp_wire_work(fixture, owner, 3, &replayed, 1, 5, false) == 0);
    assert(owner->checkpoint.len == 2 && owner->checkpoint.v[0] == replayed && owner->checkpoint.v[1] == 5);

    assert(pp_wire_load(fixture, 5, 1, PP_RESTORE_UNSUPPORTED_PROBE, NULL) == 1);
    assert(pp_wire_load(fixture, 5, 1, PP_RESTORE_SILENT_PROBE, NULL) == 1);
    assert(pp_wire_load(fixture, 5, replaced, PP_RESTORE_INTERRUPTED, NULL) == 2);
    assert(owner->checkpoint.len == 2 && owner->checkpoint.v[0] == replayed && owner->checkpoint.v[1] == 5);
    assert(pp_wire_load(fixture, 5, replaced, PP_RESTORE_ORDERED, NULL) == 0);
    assert(pp_wire_load(fixture, 5, 1, PP_RESTORE_ORDERED, NULL) == 1);
    assert(pp_wire_work(fixture, owner, 4, NULL, 0, 1, true) == 1);
    assert(pp_wire_work(fixture, owner, legacy, NULL, 0, 1, true) == 1);
    assert(pp_wire_work(fixture, owner, 6, &replaced, 1, 7, false) == 0);
    assert(pp_wire_load(fixture, 7, 1, PP_RESTORE_ORDERED, pp_wire_reset_before_payload) == 1);
    assert(pp_wire_work(fixture, owner, legacy - 1, &replayed, 1, 7, false) == 0);
}

static void pp_check_refused_wire_restore(void *fixture, ds4_session *owner) {
    assert(pp_wire_work(fixture, owner, 1, NULL, 0, 4, true) == 0);
    assert(pp_wire_load(fixture, 2, 6, PP_RESTORE_ORDERED, NULL) == 1);
    assert(owner->checkpoint.len == 1 && owner->checkpoint.v[0] == 4);
    const int token = 4;
    assert(pp_wire_work(fixture, owner, 3, &token, 1, 7, false) == 0);
}

static int pp_load_fixture_shard(ds4_session *s, FILE *fp, uint64_t bytes, const int *tokens,
                                 uint32_t rows, uint32_t start, uint32_t end, bool *changed,
                                 char *err, size_t errlen) {
    (void)err;
    (void)errlen;
    struct stat st;
    assert(fstat(fileno(fp), &st) == 0 && st.st_nlink == 0);
    if (owned_stage_dir) assert(st.st_dev == owned_stage_dir->st_dev);
    assert(bytes == 1 && rows == 1 && start == 1 && end == 1 && fgetc(fp) == tokens[0]);
    ds4_session_invalidate(s);
    ds4_session_slice_commit_timeline(s, tokens, rows);
    *changed = true;
    return 0;
}

static void check_pp_worker_restore(bool prefetch, bool refuse_staging) {
    const ds4_shape saved_shape = g_ds4_shape;
    const ds4_family_ops *saved_family = g_ds4_family;
    const ds4_family_ops family = { .stage = { .load_payload = pp_load_fixture_shard } };
    g_ds4_shape.n_embd = g_ds4_shape.n_hc = g_ds4_shape.n_head_dim = 1;
    g_ds4_shape.n_layer = 2;
    g_ds4_shape.n_vocab = 8;
    g_ds4_family = &family;

    ds4_engine *engine = calloc(1, sizeof(*engine));
    ds4_session *owner = calloc(1, sizeof(*owner));
    assert(engine && owner);
    engine->backend = DS4_BACKEND_METAL;
    engine->vocab.n_vocab = 8;
    owner->engine = engine;
    owner->ctx_size = 8;
    ds4_dist_test_worker_session(engine, owner, prefetch,
                                refuse_staging ? pp_check_refused_wire_restore : pp_check_wire_restore);
    assert(owner->checkpoint.len == 2 && owner->checkpoint.v[0] == 4 && owner->checkpoint.v[1] == 7);
    kv_cache_free(&owner->cpu_cache);
    ds4_tokens_free(&owner->checkpoint);
    free(owner);
    free(engine);
    g_ds4_family = saved_family;
    g_ds4_shape = saved_shape;
}

extern void ds4_dist_test_route_hop_host(const char *w0_peer, const char *w0_hop_hosts,
                                         const char *w1_peer, const char *w1_hop_hosts,
                                         uint32_t hop_index, char *out, size_t outlen);
extern void ds4_dist_test_collect_local_hop_hosts(char *out, size_t outlen);
extern int ds4_dist_test_connect_hop_hosts(const char *hosts, int port, char *err, size_t errlen);
extern int ds4_dist_test_addrs_exchange(const char *peer_host, char *out, size_t outlen,
                                        char *err, size_t errlen);

static void check_pp_3stage_hop_hosts(void) {
    char host[NI_MAXHOST];
    ds4_dist_test_route_hop_host("169.254.149.88", "169.254.1.1,192.0.2.22",
                                 "169.254.237.78", "169.254.99.6,192.0.2.14",
                                 0u, host, sizeof(host));
    assert(strcmp(host, "169.254.149.88") == 0);
    ds4_dist_test_route_hop_host("169.254.149.88", "169.254.1.1,192.0.2.22",
                                 "169.254.237.78", "169.254.99.6,192.0.2.14",
                                 1u, host, sizeof(host));
    assert(strcmp(host, "169.254.99.6,192.0.2.14") == 0);
    ds4_dist_test_route_hop_host("169.254.149.88", "", "192.0.2.14", "", 1u, host, sizeof(host));
    assert(strcmp(host, "192.0.2.14") == 0);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    assert(bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) == 0);
    assert(listen(lfd, 4) == 0);
    socklen_t slen = sizeof(sin);
    assert(getsockname(lfd, (struct sockaddr *)&sin, &slen) == 0);
    const int port = (int)ntohs(sin.sin_port);

    unsetenv("DS4_DIST_CONNECT_BIND_HOST");
    unsetenv("DS4_DIST_CONNECT_BIND_IF");
    char err[256] = "";
    int cfd = ds4_dist_test_connect_hop_hosts("169.254.254.254,127.0.0.1", port, err, sizeof(err));
    assert(cfd >= 0);
    int afd = accept(lfd, NULL, NULL);
    assert(afd >= 0);
    close(afd);
    close(cfd);
    close(lfd);

    char local_addrs[NI_MAXHOST] = "";
    ds4_dist_test_collect_local_hop_hosts(local_addrs, sizeof(local_addrs));
    char addrs[NI_MAXHOST] = "";
    assert(ds4_dist_test_addrs_exchange("192.0.2.55", addrs, sizeof(addrs), err, sizeof(err)) == 0);
    assert(strstr(addrs, "192.0.2.55") != NULL);
    if (local_addrs[0]) assert(strstr(addrs, local_addrs) != NULL);
    addrs[0] = '\0';
    assert(ds4_dist_test_addrs_exchange("169.254.237.78", addrs, sizeof(addrs), err, sizeof(err)) == 0);
    if (local_addrs[0]) {
        assert(strcmp(addrs, local_addrs) == 0);
        assert(strstr(addrs, "169.254.237.78") == NULL || strstr(local_addrs, "169.254.237.78") != NULL);
    } else {
        assert(strcmp(addrs, "169.254.237.78") == 0);
    }
}

int main(void) {
    check_coordinator_staging();
    check_tp_vocab_remainder();
    check_tp_world_adoption();
    check_tp_transport_report();
    puts("multi-machine TP: world adoption, vocab remainder, transport report: ok");

    check_pp_even_split();
    check_pp_overlap_split();
    check_pp_missing_coverage();
    check_pp_final_no_output();
    check_pp_image_table();
    check_pp_stage_payload_split();
    check_pp_save_logits_behind();
    check_pp_coordinator_session_route();
    check_pp_replay_rebinds_images();
    puts("multi-machine PP: route planner chains workers, gaps rejected, output head, image span table, "
         "split-independent stage payload, mid-prefill logits marked behind, HY4 route and KV policy admission, "
         "a replay rebinds its images: ok");
    check_restore_routes(false, true);
    check_restore_routes(true, false);
    check_restore_routes(true, true);
    check_pinned_restore_route();
    puts("multi-machine PP: route planner chains workers, gaps rejected, output head: ok");
    check_pp_prefill();
    puts("multi-machine PP: live replay hop, acknowledged checkpoint frontier, capture tail to logits: ok");
    check_pp_capture_prefill_threshold();
    puts("multi-machine PP: capture pipeline threshold and serial tail split: ok");
    check_pp_pending_snapshot();
    puts("multi-machine PP: pending shard route identity and retained timeline: ok");
    check_pp_worker_restore(false, false);
    check_pp_worker_restore(true, false);
    puts("multi-machine PP: checkpoint restore over serial and prefetched worker wire: ok");
    check_pp_3stage_hop_hosts();
    puts("multi-machine PP: 3-stage hop addresses, link-local fallback connect, addrs exchange: ok");

    puts("multi-machine simulation (TP + PP): ok");
    return 0;
}
