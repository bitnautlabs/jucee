#include "ds4_tp.h"
#include "core/ds4_core_rows_follow.h"
#include "core/ds4_core_decode_follow.h"
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s (%s)\n", \
    __FILE__, __LINE__, #x, error); goto done; } } while (0)
#define TIMED(x) do { const double t_ = now(); CHECK(x); spent += now() - t_; } while (0)

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void fill(float *out, uint32_t n, unsigned rank, uint32_t epoch) {
    for (uint32_t i = 0; i < n; i++) out[i] = epoch + i % 127u + rank * 1000u;
}

static int equal(const float *in, uint32_t n, unsigned peer, uint32_t epoch) {
    for (uint32_t i = 0; i < n; i++) {
        if (in[i] != epoch + i % 127u + peer * 1000u) {
            fprintf(stderr, "payload mismatch epoch=%u index=%u value=%g\n", epoch, i, in[i]);
            return 0;
        }
    }
    return 1;
}

static int equal_sum(const float *in, uint32_t n, uint32_t world, uint32_t epoch) {
    const uint32_t rank_sum = 1000u * (world * (world - 1u) / 2u);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t want = world * epoch + world * (i % 127u) + rank_sum;
        if (in[i] != (float)want) {
            fprintf(stderr, "sum mismatch epoch=%u index=%u value=%g want=%u (n=%u, in[n-1]=%g)\n",
                    epoch, i, in[i], want, n, in[n - 1u]);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6 && argc != 7 && argc != 8) {
        fprintf(stderr, "usage: %s RANK COORDINATOR PORT tcp|rdma [DEVICE GID] [WORLD]\n",
                argv[0]);
        return 2;
    }
    const int rank = atoi(argv[1]), port = atoi(argv[3]);
    const int arg_world = argc == 6 ? atoi(argv[5]) :
                          argc == 8 ? atoi(argv[7]) : 2;
    if (rank < 0 || rank > 7 || arg_world < 2 || arg_world > 8 || port <= 0 ||
        port > 65535 ||
        (strcmp(argv[4], "rdma") && strcmp(argv[4], "tcp"))) return 2;
    ds4_tp_options opt = {.role = rank ? DS4_TP_WORKER : DS4_TP_LEADER,
        .listen_host = argv[2], .leader_host = argv[2],
        .listen_port = port, .leader_port = port,
        .transport = !strcmp(argv[4], "rdma") ? DS4_TP_TRANSPORT_RDMA : DS4_TP_TRANSPORT_TCP};
    if (argc == 7) {
        opt.rdma_device = argv[5];
        opt.rdma_gid_index = atoi(argv[6]);
        opt.rdma_gid_index_set = true;
    }
    if (argc == 8) {
        opt.rdma_device = argv[5];
        opt.rdma_gid_index = atoi(argv[6]);
        opt.rdma_gid_index_set = true;
    }
    opt.workers = (uint32_t)(arg_world > 2 ? arg_world : 0u);
    if (rank && getenv("DS4_TEST_TP_WORKER_WORLD")) {
        opt.workers = (uint32_t)atoi(getenv("DS4_TEST_TP_WORKER_WORLD"));
    }
    ds4_tp_identity id = {.gguf_bytes = 1, .n_layer = 40, .n_embd = 5120,
        .n_vocab = 16, .ctx_size = 8192, .gate_slot_step = 1, .gates_per_token = 120};
    char error[256] = "";
    ds4_tp *tp = NULL;
    void *slab = NULL;
    float *out = NULL, *in = NULL;
    const char *max_rows_env = getenv("DS4_TEST_TP_LINK_MAX_ROWS");
    const uint32_t max_rows = max_rows_env && atoi(max_rows_env) > 0 ?
        (uint32_t)atoi(max_rows_env) : 8192u;
    const uint32_t width = id.n_embd, capacity = max_rows * width;
    const uint64_t vec = (uint64_t)width * sizeof(float);
    int rc = 1;
    CHECK(ds4_tp_create(&tp, &opt, &id, error, sizeof(error)));
    CHECK(arg_world > 2 ||
          ds4_tp_is_rdma(tp) == (opt.transport == DS4_TP_TRANSPORT_RDMA && !ds4_tp_shares_machine(tp)));
    const uint32_t world = ds4_tp_world(tp);
    if (rank && getenv("DS4_TEST_TP_WORKER_WORLD")) {
        const char *env = getenv("DS4_TEST_TP_WORKER_WORLD");
        uint32_t expect = (uint32_t)atoi(env);
        if (!expect) expect = arg_world;
        CHECK(world == expect);
    }
    CHECK(ds4_tp_rank(tp) == (int)rank);
    const bool mesh = ds4_tp_mesh(tp) != 0;
    slab = calloc(1, ds4_tp_slab_bytes(id.n_layer, width,
                                       world, ds4_tp_rank(tp) == 0 || mesh));
    out = malloc((size_t)capacity * sizeof(float));
    in = malloc((size_t)capacity * sizeof(float) * (size_t)(world > 2 ? world : 1u));
    CHECK(slab && out && in && ds4_tp_attach_slab(tp, slab, error, sizeof(error)));
    if (getenv("DS4_TEST_TP_DROP_CTRL")) {
        if (rank == 0) {
            CHECK(ds4_tp_leader_health_check(tp));
        } else {
            ds4_tp_command cmd;
            CHECK(ds4_tp_recv_command(tp, &cmd, error, sizeof(error)));
            CHECK(cmd.type == DS4_TP_FRAME_LINK_RECONF);
            CHECK(ds4_tp_worker_handle_link_reconf(tp, cmd.blob, cmd.blob_bytes));
            ds4_tp_command_free(&cmd);
        }
        fprintf(stderr, "rank=%d control/data re-home health check: PASS\n", rank);
    }
    uint64_t seq = 0;
    uint32_t rows[] = {7, 512, 2049, 8192};
    for (unsigned i = 0; i < sizeof(rows) / sizeof(*rows); i++)
        if (rows[i] > max_rows) rows[i] = max_rows;
    for (unsigned phase = 0; phase < sizeof(rows) / sizeof(*rows); phase++) {
        if (getenv("DS4_TEST_TP_SPLIT")) {
            const char *other_epoch = getenv("DS4_TEST_TP_OTHER_EPOCH");
            const uint64_t closed = 64u * (phase + 1u);
            const uint32_t each = 384u / world;
            ds4_decode_limits limits = {.world = world, .n_expert = 384, .n_head = 64, .head_block = 8};
            ds4_decode_move move;
            char why[240] = "";
            for (uint32_t r = 0; r < world; r++) {
                limits.window_first[r] = r ? r * each - 8u : 0u;
                limits.window_count[r] = (r + 1u < world ? (r + 1u) * each + 8u : 384u) - limits.window_first[r];
            }
            if (rank == 0) {
                ds4_tp_decode_figure figures[DS4_DECODE_FOLLOW_RANKS];
                bool every = false;
                for (unsigned tries = 0; tries < 10000u && !every; tries++) {
                    memset(figures, 0, sizeof(figures));
                    CHECK(ds4_tp_leader_decode_figures(tp, figures));
                    every = true;
                    for (uint32_t r = 1; r < world; r++) if (figures[r].passes != closed) every = false;
                    if (!every) usleep(1000);
                }
                CHECK(every);
                for (uint32_t r = 1; r < world; r++)
                    CHECK(figures[r].rank == r && figures[r].epoch == phase && figures[r].attention_us == 9000u + r);
                memset(&move, 0, sizeof(move));
                move.tables.epoch = phase + 1u;
                move.passes = closed;
                for (uint32_t r = 0; r < world; r++) {
                    move.tables.experts[r] = (uint16_t)(each + (r ? 0u : 384u % world));
                    move.tables.heads[r] = (uint8_t)(r ? 8u : 64u - 8u * (world - 1u));
                    move.attention_us[r] = 9000u + r;
                    move.ffn_us[r] = 18000u + r;
                }
                if (getenv("DS4_TEST_TP_SPLIT_OFF_BLOCKS")) {
                    move.tables.heads[0] -= 4;
                    move.tables.heads[world - 1u] += 4;
                }
                if (!ds4_decode_tables_fit(&move.tables, &limits, why, sizeof(why)))
                    fprintf(stderr, "ds4-tp: balance move refused on rank 0 of %u at epoch %u: %s\n",
                            world, move.tables.epoch, why);
                CHECK(ds4_tp_leader_send_split(tp, &move));
                CHECK(ds4_tp_split_epoch(tp) == phase + 1u);
                memset(figures, 0, sizeof(figures));
                CHECK(ds4_tp_leader_decode_figures(tp, figures));
                for (uint32_t r = 1; r < world; r++) CHECK(figures[r].passes == closed + 32u);
            } else {
                ds4_tp_decode_figure figure = {.passes = closed, .rank = (uint32_t)rank, .epoch = phase,
                    .window = DS4_TP_DECODE_WINDOW_PASSES, .compute_us = 27000u + (uint32_t)rank,
                    .attention_us = 9000u + (uint32_t)rank, .ffn_us = 18000u + (uint32_t)rank, .rows = 32};
                ds4_tp_command command;
                CHECK(ds4_tp_send_decode_figure(tp, &figure));
                CHECK(ds4_tp_recv_command(tp, &command, error, sizeof(error)));
                CHECK(command.type == DS4_TP_FRAME_SPLIT && command.blob_bytes == sizeof(move));
                memcpy(&move, command.blob, sizeof(move));
                ds4_tp_command_free(&command);
                const bool fits = ds4_decode_tables_fit(&move.tables, &limits, why, sizeof(why));
                if (!fits)
                    fprintf(stderr, "ds4-tp: balance move refused on rank %d of %u at epoch %u: %s\n",
                            rank, world, move.tables.epoch, why);
                figure.passes = closed + 32u;
                CHECK(ds4_tp_send_decode_figure(tp, &figure));
                CHECK(ds4_tp_send_split_echo(tp, !fits ? phase : move.tables.epoch +
                                             (other_epoch && atoi(other_epoch) == rank ? 1u : 0u), !fits));
                CHECK(fits && move.tables.epoch == phase + 1u);
            }
            fprintf(stderr, "rank=%d phase=%u decode split at epoch %u, every worker's figure with the leader: PASS\n",
                    rank, phase, phase + 1u);
        }
        if (!getenv("DS4_TP_SCHEDULE_HEADS") && !getenv("DS4_TP_SCHEDULE_CUBE") && !getenv("DS4_TP_SCHEDULE_RING")) {
            const char *other_plan = getenv("DS4_TEST_TP_OTHER_PLAN");
            ds4_rows_carry mine, by_rank[DS4_ROWS_PLAN_RANKS];
            char plans[640] = "";
            uint32_t agreed = 8192u - 64u * (uint32_t)rank - phase;
            memset(&mine, 0, sizeof(mine));
            memset(by_rank, 0, sizeof(by_rank));
            mine.figures = (ds4_tp_rows_figures){.chunk = phase, .layers = 20, .own_rows = 1000u + (uint32_t)rank,
                .total_rows = 8192, .experts = 100u + (uint32_t)rank};
            mine.plan.epoch = phase + (other_plan && atoi(other_plan) == rank ? 1u : 0u);
            for (uint32_t r = 0; r < world; r++) {
                mine.plan.weight[r] = (uint8_t)(DS4_ROWS_PLAN_WEIGHTS / world);
                mine.plan.experts[r] = (uint16_t)(384u / world);
            }
            CHECK(ds4_tp_agree_min_u32_carry(tp, &agreed, &mine, by_rank, sizeof(mine)));
            CHECK(agreed == 8192u - 64u * (world - 1u) - phase);
            for (uint32_t r = 0; r < world; r++)
                CHECK(by_rank[r].figures.own_rows == 1000u + r && by_rank[r].figures.chunk == phase);
            if (!ds4_rows_carry_agrees(by_rank, world, (uint32_t)rank, plans, sizeof(plans))) {
                fprintf(stderr, "ds4-tp: %s\n", plans);
                goto done;
            }
            fprintf(stderr, "rank=%d phase=%u prefill chunk barrier with every rank's figures and plan: PASS\n",
                    rank, phase);
        }
        double start = now();
        double sample[160];
        for (unsigned step = 0; step < 160; step++) {
            const unsigned slot = step % 120u, layer = slot / 3u, gate = slot % 3u;
            const uint32_t epoch = phase * 10000u + step;
            const double t_gate = now();
            float *a = (float *)((char *)slab + ds4_tp_slab_out_offset(tp, layer, gate));
            const float *b = (const float *)((char *)slab + ds4_tp_slab_in_offset(tp, layer, gate));
            fill(a, width, (unsigned)ds4_tp_rank(tp), epoch);
            if (mesh) {
                const char *die = getenv("DS4_TEST_TP_MESH_EXIT");
                if (die && atoi(die) == rank && phase == 0 && step == 10) _exit(0);
                CHECK(ds4_tp_gate_allreduce(tp, layer, gate, ++seq));
                CHECK(equal_sum(rank == 0 ? a : b, width, world, epoch));
            } else {
                CHECK(ds4_tp_gate_exchange(tp, layer, gate, ++seq));
                CHECK(equal(b, width, 1u - (unsigned)ds4_tp_rank(tp), epoch));
            }
            sample[step] = (now() - t_gate) * 1e6;
            if (!phase && !step && getenv("DS4_TEST_TP_LINK_STALL") && rank == 1) {
                fprintf(stderr, "TP_LINK_STALL_READY\n");
                fflush(stderr);
                raise(SIGSTOP);
            }
        }
        qsort(sample, 160, sizeof(sample[0]), cmp_double);
        fprintf(stderr, "rank=%d phase=%u 20KiB decode exchange %.2f us (p50 %.2f, p99 %.2f): PASS\n",
            rank, phase, (now() - start) * 1e6 / 160, sample[80], sample[158]);
        for (unsigned i = 0; i < 120u; i++) {
            const unsigned slot = (unsigned)(seq % 120u);
            ++seq;
            if (slot % 3u != (unsigned)DS4_TP_GATE_SELECT) continue;
            const unsigned layer = slot / 3u;
            const uint32_t epoch = phase * 10000u + 3000u + layer;
            float *a = (float *)((char *)slab +
                ds4_tp_slab_out_offset(tp, layer, DS4_TP_GATE_SELECT));
            const float *sel = (const float *)((char *)slab +
                ds4_tp_slab_in_region_offset(tp, 0, layer, DS4_TP_GATE_SELECT));
            fill(a, width, (unsigned)rank, epoch);
            const char *sel_die = getenv("DS4_TEST_TP_SELECT_EXIT");
            if (sel_die && sel_die[0] && layer == 7u &&
                ((sel_die[0] == 'l' && rank == 0) ||
                 (sel_die[0] == 'r' && rank == 1))) _exit(0);
            CHECK(ds4_tp_gate_select(tp, layer, DS4_TP_GATE_SELECT, seq));
            if (rank != 0) CHECK(equal(sel, width, 0u, epoch));
        }
        fprintf(stderr, "rank=%d phase=%u select gates from rank 0: PASS\n", rank, phase);
        uint32_t block[120];
        uint32_t n_block = 0;
        for (unsigned l = 0; l < 40; l++) {
            if ((phase & 1u) && (l & 1u)) block[n_block++] = ds4_tp_batch_slot(l, DS4_TP_GATE_ATTN);
            block[n_block++] = ds4_tp_batch_slot(l, DS4_TP_GATE_FFN);
            if ((l % 5u) == 2u) block[n_block++] = ds4_tp_batch_slot(l, DS4_TP_GATE_SELECT);
        }
        for (unsigned form = DS4_TP_BLOCK_WHOLE_ROWS;
             form <= (mesh ? (unsigned)DS4_TP_BLOCK_WHOLE_ROWS : (unsigned)DS4_TP_BLOCK_ROW_RANGES); form++) {
            for (unsigned small_rows = 1; small_rows <= (unsigned)DS4_TP_BATCH_MAX_ROWS; small_rows++) {
                const unsigned head = form == (unsigned)DS4_TP_BLOCK_ROW_RANGES ?
                    (small_rows + 1u) / 2u : small_rows;
                CHECK(ds4_tp_batch_block_begin(tp, small_rows, block, n_block, form));
                for (unsigned bi = 0; bi < n_block; bi++) {
                    const unsigned slot = block[bi];
                    const bool select = slot % DS4_TP_GATES_PER_LAYER == (unsigned)DS4_TP_GATE_SELECT;
                    const uint32_t epoch = phase * 10000u + slot + 200u + small_rows * 300u + form * 3000u;
                    float *a = (float *)((char *)slab + ds4_tp_slab_batch_out_offset(tp, slot));
                    const float *b = (const float *)((char *)slab + ds4_tp_slab_batch_in_offset(tp, slot));
                    const float *sel = (const float *)((char *)slab +
                        ds4_tp_slab_batch_in_region_offset(tp, 0, slot));
                    fill(a, small_rows * width, (unsigned)ds4_tp_rank(tp), epoch);
                    if (mesh && select) {
                        CHECK(ds4_tp_batch_gate_select_rows(tp, slot, 0, small_rows, phase * 120u + bi));
                        if (rank != 0) CHECK(equal(sel, small_rows * width, 0u, epoch));
                    } else if (mesh) {
                        CHECK(ds4_tp_batch_gate_allreduce(tp, slot, small_rows, phase * 120u + bi));
                        CHECK(equal_sum(rank == 0 ? a : b, small_rows * width, world, epoch));
                    } else {
                        CHECK(ds4_tp_batch_gate_exchange_rows(tp, slot, 0, head, phase * 120u + bi));
                        if (head < small_rows)
                            CHECK(ds4_tp_batch_gate_exchange_rows(tp, slot, head, small_rows - head,
                                                                  phase * 120u + bi));
                        if (select) {
                            if (rank != 0) CHECK(equal(b, small_rows * width, 0u, epoch));
                        } else {
                            CHECK(equal(b, small_rows * width, 1u - (unsigned)ds4_tp_rank(tp), epoch));
                        }
                    }
                }
                CHECK(ds4_tp_batch_block_end(tp));
            }
        }
        fprintf(stderr, "rank=%d phase=%u verify blocks at rows 1-%u, whole rows%s: PASS\n",
                rank, phase, (unsigned)DS4_TP_BATCH_MAX_ROWS, mesh ? "" : " and row ranges");
        const uint32_t count = rows[phase] * width;
        fill(out, count, (unsigned)ds4_tp_rank(tp), phase);
        double spent = 0.0;
        for (unsigned round = 0; round < 8; round++) {
            if (mesh) {
                fill(out, count, (unsigned)ds4_tp_rank(tp), phase);
                TIMED(ds4_tp_big_gate_allreduce(tp, round, phase * 8u + round,
                                                out, in, rows[phase] * vec, 0));
                CHECK(equal_sum(rank == 0 ? out : in, count, world, phase));
            } else {
                memset(in, 0, count * sizeof(float));
                TIMED(ds4_tp_big_gate_exchange(tp, round, phase * 8u + round, out, in, rows[phase] * vec));
                CHECK(getenv("DS4_TP_BIG_GATE_NO_COPY") ||
                      equal(in, count, 1u - (unsigned)ds4_tp_rank(tp), phase));
            }
        }
        fprintf(stderr, "rank=%d phase=%u rows=%u bidirectional bulk %.2f GiB/s: PASS\n",
            rank, phase, rows[phase], 16.0 * rows[phase] * vec / (spent * 1073741824.0));
        if (!mesh) {
            const uint64_t way_bytes = rows[phase] * vec;
            spent = 0.0;
            for (unsigned way = 0; way < 2; way++) {
                const bool sends = (unsigned)rank == way;
                fill(out, count, (unsigned)rank, phase + 900u + way);
                memset(in, 0, count * sizeof(float));
                TIMED(ds4_tp_big_gate_exchange_sizes(tp, 9u + way, phase * 8u + 10u + way,
                                                     sends ? out : NULL, sends ? way_bytes : 0,
                                                     sends ? NULL : in, sends ? 0 : way_bytes));
                CHECK(sends || getenv("DS4_TP_BIG_GATE_NO_COPY") || equal(in, count, way, phase + 900u + way));
            }
            fprintf(stderr, "rank=%d phase=%u rows=%u one-way bulk, each way in turn, %.2f GiB/s: PASS\n",
                rank, phase, rows[phase], 2.0 * way_bytes / (spent * 1073741824.0));
        }
        const bool folded = getenv("DS4_TP_SCHEDULE_HEADS") || getenv("DS4_TP_SCHEDULE_CUBE") ||
                            getenv("DS4_TP_SCHEDULE_RING");
        if (mesh && !folded) {
            uint32_t chunk_rows = rows[phase] / world;
            if (chunk_rows == 0) chunk_rows = 1;
            const uint32_t chunk = chunk_rows * width;
            fill(out, chunk, (unsigned)rank, phase + 700u);
            memset(in, 0, (size_t)world * chunk * sizeof(float));
            CHECK(ds4_tp_big_gate_allgather(tp, 7u, phase * 8u + 9u, out,
                                            rank == 0 ? in + chunk : in, chunk * sizeof(float)));
            for (uint32_t p = 0; p < world; p++) {
                if (p == (uint32_t)rank) continue;
                CHECK(equal(in + (size_t)p * chunk, chunk, p, phase + 700u));
            }
            fprintf(stderr, "rank=%d phase=%u rows=%u row all-gather: PASS\n", rank, phase, chunk_rows * world);
        }
    }
    rc = 0;
done:
    ds4_tp_free(tp);
    free(in); free(out); free(slab);
    return rc;
}
