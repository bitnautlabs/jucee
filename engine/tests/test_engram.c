#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "ds4_engram.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

int ds4_tp_side_write(int fd, const void *buf, size_t len);
int ds4_tp_side_read(int fd, void *buf, size_t len);
int ds4_tp_side_write(int fd, const void *buf, size_t len) {
    (void)fd; (void)buf; (void)len;
    return 0;
}
int ds4_tp_side_read(int fd, void *buf, size_t len) {
    (void)fd; (void)buf; (void)len;
    return 0;
}

static ds4_engram_layout layout(void) {
    static uint32_t map[256];
    for (int i = 0; i < 256; i++) map[i] = i / 2;
    ds4_engram_layout l = {.token_map = map, .vocab_size = 256,
                           .compressed_vocab_size = 128, .pad_id = 1};
    for (int layer = 0; layer < 2; layer++) {
        for (int j = 0; j < 4; j++)
            l.multipliers[layer][j] = 35184372088831ull - 2 * (j + 4 * layer);
        for (int j = 0; j < 24; j++) {
            l.primes[layer][j] = 16000057;
            l.rows[layer] += l.primes[layer][j];
        }
    }
    return l;
}

static void reference(const ds4_engram_layout *l, const int *tokens,
                      const uint8_t *mask, int count, uint32_t *out) {
    for (int pos = 0; pos < count; pos++) {
        for (int layer = 0; layer < 2; layer++) {
            uint32_t offset = 0;
            for (int col = 0; col < 24; col++) {
                __uint128_t hash = 0;
                bool blocked = false;
                for (int shift = 0; shift < col / 8 + 2; shift++) {
                    int p = pos - shift;
                    blocked |= p < 0 || (mask && !mask[p]);
                    uint32_t id = blocked ? l->pad_id : l->token_map[tokens[p]];
                    hash ^= (__uint128_t)id * l->multipliers[layer][shift];
                }
                *out++ = (uint32_t)(hash % l->primes[layer][col]) + offset;
                offset += l->primes[layer][col];
            }
        }
    }
}

static void test_hash(void) {
    enum {N = 513, WIDTH = 48};
    ds4_engram_layout l = layout();
    const ds4_engram_shape s = ds4_engram_layout_shape(&l);
    assert(ds4_engram_layout_valid(&l));
    ds4_engram_layout bad = l;
    bad.multipliers[1][3] = UINT64_MAX;
    assert(!ds4_engram_layout_valid(&bad));
    bad = l;
    bad.rows[0]--;
    assert(!ds4_engram_layout_valid(&bad));
    bad = l;
    bad.primes[0][0] = 0;
    assert(!ds4_engram_layout_valid(&bad));
    int tokens[N];
    uint8_t mask[N];
    uint32_t expected[N * WIDTH], actual[N * WIDTH];
    for (int i = 0; i < N; i++) {
        tokens[i] = (i * 97 + i / 3) % 256;
        mask[i] = (i % 17 != 0 && (i < 125 || i > 131));
    }
    for (int masked = 0; masked < 2; masked++) {
        const uint8_t *m = masked ? mask : NULL;
        reference(&l, tokens, m, N, expected);
        for (int chunk = 1; chunk <= N; chunk++) {
            ds4_engram_history h;
            ds4_engram_history_reset(&h);
            for (int i = 0; i < N; i += chunk) {
                int n = N - i < chunk ? N - i : chunk;
                ds4_engram_history snapshot = h;
                assert(ds4_engram_hash(&s, h.tail, 3, tokens + i, m ? m + i : NULL,
                                       n, actual + i * WIDTH));
                ds4_engram_history after = h;
                h = snapshot;
                assert(ds4_engram_hash(&s, h.tail, 3, tokens + i, m ? m + i : NULL,
                                       n, actual + i * WIDTH));
                assert(memcmp(&h, &after, sizeof(h)) == 0);
            }
            assert(memcmp(actual, expected, sizeof(actual)) == 0);
        }
    }
    ds4_engram_history h, before;
    ds4_engram_history_reset(&h);
    before = h;
    int invalid[] = {0, 256};
    assert(!ds4_engram_hash(&s, h.tail, 3, invalid, NULL, 2, actual));
    assert(memcmp(&h, &before, sizeof(h)) == 0);
    invalid[1] = -1;
    assert(!ds4_engram_hash(&s, h.tail, 3, invalid, NULL, 2, actual));
    assert(ds4_engram_hash(&s, h.tail, 3, NULL, NULL, 0, NULL));
    assert(!ds4_engram_hash(&s, h.tail, 3, tokens, NULL, SIZE_MAX, actual));
    h.tail[0] = 128;
    assert(!ds4_engram_hash(&s, h.tail, 3, tokens, NULL, 1, actual));

    uint32_t offsets[48];
    for (int i = 0; i < 48; i++) offsets[i] = 1000u * (uint32_t)i + 7u;
    ds4_engram_shape open = s;
    open.cut = false;
    open.offsets = offsets;
    ds4_engram_history_reset(&h);
    for (int pos = 0; pos < N; pos++) {
        assert(ds4_engram_hash(&open, h.tail, 3, tokens + pos, mask + pos, 1, actual));
        for (int layer = 0; layer < 2; layer++) {
            for (int col = 0; col < 24; col++) {
                __uint128_t hash = 0;
                for (int shift = 0; shift < col / 8 + 2; shift++) {
                    int p = pos - shift;
                    uint32_t id = p < 0 || !mask[p] ? l.pad_id : l.token_map[tokens[p]];
                    hash ^= (__uint128_t)id * l.multipliers[layer][shift];
                }
                assert(actual[layer * 24 + col] ==
                       (uint32_t)(hash % l.primes[layer][col]) + offsets[layer * 24 + col]);
            }
        }
    }
}

static void test_rows(void) {
    char path[] = "/tmp/ds4-engram-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const uint64_t offset = (1ull << 33) + 32;
    uint8_t raw[3][DS4_ENGRAM_ROW_BYTES];
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < 256; i++) raw[r][i] = i;
        raw[r][127] = 0;
        raw[r][255] = 128;
        for (int i = 0; i < 8; i++) raw[r][256 + i] = 126 + r;
    }
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    ds4_engram_table t;
    assert(ds4_engram_table_open(&t, path, offset, 3));
    assert(fcntl(t.fd, F_GETFD) & FD_CLOEXEC);
    uint32_t rows[] = {2, 0, 2, 1};
    float out[4 * 256];
    assert(ds4_engram_read(&t, rows, 4, out));
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < 256; i++) {
            int code = raw[rows[r]][i], exponent = (code >> 3) & 15;
            double v = exponent ? (1 + (code & 7) / 8.) * pow(2., exponent - 7) :
                                  (code & 7) / 512.;
            if (code & 128) v = -v;
            v *= pow(2., (int)rows[r] - 1);
            assert(out[r * 256 + i] == (float)v);
            if (!v) assert(!!signbit(out[r * 256 + i]) == !!(code & 128));
        }
    }
    enum { TOKENS = 2051, STRIDE = 48, WIDTH = DS4_ENGRAM_COLS * DS4_ENGRAM_DIM };
    uint32_t *batch_ids = malloc((size_t)TOKENS * STRIDE * sizeof(*batch_ids));
    float *batch = malloc(((size_t)TOKENS * WIDTH + 1) * sizeof(*batch));
    assert(batch_ids && batch);
    for (size_t i = 0; i < (size_t)TOKENS * STRIDE; i++) batch_ids[i] = UINT32_MAX;
    for (size_t i = 0; i < TOKENS; i++)
        for (size_t j = 0; j < DS4_ENGRAM_COLS; j++)
            batch_ids[i * STRIDE + j] = (i * 7 + j * 11) % 3;
    const size_t sizes[] = {1, 2, 31, 65, 257, 2047, 2048, 2049, TOKENS};
    float expected[3][DS4_ENGRAM_DIM];
    const uint32_t all_rows[] = {0, 1, 2};
    assert(ds4_engram_read(&t, all_rows, 3, &expected[0][0]));
    for (size_t n = 0; n < sizeof(sizes) / sizeof(*sizes); n++) {
        size_t count = sizes[n];
        batch[count * WIDTH] = 123456.0f;
        assert(ds4_engram_read_batch(&t, batch_ids, count, STRIDE, batch));
        for (size_t i = 0; i < count; i++) {
            for (size_t j = 0; j < DS4_ENGRAM_COLS; j++) {
                assert(memcmp(batch + i * WIDTH + j * DS4_ENGRAM_DIM,
                    expected[batch_ids[i * STRIDE + j]], sizeof(expected[0])) == 0);
            }
        }
        assert(batch[count * WIDTH] == 123456.0f);
    }
    assert(ds4_engram_read_batch(&t, NULL, 0, 0, NULL));
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, 23, batch) && errno == EINVAL);
    assert(!ds4_engram_read_batch(&t, batch_ids, 2, SIZE_MAX, batch) && errno == EINVAL);
    assert(!ds4_engram_read_batch(&t, batch_ids, SIZE_MAX, STRIDE, batch) && errno == EINVAL);
    batch_ids[(TOKENS - 1) * STRIDE] = 3;
    assert(!ds4_engram_read_batch(&t, batch_ids, TOKENS, STRIDE, batch) && errno == EINVAL);
    batch_ids[(TOKENS - 1) * STRIDE] = 0;
    uint32_t bad = 3;
    errno = 0;
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EINVAL);
    assert(ds4_engram_read(&t, NULL, 0, NULL));
    uint8_t nan = 127;
    assert(pwrite(fd, &nan, 1, offset) == 1);
    bad = 0;
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 31, STRIDE, batch) && errno == EDOM);
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    nan = 255;
    assert(pwrite(fd, &nan, 1, offset + 256) == 1);
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EDOM);
    assert(ftruncate(fd, offset + 260) == 0);
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EIO);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EIO);
    assert(!ds4_engram_read_batch(&t, batch_ids, 31, STRIDE, batch) && errno == EIO);
    free(batch_ids);
    free(batch);
    ds4_engram_table_close(&t);
    ds4_engram_table_close(&t);
    assert(!ds4_engram_table_open(&t, path, offset, 1));
    assert(!ds4_engram_table_open(&t, path, UINT64_MAX - 1, 3));
    assert(!ds4_engram_table_open(&t, path, offset, 0));
    close(fd);
    assert(unlink(path) == 0);
}

static void test_all_scaled_values(void) {
    char path[] = "/tmp/ds4-engram-values-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    assert(unlink(path) == 0);
    ds4_engram_table table = {.fd = fd, .rows = 1};
    const uint32_t row = 0;
    uint8_t raw[DS4_ENGRAM_ROW_BYTES];
    float out[DS4_ENGRAM_DIM];
    for (uint32_t code = 0; code < 256; code++) {
        memset(raw, code, DS4_ENGRAM_DIM);
        for (uint32_t scale = 0; scale < 256; scale++) {
            memset(raw + DS4_ENGRAM_DIM, scale, DS4_ENGRAM_ROW_BYTES - DS4_ENGRAM_DIM);
            assert(pwrite(fd, raw, sizeof(raw), 0) == sizeof(raw));
            const int exponent = (code >> 3) & 15;
            double value = exponent ? (1.0 + (code & 7u) / 8.0) * pow(2.0, exponent - 7) :
                                      (code & 7u) / 512.0;
            if (code & 128u) value = -value;
            float expected = (float)(value * pow(2.0, (int)scale - 127));
            uint32_t bits;
            memcpy(&bits, &expected, sizeof(bits));
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
            memcpy(&expected, &bits, sizeof(expected));
            const bool valid = (code & 127u) != 127u && scale != 255u && isfinite(expected);
            errno = 0;
            assert(ds4_engram_read(&table, &row, 1, out) == valid);
            if (valid) {
                for (uint32_t j = 0; j < DS4_ENGRAM_DIM; j++)
                    assert(!memcmp(out + j, &expected, sizeof(expected)));
            } else assert(errno == EDOM);
        }
    }
    close(fd);
}

typedef float engram_token_rows[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];

static void read_both(const ds4_engram_table *tables, uint32_t ids[2][DS4_ENGRAM_COLS], engram_token_rows *want) {
    for (int t = 0; t < 2; t++) assert(ds4_engram_read_batch(&tables[t], ids[t], 1, DS4_ENGRAM_COLS, want[t]));
}

static void test_reader(void) {
    char path[] = "/tmp/ds4-engram-reader-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    assert(unlink(path) == 0);
    static uint8_t raw[2][3][DS4_ENGRAM_ROW_BYTES];
    for (int t = 0; t < 2; t++)
        for (int r = 0; r < 3; r++) {
            for (int i = 0; i < DS4_ENGRAM_DIM; i++) raw[t][r][i] = (uint8_t)((i * (t + 3) + r) & 0x7e);
            for (int i = DS4_ENGRAM_DIM; i < DS4_ENGRAM_ROW_BYTES; i++) raw[t][r][i] = (uint8_t)(120 + 4 * t + r);
        }
    assert(pwrite(fd, raw, sizeof(raw), 0) == (ssize_t)sizeof(raw));
    const ds4_engram_table tables[2] = {{.fd = fd, .offset = 0, .rows = 3},
                                        {.fd = fd, .offset = sizeof(raw[0]), .rows = 3}};
    engram_token_rows *out = malloc(2 * sizeof(*out)), *want = malloc(2 * sizeof(*want));
    engram_token_rows *poison = malloc(sizeof(*poison));
    assert(out && want && poison);
    memset(poison, 0xff, sizeof(*poison));
    uint32_t ids[2][DS4_ENGRAM_COLS];
    const bool both[2] = {true, true};

    ds4_engram_reader *reader = ds4_engram_reader_create();
    assert(reader);
    errno = 0;
    assert(!ds4_engram_reader_wait(reader, 0) && errno == EINVAL);
    errno = 0;
    assert(!ds4_engram_reader_wait(reader, 2) && errno == EINVAL);
    const uint32_t *ids_of[2] = {ids[0], ids[1]};
    float *out_of[2] = {out[0], out[1]};
    errno = 0;
    assert(!ds4_engram_reader_start(reader, tables, both, NULL, 1, out_of) && errno == EINVAL);
    errno = 0;
    assert(!ds4_engram_reader_start(reader, tables, both, ids_of, 0, out_of) && errno == EINVAL);
    assert(ds4_engram_reader_join(reader));

    const bool owned_cases[3][2] = {{true, true}, {true, false}, {false, true}};
    for (uint32_t job = 0; job < 600; job++) {
        const bool *owned = owned_cases[job % 3];
        for (int t = 0; t < 2; t++)
            for (int j = 0; j < DS4_ENGRAM_COLS; j++) ids[t][j] = (job * 5 + (uint32_t)j * 7 + (uint32_t)t) % 3;
        read_both(tables, ids, want);
        memset(out, 0xff, 2 * sizeof(*out));
        assert(ds4_engram_reader_start(reader, tables, owned, ids_of, 1, out_of));
        errno = 0;
        assert(!ds4_engram_reader_start(reader, tables, owned, ids_of, 1, out_of) && errno == EBUSY);
        memset(ids, 0, sizeof(ids));
        if (job % 2) assert(ds4_engram_reader_wait(reader, 1) && ds4_engram_reader_wait(reader, 0));
        else if (owned[0]) assert(ds4_engram_reader_wait(reader, 0));
        assert(ds4_engram_reader_join(reader));
        assert(ds4_engram_reader_join(reader));
        for (int t = 0; t < 2; t++)
            assert(!memcmp(out[t], owned[t] ? want[t] : *poison, sizeof(out[t])));
    }

    for (int j = 0; j < DS4_ENGRAM_COLS; j++) {
        ids[0][j] = 0;
        ids[1][j] = 1;
    }
    read_both(tables, ids, want);
    uint8_t nan = 127;
    assert(pwrite(fd, &nan, 1, 0) == 1);
    memset(out, 0xff, 2 * sizeof(*out));
    assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
    errno = 0;
    assert(!ds4_engram_reader_wait(reader, 0) && errno == EDOM);
    assert(ds4_engram_reader_wait(reader, 1));
    errno = 0;
    assert(!ds4_engram_reader_join(reader) && errno == EDOM);
    assert(!memcmp(out[1], want[1], sizeof(out[1])));
    assert(pwrite(fd, raw, sizeof(raw), 0) == (ssize_t)sizeof(raw));
    memset(out, 0xff, 2 * sizeof(*out));
    assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
    assert(ds4_engram_reader_join(reader));
    assert(!memcmp(out, want, 2 * sizeof(*out)));

    assert(pwrite(fd, &nan, 1, (off_t)(sizeof(raw[0]) + sizeof(raw[0][0]))) == 1);
    memset(out, 0xff, 2 * sizeof(*out));
    assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
    assert(ds4_engram_reader_wait(reader, 0));
    assert(!memcmp(out[0], want[0], sizeof(out[0])));
    errno = 0;
    assert(!ds4_engram_reader_wait(reader, 1) && errno == EDOM);
    errno = 0;
    assert(!ds4_engram_reader_join(reader) && errno == EDOM);
    assert(pwrite(fd, raw, sizeof(raw), 0) == (ssize_t)sizeof(raw));
    for (uint32_t job = 0; job < 300; job++) {
        for (int t = 0; t < 2; t++)
            for (int j = 0; j < DS4_ENGRAM_COLS; j++) ids[t][j] = (job * 7 + (uint32_t)j * 5 + (uint32_t)t * 2) % 3;
        read_both(tables, ids, want);
        memset(out, 0xff, 2 * sizeof(*out));
        assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
        assert(ds4_engram_reader_wait(reader, 0));
        assert(!memcmp(out[0], want[0], sizeof(out[0])));
        assert(ds4_engram_reader_wait(reader, 0));
        assert(ds4_engram_reader_wait(reader, 1));
        assert(!memcmp(out[1], want[1], sizeof(out[1])));
        assert(ds4_engram_reader_join(reader));
        assert(!memcmp(out, want, 2 * sizeof(*out)));
    }

    enum { TOKENS = 5 };
    uint32_t (*batch_ids)[TOKENS * DS4_ENGRAM_COLS] = malloc(2 * sizeof(*batch_ids));
    float *batch_out[2], *batch_want[2];
    assert(batch_ids);
    for (int t = 0; t < 2; t++) {
        batch_out[t] = malloc(TOKENS * sizeof(engram_token_rows));
        batch_want[t] = malloc(TOKENS * sizeof(engram_token_rows));
        assert(batch_out[t] && batch_want[t]);
        for (int k = 0; k < TOKENS * DS4_ENGRAM_COLS; k++) batch_ids[t][k] = (uint32_t)(k * 13 + t * 5) % 3;
        assert(ds4_engram_read_batch(&tables[t], batch_ids[t], TOKENS, DS4_ENGRAM_COLS, batch_want[t]));
    }
    const uint32_t *batch_ids_of[2] = {batch_ids[0], batch_ids[1]};
    for (int round = 0; round < 3; round++) {
        const bool *owned = owned_cases[round];
        for (int t = 0; t < 2; t++) memset(batch_out[t], 0xff, TOKENS * sizeof(engram_token_rows));
        assert(ds4_engram_reader_start(reader, tables, owned, batch_ids_of, TOKENS, batch_out));
        assert(ds4_engram_reader_join(reader));
        for (int t = 0; t < 2; t++)
            for (int k = 0; k < TOKENS; k++)
                assert(!memcmp(batch_out[t] + (size_t)k * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM,
                               owned[t] ? batch_want[t] + (size_t)k * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM : *poison,
                               sizeof(engram_token_rows)));
    }
    memset(out, 0xff, 2 * sizeof(*out));
    assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
    assert(ds4_engram_reader_join(reader));
    assert(!memcmp(out, want, 2 * sizeof(*out)));
    for (int t = 0; t < 2; t++) {
        free(batch_out[t]);
        free(batch_want[t]);
    }
    free(batch_ids);

    memset(out, 0xff, 2 * sizeof(*out));
    assert(ds4_engram_reader_start(reader, tables, both, ids_of, 1, out_of));
    ds4_engram_reader_free(reader);
    assert(!memcmp(out, want, 2 * sizeof(*out)));
    ds4_engram_reader_free(NULL);
    free(out);
    free(want);
    free(poison);
    close(fd);
}

static void test_warm_defer(void) {
    char path[] = "/tmp/ds4-engram-warm-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    uint8_t data[4096];
    memset(data, 0x5a, sizeof(data));
    assert(pwrite(fd, data, sizeof(data), 0) == (ssize_t)sizeof(data));
    unsetenv("DS4_DISK_TABLE_WARM_EARLY");
    assert(ds4_disk_table_warm_pending_count() == 0);
    assert(ds4_disk_table_warm_defer_enter());
    assert(!ds4_disk_table_warm_defer_enter());
    ds4_disk_table_warm(path, 0, 2048, "test table 0");
    assert(ds4_disk_table_warm_pending_count() == 1);
    ds4_disk_table_warm(path, 0, 2048, "test table 0");
    assert(ds4_disk_table_warm_pending_count() == 1);
    ds4_disk_table_warm(path, 2048, 2048, "test table 1");
    assert(ds4_disk_table_warm_pending_count() == 2);
    ds4_disk_table_warm_flush(true);
    assert(ds4_disk_table_warm_pending_count() == 0);
    assert(ds4_disk_table_warm_defer_enter());
    ds4_disk_table_warm(path, 0, 4096, "test discard");
    assert(ds4_disk_table_warm_pending_count() == 1);
    ds4_disk_table_warm_discard();
    assert(ds4_disk_table_warm_pending_count() == 0);
    setenv("DS4_DISK_TABLE_WARM_EARLY", "1", 1);
    assert(!ds4_disk_table_warm_defer_enter());
    unsetenv("DS4_DISK_TABLE_WARM_EARLY");
    close(fd);
    assert(unlink(path) == 0);
}

static void test_disk_table_mode(void) {
    uint64_t phys = 0;
#ifdef __APPLE__
    size_t len = sizeof(phys);
    assert(sysctlbyname("hw.memsize", &phys, &len, NULL, 0) == 0 && phys > 0);
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    assert(pages > 0 && page > 0);
    phys = (uint64_t)pages * (uint64_t)page;
#endif
    const uint64_t gib = UINT64_C(1) << 30;
    const uint64_t table = phys / 4u;
    unsetenv("DS4_DISK_TABLE_CACHE");
    ds4_disk_table_note_planned(phys / 4u, phys / 4u);
    assert(ds4_disk_table_mode_for(table, "test warmed") == DS4_DISK_TABLE_WARMED);

    const uint64_t mid = phys / 2u + phys / 10u;
    if (phys > mid + 16u * gib) {
        ds4_disk_table_note_planned(mid, mid);
        assert(ds4_disk_table_mode_for(table, "test touched") == DS4_DISK_TABLE_TOUCHED);
    }

    const uint64_t tight_pct = (uint64_t)((double)phys * 0.85);
    ds4_disk_table_note_planned(tight_pct, tight_pct);
    assert(ds4_disk_table_mode_for(table, "test tight pct") == DS4_DISK_TABLE_UNCACHED);

    ds4_disk_table_note_planned(phys / 4u, tight_pct);
    assert(ds4_disk_table_mode_for(table, "test tight overrides warm") == DS4_DISK_TABLE_UNCACHED);

    if (phys > 20u * gib) {
        const uint64_t low_head = phys - 12u * gib;
        ds4_disk_table_note_planned(phys / 2u, low_head);
        assert(ds4_disk_table_mode_for(table, "test low headroom") == DS4_DISK_TABLE_UNCACHED);
    }

    setenv("DS4_DISK_TABLE_CACHE", "touched", 1);
    ds4_disk_table_note_planned(tight_pct, tight_pct);
    assert(ds4_disk_table_mode_for(table, "test env touched") == DS4_DISK_TABLE_TOUCHED);

    setenv("DS4_DISK_TABLE_CACHE", "1", 1);
    ds4_disk_table_note_planned(tight_pct, tight_pct);
    assert(ds4_disk_table_mode_for(table, "test env warm") == DS4_DISK_TABLE_WARMED);

    setenv("DS4_DISK_TABLE_CACHE", "0", 1);
    ds4_disk_table_note_planned(phys / 4u, phys / 4u);
    assert(ds4_disk_table_mode_for(table, "test env uncached") == DS4_DISK_TABLE_UNCACHED);

    unsetenv("DS4_DISK_TABLE_CACHE");
    ds4_disk_table_note_resident(0);

    const uint64_t ram_ceil = (uint64_t)((double)phys * 0.93);
    const uint64_t gpu_ceil = (uint64_t)((double)phys * 0.90);
    const uint64_t plan_hi = (uint64_t)((double)phys * 0.65);
    const uint64_t tbl_hi = (uint64_t)((double)phys * 0.25);
    ds4_disk_table_note_planned(plan_hi, plan_hi);
    ds4_disk_table_note_ceiling(gpu_ceil, ram_ceil);
    assert(ds4_disk_table_ram_ceiling() == ram_ceil);
    assert(ds4_disk_table_fits_ram(tbl_hi));
    assert(ds4_disk_table_mode_for(tbl_hi, "test ceiling warmed") == DS4_DISK_TABLE_WARMED);
    assert(!ds4_disk_table_fits_ram(tbl_hi));
    assert(ds4_disk_table_mode_for(tbl_hi, "test ceiling touched") == DS4_DISK_TABLE_TOUCHED);

    ds4_disk_table_note_planned(plan_hi, plan_hi);
    ds4_disk_table_note_ceiling(gpu_ceil, 0);
    assert(ds4_disk_table_ram_ceiling() == gpu_ceil);
    assert(ds4_disk_table_mode_for(tbl_hi, "test gpu ceiling warmed") == DS4_DISK_TABLE_WARMED);

    ds4_disk_table_note_planned(ram_ceil, ram_ceil);
    ds4_disk_table_note_ceiling(gpu_ceil, ram_ceil);
    assert(!ds4_disk_table_fits_ram(tbl_hi));
    assert(ds4_disk_table_mode_for(tbl_hi, "test ceiling tight") == DS4_DISK_TABLE_UNCACHED);

    ds4_disk_table_note_planned(plan_hi, plan_hi);
    ds4_disk_table_note_ceiling(gpu_ceil, ram_ceil);
    ds4_disk_table_note_mapped(-1, 4096u, tbl_hi);
    ds4_disk_table_note_mapped(-1, 4096u, tbl_hi);
    assert(!ds4_disk_table_fits_ram(tbl_hi));
    assert(ds4_disk_table_fits_ram((uint64_t)((double)phys * 0.02)));

    setenv("DS4_DISK_TABLE_CACHE", "1", 1);
    ds4_disk_table_note_planned(plan_hi, plan_hi);
    ds4_disk_table_note_ceiling(gpu_ceil, ram_ceil);
    assert(ds4_disk_table_fits_ram(tbl_hi));
    assert(ds4_disk_table_fits_ram_strict(tbl_hi));
    assert(ds4_disk_table_ram_capacity(tbl_hi, tbl_hi) == 1u);
    assert(ds4_disk_table_ram_capacity(tbl_hi / 2u, tbl_hi / 2u) == 2u);
    assert(ds4_disk_table_ram_capacity(ram_ceil, ram_ceil) == 0u);
    unsetenv("DS4_DISK_TABLE_CACHE");

    ds4_disk_table_note_planned(ram_ceil, ram_ceil);
    ds4_disk_table_note_ceiling(gpu_ceil, ram_ceil);
    assert(!ds4_disk_table_fits_ram_strict(0u));

    ds4_disk_rows_client *fake = (ds4_disk_rows_client *)(uintptr_t)0x1234;
    ds4_disk_rows_client *fake2 = (ds4_disk_rows_client *)(uintptr_t)0x5678;
    bool from_leader = false;
    ds4_disk_rows_use_leader(NULL);
    ds4_disk_rows_use_peer(fake, 1u << 1, false);
    assert(ds4_disk_rows_remote_for(0u, &from_leader) == NULL);
    assert(ds4_disk_rows_remote_for(1u, &from_leader) == fake && !from_leader);
    ds4_disk_rows_use_peer(fake, 1u << 0, true);
    assert(ds4_disk_rows_remote_for(0u, &from_leader) == fake && from_leader);
    assert(ds4_disk_rows_remote_for(1u, &from_leader) == NULL);
    ds4_disk_rows_use_peer_table(0u, fake, true);
    ds4_disk_rows_use_peer_table(1u, fake2, false);
    assert(ds4_disk_rows_remote_for(0u, &from_leader) == fake && from_leader);
    assert(ds4_disk_rows_remote_for(1u, &from_leader) == fake2 && !from_leader);
    ds4_disk_rows_use_peer(NULL, 0u, false);
    assert(ds4_disk_rows_remote_for(0u, &from_leader) == NULL);
    assert(ds4_disk_rows_remote_for(1u, &from_leader) == NULL);

    ds4_disk_table_note_resident(0);
}

static void test_mapped_and_ram_open(void) {
    char path[] = "/tmp/ds4_engram_map_XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const uint64_t offset = 16384u + 128u;
    uint8_t raw[2 * DS4_ENGRAM_ROW_BYTES];
    memset(raw, 0, sizeof(raw));
    for (int r = 0; r < 2; r++) {
        uint8_t *row = raw + r * DS4_ENGRAM_ROW_BYTES;
        for (int b = 0; b < 8; b++) row[DS4_ENGRAM_DIM + b] = (uint8_t)(127 + r);
        for (int j = 0; j < DS4_ENGRAM_DIM; j++) row[j] = (uint8_t)((j + r * 3) & 0x3fu);
    }
    assert(pwrite(fd, raw, sizeof(raw), (off_t)offset) == (ssize_t)sizeof(raw));

    ds4_disk_table_note_resident(0);
    setenv("DS4_DISK_TABLE_CACHE", "1", 1);
    ds4_engram_table ram_t = {.fd = -1};
    assert(ds4_engram_table_open_ram(&ram_t, path, offset, 2u));
#ifdef __APPLE__
    assert(ram_t.map != NULL && ram_t.owned_map != NULL);
#endif
    ds4_engram_table mapped_t = {.fd = -1};
    assert(ds4_engram_table_open_mapped(&mapped_t, path, offset, 2u, raw, "test mapped"));
    assert(mapped_t.map == raw && mapped_t.owned_map == NULL);
    ds4_engram_table bad_t = {.fd = -1};
    errno = 0;
    assert(!ds4_engram_table_open_mapped(&bad_t, path, offset + sizeof(raw), 2u, raw, "test bad"));
    assert(errno == EINVAL);
    uint32_t ids[DS4_ENGRAM_COLS];
    for (int i = 0; i < DS4_ENGRAM_COLS; i++) ids[i] = (uint32_t)(i & 1);
    float out_ram[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];
    float out_map[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];
    assert(ds4_engram_read_batch(&ram_t, ids, 1u, DS4_ENGRAM_COLS, out_ram));
    assert(ds4_engram_read_batch(&mapped_t, ids, 1u, DS4_ENGRAM_COLS, out_map));
    assert(memcmp(out_ram, out_map, sizeof(out_ram)) == 0);
    uint8_t alt_raw[2 * DS4_ENGRAM_ROW_BYTES];
    memcpy(alt_raw, raw, sizeof(alt_raw));
    alt_raw[0] ^= 0x15u;
    ds4_engram_table alt_mapped = {.fd = -1};
    assert(ds4_engram_table_open_mapped(&alt_mapped, path, offset, 2u, alt_raw, "test alt mapped"));
    float out_alt[DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];
    assert(ds4_engram_read_batch(&alt_mapped, ids, 1u, DS4_ENGRAM_COLS, out_alt));
    assert(memcmp(out_alt, out_ram, sizeof(out_alt)) != 0);
    ds4_engram_table_close(&alt_mapped);
    ds4_engram_table_close(&mapped_t);
    ds4_engram_table_close(&ram_t);
    ds4_disk_table_warm_discard();
    unsetenv("DS4_DISK_TABLE_CACHE");
    ds4_disk_table_note_resident(0);
    close(fd);
    assert(unlink(path) == 0);
}

int main(void) {
    test_hash();
    test_rows();
    test_all_scaled_values();
    test_reader();
    test_warm_defer();
    test_disk_table_mode();
    test_mapped_and_ram_open();
    puts("Engram hashes, history, bounded disk rows and the step reader, a table at a time: PASS");
    return 0;
}
