#ifndef DS4_ENGRAM_H
#define DS4_ENGRAM_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    DS4_ENGRAM_LAYERS = 2,
    DS4_ENGRAM_NGRAM = 4,
    DS4_ENGRAM_NGRAM_MAX = 8,
    DS4_ENGRAM_HEADS = 8,
    DS4_ENGRAM_COLS = 24,
    DS4_ENGRAM_DIM = 256,
    DS4_ENGRAM_ROW_BYTES = 264,
    DS4_ENGRAM_DEAD = -1
};

typedef struct {
    const uint32_t *token_map;
    uint32_t vocab_size, compressed_vocab_size, pad_id;
    uint32_t rows[DS4_ENGRAM_LAYERS];
    uint64_t multipliers[DS4_ENGRAM_LAYERS][DS4_ENGRAM_NGRAM];
    uint32_t primes[DS4_ENGRAM_LAYERS][DS4_ENGRAM_COLS];
} ds4_engram_layout;

typedef struct {
    int32_t tail[DS4_ENGRAM_NGRAM - 1];
} ds4_engram_history;

typedef struct {
    const uint32_t *token_map;
    uint32_t vocab_size, compressed_vocab_size, pad_id;
    int32_t dead;
    bool cut;
    uint32_t layers, ngram, heads;
    const uint64_t *multipliers;
    const uint32_t *primes, *offsets;
    size_t token_stride, layer_stride;
} ds4_engram_shape;

bool ds4_engram_layout_valid(const ds4_engram_layout *layout);
void ds4_engram_history_reset(ds4_engram_history *history);
ds4_engram_shape ds4_engram_layout_shape(const ds4_engram_layout *layout);
bool ds4_engram_hash(const ds4_engram_shape *shape, int32_t *tail, uint32_t tail_len,
                     const int *tokens, const uint8_t *mask, size_t count,
                     uint32_t *rows);

typedef struct ds4_disk_rows_client ds4_disk_rows_client;

typedef struct {
    int fd;
    uint64_t offset;
    uint32_t rows;
    const uint8_t *map;
    void *owned_map;
    uint64_t owned_map_bytes;
    ds4_disk_rows_client *remote;
    uint32_t remote_table;
} ds4_engram_table;

bool ds4_engram_table_open(ds4_engram_table *table, const char *path,
                           uint64_t offset, uint32_t rows);
bool ds4_engram_table_open_ram(ds4_engram_table *table, const char *path,
                               uint64_t offset, uint32_t rows);
bool ds4_engram_table_open_mapped(ds4_engram_table *table, const char *path,
                                  uint64_t offset, uint32_t rows,
                                  const uint8_t *map, const char *what);
void ds4_engram_table_close(ds4_engram_table *table);
bool ds4_engram_table_open_remote(ds4_engram_table *table, ds4_disk_rows_client *client,
                                  uint32_t remote_table, uint32_t rows);

void ds4_disk_table_note_resident(uint64_t bytes);
void ds4_disk_table_note_planned(uint64_t mapped_weights, uint64_t planned_total);
void ds4_disk_table_note_ceiling(uint64_t gpu_ceiling, uint64_t ram_ceiling);
void ds4_disk_table_note_mapped(int fd, uint64_t offset, uint64_t bytes);
uint64_t ds4_disk_table_ram_ceiling(void);
bool ds4_disk_table_fits_ram(uint64_t table_bytes);
bool ds4_disk_table_fits_ram_strict(uint64_t table_bytes);
uint32_t ds4_disk_table_ram_capacity(uint64_t table0_bytes, uint64_t table1_bytes);
void ds4_disk_table_emit_status(const char *what, uint64_t bytes, const char *read);
typedef enum {
    DS4_DISK_TABLE_UNCACHED,
    DS4_DISK_TABLE_WARMED,
    DS4_DISK_TABLE_TOUCHED
} ds4_disk_table_mode;
ds4_disk_table_mode ds4_disk_table_mode_for(uint64_t table_bytes, const char *what);
void ds4_disk_table_warm(const char *path, uint64_t offset, uint64_t bytes, const char *what);
bool ds4_disk_table_warm_defer_enter(void);
void ds4_disk_table_warm_flush(bool wait);
void ds4_disk_table_warm_discard(void);
size_t ds4_disk_table_warm_pending_count(void);
bool ds4_engram_read(const ds4_engram_table *table, const uint32_t *rows,
                     size_t count, float *out);
bool ds4_engram_read_batch(const ds4_engram_table *table, const uint32_t *rows,
                           size_t tokens, size_t stride, float *out);

typedef struct ds4_engram_reader ds4_engram_reader;
ds4_engram_reader *ds4_engram_reader_create(void);
bool ds4_engram_reader_start(ds4_engram_reader *reader, const ds4_engram_table *tables, const bool *owned,
                             const uint32_t *const *ids, size_t tokens, float *const *out);
bool ds4_engram_reader_wait(ds4_engram_reader *reader, unsigned table);
bool ds4_engram_reader_join(ds4_engram_reader *reader);
void ds4_engram_reader_free(ds4_engram_reader *reader);

typedef struct {
    int fd;
    uint64_t offset;
    uint32_t rows, row_bytes;
} ds4_disk_rows_table;

enum { DS4_DISK_ROWS_TABLES = 4 };
typedef struct {
    ds4_disk_rows_table table[DS4_DISK_ROWS_TABLES];
    const uint8_t *map[DS4_DISK_ROWS_TABLES];
    uint32_t count;
} ds4_disk_rows_server;

bool ds4_disk_rows_from_leader_wanted(void);
void ds4_disk_rows_set_worker(bool tensor_worker);
bool ds4_disk_rows_tables_remote(void);
void ds4_disk_rows_serve(int fd, void *server);
ds4_disk_rows_client *ds4_disk_rows_client_open(int fd);
void ds4_disk_rows_client_close(ds4_disk_rows_client *client);
void ds4_disk_rows_use_leader(ds4_disk_rows_client *client);
ds4_disk_rows_client *ds4_disk_rows_leader(void);
void ds4_disk_rows_use_peer(ds4_disk_rows_client *client, uint32_t table_mask, bool from_leader);
void ds4_disk_rows_use_peer_table(uint32_t table, ds4_disk_rows_client *client, bool from_leader);
ds4_disk_rows_client *ds4_disk_rows_remote_for(uint32_t table, bool *from_leader_out);
bool ds4_disk_rows_fetch(ds4_disk_rows_client *client, uint32_t table, const uint32_t *ids,
                         size_t count, uint32_t row_bytes, uint8_t *out);

typedef bool (*ds4_disk_rows_decode_fn)(const uint8_t *raw, float *out, const void *ctx);
typedef struct {
    ds4_disk_rows_table table;
    const uint8_t *map;
    ds4_disk_rows_client *remote;
    uint32_t remote_table;
    uint32_t out_width;
    ds4_disk_rows_decode_fn decode;
    const void *decode_ctx;
} ds4_disk_rows_source;
bool ds4_disk_rows_read(const ds4_disk_rows_source *source, const uint32_t *ids, size_t count, float *out,
                        size_t readers, size_t parallel_min);
double ds4_disk_rows_waited_seconds(void);
void ds4_disk_rows_wait_begin(void);
void ds4_disk_rows_wait_end(void);
float ds4_e4m3fn_value(uint8_t code);

typedef struct ds4_rows_ahead ds4_rows_ahead;
typedef bool (*ds4_rows_ahead_read_fn)(ds4_rows_ahead *ahead, void *job);
struct ds4_rows_ahead {
    pthread_t thread;
    ds4_rows_ahead_read_fn read;
    void *job;
    uint32_t count, ready;
    bool active, ok, cancel, done;
};
bool ds4_rows_ahead_start(ds4_rows_ahead *ahead, uint32_t count, ds4_rows_ahead_read_fn read, void *job);
void ds4_rows_ahead_publish(ds4_rows_ahead *ahead, uint32_t ready);
bool ds4_rows_ahead_cancelled(ds4_rows_ahead *ahead);
bool ds4_rows_ahead_wait(ds4_rows_ahead *ahead, uint32_t ready, bool (*cancel)(void *), void *cancel_ud);
bool ds4_rows_ahead_join(ds4_rows_ahead *ahead, bool cancel);

typedef struct {
    ds4_rows_ahead *ahead[2];
    uint32_t pos[2];
    bool live[2];
} ds4_rows_ahead_pair;
void ds4_rows_ahead_pair_bind(ds4_rows_ahead_pair *pair, ds4_rows_ahead *first, ds4_rows_ahead *second);
unsigned ds4_rows_ahead_pair_claim(ds4_rows_ahead_pair *pair, uint32_t pos0);
void ds4_rows_ahead_pair_arm(ds4_rows_ahead_pair *pair, unsigned slot, uint32_t pos, bool live);
unsigned ds4_rows_ahead_pair_take(ds4_rows_ahead_pair *pair, uint32_t pos0);
void ds4_rows_ahead_pair_join(ds4_rows_ahead_pair *pair);

#endif
