#include "../ds4_unity.c"
#include <assert.h>

enum { ROWS = 1000, WIDTH = 160, HEADS = 16, PER = 8, NGRAM = 3, EOS = 7, MAX_T = 8, CASES = 640, VOCAB = 248320 };

static const uint32_t head_vocab[HEADS] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 565};
static const uint64_t multipliers[NGRAM] = {0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull};

static void u32(FILE *f, uint32_t n) { assert(fwrite(&n, 4, 1, f) == 1); }
static void u64(FILE *f, uint64_t n) { assert(fwrite(&n, 8, 1, f) == 1); }
static void str(FILE *f, const char *s) { u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static uint16_t value(size_t row, size_t col) {
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f};
    return col < sizeof(edge)/sizeof(*edge) ? edge[col] : (uint16_t)(0x3000 + (row*17+col) % 4096);
}

static void fixture(const char *path) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, 1); u64(f, 1); u32(f, 0); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, WIDTH); u64(f, ROWS); u32(f, 30);
    const uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start);
    assert(!fseek(f, (long)start, SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fseek(f, 65536, SEEK_SET));
    for (size_t r = 0; r < ROWS; r++) {
        for (size_t c = 0; c < WIDTH; c++) {
            const uint16_t v = value(r, c);
            const uint8_t bytes[2] = {v & 255, v >> 8};
            assert(fwrite(bytes, 2, 1, f) == 1);
        }
    }
    assert(!fclose(f));
}

static void configure(void) {
    g_ds4_shape.n_embd = HEADS * WIDTH;
    g_ds4_shape.n_vocab = VOCAB;
    g_ds4_shape.n_ple_ngram = NGRAM;
    g_ds4_shape.n_ple_heads_per_ngram = PER;
    g_ds4_shape.ple_eos_id = EOS;
    uint32_t offset = 0;
    for (uint32_t h = 0; h < HEADS; h++) {
        g_ds4_qwen4_ple.head_offset[h] = offset;
        g_ds4_qwen4_ple.head_vocab[h] = head_vocab[h];
        offset += head_vocab[h];
    }
    assert(offset == ROWS);
    for (uint32_t i = 0; i < NGRAM; i++) g_ds4_qwen4_ple.multiplier[i] = multipliers[i];
    g_ds4_qwen4_ple.n_rows = ROWS;
    g_ds4_qwen4_ple.n_heads = HEADS;
}

static uint64_t rng = 0x243f6a8885a308d3ull;

static uint32_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static int pick_token(void) {
    const uint32_t r = rnd() % 16u;
    return r == 0 ? EOS : r == 1 ? 0 : r == 2 ? VOCAB - 1 : (int)(rnd() % VOCAB);
}

static void pick_case(int *prev0, int *tokens, uint32_t T) {
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = pick_token();
    for (uint32_t t = 0; t < T; t++) tokens[t] = pick_token();
}

static void host_ids(const int *prev0, const int *tokens, uint32_t T, uint32_t *ids) {
    int prev[DS4_MAX_PLE_NGRAM];
    memcpy(prev, prev0, sizeof(prev));
    for (uint32_t t = 0; t < T; t++) qwen4_ple_step(tokens[t], prev, ids + (size_t)t * HEADS);
}

typedef struct {
    ds4_gpu_tensor *tok, *out, *bad;
} gpu_bufs;

static float gpu_got[MAX_T * HEADS * WIDTH], host_want[MAX_T * HEADS * WIDTH];

static uint32_t gpu_rows(const ds4_model *m, const gpu_bufs *b, const int *prev0, const int *tokens, uint32_t T) {
    static uint32_t poison[MAX_T * HEADS * WIDTH];
    memset(poison, 0xff, sizeof(poison));
    const uint32_t zero = 0;
    assert(ds4_gpu_tensor_write(b->tok, 0, tokens, (uint64_t)T * sizeof(int32_t)));
    assert(ds4_gpu_tensor_write(b->out, 0, poison, sizeof(poison)));
    assert(ds4_gpu_tensor_write(b->bad, 0, &zero, sizeof(zero)));
    assert(qwen4_graph_ngram_rows_gpu(m, prev0, b->tok, T, b->out, b->bad));
    uint32_t bad = 2;
    assert(ds4_gpu_tensor_read(b->out, 0, gpu_got, sizeof(gpu_got)));
    assert(ds4_gpu_tensor_read(b->bad, 0, &bad, sizeof(bad)));
    const size_t n = (size_t)T * HEADS * WIDTH;
    assert(!memcmp(gpu_got + n, poison, sizeof(gpu_got) - n * sizeof(float)));
    return bad;
}

static void check_case(const ds4_model *m, const gpu_bufs *b, const int *prev0, const int *tokens, uint32_t T,
                       uint8_t *hit) {
    uint32_t ids[MAX_T * HEADS];
    host_ids(prev0, tokens, T, ids);
    assert(qwen4_ngram_read(m, ids, (size_t)T * HEADS, host_want));
    assert(gpu_rows(m, b, prev0, tokens, T) == 0);
    assert(!memcmp(host_want, gpu_got, (size_t)T * HEADS * WIDTH * sizeof(float)));
    for (uint32_t i = 0; i < T * HEADS; i++) hit[ids[i]] = 1;
}

static bool aim(const int *prev0, int *tokens, uint32_t k, uint32_t head, uint32_t want) {
    uint32_t ids[MAX_T * HEADS];
    for (int cand = 0; cand < VOCAB; cand++) {
        tokens[k] = cand;
        host_ids(prev0, tokens, k + 1u, ids);
        if (ids[k * HEADS + head] == want) return true;
    }
    return false;
}

int main(void) {
    char path[] = "/tmp/ds4-qwen-ngram-gpu-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    fixture(path);
    setenv("DS4_DISK_TABLE_CACHE", "1", 1);
    ds4_model m;
    model_open(&m, path, false, false);
    assert(m.ngram_tensor && m.ngram_map);
    configure();
    assert(ds4_gpu_add_weight_map(m.ngram_map, qwen4_ngram_map_bytes(m.ngram_tensor)));
    const gpu_bufs b = {
        ds4_gpu_tensor_alloc(MAX_T * sizeof(int32_t)),
        ds4_gpu_tensor_alloc(sizeof(gpu_got)),
        ds4_gpu_tensor_alloc(sizeof(uint32_t)),
    };
    assert(b.tok && b.out && b.bad);
    static uint8_t hit[ROWS];
    int prev0[DS4_MAX_PLE_NGRAM], tokens[MAX_T];
    uint32_t cases = 0;
    for (uint32_t c = 0; c < CASES; c++, cases++) {
        const uint32_t T = 1u + c % MAX_T;
        pick_case(prev0, tokens, T);
        check_case(&m, &b, prev0, tokens, T, hit);
    }
    for (uint32_t h = 0; h < HEADS; h++) {
        for (uint32_t edge = 0; edge < 2u; edge++, cases++) {
            const uint32_t want = g_ds4_qwen4_ple.head_offset[h] + (edge ? head_vocab[h] - 1u : 0u);
            const uint32_t T = 1u + rnd() % MAX_T, k = rnd() % T;
            pick_case(prev0, tokens, T);
            assert(aim(prev0, tokens, k, h, want));
            check_case(&m, &b, prev0, tokens, T, hit);
        }
    }
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = EOS;
    for (uint32_t t = 0; t < MAX_T; t++) tokens[t] = 0;
    check_case(&m, &b, prev0, tokens, MAX_T, hit);
    for (uint32_t i = 0; i < DS4_MAX_PLE_NGRAM; i++) prev0[i] = VOCAB - 1;
    for (uint32_t t = 0; t < MAX_T; t++) tokens[t] = VOCAB - 1;
    check_case(&m, &b, prev0, tokens, MAX_T, hit);
    cases += 2u;
    for (uint32_t h = 0; h < HEADS; h++)
        assert(hit[g_ds4_qwen4_ple.head_offset[h]] && hit[g_ds4_qwen4_ple.head_offset[h] + head_vocab[h] - 1u]);
    assert(hit[0] && hit[ROWS - 1]);

    uint32_t ids[MAX_T * HEADS];
    pick_case(prev0, tokens, 3u);
    host_ids(prev0, tokens, 3u, ids);
    const uint32_t victim = ids[HEADS + 4u];
    fd = open(path, O_WRONLY);
    assert(fd >= 0);
    const off_t at = (off_t)(65536 + (uint64_t)victim * WIDTH * 2u + 10u);
    const uint8_t nan[2] = {0xc0, 0x7f};
    assert(pwrite(fd, nan, 2, at) == 2);
    assert(gpu_rows(&m, &b, prev0, tokens, 3u) == 1u);
    static ds4_qwen4_gpu_graph rg;
    rg.round_tok = ds4_gpu_tensor_alloc(QWEN4_ROUND_WORDS * sizeof(int32_t));
    ds4_gpu_tensor *flag = rg.round_tok ? ds4_gpu_tensor_view(rg.round_tok, QWEN4_ROUND_BAD_WORD * sizeof(int32_t),
                                                               sizeof(int32_t)) : NULL;
    int32_t words[QWEN4_ROUND_WORDS];
    assert(flag && qwen4_round_tokens_reset(&rg, tokens[0]));
    assert(qwen4_graph_ngram_rows_gpu(&m, prev0, b.tok, 3u, b.out, flag));
    assert(ds4_gpu_tensor_read(rg.round_tok, 0, words, sizeof(words)) && words[QWEN4_ROUND_BAD_WORD] == 1);
    assert(qwen4_round_tokens_reset(&rg, tokens[0]));
    assert(ds4_gpu_tensor_read(rg.round_tok, 0, words, sizeof(words)) &&
           words[0] == tokens[0] && words[QWEN4_ROUND_BAD_WORD] == 0);
    ds4_gpu_tensor_free(flag);
    ds4_gpu_tensor_free(rg.round_tok);
    assert(!qwen4_ngram_read(&m, ids, 3u * HEADS, host_want) && errno == EDOM);
    const uint16_t keep = value(victim, 5);
    const uint8_t back[2] = {keep & 255, keep >> 8};
    assert(pwrite(fd, back, 2, at) == 2);
    assert(gpu_rows(&m, &b, prev0, tokens, 3u) == 0u);
    close(fd);

    ds4_gpu_tensor_free(b.tok);
    ds4_gpu_tensor_free(b.out);
    ds4_gpu_tensor_free(b.bad);
    model_close(&m);
    unlink(path);
    printf("Qwen3.8 GPU n-gram rows: %u cases at 1 to %u rows equal the host's hash and read word for word, every "
           "head's first and last row and the table's first and last row reached, a non-finite row flagged OK\n",
           cases, (unsigned)MAX_T);
    return 0;
}
