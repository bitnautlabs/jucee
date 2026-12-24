#include "../ds4_unity.c"

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
    printf("FAIL\n"); \
    exit(1); \
} } while (0)

static uint32_t glm_test_floor(void) {
    return glm_tp_head_split_min() > 64u ? glm_tp_head_split_min() : 64u;
}

static bool glm_test_same(uint32_t W, const uint32_t *a, const uint32_t *b) {
    for (uint32_t r = 0; r < W; r++) if (a[r] != b[r]) return false;
    return true;
}

static bool glm_test_today(uint32_t W, uint32_t pos0, uint32_t T,
                           uint32_t *row0, uint32_t *rows) {
    if (W < 2u || W > 8u) return false;
    if (!ds4_rows_table(W, T, 32u, 1u, row0, rows)) return false;
    const uint32_t P = DS4_GLM53_INDEX_POOL_SIZE;
    const uint32_t shift = (P - pos0 % P) % P;
    for (uint32_t r = 1; r < W; r++) row0[r] += shift;
    const uint32_t floor = glm_test_floor();
    for (uint32_t r = 0; r < W; r++) {
        const uint32_t end = r + 1u < W ? row0[r + 1u] : T;
        if (end <= row0[r] || end > T) return false;
        rows[r] = end - row0[r];
        if (rows[r] < floor) return false;
    }
    return row0[0] == 0u;
}

int main(void) {
    const uint32_t worlds[] = { 2u, 3u };
    const uint32_t chunks[] = { 2048u, 4096u, 8192u };
    const uint32_t positions[] = { 0u, 8192u, 8200u, 8201u };
    for (size_t wi = 0; wi < sizeof(worlds) / sizeof(*worlds); wi++) {
        const uint32_t W = worlds[wi];
        CHECK(setenv("DS4_TP_PREFILL_ROWS_SHARES", W == 2u ? "40,24" : "40,20,4", 1) == 0);
        ds4_glm_gpu_graph g = { .tp_world = W, .tp_rank = 0u };
        ds4_rows_plan plan = { .epoch = 1u };
        plan.weight[0] = W == 2u ? 44u : 48u;
        plan.weight[1] = W == 2u ? 20u : 12u;
        if (W == 3u) plan.weight[2] = 4u;
        ds4_rows_plan starving = { .epoch = 3u };
        starving.weight[0] = W == 2u ? 255u : 254u;
        starving.weight[1] = 1u;
        if (W == 3u) starving.weight[2] = 1u;
        for (size_t ci = 0; ci < sizeof(chunks) / sizeof(*chunks); ci++) {
            const uint32_t T = chunks[ci];
            for (size_t pi = 0; pi < sizeof(positions) / sizeof(*positions); pi++) {
                const uint32_t pos0 = positions[pi];
                uint32_t ref0[8] = { 0 }, refn[8] = { 0 };
                CHECK(glm_test_today(W, pos0, T, ref0, refn));
                uint32_t row0[8] = { 0 }, rows[8] = { 0 };
                CHECK(glm_tp_rows_table(&g, pos0, T, NULL, row0, rows));
                CHECK(glm_test_same(W, row0, ref0) && glm_test_same(W, rows, refn));
                printf("world %u T %u pos0 %u no plan: ok\n", W, T, pos0);

                uint32_t prow0[8] = { 0 }, prows[8] = { 0 };
                CHECK(glm_tp_rows_table(&g, pos0, T, &plan, prow0, prows));
                CHECK(prow0[0] == 0u);
                for (uint32_t r = 1; r < W; r++) CHECK(prow0[r] > prow0[r - 1u]);
                printf("world %u T %u pos0 %u plan rank order: ok\n", W, T, pos0);

                uint32_t base0[8] = { 0 }, basen[8] = { 0 }, tail = W - 1u;
                CHECK(ds4_rows_table_tail(W, T, 32u, 1u, &plan, &tail, base0, basen));
                const uint32_t shift =
                    (DS4_GLM53_INDEX_POOL_SIZE - pos0 % DS4_GLM53_INDEX_POOL_SIZE) %
                    DS4_GLM53_INDEX_POOL_SIZE;
                CHECK(prow0[0] == base0[0]);
                for (uint32_t r = 1; r < W; r++) {
                    CHECK(prow0[r] == base0[r] + shift);
                    CHECK((pos0 + prow0[r]) % DS4_GLM53_INDEX_POOL_SIZE == 0u);
                    CHECK((pos0 + ref0[r]) % DS4_GLM53_INDEX_POOL_SIZE == 0u);
                }
                uint32_t total = 0;
                for (uint32_t r = 0; r < W; r++) {
                    CHECK(prows[r] >= glm_test_floor());
                    total += prows[r];
                }
                CHECK(total == T);
                printf("world %u T %u pos0 %u plan rows and pool: ok\n", W, T, pos0);

                uint32_t srow0[8] = { 0 }, srows[8] = { 0 };
                uint32_t nrow0[8] = { 0 }, nrows[8] = { 0 };
                CHECK(glm_tp_rows_table(&g, pos0, T, NULL, nrow0, nrows));
                CHECK(glm_tp_rows_table(&g, pos0, T, &starving, srow0, srows));
                CHECK(glm_test_same(W, srow0, nrow0) && glm_test_same(W, srows, nrows));
                printf("world %u T %u pos0 %u refused plan: ok\n", W, T, pos0);

                if (W == 3u) {
                    CHECK(prow0[0] + prows[0] == prow0[1]);
                    CHECK(prow0[1] + prows[1] == prow0[2]);
                    CHECK(prow0[2] + prows[2] == T);
                    printf("world %u T %u pos0 %u middle rank: ok\n", W, T, pos0);
                }
            }
        }
    }
    CHECK(unsetenv("DS4_TP_PREFILL_ROWS_SHARES") == 0);
    printf("GLM rows table by plan: ok\n");
    return 0;
}
