#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define WIDTH 5120u
#define PAD 256u

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

static float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t f_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void fill_poison(ds4_gpu_tensor *t, uint64_t bytes) {
    uint8_t *p = malloc(bytes);
    memset(p, 0xa5, bytes);
    if (!ds4_gpu_tensor_write(t, 0, p, bytes)) { printf("FAIL: poison write\n"); exit(1); }
    free(p);
}

static bool tail_poisoned(const ds4_gpu_tensor *t, uint64_t from, uint64_t bytes) {
    uint8_t *p = malloc(bytes);
    if (!ds4_gpu_tensor_read(t, from, p, bytes)) { free(p); return false; }
    bool ok = true;
    for (uint64_t i = 0; i < bytes; i++) if (p[i] != 0xa5) { ok = false; break; }
    free(p);
    return ok;
}

static void check_rows(uint32_t rows) {
    const uint64_t n = (uint64_t)rows * WIDTH;
    float *src = malloc(n * 4), *back = malloc(n * 4);
    uint16_t *want = malloc(n * 2), *got = malloc(n * 2);
    const uint16_t special[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffff, 0x3f80 };
    for (uint64_t i = 0; i < n; i++) {
        uint16_t h = (uint16_t)rnd32();
        if (i < sizeof(special) / sizeof(special[0])) h = special[i];
        want[i] = h;
        src[i] = bits_f((uint32_t)h << 16);
    }
    ds4_gpu_tensor *s = ds4_gpu_tensor_alloc(n * 4 + PAD);
    ds4_gpu_tensor *b = ds4_gpu_tensor_alloc(n * 2 + PAD);
    ds4_gpu_tensor *d = ds4_gpu_tensor_alloc(n * 4 + PAD);
    if (!s || !b || !d) { printf("FAIL rows=%u: alloc\n", rows); exit(1); }
    fill_poison(b, n * 2 + PAD);
    fill_poison(d, n * 4 + PAD);
    if (!ds4_gpu_tensor_write(s, 0, src, n * 4) || !ds4_gpu_tensor_copy_f32_high_half(b, 0, s, 0, n) ||
        !ds4_gpu_tensor_read(b, 0, got, n * 2)) { printf("FAIL rows=%u: pack refused\n", rows); g_failures++; goto done; }
    for (uint64_t i = 0; i < n; i++)
        if (got[i] != want[i]) {
            printf("FAIL rows=%u: pack of a bf16-exact value at %llu gave %04x, want %04x\n", rows, (unsigned long long)i, got[i], want[i]);
            g_failures++; goto done;
        }
    if (!tail_poisoned(b, n * 2, PAD)) { printf("FAIL rows=%u: pack wrote past its rows\n", rows); g_failures++; goto done; }
    if (!ds4_gpu_tensor_copy_high_half_f32(d, 0, b, 0, n) || !ds4_gpu_tensor_read(d, 0, back, n * 4)) {
        printf("FAIL rows=%u: unpack refused\n", rows); g_failures++; goto done;
    }
    for (uint64_t i = 0; i < n; i++)
        if (f_bits(back[i]) != f_bits(src[i])) {
            printf("FAIL rows=%u: round trip at %llu gave %08x, want %08x\n", rows, (unsigned long long)i, f_bits(back[i]), f_bits(src[i]));
            g_failures++; goto done;
        }
    if (!tail_poisoned(d, n * 4, PAD)) { printf("FAIL rows=%u: unpack wrote past its rows\n", rows); g_failures++; goto done; }
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t u = rnd32() << 8 ^ rnd32();
        src[i] = bits_f(u);
        want[i] = (uint16_t)(u >> 16);
    }
    if (!ds4_gpu_tensor_write(s, 0, src, n * 4) || !ds4_gpu_tensor_copy_f32_high_half(b, 0, s, 0, n) ||
        !ds4_gpu_tensor_read(b, 0, got, n * 2)) { printf("FAIL rows=%u: high-half pack refused\n", rows); g_failures++; goto done; }
    for (uint64_t i = 0; i < n; i++)
        if (got[i] != want[i]) {
            printf("FAIL rows=%u: the high half of %08x gave %04x, want %04x\n", rows, f_bits(src[i]), got[i], want[i]);
            g_failures++; goto done;
        }
    if (rows > 1u) {
        const uint64_t off = WIDTH, m = n - 2u * WIDTH;
        fill_poison(b, n * 2 + PAD);
        if (!ds4_gpu_tensor_copy_f32_high_half(b, 2u * off, s, 4u * off, m) || !ds4_gpu_tensor_read(b, 0, got, n * 2)) {
            printf("FAIL rows=%u: offset pack refused\n", rows); g_failures++; goto done;
        }
        for (uint64_t i = 0; i < off; i++)
            if (got[i] != 0xa5a5u) { printf("FAIL rows=%u: offset pack wrote before its offset\n", rows); g_failures++; goto done; }
        for (uint64_t i = 0; i < m; i++)
            if (got[off + i] != want[off + i]) { printf("FAIL rows=%u: offset pack at %llu\n", rows, (unsigned long long)i); g_failures++; goto done; }
    }
    printf("ok rows=%u: %llu values pack and unpack bit for bit, and any float packs to its high half\n", rows, (unsigned long long)n);
done:
    ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(d);
    free(src); free(back); free(want); free(got);
}

static uint16_t f32_to_bf16_rne_ref(uint32_t x) {
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x0040u);
    const uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7FFFu + lsb) >> 16);
}

static void check_rne_and_add(uint32_t rows) {
    const uint64_t n = (uint64_t)rows * WIDTH;
    float *src_a = malloc(n * 4), *src_b = malloc(n * 4), *got_sum = malloc(n * 4);
    uint16_t *want_a = malloc(n * 2), *want_b = malloc(n * 2), *got_a = malloc(n * 2), *got_b = malloc(n * 2);
    const uint32_t edge_f32[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x00008000u, 0x00018000u,
        0x3F800000u, 0x3F807FFFu, 0x3F808000u, 0x3F808001u, 0x3F818000u,
        0xBF808000u, 0xBF818000u, 0x7F7F7FFFu, 0x7F7F8000u, 0x7F7FFFFFu,
        0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FC00001u,
        0xFFFFFFFFu,
    };
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t ua = i < sizeof(edge_f32) / sizeof(edge_f32[0]) ? edge_f32[i] : ((rnd32() << 8) ^ rnd32());
        const uint32_t ub = i < sizeof(edge_f32) / sizeof(edge_f32[0])
            ? edge_f32[(i + 5u) % (sizeof(edge_f32) / sizeof(edge_f32[0]))]
            : ((rnd32() << 8) ^ rnd32());
        src_a[i] = bits_f(ua);
        src_b[i] = bits_f(ub);
        want_a[i] = f32_to_bf16_rne_ref(ua);
        want_b[i] = f32_to_bf16_rne_ref(ub);
    }
    ds4_gpu_tensor *sa = ds4_gpu_tensor_alloc(n * 4 + PAD);
    ds4_gpu_tensor *sb = ds4_gpu_tensor_alloc(n * 4 + PAD);
    ds4_gpu_tensor *ba = ds4_gpu_tensor_alloc(n * 2 + PAD);
    ds4_gpu_tensor *bb = ds4_gpu_tensor_alloc(n * 2 + PAD);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(n * 4 + PAD);
    if (!sa || !sb || !ba || !bb || !out) { printf("FAIL rne rows=%u: alloc\n", rows); exit(1); }
    fill_poison(ba, n * 2 + PAD);
    fill_poison(bb, n * 2 + PAD);
    fill_poison(out, n * 4 + PAD);
    if (!ds4_gpu_tensor_write(sa, 0, src_a, n * 4) || !ds4_gpu_tensor_write(sb, 0, src_b, n * 4) ||
        !ds4_gpu_tensor_copy_f32_bf16_rne(ba, 0, sa, 0, n) ||
        !ds4_gpu_tensor_copy_f32_bf16_rne(bb, 0, sb, 0, n) ||
        !ds4_gpu_tensor_read(ba, 0, got_a, n * 2) || !ds4_gpu_tensor_read(bb, 0, got_b, n * 2)) {
        printf("FAIL rne rows=%u: pack refused\n", rows); g_failures++; goto done;
    }
    for (uint64_t i = 0; i < n; i++) {
        if (got_a[i] != want_a[i] || got_b[i] != want_b[i]) {
            printf("FAIL rne rows=%u: idx %llu a=%04x(want %04x) b=%04x(want %04x)\n",
                   rows, (unsigned long long)i, got_a[i], want_a[i], got_b[i], want_b[i]);
            g_failures++; goto done;
        }
    }
    if (!tail_poisoned(ba, n * 2, PAD) || !tail_poisoned(bb, n * 2, PAD)) {
        printf("FAIL rne rows=%u: pack wrote past its rows\n", rows); g_failures++; goto done;
    }
    if (n <= UINT32_MAX) {
        if (!ds4_gpu_add_bf16_tensor(out, ba, bb, (uint32_t)n) || !ds4_gpu_tensor_read(out, 0, got_sum, n * 4)) {
            printf("FAIL rne rows=%u: add refused\n", rows); g_failures++; goto done;
        }
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t ha = (want_a[i] & 0x7F80u) == 0u ? (uint32_t)(want_a[i] & 0x8000u) : (uint32_t)want_a[i];
            const uint32_t hb = (want_b[i] & 0x7F80u) == 0u ? (uint32_t)(want_b[i] & 0x8000u) : (uint32_t)want_b[i];
            const float want_s = bits_f(ha << 16) + bits_f(hb << 16);
            const uint32_t wb_raw = f_bits(want_s);
            const uint32_t wb = (wb_raw & 0x7F800000u) == 0u ? (wb_raw & 0x80000000u) : wb_raw;
            const uint32_t gb = f_bits(got_sum[i]);
            const bool both_nan = (wb & 0x7FFFFFFFu) > 0x7F800000u && (gb & 0x7FFFFFFFu) > 0x7F800000u;
            const bool both_zero = (wb & 0x7FFFFFFFu) == 0u && (gb & 0x7FFFFFFFu) == 0u;
            if (!both_nan && !both_zero && gb != wb) {
                printf("FAIL add_bf16 rows=%u: idx %llu got %08x want %08x (a=%04x b=%04x)\n",
                       rows, (unsigned long long)i, gb, wb, want_a[i], want_b[i]);
                g_failures++; goto done;
            }
        }
        if (!tail_poisoned(out, n * 4, PAD)) {
            printf("FAIL add_bf16 rows=%u: wrote past its rows\n", rows); g_failures++; goto done;
        }
    }
    if (rows > 1u) {
        const uint64_t off = WIDTH, m = n - 2u * WIDTH;
        fill_poison(ba, n * 2 + PAD);
        if (!ds4_gpu_tensor_copy_f32_bf16_rne(ba, 2u * off, sa, 4u * off, m) ||
            !ds4_gpu_tensor_read(ba, 0, got_a, n * 2)) {
            printf("FAIL rne rows=%u: offset pack refused\n", rows); g_failures++; goto done;
        }
        for (uint64_t i = 0; i < off; i++)
            if (got_a[i] != 0xa5a5u) { printf("FAIL rne rows=%u: offset pack wrote before offset\n", rows); g_failures++; goto done; }
        for (uint64_t i = 0; i < m; i++)
            if (got_a[off + i] != want_a[off + i]) { printf("FAIL rne rows=%u: offset mismatch at %llu\n", rows, (unsigned long long)i); g_failures++; goto done; }
    }
    printf("ok rne+add rows=%u: %llu values rounded RNE and summed bit for bit\n", rows, (unsigned long long)n);
done:
    ds4_gpu_tensor_free(sa); ds4_gpu_tensor_free(sb);
    ds4_gpu_tensor_free(ba); ds4_gpu_tensor_free(bb);
    ds4_gpu_tensor_free(out);
    free(src_a); free(src_b); free(got_sum);
    free(want_a); free(want_b); free(got_a); free(got_b);
}

int main(void) {
    if (!ds4_gpu_init()) { printf("FAIL: no GPU\n"); return 1; }
    const uint32_t rows[] = { 1, 2, 3, 5, 8, 32, 2047, 2048, 2049, 5471, 8192 };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) check_rows(rows[i]);
    const uint32_t rne_rows[] = { 1, 2, 8, 32, 1024, 2048 };
    for (size_t i = 0; i < sizeof(rne_rows) / sizeof(rne_rows[0]); i++) check_rne_and_add(rne_rows[i]);
    if (g_failures) { printf("FAIL: %d case(s)\n", g_failures); return 1; }
    printf("ok: bf16 copies exact\n");
    return 0;
}
