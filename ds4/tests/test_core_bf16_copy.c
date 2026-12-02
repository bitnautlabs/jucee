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

int main(void) {
    if (!ds4_gpu_init()) { printf("FAIL: no GPU\n"); return 1; }
    const uint32_t rows[] = { 1, 2, 3, 5, 8, 32, 2047, 2048, 2049, 5471, 8192 };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) check_rows(rows[i]);
    if (g_failures) { printf("FAIL: %d case(s)\n", g_failures); return 1; }
    printf("ok: bf16 copies exact\n");
    return 0;
}
