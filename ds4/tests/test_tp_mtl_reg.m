#import <Metal/Metal.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    int (*dereg_mr)(struct ibv_mr *);
} api_t;

static const char *try_reg(api_t *api, struct ibv_pd *pd, void *p, size_t len) {
    static char text[96];
    errno = 0;
    struct ibv_mr *mr = api->reg_mr(pd, p, len, IBV_ACCESS_LOCAL_WRITE);
    if (!mr) {
        snprintf(text, sizeof(text), "refused (%s)", strerror(errno));
        return text;
    }
    snprintf(text, sizeof(text), "registered, lkey %u", mr->lkey);
    api->dereg_mr(mr);
    return text;
}

int main(int argc, char **argv) {
    void *h = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("librdma.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "no librdma\n"); return 2; }
    api_t api;
#define LOAD(f) api.f = (__typeof__(api.f))dlsym(h, "ibv_" #f); if (!api.f) { fprintf(stderr, "no ibv_" #f "\n"); return 2; }
    LOAD(get_device_list) LOAD(free_device_list) LOAD(get_device_name) LOAD(open_device)
    LOAD(close_device) LOAD(alloc_pd) LOAD(dealloc_pd) LOAD(reg_mr) LOAD(dereg_mr)
    int num = 0;
    struct ibv_device **devs = api.get_device_list(&num);
    if (!devs || num == 0) { fprintf(stderr, "no verbs devices\n"); return 2; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 2; }
    const size_t page = (size_t)getpagesize();
    const size_t sizes[] = { 16u << 20, 64u << 20, 256u << 20, 1024u << 20 };
    for (int d = 0; d < num; d++) {
        const char *name = api.get_device_name(devs[d]);
        if (argc > 1 && strcmp(argv[1], name) != 0) continue;
        struct ibv_context *ctx = api.open_device(devs[d]);
        if (!ctx) { printf("%s: open failed\n", name); continue; }
        struct ibv_pd *pd = api.alloc_pd(ctx);
        if (!pd) { printf("%s: alloc_pd failed\n", name); api.close_device(ctx); continue; }
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
            const size_t len = sizes[s];
            void *plain = NULL;
            if (posix_memalign(&plain, page, len) != 0) { printf("%s: no memory at %zu MiB\n", name, len >> 20); break; }
            memset(plain, 1, len);
            printf("%s %4zu MiB  plain page-aligned:   %s\n", name, len >> 20, try_reg(&api, pd, plain, len));
            id<MTLBuffer> wrapped = [dev newBufferWithBytesNoCopy:plain length:len
                                         options:MTLResourceStorageModeShared deallocator:nil];
            if (wrapped) {
                id<MTLCommandQueue> q = [dev newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:wrapped range:NSMakeRange(0, len) value:7];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const unsigned char seen = ((const unsigned char *)wrapped.contents)[len - 1];
                printf("%s %4zu MiB  Metal over those pages: %s (GPU wrote %u)\n", name, len >> 20,
                       try_reg(&api, pd, wrapped.contents, len), (unsigned)seen);
            } else {
                printf("%s %4zu MiB  Metal over those pages: no buffer\n", name, len >> 20);
            }
            free(plain);
            id<MTLBuffer> own = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (own) {
                memset(own.contents, 2, len);
                printf("%s %4zu MiB  Metal-allocated buffer:  %s (contents %p, page-aligned %s)\n", name,
                       len >> 20, try_reg(&api, pd, own.contents, len), own.contents,
                       ((uintptr_t)own.contents % page) == 0 ? "yes" : "no");
            }
        }
        api.dealloc_pd(pd);
        api.close_device(ctx);
    }
    api.free_device_list(devs);
    return 0;
}
