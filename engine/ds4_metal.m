#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <execinfo.h>
#include <dlfcn.h>

#include <stdint.h>
#include <inttypes.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <float.h>
#include <fcntl.h>
#include <limits.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <malloc/malloc.h>
#include <mach-o/dyld.h>
#include <objc/runtime.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_image.h"
#include "ds4_status.h"
#include "ds4_tp.h"
#include "core/ds4_core_moe_exact.h"

enum {
    DS4_METAL_TENSOR_F32     = 0,
    DS4_METAL_TENSOR_F16     = 1,
    DS4_METAL_TENSOR_Q4_0    = 2,
    DS4_METAL_TENSOR_Q8_0    = 8,
    DS4_METAL_TENSOR_Q2_K    = 10,
    DS4_METAL_TENSOR_Q4_K    = 12,
    DS4_METAL_TENSOR_Q5_K    = 13,
    DS4_METAL_TENSOR_Q6_K    = 14,
    DS4_METAL_TENSOR_Q8_K    = 15,
    DS4_METAL_TENSOR_IQ2_XXS = 16,
    DS4_METAL_TENSOR_BF16    = 30,
    DS4_METAL_TENSOR_MXFP4   = 39,
};

@class DS4MetalQ4ExpertTable;

static id<MTLDevice> g_device;
static id<MTLCommandQueue> g_queue;
static id<MTLLibrary> g_library;
static id<MTLCommandBuffer> g_batch_cb;
static id<MTLComputeCommandEncoder> g_batch_enc;
static BOOL g_batch_encoder_concurrent;
static BOOL g_batch_has_work;
static int g_batch_hold;
static int g_batch_hold_depth;
static BOOL g_batch_nowait_outstanding;
static BOOL g_held_encoding;
static BOOL g_held_failed;
static NSUInteger g_held_transient_mark;
static uint64_t g_engine_commits;
static uint64_t g_tp_pending_release;
static uint64_t g_tp_kick_first, g_tp_kick_last;
static int ds4_gpu_tp_pending_block(void);
static void ds4_gpu_tp_release_note(void);
static void ds4_gpu_tp_commit_note(void);
static void ds4_gpu_tp_abort_coherent_waits(void);
static void ds4_gpu_tp_fail_and_abort(void);
static uint32_t ds4_gpu_tp_coherent_timed_out_seq(int *is_batch);

static int ds4_gpu_held_refuses(const char *what) {
    if (!g_held_encoding) return 0;
    static BOOL said;
    if (!said) fprintf(stderr, "ds4: a held round's encode reached %s; such rounds are dropped\n", what);
    said = YES;
    g_held_failed = YES;
    return 1;
}


#define DS4_TIMELINE_NAME_MAX 80
#define DS4_TIMELINE_SAMPLES_PER_BUFFER 4096
typedef struct {
    uintptr_t caller;
    uint32_t n_dispatch;
    uint32_t tg[3];
    uint32_t tpt[3];
    char kernel[DS4_TIMELINE_NAME_MAX];
} ds4_timeline_rec;

@interface DS4TimelineBatch : NSObject {
@public
    NSMutableArray<id<MTLCounterSampleBuffer>> *samples;
    ds4_timeline_rec *recs;
    uint32_t count;
    uint32_t cap;
    uint64_t seq;
}
@end
@implementation DS4TimelineBatch
- (void)dealloc { free(recs); }
@end

static BOOL g_timeline_enabled;
static FILE *g_timeline_file;
static pthread_mutex_t g_timeline_mutex = PTHREAD_MUTEX_INITIALIZER;
static DS4TimelineBatch *g_timeline_batch;
static uint64_t g_timeline_seq;
static NSMutableDictionary<NSNumber *, NSString *> *g_timeline_pso_names;
static id<MTLCounterSet> g_timeline_counter_set;
static BOOL g_timeline_encoder_hooked;

static void ds4_gpu_timeline_note_pso_name(id pso, NSString *name) {
    if (!g_timeline_enabled || !pso || !name) return;
    pthread_mutex_lock(&g_timeline_mutex);
    if (!g_timeline_pso_names) g_timeline_pso_names = [NSMutableDictionary dictionary];
    g_timeline_pso_names[@((uintptr_t)pso)] = name;
    pthread_mutex_unlock(&g_timeline_mutex);
}

@interface NSObject (DS4TimelineSwizzle)
- (id)ds4_tl_newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                                            error:(NSError * __autoreleasing *)error NS_RETURNS_RETAINED;
- (id)ds4_tl_newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            options:(MTLPipelineOption)options
                                         reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                              error:(NSError * __autoreleasing *)error NS_RETURNS_RETAINED;
- (void)ds4_tl_setComputePipelineState:(id<MTLComputePipelineState>)pso;
- (void)ds4_tl_dispatchThreadgroups:(MTLSize)tg threadsPerThreadgroup:(MTLSize)tpt;
- (void)ds4_tl_dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)tpt;
@end

static ds4_timeline_rec *ds4_gpu_timeline_current_rec(void) {
    DS4TimelineBatch *b = g_timeline_batch;
    if (!b || b->count == 0) return NULL;
    return &b->recs[b->count - 1];
}

@implementation NSObject (DS4TimelineSwizzle)
- (id)ds4_tl_newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                                            error:(NSError * __autoreleasing *)error {
    id pso = [self ds4_tl_newComputePipelineStateWithFunction:fn error:error];
    ds4_gpu_timeline_note_pso_name(pso, [fn name]);
    return pso;
}
- (id)ds4_tl_newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            options:(MTLPipelineOption)options
                                         reflection:(MTLAutoreleasedComputePipelineReflection *)reflection
                                              error:(NSError * __autoreleasing *)error {
    id pso = [self ds4_tl_newComputePipelineStateWithDescriptor:descriptor
                                                        options:options
                                                     reflection:reflection
                                                          error:error];
    ds4_gpu_timeline_note_pso_name(pso, [[descriptor computeFunction] name]);
    return pso;
}
- (void)ds4_tl_setComputePipelineState:(id<MTLComputePipelineState>)pso {
    [self ds4_tl_setComputePipelineState:pso];
    ds4_timeline_rec *rec = ds4_gpu_timeline_current_rec();
    if (!rec) return;
    NSString *name = nil;
    pthread_mutex_lock(&g_timeline_mutex);
    if (g_timeline_pso_names) name = g_timeline_pso_names[@((uintptr_t)pso)];
    pthread_mutex_unlock(&g_timeline_mutex);
    const char *cname = name ? [name UTF8String] : "?";
    if (rec->kernel[0] == '\0') {
        snprintf(rec->kernel, sizeof(rec->kernel), "%s", cname);
    } else if (strstr(rec->kernel, cname) == NULL) {
        size_t used = strlen(rec->kernel);
        if (used + 1 < sizeof(rec->kernel))
            snprintf(rec->kernel + used, sizeof(rec->kernel) - used, "+%s", cname);
    }
}
- (void)ds4_tl_dispatchThreadgroups:(MTLSize)tg threadsPerThreadgroup:(MTLSize)tpt {
    [self ds4_tl_dispatchThreadgroups:tg threadsPerThreadgroup:tpt];
    ds4_timeline_rec *rec = ds4_gpu_timeline_current_rec();
    if (!rec) return;
    if (rec->n_dispatch == 0) {
        rec->tg[0] = (uint32_t)tg.width; rec->tg[1] = (uint32_t)tg.height; rec->tg[2] = (uint32_t)tg.depth;
        rec->tpt[0] = (uint32_t)tpt.width; rec->tpt[1] = (uint32_t)tpt.height; rec->tpt[2] = (uint32_t)tpt.depth;
    }
    rec->n_dispatch++;
}
- (void)ds4_tl_dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)tpt {
    [self ds4_tl_dispatchThreads:threads threadsPerThreadgroup:tpt];
    ds4_timeline_rec *rec = ds4_gpu_timeline_current_rec();
    if (!rec) return;
    if (rec->n_dispatch == 0) {
        rec->tg[0] = (uint32_t)((threads.width + tpt.width - 1) / (tpt.width ? tpt.width : 1));
        rec->tg[1] = (uint32_t)((threads.height + tpt.height - 1) / (tpt.height ? tpt.height : 1));
        rec->tg[2] = (uint32_t)((threads.depth + tpt.depth - 1) / (tpt.depth ? tpt.depth : 1));
        rec->tpt[0] = (uint32_t)tpt.width; rec->tpt[1] = (uint32_t)tpt.height; rec->tpt[2] = (uint32_t)tpt.depth;
    }
    rec->n_dispatch++;
}
@end

static void ds4_gpu_timeline_swizzle(Class cls, SEL orig, SEL repl) {
    Method m_orig = class_getInstanceMethod(cls, orig);
    Method m_repl = class_getInstanceMethod(cls, repl);
    if (!m_orig || !m_repl) {
        fprintf(stderr, "ds4: timeline hook missing for %s\n", sel_getName(orig));
        return;
    }
    if (class_addMethod(cls, orig, method_getImplementation(m_repl),
                        method_getTypeEncoding(m_orig))) {
        class_replaceMethod(cls, repl, method_getImplementation(m_orig),
                            method_getTypeEncoding(m_orig));
    } else {
        method_exchangeImplementations(m_orig, m_repl);
    }
}

static void ds4_gpu_timeline_probe(id<MTLDevice> device) {
    static int probed;
    if (probed) return;
    probed = 1;
    const char *path = getenv("DS4_METAL_ENCODER_TIMELINE");
    if (!path || !path[0] || !device) return;
    char path_pid[1024];
    const char *pp = strstr(path, "%p");
    if (pp && strlen(path) + 16u < sizeof(path_pid)) {
        snprintf(path_pid, sizeof(path_pid), "%.*s%d%s", (int)(pp - path), path, (int)getpid(), pp + 2);
        path = path_pid;
    }
    g_timeline_file = fopen(path, "a");
    if (!g_timeline_file) {
        fprintf(stderr, "ds4: cannot open encoder timeline %s\n", path);
        return;
    }
    for (id<MTLCounterSet> cs in [device counterSets]) {
        if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) g_timeline_counter_set = cs;
    }
    if (!g_timeline_counter_set ||
        ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        fprintf(stderr, "ds4: encoder timeline unsupported on this device\n");
        fclose(g_timeline_file);
        g_timeline_file = NULL;
        return;
    }
    g_timeline_enabled = YES;
    Class dev_cls = object_getClass(device);
    ds4_gpu_timeline_swizzle(dev_cls,
        @selector(newComputePipelineStateWithFunction:error:),
        @selector(ds4_tl_newComputePipelineStateWithFunction:error:));
    ds4_gpu_timeline_swizzle(dev_cls,
        @selector(newComputePipelineStateWithDescriptor:options:reflection:error:),
        @selector(ds4_tl_newComputePipelineStateWithDescriptor:options:reflection:error:));
    fprintf(g_timeline_file, "# ds4 encoder timeline; slide=0x%llx pid=%d\n",
            (unsigned long long)_dyld_get_image_vmaddr_slide(0), (int)getpid());
    fprintf(g_timeline_file, "# B <seq> <n_encoders> <gpu_start_ns> <gpu_end_ns>\n");
    fprintf(g_timeline_file, "# E <seq> <idx> <start_ns> <end_ns> <dur_us> <gap_us> <caller_unslid> <n_dispatch> <tg> <tpt> <kernel>\n");
    fflush(g_timeline_file);
    fprintf(stderr, "ds4: encoder timeline -> %s\n", path);
}

static void ds4_gpu_timeline_hook_encoder(id<MTLComputeCommandEncoder> enc) {
    if (g_timeline_encoder_hooked || !enc) return;
    g_timeline_encoder_hooked = YES;
    Class cls = object_getClass(enc);
    ds4_gpu_timeline_swizzle(cls, @selector(setComputePipelineState:),
                             @selector(ds4_tl_setComputePipelineState:));
    ds4_gpu_timeline_swizzle(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                             @selector(ds4_tl_dispatchThreadgroups:threadsPerThreadgroup:));
    ds4_gpu_timeline_swizzle(cls, @selector(dispatchThreads:threadsPerThreadgroup:),
                             @selector(ds4_tl_dispatchThreads:threadsPerThreadgroup:));
}

static void ds4_gpu_timeline_resolve(DS4TimelineBatch *b, id<MTLCommandBuffer> cb) {
    if (!b || !g_timeline_file) return;
    pthread_mutex_lock(&g_timeline_mutex);
    fprintf(g_timeline_file, "B %llu %u %.0f %.0f\n", (unsigned long long)b->seq, b->count,
            cb.GPUStartTime * 1e9, cb.GPUEndTime * 1e9);
    uint64_t prev_end = 0;
    for (uint32_t i = 0; i < b->count; i++) {
        const uint32_t sb_index = i / (DS4_TIMELINE_SAMPLES_PER_BUFFER / 2);
        const uint32_t slot = (i % (DS4_TIMELINE_SAMPLES_PER_BUFFER / 2)) * 2u;
        uint64_t start = 0, end = 0;
        if (sb_index < [b->samples count]) {
            NSData *d = [b->samples[sb_index] resolveCounterRange:NSMakeRange(slot, 2)];
            if (d && [d length] >= 2 * sizeof(uint64_t)) {
                const uint64_t *ts = (const uint64_t *)[d bytes];
                start = ts[0];
                end = ts[1];
            }
        }
        const ds4_timeline_rec *r = &b->recs[i];
        const double dur_us = (end >= start) ? (double)(end - start) / 1000.0 : -1.0;
        const double gap_us = (prev_end && start >= prev_end) ? (double)(start - prev_end) / 1000.0 : 0.0;
        fprintf(g_timeline_file, "E %llu %u %llu %llu %.2f %.2f 0x%llx %u %ux%ux%u %ux%ux%u %s\n",
                (unsigned long long)b->seq, i,
                (unsigned long long)start, (unsigned long long)end, dur_us, gap_us,
                (unsigned long long)(r->caller - (uintptr_t)_dyld_get_image_vmaddr_slide(0)),
                r->n_dispatch, r->tg[0], r->tg[1], r->tg[2], r->tpt[0], r->tpt[1], r->tpt[2],
                r->kernel[0] ? r->kernel : "?");
        if (end) prev_end = end;
    }
    fflush(g_timeline_file);
    pthread_mutex_unlock(&g_timeline_mutex);
}

static void ds4_gpu_timeline_attach(id<MTLCommandBuffer> cb) {
    if (!g_timeline_enabled || !cb) return;
    DS4TimelineBatch *b = [DS4TimelineBatch new];
    b->samples = [NSMutableArray array];
    b->cap = 1024;
    b->recs = calloc(b->cap, sizeof(ds4_timeline_rec));
    b->count = 0;
    b->seq = ++g_timeline_seq;
    g_timeline_batch = b;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        ds4_gpu_timeline_resolve(b, done);
    }];
}

static id<MTLComputeCommandEncoder> ds4_gpu_timeline_new_encoder(
        id<MTLCommandBuffer> cb, BOOL concurrent, uintptr_t caller) {
    DS4TimelineBatch *b = g_timeline_batch;
    if (!b) return nil;
    const uint32_t per_buffer = DS4_TIMELINE_SAMPLES_PER_BUFFER / 2;
    const uint32_t sb_index = b->count / per_buffer;
    if (sb_index >= [b->samples count]) {
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = g_timeline_counter_set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = DS4_TIMELINE_SAMPLES_PER_BUFFER;
        NSError *error = nil;
        id<MTLCounterSampleBuffer> sb = [g_device newCounterSampleBufferWithDescriptor:d error:&error];
        if (!sb) {
            fprintf(stderr, "ds4: timeline sample buffer failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return nil;
        }
        [b->samples addObject:sb];
    }
    if (b->count == b->cap) {
        b->cap *= 2;
        b->recs = realloc(b->recs, (size_t)b->cap * sizeof(ds4_timeline_rec));
    }
    const uint32_t slot = (b->count % per_buffer) * 2u;
    MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
    pd.dispatchType = concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    MTLComputePassSampleBufferAttachmentDescriptor *att = pd.sampleBufferAttachments[0];
    att.sampleBuffer = b->samples[sb_index];
    att.startOfEncoderSampleIndex = slot;
    att.endOfEncoderSampleIndex = slot + 1u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:pd];
    if (!enc) return nil;
    ds4_timeline_rec *rec = &b->recs[b->count++];
    memset(rec, 0, sizeof(*rec));
    rec->caller = caller;
    ds4_gpu_timeline_hook_encoder(enc);
    return enc;
}
static void ds4_gpu_close_batch_encoder(void);
#define DS4_TAPE_MAX_BIND 31u
static int g_verify_join;
static int g_verify_join_kv_stage;
void ds4_gpu_verify_join_kv_stage(int on) { g_verify_join_kv_stage = on; }
@interface DS4TapeStep : NSObject {
@public
    id<MTLComputePipelineState> pso;
    id<MTLBuffer> buf[DS4_TAPE_MAX_BIND];
    NSUInteger off[DS4_TAPE_MAX_BIND];
    NSData *bytes[DS4_TAPE_MAX_BIND];
    NSUInteger tgmem[4];
    MTLSize grid;
    MTLSize tpt;
    BOOL threads;
    BOOL join;
    NSArray *res;
    NSArray *res_usage;
}
@end
@implementation DS4TapeStep
@end

@interface DS4TapeEncoder : NSObject {
@public
    id<MTLComputePipelineState> pso;
    id<MTLBuffer> buf[DS4_TAPE_MAX_BIND];
    NSUInteger off[DS4_TAPE_MAX_BIND];
    NSData *bytes[DS4_TAPE_MAX_BIND];
    NSUInteger tgmem[4];
    NSMutableArray *pending_res;
    NSMutableArray *pending_usage;
    NSMutableArray<DS4TapeStep *> *steps;
    BOOL failed;
}
@end
@implementation DS4TapeEncoder
- (instancetype)init {
    if ((self = [super init])) {
        steps = [NSMutableArray array];
        pending_res = [NSMutableArray array];
        pending_usage = [NSMutableArray array];
    }
    return self;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { pso = p; }
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (i >= DS4_TAPE_MAX_BIND) { failed = YES; return; }
    buf[i] = b; off[i] = o; bytes[i] = nil;
}
- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i {
    if (i >= DS4_TAPE_MAX_BIND) { failed = YES; return; }
    bytes[i] = [NSData dataWithBytes:p length:l]; buf[i] = nil; off[i] = 0;
}
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i {
    if (i >= 4) { failed = YES; return; }
    tgmem[i] = l;
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
    if (!r) return;
    [pending_res addObject:r];
    [pending_usage addObject:@(u)];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)c usage:(MTLResourceUsage)u {
    for (NSUInteger k = 0; k < c; k++) [self useResource:r[k] usage:u];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope { (void)scope; }
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)c {
    (void)r; (void)c;
}
- (void)endEncoding {}
- (MTLDispatchType)dispatchType { return MTLDispatchTypeSerial; }
- (void)ds4_tape_snap:(MTLSize)g tpt:(MTLSize)t threads:(BOOL)th {
    if (!pso) { failed = YES; return; }
    DS4TapeStep *st = [DS4TapeStep new];
    st->pso = pso;
    for (NSUInteger i = 0; i < DS4_TAPE_MAX_BIND; i++) {
        st->buf[i] = buf[i]; st->off[i] = off[i]; st->bytes[i] = bytes[i];
    }
    for (NSUInteger i = 0; i < 4; i++) st->tgmem[i] = tgmem[i];
    st->grid = g; st->tpt = t; st->threads = th;
    st->join = g_verify_join != 0;
    if ([pending_res count]) {
        st->res = [pending_res copy];
        st->res_usage = [pending_usage copy];
        [pending_res removeAllObjects];
        [pending_usage removeAllObjects];
    }
    [steps addObject:st];
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self ds4_tape_snap:g tpt:t threads:NO];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self ds4_tape_snap:g tpt:t threads:YES];
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)sel {
    NSMethodSignature *sig = [super methodSignatureForSelector:sel];
    if (sig) return sig;
    struct objc_method_description d =
        protocol_getMethodDescription(@protocol(MTLComputeCommandEncoder), sel, YES, YES);
    if (!d.types) d = protocol_getMethodDescription(@protocol(MTLCommandEncoder), sel, YES, YES);
    if (!d.types) d = protocol_getMethodDescription(@protocol(MTLComputeCommandEncoder), sel, NO, YES);
    return d.types ? [NSMethodSignature signatureWithObjCTypes:d.types] :
                     [NSMethodSignature signatureWithObjCTypes:"v@:"];
}
- (void)forwardInvocation:(NSInvocation *)inv {
    static int warned;
    if (!warned++) fprintf(stderr, "ds4: dispatch tape cannot record %s\n", sel_getName([inv selector]));
    failed = YES;
}
@end

static DS4TapeEncoder *g_tape_rec;

static BOOL g_verify_conc;
static int g_draft_kernels;
void ds4_gpu_set_draft_kernels(int on) {
    g_draft_kernels = on && getenv("DS4_DSPARK_GENERIC_KERNELS") == NULL;
}
static uint64_t g_verify_dispatches, g_verify_encoders, g_verify_blits, g_verify_barriers;
uint64_t ds4_gpu_verify_barriers(void) { return g_verify_barriers; }
void ds4_gpu_verify_counts(uint64_t *dispatches, uint64_t *encoders, uint64_t *blits) {
    *dispatches = g_verify_dispatches;
    *encoders = g_verify_encoders;
    *blits = g_verify_blits;
}
@interface DS4BarrierEncoder : NSObject {
@public
    id<MTLComputeCommandEncoder> real;
}
@end
@implementation DS4BarrierEncoder
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { [real setComputePipelineState:p]; }
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [real setBuffer:b offset:o atIndex:i]; }
- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i { [real setBytes:p length:l atIndex:i]; }
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i { [real setThreadgroupMemoryLength:l atIndex:i]; }
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u { [real useResource:r usage:u]; }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    g_verify_dispatches++;
    if (!g_verify_join) {
        g_verify_barriers++;
        [real memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [real dispatchThreadgroups:g threadsPerThreadgroup:t];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    g_verify_dispatches++;
    if (!g_verify_join) {
        g_verify_barriers++;
        [real memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [real dispatchThreads:g threadsPerThreadgroup:t];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b
                          indirectBufferOffset:(NSUInteger)o
                         threadsPerThreadgroup:(MTLSize)t {
    g_verify_dispatches++;
    if (!g_verify_join) {
        g_verify_barriers++;
        [real memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [real dispatchThreadgroupsWithIndirectBuffer:b indirectBufferOffset:o threadsPerThreadgroup:t];
}
- (void)endEncoding {}
- (MTLDispatchType)dispatchType { return MTLDispatchTypeSerial; }
- (id)forwardingTargetForSelector:(SEL)sel { (void)sel; return real; }
@end
static DS4BarrierEncoder *g_barrier_enc;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
enum {
    DS4_M4_SLOTS = 6,
    DS4_M4_CONST_BYTES = 4u * 1024u * 1024u,
    DS4_M4_RES_HT_CAP = 16384u,
    DS4_M4_RES_HT_MASK = DS4_M4_RES_HT_CAP - 1u
};
API_AVAILABLE(macos(26.0))
@interface DS4Metal4Encoder : NSObject {
@public
    BOOL has_work;
    BOOL last_was_blit;
    BOOL in_conc_group;
    BOOL explicit_conc_mode;
    id<MTLComputePipelineState> last_pso;
}
@end
API_AVAILABLE(macos(26.0)) static id<MTL4CommandQueue> g_m4_queue;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandAllocator> g_m4_alloc[DS4_M4_SLOTS];
API_AVAILABLE(macos(26.0)) static id<MTL4CommandBuffer> g_m4_cb[DS4_M4_SLOTS];
API_AVAILABLE(macos(26.0)) static id<MTL4CommandBuffer> g_m4_cur_cb;
API_AVAILABLE(macos(26.0)) static id<MTL4ComputeCommandEncoder> g_m4_enc;
API_AVAILABLE(macos(26.0)) static id<MTL4ArgumentTable> g_m4_arg_table;
API_AVAILABLE(macos(15.0)) static id<MTLResidencySet> g_m4_res_set;
static id g_m4_attached_model_res;
static id g_m4_attached_session_res;
static int g_m4_ext_res_dirty = 1;
API_AVAILABLE(macos(26.0)) static DS4Metal4Encoder *g_m4_enc_proxy;
static id g_m4_sentinel_cb;
static id<MTLSharedEvent> g_m4_event;
static uint64_t g_m4_seq, g_m4_pending_seq, g_m4_cb_gen;
static BOOL g_m4_has_pending;
static int g_m4_has_pending_atomic;
static int g_m4_in_use;
static id<MTLBuffer> g_m4_const_buf[DS4_M4_SLOTS];
static NSMutableArray<id<MTLBuffer>> *g_m4_slot_extra[DS4_M4_SLOTS];
static uint64_t g_m4_slot_seq[DS4_M4_SLOTS];
static BOOL g_m4_slot_pinned[DS4_M4_SLOTS];
static uint32_t g_m4_next_slot;
static int g_m4_cur_slot = -1;
static BOOL g_m4_active;
static int g_m4_active_atomic;
static id<MTLBuffer> g_m4_cur_const_buf;
static NSUInteger g_m4_cur_const_off, g_m4_cur_const_cap;
static uintptr_t g_m4_res_ht[DS4_M4_RES_HT_CAP];
static uint32_t g_m4_res_count;
static uint32_t g_m4_res_tombstones;
static int g_m4_res_dirty;
static pthread_mutex_t g_m4_res_set_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_m4_res_rm_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray *g_m4_res_deferred_remove;
static BOOL g_m4_init_tried;

static int ds4_gpu_m4_open_encoder(void);
static void ds4_gpu_m4_close_encoder_hard(void);
static void ds4_gpu_m4_set_active(BOOL active);
static void ds4_gpu_m4_res_remove(id a);
static void ds4_gpu_m4_res_remove_array(NSArray *arr);
static void ds4_gpu_m4_res_flush_deferred(void);
static void ds4_gpu_m4_res_commit_if_dirty(void);
static void ds4_gpu_m4_detach_ext_res(id rs);
static inline void ds4_gpu_m4_mark_ext_res_dirty(void) {
    __atomic_store_n(&g_m4_ext_res_dirty, 1, __ATOMIC_RELEASE);
}
static int ds4_gpu_m4_drain(const char *label);
static void ds4_gpu_m4_shutdown(void);
#else
static inline void ds4_gpu_m4_res_remove(id a) { (void)a; }
static inline void ds4_gpu_m4_res_remove_array(NSArray *arr) { (void)arr; }
static inline void ds4_gpu_m4_res_commit_if_dirty(void) {}
static inline void ds4_gpu_m4_detach_ext_res(id rs) { (void)rs; }
static inline void ds4_gpu_m4_mark_ext_res_dirty(void) {}
static inline int ds4_gpu_m4_drain(const char *label) { (void)label; return 1; }
static inline void ds4_gpu_m4_shutdown(void) {}
#endif

static inline void ds4_gpu_release_transient_array(NSMutableArray<id<MTLBuffer>> *arr) {
    if (!arr || [arr count] == 0) return;
    @autoreleasepool {
        NSArray *items = [arr copy];
        [arr removeAllObjects];
        ds4_gpu_m4_res_remove_array(items);
    }
}

void ds4_gpu_verify_join(int on) {
    g_verify_join = on;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (!on && g_m4_enc_proxy) g_m4_enc_proxy->in_conc_group = NO;
    }
#endif
}

void ds4_gpu_set_verify_concurrent(int on) {
    const BOOL want = on && getenv("DS4_VERIFY_ROWS_SERIAL_ENCODER") == NULL;
    if (want == g_verify_conc) return;
    if (g_batch_enc) {
        [g_batch_enc endEncoding];
        g_batch_enc = nil;
    }
    g_verify_conc = want;
}
static int g_rows_r8;
static uint32_t g_rows_r8_min_out;
void ds4_gpu_set_rows_r8(int on) {
    g_rows_r8 = on && getenv("DS4_VERIFY_ROWS_R8") != NULL;
    const char *e = getenv("DS4_VERIFY_ROWS_R8_MIN_OUT");
    g_rows_r8_min_out = on && e ? (uint32_t)strtoul(e, NULL, 10) : 0u;
}
static uint32_t g_tape_slot;
static NSMutableDictionary<NSString *, id<MTLBuffer>> *g_tape_scratch;
enum { DS4_TAPE_MAX_SWAPS = 64 };
static id<MTLBuffer> __strong *g_tape_swap_ptr[DS4_TAPE_MAX_SWAPS];
static NSUInteger *g_tape_swap_cap_ptr[DS4_TAPE_MAX_SWAPS];
static id<MTLBuffer> g_tape_swap_saved[DS4_TAPE_MAX_SWAPS];
static NSUInteger g_tape_swap_saved_cap[DS4_TAPE_MAX_SWAPS];
static uint32_t g_tape_swaps;

static void ds4_gpu_tape_restore_scratch(void) {
    for (uint32_t i = 0; i < g_tape_swaps; i++) {
        *g_tape_swap_ptr[i] = g_tape_swap_saved[i];
        *g_tape_swap_cap_ptr[i] = g_tape_swap_saved_cap[i];
        g_tape_swap_saved[i] = nil;
    }
    g_tape_swaps = 0;
}

int ds4_gpu_tape_begin_row(uint32_t row) {
    if (g_tape_rec || !g_batch_cb) return 0;
    if (!g_verify_conc) ds4_gpu_close_batch_encoder();
    g_tape_rec = [DS4TapeEncoder new];
    g_tape_slot = row;
    g_tape_swaps = 0;
    return g_tape_rec != nil;
}

int ds4_gpu_tape_begin(void) {
    return ds4_gpu_tape_begin_row(0);
}

void *ds4_gpu_tape_end(void) {
    DS4TapeEncoder *t = g_tape_rec;
    g_tape_rec = nil;
    ds4_gpu_tape_restore_scratch();
    g_tape_slot = 0;
    if (!t || t->failed) return NULL;
    return (__bridge_retained void *)t;
}

uint32_t ds4_gpu_tape_steps(void *tape) {
    if (!tape) return 0;
    DS4TapeEncoder *t = (__bridge DS4TapeEncoder *)tape;
    return (uint32_t)[t->steps count];
}

void ds4_gpu_tape_free(void *tape) {
    if (!tape) return;
    DS4TapeEncoder *t = (__bridge_transfer DS4TapeEncoder *)tape;
    (void)t;
}

int ds4_gpu_tapes_replay(void **tapes, uint32_t n) {
    return ds4_gpu_tapes_replay_extra(tapes, n, NULL, 0);
}

int ds4_gpu_tapes_replay_extra(void **tapes, uint32_t n, void *extra, uint32_t extra_step) {
    if (!g_batch_cb || !tapes || n == 0 || g_tape_rec) return 0;
    static int names_left = -1;
    if (names_left < 0) names_left = getenv("DS4_VERIFY_ROWS_TAPE_NAMES") ? 40 : 0;
    if (names_left > 0 && g_timeline_enabled && tapes[0]) {
        names_left--;
        DS4TapeEncoder *t0 = (__bridge DS4TapeEncoder *)tapes[0];
        fprintf(stderr, "ds4: tape rows %u steps %lu:", n, (unsigned long)[t0->steps count]);
        for (DS4TapeStep *st in t0->steps) {
            pthread_mutex_lock(&g_timeline_mutex);
            NSString *nm = g_timeline_pso_names[@((uintptr_t)st->pso)];
            pthread_mutex_unlock(&g_timeline_mutex);
            fprintf(stderr, " %s[%lux%lux%lu]", nm ? [nm UTF8String] : "?",
                    (unsigned long)st->grid.width, (unsigned long)st->grid.height, (unsigned long)st->grid.depth);
        }
        fprintf(stderr, "\n");
    }
    @autoreleasepool {
        NSUInteger max_steps = 0;
        DS4TapeEncoder *xt = (__bridge DS4TapeEncoder *)extra;
        if (xt && extra_step + [xt->steps count] > max_steps) max_steps = extra_step + [xt->steps count];
        for (uint32_t r = 0; r < n; r++) {
            DS4TapeEncoder *t = (__bridge DS4TapeEncoder *)tapes[r];
            if (!t) return 0;
            if ([t->steps count] > max_steps) max_steps = [t->steps count];
        }
        if (max_steps == 0) return 1;
        BOOL m4_on = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            m4_on = g_m4_active;
        }
#endif
        const BOOL shared_enc = g_verify_conc && !g_batch_encoder_concurrent &&
                                !(g_timeline_enabled && g_timeline_batch);
        id<MTLComputeCommandEncoder> enc = nil;
        if (shared_enc && !m4_on) {
            if (!g_batch_enc) {
                g_batch_enc = [g_batch_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                g_verify_encoders++;
            }
            enc = g_batch_enc;
        } else {
            ds4_gpu_close_batch_encoder();
            enc = [g_batch_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (shared_enc && m4_on) g_verify_encoders++;
        }
        g_batch_has_work = YES;
        if (!enc) return 0;
        for (NSUInteger k = 0; k < max_steps; k++) {
            BOOL join_k = YES;
            for (uint32_t r = 0; r < n && join_k; r++) {
                DS4TapeEncoder *t = (__bridge DS4TapeEncoder *)tapes[r];
                if (k >= [t->steps count] || !((DS4TapeStep *)t->steps[k])->join) join_k = NO;
            }
            if (xt && k >= extra_step && k - extra_step < [xt->steps count] &&
                !((DS4TapeStep *)xt->steps[k - extra_step])->join) join_k = NO;
            if ((k || shared_enc) && !join_k) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (shared_enc) g_verify_barriers++;
            }
            for (uint32_t r = 0; r <= n; r++) {
                DS4TapeEncoder *t = r < n ? (__bridge DS4TapeEncoder *)tapes[r] : xt;
                const NSUInteger tk = r < n ? k : k - extra_step;
                if (r == n && (!xt || k < extra_step)) continue;
                if (tk >= [t->steps count]) continue;
                DS4TapeStep *st = t->steps[tk];
                [enc setComputePipelineState:st->pso];
                for (NSUInteger i = 0; i < DS4_TAPE_MAX_BIND; i++) {
                    if (st->bytes[i]) {
                        [enc setBytes:[st->bytes[i] bytes] length:[st->bytes[i] length] atIndex:i];
                    } else if (st->buf[i]) {
                        [enc setBuffer:st->buf[i] offset:st->off[i] atIndex:i];
                    }
                }
                for (NSUInteger i = 0; i < 4; i++) {
                    if (st->tgmem[i]) [enc setThreadgroupMemoryLength:st->tgmem[i] atIndex:i];
                }
                for (NSUInteger i = 0; i < [st->res count]; i++) {
                    [enc useResource:st->res[i] usage:(MTLResourceUsage)[st->res_usage[i] unsignedIntegerValue]];
                }
                if (shared_enc) g_verify_dispatches++;
                if (st->threads) {
                    [enc dispatchThreads:st->grid threadsPerThreadgroup:st->tpt];
                } else {
                    [enc dispatchThreadgroups:st->grid threadsPerThreadgroup:st->tpt];
                }
            }
        }
        if (!shared_enc || m4_on) [enc endEncoding];
    }
    return 1;
}

static id<MTLBlitCommandEncoder> ds4_gpu_blit_encoder(id<MTLCommandBuffer> cb, const char *label,
                                                     uint32_t n_ops) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active && cb == g_batch_cb) {
            if (g_tape_rec) g_tape_rec->failed = YES;
            if (g_verify_conc) g_verify_blits++;
            if (!ds4_gpu_m4_open_encoder()) return nil;
            return (id<MTLBlitCommandEncoder>)g_m4_enc_proxy;
        }
    }
#endif
    if (g_tape_rec) g_tape_rec->failed = YES;
    if (g_verify_conc) g_verify_blits++;
    DS4TimelineBatch *b = g_timeline_batch;
    if (!g_timeline_enabled || !b || cb != g_batch_cb) return [cb blitCommandEncoder];
    const uint32_t per_buffer = DS4_TIMELINE_SAMPLES_PER_BUFFER / 2;
    const uint32_t sb_index = b->count / per_buffer;
    if (sb_index >= [b->samples count]) {
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = g_timeline_counter_set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = DS4_TIMELINE_SAMPLES_PER_BUFFER;
        NSError *error = nil;
        id<MTLCounterSampleBuffer> sb = [g_device newCounterSampleBufferWithDescriptor:d error:&error];
        if (!sb) return [cb blitCommandEncoder];
        [b->samples addObject:sb];
    }
    if (b->count == b->cap) {
        b->cap *= 2;
        b->recs = realloc(b->recs, (size_t)b->cap * sizeof(ds4_timeline_rec));
    }
    const uint32_t slot = (b->count % per_buffer) * 2u;
    MTLBlitPassDescriptor *pd = [MTLBlitPassDescriptor blitPassDescriptor];
    MTLBlitPassSampleBufferAttachmentDescriptor *att = pd.sampleBufferAttachments[0];
    att.sampleBuffer = b->samples[sb_index];
    att.startOfEncoderSampleIndex = slot;
    att.endOfEncoderSampleIndex = slot + 1u;
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoderWithDescriptor:pd];
    if (!enc) return [cb blitCommandEncoder];
    ds4_timeline_rec *rec = &b->recs[b->count++];
    memset(rec, 0, sizeof(*rec));
    rec->caller = (uintptr_t)__builtin_return_address(0);
    rec->n_dispatch = n_ops;
    snprintf(rec->kernel, sizeof(rec->kernel), "blit:%s", label ? label : "?");
    return enc;
}

static void ds4_gpu_parallel_ffn_reset_state(BOOL close_encoder);
static NSMutableArray<id<MTLCommandBuffer>> *g_pending_cbs;
enum { DS4_RECENT_CBS = 16, DS4_RECENT_DESCS = 64 };
static id<MTLCommandBuffer> g_recent_cbs[DS4_RECENT_CBS];
static const char *g_recent_what[DS4_RECENT_CBS];
static uint32_t g_recent_next;
static uintptr_t g_recent_desc_ptrs[DS4_RECENT_DESCS];
static char g_recent_desc[DS4_RECENT_DESCS][64];
static uint32_t g_recent_desc_next;
static pthread_mutex_t g_recent_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_batch_tp_count;
static uint32_t g_batch_tp_first_layer, g_batch_tp_first_gate;
static uint32_t g_batch_tp_last_layer, g_batch_tp_last_gate;
static uint64_t g_batch_tp_first_seq, g_batch_tp_last_seq;

static void ds4_gpu_note_batch_tp_gate(uint32_t layer, uint32_t gate, uint64_t seq) {
    if (g_batch_tp_count == 0u) {
        g_batch_tp_first_layer = layer;
        g_batch_tp_first_gate = gate;
        g_batch_tp_first_seq = seq;
    }
    g_batch_tp_last_layer = layer;
    g_batch_tp_last_gate = gate;
    g_batch_tp_last_seq = seq;
    g_batch_tp_count++;
}

static void ds4_gpu_note_commit_desc(id<MTLCommandBuffer> cb, const char *what, const char *desc) {
    if (!cb) return;
    pthread_mutex_lock(&g_recent_mutex);
    const uint32_t slot = g_recent_next % DS4_RECENT_CBS;
    g_recent_cbs[slot] = cb;
    g_recent_what[slot] = what;
    g_recent_next++;
    const uint32_t dslot = g_recent_desc_next % DS4_RECENT_DESCS;
    g_recent_desc_ptrs[dslot] = (uintptr_t)(__bridge void *)cb;
    if (desc && desc[0]) snprintf(g_recent_desc[dslot], sizeof(g_recent_desc[dslot]), "%s", desc);
    else g_recent_desc[dslot][0] = '\0';
    g_recent_desc_next++;
    pthread_mutex_unlock(&g_recent_mutex);
}

static void ds4_gpu_note_commit(id<MTLCommandBuffer> cb, const char *what) {
    ds4_gpu_note_commit_desc(cb, what, NULL);
}

static void ds4_gpu_note_batch_commit(id<MTLCommandBuffer> cb, const char *what) {
    char desc[64] = "";
    if (g_batch_tp_count > 0u) {
        if (g_batch_tp_count == 1u) {
            snprintf(desc, sizeof(desc), "tp L%uG%u seq=%llu",
                     g_batch_tp_first_layer, g_batch_tp_first_gate,
                     (unsigned long long)g_batch_tp_first_seq);
        } else {
            snprintf(desc, sizeof(desc), "tp L%uG%u..L%uG%u seq=%llu..%llu",
                     g_batch_tp_first_layer, g_batch_tp_first_gate,
                     g_batch_tp_last_layer, g_batch_tp_last_gate,
                     (unsigned long long)g_batch_tp_first_seq,
                     (unsigned long long)g_batch_tp_last_seq);
        }
        g_batch_tp_count = 0u;
    }
    ds4_gpu_note_commit_desc(cb, what, desc);
}

static void ds4_gpu_recent_desc_for_cb(id<MTLCommandBuffer> cb, char *out, size_t cap) {
    if (!out || cap == 0u) return;
    out[0] = '\0';
    if (!cb) return;
    const uintptr_t ptr = (uintptr_t)(__bridge void *)cb;
    pthread_mutex_lock(&g_recent_mutex);
    const uint32_t total = g_recent_desc_next < DS4_RECENT_DESCS ? g_recent_desc_next : DS4_RECENT_DESCS;
    for (uint32_t k = 0; k < total; k++) {
        const uint32_t idx = (g_recent_desc_next - 1u - k) % DS4_RECENT_DESCS;
        if (g_recent_desc_ptrs[idx] == ptr) {
            if (g_recent_desc[idx][0]) snprintf(out, cap, "%s", g_recent_desc[idx]);
            break;
        }
    }
    pthread_mutex_unlock(&g_recent_mutex);
}
static id<MTLSharedEvent> g_selected_readback_event;
static uint64_t g_selected_readback_event_value;
static bool g_use_core_head_rms_norm_rope_tail_pipeline;
static id<MTLComputePipelineState> g_core_hc_producer_pre_norm_pipeline;
static uint32_t g_test_flags;
static id<MTLArgumentEncoder> g_moe_table_q4_pair_up_encoder;
static NSCache<NSString *, id<MTLBuffer>> *g_core_completion_cache;
static __weak id<MTLBuffer> g_core_hc_producer_last_mix_buffer;
static NSUInteger g_core_hc_producer_last_mix_offset;
static id<MTLBuffer> g_core_hc_producer_last_completion;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pipeline_cache;
static pthread_mutex_t g_pipeline_cache_mu = PTHREAD_MUTEX_INITIALIZER;

enum {
    DS4_METAL_PIPELINE_FAST_CACHE_SLOTS = 1024,
    DS4_METAL_PIPELINE_FAST_CACHE_MAX_LOAD = 768,
    DS4_METAL_PIPELINE_FAST_NAME_BYTES = 128,
    DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS = 256,
    DS4_METAL_MUL_PIPELINE_FAST_CACHE_MAX_LOAD = 192,
};
_Static_assert(
    (DS4_METAL_PIPELINE_FAST_CACHE_SLOTS &
     (DS4_METAL_PIPELINE_FAST_CACHE_SLOTS - 1u)) == 0,
    "pipeline fast cache slot count must be a power of two");
_Static_assert(
    (DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS &
     (DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS - 1u)) == 0,
    "mul pipeline fast cache slot count must be a power of two");

typedef struct {
    id<MTLComputePipelineState> __strong pipeline;
    uint64_t hash;
    uint16_t name_len;
    uint8_t state;
    char name[DS4_METAL_PIPELINE_FAST_NAME_BYTES];
} ds4_gpu_pipeline_fast_cache_entry;

typedef struct {
    id<MTLComputePipelineState> __strong pipeline;
    uint64_t hash;
    int16_t nsg;
    uint16_t flags;
    uint16_t name_len;
    uint8_t used;
    char name[DS4_METAL_PIPELINE_FAST_NAME_BYTES];
} ds4_gpu_mul_pipeline_fast_cache_entry;

static ds4_gpu_pipeline_fast_cache_entry
    g_pipeline_fast_cache[DS4_METAL_PIPELINE_FAST_CACHE_SLOTS];
static uint32_t g_pipeline_fast_cache_entries;

static ds4_gpu_mul_pipeline_fast_cache_entry
    g_mul_pipeline_fast_cache[DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS];
static uint32_t g_mul_pipeline_fast_cache_entries;

static struct {
    const char *fn;
    bool m, s, b, c, k, bc, causal, rbf16;
    int32_t n10, n20, sg, wg;
    id<MTLComputePipelineState> __strong pipeline;
} g_flash_attn_pipeline_memo;

enum {
    DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS = 64,
    DS4_METAL_DECODE_PIPELINE_FAST_NAME_BYTES = 96,
};
#define DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE INT16_MIN
_Static_assert(
    (DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS &
     (DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS - 1u)) == 0,
    "decode pipeline fast cache slot count must be a power of two");

typedef struct {
    id<MTLComputePipelineState> __strong pipeline;
    uint64_t hash;
    int16_t nsg;
    int16_t nxpsg;
    uint16_t name_len;
    bool used;
    char name[DS4_METAL_DECODE_PIPELINE_FAST_NAME_BYTES];
} ds4_gpu_decode_pipeline_fast_cache_entry;

static ds4_gpu_decode_pipeline_fast_cache_entry
    g_decode_pipeline_fast_cache[DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS];
static bool g_decode_pipeline_fast_lookup_active;
static uint32_t g_decode_pipeline_fast_cache_entries;
static NSMutableDictionary<NSString *, id<MTLBuffer>> *g_model_buffer_cache;
static NSMutableDictionary<NSString *, DS4MetalQ4ExpertTable *> *g_q4_expert_table_cache;
static NSMutableDictionary<NSString *, id> *g_q4_expert_layer_residency_cache;
static NSMutableArray<id<MTLBuffer>> *g_transient_buffers;
static NSMutableArray<id<MTLBuffer>> *g_inflight_transient_buffers;
static id g_model_residency_set;
static pthread_mutex_t g_model_residency_mu = PTHREAD_MUTEX_INITIALIZER;
static id g_stream_residency_set;
static int g_stream_residency_added_to_queue;
static int g_residency_sets_off_queue;
static int g_distributed_residency;
static int32_t g_tp_split_world;
static uint64_t g_residency_renew_count;
static uint64_t g_queue_keepwarm_commits;
static pthread_mutex_t g_stream_residency_lock = PTHREAD_MUTEX_INITIALIZER;
static void ds4_gpu_stream_residency_add(id<MTLBuffer> slab) {
#if TARGET_OS_OSX
    if (!slab || getenv("DS4_METAL_NO_RESIDENCY") != NULL) return;
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_stream_residency_lock);
        if (!g_stream_residency_set) {
            MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = @"ds4_stream_expert_slabs";
            desc.initialCapacity = 64;
            NSError *error = nil;
            g_stream_residency_set = [g_device newResidencySetWithDescriptor:desc error:&error];
            if (!g_stream_residency_set) {
                fprintf(stderr, "ds4: Metal streaming residency set creation failed: %s\n",
                        [[error localizedDescription] UTF8String]);
                pthread_mutex_unlock(&g_stream_residency_lock);
                return;
            }
        }
        [g_stream_residency_set addAllocation:slab];
        [g_stream_residency_set commit];
        [g_stream_residency_set requestResidency];
        if (!g_stream_residency_added_to_queue && g_queue &&
            !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) &&
            getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") == NULL &&
            [g_queue respondsToSelector:@selector(addResidencySet:)]) {
            [g_queue addResidencySet:g_stream_residency_set];
            g_stream_residency_added_to_queue = 1;
        }
        pthread_mutex_unlock(&g_stream_residency_lock);
    }
#else
    (void)slab;
#endif
}
static void ds4_gpu_stream_residency_remove(id<MTLBuffer> slab) {
#if TARGET_OS_OSX
    if (!slab || getenv("DS4_METAL_NO_RESIDENCY") != NULL) return;
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_stream_residency_lock);
        if (g_stream_residency_set) {
            [g_stream_residency_set removeAllocation:slab];
            [g_stream_residency_set commit];
        }
        pthread_mutex_unlock(&g_stream_residency_lock);
    }
#else
    (void)slab;
#endif
}
static void ds4_gpu_stream_residency_release(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_stream_residency_lock);
        if (g_stream_residency_set) {
            if (g_stream_residency_added_to_queue && g_queue &&
                [g_queue respondsToSelector:@selector(removeResidencySet:)]) {
                [g_queue removeResidencySet:g_stream_residency_set];
            }
            [g_stream_residency_set endResidency];
            [g_stream_residency_set removeAllAllocations];
            [g_stream_residency_set commit];
            g_stream_residency_set = nil;
            g_stream_residency_added_to_queue = 0;
        }
        pthread_mutex_unlock(&g_stream_residency_lock);
    }
#endif
}
#define DS4_GPU_SEGMENTS_MAX 4u
static id<MTLCommandQueue> g_seg_queue[DS4_GPU_SEGMENTS_MAX];
static int g_seg_queue_model_set[DS4_GPU_SEGMENTS_MAX], g_seg_queue_session_set[DS4_GPU_SEGMENTS_MAX];

typedef struct {
    id<MTLBuffer> __strong mask;
    id<MTLBuffer> __strong blk;
    NSUInteger mask_bytes;
    NSUInteger blk_bytes;
    uint32_t kind;
    uint32_t n_tokens;
    uint32_t n_comp;
    uint32_t n_keys;
    uint32_t window;
    uint32_t ratio;
    uint32_t nqptg;
    uint32_t ncpsg;
    bool has_kvpad;
    bool bc_mask;
    bool valid;
    bool blk_ready;
} ds4_gpu_zero_prefix_prefill_mask_cache_entry;

enum {
    DS4_GPU_PREFILL_MASK_CACHE_RAW = 1,
    DS4_GPU_PREFILL_MASK_CACHE_RATIO4 = 2,
    DS4_GPU_PREFILL_MASK_CACHE_RATIO128 = 3,
    DS4_GPU_PREFILL_MASK_CACHE_SLOTS = 3,
};

static ds4_gpu_zero_prefix_prefill_mask_cache_entry
    g_zero_prefix_prefill_mask_cache[DS4_GPU_PREFILL_MASK_CACHE_SLOTS];
static void ds4_gpu_invalidate_zero_prefix_prefill_block_maps(void);
static id<MTLBuffer> g_flash_attn_mask_buffer;
static id<MTLBuffer> g_flash_attn_zero_mask_buffer;
static id<MTLBuffer> g_flash_attn_pad_buffer;
static id<MTLBuffer> g_flash_attn_tmp_buffer;
static id<MTLBuffer> g_flash_attn_blk_buffer;
static id<MTLBuffer> g_flash_attn_ring_buffer;
static id<MTLBuffer> g_flash_attn_kv_buffer;
static id<MTLBuffer> g_flash_attn_q_buffer;
static id<MTLBuffer> g_glm_flash_attn_mask_buffer;
static id<MTLBuffer> g_compressor_pool_kv_buffer;
static id<MTLBuffer> g_compressor_pool_score_buffer;
static id<MTLBuffer> g_compressor_pool_score_cont_buffer;
static id<MTLBuffer> g_compressor_pool_softmax_buffer;
static id<MTLBuffer> g_compressor_pool_product_buffer;
static id<MTLBuffer> g_compressor_store_ape_buffer;
static id<MTLBuffer> g_compressor_store_score_buffer;
static id<MTLBuffer> g_embed_rows_buffer;
static id<MTLBuffer> g_router_selection_buffer;
static id<MTLBuffer> g_router_weight_sum_buffer;
static id<MTLBuffer> g_indexer_head_scores_buffer;
static id<MTLBuffer> g_indexer_topk_buffer;
static id<MTLBuffer> g_topk_select_buffer;
static NSUInteger g_topk_select_bytes;
static uint32_t g_topk_select_parity;
static uint32_t g_topk_select_rows;
static id<MTLBuffer> g_indexed_topk_buffer;
static id<MTLBuffer> g_f16_round_scratch_buffer;
static id<MTLBuffer> g_q8_prefill_scratch_buffer;
static id<MTLBuffer> g_qwen4_conv_halo_buffer;
static NSUInteger g_qwen4_conv_halo_bytes;
static id<MTLBuffer> g_raw_store_round_buffer;
static id<MTLBuffer> g_moe_gate_scratch_buffer;
static id<MTLBuffer> g_moe_down_scratch_buffer;
static id<MTLBuffer> g_moe_id_map_buffer;
static id<MTLBuffer> g_moe_packed_rhs_buffer;
static NSUInteger g_moe_packed_rhs_bytes;
static id<MTLBuffer> g_moe_q4_gate_slots_buffer;
static id<MTLBuffer> g_moe_q4_up_slots_buffer;
static id<MTLBuffer> g_moe_q4_down_slots_buffer;
static id<MTLBuffer> g_attn_out_group_ids_buffer;
static int g_model_fd = -1;
static const void *g_model_map_ptr;
static const void *g_model_primary_map_ptr;
static uint64_t g_model_map_size;
static uint64_t g_model_mapped_offset;
static uint64_t g_model_mapped_size;
static uint64_t g_model_mapped_max_tensor_bytes;
static uint64_t g_tensor_alloc_live_bytes;
static uint64_t g_tensor_alloc_peak_bytes;
static pthread_mutex_t g_tensor_mu = PTHREAD_MUTEX_INITIALIZER;
static uintptr_t *g_tensor_live_slots;
static size_t g_tensor_live_cap;
static size_t g_tensor_live_count;
static size_t g_tensor_live_tombs;
static uint64_t g_model_wrap_count;
static uint64_t g_model_wrap_bytes;
static uint64_t g_model_wrap_max_bytes;
static uint64_t g_model_buffer_cache_bytes;
static uint64_t g_model_buffer_cache_evictions;
static int g_model_buffer_cache_over_limit;
static uint64_t g_stream_expert_cache_bytes;
static uint64_t g_stream_expert_cache_expert_bytes;
static int g_stream_expert_cache_largest_slot;
static uint32_t g_stream_expert_cache_entry_count;
static uint32_t g_stream_expert_cache_budget_override;
static uint64_t g_stream_expert_cache_hits;
static uint64_t g_stream_expert_cache_misses;
static uint64_t g_stream_expert_cache_evictions;
static uint64_t g_stream_expert_cache_wraps;
static uint64_t g_stream_expert_cache_clock;
static uint64_t g_stream_expert_cache_evict_advise_bytes;
static uint64_t g_stream_expert_cache_willneed_advise_bytes;
static uint64_t g_stream_expert_cache_pread_bytes;
static double g_stream_expert_cache_pread_ms;
static double g_stream_expert_profile_read_busy_ms;
static uint64_t g_stream_expert_cache_buffer_allocs;
static uint64_t g_stream_expert_cache_buffer_reuses;
static uint64_t g_stream_expert_cache_decode_tokens;
static uint32_t g_stream_expert_cache_first_decode_layer = UINT32_MAX;
static uint64_t g_stream_expert_cache_hotness_decay_token;
static uint64_t g_stream_expert_timing_selected_calls;
static double g_stream_expert_timing_selected_read_ms;
static double g_stream_expert_timing_selected_sync_ms;
static double g_stream_expert_timing_selected_copy_ms;
static double g_stream_expert_timing_selected_bind_ms;
static uint64_t g_stream_expert_timing_split_layers;
static uint64_t g_stream_expert_timing_split_resident_experts;
static uint64_t g_stream_expert_timing_split_missing_experts;
static double g_stream_expert_timing_split_resident_ms;
static double g_stream_expert_timing_split_missing_ms;
static double g_stream_expert_timing_split_missing_load_ms;
static double g_stream_expert_timing_split_missing_slot_ms;
static double g_stream_expert_timing_split_missing_prune_ms;
static double g_stream_expert_timing_split_missing_addr_ms;
static double g_stream_expert_timing_split_missing_wait_ms;
static uint64_t g_stream_expert_timing_load_calls;
static double g_stream_expert_timing_load_prepare_ms;
static double g_stream_expert_timing_load_pread_ms;
static double g_stream_expert_timing_load_install_ms;
static uint64_t g_stream_expert_timing_prepare_batch_reuse_calls;
static double g_stream_expert_timing_prepare_batch_reuse_ms;
static uint64_t g_stream_expert_timing_prepare_buffer_calls;
static double g_stream_expert_timing_prepare_buffer_ms;
static uint64_t g_stream_expert_timing_prepare_task_experts;
static double g_stream_expert_timing_prepare_task_ms;
static uint64_t g_stream_expert_timing_reuse_scan_calls;
static uint64_t g_stream_expert_timing_reuse_scan_entries;
static double g_stream_expert_timing_reuse_scan_ms;
static double g_stream_expert_timing_reuse_clear_ms;
static uint64_t g_stream_expert_timing_readahead_calls;
static uint64_t g_stream_expert_timing_readahead_bytes;
static double g_stream_expert_timing_readahead_ms;
static uint64_t g_stream_expert_timing_cache_all_resident_layers;
static uint64_t g_stream_expert_timing_cache_all_missing_layers;
static uint64_t g_stream_expert_timing_cache_mixed_layers;
static uint64_t g_stream_expert_timing_cache_resident_experts;
static uint64_t g_stream_expert_timing_cache_missing_experts;
typedef struct {
    uint64_t selected_calls;
    double selected_read_ms;
    double selected_sync_ms;
    double selected_copy_ms;
    double selected_bind_ms;
    uint64_t split_layers;
    uint64_t split_resident_experts;
    uint64_t split_missing_experts;
    double split_resident_ms;
    double split_missing_ms;
    double split_missing_load_ms;
    double split_missing_slot_ms;
    double split_missing_prune_ms;
    double split_missing_addr_ms;
    double split_missing_wait_ms;
    uint64_t load_calls;
    double load_prepare_ms;
    double load_pread_ms;
    double load_install_ms;
    uint64_t prepare_batch_reuse_calls;
    double prepare_batch_reuse_ms;
    uint64_t prepare_buffer_calls;
    double prepare_buffer_ms;
    uint64_t prepare_task_experts;
    double prepare_task_ms;
    uint64_t reuse_scan_calls;
    uint64_t reuse_scan_entries;
    double reuse_scan_ms;
    double reuse_clear_ms;
    uint64_t readahead_calls;
    uint64_t readahead_bytes;
    double readahead_ms;
    uint64_t cache_all_resident_layers;
    uint64_t cache_all_missing_layers;
    uint64_t cache_mixed_layers;
    uint64_t cache_resident_experts;
    uint64_t cache_missing_experts;
} ds4_gpu_stream_expert_timing_snapshot;
static ds4_gpu_stream_expert_timing_snapshot g_stream_expert_timing_last_report;
static int g_stream_expert_addr_table_building;
static uint64_t g_model_residency_count;
static uint64_t g_model_residency_clear_count;
static uint64_t g_model_residency_append_count;
static int g_model_residency_added_to_queue;
static int g_q4_selected_paths_off;
static int g_ssd_streaming_mode;
static int g_glm_streaming_prefill_full_layer_runtime;
static int g_metal4_runtime_available;
static int g_metal4_family_supported;
static int g_metal4_queue_supported;
static int g_metal4_apple10_neural_accelerators;
static int g_metal4_tensor_api_enabled;
static int g_metal4_tensor_api_compile_supported;
static char g_metal_device_name[128];
static int ds4_gpu_model_map_log_enabled(void);
static int ds4_gpu_stream_expert_cache_note_expert_size(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes);
static uint32_t ds4_gpu_stream_expert_cache_configured_budget(void);
static void ds4_gpu_stream_expert_cache_clear_all(int reset_stats);
static void ds4_gpu_stream_expert_pending_load_clear(void);
static void ds4_gpu_stream_expert_pread_pool_shutdown(void);
static void ds4_gpu_ssd_io_shutdown(void);
static int ds4_gpu_stream_expert_timing_summary_enabled(void);
static int ds4_gpu_stream_expert_cache_entry_protected(
        uint32_t       layer,
        uint32_t       expert,
        uint32_t       protect_layer,
        const int32_t *protect_ids,
        uint32_t       n_protect);
static uint32_t       g_stream_expert_seed_protect_layer = UINT32_MAX;
static const int32_t *g_stream_expert_seed_protect_ids;
static uint32_t       g_stream_expert_seed_protect_n;
static void ds4_gpu_stream_expert_seed_protect_set(uint32_t layer, const int32_t *ids, uint32_t n) {
    g_stream_expert_seed_protect_layer = layer;
    g_stream_expert_seed_protect_ids = ids;
    g_stream_expert_seed_protect_n = n;
}
static void ds4_gpu_stream_expert_seed_protect_clear(void) {
    g_stream_expert_seed_protect_layer = UINT32_MAX;
    g_stream_expert_seed_protect_ids = NULL;
    g_stream_expert_seed_protect_n = 0;
}

static pthread_t g_stream_expert_service_thread;
static int g_stream_expert_service_thread_set;

void ds4_gpu_stream_expert_cache_note_service_thread(void) {
    g_stream_expert_service_thread = pthread_self();
    g_stream_expert_service_thread_set = 1;
}

static int ds4_gpu_stream_expert_cache_on_service_thread(void) {
    return g_stream_expert_service_thread_set &&
           pthread_equal(pthread_self(), g_stream_expert_service_thread);
}
static NSUInteger g_flash_attn_mask_bytes;
static NSUInteger g_flash_attn_zero_mask_bytes;
static NSUInteger g_flash_attn_pad_bytes;
static NSUInteger g_flash_attn_tmp_bytes;
static NSUInteger g_flash_attn_blk_bytes;
static NSUInteger g_flash_attn_ring_bytes;
static NSUInteger g_flash_attn_kv_bytes;
static NSUInteger g_flash_attn_q_bytes;
static NSUInteger g_glm_flash_attn_mask_bytes;
static uint32_t g_glm_flash_attn_mask_pos0;
static uint32_t g_glm_flash_attn_mask_tokens;
static uint32_t g_glm_flash_attn_mask_cache_len;
static int g_glm_flash_attn_mask_valid;
static NSUInteger g_compressor_pool_kv_bytes;
static NSUInteger g_compressor_pool_score_bytes;
static NSUInteger g_compressor_pool_score_cont_bytes;
static NSUInteger g_compressor_pool_softmax_bytes;
static NSUInteger g_compressor_pool_product_bytes;
static NSUInteger g_compressor_store_ape_bytes;
static NSUInteger g_compressor_store_score_bytes;
static NSUInteger g_embed_rows_bytes;
static NSUInteger g_router_selection_bytes;
static NSUInteger g_router_weight_sum_bytes;
static NSUInteger g_indexer_head_scores_bytes;
static NSUInteger g_indexer_topk_bytes;
static NSUInteger g_indexed_topk_bytes;
static NSUInteger g_f16_round_scratch_bytes;
static NSUInteger g_q8_prefill_scratch_bytes;
static NSUInteger g_raw_store_round_bytes;
static NSUInteger g_moe_gate_scratch_bytes;
static NSUInteger g_moe_down_scratch_bytes;
static NSUInteger g_moe_id_map_bytes;
static NSUInteger g_moe_q4_gate_slots_bytes;
static NSUInteger g_moe_q4_up_slots_bytes;
static NSUInteger g_moe_q4_down_slots_bytes;
static NSUInteger g_attn_out_group_ids_bytes;
static int g_initialized;
static int g_quality_mode;
static int g_mpp_invalid_env_reported;
#define DS4_METAL_MAX_ROUTED_EXPERT_USED 16
static int32_t g_routed_moe_selected_override[DS4_METAL_MAX_ROUTED_EXPERT_USED];
static uint32_t g_routed_moe_selected_override_n;

static double ds4_gpu_gib(uint64_t bytes);

static uint64_t ds4_gpu_system_memory_bytes(void) {
    uint64_t bytes = 0;
    size_t len = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &len, NULL, 0) != 0) return 0;
    return len == sizeof(bytes) ? bytes : 0;
}

static void ds4_gpu_print_device_summary(void) {
    const char *name = g_device.name ? [g_device.name UTF8String] : "unknown Metal device";
    uint64_t mem = ds4_gpu_system_memory_bytes();
    if (mem) {
        double gib = (double)mem / 1024.0 / 1024.0 / 1024.0;
        fprintf(stderr, "ds4: Metal device %s, %.2f GiB RAM\n", name, gib);
    } else {
        fprintf(stderr, "ds4: Metal device %s\n", name);
    }
}

#define DS4_METAL_MAX_MODEL_VIEWS 4096
#define DS4_METAL_FALLBACK_MAX_TENSOR_BYTES (4ull * 1024ull * 1024ull * 1024ull)

typedef struct {
    __strong id<MTLBuffer> buffer;
    const void *model_map;
    uint64_t model_size;
    uint64_t model_offset;
    uint64_t bytes;
} ds4_gpu_model_view;

typedef struct {
    const void *model_map;
    uint64_t model_size;
    uint64_t model_offset;
    uint64_t view_end;
    uint64_t prefix_max_end;
    uint32_t view_idx;
    uint32_t prefix_max_view_idx;
} ds4_gpu_model_view_index_entry;

static ds4_gpu_model_view g_model_views[DS4_METAL_MAX_MODEL_VIEWS];
static uint32_t g_model_view_count;
static ds4_gpu_model_view_index_entry g_model_view_index[DS4_METAL_MAX_MODEL_VIEWS];
static uint32_t g_model_view_index_count;
static bool g_model_view_index_dirty;
static uint32_t g_model_view_last_hit[2] = { UINT32_MAX, UINT32_MAX };

enum {
    DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER = 80,
    DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT = 512,
    DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED = DS4_METAL_MAX_ROUTED_EXPERT_USED,
    DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES =
        DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER *
        DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT,
    DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS = 256,
    DS4_METAL_STREAM_EXPERT_HOTNESS_DECAY_TOKENS = 16,
    DS4_METAL_STREAM_EXPERT_VALIDATE_WORDS = 16,
};

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint64_t hits;
} ds4_gpu_moe_selected_hotlist_entry;

static int g_moe_selected_hotlist_initialized;
static uint64_t
    g_moe_selected_hotlist_counts[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER][DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
static uint64_t g_moe_selected_hotlist_records;
static uint64_t g_moe_selected_hotlist_selections;

typedef struct {
    __strong id<MTLBuffer> gate_buffer;
    __strong id<MTLBuffer> up_buffer;
    __strong id<MTLBuffer> down_buffer;
    const void *model_map;
    uint64_t model_size;
    uint64_t gate_abs_offset;
    uint64_t up_abs_offset;
    uint64_t down_abs_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    uint64_t logical_bytes;
    uint64_t last_used;
    uint64_t use_count;
    NSUInteger gate_inner;
    NSUInteger up_inner;
    NSUInteger down_inner;
    uint64_t inflight_seq;
    uint32_t slab_slot;
    uint8_t valid;
    uint8_t slab_backed;
} ds4_gpu_stream_expert_cache_entry;

typedef struct {
    __strong id<MTLBuffer> gate_buffer;
    __strong id<MTLBuffer> up_buffer;
    __strong id<MTLBuffer> down_buffer;
    NSUInteger gate_inner;
    NSUInteger up_inner;
    NSUInteger down_inner;
} ds4_gpu_stream_expert_reusable_buffers;

static ds4_gpu_stream_expert_cache_entry
    g_stream_expert_cache[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER][DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
static ds4_gpu_stream_expert_cache_entry
    g_stream_full_expert_addr_entry[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint32_t g_stream_expert_cache_layer_count[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_hits[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_misses[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_evictions[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_pread_bytes[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static double g_stream_expert_cache_layer_pread_ms[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_last_hits[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_last_misses[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_last_evictions[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint64_t g_stream_expert_cache_layer_last_pread_bytes[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static double g_stream_expert_cache_layer_last_pread_ms[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static uint32_t
    g_stream_expert_cache_route_hotness[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER][DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
static id<MTLBuffer> g_stream_expert_cache_gate_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_expert_cache_up_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_expert_cache_down_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_expert_cache_slabs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS];
static uint32_t g_stream_expert_cache_slab_start_slot[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS];
static uint32_t g_stream_expert_cache_slab_slot_count[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS];
static uint32_t g_stream_expert_cache_slab_slots_used[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS];
static uint32_t g_stream_expert_cache_slab_count;
static uint32_t g_stream_expert_cache_slab_total_slots;
static uint32_t g_stream_expert_cache_free_slots[DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES];
static uint32_t g_stream_expert_cache_free_slot_count;
static uint8_t g_stream_expert_cache_slab_slot_locked[DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES];
static uint32_t g_stream_expert_cache_mlock_budget_cap;
static uint8_t g_stream_expert_cache_mlock_relief_applied;
static uint64_t g_stream_expert_cache_mlock_bytes;
static uint64_t g_stream_expert_cache_mlock_fail_bytes;
static uint64_t g_stream_expert_cache_mlock_failures;
static double g_stream_expert_cache_mlock_ms;
static int g_stream_expert_cache_mlock_warned;
static uint64_t g_stream_expert_cache_slab_slot_bytes;
static uint64_t g_stream_expert_cache_cb_seq;
static uint64_t g_stream_expert_cache_done_seq;
static uint64_t g_stream_expert_cache_batch_seq;
static uint64_t g_stream_expert_cache_owned_seq;
static uint64_t g_stream_expert_cache_pending_max_seq;
static id<MTLBuffer> g_stream_compact_gate_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_compact_up_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_compact_down_addr_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_compact_selected_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_selected_id_buffers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
static id<MTLBuffer> g_stream_expert_validate_status_buffer;

@interface DS4MetalTensor : NSObject {
@public
    id<MTLBuffer> _buffer;
    uint64_t _offset;
    uint64_t _bytes;
    uint8_t _owner;
    uint8_t _stream_bf16;
}
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic, assign) uint64_t offset;
@property(nonatomic, assign) uint64_t bytes;
@property(nonatomic, assign) uint8_t owner;
@property(nonatomic, assign) uint8_t stream_bf16;
@end

@implementation DS4MetalTensor
@end

enum {
    DS4_METAL_TENSOR_VIEW_POOL_CAP = 128,
};
static DS4MetalTensor *g_tensor_view_freelist[DS4_METAL_TENSOR_VIEW_POOL_CAP];
static uint32_t g_tensor_view_freelist_count;

@interface DS4MetalQ4ExpertTable : NSObject
@property(nonatomic, strong) id<MTLBuffer> argumentBuffer;
@property(nonatomic, strong) id<MTLBuffer> addressBuffer;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *expertBuffers;
@property(nonatomic, strong) id residencySet;
@property(nonatomic, assign) BOOL residencySetAddedToQueue;
@property(nonatomic, assign) uint32_t nExpert;
@property(nonatomic, assign) uint64_t expertBytes;
@end

@implementation DS4MetalQ4ExpertTable
- (void)dealloc {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (_residencySet) {
            if (_residencySetAddedToQueue &&
                g_queue &&
                [g_queue respondsToSelector:@selector(removeResidencySet:)]) {
                [g_queue removeResidencySet:_residencySet];
            }
            [_residencySet endResidency];
        }
    }
#endif
}
@end

@interface DS4MetalQ4LayerResidency : NSObject
@property(nonatomic, strong) id residencySet;
@property(nonatomic, assign) BOOL addedToQueue;
@end

@implementation DS4MetalQ4LayerResidency
- (void)dealloc {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (_residencySet) {
            if (_addedToQueue &&
                g_queue &&
                [g_queue respondsToSelector:@selector(removeResidencySet:)]) {
                [g_queue removeResidencySet:_residencySet];
            }
            [_residencySet endResidency];
        }
    }
#endif
}
@end

static DS4MetalTensor *ds4_gpu_tensor_obj(ds4_gpu_tensor *tensor) {
    return (__bridge DS4MetalTensor *)tensor;
}

static const DS4MetalTensor *ds4_gpu_tensor_const_obj(const ds4_gpu_tensor *tensor) {
    return (__bridge const DS4MetalTensor *)tensor;
}

static uint64_t ds4_gpu_tensor_ptr_hash(uintptr_t ptr) {
    uint64_t x = (uint64_t)(ptr >> 4);
    x ^= x >> 33;
    x *= UINT64_C(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x *= UINT64_C(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    return x;
}

static int ds4_gpu_tensor_live_resize_locked(size_t min_cap) {
    size_t new_cap = 1024;
    while (new_cap < min_cap) new_cap <<= 1;

    uintptr_t *new_slots = calloc(new_cap, sizeof(new_slots[0]));
    if (!new_slots) return 0;

    for (size_t i = 0; i < g_tensor_live_cap; i++) {
        const uintptr_t key = g_tensor_live_slots[i];
        if (key == 0 || key == UINTPTR_MAX) continue;

        size_t idx = (size_t)ds4_gpu_tensor_ptr_hash(key) & (new_cap - 1);
        while (new_slots[idx] != 0) idx = (idx + 1) & (new_cap - 1);
        new_slots[idx] = key;
    }

    free(g_tensor_live_slots);
    g_tensor_live_slots = new_slots;
    g_tensor_live_cap = new_cap;
    g_tensor_live_tombs = 0;
    return 1;
}

static int ds4_gpu_tensor_live_insert_locked(const void *ptr) {
    if (!ptr || (uintptr_t)ptr == UINTPTR_MAX) return 0;
    if ((g_tensor_live_count + g_tensor_live_tombs + 1) * 10 >=
        g_tensor_live_cap * 7)
    {
        size_t min_cap = 1024;
        if (g_tensor_live_cap != 0) {
            min_cap = (g_tensor_live_count + 1) * 2 >= g_tensor_live_cap
                ? g_tensor_live_cap * 2
                : g_tensor_live_cap;
        }
        if (!ds4_gpu_tensor_live_resize_locked(min_cap)) return 0;
    }

    const uintptr_t key = (uintptr_t)ptr;
    size_t idx = (size_t)ds4_gpu_tensor_ptr_hash(key) & (g_tensor_live_cap - 1);
    size_t tomb = (size_t)-1;
    for (;;) {
        const uintptr_t cur = g_tensor_live_slots[idx];
        if (cur == key) return 0;
        if (cur == UINTPTR_MAX) {
            if (tomb == (size_t)-1) tomb = idx;
        } else if (cur == 0) {
            if (tomb != (size_t)-1) {
                idx = tomb;
                g_tensor_live_tombs--;
            }
            g_tensor_live_slots[idx] = key;
            g_tensor_live_count++;
            return 1;
        }
        idx = (idx + 1) & (g_tensor_live_cap - 1);
    }
}

static int ds4_gpu_tensor_live_remove_locked(const void *ptr) {
    if (!ptr || g_tensor_live_cap == 0) return 0;

    const uintptr_t key = (uintptr_t)ptr;
    size_t idx = (size_t)ds4_gpu_tensor_ptr_hash(key) & (g_tensor_live_cap - 1);
    for (;;) {
        const uintptr_t cur = g_tensor_live_slots[idx];
        if (cur == 0) return 0;
        if (cur == key) {
            g_tensor_live_slots[idx] = UINTPTR_MAX;
            g_tensor_live_count--;
            g_tensor_live_tombs++;
            return 1;
        }
        idx = (idx + 1) & (g_tensor_live_cap - 1);
    }
}

static int ds4_gpu_tensor_track_alloc_locked(
        const void *ptr,
        uint64_t bytes,
        uint64_t *live_snap,
        uint64_t *peak_snap)
{
    if (!ds4_gpu_tensor_live_insert_locked(ptr)) return 0;

    g_tensor_alloc_live_bytes += bytes;
    if (g_tensor_alloc_live_bytes > g_tensor_alloc_peak_bytes) {
        g_tensor_alloc_peak_bytes = g_tensor_alloc_live_bytes;
    }
    if (live_snap) *live_snap = g_tensor_alloc_live_bytes;
    if (peak_snap) *peak_snap = g_tensor_alloc_peak_bytes;
    return 1;
}

static int ds4_gpu_tensor_track_view_locked(const void *ptr) {
    return ds4_gpu_tensor_live_insert_locked(ptr);
}

static void ds4_gpu_tensor_tracking_reset(void) {
    pthread_mutex_lock(&g_tensor_mu);
    if (g_tensor_live_count != 0) {
        fprintf(stderr,
                "ds4: Metal cleanup discarded %zu live tensor handles\n",
                g_tensor_live_count);
    }
    for (uint32_t i = 0; i < g_tensor_view_freelist_count; i++) {
        g_tensor_view_freelist[i] = nil;
    }
    g_tensor_view_freelist_count = 0;
    free(g_tensor_live_slots);
    g_tensor_live_slots = NULL;
    g_tensor_live_cap = 0;
    g_tensor_live_count = 0;
    g_tensor_live_tombs = 0;
    g_tensor_alloc_live_bytes = 0;
    g_tensor_alloc_peak_bytes = 0;
    pthread_mutex_unlock(&g_tensor_mu);
}

static id<MTLBuffer> ds4_gpu_tensor_buffer(const ds4_gpu_tensor *tensor) {
    if (!tensor) return nil;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    return obj->_buffer;
}

static NSUInteger ds4_gpu_tensor_offset(const ds4_gpu_tensor *tensor) {
    if (!tensor) return 0;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    return (NSUInteger)obj->_offset;
}

static id<MTLCommandBuffer> ds4_gpu_new_command_buffer(void);
static void ds4_gpu_stream_expert_cache_note_owned_created(void);

static id<MTLCommandBuffer> ds4_gpu_command_buffer(int *owned) {
    if (g_batch_cb) {
        *owned = 0;
        return g_batch_cb;
    }
    *owned = 1;
    id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
    if (cb) ds4_gpu_stream_expert_cache_note_owned_created();
    return cb;
}

static int g_store_bf16_want, g_store_bf16_taken, g_store_bf16_after;

static id<MTLComputeCommandEncoder> ds4_gpu_compute_encoder(id<MTLCommandBuffer> cb) {
    if (g_store_bf16_taken) g_store_bf16_after++;
    if (g_tape_rec) {
        if (g_batch_cb && cb == g_batch_cb) {
            g_batch_has_work = YES;
            return (id<MTLComputeCommandEncoder>)g_tape_rec;
        }
        g_tape_rec->failed = YES;
    }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active && g_batch_cb && cb == g_batch_cb) {
            g_batch_has_work = YES;
            if (!ds4_gpu_m4_open_encoder()) return nil;
            g_m4_enc_proxy->explicit_conc_mode = NO;
            return (id<MTLComputeCommandEncoder>)g_m4_enc_proxy;
        }
    }
#endif
    if (g_batch_cb && cb == g_batch_cb && g_verify_conc && !g_batch_encoder_concurrent &&
        !(g_timeline_enabled && g_timeline_batch)) {
        g_batch_has_work = YES;
        if (!g_batch_enc) {
            g_batch_enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            g_verify_encoders++;
        }
        if (!g_barrier_enc) g_barrier_enc = [DS4BarrierEncoder new];
        g_barrier_enc->real = g_batch_enc;
        return (id<MTLComputeCommandEncoder>)g_barrier_enc;
    }
    if (g_batch_cb && cb == g_batch_cb) {
        g_batch_has_work = YES;
        if (g_timeline_enabled && g_timeline_batch) {
            if (g_batch_enc && !g_batch_encoder_concurrent) {
                [g_batch_enc endEncoding];
                g_batch_enc = nil;
            }
            if (!g_batch_enc) {
                g_batch_enc = ds4_gpu_timeline_new_encoder(
                        cb, g_batch_encoder_concurrent,
                        (uintptr_t)__builtin_return_address(0));
            }
            if (g_batch_enc) return g_batch_enc;
        }
        if (!g_batch_enc) {
            g_batch_enc = g_batch_encoder_concurrent
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        }
        return g_batch_enc;
    }
    return [cb computeCommandEncoder];
}

static void ds4_gpu_end_compute_encoder(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    if (!enc) return;
    if (g_tape_rec && (id)enc == (id)g_tape_rec) return;
    if ((id)enc == (id)g_barrier_enc) return;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active && (id)enc == (id)g_m4_enc_proxy) return;
    }
#endif
    if (g_batch_cb && cb == g_batch_cb && enc == g_batch_enc) return;
    [enc endEncoding];
}

static void ds4_gpu_close_batch_encoder(void) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            if (g_m4_enc_proxy) {
                g_m4_enc_proxy->in_conc_group = NO;
                g_m4_enc_proxy->explicit_conc_mode = NO;
            }
            return;
        }
    }
#endif
    if (!g_batch_enc) return;
    [g_batch_enc endEncoding];
    g_batch_enc = nil;
}

static double g_gpu_busy_accum;
static uint64_t g_gpu_busy_cbs;

static void ds4_gpu_invalidate_completion_counters(void) {
    [g_core_completion_cache removeAllObjects];
    g_core_hc_producer_last_mix_buffer = nil;
    g_core_hc_producer_last_mix_offset = 0;
    g_core_hc_producer_last_completion = nil;
}

static double g_gpu_busy_ms;
static double g_gpu_idle_ms, g_gpu_prev_end;
static uint64_t g_gpu_idle_gaps;
double ds4_gpu_take_busy_ms(void) {
    const double v = g_gpu_busy_ms;
    g_gpu_busy_ms = 0.0;
    return v;
}
double ds4_gpu_take_idle_ms(uint64_t *gaps) {
    const double v = g_gpu_idle_ms;
    if (gaps) *gaps = g_gpu_idle_gaps;
    g_gpu_idle_ms = 0.0;
    g_gpu_idle_gaps = 0;
    return v;
}

static double g_gpu_wake_ms;
static uint64_t g_gpu_wake_n;
double ds4_gpu_take_wake_ms(uint64_t *n) {
    const double v = g_gpu_wake_ms;
    if (n) *n = g_gpu_wake_n;
    g_gpu_wake_ms = 0.0;
    g_gpu_wake_n = 0;
    return v;
}

static int ds4_gpu_wait_command_buffer(id<MTLCommandBuffer> cb, const char *label) {
    const BOOL was_done = cb.status >= MTLCommandBufferStatusCompleted;
    static mach_timebase_info_data_t wait_tb;
    if (wait_tb.denom == 0) mach_timebase_info(&wait_tb);
    const double wait_t0 = (double)mach_absolute_time() * (double)wait_tb.numer / (double)wait_tb.denom * 1e-9;
    [cb waitUntilCompleted];
    const double wait_s = (double)mach_absolute_time() * (double)wait_tb.numer / (double)wait_tb.denom * 1e-9 - wait_t0;
    const double gpu_s = cb.GPUEndTime > cb.GPUStartTime ? cb.GPUEndTime - cb.GPUStartTime : 0.0;
    static double log_s = -1.0;
    if (log_s < 0.0) {
        const char *v = getenv("DS4_METAL_WAIT_LOG_MS");
        log_s = v && atof(v) > 0.0 ? atof(v) / 1000.0 : 0.150;
    }
    if (wait_s >= log_s && (cb.GPUStartTime - wait_t0 >= 0.25 * log_s || wait_s - gpu_s >= log_s)) {
        char ran[512] = "";
        size_t ru = 0;
        int n_ran = 0;
        pthread_mutex_lock(&g_recent_mutex);
        for (uint32_t i = 0; i < DS4_RECENT_CBS; i++) {
            id<MTLCommandBuffer> o = g_recent_cbs[i];
            if (!o || o == cb || o.status != MTLCommandBufferStatusCompleted) continue;
            if (o.GPUEndTime <= wait_t0 || o.GPUStartTime >= cb.GPUStartTime) continue;
            if (ru < sizeof(ran))
                ru += (size_t)snprintf(ran + ru, sizeof(ran) - ru, "%s%s %+.1f .. %+.1f", n_ran ? "; " : "",
                                       g_recent_what[i] ? g_recent_what[i] : "?",
                                       (o.GPUStartTime - wait_t0) * 1e3, (o.GPUEndTime - wait_t0) * 1e3);
            n_ran++;
        }
        pthread_mutex_unlock(&g_recent_mutex);
        char cb_desc[64] = "";
        ds4_gpu_recent_desc_for_cb(cb, cb_desc, sizeof(cb_desc));
        const char *cb_name = cb.label ? cb.label.UTF8String : (cb_desc[0] ? cb_desc : "unlabelled");
        fprintf(stderr, "ds4: waited %.1f ms on '%s' (%s): GPU %+.1f .. %+.1f ms from the wait's start; "
                        "before it this process ran %s\n",
                wait_s * 1e3, cb_name, label ? label : "?",
                (cb.GPUStartTime - wait_t0) * 1e3, (cb.GPUEndTime - wait_t0) * 1e3, n_ran ? ran : "nothing");
    }
    if (!was_done && cb.GPUEndTime > cb.GPUStartTime) {
        static mach_timebase_info_data_t tb;
        if (tb.denom == 0) mach_timebase_info(&tb);
        const double host_s = (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
        const double wake = (host_s - cb.GPUEndTime) * 1e3;
        if (wake >= 0.0 && wake < 50.0) {
            g_gpu_wake_ms += wake;
            g_gpu_wake_n++;
        }
    }
    if (cb.GPUEndTime > cb.GPUStartTime) {
        g_gpu_busy_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        if (g_gpu_prev_end > 0.0) {
            const double gap = (cb.GPUStartTime - g_gpu_prev_end) * 1e3;
            if (gap > 0.0 && gap < 50.0) {
                g_gpu_idle_ms += gap;
                g_gpu_idle_gaps++;
            }
        }
        if (cb.GPUEndTime > g_gpu_prev_end) g_gpu_prev_end = cb.GPUEndTime;
    }
    if (getenv("DS4_METAL_CB_TIMES")) {
        static double prev_gpu_end;
        static uint64_t n_printed;
        if (n_printed < 400) {
            n_printed++;
            fprintf(stderr,
                    "ds4: cb %s: driver %.0f us, queue-wait %.0f us, gpu %.0f us, gap-from-prev-gpu-end %.0f us\n",
                    label,
                    (cb.kernelEndTime - cb.kernelStartTime) * 1e6,
                    (cb.GPUStartTime - cb.kernelEndTime) * 1e6,
                    (cb.GPUEndTime - cb.GPUStartTime) * 1e6,
                    prev_gpu_end ? (cb.GPUStartTime - prev_gpu_end) * 1e6 : 0.0);
        }
        prev_gpu_end = cb.GPUEndTime;
    }
    if (getenv("DS4_METAL_GPU_BUSY_PROFILE")) {
        const double busy = cb.GPUEndTime - cb.GPUStartTime;
        if (busy > 0) g_gpu_busy_accum += busy;
        if ((++g_gpu_busy_cbs % 64u) == 0u) {
            fprintf(stderr, "ds4: gpu busy accum %.1f ms over %llu cbs\n",
                    g_gpu_busy_accum * 1000.0,
                    (unsigned long long)g_gpu_busy_cbs);
        }
    }
    if (cb.status == MTLCommandBufferStatusError) {
        char cb_desc[64] = "";
        ds4_gpu_recent_desc_for_cb(cb, cb_desc, sizeof(cb_desc));
        const char *cb_name = cb.label ? cb.label.UTF8String : (cb_desc[0] ? cb_desc : NULL);
        if (cb_name)
            fprintf(stderr, "ds4: Metal %s [%s] failed: %s\n",
                    label, cb_name, [[cb.error localizedDescription] UTF8String]);
        else
            fprintf(stderr, "ds4: Metal %s failed: %s\n",
                    label, [[cb.error localizedDescription] UTF8String]);
        ds4_gpu_tp_fail_and_abort();
        ds4_gpu_invalidate_completion_counters();
        return 0;
    }
    return 1;
}

static void ds4_gpu_session_residency_commit(void);

static id<MTLCommandBuffer> ds4_gpu_new_command_buffer(void) {
    ds4_gpu_session_residency_commit();
    static int initialized;
    static int use_unretained;
    if (!initialized) {
        use_unretained = getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS") != NULL;
        initialized = 1;
    }
    id<MTLCommandBuffer> cb = use_unretained
        ? [g_queue commandBufferWithUnretainedReferences]
        : [g_queue commandBuffer];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (cb && g_m4_event && g_m4_pending_seq > [g_m4_event signaledValue]) {
            [cb encodeWaitForEvent:g_m4_event value:g_m4_pending_seq];
        }
        __atomic_store_n(&g_m4_in_use, 0, __ATOMIC_RELEASE);
    }
#endif
    return cb;
}

static uint64_t ds4_gpu_exact_view_cache_limit_bytes(void) {
    static int initialized;
    static uint64_t limit_bytes;
    if (initialized) return limit_bytes;

    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t gib = 1024ull * mib;
    limit_bytes = 64ull * gib;

    const char *gib_env = getenv("DS4_METAL_EXACT_VIEW_CACHE_GIB");
    if (gib_env && gib_env[0]) {
        char *end = NULL;
        unsigned long long v = strtoull(gib_env, &end, 10);
        if (end != gib_env && *end == '\0') {
            limit_bytes = v > UINT64_MAX / gib ? UINT64_MAX : (uint64_t)v * gib;
        }
    }

    const char *mib_env = getenv("DS4_METAL_EXACT_VIEW_CACHE_MIB");
    if (mib_env && mib_env[0]) {
        char *end = NULL;
        unsigned long long v = strtoull(mib_env, &end, 10);
        if (end != mib_env && *end == '\0') {
            limit_bytes = v > UINT64_MAX / mib ? UINT64_MAX : (uint64_t)v * mib;
        }
    }

    initialized = 1;
    return limit_bytes;
}

static void ds4_gpu_model_buffer_cache_note_insert(uint64_t bytes) {
    if (g_model_buffer_cache_bytes > UINT64_MAX - bytes) {
        g_model_buffer_cache_bytes = UINT64_MAX;
    } else {
        g_model_buffer_cache_bytes += bytes;
    }

    const uint64_t limit = ds4_gpu_exact_view_cache_limit_bytes();
    if (limit != 0 && g_model_buffer_cache_bytes > limit) {
        g_model_buffer_cache_over_limit = 1;
    }
}

static void ds4_gpu_model_buffer_cache_clear(const char *reason) {
    if (!g_model_buffer_cache) {
        g_model_buffer_cache_bytes = 0;
        g_model_buffer_cache_over_limit = 0;
        return;
    }

    const NSUInteger entries = [g_model_buffer_cache count];
    if (entries != 0) {
        if (getenv("DS4_METAL_EXACT_VIEW_CACHE_PROFILE") != NULL) {
            fprintf(stderr,
                    "ds4: Metal exact model view cache evict reason=%s entries=%lu bytes=%.2f GiB limit=%.2f GiB\n",
                    reason ? reason : "unknown",
                    (unsigned long)entries,
                    ds4_gpu_gib(g_model_buffer_cache_bytes),
                    ds4_gpu_gib(ds4_gpu_exact_view_cache_limit_bytes()));
        }
        for (id b in [g_model_buffer_cache allValues]) ds4_gpu_m4_res_remove(b);
        [g_model_buffer_cache removeAllObjects];
        g_model_buffer_cache_evictions++;
    }
    g_model_buffer_cache_bytes = 0;
    g_model_buffer_cache_over_limit = 0;
}

static void ds4_gpu_model_buffer_cache_maybe_evict(const char *reason) {
    if (g_model_buffer_cache_over_limit) {
        ds4_gpu_model_buffer_cache_clear(reason);
    }
}

static uint64_t ds4_gpu_stream_expert_cache_next_cb_seq(void) {
    if (g_stream_expert_cache_cb_seq == UINT64_MAX) {
        g_stream_expert_cache_cb_seq = 0;
        g_stream_expert_cache_done_seq = 0;
        g_stream_expert_cache_batch_seq = 0;
        g_stream_expert_cache_owned_seq = 0;
        g_stream_expert_cache_pending_max_seq = 0;
        for (uint32_t layer = 0; layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; layer++) {
            for (uint32_t expert = 0; expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; expert++) {
                g_stream_expert_cache[layer][expert].inflight_seq = 0;
            }
        }
    }
    return ++g_stream_expert_cache_cb_seq;
}

static void ds4_gpu_stream_expert_cache_note_batch_created(void) {
    g_stream_expert_cache_batch_seq =
        ds4_gpu_stream_expert_cache_next_cb_seq();
}

static void ds4_gpu_stream_expert_cache_note_batch_committed(void) {
    if (g_stream_expert_cache_batch_seq > g_stream_expert_cache_pending_max_seq) {
        g_stream_expert_cache_pending_max_seq = g_stream_expert_cache_batch_seq;
    }
    g_stream_expert_cache_batch_seq = 0;
}

static void ds4_gpu_stream_expert_cache_note_owned_created(void) {
    g_stream_expert_cache_owned_seq =
        ds4_gpu_stream_expert_cache_next_cb_seq();
}

static void ds4_gpu_stream_expert_cache_note_pending_completed(void) {
    if (g_stream_expert_cache_pending_max_seq > g_stream_expert_cache_done_seq) {
        g_stream_expert_cache_done_seq = g_stream_expert_cache_pending_max_seq;
    }
    g_stream_expert_cache_pending_max_seq = 0;
}

static void ds4_gpu_stream_expert_cache_note_owned_completed(void) {
    if (g_stream_expert_cache_owned_seq > g_stream_expert_cache_done_seq) {
        g_stream_expert_cache_done_seq = g_stream_expert_cache_owned_seq;
    }
    g_stream_expert_cache_owned_seq = 0;
}

static int ds4_gpu_stream_expert_cache_entry_inflight(
        const ds4_gpu_stream_expert_cache_entry *e) {
    return e && e->valid && e->inflight_seq > g_stream_expert_cache_done_seq;
}

static int ds4_gpu_stream_expert_cache_mark_inflight(
        ds4_gpu_stream_expert_cache_entry *e) {
    if (!e || !e->valid) return 0;
    const uint64_t seq = g_stream_expert_cache_batch_seq ?
                         g_stream_expert_cache_batch_seq :
                         g_stream_expert_cache_owned_seq;
    if (seq == 0) return 0;
    e->inflight_seq = seq;
    return 1;
}

static int ds4_gpu_stream_expert_cache_mark_entries_inflight(
        ds4_gpu_stream_expert_cache_entry * const *entries,
        uint32_t n_entries,
        uint32_t active_mask) {
    if (!entries || n_entries == 0) return 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        if (active_mask != 0 && (active_mask & (1u << i)) == 0) continue;
        if (!ds4_gpu_stream_expert_cache_mark_inflight(entries[i])) return 0;
    }
    return 1;
}

static int ds4_gpu_stream_expert_cache_wait_inflight(const char *label);

static uint64_t g_last_engine_batch_ns;
static int g_engine_gpu_waiting;
static int g_pending_cbs_inflight;

#if TARGET_OS_OSX
@interface NSObject (DS4MetalQueuePriority)
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (NSUInteger)getGPUPriority;
- (NSUInteger)getBackgroundGPUPriority;
@end

static pthread_mutex_t g_gpu_activity_mu = PTHREAD_MUTEX_INITIALIZER;
static id<NSObject> g_gpu_activity_token;
static int g_gpu_activity_held;
static int g_gpu_activity_disabled = -1;

static void ds4_gpu_activity_assertion_begin(void) {
    if (g_gpu_activity_disabled < 0) {
        const char *e = getenv("DS4_METAL_DISABLE_ACTIVITY_ASSERTION");
        g_gpu_activity_disabled = (e && e[0] && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (g_gpu_activity_disabled) {
        __atomic_store_n(&g_gpu_activity_held, -1, __ATOMIC_RELEASE);
        return;
    }
    pthread_mutex_lock(&g_gpu_activity_mu);
    if (!g_gpu_activity_token) {
        @autoreleasepool {
            const NSActivityOptions opts =
                NSActivityUserInitiated | NSActivityLatencyCritical;
            g_gpu_activity_token =
                [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                               reason:@"Jucee Metal GPU inference"];
        }
        if (g_gpu_activity_token) {
            __atomic_store_n(&g_gpu_activity_held, 1, __ATOMIC_RELEASE);
        }
    }
    pthread_mutex_unlock(&g_gpu_activity_mu);
}

static void ds4_gpu_activity_assertion_end(void) {
    pthread_mutex_lock(&g_gpu_activity_mu);
    id<NSObject> tok = g_gpu_activity_token;
    g_gpu_activity_token = nil;
    if (__atomic_load_n(&g_gpu_activity_held, __ATOMIC_RELAXED) > 0) {
        __atomic_store_n(&g_gpu_activity_held, 0, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_gpu_activity_mu);
    if (tok) {
        @autoreleasepool {
            [[NSProcessInfo processInfo] endActivity:tok];
        }
    }
}

static void ds4_gpu_activity_assertion_maybe_expire(void) {
    if (__atomic_load_n(&g_gpu_activity_held, __ATOMIC_ACQUIRE) <= 0) return;
    if (__atomic_load_n(&g_engine_gpu_waiting, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&g_pending_cbs_inflight, __ATOMIC_ACQUIRE)
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        || __atomic_load_n(&g_m4_has_pending_atomic, __ATOMIC_ACQUIRE)
#endif
        ) {
        return;
    }
    const uint64_t last_ns = __atomic_load_n(&g_last_engine_batch_ns, __ATOMIC_ACQUIRE);
    const uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint64_t idle_limit_ns = 30ull * 1000000000ull;
    if (last_ns > 0u && now_ns >= last_ns && (now_ns - last_ns) >= idle_limit_ns) {
        ds4_gpu_activity_assertion_end();
    }
}

static void ds4_gpu_configure_queue_priority(id<MTLCommandQueue> queue, int log_result) {
    if (!queue) return;
    const char *dis = getenv("DS4_METAL_DISABLE_HIGH_PRIORITY_QUEUE");
    if (dis && dis[0] && strcmp(dis, "0") != 0) return;
    NSUInteger target = 1u;
    const char *prio_env = getenv("DS4_METAL_GPU_PRIORITY");
    if (prio_env && prio_env[0]) {
        if (strcmp(prio_env, "default") == 0 || strcmp(prio_env, "off") == 0) return;
        char *end = NULL;
        unsigned long v = strtoul(prio_env, &end, 10);
        if (end != prio_env && *end == '\0' && v <= 2ul) {
            target = (NSUInteger)v;
        }
    }
    NSObject *obj = (NSObject *)queue;
    if (![obj respondsToSelector:@selector(setGPUPriority:)]) return;
    const BOOL has_get = [obj respondsToSelector:@selector(getGPUPriority)];
    const BOOL has_bg = [obj respondsToSelector:@selector(getBackgroundGPUPriority)];
    const NSUInteger before = has_get ? [obj getGPUPriority] : 1u;
    const BOOL ok = target == before ? YES : [obj setGPUPriority:target];
    const NSUInteger after = has_get ? [obj getGPUPriority] : (ok ? target : before);
    const NSUInteger bg = has_bg ? [obj getBackgroundGPUPriority] : 2u;
    if (log_result) {
        fprintf(stderr, "ds4: Metal command queue GPU priority: %lu -> %lu (bg %lu)%s\n",
                (unsigned long)before, (unsigned long)after, (unsigned long)bg,
                ok ? "" : " [unchanged]");
    }
}
#else
static inline void ds4_gpu_activity_assertion_begin(void) {}
static inline void ds4_gpu_activity_assertion_end(void) {}
static inline void ds4_gpu_activity_assertion_maybe_expire(void) {}
static inline void ds4_gpu_configure_queue_priority(id<MTLCommandQueue> queue, int log_result) {
    (void)queue;
    (void)log_result;
}
#endif

static inline void ds4_gpu_note_engine_activity(void) {
    __atomic_store_n(&g_last_engine_batch_ns,
                     clock_gettime_nsec_np(CLOCK_UPTIME_RAW),
                     __ATOMIC_RELEASE);
    if (__atomic_load_n(&g_gpu_activity_held, __ATOMIC_ACQUIRE) == 0) {
        ds4_gpu_activity_assertion_begin();
    }
}
static inline void ds4_gpu_track_pending_cb(id<MTLCommandBuffer> cb) {
    [g_pending_cbs addObject:cb];
    __atomic_store_n(&g_pending_cbs_inflight, 1, __ATOMIC_RELEASE);
}

static int ds4_gpu_wait_pending_command_buffers(const char *label) {
    if (!ds4_gpu_tp_pending_block()) return 0;
    g_batch_nowait_outstanding = NO;
    int ok = 1;
    if (!ds4_gpu_m4_drain(label)) ok = 0;
    for (id<MTLCommandBuffer> pending in g_pending_cbs) {
        if (!ds4_gpu_wait_command_buffer(pending, label)) ok = 0;
    }
    [g_pending_cbs removeAllObjects];
    __atomic_store_n(&g_pending_cbs_inflight, 0, __ATOMIC_RELEASE);
    ds4_gpu_note_engine_activity();
    ds4_gpu_release_transient_array(g_inflight_transient_buffers);
    ds4_gpu_stream_expert_cache_note_pending_completed();
    if (!ok) ds4_gpu_invalidate_zero_prefix_prefill_block_maps();
    return ok;
}

static double g_batch_cb_created_ms;
static double g_prev_cb_end_host, g_prev_cb_span_ms;
static double ds4_gpu_now_ms(void);
static void ds4_gpu_queue_keepalive_start(void);
static void ds4_gpu_queue_keepalive_stop_thread(void);
static int ds4_gpu_finish_command_buffer(id<MTLCommandBuffer> cb, int owned, const char *label) {
    if (!owned) return 1;
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();

    const double t_commit = ds4_gpu_now_ms();
    __atomic_store_n(&g_engine_gpu_waiting, 1, __ATOMIC_RELEASE);
    ds4_gpu_note_engine_activity();
    static mach_timebase_info_data_t tb_cb;
    if (tb_cb.denom == 0) mach_timebase_info(&tb_cb);
    const double t_commit_host = (double)mach_absolute_time() * (double)tb_cb.numer / (double)tb_cb.denom * 1e-9;
    [cb commit];
    g_engine_commits++;
    ds4_gpu_note_batch_commit(cb, label ? label : "batch");
    const double t_commit_return = (double)mach_absolute_time() * (double)tb_cb.numer / (double)tb_cb.denom * 1e-9;
    const NSUInteger pending_at_commit = g_pending_cbs.count;
    int ok = ds4_gpu_wait_pending_command_buffers(label);
    if (!ds4_gpu_wait_command_buffer(cb, label)) {
        ok = 0;
        ds4_gpu_invalidate_zero_prefix_prefill_block_maps();
    }
    ds4_gpu_note_engine_activity();
    __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
    if (cb.GPUEndTime > cb.GPUStartTime) {
        g_prev_cb_end_host = cb.GPUEndTime;
        g_prev_cb_span_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
    if (getenv("DS4_METAL_CB_TIMES") || getenv("DS4_DIST_DECODE_PROFILE")) {
        const double t_done = ds4_gpu_now_ms();
        struct timespec ts_mono;
        clock_gettime(CLOCK_MONOTONIC, &ts_mono);
        const double mono_ms = (double)ts_mono.tv_sec * 1e3 + (double)ts_mono.tv_nsec / 1e6;
        const double commit_to_done = t_done - t_commit;
        const double gpu_span = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        if (getenv("DS4_METAL_CB_TIMES"))
            fprintf(stderr, "ds4: cb '%s': mono %.1f ms: ", label ? label : "?", mono_ms);
        if (getenv("DS4_METAL_CB_TIMES"))
            fprintf(stderr, "encode %.1f ms, commit->done %.1f ms, gpu span %.1f ms, gpu start +%.1f ms, caller 0x%llx\n",
                    t_commit - g_batch_cb_created_ms, commit_to_done,
                    gpu_span,
                    cb.GPUStartTime * 1e3 - (mono_ms - commit_to_done),
                    (unsigned long long)((uintptr_t)__builtin_return_address(0) - (uintptr_t)_dyld_get_image_vmaddr_slide(0)));
        if (commit_to_done > 100.0 && gpu_span < 10.0) {
            const double start_delay = (cb.GPUStartTime - t_commit_host) * 1e3;
            const double wake = ((double)mach_absolute_time() * (double)tb_cb.numer / (double)tb_cb.denom * 1e-9 - cb.GPUEndTime) * 1e3;
            fprintf(stderr, "ds4: cb stall '%s': commit->done %.1f ms, commit %.1f ms, pending %lu, gpu span %.1f ms, gpu start +%.1f ms, gpu end->wake %.1f ms, gpu idle before start %.1f ms, prev span %.1f ms\n",
                    label ? label : "?", commit_to_done, (t_commit_return - t_commit_host) * 1e3,
                    (unsigned long)pending_at_commit, gpu_span, start_delay, wake,
                    g_prev_cb_end_host > 0 ? (cb.GPUStartTime - g_prev_cb_end_host) * 1e3 : -1.0,
                    g_prev_cb_span_ms);
            void *frames[12];
            const int n = backtrace(frames, 12);
            fprintf(stderr, "ds4: cb stall backtrace:");
            for (int i = 1; i < n; i++)
                fprintf(stderr, " 0x%llx", (unsigned long long)((uintptr_t)frames[i] - (uintptr_t)_dyld_get_image_vmaddr_slide(0)));
            fprintf(stderr, "\n");
            fflush(stderr);
        }
    }
    ds4_gpu_stream_expert_cache_note_owned_completed();
    if (getenv("DS4_METAL_CB_TIMES")) {
        uint64_t bytes = 0;
        for (id<MTLBuffer> b in g_transient_buffers) bytes += [b length];
        fprintf(stderr, "ds4: transient buffers this batch: %lu (%.1f MiB)\n",
                (unsigned long)[g_transient_buffers count], bytes / 1048576.0);
    }
    ds4_gpu_release_transient_array(g_transient_buffers);
    ds4_gpu_model_buffer_cache_maybe_evict(label);
    return ok;
}

static int ds4_gpu_device_name_contains(const char *needle);

static int ds4_gpu_use_m5_private_scratch(void) {
    static int initialized;
    static int enabled;
    if (!initialized) {
        enabled = ds4_gpu_device_name_contains("M5");
        initialized = 1;
    }
    return enabled;
}

static int ds4_gpu_scratch_needs_cpu_access(const char *label) {
    if (!label) return 0;
    return strstr(label, "mask") != NULL ||
           strcmp(label, "ds4_attention_output_group_ids") == 0;
}

static MTLResourceOptions ds4_gpu_model_resource_options(void) {
    MTLResourceOptions options = MTLResourceStorageModeShared;
    if (getenv("DS4_METAL_MODEL_UNTRACKED") != NULL) {
        options |= MTLResourceHazardTrackingModeUntracked;
    }
    return options;
}

static int ds4_gpu_ensure_scratch_buffer(
        id<MTLBuffer> __strong *buffer,
        NSUInteger    *capacity,
        NSUInteger     bytes,
        const char    *label) {
    if (g_tape_rec && g_tape_slot > 0) {
        uint32_t k = 0;
        while (k < g_tape_swaps && g_tape_swap_ptr[k] != buffer) k++;
        if (k == g_tape_swaps) {
            if (g_tape_swaps == DS4_TAPE_MAX_SWAPS) { g_tape_rec->failed = YES; return 0; }
            g_tape_swap_ptr[k] = buffer;
            g_tape_swap_cap_ptr[k] = capacity;
            g_tape_swap_saved[k] = *buffer;
            g_tape_swap_saved_cap[k] = *capacity;
            g_tape_swaps++;
            if (!g_tape_scratch) g_tape_scratch = [NSMutableDictionary dictionary];
            NSString *key = [NSString stringWithFormat:@"%p:%u", (void *)buffer, g_tape_slot];
            id<MTLBuffer> mine = g_tape_scratch[key];
            *buffer = mine;
            *capacity = mine ? [mine length] : 0;
            if (!mine || [mine length] < bytes) {
                *buffer = nil;
                *capacity = 0;
                id<MTLBuffer> fresh = [g_device newBufferWithLength:(bytes ? bytes : 1)
                                                            options:MTLResourceStorageModeShared];
                if (!fresh) { g_tape_rec->failed = YES; return 0; }
                fresh.label = [NSString stringWithFormat:@"%s row %u", label, g_tape_slot];
                g_tape_scratch[key] = fresh;
                *buffer = fresh;
                *capacity = [fresh length];
            }
            return 1;
        }
        if (*buffer && *capacity >= bytes) return 1;
        NSString *key = [NSString stringWithFormat:@"%p:%u", (void *)buffer, g_tape_slot];
        id<MTLBuffer> fresh = [g_device newBufferWithLength:(bytes ? bytes : 1)
                                                    options:MTLResourceStorageModeShared];
        if (!fresh) { g_tape_rec->failed = YES; return 0; }
        g_tape_scratch[key] = fresh;
        *buffer = fresh;
        *capacity = [fresh length];
        return 1;
    }
    if (*buffer && *capacity >= bytes) return 1;
    if (bytes == 0) bytes = 1;
    if (bytes > NSUIntegerMax) return 0;

    MTLResourceOptions options = MTLResourceStorageModeShared;
    if (ds4_gpu_use_m5_private_scratch() &&
        !ds4_gpu_scratch_needs_cpu_access(label)) {
        options = MTLResourceStorageModePrivate;
    }

    if (*buffer) ds4_gpu_m4_res_remove(*buffer);
    *buffer = [g_device newBufferWithLength:bytes options:options];
    if (!*buffer && options != MTLResourceStorageModeShared) {
        *buffer = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    if (!*buffer) {
        fprintf(stderr, "ds4: failed to allocate Metal scratch buffer %s (%llu bytes)\n",
                label, (unsigned long long)bytes);
        *capacity = 0;
        return 0;
    }
    (*buffer).label = [NSString stringWithUTF8String:label];
    *capacity = bytes;
    return 1;
}

static uint64_t round_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

static uint64_t ds4_gpu_effective_model_max_tensor_bytes(uint64_t map_size, uint64_t max_tensor_bytes) {
    if (max_tensor_bytes != 0) return max_tensor_bytes;
    return map_size < DS4_METAL_FALLBACK_MAX_TENSOR_BYTES ?
           map_size : DS4_METAL_FALLBACK_MAX_TENSOR_BYTES;
}

static id<MTLComputePipelineState> ds4_gpu_get_pipeline(const char *function_name);
static int ds4_gpu_warm_model_views_from(uint32_t first_view);
static double ds4_gpu_gib(uint64_t bytes);

static double ds4_gpu_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1000000.0;
}

static int ds4_gpu_moe_selected_hotlist_cmp(const void *a, const void *b) {
    const ds4_gpu_moe_selected_hotlist_entry *ea = a;
    const ds4_gpu_moe_selected_hotlist_entry *eb = b;
    if (ea->hits < eb->hits) return 1;
    if (ea->hits > eb->hits) return -1;
    if (ea->layer != eb->layer) return ea->layer < eb->layer ? -1 : 1;
    if (ea->expert != eb->expert) return ea->expert < eb->expert ? -1 : 1;
    return 0;
}

static int ds4_gpu_moe_selected_hotlist_merge_requested(void) {
    return getenv("DS4_MOE_RECORD_SELECTED_HOTLIST_MERGE") != NULL &&
           getenv("DS4_MOE_RECORD_SELECTED_HOTLIST_FRESH") == NULL;
}

static int ds4_gpu_moe_selected_hotlist_load_existing(const char *path) {
    if (!path || !path[0] || !ds4_gpu_moe_selected_hotlist_merge_requested()) {
        return 1;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (errno == ENOENT) return 1;
        fprintf(stderr, "ds4: failed to open selected hotlist merge file %s\n", path);
        return 0;
    }

    char line[256];
    uint64_t lineno = 0;
    uint64_t loaded_entries = 0;
    uint64_t loaded_hits = 0;
    uint64_t header_records = UINT64_MAX;
    uint64_t header_selections = UINT64_MAX;
    while (fgets(line, sizeof(line), fp)) {
        lineno++;
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0') continue;
        if (*p == '#') {
            unsigned long long value = 0;
            if (sscanf(p, "# layer_records %llu", &value) == 1) {
                header_records = (uint64_t)value;
            } else if (sscanf(p, "# selections %llu", &value) == 1) {
                header_selections = (uint64_t)value;
            }
            continue;
        }

        errno = 0;
        char *end = NULL;
        unsigned long layer = strtoul(p, &end, 10);
        if (end == p || errno != 0) goto bad_line;
        p = end;
        while (*p && isspace((unsigned char)*p)) p++;

        errno = 0;
        unsigned long expert = strtoul(p, &end, 10);
        if (end == p || errno != 0) goto bad_line;
        p = end;
        while (*p && isspace((unsigned char)*p)) p++;

        errno = 0;
        unsigned long long hits = strtoull(p, &end, 10);
        if (end == p || errno != 0) goto bad_line;
        if (layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER &&
            expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
            hits != 0) {
            uint64_t *dst = &g_moe_selected_hotlist_counts[layer][expert];
            if (*dst > UINT64_MAX - (uint64_t)hits) {
                *dst = UINT64_MAX;
            } else {
                *dst += (uint64_t)hits;
            }
            loaded_entries++;
            if (loaded_hits > UINT64_MAX - (uint64_t)hits) {
                loaded_hits = UINT64_MAX;
            } else {
                loaded_hits += (uint64_t)hits;
            }
        }
        continue;

bad_line:
        fprintf(stderr,
                "ds4: invalid selected hotlist merge line %" PRIu64 " in %s\n",
                lineno,
                path);
        fclose(fp);
        return 0;
    }
    if (ferror(fp)) {
        fprintf(stderr, "ds4: failed to read selected hotlist merge file %s\n", path);
        fclose(fp);
        return 0;
    }
    fclose(fp);

    g_moe_selected_hotlist_records =
        header_records != UINT64_MAX ? header_records : loaded_hits / 6u;
    g_moe_selected_hotlist_selections =
        header_selections != UINT64_MAX ? header_selections : loaded_hits;
    fprintf(stderr,
            "ds4: merged selected-id hotlist %s "
            "(%" PRIu64 " entries, %" PRIu64 " hits)\n",
            path,
            loaded_entries,
            loaded_hits);
    return 1;
}

static void ds4_gpu_moe_selected_hotlist_close(void) {
    const char *path = getenv("DS4_MOE_RECORD_SELECTED_HOTLIST");
    if (!g_moe_selected_hotlist_initialized || !path || !path[0]) return;

    const size_t cap =
        (size_t)DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER *
        DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
    ds4_gpu_moe_selected_hotlist_entry *entries =
        malloc(cap * sizeof(entries[0]));
    if (!entries) {
        fprintf(stderr, "ds4: failed to allocate selected hotlist entries\n");
        return;
    }

    size_t n = 0;
    for (uint32_t layer = 0;
         layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
         layer++) {
        for (uint32_t expert = 0;
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert++) {
            const uint64_t hits =
                g_moe_selected_hotlist_counts[layer][expert];
            if (hits == 0) continue;
            entries[n++] = (ds4_gpu_moe_selected_hotlist_entry) {
                .layer = layer,
                .expert = expert,
                .hits = hits,
            };
        }
    }
    qsort(entries, n, sizeof(entries[0]), ds4_gpu_moe_selected_hotlist_cmp);

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: failed to open selected hotlist file %s\n", path);
        free(entries);
        return;
    }
    fprintf(fp,
            "# ds4 selected-id hotlist v1\n"
            "# layer_records %" PRIu64 "\n"
            "# selections %" PRIu64 "\n"
            "# columns: layer expert hits weight\n",
            g_moe_selected_hotlist_records,
            g_moe_selected_hotlist_selections);
    for (size_t i = 0; i < n; i++) {
        fprintf(fp,
                "%u %u %" PRIu64 " 0\n",
                entries[i].layer,
                entries[i].expert,
                entries[i].hits);
    }
    free(entries);

    if (fclose(fp) != 0) {
        fprintf(stderr, "ds4: failed to close selected hotlist file %s\n", path);
    } else {
        fprintf(stderr,
                "ds4: wrote selected-id hotlist to %s "
                "(%" PRIu64 " layer records, %" PRIu64 " selections)\n",
                path,
                g_moe_selected_hotlist_records,
                g_moe_selected_hotlist_selections);
    }
}

static int ds4_gpu_moe_selected_hotlist_record(
        uint32_t       layer,
        const int32_t *selected_ids,
        uint32_t       n_selected,
        uint32_t       n_total_expert) {
    const char *path = getenv("DS4_MOE_RECORD_SELECTED_HOTLIST");
    if (!path || !path[0]) return 1;
    if (!selected_ids ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED) {
        return 0;
    }
    if (!g_moe_selected_hotlist_initialized) {
        g_moe_selected_hotlist_initialized = 1;
        if (!ds4_gpu_moe_selected_hotlist_load_existing(path)) return 0;
        atexit(ds4_gpu_moe_selected_hotlist_close);
    }
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) return 1;

    g_moe_selected_hotlist_records++;
    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected_ids[i] < 0) continue;
        const uint32_t expert = (uint32_t)selected_ids[i];
        if (expert >= n_total_expert ||
            expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
            continue;
        }
        g_moe_selected_hotlist_counts[layer][expert]++;
        g_moe_selected_hotlist_selections++;
    }
    return 1;
}

static int ds4_gpu_progress_enabled(void) {
    return ds4_log_is_tty(stderr);
}

static void ds4_gpu_progress_begin(const char *what) {
    if (!ds4_gpu_progress_enabled()) return;
    fprintf(stderr, "ds4: %s...", what);
    fflush(stderr);
}

static void ds4_gpu_progress_done(void) {
    if (!ds4_gpu_progress_enabled()) return;
    fputs(" done\n", stderr);
    fflush(stderr);
}

static void ds4_gpu_progress_failed(void) {
    if (!ds4_gpu_progress_enabled()) return;
    fputs(" failed\n", stderr);
    fflush(stderr);
}

static void ds4_gpu_model_views_invalidate_index(void) {
    g_model_view_index_count = 0;
    g_model_view_index_dirty = true;
    g_model_view_last_hit[0] = UINT32_MAX;
    g_model_view_last_hit[1] = UINT32_MAX;
}

static int ds4_gpu_model_view_index_cmp(const void *a, const void *b) {
    const ds4_gpu_model_view_index_entry *x = (const ds4_gpu_model_view_index_entry *)a;
    const ds4_gpu_model_view_index_entry *y = (const ds4_gpu_model_view_index_entry *)b;
    const uintptr_t xm = (uintptr_t)x->model_map;
    const uintptr_t ym = (uintptr_t)y->model_map;
    if (xm != ym) return xm < ym ? -1 : 1;
    if (x->model_size != y->model_size) return x->model_size < y->model_size ? -1 : 1;
    if (x->model_offset != y->model_offset) return x->model_offset < y->model_offset ? -1 : 1;
    if (x->view_end != y->view_end) return x->view_end > y->view_end ? -1 : 1;
    if (x->view_idx != y->view_idx) return x->view_idx < y->view_idx ? -1 : 1;
    return 0;
}

static void ds4_gpu_model_views_rebuild_index(void) {
    const uint32_t count = g_model_view_count <= DS4_METAL_MAX_MODEL_VIEWS
        ? g_model_view_count : DS4_METAL_MAX_MODEL_VIEWS;
    for (uint32_t i = 0; i < count; i++) {
        const uint64_t start = g_model_views[i].model_offset;
        const uint64_t bytes = g_model_views[i].bytes;
        const uint64_t end = start <= UINT64_MAX - bytes ? start + bytes : UINT64_MAX;
        g_model_view_index[i].model_map = g_model_views[i].model_map;
        g_model_view_index[i].model_size = g_model_views[i].model_size;
        g_model_view_index[i].model_offset = start;
        g_model_view_index[i].view_end = end;
        g_model_view_index[i].prefix_max_end = end;
        g_model_view_index[i].view_idx = i;
        g_model_view_index[i].prefix_max_view_idx = i;
    }
    if (count > 1u) {
        qsort(g_model_view_index, count, sizeof(g_model_view_index[0]), ds4_gpu_model_view_index_cmp);
    }
    for (uint32_t i = 0; i < count; i++) {
        if (i > 0u &&
            g_model_view_index[i].model_map == g_model_view_index[i - 1u].model_map &&
            g_model_view_index[i].model_size == g_model_view_index[i - 1u].model_size) {
            if (g_model_view_index[i - 1u].prefix_max_end >= g_model_view_index[i].view_end) {
                g_model_view_index[i].prefix_max_end = g_model_view_index[i - 1u].prefix_max_end;
                g_model_view_index[i].prefix_max_view_idx = g_model_view_index[i - 1u].prefix_max_view_idx;
            }
        }
    }
    g_model_view_index_count = count;
    g_model_view_index_dirty = false;
    g_model_view_last_hit[0] = UINT32_MAX;
    g_model_view_last_hit[1] = UINT32_MAX;
}

static uint32_t ds4_gpu_model_view_find(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    end) {
    if (!g_model_view_index_dirty) {
        const uint32_t h0 = g_model_view_last_hit[0];
        if (h0 < g_model_view_count) {
            const ds4_gpu_model_view *v = &g_model_views[h0];
            if (v->model_map == model_map &&
                v->model_size == model_size &&
                offset >= v->model_offset &&
                end <= v->model_offset + v->bytes) {
                return h0;
            }
        }
        const uint32_t h1 = g_model_view_last_hit[1];
        if (h1 < g_model_view_count) {
            const ds4_gpu_model_view *v = &g_model_views[h1];
            if (v->model_map == model_map &&
                v->model_size == model_size &&
                offset >= v->model_offset &&
                end <= v->model_offset + v->bytes) {
                g_model_view_last_hit[1] = h0;
                g_model_view_last_hit[0] = h1;
                return h1;
            }
        }
    } else {
        ds4_gpu_model_views_rebuild_index();
    }

    const uint32_t count = g_model_view_index_count;
    if (count == 0u) return UINT32_MAX;

    const uintptr_t target_map = (uintptr_t)model_map;
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const ds4_gpu_model_view_index_entry *e = &g_model_view_index[mid];
        const uintptr_t em = (uintptr_t)e->model_map;
        const bool le = em < target_map ||
            (em == target_map &&
             (e->model_size < model_size ||
              (e->model_size == model_size && e->model_offset <= offset)));
        if (le) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == 0u) return UINT32_MAX;

    const ds4_gpu_model_view_index_entry *e = &g_model_view_index[lo - 1u];
    if (e->model_map != model_map ||
        e->model_size != model_size ||
        e->prefix_max_end < end) {
        return UINT32_MAX;
    }

    const uint32_t hit = e->prefix_max_view_idx;
    if (hit != g_model_view_last_hit[0]) {
        g_model_view_last_hit[1] = g_model_view_last_hit[0];
        g_model_view_last_hit[0] = hit;
    }
    return hit;
}

static void ds4_gpu_model_views_clear(void) {
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        if (g_model_views[i].buffer) ds4_gpu_m4_res_remove(g_model_views[i].buffer);
        g_model_views[i].buffer = nil;
        g_model_views[i].model_map = NULL;
        g_model_views[i].model_size = 0;
        g_model_views[i].model_offset = 0;
        g_model_views[i].bytes = 0;
    }
    g_model_view_count = 0;
    ds4_gpu_model_views_invalidate_index();
}

static void ds4_gpu_model_views_remove_map(const void *model_map) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        if (g_model_views[i].model_map != model_map)
            g_model_views[kept++] = g_model_views[i];
        else if (g_model_views[i].buffer)
            ds4_gpu_m4_res_remove(g_model_views[i].buffer);
    }
    for (uint32_t i = kept; i < g_model_view_count; i++)
        g_model_views[i] = (ds4_gpu_model_view){0};
    g_model_view_count = kept;
    ds4_gpu_model_views_invalidate_index();
}


int ds4_gpu_model_view_add_alias(const void *model_map, uint64_t model_size,
                                 uint64_t offset, uint64_t bytes,
                                 const ds4_gpu_tensor *buffer) {
    if (!model_map || !model_size || !bytes || !buffer || offset > model_size ||
        bytes > model_size - offset) return 0;
    id<MTLBuffer> b = ds4_gpu_tensor_buffer(buffer);
    if (!b || ds4_gpu_tensor_offset(buffer) != 0 ||
        ds4_gpu_tensor_bytes(buffer) < bytes) return 0;
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        const ds4_gpu_model_view *v = &g_model_views[i];
        if (v->model_map != model_map || v->model_size != model_size) continue;
        if (v->model_offset == offset && v->bytes == bytes)
            return v->buffer == b ? 1 : 0;
        if (offset < v->model_offset + v->bytes && v->model_offset < offset + bytes)
            return 0;
    }
    if (g_model_view_count >= DS4_METAL_MAX_MODEL_VIEWS) return 0;
    ds4_gpu_model_view *v = &g_model_views[g_model_view_count++];
    v->buffer = b;
    v->model_map = model_map;
    v->model_size = model_size;
    v->model_offset = offset;
    v->bytes = bytes;
    ds4_gpu_model_views_invalidate_index();
    return 1;
}

void ds4_gpu_model_view_remove_alias(const void *model_map, uint64_t model_size,
                                     uint64_t offset, uint64_t bytes) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        const ds4_gpu_model_view *v = &g_model_views[i];
        if (v->model_map == model_map && v->model_size == model_size &&
            v->model_offset == offset && v->bytes == bytes) continue;
        if (kept != i) g_model_views[kept] = *v;
        kept++;
    }
    if (kept != g_model_view_count) {
        for (uint32_t i = kept; i < g_model_view_count; i++)
            g_model_views[i] = (ds4_gpu_model_view){0};
        g_model_view_count = kept;
        ds4_gpu_model_views_invalidate_index();
    }
}

typedef struct {
    uintptr_t map;
    uint64_t start;
    uint64_t end;
} ds4_gpu_view_span;

static int ds4_gpu_view_span_cmp(const void *a, const void *b) {
    const ds4_gpu_view_span *x = (const ds4_gpu_view_span *)a;
    const ds4_gpu_view_span *y = (const ds4_gpu_view_span *)b;
    if (x->map != y->map) return x->map < y->map ? -1 : 1;
    if (x->start != y->start) return x->start < y->start ? -1 : 1;
    if (x->end != y->end) return x->end < y->end ? -1 : 1;
    return 0;
}

static void ds4_gpu_model_views_bytes(id residency_set, uint64_t *wrapped_out, uint64_t *unique_out) {
    if (wrapped_out) *wrapped_out = 0;
    if (unique_out) *unique_out = 0;
    const uint32_t count = g_model_view_count <= DS4_METAL_MAX_MODEL_VIEWS
        ? g_model_view_count : DS4_METAL_MAX_MODEL_VIEWS;
    if (count == 0) return;
    ds4_gpu_view_span stack_iv[64];
    ds4_gpu_view_span *iv = count <= 64u ? stack_iv : (ds4_gpu_view_span *)malloc((size_t)count * sizeof(*iv));
    uint32_t n = 0;
    uint64_t raw_sum = 0;
    for (uint32_t i = 0; i < count; i++) {
        id<MTLBuffer> b = g_model_views[i].buffer;
        if (!b) continue;
#if TARGET_OS_OSX
        if (residency_set) {
            if (@available(macOS 15.0, *)) {
                if (![(id<MTLResidencySet>)residency_set containsAllocation:b]) continue;
            }
        }
#else
        (void)residency_set;
#endif
        const uint64_t len = (uint64_t)[b length];
        if (len == 0) continue;
        raw_sum += len;
        if (!iv) continue;
        const uint64_t start = g_model_views[i].model_offset;
        iv[n].map = (uintptr_t)g_model_views[i].model_map;
        iv[n].start = start;
        iv[n].end = start <= UINT64_MAX - len ? start + len : UINT64_MAX;
        n++;
    }
    if (!iv) {
        if (wrapped_out) *wrapped_out = raw_sum;
        if (unique_out) *unique_out = raw_sum;
        return;
    }
    if (n > 1u) qsort(iv, n, sizeof(*iv), ds4_gpu_view_span_cmp);
    uint64_t wrapped = 0, unique = 0;
    for (uint32_t i = 0; i < n; ) {
        const uintptr_t map = iv[i].map;
        uint64_t cur_s = iv[i].start;
        uint64_t cur_e = iv[i].end;
        wrapped += cur_e - cur_s;
        uint32_t j = i + 1u;
        while (j < n && iv[j].map == map) {
            wrapped += iv[j].end - iv[j].start;
            if (iv[j].start <= cur_e) {
                if (iv[j].end > cur_e) cur_e = iv[j].end;
            } else {
                unique += cur_e - cur_s;
                cur_s = iv[j].start;
                cur_e = iv[j].end;
            }
            j++;
        }
        unique += cur_e - cur_s;
        i = j;
    }
    if (iv != stack_iv) free(iv);
    if (wrapped_out) *wrapped_out = wrapped;
    if (unique_out) *unique_out = unique;
}

static uint64_t ds4_gpu_model_views_overlap_bytes(void) {
    uint64_t wrapped = 0, unique = 0;
    ds4_gpu_model_views_bytes(nil, &wrapped, &unique);
    return wrapped > unique ? wrapped - unique : 0;
}

static void ds4_gpu_model_residency_clear(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_model_residency_mu);
        if (g_model_residency_set) {
            g_model_residency_clear_count++;
            if (g_model_residency_added_to_queue &&
                g_queue &&
                [g_queue respondsToSelector:@selector(removeResidencySet:)]) {
                [g_queue removeResidencySet:g_model_residency_set];
            }
            for (uint32_t k = 1; k < DS4_GPU_SEGMENTS_MAX; k++) {
                if (g_seg_queue_model_set[k]) [g_seg_queue[k] removeResidencySet:g_model_residency_set];
                g_seg_queue_model_set[k] = 0;
            }
            ds4_gpu_m4_detach_ext_res(g_model_residency_set);
            [g_model_residency_set endResidency];
            [g_model_residency_set removeAllAllocations];
            [g_model_residency_set commit];
            g_model_residency_set = nil;
            ds4_gpu_m4_mark_ext_res_dirty();
        }
        pthread_mutex_unlock(&g_model_residency_mu);
    }
#endif
    g_model_residency_count = 0;
    g_model_residency_added_to_queue = 0;
}

static id g_session_residency_set;
static pthread_mutex_t g_session_residency_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_session_residency_bytes;
static uint64_t g_session_residency_budget;
static int g_session_residency_dirty;
static int g_session_residency_added_to_queue;

static int ds4_gpu_session_residency_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_METAL_SESSION_RESIDENCY");
        on = !(env && strcmp(env, "0") == 0);
    }
    return on;
}

static void ds4_gpu_session_residency_add(id<MTLBuffer> buffer, uint64_t bytes) {
    if (!buffer || bytes < (1u << 20) || !ds4_gpu_session_residency_enabled()) return;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_session_residency_mu);
        uint64_t views = 0;
        ds4_gpu_model_views_bytes(nil, NULL, &views);
        const uint64_t limit = ds4_gpu_resident_limit();
        g_session_residency_budget = limit > views ? limit - views : 0;
        if (bytes <= g_session_residency_budget &&
            g_session_residency_bytes <= g_session_residency_budget - bytes) {
            if (!g_session_residency_set) {
                MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
                desc.label = @"ds4_session";
                NSError *error = nil;
                g_session_residency_set = [g_device newResidencySetWithDescriptor:desc error:&error];
                fprintf(stderr, "ds4: Metal session residency set: %s\n", g_session_residency_set ? "on" : "not made");
            }
            if (g_session_residency_set && ![g_session_residency_set containsAllocation:buffer]) {
                [g_session_residency_set addAllocation:buffer];
                g_session_residency_bytes += bytes;
                __atomic_store_n(&g_session_residency_dirty, 1, __ATOMIC_RELEASE);
            }
        }
        pthread_mutex_unlock(&g_session_residency_mu);
    }
#else
    (void)buffer; (void)bytes;
#endif
}

static void ds4_gpu_session_residency_remove(id<MTLBuffer> buffer, uint64_t bytes) {
    if (!buffer || !ds4_gpu_session_residency_enabled()) return;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_session_residency_mu);
        if (g_session_residency_set && [g_session_residency_set containsAllocation:buffer]) {
            [g_session_residency_set removeAllocation:buffer];
            g_session_residency_bytes -= bytes <= g_session_residency_bytes ? bytes : g_session_residency_bytes;
            __atomic_store_n(&g_session_residency_dirty, 1, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_session_residency_mu);
    }
#else
    (void)buffer; (void)bytes;
#endif
}

static void ds4_gpu_session_residency_commit_locked(void) {
    if (!__atomic_load_n(&g_session_residency_dirty, __ATOMIC_ACQUIRE)) return;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (g_session_residency_set) {
            [g_session_residency_set commit];
            if (g_session_residency_bytes == 0) {
                [g_session_residency_set endResidency];
            } else {
                [g_session_residency_set requestResidency];
                int m4_owns_session = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
                m4_owns_session = (g_m4_attached_session_res != nil);
#endif
                if (!g_session_residency_added_to_queue && !m4_owns_session && g_queue &&
                    !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) &&
                    getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") == NULL &&
                    [g_queue respondsToSelector:@selector(addResidencySet:)]) {
                    [g_queue addResidencySet:g_session_residency_set];
                    g_session_residency_added_to_queue = 1;
                }
            }
        }
        ds4_gpu_m4_mark_ext_res_dirty();
        __atomic_store_n(&g_session_residency_dirty, 0, __ATOMIC_RELEASE);
    }
#endif
}

static void ds4_gpu_session_residency_commit(void) {
    if (!__atomic_load_n(&g_session_residency_dirty, __ATOMIC_ACQUIRE)) return;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_session_residency_mu);
        ds4_gpu_session_residency_commit_locked();
        pthread_mutex_unlock(&g_session_residency_mu);
    }
#endif
}

static void ds4_gpu_session_residency_clear(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_session_residency_mu);
        if (g_session_residency_set) {
            if (g_session_residency_added_to_queue && g_queue &&
                [g_queue respondsToSelector:@selector(removeResidencySet:)])
                [g_queue removeResidencySet:g_session_residency_set];
            for (uint32_t k = 1; k < DS4_GPU_SEGMENTS_MAX; k++) {
                if (g_seg_queue_session_set[k]) [g_seg_queue[k] removeResidencySet:g_session_residency_set];
                g_seg_queue_session_set[k] = 0;
            }
            ds4_gpu_m4_detach_ext_res(g_session_residency_set);
            [g_session_residency_set endResidency];
            [g_session_residency_set removeAllAllocations];
            [g_session_residency_set commit];
            g_session_residency_set = nil;
        }
        g_session_residency_bytes = 0;
        __atomic_store_n(&g_session_residency_dirty, 0, __ATOMIC_RELEASE);
        g_session_residency_added_to_queue = 0;
        ds4_gpu_m4_mark_ext_res_dirty();
        pthread_mutex_unlock(&g_session_residency_mu);
    }
#endif
}

static int g_model_residency_skipped;

void ds4_gpu_model_residency_skip(int skip) {
    g_model_residency_skipped = skip;
}

int ds4_gpu_model_residency_planned(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) return !g_model_residency_skipped && getenv("DS4_METAL_NO_RESIDENCY") == NULL;
#endif
    return 0;
}

static int ds4_gpu_incremental_model_residency_enabled(void) {
    const char *env = getenv("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY");
    return !(env && strcmp(env, "0") == 0);
}

int ds4_gpu_model_residency_can_append(
        int         incremental_enabled,
        int         has_residency_set,
        uint32_t    existing_view_count,
        const void *primary_map,
        const void *incoming_map,
        int         incoming_map_already_viewed) {
    if (!incremental_enabled) return 0;
    if (!has_residency_set || existing_view_count == 0u) return 0;
    if (primary_map && incoming_map == primary_map) return 0;
    if (incoming_map_already_viewed) return 0;
    return 1;
}

static void ds4_gpu_model_views_rollback_tail(uint32_t prev_count) {
    if (prev_count >= g_model_view_count) return;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_model_residency_mu);
        if (g_model_residency_set) {
            bool removed = false;
            for (uint32_t i = prev_count; i < g_model_view_count; i++) {
                id<MTLBuffer> b = g_model_views[i].buffer;
                if (b && [g_model_residency_set containsAllocation:b]) {
                    [g_model_residency_set removeAllocation:b];
                    removed = true;
                }
            }
            if (removed) [g_model_residency_set commit];
            if (g_model_residency_count > prev_count) g_model_residency_count = prev_count;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
    }
#endif
    for (uint32_t i = prev_count; i < g_model_view_count; i++) {
        g_model_views[i] = (ds4_gpu_model_view){0};
    }
    g_model_view_count = prev_count;
    ds4_gpu_model_views_invalidate_index();
}

static void ds4_gpu_model_residency_maybe_leave_queues(void);

static int ds4_gpu_model_residency_request_views_from(uint32_t first_view) {
    if (g_model_view_count == 0 ||
        first_view >= g_model_view_count ||
        g_model_residency_skipped ||
        getenv("DS4_METAL_NO_RESIDENCY") != NULL) {
        return 1;
    }

#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_model_residency_mu);
        if (first_view > 0u && g_model_residency_set) {
            for (uint32_t i = first_view; i < g_model_view_count; i++) {
                id<MTLBuffer> b = g_model_views[i].buffer;
                if (b && ![g_model_residency_set containsAllocation:b]) {
                    [g_model_residency_set addAllocation:b];
                }
            }
            [g_model_residency_set commit];
            [g_model_residency_set requestResidency];
            g_model_residency_append_count++;
            g_model_residency_count = g_model_view_count;
            pthread_mutex_unlock(&g_model_residency_mu);
            ds4_gpu_model_residency_maybe_leave_queues();
            pthread_mutex_lock(&g_model_residency_mu);
            int m4_owns_model = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            m4_owns_model = (g_m4_attached_model_res != nil);
#endif
            if (g_model_residency_set && !g_model_residency_added_to_queue && !m4_owns_model &&
                getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") == NULL &&
                !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) &&
                g_queue &&
                [g_queue respondsToSelector:@selector(addResidencySet:)]) {
                [g_queue addResidencySet:g_model_residency_set];
                g_model_residency_added_to_queue = 1;
            }
            pthread_mutex_unlock(&g_model_residency_mu);
            return 1;
        }

        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ds4_model";
        desc.initialCapacity = g_model_view_count;

        NSError *error = nil;
        g_model_residency_set = [g_device newResidencySetWithDescriptor:desc error:&error];
        if (!g_model_residency_set) {
            pthread_mutex_unlock(&g_model_residency_mu);
            fprintf(stderr, "ds4: Metal model residency set creation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return 0;
        }

        for (uint32_t i = 0; i < g_model_view_count; i++) {
            [g_model_residency_set addAllocation:g_model_views[i].buffer];
        }
        [g_model_residency_set commit];
        [g_model_residency_set requestResidency];
        g_model_residency_count = g_model_view_count;
        ds4_gpu_m4_mark_ext_res_dirty();
        pthread_mutex_unlock(&g_model_residency_mu);
        ds4_gpu_model_residency_maybe_leave_queues();
        pthread_mutex_lock(&g_model_residency_mu);
        int m4_owns_model = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        m4_owns_model = (g_m4_attached_model_res != nil);
#endif
        if (g_model_residency_set && !g_model_residency_added_to_queue && !m4_owns_model &&
            getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") == NULL &&
            !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) &&
            g_queue &&
            [g_queue respondsToSelector:@selector(addResidencySet:)]) {
            [g_queue addResidencySet:g_model_residency_set];
            g_model_residency_added_to_queue = 1;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
    }
#endif

    return 1;
}

uint64_t ds4_gpu_residency_renew_ms_from_str(const char *env_val) {
    const uint64_t fallback = 1000u;
    const uint64_t min_nz = 50u;
    const uint64_t max_val = 60000u;
    if (!env_val) return fallback;
    while (isspace((unsigned char)*env_val)) env_val++;
    if (!*env_val || *env_val == '-' || *env_val == '+') return fallback;
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(env_val, &end, 10);
    if (end == env_val || errno == ERANGE) return fallback;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return fallback;
    if (parsed == 0ull) return 0u;
    uint64_t value = (uint64_t)parsed;
    if (value < min_nz) value = min_nz;
    if (value > max_val) value = max_val;
    return value;
}

int ds4_gpu_residency_should_renew(
        int      off_queue,
        uint64_t period_ms,
        uint64_t renew_ms,
        uint64_t now_ns,
        uint64_t last_renew_ns,
        int      engine_active,
        uint64_t idle_ns,
        uint64_t keep_warm_ns) {
    if (off_queue) {
        if (period_ms == 0u) return 0;
        const uint64_t interval_ns = period_ms * 1000000ull;
        return last_renew_ns == 0u || now_ns < last_renew_ns ||
               (now_ns - last_renew_ns) >= interval_ns;
    }
    if (renew_ms == 0u) return 0;
    if (!engine_active && keep_warm_ns > 0u && idle_ns > keep_warm_ns) return 0;
    const uint64_t interval_ns = renew_ms * 1000000ull;
    return last_renew_ns == 0u || now_ns < last_renew_ns ||
           (now_ns - last_renew_ns) >= interval_ns;
}

static int ds4_gpu_residency_sets_request_again_mode(int m4_active) {
    int renewed = 0;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        pthread_mutex_lock(&g_model_residency_mu);
        if (g_model_residency_set &&
            [(id<MTLResidencySet>)g_model_residency_set allocationCount] > 0u) {
            [g_model_residency_set requestResidency];
            renewed = 1;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
        pthread_mutex_lock(&g_stream_residency_lock);
        if (g_stream_residency_set &&
            [(id<MTLResidencySet>)g_stream_residency_set allocationCount] > 0u) {
            [g_stream_residency_set requestResidency];
            renewed = 1;
        }
        pthread_mutex_unlock(&g_stream_residency_lock);
        pthread_mutex_lock(&g_session_residency_mu);
        if (!m4_active && __atomic_load_n(&g_session_residency_dirty, __ATOMIC_ACQUIRE)) {
            ds4_gpu_session_residency_commit_locked();
            if (g_session_residency_set && g_session_residency_bytes > 0u) renewed = 1;
        } else if (!__atomic_load_n(&g_session_residency_dirty, __ATOMIC_ACQUIRE) &&
                   g_session_residency_set && g_session_residency_bytes > 0u) {
            [g_session_residency_set requestResidency];
            renewed = 1;
        }
        pthread_mutex_unlock(&g_session_residency_mu);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (!m4_active) {
            if (@available(macOS 26.0, *)) {
                pthread_mutex_lock(&g_m4_res_set_mu);
                if (g_m4_res_set && [g_m4_res_set allocationCount] > 0u) {
                    [g_m4_res_set requestResidency];
                    renewed = 1;
                }
                pthread_mutex_unlock(&g_m4_res_set_mu);
            }
        }
#endif
        if (renewed) {
            __atomic_fetch_add(&g_residency_renew_count, 1u, __ATOMIC_RELEASE);
        }
        ds4_gpu_activity_assertion_maybe_expire();
    }
#else
    (void)m4_active;
#endif
    return renewed;
}

int ds4_gpu_residency_views_approach_working_set_mode(uint64_t unique_views, uint64_t working_set, int distributed) {
    if (unique_views == 0u || working_set == 0u) return 0;
    if (distributed) return unique_views >= (working_set / 5u) * 4u;
    return unique_views >= (working_set / 25u) * 21u;
}

int ds4_gpu_residency_views_approach_working_set(uint64_t unique_views, uint64_t working_set) {
    return ds4_gpu_residency_views_approach_working_set_mode(unique_views, working_set, 0);
}

static void ds4_gpu_residency_sets_leave_queues_with_reason(const char *reason) {
    if (__atomic_exchange_n(&g_residency_sets_off_queue, 1, __ATOMIC_ACQ_REL)) return;
    ds4_gpu_m4_mark_ext_res_dirty();
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        const BOOL has_m3_rm = g_queue && [g_queue respondsToSelector:@selector(removeResidencySet:)];
        pthread_mutex_lock(&g_model_residency_mu);
        if (has_m3_rm && g_model_residency_set && g_model_residency_added_to_queue) {
            [g_queue removeResidencySet:g_model_residency_set];
            g_model_residency_added_to_queue = 0;
        }
        for (uint32_t k = 1; k < DS4_GPU_SEGMENTS_MAX; k++) {
            if (g_seg_queue_model_set[k]) [g_seg_queue[k] removeResidencySet:g_model_residency_set];
            g_seg_queue_model_set[k] = 0;
        }
        ds4_gpu_m4_detach_ext_res(g_model_residency_set);
        pthread_mutex_unlock(&g_model_residency_mu);
        pthread_mutex_lock(&g_stream_residency_lock);
        if (has_m3_rm && g_stream_residency_set && g_stream_residency_added_to_queue) {
            [g_queue removeResidencySet:g_stream_residency_set];
            g_stream_residency_added_to_queue = 0;
        }
        pthread_mutex_unlock(&g_stream_residency_lock);
        pthread_mutex_lock(&g_session_residency_mu);
        if (has_m3_rm && g_session_residency_set && g_session_residency_added_to_queue) {
            [g_queue removeResidencySet:g_session_residency_set];
            g_session_residency_added_to_queue = 0;
        }
        for (uint32_t k = 1; k < DS4_GPU_SEGMENTS_MAX; k++) {
            if (g_seg_queue_session_set[k]) [g_seg_queue[k] removeResidencySet:g_session_residency_set];
            g_seg_queue_session_set[k] = 0;
        }
        ds4_gpu_m4_detach_ext_res(g_session_residency_set);
        pthread_mutex_unlock(&g_session_residency_mu);
        fprintf(stderr, "ds4: Metal residency sets: off the queue, %s\n", reason);
    }
#else
    (void)reason;
#endif
}

static void ds4_gpu_model_residency_maybe_leave_queues(void) {
    if (__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE)) return;
    if (getenv("DS4_METAL_FORCE_QUEUE_RESIDENCY_SET") != NULL) return;
    uint64_t unique_views = 0;
    pthread_mutex_lock(&g_model_residency_mu);
    if (g_model_residency_set) {
        ds4_gpu_model_views_bytes(g_model_residency_set, NULL, &unique_views);
    }
    pthread_mutex_unlock(&g_model_residency_mu);
    const uint64_t working = ds4_gpu_recommended_working_set_size();
    const int dist = __atomic_load_n(&g_distributed_residency, __ATOMIC_ACQUIRE) || g_tp_split_world > 1;
    if (!ds4_gpu_residency_views_approach_working_set_mode(unique_views, working, dist)) return;
    char reason[160];
    snprintf(reason, sizeof(reason),
             "resident model views (%.2f GiB) approach the GPU working set (%.2f GiB)",
             ds4_gpu_gib(unique_views), ds4_gpu_gib(working));
    ds4_gpu_residency_sets_leave_queues_with_reason(reason);
}

void ds4_gpu_set_distributed_residency(int distributed) {
    const int v = distributed ? 1 : 0;
    __atomic_store_n(&g_distributed_residency, v, __ATOMIC_RELEASE);
    if (v && g_initialized) ds4_gpu_model_residency_maybe_leave_queues();
}

void ds4_gpu_residency_sets_leave_queues(void) {
    ds4_gpu_residency_sets_leave_queues_with_reason(
        "another rank of this world shares this machine's GPU");
}

static int ds4_gpu_add_model_view_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    map_offset,
        uint64_t    map_size,
        uint64_t    max_tensor_bytes,
        bool        use_default_view_cap,
        uint64_t   *mapped_model_size_out) {
    const uint64_t page = (uint64_t)getpagesize();
    const uintptr_t model_addr = (uintptr_t)model_map;

    if ((model_addr & (uintptr_t)(page - 1)) != 0) {
        fprintf(stderr, "ds4: Metal model mmap base is not page aligned\n");
        return 0;
    }
    if (map_offset > model_size || map_size > model_size - map_offset) {
        fprintf(stderr, "ds4: Metal model mapped range is outside the GGUF mapping\n");
        return 0;
    }
    const uint64_t page_model_offset = map_offset & ~(page - 1);
    const uint64_t leading = map_offset - page_model_offset;
    if (map_size > UINT64_MAX - leading ||
        leading + map_size > UINT64_MAX - (page - 1))
    {
        fprintf(stderr, "ds4: Metal model mapped range overflows page alignment\n");
        return 0;
    }
    const uint64_t mapped_model_size = round_up_u64(leading + map_size, page);
    uint64_t max_buffer = (uint64_t)[g_device maxBufferLength];
    max_buffer &= ~(page - 1);

    if (max_tensor_bytes > map_size) {
        fprintf(stderr, "ds4: Metal model max tensor span is larger than a mapped tensor span\n");
        return 0;
    }
    if (max_tensor_bytes > UINT64_MAX - (page - 1)) {
        fprintf(stderr, "ds4: Metal model max tensor span overflows page alignment\n");
        return 0;
    }
    const uint64_t max_tensor_rounded = round_up_u64(max_tensor_bytes, page);
    if (max_tensor_rounded > UINT64_MAX - page) {
        fprintf(stderr, "ds4: Metal model view overlap overflows page slack\n");
        return 0;
    }
    const uint64_t overlap = max_tensor_rounded + page;
    if (max_buffer == 0 || max_buffer <= overlap) {
        fprintf(stderr,
                "ds4: Metal maxBufferLength is too small for DS4 model views "
                "(max tensor %.2f GiB, max buffer %.2f GiB)\n",
                ds4_gpu_gib(max_tensor_bytes),
                ds4_gpu_gib(max_buffer));
        return 0;
    }

    uint64_t view_limit = max_buffer;
    const char *view_limit_env = getenv("DS4_METAL_MODEL_VIEW_MAX_GIB");
    if (view_limit_env && view_limit_env[0]) {
        char *end = NULL;
        unsigned long long gib = strtoull(view_limit_env, &end, 10);
        if (end != view_limit_env && gib > 0) {
            uint64_t env_limit = gib * 1024ull * 1024ull * 1024ull;
            env_limit &= ~(page - 1);
            if (env_limit > 0) view_limit = env_limit;
        }
    } else if (use_default_view_cap && mapped_model_size > max_buffer) {
        const uint64_t default_limit = 128ull * 1024ull * 1024ull * 1024ull;
        if (view_limit > default_limit) view_limit = default_limit;
    }
    if (view_limit > max_buffer) view_limit = max_buffer;
    view_limit &= ~(page - 1);
    if (view_limit == 0 || view_limit <= overlap) {
        fprintf(stderr,
                "ds4: Metal model view cap is too small for DS4 model views "
                "(cap %.2f GiB, max tensor %.2f GiB)\n",
                ds4_gpu_gib(view_limit),
                ds4_gpu_gib(max_tensor_bytes));
        return 0;
    }

    const uint64_t step = view_limit - overlap;
    uint64_t off = 0;
    while (off < mapped_model_size) {
        if (g_model_view_count == DS4_METAL_MAX_MODEL_VIEWS) {
            fprintf(stderr, "ds4: Metal model needs more mapped views than expected\n");
            return 0;
        }

        uint64_t view_bytes = mapped_model_size - off;
        if (view_bytes > view_limit) view_bytes = view_limit;

        id<MTLBuffer> buffer = [g_device newBufferWithBytesNoCopy:(void *)(model_addr + page_model_offset + off)
                                                           length:(NSUInteger)view_bytes
                                                          options:ds4_gpu_model_resource_options()
                                                      deallocator:nil];
        if (!buffer) {
            fprintf(stderr,
                    "ds4: Metal could not wrap mmaped model view at %.2f GiB, size %.2f GiB\n",
                    (double)(page_model_offset + off) / (1024.0 * 1024.0 * 1024.0),
                    (double)view_bytes / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        buffer.label = [NSString stringWithFormat:@"ds4_model_view_%u", g_model_view_count];

        g_model_views[g_model_view_count].buffer = buffer;
        g_model_views[g_model_view_count].model_map = model_map;
        g_model_views[g_model_view_count].model_size = model_size;
        g_model_views[g_model_view_count].model_offset = page_model_offset + off;
        g_model_views[g_model_view_count].bytes = view_bytes;
        g_model_view_count++;
        ds4_gpu_model_views_invalidate_index();

        g_model_wrap_count++;
        g_model_wrap_bytes += view_bytes;
        if (view_bytes > g_model_wrap_max_bytes) g_model_wrap_max_bytes = view_bytes;

        if (off + view_bytes >= mapped_model_size) break;
        off += step;
    }

    if (mapped_model_size_out) *mapped_model_size_out += mapped_model_size;
    return 1;
}

static int ds4_gpu_finish_model_views_from(
        double   t0,
        uint64_t mapped_model_size,
        uint64_t display_offset,
        uint32_t first_view) {
    const double t_mapped = ds4_gpu_now_ms();
    const int request_residency =
        !g_ssd_streaming_mode &&
        getenv("DS4_METAL_NO_RESIDENCY") == NULL;
    if (request_residency) ds4_gpu_progress_begin("requesting Metal residency (may take tens of seconds)");
    if (!ds4_gpu_model_residency_request_views_from(first_view)) {
        if (request_residency) ds4_gpu_progress_failed();
        return 0;
    }
    if (request_residency) ds4_gpu_progress_done();
    const double t_resident = ds4_gpu_now_ms();
    int warmed = 1;
    const double t_warm0 = ds4_gpu_now_ms();
    const int warm_model_views = !g_ssd_streaming_mode &&
                                 getenv("DS4_METAL_NO_RESIDENCY") == NULL &&
                                 getenv("DS4_METAL_NO_MODEL_WARMUP") == NULL;
    if (warm_model_views) {
        if (g_model_residency_skipped) {
            warmed = 1;
        } else {
            ds4_gpu_progress_begin("warming Metal model views");
            warmed = ds4_gpu_warm_model_views_from(first_view);
            if (warmed) ds4_gpu_progress_done();
            else ds4_gpu_progress_failed();
        }
    }
    ds4_gpu_queue_keepalive_start();
    const double t_warm = ds4_gpu_now_ms();
    if (ds4_gpu_model_map_log_enabled()) {
        fprintf(stderr,
                "ds4: Metal model views created in %.3f ms, residency requested in %.3f ms, warmup %.3f ms (mapped %.2f MiB from offset %.2f MiB)\n",
                t_mapped - t0,
                t_resident - t_mapped,
                t_warm - t_warm0,
                mapped_model_size / 1024.0 / 1024.0,
                display_offset / 1024.0 / 1024.0);
    }
    if (!warmed) return 0;
    return 1;
}

static int ds4_gpu_map_model_views(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    map_offset,
        uint64_t    map_size,
        uint64_t    max_tensor_bytes,
        uint32_t    first_view) {
    const double t0 = ds4_gpu_now_ms();
    uint64_t mapped_model_size = 0;
    if (!ds4_gpu_add_model_view_range(model_map,
                                      model_size,
                                      map_offset,
                                      map_size,
                                      max_tensor_bytes,
                                      false,
                                      &mapped_model_size)) {
        return 0;
    }
    return ds4_gpu_finish_model_views_from(t0, mapped_model_size, map_offset, first_view);
}

static id<MTLBuffer> ds4_gpu_new_transient_buffer(NSUInteger bytes, const char *label) {
    if (bytes == 0) bytes = 1;

    id<MTLBuffer> buffer = [g_device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
    if (!buffer) {
        fprintf(stderr, "ds4: failed to allocate Metal transient buffer %s (%llu bytes)\n",
                label ? label : "(unnamed)", (unsigned long long)bytes);
        return nil;
    }
    if (label) buffer.label = [NSString stringWithUTF8String:label];

    [g_transient_buffers addObject:buffer];
    return buffer;
}

static void ds4_gpu_invalidate_zero_prefix_prefill_block_maps(void) {
    for (uint32_t i = 0; i < DS4_GPU_PREFILL_MASK_CACHE_SLOTS; i++) {
        g_zero_prefix_prefill_mask_cache[i].blk_ready = false;
    }
}

static void ds4_gpu_clear_zero_prefix_prefill_mask_cache(void) {
    for (uint32_t i = 0; i < DS4_GPU_PREFILL_MASK_CACHE_SLOTS; i++) {
        ds4_gpu_zero_prefix_prefill_mask_cache_entry *entry =
            &g_zero_prefix_prefill_mask_cache[i];
        if (entry->mask) ds4_gpu_m4_res_remove(entry->mask);
        if (entry->blk) ds4_gpu_m4_res_remove(entry->blk);
        entry->mask = nil;
        entry->blk = nil;
        entry->mask_bytes = 0;
        entry->blk_bytes = 0;
        entry->kind = 0;
        entry->n_tokens = 0;
        entry->n_comp = 0;
        entry->n_keys = 0;
        entry->window = 0;
        entry->ratio = 0;
        entry->nqptg = 0;
        entry->ncpsg = 0;
        entry->has_kvpad = false;
        entry->bc_mask = false;
        entry->valid = false;
        entry->blk_ready = false;
    }
}

void ds4_gpu_release_zero_prefix_prefill_mask_cache(void) {
    BOOL has_m4 = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        has_m4 = g_m4_has_pending;
    }
#endif
    if (!g_initialized || g_batch_cb || has_m4 ||
        (g_pending_cbs && [g_pending_cbs count] != 0)) {
        return;
    }
    ds4_gpu_clear_zero_prefix_prefill_mask_cache();
}

static double g_pipeline_build_ms;
static void ds4_gpu_note_pipeline_build(const char *name, double t0) {
    const double ms = ds4_gpu_now_ms() - t0;
    g_pipeline_build_ms += ms;
    if (ms >= 50.0)
        fprintf(stderr, "ds4: pipeline %s built in %.1f ms (%.1f ms of pipeline builds so far)\n",
                name, ms, g_pipeline_build_ms);
}

static void ds4_gpu_pipeline_fast_caches_reset(void) {
    pthread_mutex_lock(&g_pipeline_cache_mu);
    for (uint32_t i = 0; i < DS4_METAL_PIPELINE_FAST_CACHE_SLOTS; i++) {
        ds4_gpu_pipeline_fast_cache_entry *entry = &g_pipeline_fast_cache[i];
        __atomic_store_n(&entry->state, 0u, __ATOMIC_RELAXED);
        entry->pipeline = nil;
        entry->hash = 0;
        entry->name_len = 0;
        entry->name[0] = '\0';
    }
    g_pipeline_fast_cache_entries = 0;
    for (uint32_t i = 0; i < DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS; i++) {
        ds4_gpu_mul_pipeline_fast_cache_entry *entry = &g_mul_pipeline_fast_cache[i];
        __atomic_store_n(&entry->used, 0u, __ATOMIC_RELAXED);
        entry->pipeline = nil;
        entry->hash = 0;
        entry->nsg = 0;
        entry->flags = 0;
        entry->name_len = 0;
        entry->name[0] = '\0';
    }
    g_mul_pipeline_fast_cache_entries = 0;
    g_flash_attn_pipeline_memo.fn = NULL;
    g_flash_attn_pipeline_memo.pipeline = nil;
    pthread_mutex_unlock(&g_pipeline_cache_mu);
}

static bool ds4_gpu_pipeline_fast_name_hash(
        const char *function_name,
        uint16_t   *name_len_out,
        uint64_t   *hash_out) {
    if (!function_name || !name_len_out || !hash_out) return false;
    uint64_t hash = UINT64_C(14695981039346656037);
    size_t name_len = 0;
    while (function_name[name_len] != '\0') {
        if (name_len + 1u >= DS4_METAL_PIPELINE_FAST_NAME_BYTES) {
            return false;
        }
        hash ^= (uint8_t)function_name[name_len++];
        hash *= UINT64_C(1099511628211);
    }
    *name_len_out = (uint16_t)name_len;
    *hash_out = hash;
    return true;
}

static uint64_t ds4_gpu_mul_pipeline_fast_hash_mix(
        uint64_t name_hash,
        int16_t  nsg,
        uint16_t flags) {
    uint64_t hash = name_hash;
    const uint16_t nsg_bits = (uint16_t)nsg;
    hash ^= (uint8_t)nsg_bits;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint8_t)(nsg_bits >> 8u);
    hash *= UINT64_C(1099511628211);
    hash ^= (uint8_t)flags;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint8_t)(flags >> 8u);
    hash *= UINT64_C(1099511628211);
    return hash;
}

static id<MTLComputePipelineState> ds4_gpu_mul_pipeline_fast_cache_lookup(
        const char *function_name,
        int16_t     nsg,
        uint16_t    flags,
        uint16_t    name_len,
        uint64_t    hash) {
    const uint32_t mask = DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS - 1u;
    uint32_t slot = (uint32_t)hash & mask;
    for (uint32_t probe = 0;
         probe < DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS;
         probe++, slot = (slot + 1u) & mask) {
        ds4_gpu_mul_pipeline_fast_cache_entry *entry =
            &g_mul_pipeline_fast_cache[slot];
        if (__atomic_load_n(&entry->used, __ATOMIC_ACQUIRE) == 0u) break;
        if (entry->hash == hash &&
            entry->nsg == nsg &&
            entry->flags == flags &&
            entry->name_len == name_len &&
            memcmp(entry->name, function_name, name_len) == 0) {
            return entry->pipeline;
        }
    }
    return nil;
}

static void ds4_gpu_mul_pipeline_fast_cache_insert_locked(
        const char                  *function_name,
        int16_t                      nsg,
        uint16_t                     flags,
        uint16_t                     name_len,
        uint64_t                     hash,
        id<MTLComputePipelineState>  pipeline) {
    if (!pipeline ||
        g_mul_pipeline_fast_cache_entries >=
            DS4_METAL_MUL_PIPELINE_FAST_CACHE_MAX_LOAD) {
        return;
    }
    const uint32_t mask = DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS - 1u;
    uint32_t slot = (uint32_t)hash & mask;
    for (uint32_t probe = 0;
         probe < DS4_METAL_MUL_PIPELINE_FAST_CACHE_SLOTS;
         probe++, slot = (slot + 1u) & mask) {
        ds4_gpu_mul_pipeline_fast_cache_entry *entry =
            &g_mul_pipeline_fast_cache[slot];
        if (entry->used != 0u) {
            if (entry->hash == hash &&
                entry->nsg == nsg &&
                entry->flags == flags &&
                entry->name_len == name_len &&
                memcmp(entry->name, function_name, name_len) == 0) {
                return;
            }
            continue;
        }
        memcpy(entry->name, function_name, name_len);
        entry->name[name_len] = '\0';
        entry->hash = hash;
        entry->nsg = nsg;
        entry->flags = flags;
        entry->name_len = name_len;
        entry->pipeline = pipeline;
        g_mul_pipeline_fast_cache_entries++;
        __atomic_store_n(&entry->used, 1u, __ATOMIC_RELEASE);
        return;
    }
}

static void ds4_gpu_pipeline_fast_cache_insert_locked(
        const char                  *function_name,
        uint16_t                     name_len,
        uint64_t                     hash,
        id<MTLComputePipelineState>  pipeline,
        uint8_t                      state) {
    if (g_pipeline_fast_cache_entries >=
            DS4_METAL_PIPELINE_FAST_CACHE_MAX_LOAD) {
        return;
    }
    const uint32_t mask = DS4_METAL_PIPELINE_FAST_CACHE_SLOTS - 1u;
    uint32_t slot = (uint32_t)hash & mask;
    for (uint32_t probe = 0;
         probe < DS4_METAL_PIPELINE_FAST_CACHE_SLOTS;
         probe++, slot = (slot + 1u) & mask) {
        ds4_gpu_pipeline_fast_cache_entry *entry =
            &g_pipeline_fast_cache[slot];
        if (entry->state != 0u) {
            if (entry->hash == hash &&
                entry->name_len == name_len &&
                memcmp(entry->name, function_name, name_len) == 0) {
                return;
            }
            continue;
        }
        memcpy(entry->name, function_name, name_len);
        entry->name[name_len] = '\0';
        entry->hash = hash;
        entry->name_len = name_len;
        entry->pipeline = pipeline;
        g_pipeline_fast_cache_entries++;
        __atomic_store_n(&entry->state, state, __ATOMIC_RELEASE);
        return;
    }
}

static __attribute__((noinline)) id<MTLComputePipelineState> ds4_gpu_get_mul_mm_pipeline_slow(
        const char *function_name,
        bool        bc_inp,
        bool        bc_out,
        uint16_t    flags,
        uint16_t    name_len,
        uint64_t    hash,
        bool        fast_key_valid) {
    pthread_mutex_lock(&g_pipeline_cache_mu);
    id<MTLComputePipelineState> result = nil;
    do {
        if (!g_pipeline_cache || !g_library || !g_device) break;
        if (fast_key_valid) {
            id<MTLComputePipelineState> fast_cached =
                ds4_gpu_mul_pipeline_fast_cache_lookup(
                    function_name, 0, flags, name_len, hash);
            if (fast_cached) {
                result = fast_cached;
                break;
            }
        }
        NSString *key = [NSString stringWithFormat:@"%s_bci=%d_bco=%d",
                         function_name, bc_inp ? 1 : 0, bc_out ? 1 : 0];
        id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
        if (cached) {
            if (fast_key_valid) {
                ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                    function_name, 0, flags, name_len, hash, cached);
            }
            result = cached;
            break;
        }

        MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&bc_inp type:MTLDataTypeBool atIndex:700];
        [constants setConstantValue:&bc_out type:MTLDataTypeBool atIndex:701];

        const double t_build = ds4_gpu_now_ms();
        NSError *error = nil;
        NSString *name = [NSString stringWithUTF8String:function_name];
        id<MTLFunction> fn = [g_library newFunctionWithName:name
                                             constantValues:constants
                                                      error:&error];
        if (!fn) {
            fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        error = nil;
        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        ds4_gpu_note_pipeline_build(function_name, t_build);
        [g_pipeline_cache setObject:pipeline forKey:key];
        if (fast_key_valid) {
            ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                function_name, 0, flags, name_len, hash, pipeline);
        }
        result = pipeline;
    } while (0);
    pthread_mutex_unlock(&g_pipeline_cache_mu);
    return result;
}

static id<MTLComputePipelineState> ds4_gpu_get_mul_mm_pipeline(
        const char *function_name,
        bool        bc_inp,
        bool        bc_out) {
    if (!function_name) return nil;
    const uint16_t flags = (uint16_t)(0x100u | (bc_inp ? 1u : 0u) | (bc_out ? 2u : 0u));
    uint16_t name_len = 0;
    uint64_t name_hash = 0;
    const bool fast_key_valid =
        ds4_gpu_pipeline_fast_name_hash(function_name, &name_len, &name_hash);
    const uint64_t hash = fast_key_valid
        ? ds4_gpu_mul_pipeline_fast_hash_mix(name_hash, 0, flags) : 0;
    if (fast_key_valid) {
        id<MTLComputePipelineState> fast_cached =
            ds4_gpu_mul_pipeline_fast_cache_lookup(
                function_name, 0, flags, name_len, hash);
        if (fast_cached) return fast_cached;
    }
    return ds4_gpu_get_mul_mm_pipeline_slow(
        function_name, bc_inp, bc_out, flags, name_len, hash, fast_key_valid);
}

static __attribute__((noinline)) id<MTLComputePipelineState> ds4_gpu_get_mul_mm_id_pipeline_slow(
        const char *function_name,
        bool        bc_inp,
        uint16_t    flags,
        uint16_t    name_len,
        uint64_t    hash,
        bool        fast_key_valid) {
    pthread_mutex_lock(&g_pipeline_cache_mu);
    id<MTLComputePipelineState> result = nil;
    do {
        if (!g_pipeline_cache || !g_library || !g_device) break;
        if (fast_key_valid) {
            id<MTLComputePipelineState> fast_cached =
                ds4_gpu_mul_pipeline_fast_cache_lookup(
                    function_name, 0, flags, name_len, hash);
            if (fast_cached) {
                result = fast_cached;
                break;
            }
        }
        NSString *key = [NSString stringWithFormat:@"%s_bci=%d",
                         function_name, bc_inp ? 1 : 0];
        id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
        if (cached) {
            if (fast_key_valid) {
                ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                    function_name, 0, flags, name_len, hash, cached);
            }
            result = cached;
            break;
        }

        MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&bc_inp type:MTLDataTypeBool atIndex:700];

        NSError *error = nil;
        NSString *name = [NSString stringWithUTF8String:function_name];
        id<MTLFunction> fn = [g_library newFunctionWithName:name
                                             constantValues:constants
                                                      error:&error];
        if (!fn) {
            fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        error = nil;
        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        [g_pipeline_cache setObject:pipeline forKey:key];
        if (fast_key_valid) {
            ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                function_name, 0, flags, name_len, hash, pipeline);
        }
        result = pipeline;
    } while (0);
    pthread_mutex_unlock(&g_pipeline_cache_mu);
    return result;
}

static id<MTLComputePipelineState> ds4_gpu_get_mul_mm_id_pipeline(
        const char *function_name,
        bool        bc_inp) {
    if (!function_name) return nil;
    const uint16_t flags = (uint16_t)(0x200u | (bc_inp ? 1u : 0u));
    uint16_t name_len = 0;
    uint64_t name_hash = 0;
    const bool fast_key_valid =
        ds4_gpu_pipeline_fast_name_hash(function_name, &name_len, &name_hash);
    const uint64_t hash = fast_key_valid
        ? ds4_gpu_mul_pipeline_fast_hash_mix(name_hash, 0, flags) : 0;
    if (fast_key_valid) {
        id<MTLComputePipelineState> fast_cached =
            ds4_gpu_mul_pipeline_fast_cache_lookup(
                function_name, 0, flags, name_len, hash);
        if (fast_cached) return fast_cached;
    }
    return ds4_gpu_get_mul_mm_id_pipeline_slow(
        function_name, bc_inp, flags, name_len, hash, fast_key_valid);
}

static __attribute__((noinline)) id<MTLComputePipelineState> ds4_gpu_get_pipeline_slow(
        const char *function_name,
        uint16_t    name_len,
        uint64_t    hash,
        bool        fast_key_valid) {
    pthread_mutex_lock(&g_pipeline_cache_mu);
    id<MTLComputePipelineState> result = nil;
    do {
        if (!g_pipeline_cache || !g_library || !g_device) break;
        if (fast_key_valid) {
            const uint32_t mask = DS4_METAL_PIPELINE_FAST_CACHE_SLOTS - 1u;
            uint32_t slot = (uint32_t)hash & mask;
            bool hit = false;
            for (uint32_t probe = 0;
                 probe < DS4_METAL_PIPELINE_FAST_CACHE_SLOTS;
                 probe++, slot = (slot + 1u) & mask) {
                ds4_gpu_pipeline_fast_cache_entry *entry = &g_pipeline_fast_cache[slot];
                const uint8_t state = entry->state;
                if (state == 0u) break;
                if (entry->hash == hash &&
                    entry->name_len == name_len &&
                    memcmp(entry->name, function_name, name_len) == 0) {
                    result = state == 1u ? entry->pipeline : nil;
                    hit = true;
                    break;
                }
            }
            if (hit) break;
        }
        NSString *key = [NSString stringWithFormat:@"%s", function_name];
        id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
        if (cached) {
            if (cached == (id<MTLComputePipelineState>)[NSNull null]) {
                if (fast_key_valid) {
                    ds4_gpu_pipeline_fast_cache_insert_locked(function_name, name_len, hash, nil, 2u);
                }
                break;
            }
            if (fast_key_valid) {
                ds4_gpu_pipeline_fast_cache_insert_locked(function_name, name_len, hash, cached, 1u);
            }
            result = cached;
            break;
        }

        const double t_build = ds4_gpu_now_ms();
        NSError *error = nil;
        NSString *name = [NSString stringWithUTF8String:function_name];
        id<MTLFunction> fn = [g_library newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "ds4: Metal %s function not found\n", function_name);
            [g_pipeline_cache setObject:(id<MTLComputePipelineState>)[NSNull null] forKey:key];
            if (fast_key_valid) {
                ds4_gpu_pipeline_fast_cache_insert_locked(function_name, name_len, hash, nil, 2u);
            }
            break;
        }

        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            [g_pipeline_cache setObject:(id<MTLComputePipelineState>)[NSNull null] forKey:key];
            if (fast_key_valid) {
                ds4_gpu_pipeline_fast_cache_insert_locked(function_name, name_len, hash, nil, 2u);
            }
            break;
        }

        ds4_gpu_note_pipeline_build(function_name, t_build);
        [g_pipeline_cache setObject:pipeline forKey:key];
        if (fast_key_valid) {
            ds4_gpu_pipeline_fast_cache_insert_locked(function_name, name_len, hash, pipeline, 1u);
        }
        result = pipeline;
    } while (0);
    pthread_mutex_unlock(&g_pipeline_cache_mu);
    return result;
}

static id<MTLComputePipelineState> ds4_gpu_get_pipeline(
        const char *function_name) {
    if (!function_name) return nil;
    uint16_t name_len = 0;
    uint64_t hash = 0;
    const bool fast_key_valid =
        ds4_gpu_pipeline_fast_name_hash(function_name, &name_len, &hash);
    if (fast_key_valid) {
        const uint32_t mask = DS4_METAL_PIPELINE_FAST_CACHE_SLOTS - 1u;
        uint32_t slot = (uint32_t)hash & mask;
        for (uint32_t probe = 0;
             probe < DS4_METAL_PIPELINE_FAST_CACHE_SLOTS;
             probe++, slot = (slot + 1u) & mask) {
            ds4_gpu_pipeline_fast_cache_entry *entry = &g_pipeline_fast_cache[slot];
            const uint8_t state = __atomic_load_n(&entry->state, __ATOMIC_ACQUIRE);
            if (state == 0u) break;
            if (entry->hash == hash &&
                entry->name_len == name_len &&
                memcmp(entry->name, function_name, name_len) == 0) {
                return state == 1u ? entry->pipeline : nil;
            }
        }
    }
    return ds4_gpu_get_pipeline_slow(function_name, name_len, hash, fast_key_valid);
}

void ds4_gpu_core_store_bf16_begin(void) {
    static int disabled = -1;
    if (disabled < 0) disabled = getenv("DS4_METAL_DISABLE_STORE_BF16") != NULL;
    g_store_bf16_want = !disabled;
    g_store_bf16_taken = g_store_bf16_after = 0;
}

int ds4_gpu_core_store_bf16_end(void) {
    int taken = g_store_bf16_taken;
    if (taken && g_store_bf16_after) {
        static int warned;
        if (!warned++) {
            fprintf(stderr, "ds4: a BF16 store bracket's producer dispatched %d more times after its "
                    "rounding store; the caller rounds again in a pass, and its bits may not be the "
                    "pass's alone\n", g_store_bf16_after);
        }
        taken = 0;
    }
    g_store_bf16_want = g_store_bf16_taken = g_store_bf16_after = 0;
    return taken;
}

int ds4_gpu_core_bf16_store_fold(void) {
    return getenv("DS4_METAL_DISABLE_BF16_STORE_FOLD") == NULL && getenv("DS4_METAL_DISABLE_STORE_BF16") == NULL;
}

static bool ds4_gpu_store_bf16_wanted(void) {
    return g_store_bf16_want && !g_store_bf16_taken;
}

static void ds4_gpu_store_bf16_took(void) {
    g_store_bf16_taken = 1;
}

static id<MTLComputePipelineState> ds4_gpu_store_bf16_pipeline(
        id<MTLComputePipelineState> plain, const char *rounding_name) {
    if (!ds4_gpu_store_bf16_wanted()) return plain;
    id<MTLComputePipelineState> rounding = ds4_gpu_get_pipeline(rounding_name);
    if (!rounding) return plain;
    ds4_gpu_store_bf16_took();
    return rounding;
}

static int ds4_gpu_disable_hot_pipeline_statics(void) {
    static int initialized;
    static int disabled;
    if (!initialized) {
        disabled = getenv("DS4_METAL_DISABLE_HOT_PIPELINE_STATICS") != NULL;
        initialized = 1;
    }
    return disabled;
}

static id<MTLComputePipelineState> ds4_gpu_hot_pipeline(
        id<MTLComputePipelineState> pipeline,
        const char *fallback_name) {
    if (!ds4_gpu_disable_hot_pipeline_statics()) return pipeline;
    return ds4_gpu_get_pipeline(fallback_name);
}

static int ds4_gpu_use_compressor_pair_nr4(void) {
    static int initialized;
    static int enabled;
    if (!initialized) {
        enabled = getenv("DS4_METAL_COMPRESSOR_PAIR_NR4") != NULL;
        initialized = 1;
    }
    return enabled;
}

static int ds4_gpu_device_name_contains(const char *needle);

static int ds4_gpu_env_value_eq(const char *v, size_t n, const char *literal) {
    size_t m = strlen(literal);
    if (n != m) return 0;
    for (size_t i = 0; i < n; i++) {
        if (tolower((unsigned char)v[i]) != tolower((unsigned char)literal[i])) return 0;
    }
    return 1;
}

static int ds4_gpu_env_bool(const char *name) {
    const char *v = getenv(name);
    if (!v) return -1;

    while (isspace((unsigned char)*v)) v++;
    size_t n = strlen(v);
    while (n > 0 && isspace((unsigned char)v[n - 1])) n--;
    if (n == 0) return 1;

    if (ds4_gpu_env_value_eq(v, n, "1") ||
        ds4_gpu_env_value_eq(v, n, "true") ||
        ds4_gpu_env_value_eq(v, n, "yes") ||
        ds4_gpu_env_value_eq(v, n, "on")) {
        return 1;
    }
    if (ds4_gpu_env_value_eq(v, n, "0") ||
        ds4_gpu_env_value_eq(v, n, "false") ||
        ds4_gpu_env_value_eq(v, n, "no") ||
        ds4_gpu_env_value_eq(v, n, "off")) {
        return 0;
    }

    if (!g_mpp_invalid_env_reported) {
        fprintf(stderr,
                "ds4: invalid Metal boolean environment value %s=%.*s; treating presence as enabled\n",
                name, (int)n, v);
        g_mpp_invalid_env_reported = 1;
    }
    return 1;
}

static uint64_t ds4_gpu_env_u64(const char *name,
                                uint64_t    fallback,
                                uint64_t    min_value,
                                uint64_t    max_value) {
    const char *v = getenv(name);
    if (!v) return fallback;
    while (isspace((unsigned char)*v)) v++;
    if (!*v) return fallback;

    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return fallback;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return fallback;

    if (parsed < min_value) return fallback;
    uint64_t value = (uint64_t)parsed;
    if (value > max_value) value = max_value;
    return value;
}

static int ds4_gpu_mpp_available(void) {
    return g_metal4_tensor_api_enabled && !g_quality_mode;
}

uint32_t ds4_gpu_kernel_class(void) {
    uint32_t bits = 0;
    if (ds4_gpu_mpp_available()) bits |= DS4_GPU_CLASS_TENSOR_UNITS;
    if (ds4_gpu_device_name_contains("M3") && !getenv("DS4_METAL_DISABLE_HC_RMS_SCALE_PROJ"))
        bits |= DS4_GPU_CLASS_HC_FOLD;
    return bits;
}

static int ds4_gpu_use_mpp_attn_out_low_matmul(void);

enum {
    DS4_METAL_ATTN_OUT_MPP_TILE_N = 64,
};

static void ds4_gpu_warn_mpp_fallback(void) {
    static int warned;
    if (!warned) {
        fprintf(stderr, "ds4: accelerated Metal prefill matmul unavailable; falling back to legacy kernel\n");
        warned = 1;
    }
}

static int ds4_gpu_device_name_contains(const char *needle) {
    return g_metal_device_name[0] != '\0' && strstr(g_metal_device_name, needle) != NULL;
}

int ds4_gpu_device_is_pre_m5_apple_silicon(void) {
    return strncmp(g_metal_device_name, "Apple M", 7) == 0 &&
           g_metal_device_name[7] >= '1' &&
           g_metal_device_name[7] <= '4' &&
           (g_metal_device_name[8] == '\0' ||
            g_metal_device_name[8] == ' ');
}

int ds4_gpu_device_is_m5_apple_silicon(void) {
    return strncmp(g_metal_device_name, "Apple M5", 8) == 0 &&
           (g_metal_device_name[8] == '\0' ||
            g_metal_device_name[8] == ' ');
}

static bool core_moe_m5_ultra_tuning(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_QWEN4_M5_ULTRA_TUNING");
        on = !(v && strcmp(v, "0") == 0) && ds4_gpu_device_name_contains("M5 Ultra");
    }
    return on != 0;
}

static bool ds4_gpu_ported_m5_decode_feature_enabled(
        const char *pre_m5_disable_env,
        const char *m5_disable_env) {
    if (m5_disable_env && getenv(m5_disable_env) != NULL) return false;
    const bool pre_m5 = ds4_gpu_device_is_pre_m5_apple_silicon();
    if (pre_m5 &&
        (getenv("DS4_METAL_DISABLE_PRE_M5_DECODE_PORTS") != NULL ||
         (pre_m5_disable_env && getenv(pre_m5_disable_env) != NULL))) {
        return false;
    }
    return pre_m5 || ds4_gpu_device_is_m5_apple_silicon();
}

static int ds4_gpu_compile_tensor_probe(void) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (!g_device) return 0;
    if (@available(macOS 26.0, *)) {
        const char *src =
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "using namespace mpp::tensor_ops;\n"
            "kernel void ds4_tensor_probe(\n"
            "        tensor<device half,  dextents<int32_t, 2>> A [[buffer(0)]],\n"
            "        tensor<device half,  dextents<int32_t, 2>> B [[buffer(1)]],\n"
            "        device float *C [[buffer(2)]],\n"
            "        uint2 tgid [[threadgroup_position_in_grid]]) {\n"
            "    auto tA = A.slice(0, (int)tgid.y);\n"
            "    auto tB = B.slice((int)tgid.x, 0);\n"
            "    matmul2d<matmul2d_descriptor(16, 16, dynamic_extent), execution_simdgroups<4>> mm;\n"
            "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
            "    auto sA = tA.slice(0, 0);\n"
            "    auto sB = tB.slice(0, 0);\n"
            "    mm.run(sB, sA, cT);\n"
            "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16));\n"
            "    cT.store(tC);\n"
            "}\n";

        NSError *error = nil;
        NSString *source = [NSString stringWithUTF8String:src];
        id<MTLLibrary> probe_library = [g_device newLibraryWithSource:source options:[MTLCompileOptions new] error:&error];
        if (!probe_library) {
            fprintf(stderr, "ds4: Metal 4 tensor API probe compile failed: %s\n",
                    error ? [[error localizedDescription] UTF8String] : "(unknown)");
            return 0;
        }
        id<MTLFunction> fn = [probe_library newFunctionWithName:@"ds4_tensor_probe"];
        if (!fn) {
            fprintf(stderr, "ds4: Metal 4 tensor API probe function missing\n");
            return 0;
        }
        error = nil;
        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "ds4: Metal 4 tensor API probe pipeline failed: %s\n",
                    error ? [[error localizedDescription] UTF8String] : "(unknown)");
            return 0;
        }
        return 1;
    }
#endif
    return 0;
}

static void ds4_gpu_detect_metal4_features(void) {
    g_metal4_runtime_available = 0;
    g_metal4_family_supported = 0;
    g_metal4_queue_supported = 0;
    g_metal4_apple10_neural_accelerators = 0;
    g_metal4_tensor_api_enabled = 0;
    g_metal4_tensor_api_compile_supported = 0;
    g_metal_device_name[0] = '\0';

    if (!g_device) return;

    const char *name = [[g_device name] UTF8String];
    if (name) {
        snprintf(g_metal_device_name, sizeof(g_metal_device_name), "%s", name);
    }

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        const int metal4_disabled = ds4_gpu_env_bool("DS4_METAL_DISABLE_METAL4") > 0;
        g_metal4_runtime_available = 1;
        g_metal4_family_supported =
            !metal4_disabled && [g_device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
        g_metal4_queue_supported = [g_device respondsToSelector:@selector(newMTL4CommandQueue)] ? 1 : 0;

        const int apple10 = [g_device supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
        if (g_metal4_family_supported && apple10) {
            g_metal4_apple10_neural_accelerators = 1;
        }

        if (g_metal4_family_supported) {
            if (apple10) {
                g_metal4_tensor_api_compile_supported = ds4_gpu_compile_tensor_probe();
                g_metal4_tensor_api_enabled = g_metal4_tensor_api_compile_supported;
                if (!g_metal4_tensor_api_enabled) {
                    fprintf(stderr, "ds4: Metal 4 tensor API probe failed; using legacy Metal kernels\n");
                }
            } else {
                fprintf(stderr, "ds4: Metal 4 tensor API disabled: the GPU is not in the Apple10 family\n");
            }
        }
    }
#endif
}

static int ds4_gpu_warm_model_views_from(uint32_t first_view) {
    if (g_model_view_count == 0 || first_view >= g_model_view_count) return 1;

    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_touch_u8_stride");
    if (!pipeline) return 0;

    uint64_t stride = 1024ull * 1024ull;
    const char *stride_env = getenv("DS4_METAL_MODEL_WARMUP_STRIDE_MB");
    if (stride_env && stride_env[0]) {
        char *end = NULL;
        unsigned long long mb = strtoull(stride_env, &end, 10);
        if (end != stride_env && mb > 0 && mb <= 1024) {
            stride = mb * 1024ull * 1024ull;
        }
    }
    const char *stride_kb_env = getenv("DS4_METAL_MODEL_WARMUP_STRIDE_KB");
    if (stride_kb_env && stride_kb_env[0]) {
        char *end = NULL;
        unsigned long long kb = strtoull(stride_kb_env, &end, 10);
        if (end != stride_kb_env && kb > 0 && kb <= 1024ull * 1024ull) {
            stride = kb * 1024ull;
            const uint64_t page = (uint64_t)getpagesize();
            if (stride < page) stride = page;
        }
    }

    uint64_t total_touches = 0;
    for (uint32_t i = first_view; i < g_model_view_count; i++) {
        total_touches += (g_model_views[i].bytes + stride - 1) / stride;
    }
    if (total_touches == 0 || total_touches > (uint64_t)NSUIntegerMax) return 0;

    const NSUInteger out_bytes = (NSUInteger)total_touches;
    id<MTLBuffer> out = [g_device newBufferWithLength:out_bytes
                                             options:MTLResourceStorageModeShared];
    if (!out) {
        fprintf(stderr, "ds4: Metal model warmup scratch allocation failed\n");
        return 0;
    }
    out.label = @"ds4_model_warmup";

    id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
    if (!cb) {
        fprintf(stderr, "ds4: Metal model warmup command buffer allocation failed\n");
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    uint64_t dst_offset = 0;
    for (uint32_t i = first_view; i < g_model_view_count; i++) {
        const uint64_t bytes = g_model_views[i].bytes;
        const uint64_t n = (bytes + stride - 1) / stride;
        [enc setBuffer:g_model_views[i].buffer offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:&stride length:sizeof(stride) atIndex:2];
        [enc setBytes:&bytes length:sizeof(bytes) atIndex:3];
        [enc setBytes:&dst_offset length:sizeof(dst_offset) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        dst_offset += n;
    }
    ds4_gpu_end_compute_encoder(cb, enc);

    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
    [cb commit];
    ds4_gpu_tp_commit_note();
    [cb waitUntilCompleted];

    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "ds4: Metal model warmup failed: %s\n",
                [[cb.error localizedDescription] UTF8String]);
        return 0;
    }

    return 1;
}

static const char *ds4_gpu_mul_mm_id_map0_name(uint32_t ne20);

static void ds4_gpu_decode_pipeline_fast_cache_reset(void) {
    for (uint32_t i = 0; i < DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS; i++) {
        ds4_gpu_decode_pipeline_fast_cache_entry *entry =
            &g_decode_pipeline_fast_cache[i];
        entry->pipeline = nil;
        entry->hash = 0;
        entry->nsg = 0;
        entry->name_len = 0;
        entry->used = false;
        entry->name[0] = '\0';
    }
    g_decode_pipeline_fast_lookup_active = false;
    g_decode_pipeline_fast_cache_entries = 0;
}

static bool ds4_gpu_decode_pipeline_fast_key(
        const char *function_name,
        int16_t     nsg,
        int16_t     nxpsg,
        uint16_t   *name_len_out,
        uint64_t   *hash_out) {
    if (!function_name || !name_len_out || !hash_out) return false;

    uint64_t hash = UINT64_C(14695981039346656037);
    size_t name_len = 0;
    while (function_name[name_len] != '\0') {
        if (name_len + 1u >= DS4_METAL_DECODE_PIPELINE_FAST_NAME_BYTES) {
            return false;
        }
        hash ^= (uint8_t)function_name[name_len++];
        hash *= UINT64_C(1099511628211);
    }
    const uint16_t nsg_bits = (uint16_t)nsg;
    hash ^= (uint8_t)nsg_bits;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint8_t)(nsg_bits >> 8u);
    hash *= UINT64_C(1099511628211);
    const uint16_t nxpsg_bits = (uint16_t)nxpsg;
    hash ^= (uint8_t)nxpsg_bits;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint8_t)(nxpsg_bits >> 8u);
    hash *= UINT64_C(1099511628211);

    *name_len_out = (uint16_t)name_len;
    *hash_out = hash;
    return true;
}

static id<MTLComputePipelineState> ds4_gpu_decode_pipeline_fast_cache_lookup(
        const char *function_name,
        int16_t     nsg,
        int16_t     nxpsg,
        uint16_t    name_len,
        uint64_t    hash) {
    const uint32_t mask = DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS - 1u;
    uint32_t slot = (uint32_t)hash & mask;
    for (uint32_t probe = 0;
         probe < DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS;
         probe++, slot = (slot + 1u) & mask) {
        ds4_gpu_decode_pipeline_fast_cache_entry *entry =
            &g_decode_pipeline_fast_cache[slot];
        if (!entry->used) break;
        if (entry->hash == hash &&
            entry->nsg == nsg &&
            entry->nxpsg == nxpsg &&
            entry->name_len == name_len &&
            memcmp(entry->name, function_name, name_len) == 0) {
            return entry->pipeline;
        }
    }
    return nil;
}

static void ds4_gpu_decode_pipeline_fast_cache_insert(
        const char                  *function_name,
        int16_t                      nsg,
        int16_t                      nxpsg,
        uint16_t                     name_len,
        uint64_t                     hash,
        id<MTLComputePipelineState>  pipeline) {
    if (!pipeline ||
        g_decode_pipeline_fast_cache_entries >=
            DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS) {
        return;
    }

    const uint32_t mask = DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS - 1u;
    uint32_t slot = (uint32_t)hash & mask;
    for (uint32_t probe = 0;
         probe < DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS;
         probe++, slot = (slot + 1u) & mask) {
        ds4_gpu_decode_pipeline_fast_cache_entry *entry =
            &g_decode_pipeline_fast_cache[slot];
        if (entry->used) {
            if (entry->hash == hash &&
                entry->nsg == nsg &&
                entry->nxpsg == nxpsg &&
                entry->name_len == name_len &&
                memcmp(entry->name, function_name, name_len) == 0) {
                entry->pipeline = pipeline;
                return;
            }
            continue;
        }
        memcpy(entry->name, function_name, name_len);
        entry->name[name_len] = '\0';
        entry->hash = hash;
        entry->nsg = nsg;
        entry->nxpsg = nxpsg;
        entry->name_len = name_len;
        entry->pipeline = pipeline;
        entry->used = true;
        g_decode_pipeline_fast_cache_entries++;
        return;
    }
}

int ds4_gpu_set_decode_pipeline_fast_lookup(int enabled) {
    const int previous = g_decode_pipeline_fast_lookup_active ? 1 : 0;
    g_decode_pipeline_fast_lookup_active = enabled != 0;
    return previous;
}

static __attribute__((noinline)) id<MTLComputePipelineState> ds4_gpu_get_mul_mv_pipeline_slow(
        const char *function_name,
        int16_t     nsg,
        bool        q6k_opt,
        uint16_t    mul_flags,
        uint16_t    mul_name_len,
        uint64_t    mul_hash,
        bool        mul_key_valid,
        uint16_t    fast_name_len,
        uint64_t    fast_hash,
        bool        fast_key_valid) {
    pthread_mutex_lock(&g_pipeline_cache_mu);
    id<MTLComputePipelineState> result = nil;
    do {
        if (!g_pipeline_cache || !g_library || !g_device) break;
        if (mul_key_valid) {
            id<MTLComputePipelineState> mul_cached =
                ds4_gpu_mul_pipeline_fast_cache_lookup(
                    function_name, nsg, mul_flags, mul_name_len, mul_hash);
            if (mul_cached) {
                if (fast_key_valid) {
                    ds4_gpu_decode_pipeline_fast_cache_insert(
                        function_name, nsg,
                        DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                        fast_name_len, fast_hash, mul_cached);
                }
                result = mul_cached;
                break;
            }
        }
        NSString *key = [NSString stringWithFormat:@"%s_nsg=%d_q6=%d", function_name, (int)nsg, (int)q6k_opt];
        id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
        if (cached) {
            if (mul_key_valid) {
                ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                    function_name, nsg, mul_flags, mul_name_len, mul_hash, cached);
            }
            if (fast_key_valid) {
                ds4_gpu_decode_pipeline_fast_cache_insert(
                    function_name, nsg,
                    DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                    fast_name_len, fast_hash, cached);
            }
            result = cached;
            break;
        }

        MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&nsg type:MTLDataTypeShort atIndex:600];
        [constants setConstantValue:&q6k_opt type:MTLDataTypeBool atIndex:603];

        NSError *error = nil;
        NSString *name = [NSString stringWithUTF8String:function_name];
        id<MTLFunction> fn = [g_library newFunctionWithName:name
                                             constantValues:constants
                                                      error:&error];
        if (!fn) {
            fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        error = nil;
        id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                    function_name, [[error localizedDescription] UTF8String]);
            break;
        }

        [g_pipeline_cache setObject:pipeline forKey:key];
        if (mul_key_valid) {
            ds4_gpu_mul_pipeline_fast_cache_insert_locked(
                function_name, nsg, mul_flags, mul_name_len, mul_hash, pipeline);
        }
        if (fast_key_valid) {
            ds4_gpu_decode_pipeline_fast_cache_insert(
                function_name, nsg,
                DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                fast_name_len, fast_hash, pipeline);
        }
        result = pipeline;
    } while (0);
    pthread_mutex_unlock(&g_pipeline_cache_mu);
    return result;
}

static id<MTLComputePipelineState> ds4_gpu_get_mul_mv_pipeline(
        const char *function_name,
        int16_t     nsg) {
    if (!function_name) return nil;
    const bool q6k_opt = ds4_gpu_env_bool("DS4_CORE_Q6K_OPT") != 0;
    uint16_t fast_name_len = 0;
    uint64_t fast_hash = 0;
    const bool fast_key_valid =
        q6k_opt &&
        g_decode_pipeline_fast_lookup_active &&
        ds4_gpu_decode_pipeline_fast_key(
            function_name, nsg,
            DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
            &fast_name_len, &fast_hash);
    if (fast_key_valid) {
        id<MTLComputePipelineState> fast_cached =
            ds4_gpu_decode_pipeline_fast_cache_lookup(
                function_name, nsg,
                DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                fast_name_len, fast_hash);
        if (fast_cached) return fast_cached;
    }

    const uint16_t mul_flags = q6k_opt ? 1u : 0u;
    uint16_t mul_name_len = 0;
    uint64_t mul_name_hash = 0;
    const bool mul_key_valid =
        ds4_gpu_pipeline_fast_name_hash(function_name, &mul_name_len, &mul_name_hash);
    const uint64_t mul_hash = mul_key_valid
        ? ds4_gpu_mul_pipeline_fast_hash_mix(mul_name_hash, nsg, mul_flags) : 0;
    if (mul_key_valid) {
        id<MTLComputePipelineState> mul_cached =
            ds4_gpu_mul_pipeline_fast_cache_lookup(
                function_name, nsg, mul_flags, mul_name_len, mul_hash);
        if (mul_cached) {
            if (fast_key_valid) {
                ds4_gpu_decode_pipeline_fast_cache_insert(
                    function_name, nsg,
                    DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                    fast_name_len, fast_hash, mul_cached);
            }
            return mul_cached;
        }
    }

    return ds4_gpu_get_mul_mv_pipeline_slow(
        function_name, nsg, q6k_opt,
        mul_flags, mul_name_len, mul_hash, mul_key_valid,
        fast_name_len, fast_hash, fast_key_valid);
}

static id<MTLComputePipelineState> ds4_gpu_new_mul_mv_tg_multiple_pipeline(
        const char *function_name,
        int16_t     nsg);

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_pad_pipeline(
        bool    has_mask,
        int32_t ncpsg);

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_pipeline(
        const char *function_name,
        bool        has_mask,
        bool        has_sinks,
        bool        has_bias,
        bool        has_scap,
        bool        has_kvpad,
        bool        bc_mask,
        bool        causal,
        bool        rbf16,
        int32_t     ns10,
        int32_t     ns20,
        int32_t     nsg,
        int32_t     nwg) {
    const bool memo_disabled =
        getenv("DS4_METAL_DISABLE_PRE_M5_FLASH_ATTN_BATCHED_MEMO") != NULL;
    if (!memo_disabled && g_flash_attn_pipeline_memo.pipeline &&
        g_flash_attn_pipeline_memo.fn != NULL &&
        strcmp(g_flash_attn_pipeline_memo.fn, function_name) == 0 &&
        g_flash_attn_pipeline_memo.m == has_mask &&
        g_flash_attn_pipeline_memo.s == has_sinks &&
        g_flash_attn_pipeline_memo.b == has_bias &&
        g_flash_attn_pipeline_memo.c == has_scap &&
        g_flash_attn_pipeline_memo.k == has_kvpad &&
        g_flash_attn_pipeline_memo.bc == bc_mask &&
        g_flash_attn_pipeline_memo.causal == causal &&
        g_flash_attn_pipeline_memo.rbf16 == rbf16 &&
        g_flash_attn_pipeline_memo.n10 == ns10 &&
        g_flash_attn_pipeline_memo.n20 == ns20 &&
        g_flash_attn_pipeline_memo.sg == nsg &&
        g_flash_attn_pipeline_memo.wg == nwg) {
        return g_flash_attn_pipeline_memo.pipeline;
    }

    NSString *key = [NSString stringWithFormat:@"%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_bcm=%d_causal=%d_rbf16=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
                     function_name,
                     has_mask ? 1 : 0,
                     has_sinks ? 1 : 0,
                     has_bias ? 1 : 0,
                     has_scap ? 1 : 0,
                     has_kvpad ? 1 : 0,
                     bc_mask ? 1 : 0,
                     causal ? 1 : 0,
                     rbf16 ? 1 : 0,
                     (int)ns10,
                     (int)ns20,
                     (int)nsg,
                     (int)nwg];
    pthread_mutex_lock(&g_pipeline_cache_mu);
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        if (!memo_disabled) {
            g_flash_attn_pipeline_memo = (typeof(g_flash_attn_pipeline_memo)){
                function_name, has_mask, has_sinks, has_bias,
                has_scap, has_kvpad, bc_mask, causal, rbf16, ns10, ns20,
                nsg, nwg, cached
            };
        }
        pthread_mutex_unlock(&g_pipeline_cache_mu);
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&has_mask  type:MTLDataTypeBool atIndex:300];
    [constants setConstantValue:&has_sinks type:MTLDataTypeBool atIndex:301];
    [constants setConstantValue:&has_bias  type:MTLDataTypeBool atIndex:302];
    [constants setConstantValue:&has_scap  type:MTLDataTypeBool atIndex:303];
    [constants setConstantValue:&has_kvpad type:MTLDataTypeBool atIndex:304];
    [constants setConstantValue:&causal    type:MTLDataTypeBool atIndex:305];
    [constants setConstantValue:&rbf16     type:MTLDataTypeBool atIndex:306];
    [constants setConstantValue:&bc_mask   type:MTLDataTypeBool atIndex:310];
    [constants setConstantValue:&ns10 type:MTLDataTypeInt atIndex:320];
    [constants setConstantValue:&ns20 type:MTLDataTypeInt atIndex:321];
    [constants setConstantValue:&nsg  type:MTLDataTypeInt atIndex:322];
    [constants setConstantValue:&nwg  type:MTLDataTypeInt atIndex:323];

    NSError *error = nil;
    NSString *name = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> fn = [g_library newFunctionWithName:name
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        pthread_mutex_unlock(&g_pipeline_cache_mu);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        pthread_mutex_unlock(&g_pipeline_cache_mu);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    if (!memo_disabled) {
        g_flash_attn_pipeline_memo = (typeof(g_flash_attn_pipeline_memo)){
            function_name, has_mask, has_sinks, has_bias,
            has_scap, has_kvpad, bc_mask, causal, rbf16, ns10, ns20,
            nsg, nwg, pipeline
        };
    }
    pthread_mutex_unlock(&g_pipeline_cache_mu);
    return pipeline;
}

static id<MTLComputePipelineState> ds4_gpu_get_flash_attn_reduce_pipeline(
        int32_t dv,
        int32_t nwg);

static int ds4_gpu_trace_allocs(void) {
    static int initialized;
    static int enabled;
    if (!initialized) {
        enabled = getenv("DS4_METAL_TRACE_ALLOCS") != NULL;
        initialized = 1;
    }
    return enabled;
}

static const char *ds4_gpu_trace_symbol(void *addr) {
    static char buf[256];
    Dl_info info;
    if (addr && dladdr(addr, &info) && info.dli_sname) {
        snprintf(buf, sizeof(buf), "%s+%ld", info.dli_sname,
                 (long)((char *)addr - (char *)info.dli_saddr));
    } else {
        snprintf(buf, sizeof(buf), "%p", addr);
    }
    return buf;
}

static double ds4_gpu_mib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0);
}

static double ds4_gpu_gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static ds4_gpu_stream_expert_timing_snapshot
ds4_gpu_stream_expert_timing_current(void) {
    return (ds4_gpu_stream_expert_timing_snapshot) {
        .selected_calls = g_stream_expert_timing_selected_calls,
        .selected_read_ms = g_stream_expert_timing_selected_read_ms,
        .selected_sync_ms = g_stream_expert_timing_selected_sync_ms,
        .selected_copy_ms = g_stream_expert_timing_selected_copy_ms,
        .selected_bind_ms = g_stream_expert_timing_selected_bind_ms,
        .split_layers = g_stream_expert_timing_split_layers,
        .split_resident_experts = g_stream_expert_timing_split_resident_experts,
        .split_missing_experts = g_stream_expert_timing_split_missing_experts,
        .split_resident_ms = g_stream_expert_timing_split_resident_ms,
        .split_missing_ms = g_stream_expert_timing_split_missing_ms,
        .split_missing_load_ms =
            g_stream_expert_timing_split_missing_load_ms,
        .split_missing_slot_ms =
            g_stream_expert_timing_split_missing_slot_ms,
        .split_missing_prune_ms =
            g_stream_expert_timing_split_missing_prune_ms,
        .split_missing_addr_ms =
            g_stream_expert_timing_split_missing_addr_ms,
        .split_missing_wait_ms =
            g_stream_expert_timing_split_missing_wait_ms,
        .load_calls = g_stream_expert_timing_load_calls,
        .load_prepare_ms = g_stream_expert_timing_load_prepare_ms,
        .load_pread_ms = g_stream_expert_timing_load_pread_ms,
        .load_install_ms = g_stream_expert_timing_load_install_ms,
        .prepare_batch_reuse_calls =
            g_stream_expert_timing_prepare_batch_reuse_calls,
        .prepare_batch_reuse_ms =
            g_stream_expert_timing_prepare_batch_reuse_ms,
        .prepare_buffer_calls =
            g_stream_expert_timing_prepare_buffer_calls,
        .prepare_buffer_ms =
            g_stream_expert_timing_prepare_buffer_ms,
        .prepare_task_experts =
            g_stream_expert_timing_prepare_task_experts,
        .prepare_task_ms =
            g_stream_expert_timing_prepare_task_ms,
        .reuse_scan_calls =
            g_stream_expert_timing_reuse_scan_calls,
        .reuse_scan_entries =
            g_stream_expert_timing_reuse_scan_entries,
        .reuse_scan_ms =
            g_stream_expert_timing_reuse_scan_ms,
        .reuse_clear_ms =
            g_stream_expert_timing_reuse_clear_ms,
        .readahead_calls =
            g_stream_expert_timing_readahead_calls,
        .readahead_bytes =
            g_stream_expert_timing_readahead_bytes,
        .readahead_ms =
            g_stream_expert_timing_readahead_ms,
        .cache_all_resident_layers =
            g_stream_expert_timing_cache_all_resident_layers,
        .cache_all_missing_layers =
            g_stream_expert_timing_cache_all_missing_layers,
        .cache_mixed_layers = g_stream_expert_timing_cache_mixed_layers,
        .cache_resident_experts =
            g_stream_expert_timing_cache_resident_experts,
        .cache_missing_experts =
            g_stream_expert_timing_cache_missing_experts,
    };
}

static uint64_t ds4_gpu_stream_expert_timing_delta_u64(
        uint64_t current,
        uint64_t previous) {
    return current >= previous ? current - previous : current;
}

static double ds4_gpu_stream_expert_timing_delta_f64(
        double current,
        double previous) {
    return current >= previous ? current - previous : current;
}

static ds4_gpu_stream_expert_timing_snapshot
ds4_gpu_stream_expert_timing_delta(
        ds4_gpu_stream_expert_timing_snapshot current,
        ds4_gpu_stream_expert_timing_snapshot previous) {
    return (ds4_gpu_stream_expert_timing_snapshot) {
        .selected_calls =
            ds4_gpu_stream_expert_timing_delta_u64(current.selected_calls,
                                                   previous.selected_calls),
        .selected_read_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.selected_read_ms,
                                                   previous.selected_read_ms),
        .selected_sync_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.selected_sync_ms,
                                                   previous.selected_sync_ms),
        .selected_copy_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.selected_copy_ms,
                                                   previous.selected_copy_ms),
        .selected_bind_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.selected_bind_ms,
                                                   previous.selected_bind_ms),
        .split_layers =
            ds4_gpu_stream_expert_timing_delta_u64(current.split_layers,
                                                   previous.split_layers),
        .split_resident_experts =
            ds4_gpu_stream_expert_timing_delta_u64(current.split_resident_experts,
                                                   previous.split_resident_experts),
        .split_missing_experts =
            ds4_gpu_stream_expert_timing_delta_u64(current.split_missing_experts,
                                                   previous.split_missing_experts),
        .split_resident_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.split_resident_ms,
                                                   previous.split_resident_ms),
        .split_missing_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.split_missing_ms,
                                                   previous.split_missing_ms),
        .split_missing_load_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.split_missing_load_ms,
                    previous.split_missing_load_ms),
        .split_missing_slot_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.split_missing_slot_ms,
                    previous.split_missing_slot_ms),
        .split_missing_prune_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.split_missing_prune_ms,
                    previous.split_missing_prune_ms),
        .split_missing_addr_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.split_missing_addr_ms,
                    previous.split_missing_addr_ms),
        .split_missing_wait_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.split_missing_wait_ms,
                    previous.split_missing_wait_ms),
        .load_calls =
            ds4_gpu_stream_expert_timing_delta_u64(current.load_calls,
                                                   previous.load_calls),
        .load_prepare_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.load_prepare_ms,
                                                   previous.load_prepare_ms),
        .load_pread_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.load_pread_ms,
                                                   previous.load_pread_ms),
        .load_install_ms =
            ds4_gpu_stream_expert_timing_delta_f64(current.load_install_ms,
                                                   previous.load_install_ms),
        .prepare_batch_reuse_calls =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.prepare_batch_reuse_calls,
                    previous.prepare_batch_reuse_calls),
        .prepare_batch_reuse_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.prepare_batch_reuse_ms,
                    previous.prepare_batch_reuse_ms),
        .prepare_buffer_calls =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.prepare_buffer_calls,
                    previous.prepare_buffer_calls),
        .prepare_buffer_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.prepare_buffer_ms,
                    previous.prepare_buffer_ms),
        .prepare_task_experts =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.prepare_task_experts,
                    previous.prepare_task_experts),
        .prepare_task_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.prepare_task_ms,
                    previous.prepare_task_ms),
        .reuse_scan_calls =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.reuse_scan_calls,
                    previous.reuse_scan_calls),
        .reuse_scan_entries =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.reuse_scan_entries,
                    previous.reuse_scan_entries),
        .reuse_scan_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.reuse_scan_ms,
                    previous.reuse_scan_ms),
        .reuse_clear_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.reuse_clear_ms,
                    previous.reuse_clear_ms),
        .readahead_calls =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.readahead_calls,
                    previous.readahead_calls),
        .readahead_bytes =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.readahead_bytes,
                    previous.readahead_bytes),
        .readahead_ms =
            ds4_gpu_stream_expert_timing_delta_f64(
                    current.readahead_ms,
                    previous.readahead_ms),
        .cache_all_resident_layers =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.cache_all_resident_layers,
                    previous.cache_all_resident_layers),
        .cache_all_missing_layers =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.cache_all_missing_layers,
                    previous.cache_all_missing_layers),
        .cache_mixed_layers =
            ds4_gpu_stream_expert_timing_delta_u64(current.cache_mixed_layers,
                                                   previous.cache_mixed_layers),
        .cache_resident_experts =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.cache_resident_experts,
                    previous.cache_resident_experts),
        .cache_missing_experts =
            ds4_gpu_stream_expert_timing_delta_u64(
                    current.cache_missing_experts,
                    previous.cache_missing_experts),
    };
}

static int ds4_gpu_stream_expert_timing_has_data(
        ds4_gpu_stream_expert_timing_snapshot s) {
    return s.selected_calls != 0 ||
           s.split_layers != 0 ||
           s.load_calls != 0 ||
           s.cache_all_resident_layers != 0 ||
           s.cache_all_missing_layers != 0 ||
           s.cache_mixed_layers != 0;
}

static void ds4_gpu_stream_expert_timing_print(
        const char *scope,
        ds4_gpu_stream_expert_timing_snapshot s) {
    if (!ds4_gpu_stream_expert_timing_has_data(s)) return;
    const double selected_calls = (double)s.selected_calls;
    const double split_layers = (double)s.split_layers;
    const double selected_read_avg =
        selected_calls != 0.0 ? s.selected_read_ms / selected_calls : 0.0;
    const double selected_sync_avg =
        selected_calls != 0.0 ? s.selected_sync_ms / selected_calls : 0.0;
    const double selected_copy_avg =
        selected_calls != 0.0 ? s.selected_copy_ms / selected_calls : 0.0;
    const double selected_bind_avg =
        selected_calls != 0.0 ? s.selected_bind_ms / selected_calls : 0.0;
    const double split_resident_avg =
        split_layers != 0.0 ? s.split_resident_ms / split_layers : 0.0;
    const double split_missing_avg =
        split_layers != 0.0 ? s.split_missing_ms / split_layers : 0.0;
    const double split_missing_load_avg =
        split_layers != 0.0 ?
            s.split_missing_load_ms / split_layers : 0.0;
    const double split_missing_slot_avg =
        split_layers != 0.0 ?
            s.split_missing_slot_ms / split_layers : 0.0;
    const double split_missing_prune_avg =
        split_layers != 0.0 ?
            s.split_missing_prune_ms / split_layers : 0.0;
    const double split_missing_addr_avg =
        split_layers != 0.0 ?
            s.split_missing_addr_ms / split_layers : 0.0;
    const double split_missing_wait_avg =
        split_layers != 0.0 ?
            s.split_missing_wait_ms / split_layers : 0.0;
    const double load_calls = (double)s.load_calls;
    const double load_prepare_avg =
        load_calls != 0.0 ? s.load_prepare_ms / load_calls : 0.0;
    const double load_pread_avg =
        load_calls != 0.0 ? s.load_pread_ms / load_calls : 0.0;
    const double load_install_avg =
        load_calls != 0.0 ? s.load_install_ms / load_calls : 0.0;
    const double prepare_batch_reuse_avg =
        s.prepare_batch_reuse_calls != 0 ?
            s.prepare_batch_reuse_ms /
                (double)s.prepare_batch_reuse_calls : 0.0;
    const double prepare_buffer_avg =
        s.prepare_buffer_calls != 0 ?
            s.prepare_buffer_ms / (double)s.prepare_buffer_calls : 0.0;
    const double prepare_task_avg =
        s.prepare_task_experts != 0 ?
            s.prepare_task_ms / (double)s.prepare_task_experts : 0.0;
    const double reuse_scan_avg =
        s.reuse_scan_calls != 0 ?
            s.reuse_scan_ms / (double)s.reuse_scan_calls : 0.0;
    const double reuse_scan_entries_avg =
        s.reuse_scan_calls != 0 ?
            (double)s.reuse_scan_entries / (double)s.reuse_scan_calls : 0.0;
    const double readahead_avg =
        s.readahead_calls != 0 ?
            s.readahead_ms / (double)s.readahead_calls : 0.0;
    const double split_resident_experts_avg =
        split_layers != 0.0 ?
            (double)s.split_resident_experts / split_layers : 0.0;
    const double split_missing_experts_avg =
        split_layers != 0.0 ?
            (double)s.split_missing_experts / split_layers : 0.0;
    const uint64_t cache_layers =
        s.cache_all_resident_layers +
        s.cache_all_missing_layers +
        s.cache_mixed_layers;
    const double cache_layer_count = (double)cache_layers;
    const double cache_resident_experts_avg =
        cache_layer_count != 0.0 ?
            (double)s.cache_resident_experts / cache_layer_count : 0.0;
    const double cache_missing_experts_avg =
        cache_layer_count != 0.0 ?
            (double)s.cache_missing_experts / cache_layer_count : 0.0;
    fprintf(stderr,
            "ds4:   streaming expert timing %s selected_calls=%llu read_avg=%.3f ms sync_avg=%.3f ms copy_avg=%.3f ms bind_avg=%.3f ms read_total=%.3f ms sync_total=%.3f ms copy_total=%.3f ms bind_total=%.3f ms split_layers=%llu resident_experts_avg=%.2f missing_experts_avg=%.2f resident_submit_avg=%.3f ms missing_bind_avg=%.3f ms resident_submit_total=%.3f ms missing_bind_total=%.3f ms missing_load_avg=%.3f ms missing_slot_avg=%.3f ms missing_prune_avg=%.3f ms missing_addr_avg=%.3f ms missing_wait_avg=%.3f ms missing_wait_total=%.3f ms load_calls=%llu load_prepare_avg=%.3f ms load_pread_avg=%.3f ms load_install_avg=%.3f ms prepare_batch_reuse_calls=%llu prepare_batch_reuse_avg=%.3f ms prepare_batch_reuse_total=%.3f ms prepare_buffer_calls=%llu prepare_buffer_avg=%.3f ms prepare_buffer_total=%.3f ms prepare_task_experts=%llu prepare_task_avg=%.3f ms prepare_task_total=%.3f ms reuse_scan_calls=%llu reuse_scan_entries_avg=%.1f reuse_scan_avg=%.3f ms reuse_scan_total=%.3f ms reuse_clear_total=%.3f ms readahead_calls=%llu readahead_avg=%.3f ms readahead_total=%.3f ms readahead_gib=%.2f cache_all_resident=%llu cache_all_missing=%llu cache_mixed=%llu cache_resident_avg=%.2f cache_missing_avg=%.2f\n",
            scope ? scope : "total",
            (unsigned long long)s.selected_calls,
            selected_read_avg,
            selected_sync_avg,
            selected_copy_avg,
            selected_bind_avg,
            s.selected_read_ms,
            s.selected_sync_ms,
            s.selected_copy_ms,
            s.selected_bind_ms,
            (unsigned long long)s.split_layers,
            split_resident_experts_avg,
            split_missing_experts_avg,
            split_resident_avg,
            split_missing_avg,
            s.split_resident_ms,
            s.split_missing_ms,
            split_missing_load_avg,
            split_missing_slot_avg,
            split_missing_prune_avg,
            split_missing_addr_avg,
            split_missing_wait_avg,
            s.split_missing_wait_ms,
            (unsigned long long)s.load_calls,
            load_prepare_avg,
            load_pread_avg,
            load_install_avg,
            (unsigned long long)s.prepare_batch_reuse_calls,
            prepare_batch_reuse_avg,
            s.prepare_batch_reuse_ms,
            (unsigned long long)s.prepare_buffer_calls,
            prepare_buffer_avg,
            s.prepare_buffer_ms,
            (unsigned long long)s.prepare_task_experts,
            prepare_task_avg,
            s.prepare_task_ms,
            (unsigned long long)s.reuse_scan_calls,
            reuse_scan_entries_avg,
            reuse_scan_avg,
            s.reuse_scan_ms,
            s.reuse_clear_ms,
            (unsigned long long)s.readahead_calls,
            readahead_avg,
            s.readahead_ms,
            ds4_gpu_gib(s.readahead_bytes),
            (unsigned long long)s.cache_all_resident_layers,
            (unsigned long long)s.cache_all_missing_layers,
            (unsigned long long)s.cache_mixed_layers,
            cache_resident_experts_avg,
            cache_missing_experts_avg);
}

static void ds4_gpu_print_task_memory_report(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const kern_return_t kr = task_info(mach_task_self(),
                                       TASK_VM_INFO,
                                       (task_info_t)&info,
                                       &count);
    if (kr != KERN_SUCCESS) return;

    fprintf(stderr,
            "ds4:   macOS task memory footprint %.2f GiB, resident %.2f GiB, virtual %.2f GiB\n",
            ds4_gpu_gib((uint64_t)info.phys_footprint),
            ds4_gpu_gib((uint64_t)info.resident_size),
            ds4_gpu_gib((uint64_t)info.virtual_size));
}

void ds4_gpu_print_memory_report(const char *label) {
    uint64_t cached_prefill_mask_bytes = 0;
    uint64_t cached_prefill_blk_bytes = 0;
    for (uint32_t i = 0; i < DS4_GPU_PREFILL_MASK_CACHE_SLOTS; i++) {
        const ds4_gpu_zero_prefix_prefill_mask_cache_entry *entry =
            &g_zero_prefix_prefill_mask_cache[i];
        if (entry->mask) cached_prefill_mask_bytes += entry->mask_bytes;
        if (entry->blk) cached_prefill_blk_bytes += entry->blk_bytes;
    }
    const uint64_t scratch =
        (uint64_t)g_flash_attn_mask_bytes +
        (uint64_t)g_flash_attn_zero_mask_bytes +
        cached_prefill_mask_bytes +
        (uint64_t)g_flash_attn_pad_bytes +
        (uint64_t)g_flash_attn_tmp_bytes +
        (uint64_t)g_flash_attn_blk_bytes +
        cached_prefill_blk_bytes +
        (uint64_t)g_flash_attn_ring_bytes +
        (uint64_t)g_flash_attn_kv_bytes +
        (uint64_t)g_flash_attn_q_bytes +
        (uint64_t)g_glm_flash_attn_mask_bytes +
        (uint64_t)g_compressor_pool_kv_bytes +
        (uint64_t)g_compressor_pool_score_bytes +
        (uint64_t)g_compressor_pool_score_cont_bytes +
        (uint64_t)g_compressor_pool_softmax_bytes +
        (uint64_t)g_compressor_pool_product_bytes +
        (uint64_t)g_compressor_store_ape_bytes +
        (uint64_t)g_compressor_store_score_bytes +
        (uint64_t)g_embed_rows_bytes +
        (uint64_t)g_router_selection_bytes +
        (uint64_t)g_router_weight_sum_bytes +
        (uint64_t)g_indexer_head_scores_bytes +
        (uint64_t)g_indexer_topk_bytes +
        (uint64_t)g_indexed_topk_bytes +
        (uint64_t)g_f16_round_scratch_bytes +
        (uint64_t)g_q8_prefill_scratch_bytes + (uint64_t)g_qwen4_conv_halo_bytes +
        (uint64_t)g_raw_store_round_bytes +
        (uint64_t)g_moe_gate_scratch_bytes +
        (uint64_t)g_moe_down_scratch_bytes +
        (uint64_t)g_moe_id_map_bytes + (uint64_t)g_moe_packed_rhs_bytes +
        (uint64_t)g_moe_q4_gate_slots_bytes +
        (uint64_t)g_moe_q4_up_slots_bytes +
        (uint64_t)g_moe_q4_down_slots_bytes;

    pthread_mutex_lock(&g_tensor_mu);
    const uint64_t tensor_live_snap = g_tensor_alloc_live_bytes;
    const uint64_t tensor_peak_snap = g_tensor_alloc_peak_bytes;
    pthread_mutex_unlock(&g_tensor_mu);

    uint64_t tracked_live = tensor_live_snap;
    if (tracked_live > UINT64_MAX - g_stream_expert_cache_bytes) {
        tracked_live = UINT64_MAX;
    } else {
        tracked_live += g_stream_expert_cache_bytes;
    }

    const bool color = ds4_log_is_tty(stderr);
    const char *green = color ? "\x1b[32m" : "";
    const char *bright_green = color ? "\x1b[1;32m" : "";
    const char *reset = color ? "\x1b[0m" : "";
    fprintf(stderr,
            "%sds4: Metal memory%s%s: runtime %.2f GiB + streaming experts %.2f GiB = %s%.2f GiB tracked live%s\n",
            green,
            label && label[0] ? " " : "",
            label && label[0] ? label : "",
            ds4_gpu_gib(tensor_live_snap),
            ds4_gpu_gib(g_stream_expert_cache_bytes),
            bright_green,
            ds4_gpu_gib(tracked_live),
            reset);
    if (color) fputs(green, stderr);
    fprintf(stderr,
            "ds4:   runtime tensors live %.2f MiB peak %.2f MiB\n",
            ds4_gpu_mib(tensor_live_snap),
            ds4_gpu_mib(tensor_peak_snap));
    ds4_gpu_print_task_memory_report();
    fprintf(stderr,
            "ds4:   mmap model wrapper creations %llu buffers %.2f GiB cumulative, %.2f GiB max (not copied)\n",
            (unsigned long long)g_model_wrap_count,
            ds4_gpu_gib(g_model_wrap_bytes),
            ds4_gpu_gib(g_model_wrap_max_bytes));
    if (g_model_buffer_cache && [g_model_buffer_cache count] != 0) {
        const uint64_t limit = ds4_gpu_exact_view_cache_limit_bytes();
        if (limit == 0) {
            fprintf(stderr,
                    "ds4:   exact model view cache %lu buffers %.2f GiB unlimited, %llu evictions (not copied)\n",
                    (unsigned long)[g_model_buffer_cache count],
                    ds4_gpu_gib(g_model_buffer_cache_bytes),
                    (unsigned long long)g_model_buffer_cache_evictions);
        } else {
            fprintf(stderr,
                    "ds4:   exact model view cache %lu buffers %.2f GiB / %.2f GiB, %llu evictions (not copied)\n",
                    (unsigned long)[g_model_buffer_cache count],
                    ds4_gpu_gib(g_model_buffer_cache_bytes),
                    ds4_gpu_gib(limit),
                    (unsigned long long)g_model_buffer_cache_evictions);
        }
    }
    if (g_stream_expert_cache_hits != 0 ||
        g_stream_expert_cache_misses != 0 ||
        g_stream_expert_cache_bytes != 0) {
        const uint64_t budget = ds4_gpu_stream_expert_cache_configured_budget();
        uint64_t target_bytes = 0;
        if (budget != 0 && g_stream_expert_cache_expert_bytes != 0) {
            target_bytes =
                budget > UINT64_MAX / g_stream_expert_cache_expert_bytes ?
                    UINT64_MAX :
                    budget * g_stream_expert_cache_expert_bytes;
        }
        const uint64_t lookups = g_stream_expert_cache_hits + g_stream_expert_cache_misses;
        const double hit_rate = lookups ?
            (double)g_stream_expert_cache_hits / (double)lookups : 0.0;
        if (g_stream_expert_cache_evict_advise_bytes != 0 ||
            g_stream_expert_cache_willneed_advise_bytes != 0 ||
            g_stream_expert_cache_pread_bytes != 0) {
            fprintf(stderr,
                    "ds4:   streaming expert cache budget=%llu experts entries=%u expert=%.2f MiB target=%.2f GiB live=%.2f GiB, hits=%llu misses=%llu hit_rate=%.3f wraps=%llu evictions=%llu buffer_allocs=%llu buffer_reuses=%llu evict_dontneed=%.2f GiB miss_willneed=%.2f GiB miss_pread=%.2f GiB pread_ms=%.3f\n",
                    (unsigned long long)budget,
                    g_stream_expert_cache_entry_count,
                    ds4_gpu_mib(g_stream_expert_cache_expert_bytes),
                    ds4_gpu_gib(target_bytes),
                    ds4_gpu_gib(g_stream_expert_cache_bytes),
                    (unsigned long long)g_stream_expert_cache_hits,
                    (unsigned long long)g_stream_expert_cache_misses,
                    hit_rate,
                    (unsigned long long)g_stream_expert_cache_wraps,
                    (unsigned long long)g_stream_expert_cache_evictions,
                    (unsigned long long)g_stream_expert_cache_buffer_allocs,
                    (unsigned long long)g_stream_expert_cache_buffer_reuses,
                    ds4_gpu_gib(g_stream_expert_cache_evict_advise_bytes),
                    ds4_gpu_gib(g_stream_expert_cache_willneed_advise_bytes),
                    ds4_gpu_gib(g_stream_expert_cache_pread_bytes),
                    g_stream_expert_cache_pread_ms);
        } else {
            fprintf(stderr,
                    "ds4:   streaming expert cache budget=%llu experts entries=%u expert=%.2f MiB target=%.2f GiB live=%.2f GiB, hits=%llu misses=%llu hit_rate=%.3f wraps=%llu evictions=%llu buffer_allocs=%llu buffer_reuses=%llu\n",
                    (unsigned long long)budget,
                    g_stream_expert_cache_entry_count,
                    ds4_gpu_mib(g_stream_expert_cache_expert_bytes),
                    ds4_gpu_gib(target_bytes),
                    ds4_gpu_gib(g_stream_expert_cache_bytes),
                    (unsigned long long)g_stream_expert_cache_hits,
                    (unsigned long long)g_stream_expert_cache_misses,
                    hit_rate,
                    (unsigned long long)g_stream_expert_cache_wraps,
                    (unsigned long long)g_stream_expert_cache_evictions,
                    (unsigned long long)g_stream_expert_cache_buffer_allocs,
                    (unsigned long long)g_stream_expert_cache_buffer_reuses);
        }
        if (g_stream_expert_cache_mlock_bytes != 0 ||
            g_stream_expert_cache_mlock_failures != 0) {
            fprintf(stderr,
                    "ds4:   streaming expert buffer mlock locked=%.2f GiB failed=%.2f GiB failures=%llu time=%.3f ms\n",
                    ds4_gpu_gib(g_stream_expert_cache_mlock_bytes),
                    ds4_gpu_gib(g_stream_expert_cache_mlock_fail_bytes),
                    (unsigned long long)g_stream_expert_cache_mlock_failures,
                    g_stream_expert_cache_mlock_ms);
        }
        if (ds4_gpu_stream_expert_timing_summary_enabled()) {
            fprintf(stderr,
                    "ds4:   streaming cache aging tokens=%llu first_layer=%u decay_token=%llu\n",
                    (unsigned long long)g_stream_expert_cache_decode_tokens,
                    g_stream_expert_cache_first_decode_layer,
                    (unsigned long long)g_stream_expert_cache_hotness_decay_token);
            const ds4_gpu_stream_expert_timing_snapshot total =
                ds4_gpu_stream_expert_timing_current();
            if (ds4_gpu_stream_expert_timing_has_data(total)) {
                const ds4_gpu_stream_expert_timing_snapshot delta =
                    ds4_gpu_stream_expert_timing_delta(
                            total,
                            g_stream_expert_timing_last_report);
                ds4_gpu_stream_expert_timing_print("total", total);
                ds4_gpu_stream_expert_timing_print("delta", delta);
                g_stream_expert_timing_last_report = total;
            }
        }
        if (getenv("DS4_METAL_STREAMING_EXPERT_LAYER_STATS") != NULL) {
            fprintf(stderr, "ds4:   streaming expert cache per-layer stats:\n");
            for (uint32_t layer = 0;
                 layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
                 layer++) {
                const uint64_t hits = g_stream_expert_cache_layer_hits[layer];
                const uint64_t misses = g_stream_expert_cache_layer_misses[layer];
                const uint64_t lookups = hits + misses;
                const uint64_t evictions =
                    g_stream_expert_cache_layer_evictions[layer];
                const uint64_t pread_bytes =
                    g_stream_expert_cache_layer_pread_bytes[layer];
                const double pread_ms =
                    g_stream_expert_cache_layer_pread_ms[layer];
                const uint32_t cached =
                    g_stream_expert_cache_layer_count[layer];
                const uint32_t layer_slots =
                    ds4_gpu_stream_expert_cache_configured_count() != 0 ?
                        DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT : 0;
                if (lookups == 0 && evictions == 0 && pread_bytes == 0 &&
                    cached == 0) {
                    continue;
                }
                const double layer_hit_rate = lookups ?
                    (double)hits / (double)lookups : 0.0;
                fprintf(stderr,
                        "ds4:     layer=%u layer_slots=%u cached=%u hits=%llu misses=%llu hit_rate=%.3f evictions=%llu miss_pread=%.2f GiB pread_ms=%.3f\n",
                        layer,
                        layer_slots,
                        cached,
                        (unsigned long long)hits,
                        (unsigned long long)misses,
                        layer_hit_rate,
                        (unsigned long long)evictions,
                        ds4_gpu_gib(pread_bytes),
                        pread_ms);
            }
            if (getenv("DS4_METAL_STREAMING_EXPERT_LAYER_STATS_DELTA") != NULL) {
                fprintf(stderr, "ds4:   streaming expert cache per-layer delta:\n");
                for (uint32_t layer = 0;
                     layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
                     layer++) {
                    const uint64_t hits =
                        g_stream_expert_cache_layer_hits[layer];
                    const uint64_t misses =
                        g_stream_expert_cache_layer_misses[layer];
                    const uint64_t evictions =
                        g_stream_expert_cache_layer_evictions[layer];
                    const uint64_t pread_bytes =
                        g_stream_expert_cache_layer_pread_bytes[layer];
                    const double pread_ms =
                        g_stream_expert_cache_layer_pread_ms[layer];
                    const uint64_t delta_hits =
                        hits - g_stream_expert_cache_layer_last_hits[layer];
                    const uint64_t delta_misses =
                        misses - g_stream_expert_cache_layer_last_misses[layer];
                    const uint64_t delta_evictions =
                        evictions -
                        g_stream_expert_cache_layer_last_evictions[layer];
                    const uint64_t delta_pread_bytes =
                        pread_bytes -
                        g_stream_expert_cache_layer_last_pread_bytes[layer];
                    const double delta_pread_ms =
                        pread_ms -
                        g_stream_expert_cache_layer_last_pread_ms[layer];
                    const uint64_t lookups = delta_hits + delta_misses;
                    if (lookups == 0 && delta_evictions == 0 &&
                        delta_pread_bytes == 0) {
                        continue;
                    }
                    const double hit_rate = lookups ?
                        (double)delta_hits / (double)lookups : 0.0;
                    fprintf(stderr,
                            "ds4:     layer=%u cached=%u hits=%llu misses=%llu hit_rate=%.3f evictions=%llu miss_pread=%.2f GiB pread_ms=%.3f\n",
                            layer,
                            g_stream_expert_cache_layer_count[layer],
                            (unsigned long long)delta_hits,
                            (unsigned long long)delta_misses,
                            hit_rate,
                            (unsigned long long)delta_evictions,
                            ds4_gpu_gib(delta_pread_bytes),
                            delta_pread_ms);
                    g_stream_expert_cache_layer_last_hits[layer] = hits;
                    g_stream_expert_cache_layer_last_misses[layer] = misses;
                    g_stream_expert_cache_layer_last_evictions[layer] =
                        evictions;
                    g_stream_expert_cache_layer_last_pread_bytes[layer] =
                        pread_bytes;
                    g_stream_expert_cache_layer_last_pread_ms[layer] =
                        pread_ms;
                }
            }
        }
    }
    fprintf(stderr,
            "ds4:   model residency requests %llu%s\n",
            (unsigned long long)g_model_residency_count,
            g_ssd_streaming_mode ? " (ssd-streaming)" :
            (getenv("DS4_METAL_NO_RESIDENCY") != NULL ? " (disabled)" : ""));
    fprintf(stderr,
            "ds4:   device %s, Metal 4 runtime %s, family %s, MTL4 queue %s, tensor API %s, Apple10 neural accelerators %s\n",
            g_metal_device_name[0] ? g_metal_device_name : "(unknown)",
            g_metal4_runtime_available ? "yes" : "no",
            g_metal4_family_supported ? "yes" : "no",
            g_metal4_queue_supported ? "yes" : "no",
            g_metal4_tensor_api_enabled ? "enabled" :
                (g_metal4_tensor_api_compile_supported ? "available" : "disabled"),
            g_metal4_apple10_neural_accelerators ? "yes" : "no");
    fprintf(stderr,
            "ds4:   accelerated Metal path %s%s\n",
            ds4_gpu_mpp_available() ? "enabled" : "disabled",
            g_quality_mode ? " by --quality" :
                (!g_metal4_tensor_api_enabled ? " (tensor API unavailable)" : ""));
    fprintf(stderr,
            "ds4:   scratch %.2f MiB (flash mask %.2f, pad %.2f, tmp %.2f, blk %.2f, ring %.2f, kv %.2f, compressor %.2f, router %.2f, indexer %.2f, moe %.2f, f16 %.2f, raw-store %.2f)\n",
            ds4_gpu_mib(scratch),
            ds4_gpu_mib((uint64_t)g_flash_attn_mask_bytes +
                        (uint64_t)g_glm_flash_attn_mask_bytes +
                        (uint64_t)g_flash_attn_zero_mask_bytes +
                        cached_prefill_mask_bytes),
            ds4_gpu_mib((uint64_t)g_flash_attn_pad_bytes),
            ds4_gpu_mib((uint64_t)g_flash_attn_tmp_bytes),
            ds4_gpu_mib((uint64_t)g_flash_attn_blk_bytes +
                        cached_prefill_blk_bytes),
            ds4_gpu_mib((uint64_t)g_flash_attn_ring_bytes),
            ds4_gpu_mib((uint64_t)g_flash_attn_kv_bytes),
            ds4_gpu_mib((uint64_t)g_compressor_pool_kv_bytes +
                          (uint64_t)g_compressor_pool_score_bytes +
                          (uint64_t)g_compressor_pool_score_cont_bytes +
                          (uint64_t)g_compressor_pool_softmax_bytes +
                          (uint64_t)g_compressor_pool_product_bytes +
                          (uint64_t)g_compressor_store_ape_bytes +
                          (uint64_t)g_compressor_store_score_bytes +
                          (uint64_t)g_embed_rows_bytes),
            ds4_gpu_mib((uint64_t)g_router_selection_bytes +
                          (uint64_t)g_router_weight_sum_bytes),
            ds4_gpu_mib((uint64_t)g_indexer_head_scores_bytes +
                          (uint64_t)g_indexer_topk_bytes +
                          (uint64_t)g_indexed_topk_bytes),
            ds4_gpu_mib((uint64_t)g_moe_gate_scratch_bytes +
                          (uint64_t)g_moe_down_scratch_bytes +
                          (uint64_t)g_moe_id_map_bytes + (uint64_t)g_moe_packed_rhs_bytes +
                          (uint64_t)g_moe_q4_gate_slots_bytes +
                          (uint64_t)g_moe_q4_up_slots_bytes +
                          (uint64_t)g_moe_q4_down_slots_bytes),
            ds4_gpu_mib((uint64_t)g_f16_round_scratch_bytes),
            ds4_gpu_mib((uint64_t)g_raw_store_round_bytes));
    if (color) fputs(reset, stderr);
}

void ds4_gpu_set_quality(bool quality) {
    g_quality_mode = quality ? 1 : 0;
}

int ds4_gpu_quality_mode(void) {
    return g_quality_mode != 0;
}

void ds4_gpu_set_q4_selected_paths_off(bool enabled) {
    g_q4_selected_paths_off = enabled ? 1 : 0;
}

void ds4_gpu_set_ssd_streaming(bool enabled) {
    g_ssd_streaming_mode = enabled ? 1 : 0;
    ds4_gpu_stream_expert_cache_clear_all(1);
    if (g_ssd_streaming_mode) {
        fprintf(stderr,
                "ds4: Metal SSD streaming mode enabled; full model residency and warmup are skipped\n");
    }
}

void ds4_gpu_set_glm_streaming_prefill_full_layer(bool enabled) {
    g_glm_streaming_prefill_full_layer_runtime = enabled ? 1 : 0;
}

void ds4_gpu_set_streaming_expert_cache_budget(uint32_t experts) {
    if (experts > DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES) {
        experts = DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES;
    }
    g_stream_expert_cache_budget_override = experts;
    ds4_gpu_stream_expert_cache_clear_all(1);
}

void ds4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes) {
    g_stream_expert_cache_expert_bytes = bytes;
}

void ds4_gpu_set_streaming_expert_cache_largest_slot(bool enabled) {
    g_stream_expert_cache_largest_slot = enabled ? 1 : 0;
}

uint64_t ds4_gpu_recommended_working_set_size(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_device) return 0;
    return (uint64_t)[g_device recommendedMaxWorkingSetSize];
}

uint64_t ds4_gpu_current_allocated_size(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_device) return 0;
    const uint64_t raw = (uint64_t)[g_device currentAllocatedSize];
    const uint64_t overlap = ds4_gpu_model_views_overlap_bytes();
    return raw > overlap ? raw - overlap : 0;
}

static uint64_t g_memory_ceiling;

void ds4_gpu_set_memory_ceiling(uint64_t bytes) {
    g_memory_ceiling = bytes;
}

uint64_t ds4_gpu_memory_ceiling(void) {
    return g_memory_ceiling;
}

uint64_t ds4_gpu_memory_limit(void) {
    const uint64_t working = ds4_gpu_recommended_working_set_size();
    return g_memory_ceiling && (!working || g_memory_ceiling < working) ? g_memory_ceiling : working;
}

uint64_t ds4_gpu_resident_limit(void) {
    const uint64_t working = ds4_gpu_recommended_working_set_size();
    const uint64_t margin = (uint64_t)2u << 30;
    const uint64_t room = working > margin ? working - margin : 0;
    return g_memory_ceiling && g_memory_ceiling < room ? g_memory_ceiling : room;
}

static uint64_t ds4_gpu_sysctl_u64(const char *name) {
    uint64_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, NULL, 0) != 0) return 0;
    return value;
}

static uint64_t ds4_gpu_system_wired_bytes(void) {
    const uint64_t page = ds4_gpu_sysctl_u64("hw.pagesize");
    if (!page) return 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    uint64_t wired = 0;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        wired = (uint64_t)vm.wire_count * page;
    }
    mach_port_deallocate(mach_task_self(), host);
    return wired;
}

uint64_t ds4_gpu_streaming_budget_compute(
        uint64_t working_set,
        uint64_t memory_ceiling,
        uint64_t physical,
        uint64_t usable,
        bool     has_mte,
        uint64_t user_wire_limit,
        uint64_t global_user_wire_limit,
        uint64_t global_no_user_wire,
        uint64_t system_wired) {
    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    (void)global_no_user_wire;
    uint64_t cap = working_set;
    if (memory_ceiling != 0 && (cap == 0 || memory_ceiling < cap)) {
        cap = memory_ceiling;
    }
    const uint64_t eff_usable = usable != 0 && (physical == 0 || usable <= physical) ? usable : physical;
    const uint64_t mte = (has_mte && physical != 0) ? physical / 32ull : 0;
    const uint64_t mte_usable = eff_usable > mte ? eff_usable - mte : 0;

    if (has_mte && mte_usable != 0) {
        const uint64_t base_reserve = system_wired != 0 ?
            (system_wired > UINT64_MAX - 4ull * gib ? UINT64_MAX : system_wired + 4ull * gib) :
            8ull * gib;
        const uint64_t mte_cap = mte_usable > base_reserve ? mte_usable - base_reserve : 0;
        if (cap == 0 || mte_cap < cap) cap = mte_cap;
    }

    const uint64_t mlock_slack = 2ull * gib;
    uint64_t wire_cap = 0;
    if (user_wire_limit != 0) {
        wire_cap = user_wire_limit > mlock_slack ? user_wire_limit - mlock_slack : 0;
    }
    if (global_user_wire_limit != 0) {
        const uint64_t room = global_user_wire_limit > system_wired ?
            global_user_wire_limit - system_wired : 0;
        const uint64_t g = room > mlock_slack ? room - mlock_slack : 0;
        if (wire_cap == 0 || g < wire_cap) wire_cap = g;
    }
    if (wire_cap != 0 && (cap == 0 || wire_cap < cap)) cap = wire_cap;
    return cap;
}

uint64_t ds4_gpu_streaming_memory_limit(void) {
    const char *env = getenv("DS4_METAL_STREAMING_MLOCK_CEILING");
    if (env && strcmp(env, "0") == 0) {
        return ds4_gpu_memory_limit();
    }
    const uint64_t working = ds4_gpu_recommended_working_set_size();
    const uint64_t physical = ds4_gpu_sysctl_u64("hw.memsize");
    const uint64_t usable = ds4_gpu_sysctl_u64("hw.memsize_usable");
    int mte_flag = 0;
    size_t mte_len = sizeof(mte_flag);
    const bool has_mte =
        sysctlbyname("hw.optional.arm.FEAT_MTE", &mte_flag, &mte_len, NULL, 0) == 0 && mte_flag == 1;
    const uint64_t user_wire = ds4_gpu_sysctl_u64("vm.user_wire_limit");
    const uint64_t global_user_wire = ds4_gpu_sysctl_u64("vm.global_user_wire_limit");
    const uint64_t global_no_user_wire = ds4_gpu_sysctl_u64("vm.global_no_user_wire_amount");
    const uint64_t system_wired = ds4_gpu_system_wired_bytes();
    return ds4_gpu_streaming_budget_compute(
            working,
            g_memory_ceiling,
            physical,
            usable,
            has_mte,
            user_wire,
            global_user_wire,
            global_no_user_wire,
            system_wired);
}

static int ds4_gpu_model_map_log_enabled(void) {
    if (!g_ssd_streaming_mode) return 1;
    const char *trace = getenv("DS4_METAL_STREAMING_MAP_TRACE");
    return trace && trace[0] && strcmp(trace, "0") != 0;
}

static id<MTLBuffer> ds4_gpu_wrap_model_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset);

static id<MTLBuffer> ds4_gpu_wrap_model_exact_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset);

static const char *ds4_gpu_source =
"#include <metal_stdlib>\n"
"#ifdef DS4_METAL_HAS_TENSOR\n"
"#include <metal_tensor>\n"
"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
"#endif\n"
"using namespace metal;\n"
"#ifdef DS4_METAL_HAS_TENSOR\n"
"using namespace mpp::tensor_ops;\n"
"#endif\n"
"\n"
"#define MAX(x, y) ((x) > (y) ? (x) : (y))\n"
"#define MIN(x, y) ((x) < (y) ? (x) : (y))\n"
"#define SWAP(x, y) { auto tmp = (x); (x) = (y); (y) = tmp; }\n"
"#define QK8_0 32\n"
"#ifndef QK_K\n"
"#define QK_K 256\n"
"#endif\n"
"#define N_SIMDWIDTH 32\n"
"#define N_R0_Q8_0 2\n"
"#define N_SG_Q8_0 4\n"
"#define FC_MUL_MV 600\n"
"#define FC_MUL_MM 700\n"
"#define FC_BIN 1300\n"
"#define FOR_UNROLL(x) _Pragma(\"clang loop unroll(full)\") for (x)\n"
"#define M_PI_F 3.14159265358979323846f\n"
"\n"
"// A producer's final store rounded to bfloat, nearest even, for the families\n"
"// whose graphs round there (DeepSeek V4.1): a producer's _rbf16\n"
"// instantiation stores through ds4_store_value<true>, the plain one stores\n"
"// the float it computed. A template flag, not a function constant: a\n"
"// function that reads a constant cannot be built unspecialised, and the\n"
"// plain pipelines are built from newFunctionWithName: alone.\n"
"static inline float ds4_round_bf16(float v) {\n"
"    uint bits = as_type<uint>(v);\n"
"    if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u);\n"
"    return as_type<float>(bits & 0xffff0000u);\n"
"}\n"
"template <bool R> static inline float ds4_store_value(float v) {\n"
"    return R ? ds4_round_bf16(v) : v;\n"
"}\n"
"template <bool R> static inline float4 ds4_store_value(float4 v) {\n"
"    return R ? float4(ds4_round_bf16(v.x), ds4_round_bf16(v.y), ds4_round_bf16(v.z), ds4_round_bf16(v.w)) : v;\n"
"}\n"
"\n"
"// Reads one byte per stride to warm model-backed pages without copying the\n"
"// model. This is outside inference and exists only to reduce first-use stalls.\n"
"kernel void kernel_touch_u8_stride(\n"
"        device const uchar    *src        [[buffer(0)]],\n"
"        device uchar          *dst        [[buffer(1)]],\n"
"        constant ulong        &stride     [[buffer(2)]],\n"
"        constant ulong        &bytes      [[buffer(3)]],\n"
"        constant ulong        &dst_offset [[buffer(4)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    ulong off = (ulong)gid * stride;\n"
"    if (off >= bytes) return;\n"
"    dst[dst_offset + (ulong)gid] = src[off];\n"
"}\n"
"\n"
"// Gate-time prefetch: one dispatch over up to 8 ranges given as GPU\n"
"// addresses (bindless views over the model), 128 B per thread, ranges\n"
"// assigned by cumulative line counts.  One launch instead of one per\n"
"// range: the fixed cost per dispatch is what a rank pays when its peer's\n"
"// partial is already there.\n"
"kernel void kernel_touch_u8_stride_table(\n"
"        constant ulong        *addr       [[buffer(0)]],\n"
"        constant uint         *lines      [[buffer(1)]],\n"
"        constant uint         &count      [[buffer(2)]],\n"
"        device uchar          *dst        [[buffer(3)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    uint line = gid;\n"
"    uint i = 0;\n"
"    while (i < count && line >= lines[i]) { line -= lines[i]; i++; }\n"
"    if (i >= count) return;\n"
"    device const uchar *src = (device const uchar *)addr[i];\n"
"    dst[gid] = src[(ulong)line * 128ul];\n"
"}\n"
"\n"
"enum ds4_sort_order {\n"
"    DS4_SORT_ORDER_ASC,\n"
"    DS4_SORT_ORDER_DESC,\n"
"};\n"
"\n"
"struct block_q8_0 {\n"
"    half d;\n"
"    int8_t qs[QK8_0];\n"
"};\n"
"\n"
"struct block_q8_K {\n"
"    float d;\n"
"    int8_t qs[QK_K];\n"
"    int16_t bsums[QK_K / 16];\n"
"};\n"
"\n"
"\n";

enum {
    DS4_SHF_CORE     = 1u << 0,
    DS4_SHF_DSV4     = 1u << 1,
    DS4_SHF_DSV41    = 1u << 2,
    DS4_SHF_GLM53    = 1u << 3,
    DS4_SHF_QWEN35   = 1u << 4,
    DS4_SHF_QWEN4    = 1u << 5,
    DS4_SHF_MUSE     = 1u << 6,
    DS4_SHF_HY4      = 1u << 7,
    DS4_SHF_ERGO     = 1u << 8,
    DS4_SHF_MISTRAL5 = 1u << 9,
    DS4_SHF_ALL      = 0x3FFu,
};

typedef struct {
    const char *env_key;
    const char *rel_path;
    uint32_t family_mask;
    uint32_t feature_mask;
} ds4_metal_source_spec;

static uint32_t g_shader_family_mask = DS4_SHF_ALL;
static uint32_t g_shader_feature_mask = DS4_SHADER_FEAT_ALL;
static char g_shader_arch_name[64] = "all";

static uint32_t ds4_shader_family_mask_for_arch(const char *arch) {
    if (!arch || !arch[0] || strcmp(arch, "all") == 0) return DS4_SHF_ALL;
    if (strcmp(arch, "deepseek4") == 0) return DS4_SHF_DSV4;
    if (strcmp(arch, "deepseek41") == 0) return DS4_SHF_DSV4 | DS4_SHF_DSV41;
    if (strcmp(arch, "glm-dsa") == 0 || strcmp(arch, "glm5-next") == 0) return DS4_SHF_GLM53;
    if (strcmp(arch, "qwen35") == 0) return DS4_SHF_QWEN35;
    if (strcmp(arch, "qwen4exp") == 0) return DS4_SHF_QWEN4;
    if (strcmp(arch, "muse-spark") == 0) return DS4_SHF_MUSE;
    if (strcmp(arch, "hy4") == 0 || strcmp(arch, "hy_v4_flash") == 0) return DS4_SHF_HY4;
    if (strcmp(arch, "ergo") == 0) return DS4_SHF_ERGO;
    if (strcmp(arch, "mistral5") == 0) return DS4_SHF_MISTRAL5;
    return DS4_SHF_ALL;
}

void ds4_gpu_set_shader_profile(const char *arch, uint32_t feature_flags) {
    const uint32_t fam = ds4_shader_family_mask_for_arch(arch);
    g_shader_family_mask = fam;
    g_shader_feature_mask = (fam == DS4_SHF_ALL) ? DS4_SHADER_FEAT_ALL : feature_flags;
    if (fam != DS4_SHF_ALL && (feature_flags & DS4_SHADER_FEAT_SPEC_PREFILL)) {
        g_shader_family_mask |= DS4_SHF_QWEN35;
    }
    const char *label = (arch && arch[0] && fam != DS4_SHF_ALL) ? arch : "all";
    snprintf(g_shader_arch_name, sizeof(g_shader_arch_name), "%s", label);
}

static void ds4_shader_effective_masks(uint32_t *family_mask_out, uint32_t *feature_mask_out) {
    if (ds4_gpu_env_bool("DS4_METAL_LOAD_ALL_SHADERS") > 0) {
        *family_mask_out = DS4_SHF_ALL;
        *feature_mask_out = DS4_SHADER_FEAT_ALL;
        return;
    }
    *family_mask_out = g_shader_family_mask;
    *feature_mask_out = g_shader_feature_mask;
}

static NSString *ds4_gpu_full_source(uint32_t family_mask, uint32_t feature_mask,
                                     uint32_t *loaded_count_out, uint32_t *total_count_out) {
    NSString *base = [NSString stringWithUTF8String:ds4_gpu_source];
    NSFileManager *fm = [NSFileManager defaultManager];
    static const ds4_metal_source_spec required_sources[] = {
        { "DS4_METAL_CORE_ROWS_ADDR_SOURCE",     "core/core_rows_addr.metal",          DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_FLASH_ATTN_SOURCE",    "core/core_flash_attn.metal",         DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_MATVEC_SOURCE",        "core/core_matvec.metal",             DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_MATMUL_SOURCE",        "core/matmul.metal",                  DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_BF16_SOURCE",          "core/core_bf16.metal",               DS4_SHF_CORE,     0 },
        { "DS4_METAL_GLM53_BF16_SOURCE",         "models/glm53/glm53_bf16.metal",      DS4_SHF_GLM53,    0 },
        { "DS4_METAL_CORE_VISION_SOURCE",        "core/core_vision.metal",             DS4_SHF_CORE,     DS4_SHADER_FEAT_VISION },
        { "DS4_METAL_CORE_VIT_SOURCE",           "core/core_vit.metal",                DS4_SHF_CORE,     0 },
        { "DS4_METAL_GLM53_VISION_SOURCE",       "models/glm53/glm53_vision.metal",    DS4_SHF_GLM53,    DS4_SHADER_FEAT_VISION },
        { "DS4_METAL_CORE_DSVISION_SOURCE",      "core/core_dsvision.metal",           DS4_SHF_CORE,     DS4_SHADER_FEAT_VISION },
        { "DS4_METAL_GLM53_KDA_SOURCE",          "models/glm53/glm53_kda.metal",       DS4_SHF_GLM53,    0 },
        { "DS4_METAL_QWEN35_SOURCE",             "models/qwen35/qwen35.metal",         DS4_SHF_QWEN35,   0 },
        { "DS4_METAL_QWEN35_FUSED_SOURCE",       "models/qwen35/qwen35_fused.metal",   DS4_SHF_QWEN35,   0 },
        { "DS4_METAL_CORE_MOE_VEC_SOURCE",       "core/core_moe_vec.metal",            DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_MOE_PAIR_SOURCE",      "core/core_moe_pair.metal",           DS4_SHF_CORE,     0 },
        { "DS4_METAL_DSV4_MOE_SOURCE",           "models/dsv4/dsv4_moe.metal",         DS4_SHF_DSV4,     0 },
        { "DS4_METAL_CORE_HC_SOURCE",            "core/core_hc.metal",                 DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_UNARY_SOURCE",         "core/core_unary.metal",              DS4_SHF_CORE,     0 },
        { "DS4_METAL_DSV4_KV_SOURCE",            "models/dsv4/dsv4_kv.metal",          DS4_SHF_DSV4,     0 },
        { "DS4_METAL_DSV41_SOURCE",              "models/dsv41/dsv41.metal",           DS4_SHF_DSV41,    0 },
        { "DS4_METAL_CORE_ROPE_SOURCE",          "core/core_rope.metal",               DS4_SHF_CORE,     0 },
        { "DS4_METAL_DSV4_ROPE_SOURCE",          "models/dsv4/dsv4_rope.metal",        DS4_SHF_DSV4,     0 },
        { "DS4_METAL_CORE_ATTENTION_SOURCE",     "core/core_attention.metal",          DS4_SHF_CORE,     0 },
        { "DS4_METAL_GLM53_ATTENTION_SOURCE",    "models/glm53/glm53_attention.metal", DS4_SHF_GLM53,    0 },
        { "DS4_METAL_DSV4_ATTENTION_SOURCE",     "models/dsv4/dsv4_attention.metal",   DS4_SHF_DSV4,     0 },
        { "DS4_METAL_DSPARK_DRAFT_SOURCE",       "core/core_dspark_draft.metal",       DS4_SHF_CORE,     DS4_SHADER_FEAT_DSPARK },
        { "DS4_METAL_CORE_ARGSORT_SOURCE",       "core/core_argsort.metal",            DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_CPY_SOURCE",           "core/core_cpy.metal",                DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_CONCAT_SOURCE",        "core/core_concat.metal",             DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_GET_ROWS_SOURCE",      "core/core_get_rows.metal",           DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_SUM_ROWS_SOURCE",      "core/core_sum_rows.metal",           DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_SOFTMAX_SOURCE",       "core/core_softmax.metal",            DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_REPEAT_SOURCE",        "core/core_repeat.metal",             DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_GLU_SOURCE",           "core/core_glu.metal",                DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_NORM_SOURCE",          "core/core_norm.metal",               DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_BIN_SOURCE",           "core/core_bin.metal",                DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_SET_ROWS_SOURCE",      "core/core_set_rows.metal",           DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_MOE_SOURCE",           "core/core_moe.metal",                DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_ROWS_SOURCE",          "core/core_rows.metal",               DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_ROUND_SOURCE",         "core/core_round.metal",              DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_MOE_MV_SOURCE",        "core/core_moe_mv.metal",             DS4_SHF_CORE,     0 },
        { "DS4_METAL_CORE_GQA_ATTENTION_SOURCE", "core/core_gqa_attention.metal",      DS4_SHF_CORE,     0 },
        { "DS4_METAL_QWEN4_SOURCE",              "models/qwen4/qwen4.metal",           DS4_SHF_QWEN4,    0 },
        { "DS4_METAL_QWEN4_VISION_SOURCE",       "models/qwen4/qwen4_vision.metal",    DS4_SHF_QWEN4,    DS4_SHADER_FEAT_VISION },
        { "DS4_METAL_CORE_DFLASH_SOURCE",        "core/core_dflash.metal",             DS4_SHF_CORE,     DS4_SHADER_FEAT_DFLASH },
        { "DS4_METAL_MUSE_SOURCE",               "models/muse/muse.metal",             DS4_SHF_MUSE,     0 },
        { "DS4_METAL_HY4_SOURCE",                "models/hy4/hy4.metal",               DS4_SHF_HY4,      0 },
        { "DS4_METAL_ERGO_SOURCE",               "models/ergo/ergo.metal",             DS4_SHF_ERGO,     0 },
        { "DS4_METAL_MISTRAL5_SOURCE",           "models/mistral5/mistral5.metal",     DS4_SHF_MISTRAL5, 0 },
    };
    const uint32_t total = (uint32_t)(sizeof(required_sources) / sizeof(required_sources[0]));
    uint32_t loaded_count = 0;

    NSMutableString *source = [NSMutableString stringWithString:base];
    for (uint32_t i = 0; i < total; i++) {
        const ds4_metal_source_spec *spec = &required_sources[i];
        const bool fam_ok = (spec->family_mask & (family_mask | DS4_SHF_CORE)) != 0;
        const bool feat_ok = !spec->feature_mask || ((feature_mask & spec->feature_mask) != 0);
        if (!fam_ok || !feat_ok) continue;

        bool failed = false;
        @autoreleasepool {
            NSString *rel = [NSString stringWithUTF8String:spec->rel_path];
            const char *override_path = getenv(spec->env_key);
            NSMutableArray<NSString *> *paths = [NSMutableArray array];
            if (override_path && override_path[0]) {
                [paths addObject:[NSString stringWithUTF8String:override_path]];
            }
            [paths addObject:rel];
            [paths addObject:[@"./" stringByAppendingString:rel]];
            [paths addObject:[@"metal/" stringByAppendingString:[rel lastPathComponent]]];

            NSString *loaded = nil;
            NSString *loaded_path = nil;
            for (NSString *path in paths) {
                if (![fm fileExistsAtPath:path]) continue;

                NSError *error = nil;
                loaded = [NSString stringWithContentsOfFile:path
                                                   encoding:NSUTF8StringEncoding
                                                      error:&error];
                if (!loaded) {
                    fprintf(stderr, "ds4: failed to read Metal source %s: %s\n",
                            [path UTF8String], [[error localizedDescription] UTF8String]);
                    failed = true;
                    break;
                }
                loaded_path = path;
                break;
            }

            if (!failed && !loaded) {
                fprintf(stderr,
                        "ds4: Metal source %s not found (set %s to override)\n",
                        spec->rel_path, spec->env_key);
                failed = true;
            }
            if (!failed) {
                [source appendFormat:@"\n// appended %@\n%@\n", loaded_path, loaded];
                loaded_count++;
            }
        }
        if (failed) return nil;
    }
    if (loaded_count_out) *loaded_count_out = loaded_count;
    if (total_count_out) *total_count_out = total;
    return source;
}

typedef struct {
    int32_t  ne00t;
    int32_t  ne00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ds4_gpu_get_rows_args;

static int ds4_gpu_encode_cpy_f32_f32_3d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride);

static int ds4_gpu_encode_cpy_f32_f32_3d_src_strided(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             cols,
        uint32_t             rows,
        uint32_t             planes,
        uint64_t             src_col_stride,
        uint64_t             src_row_stride,
        uint64_t             src_plane_stride,
        uint64_t             dst_row_stride,
        uint64_t             dst_plane_stride);

static int ds4_gpu_encode_cpy_f32_f16_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n);

static int ds4_gpu_encode_cpy_f16_f32_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n);

static int ds4_gpu_encode_fill_f32_rows(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        buf,
        NSUInteger           offset,
        uint32_t             width,
        uint32_t             rows,
        float                value);

static int ds4_gpu_encode_add_f32_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        a,
        NSUInteger           a_off,
        id<MTLBuffer>        b,
        NSUInteger           b_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             n);

typedef struct {
    int32_t  ne00;
    uint64_t nb01;
    int32_t  ne10;
    uint64_t nb11;
    int32_t  ne0;
    uint64_t nb1;
    int32_t  i00;
    int32_t  i10;
    float    alpha;
    float    limit;
} ds4_gpu_glu_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t offs;
    uint64_t o1[8];
} ds4_gpu_bin_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    slope;
    float    scale;
    float    bias;
    float    val;
    float    min;
    float    max;
} ds4_gpu_unary_args;

static ds4_gpu_bin_args ds4_gpu_make_bin_rows_args(uint32_t n, uint32_t rows, uint32_t rhs_n) {
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    const uint64_t rhs_row_bytes = (uint64_t)rhs_n * sizeof(float);
    return (ds4_gpu_bin_args) {
        .ne00 = (int32_t)n,
        .ne01 = (int32_t)rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = row_bytes,
        .nb03 = row_bytes,
        .ne10 = (int32_t)rhs_n,
        .ne11 = 1,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = rhs_row_bytes,
        .nb12 = rhs_row_bytes,
        .nb13 = rhs_row_bytes,
        .ne0 = (int32_t)n,
        .ne1 = (int32_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = row_bytes,
        .nb2 = row_bytes,
        .nb3 = row_bytes,
        .offs = 0,
        .o1 = { 0 },
    };
}

static ds4_gpu_unary_args ds4_gpu_make_unary_rows_args(
        uint32_t n,
        uint32_t rows,
        int      c4,
        float    scale,
        float    bias) {
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    const uint32_t n_kernel = c4 ? n / 4u : n;
    return (ds4_gpu_unary_args) {
        .ne00 = (int32_t)n_kernel,
        .ne01 = (int32_t)rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = row_bytes,
        .nb03 = row_bytes,
        .ne0 = (int32_t)n_kernel,
        .ne1 = (int32_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = row_bytes,
        .nb2 = row_bytes,
        .nb3 = row_bytes,
        .slope = 0.0f,
        .scale = scale,
        .bias = bias,
        .val = 0.0f,
        .min = 0.0f,
        .max = 0.0f,
    };
}

static int ds4_gpu_encode_bin_f32_rows(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_bin_args   *args,
        id<MTLBuffer>               a,
        NSUInteger                  a_off,
        id<MTLBuffer>               b,
        NSUInteger                  b_off,
        id<MTLBuffer>               out,
        NSUInteger                  out_off);

static int ds4_gpu_encode_sum_rows_f32(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             width,
        uint32_t             rows);

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  nr0;
    int16_t  r2;
    int16_t  r3;
} ds4_gpu_q8_0_matvec_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
    uint64_t dst_nb1;
    uint64_t dst_nb2;
} ds4_gpu_mul_mm_args;

typedef ds4_gpu_q8_0_matvec_args ds4_gpu_f16_matvec_args;

static ds4_gpu_q8_0_matvec_args ds4_gpu_make_q8_0_mv_args(uint64_t in_dim, uint64_t out_dim) {
    const uint64_t row_bytes = (in_dim / 32u) * 34u;
    return (ds4_gpu_q8_0_matvec_args) {
        .ne00 = (int32_t)in_dim,
        .ne01 = (int32_t)out_dim,
        .ne02 = 1,
        .nb00 = 34,
        .nb01 = row_bytes,
        .nb02 = row_bytes * out_dim,
        .nb03 = row_bytes * out_dim,
        .ne10 = (int32_t)in_dim,
        .ne11 = 1,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = in_dim * sizeof(float),
        .nb12 = in_dim * sizeof(float),
        .nb13 = in_dim * sizeof(float),
        .ne0 = (int32_t)out_dim,
        .ne1 = 1,
        .nr0 = 2,
        .r2 = 1,
        .r3 = 1,
    };
}

static ds4_gpu_f16_matvec_args ds4_gpu_make_f16_mv_args(uint64_t in_dim, uint64_t out_dim) {
    const uint64_t row_bytes = in_dim * sizeof(uint16_t);
    return (ds4_gpu_f16_matvec_args) {
        .ne00 = (int32_t)in_dim,
        .ne01 = (int32_t)out_dim,
        .ne02 = 1,
        .nb00 = sizeof(uint16_t),
        .nb01 = row_bytes,
        .nb02 = row_bytes * out_dim,
        .nb03 = row_bytes * out_dim,
        .ne10 = (int32_t)in_dim,
        .ne11 = 1,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = in_dim * sizeof(float),
        .nb12 = in_dim * sizeof(float),
        .nb13 = in_dim * sizeof(float),
        .ne0 = (int32_t)out_dim,
        .ne1 = 1,
        .nr0 = 2,
        .r2 = 1,
        .r3 = 1,
    };
}

static ds4_gpu_q8_0_matvec_args ds4_gpu_make_f32_mv_args(
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t n_vec) {
    const uint64_t row_bytes = in_dim * sizeof(float);
    return (ds4_gpu_q8_0_matvec_args) {
        .ne00 = (int32_t)in_dim,
        .ne01 = (int32_t)out_dim,
        .ne02 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = row_bytes * out_dim,
        .nb03 = row_bytes * out_dim,
        .ne10 = (int32_t)in_dim,
        .ne11 = (int32_t)n_vec,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = in_dim * sizeof(float),
        .nb12 = in_dim * n_vec * sizeof(float),
        .nb13 = in_dim * n_vec * sizeof(float),
        .ne0 = (int32_t)out_dim,
        .ne1 = (int32_t)n_vec,
        .nr0 = 2,
        .r2 = 1,
        .r3 = 1,
    };
}

typedef struct {
    const char *function_name;
    int16_t     nsg;
    int32_t     nr0;
    NSUInteger  smem;
} ds4_gpu_mv_dispatch;


static int g_q8_mv_nsg_forced;
void ds4_gpu_q8_mv_force_nsg(int nsg) {
    g_q8_mv_nsg_forced = nsg > 0 && nsg <= 8 ? nsg : 0;
}

static ds4_gpu_mv_dispatch ds4_gpu_make_q8_0_mv_dispatch(void);

static ds4_gpu_mv_dispatch ds4_gpu_make_plain_mv_dispatch(
        uint64_t in_dim,
        int      f32_weights);

static ds4_gpu_mul_mm_args ds4_gpu_make_mm_args(
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t n_tok,
        uint64_t row_bytes) {
    return (ds4_gpu_mul_mm_args) {
        .ne00 = (int32_t)in_dim,
        .ne02 = 1,
        .nb01 = row_bytes,
        .nb02 = row_bytes * out_dim,
        .nb03 = row_bytes * out_dim,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = in_dim * sizeof(float),
        .nb12 = in_dim * n_tok * sizeof(float),
        .nb13 = in_dim * n_tok * sizeof(float),
        .ne0 = (int32_t)out_dim,
        .ne1 = (int32_t)n_tok,
        .r2 = 1,
        .r3 = 1,
    };
}

static uint32_t g_verify_rows_exact;

typedef struct {
    int32_t  ne00;
    int32_t  ne00_t;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
    int32_t  nef1[3];
    int32_t  nef2[3];
    int32_t  nef3[3];
    uint64_t nbf1[3];
    uint64_t nbf2[3];
    uint64_t nbf3[3];
} ds4_gpu_rms_norm_args;

typedef struct {
    int32_t  q_n;
    int32_t  q_n4;
    int32_t  kv_n;
    int32_t  kv_n4;
    uint64_t q_row_stride;
    uint64_t kv_row_stride;
    float    eps;
    uint32_t tasks;
} ds4_gpu_qkv_rms_norm_args;

static ds4_gpu_rms_norm_args ds4_gpu_make_rms_norm_args(uint32_t n, uint32_t rows, float eps) {
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    return (ds4_gpu_rms_norm_args) {
        .ne00 = (int32_t)n,
        .ne00_t = (int32_t)(n / 4u),
        .nb1 = row_bytes,
        .nb2 = row_bytes * rows,
        .nb3 = row_bytes * rows,
        .eps = eps,
        .nef1 = { (int32_t)rows, 1, 1 },
        .nef2 = { 1, 1, 1 },
        .nef3 = { 1, 1, 1 },
        .nbf1 = { row_bytes, row_bytes, row_bytes },
        .nbf2 = { row_bytes * rows, row_bytes, row_bytes },
        .nbf3 = { row_bytes * rows, row_bytes, row_bytes },
    };
}

static NSUInteger ds4_gpu_rms_norm_threads(uint32_t n) {
    NSUInteger ne00_t = n / 4u;
    NSUInteger nth = 32u;
    while (nth < ne00_t && nth < 1024u) nth *= 2u;
    if (nth > ne00_t) nth = ne00_t;
    return nth ? nth : 1u;
}

static NSUInteger ds4_gpu_rms_norm_pipeline_threads(
        uint32_t                  n,
        id<MTLComputePipelineState> pipeline) {
    NSUInteger ne00_t = n / 4u;
    NSUInteger max_threads = pipeline ? [pipeline maxTotalThreadsPerThreadgroup] : 1024u;
    NSUInteger nth = 32u;
    while (nth < ne00_t && nth < max_threads) nth *= 2u;
    if (nth > max_threads) nth = max_threads;
    if (nth > ne00_t) nth = ne00_t;
    return nth ? nth : 1u;
}

typedef struct {
    int64_t n_embd;
    int32_t n_hc;
    int32_t sinkhorn_iters;
    int64_t n_rows;
    int64_t mix_hc;
    uint64_t nb_mix1;
    uint64_t nb_split1;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb_norm1;
    float eps;
    float norm_eps;
} ds4_gpu_hc_split_weighted_sum_norm_args;

typedef struct {
    int64_t n_embd;
    int64_t n_hc;
    int64_t n_tokens;
    uint64_t nb_block0;
    uint64_t nb_block1;
    uint64_t nb_add0;
    uint64_t nb_add1;
    uint64_t nb_res0;
    uint64_t nb_res1;
    uint64_t nb_res2;
    uint64_t nb_post0;
    uint64_t nb_post1;
    uint64_t nb_comb0;
    uint64_t nb_comb1;
    uint64_t nb_comb2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    int32_t has_add;
} ds4_gpu_hc_expand_args;

typedef struct {
    int32_t  nei0;
    int32_t  nei1;
    uint64_t nbi1;
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne0;
    int32_t  ne1;
    uint64_t nb1;
    int32_t  nr0;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_addend;
    int32_t  tp_expert_base;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
    uint32_t tp_slot_mask;
    uint32_t tp_slot_pad;
} ds4_gpu_mul_mv_id_args;

typedef struct {
    int32_t  ne02;
    int32_t  ne10;
    int32_t  ne11;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne21;
    int32_t  ne20;
    uint64_t nb21;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
} ds4_gpu_mul_mm_id_map_args;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne20;
    int32_t  ne21;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_expert_base;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
} ds4_gpu_mul_mm_id_args;

static int ds4_gpu_encode_mul_mv_id(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0);

static int ds4_gpu_encode_attn_out_low_q8_direct(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0);

static int ds4_gpu_encode_attn_out_low_mpp(
        id<MTLCommandBuffer>           cb,
        int                            core_format,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>                  src0,
        NSUInteger                     src0_off,
        id<MTLBuffer>                  src1,
        NSUInteger                     src1_off,
        id<MTLBuffer>                  dst,
        NSUInteger                     dst_off,
        bool                          *rbf16);

static ds4_gpu_mul_mm_id_map_args ds4_gpu_make_mul_mm_id_map_args(
        uint32_t src0_cols,
        uint32_t src0_experts,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens);

static ds4_gpu_mul_mm_id_args ds4_gpu_make_mul_mm_id_args(
        uint32_t src0_cols,
        uint32_t src0_rows,
        uint32_t src0_experts,
        uint64_t src0_row_bytes,
        uint64_t src0_expert_bytes,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens);
static ds4_gpu_mul_mm_id_args ds4_gpu_make_mul_mm_id_args_src1_size(
        uint32_t src0_cols,
        uint32_t src0_rows,
        uint32_t src0_experts,
        uint64_t src0_row_bytes,
        uint64_t src0_expert_bytes,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens,
        uint32_t src1_elem_size);

static int ds4_gpu_encode_mul_mm_id(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> map_pipeline,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_map_args *map_args,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off);

static int ds4_gpu_encode_mul_mm_id_map(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> map_pipeline,
        const ds4_gpu_mul_mm_id_map_args *map_args,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off);

static int ds4_gpu_encode_mul_mm_id_mapped(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off);
static int ds4_gpu_encode_mul_mm_id_mapped_tile(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes);
static int ds4_gpu_encode_mul_mm_id_addr_mapped_tile(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0_addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        ds4_gpu_stream_expert_cache_entry * const *resources,
        uint32_t                    resource_count,
        uint32_t                    resource_kind,
        id<MTLBuffer>               overflow_resource);

typedef struct {
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} ds4_gpu_flash_attn_pad_args;



typedef struct {
    int32_t  ne01;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} ds4_gpu_flash_attn_blk_args;

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2;
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
    int32_t  q_pos0;
} ds4_gpu_flash_attn_vec_args;

typedef struct {
    int32_t nrows;
} ds4_gpu_flash_attn_reduce_args;

typedef struct {
    int64_t ne00;
    int64_t ne01;
    int64_t ne02;
    int64_t ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t n_dims;
    int32_t mode;
    int32_t n_ctx_orig;
    int32_t inverse;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    bool src2;
} ds4_gpu_rope_tail_batch_args;

typedef struct {
    uint64_t row_bytes;
    uint64_t token_bytes;
    int32_t head_dim;
    int32_t n_dims;
    int32_t n_ctx_orig;
    int32_t inverse;
    uint32_t pos0;
    uint32_t pos_step;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
} ds4_gpu_rope_affine_pair_args;

static ds4_gpu_rope_affine_pair_args g_decode_attn_rope_args;
static int g_decode_attn_rope_fuse;
static int g_decode_attn_rope_fuse_used;

void ds4_gpu_set_decode_attn_rope_fuse(
        uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig,
        bool inverse, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow) {
    const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
    g_decode_attn_rope_args = (ds4_gpu_rope_affine_pair_args) {
        .row_bytes = row_bytes,
        .token_bytes = row_bytes,
        .head_dim = (int32_t)head_dim,
        .n_dims = (int32_t)n_rot,
        .n_ctx_orig = (int32_t)n_ctx_orig,
        .inverse = inverse ? 1 : 0,
        .pos0 = pos0,
        .pos_step = 1,
        .freq_base = freq_base,
        .freq_scale = freq_scale,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
    };
    g_decode_attn_rope_fuse = 1;
    g_decode_attn_rope_fuse_used = 0;
}

int ds4_gpu_decode_attn_rope_fuse_used(void) {
    return g_decode_attn_rope_fuse_used;
}


_Static_assert(sizeof(ds4_gpu_rope_affine_pair_args) == 64,
               "Metal affine RoPE argument ABI changed");

static ds4_gpu_rope_tail_batch_args ds4_gpu_make_rope_tail_args(
        uint32_t n_tok,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        bool     inverse,
        float    freq_base,
        float    freq_scale,
        float    ext_factor,
        float    attn_factor,
        float    beta_fast,
        float    beta_slow) {
    const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
    const uint64_t tok_bytes = (uint64_t)n_head * row_bytes;
    return (ds4_gpu_rope_tail_batch_args) {
        .ne00 = head_dim,
        .ne01 = n_head,
        .ne02 = n_tok,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = tok_bytes,
        .nb03 = (uint64_t)n_tok * tok_bytes,
        .nb0 = sizeof(float),
        .nb1 = row_bytes,
        .nb2 = tok_bytes,
        .nb3 = (uint64_t)n_tok * tok_bytes,
        .n_dims = (int32_t)n_rot,
        .mode = 0,
        .n_ctx_orig = (int32_t)n_ctx_orig,
        .inverse = inverse ? 1 : 0,
        .freq_base = freq_base,
        .freq_scale = freq_scale,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .src2 = false,
    };
}


typedef struct {
    int32_t head_dim;
    int32_t n_rot;
    int32_t raw_row;
} ds4_gpu_core_kv_fp8_store_args;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    uint64_t nb00;
    uint64_t nb01;
    int64_t  ne0;
    int64_t  ne1;
    uint64_t nb0;
    uint64_t nb1;
} ds4_gpu_core_topk_mask_args;

typedef struct {
    uint32_t has_bias;
    uint32_t hash_mode;
    uint32_t use_token_buffer;
    uint32_t token;
    uint32_t hash_rows;
} ds4_gpu_core_router_select_one_args;

#include "core/ds4_core_norm_pipelines.m"
#include "core/ds4_core_rope_pipelines.m"
#include "models/dsv4/ds4_metal_dsv4_pipelines.m"

#include "core/ds4_core_moe_pair_pipelines.m"
#include "models/glm53/ds4_metal_glm53_pipelines.m"

#include "core/ds4_core_moe_pipelines.m"

#include "core/ds4_core_attention_pipelines.m"

#include "core/ds4_core_hc_pipelines.m"

#include "core/ds4_core_elementwise_pipelines.m"

int ds4_gpu_init(void) {
    if (g_initialized) return 1;

    @autoreleasepool {
        ds4_gpu_pipeline_fast_caches_reset();
        ds4_gpu_decode_pipeline_fast_cache_reset();
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            fprintf(stderr, "ds4: Metal device not available\n");
            return 0;
        }
        ds4_gpu_timeline_probe(g_device);
        ds4_gpu_print_device_summary();
        ds4_gpu_detect_metal4_features();

        g_queue = [g_device newCommandQueueWithMaxCommandBufferCount:256];
        if (!g_queue) {
            fprintf(stderr, "ds4: failed to create Metal command queue\n");
            g_device = nil;
            return 0;
        }
        ds4_gpu_configure_queue_priority(g_queue, 1);
        g_model_buffer_cache = [NSMutableDictionary dictionary];
        g_model_buffer_cache_bytes = 0;
        g_model_buffer_cache_evictions = 0;
        g_model_buffer_cache_over_limit = 0;
        g_q4_expert_table_cache = [NSMutableDictionary dictionary];
        g_q4_expert_layer_residency_cache = [NSMutableDictionary dictionary];
        g_pipeline_cache = [NSMutableDictionary dictionary];
        g_core_completion_cache = [NSCache new];
        g_core_completion_cache.countLimit = 256u;
        g_transient_buffers = [NSMutableArray array];
        g_pending_cbs = [NSMutableArray array];
        if (!g_model_buffer_cache || !g_q4_expert_table_cache ||
            !g_q4_expert_layer_residency_cache ||
            !g_pipeline_cache || !g_core_completion_cache ||
            !g_transient_buffers || !g_pending_cbs) {
            fprintf(stderr, "ds4: Metal bookkeeping allocation failed\n");
            g_pending_cbs = nil;
            g_transient_buffers = nil;
            g_core_completion_cache = nil;
            g_pipeline_cache = nil;
            g_q4_expert_layer_residency_cache = nil;
            g_q4_expert_table_cache = nil;
            g_model_buffer_cache = nil;
            g_queue = nil;
            g_device = nil;
            return 0;
        }

        uint32_t shader_family_mask = DS4_SHF_ALL;
        uint32_t shader_feature_mask = DS4_SHADER_FEAT_ALL;
        ds4_shader_effective_masks(&shader_family_mask, &shader_feature_mask);
        uint32_t shader_loaded = 0, shader_total = 0;
        NSError *error = nil;
        id<MTLLibrary> library = nil;
        @autoreleasepool {
            NSString *source = ds4_gpu_full_source(shader_family_mask, shader_feature_mask,
                                                   &shader_loaded, &shader_total);
            if (!source) {
                g_queue = nil;
                g_device = nil;
                return 0;
            }
            MTLCompileOptions *options = [MTLCompileOptions new];
            NSMutableDictionary *macros = [NSMutableDictionary new];
            if (g_metal4_tensor_api_enabled) {
                macros[@"DS4_METAL_HAS_TENSOR"] = @"1";
                fprintf(stderr, "ds4: Metal 4 tensor API enabled for Tensor kernels\n");
            }

            const int drift_hc_stable        = ds4_gpu_env_bool("DS4_METAL_HC_STABLE")          != 0;
            const int drift_norm_unify       = ds4_gpu_env_bool("DS4_METAL_NORM_RSQRT_DISABLE") != 0;
            const int drift_kv_raw_f32       = ds4_gpu_env_bool("DS4_METAL_KV_RAW_F32")         >  0;
            const int drift_rope_exp2_log2   = ds4_gpu_env_bool("DS4_METAL_ROPE_EXP2_LOG2")     >  0;
            const int drift_math_safe        = ds4_gpu_env_bool("DS4_METAL_MATH_SAFE")          >  0;
            const int disable_f32_unroll     = ds4_gpu_env_bool("DS4_METAL_DISABLE_F32_ROW_DOT_UNROLL") > 0;
            const int disable_hc_preload     = ds4_gpu_env_bool("DS4_METAL_DISABLE_HC_PRELOAD") > 0;
            const int disable_q8_tok_vec     = ds4_gpu_env_bool("DS4_METAL_DISABLE_Q8_TOK_VEC") > 0;

            if (drift_math_safe) {
                if (@available(macOS 15.0, *)) {
                    options.mathMode = MTLMathModeSafe;
                    fprintf(stderr, "ds4: Metal shader library math mode = safe (strict IEEE-754) by DS4_METAL_MATH_SAFE\n");
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    options.fastMathEnabled = NO;
#pragma clang diagnostic pop
                    fprintf(stderr, "ds4: Metal shader library fast-math disabled by DS4_METAL_MATH_SAFE (pre-macOS 15)\n");
                }
            }

            if (drift_hc_stable)      macros[@"DS4_METAL_HC_STABLE"]          = @"1";
            if (drift_norm_unify)     macros[@"DS4_METAL_NORM_RSQRT_DISABLE"] = @"1";
            if (drift_kv_raw_f32)     macros[@"DS4_METAL_KV_RAW_F32"]         = @"1";
            if (drift_rope_exp2_log2) macros[@"DS4_METAL_ROPE_EXP2_LOG2"]     = @"1";
            if (disable_f32_unroll)   macros[@"DS4_METAL_DISABLE_F32_ROW_DOT_UNROLL"] = @"1";
            if (disable_hc_preload)   macros[@"DS4_METAL_DISABLE_HC_PRELOAD"] = @"1";
            if (disable_q8_tok_vec)   macros[@"DS4_METAL_DISABLE_Q8_TOK_VEC"] = @"1";
            fprintf(stderr,
                    "ds4: drift-patch flags hc_stable=%s norm_unify=%s kv_raw_f32=%s rope_exp2_log2=%s math_safe=%s tensor_matmul=%s\n",
                    drift_hc_stable      ? "on"  : "off",
                    drift_norm_unify     ? "on"  : "off",
                    drift_kv_raw_f32     ? "on"  : "off",
                    drift_rope_exp2_log2 ? "on"  : "off",
                    drift_math_safe      ? "on"  : "off",
                    g_metal4_tensor_api_enabled ? "on" : "off");
            options.preprocessorMacros = macros;
            const double compile_t0 = ds4_gpu_now_ms();
            library = [g_device newLibraryWithSource:source options:options error:&error];
            const double compile_ms = ds4_gpu_now_ms() - compile_t0;
            if (!library) {
                fprintf(stderr, "ds4: Metal shader compilation failed: %s\n",
                        [[error localizedDescription] UTF8String]);
                g_queue = nil;
                g_device = nil;
                return 0;
            }
            fprintf(stderr, "ds4: Metal shader library arch=%s features=0x%x sources=%u/%u compile=%.1fms\n",
                    (shader_family_mask == DS4_SHF_ALL) ? "all" : g_shader_arch_name,
                    shader_feature_mask, shader_loaded, shader_total, compile_ms);
        }
        g_library = library;

        if (!ds4_core_elementwise_pipelines_init(library)) return 0;

        if ((shader_family_mask & DS4_SHF_DSV4) && !ds4_metal_dsv4_pipelines_init(library)) return 0;

        if (!ds4_core_attention_pipelines_init(library)) return 0;

        if (!ds4_core_moe_pipelines_init(library)) return 0;

        if (!ds4_core_norm_init(library)) return 0;

        if (!ds4_core_rope_init(library)) return 0;

        if (!ds4_core_hc_pipelines_init(library)) return 0;

        if (!ds4_core_moe_pair_pipelines_init(library)) return 0;
        if ((shader_family_mask & DS4_SHF_GLM53) && !ds4_metal_glm53_pipelines_init(library)) return 0;

        g_initialized = 1;
    }
    malloc_zone_pressure_relief(NULL, 0);

    return 1;
}

void ds4_gpu_test_set_flags(uint32_t flags) {
    g_test_flags = flags;
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    if (!g_initialized && !ds4_gpu_init()) return NULL;
    if (bytes == 0 || bytes > (uint64_t)NSUIntegerMax) return NULL;

    @autoreleasepool {
        DS4MetalTensor *tensor = [DS4MetalTensor new];
        tensor.buffer = [g_device newBufferWithLength:(NSUInteger)bytes
                                              options:MTLResourceStorageModeShared];
        if (!tensor.buffer) {
            return NULL;
        }
        tensor.offset = 0;
        tensor.bytes = bytes;
        tensor.owner = 1;
        ds4_gpu_session_residency_add(tensor.buffer, bytes);
        uint64_t live_snap = 0;
        uint64_t peak_snap = 0;
        pthread_mutex_lock(&g_tensor_mu);
        const int tracked = ds4_gpu_tensor_track_alloc_locked(
                (__bridge const void *)tensor,
                bytes,
                &live_snap,
                &peak_snap);
        pthread_mutex_unlock(&g_tensor_mu);
        if (!tracked) {
            fprintf(stderr, "ds4: failed to track Metal tensor allocation\n");
            tensor.buffer = nil;
            return NULL;
        }
        if (ds4_gpu_trace_allocs()) {
            fprintf(stderr,
                    "ds4: Metal tensor alloc %p %.3f MiB live %.3f MiB peak %.3f MiB from %s\n",
                    (void *)(__bridge const void *)tensor,
                    (double)bytes / (1024.0 * 1024.0),
                    (double)live_snap / (1024.0 * 1024.0),
                    (double)peak_snap / (1024.0 * 1024.0),
                    ds4_gpu_trace_symbol(__builtin_return_address(0)));
        }
        return (__bridge_retained ds4_gpu_tensor *)tensor;
    }
}

ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes) {
    return ds4_gpu_tensor_alloc(bytes);
}

int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes) {
    (void)kv_cache_bytes;
    (void)context_bytes;
    return 0;
}

ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base) return NULL;
    const DS4MetalTensor *base_obj = ds4_gpu_tensor_const_obj(base);
    if (offset > base_obj->_bytes || bytes > base_obj->_bytes - offset) return NULL;
    if (base_obj->_offset > UINT64_MAX - offset) return NULL;
    const uint64_t absolute_offset = base_obj->_offset + offset;
    if (absolute_offset > (uint64_t)NSUIntegerMax) return NULL;

    DS4MetalTensor *view = nil;
    int tracked = 0;
    pthread_mutex_lock(&g_tensor_mu);
    if (g_tensor_view_freelist_count > 0) {
        view = g_tensor_view_freelist[--g_tensor_view_freelist_count];
        g_tensor_view_freelist[g_tensor_view_freelist_count] = nil;
        tracked = ds4_gpu_tensor_track_view_locked((__bridge const void *)view);
    }
    pthread_mutex_unlock(&g_tensor_mu);

    if (!view) {
        view = [DS4MetalTensor new];
        if (!view) return NULL;
        pthread_mutex_lock(&g_tensor_mu);
        tracked = ds4_gpu_tensor_track_view_locked((__bridge const void *)view);
        pthread_mutex_unlock(&g_tensor_mu);
    }
    if (!tracked) {
        fprintf(stderr, "ds4: failed to track Metal tensor view\n");
        return NULL;
    }
    view->_buffer = base_obj->_buffer;
    view->_offset = absolute_offset;
    view->_bytes = bytes;
    view->_owner = 0;
    view->_stream_bf16 = base_obj->_stream_bf16;
    return (__bridge_retained ds4_gpu_tensor *)view;
}

void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor) {
    if (!tensor) return;
    uint8_t owner = 0;
    uint64_t bytes = 0;
    uint64_t live_snap = 0;
    uint64_t peak_snap = 0;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> released_buf = nil;
    __attribute__((objc_precise_lifetime)) DS4MetalTensor *released_obj = nil;

    pthread_mutex_lock(&g_tensor_mu);
    if (!ds4_gpu_tensor_live_remove_locked(tensor)) {
        pthread_mutex_unlock(&g_tensor_mu);
        fprintf(stderr,
                "ds4: Metal tensor free ignored for unknown handle %p\n",
                (void *)tensor);
        return;
    }
    DS4MetalTensor *obj = (__bridge_transfer DS4MetalTensor *)tensor;
    owner = obj->_owner;
    bytes = obj->_bytes;
    if (owner) {
        if (bytes <= g_tensor_alloc_live_bytes) {
            g_tensor_alloc_live_bytes -= bytes;
        } else {
            g_tensor_alloc_live_bytes = 0;
        }
        released_obj = obj;
        obj = nil;
    } else {
        released_buf = obj->_buffer;
        obj->_buffer = nil;
        obj->_offset = 0;
        obj->_bytes = 0;
        obj->_owner = 0;
        obj->_stream_bf16 = 0;
        if (g_tensor_view_freelist_count < DS4_METAL_TENSOR_VIEW_POOL_CAP) {
            g_tensor_view_freelist[g_tensor_view_freelist_count++] = obj;
        } else {
            released_obj = obj;
        }
        obj = nil;
    }
    live_snap = g_tensor_alloc_live_bytes;
    peak_snap = g_tensor_alloc_peak_bytes;
    pthread_mutex_unlock(&g_tensor_mu);

    if (owner) {
        @autoreleasepool {
            ds4_gpu_m4_res_remove(released_obj->_buffer);
            ds4_gpu_session_residency_remove(released_obj->_buffer, bytes);
            if (ds4_gpu_trace_allocs()) {
                fprintf(stderr,
                        "ds4: Metal tensor free %p owner %.3f MiB live %.3f MiB peak %.3f MiB from %s\n",
                        (void *)tensor,
                        (double)bytes / (1024.0 * 1024.0),
                        (double)live_snap / (1024.0 * 1024.0),
                        (double)peak_snap / (1024.0 * 1024.0),
                        ds4_gpu_trace_symbol(__builtin_return_address(0)));
            }
            released_obj->_buffer = nil;
            released_obj->_offset = 0;
            released_obj->_bytes = 0;
            released_obj->_owner = 0;
            released_obj->_stream_bf16 = 0;
            released_obj = nil;
        }
    } else {
        if (ds4_gpu_trace_allocs()) {
            fprintf(stderr,
                    "ds4: Metal tensor free %p view %.3f MiB live %.3f MiB peak %.3f MiB from %s\n",
                    (void *)tensor,
                    (double)bytes / (1024.0 * 1024.0),
                    (double)live_snap / (1024.0 * 1024.0),
                    (double)peak_snap / (1024.0 * 1024.0),
                    ds4_gpu_trace_symbol(__builtin_return_address(0)));
        }
        (void)released_buf;
        (void)released_obj;
        released_buf = nil;
        released_obj = nil;
    }
}

void ds4_gpu_tensor_set_stream_bf16(ds4_gpu_tensor *tensor, int on) {
    if (tensor) ds4_gpu_tensor_obj(tensor)->_stream_bf16 = on ? 1 : 0;
}

int ds4_gpu_tensor_is_stream_bf16(const ds4_gpu_tensor *tensor) {
    return tensor && ds4_gpu_tensor_const_obj(tensor)->_stream_bf16 ? 1 : 0;
}

uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor) {
    if (!tensor) return 0;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    return obj->_bytes;
}

static uint8_t *ds4_gpu_buffer_host_bytes(id<MTLBuffer> buffer) {
    @autoreleasepool {
        return (uint8_t *)[buffer contents];
    }
}

static uint8_t *ds4_gpu_tensor_host_bytes(const DS4MetalTensor *obj) {
    @autoreleasepool {
        return (uint8_t *)[obj->_buffer contents] + obj->_offset;
    }
}

void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor) {
    if (!tensor || ds4_gpu_held_refuses("a host pointer into a tensor")) return NULL;
    return ds4_gpu_tensor_host_bytes(ds4_gpu_tensor_obj(tensor));
}

int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count) {
    if (!tensor || count > ds4_gpu_tensor_bytes(tensor) / sizeof(float)) return 0;
    float *p = ds4_gpu_tensor_contents(tensor);
    if (!p && count != 0) return 0;
    for (uint64_t i = 0; i < count; i++) p[i] = value;
    return 1;
}

int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || (!data && bytes != 0) || ds4_gpu_held_refuses("a host write")) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    if (g_batch_nowait_outstanding && !ds4_gpu_wait_pending_command_buffers("nowait write")) return 0;
    DS4MetalTensor *obj = ds4_gpu_tensor_obj(tensor);
    if (offset > obj->_bytes || bytes > obj->_bytes - offset) return 0;
    if (bytes != 0) {
        memcpy(ds4_gpu_tensor_host_bytes(obj) + offset, data, (size_t)bytes);
    }
    return 1;
}

int ds4_gpu_tensor_write_unwaited(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || (!data && bytes != 0) || ds4_gpu_held_refuses("a host write")) return 0;
    DS4MetalTensor *obj = ds4_gpu_tensor_obj(tensor);
    if (offset > obj->_bytes || bytes > obj->_bytes - offset) return 0;
    if (bytes != 0) {
        memcpy(ds4_gpu_tensor_host_bytes(obj) + offset, data, (size_t)bytes);
    }
    return 1;
}

int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes) {
    if (!tensor || (!data && bytes != 0) || ds4_gpu_held_refuses("a host read")) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    if (g_batch_nowait_outstanding && !ds4_gpu_wait_pending_command_buffers("nowait read")) return 0;
    const DS4MetalTensor *obj = ds4_gpu_tensor_const_obj(tensor);
    if (offset > obj->_bytes || bytes > obj->_bytes - offset) return 0;
    if (bytes != 0) {
        memcpy(data, ds4_gpu_tensor_host_bytes(obj) + offset, (size_t)bytes);
    }
    return 1;
}

static void ds4_gpu_copy_stats_note(uint64_t bytes) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_METAL_COPY_STATS") != NULL;
    if (!on) return;
    enum { SIZES = 32 };
    static uint64_t size[SIZES], count[SIZES], other, total;
    unsigned i = 0;
    while (i < SIZES && count[i] && size[i] != bytes) i++;
    if (i < SIZES) { size[i] = bytes; count[i]++; } else other++;
    if (++total % 8192u) return;
    fprintf(stderr, "ds4: copies %llu (the last 8192 by size:", (unsigned long long)total);
    for (unsigned k = 0; k < SIZES && count[k]; k++)
        fprintf(stderr, " %llu B x %llu", (unsigned long long)size[k], (unsigned long long)count[k]);
    fprintf(stderr, "%s)\n", other ? " and others" : "");
    memset(size, 0, sizeof(size));
    memset(count, 0, sizeof(count));
    other = 0;
}

int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                          const ds4_gpu_tensor *src, uint64_t src_offset,
                          uint64_t bytes) {
    if (!dst || !src) return 0;
    ds4_gpu_copy_stats_note(bytes);
    if (!g_initialized && !ds4_gpu_init()) return 0;
    DS4MetalTensor *d = ds4_gpu_tensor_obj(dst);
    const DS4MetalTensor *s = ds4_gpu_tensor_const_obj(src);
    if (dst_offset > d->_bytes || bytes > d->_bytes - dst_offset) return 0;
    if (src_offset > s->_bytes || bytes > s->_bytes - src_offset) return 0;
    if (bytes == 0) return 1;
    if (!g_batch_cb) return 0;

    static int compute_copy_on = -1;
    if (compute_copy_on < 0) compute_copy_on = getenv("DS4_METAL_DISABLE_COMPUTE_COPY") == NULL ? 1 : 0;
    const uint64_t dst_abs = (uint64_t)d->_offset + dst_offset;
    const uint64_t src_abs = (uint64_t)s->_offset + src_offset;
    const bool non_overlap = (d->_buffer != s->_buffer) ||
                             (dst_abs + bytes <= src_abs) || (src_abs + bytes <= dst_abs);
    BOOL enc_open = g_batch_enc != nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) enc_open = YES;
    }
#endif
    if (compute_copy_on && enc_open && !g_batch_encoder_concurrent && !g_tape_rec &&
        non_overlap && bytes <= 256u * 1024u && ((dst_abs | src_abs | bytes) & 3u) == 0u) {
        const bool vec4 = ((dst_abs | src_abs | bytes) & 15u) == 0u;
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline(
            vec4 ? "kernel_core_copy_u4" : "kernel_core_copy_u32");
        if (pipe) {
            @autoreleasepool {
                const uint32_t n = (uint32_t)(vec4 ? (bytes >> 4) : (bytes >> 2));
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
                if (!enc) return 0;
                [enc setComputePipelineState:pipe];
                [enc setBytes:&n length:sizeof(n) atIndex:0];
                [enc setBuffer:s->_buffer offset:(NSUInteger)src_abs atIndex:1];
                [enc setBuffer:d->_buffer offset:(NSUInteger)dst_abs atIndex:2];
                const NSUInteger tg = 256u;
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + tg - 1u) / tg, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                ds4_gpu_end_compute_encoder(g_batch_cb, enc);
            }
            return 1;
        }
    }

    @autoreleasepool {
        ds4_gpu_close_batch_encoder();
        g_batch_has_work = YES;
        id<MTLBlitCommandEncoder> blit = ds4_gpu_blit_encoder(g_batch_cb, "tensor_copy", 1u);
        if (!blit) return 0;
        [blit copyFromBuffer:s->_buffer
                sourceOffset:(NSUInteger)(s->_offset + src_offset)
                    toBuffer:d->_buffer
           destinationOffset:(NSUInteger)(d->_offset + dst_offset)
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }
    return 1;
}

static int ds4_gpu_zero_or_copy_tensor_ordered(ds4_gpu_tensor *dst,
                                               const ds4_gpu_tensor *src,
                                               uint64_t bytes,
                                               const char *label) {
    if (!dst) return 0;
    if (bytes == 0) return 1;
    id<MTLBuffer> dbuf = ds4_gpu_tensor_buffer(dst);
    const NSUInteger doff = ds4_gpu_tensor_offset(dst);
    if (!dbuf || bytes > ds4_gpu_tensor_bytes(dst)) return 0;
    id<MTLBuffer> sbuf = nil;
    NSUInteger soff = 0;
    if (src) {
        sbuf = ds4_gpu_tensor_buffer(src);
        soff = ds4_gpu_tensor_offset(src);
        if (!sbuf || bytes > ds4_gpu_tensor_bytes(src)) return 0;
    }
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    if (!owned) {
        ds4_gpu_close_batch_encoder();
        g_batch_has_work = YES;
    }
    id<MTLBlitCommandEncoder> blit = ds4_gpu_blit_encoder(cb, label, 1u);
    if (!blit) return 0;
    if (sbuf) {
        [blit copyFromBuffer:sbuf
                sourceOffset:soff
                    toBuffer:dbuf
           destinationOffset:doff
                        size:(NSUInteger)bytes];
    } else {
        [blit fillBuffer:dbuf range:NSMakeRange(doff, (NSUInteger)bytes) value:0];
    }
    [blit endEncoding];
    return ds4_gpu_finish_command_buffer(cb, owned, label);
}

static double g_last_commit_ms;
static uint32_t g_seg_n;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
static void ds4_gpu_m4_detach_ext_res(id rs) {
    if (!rs) return;
    if (@available(macOS 26.0, *)) {
        BOOL changed = NO;
        if (g_m4_attached_model_res == rs) {
            if (g_m4_queue) [g_m4_queue removeResidencySet:(id<MTLResidencySet>)rs];
            g_m4_attached_model_res = nil;
            changed = YES;
        }
        if (g_m4_attached_session_res == rs) {
            if (g_m4_queue) [g_m4_queue removeResidencySet:(id<MTLResidencySet>)rs];
            g_m4_attached_session_res = nil;
            changed = YES;
        }
        if (changed) {
            ds4_gpu_m4_mark_ext_res_dirty();
            pthread_mutex_lock(&g_m4_res_set_mu);
            memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
            g_m4_res_count = 0;
            g_m4_res_tombstones = 0;
            pthread_mutex_unlock(&g_m4_res_set_mu);
        }
    }
}

static void ds4_gpu_m4_sync_ext_res(void) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_queue) return;
        const int sess_dirty = __atomic_load_n(&g_session_residency_dirty, __ATOMIC_ACQUIRE);
        if (!sess_dirty && !__atomic_load_n(&g_m4_ext_res_dirty, __ATOMIC_ACQUIRE)) return;
        ds4_gpu_session_residency_commit();
        __atomic_exchange_n(&g_m4_ext_res_dirty, 0, __ATOMIC_ACQ_REL);
        const BOOL allow = !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) &&
                           getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") == NULL;
        const BOOL has_m3_rm = g_queue && [g_queue respondsToSelector:@selector(removeResidencySet:)];
        pthread_mutex_lock(&g_model_residency_mu);
        id want_model = (allow && g_model_residency_set) ? g_model_residency_set : nil;
        if (g_m4_attached_model_res != want_model) {
            if (g_m4_attached_model_res) {
                [g_m4_queue removeResidencySet:(id<MTLResidencySet>)g_m4_attached_model_res];
                pthread_mutex_lock(&g_m4_res_set_mu);
                memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
                g_m4_res_count = 0;
                g_m4_res_tombstones = 0;
                pthread_mutex_unlock(&g_m4_res_set_mu);
            }
            if (want_model) {
                if (has_m3_rm && g_model_residency_added_to_queue) {
                    [g_queue removeResidencySet:(id<MTLResidencySet>)want_model];
                    g_model_residency_added_to_queue = 0;
                }
                [g_m4_queue addResidencySet:(id<MTLResidencySet>)want_model];
            }
            g_m4_attached_model_res = want_model;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
        pthread_mutex_lock(&g_session_residency_mu);
        id want_session = (allow && g_session_residency_set && g_session_residency_bytes > 0u)
            ? g_session_residency_set : nil;
        if (g_m4_attached_session_res != want_session) {
            if (g_m4_attached_session_res) {
                [g_m4_queue removeResidencySet:(id<MTLResidencySet>)g_m4_attached_session_res];
                pthread_mutex_lock(&g_m4_res_set_mu);
                memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
                g_m4_res_count = 0;
                g_m4_res_tombstones = 0;
                pthread_mutex_unlock(&g_m4_res_set_mu);
            }
            if (want_session) {
                if (has_m3_rm && g_session_residency_added_to_queue) {
                    [g_queue removeResidencySet:(id<MTLResidencySet>)want_session];
                    g_session_residency_added_to_queue = 0;
                }
                [g_m4_queue addResidencySet:(id<MTLResidencySet>)want_session];
            }
            g_m4_attached_session_res = want_session;
        }
        pthread_mutex_unlock(&g_session_residency_mu);
    }
}

static void ds4_gpu_m4_res_commit_if_dirty(void) {
    if (@available(macOS 26.0, *)) {
        if (!__atomic_load_n(&g_m4_res_dirty, __ATOMIC_ACQUIRE)) return;
        pthread_mutex_lock(&g_m4_res_set_mu);
        if (g_m4_res_set && __atomic_load_n(&g_m4_res_dirty, __ATOMIC_ACQUIRE)) {
            [g_m4_res_set commit];
            if ([g_m4_res_set allocationCount] > 0u) [g_m4_res_set requestResidency];
            __atomic_store_n(&g_m4_res_dirty, 0, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_m4_res_set_mu);
    }
}

static BOOL ds4_gpu_m4_alloc_in_ext_res(id a) {
    if (@available(macOS 15.0, *)) {
        if (g_m4_attached_model_res) {
            if (pthread_mutex_trylock(&g_model_residency_mu) == 0) {
                const BOOL hit = g_m4_attached_model_res &&
                    [(id<MTLResidencySet>)g_m4_attached_model_res containsAllocation:(id<MTLAllocation>)a];
                pthread_mutex_unlock(&g_model_residency_mu);
                if (hit) return YES;
            }
        }
        if (g_m4_attached_session_res) {
            if (pthread_mutex_trylock(&g_session_residency_mu) == 0) {
                const BOOL hit = g_m4_attached_session_res &&
                    [(id<MTLResidencySet>)g_m4_attached_session_res containsAllocation:(id<MTLAllocation>)a];
                pthread_mutex_unlock(&g_session_residency_mu);
                if (hit) return YES;
            }
        }
    }
    return NO;
}

static void ds4_gpu_m4_compact_res_ht(void) {
    if (g_m4_res_tombstones == 0u || g_m4_res_count >= 12000u) {
        memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
        g_m4_res_count = 0;
        g_m4_res_tombstones = 0;
        return;
    }
    uintptr_t *live = (uintptr_t *)malloc((size_t)DS4_M4_RES_HT_CAP * sizeof(uintptr_t));
    if (!live) {
        memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
        g_m4_res_count = 0;
        g_m4_res_tombstones = 0;
        return;
    }
    uint32_t n_live = 0;
    for (uint32_t i = 0; i < DS4_M4_RES_HT_CAP; i++) {
        const uintptr_t cur = g_m4_res_ht[i];
        if (cur > 1u) live[n_live++] = cur;
    }
    memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
    g_m4_res_count = 0;
    g_m4_res_tombstones = 0;
    if (n_live < 12000u) {
        for (uint32_t j = 0; j < n_live; j++) {
            const uintptr_t k = live[j];
            uint32_t idx = (uint32_t)((k * 11400714819323198485ull) >> 50) & DS4_M4_RES_HT_MASK;
            for (uint32_t probe = 0; probe < DS4_M4_RES_HT_CAP; probe++) {
                if (g_m4_res_ht[idx] == 0u) {
                    g_m4_res_ht[idx] = k;
                    g_m4_res_count++;
                    break;
                }
                idx = (idx + 1u) & DS4_M4_RES_HT_MASK;
            }
        }
    }
    free(live);
}

static void ds4_gpu_m4_ensure_resident(id a) {
    if (!a) return;
    if (@available(macOS 26.0, *)) {
        if (!g_m4_res_set) return;
        const uintptr_t k = (uintptr_t)(__bridge void *)a;
        if (k <= 1u) return;
        if (g_m4_res_count + g_m4_res_tombstones >= 12000u) {
            pthread_mutex_lock(&g_m4_res_set_mu);
            ds4_gpu_m4_compact_res_ht();
            pthread_mutex_unlock(&g_m4_res_set_mu);
        }
        uint32_t idx = (uint32_t)((k * 11400714819323198485ull) >> 50) & DS4_M4_RES_HT_MASK;
        uint32_t first_tomb = UINT32_MAX;
        for (uint32_t probe = 0; probe < DS4_M4_RES_HT_CAP; probe++) {
            const uintptr_t cur = g_m4_res_ht[idx];
            if (cur == k) return;
            if (cur == 0u) {
                if (first_tomb != UINT32_MAX) {
                    g_m4_res_ht[first_tomb] = k;
                    if (g_m4_res_tombstones > 0u) g_m4_res_tombstones--;
                } else {
                    g_m4_res_ht[idx] = k;
                }
                g_m4_res_count++;
                const BOOL in_ext = ds4_gpu_m4_alloc_in_ext_res(a);
                if (!in_ext) {
                    pthread_mutex_lock(&g_m4_res_set_mu);
                    if (g_m4_res_set && ![g_m4_res_set containsAllocation:(id<MTLAllocation>)a]) {
                        [g_m4_res_set addAllocation:(id<MTLAllocation>)a];
                        __atomic_store_n(&g_m4_res_dirty, 1, __ATOMIC_RELEASE);
                    }
                    pthread_mutex_unlock(&g_m4_res_set_mu);
                }
                return;
            }
            if (cur == 1u && first_tomb == UINT32_MAX) first_tomb = idx;
            idx = (idx + 1u) & DS4_M4_RES_HT_MASK;
        }
        const BOOL in_ext = ds4_gpu_m4_alloc_in_ext_res(a);
        if (!in_ext) {
            pthread_mutex_lock(&g_m4_res_set_mu);
            if (g_m4_res_set && ![g_m4_res_set containsAllocation:(id<MTLAllocation>)a]) {
                [g_m4_res_set addAllocation:(id<MTLAllocation>)a];
                __atomic_store_n(&g_m4_res_dirty, 1, __ATOMIC_RELEASE);
            }
            pthread_mutex_unlock(&g_m4_res_set_mu);
        }
    }
}

static void ds4_gpu_m4_set_active(BOOL active) {
    pthread_mutex_lock(&g_m4_res_set_mu);
    g_m4_active = active;
    __atomic_store_n(&g_m4_active_atomic, active ? 1 : 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_m4_res_set_mu);
}

static void ds4_gpu_m4_set_slot_pinned(int slot, BOOL pinned) {
    if (slot < 0 || slot >= DS4_M4_SLOTS) return;
    pthread_mutex_lock(&g_m4_res_set_mu);
    g_m4_slot_pinned[slot] = pinned;
    pthread_mutex_unlock(&g_m4_res_set_mu);
}

static void ds4_gpu_m4_res_remove(id a) {
    if (!a) return;
    if (@available(macOS 26.0, *)) {
        if (!g_m4_res_set) return;
        pthread_mutex_lock(&g_m4_res_rm_mu);
        if (!g_m4_res_deferred_remove) g_m4_res_deferred_remove = [NSMutableArray new];
        [g_m4_res_deferred_remove addObject:a];
        pthread_mutex_unlock(&g_m4_res_rm_mu);
        if (!__atomic_load_n(&g_m4_active_atomic, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&g_m4_has_pending_atomic, __ATOMIC_ACQUIRE)) {
            ds4_gpu_m4_res_flush_deferred();
        }
    }
}

static void ds4_gpu_m4_res_remove_array(NSArray *arr) {
    if (!arr || [arr count] == 0) return;
    if (@available(macOS 26.0, *)) {
        if (!g_m4_res_set) return;
        pthread_mutex_lock(&g_m4_res_rm_mu);
        if (!g_m4_res_deferred_remove) g_m4_res_deferred_remove = [NSMutableArray new];
        [g_m4_res_deferred_remove addObjectsFromArray:arr];
        pthread_mutex_unlock(&g_m4_res_rm_mu);
        if (!__atomic_load_n(&g_m4_active_atomic, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&g_m4_has_pending_atomic, __ATOMIC_ACQUIRE)) {
            ds4_gpu_m4_res_flush_deferred();
        }
    }
}

static void ds4_gpu_m4_res_flush_deferred(void) {
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            pthread_mutex_lock(&g_m4_res_set_mu);
            if (!g_m4_res_set ||
                __atomic_load_n(&g_m4_active_atomic, __ATOMIC_ACQUIRE) != 0 ||
                __atomic_load_n(&g_m4_has_pending_atomic, __ATOMIC_ACQUIRE) != 0) {
                pthread_mutex_unlock(&g_m4_res_set_mu);
                return;
            }
            for (int s = 0; s < DS4_M4_SLOTS; s++) {
                if (g_m4_slot_pinned[s]) {
                    pthread_mutex_unlock(&g_m4_res_set_mu);
                    return;
                }
            }
            const uint64_t pseq = __atomic_load_n(&g_m4_pending_seq, __ATOMIC_ACQUIRE);
            if (g_m4_event && pseq > 0u && [g_m4_event signaledValue] < pseq) {
                pthread_mutex_unlock(&g_m4_res_set_mu);
                return;
            }
            NSArray *to_rm = nil;
            pthread_mutex_lock(&g_m4_res_rm_mu);
            if ([g_m4_res_deferred_remove count] > 0) {
                to_rm = [g_m4_res_deferred_remove copy];
                [g_m4_res_deferred_remove removeAllObjects];
            }
            pthread_mutex_unlock(&g_m4_res_rm_mu);
            if (!to_rm) {
                pthread_mutex_unlock(&g_m4_res_set_mu);
                return;
            }
            for (id a in to_rm) {
                const uintptr_t k = (uintptr_t)(__bridge void *)a;
                if (k > 1u) {
                    uint32_t idx = (uint32_t)((k * 11400714819323198485ull) >> 50) & DS4_M4_RES_HT_MASK;
                    for (uint32_t probe = 0; probe < DS4_M4_RES_HT_CAP; probe++) {
                        const uintptr_t cur = g_m4_res_ht[idx];
                        if (cur == 0u) break;
                        if (cur == k) {
                            g_m4_res_ht[idx] = 1u;
                            if (g_m4_res_count > 0u) g_m4_res_count--;
                            g_m4_res_tombstones++;
                            break;
                        }
                        idx = (idx + 1u) & DS4_M4_RES_HT_MASK;
                    }
                }
                if (g_m4_res_set && [g_m4_res_set containsAllocation:(id<MTLAllocation>)a]) {
                    [g_m4_res_set removeAllocation:(id<MTLAllocation>)a];
                    __atomic_store_n(&g_m4_res_dirty, 1, __ATOMIC_RELEASE);
                }
            }
            if (g_m4_res_set && __atomic_load_n(&g_m4_res_dirty, __ATOMIC_ACQUIRE)) {
                [g_m4_res_set commit];
                if ([g_m4_res_set allocationCount] > 0u) [g_m4_res_set requestResidency];
                __atomic_store_n(&g_m4_res_dirty, 0, __ATOMIC_RELEASE);
            }
            pthread_mutex_unlock(&g_m4_res_set_mu);
            to_rm = nil;
        }
    }
}

API_AVAILABLE(macos(26.0))
@implementation DS4Metal4Encoder
- (void)m4BeforeCompute {
    const BOOL conc_now = explicit_conc_mode || g_batch_encoder_concurrent || g_verify_join;
    if (conc_now) {
        if (!in_conc_group) {
            if (has_work) {
                const MTLStages after = last_was_blit ? (MTLStageDispatch | MTLStageBlit) : MTLStageDispatch;
                [g_m4_enc barrierAfterEncoderStages:after
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                last_was_blit = NO;
            }
            in_conc_group = YES;
        }
    } else {
        in_conc_group = NO;
        if (has_work) {
            const MTLStages after = last_was_blit ? (MTLStageDispatch | MTLStageBlit) : MTLStageDispatch;
            [g_m4_enc barrierAfterEncoderStages:after
                            beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
            last_was_blit = NO;
        }
    }
    has_work = YES;
}
- (void)m4BeforeBlit {
    in_conc_group = NO;
    if (has_work) {
        const MTLStages after = last_was_blit ? (MTLStageDispatch | MTLStageBlit) : MTLStageDispatch;
        [g_m4_enc barrierAfterEncoderStages:after
                        beforeEncoderStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionDevice];
    }
    has_work = YES;
    last_was_blit = YES;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
    if (p != last_pso) {
        [g_m4_enc setComputePipelineState:p];
        last_pso = p;
    }
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (b) {
        ds4_gpu_m4_ensure_resident(b);
        [g_m4_arg_table setAddress:(b.gpuAddress + (uint64_t)o) atIndex:i];
    } else {
        [g_m4_arg_table setAddress:0 atIndex:i];
    }
}
- (void)setBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i {
    const NSUInteger alen = (l + 15u) & ~(NSUInteger)15u;
    if (!g_m4_cur_const_buf || g_m4_cur_const_off + alen > g_m4_cur_const_cap) {
        const NSUInteger new_cap = alen > DS4_M4_CONST_BYTES ? ((alen + 4095u) & ~(NSUInteger)4095u) : DS4_M4_CONST_BYTES;
        id<MTLBuffer> extra = [g_device newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
        if (!extra) return;
        ds4_gpu_m4_ensure_resident(extra);
        if (g_m4_cur_slot >= 0) {
            if (!g_m4_slot_extra[g_m4_cur_slot]) g_m4_slot_extra[g_m4_cur_slot] = [NSMutableArray array];
            [g_m4_slot_extra[g_m4_cur_slot] addObject:extra];
        }
        g_m4_cur_const_buf = extra;
        g_m4_cur_const_off = 0;
        g_m4_cur_const_cap = new_cap;
    }
    const NSUInteger off = g_m4_cur_const_off;
    g_m4_cur_const_off = off + alen;
    if (l > 0) memcpy((uint8_t *)[g_m4_cur_const_buf contents] + off, p, l);
    [g_m4_arg_table setAddress:(g_m4_cur_const_buf.gpuAddress + (uint64_t)off) atIndex:i];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i {
    [g_m4_enc setThreadgroupMemoryLength:l atIndex:i];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
    (void)u;
    ds4_gpu_m4_ensure_resident(r);
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)c usage:(MTLResourceUsage)u {
    (void)u;
    for (NSUInteger k = 0; k < c; k++) ds4_gpu_m4_ensure_resident(r[k]);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (has_work) {
        const MTLStages after = last_was_blit ? (MTLStageDispatch | MTLStageBlit) : MTLStageDispatch;
        [g_m4_enc barrierAfterEncoderStages:after
                        beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)
                          visibilityOptions:MTL4VisibilityOptionDevice];
        has_work = NO;
        last_was_blit = NO;
    }
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)c {
    (void)r;
    (void)c;
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self m4BeforeCompute];
    [g_m4_enc dispatchThreadgroups:g threadsPerThreadgroup:t];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self m4BeforeCompute];
    [g_m4_enc dispatchThreads:g threadsPerThreadgroup:t];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b
                          indirectBufferOffset:(NSUInteger)o
                         threadsPerThreadgroup:(MTLSize)t {
    ds4_gpu_m4_ensure_resident(b);
    [self m4BeforeCompute];
    [g_m4_enc dispatchThreadgroupsWithIndirectBuffer:(b.gpuAddress + (uint64_t)o)
                               threadsPerThreadgroup:t];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sb
          sourceOffset:(NSUInteger)so
              toBuffer:(id<MTLBuffer>)db
     destinationOffset:(NSUInteger)doff
                  size:(NSUInteger)sz {
    ds4_gpu_m4_ensure_resident(sb);
    ds4_gpu_m4_ensure_resident(db);
    if (sb == db && sz > 0u && so != doff && so < doff + sz && doff < so + sz) {
        id<MTLBuffer> tmp = ds4_gpu_new_transient_buffer(sz, "ds4_m4_overlap_copy");
        if (tmp) {
            ds4_gpu_m4_ensure_resident(tmp);
            [self m4BeforeBlit];
            [g_m4_enc copyFromBuffer:sb sourceOffset:so toBuffer:tmp destinationOffset:0 size:sz];
            [self m4BeforeBlit];
            [g_m4_enc copyFromBuffer:tmp sourceOffset:0 toBuffer:db destinationOffset:doff size:sz];
            return;
        }
    }
    [self m4BeforeBlit];
    [g_m4_enc copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:doff size:sz];
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v {
    ds4_gpu_m4_ensure_resident(b);
    [self m4BeforeBlit];
    [g_m4_enc fillBuffer:b range:r value:v];
}
- (void)endEncoding {
    explicit_conc_mode = NO;
    in_conc_group = NO;
}
- (MTLDispatchType)dispatchType {
    return (explicit_conc_mode || g_batch_encoder_concurrent) ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
}
@end

static int ds4_gpu_m4_begin_slot(void);
static int ds4_gpu_m4_commit_current(BOOL wait, BOOL reopen, id<MTLEvent> extra_ev, uint64_t extra_val, const char *label);

API_AVAILABLE(macos(26.0))
@interface DS4Metal4CommandBuffer : NSObject
@end

API_AVAILABLE(macos(26.0))
@implementation DS4Metal4CommandBuffer
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    if (!ds4_gpu_m4_open_encoder()) return nil;
    g_m4_enc_proxy->explicit_conc_mode = NO;
    return (id<MTLComputeCommandEncoder>)g_m4_enc_proxy;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dt {
    if (!ds4_gpu_m4_open_encoder()) return nil;
    g_m4_enc_proxy->explicit_conc_mode = (dt == MTLDispatchTypeConcurrent);
    return (id<MTLComputeCommandEncoder>)g_m4_enc_proxy;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    if (!ds4_gpu_m4_open_encoder()) return nil;
    return (id<MTLBlitCommandEncoder>)g_m4_enc_proxy;
}
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (g_m4_cur_cb && rs) [g_m4_cur_cb useResidencySet:rs];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    (void)ds4_gpu_m4_commit_current(NO, YES, event, value, "m4 signal");
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (ds4_gpu_m4_commit_current(NO, NO, nil, 0u, "m4 pre-wait")) {
        [g_m4_queue waitForEvent:event value:value];
        (void)ds4_gpu_m4_begin_slot();
    }
}
@end

static int ds4_gpu_m4_init(void) {
    if (@available(macOS 26.0, *)) {
        if (g_m4_queue) return 1;
        if (g_m4_init_tried) return 0;
        g_m4_init_tried = YES;
        if (!g_device || !g_metal4_queue_supported || !g_metal4_family_supported) return 0;
        if (getenv("DS4_METAL_DISABLE_MTL4_QUEUE") != NULL ||
            getenv("DS4_METAL_DISABLE_METAL4") != NULL) return 0;
        g_m4_queue = [g_device newMTL4CommandQueue];
        ds4_gpu_m4_mark_ext_res_dirty();
        g_m4_event = [g_device newSharedEvent];
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 31;
        atd.initializeBindings = YES;
        NSError *err = nil;
        g_m4_arg_table = [g_device newArgumentTableWithDescriptor:atd error:&err];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
        rsd.label = @"ds4_m4_res";
        rsd.initialCapacity = 1024;
        id<MTLResidencySet> rset = [g_device newResidencySetWithDescriptor:rsd error:&err];
        if (!g_m4_queue || !g_m4_event || !g_m4_arg_table || !rset) {
            ds4_gpu_m4_shutdown();
            g_m4_init_tried = YES;
            return 0;
        }
        for (int s = 0; s < DS4_M4_SLOTS; s++) {
            g_m4_alloc[s] = [g_device newCommandAllocator];
            g_m4_cb[s] = [g_device newCommandBuffer];
            g_m4_const_buf[s] = [g_device newBufferWithLength:DS4_M4_CONST_BYTES options:MTLResourceStorageModeShared];
            if (!g_m4_alloc[s] || !g_m4_cb[s] || !g_m4_const_buf[s]) {
                ds4_gpu_m4_shutdown();
                g_m4_init_tried = YES;
                return 0;
            }
            [rset addAllocation:g_m4_const_buf[s]];
            g_m4_slot_seq[s] = 0;
            g_m4_slot_pinned[s] = NO;
            g_m4_slot_extra[s] = nil;
        }
        pthread_mutex_lock(&g_m4_res_set_mu);
        for (int s = 0; s < DS4_M4_SLOTS; s++) {
            const uintptr_t k = (uintptr_t)(__bridge void *)g_m4_const_buf[s];
            if (k > 1u) {
                uint32_t idx = (uint32_t)((k * 11400714819323198485ull) >> 50) & DS4_M4_RES_HT_MASK;
                for (uint32_t probe = 0; probe < DS4_M4_RES_HT_CAP; probe++) {
                    const uintptr_t cur = g_m4_res_ht[idx];
                    if (cur == k) break;
                    if (cur == 0u || cur == 1u) {
                        g_m4_res_ht[idx] = k;
                        g_m4_res_count++;
                        if (cur == 1u && g_m4_res_tombstones > 0u) g_m4_res_tombstones--;
                        break;
                    }
                    idx = (idx + 1u) & DS4_M4_RES_HT_MASK;
                }
            }
        }
        [rset commit];
        [rset requestResidency];
        [g_m4_queue addResidencySet:rset];
        g_m4_res_set = rset;
        __atomic_store_n(&g_m4_res_dirty, 0, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&g_m4_res_set_mu);
        g_m4_enc_proxy = [DS4Metal4Encoder new];
        g_m4_sentinel_cb = [DS4Metal4CommandBuffer new];
        static int logged;
        if (!logged) {
            logged = 1;
            fprintf(stderr, "ds4: Metal 4 MTL4CommandQueue batch execution enabled (DS4_METAL_DISABLE_MTL4_QUEUE=1 to disable)\n");
        }
        return 1;
    }
    return 0;
}

static BOOL ds4_gpu_m4_can_use_batch(void) {
    if (@available(macOS 26.0, *)) {
        if (!g_metal4_queue_supported || !g_metal4_family_supported) return NO;
        if (getenv("DS4_METAL_DISABLE_MTL4_QUEUE") != NULL ||
            getenv("DS4_METAL_DISABLE_METAL4") != NULL ||
            getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") != NULL) return NO;
        if (g_timeline_enabled || g_ssd_streaming_mode || g_tp_split_world > 1 ||
            g_batch_hold || g_seg_n > 0 ||
            __atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE)) return NO;
        return ds4_gpu_m4_init() != 0;
    }
    return NO;
}

static int ds4_gpu_m4_open_encoder(void) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_active || !g_m4_cur_cb) return 0;
        if (!g_m4_enc) {
            g_m4_enc = [g_m4_cur_cb computeCommandEncoder];
            if (!g_m4_enc) return 0;
            [g_m4_enc setArgumentTable:g_m4_arg_table];
            [g_m4_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                                 beforeStages:(MTLStageDispatch | MTLStageBlit)
                            visibilityOptions:MTL4VisibilityOptionDevice];
            g_m4_enc_proxy->has_work = NO;
            g_m4_enc_proxy->last_was_blit = NO;
            g_m4_enc_proxy->in_conc_group = NO;
            g_m4_enc_proxy->explicit_conc_mode = NO;
            g_m4_enc_proxy->last_pso = nil;
        }
        return 1;
    }
    return 0;
}

static void ds4_gpu_m4_close_encoder_hard(void) {
    if (@available(macOS 26.0, *)) {
        if (g_m4_enc) {
            [g_m4_enc endEncoding];
            g_m4_enc = nil;
        }
        if (g_m4_enc_proxy) {
            g_m4_enc_proxy->has_work = NO;
            g_m4_enc_proxy->last_was_blit = NO;
            g_m4_enc_proxy->in_conc_group = NO;
            g_m4_enc_proxy->explicit_conc_mode = NO;
            g_m4_enc_proxy->last_pso = nil;
        }
        g_batch_enc = nil;
    }
}

static void ds4_gpu_m4_reclaim_slot_extras(int s) {
    if (s < 0 || s >= DS4_M4_SLOTS || !g_m4_slot_extra[s] || [g_m4_slot_extra[s] count] == 0) return;
    @autoreleasepool {
        NSArray *items = [g_m4_slot_extra[s] copy];
        [g_m4_slot_extra[s] removeAllObjects];
        ds4_gpu_m4_res_remove_array(items);
    }
}

static int ds4_gpu_m4_wait_seq(uint64_t target, const char *label) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_event || target == 0u) return 1;
        if ([g_m4_event signaledValue] >= target) return 1;
        __atomic_store_n(&g_engine_gpu_waiting, 1, __ATOMIC_RELEASE);
        const BOOL ok = [g_m4_event waitUntilSignaledValue:target timeoutMS:60000];
        __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
        ds4_gpu_note_engine_activity();
        if (!ok) {
            fprintf(stderr, "ds4: Metal 4 timeout waiting for %s (seq %llu, signaled %llu)\n",
                    label ? label : "batch", (unsigned long long)target,
                    (unsigned long long)[g_m4_event signaledValue]);
            return 0;
        }
        return 1;
    }
    return 1;
}

static int ds4_gpu_m4_drain(const char *label) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_queue) return 1;
        const int ok = ds4_gpu_m4_wait_seq(g_m4_pending_seq, label);
        const uint64_t done = [g_m4_event signaledValue];
        for (int s = 0; s < DS4_M4_SLOTS; s++) {
            if (!g_m4_slot_pinned[s] && s != g_m4_cur_slot && g_m4_slot_seq[s] <= done) {
                ds4_gpu_m4_reclaim_slot_extras(s);
            }
        }
        if (ok) {
            g_m4_has_pending = NO;
            __atomic_store_n(&g_m4_has_pending_atomic, 0, __ATOMIC_RELEASE);
            if (!g_m4_active) ds4_gpu_m4_res_flush_deferred();
        }
        return ok;
    }
    return 1;
}

static int ds4_gpu_m4_begin_slot(void) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_queue) return 0;
        int chosen = -1;
        for (int k = 0; k < DS4_M4_SLOTS; k++) {
            const int s = (int)((g_m4_next_slot + (uint32_t)k) % DS4_M4_SLOTS);
            if (!g_m4_slot_pinned[s]) {
                chosen = s;
                g_m4_next_slot = (uint32_t)((s + 1) % DS4_M4_SLOTS);
                break;
            }
        }
        if (chosen < 0) return 0;
        if (g_m4_slot_seq[chosen] > [g_m4_event signaledValue]) {
            if (!ds4_gpu_m4_wait_seq(g_m4_slot_seq[chosen], "m4 slot reuse")) return 0;
        }
        ds4_gpu_m4_reclaim_slot_extras(chosen);
        ds4_gpu_m4_sync_ext_res();
        [g_m4_alloc[chosen] reset];
        [g_m4_cb[chosen] beginCommandBufferWithAllocator:g_m4_alloc[chosen]];
        g_m4_cur_slot = chosen;
        g_m4_cur_cb = g_m4_cb[chosen];
        g_m4_cur_const_buf = g_m4_const_buf[chosen];
        g_m4_cur_const_off = 0;
        g_m4_cur_const_cap = DS4_M4_CONST_BYTES;
        g_m4_enc = nil;
        ds4_gpu_m4_set_active(YES);
        g_m4_cb_gen++;
        g_batch_cb = (id<MTLCommandBuffer>)g_m4_sentinel_cb;
        g_batch_has_work = NO;
        return 1;
    }
    return 0;
}

static int ds4_gpu_m4_commit_current(BOOL wait, BOOL reopen, id<MTLEvent> extra_ev, uint64_t extra_val, const char *label) {
    if (@available(macOS 26.0, *)) {
        if (!g_m4_active || !g_m4_cur_cb || g_m4_cur_slot < 0) return 0;
        ds4_gpu_m4_close_encoder_hard();
        [g_m4_cur_cb endCommandBuffer];
        ds4_gpu_m4_sync_ext_res();
        ds4_gpu_m4_res_commit_if_dirty();
        const int slot = g_m4_cur_slot;
        id<MTL4CommandBuffer> cb4 = g_m4_cur_cb;
        g_m4_cur_cb = nil;
        g_m4_cur_slot = -1;
        g_m4_cur_const_buf = nil;
        g_m4_cur_const_off = 0;
        g_m4_cur_const_cap = 0;
        g_batch_cb = nil;
        g_batch_has_work = NO;
        g_last_commit_ms = ds4_gpu_now_ms();
        __atomic_store_n(&g_m4_in_use, 1, __ATOMIC_RELEASE);
        ds4_gpu_note_engine_activity();
        const id<MTL4CommandBuffer> cbs[1] = { cb4 };
        [g_m4_queue commit:cbs count:1];
        if (extra_ev) {
            [g_m4_queue signalEvent:extra_ev value:extra_val];
        }
        const uint64_t seq = ++g_m4_seq;
        [g_m4_queue signalEvent:g_m4_event value:seq];
        g_m4_slot_seq[slot] = seq;
        __atomic_store_n(&g_m4_pending_seq, seq, __ATOMIC_RELEASE);
        g_m4_has_pending = YES;
        __atomic_store_n(&g_m4_has_pending_atomic, 1, __ATOMIC_RELEASE);
        ds4_gpu_m4_set_active(NO);
        g_engine_commits++;
        int ok = 1;
        if (wait) {
            ok = ds4_gpu_m4_drain(label);
            if ([g_pending_cbs count] > 0 && !ds4_gpu_wait_pending_command_buffers(label)) ok = 0;
            ds4_gpu_release_transient_array(g_transient_buffers);
            ds4_gpu_release_transient_array(g_inflight_transient_buffers);
            g_batch_nowait_outstanding = NO;
            ds4_gpu_model_buffer_cache_maybe_evict(label);
        }
        if (reopen) {
            if (!ds4_gpu_m4_begin_slot()) return 0;
        }
        return ok;
    }
    return 0;
}

static void ds4_gpu_m4_shutdown(void) {
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            ds4_gpu_m4_close_encoder_hard();
            if (g_m4_cur_cb) [g_m4_cur_cb endCommandBuffer];
            ds4_gpu_m4_set_active(NO);
            g_m4_cur_cb = nil;
            g_m4_cur_slot = -1;
        }
        g_batch_enc = nil;
        if (g_batch_cb == (id<MTLCommandBuffer>)g_m4_sentinel_cb) {
            g_batch_cb = nil;
            g_batch_has_work = NO;
        }
        (void)ds4_gpu_m4_drain("shutdown");
        pthread_mutex_lock(&g_model_residency_mu);
        if (g_m4_attached_model_res) {
            if (g_m4_queue) [g_m4_queue removeResidencySet:(id<MTLResidencySet>)g_m4_attached_model_res];
            g_m4_attached_model_res = nil;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
        pthread_mutex_lock(&g_session_residency_mu);
        if (g_m4_attached_session_res) {
            if (g_m4_queue) [g_m4_queue removeResidencySet:(id<MTLResidencySet>)g_m4_attached_session_res];
            g_m4_attached_session_res = nil;
        }
        pthread_mutex_unlock(&g_session_residency_mu);
        pthread_mutex_lock(&g_m4_res_set_mu);
        if (g_m4_res_set) {
            [g_m4_res_set removeAllAllocations];
            [g_m4_res_set commit];
            [g_m4_res_set endResidency];
            if (g_m4_queue) [g_m4_queue removeResidencySet:g_m4_res_set];
        }
        g_m4_res_set = nil;
        pthread_mutex_unlock(&g_m4_res_set_mu);
        for (int s = 0; s < DS4_M4_SLOTS; s++) {
            g_m4_alloc[s] = nil;
            g_m4_cb[s] = nil;
            g_m4_const_buf[s] = nil;
            g_m4_slot_extra[s] = nil;
            g_m4_slot_seq[s] = 0;
            g_m4_slot_pinned[s] = NO;
        }
        g_m4_cur_const_buf = nil;
        g_m4_cur_const_off = 0;
        g_m4_cur_const_cap = 0;
        g_m4_arg_table = nil;
        g_m4_event = nil;
        g_m4_queue = nil;
        g_m4_enc_proxy = nil;
        g_m4_sentinel_cb = nil;
        g_m4_seq = 0;
        __atomic_store_n(&g_m4_pending_seq, 0u, __ATOMIC_RELEASE);
        g_m4_has_pending = NO;
        __atomic_store_n(&g_m4_has_pending_atomic, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_m4_in_use, 0, __ATOMIC_RELEASE);
        memset(g_m4_res_ht, 0, sizeof(g_m4_res_ht));
        g_m4_res_count = 0;
        g_m4_res_tombstones = 0;
        __atomic_store_n(&g_m4_res_dirty, 0, __ATOMIC_RELEASE);
        pthread_mutex_lock(&g_m4_res_rm_mu);
        [g_m4_res_deferred_remove removeAllObjects];
        g_m4_res_deferred_remove = nil;
        pthread_mutex_unlock(&g_m4_res_rm_mu);
        g_m4_init_tried = NO;
    }
}
#endif

int ds4_gpu_begin_commands(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_batch_cb && g_batch_hold) {
        g_batch_hold_depth++;
        return 1;
    }
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (g_batch_cb) return 0;
    ds4_gpu_note_engine_activity();
    g_use_core_head_rms_norm_rope_tail_pipeline =
        !g_ssd_streaming_mode &&
        ds4_gpu_device_is_pre_m5_apple_silicon() &&
        getenv("DS4_METAL_DISABLE_PRE_M5_HEAD_RMS_ROPE_PIPELINE_STATIC") == NULL;
    g_batch_cb_created_ms = ds4_gpu_now_ms();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (ds4_gpu_m4_can_use_batch()) {
            if ([g_pending_cbs count] > 0) {
                (void)ds4_gpu_wait_pending_command_buffers("m3->m4 handoff");
            }
            if (ds4_gpu_m4_begin_slot()) {
                g_batch_tp_count = 0u;
                return 1;
            }
        }
    }
#endif
    g_batch_cb = ds4_gpu_new_command_buffer();
    g_batch_has_work = NO;
    g_batch_tp_count = 0u;
    if (g_batch_cb) ds4_gpu_stream_expert_cache_note_batch_created();
    ds4_gpu_timeline_attach(g_batch_cb);
    return g_batch_cb != nil;
}

int ds4_gpu_flush_encoder(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb) return 0;
    ds4_gpu_close_batch_encoder();
    return 1;
}

static double g_last_commit_ms;
double ds4_gpu_last_commit_ms(void) { return g_last_commit_ms; }

int ds4_gpu_flush_commands(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_tape_rec) g_tape_rec->failed = YES;
    if (ds4_gpu_held_refuses("a commit")) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            if ([g_transient_buffers count] > 0) {
                if (!g_inflight_transient_buffers) g_inflight_transient_buffers = [NSMutableArray array];
                [g_inflight_transient_buffers addObjectsFromArray:g_transient_buffers];
                [g_transient_buffers removeAllObjects];
            }
            return ds4_gpu_m4_commit_current(NO, YES, nil, 0u, "flush");
        }
    }
#endif

    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    [cb commit];
    g_engine_commits++;
    ds4_gpu_tp_commit_note();
    ds4_gpu_track_pending_cb(cb);
    ds4_gpu_note_batch_commit(cb, "batch");
    ds4_gpu_stream_expert_cache_note_batch_committed();

    g_batch_cb_created_ms = ds4_gpu_now_ms();
    g_batch_cb = ds4_gpu_new_command_buffer();
    g_batch_has_work = NO;
    g_batch_tp_count = 0u;
    if (g_batch_cb) ds4_gpu_stream_expert_cache_note_batch_created();
    ds4_gpu_timeline_attach(g_batch_cb);
    if (!g_batch_cb) {
        (void)ds4_gpu_wait_pending_command_buffers("command batch");
        ds4_gpu_release_transient_array(g_transient_buffers);
        return 0;
    }
    return 1;
}

int ds4_gpu_flush_commands_drain_prior(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_tape_rec) g_tape_rec->failed = YES;
    if (ds4_gpu_held_refuses("a commit")) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb) return 0;
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();

    const NSUInteger prior_count = [g_pending_cbs count];
    const uint64_t prior_max_seq = g_stream_expert_cache_pending_max_seq;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            const uint64_t prior_m4_seq = g_m4_pending_seq;
            if (!ds4_gpu_m4_commit_current(NO, NO, nil, 0u, "flush drain")) return 0;
            int m4_ok = 1;
            if (prior_m4_seq > 0u) m4_ok = ds4_gpu_m4_wait_seq(prior_m4_seq, "flush drain prior");
            ds4_gpu_release_transient_array(g_inflight_transient_buffers);
            if ([g_transient_buffers count] > 0) {
                if (!g_inflight_transient_buffers) g_inflight_transient_buffers = [NSMutableArray array];
                [g_inflight_transient_buffers addObjectsFromArray:g_transient_buffers];
                [g_transient_buffers removeAllObjects];
            }
            g_batch_nowait_outstanding = YES;
            if (!m4_ok) {
                (void)ds4_gpu_m4_drain("flush drain fail");
                return 0;
            }
            g_batch_cb_created_ms = ds4_gpu_now_ms();
            g_batch_tp_count = 0u;
            return ds4_gpu_m4_begin_slot();
        }
    }
#endif

    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    [cb commit];
    g_engine_commits++;
    ds4_gpu_tp_commit_note();
    ds4_gpu_track_pending_cb(cb);
    ds4_gpu_note_batch_commit(cb, "batch");
    ds4_gpu_stream_expert_cache_note_batch_committed();

    int ok = 1;
    if (prior_count > 0) {
        __atomic_store_n(&g_engine_gpu_waiting, 1, __ATOMIC_RELEASE);
        for (NSUInteger i = 0; i < prior_count; i++) {
            id<MTLCommandBuffer> pending = [g_pending_cbs objectAtIndex:i];
            if (!ds4_gpu_wait_command_buffer(pending, "command batch")) ok = 0;
        }
        [g_pending_cbs removeObjectsInRange:NSMakeRange(0, prior_count)];
        __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
        ds4_gpu_note_engine_activity();
        if (prior_max_seq > g_stream_expert_cache_done_seq) {
            g_stream_expert_cache_done_seq = prior_max_seq;
        }
        if (!ok) ds4_gpu_invalidate_zero_prefix_prefill_block_maps();
    }
    ds4_gpu_release_transient_array(g_inflight_transient_buffers);
    if ([g_transient_buffers count] > 0) {
        if (!g_inflight_transient_buffers) g_inflight_transient_buffers = [NSMutableArray array];
        [g_inflight_transient_buffers addObjectsFromArray:g_transient_buffers];
        [g_transient_buffers removeAllObjects];
    }
    g_batch_nowait_outstanding = YES;

    if (!ok) {
        (void)ds4_gpu_wait_pending_command_buffers("command batch");
        return 0;
    }

    g_batch_cb_created_ms = ds4_gpu_now_ms();
    g_batch_cb = ds4_gpu_new_command_buffer();
    g_batch_has_work = NO;
    g_batch_tp_count = 0u;
    if (g_batch_cb) ds4_gpu_stream_expert_cache_note_batch_created();
    ds4_gpu_timeline_attach(g_batch_cb);
    if (!g_batch_cb) {
        (void)ds4_gpu_wait_pending_command_buffers("command batch");
        ds4_gpu_release_transient_array(g_transient_buffers);
        return 0;
    }
    return 1;
}

int ds4_gpu_end_commands_overlapped(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_tape_rec) g_tape_rec->failed = YES;
    if (!g_batch_cb || g_batch_hold || ds4_gpu_held_refuses("a commit")) return 0;
    const int ok = ds4_gpu_wait_pending_command_buffers("overlapped batch");
    ds4_gpu_parallel_ffn_reset_state(YES);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            ds4_gpu_tp_release_note();
            if (!ds4_gpu_m4_commit_current(NO, NO, nil, 0u, "overlapped batch")) return 0;
            if (!g_inflight_transient_buffers) g_inflight_transient_buffers = [NSMutableArray array];
            [g_inflight_transient_buffers addObjectsFromArray:g_transient_buffers];
            [g_transient_buffers removeAllObjects];
            g_batch_nowait_outstanding = YES;
            return ok;
        }
    }
#endif
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    ds4_gpu_tp_release_note();
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();
    [cb commit];
    ds4_gpu_track_pending_cb(cb);
    ds4_gpu_tp_commit_note();
    ds4_gpu_note_batch_commit(cb, "batch");
    ds4_gpu_stream_expert_cache_note_batch_committed();
    if (!g_inflight_transient_buffers) g_inflight_transient_buffers = [NSMutableArray array];
    [g_inflight_transient_buffers addObjectsFromArray:g_transient_buffers];
    [g_transient_buffers removeAllObjects];
    g_batch_nowait_outstanding = YES;
    return ok;
}

int ds4_gpu_tensor_write_queued(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || (!data && bytes != 0) || !g_batch_cb) return 0;
    DS4MetalTensor *obj = ds4_gpu_tensor_obj(tensor);
    if (offset > obj.bytes || bytes > obj.bytes - offset) return 0;
    if (bytes == 0) return 1;
    @autoreleasepool {
        id<MTLBuffer> staged = ds4_gpu_new_transient_buffer((NSUInteger)bytes, "ds4_queued_write");
        if (!staged) return 0;
        memcpy([staged contents], data, (size_t)bytes);
        ds4_gpu_close_batch_encoder();
        g_batch_has_work = YES;
        id<MTLBlitCommandEncoder> blit = ds4_gpu_blit_encoder(g_batch_cb, "tensor_write_queued", 1u);
        if (!blit) return 0;
        [blit copyFromBuffer:staged
                sourceOffset:0
                    toBuffer:obj.buffer
           destinationOffset:(NSUInteger)(obj.offset + offset)
                        size:(NSUInteger)bytes];
        [blit endEncoding];
    }
    return 1;
}

int ds4_gpu_commands_active(void) {
    return g_batch_cb != nil;
}

static id<MTLComputePipelineState> g_parallel_q8_pipeline;
static NSUInteger g_parallel_q8_nsg = 4;
static id<MTLBuffer> g_parallel_q8_weight;
static id<MTLBuffer> g_parallel_q8_x;
static id<MTLBuffer> g_parallel_q8_out;
static NSUInteger g_parallel_q8_weight_offset;
static NSUInteger g_parallel_q8_x_offset;
static NSUInteger g_parallel_q8_out_offset;
static ds4_gpu_q8_0_matvec_args g_parallel_q8_args;
static id<MTLComputePipelineState> g_parallel_gate_up_pipeline;
static id<MTLBuffer> g_parallel_gate_weight;
static id<MTLBuffer> g_parallel_up_weight;
static id<MTLBuffer> g_parallel_gate_x;
static id<MTLBuffer> g_parallel_gate_out;
static id<MTLBuffer> g_parallel_up_out;
static id<MTLBuffer> g_parallel_mid_out;
static NSUInteger g_parallel_gate_weight_offset;
static NSUInteger g_parallel_up_weight_offset;
static NSUInteger g_parallel_gate_x_offset;
static NSUInteger g_parallel_gate_out_offset;
static NSUInteger g_parallel_up_out_offset;
static NSUInteger g_parallel_mid_out_offset;
static ds4_gpu_q8_0_matvec_args g_parallel_gate_up_args;
static float g_parallel_gate_up_clamp;
static NSUInteger g_parallel_gate_up_nsg;
static NSUInteger g_parallel_gate_up_nr0;
static NSUInteger g_parallel_gate_up_smem;
static int g_parallel_ffn_mode;
static int g_parallel_ffn_stage;
static BOOL g_parallel_q8_pending;
static BOOL g_parallel_q8_encoded;
typedef struct {
    int32_t tp_rank;
    int32_t tp_world;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t shared_dim;
    int32_t lane_granule;
    int32_t shift_q16;
    int32_t rank1_first;
} ds4_gpu_shared_split_args;
static BOOL g_parallel_split_active;
static ds4_gpu_shared_split_args g_parallel_split_args;
static id<MTLBuffer> g_parallel_split_ids;
static NSUInteger g_parallel_split_ids_offset;

int ds4_gpu_commit_point(void) {
    if (!g_batch_cb || !g_batch_has_work || g_batch_hold || g_tape_rec || g_held_encoding) return 1;
    if (g_batch_encoder_concurrent || g_parallel_q8_pending || g_parallel_q8_encoded ||
        g_parallel_ffn_mode != 0 || g_parallel_ffn_stage != 0) return 1;
    return ds4_gpu_flush_commands();
}

static void ds4_gpu_parallel_ffn_reset_state(BOOL close_encoder) {
    if (close_encoder &&
        (g_batch_encoder_concurrent || g_parallel_q8_pending ||
         g_parallel_q8_encoded || g_parallel_ffn_mode != 0 ||
         g_parallel_ffn_stage != 0)) {
        ds4_gpu_close_batch_encoder();
    }

    g_batch_encoder_concurrent = NO;
    g_parallel_q8_pending = NO;
    g_parallel_q8_encoded = NO;
    g_parallel_ffn_mode = 0;
    g_parallel_ffn_stage = 0;

    g_parallel_q8_pipeline = nil;
    g_parallel_q8_weight = nil;
    g_parallel_q8_x = nil;
    g_parallel_q8_out = nil;
    g_parallel_q8_weight_offset = 0;
    g_parallel_q8_x_offset = 0;
    g_parallel_q8_out_offset = 0;
    g_parallel_q8_args = (ds4_gpu_q8_0_matvec_args){0};

    g_parallel_gate_up_pipeline = nil;
    g_parallel_gate_weight = nil;
    g_parallel_up_weight = nil;
    g_parallel_gate_x = nil;
    g_parallel_gate_out = nil;
    g_parallel_up_out = nil;
    g_parallel_mid_out = nil;
    g_parallel_gate_weight_offset = 0;
    g_parallel_up_weight_offset = 0;
    g_parallel_gate_x_offset = 0;
    g_parallel_gate_out_offset = 0;
    g_parallel_up_out_offset = 0;
    g_parallel_mid_out_offset = 0;
    g_parallel_gate_up_args = (ds4_gpu_q8_0_matvec_args){0};
    g_parallel_gate_up_clamp = 0.0f;
    g_parallel_gate_up_nsg = 0;
    g_parallel_gate_up_nr0 = 0;
    g_parallel_split_active = NO;
    g_parallel_split_args = (ds4_gpu_shared_split_args){0};
    g_parallel_split_ids = nil;
    g_parallel_split_ids_offset = 0;
    g_parallel_gate_up_smem = 0;
}

void ds4_gpu_parallel_ffn_abort(void) {
    ds4_gpu_parallel_ffn_reset_state(YES);
}

int ds4_gpu_parallel_ffn_finish(void) {
    const int completed =
        g_parallel_q8_pending && g_parallel_q8_encoded &&
        g_parallel_ffn_stage == 2 && g_batch_encoder_concurrent;
    ds4_gpu_parallel_ffn_reset_state(YES);
    return completed;
}


static int ds4_gpu_stream_expert_cache_wait_inflight(const char *label) {
    const char *what = label ? label : "streaming expert cache in-flight";
    if (g_batch_cb && ds4_gpu_flush_commands() == 0) return 0;
    if ([g_pending_cbs count] != 0 &&
        ds4_gpu_wait_pending_command_buffers(what) == 0) {
        return 0;
    }
    return 1;
}

int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value) {
    if (!event_value) return 0;
    *event_value = 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb) return 0;

    if (@available(macOS 12.0, *)) {
        if (!g_selected_readback_event) {
            g_selected_readback_event = [g_device newSharedEvent];
            if (!g_selected_readback_event) {
                fprintf(stderr, "ds4: failed to create Metal shared event for selected-id overlap\n");
                return 0;
            }
        }

        ds4_gpu_close_batch_encoder();
        const uint64_t value = ++g_selected_readback_event_value;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (g_m4_active) {
                if (!ds4_gpu_m4_commit_current(NO, YES, g_selected_readback_event, value, "selected signal")) return 0;
                *event_value = value;
                return 1;
            }
        }
#endif
        [g_batch_cb encodeSignalEvent:g_selected_readback_event value:value];
        g_batch_has_work = YES;
        *event_value = value;
        return 1;
    }

    fprintf(stderr, "ds4: selected-id overlap requires MTLSharedEvent support\n");
    return 0;
}

int ds4_gpu_commit_and_wait_selected_readback(uint64_t event_value, const char *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb || event_value == 0 || ds4_gpu_held_refuses("a commit")) return 0;

    if (@available(macOS 12.0, *)) {
        if (!g_selected_readback_event) return 0;

        if (!ds4_gpu_tp_pending_block()) return 0;
        ds4_gpu_tp_release_note();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (g_m4_active) {
                if (!ds4_gpu_m4_commit_current(NO, NO, nil, 0u, "selected wait commit")) return 0;
                const char *what = label ? label : "selected-id overlap";
                const BOOL signaled =
                    [g_selected_readback_event waitUntilSignaledValue:event_value timeoutMS:60000];
                g_batch_nowait_outstanding = YES;
                if (!signaled) {
                    fprintf(stderr, "ds4: timeout waiting for Metal 4 shared event in %s\n", what);
                    (void)ds4_gpu_m4_drain(what);
                    ds4_gpu_release_transient_array(g_transient_buffers);
                    return 0;
                }
                return ds4_gpu_m4_begin_slot();
            }
        }
#endif
        ds4_gpu_close_batch_encoder();
        id<MTLCommandBuffer> cb = g_batch_cb;
        g_batch_cb = nil;
        g_batch_has_work = NO;
        ds4_gpu_note_engine_activity();
        [cb commit];
        g_engine_commits++;
        ds4_gpu_tp_commit_note();
        ds4_gpu_note_batch_commit(cb, "selected-id overlap");
        ds4_gpu_stream_expert_cache_note_batch_committed();

        const char *what = label ? label : "selected-id overlap";
        const BOOL signaled =
            [g_selected_readback_event waitUntilSignaledValue:event_value timeoutMS:60000];
        ds4_gpu_track_pending_cb(cb);
        if (!signaled) {
            fprintf(stderr, "ds4: timeout waiting for Metal shared event in %s\n", what);
            (void)ds4_gpu_wait_pending_command_buffers(what);
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "ds4: Metal %s failed: %s\n",
                    what,
                    [[cb.error localizedDescription] UTF8String]);
            (void)ds4_gpu_wait_pending_command_buffers(what);
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }

        g_batch_cb = ds4_gpu_new_command_buffer();
        g_batch_has_work = NO;
        if (g_batch_cb) ds4_gpu_stream_expert_cache_note_batch_created();
        if (!g_batch_cb) {
            (void)ds4_gpu_wait_pending_command_buffers(what);
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }
        return 1;
    }

    fprintf(stderr, "ds4: selected-id overlap requires MTLSharedEvent support\n");
    return 0;
}

typedef struct {
    uint32_t layer;
    uint32_t gate;
    uint32_t rows;
    uint32_t row0;
    uint32_t event_arrival;
    uint64_t seq;
    const void *big_out;
    void *big_in;
    uint64_t big_bytes;
    uint64_t big_in_bytes;
    uint32_t big;
    uint32_t poll;
    uint32_t shape;
    uint32_t coherent;
    uint32_t parts;
    uint32_t role;
    uint64_t tag;
} ds4_gpu_tp_request;

enum { DS4_GPU_TP_QUEUE = 1024 };

static id<MTLSharedEvent> g_tp_batch_gpu_event;
static id<MTLSharedEvent> g_tp_batch_cpu_event;
static uint64_t g_tp_batch_seq;
static int32_t g_tp_split_rank;
static int32_t g_tp_split_world = 1;
static int32_t g_tp_session_batch_mode;

static uint32_t g_tp_expert_shares[8];
static uint32_t g_tp_expert_share_world;
static uint32_t g_tp_decode_expert_plan[8];
static uint32_t g_tp_decode_expert_plan_world;
static uint32_t g_tp_expert_slots[8];
static uint32_t g_tp_expert_slot_world;
static int ds4_gpu_tp_slots_on(void) {
    return g_tp_split_world > 1 && g_tp_expert_slot_world == (uint32_t)g_tp_split_world;
}

static uint32_t g_tp_prefill_expert_shares[8];
static uint32_t g_tp_prefill_expert_share_world;
static uint32_t g_tp_prefill_expert_plan[8];
static uint32_t g_tp_prefill_expert_plan_world;
static int g_tp_expert_phase_prefill;

static bool ds4_gpu_tp_table_range(const uint32_t *table, uint32_t table_world, uint32_t n_total_expert,
                                   uint32_t *first_expert, uint32_t *n_expert) {
    if (table_world != (uint32_t)g_tp_split_world || g_tp_split_rank < 0 ||
        g_tp_split_rank >= g_tp_split_world) return false;
    uint32_t f = 0, total = 0;
    for (int32_t r = 0; r < g_tp_split_world; r++) total += table[r];
    if (total != n_total_expert) return false;
    for (int32_t r = 0; r < g_tp_split_rank; r++) f += table[r];
    *first_expert = f;
    *n_expert = table[g_tp_split_rank];
    return true;
}

static void ds4_gpu_tp_share_range(uint32_t n_total_expert, uint32_t *first_expert, uint32_t *n_expert) {
    *first_expert = 0;
    *n_expert = n_total_expert;
    if (g_tp_split_world < 2) return;
    if (ds4_gpu_tp_table_range(g_tp_expert_shares, g_tp_expert_share_world, n_total_expert,
                               first_expert, n_expert)) return;
    const uint32_t per = n_total_expert / (uint32_t)g_tp_split_world;
    if (g_tp_split_rank == g_tp_split_world - 1) {
        *first_expert = per * (uint32_t)(g_tp_split_world - 1);
        *n_expert = n_total_expert - *first_expert;
    } else {
        *first_expert = per * (uint32_t)g_tp_split_rank;
        *n_expert = per;
    }
}

static void ds4_gpu_tp_decode_range(uint32_t n_total_expert, uint32_t *first_expert, uint32_t *n_expert) {
    if (ds4_gpu_tp_slots_on()) {
        *first_expert = 0;
        *n_expert = n_total_expert;
        return;
    }
    ds4_gpu_tp_share_range(n_total_expert, first_expert, n_expert);
}

static uint32_t g_tp_expert_window_first[8];
static uint32_t g_tp_expert_window_count[8];
static uint32_t g_tp_expert_window_world;

static void ds4_gpu_tp_expert_range(uint32_t n_total_expert,
                                    uint32_t *first_expert,
                                    uint32_t *n_expert) {
    ds4_gpu_tp_decode_range(n_total_expert, first_expert, n_expert);
    if (g_tp_split_world < 2) return;
    uint32_t pf = 0, pc = 0;
    if (ds4_gpu_tp_table_range(g_tp_prefill_expert_shares, g_tp_prefill_expert_share_world,
                               n_total_expert, &pf, &pc)) {
        const uint32_t lo = pf < *first_expert ? pf : *first_expert;
        const uint32_t hi_d = *first_expert + *n_expert, hi_p = pf + pc;
        const uint32_t hi = hi_p > hi_d ? hi_p : hi_d;
        *first_expert = lo;
        *n_expert = hi - lo;
    }
    if (g_tp_expert_window_world != (uint32_t)g_tp_split_world || g_tp_split_rank < 0 ||
        g_tp_split_rank >= g_tp_split_world) return;
    const uint32_t wf = g_tp_expert_window_first[g_tp_split_rank];
    const uint32_t wc = g_tp_expert_window_count[g_tp_split_rank];
    if (wf > *first_expert || (uint64_t)wf + wc < (uint64_t)*first_expert + *n_expert ||
        (uint64_t)wf + wc > n_total_expert) return;
    *first_expert = wf;
    *n_expert = wc;
}

static void ds4_gpu_tp_own_fill(uint32_t n_total_expert, int32_t *first, int32_t *count) {
    uint32_t f = 0, c = 0;
    if (g_tp_split_world > 1) {
        if (!g_tp_expert_phase_prefill) {
            if (ds4_gpu_tp_slots_on() ||
                !ds4_gpu_tp_table_range(g_tp_decode_expert_plan, g_tp_decode_expert_plan_world,
                                        n_total_expert, &f, &c))
                ds4_gpu_tp_decode_range(n_total_expert, &f, &c);
        } else if (!ds4_gpu_tp_table_range(g_tp_prefill_expert_plan, g_tp_prefill_expert_plan_world,
                                         n_total_expert, &f, &c) &&
                 !ds4_gpu_tp_table_range(g_tp_prefill_expert_shares, g_tp_prefill_expert_share_world,
                                         n_total_expert, &f, &c))
            ds4_gpu_tp_share_range(n_total_expert, &f, &c);
    }
    *first = (int32_t)f;
    *count = g_tp_split_world > 1 ? (int32_t)c : 0;
}

static void ds4_gpu_tp_effective_ownership(uint32_t n_total_expert, uint32_t *first, uint32_t *count) {
    *first = 0;
    *count = n_total_expert;
    if (g_tp_split_world <= 1) return;
    int32_t own_first, own_count;
    ds4_gpu_tp_own_fill(n_total_expert, &own_first, &own_count);
    if (own_count > 0) {
        *first = (uint32_t)own_first;
        *count = (uint32_t)own_count;
    } else {
        const uint32_t per_rank = n_total_expert / (uint32_t)g_tp_split_world;
        *first = (uint32_t)g_tp_split_rank * per_rank;
        *count = g_tp_split_rank + 1 == g_tp_split_world ? n_total_expert - *first : per_rank;
    }
}

static bool ds4_gpu_tp_owns_expert_host(int32_t expert, uint32_t n_total_expert) {
    if (expert < 0 || (uint32_t)expert >= n_total_expert) return false;
    uint32_t first = 0, count = 0;
    ds4_gpu_tp_effective_ownership(n_total_expert, &first, &count);
    return (uint32_t)expert >= first && (uint32_t)expert - first < count;
}

static int32_t g_tp_attn_head_split;
static uint32_t g_tp_attn_head_base, g_tp_attn_head_count;

void ds4_gpu_tp_set_attn_head_split(int enabled, uint32_t head_base, uint32_t head_count) {
    g_tp_attn_head_split = enabled && head_count ? 1 : 0;
    g_tp_attn_head_base = head_base;
    g_tp_attn_head_count = head_count;
}

void ds4_gpu_tp_attn_head_range(uint32_t n_head,
                                       uint32_t group,
                                       uint32_t *head_base,
                                       uint32_t *head_count) {
    *head_base = 0;
    *head_count = n_head;
    if (!g_tp_attn_head_split || group == 0u) return;
    const uint32_t b = g_tp_attn_head_base, c = g_tp_attn_head_count;
    if (c == 0u || (b % group) != 0u || (c % group) != 0u || b + c > n_head) return;
    *head_base = b;
    *head_count = c;
}
static bool g_tp_flag_gates;
#define DS4_TP_POLL_MAX_SLOTS 1024u
static bool g_tp_poll_gates;
static id<MTLBuffer> g_tp_poll_buffer;
static volatile uint32_t *g_tp_poll_region;
static volatile uint32_t *g_tp_poll_status;
enum { DS4_GPU_TP_GATE_ATTN = 0, DS4_GPU_TP_GATE_FFN = 1,
       DS4_GPU_TP_GATE_SELECT = 2, DS4_GPU_TP_GATES_PER_LAYER = 3 };
typedef struct { uint64_t offset; uint64_t bytes; } ds4_tp_prefetch_range;
static ds4_tp_prefetch_range g_tp_prefetch_plan[DS4_GPU_TP_GATES_PER_LAYER][DS4_TP_PREFETCH_MAX];
static uint64_t g_tp_flag_prepublished_seq;
static id<MTLBuffer> g_tp_fold_ctl;
static uint32_t g_tp_prefetch_count[DS4_GPU_TP_GATES_PER_LAYER];
static const void *g_tp_prefetch_map;
static uint64_t g_tp_prefetch_map_size;
static bool g_tp_gate_prefetch;
static uint64_t g_tp_out_off;
static uint64_t g_tp_vec_bytes;
static uint64_t g_tp_ffn_bytes;
static id<MTLBuffer> g_tp_check_buffer;
static volatile uint32_t *g_tp_check_words;
static uint64_t g_tp_batch_out_off;
static uint64_t g_tp_batch_stride;

static inline uint64_t tp_gpu_row_bytes(uint32_t slot) {
    return ds4_tp_layout_row_bytes(g_tp_vec_bytes, g_tp_ffn_bytes, slot);
}

static inline uint64_t tp_gpu_slot_offset(uint32_t slot, bool batch) {
    if (batch && !g_tp_ffn_bytes) return (uint64_t)slot * g_tp_batch_stride;
    const uint64_t at = ds4_tp_layout_slot_offset(g_tp_vec_bytes, g_tp_ffn_bytes, slot);
    return batch ? DS4_TP_BATCH_MAX_ROWS * at : at;
}

void ds4_gpu_tp_set_ffn_row_bytes(uint64_t bytes) {
    g_tp_ffn_bytes = bytes == g_tp_vec_bytes ? 0 : bytes;
}

void ds4_gpu_tp_set_batch_slots(uint64_t out_off, uint64_t slot_stride) {
    g_tp_batch_out_off = out_off;
    g_tp_batch_stride = slot_stride;
}

#define DS4_TP_TAG_MAGIC 0x5345u
#define DS4_TP_TAG_BYTES ((unsigned)DS4_TP_SELECT_FOOTER_BYTES)

static uint64_t g_tp_in_off;
static uint64_t g_tp_batch_in_off;
static int g_tp_tag_ready;
static ds4_gpu_tp_select_poison_fn g_tp_select_poison_fn;
static void *g_tp_select_poison_ud;

void ds4_gpu_tp_set_select_slots(uint64_t in_off, uint64_t batch_in_off) {
    g_tp_in_off = in_off;
    g_tp_batch_in_off = batch_in_off;
    g_tp_tag_ready = 1;
}

void ds4_gpu_tp_set_select_poison(ds4_gpu_tp_select_poison_fn fn, void *ud) {
    g_tp_select_poison_fn = fn;
    g_tp_select_poison_ud = ud;
}

static void ds4_gpu_tp_tag_write(volatile uint8_t *slot, uint64_t vec_bytes, uint32_t layer,
                                 uint32_t tag_lo, uint32_t tag_hi, uint32_t seq) {
    if (!slot || vec_bytes < DS4_TP_TAG_BYTES) return;
    volatile uint32_t *const w = (volatile uint32_t *)(slot + vec_bytes - DS4_TP_TAG_BYTES);
    w[0] = (DS4_TP_TAG_MAGIC << 16) | (layer & 0xffffu);
    w[1] = seq;
    w[2] = tag_lo;
    w[3] = tag_hi;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static int ds4_gpu_tp_tag_check(const volatile uint8_t *slot, uint64_t vec_bytes, uint32_t layer,
                                uint32_t tag_lo, uint32_t tag_hi, uint32_t seq) {
    if (!slot || vec_bytes < DS4_TP_TAG_BYTES) return 0;
    const volatile uint32_t *const w =
        (const volatile uint32_t *)(slot + vec_bytes - DS4_TP_TAG_BYTES);
    const uint32_t w0 = __atomic_load_n(&w[0], __ATOMIC_ACQUIRE);
    const uint32_t w1 = __atomic_load_n(&w[1], __ATOMIC_ACQUIRE);
    const uint32_t w2 = __atomic_load_n(&w[2], __ATOMIC_ACQUIRE);
    const uint32_t w3 = __atomic_load_n(&w[3], __ATOMIC_ACQUIRE);
    return (w0 >> 16) == DS4_TP_TAG_MAGIC && (w0 & 0xffffu) == (layer & 0xffffu) &&
           w1 == seq && w2 == tag_lo && w3 == tag_hi;
}
static id<MTLBuffer> g_tp_slab_buffer;
static NSUInteger g_tp_slab_buffer_off;
static uint64_t g_tp_gpu_flags_off;
static uint64_t g_tp_seq;
static ds4_gpu_tp_exchange_fn g_tp_exchange_fn;
static ds4_gpu_tp_batch_exchange_fn g_tp_batch_exchange_fn;
static ds4_gpu_tp_big_exchange_fn g_tp_big_exchange_fn;

void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn) {
    g_tp_big_exchange_fn = fn;
}

static void *g_tp_exchange_ud;
static pthread_t g_tp_thread;
static int g_tp_thread_running;
static int g_tp_shutdown;
static int g_tp_failed_flag;
static pthread_mutex_t g_tp_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_tp_cond = PTHREAD_COND_INITIALIZER;
static ds4_gpu_tp_request g_tp_queue[DS4_GPU_TP_QUEUE];
static uint32_t g_tp_queue_head;
static uint32_t g_tp_queue_count;

static uint64_t g_tp_stat_batch_gates;
static double g_tp_stat_batch_gpu_wait_ms;
static double g_tp_stat_batch_exchange_ms;
static uint32_t g_tp_stat_prev_key = UINT32_MAX;
static uint32_t g_tp_pass_prev_key = UINT32_MAX;
static double g_tp_pass_first_t, g_tp_pass_last_rel_t, g_tp_pass_compute;
static double g_tp_pass_host_ms[2];

int ds4_gpu_tp_profile_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_TP_GATE_PROFILE") != NULL;
    return on;
}

void ds4_gpu_tp_profile_host_note(int kind, double ms) {
    if (kind >= 0 && kind < 2 && ms > 0.0) g_tp_pass_host_ms[kind] += ms;
}

void ds4_gpu_tp_profile_gpu_tail(void) {
    if (!ds4_gpu_tp_profile_on() || g_tp_pass_last_rel_t <= 0.0) return;
    const double tail = ds4_gpu_now_ms() - g_tp_pass_last_rel_t;
    if (tail > 0.0 && tail < 250.0) g_tp_pass_host_ms[1] += tail;
}

void ds4_gpu_tp_batch_gate_stats(uint64_t *gates, double *gpu_wait_ms, double *exchange_ms) {
    if (gates) *gates = g_tp_stat_batch_gates;
    if (gpu_wait_ms) *gpu_wait_ms = g_tp_stat_batch_gpu_wait_ms;
    if (exchange_ms) *exchange_ms = g_tp_stat_batch_exchange_ms;
}
static volatile double g_tp_last_release_ms;

static id<MTLCommandQueue> g_tp_keepalive_queue;
static id<MTLBuffer> g_tp_keepalive_buffer;
static pthread_t g_tp_keepalive_thread;
static int g_tp_keepalive_running;

static volatile int g_tp_keepalive_paused;

void ds4_gpu_tp_keepalive_pause(int paused) {
    g_tp_keepalive_paused = paused;
}

void ds4_gpu_tp_set_session_batch_mode(int enabled) {
    g_tp_session_batch_mode = enabled ? 1 : 0;
}

int ds4_gpu_tp_decode_split_flush_safe(void) {
    return g_tp_thread_running && g_tp_flag_gates &&
           !g_tp_session_batch_mode;
}

int ds4_gpu_tp_gate_prefetch_plan(uint32_t gate,
                                  const void *model_map, uint64_t model_size,
                                  const uint64_t *offsets, const uint64_t *bytes,
                                  uint32_t count) {
    if (gate >= 2u) return 0;
    if (!g_tp_gate_prefetch || !g_tp_poll_gates || !model_map) {
        g_tp_prefetch_count[gate] = 0;
        return 1;
    }
    if (count > DS4_TP_PREFETCH_MAX) count = DS4_TP_PREFETCH_MAX;
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (bytes[i] == 0 || offsets[i] > model_size ||
            bytes[i] > model_size - offsets[i]) continue;
        g_tp_prefetch_plan[gate][n].offset = offsets[i];
        g_tp_prefetch_plan[gate][n].bytes = bytes[i];
        n++;
    }
    g_tp_prefetch_map = model_map;
    g_tp_prefetch_map_size = model_size;
    g_tp_prefetch_count[gate] = n;
    return 1;
}

int ds4_gpu_tp_gate_prefetch_on(void) {
    return g_tp_gate_prefetch && g_tp_poll_gates;
}

static uint64_t ds4_gpu_buffer_address(id<MTLBuffer> buffer, NSUInteger inner);

static bool g_tp_coherent_default;
static uint32_t g_tp_coherent_max_spins;
static uint32_t g_tp_coherent_calibrated_spins;

static int g_tp_idle_keepalive;
static int g_tp_idle_keepalive_waiting;
static int g_tp_idle_keepalive_inflight;
static uint64_t g_tp_idle_keepalive_wait_ns;
static id<MTLBuffer> g_tp_idle_keepalive_stop_buffer;
static uint32_t *g_tp_idle_keepalive_stop;

void ds4_gpu_tp_keepalive_idle(int waiting) {
    if (!g_tp_idle_keepalive) return;
    if (waiting) {
        if (!__atomic_load_n(&g_tp_idle_keepalive_waiting, __ATOMIC_SEQ_CST))
            __atomic_store_n(&g_tp_idle_keepalive_wait_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW), __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_tp_idle_keepalive_waiting, 1, __ATOMIC_SEQ_CST);
    } else {
        __atomic_store_n(&g_tp_idle_keepalive_waiting, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(g_tp_idle_keepalive_stop, 1u, __ATOMIC_SEQ_CST);
        for (int tries = 0; tries < 6000 && __atomic_load_n(&g_tp_idle_keepalive_inflight, __ATOMIC_ACQUIRE); tries++) {
            usleep(50);
        }
    }
}

static uint32_t g_tp_bal_prev_key = UINT32_MAX;

#define DS4_TP_PF_RING 1024u
static MTLSharedEventListener *g_tp_pf_listener;
static uint64_t g_tp_pf_arr_bits[DS4_TP_PF_RING];
static uint64_t g_tp_pf_arr_seq[DS4_TP_PF_RING];
static uint64_t g_tp_pf_rel_bits[DS4_TP_PF_RING];
static uint64_t g_tp_pf_rel_seq[DS4_TP_PF_RING];
static uint64_t g_tp_pf_dep[DS4_TP_PF_RING];
static uint64_t g_tp_pf_prev[DS4_TP_PF_RING];
static uint32_t g_tp_pf_rows_of[DS4_TP_PF_RING];
static uint8_t g_tp_pf_kind[DS4_TP_PF_RING];
static uint64_t g_tp_pf_last_wait, g_tp_pf_last_kick;
static uint64_t g_tp_pf_busy_ns[2], g_tp_pf_busy_rows[2];

static double ds4_gpu_tp_pf_load_ms(const uint64_t *bits) {
    const uint64_t b = __atomic_load_n(bits, __ATOMIC_RELAXED);
    double v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static void ds4_gpu_tp_pf_store_ms(uint64_t *bits, double v) {
    uint64_t b;
    memcpy(&b, &v, sizeof(b));
    __atomic_store_n(bits, b, __ATOMIC_RELAXED);
}

static void ds4_gpu_tp_pf_arrived(uint64_t seq) {
    const double now = ds4_gpu_now_ms();
    const uint32_t i = (uint32_t)(seq % DS4_TP_PF_RING);
    ds4_gpu_tp_pf_store_ms(&g_tp_pf_arr_bits[i], now);
    __atomic_store_n(&g_tp_pf_arr_seq[i], seq, __ATOMIC_RELEASE);
    const uint64_t prev = g_tp_pf_prev[i], dep = g_tp_pf_dep[i];
    if (prev == 0 || prev + 1u != seq) return;
    const uint32_t ip = (uint32_t)(prev % DS4_TP_PF_RING);
    if (__atomic_load_n(&g_tp_pf_arr_seq[ip], __ATOMIC_ACQUIRE) != prev) return;
    double start = ds4_gpu_tp_pf_load_ms(&g_tp_pf_arr_bits[ip]);
    if (dep != 0) {
        const uint32_t id = (uint32_t)(dep % DS4_TP_PF_RING);
        if (__atomic_load_n(&g_tp_pf_rel_seq[id], __ATOMIC_ACQUIRE) != dep) return;
        const double rel = ds4_gpu_tp_pf_load_ms(&g_tp_pf_rel_bits[id]);
        if (rel > start) start = rel;
    }
    const double busy = now - start;
    if (!(busy > 0.0) || busy > 10000.0) return;
    const uint32_t k = g_tp_pf_kind[i] ? 1u : 0u;
    __atomic_fetch_add(&g_tp_pf_busy_ns[k], (uint64_t)(busy * 1e6), __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_tp_pf_busy_rows[k], (uint64_t)g_tp_pf_rows_of[i], __ATOMIC_RELAXED);
}

double ds4_gpu_tp_since_release_ms(void) {
    const double t = g_tp_last_release_ms;
    return t > 0.0 ? ds4_gpu_now_ms() - t : -1.0;
}

void ds4_gpu_tp_prefer_coherent_gates(int on) {
    g_tp_coherent_default = on != 0;
}

static int g_tp_event_default;
void ds4_gpu_tp_prefer_event_gates(int on) {
    g_tp_event_default = on != 0;
}

static void ds4_gpu_tp_abort_coherent_waits(void);

void ds4_gpu_tp_shutdown(void) {
    if (!g_tp_thread_running) return;
    pthread_mutex_lock(&g_tp_mutex);
    g_tp_shutdown = 1;
    ds4_gpu_tp_abort_coherent_waits();
    pthread_cond_broadcast(&g_tp_cond);
    pthread_mutex_unlock(&g_tp_mutex);
    if (g_tp_idle_keepalive) ds4_gpu_tp_keepalive_idle(0);
    pthread_join(g_tp_thread, NULL);
    g_tp_thread_running = 0;
    g_tp_pending_release = 0;
    g_tp_kick_first = 0;
    g_tp_kick_last = 0;
    if (g_tp_keepalive_running) {
        pthread_join(g_tp_keepalive_thread, NULL);
        g_tp_keepalive_running = 0;
        g_tp_keepalive_queue = nil;
        g_tp_keepalive_buffer = nil;
        g_tp_idle_keepalive = 0;
        __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_SEQ_CST);
        g_tp_idle_keepalive_stop = NULL;
        g_tp_idle_keepalive_stop_buffer = nil;
    }
    g_tp_coherent_max_spins = 0;
    g_tp_exchange_fn = NULL;
    g_tp_batch_exchange_fn = NULL;
    ds4_gpu_tp_set_agree_min(NULL, NULL);
    g_tp_exchange_ud = NULL;
    g_tp_split_rank = 0;
    g_tp_split_world = 1;
    g_tp_session_batch_mode = 0;
    g_tp_poll_gates = false;
    g_tp_poll_buffer = nil;
    g_tp_poll_region = NULL;
    g_tp_poll_status = NULL;
}

static int32_t g_tp_split_world_saved;

static void ds4_gpu_tp_drop_prefill_expert_plan(void) {
    memset(g_tp_prefill_expert_plan, 0, sizeof(g_tp_prefill_expert_plan));
    g_tp_prefill_expert_plan_world = 0;
}

static void ds4_gpu_tp_drop_decode_expert_plan(void) {
    memset(g_tp_decode_expert_plan, 0, sizeof(g_tp_decode_expert_plan));
    g_tp_decode_expert_plan_world = 0;
}

void ds4_gpu_tp_set_expert_shares(const uint32_t *shares, uint32_t world) {
    memset(g_tp_expert_shares, 0, sizeof(g_tp_expert_shares));
    g_tp_expert_share_world = 0;
    ds4_gpu_tp_drop_prefill_expert_plan();
    ds4_gpu_tp_drop_decode_expert_plan();
    if (!shares || world < 2u || world > 8u) return;
    for (uint32_t r = 0; r < world; r++) g_tp_expert_shares[r] = shares[r];
    g_tp_expert_share_world = world;
}

void ds4_gpu_tp_set_prefill_expert_shares(const uint32_t *shares, uint32_t world) {
    memset(g_tp_prefill_expert_shares, 0, sizeof(g_tp_prefill_expert_shares));
    g_tp_prefill_expert_share_world = 0;
    ds4_gpu_tp_drop_prefill_expert_plan();
    if (!shares || world < 2u || world > 8u) return;
    for (uint32_t r = 0; r < world; r++) g_tp_prefill_expert_shares[r] = shares[r];
    g_tp_prefill_expert_share_world = world;
}

void ds4_gpu_tp_set_expert_windows(const uint32_t *first, const uint32_t *count, uint32_t world) {
    memset(g_tp_expert_window_first, 0, sizeof(g_tp_expert_window_first));
    memset(g_tp_expert_window_count, 0, sizeof(g_tp_expert_window_count));
    g_tp_expert_window_world = 0;
    ds4_gpu_tp_drop_prefill_expert_plan();
    if (!first || !count || world < 2u || world > 8u) return;
    for (uint32_t r = 0; r < world; r++) {
        g_tp_expert_window_first[r] = first[r];
        g_tp_expert_window_count[r] = count[r];
    }
    g_tp_expert_window_world = world;
}

int ds4_gpu_tp_set_prefill_expert_plan(const uint32_t *experts, uint32_t world) {
    ds4_gpu_tp_drop_prefill_expert_plan();
    if (!experts) return 1;
    uint32_t total = 0, first = 0, count = 0, bound_first = 0, bound_count = 0;
    for (uint32_t r = 0; r < world && r < 8u; r++) total += experts[r];
    if (world < 2u || world > 8u || !ds4_gpu_tp_table_range(experts, world, total, &first, &count)) {
        fprintf(stderr, "ds4-tp: a prefill expert plan for %u ranks is refused on rank %d of %d\n",
                world, (int)g_tp_split_rank, (int)g_tp_split_world);
        return 0;
    }
    ds4_gpu_tp_expert_range(total, &bound_first, &bound_count);
    if (count && (first < bound_first || first + count > bound_first + bound_count)) {
        fprintf(stderr, "ds4-tp: a prefill expert plan is refused: rank %d of %d would run experts %u+%u of %u, "
                        "outside the %u+%u it bound at launch\n",
                (int)g_tp_split_rank, (int)g_tp_split_world, first, count, total, bound_first, bound_count);
        return 0;
    }
    for (uint32_t r = 0; r < world; r++) g_tp_prefill_expert_plan[r] = experts[r];
    g_tp_prefill_expert_plan_world = world;
    return 1;
}

void ds4_gpu_tp_set_expert_slots(const uint32_t *slots, uint32_t world) {
    memset(g_tp_expert_slots, 0, sizeof(g_tp_expert_slots));
    g_tp_expert_slot_world = 0;
    if (!slots || world < 2u || world > 8u) return;
    for (uint32_t r = 0; r < world; r++) g_tp_expert_slots[r] = slots[r];
    g_tp_expert_slot_world = world;
}

int ds4_gpu_tp_expert_slots_on(void) {
    return ds4_gpu_tp_slots_on();
}

int ds4_gpu_tp_set_decode_expert_plan(const uint32_t *experts, uint32_t world) {
    if (!experts) {
        ds4_gpu_tp_drop_decode_expert_plan();
        return 1;
    }
    uint32_t total = 0, first = 0, count = 0, bound_first = 0, bound_count = 0;
    for (uint32_t r = 0; r < world && r < 8u; r++) total += experts[r];
    if (world < 2u || world > 8u || ds4_gpu_tp_slots_on() ||
        !ds4_gpu_tp_table_range(experts, world, total, &first, &count)) {
        fprintf(stderr, "ds4-tp: a decode expert table for %u ranks is refused on rank %d of %d\n",
                world, (int)g_tp_split_rank, (int)g_tp_split_world);
        return 0;
    }
    ds4_gpu_tp_expert_range(total, &bound_first, &bound_count);
    if (!count || first < bound_first || first + count > bound_first + bound_count) {
        fprintf(stderr, "ds4-tp: a decode expert table is refused: rank %d of %d would run experts %u+%u of %u, "
                        "outside the %u+%u it bound at launch\n",
                (int)g_tp_split_rank, (int)g_tp_split_world, first, count, total, bound_first, bound_count);
        return 0;
    }
    for (uint32_t r = 0; r < world; r++) g_tp_decode_expert_plan[r] = experts[r];
    g_tp_decode_expert_plan_world = world;
    return 1;
}

void ds4_gpu_tp_set_expert_phase(int prefill) {
    g_tp_expert_phase_prefill = prefill != 0;
}

void ds4_gpu_tp_suspend_expert_sharding(int suspend) {
    if (!g_tp_thread_running) return;
    if (suspend) {
        if (g_tp_split_world > 1) g_tp_split_world_saved = g_tp_split_world;
        g_tp_split_world = 1;
    } else {
        g_tp_split_world = g_tp_split_world_saved ? g_tp_split_world_saved : 2;
        g_tp_split_world_saved = 0;
    }
}

static int g_tp_fold_req_active;
static uint32_t g_tp_fold_req_layer;
static uint32_t g_tp_fold_req_gate;

static bool ds4_gpu_tp_flag_fold_ok(uint32_t slot, uint64_t bytes) {
    return g_initialized && g_batch_cb && g_tp_thread_running &&
           !g_tp_session_batch_mode && g_tp_flag_gates && g_tp_poll_gates &&
           !g_ssd_streaming_mode && g_tp_check_words != NULL &&
           slot < DS4_TP_POLL_MAX_SLOTS && tp_gpu_row_bytes(slot) == bytes &&
           getenv("DS4_TP_DISABLE_FLAG_FOLD") == NULL;
}

static bool ds4_gpu_tp_fold_ctl_ready(void) {
    if (g_tp_fold_ctl) return true;
    g_tp_fold_ctl = [g_device newBufferWithLength:(NSUInteger)DS4_TP_POLL_MAX_SLOTS * 8u
                                          options:MTLResourceStorageModeShared];
    if (!g_tp_fold_ctl) return false;
    memset(g_tp_fold_ctl.contents, 0, (size_t)DS4_TP_POLL_MAX_SLOTS * 8u);
    return true;
}

void ds4_gpu_tp_flag_fold_request(uint32_t layer, uint32_t gate) {
    g_tp_fold_req_active = 0;
    const uint32_t slot = layer * DS4_GPU_TP_GATES_PER_LAYER + gate;
    const uint64_t bytes = tp_gpu_row_bytes(slot);
    static int debug_left = -1;
    if (debug_left < 0) debug_left = getenv("DS4_TP_FOLD_DEBUG") ? 8 : 0;
    if (debug_left > 0) {
        debug_left--;
        fprintf(stderr, "ds4: fold request slot %u ok=%d init=%d cb=%d thr=%d batch=%d flag=%d poll=%d ssd=%d chk=%d vec=%llu\n",
                slot, (int)ds4_gpu_tp_flag_fold_ok(slot, bytes), (int)g_initialized,
                (int)(g_batch_cb != nil), (int)g_tp_thread_running, (int)g_tp_session_batch_mode,
                (int)g_tp_flag_gates, (int)g_tp_poll_gates, (int)g_ssd_streaming_mode,
                (int)(g_tp_check_words != NULL), (unsigned long long)bytes);
    }
    if (!ds4_gpu_tp_flag_fold_ok(slot, bytes) || bytes == 0) return;
    g_tp_fold_req_active = 1;
    g_tp_fold_req_layer = layer;
    g_tp_fold_req_gate = gate;
}

void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn) {
    g_tp_batch_exchange_fn = fn;
}

int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t gate, uint32_t rows) {
    return ds4_gpu_tp_batch_gate_encode_rows(layer, gate, 0, rows);
}

static int ds4_gpu_tp_batch_gate_wait_seq(uint64_t seq, bool coherent, uint32_t role);

static uint8_t g_tp_batch_wait_mode[256];

int ds4_gpu_tp_batch_gate_wait(uint64_t seq) {
    return ds4_gpu_tp_batch_gate_wait_seq(seq, g_tp_batch_wait_mode[seq & 255u] != 0,
                                          DS4_TP_ROLE_BOTH);
}

static uint64_t ds4_gpu_tp_big_gate_kick(uint32_t layer, uint32_t gate, uint32_t rows,
                                         const ds4_gpu_tensor *out_t,
                                         ds4_gpu_tensor *in_t,
                                         uint64_t bytes, uint64_t in_bytes,
                                         uint32_t shape) {
    if (!g_batch_cb) return 0;
    if (!g_tp_thread_running || rows == 0 || (bytes == 0 && in_bytes == 0)) return 0;
    const void *out_ptr = bytes ? ds4_gpu_tensor_contents((ds4_gpu_tensor *)out_t) : NULL;
    void *in_ptr = in_bytes ? ds4_gpu_tensor_contents(in_t) : NULL;
    if ((bytes && !out_ptr) || (in_bytes && !in_ptr)) {
        fprintf(stderr, "ds4: TP big gate needs CPU-visible bounce buffers\n");
        return 0;
    }
    const uint64_t seq = ++g_tp_batch_seq;
    ds4_gpu_close_batch_encoder();
    [g_batch_cb encodeSignalEvent:g_tp_batch_gpu_event value:seq];
    if (g_tp_pf_listener) {
        const uint32_t i = (uint32_t)(seq % DS4_TP_PF_RING);
        g_tp_pf_dep[i] = g_tp_pf_last_wait;
        g_tp_pf_prev[i] = g_tp_pf_last_kick;
        g_tp_pf_kind[i] = (uint8_t)(gate < 2u ? gate : 1u);
        g_tp_pf_rows_of[i] = rows;
        g_tp_pf_last_kick = seq;
        [g_tp_batch_gpu_event notifyListener:g_tp_pf_listener
                                     atValue:seq
                                       block:^(id<MTLSharedEvent> ev, uint64_t value) {
            (void)ev;
            (void)value;
            ds4_gpu_tp_pf_arrived(seq);
        }];
    }
    pthread_mutex_lock(&g_tp_mutex);
    if (g_tp_queue_count >= DS4_GPU_TP_QUEUE) {
        pthread_mutex_unlock(&g_tp_mutex);
        fprintf(stderr, "ds4: TP gate queue overflow\n");
        return 0;
    }
    uint32_t tail = (g_tp_queue_head + g_tp_queue_count) % DS4_GPU_TP_QUEUE;
    g_tp_queue[tail].layer = layer;
    g_tp_queue[tail].gate = gate < 2u ? gate : 1u;
    g_tp_queue[tail].rows = rows;
    g_tp_queue[tail].row0 = 0;
    g_tp_queue[tail].event_arrival = 1u;
    g_tp_queue[tail].seq = seq;
    g_tp_queue[tail].big_out = out_ptr;
    g_tp_queue[tail].big_in = in_ptr;
    g_tp_queue[tail].big_bytes = bytes;
    g_tp_queue[tail].big_in_bytes = in_bytes;
    g_tp_queue[tail].big = 1u;
    g_tp_queue[tail].poll = 0;
    g_tp_queue[tail].coherent = 0;
    g_tp_queue[tail].parts = 0;
    g_tp_queue[tail].shape = shape;
    g_tp_queue[tail].role = DS4_TP_ROLE_BOTH;
    g_tp_queue[tail].tag = 0;
    g_tp_queue_count++;
    if (!g_tp_kick_first) g_tp_kick_first = seq;
    g_tp_kick_last = seq;
    pthread_cond_signal(&g_tp_cond);
    pthread_mutex_unlock(&g_tp_mutex);
    return seq;
}

static int ds4_gpu_tp_release_wait(uint64_t seq) {
    if (!g_tp_batch_cpu_event) return 0;
    const double t0 = ds4_gpu_now_ms();
    for (;;) {
        if (g_tp_batch_cpu_event.signaledValue >= seq) return 1;
        if (__atomic_load_n(&g_tp_failed_flag, __ATOMIC_ACQUIRE) || g_tp_shutdown) return 0;
        const double left = (double)DS4_TP_PREFILL_GATE_WAIT_MS - (ds4_gpu_now_ms() - t0);
        if (left <= 0.0) break;
        const uint64_t slice = left < 20.0 ? (uint64_t)(left + 1.0) : 20u;
        if ([g_tp_batch_cpu_event waitUntilSignaledValue:seq timeoutMS:slice]) return 1;
    }
    fprintf(stderr, "ds4: TP prefill gate waited 60 s for the peer's release (seq %llu)\n",
            (unsigned long long)seq);
    return 0;
}

static int ds4_gpu_tp_pending_block(void) {
    const uint64_t seq = g_tp_pending_release;
    if (seq == 0) return 1;
    if (!g_tp_thread_running) {
        g_tp_pending_release = 0;
        return 1;
    }
    if (!ds4_gpu_tp_release_wait(seq)) return 0;
    g_tp_pending_release = 0;
    if (seq > g_tp_pf_last_wait) g_tp_pf_last_wait = seq;
    return 1;
}

static void ds4_gpu_tp_release_note(void) {
    if (!g_tp_kick_first) return;
    const uint64_t last = g_tp_kick_last;
    for (uint64_t seq = g_tp_kick_first; seq <= last && seq - g_tp_kick_first < DS4_TP_PF_RING; seq++)
        g_tp_pf_dep[(uint32_t)(seq % DS4_TP_PF_RING)] = g_tp_pf_last_wait;
}

static void ds4_gpu_tp_commit_note(void) {
    g_tp_kick_first = 0;
    g_tp_kick_last = 0;
}

static int ds4_gpu_tp_big_gate_wait(uint64_t seq) {
    if (!g_batch_cb || seq == 0) return 0;
    ds4_gpu_close_batch_encoder();
    if (!ds4_gpu_flush_commands()) return 0;
    if (seq > g_tp_pending_release) g_tp_pending_release = seq;
    return 1;
}

int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                               const ds4_gpu_tensor *out_t,
                               ds4_gpu_tensor *in_t,
                               uint64_t bytes, uint32_t shape) {
    return ds4_gpu_tp_big_gate_encode_sizes(layer, rows, out_t, bytes, in_t, bytes, shape);
}

int ds4_gpu_tp_big_gate_encode_sizes(uint32_t layer, uint32_t rows,
                                     const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                     ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                     uint32_t shape) {
    const uint64_t seq = ds4_gpu_tp_big_gate_kick(layer, shape == DS4_TP_BIG_SHAPE_ROW ? 0u : 1u,
                                                  rows, out_t, in_t, out_bytes, in_bytes, shape);
    if (seq == 0) return 0;
    return ds4_gpu_tp_big_gate_wait(seq);
}

int ds4_gpu_tp_big_gate_encode_kind(uint32_t layer, uint32_t gate, uint32_t rows,
                                    const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                    ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                    uint32_t shape) {
    const uint64_t seq = ds4_gpu_tp_big_gate_kick(layer, gate, rows, out_t, in_t,
                                                  out_bytes, in_bytes, shape);
    if (seq == 0) return 0;
    return ds4_gpu_tp_big_gate_wait(seq);
}

uint64_t ds4_gpu_tp_big_gate_publish_sizes(uint32_t layer, uint32_t rows,
                                           const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                           ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                           uint32_t shape) {
    return ds4_gpu_tp_big_gate_kick(layer, shape == DS4_TP_BIG_SHAPE_ROW ? 0u : 1u, rows,
                                    out_t, in_t, out_bytes, in_bytes, shape);
}

uint64_t ds4_gpu_tp_big_gate_publish_kind(uint32_t layer, uint32_t gate, uint32_t rows,
                                          const ds4_gpu_tensor *out_t, uint64_t out_bytes,
                                          ds4_gpu_tensor *in_t, uint64_t in_bytes,
                                          uint32_t shape) {
    return ds4_gpu_tp_big_gate_kick(layer, gate, rows, out_t, in_t, out_bytes, in_bytes, shape);
}

int ds4_gpu_tp_big_gate_wait_seq(uint64_t seq) {
    return ds4_gpu_tp_big_gate_wait(seq);
}

int ds4_gpu_tp_pending_release_block(void) {
    return ds4_gpu_tp_pending_block();
}

static pthread_t g_queue_keepalive_thread;
static volatile int g_queue_keepalive_running;
static int g_queue_keepalive_stop;

static void ds4_gpu_queue_keepalive_start(void);

static void ds4_gpu_queue_keepalive_stop_thread(void) {
    if (!g_queue_keepalive_running) return;
    __atomic_store_n(&g_queue_keepalive_stop, 1, __ATOMIC_RELEASE);
    pthread_join(g_queue_keepalive_thread, NULL);
    g_queue_keepalive_running = 0;
}

int ds4_gpu_tp_failed(void) {
    if (__atomic_load_n(&g_tp_failed_flag, __ATOMIC_ACQUIRE)) return 1;
    if (g_tp_thread_running && !g_tp_shutdown) {
        int is_batch = 0;
        const uint32_t seq = ds4_gpu_tp_coherent_timed_out_seq(&is_batch);
        if (seq) {
            if (!__atomic_exchange_n(&g_tp_failed_flag, 1, __ATOMIC_SEQ_CST))
                fprintf(stderr, "ds4: TP coherent %sgate wait timed out (seq %u)\n",
                        is_batch ? "batch " : "", seq);
            ds4_gpu_tp_abort_coherent_waits();
            return 1;
        }
    }
    return 0;
}

int ds4_gpu_wait_selected_readback_ready(uint64_t event_value, const char *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (event_value == 0) return 0;

    if (@available(macOS 12.0, *)) {
        if (!g_selected_readback_event) return 0;

        const char *what = label ? label : "selected-id readback";
        const BOOL signaled =
            [g_selected_readback_event waitUntilSignaledValue:event_value timeoutMS:60000];
        if (!signaled) {
            fprintf(stderr, "ds4: timeout waiting for Metal shared event in %s\n", what);
            return 0;
        }
        return 1;
    }

    fprintf(stderr, "ds4: selected-id overlap requires MTLSharedEvent support\n");
    return 0;
}

int ds4_gpu_end_commands(void) {
    if (ds4_gpu_held_refuses("a commit")) return 0;
    if (g_batch_cb && g_batch_hold && g_batch_hold_depth > 0) {
        g_batch_hold_depth--;
        return 1;
    }
    if (!g_batch_cb) {
        ds4_gpu_parallel_ffn_reset_state(YES);
        return 0;
    }
    ds4_gpu_parallel_ffn_reset_state(YES);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            g_stream_expert_cache_owned_seq = g_stream_expert_cache_batch_seq;
            g_stream_expert_cache_batch_seq = 0;
            const int ok = ds4_gpu_m4_commit_current(YES, NO, nil, 0u, "command batch");
            ds4_gpu_tp_profile_gpu_tail();
            return ok;
        }
    }
#endif
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    g_stream_expert_cache_owned_seq = g_stream_expert_cache_batch_seq;
    g_stream_expert_cache_batch_seq = 0;
    const int ok = ds4_gpu_finish_command_buffer(cb, 1, "command batch");
    ds4_gpu_tp_profile_gpu_tail();
    static int busy_print = -1;
    if (busy_print < 0) busy_print = getenv("DS4_METAL_GPU_BUSY_PRINT") != NULL;
    if (busy_print) fprintf(stderr, "ds4: gpu busy %.3f ms\n", ds4_gpu_take_busy_ms());
    return ok;
}

static id<MTLCommandBuffer> g_seg_cb[DS4_GPU_SEGMENTS_MAX];
static BOOL g_seg_has_work[DS4_GPU_SEGMENTS_MAX];
static id<MTLEvent> g_seg_event[DS4_GPU_SEGMENTS_MAX];
static uint64_t g_seg_base;
static uint32_t g_seg_n, g_seg_cur;
#define DS4_GPU_SEGMENT_END_STEP (1u << 20)

static id<MTLCommandBuffer> ds4_gpu_segment_new_cb(uint32_t k) {
    if (k == 0) return ds4_gpu_new_command_buffer();
    ds4_gpu_session_residency_commit();
    return [g_seg_queue[k] commandBuffer];
}

static void ds4_gpu_segment_queue_sets(uint32_t k) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (![g_seg_queue[k] respondsToSelector:@selector(addResidencySet:)]) return;
        pthread_mutex_lock(&g_model_residency_mu);
        if (g_model_residency_set && g_model_residency_added_to_queue &&
            !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) && !g_seg_queue_model_set[k]) {
            [g_seg_queue[k] addResidencySet:g_model_residency_set];
            g_seg_queue_model_set[k] = 1;
        }
        pthread_mutex_unlock(&g_model_residency_mu);
        pthread_mutex_lock(&g_session_residency_mu);
        if (g_session_residency_set && g_session_residency_added_to_queue &&
            !__atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE) && !g_seg_queue_session_set[k]) {
            [g_seg_queue[k] addResidencySet:g_session_residency_set];
            g_seg_queue_session_set[k] = 1;
        }
        pthread_mutex_unlock(&g_session_residency_mu);
    }
#else
    (void)k;
#endif
}

int ds4_gpu_segments_begin(uint32_t n) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n < 2u || n > DS4_GPU_SEGMENTS_MAX || g_seg_n || !g_batch_cb || g_tape_rec || g_timeline_enabled ||
        g_held_encoding ||
        g_batch_hold || g_ssd_streaming_mode || g_verify_conc || g_batch_encoder_concurrent) return 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            if (!ds4_gpu_m4_commit_current(YES, NO, nil, 0u, "m4->segments")) return 0;
            g_batch_cb = ds4_gpu_new_command_buffer();
            g_batch_has_work = NO;
            if (!g_batch_cb) return 0;
        }
    }
#endif
    ds4_gpu_session_residency_commit();
    for (uint32_t k = 0; k < n; k++) {
        if (k > 0 && !g_seg_queue[k]) {
            g_seg_queue[k] = [g_device newCommandQueue];
            if (!g_seg_queue[k]) return 0;
            ds4_gpu_configure_queue_priority(g_seg_queue[k], 0);
        }
        if (k > 0) ds4_gpu_segment_queue_sets(k);
        if (!g_seg_event[k] && !(g_seg_event[k] = [g_device newEvent])) return 0;
    }
    ds4_gpu_close_batch_encoder();
    ds4_gpu_parallel_ffn_reset_state(YES);
    g_seg_cb[0] = g_batch_cb;
    g_seg_has_work[0] = g_batch_has_work;
    for (uint32_t k = 1; k < n; k++) {
        g_seg_cb[k] = ds4_gpu_segment_new_cb(k);
        g_seg_has_work[k] = NO;
        if (!g_seg_cb[k]) {
            for (uint32_t j = 1; j < k; j++) g_seg_cb[j] = nil;
            return 0;
        }
    }
    g_seg_n = n;
    g_seg_cur = 0;
    return 1;
}

int ds4_gpu_segment_use(uint32_t k) {
    if (k >= g_seg_n) return 0;
    if (k == g_seg_cur) return g_batch_cb != nil;
    ds4_gpu_close_batch_encoder();
    ds4_gpu_parallel_ffn_reset_state(YES);
    g_seg_cb[g_seg_cur] = g_batch_cb;
    g_seg_has_work[g_seg_cur] = g_batch_has_work;
    g_batch_cb = g_seg_cb[k];
    g_batch_has_work = g_seg_has_work[k];
    g_seg_cur = k;
    return g_batch_cb != nil;
}

int ds4_gpu_segment_signal(uint32_t k, uint32_t step) {
    if (step >= DS4_GPU_SEGMENT_END_STEP || !ds4_gpu_segment_use(k)) return 0;
    ds4_gpu_close_batch_encoder();
    [g_batch_cb encodeSignalEvent:g_seg_event[k] value:g_seg_base + step + 1u];
    return 1;
}

int ds4_gpu_segment_wait(uint32_t k, uint32_t step) {
    if (k == 0 || step >= DS4_GPU_SEGMENT_END_STEP || !ds4_gpu_segment_use(k)) return 0;
    ds4_gpu_close_batch_encoder();
    [g_batch_cb encodeWaitForEvent:g_seg_event[k - 1u] value:g_seg_base + step + 1u];
    return 1;
}

int ds4_gpu_segments_flush(void) {
    if (!g_seg_n) return 0;
    ds4_gpu_close_batch_encoder();
    ds4_gpu_parallel_ffn_reset_state(YES);
    g_seg_cb[g_seg_cur] = g_batch_cb;
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();
    int ok = 1;
    for (uint32_t k = 0; k < g_seg_n; k++) {
        [g_seg_cb[k] commit];
        g_engine_commits++;
        ds4_gpu_track_pending_cb(g_seg_cb[k]);
        if (k == 0u) ds4_gpu_note_batch_commit(g_seg_cb[k], "segment");
        else ds4_gpu_note_commit(g_seg_cb[k], "segment");
        g_seg_cb[k] = ds4_gpu_segment_new_cb(k);
        g_seg_has_work[k] = NO;
        if (!g_seg_cb[k]) ok = 0;
    }
    ds4_gpu_tp_commit_note();
    g_batch_cb = g_seg_cb[g_seg_cur];
    g_batch_has_work = NO;
    return ok;
}

int ds4_gpu_segments_end(void) {
    if (!g_seg_n) return 0;
    const uint64_t end = g_seg_base + DS4_GPU_SEGMENT_END_STEP;
    int ok = 1;
    for (uint32_t k = 1; k < g_seg_n; k++) {
        if (!ds4_gpu_segment_use(k)) { ok = 0; continue; }
        ds4_gpu_close_batch_encoder();
        [g_batch_cb encodeSignalEvent:g_seg_event[k] value:end];
    }
    if (!ds4_gpu_segment_use(0)) ok = 0;
    ds4_gpu_close_batch_encoder();
    ds4_gpu_parallel_ffn_reset_state(YES);
    g_seg_cb[0] = g_batch_cb;
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();
    for (uint32_t k = 0; k < g_seg_n; k++) {
        if (!g_seg_cb[k]) { ok = 0; continue; }
        [g_seg_cb[k] commit];
        g_engine_commits++;
        ds4_gpu_track_pending_cb(g_seg_cb[k]);
        if (k == 0u) ds4_gpu_note_batch_commit(g_seg_cb[k], "segment");
        else ds4_gpu_note_commit(g_seg_cb[k], "segment");
        g_seg_cb[k] = nil;
    }
    ds4_gpu_tp_commit_note();
    g_batch_cb = ds4_gpu_new_command_buffer();
    g_batch_has_work = NO;
    if (!g_batch_cb) ok = 0;
    for (uint32_t k = 1; ok && k < g_seg_n; k++)
        [g_batch_cb encodeWaitForEvent:g_seg_event[k] value:end];
    g_seg_n = 0;
    g_seg_cur = 0;
    g_seg_base = end + 1u;
    return ok;
}

void ds4_gpu_segments_abort(void) {
    if (!g_seg_n) return;
    (void)ds4_gpu_segment_use(0);
    ds4_gpu_close_batch_encoder();
    for (uint32_t k = 1; k < g_seg_n; k++) g_seg_cb[k] = nil;
    g_seg_cb[0] = nil;
    g_batch_tp_count = 0u;
    g_seg_n = 0;
    g_seg_cur = 0;
    g_seg_base += DS4_GPU_SEGMENT_END_STEP + 1u;
}

int ds4_gpu_batch_hold_begin(void) {
    if (ds4_gpu_held_refuses("a held batch") || (!g_batch_cb && !ds4_gpu_begin_commands())) return 0;
    g_batch_hold = 1;
    g_batch_hold_depth = 0;
    return 1;
}

int ds4_gpu_batch_hold_end(int wait) {
    if (ds4_gpu_held_refuses("a commit")) return 0;
    const int depth = g_batch_hold_depth;
    g_batch_hold = 0;
    g_batch_hold_depth = 0;
    if (!g_batch_cb) return 0;
    if (depth != 0) {
        (void)ds4_gpu_end_commands();
        return 0;
    }
    if (wait) return ds4_gpu_end_commands();
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!ds4_gpu_tp_pending_block()) return 0;
    ds4_gpu_tp_release_note();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            if (!ds4_gpu_m4_commit_current(NO, NO, nil, 0u, "batch hold")) return 0;
            g_batch_nowait_outstanding = YES;
            return 1;
        }
    }
#endif
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    ds4_gpu_note_engine_activity();
    [cb commit];
    g_engine_commits++;
    ds4_gpu_track_pending_cb(cb);
    ds4_gpu_tp_commit_note();
    ds4_gpu_note_batch_commit(cb, "batch");
    ds4_gpu_stream_expert_cache_note_batch_committed();
    g_batch_nowait_outstanding = YES;
    return 1;
}

int ds4_gpu_wait_committed(void) {
    if ((!g_initialized && !ds4_gpu_init()) || ds4_gpu_held_refuses("a wait")) return 0;
    if (g_batch_cb) return ds4_gpu_end_commands();
    BOOL has_m4 = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        has_m4 = g_m4_has_pending;
    }
#endif
    if ([g_pending_cbs count] != 0 || has_m4)
        return ds4_gpu_wait_pending_command_buffers("wait committed");
    return 1;
}

int ds4_gpu_synchronize(void) {
    if ((!g_initialized && !ds4_gpu_init()) || ds4_gpu_held_refuses("a wait")) return 0;
    if (g_batch_cb) return ds4_gpu_end_commands();
    ds4_gpu_parallel_ffn_reset_state(YES);
    BOOL has_m4 = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        has_m4 = g_m4_has_pending;
    }
#endif
    if ([g_pending_cbs count] != 0 || has_m4) {
        int ok = ds4_gpu_wait_pending_command_buffers("synchronize");
        ds4_gpu_release_transient_array(g_transient_buffers);
        ds4_gpu_model_buffer_cache_maybe_evict("synchronize");
        return ok;
    }

    id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
    if (!cb) return 0;
    return ds4_gpu_finish_command_buffer(cb, 1, "synchronize");
}

static void core_moe_release_scratch(void);
static void core_hm_attention_release_scratch(void);
static void core_matmul_release_scratch(void);
static void core_indexer_release_scratch(void);
static void core_dflash_release_scratch(void);
static void qwen4_batch_release_scratch(void);
static void ergo_metal_release_scratch(void);
static void hy4_metal_release_scratch(void);
static void m5_metal_release_scratch(void);
static void glm53_metal_release_scratch(void);

static void (*g_gpu_cleanup_test_hook)(void);

void ds4_gpu_set_cleanup_test_hook(void (*fn)(void)) {
    g_gpu_cleanup_test_hook = fn;
}

void ds4_gpu_cleanup(void) {
    if (g_gpu_cleanup_test_hook) g_gpu_cleanup_test_hook();
    ds4_gpu_narrow_forget(NULL);
    if (!g_initialized) return;
    ds4_gpu_queue_keepalive_stop_thread();
    ds4_gpu_activity_assertion_end();

    @autoreleasepool {
        ds4_gpu_pipeline_fast_caches_reset();
        ds4_gpu_decode_pipeline_fast_cache_reset();
        ds4_gpu_parallel_ffn_reset_state(YES);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (g_m4_active) {
                (void)ds4_gpu_m4_commit_current(YES, NO, nil, 0u, "cleanup");
            }
        }
#endif
        if (g_batch_cb) {
            (void)ds4_gpu_tp_pending_block();
            ds4_gpu_tp_release_note();
            ds4_gpu_close_batch_encoder();
            [g_batch_cb commit];
            ds4_gpu_tp_commit_note();
            [g_batch_cb waitUntilCompleted];
            g_batch_cb = nil;
            if (g_stream_expert_cache_batch_seq > g_stream_expert_cache_done_seq) {
                g_stream_expert_cache_done_seq = g_stream_expert_cache_batch_seq;
            }
            g_stream_expert_cache_batch_seq = 0;
        }
        (void)ds4_gpu_wait_pending_command_buffers("cleanup");
        if (ds4_gpu_stream_expert_timing_summary_enabled() &&
            getenv("DS4_METAL_MEMORY_REPORT") == NULL) {
            ds4_gpu_print_memory_report("at cleanup");
        }
        g_selected_readback_event = nil;
        g_selected_readback_event_value = 0;
        ds4_gpu_release_transient_array(g_transient_buffers);
        ds4_gpu_stream_expert_cache_clear_all(1);
        ds4_gpu_stream_expert_pread_pool_shutdown();
        ds4_gpu_ssd_prefill_stage_release();
        ds4_gpu_ssd_io_shutdown();
        ds4_gpu_stream_residency_release();
        for (uint32_t layer = 0; layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; layer++) {
            g_stream_compact_gate_addr_buffers[layer] = nil;
            g_stream_compact_up_addr_buffers[layer] = nil;
            g_stream_compact_down_addr_buffers[layer] = nil;
            g_stream_compact_selected_buffers[layer] = nil;
            g_stream_selected_id_buffers[layer] = nil;
        }
    ds4_core_elementwise_pipelines_cleanup();
    ds4_core_moe_pipelines_cleanup();
    ds4_core_norm_cleanup();
    ds4_metal_dsv4_pipelines_cleanup();
        g_use_core_head_rms_norm_rope_tail_pipeline = false;
    ds4_core_hc_pipelines_cleanup();
        g_core_hc_producer_pre_norm_pipeline = nil;
        g_moe_table_q4_pair_up_encoder = nil;
    ds4_core_rope_cleanup();
    ds4_core_attention_pipelines_cleanup();
        g_core_hc_producer_last_completion = nil;
        g_core_hc_producer_last_mix_buffer = nil;
        g_core_hc_producer_last_mix_offset = 0;
        [g_core_completion_cache removeAllObjects];
        g_core_completion_cache = nil;
    ds4_core_moe_pair_pipelines_cleanup();
    ds4_metal_glm53_pipelines_cleanup();
    g_shader_family_mask = DS4_SHF_ALL;
    g_shader_feature_mask = DS4_SHADER_FEAT_ALL;
    snprintf(g_shader_arch_name, sizeof(g_shader_arch_name), "all");
        g_flash_attn_mask_buffer = nil;
        g_flash_attn_zero_mask_buffer = nil;
        g_flash_attn_pad_buffer = nil;
        g_flash_attn_tmp_buffer = nil;
        g_flash_attn_blk_buffer = nil;
        ds4_gpu_clear_zero_prefix_prefill_mask_cache();
        g_flash_attn_ring_buffer = nil;
        g_flash_attn_kv_buffer = nil;
        g_flash_attn_q_buffer = nil;
        g_glm_flash_attn_mask_buffer = nil;
        g_compressor_pool_kv_buffer = nil;
        g_compressor_pool_score_buffer = nil;
        g_compressor_pool_score_cont_buffer = nil;
        g_compressor_pool_softmax_buffer = nil;
        g_compressor_pool_product_buffer = nil;
        g_compressor_store_ape_buffer = nil;
        g_compressor_store_score_buffer = nil;
        g_embed_rows_buffer = nil;
        g_router_selection_buffer = nil;
        g_router_weight_sum_buffer = nil;
        g_indexer_head_scores_buffer = nil;
        g_indexer_topk_buffer = nil;
        g_topk_select_buffer = nil;
        g_topk_select_bytes = 0;
        g_topk_select_parity = 0;
        g_topk_select_rows = 0;
        g_indexed_topk_buffer = nil;
        g_stream_expert_validate_status_buffer = nil;
        g_f16_round_scratch_buffer = nil;
        g_q8_prefill_scratch_buffer = nil;
        g_qwen4_conv_halo_buffer = nil;
        g_qwen4_conv_halo_bytes = 0;
        g_raw_store_round_buffer = nil;
        g_moe_gate_scratch_buffer = nil;
        g_moe_down_scratch_buffer = nil;
        g_moe_id_map_buffer = nil;
        g_moe_packed_rhs_buffer = nil;
        g_moe_packed_rhs_bytes = 0;
        g_moe_q4_gate_slots_buffer = nil;
        g_moe_q4_up_slots_buffer = nil;
        g_moe_q4_down_slots_buffer = nil;
        g_attn_out_group_ids_buffer = nil;
        g_model_fd = -1;
        g_model_map_ptr = NULL;
        g_model_primary_map_ptr = NULL;
        g_model_map_size = 0;
        g_model_mapped_offset = 0;
        g_model_mapped_size = 0;
        g_model_mapped_max_tensor_bytes = 0;
        core_moe_release_scratch();
        core_hm_attention_release_scratch();
        core_matmul_release_scratch();
        core_indexer_release_scratch();
        core_dflash_release_scratch();
        qwen4_batch_release_scratch();
        ergo_metal_release_scratch();
        hy4_metal_release_scratch();
        m5_metal_release_scratch();
        glm53_metal_release_scratch();
        ds4_gpu_tensor_tracking_reset();
        g_flash_attn_mask_bytes = 0;
        g_flash_attn_zero_mask_bytes = 0;
        g_flash_attn_pad_bytes = 0;
        g_flash_attn_tmp_bytes = 0;
        g_flash_attn_blk_bytes = 0;
        g_flash_attn_ring_bytes = 0;
        g_flash_attn_kv_bytes = 0;
        g_flash_attn_q_bytes = 0;
        g_glm_flash_attn_mask_bytes = 0;
        g_glm_flash_attn_mask_valid = 0;
        g_glm_flash_attn_mask_pos0 = 0;
        g_glm_flash_attn_mask_tokens = 0;
        g_glm_flash_attn_mask_cache_len = 0;
        g_compressor_pool_kv_bytes = 0;
        g_compressor_pool_score_bytes = 0;
        g_compressor_pool_score_cont_bytes = 0;
        g_compressor_pool_softmax_bytes = 0;
        g_compressor_pool_product_bytes = 0;
        g_compressor_store_ape_bytes = 0;
        g_compressor_store_score_bytes = 0;
        g_embed_rows_bytes = 0;
        g_router_selection_bytes = 0;
        g_router_weight_sum_bytes = 0;
        g_indexer_head_scores_bytes = 0;
        g_indexer_topk_bytes = 0;
        g_indexed_topk_bytes = 0;
        g_f16_round_scratch_bytes = 0;
        g_q8_prefill_scratch_bytes = 0;
        g_raw_store_round_bytes = 0;
        g_moe_gate_scratch_bytes = 0;
        g_moe_down_scratch_bytes = 0;
        g_moe_id_map_bytes = 0;
        g_moe_q4_gate_slots_bytes = 0;
        g_moe_q4_up_slots_bytes = 0;
        g_moe_q4_down_slots_bytes = 0;
        g_attn_out_group_ids_bytes = 0;
        g_model_wrap_count = 0;
        g_model_wrap_bytes = 0;
        g_model_wrap_max_bytes = 0;
        g_model_buffer_cache_bytes = 0;
        g_model_buffer_cache_evictions = 0;
        g_model_buffer_cache_over_limit = 0;
        ds4_gpu_m4_shutdown();
        ds4_gpu_model_residency_clear();
        g_model_residency_clear_count = 0;
        g_model_residency_append_count = 0;
        ds4_gpu_session_residency_clear();
        ds4_gpu_model_views_clear();
        for (uint32_t k = 0; k < DS4_GPU_SEGMENTS_MAX; k++) {
            g_seg_cb[k] = nil;
            g_seg_has_work[k] = NO;
            g_seg_event[k] = nil;
            g_seg_queue[k] = nil;
            g_seg_queue_model_set[k] = 0;
            g_seg_queue_session_set[k] = 0;
        }
        g_seg_n = 0;
        g_seg_cur = 0;
        __atomic_store_n(&g_residency_sets_off_queue, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_distributed_residency, 0, __ATOMIC_RELEASE);
        ds4_gpu_m4_mark_ext_res_dirty();
        __atomic_store_n(&g_residency_renew_count, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_queue_keepwarm_commits, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_last_engine_batch_ns, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_pending_cbs_inflight, 0, __ATOMIC_RELEASE);
        pthread_mutex_lock(&g_pipeline_cache_mu);
        [g_pipeline_cache removeAllObjects];
        g_pipeline_cache = nil;
        pthread_mutex_unlock(&g_pipeline_cache_mu);
        [g_q4_expert_layer_residency_cache removeAllObjects];
        g_q4_expert_layer_residency_cache = nil;
        [g_q4_expert_table_cache removeAllObjects];
        g_q4_expert_table_cache = nil;
        [g_model_buffer_cache removeAllObjects];
        g_model_buffer_cache = nil;
        g_transient_buffers = nil;
        g_inflight_transient_buffers = nil;
        g_pending_cbs = nil;
        pthread_mutex_lock(&g_recent_mutex);
        for (uint32_t i = 0; i < DS4_RECENT_CBS; i++) {
            g_recent_cbs[i] = nil;
            g_recent_what[i] = NULL;
        }
        g_recent_next = 0;
        memset(g_recent_desc_ptrs, 0, sizeof(g_recent_desc_ptrs));
        memset(g_recent_desc, 0, sizeof(g_recent_desc));
        g_recent_desc_next = 0;
        pthread_mutex_unlock(&g_recent_mutex);
        g_batch_tp_count = 0u;
        g_tp_coherent_calibrated_spins = 0;
        g_library = nil;
        g_queue = nil;
        g_device = nil;
        g_initialized = 0;
    }
}

static int ds4_gpu_encode_get_rows_2b(
        id<MTLCommandBuffer> cb,
        id<MTLComputePipelineState> pipeline,
        id<MTLBuffer>        weight,
        NSUInteger           weight_offset,
        id<MTLBuffer>        tokens,
        NSUInteger           tokens_offset,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_vocab,
        uint32_t             n_tokens,
        uint32_t             n_embd);

static int ds4_gpu_quant_row_bytes(
        uint32_t  type,
        uint32_t  n_embd,
        uint64_t *row_bytes_out) {
    if (!row_bytes_out || n_embd == 0) return 0;
    switch (type) {
    case DS4_METAL_TENSOR_Q8_0:
        *row_bytes_out = (((uint64_t)n_embd + 31u) / 32u) * 34u;
        return 1;
    case DS4_METAL_TENSOR_Q4_0:
        *row_bytes_out = (((uint64_t)n_embd + 31u) / 32u) * 18u;
        return 1;
    case DS4_METAL_TENSOR_Q4_K:
        if ((n_embd % 256u) != 0) return 0;
        *row_bytes_out = ((uint64_t)n_embd / 256u) * 144u;
        return 1;
    case DS4_METAL_TENSOR_Q5_K:
        if ((n_embd % 256u) != 0) return 0;
        *row_bytes_out = ((uint64_t)n_embd / 256u) * 176u;
        return 1;
    case DS4_METAL_TENSOR_Q6_K:
        if ((n_embd % 256u) != 0) return 0;
        *row_bytes_out = ((uint64_t)n_embd / 256u) * 210u;
        return 1;
    default:
        return 0;
    }
}

static int ds4_gpu_encode_repeat_hc_embedding(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        rows,
        NSUInteger           rows_offset,
        id<MTLBuffer>        out,
        NSUInteger           out_offset,
        uint32_t             n_tokens,
        uint32_t             n_embd,
        uint32_t             n_hc);

static int ds4_gpu_embed_tokens_hc_2b(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *rows,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc,
        int                     bf16);

int ds4_gpu_add_weight_map(const void *map, uint64_t size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!map || size == 0 || (size % (uint64_t)getpagesize()) != 0) return 0;
    @autoreleasepool {
        for (uint32_t i = 0; i < g_model_view_count; i++) {
            if (g_model_views[i].model_map == map && g_model_views[i].model_size == size &&
                g_model_views[i].model_offset == 0 && g_model_views[i].bytes >= size) return 1;
        }
        uint64_t mapped = 0;
        return ds4_gpu_add_model_view_range(map, size, 0, size, size, false, &mapped);
    }
}

int ds4_gpu_keep_weight_map_resident(const void *map, uint64_t size, uint64_t reserve_bytes,
                                     uint64_t *resident_bytes, uint64_t *limit_bytes) {
    *resident_bytes = *limit_bytes = 0;
    if (!g_initialized && !ds4_gpu_init()) return DS4_GPU_KEEP_NO_SET;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            pthread_mutex_lock(&g_model_residency_mu);
            id set = g_model_residency_set;
            if (!set) {
                pthread_mutex_unlock(&g_model_residency_mu);
                return DS4_GPU_KEEP_NO_SET;
            }
            for (uint32_t i = 0; i < g_model_view_count; i++) {
                id<MTLBuffer> b = g_model_views[i].buffer;
                if (![set containsAllocation:b]) continue;
                if (g_model_views[i].model_map == map && g_model_views[i].model_size == size) {
                    pthread_mutex_unlock(&g_model_residency_mu);
                    return DS4_GPU_KEEP_RESIDENT;
                }
            }
            uint64_t kept = 0;
            ds4_gpu_model_views_bytes(set, NULL, &kept);
            pthread_mutex_lock(&g_session_residency_mu);
            kept += g_session_residency_bytes > reserve_bytes ? g_session_residency_bytes : reserve_bytes;
            pthread_mutex_unlock(&g_session_residency_mu);
            *limit_bytes = ds4_gpu_resident_limit();
            *resident_bytes = kept + size;
            int kept_view = DS4_GPU_KEEP_TOO_BIG;
            if (*resident_bytes <= *limit_bytes) {
                kept_view = DS4_GPU_KEEP_NO_VIEW;
                (void)ds4_gpu_add_weight_map(map, size);
                for (uint32_t i = 0; i < g_model_view_count; i++) {
                    if (g_model_views[i].model_map != map || g_model_views[i].model_size != size) continue;
                    [set addAllocation:g_model_views[i].buffer];
                    kept_view = DS4_GPU_KEEP_RESIDENT;
                }
                if (kept_view == DS4_GPU_KEEP_RESIDENT) {
                    [set commit];
                    [set requestResidency];
                    g_model_residency_count = g_model_view_count;
                }
            }
            pthread_mutex_unlock(&g_model_residency_mu);
            if (kept_view == DS4_GPU_KEEP_RESIDENT) {
                ds4_gpu_model_residency_maybe_leave_queues();
            }
            return kept_view;
        }
    }
#endif
    (void)map; (void)size; (void)reserve_bytes;
    return DS4_GPU_KEEP_NO_SET;
}

int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || model_size == 0) return 0;
    if (map_offset > model_size || map_size == 0 || map_size > model_size - map_offset) return 0;
    max_tensor_bytes = ds4_gpu_effective_model_max_tensor_bytes(map_size, max_tensor_bytes);

    @autoreleasepool {
        if (g_model_map_ptr == model_map &&
            g_model_map_size == model_size &&
            g_model_mapped_offset == map_offset &&
            g_model_mapped_size == map_size &&
            g_model_mapped_max_tensor_bytes == max_tensor_bytes) {
            return 1;
        }

        int incoming_map_already_viewed = 0;
        for (uint32_t i = 0; i < g_model_view_count; i++) {
            if (g_model_views[i].model_map == model_map) {
                incoming_map_already_viewed = 1;
                if (g_model_views[i].model_size == model_size &&
                    map_offset >= g_model_views[i].model_offset &&
                    map_offset + map_size <= g_model_views[i].model_offset + g_model_views[i].bytes) {
                    return 1;
                }
            }
        }

        const uint32_t prev_count = g_model_view_count;
        int has_residency_set = 0;
#if TARGET_OS_OSX
        if (@available(macOS 15.0, *)) {
            pthread_mutex_lock(&g_model_residency_mu);
            has_residency_set = g_model_residency_set != nil;
            pthread_mutex_unlock(&g_model_residency_mu);
        }
#endif
        const int incremental = ds4_gpu_model_residency_can_append(
                ds4_gpu_incremental_model_residency_enabled(),
                has_residency_set,
                prev_count,
                g_model_primary_map_ptr,
                model_map,
                incoming_map_already_viewed);
        if (!incremental) {
            ds4_gpu_model_residency_clear();
        }
        const uint32_t first_view = incremental ? prev_count : 0u;
        if (!ds4_gpu_map_model_views(model_map, model_size, map_offset, map_size, max_tensor_bytes, first_view)) {
            if (incremental) {
                ds4_gpu_model_views_rollback_tail(prev_count);
            } else {
                ds4_gpu_model_residency_clear();
                ds4_gpu_model_views_rollback_tail(prev_count);
            }
            return 0;
        }
        if (prev_count == 0u) {
            g_model_primary_map_ptr = model_map;
        }
        g_model_map_ptr = model_map;
        g_model_map_size = model_size;
        g_model_mapped_offset = map_offset;
        g_model_mapped_size = map_size;
        g_model_mapped_max_tensor_bytes = max_tensor_bytes;
        if (ds4_gpu_model_map_log_enabled()) {
            fprintf(stderr,
                    "ds4: Metal mapped mmaped model as %u overlapping shared buffers\n",
                    g_model_view_count);
        }
        return 1;
    }
}

static int ds4_gpu_model_views_cover_spans(
        const void     *model_map,
        uint64_t        model_size,
        const uint64_t *offsets,
        const uint64_t *sizes,
        uint32_t        count);

int ds4_gpu_set_model_map_spans(
        const void *model_map,
        uint64_t model_size,
        const uint64_t *offsets,
        const uint64_t *sizes,
        uint32_t count,
        uint64_t max_tensor_bytes) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || model_size == 0 || !offsets || !sizes || count == 0) return 0;
    if (count == 1 && !g_ssd_streaming_mode) {
        return ds4_gpu_set_model_map_range(model_map,
                                           model_size,
                                           offsets[0],
                                           sizes[0],
                                           max_tensor_bytes);
    }
    if (ds4_gpu_model_views_cover_spans(model_map, model_size, offsets, sizes, count)) {
        return 1;
    }

    @autoreleasepool {
        const double t0 = ds4_gpu_now_ms();
        max_tensor_bytes = ds4_gpu_effective_model_max_tensor_bytes(model_size, max_tensor_bytes);

        ds4_gpu_model_residency_clear();
        if (g_ssd_streaming_mode) ds4_gpu_model_views_remove_map(model_map);
        else ds4_gpu_model_views_clear();

        uint64_t mapped_total = 0;
        uint64_t first_offset = UINT64_MAX;
        for (uint32_t i = 0; i < count; i++) {
            if (offsets[i] > model_size || sizes[i] == 0 || sizes[i] > model_size - offsets[i]) {
                fprintf(stderr, "ds4: Metal model span %u is outside the GGUF mapping\n", i);
                ds4_gpu_model_residency_clear();
                ds4_gpu_model_views_clear();
                return 0;
            }
            if (offsets[i] < first_offset) first_offset = offsets[i];
            uint64_t effective_max = max_tensor_bytes;
            if (effective_max > sizes[i]) effective_max = sizes[i];
            if (!ds4_gpu_add_model_view_range(model_map,
                                              model_size,
                                              offsets[i],
                                              sizes[i],
                                              effective_max,
                                              true,
                                              &mapped_total)) {
                ds4_gpu_model_residency_clear();
                ds4_gpu_model_views_clear();
                return 0;
            }
        }
        if (!ds4_gpu_finish_model_views_from(t0, mapped_total, first_offset, 0u)) {
            ds4_gpu_model_residency_clear();
            ds4_gpu_model_views_clear();
            return 0;
        }
        g_model_primary_map_ptr = model_map;
        g_model_map_ptr = model_map;
        g_model_map_size = model_size;
        g_model_mapped_offset = first_offset == UINT64_MAX ? 0 : first_offset;
        g_model_mapped_size = mapped_total;
        g_model_mapped_max_tensor_bytes = max_tensor_bytes;
        if (ds4_gpu_model_map_log_enabled()) {
            fprintf(stderr,
                    "ds4: Metal mapped mmaped model as %u disjoint shared buffers across %u tensor spans\n",
                    g_model_view_count,
                    count);
        }
        return 1;
    }
}

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    return ds4_gpu_set_model_map_range(model_map, model_size, 0, model_size, 0);
}

int ds4_gpu_set_model_fd(int fd) {
    g_model_fd = fd;
    return 1;
}

static int ds4_gpu_model_views_cover_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    size) {
    if (!model_map || model_size == 0 || size == 0 ||
        offset > model_size || size > model_size - offset) {
        return 0;
    }
    const uint64_t end = offset + size;
    return ds4_gpu_model_view_find(model_map, model_size, offset, end) != UINT32_MAX ? 1 : 0;
}

static int ds4_gpu_model_views_cover_spans(
        const void     *model_map,
        uint64_t        model_size,
        const uint64_t *offsets,
        const uint64_t *sizes,
        uint32_t        count) {
    if (!offsets || !sizes || count == 0) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!ds4_gpu_model_views_cover_range(model_map,
                                             model_size,
                                             offsets[i],
                                             sizes[i])) {
            return 0;
        }
    }
    return 1;
}

int ds4_gpu_set_model_fd_for_map(int fd, const void *model_map) {
    (void)fd;
    (void)model_map;
    return 1;
}

static void ds4_gpu_model_range_caller(void) {
    static int said;
    if (said++) return;
    void *frames[16];
    const int n = backtrace(frames, 16);
    fprintf(stderr, "ds4: the uncovered model range was asked from:");
    for (int i = 1; i < n; i++)
        fprintf(stderr, " 0x%llx", (unsigned long long)((uintptr_t)frames[i] - (uintptr_t)_dyld_get_image_vmaddr_slide(0)));
    fprintf(stderr, "\n");
}

static id<MTLBuffer> ds4_gpu_wrap_model_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset) {
    (void)model_map;
    if (model_size == 0 || offset > model_size || len > model_size - offset) {
        fprintf(stderr, "ds4: Metal model range %.2f GiB + %.2f GiB is outside the mapped model (%.2f GiB)\n",
                ds4_gpu_gib(offset), ds4_gpu_gib(len), ds4_gpu_gib(model_size));
        ds4_gpu_model_range_caller();
        return nil;
    }

    const uint64_t end = offset + len;
    const uint32_t hit = ds4_gpu_model_view_find(model_map, model_size, offset, end);
    if (hit != UINT32_MAX) {
        *inner_offset = offset - g_model_views[hit].model_offset;
        return g_model_views[hit].buffer;
    }

    fprintf(stderr,
            "ds4: Metal model range %.2f..%.2f GiB is not covered by mapped model views\n",
            ds4_gpu_gib(offset),
            ds4_gpu_gib(end));
    ds4_gpu_model_range_caller();
    return nil;
}

typedef struct {
    int ok;
} ds4_gpu_test_pipeline_worker_ctx;

static void *ds4_gpu_test_pipeline_worker(void *arg) {
    ds4_gpu_test_pipeline_worker_ctx *ctx = (ds4_gpu_test_pipeline_worker_ctx *)arg;
    ctx->ok = 1;
    @autoreleasepool {
        static const char *const names[3] = {
            "kernel_touch_u8_stride",
            "kernel_copy4_f4",
            "kernel_core_tp_keepalive",
        };
        id<MTLComputePipelineState> first[3] = { nil, nil, nil };
        for (int iter = 0; iter < 128; iter++) {
            for (int k = 0; k < 3; k++) {
                id<MTLComputePipelineState> p = ds4_gpu_get_pipeline(names[k]);
                if (!p) {
                    ctx->ok = 0;
                    return NULL;
                }
                if (!first[k]) first[k] = p;
                else if (first[k] != p) {
                    ctx->ok = 0;
                    return NULL;
                }
            }
            if (ds4_gpu_get_pipeline("kernel_ds4_nonexistent_encode_test_xyz") != nil) {
                ctx->ok = 0;
                return NULL;
            }
        }
    }
    return NULL;
}

int ds4_gpu_test_metal_encode_caches(void) {
    int ok = 0;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t map1_size = page * 64u;
    const uint64_t map2_size = page * 16u;
    void *map1 = MAP_FAILED;
    void *map2 = MAP_FAILED;
    ds4_gpu_tensor *base = NULL;

    @autoreleasepool {
        do {
            ds4_gpu_cleanup();
            if (g_pipeline_fast_cache_entries != 0u ||
                g_mul_pipeline_fast_cache_entries != 0u ||
                g_tensor_view_freelist_count != 0u) {
                break;
            }
            if (!ds4_gpu_init()) break;
            if (g_pipeline_fast_cache_entries == 0u ||
                g_mul_pipeline_fast_cache_entries == 0u) {
                break;
            }
            ds4_gpu_pipeline_fast_caches_reset();

            char name_buf[96];
            snprintf(name_buf, sizeof(name_buf), "%s", "kernel_touch_u8_stride");
            id<MTLComputePipelineState> p1 = ds4_gpu_get_pipeline("kernel_touch_u8_stride");
            const uint32_t e1 = g_pipeline_fast_cache_entries;
            id<MTLComputePipelineState> p1_copy = ds4_gpu_get_pipeline(name_buf);
            if (!p1 || p1_copy != p1 || e1 != 1u || g_pipeline_fast_cache_entries != 1u) {
                break;
            }

            snprintf(name_buf, sizeof(name_buf), "%s", "kernel_copy4_f4");
            id<MTLComputePipelineState> p2 = ds4_gpu_get_pipeline(name_buf);
            if (!p2 || p2 == p1 || g_pipeline_fast_cache_entries != 2u) {
                break;
            }

            id<MTLComputePipelineState> missing1 = ds4_gpu_get_pipeline("kernel_ds4_nonexistent_encode_test_xyz");
            const uint32_t e_miss = g_pipeline_fast_cache_entries;
            id<MTLComputePipelineState> missing2 = ds4_gpu_get_pipeline("kernel_ds4_nonexistent_encode_test_xyz");
            if (missing1 != nil || missing2 != nil || e_miss != 3u || g_pipeline_fast_cache_entries != 3u) {
                break;
            }

            ds4_gpu_pipeline_fast_caches_reset();
            pthread_t threads[4];
            ds4_gpu_test_pipeline_worker_ctx wctx[4];
            int spawned = 0;
            for (int t = 0; t < 4; t++) {
                wctx[t].ok = 0;
                if (pthread_create(&threads[t], NULL, ds4_gpu_test_pipeline_worker, &wctx[t]) != 0) {
                    break;
                }
                spawned++;
            }
            int workers_ok = spawned == 4;
            for (int t = 0; t < spawned; t++) {
                pthread_join(threads[t], NULL);
                if (!wctx[t].ok) workers_ok = 0;
            }
            if (!workers_ok || g_pipeline_fast_cache_entries != 4u) {
                break;
            }

            (void)ds4_gpu_set_decode_pipeline_fast_lookup(0);
            setenv("DS4_CORE_Q6K_OPT", "1", 1);
            id<MTLComputePipelineState> mv1 = ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_f32", 2);
            const uint32_t me1 = g_mul_pipeline_fast_cache_entries;
            snprintf(name_buf, sizeof(name_buf), "%s", "kernel_mul_mv_id_mxfp4_f32");
            id<MTLComputePipelineState> mv1_hit = ds4_gpu_get_mul_mv_pipeline(name_buf, 2);
            if (!mv1 || mv1_hit != mv1 || me1 != 1u || g_mul_pipeline_fast_cache_entries != 1u ||
                g_decode_pipeline_fast_cache_entries != 0u) {
                unsetenv("DS4_CORE_Q6K_OPT");
                break;
            }
            setenv("DS4_CORE_Q6K_OPT", "0", 1);
            id<MTLComputePipelineState> mv0 = ds4_gpu_get_mul_mv_pipeline(name_buf, 2);
            unsetenv("DS4_CORE_Q6K_OPT");
            if (!mv0 || g_mul_pipeline_fast_cache_entries != 2u ||
                g_decode_pipeline_fast_cache_entries != 0u) {
                break;
            }

            map1 = mmap(NULL, (size_t)map1_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            map2 = mmap(NULL, (size_t)map2_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (map1 == MAP_FAILED || map2 == MAP_FAILED) break;

            ds4_gpu_model_views_clear();
            uint64_t mapped = 0;
            if (!ds4_gpu_add_model_view_range(map1, map1_size, 0, page * 32u, page * 32u, false, &mapped)) break;
            if (!ds4_gpu_add_model_view_range(map1, map1_size, page * 8u, page * 8u, page * 8u, false, &mapped)) break;
            if (!ds4_gpu_add_model_view_range(map1, map1_size, page * 24u, page * 24u, page * 24u, false, &mapped)) break;
            if (!ds4_gpu_add_model_view_range(map1, map1_size, page * 56u, page * 8u, page * 8u, false, &mapped)) break;
            if (!ds4_gpu_add_model_view_range(map2, map2_size, 0, map2_size, map2_size, false, &mapped)) break;

            uint64_t inner = UINT64_MAX;
            id<MTLBuffer> b_nested = ds4_gpu_wrap_model_range(map1, map1_size, page * 10u, page * 14u, &inner);
            if (!b_nested || inner != page * 10u) break;
            id<MTLBuffer> b_nested2 = ds4_gpu_wrap_model_range(map1, map1_size, page * 10u, page * 14u, &inner);
            if (b_nested2 != b_nested || inner != page * 10u) break;

            id<MTLBuffer> b_overlap = ds4_gpu_wrap_model_range(map1, map1_size, page * 28u, page * 16u, &inner);
            if (!b_overlap || inner != page * 4u) break;

            id<MTLBuffer> b_m2 = ds4_gpu_wrap_model_range(map2, map2_size, page * 4u, page * 4u, &inner);
            if (!b_m2 || inner != page * 4u) break;
            id<MTLBuffer> b_tail = ds4_gpu_wrap_model_range(map1, map1_size, page * 56u, page * 8u, &inner);
            if (!b_tail || inner != 0u) break;
            if (ds4_gpu_model_views_cover_range(map1, map1_size, page * 48u, page * 8u) != 0) break;
            if (ds4_gpu_model_views_cover_range(map1, map1_size, page * 56u, page * 8u) != 1) break;

            ds4_gpu_model_views_remove_map(map1);
            if (ds4_gpu_model_views_cover_range(map1, map1_size, page * 10u, page * 4u) != 0) break;
            if (ds4_gpu_model_views_cover_range(map2, map2_size, page * 4u, page * 4u) != 1) break;
            id<MTLBuffer> b_m2_after = ds4_gpu_wrap_model_range(map2, map2_size, page * 4u, page * 4u, &inner);
            if (!b_m2_after || inner != page * 4u) break;

            base = ds4_gpu_tensor_alloc(4096u);
            if (!base) break;
            int view_ok = 1;
            for (uint32_t i = 0; i < 4096u; i++) {
                ds4_gpu_tensor *v1 = ds4_gpu_tensor_view(base, 64u, 256u);
                ds4_gpu_tensor *v2 = ds4_gpu_tensor_view(v1, 32u, 128u);
                if (!v1 || !v2 || ds4_gpu_tensor_bytes(v2) != 128u || ds4_gpu_tensor_offset(v2) != 96u) {
                    ds4_gpu_tensor_free(v2);
                    ds4_gpu_tensor_free(v1);
                    view_ok = 0;
                    break;
                }
                ds4_gpu_tensor_free(v2);
                ds4_gpu_tensor_free(v1);
            }
            if (!view_ok) break;
            if (g_tensor_view_freelist_count < 2u || g_tensor_live_cap > 1024u) break;
            ds4_gpu_tensor_free(base);
            base = NULL;

            ds4_gpu_cleanup();
            if (g_pipeline_fast_cache_entries != 0u ||
                g_mul_pipeline_fast_cache_entries != 0u ||
                g_tensor_view_freelist_count != 0u ||
                g_model_view_count != 0u ||
                g_model_view_index_count != 0u ||
                g_flash_attn_pipeline_memo.pipeline != nil) {
                break;
            }

            if (!ds4_gpu_init()) break;
            const uint32_t reinit_e0 = g_pipeline_fast_cache_entries;
            id<MTLComputePipelineState> p1_reinit = ds4_gpu_get_pipeline("kernel_touch_u8_stride");
            if (!p1_reinit || g_pipeline_fast_cache_entries != reinit_e0 + 1u) break;

            ok = 1;
        } while (0);
    }

    if (base) ds4_gpu_tensor_free(base);
    ds4_gpu_cleanup();
    if (map2 != MAP_FAILED) munmap(map2, (size_t)map2_size);
    if (map1 != MAP_FAILED) munmap(map1, (size_t)map1_size);
    return ok;
}

static char *ds4_gpu_dup_env(const char *name) {
    const char *v = getenv(name);
    return v ? strdup(v) : NULL;
}

static void ds4_gpu_restore_env(const char *name, char *saved) {
    if (saved) {
        setenv(name, saved, 1);
        free(saved);
    } else {
        unsetenv(name);
    }
}

int ds4_gpu_test_session_residency_ceiling(void) {
    int ok = 0;
    ds4_gpu_tensor *t1 = NULL, *t2 = NULL, *t3 = NULL;
    void *view_map = MAP_FAILED;
    const uint64_t gib = (uint64_t)1u << 30;
    const uint64_t mib = (uint64_t)1u << 20;
    const uint64_t view_bytes = 4u * mib;
    const uint64_t prev_ceiling = ds4_gpu_memory_ceiling();
    char *saved_no_res = ds4_gpu_dup_env("DS4_METAL_NO_RESIDENCY");
    char *saved_no_warm = ds4_gpu_dup_env("DS4_METAL_NO_MODEL_WARMUP");
    @autoreleasepool {
        do {
            unsetenv("DS4_METAL_NO_RESIDENCY");
            setenv("DS4_METAL_NO_MODEL_WARMUP", "1", 1);
            ds4_gpu_cleanup();
            if (!ds4_gpu_init()) break;
            const uint64_t working = ds4_gpu_recommended_working_set_size();
            if (working <= 4u * gib) break;

            const uint64_t cap = 6u * mib;
            ds4_gpu_set_memory_ceiling(cap);
            t1 = ds4_gpu_tensor_alloc(4u * mib);
            if (!t1) break;
            const uint64_t budget1 = g_session_residency_budget;
            const uint64_t bytes1 = g_session_residency_bytes;
            t2 = ds4_gpu_tensor_alloc(4u * mib);
            if (!t2) break;
            const uint64_t budget2 = g_session_residency_budget;
            const uint64_t bytes2 = g_session_residency_bytes;
            if (budget1 != cap || bytes1 != 4u * mib) {
                fprintf(stderr, "session residency ceiling check 1 failed: budget=%llu bytes=%llu want_budget=%llu want_bytes=%llu\n",
                        (unsigned long long)budget1, (unsigned long long)bytes1,
                        (unsigned long long)cap, (unsigned long long)(4u * mib));
                break;
            }
            if (budget2 != cap || bytes2 != 4u * mib) {
                fprintf(stderr, "session residency ceiling check 2 failed: budget=%llu bytes=%llu want_budget=%llu want_bytes=%llu\n",
                        (unsigned long long)budget2, (unsigned long long)bytes2,
                        (unsigned long long)cap, (unsigned long long)(4u * mib));
                break;
            }
            ds4_gpu_tensor_free(t2);
            t2 = NULL;
            ds4_gpu_tensor_free(t1);
            t1 = NULL;

            view_map = mmap(NULL, (size_t)view_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (view_map == MAP_FAILED) break;
            if (!ds4_gpu_set_model_map_range(view_map, view_bytes, 0, view_bytes, view_bytes)) break;
            uint64_t views = 0;
            ds4_gpu_model_views_bytes(nil, NULL, &views);
            if (views != view_bytes) {
                fprintf(stderr, "session residency views check failed: views=%llu want=%llu\n",
                        (unsigned long long)views, (unsigned long long)view_bytes);
                break;
            }

            ds4_gpu_set_memory_ceiling(cap);
            t1 = ds4_gpu_tensor_alloc(2u * mib);
            if (!t1) break;
            if (g_session_residency_budget != cap - views || g_session_residency_bytes != 2u * mib) {
                fprintf(stderr, "session residency ceiling+views check failed: budget=%llu bytes=%llu want_budget=%llu\n",
                        (unsigned long long)g_session_residency_budget,
                        (unsigned long long)g_session_residency_bytes,
                        (unsigned long long)(cap - views));
                break;
            }
            ds4_gpu_tensor_free(t1);
            t1 = NULL;

            ds4_gpu_set_memory_ceiling(3u * mib);
            t3 = ds4_gpu_tensor_alloc(2u * mib);
            if (!t3) break;
            if (g_session_residency_budget != 0u || g_session_residency_bytes != 0u) {
                fprintf(stderr, "session residency clamp check failed: budget=%llu bytes=%llu\n",
                        (unsigned long long)g_session_residency_budget,
                        (unsigned long long)g_session_residency_bytes);
                break;
            }
            ds4_gpu_tensor_free(t3);
            t3 = NULL;

            ds4_gpu_set_memory_ceiling(0u);
            t3 = ds4_gpu_tensor_alloc(2u * mib);
            if (!t3) break;
            const uint64_t want_default = working - 2u * gib - views;
            if (g_session_residency_budget != want_default || g_session_residency_bytes != 2u * mib) {
                fprintf(stderr, "session residency default check failed: budget=%llu bytes=%llu want_budget=%llu\n",
                        (unsigned long long)g_session_residency_budget,
                        (unsigned long long)g_session_residency_bytes,
                        (unsigned long long)want_default);
                break;
            }
            ok = 1;
        } while (0);
    }
    if (t3) ds4_gpu_tensor_free(t3);
    if (t2) ds4_gpu_tensor_free(t2);
    if (t1) ds4_gpu_tensor_free(t1);
    ds4_gpu_set_memory_ceiling(prev_ceiling);
    ds4_gpu_cleanup();
    ds4_gpu_restore_env("DS4_METAL_NO_RESIDENCY", saved_no_res);
    ds4_gpu_restore_env("DS4_METAL_NO_MODEL_WARMUP", saved_no_warm);
    if (view_map != MAP_FAILED) munmap(view_map, (size_t)view_bytes);
    return ok;
}

int ds4_gpu_test_companion_residency_incremental(void) {
    int ok = 0;
    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t primary_bytes = 2ull * mib;
    const uint64_t comp_bytes = 1ull * mib;
    void *primary = MAP_FAILED, *comp1 = MAP_FAILED, *comp2 = MAP_FAILED, *comp3 = MAP_FAILED;
    char *saved_no_res = ds4_gpu_dup_env("DS4_METAL_NO_RESIDENCY");
    char *saved_no_warm = ds4_gpu_dup_env("DS4_METAL_NO_MODEL_WARMUP");
    char *saved_inc = ds4_gpu_dup_env("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY");
    @autoreleasepool {
        do {
            unsetenv("DS4_METAL_NO_RESIDENCY");
            unsetenv("DS4_METAL_NO_MODEL_WARMUP");
            unsetenv("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY");
            ds4_gpu_cleanup();
            if (!ds4_gpu_init()) break;

            primary = mmap(NULL, (size_t)primary_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            comp1 = mmap(NULL, (size_t)comp_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            comp2 = mmap(NULL, (size_t)comp_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            comp3 = mmap(NULL, (size_t)comp_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (primary == MAP_FAILED || comp1 == MAP_FAILED || comp2 == MAP_FAILED || comp3 == MAP_FAILED) break;

            if (!ds4_gpu_set_model_map_range(primary, primary_bytes, 0, mib, mib)) break;
#if TARGET_OS_OSX
            if (@available(macOS 15.0, *)) {
                id set0 = g_model_residency_set;
                id<MTLBuffer> primary_buf = g_model_view_count > 0 ? g_model_views[0].buffer : nil;
                const uint64_t clears0 = g_model_residency_clear_count;
                const uint64_t appends0 = g_model_residency_append_count;
                if (!set0 || !primary_buf || g_model_primary_map_ptr != primary) {
                    fprintf(stderr, "companion residency check 0 failed: set=%p buf=%p primary=%p\n",
                            (__bridge void *)set0, (__bridge void *)primary_buf, g_model_primary_map_ptr);
                    break;
                }

                if (!ds4_gpu_set_model_map_range(comp1, comp_bytes, 0, comp_bytes, comp_bytes)) break;
                id<MTLBuffer> comp1_buf = g_model_view_count > 1 ? g_model_views[1].buffer : nil;
                if (g_model_residency_set != set0 ||
                    g_model_residency_clear_count != clears0 ||
                    g_model_residency_append_count != appends0 + 1u ||
                    !comp1_buf ||
                    ![g_model_residency_set containsAllocation:primary_buf] ||
                    ![g_model_residency_set containsAllocation:comp1_buf] ||
                    g_model_residency_count != g_model_view_count) {
                    fprintf(stderr,
                            "companion residency check 1 failed: same_set=%d clears=%llu/%llu appends=%llu/%llu has_p=%d has_c1=%d\n",
                            g_model_residency_set == set0,
                            (unsigned long long)g_model_residency_clear_count, (unsigned long long)clears0,
                            (unsigned long long)g_model_residency_append_count, (unsigned long long)(appends0 + 1u),
                            [g_model_residency_set containsAllocation:primary_buf],
                            comp1_buf ? [g_model_residency_set containsAllocation:comp1_buf] : 0);
                    break;
                }

                if (!ds4_gpu_set_model_map_range(comp2, comp_bytes, 0, comp_bytes, comp_bytes)) break;
                id<MTLBuffer> comp2_buf = g_model_view_count > 2 ? g_model_views[2].buffer : nil;
                if (g_model_residency_set != set0 ||
                    g_model_residency_clear_count != clears0 ||
                    g_model_residency_append_count != appends0 + 2u ||
                    !comp2_buf ||
                    ![g_model_residency_set containsAllocation:primary_buf] ||
                    ![g_model_residency_set containsAllocation:comp1_buf] ||
                    ![g_model_residency_set containsAllocation:comp2_buf]) {
                    fprintf(stderr, "companion residency check 2 failed: same_set=%d clears=%llu appends=%llu\n",
                            g_model_residency_set == set0,
                            (unsigned long long)g_model_residency_clear_count,
                            (unsigned long long)g_model_residency_append_count);
                    break;
                }

                setenv("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY", "0", 1);
                if (!ds4_gpu_set_model_map_range(comp3, comp_bytes, 0, comp_bytes, comp_bytes)) break;
                unsetenv("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY");
                if (g_model_residency_clear_count != clears0 + 1u ||
                    g_model_residency_append_count != appends0 + 2u) {
                    fprintf(stderr, "companion residency rollback check failed: clears=%llu appends=%llu\n",
                            (unsigned long long)g_model_residency_clear_count,
                            (unsigned long long)g_model_residency_append_count);
                    break;
                }

                const uint64_t offs[2] = { 0, mib };
                const uint64_t sizes[2] = { mib, mib };
                const uint64_t clears_before_spans = g_model_residency_clear_count;
                if (!ds4_gpu_set_model_map_spans(primary, primary_bytes, offs, sizes, 2u, mib)) break;
                if (g_model_residency_clear_count != clears_before_spans + 1u) {
                    fprintf(stderr, "companion residency spans full-clear check failed: clears=%llu\n",
                            (unsigned long long)g_model_residency_clear_count);
                    break;
                }
            }
#endif
            ok = 1;
        } while (0);
    }
    ds4_gpu_cleanup();
    ds4_gpu_restore_env("DS4_METAL_NO_RESIDENCY", saved_no_res);
    ds4_gpu_restore_env("DS4_METAL_NO_MODEL_WARMUP", saved_no_warm);
    ds4_gpu_restore_env("DS4_METAL_INCREMENTAL_MODEL_RESIDENCY", saved_inc);
    if (comp3 != MAP_FAILED) munmap(comp3, (size_t)comp_bytes);
    if (comp2 != MAP_FAILED) munmap(comp2, (size_t)comp_bytes);
    if (comp1 != MAP_FAILED) munmap(comp1, (size_t)comp_bytes);
    if (primary != MAP_FAILED) munmap(primary, (size_t)primary_bytes);
    return ok;
}

int ds4_gpu_test_solo_residency_renewal(void) {
    int ok = 0;
    const uint64_t mib = 1024ull * 1024ull;
    void *map = MAP_FAILED;
    ds4_gpu_tensor *t = NULL;
    char *saved_renew = ds4_gpu_dup_env("DS4_METAL_RESIDENCY_RENEW_MS");
    char *saved_ka = ds4_gpu_dup_env("DS4_METAL_QUEUE_KEEPALIVE_MS");
    char *saved_disable = ds4_gpu_dup_env("DS4_METAL_DISABLE_QUEUE_KEEPALIVE");
    char *saved_no_res = ds4_gpu_dup_env("DS4_METAL_NO_RESIDENCY");
    char *saved_no_warm = ds4_gpu_dup_env("DS4_METAL_NO_MODEL_WARMUP");
    char *saved_keep_warm = ds4_gpu_dup_env("DS4_METAL_KEEP_WARM_S");
    @autoreleasepool {
        do {
            unsetenv("DS4_METAL_DISABLE_QUEUE_KEEPALIVE");
            unsetenv("DS4_METAL_NO_RESIDENCY");
            unsetenv("DS4_METAL_KEEP_WARM_S");
            setenv("DS4_METAL_NO_MODEL_WARMUP", "1", 1);
            setenv("DS4_METAL_QUEUE_KEEPALIVE_MS", "500", 1);
            setenv("DS4_METAL_RESIDENCY_RENEW_MS", "50", 1);
            map = mmap(NULL, (size_t)mib, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (map == MAP_FAILED) break;

            ds4_gpu_cleanup();
            if (!ds4_gpu_init()) break;
            __atomic_store_n(&g_engine_gpu_waiting, 1, __ATOMIC_RELEASE);
            if (!ds4_gpu_set_model_map_range(map, mib, 0, mib, mib)) break;
            t = ds4_gpu_tensor_alloc(2u * mib);
            if (!t) break;
            ds4_gpu_session_residency_commit();

#if TARGET_OS_OSX
            if (@available(macOS 15.0, *)) {
                const uint64_t kw0 = __atomic_load_n(&g_queue_keepwarm_commits, __ATOMIC_ACQUIRE);
                const uint64_t ren0 = __atomic_load_n(&g_residency_renew_count, __ATOMIC_ACQUIRE);
                uint64_t ren1 = ren0;
                for (int i = 0; i < 20; i++) {
                    usleep(50000);
                    ren1 = __atomic_load_n(&g_residency_renew_count, __ATOMIC_ACQUIRE);
                    if (ren1 >= ren0 + 2u) break;
                }
                const uint64_t kw1 = __atomic_load_n(&g_queue_keepwarm_commits, __ATOMIC_ACQUIRE);
                __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
                if (ren1 < ren0 + 2u || kw1 != kw0) {
                    fprintf(stderr, "solo residency renewal check failed: renews=%llu->%llu keepwarm=%llu->%llu\n",
                            (unsigned long long)ren0, (unsigned long long)ren1,
                            (unsigned long long)kw0, (unsigned long long)kw1);
                    break;
                }

                ds4_gpu_tensor_free(t);
                t = NULL;
                ds4_gpu_cleanup();

                setenv("DS4_METAL_QUEUE_KEEPALIVE_MS", "50", 1);
                setenv("DS4_METAL_RESIDENCY_RENEW_MS", "0", 1);
                if (!ds4_gpu_init()) break;
                __atomic_store_n(&g_engine_gpu_waiting, 1, __ATOMIC_RELEASE);
                if (!ds4_gpu_set_model_map_range(map, mib, 0, mib, mib)) break;
                t = ds4_gpu_tensor_alloc(2u * mib);
                if (!t) break;
                ds4_gpu_session_residency_commit();
                const uint64_t off_kw0 = __atomic_load_n(&g_queue_keepwarm_commits, __ATOMIC_ACQUIRE);
                const uint64_t off_ren0 = __atomic_load_n(&g_residency_renew_count, __ATOMIC_ACQUIRE);
                usleep(250000);
                const uint64_t off_ren1 = __atomic_load_n(&g_residency_renew_count, __ATOMIC_ACQUIRE);
                const uint64_t off_kw1 = __atomic_load_n(&g_queue_keepwarm_commits, __ATOMIC_ACQUIRE);
                __atomic_store_n(&g_engine_gpu_waiting, 0, __ATOMIC_RELEASE);
                if (off_ren1 != off_ren0 || off_kw1 != off_kw0) {
                    fprintf(stderr, "solo residency rollback check failed: renews=%llu->%llu keepwarm=%llu->%llu\n",
                            (unsigned long long)off_ren0, (unsigned long long)off_ren1,
                            (unsigned long long)off_kw0, (unsigned long long)off_kw1);
                    break;
                }
            }
#endif
            ok = 1;
        } while (0);
    }
    if (t) ds4_gpu_tensor_free(t);
    ds4_gpu_cleanup();
    ds4_gpu_restore_env("DS4_METAL_RESIDENCY_RENEW_MS", saved_renew);
    ds4_gpu_restore_env("DS4_METAL_QUEUE_KEEPALIVE_MS", saved_ka);
    ds4_gpu_restore_env("DS4_METAL_DISABLE_QUEUE_KEEPALIVE", saved_disable);
    ds4_gpu_restore_env("DS4_METAL_NO_RESIDENCY", saved_no_res);
    ds4_gpu_restore_env("DS4_METAL_NO_MODEL_WARMUP", saved_no_warm);
    ds4_gpu_restore_env("DS4_METAL_KEEP_WARM_S", saved_keep_warm);
    if (map != MAP_FAILED) munmap(map, (size_t)mib);
    return ok;
}

typedef enum {
    DS4_GPU_EXACT_VIEW_CACHED,
    DS4_GPU_EXACT_VIEW_TRANSIENT,
    DS4_GPU_EXACT_VIEW_OWNED,
} ds4_gpu_exact_view_lifetime;

static id<MTLBuffer> ds4_gpu_wrap_model_exact_range_impl(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset,
        ds4_gpu_exact_view_lifetime lifetime) {
    const bool cache_view = lifetime == DS4_GPU_EXACT_VIEW_CACHED;
    const bool transient_view = lifetime == DS4_GPU_EXACT_VIEW_TRANSIENT;
    if (!model_map || !g_device ||
        (cache_view && !g_model_buffer_cache) ||
        (transient_view && !g_transient_buffers) ||
        model_size == 0 || offset > model_size || len > model_size - offset) {
        fprintf(stderr, "ds4: Metal exact model range is outside the mapped model\n");
        return nil;
    }

    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t page_offset = offset & ~(page - 1);
    const uint64_t leading = offset - page_offset;
    if (len > UINT64_MAX - leading ||
        leading + len > UINT64_MAX - (page - 1)) {
        fprintf(stderr, "ds4: Metal exact model range overflows page alignment\n");
        return nil;
    }
    const uint64_t view_bytes = round_up_u64(leading + len, page);
    if (view_bytes > (uint64_t)[g_device maxBufferLength]) {
        fprintf(stderr,
                "ds4: Metal exact model range %.2f GiB exceeds maxBufferLength %.2f GiB\n",
                ds4_gpu_gib(view_bytes),
                ds4_gpu_gib((uint64_t)[g_device maxBufferLength]));
        return nil;
    }

    NSString *key = nil;
    id<MTLBuffer> buffer = nil;
    if (cache_view) {
        key = [NSString stringWithFormat:@"%p:%llu:%llu:%llu",
               model_map,
               (unsigned long long)model_size,
               (unsigned long long)page_offset,
               (unsigned long long)view_bytes];
        buffer = [g_model_buffer_cache objectForKey:key];
    }
    if (!buffer) {
        const uintptr_t base = (uintptr_t)model_map;
        buffer = [g_device newBufferWithBytesNoCopy:(void *)(base + page_offset)
                                             length:(NSUInteger)view_bytes
                                            options:ds4_gpu_model_resource_options()
                                        deallocator:nil];
        if (!buffer) {
            fprintf(stderr,
                    "ds4: Metal could not wrap exact mmaped model range at %.2f GiB, size %.2f MiB\n",
                    ds4_gpu_gib(page_offset),
                    ds4_gpu_mib(view_bytes));
            return nil;
        }
        if (cache_view) {
            buffer.label = @"ds4_model_exact_view";
        } else if (transient_view) {
            buffer.label = @"ds4_model_exact_transient_view";
        } else {
            buffer.label = @"ds4_model_exact_owned_view";
        }
        if (cache_view) {
            [g_model_buffer_cache setObject:buffer forKey:key];
            ds4_gpu_model_buffer_cache_note_insert(view_bytes);
        } else if (transient_view) {
            [g_transient_buffers addObject:buffer];
        }
    }

    if (inner_offset) *inner_offset = leading;
    return buffer;
}

static id<MTLBuffer> ds4_gpu_wrap_model_exact_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset) {
    return ds4_gpu_wrap_model_exact_range_impl(model_map,
                                               model_size,
                                               offset,
                                               len,
                                               inner_offset,
                                               DS4_GPU_EXACT_VIEW_CACHED);
}

static id<MTLBuffer> ds4_gpu_wrap_model_exact_range_owned(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset) {
    return ds4_gpu_wrap_model_exact_range_impl(model_map,
                                               model_size,
                                               offset,
                                               len,
                                               inner_offset,
                                               DS4_GPU_EXACT_VIEW_OWNED);
}

uint32_t ds4_gpu_stream_expert_cache_configured_count(void) {
    uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget > DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES) {
        budget = DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES;
    }
    return budget;
}

uint32_t ds4_gpu_stream_expert_cache_current_count(void) {
    return g_stream_expert_cache_entry_count;
}

uint32_t ds4_gpu_stream_expert_cache_budget_for_expert_size(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes)) {
        return 0;
    }
    return ds4_gpu_stream_expert_cache_configured_budget();
}

static int ds4_gpu_stream_expert_cache_note_expert_size(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (gate_expert_bytes == 0 || down_expert_bytes == 0) return 0;
    if (gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull) {
        fprintf(stderr, "ds4: Metal streaming expert cache byte size overflow\n");
        return 0;
    }
    const uint64_t bytes = gate_expert_bytes * 2ull + down_expert_bytes;
    if (g_stream_expert_cache_expert_bytes == 0) {
        g_stream_expert_cache_expert_bytes = bytes;
        return 1;
    }
    return g_stream_expert_cache_largest_slot ? bytes <= g_stream_expert_cache_expert_bytes
                                              : bytes == g_stream_expert_cache_expert_bytes;
}

static uint32_t ds4_gpu_stream_expert_cache_requested_budget(void) {
    if (!g_ssd_streaming_mode) return 0;
    if (g_stream_expert_cache_budget_override != 0) {
        return g_stream_expert_cache_budget_override;
    }
    return 0;
}

static uint32_t ds4_gpu_stream_expert_cache_configured_budget(void) {
    uint32_t budget = ds4_gpu_stream_expert_cache_requested_budget();
    if (budget != 0 &&
        g_stream_expert_cache_mlock_budget_cap != 0 &&
        budget > g_stream_expert_cache_mlock_budget_cap) {
        budget = g_stream_expert_cache_mlock_budget_cap;
    }
    return budget;
}

static uint32_t ds4_gpu_stream_expert_cache_effective_cap(
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected) {
    (void)layer;
    if (ds4_gpu_stream_expert_cache_configured_budget() == 0) return 0;

    uint32_t cap = n_total_expert;
    if (cap < n_selected) cap = n_selected;
    if (cap > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        cap = DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
    }
    return cap;
}

static int ds4_gpu_stream_expert_timing_summary_enabled(void) {
    static int checked = 0;
    static int enabled = 0;
    if (!checked) {
        enabled =
            (getenv("DS4_METAL_STREAMING_EXPERT_TIMING_SUMMARY") != NULL ||
             getenv("DS4_METAL_STREAMING_EXPERT_PROFILE_SUMMARY") != NULL) &&
            getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_TIMING_SUMMARY") == NULL;
        checked = 1;
    }
    return enabled;
}

typedef struct {
    int enabled;
    int step_active;
    double step_t0_ms;
    uint64_t step_hits0;
    uint64_t step_misses0;
    uint64_t step_bytes0;
    double step_stall0;
    double step_busy0;
    uint32_t step_verify_passes;
    uint32_t step_verify_positions;
    uint32_t step_verify_accepted;

    uint64_t steps;
    uint64_t tokens;
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes;
    double wall_ms;
    double stall_ms;
    double busy_ms;
    double miss_ratio_min;
    double miss_ratio_max;
    int miss_ratio_seen;
    uint64_t spec_passes;
    uint64_t spec_positions;
    uint64_t spec_accepted;
    uint64_t spec_misses;
    double spec_wall_ms;
    double spec_stall_ms;
    int prefill_active;
    double prefill_t0_ms;
    uint64_t prefill_hits0;
    uint64_t prefill_misses0;
    uint64_t prefill_bytes0;
    double prefill_stall0;
    double prefill_busy0;
    uint64_t prefill_steps;
    uint64_t prefill_tokens;
    uint64_t prefill_hits;
    uint64_t prefill_misses;
    uint64_t prefill_bytes;
    double prefill_wall_ms;
    double prefill_stall_ms;
    double prefill_busy_ms;
    uint64_t prefill_layer_misses0[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
    uint64_t prefill_layer_misses[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
    double prefill_extra_stall_ms;
    uint64_t prefill_extra_bytes;
    uint64_t prefill_extra_hits;
    uint64_t prefill_extra_misses;
    uint64_t step_extra_hits;
    uint64_t step_extra_misses;
    uint64_t step_extra_bytes;
    double step_extra_stall_ms;
    uint32_t prefill_chunk;
} ds4_gpu_ssd_profile_state;

static ds4_gpu_ssd_profile_state g_ssd_profile = { .enabled = -1 };
static ds4_ssd_io *g_ssd_io_coordinator;

static uint64_t ds4_gpu_ssd_profile_delta_u64(uint64_t current,
                                              uint64_t previous) {
    return current >= previous ? current - previous : current;
}

static double ds4_gpu_ssd_profile_delta_f64(double current,
                                            double previous) {
    return current >= previous ? current - previous : 0.0;
}

int ds4_gpu_ssd_profile_enabled(void) {
    if (!g_ssd_streaming_mode) return 0;
    if (g_ssd_profile.enabled < 0) {
        const char *env = getenv("DS4_SSD_PROFILE");
        g_ssd_profile.enabled =
            env && env[0] && strcmp(env, "0") != 0 ? 1 : 0;
    }
    return g_ssd_profile.enabled;
}

static double ds4_gpu_ssd_profile_busy_ms(void) {
    double busy = g_stream_expert_profile_read_busy_ms;
    if (g_ssd_io_coordinator) {
        ds4_ssd_io_stats s;
        ds4_ssd_io_get_stats(g_ssd_io_coordinator, &s);
        busy += s.busy_ms;
    }
    return busy;
}

void ds4_gpu_ssd_profile_step_begin(void) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    p->step_active = 1;
    p->step_t0_ms = ds4_gpu_now_ms();
    p->step_hits0 = g_stream_expert_cache_hits;
    p->step_misses0 = g_stream_expert_cache_misses;
    p->step_bytes0 = g_stream_expert_cache_pread_bytes;
    p->step_stall0 = g_stream_expert_cache_pread_ms;
    p->step_busy0 = ds4_gpu_ssd_profile_busy_ms();
    p->step_verify_passes = 0;
    p->step_verify_positions = 0;
    p->step_verify_accepted = 0;
    p->step_extra_hits = 0;
    p->step_extra_misses = 0;
    p->step_extra_bytes = 0;
    p->step_extra_stall_ms = 0.0;
}

void ds4_gpu_ssd_profile_note_verify(uint32_t positions,
                                     uint32_t accepted) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (!p->step_active) return;
    p->step_verify_passes++;
    p->step_verify_positions += positions;
    p->step_verify_accepted += accepted;
}

void ds4_gpu_ssd_profile_step_end(uint32_t accepted_tokens) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (!p->step_active) return;
    p->step_active = 0;

    const double wall_ms = ds4_gpu_now_ms() - p->step_t0_ms;
    const uint64_t hits = ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_hits,
                                                       p->step_hits0) +
                          p->step_extra_hits;
    const uint64_t misses = ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_misses,
                                                         p->step_misses0) +
                            p->step_extra_misses;
    const uint64_t bytes = ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_pread_bytes,
                                                        p->step_bytes0) +
                           p->step_extra_bytes;
    const double stall_ms =
        ds4_gpu_ssd_profile_delta_f64(g_stream_expert_cache_pread_ms,
                                     p->step_stall0) +
        p->step_extra_stall_ms;
    double busy_ms =
        ds4_gpu_ssd_profile_delta_f64(ds4_gpu_ssd_profile_busy_ms(),
                                     p->step_busy0);
    if (busy_ms < stall_ms) busy_ms = stall_ms;
    const double compute_ms = wall_ms > stall_ms ? wall_ms - stall_ms : 0.0;

    if (accepted_tokens == 0) return;
    p->steps++;
    p->tokens += accepted_tokens;
    p->hits += hits;
    p->misses += misses;
    p->bytes += bytes;
    p->wall_ms += wall_ms;
    p->stall_ms += stall_ms;
    p->busy_ms += busy_ms;

    const double miss_ratio = (double)misses / (double)accepted_tokens;
    if (!p->miss_ratio_seen || miss_ratio < p->miss_ratio_min)
        p->miss_ratio_min = miss_ratio;
    if (!p->miss_ratio_seen || miss_ratio > p->miss_ratio_max)
        p->miss_ratio_max = miss_ratio;
    p->miss_ratio_seen = 1;

    if (p->step_verify_passes != 0) {
        p->spec_passes += p->step_verify_passes;
        p->spec_positions += p->step_verify_positions;
        p->spec_accepted += p->step_verify_accepted;
        p->spec_misses += misses;
        p->spec_wall_ms += wall_ms;
        p->spec_stall_ms += stall_ms;
    }

    const uint64_t lookups = hits + misses;
    const double hit_pct =
        lookups ? 100.0 * (double)hits / (double)lookups : 0.0;
    const double miss_mean =
        p->tokens ? (double)p->misses / (double)p->tokens : 0.0;
    const double gb_s =
        busy_ms > 0.0 ? (double)bytes / (busy_ms / 1000.0) / 1e9 : 0.0;
    fprintf(stderr,
            "ds4: ssd-profile step=%llu tokens=%u wall_ms=%.3f "
            "compute_ms=%.3f stall_ms=%.3f busy_ms=%.3f hit_pct=%.1f "
            "misses=%llu miss_per_token=%.2f miss_min=%.2f miss_mean=%.2f "
            "miss_max=%.2f bytes=%.2fMiB gb_s=%.2f verify_k=%u "
            "verify_accepted=%u verify_passes=%u\n",
            (unsigned long long)p->steps,
            accepted_tokens,
            wall_ms,
            compute_ms,
            stall_ms,
            busy_ms,
            hit_pct,
            (unsigned long long)misses,
            miss_ratio,
            p->miss_ratio_min,
            miss_mean,
            p->miss_ratio_max,
            (double)bytes / (1024.0 * 1024.0),
            gb_s,
            p->step_verify_positions,
            p->step_verify_accepted,
            p->step_verify_passes);
}

void ds4_gpu_ssd_profile_prefill_begin(void) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    p->prefill_active = 1;
    p->prefill_t0_ms = ds4_gpu_now_ms();
    p->prefill_hits0 = g_stream_expert_cache_hits;
    p->prefill_misses0 = g_stream_expert_cache_misses;
    p->prefill_bytes0 = g_stream_expert_cache_pread_bytes;
    p->prefill_stall0 = g_stream_expert_cache_pread_ms;
    p->prefill_busy0 = ds4_gpu_ssd_profile_busy_ms();
    p->prefill_extra_stall_ms = 0.0;
    p->prefill_extra_bytes = 0;
    p->prefill_extra_hits = 0;
    p->prefill_extra_misses = 0;
    p->prefill_chunk = 0;
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; i++) {
        p->prefill_layer_misses0[i] = g_stream_expert_cache_layer_misses[i];
    }
}

void ds4_gpu_ssd_profile_prefill_add_stall_ms(double ms) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    if (ms <= 0.0) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (!p->prefill_active) return;
    p->prefill_extra_stall_ms += ms;
}

void ds4_gpu_ssd_profile_prefill_add_bytes(uint64_t bytes) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    if (bytes == 0) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (!p->prefill_active) return;
    if (p->prefill_extra_bytes > UINT64_MAX - bytes) {
        p->prefill_extra_bytes = UINT64_MAX;
    } else {
        p->prefill_extra_bytes += bytes;
    }
}

void ds4_gpu_ssd_profile_add_native(uint64_t hits, uint64_t misses,
                                    uint64_t bytes, double stall_ms) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (p->prefill_active) {
        p->prefill_extra_hits += hits;
        p->prefill_extra_misses += misses;
        if (p->prefill_extra_bytes <= UINT64_MAX - bytes)
            p->prefill_extra_bytes += bytes;
        else p->prefill_extra_bytes = UINT64_MAX;
        if (stall_ms > 0.0) p->prefill_extra_stall_ms += stall_ms;
    } else if (p->step_active) {
        p->step_extra_hits += hits;
        p->step_extra_misses += misses;
        if (p->step_extra_bytes <= UINT64_MAX - bytes)
            p->step_extra_bytes += bytes;
        else p->step_extra_bytes = UINT64_MAX;
        if (stall_ms > 0.0) p->step_extra_stall_ms += stall_ms;
    }
}

void ds4_gpu_ssd_profile_prefill_end(uint32_t tokens, uint32_t chunk_size) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    if (!p->prefill_active) return;
    p->prefill_active = 0;
    const double wall_ms = ds4_gpu_now_ms() - p->prefill_t0_ms;
    const uint64_t hits =
        ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_hits,
                                     p->prefill_hits0) + p->prefill_extra_hits;
    const uint64_t misses =
        ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_misses,
                                     p->prefill_misses0) + p->prefill_extra_misses;
    const uint64_t bytes =
        ds4_gpu_ssd_profile_delta_u64(g_stream_expert_cache_pread_bytes,
                                     p->prefill_bytes0);
    double stall_ms =
        ds4_gpu_ssd_profile_delta_f64(g_stream_expert_cache_pread_ms,
                                     p->prefill_stall0);
    stall_ms += p->prefill_extra_stall_ms;
    const uint64_t bytes_total =
        bytes <= UINT64_MAX - p->prefill_extra_bytes ?
            bytes + p->prefill_extra_bytes : UINT64_MAX;
    double busy_ms =
        ds4_gpu_ssd_profile_delta_f64(ds4_gpu_ssd_profile_busy_ms(),
                                     p->prefill_busy0);
    if (busy_ms < stall_ms) busy_ms = stall_ms;
    if (tokens == 0) return;
    uint64_t layer_misses[DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; i++) {
        const uint64_t cur = g_stream_expert_cache_layer_misses[i];
        const uint64_t prev = p->prefill_layer_misses0[i];
        layer_misses[i] = cur >= prev ? cur - prev : cur;
        p->prefill_layer_misses[i] += layer_misses[i];
    }
    char layer_list[1024];
    size_t lused = 0;
    layer_list[0] = '\0';
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; i++) {
        if (!layer_misses[i]) continue;
        const int n = snprintf(layer_list + lused, sizeof(layer_list) - lused,
                               "%s%u:%llu", lused ? "," : "", i,
                               (unsigned long long)layer_misses[i]);
        if (n < 0 || (size_t)n >= sizeof(layer_list) - lused) break;
        lused += (size_t)n;
    }
    if (!lused) snprintf(layer_list, sizeof(layer_list), "-");
    p->prefill_steps++;
    p->prefill_tokens += tokens;
    p->prefill_hits += hits;
    p->prefill_misses += misses;
    p->prefill_bytes += bytes_total;
    p->prefill_wall_ms += wall_ms;
    p->prefill_stall_ms += stall_ms;
    p->prefill_busy_ms += busy_ms;
    p->prefill_chunk = chunk_size;
    const uint64_t lookups = hits + misses;
    const double hit_pct =
        lookups ? 100.0 * (double)hits / (double)lookups : 0.0;
    const double gb_s =
        busy_ms > 0.0 ? (double)bytes_total / (busy_ms / 1000.0) / 1e9 : 0.0;
    const double compute_ms = wall_ms > stall_ms ? wall_ms - stall_ms : 0.0;
    const double tok_s = wall_ms > 0.0 ?
        (double)tokens / (wall_ms / 1000.0) : 0.0;
    fprintf(stderr,
            "ds4: ssd-profile prefill chunk=%u tokens=%u wall_ms=%.3f "
            "compute_ms=%.3f stall_ms=%.3f busy_ms=%.3f tok_s=%.2f "
            "hit_pct=%.1f misses=%llu miss_per_token=%.2f "
            "bytes=%.2fMiB bytes_per_token=%.2f gb_s=%.2f "
            "layer_misses=%s\n",
            chunk_size,
            tokens,
            wall_ms,
            compute_ms,
            stall_ms,
            busy_ms,
            tok_s,
            hit_pct,
            (unsigned long long)misses,
            (double)misses / (double)tokens,
            (double)bytes_total / (1024.0 * 1024.0),
            (double)bytes_total / (double)tokens,
            gb_s,
            layer_list);
}

void ds4_gpu_ssd_profile_request_end(void) {
    if (!ds4_gpu_ssd_profile_enabled()) return;
    ds4_gpu_ssd_profile_state *p = &g_ssd_profile;
    p->step_active = 0;
    if (p->prefill_steps != 0) {
        const uint64_t lookups = p->prefill_hits + p->prefill_misses;
        const double hit_pct = lookups ?
            100.0 * (double)p->prefill_hits / (double)lookups : 0.0;
        const double gb_s = p->prefill_busy_ms > 0.0 ?
            (double)p->prefill_bytes /
                (p->prefill_busy_ms / 1000.0) / 1e9 : 0.0;
        fprintf(stderr,
                "ds4: ssd-profile prefill-summary steps=%llu tokens=%llu "
                "wall_ms=%.3f ms_per_token=%.3f compute_ms=%.3f "
                "compute_pct=%.1f stall_ms=%.3f stall_pct=%.1f "
                "busy_ms=%.3f hit_pct=%.1f misses=%llu bytes=%.2fMiB "
                "bytes_per_token=%.2f gb_s=%.2f\n",
                (unsigned long long)p->prefill_steps,
                (unsigned long long)p->prefill_tokens,
                p->prefill_wall_ms,
                p->prefill_tokens ?
                    p->prefill_wall_ms / (double)p->prefill_tokens : 0.0,
                p->prefill_wall_ms > p->prefill_stall_ms ?
                    p->prefill_wall_ms - p->prefill_stall_ms : 0.0,
                p->prefill_wall_ms > 0.0 && p->prefill_wall_ms > p->prefill_stall_ms ?
                    100.0 * (p->prefill_wall_ms - p->prefill_stall_ms) /
                        p->prefill_wall_ms : 0.0,
                p->prefill_stall_ms,
                p->prefill_wall_ms > 0.0 ?
                    100.0 * p->prefill_stall_ms / p->prefill_wall_ms : 0.0,
                p->prefill_busy_ms,
                hit_pct,
                (unsigned long long)p->prefill_misses,
                (double)p->prefill_bytes / (1024.0 * 1024.0),
                p->prefill_tokens ?
                    (double)p->prefill_bytes / (double)p->prefill_tokens : 0.0,
                gb_s);
        p->prefill_steps = 0;
        p->prefill_tokens = 0;
        p->prefill_hits = 0;
        p->prefill_misses = 0;
        p->prefill_bytes = 0;
        p->prefill_wall_ms = 0.0;
        p->prefill_stall_ms = 0.0;
        p->prefill_busy_ms = 0.0;
        p->prefill_chunk = 0;
        memset(p->prefill_layer_misses, 0, sizeof(p->prefill_layer_misses));
    }
    if (p->steps == 0) {
        return;
    }
    const uint64_t lookups = p->hits + p->misses;
    const double hit_pct =
        lookups ? 100.0 * (double)p->hits / (double)lookups : 0.0;
    const double miss_mean =
        p->tokens ? (double)p->misses / (double)p->tokens : 0.0;
    const double gb_s = p->busy_ms > 0.0 ?
        (double)p->bytes / (p->busy_ms / 1000.0) / 1e9 : 0.0;
    const double stall_pct = p->wall_ms > 0.0 ?
        100.0 * p->stall_ms / p->wall_ms : 0.0;
    fprintf(stderr,
            "ds4: ssd-profile summary steps=%llu tokens=%llu wall_ms=%.3f "
            "ms_per_token=%.3f compute_ms=%.3f compute_pct=%.1f "
            "stall_ms=%.3f stall_pct=%.1f busy_ms=%.3f hit_pct=%.1f "
            "misses=%llu miss_min=%.2f miss_mean=%.2f miss_max=%.2f "
            "bytes=%.2fMiB bytes_per_token=%.2f gb_s=%.2f "
            "spec_passes=%llu spec_k_mean=%.2f spec_accepted=%llu "
            "spec_misses_per_pass=%.2f spec_ms_per_accepted=%.3f\n",
            (unsigned long long)p->steps,
            (unsigned long long)p->tokens,
            p->wall_ms,
            p->tokens ? p->wall_ms / (double)p->tokens : 0.0,
            p->wall_ms > p->stall_ms ? p->wall_ms - p->stall_ms : 0.0,
            p->wall_ms > 0.0 ?
                100.0 * (p->wall_ms > p->stall_ms ?
                         (p->wall_ms - p->stall_ms) / p->wall_ms : 0.0) : 0.0,
            p->stall_ms,
            stall_pct,
            p->busy_ms,
            hit_pct,
            (unsigned long long)p->misses,
            p->miss_ratio_seen ? p->miss_ratio_min : 0.0,
            miss_mean,
            p->miss_ratio_seen ? p->miss_ratio_max : 0.0,
            (double)p->bytes / (1024.0 * 1024.0),
            p->tokens ? (double)p->bytes / (double)p->tokens : 0.0,
            gb_s,
            (unsigned long long)p->spec_passes,
            p->spec_passes ?
                (double)p->spec_positions / (double)p->spec_passes : 0.0,
            (unsigned long long)p->spec_accepted,
            p->spec_passes ?
                (double)p->spec_misses / (double)p->spec_passes : 0.0,
            p->spec_accepted ?
                p->spec_wall_ms / (double)p->spec_accepted : 0.0);

    p->steps = 0;
    p->tokens = 0;
    p->hits = 0;
    p->misses = 0;
    p->bytes = 0;
    p->wall_ms = 0.0;
    p->stall_ms = 0.0;
    p->busy_ms = 0.0;
    p->miss_ratio_min = 0.0;
    p->miss_ratio_max = 0.0;
    p->miss_ratio_seen = 0;
    p->spec_passes = 0;
    p->spec_positions = 0;
    p->spec_accepted = 0;
    p->spec_misses = 0;
    p->spec_wall_ms = 0.0;
    p->spec_stall_ms = 0.0;
}

static uint32_t ds4_gpu_stream_expert_popcount(uint32_t mask) {
    return (uint32_t)__builtin_popcount(mask);
}

static int ds4_gpu_stream_expert_split_worthwhile(
        uint32_t resident_mask,
        uint32_t missing_mask) {
    if (resident_mask == 0 || missing_mask == 0) return 0;
    return ds4_gpu_stream_expert_popcount(missing_mask) >= 3u;
}

static void ds4_gpu_stream_expert_timing_note_selected(
        double sync_ms,
        double copy_ms,
        double bind_ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_selected_calls++;
    g_stream_expert_timing_selected_sync_ms += sync_ms;
    g_stream_expert_timing_selected_copy_ms += copy_ms;
    g_stream_expert_timing_selected_read_ms += sync_ms + copy_ms;
    g_stream_expert_timing_selected_bind_ms += bind_ms;
}

static void ds4_gpu_stream_expert_timing_note_split(
        uint32_t resident_mask,
        uint32_t missing_mask,
        double   resident_ms,
        double   missing_ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_split_layers++;
    g_stream_expert_timing_split_resident_experts +=
        ds4_gpu_stream_expert_popcount(resident_mask);
    g_stream_expert_timing_split_missing_experts +=
        ds4_gpu_stream_expert_popcount(missing_mask);
    g_stream_expert_timing_split_resident_ms += resident_ms;
    g_stream_expert_timing_split_missing_ms += missing_ms;
}

static void ds4_gpu_stream_expert_timing_note_split_missing_detail(
        double load_ms,
        double slot_ms,
        double prune_ms,
        double addr_ms,
        double wait_ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_split_missing_load_ms += load_ms;
    g_stream_expert_timing_split_missing_slot_ms += slot_ms;
    g_stream_expert_timing_split_missing_prune_ms += prune_ms;
    g_stream_expert_timing_split_missing_addr_ms += addr_ms;
    g_stream_expert_timing_split_missing_wait_ms += wait_ms;
}

static void ds4_gpu_stream_expert_timing_note_load_detail(
        double prepare_ms,
        double pread_ms,
        double install_ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_load_calls++;
    g_stream_expert_timing_load_prepare_ms += prepare_ms;
    g_stream_expert_timing_load_pread_ms += pread_ms;
    g_stream_expert_timing_load_install_ms += install_ms;
}

static void ds4_gpu_stream_expert_timing_note_prepare_batch_reuse(double ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_prepare_batch_reuse_calls++;
    g_stream_expert_timing_prepare_batch_reuse_ms += ms;
}

static void ds4_gpu_stream_expert_timing_note_prepare_buffer(double ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_prepare_buffer_calls++;
    g_stream_expert_timing_prepare_buffer_ms += ms;
}

static void ds4_gpu_stream_expert_timing_note_prepare_task(
        uint32_t experts,
        double   ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_prepare_task_experts += experts;
    g_stream_expert_timing_prepare_task_ms += ms;
}

static void ds4_gpu_stream_expert_timing_note_reuse_scan(
        uint64_t entries,
        double   ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_reuse_scan_calls++;
    g_stream_expert_timing_reuse_scan_entries += entries;
    g_stream_expert_timing_reuse_scan_ms += ms;
}

static void ds4_gpu_stream_expert_timing_note_reuse_clear(double ms) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    g_stream_expert_timing_reuse_clear_ms += ms;
}

static void ds4_gpu_stream_expert_timing_note_cache_class(
        uint32_t resident_mask,
        uint32_t missing_mask) {
    if (!ds4_gpu_stream_expert_timing_summary_enabled()) return;
    const uint32_t resident = ds4_gpu_stream_expert_popcount(resident_mask);
    const uint32_t missing = ds4_gpu_stream_expert_popcount(missing_mask);
    if (missing == 0) {
        g_stream_expert_timing_cache_all_resident_layers++;
    } else if (resident == 0) {
        g_stream_expert_timing_cache_all_missing_layers++;
    } else {
        g_stream_expert_timing_cache_mixed_layers++;
    }
    g_stream_expert_timing_cache_resident_experts += resident;
    g_stream_expert_timing_cache_missing_experts += missing;
}

static int ds4_gpu_stream_expert_readahead_enabled(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_READAHEAD") == NULL;
}

static void ds4_gpu_stream_expert_readahead_range(uint64_t offset, uint64_t len) {
    if (!ds4_gpu_stream_expert_readahead_enabled() || g_model_fd < 0 || len == 0) {
        return;
    }

#if defined(F_RDADVISE)
    const int timing = ds4_gpu_stream_expert_timing_summary_enabled();
    const double t0 = timing ? ds4_gpu_now_ms() : 0.0;
    uint64_t pos = offset;
    uint64_t rem = len;
    while (rem > 0) {
        const uint64_t chunk64 =
            rem > (uint64_t)INT_MAX ? (uint64_t)INT_MAX : rem;
        if (pos > (uint64_t)LLONG_MAX) break;

        struct radvisory ra;
        ra.ra_offset = (off_t)pos;
        ra.ra_count = (int)chunk64;
        (void)fcntl(g_model_fd, F_RDADVISE, &ra);

        pos += chunk64;
        rem -= chunk64;
    }
    if (timing) {
        g_stream_expert_timing_readahead_calls++;
        g_stream_expert_timing_readahead_bytes += len;
        g_stream_expert_timing_readahead_ms += ds4_gpu_now_ms() - t0;
    }
#else
    (void)offset;
    (void)len;
#endif
}

typedef struct {
    uint64_t offset;
    uint64_t len;
    uint8_t *dst;
    uint64_t read_bytes;
    double ms;
    int ok;
} ds4_gpu_stream_expert_pread_task;

_Static_assert(sizeof(ds4_gpu_stream_expert_pread_task) == DS4_MOE_EXACT_PREAD_TASK_BYTES,
               "Exact expert cache planner must match the pread task size");

typedef struct {
    int active;
    const void *model_map;
    uint64_t model_size;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint32_t missing_mask;
    uint32_t load_slots[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t source_slots[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t n_loads;
    uint32_t n_tasks;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    int32_t selected_ids[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint64_t gate_abs_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint64_t up_abs_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint64_t down_abs_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    __strong id<MTLBuffer> gate_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    __strong id<MTLBuffer> up_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    __strong id<MTLBuffer> down_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger gate_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger up_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger down_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    ds4_gpu_stream_expert_pread_task tasks[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED * 3u];
    double start_ms;
    double prepare_ms;
    ds4_ssd_io_job **io_jobs;
    uint32_t n_io_jobs;
    ds4_ssd_io *io_owner;
} ds4_gpu_stream_expert_pending_load;

static ds4_gpu_stream_expert_pending_load g_stream_expert_pending_load;

typedef struct {
    int active;
    const void *model_map;
    uint64_t model_size;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    int32_t selected_ids[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
} ds4_gpu_stream_selected_prefetch;

static ds4_gpu_stream_selected_prefetch g_stream_selected_prefetch;

typedef struct {
    ds4_gpu_stream_expert_pread_task *tasks;
    uint32_t n_tasks;
    uint32_t worker_index;
    uint32_t n_workers;
} ds4_gpu_stream_expert_pread_worker_args;

static void ds4_gpu_stream_expert_cache_note_pread(
        uint32_t layer,
        uint64_t bytes,
        double   ms) {
    if (g_stream_expert_cache_pread_bytes > UINT64_MAX - bytes) {
        g_stream_expert_cache_pread_bytes = UINT64_MAX;
    } else {
        g_stream_expert_cache_pread_bytes += bytes;
    }
    g_stream_expert_cache_pread_ms += ms;
    if (layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) {
        if (g_stream_expert_cache_layer_pread_bytes[layer] > UINT64_MAX - bytes) {
            g_stream_expert_cache_layer_pread_bytes[layer] = UINT64_MAX;
        } else {
            g_stream_expert_cache_layer_pread_bytes[layer] += bytes;
        }
        g_stream_expert_cache_layer_pread_ms[layer] += ms;
    }
}

static uint32_t ds4_gpu_stream_expert_pread_thread_limit(void) {
    uint32_t threads = 9;
    const char *env = getenv("DS4_METAL_STREAMING_EXPERT_PREAD_THREADS");
    if (env && env[0]) {
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0') {
            threads = v > UINT32_MAX ? UINT32_MAX : (uint32_t)v;
        }
    }
    if (threads == 0) threads = 1;
    if (threads > 18) threads = 18;
    return threads;
}

static uint32_t ds4_gpu_stream_expert_pread_thread_count(uint32_t n_tasks) {
    if (n_tasks <= 1) return n_tasks;
    uint32_t threads = ds4_gpu_stream_expert_pread_thread_limit();
    if (threads > n_tasks) threads = n_tasks;
    return threads;
}

static int ds4_gpu_stream_expert_pread_into(
        uint64_t  offset,
        uint64_t  len,
        uint8_t  *dst,
        uint64_t *read_bytes,
        double   *ms_out) {
    if (read_bytes) *read_bytes = 0;
    if (ms_out) *ms_out = 0.0;
    if (g_model_fd < 0 ||
        !dst ||
        len == 0 ||
        offset > (uint64_t)LLONG_MAX ||
        len > (uint64_t)LLONG_MAX - offset) {
        return 0;
    }

    const double t0 = ds4_gpu_now_ms();
    uint64_t pos = 0;
    int ok = 1;
    while (pos < len) {
        const uint64_t rem = len - pos;
        const size_t want = rem > (uint64_t)SSIZE_MAX ? (size_t)SSIZE_MAX : (size_t)rem;
        ssize_t nread;
        do {
            nread = pread(g_model_fd, dst + pos, want, (off_t)(offset + pos));
        } while (nread < 0 && errno == EINTR);
        if (nread <= 0) {
            ok = 0;
            break;
        }
        pos += (uint64_t)nread;
    }
    const double dt = ds4_gpu_now_ms() - t0;
    if (read_bytes) *read_bytes = pos;
    if (ms_out) *ms_out = dt;
    if (!ok || pos != len) {
        fprintf(stderr,
                "ds4: Metal streaming expert explicit pread failed offset=%.2f GiB len=%.2f MiB read=%.2f MiB\n",
                ds4_gpu_gib(offset),
                ds4_gpu_mib(len),
                ds4_gpu_mib(pos));
        return 0;
    }
    return 1;
}

static void *ds4_gpu_stream_expert_pread_worker(void *arg) {
    ds4_gpu_stream_expert_pread_worker_args *wa =
        (ds4_gpu_stream_expert_pread_worker_args *)arg;
    for (uint32_t i = wa->worker_index; i < wa->n_tasks; i += wa->n_workers) {
        ds4_gpu_stream_expert_pread_task *task = &wa->tasks[i];
        task->ok = ds4_gpu_stream_expert_pread_into(task->offset,
                                                    task->len,
                                                    task->dst,
                                                    &task->read_bytes,
                                                    &task->ms);
    }
    return NULL;
}

static pthread_mutex_t g_stream_expert_pread_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stream_expert_pread_pool_start_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_stream_expert_pread_pool_done_cond = PTHREAD_COND_INITIALIZER;
static pthread_t g_stream_expert_pread_pool_threads[18];
static uint32_t g_stream_expert_pread_pool_thread_count;
static uint32_t g_stream_expert_pread_pool_active_workers;
static uint32_t g_stream_expert_pread_pool_remaining_workers;
static uint32_t g_stream_expert_pread_pool_n_tasks;
static uint32_t g_stream_expert_pread_pool_next_task;
static uint64_t g_stream_expert_pread_pool_generation;
static ds4_gpu_stream_expert_pread_task *g_stream_expert_pread_pool_tasks;
static int g_stream_expert_pread_pool_initialized;
static int g_stream_expert_pread_pool_stopping;

static int ds4_gpu_stream_expert_pread_pool_enabled(void) {
    const char *env = getenv("DS4_METAL_STREAMING_EXPERT_PREAD_POOL");
    return !(env && strcmp(env, "0") == 0);
}

static void *ds4_gpu_stream_expert_pread_pool_worker(void *arg) {
    const uint32_t worker_index = (uint32_t)(uintptr_t)arg;
    uint64_t seen_generation = 0;

    for (;;) {
        pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
        while (!g_stream_expert_pread_pool_stopping &&
               g_stream_expert_pread_pool_generation == seen_generation) {
            pthread_cond_wait(&g_stream_expert_pread_pool_start_cond,
                              &g_stream_expert_pread_pool_mutex);
        }
        if (g_stream_expert_pread_pool_stopping) {
            pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
            break;
        }

        seen_generation = g_stream_expert_pread_pool_generation;
        if (worker_index >= g_stream_expert_pread_pool_active_workers) {
            pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
            continue;
        }

        for (;;) {
            const uint32_t task_index =
                g_stream_expert_pread_pool_next_task++;
            if (task_index >= g_stream_expert_pread_pool_n_tasks) break;

            ds4_gpu_stream_expert_pread_task *task =
                &g_stream_expert_pread_pool_tasks[task_index];
            pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);

            task->ok = ds4_gpu_stream_expert_pread_into(task->offset,
                                                        task->len,
                                                        task->dst,
                                                        &task->read_bytes,
                                                        &task->ms);

            pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
        }

        if (g_stream_expert_pread_pool_remaining_workers > 0 &&
            --g_stream_expert_pread_pool_remaining_workers == 0) {
            g_stream_expert_pread_pool_tasks = NULL;
            g_stream_expert_pread_pool_n_tasks = 0;
            g_stream_expert_pread_pool_active_workers = 0;
            pthread_cond_signal(&g_stream_expert_pread_pool_done_cond);
        }
        pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
    }

    return NULL;
}

static int ds4_gpu_stream_expert_pread_pool_init(uint32_t n_threads) {
    if (g_stream_expert_pread_pool_initialized) return 1;
    if (!ds4_gpu_stream_expert_pread_pool_enabled() || n_threads <= 1) return 0;
    if (n_threads > 18) n_threads = 18;

    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    g_stream_expert_pread_pool_thread_count = n_threads;
    g_stream_expert_pread_pool_stopping = 0;
    g_stream_expert_pread_pool_generation = 0;
    g_stream_expert_pread_pool_tasks = NULL;
    g_stream_expert_pread_pool_n_tasks = 0;
    g_stream_expert_pread_pool_next_task = 0;
    g_stream_expert_pread_pool_active_workers = 0;
    g_stream_expert_pread_pool_remaining_workers = 0;
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);

    uint32_t started = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        const int rc = pthread_create(&g_stream_expert_pread_pool_threads[i],
                                      NULL,
                                      ds4_gpu_stream_expert_pread_pool_worker,
                                      (void *)(uintptr_t)i);
        if (rc != 0) {
            fprintf(stderr,
                    "ds4: Metal streaming expert pread pool thread creation failed: %s\n",
                    strerror(rc));
            pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
            g_stream_expert_pread_pool_stopping = 1;
            g_stream_expert_pread_pool_generation++;
            pthread_cond_broadcast(&g_stream_expert_pread_pool_start_cond);
            pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
            for (uint32_t j = 0; j < started; j++) {
                (void)pthread_join(g_stream_expert_pread_pool_threads[j], NULL);
            }
            pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
            g_stream_expert_pread_pool_thread_count = 0;
            g_stream_expert_pread_pool_stopping = 0;
            pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
            return 0;
        }
        started++;
    }

    g_stream_expert_pread_pool_initialized = 1;
    return 1;
}

static int ds4_gpu_stream_expert_pread_pool_begin(
        ds4_gpu_stream_expert_pread_task *tasks,
        uint32_t n_tasks,
        uint32_t n_workers) {
    if (n_workers <= 1) return 0;
    const uint32_t limit = ds4_gpu_stream_expert_pread_thread_limit();
    if (!ds4_gpu_stream_expert_pread_pool_init(limit)) return 0;

    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    if (!g_stream_expert_pread_pool_initialized ||
        g_stream_expert_pread_pool_stopping ||
        g_stream_expert_pread_pool_thread_count == 0) {
        pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
        return 0;
    }
    if (n_workers > g_stream_expert_pread_pool_thread_count) {
        n_workers = g_stream_expert_pread_pool_thread_count;
    }
    if (n_workers == 0) {
        pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
        return 0;
    }

    if (g_stream_expert_pread_pool_remaining_workers != 0 ||
        g_stream_expert_pread_pool_tasks != NULL) {
        pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
        return 0;
    }

    g_stream_expert_pread_pool_tasks = tasks;
    g_stream_expert_pread_pool_n_tasks = n_tasks;
    g_stream_expert_pread_pool_next_task = 0;
    g_stream_expert_pread_pool_active_workers = n_workers;
    g_stream_expert_pread_pool_remaining_workers = n_workers;
    g_stream_expert_pread_pool_generation++;
    pthread_cond_broadcast(&g_stream_expert_pread_pool_start_cond);
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
    return 1;
}

static int ds4_gpu_stream_expert_pread_pool_wait(void) {
    if (!g_stream_expert_pread_pool_initialized) return 0;

    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    while (g_stream_expert_pread_pool_remaining_workers != 0) {
        pthread_cond_wait(&g_stream_expert_pread_pool_done_cond,
                          &g_stream_expert_pread_pool_mutex);
    }
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
    return 1;
}

static int ds4_gpu_stream_expert_pread_pool_dispatch(
        ds4_gpu_stream_expert_pread_task *tasks,
        uint32_t n_tasks,
        uint32_t n_workers) {
    if (!ds4_gpu_stream_expert_pread_pool_begin(tasks, n_tasks, n_workers)) {
        return 0;
    }
    return ds4_gpu_stream_expert_pread_pool_wait();
}

static void ds4_gpu_stream_expert_pread_pool_shutdown(void) {
    if (!g_stream_expert_pread_pool_initialized) return;

    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    g_stream_expert_pread_pool_stopping = 1;
    g_stream_expert_pread_pool_generation++;
    pthread_cond_broadcast(&g_stream_expert_pread_pool_start_cond);
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);

    const uint32_t n_threads = g_stream_expert_pread_pool_thread_count;
    for (uint32_t i = 0; i < n_threads; i++) {
        (void)pthread_join(g_stream_expert_pread_pool_threads[i], NULL);
    }

    pthread_mutex_lock(&g_stream_expert_pread_pool_mutex);
    g_stream_expert_pread_pool_thread_count = 0;
    g_stream_expert_pread_pool_active_workers = 0;
    g_stream_expert_pread_pool_remaining_workers = 0;
    g_stream_expert_pread_pool_n_tasks = 0;
    g_stream_expert_pread_pool_next_task = 0;
    g_stream_expert_pread_pool_tasks = NULL;
    g_stream_expert_pread_pool_initialized = 0;
    g_stream_expert_pread_pool_stopping = 0;
    pthread_mutex_unlock(&g_stream_expert_pread_pool_mutex);
}

static int g_ssd_io_coordinator_switch = -1;
static ds4_ssd_io *g_ssd_io_coordinator;
static int g_ssd_io_coordinator_fd = -1;
static pthread_mutex_t g_ssd_io_coordinator_mu = PTHREAD_MUTEX_INITIALIZER;

static int ds4_gpu_ssd_io_coordinator_enabled(void) {
    if (g_ssd_io_coordinator_switch < 0) {
        const char *env = getenv("DS4_SSD_IO_COORDINATOR");
        g_ssd_io_coordinator_switch =
            env && env[0] && strcmp(env, "0") != 0 ? 1 : 0;
    }
    return g_ssd_io_coordinator_switch;
}

static ds4_ssd_io *ds4_gpu_ssd_io_get(void) {
    if (!g_ssd_streaming_mode || g_model_fd < 0 ||
        (!ds4_gpu_ssd_io_coordinator_enabled() &&
         !ds4_gpu_ssd_prefill_prefetch_enabled())) {
        return NULL;
    }
    pthread_mutex_lock(&g_ssd_io_coordinator_mu);
    if (g_ssd_io_coordinator &&
        g_ssd_io_coordinator_fd != g_model_fd) {
        ds4_gpu_ssd_prefill_stage_release();
        ds4_gpu_stream_expert_cache_prefetch_clear();
        ds4_gpu_stream_expert_pending_load_clear();
        ds4_ssd_io_destroy(g_ssd_io_coordinator);
        g_ssd_io_coordinator = NULL;
        g_ssd_io_coordinator_fd = -1;
    }
    if (!g_ssd_io_coordinator) {
        g_ssd_io_coordinator = ds4_ssd_io_create(
            g_model_fd,
            ds4_ssd_io_default_threads(),
            ds4_ssd_io_default_chunk_bytes(),
            ds4_ssd_io_default_nocache());
        if (g_ssd_io_coordinator)
            g_ssd_io_coordinator_fd = g_model_fd;
    }
    ds4_ssd_io *io = g_ssd_io_coordinator;
    pthread_mutex_unlock(&g_ssd_io_coordinator_mu);
    return io;
}

static void ds4_gpu_ssd_io_shutdown(void) {
    pthread_mutex_lock(&g_ssd_io_coordinator_mu);
    ds4_ssd_io *io = g_ssd_io_coordinator;
    g_ssd_io_coordinator = NULL;
    g_ssd_io_coordinator_fd = -1;
    pthread_mutex_unlock(&g_ssd_io_coordinator_mu);
    if (io) {
        ds4_ssd_io_stats s;
        ds4_ssd_io_get_stats(io, &s);
        if (s.demand_jobs != 0 || s.prefetch_jobs != 0) {
            fprintf(stderr,
                    "ds4: SSD I/O coordinator: threads=%u chunk_bytes=%llu "
                    "demand_jobs=%llu prefetch_jobs=%llu promoted=%llu "
                    "cancelled=%llu demand_chunks=%llu prefetch_chunks=%llu "
                    "demand_bytes=%.2f GiB prefetch_bytes=%.2f GiB "
                    "busy_ms=%.3f elapsed_ms=%.3f\n",
                    ds4_ssd_io_default_threads(),
                    (unsigned long long)ds4_ssd_io_default_chunk_bytes(),
                    (unsigned long long)s.demand_jobs,
                    (unsigned long long)s.prefetch_jobs,
                    (unsigned long long)s.promoted_jobs,
                    (unsigned long long)s.cancelled_jobs,
                    (unsigned long long)s.demand_chunks,
                    (unsigned long long)s.prefetch_chunks,
                    ds4_gpu_gib(s.demand_bytes),
                    ds4_gpu_gib(s.prefetch_bytes),
                    s.busy_ms,
                    s.elapsed_ms);
        }
        ds4_ssd_io_destroy(io);
    }
}

static int ds4_gpu_stream_expert_io_submit_tasks(
        ds4_ssd_io *io,
        ds4_gpu_stream_expert_pread_task *tasks,
        uint32_t n_tasks,
        uint32_t layer,
        ds4_ssd_io_job **jobs) {
    for (uint32_t i = 0; i < n_tasks; i++) {
        const ds4_ssd_io_span span = {
            .offset = tasks[i].offset,
            .len = tasks[i].len,
            .dst = tasks[i].dst,
        };
        jobs[i] = ds4_ssd_io_submit(io, &span, 1, layer, -1,
                                    DS4_SSD_IO_DEMAND);
        if (!jobs[i]) {
            for (uint32_t j = 0; j < i; j++) {
                (void)ds4_ssd_io_cancel(jobs[j]);
                ds4_ssd_io_release(jobs[j]);
                jobs[j] = NULL;
            }
            return 0;
        }
    }
    return 1;
}

static int ds4_gpu_stream_expert_io_wait_tasks(
        ds4_ssd_io *io,
        ds4_gpu_stream_expert_pread_task *tasks,
        uint32_t n_tasks,
        ds4_ssd_io_job **jobs,
        double *wait_ms) {
    (void)io;
    const double t0 = ds4_gpu_now_ms();
    int ok = 1;
    for (uint32_t i = 0; i < n_tasks; i++) {
        const int status = ds4_ssd_io_wait(jobs[i]);
        tasks[i].ok = status == DS4_SSD_IO_OK;
        tasks[i].read_bytes =
            status == DS4_SSD_IO_OK ? tasks[i].len : 0;
        tasks[i].ms = 0.0;
        if (status != DS4_SSD_IO_OK) ok = 0;
    }
    const double elapsed = ds4_gpu_now_ms() - t0;
    for (uint32_t i = 0; i < n_tasks; i++) {
        ds4_ssd_io_release(jobs[i]);
        jobs[i] = NULL;
    }
    if (wait_ms) *wait_ms = elapsed;
    return ok;
}

static int ds4_gpu_stream_expert_pread_tasks(
        ds4_gpu_stream_expert_pread_task *tasks,
        uint32_t n_tasks,
        uint64_t *total_bytes,
        double *wall_ms) {
    if (total_bytes) *total_bytes = 0;
    if (wall_ms) *wall_ms = 0.0;
    if (!tasks || n_tasks == 0) return 1;

    if (g_ssd_streaming_mode && g_model_fd >= 0 &&
        ds4_gpu_ssd_io_coordinator_enabled()) {
        ds4_ssd_io *io = ds4_gpu_ssd_io_get();
        if (io) {
            ds4_ssd_io_job **jobs = calloc(n_tasks, sizeof(jobs[0]));
            if (jobs) {
                const double t0 = ds4_gpu_now_ms();
                for (uint32_t i = 0; i < n_tasks; i++) {
                    tasks[i].ok = 0;
                    tasks[i].read_bytes = 0;
                    tasks[i].ms = 0.0;
                }
                int ok = ds4_gpu_stream_expert_io_submit_tasks(
                    io, tasks, n_tasks, UINT32_MAX, jobs);
                double wait_ms = 0.0;
                if (ok) {
                    ok = ds4_gpu_stream_expert_io_wait_tasks(
                        io, tasks, n_tasks, jobs, &wait_ms);
                }
                const double dt = ds4_gpu_now_ms() - t0;
                uint64_t bytes = 0;
                for (uint32_t i = 0; i < n_tasks; i++) {
                    if (bytes > UINT64_MAX - tasks[i].read_bytes)
                        bytes = UINT64_MAX;
                    else
                        bytes += tasks[i].read_bytes;
                }
                free(jobs);
                if (total_bytes) *total_bytes = bytes;
                if (wall_ms) *wall_ms = dt;
                return ok;
            }
        }
    }

    const uint32_t n_workers =
        ds4_gpu_stream_expert_pread_thread_count(n_tasks);
    const double t0 = ds4_gpu_now_ms();
    int ok = 1;
    if (n_workers <= 1) {
        ds4_gpu_stream_expert_pread_worker_args wa = {
            .tasks = tasks,
            .n_tasks = n_tasks,
            .worker_index = 0,
            .n_workers = 1,
        };
        (void)ds4_gpu_stream_expert_pread_worker(&wa);
    } else if (!ds4_gpu_stream_expert_pread_pool_dispatch(tasks,
                                                          n_tasks,
                                                          n_workers)) {
        pthread_t threads[18];
        ds4_gpu_stream_expert_pread_worker_args args[18];
        uint32_t started = 0;
        for (uint32_t i = 0; i < n_workers; i++) {
            args[i].tasks = tasks;
            args[i].n_tasks = n_tasks;
            args[i].worker_index = i;
            args[i].n_workers = n_workers;
            const int rc = pthread_create(&threads[i],
                                          NULL,
                                          ds4_gpu_stream_expert_pread_worker,
                                          &args[i]);
            if (rc != 0) {
                fprintf(stderr,
                        "ds4: Metal streaming expert pread thread creation failed: %s\n",
                        strerror(rc));
                ok = 0;
                break;
            }
            started++;
        }
        for (uint32_t i = 0; i < started; i++) {
            if (pthread_join(threads[i], NULL) != 0) ok = 0;
        }
    }
    const double dt = ds4_gpu_now_ms() - t0;

    uint64_t bytes = 0;
    double busy_ms = 0.0;
    for (uint32_t i = 0; i < n_tasks; i++) {
        if (!tasks[i].ok) ok = 0;
        busy_ms += tasks[i].ms;
        if (bytes > UINT64_MAX - tasks[i].read_bytes) {
            bytes = UINT64_MAX;
        } else {
            bytes += tasks[i].read_bytes;
        }
    }
    g_stream_expert_profile_read_busy_ms += busy_ms;
    if (total_bytes) *total_bytes = bytes;
    if (wall_ms) *wall_ms = dt;
    return ok;
}

static void ds4_gpu_stream_expert_cache_warn_mlock_failure(
        uint64_t failed_len,
        int      err) {
    if (g_stream_expert_cache_mlock_warned) return;
    g_stream_expert_cache_mlock_warned = 1;

    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    const uint32_t budget = ds4_gpu_stream_expert_cache_requested_budget();
    uint64_t requested = 0;
    if (budget != 0 && g_stream_expert_cache_expert_bytes != 0) {
        requested =
            budget > UINT64_MAX / g_stream_expert_cache_expert_bytes ?
                UINT64_MAX :
                (uint64_t)budget * g_stream_expert_cache_expert_bytes;
    }

    uint64_t suggested_gib = g_stream_expert_cache_mlock_bytes / gib;
    if (suggested_gib > 1) suggested_gib--;

    fprintf(stderr,
            "ds4: warning: streaming expert cache could not mlock all buffers\n");
    if (requested != 0) {
        fprintf(stderr,
                "ds4:   requested cache: %u experts / %.2f GiB\n",
                budget,
                ds4_gpu_gib(requested));
    } else {
        fprintf(stderr,
                "ds4:   requested cache: %u experts\n",
                budget);
    }
    fprintf(stderr,
            "ds4:   locked so far:   %.2f GiB\n",
            ds4_gpu_gib(g_stream_expert_cache_mlock_bytes));
    fprintf(stderr,
            "ds4:   failed buffer:   %.2f MiB (%s)\n",
            ds4_gpu_mib(failed_len),
            err != 0 ? strerror(err) : "mlock unavailable");
    fprintf(stderr,
            "ds4:   macOS may page unlocked expert buffers, causing poor or unstable speed\n");
    if (g_stream_expert_cache_mlock_budget_cap != 0 &&
        g_stream_expert_cache_expert_bytes != 0) {
        const uint64_t capped_bytes =
            g_stream_expert_cache_mlock_budget_cap >
                UINT64_MAX / g_stream_expert_cache_expert_bytes ?
                    UINT64_MAX :
                    (uint64_t)g_stream_expert_cache_mlock_budget_cap *
                        g_stream_expert_cache_expert_bytes;
        fprintf(stderr,
                "ds4:   using locked cache cap: %u experts / %.2f GiB\n",
                g_stream_expert_cache_mlock_budget_cap,
                ds4_gpu_gib(capped_bytes));
    }
    if (suggested_gib != 0) {
        fprintf(stderr,
                "ds4:   try: --ssd-streaming-cache-experts %" PRIu64 "GB\n",
                suggested_gib);
    } else {
        fprintf(stderr,
                "ds4:   try a smaller --ssd-streaming-cache-experts NGB budget\n");
    }
}

static uint32_t ds4_gpu_stream_expert_slab_locked_slot_count(void) {
    uint32_t count = 0;
    uint32_t total = g_stream_expert_cache_slab_total_slots;
    if (total > DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES) {
        total = DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES;
    }
    for (uint32_t slot = 0; slot < total; slot++) {
        if (g_stream_expert_cache_slab_slot_locked[slot]) count++;
    }
    return count;
}

static void ds4_gpu_stream_expert_cache_cap_budget_to_locked(void) {
    uint32_t cap = g_stream_expert_cache_entry_count;
    const uint32_t locked_slots = ds4_gpu_stream_expert_slab_locked_slot_count();
    if (locked_slots != 0 && locked_slots < cap) cap = locked_slots;
    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    uint64_t safe_gib = g_stream_expert_cache_mlock_bytes / gib;
    if (safe_gib > 1) safe_gib--;
    if (safe_gib != 0 && g_stream_expert_cache_expert_bytes != 0) {
        uint64_t safe_bytes =
            safe_gib > UINT64_MAX / gib ? UINT64_MAX : safe_gib * gib;
        uint64_t safe_cap64 = safe_bytes / g_stream_expert_cache_expert_bytes;
        if (safe_cap64 > UINT32_MAX) safe_cap64 = UINT32_MAX;
        if (safe_cap64 != 0 && safe_cap64 < cap) {
            cap = (uint32_t)safe_cap64;
        }
    }
    if (cap == 0) return;
    if (g_stream_expert_cache_mlock_budget_cap == 0 ||
        cap < g_stream_expert_cache_mlock_budget_cap) {
        g_stream_expert_cache_mlock_budget_cap = cap;
    }
}

static id<MTLBuffer> ds4_gpu_stream_expert_alloc_buffer(
        uint64_t  len,
        NSString *label) {
    if (!g_device ||
        len == 0 ||
        len > (uint64_t)NSUIntegerMax) {
        return nil;
    }

    id<MTLBuffer> buffer = [g_device newBufferWithLength:(NSUInteger)len
                                                 options:MTLResourceStorageModeShared];
    if (!buffer) {
        fprintf(stderr,
                "ds4: Metal streaming expert explicit buffer allocation failed (%.2f MiB)\n",
                ds4_gpu_mib(len));
        return nil;
    }
    buffer.label = label;
    g_stream_expert_cache_buffer_allocs++;
    if (g_ssd_streaming_mode) {
        void *ptr = ds4_gpu_buffer_host_bytes(buffer);
        const NSUInteger n = [buffer length];
        const double t0 = ds4_gpu_now_ms();
        if (ptr && n != 0 && mlock(ptr, (size_t)n) == 0) {
            const double dt = ds4_gpu_now_ms() - t0;
            g_stream_expert_cache_mlock_ms += dt;
            if (g_stream_expert_cache_mlock_bytes > UINT64_MAX - (uint64_t)n) {
                g_stream_expert_cache_mlock_bytes = UINT64_MAX;
            } else {
                g_stream_expert_cache_mlock_bytes += (uint64_t)n;
            }
        } else {
            const double dt = ds4_gpu_now_ms() - t0;
            g_stream_expert_cache_mlock_ms += dt;
            g_stream_expert_cache_mlock_failures++;
            if (g_stream_expert_cache_mlock_fail_bytes > UINT64_MAX - (uint64_t)n) {
                g_stream_expert_cache_mlock_fail_bytes = UINT64_MAX;
            } else {
                g_stream_expert_cache_mlock_fail_bytes += (uint64_t)n;
            }
            const int err = ptr && n != 0 ? errno : 0;
            ds4_gpu_stream_expert_cache_cap_budget_to_locked();
            ds4_gpu_stream_expert_cache_warn_mlock_failure((uint64_t)n, err);
            if (getenv("DS4_METAL_STREAMING_EXPERT_BUFFER_MLOCK_PROFILE") != NULL) {
                fprintf(stderr,
                        "ds4: Metal streaming expert buffer mlock failed len=%.2f MiB: %s\n",
                        ds4_gpu_mib((uint64_t)n),
                        err != 0 ? strerror(err) : "mlock unavailable");
            }
            return nil;
        }
    }
    return buffer;
}

static void ds4_gpu_stream_expert_unlock_explicit_buffer(id<MTLBuffer> buffer) {
    if (!g_ssd_streaming_mode || !buffer) return;
    void *ptr = ds4_gpu_buffer_host_bytes(buffer);
    const NSUInteger n = [buffer length];
    if (!ptr || n == 0 || munlock(ptr, (size_t)n) != 0) return;
    if (g_stream_expert_cache_mlock_bytes >= (uint64_t)n) {
        g_stream_expert_cache_mlock_bytes -= (uint64_t)n;
    } else {
        g_stream_expert_cache_mlock_bytes = 0;
    }
}

static int ds4_gpu_stream_expert_combined_buffer_enabled(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_COMBINED_BUFFER") == NULL;
}

static int ds4_gpu_stream_expert_slab_enabled(void) {
    return ds4_gpu_stream_expert_combined_buffer_enabled() &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_SLABS") == NULL;
}

static uint64_t ds4_gpu_stream_expert_slab_target_bytes(void) {
    const uint64_t mib = 1024ull * 1024ull;
    uint64_t target = 4096ull * mib;
    const char *env = getenv("DS4_METAL_STREAMING_EXPERT_SLAB_MB");
    if (env && env[0]) {
        char *end = NULL;
        unsigned long long v = strtoull(env, &end, 10);
        if (end != env && *end == '\0' && v != 0) {
            target = v > UINT64_MAX / mib ? UINT64_MAX : (uint64_t)v * mib;
        }
    }
    return target;
}

static id<MTLBuffer> ds4_gpu_stream_expert_alloc_slab_buffer(
        uint64_t  len,
        NSString *label) {
    if (!g_device ||
        len == 0 ||
        len > (uint64_t)NSUIntegerMax) {
        return nil;
    }

    id<MTLBuffer> buffer = [g_device newBufferWithLength:(NSUInteger)len
                                                 options:MTLResourceStorageModeShared];
    if (!buffer) {
        fprintf(stderr,
                "ds4: Metal streaming expert slab allocation failed (%.2f MiB)\n",
                ds4_gpu_mib(len));
        return nil;
    }
    buffer.label = label;
    g_stream_expert_cache_buffer_allocs++;
    return buffer;
}

static int ds4_gpu_stream_expert_slab_slot_range(
        uint32_t slot,
        uint32_t *slab_index,
        uint64_t *slot_base) {
    for (uint32_t i = 0; i < g_stream_expert_cache_slab_count; i++) {
        const uint32_t start = g_stream_expert_cache_slab_start_slot[i];
        const uint32_t count = g_stream_expert_cache_slab_slot_count[i];
        if (slot < start || slot >= start + count) continue;
        if (slab_index) *slab_index = i;
        if (slot_base) {
            *slot_base =
                (uint64_t)(slot - start) * g_stream_expert_cache_slab_slot_bytes;
        }
        return 1;
    }
    return 0;
}

static int ds4_gpu_stream_expert_slab_slot_for_buffer(
        id<MTLBuffer> buffer,
        NSUInteger    gate_inner,
        uint32_t     *slot_out) {
    if (!buffer || g_stream_expert_cache_slab_slot_bytes == 0 || !slot_out) {
        return 0;
    }
    for (uint32_t i = 0; i < g_stream_expert_cache_slab_count; i++) {
        if (g_stream_expert_cache_slabs[i] != buffer) continue;
        const uint64_t inner = (uint64_t)gate_inner;
        const uint64_t slot_bytes = g_stream_expert_cache_slab_slot_bytes;
        if (slot_bytes == 0 || inner % slot_bytes != 0) return 0;
        const uint64_t local_slot = inner / slot_bytes;
        if (local_slot >= g_stream_expert_cache_slab_slot_count[i]) return 0;
        const uint64_t slot =
            (uint64_t)g_stream_expert_cache_slab_start_slot[i] + local_slot;
        if (slot > UINT32_MAX) return 0;
        *slot_out = (uint32_t)slot;
        return 1;
    }
    return 0;
}

static void ds4_gpu_stream_expert_slab_push_free_slot(uint32_t slot) {
    if (slot >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES ||
        g_stream_expert_cache_free_slot_count >=
            DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES) {
        return;
    }
    g_stream_expert_cache_free_slots[g_stream_expert_cache_free_slot_count++] =
        slot;
}

static int ds4_gpu_stream_expert_slab_lock_slot(uint32_t slot) {
    if (slot >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES ||
        g_stream_expert_cache_slab_slot_locked[slot]) {
        return 1;
    }
    uint32_t slab = UINT32_MAX;
    uint64_t base = 0;
    if (!ds4_gpu_stream_expert_slab_slot_range(slot, &slab, &base) ||
        slab >= g_stream_expert_cache_slab_count ||
        !g_stream_expert_cache_slabs[slab] ||
        g_stream_expert_cache_slab_slot_bytes == 0 ||
        base > (uint64_t)NSUIntegerMax) {
        return 0;
    }

    void *contents = ds4_gpu_buffer_host_bytes(g_stream_expert_cache_slabs[slab]);
    if (!contents) return 0;
    const double t0 = ds4_gpu_now_ms();
    void *ptr = (uint8_t *)contents + (NSUInteger)base;
    const size_t n = (size_t)g_stream_expert_cache_slab_slot_bytes;
    if (mlock(ptr, n) == 0) {
        const double dt = ds4_gpu_now_ms() - t0;
        g_stream_expert_cache_mlock_ms += dt;
        if (g_stream_expert_cache_mlock_bytes >
            UINT64_MAX - g_stream_expert_cache_slab_slot_bytes) {
            g_stream_expert_cache_mlock_bytes = UINT64_MAX;
        } else {
            g_stream_expert_cache_mlock_bytes +=
                g_stream_expert_cache_slab_slot_bytes;
        }
        g_stream_expert_cache_slab_slot_locked[slot] = 1;
        return 1;
    }

    const double dt = ds4_gpu_now_ms() - t0;
    g_stream_expert_cache_mlock_ms += dt;
    g_stream_expert_cache_mlock_failures++;
    if (g_stream_expert_cache_mlock_fail_bytes >
        UINT64_MAX - g_stream_expert_cache_slab_slot_bytes) {
        g_stream_expert_cache_mlock_fail_bytes = UINT64_MAX;
    } else {
        g_stream_expert_cache_mlock_fail_bytes +=
            g_stream_expert_cache_slab_slot_bytes;
    }
    ds4_gpu_stream_expert_cache_cap_budget_to_locked();
    ds4_gpu_stream_expert_cache_warn_mlock_failure(
            g_stream_expert_cache_slab_slot_bytes,
            errno);
    return 0;
}

static int ds4_gpu_stream_expert_slab_unlock_slot(uint32_t slot) {
    if (slot >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES ||
        !g_stream_expert_cache_slab_slot_locked[slot]) {
        return 1;
    }
    uint32_t slab = UINT32_MAX;
    uint64_t base = 0;
    if (!ds4_gpu_stream_expert_slab_slot_range(slot, &slab, &base) ||
        slab >= g_stream_expert_cache_slab_count ||
        !g_stream_expert_cache_slabs[slab] ||
        g_stream_expert_cache_slab_slot_bytes == 0 ||
        base > (uint64_t)NSUIntegerMax) {
        return 0;
    }

    void *contents = ds4_gpu_buffer_host_bytes(g_stream_expert_cache_slabs[slab]);
    if (!contents) return 0;
    void *ptr = (uint8_t *)contents + (NSUInteger)base;
    const size_t n = (size_t)g_stream_expert_cache_slab_slot_bytes;
    if (munlock(ptr, n) != 0) return 0;

    g_stream_expert_cache_slab_slot_locked[slot] = 0;
    if (g_stream_expert_cache_mlock_bytes >= g_stream_expert_cache_slab_slot_bytes) {
        g_stream_expert_cache_mlock_bytes -= g_stream_expert_cache_slab_slot_bytes;
    } else {
        g_stream_expert_cache_mlock_bytes = 0;
    }
    return 1;
}

static int ds4_gpu_stream_expert_slab_slot_buffers(
        uint32_t slot,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        __strong id<MTLBuffer> *gate_buf,
        __strong id<MTLBuffer> *up_buf,
        __strong id<MTLBuffer> *down_buf,
        NSUInteger *gate_inner,
        NSUInteger *up_inner,
        NSUInteger *down_inner) {
    uint32_t slab = UINT32_MAX;
    uint64_t base = 0;
    if (!ds4_gpu_stream_expert_slab_slot_range(slot, &slab, &base) ||
        slab >= g_stream_expert_cache_slab_count ||
        !g_stream_expert_cache_slabs[slab]) {
        return 0;
    }
    if (gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull ||
        base > UINT64_MAX - (gate_expert_bytes * 2ull + down_expert_bytes) ||
        base + gate_expert_bytes * 2ull + down_expert_bytes >
            (uint64_t)NSUIntegerMax) {
        return 0;
    }
    id<MTLBuffer> b = g_stream_expert_cache_slabs[slab];
    if (!ds4_gpu_stream_expert_slab_lock_slot(slot)) return 0;
    *gate_buf = b;
    *up_buf = b;
    *down_buf = b;
    *gate_inner = (NSUInteger)base;
    *up_inner = (NSUInteger)(base + gate_expert_bytes);
    *down_inner = (NSUInteger)(base + gate_expert_bytes * 2ull);
    return 1;
}

static int ds4_gpu_stream_expert_alloc_slab_slot(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        __strong id<MTLBuffer> *gate_buf,
        __strong id<MTLBuffer> *up_buf,
        __strong id<MTLBuffer> *down_buf,
        NSUInteger *gate_inner,
        NSUInteger *up_inner,
        NSUInteger *down_inner) {
    if (!ds4_gpu_stream_expert_slab_enabled() ||
        !gate_buf || !up_buf || !down_buf ||
        !gate_inner || !up_inner || !down_inner ||
        gate_expert_bytes == 0 || down_expert_bytes == 0 ||
        gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull) {
        return 0;
    }

    uint64_t slot_bytes = gate_expert_bytes * 2ull + down_expert_bytes;
    if (g_stream_expert_cache_largest_slot && slot_bytes < g_stream_expert_cache_expert_bytes)
        slot_bytes = g_stream_expert_cache_expert_bytes;
    if (slot_bytes == 0 || slot_bytes > (uint64_t)NSUIntegerMax) return 0;
    const uint64_t page = (uint64_t)getpagesize();
    if (page != 0) {
        slot_bytes = round_up_u64(slot_bytes, page);
        if (slot_bytes == 0 || slot_bytes > (uint64_t)NSUIntegerMax) return 0;
    }
    if (g_stream_expert_cache_slab_slot_bytes != 0 &&
        g_stream_expert_cache_slab_slot_bytes != slot_bytes) {
        return 0;
    }
    g_stream_expert_cache_slab_slot_bytes = slot_bytes;

    if (g_stream_expert_cache_free_slot_count != 0) {
        const uint32_t slot =
            g_stream_expert_cache_free_slots[--g_stream_expert_cache_free_slot_count];
        return ds4_gpu_stream_expert_slab_slot_buffers(slot,
                                                       gate_expert_bytes,
                                                       down_expert_bytes,
                                                       gate_buf,
                                                       up_buf,
                                                       down_buf,
                                                       gate_inner,
                                                       up_inner,
                                                       down_inner);
    }

    uint32_t slab = g_stream_expert_cache_slab_count;
    if (slab != 0 &&
        g_stream_expert_cache_slab_slots_used[slab - 1] <
            g_stream_expert_cache_slab_slot_count[slab - 1]) {
        slab--;
    } else {
        if (g_stream_expert_cache_slab_count >=
            DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS) {
            return 0;
        }
        const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
        if (budget != 0 && g_stream_expert_cache_slab_total_slots >= budget) {
            return 0;
        }
        uint64_t target = ds4_gpu_stream_expert_slab_target_bytes();
        uint64_t slots64 = target / slot_bytes;
        if (slots64 == 0) slots64 = 1;
        if (slots64 > UINT32_MAX) slots64 = UINT32_MAX;
        uint32_t slots = (uint32_t)slots64;
        if (budget != 0) {
            const uint32_t remaining =
                budget - g_stream_expert_cache_slab_total_slots;
            if (slots > remaining) slots = remaining;
        }
        if (slots == 0) return 0;
        id<MTLBuffer> slab_buffer = nil;
        while (slots != 0) {
            if ((uint64_t)slots <= UINT64_MAX / slot_bytes &&
                (uint64_t)slots * slot_bytes <= (uint64_t)NSUIntegerMax) {
                slab_buffer =
                    ds4_gpu_stream_expert_alloc_slab_buffer(
                            (uint64_t)slots * slot_bytes,
                            @"ds4_stream_expert_slab");
                if (slab_buffer) break;
            }
            slots /= 2u;
        }
        if (!slab_buffer || slots == 0) return 0;

        slab = g_stream_expert_cache_slab_count++;
        g_stream_expert_cache_slabs[slab] = slab_buffer;
        ds4_gpu_stream_residency_add(slab_buffer);
        g_stream_expert_cache_slab_start_slot[slab] =
            g_stream_expert_cache_slab_total_slots;
        g_stream_expert_cache_slab_slot_count[slab] = slots;
        g_stream_expert_cache_slab_slots_used[slab] = 0;
        g_stream_expert_cache_slab_total_slots += slots;
    }

    const uint32_t local_slot = g_stream_expert_cache_slab_slots_used[slab]++;
    const uint32_t slot =
        g_stream_expert_cache_slab_start_slot[slab] + local_slot;
    return ds4_gpu_stream_expert_slab_slot_buffers(slot,
                                                   gate_expert_bytes,
                                                   down_expert_bytes,
                                                   gate_buf,
                                                   up_buf,
                                                   down_buf,
                                                   gate_inner,
                                                   up_inner,
                                                   down_inner);
}

static uint64_t ds4_gpu_stream_expert_buffer_object_count(
        id<MTLBuffer> gate,
        id<MTLBuffer> up,
        id<MTLBuffer> down) {
    if (!gate || !up || !down) return 0;
    if (gate == up && gate == down) return 1;
    if (gate == up || gate == down || up == down) return 2;
    return 3;
}

static int ds4_gpu_stream_expert_evict_dontneed_enabled(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_EVICT_DONTNEED") != NULL &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_EVICT_DONTNEED") == NULL;
}

static void ds4_gpu_stream_expert_evict_dontneed_range(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len) {
    if (!ds4_gpu_stream_expert_evict_dontneed_enabled() ||
        !model_map ||
        model_size == 0 ||
        offset > model_size ||
        len == 0 ||
        len > model_size - offset) {
        return;
    }

#if defined(POSIX_MADV_DONTNEED)
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t page_offset = offset & ~(page - 1);
    const uint64_t leading = offset - page_offset;
    if (len > UINT64_MAX - leading ||
        leading + len > UINT64_MAX - (page - 1)) {
        return;
    }
    uint64_t advise_bytes = round_up_u64(leading + len, page);
    if (advise_bytes > model_size - page_offset) {
        advise_bytes = model_size - page_offset;
    }
    if (advise_bytes == 0 || advise_bytes > (uint64_t)SIZE_MAX) return;

    const uintptr_t base = (uintptr_t)model_map;
    if (page_offset > (uint64_t)(UINTPTR_MAX - base)) return;
    void *addr = (void *)(base + (uintptr_t)page_offset);
    const int rc = posix_madvise(addr, (size_t)advise_bytes, POSIX_MADV_DONTNEED);
    if (rc == 0) {
        if (g_stream_expert_cache_evict_advise_bytes > UINT64_MAX - advise_bytes) {
            g_stream_expert_cache_evict_advise_bytes = UINT64_MAX;
        } else {
            g_stream_expert_cache_evict_advise_bytes += advise_bytes;
        }
    } else if (getenv("DS4_METAL_STREAMING_EXPERT_EVICT_DONTNEED_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal streaming expert evict DONTNEED failed offset=%.2f GiB len=%.2f MiB: %s\n",
                ds4_gpu_gib(offset),
                ds4_gpu_mib(len),
                strerror(rc));
    }
#else
    (void)model_map;
    (void)model_size;
    (void)offset;
    (void)len;
#endif
}

static int ds4_gpu_stream_expert_split_requested(void) {
    return g_ssd_streaming_mode;
}

static uint32_t ds4_gpu_stream_expert_split_min_decode_tokens(void) {
    return 4;
}

static uint32_t ds4_gpu_stream_expert_split_min_cached(void) {
    uint32_t min_cached = 1024;
    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget != 0 && budget < min_cached * 2u) {
        min_cached = budget / 2u;
    }
    return min_cached;
}

static int ds4_gpu_stream_expert_split_ready(void) {
    if (!ds4_gpu_stream_expert_split_requested()) return 0;
    if (g_stream_expert_cache_decode_tokens <
        ds4_gpu_stream_expert_split_min_decode_tokens()) {
        return 0;
    }
    return g_stream_expert_cache_entry_count >=
           ds4_gpu_stream_expert_split_min_cached();
}

static void ds4_gpu_stream_expert_cache_decay_route_hotness(void) {
    for (uint32_t layer = 0;
         layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
         layer++) {
        for (uint32_t expert = 0;
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert++) {
            g_stream_expert_cache_route_hotness[layer][expert] >>= 1;
        }
    }
}

void ds4_gpu_stream_expert_cache_reset_route_hotness(void) {
    memset(g_stream_expert_cache_route_hotness,
           0,
           sizeof(g_stream_expert_cache_route_hotness));
    g_stream_expert_cache_hotness_decay_token =
        g_stream_expert_cache_decode_tokens;
}

static void ds4_gpu_stream_expert_cache_maybe_decay_route_hotness(void) {
    if (g_stream_expert_cache_decode_tokens == 0) return;
    if (g_stream_expert_cache_hotness_decay_token == 0) {
        g_stream_expert_cache_hotness_decay_token =
            g_stream_expert_cache_decode_tokens;
        return;
    }
    while (g_stream_expert_cache_decode_tokens -
           g_stream_expert_cache_hotness_decay_token >=
           DS4_METAL_STREAM_EXPERT_HOTNESS_DECAY_TOKENS) {
        ds4_gpu_stream_expert_cache_decay_route_hotness();
        g_stream_expert_cache_hotness_decay_token +=
            DS4_METAL_STREAM_EXPERT_HOTNESS_DECAY_TOKENS;
    }
}

static void ds4_gpu_stream_expert_cache_note_route_hotness(
        uint32_t layer,
        uint32_t expert,
        uint32_t amount) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        amount == 0) {
        return;
    }
    uint32_t *hotness = &g_stream_expert_cache_route_hotness[layer][expert];
    if (*hotness > UINT32_MAX - amount) {
        *hotness = UINT32_MAX;
    } else {
        *hotness += amount;
    }
}

static void ds4_gpu_stream_expert_cache_note_selected_hotness(
        uint32_t       layer,
        const int32_t *selected_ids,
        uint32_t       n_selected) {
    if (!selected_ids ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_selected == 0) {
        return;
    }
    ds4_gpu_stream_expert_cache_maybe_decay_route_hotness();
    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected_ids[i] < 0 ||
            selected_ids[i] >=
                (int32_t)DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
            continue;
        }
        ds4_gpu_stream_expert_cache_note_route_hotness(
                layer,
                (uint32_t)selected_ids[i],
                1);
    }
}

static void ds4_gpu_stream_expert_cache_note_frequency_hotness(
        uint32_t        layer,
        const uint32_t *frequency,
        uint32_t        n_total_expert) {
    if (!frequency || layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) {
        return;
    }
    if (n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        n_total_expert = DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
    }
    ds4_gpu_stream_expert_cache_maybe_decay_route_hotness();
    for (uint32_t expert = 0; expert < n_total_expert; expert++) {
        ds4_gpu_stream_expert_cache_note_route_hotness(layer,
                                                       expert,
                                                       frequency[expert]);
    }
}

static void ds4_gpu_stream_expert_cache_note_token(uint32_t layer_index) {
    if (!g_ssd_streaming_mode ||
        g_stream_expert_cache_decode_tokens == UINT64_MAX) {
        return;
    }
    if (layer_index < g_stream_expert_cache_first_decode_layer)
        g_stream_expert_cache_first_decode_layer = layer_index;
    if (layer_index != g_stream_expert_cache_first_decode_layer) return;
    g_stream_expert_cache_decode_tokens++;
    ds4_gpu_stream_expert_cache_maybe_decay_route_hotness();
}

static int ds4_gpu_stream_expert_addr_table_requested(void) {
    return g_ssd_streaming_mode &&
           (getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_ADDR_TABLE") != NULL ||
            getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_HIT_VALIDATOR") != NULL ||
            getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_MASKED_ADDR") != NULL ||
            g_stream_expert_addr_table_building ||
            (getenv("DS4_METAL_ENABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR") != NULL &&
             getenv("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR") == NULL) ||
            ds4_gpu_stream_expert_split_requested()) &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") == NULL;
}

static int ds4_gpu_streaming_prefill_full_layer_active(void) {
    return g_glm_streaming_prefill_full_layer_runtime ||
           getenv("DS4_METAL_GLM_STREAMING_PREFILL_FULL_LAYER") != NULL;
}

static uint64_t ds4_gpu_buffer_address(id<MTLBuffer> buffer, NSUInteger inner) {
    if (!buffer) return 0;
#if TARGET_OS_OSX
    if (@available(macOS 13.0, *)) {
        return (uint64_t)[buffer gpuAddress] + (uint64_t)inner;
    }
#endif
    return 0;
}

static int ds4_gpu_stream_expert_cache_ensure_addr_buffers(uint32_t layer) {
    if (!g_device ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) {
        return 0;
    }

    const NSUInteger bytes =
        (NSUInteger)DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT * sizeof(uint64_t);
    id<MTLBuffer> buffers[3] = {
        g_stream_expert_cache_gate_addr_buffers[layer],
        g_stream_expert_cache_up_addr_buffers[layer],
        g_stream_expert_cache_down_addr_buffers[layer],
    };
    for (uint32_t i = 0; i < 3; i++) {
        if (buffers[i]) continue;
        id<MTLBuffer> b = [g_device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "ds4: Metal streaming expert address table allocation failed\n");
            return 0;
        }
        b.label =
            i == 0 ? @"ds4_stream_expert_gate_addresses" :
            (i == 1 ? @"ds4_stream_expert_up_addresses" :
                      @"ds4_stream_expert_down_addresses");
        memset([b contents], 0, bytes);
        if (i == 0) {
            g_stream_expert_cache_gate_addr_buffers[layer] = b;
        } else if (i == 1) {
            g_stream_expert_cache_up_addr_buffers[layer] = b;
        } else {
            g_stream_expert_cache_down_addr_buffers[layer] = b;
        }
    }
    return 1;
}

static void ds4_gpu_stream_expert_cache_zero_addr_slot(uint32_t layer, uint32_t expert) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        return;
    }

    id<MTLBuffer> buffers[3] = {
        g_stream_expert_cache_gate_addr_buffers[layer],
        g_stream_expert_cache_up_addr_buffers[layer],
        g_stream_expert_cache_down_addr_buffers[layer],
    };
    const NSUInteger off = (NSUInteger)expert * sizeof(uint64_t);
    for (uint32_t i = 0; i < 3; i++) {
        if (!buffers[i]) continue;
        uint64_t *addr = (uint64_t *)((uint8_t *)[buffers[i] contents] + off);
        *addr = 0;
    }
}

static int ds4_gpu_stream_expert_cache_set_addr_slot_raw(
        uint32_t      layer,
        uint32_t      expert,
        id<MTLBuffer> gate_buffer,
        NSUInteger    gate_inner,
        id<MTLBuffer> up_buffer,
        NSUInteger    up_inner,
        id<MTLBuffer> down_buffer,
        NSUInteger    down_inner) {
    if (!ds4_gpu_stream_expert_cache_ensure_addr_buffers(layer)) return 0;

    const uint64_t values[3] = {
        ds4_gpu_buffer_address(gate_buffer, gate_inner),
        ds4_gpu_buffer_address(up_buffer, up_inner),
        ds4_gpu_buffer_address(down_buffer, down_inner),
    };
    if (values[0] == 0 || values[1] == 0 || values[2] == 0) {
        fprintf(stderr, "ds4: Metal streaming expert address table requires GPU addresses\n");
        return 0;
    }

    id<MTLBuffer> buffers[3] = {
        g_stream_expert_cache_gate_addr_buffers[layer],
        g_stream_expert_cache_up_addr_buffers[layer],
        g_stream_expert_cache_down_addr_buffers[layer],
    };
    const NSUInteger off = (NSUInteger)expert * sizeof(uint64_t);
    for (uint32_t i = 0; i < 3; i++) {
        uint64_t *addr = (uint64_t *)((uint8_t *)[buffers[i] contents] + off);
        *addr = values[i];
    }
    return 1;
}

static int ds4_gpu_stream_expert_cache_set_addr_slot(
        uint32_t      layer,
        uint32_t      expert,
        id<MTLBuffer> gate_buffer,
        NSUInteger    gate_inner,
        id<MTLBuffer> up_buffer,
        NSUInteger    up_inner,
        id<MTLBuffer> down_buffer,
        NSUInteger    down_inner) {
    if (!ds4_gpu_stream_expert_addr_table_requested()) return 1;
    return ds4_gpu_stream_expert_cache_set_addr_slot_raw(layer,
                                                         expert,
                                                         gate_buffer,
                                                         gate_inner,
                                                         up_buffer,
                                                         up_inner,
                                                         down_buffer,
                                                         down_inner);
}

static int ds4_gpu_stream_expert_cache_addr_buffers(
        uint32_t       layer,
        id<MTLBuffer> *gate,
        id<MTLBuffer> *up,
        id<MTLBuffer> *down) {
    if (!ds4_gpu_stream_expert_cache_ensure_addr_buffers(layer)) return 0;
    if (gate) *gate = g_stream_expert_cache_gate_addr_buffers[layer];
    if (up) *up = g_stream_expert_cache_up_addr_buffers[layer];
    if (down) *down = g_stream_expert_cache_down_addr_buffers[layer];
    return g_stream_expert_cache_gate_addr_buffers[layer] &&
           g_stream_expert_cache_up_addr_buffers[layer] &&
           g_stream_expert_cache_down_addr_buffers[layer];
}

static void ds4_gpu_stream_full_expert_addr_clear_layer(uint32_t layer) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) return;
    ds4_gpu_stream_expert_cache_entry *e = &g_stream_full_expert_addr_entry[layer];
    e->gate_buffer = nil;
    e->up_buffer = nil;
    e->down_buffer = nil;
    e->model_map = NULL;
    e->model_size = 0;
    e->gate_abs_offset = 0;
    e->up_abs_offset = 0;
    e->down_abs_offset = 0;
    e->gate_expert_bytes = 0;
    e->down_expert_bytes = 0;
    e->logical_bytes = 0;
    e->last_used = 0;
    e->use_count = 0;
    e->gate_inner = 0;
    e->up_inner = 0;
    e->down_inner = 0;
    e->slab_slot = 0;
    e->valid = 0;
    e->slab_backed = 0;
}

static void ds4_gpu_stream_expert_cache_clear_entry_internal(
        uint32_t                                  layer,
        uint32_t                                  expert,
        int                                       count_eviction,
        int                                       recycle_slab_slot,
        ds4_gpu_stream_expert_reusable_buffers   *reuse) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        return;
    }
    if (reuse) {
        reuse->gate_buffer = nil;
        reuse->up_buffer = nil;
        reuse->down_buffer = nil;
        reuse->gate_inner = 0;
        reuse->up_inner = 0;
        reuse->down_inner = 0;
    }
    ds4_gpu_stream_expert_cache_entry *e =
        &g_stream_expert_cache[layer][expert];
    if (!e->valid) return;
    if (ds4_gpu_stream_expert_cache_entry_inflight(e)) {
        return;
    }

    const uint64_t bytes = e->logical_bytes;
    ds4_gpu_stream_expert_evict_dontneed_range(e->model_map,
                                               e->model_size,
                                               e->gate_abs_offset,
                                               e->gate_expert_bytes);
    ds4_gpu_stream_expert_evict_dontneed_range(e->model_map,
                                               e->model_size,
                                               e->up_abs_offset,
                                               e->gate_expert_bytes);
    ds4_gpu_stream_expert_evict_dontneed_range(e->model_map,
                                               e->model_size,
                                               e->down_abs_offset,
                                               e->down_expert_bytes);
    ds4_gpu_stream_expert_cache_zero_addr_slot(layer, expert);
    if (reuse) {
        reuse->gate_buffer = e->gate_buffer;
        reuse->up_buffer = e->up_buffer;
        reuse->down_buffer = e->down_buffer;
        reuse->gate_inner = e->gate_inner;
        reuse->up_inner = e->up_inner;
        reuse->down_inner = e->down_inner;
    } else if (e->slab_backed && recycle_slab_slot) {
        ds4_gpu_stream_expert_slab_push_free_slot(e->slab_slot);
    } else if (!e->slab_backed) {
        ds4_gpu_stream_expert_unlock_explicit_buffer(e->gate_buffer);
        if (e->up_buffer != e->gate_buffer) {
            ds4_gpu_stream_expert_unlock_explicit_buffer(e->up_buffer);
        }
        if (e->down_buffer != e->gate_buffer &&
            e->down_buffer != e->up_buffer) {
            ds4_gpu_stream_expert_unlock_explicit_buffer(e->down_buffer);
        }
    }
    e->gate_buffer = nil;
    e->up_buffer = nil;
    e->down_buffer = nil;
    e->model_map = NULL;
    e->model_size = 0;
    e->gate_abs_offset = 0;
    e->up_abs_offset = 0;
    e->down_abs_offset = 0;
    e->gate_expert_bytes = 0;
    e->down_expert_bytes = 0;
    e->logical_bytes = 0;
    e->last_used = 0;
    e->use_count = 0;
    e->gate_inner = 0;
    e->up_inner = 0;
    e->down_inner = 0;
    e->inflight_seq = 0;
    e->slab_slot = 0;
    e->valid = 0;
    e->slab_backed = 0;

    if (g_stream_expert_cache_layer_count[layer] > 0) {
        g_stream_expert_cache_layer_count[layer]--;
    }
    if (g_stream_expert_cache_entry_count > 0) {
        g_stream_expert_cache_entry_count--;
    }
    if (g_stream_expert_cache_bytes >= bytes) {
        g_stream_expert_cache_bytes -= bytes;
    } else {
        g_stream_expert_cache_bytes = 0;
    }
    if (count_eviction) {
        g_stream_expert_cache_evictions++;
        g_stream_expert_cache_layer_evictions[layer]++;
    }
}

static void ds4_gpu_stream_expert_cache_clear_entry(
        uint32_t layer,
        uint32_t expert,
        int      count_eviction) {
    ds4_gpu_stream_expert_cache_clear_entry_internal(layer,
                                                     expert,
                                                     count_eviction,
                                                     1,
                                                     NULL);
}

static void ds4_gpu_stream_expert_cache_clear_all(int reset_stats) {
    ds4_gpu_stream_expert_cache_prefetch_clear();
    ds4_gpu_stream_expert_pending_load_clear();
    g_stream_expert_cache_done_seq = g_stream_expert_cache_cb_seq;
    g_stream_expert_cache_batch_seq = 0;
    g_stream_expert_cache_owned_seq = 0;
    g_stream_expert_cache_pending_max_seq = 0;
    for (uint32_t layer = 0; layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; layer++) {
        for (uint32_t expert = 0; expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; expert++) {
            g_stream_expert_cache[layer][expert].inflight_seq = 0;
            ds4_gpu_stream_expert_cache_clear_entry(layer, expert, 0);
        }
        ds4_gpu_stream_full_expert_addr_clear_layer(layer);
        g_stream_expert_cache_layer_count[layer] = 0;
        g_stream_expert_cache_gate_addr_buffers[layer] = nil;
        g_stream_expert_cache_up_addr_buffers[layer] = nil;
        g_stream_expert_cache_down_addr_buffers[layer] = nil;
    }
    g_stream_expert_cache_bytes = 0;
    g_stream_expert_cache_entry_count = 0;
    for (uint32_t i = 0; i < g_stream_expert_cache_slab_total_slots; i++)
        ds4_gpu_stream_expert_slab_unlock_slot(i);
    for (uint32_t i = 0; i < g_stream_expert_cache_slab_count; i++) {
        ds4_gpu_stream_residency_remove(g_stream_expert_cache_slabs[i]);
        g_stream_expert_cache_slabs[i] = nil;
        g_stream_expert_cache_slab_start_slot[i] = 0;
        g_stream_expert_cache_slab_slot_count[i] = 0;
        g_stream_expert_cache_slab_slots_used[i] = 0;
    }
    g_stream_expert_cache_slab_count = 0;
    g_stream_expert_cache_slab_total_slots = 0;
    g_stream_expert_cache_free_slot_count = 0;
    g_stream_expert_cache_slab_slot_bytes = 0;
    memset(g_stream_expert_cache_slab_slot_locked,
           0,
           sizeof(g_stream_expert_cache_slab_slot_locked));
    if (reset_stats) {
        g_stream_expert_cache_hits = 0;
        g_stream_expert_cache_misses = 0;
        g_stream_expert_cache_evictions = 0;
        g_stream_expert_cache_wraps = 0;
        g_stream_expert_cache_clock = 0;
        g_stream_expert_cache_evict_advise_bytes = 0;
        g_stream_expert_cache_willneed_advise_bytes = 0;
        g_stream_expert_cache_pread_bytes = 0;
        g_stream_expert_cache_pread_ms = 0.0;
        g_stream_expert_cache_mlock_bytes = 0;
        g_stream_expert_cache_mlock_fail_bytes = 0;
        g_stream_expert_cache_mlock_failures = 0;
        g_stream_expert_cache_mlock_ms = 0.0;
        g_stream_expert_cache_mlock_warned = 0;
        g_stream_expert_cache_mlock_budget_cap = 0;
        g_stream_expert_cache_mlock_relief_applied = 0;
        g_stream_expert_cache_buffer_allocs = 0;
        g_stream_expert_cache_buffer_reuses = 0;
        g_stream_expert_cache_decode_tokens = 0;
        g_stream_expert_cache_first_decode_layer = UINT32_MAX;
        g_stream_expert_cache_hotness_decay_token = 0;
        memset(g_stream_expert_cache_route_hotness,
               0,
               sizeof(g_stream_expert_cache_route_hotness));
        g_stream_expert_timing_selected_calls = 0;
        g_stream_expert_timing_selected_read_ms = 0.0;
        g_stream_expert_timing_selected_sync_ms = 0.0;
        g_stream_expert_timing_selected_copy_ms = 0.0;
        g_stream_expert_timing_selected_bind_ms = 0.0;
        g_stream_expert_timing_split_layers = 0;
        g_stream_expert_timing_split_resident_experts = 0;
        g_stream_expert_timing_split_missing_experts = 0;
        g_stream_expert_timing_split_resident_ms = 0.0;
        g_stream_expert_timing_split_missing_ms = 0.0;
        g_stream_expert_timing_split_missing_load_ms = 0.0;
        g_stream_expert_timing_split_missing_slot_ms = 0.0;
        g_stream_expert_timing_split_missing_prune_ms = 0.0;
        g_stream_expert_timing_split_missing_addr_ms = 0.0;
        g_stream_expert_timing_split_missing_wait_ms = 0.0;
        g_stream_expert_timing_load_calls = 0;
        g_stream_expert_timing_load_prepare_ms = 0.0;
        g_stream_expert_timing_load_pread_ms = 0.0;
        g_stream_expert_timing_load_install_ms = 0.0;
        g_stream_expert_timing_prepare_batch_reuse_calls = 0;
        g_stream_expert_timing_prepare_batch_reuse_ms = 0.0;
        g_stream_expert_timing_prepare_buffer_calls = 0;
        g_stream_expert_timing_prepare_buffer_ms = 0.0;
        g_stream_expert_timing_prepare_task_experts = 0;
        g_stream_expert_timing_prepare_task_ms = 0.0;
        g_stream_expert_timing_reuse_scan_calls = 0;
        g_stream_expert_timing_reuse_scan_entries = 0;
        g_stream_expert_timing_reuse_scan_ms = 0.0;
        g_stream_expert_timing_reuse_clear_ms = 0.0;
        g_stream_expert_timing_readahead_calls = 0;
        g_stream_expert_timing_readahead_bytes = 0;
        g_stream_expert_timing_readahead_ms = 0.0;
        g_stream_expert_timing_cache_all_resident_layers = 0;
        g_stream_expert_timing_cache_all_missing_layers = 0;
        g_stream_expert_timing_cache_mixed_layers = 0;
        g_stream_expert_timing_cache_resident_experts = 0;
        g_stream_expert_timing_cache_missing_experts = 0;
        g_stream_expert_timing_last_report =
            (ds4_gpu_stream_expert_timing_snapshot){0};
        memset(g_stream_expert_cache_layer_hits,
               0,
               sizeof(g_stream_expert_cache_layer_hits));
        memset(g_stream_expert_cache_layer_misses,
               0,
               sizeof(g_stream_expert_cache_layer_misses));
        memset(g_stream_expert_cache_layer_evictions,
               0,
               sizeof(g_stream_expert_cache_layer_evictions));
        memset(g_stream_expert_cache_layer_pread_bytes,
               0,
               sizeof(g_stream_expert_cache_layer_pread_bytes));
        memset(g_stream_expert_cache_layer_pread_ms,
               0,
               sizeof(g_stream_expert_cache_layer_pread_ms));
    }
}

static void ds4_gpu_stream_expert_cache_release_for_direct(void) {
    if (g_stream_expert_cache_entry_count || g_stream_expert_cache_slab_count ||
        g_stream_expert_pending_load.active) {
        ds4_gpu_stream_expert_cache_clear_all(0);
        return;
    }
    for (uint32_t layer = 0; layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER; layer++) {
        if (g_stream_full_expert_addr_entry[layer].valid || g_stream_expert_cache_gate_addr_buffers[layer] ||
            g_stream_expert_cache_up_addr_buffers[layer] || g_stream_expert_cache_down_addr_buffers[layer]) {
            ds4_gpu_stream_expert_cache_clear_all(0);
            return;
        }
    }
}

static int ds4_gpu_stream_expert_cache_is_protected(
        uint32_t expert,
        const int32_t *protect_ids,
        uint32_t n_protect) {
    if (!protect_ids) return 0;
    for (uint32_t i = 0; i < n_protect; i++) {
        if (protect_ids[i] >= 0 && (uint32_t)protect_ids[i] == expert) {
            return 1;
        }
    }
    return 0;
}

static void ds4_gpu_stream_expert_cache_prune_layer(
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        const int32_t *protect_ids,
        uint32_t n_protect) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) return;
    uint32_t cap = ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                             n_total_expert,
                                                             n_selected);
    if (cap == 0) return;

    while (g_stream_expert_cache_layer_count[layer] > cap) {
        uint32_t victim = UINT32_MAX;
        uint32_t lowest_hotness = UINT32_MAX;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t expert = 0; expert < n_total_expert; expert++) {
            ds4_gpu_stream_expert_cache_entry *e =
                &g_stream_expert_cache[layer][expert];
            if (!e->valid ||
                ds4_gpu_stream_expert_cache_entry_inflight(e) ||
                ds4_gpu_stream_expert_cache_is_protected(expert, protect_ids, n_protect)) {
                continue;
            }
            const uint32_t hotness =
                g_stream_expert_cache_route_hotness[layer][expert];
            if (hotness < lowest_hotness ||
                (hotness == lowest_hotness && e->last_used < oldest)) {
                lowest_hotness = hotness;
                oldest = e->last_used;
                victim = expert;
            }
        }
        if (victim == UINT32_MAX) break;
        ds4_gpu_stream_expert_cache_clear_entry(layer, victim, 1);
    }
}

static int ds4_gpu_stream_expert_cache_entry_protected(
        uint32_t layer,
        uint32_t expert,
        uint32_t protect_layer,
        const int32_t *protect_ids,
        uint32_t n_protect) {
    if (layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER &&
        expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
        ds4_gpu_stream_expert_cache_entry_inflight(
                &g_stream_expert_cache[layer][expert])) {
        return 1;
    }
    if (layer == g_stream_expert_seed_protect_layer &&
        ds4_gpu_stream_expert_cache_is_protected(expert,
                                                 g_stream_expert_seed_protect_ids,
                                                 g_stream_expert_seed_protect_n)) {
        return 1;
    }
    return layer == protect_layer &&
           ds4_gpu_stream_expert_cache_is_protected(expert,
                                                    protect_ids,
                                                    n_protect);
}

static int ds4_gpu_stream_expert_slot_holds(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    return g_stream_expert_cache_slab_slot_bytes != 0 &&
           gate_expert_bytes <= (UINT64_MAX - down_expert_bytes) / 2ull &&
           gate_expert_bytes * 2ull + down_expert_bytes <= g_stream_expert_cache_slab_slot_bytes;
}

static int ds4_gpu_stream_expert_cache_entry_reusable(
        const ds4_gpu_stream_expert_cache_entry *e,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    return e &&
           e->valid &&
           e->gate_buffer &&
           e->up_buffer &&
           e->down_buffer &&
           ((e->gate_expert_bytes == gate_expert_bytes &&
             e->down_expert_bytes == down_expert_bytes) ||
            (e->slab_backed && g_stream_expert_cache_largest_slot &&
             ds4_gpu_stream_expert_slot_holds(gate_expert_bytes, down_expert_bytes)));
}

static void ds4_gpu_stream_expert_cache_clear_for_reuse(
        uint32_t                                layer,
        uint32_t                                expert,
        int                                     count_eviction,
        uint64_t                                gate_expert_bytes,
        ds4_gpu_stream_expert_reusable_buffers *reuse) {
    const int slab = g_stream_expert_cache[layer][expert].slab_backed;
    ds4_gpu_stream_expert_cache_clear_entry_internal(layer, expert, count_eviction, 1, reuse);
    if (!slab || !g_stream_expert_cache_largest_slot || !reuse->gate_buffer) return;
    reuse->up_inner = reuse->gate_inner + (NSUInteger)gate_expert_bytes;
    reuse->down_inner = reuse->gate_inner + (NSUInteger)(gate_expert_bytes * 2ull);
}

static int ds4_gpu_stream_expert_cache_take_reusable(
        int                                     force_reuse,
        uint32_t                                protect_layer,
        const int32_t                          *protect_ids,
        uint32_t                                n_protect,
        uint64_t                                gate_expert_bytes,
        uint64_t                                down_expert_bytes,
        ds4_gpu_stream_expert_reusable_buffers *reuse) {
    if (!reuse) return 0;
    reuse->gate_buffer = nil;
    reuse->up_buffer = nil;
    reuse->down_buffer = nil;
    reuse->gate_inner = 0;
    reuse->up_inner = 0;
    reuse->down_inner = 0;

    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget == 0 ||
        (!force_reuse && g_stream_expert_cache_entry_count < budget)) {
        return 0;
    }

    int waited_inflight = 0;
retry:
    ;
    uint32_t victim_layer = UINT32_MAX;
    uint32_t victim_expert = UINT32_MAX;
    uint32_t lowest_hotness = UINT32_MAX;
    uint64_t oldest = UINT64_MAX;
    int skipped_inflight = 0;
    const int timing = ds4_gpu_stream_expert_timing_summary_enabled();
    const double scan_t0 = timing ? ds4_gpu_now_ms() : 0.0;
    uint64_t scan_entries = 0;
    for (uint32_t layer = 0;
         layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
         layer++) {
        for (uint32_t expert = 0;
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert++) {
            scan_entries++;
            ds4_gpu_stream_expert_cache_entry *e =
                &g_stream_expert_cache[layer][expert];
            if (!ds4_gpu_stream_expert_cache_entry_reusable(e,
                                                            gate_expert_bytes,
                                                            down_expert_bytes)) {
                continue;
            }
            if (ds4_gpu_stream_expert_cache_entry_inflight(e)) {
                skipped_inflight = 1;
                continue;
            }
            if (ds4_gpu_stream_expert_cache_entry_protected(layer,
                                                            expert,
                                                            protect_layer,
                                                            protect_ids,
                                                            n_protect)) {
                continue;
            }
            const uint32_t hotness =
                g_stream_expert_cache_route_hotness[layer][expert];
            if (hotness < lowest_hotness ||
                (hotness == lowest_hotness && e->last_used < oldest)) {
                lowest_hotness = hotness;
                oldest = e->last_used;
                victim_layer = layer;
                victim_expert = expert;
            }
        }
    }
    if (timing) {
        ds4_gpu_stream_expert_timing_note_reuse_scan(scan_entries,
                                                     ds4_gpu_now_ms() - scan_t0);
    }

    if (victim_layer == UINT32_MAX || victim_expert == UINT32_MAX) {
        if (skipped_inflight && !waited_inflight &&
            !ds4_gpu_stream_expert_cache_on_service_thread()) {
            waited_inflight = 1;
            if (!ds4_gpu_stream_expert_cache_wait_inflight(
                    "streaming expert cache reuse")) {
                return 0;
            }
            goto retry;
        }
        return 0;
    }
    const double clear_t0 = timing ? ds4_gpu_now_ms() : 0.0;
    ds4_gpu_stream_expert_cache_clear_for_reuse(victim_layer,
                                                victim_expert,
                                                1,
                                                gate_expert_bytes,
                                                reuse);
    if (timing) {
        ds4_gpu_stream_expert_timing_note_reuse_clear(ds4_gpu_now_ms() -
                                                      clear_t0);
    }
    if (!reuse->gate_buffer || !reuse->up_buffer || !reuse->down_buffer) {
        reuse->gate_buffer = nil;
        reuse->up_buffer = nil;
        reuse->down_buffer = nil;
        reuse->gate_inner = 0;
        reuse->up_inner = 0;
        reuse->down_inner = 0;
        return 0;
    }
    g_stream_expert_cache_buffer_reuses +=
        ds4_gpu_stream_expert_buffer_object_count(reuse->gate_buffer,
                                                  reuse->up_buffer,
                                                  reuse->down_buffer);
    return 1;
}

static uint32_t ds4_gpu_stream_expert_cache_take_reusable_batch(
        uint32_t                                n_needed,
        uint32_t                                protect_layer,
        const int32_t                          *protect_ids,
        uint32_t                                n_protect,
        uint64_t                                gate_expert_bytes,
        uint64_t                                down_expert_bytes,
        ds4_gpu_stream_expert_reusable_buffers *reuses) {
    if (!reuses || n_needed == 0) return 0;
    if (n_needed > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED) {
        n_needed = DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED;
    }
    for (uint32_t i = 0; i < n_needed; i++) {
        reuses[i].gate_buffer = nil;
        reuses[i].up_buffer = nil;
        reuses[i].down_buffer = nil;
        reuses[i].gate_inner = 0;
        reuses[i].up_inner = 0;
        reuses[i].down_inner = 0;
    }

    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget == 0 || g_stream_expert_cache_entry_count < budget) {
        return 0;
    }

    int waited_inflight = 0;
retry:
    ;
    uint32_t victim_layers[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t victim_experts[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t victim_hotness[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint64_t victim_last_used[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t victim_count = 0;
    int skipped_inflight = 0;
    const int timing = ds4_gpu_stream_expert_timing_summary_enabled();
    const double scan_t0 = timing ? ds4_gpu_now_ms() : 0.0;
    uint64_t scan_entries = 0;
    for (uint32_t i = 0; i < n_needed; i++) {
        victim_layers[i] = UINT32_MAX;
        victim_experts[i] = UINT32_MAX;
        victim_hotness[i] = UINT32_MAX;
        victim_last_used[i] = UINT64_MAX;
    }

    for (uint32_t layer = 0;
         layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
         layer++) {
        for (uint32_t expert = 0;
             expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
             expert++) {
            scan_entries++;
            ds4_gpu_stream_expert_cache_entry *e =
                &g_stream_expert_cache[layer][expert];
            if (!ds4_gpu_stream_expert_cache_entry_reusable(e,
                                                            gate_expert_bytes,
                                                            down_expert_bytes)) {
                continue;
            }
            if (ds4_gpu_stream_expert_cache_entry_inflight(e)) {
                skipped_inflight = 1;
                continue;
            }
            if (ds4_gpu_stream_expert_cache_entry_protected(layer,
                                                            expert,
                                                            protect_layer,
                                                            protect_ids,
                                                            n_protect)) {
                continue;
            }

            const uint32_t hotness =
                g_stream_expert_cache_route_hotness[layer][expert];
            const uint64_t last_used = e->last_used;
            if (victim_count < n_needed) {
                victim_layers[victim_count] = layer;
                victim_experts[victim_count] = expert;
                victim_hotness[victim_count] = hotness;
                victim_last_used[victim_count] = last_used;
                victim_count++;
                continue;
            }

            uint32_t worst = 0;
            for (uint32_t i = 1; i < victim_count; i++) {
                if (victim_hotness[i] > victim_hotness[worst] ||
                    (victim_hotness[i] == victim_hotness[worst] &&
                     victim_last_used[i] > victim_last_used[worst])) {
                    worst = i;
                }
            }
            if (hotness < victim_hotness[worst] ||
                (hotness == victim_hotness[worst] &&
                 last_used < victim_last_used[worst])) {
                victim_layers[worst] = layer;
                victim_experts[worst] = expert;
                victim_hotness[worst] = hotness;
                victim_last_used[worst] = last_used;
            }
        }
    }
    if (timing) {
        ds4_gpu_stream_expert_timing_note_reuse_scan(scan_entries,
                                                     ds4_gpu_now_ms() - scan_t0);
    }

    if (victim_count == 0) {
        if (skipped_inflight && !waited_inflight) {
            waited_inflight = 1;
            if (!ds4_gpu_stream_expert_cache_wait_inflight(
                    "streaming expert cache batch reuse")) {
                return 0;
            }
            goto retry;
        }
        return 0;
    }

    uint32_t reuse_count = 0;
    const double clear_t0 = timing ? ds4_gpu_now_ms() : 0.0;
    for (uint32_t i = 0; i < victim_count; i++) {
        if (victim_layers[i] == UINT32_MAX ||
            victim_experts[i] == UINT32_MAX) {
            continue;
        }
        ds4_gpu_stream_expert_cache_clear_for_reuse(victim_layers[i],
                                                    victim_experts[i],
                                                    1,
                                                    gate_expert_bytes,
                                                    &reuses[reuse_count]);
        if (!reuses[reuse_count].gate_buffer ||
            !reuses[reuse_count].up_buffer ||
            !reuses[reuse_count].down_buffer) {
            reuses[reuse_count].gate_buffer = nil;
            reuses[reuse_count].up_buffer = nil;
            reuses[reuse_count].down_buffer = nil;
            reuses[reuse_count].gate_inner = 0;
            reuses[reuse_count].up_inner = 0;
            reuses[reuse_count].down_inner = 0;
            continue;
        }
        g_stream_expert_cache_buffer_reuses +=
            ds4_gpu_stream_expert_buffer_object_count(
                    reuses[reuse_count].gate_buffer,
                    reuses[reuse_count].up_buffer,
                    reuses[reuse_count].down_buffer);
        reuse_count++;
    }
    if (timing) {
        ds4_gpu_stream_expert_timing_note_reuse_clear(ds4_gpu_now_ms() -
                                                      clear_t0);
    }
    return reuse_count;
}

static int ds4_gpu_stream_expert_batch_reuse_enabled(
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull) {
        return 0;
    }
    const uint64_t slot_bytes = gate_expert_bytes * 2ull + down_expert_bytes;
    return slot_bytes <= 16ull * 1024ull * 1024ull;
}

static uint32_t ds4_gpu_stream_expert_cache_release_mlock_margin(
        uint32_t       protect_layer,
        const int32_t *protect_ids,
        uint32_t       n_protect) {
    if (g_stream_expert_cache_mlock_relief_applied ||
        g_stream_expert_cache_slab_slot_bytes == 0) {
        return 0;
    }

    const uint32_t locked_before =
        ds4_gpu_stream_expert_slab_locked_slot_count();
    if (locked_before == 0) return 0;

    const uint32_t target_release = (locked_before + 9u) / 10u;
    uint32_t released = 0;
    while (released < target_release) {
        uint32_t victim_layer = UINT32_MAX;
        uint32_t victim_expert = UINT32_MAX;
        uint32_t victim_slot = UINT32_MAX;
        uint32_t lowest_hotness = UINT32_MAX;
        uint64_t oldest = UINT64_MAX;

        for (uint32_t layer = 0;
             layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
             layer++) {
            for (uint32_t expert = 0;
                 expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
                 expert++) {
                ds4_gpu_stream_expert_cache_entry *e =
                    &g_stream_expert_cache[layer][expert];
                if (!e->valid ||
                    !e->slab_backed ||
                    e->slab_slot >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES ||
                    !g_stream_expert_cache_slab_slot_locked[e->slab_slot] ||
                    ds4_gpu_stream_expert_cache_entry_inflight(e) ||
                    ds4_gpu_stream_expert_cache_entry_protected(layer,
                                                                expert,
                                                                protect_layer,
                                                                protect_ids,
                                                                n_protect)) {
                    continue;
                }
                const uint32_t hotness =
                    g_stream_expert_cache_route_hotness[layer][expert];
                if (hotness < lowest_hotness ||
                    (hotness == lowest_hotness && e->last_used < oldest)) {
                    lowest_hotness = hotness;
                    oldest = e->last_used;
                    victim_layer = layer;
                    victim_expert = expert;
                    victim_slot = e->slab_slot;
                }
            }
        }

        if (victim_layer == UINT32_MAX ||
            victim_expert == UINT32_MAX ||
            victim_slot == UINT32_MAX) {
            break;
        }

        ds4_gpu_stream_expert_cache_clear_entry_internal(victim_layer,
                                                         victim_expert,
                                                         1,
                                                         0,
                                                         NULL);
        if (g_stream_expert_cache[victim_layer][victim_expert].valid) {
            break;
        }
        if (ds4_gpu_stream_expert_slab_unlock_slot(victim_slot)) {
            released++;
        }
    }

    if (released == 0) return 0;
    g_stream_expert_cache_mlock_relief_applied = 1;

    uint32_t cap = g_stream_expert_cache_entry_count;
    const uint32_t locked_after =
        ds4_gpu_stream_expert_slab_locked_slot_count();
    if (locked_after != 0 && locked_after < cap) cap = locked_after;
    if (cap != 0 &&
        (g_stream_expert_cache_mlock_budget_cap == 0 ||
         cap < g_stream_expert_cache_mlock_budget_cap)) {
        g_stream_expert_cache_mlock_budget_cap = cap;
    }

    const uint64_t released_bytes =
        (uint64_t)released * g_stream_expert_cache_slab_slot_bytes;
    fprintf(stderr,
            "ds4:   released locked cache margin: %u experts / %.2f GiB; "
            "runtime cache cap now %u experts\n",
            released,
            ds4_gpu_gib(released_bytes),
            g_stream_expert_cache_mlock_budget_cap);
    return released;
}

static int ds4_gpu_stream_expert_cache_take_capped_reusable(
        uint32_t       protect_layer,
        const int32_t *protect_ids,
        uint32_t       n_protect,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        __strong id<MTLBuffer> *gate_buf,
        __strong id<MTLBuffer> *up_buf,
        __strong id<MTLBuffer> *down_buf,
        NSUInteger    *gate_inner,
        NSUInteger    *up_inner,
        NSUInteger    *down_inner) {
    if (g_stream_expert_cache_mlock_budget_cap == 0) return 0;

    ds4_gpu_stream_expert_cache_release_mlock_margin(protect_layer,
                                                     protect_ids,
                                                     n_protect);
    ds4_gpu_stream_expert_reusable_buffers reuse = { nil, nil, nil, 0, 0, 0 };
    if (!ds4_gpu_stream_expert_cache_take_reusable(1,
                                                   protect_layer,
                                                   protect_ids,
                                                   n_protect,
                                                   gate_expert_bytes,
                                                   down_expert_bytes,
                                                   &reuse)) {
        return 0;
    }
    *gate_buf = reuse.gate_buffer;
    *up_buf = reuse.up_buffer;
    *down_buf = reuse.down_buffer;
    *gate_inner = reuse.gate_inner;
    *up_inner = reuse.up_inner;
    *down_inner = reuse.down_inner;
    return *gate_buf && *up_buf && *down_buf;
}

static int ds4_gpu_stream_expert_cache_prepare_load_buffers(
        uint32_t       layer,
        uint32_t       expert,
        uint32_t       protect_layer,
        const int32_t *protect_ids,
        uint32_t       n_protect,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        int            force_reuse,
        bool           allow_explicit_fallback,
        __strong id<MTLBuffer> *gate_buf,
        __strong id<MTLBuffer> *up_buf,
        __strong id<MTLBuffer> *down_buf,
        NSUInteger    *gate_inner,
        NSUInteger    *up_inner,
        NSUInteger    *down_inner) {
    if (!gate_buf || !up_buf || !down_buf ||
        !gate_inner || !up_inner || !down_inner ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        return 0;
    }

    *gate_buf = nil;
    *up_buf = nil;
    *down_buf = nil;
    *gate_inner = 0;
    *up_inner = 0;
    *down_inner = 0;

    ds4_gpu_stream_expert_reusable_buffers reuse = { nil, nil, nil, 0, 0, 0 };
    ds4_gpu_stream_expert_cache_entry *e =
        &g_stream_expert_cache[layer][expert];
    if (e->valid && ds4_gpu_stream_expert_cache_entry_inflight(e)) {
        if (ds4_gpu_stream_expert_cache_on_service_thread()) return 0;
        if (!ds4_gpu_stream_expert_cache_wait_inflight(
                "streaming expert cache replacement")) {
            return 0;
        }
        e = &g_stream_expert_cache[layer][expert];
    }
    if (ds4_gpu_stream_expert_cache_entry_reusable(e,
                                                   gate_expert_bytes,
                                                   down_expert_bytes)) {
        ds4_gpu_stream_expert_cache_clear_for_reuse(layer,
                                                    expert,
                                                    0,
                                                    gate_expert_bytes,
                                                    &reuse);
        if (reuse.gate_buffer && reuse.up_buffer && reuse.down_buffer) {
            g_stream_expert_cache_buffer_reuses +=
                ds4_gpu_stream_expert_buffer_object_count(reuse.gate_buffer,
                                                          reuse.up_buffer,
                                                          reuse.down_buffer);
        }
    } else if (e->valid) {
        ds4_gpu_stream_expert_cache_clear_entry(layer, expert, 0);
    }

    if (!reuse.gate_buffer || !reuse.up_buffer || !reuse.down_buffer) {
        if (!ds4_gpu_stream_expert_cache_take_reusable(force_reuse,
                                                       protect_layer,
                                                       protect_ids,
                                                       n_protect,
                                                       gate_expert_bytes,
                                                       down_expert_bytes,
                                                       &reuse)) {
            reuse.gate_buffer = nil;
            reuse.up_buffer = nil;
            reuse.down_buffer = nil;
        }
    }

    if (reuse.gate_buffer && reuse.up_buffer && reuse.down_buffer) {
        *gate_buf = reuse.gate_buffer;
        *up_buf = reuse.up_buffer;
        *down_buf = reuse.down_buffer;
        *gate_inner = reuse.gate_inner;
        *up_inner = reuse.up_inner;
        *down_inner = reuse.down_inner;
        return 1;
    }

    if (ds4_gpu_stream_expert_combined_buffer_enabled()) {
        if (gate_expert_bytes > UINT64_MAX - gate_expert_bytes ||
            gate_expert_bytes * 2ull > UINT64_MAX - down_expert_bytes ||
            gate_expert_bytes > (uint64_t)NSUIntegerMax ||
            gate_expert_bytes * 2ull > (uint64_t)NSUIntegerMax ||
            gate_expert_bytes * 2ull + down_expert_bytes >
                (uint64_t)NSUIntegerMax) {
            return 0;
        }
        if (g_stream_expert_cache_mlock_budget_cap != 0) {
            return ds4_gpu_stream_expert_cache_take_capped_reusable(
                    protect_layer, protect_ids, n_protect,
                    gate_expert_bytes, down_expert_bytes,
                    gate_buf, up_buf, down_buf,
                    gate_inner, up_inner, down_inner);
        }
        if (ds4_gpu_stream_expert_alloc_slab_slot(gate_expert_bytes,
                                                  down_expert_bytes,
                                                  gate_buf,
                                                  up_buf,
                                                  down_buf,
                                                  gate_inner,
                                                  up_inner,
                                                  down_inner)) {
            return 1;
        }
        if (g_stream_expert_cache_mlock_budget_cap != 0) {
            return ds4_gpu_stream_expert_cache_take_capped_reusable(
                    protect_layer, protect_ids, n_protect,
                    gate_expert_bytes, down_expert_bytes,
                    gate_buf, up_buf, down_buf,
                    gate_inner, up_inner, down_inner);
        }
        if (!allow_explicit_fallback) return 0;
        const uint64_t up_off = gate_expert_bytes;
        const uint64_t down_off = gate_expert_bytes * 2ull;
        const uint64_t combined_bytes = down_off + down_expert_bytes;
        id<MTLBuffer> combined =
            ds4_gpu_stream_expert_alloc_buffer(combined_bytes,
                                               @"ds4_stream_expert_combined");
        if (!combined) {
            return ds4_gpu_stream_expert_cache_take_capped_reusable(
                    protect_layer, protect_ids, n_protect,
                    gate_expert_bytes, down_expert_bytes,
                    gate_buf, up_buf, down_buf,
                    gate_inner, up_inner, down_inner);
        }
        *gate_buf = combined;
        *up_buf = combined;
        *down_buf = combined;
        *gate_inner = 0;
        *up_inner = (NSUInteger)up_off;
        *down_inner = (NSUInteger)down_off;
        return 1;
    }

    id<MTLBuffer> explicit_gate =
        ds4_gpu_stream_expert_alloc_buffer(gate_expert_bytes,
                                           @"ds4_stream_expert_gate");
    id<MTLBuffer> explicit_up =
        ds4_gpu_stream_expert_alloc_buffer(gate_expert_bytes,
                                           @"ds4_stream_expert_up");
    id<MTLBuffer> explicit_down =
        ds4_gpu_stream_expert_alloc_buffer(down_expert_bytes,
                                           @"ds4_stream_expert_down");
    if (!explicit_gate || !explicit_up || !explicit_down) {
        ds4_gpu_stream_expert_unlock_explicit_buffer(explicit_gate);
        ds4_gpu_stream_expert_unlock_explicit_buffer(explicit_up);
        ds4_gpu_stream_expert_unlock_explicit_buffer(explicit_down);
        return ds4_gpu_stream_expert_cache_take_capped_reusable(
                protect_layer, protect_ids, n_protect,
                gate_expert_bytes, down_expert_bytes,
                gate_buf, up_buf, down_buf,
                gate_inner, up_inner, down_inner);
    }
    *gate_buf = explicit_gate;
    *up_buf = explicit_up;
    *down_buf = explicit_down;
    return 1;
}

static void ds4_gpu_stream_expert_cache_prune_global(
        uint32_t protect_layer,
        const int32_t *protect_ids,
        uint32_t n_protect) {
    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget == 0 || g_stream_expert_cache_entry_count <= budget) return;

    while (g_stream_expert_cache_entry_count > budget) {
        uint32_t victim_layer = UINT32_MAX;
        uint32_t victim_expert = UINT32_MAX;
        uint32_t lowest_hotness = UINT32_MAX;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t layer = 0;
             layer < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER;
             layer++) {
            for (uint32_t expert = 0;
                 expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
                 expert++) {
                ds4_gpu_stream_expert_cache_entry *e =
                    &g_stream_expert_cache[layer][expert];
                if (!e->valid ||
                    ds4_gpu_stream_expert_cache_entry_protected(layer,
                                                                expert,
                                                                protect_layer,
                                                                protect_ids,
                                                                n_protect)) {
                    continue;
                }
                const uint32_t hotness =
                    g_stream_expert_cache_route_hotness[layer][expert];
                if (hotness < lowest_hotness ||
                    (hotness == lowest_hotness && e->last_used < oldest)) {
                    lowest_hotness = hotness;
                    oldest = e->last_used;
                    victim_layer = layer;
                    victim_expert = expert;
                }
            }
        }
        if (victim_layer == UINT32_MAX || victim_expert == UINT32_MAX) break;
        ds4_gpu_stream_expert_cache_clear_entry(victim_layer, victim_expert, 1);
    }
}

static int ds4_gpu_stream_expert_cache_entry_matches(
        const ds4_gpu_stream_expert_cache_entry *e,
        const void *model_map,
        uint64_t    model_size,
        uint64_t    gate_abs_offset,
        uint64_t    up_abs_offset,
        uint64_t    down_abs_offset,
        uint64_t    gate_expert_bytes,
        uint64_t    down_expert_bytes) {
    return e &&
           e->valid &&
           e->model_map == model_map &&
           e->model_size == model_size &&
           e->gate_abs_offset == gate_abs_offset &&
           e->up_abs_offset == up_abs_offset &&
           e->down_abs_offset == down_abs_offset &&
           e->gate_expert_bytes == gate_expert_bytes &&
           e->down_expert_bytes == down_expert_bytes &&
           e->gate_buffer && e->up_buffer && e->down_buffer;
}

int ds4_gpu_stream_expert_cache_expert_cached(
        const ds4_gpu_stream_expert_table *table,
        uint32_t expert) {
    if (!table || !table->model_map || table->layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= table->n_total_expert || table->gate_expert_bytes == 0 ||
        table->down_expert_bytes == 0) {
        return 0;
    }
    if ((uint64_t)expert > UINT64_MAX / table->gate_expert_bytes ||
        (uint64_t)expert > UINT64_MAX / table->down_expert_bytes) {
        return 0;
    }
    const uint64_t gate_rel = (uint64_t)expert * table->gate_expert_bytes;
    const uint64_t down_rel = (uint64_t)expert * table->down_expert_bytes;
    if (gate_rel > UINT64_MAX - table->gate_offset ||
        gate_rel > UINT64_MAX - table->up_offset ||
        down_rel > UINT64_MAX - table->down_offset) {
        return 0;
    }
    return ds4_gpu_stream_expert_cache_entry_matches(
        &g_stream_expert_cache[table->layer][expert],
        table->model_map, table->model_size,
        table->gate_offset + gate_rel,
        table->up_offset + gate_rel,
        table->down_offset + down_rel,
        table->gate_expert_bytes, table->down_expert_bytes);
}

static ds4_gpu_stream_expert_cache_entry *ds4_gpu_stream_expert_cache_peek(
        const void *model_map,
        uint64_t    model_size,
        uint32_t    layer,
        uint32_t    expert,
        uint32_t    n_total_expert,
        uint32_t    n_selected,
        uint64_t    gate_abs_offset,
        uint64_t    up_abs_offset,
        uint64_t    down_abs_offset,
        uint64_t    gate_expert_bytes,
        uint64_t    down_expert_bytes) {
    if (!g_ssd_streaming_mode ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        expert >= n_total_expert ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  n_selected) == 0) {
        return NULL;
    }

    ds4_gpu_stream_expert_cache_entry *e =
        &g_stream_expert_cache[layer][expert];
    if (!ds4_gpu_stream_expert_cache_entry_matches(e,
                                                   model_map,
                                                   model_size,
                                                   gate_abs_offset,
                                                   up_abs_offset,
                                                   down_abs_offset,
                                                   gate_expert_bytes,
                                                   down_expert_bytes)) {
        return NULL;
    }

    e->last_used = ++g_stream_expert_cache_clock;
    e->use_count++;
    g_stream_expert_cache_hits++;
    g_stream_expert_cache_layer_hits[layer]++;
    return e;
}

static ds4_gpu_stream_expert_cache_entry *
ds4_gpu_stream_expert_cache_install_loaded(
        const void    *model_map,
        uint64_t       model_size,
        uint32_t       layer,
        uint32_t       expert,
        uint64_t       gate_abs_offset,
        uint64_t       up_abs_offset,
        uint64_t       down_abs_offset,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        id<MTLBuffer>  gate_buf,
        id<MTLBuffer>  up_buf,
        id<MTLBuffer>  down_buf,
        NSUInteger     gate_inner,
        NSUInteger     up_inner,
        NSUInteger     down_inner) {
    if (!gate_buf || !up_buf || !down_buf ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) {
        return NULL;
    }
    if (gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull) {
        fprintf(stderr, "ds4: Metal streaming expert cache byte size overflow\n");
        return NULL;
    }
    const uint64_t logical_bytes = gate_expert_bytes * 2ull + down_expert_bytes;

    ds4_gpu_stream_expert_cache_entry *e =
        &g_stream_expert_cache[layer][expert];
    if (e->valid) {
        if (ds4_gpu_stream_expert_cache_entry_inflight(e) &&
            ds4_gpu_stream_expert_cache_on_service_thread()) {
            return NULL;
        }
        if (ds4_gpu_stream_expert_cache_entry_inflight(e) &&
            !ds4_gpu_stream_expert_cache_wait_inflight(
                    "streaming expert cache install")) {
            return NULL;
        }
        if (ds4_gpu_stream_expert_cache_entry_inflight(e)) return NULL;
        ds4_gpu_stream_expert_cache_clear_entry(layer, expert, 0);
        if (e->valid) return NULL;
    }

    if (!ds4_gpu_stream_expert_cache_set_addr_slot(layer,
                                                   expert,
                                                   gate_buf,
                                                   gate_inner,
                                                   up_buf,
                                                   up_inner,
                                                   down_buf,
                                                   down_inner)) {
        return NULL;
    }

    e->gate_buffer = gate_buf;
    e->up_buffer = up_buf;
    e->down_buffer = down_buf;
    e->model_map = model_map;
    e->model_size = model_size;
    e->gate_abs_offset = gate_abs_offset;
    e->up_abs_offset = up_abs_offset;
    e->down_abs_offset = down_abs_offset;
    e->gate_expert_bytes = gate_expert_bytes;
    e->down_expert_bytes = down_expert_bytes;
    e->logical_bytes = logical_bytes;
    e->last_used = ++g_stream_expert_cache_clock;
    e->use_count = 1;
    e->gate_inner = gate_inner;
    e->up_inner = up_inner;
    e->down_inner = down_inner;
    e->inflight_seq = 0;
    uint32_t slab_slot = 0;
    if (gate_buf == up_buf &&
        gate_buf == down_buf &&
        ds4_gpu_stream_expert_slab_slot_for_buffer(gate_buf,
                                                   gate_inner,
                                                   &slab_slot)) {
        e->slab_backed = 1;
        e->slab_slot = slab_slot;
    } else {
        e->slab_backed = 0;
        e->slab_slot = 0;
    }
    e->valid = 1;
    g_stream_expert_cache_layer_count[layer]++;
    if (g_stream_expert_cache_entry_count < UINT32_MAX) {
        g_stream_expert_cache_entry_count++;
    }
    if (g_stream_expert_cache_bytes > UINT64_MAX - logical_bytes) {
        g_stream_expert_cache_bytes = UINT64_MAX;
    } else {
        g_stream_expert_cache_bytes += logical_bytes;
    }
    g_stream_expert_cache_misses++;
    g_stream_expert_cache_layer_misses[layer]++;
    g_stream_expert_cache_wraps += 3;
    return e;
}

static ds4_gpu_stream_expert_cache_entry *ds4_gpu_stream_expert_cache_get_protected(
        const void *model_map,
        uint64_t    model_size,
        uint32_t    layer,
        uint32_t    expert,
        uint32_t    n_total_expert,
        uint32_t    n_selected,
        uint64_t    gate_abs_offset,
        uint64_t    up_abs_offset,
        uint64_t    down_abs_offset,
        uint64_t    gate_expert_bytes,
        uint64_t    down_expert_bytes,
        const int32_t *protect_ids,
        uint32_t    n_protect) {
    if (!g_ssd_streaming_mode ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        expert >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        expert >= n_total_expert ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  n_selected) == 0) {
        return NULL;
    }

    ds4_gpu_stream_expert_cache_entry *e =
        &g_stream_expert_cache[layer][expert];
    if (ds4_gpu_stream_expert_cache_entry_matches(e,
                                                  model_map,
                                                  model_size,
                                                  gate_abs_offset,
                                                  up_abs_offset,
                                                  down_abs_offset,
                                                  gate_expert_bytes,
                                                  down_expert_bytes)) {
        e->last_used = ++g_stream_expert_cache_clock;
        e->use_count++;
        g_stream_expert_cache_hits++;
        g_stream_expert_cache_layer_hits[layer]++;
        return e;
    }

    ds4_gpu_stream_expert_readahead_range(gate_abs_offset, gate_expert_bytes);
    ds4_gpu_stream_expert_readahead_range(up_abs_offset, gate_expert_bytes);
    ds4_gpu_stream_expert_readahead_range(down_abs_offset, down_expert_bytes);

    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> up_buf = nil;
    id<MTLBuffer> down_buf = nil;
    NSUInteger gate_inner = 0;
    NSUInteger up_inner = 0;
    NSUInteger down_inner = 0;
    const int32_t protect_one = (int32_t)expert;
    if (!protect_ids || n_protect == 0) {
        protect_ids = &protect_one;
        n_protect = 1;
    }
    const uint32_t cache_budget =
        ds4_gpu_stream_expert_cache_configured_budget();
    const int force_reuse =
        cache_budget != 0 && g_stream_expert_cache_entry_count >= cache_budget;
    if (!ds4_gpu_stream_expert_cache_prepare_load_buffers(layer,
                                                          expert,
                                                          layer,
                                                          protect_ids,
                                                          n_protect,
                                                          gate_expert_bytes,
                                                          down_expert_bytes,
                                                          force_reuse,
                                                          true,
                                                          &gate_buf,
                                                          &up_buf,
                                                          &down_buf,
                                                          &gate_inner,
                                                          &up_inner,
                                                          &down_inner)) {
        return NULL;
    }
    if (!gate_buf || !up_buf || !down_buf) return NULL;

    uint8_t *gate_dst = ds4_gpu_buffer_host_bytes(gate_buf) + gate_inner;
    uint8_t *up_dst = ds4_gpu_buffer_host_bytes(up_buf) + up_inner;
    uint8_t *down_dst = ds4_gpu_buffer_host_bytes(down_buf) + down_inner;
    if (!gate_dst || !up_dst || !down_dst) return NULL;

    ds4_gpu_stream_expert_pread_task tasks[3] = {
        {
            .offset = gate_abs_offset,
            .len = gate_expert_bytes,
            .dst = gate_dst,
        },
        {
            .offset = up_abs_offset,
            .len = gate_expert_bytes,
            .dst = up_dst,
        },
        {
            .offset = down_abs_offset,
            .len = down_expert_bytes,
            .dst = down_dst,
        },
    };
    uint64_t read_bytes = 0;
    double read_ms = 0.0;
    if (!ds4_gpu_stream_expert_pread_tasks(tasks, 3, &read_bytes, &read_ms)) {
        return NULL;
    }
    ds4_gpu_stream_expert_cache_note_pread(layer, read_bytes, read_ms);

    if (getenv("DS4_METAL_STREAMING_EXPERT_PREAD_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal streaming expert parallel pread layer=%u experts=1 tensors=3 "
                "threads=%u bytes=%.2f GiB wall=%.3f ms\n",
                layer,
                ds4_gpu_stream_expert_pread_thread_count(3),
                ds4_gpu_gib(read_bytes),
                read_ms);
    }
    return ds4_gpu_stream_expert_cache_install_loaded(model_map,
                                                      model_size,
                                                      layer,
                                                      expert,
                                                      gate_abs_offset,
                                                      up_abs_offset,
                                                      down_abs_offset,
                                                      gate_expert_bytes,
                                                      down_expert_bytes,
                                                      gate_buf,
                                                      up_buf,
                                                      down_buf,
                                                      gate_inner,
                                                      up_inner,
                                                      down_inner);
}

static ds4_gpu_stream_expert_cache_entry *ds4_gpu_stream_expert_cache_get(
        const void *model_map,
        uint64_t    model_size,
        uint32_t    layer,
        uint32_t    expert,
        uint32_t    n_total_expert,
        uint32_t    n_selected,
        uint64_t    gate_abs_offset,
        uint64_t    up_abs_offset,
        uint64_t    down_abs_offset,
        uint64_t    gate_expert_bytes,
        uint64_t    down_expert_bytes) {
    return ds4_gpu_stream_expert_cache_get_protected(model_map,
                                                     model_size,
                                                     layer,
                                                     expert,
                                                     n_total_expert,
                                                     n_selected,
                                                     gate_abs_offset,
                                                     up_abs_offset,
                                                     down_abs_offset,
                                                     gate_expert_bytes,
                                                     down_expert_bytes,
                                                     NULL,
                                                     0);
}

#define DS4_METAL_STREAM_EXPERT_PREFETCH_MAX 64

typedef struct {
    int active;
    const void *model_map;
    uint64_t model_size;
    uint32_t layer;
    uint32_t expert;
    uint64_t gate_abs_offset;
    uint64_t up_abs_offset;
    uint64_t down_abs_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    __strong id<MTLBuffer> gate_buffer;
    __strong id<MTLBuffer> up_buffer;
    __strong id<MTLBuffer> down_buffer;
    NSUInteger gate_inner;
    NSUInteger up_inner;
    NSUInteger down_inner;
    ds4_ssd_io_job *job;
    uint64_t seq;
} ds4_gpu_stream_expert_prefetch_entry;

static ds4_gpu_stream_expert_prefetch_entry
    g_stream_expert_prefetch[DS4_METAL_STREAM_EXPERT_PREFETCH_MAX];
static uint64_t g_stream_expert_prefetch_seq;
static uint32_t g_stream_expert_prefetch_max_slots;
static uint64_t g_stream_expert_prefetch_promoted_total;
static uint64_t g_stream_expert_prefetch_dropped_total;

typedef struct {
    int ready;
    int pending;
    uint32_t layer;
    uint32_t n_total;
    uint64_t gate_bytes;
    uint64_t down_bytes;
    uint64_t gate_total;
    uint64_t down_total;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    const void *real_map;
    uint64_t real_size;
    __strong id<MTLBuffer> gate_buffer;
    __strong id<MTLBuffer> up_buffer;
    __strong id<MTLBuffer> down_buffer;
    ds4_ssd_io_job *job;
    uint64_t uncached_bytes;
} ds4_gpu_ssd_prefill_stage_state;

static ds4_gpu_ssd_prefill_stage_state g_ssd_prefill_stage[2];
static int g_ssd_prefill_prefetch_switch = -1;
static void *g_ssd_prefill_dense_scratch;
static uint64_t g_ssd_prefill_dense_scratch_bytes;

int ds4_gpu_ssd_prefill_prefetch_enabled(void) {
    if (!g_ssd_streaming_mode) return 0;
    if (g_ssd_prefill_prefetch_switch < 0) {
        const char *env = getenv("DS4_SSD_PREFILL_PREFETCH");
        g_ssd_prefill_prefetch_switch =
            env && env[0] && strcmp(env, "0") == 0 ? 0 : 1;
    }
    return g_ssd_prefill_prefetch_switch;
}

static int ds4_gpu_ssd_prefill_span_cmp(const void *a, const void *b) {
    const ds4_ssd_io_span *sa = a;
    const ds4_ssd_io_span *sb = b;
    if (sa->offset < sb->offset) return -1;
    if (sa->offset > sb->offset) return 1;
    return 0;
}

static void ds4_gpu_ssd_prefill_remove_views_for(
        const ds4_gpu_ssd_prefill_stage_state *p) {
    if (!p->gate_buffer && !p->up_buffer && !p->down_buffer) return;
    uint32_t kept = 0;
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        const ds4_gpu_model_view *v = &g_model_views[i];
        if (v->buffer == p->gate_buffer || v->buffer == p->up_buffer ||
            v->buffer == p->down_buffer) {
            continue;
        }
        g_model_views[kept++] = g_model_views[i];
    }
    for (uint32_t i = kept; i < g_model_view_count; i++)
        g_model_views[i] = (ds4_gpu_model_view){0};
    if (kept != g_model_view_count) {
        g_model_view_count = kept;
        ds4_gpu_model_views_invalidate_index();
    }
}

static int ds4_gpu_ssd_prefill_stage_install_views(
        ds4_gpu_ssd_prefill_stage_state *p) {
    if (!p->ready || !p->gate_buffer || !p->up_buffer || !p->down_buffer ||
        !p->real_map || p->real_size == 0 || p->gate_total == 0 ||
        p->down_total == 0) {
        return 0;
    }
    for (uint32_t i = 0; i < g_model_view_count; i++) {
        const ds4_gpu_model_view *v = &g_model_views[i];
        if (v->model_map == p->real_map && v->model_size == p->real_size &&
            v->model_offset == p->gate_offset && v->bytes == p->gate_total &&
            v->buffer == p->gate_buffer) {
            return 1;
        }
    }
    ds4_gpu_ssd_prefill_remove_views_for(p);
    if (g_model_view_count > DS4_METAL_MAX_MODEL_VIEWS - 3u) return 0;
    ds4_gpu_model_view *v = &g_model_views[g_model_view_count];
    v->buffer = p->gate_buffer;
    v->model_map = p->real_map;
    v->model_size = p->real_size;
    v->model_offset = p->gate_offset;
    v->bytes = p->gate_total;
    v = &g_model_views[g_model_view_count + 1u];
    v->buffer = p->up_buffer;
    v->model_map = p->real_map;
    v->model_size = p->real_size;
    v->model_offset = p->up_offset;
    v->bytes = p->gate_total;
    v = &g_model_views[g_model_view_count + 2u];
    v->buffer = p->down_buffer;
    v->model_map = p->real_map;
    v->model_size = p->real_size;
    v->model_offset = p->down_offset;
    v->bytes = p->down_total;
    g_model_view_count += 3u;
    ds4_gpu_model_views_invalidate_index();
    return 1;
}

static ds4_gpu_ssd_prefill_stage_state *ds4_gpu_ssd_prefill_find(
        uint32_t layer) {
    for (uint32_t i = 0; i < 2u; i++) {
        ds4_gpu_ssd_prefill_stage_state *p = &g_ssd_prefill_stage[i];
        if ((p->ready || p->pending) && p->layer == layer) return p;
    }
    return NULL;
}

void ds4_gpu_ssd_prefill_stage_release(void) {
    for (uint32_t i = 0; i < 2u; i++) {
        ds4_gpu_ssd_prefill_stage_state *p = &g_ssd_prefill_stage[i];
        ds4_gpu_ssd_prefill_remove_views_for(p);
        if (p->job) {
            (void)ds4_ssd_io_cancel(p->job);
            ds4_ssd_io_release(p->job);
            p->job = NULL;
        }
        p->gate_buffer = nil;
        p->up_buffer = nil;
        p->down_buffer = nil;
        memset(p, 0, sizeof(*p));
    }
    free(g_ssd_prefill_dense_scratch);
    g_ssd_prefill_dense_scratch = NULL;
    g_ssd_prefill_dense_scratch_bytes = 0;
}

int ds4_gpu_ssd_prefill_stage_get(uint32_t layer,
                                  ds4_gpu_ssd_prefill_stage *out) {
    if (!out) return 0;
    for (uint32_t i = 0; i < 2u; i++) {
        ds4_gpu_ssd_prefill_stage_state *p = &g_ssd_prefill_stage[i];
        if (!p->ready || p->layer != layer || !p->gate_buffer) continue;
        if (!ds4_gpu_ssd_prefill_stage_install_views(p)) return 0;
        out->model_map = p->real_map;
        out->model_size = p->real_size;
        out->gate_offset = p->gate_offset;
        out->up_offset = p->up_offset;
        out->down_offset = p->down_offset;
        return 1;
    }
    return 0;
}

int ds4_gpu_ssd_prefill_stage_wait(uint32_t layer) {
    ds4_gpu_ssd_prefill_stage_state *p = ds4_gpu_ssd_prefill_find(layer);
    if (!p) return 0;
    if (p->ready) return 1;
    if (!p->job) return 0;
    const double t0 = ds4_gpu_now_ms();
    const int status = ds4_ssd_io_wait(p->job);
    const double wait_ms = ds4_gpu_now_ms() - t0;
    ds4_ssd_io_release(p->job);
    p->job = NULL;
    p->pending = 0;
    if (status != DS4_SSD_IO_OK) {
        p->layer = UINT32_MAX;
        return 0;
    }
    p->ready = 1;
    ds4_gpu_ssd_profile_prefill_add_stall_ms(wait_ms);
    ds4_gpu_ssd_profile_prefill_add_bytes(p->uncached_bytes);
    return 1;
}

int ds4_gpu_ssd_prefill_stage_submit(const ds4_gpu_stream_expert_table *table,
                                     uint64_t headroom_bytes) {
    if (!table || !ds4_gpu_ssd_prefill_prefetch_enabled() ||
        headroom_bytes == 0) {
        return 0;
    }
    const uint32_t n = table->n_total_expert;
    if (n == 0 || n > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        table->layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        table->gate_expert_bytes == 0 || table->down_expert_bytes == 0 ||
        (uint64_t)n > UINT64_MAX / table->gate_expert_bytes ||
        (uint64_t)n > UINT64_MAX / table->down_expert_bytes) {
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t gate_total = (uint64_t)n * table->gate_expert_bytes;
    const uint64_t down_total = (uint64_t)n * table->down_expert_bytes;
    if (gate_total > UINT64_MAX / 2u) return 0;
    const uint64_t total = gate_total * 2u + down_total;
    if (total < gate_total || total > headroom_bytes / 2u ||
        total > (uint64_t)NSUIntegerMax) {
        return 0;
    }
    ds4_ssd_io *io = ds4_gpu_ssd_io_get();
    if (!io) return 0;
    ds4_gpu_ssd_prefill_stage_state *p =
        &g_ssd_prefill_stage[table->layer & 1u];
    if (p->job) {
        (void)ds4_ssd_io_cancel(p->job);
        ds4_ssd_io_release(p->job);
        p->job = NULL;
    }
    ds4_gpu_ssd_prefill_remove_views_for(p);
    p->ready = 0;
    p->pending = 0;
    p->uncached_bytes = 0;
    if (!p->gate_buffer || !p->up_buffer || !p->down_buffer ||
        p->gate_total != gate_total || p->down_total != down_total) {
        p->gate_buffer = nil;
        p->up_buffer = nil;
        p->down_buffer = nil;
        p->gate_buffer = [g_device newBufferWithLength:(NSUInteger)gate_total
                                              options:MTLResourceStorageModeShared];
        p->up_buffer = [g_device newBufferWithLength:(NSUInteger)gate_total
                                            options:MTLResourceStorageModeShared];
        p->down_buffer = [g_device newBufferWithLength:(NSUInteger)down_total
                                              options:MTLResourceStorageModeShared];
        if (!p->gate_buffer || !p->up_buffer || !p->down_buffer) return 0;
    }
    uint8_t *gate_base_ptr = ds4_gpu_buffer_host_bytes(p->gate_buffer);
    uint8_t *up_base_ptr = ds4_gpu_buffer_host_bytes(p->up_buffer);
    uint8_t *down_base_ptr = ds4_gpu_buffer_host_bytes(p->down_buffer);
    if (!gate_base_ptr || !up_base_ptr || !down_base_ptr) return 0;
    ds4_ssd_io_span *spans = calloc((size_t)n * 3u, sizeof(spans[0]));
    if (!spans) return 0;
    id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
    id<MTLBlitCommandEncoder> blit = cb ? [cb blitCommandEncoder] : nil;
    if (!cb || !blit) {
        free(spans);
        return 0;
    }
    uint32_t n_spans = 0;
    uint32_t n_cached = 0;
    uint64_t uncached_bytes = 0;
    for (uint32_t e = 0; e < n; e++) {
        const uint64_t gate_dst = (uint64_t)e * table->gate_expert_bytes;
        const uint64_t down_dst = (uint64_t)e * table->down_expert_bytes;
        if (ds4_gpu_stream_expert_cache_expert_cached(table, e)) {
            const ds4_gpu_stream_expert_cache_entry *ce =
                &g_stream_expert_cache[table->layer][e];
            [blit copyFromBuffer:ce->gate_buffer
                    sourceOffset:ce->gate_inner
                        toBuffer:p->gate_buffer
               destinationOffset:(NSUInteger)gate_dst
                            size:(NSUInteger)table->gate_expert_bytes];
            [blit copyFromBuffer:ce->up_buffer
                    sourceOffset:ce->up_inner
                        toBuffer:p->up_buffer
               destinationOffset:(NSUInteger)gate_dst
                            size:(NSUInteger)table->gate_expert_bytes];
            [blit copyFromBuffer:ce->down_buffer
                    sourceOffset:ce->down_inner
                        toBuffer:p->down_buffer
               destinationOffset:(NSUInteger)down_dst
                            size:(NSUInteger)table->down_expert_bytes];
            n_cached++;
        } else {
            const uint64_t gate_src = table->gate_offset + gate_dst;
            const uint64_t up_src = table->up_offset + gate_dst;
            const uint64_t down_src = table->down_offset + down_dst;
            if (gate_src > (uint64_t)LLONG_MAX || up_src > (uint64_t)LLONG_MAX ||
                down_src > (uint64_t)LLONG_MAX ||
                table->gate_expert_bytes > (uint64_t)LLONG_MAX - gate_src ||
                table->gate_expert_bytes > (uint64_t)LLONG_MAX - up_src ||
                table->down_expert_bytes > (uint64_t)LLONG_MAX - down_src) {
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                free(spans);
                return 0;
            }
            spans[n_spans++] = (ds4_ssd_io_span){ gate_src,
                table->gate_expert_bytes, gate_base_ptr + gate_dst };
            spans[n_spans++] = (ds4_ssd_io_span){ up_src,
                table->gate_expert_bytes, up_base_ptr + gate_dst };
            spans[n_spans++] = (ds4_ssd_io_span){ down_src,
                table->down_expert_bytes, down_base_ptr + down_dst };
            uncached_bytes += table->gate_expert_bytes * 2u +
                              table->down_expert_bytes;
        }
    }
    [blit endEncoding];
    [cb commit];
    if (n_cached != 0) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            free(spans);
            return 0;
        }
    }
    p->layer = table->layer;
    p->n_total = n;
    p->gate_bytes = table->gate_expert_bytes;
    p->down_bytes = table->down_expert_bytes;
    p->gate_total = gate_total;
    p->down_total = down_total;
    p->gate_offset = table->gate_offset;
    p->up_offset = table->up_offset;
    p->down_offset = table->down_offset;
    p->real_map = table->model_map;
    p->real_size = table->model_size;
    p->uncached_bytes = uncached_bytes;
    if (n_spans == 0) {
        free(spans);
        p->ready = 1;
        return 1;
    }
    qsort(spans, n_spans, sizeof(spans[0]), ds4_gpu_ssd_prefill_span_cmp);
    ds4_ssd_io_job *job = ds4_ssd_io_submit(io, spans, n_spans,
                                           table->layer, -1,
                                           DS4_SSD_IO_DEMAND);
    free(spans);
    if (!job) return 0;
    p->job = job;
    p->pending = 1;
    return 1;
}

int ds4_gpu_ssd_prefill_stage_prepare(const ds4_gpu_stream_expert_table *table,
                                      uint64_t headroom_bytes) {
    if (!ds4_gpu_ssd_prefill_stage_submit(table, headroom_bytes)) return 0;
    return ds4_gpu_ssd_prefill_stage_wait(table->layer);
}

int ds4_gpu_ssd_prefill_page_in_ranges(const uint64_t *offsets,
                                       const uint64_t *sizes,
                                       uint32_t n_spans) {
    if (!offsets || !sizes || n_spans == 0) return 1;
    if (!ds4_gpu_ssd_prefill_prefetch_enabled()) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_ssd_io *io = ds4_gpu_ssd_io_get();
    if (!io) return 0;
    ds4_ssd_io_span *spans = calloc(n_spans, sizeof(spans[0]));
    if (!spans) return 0;
    uint64_t total = 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_spans; i++) {
        if (sizes[i] == 0) continue;
        if (offsets[i] > (uint64_t)LLONG_MAX ||
            sizes[i] > (uint64_t)LLONG_MAX - offsets[i] ||
            sizes[i] > UINT64_MAX - total) {
            free(spans);
            return 0;
        }
        spans[n].offset = offsets[i];
        spans[n].len = sizes[i];
        total += sizes[i];
        n++;
    }
    if (n == 0) {
        free(spans);
        return 1;
    }
    if (total > g_ssd_prefill_dense_scratch_bytes) {
        void *scratch = realloc(g_ssd_prefill_dense_scratch, (size_t)total);
        if (!scratch) {
            free(spans);
            return 0;
        }
        g_ssd_prefill_dense_scratch = scratch;
        g_ssd_prefill_dense_scratch_bytes = total;
    }
    uint8_t *base = g_ssd_prefill_dense_scratch;
    uint64_t at = 0;
    for (uint32_t i = 0; i < n; i++) {
        spans[i].dst = base + at;
        at += spans[i].len;
    }
    qsort(spans, n, sizeof(spans[0]), ds4_gpu_ssd_prefill_span_cmp);
    ds4_ssd_io_job *job = ds4_ssd_io_submit(io, spans, n, UINT32_MAX, -1,
                                           DS4_SSD_IO_DEMAND);
    free(spans);
    if (!job) return 0;
    const double t0 = ds4_gpu_now_ms();
    const int status = ds4_ssd_io_wait(job);
    const double wait_ms = ds4_gpu_now_ms() - t0;
    ds4_ssd_io_release(job);
    if (status != DS4_SSD_IO_OK) return 0;
    ds4_gpu_ssd_profile_prefill_add_stall_ms(wait_ms);
    ds4_gpu_ssd_profile_prefill_add_bytes(total);
    return 1;
}

static uint32_t ds4_gpu_stream_expert_prefetch_capacity(void) {
    if (g_stream_expert_prefetch_max_slots == 0) {
        uint32_t cap = 16;
        const char *env = getenv("DS4_SSD_IO_PREFETCH_SLOTS");
        if (env && env[0]) {
            char *end = NULL;
            unsigned long v = strtoul(env, &end, 10);
            if (end != env && *end == '\0' && v >= 1 &&
                v <= DS4_METAL_STREAM_EXPERT_PREFETCH_MAX) {
                cap = (uint32_t)v;
            }
        }
        g_stream_expert_prefetch_max_slots = cap;
    }
    return g_stream_expert_prefetch_max_slots;
}

static void ds4_gpu_stream_expert_prefetch_retire(
        ds4_gpu_stream_expert_prefetch_entry *e,
        int free_buffers) {
    if (!e) return;
    if (e->job) {
        (void)ds4_ssd_io_cancel(e->job);
        ds4_ssd_io_release(e->job);
        e->job = NULL;
    }
    if (free_buffers && e->gate_buffer) {
        ds4_gpu_stream_expert_unlock_explicit_buffer(e->gate_buffer);
    }
    e->gate_buffer = nil;
    e->up_buffer = nil;
    e->down_buffer = nil;
    e->gate_inner = 0;
    e->up_inner = 0;
    e->down_inner = 0;
    e->model_map = NULL;
    e->model_size = 0;
    e->layer = 0;
    e->expert = 0;
    e->gate_abs_offset = 0;
    e->up_abs_offset = 0;
    e->down_abs_offset = 0;
    e->gate_expert_bytes = 0;
    e->down_expert_bytes = 0;
    e->seq = 0;
    e->active = 0;
}

void ds4_gpu_stream_expert_cache_prefetch_clear(void) {
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_PREFETCH_MAX; i++) {
        if (g_stream_expert_prefetch[i].active) {
            ds4_gpu_stream_expert_prefetch_retire(
                &g_stream_expert_prefetch[i], 1);
        }
    }
    g_stream_expert_prefetch_seq = 0;
}

int ds4_gpu_stream_expert_cache_prefetch_experts(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        uint32_t                           n_experts) {
    if (!g_ssd_streaming_mode || !table || !expert_ids || n_experts == 0)
        return 0;
    if (!ds4_gpu_ssd_io_coordinator_enabled() || g_model_fd < 0)
        return 0;
    const void *model_map = table->model_map;
    const uint64_t model_size = table->model_size;
    const uint32_t layer = table->layer;
    const uint32_t n_total_expert = table->n_total_expert;
    const uint64_t gate_offset = table->gate_offset;
    const uint64_t up_offset = table->up_offset;
    const uint64_t down_offset = table->down_offset;
    const uint64_t gate_expert_bytes = table->gate_expert_bytes;
    const uint64_t down_expert_bytes = table->down_expert_bytes;
    if (!model_map || !gate_expert_bytes || !down_expert_bytes ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  1) == 0) {
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_ssd_io *io = ds4_gpu_ssd_io_get();
    if (!io) return 0;
    const uint32_t cap = ds4_gpu_stream_expert_prefetch_capacity();
    uint32_t staged = 0;
    for (uint32_t i = 0; i < n_experts; i++) {
        const int32_t eid = expert_ids[i];
        if (eid < 0 || (uint32_t)eid >= n_total_expert) continue;
        if (!ds4_gpu_tp_owns_expert_host(eid, n_total_expert)) continue;
        const uint64_t expert_id = (uint64_t)(uint32_t)eid;
        if (expert_id > UINT64_MAX / gate_expert_bytes ||
            expert_id > UINT64_MAX / down_expert_bytes) continue;
        const uint64_t gate_rel = expert_id * gate_expert_bytes;
        const uint64_t down_rel = expert_id * down_expert_bytes;
        if (gate_rel > UINT64_MAX - gate_offset ||
            gate_rel > UINT64_MAX - up_offset ||
            down_rel > UINT64_MAX - down_offset) continue;
        const uint64_t gate_abs = gate_offset + gate_rel;
        const uint64_t up_abs = up_offset + gate_rel;
        const uint64_t down_abs = down_offset + down_rel;
        if (ds4_gpu_stream_expert_cache_entry_matches(
                &g_stream_expert_cache[layer][eid],
                model_map, model_size, gate_abs, up_abs, down_abs,
                gate_expert_bytes, down_expert_bytes)) {
            continue;
        }
        int already = 0;
        for (uint32_t s = 0; s < cap; s++) {
            ds4_gpu_stream_expert_prefetch_entry *e =
                &g_stream_expert_prefetch[s];
            if (!e->active) continue;
            if (e->layer == layer && e->expert == (uint32_t)eid &&
                e->model_map == model_map && e->model_size == model_size &&
                e->gate_abs_offset == gate_abs &&
                e->up_abs_offset == up_abs &&
                e->down_abs_offset == down_abs &&
                e->gate_expert_bytes == gate_expert_bytes &&
                e->down_expert_bytes == down_expert_bytes) {
                already = 1;
                break;
            }
        }
        if (already) continue;
        uint32_t chosen = cap;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t s = 0; s < cap; s++) {
            ds4_gpu_stream_expert_prefetch_entry *e =
                &g_stream_expert_prefetch[s];
            if (!e->active) { chosen = s; break; }
            if (e->seq < oldest) { oldest = e->seq; chosen = s; }
        }
        if (chosen == cap) continue;
        ds4_gpu_stream_expert_prefetch_entry *e =
            &g_stream_expert_prefetch[chosen];
        if (e->active) ds4_gpu_stream_expert_prefetch_retire(e, 1);
        if (gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2ull)
            continue;
        const uint64_t combined_bytes =
            gate_expert_bytes * 2ull + down_expert_bytes;
        if (combined_bytes > (uint64_t)NSUIntegerMax) continue;
        id<MTLBuffer> combined = ds4_gpu_stream_expert_alloc_buffer(
            combined_bytes, @"ds4_stream_expert_prefetch");
        if (!combined) continue;
        uint8_t *host = ds4_gpu_buffer_host_bytes(combined);
        if (!host) {
            ds4_gpu_stream_expert_unlock_explicit_buffer(combined);
            continue;
        }
        e->active = 1;
        e->model_map = model_map;
        e->model_size = model_size;
        e->layer = layer;
        e->expert = (uint32_t)eid;
        e->gate_abs_offset = gate_abs;
        e->up_abs_offset = up_abs;
        e->down_abs_offset = down_abs;
        e->gate_expert_bytes = gate_expert_bytes;
        e->down_expert_bytes = down_expert_bytes;
        e->gate_buffer = combined;
        e->up_buffer = combined;
        e->down_buffer = combined;
        e->gate_inner = 0;
        e->up_inner = (NSUInteger)gate_expert_bytes;
        e->down_inner = (NSUInteger)(gate_expert_bytes * 2ull);
        e->seq = ++g_stream_expert_prefetch_seq;
        e->job = NULL;
        const ds4_ssd_io_span spans[3] = {
            { gate_abs, gate_expert_bytes, host },
            { up_abs, gate_expert_bytes, host + gate_expert_bytes },
            { down_abs, down_expert_bytes,
              host + gate_expert_bytes * 2ull },
        };
        ds4_ssd_io_job *job = ds4_ssd_io_submit(
            io, spans, 3u, layer, eid, DS4_SSD_IO_PREFETCH);
        if (!job) {
            ds4_gpu_stream_expert_prefetch_retire(e, 1);
            continue;
        }
        e->job = job;
        staged++;
    }
    return (int)staged;
}

void ds4_gpu_stream_expert_cache_prefetch_stats(
        ds4_gpu_stream_expert_prefetch_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_PREFETCH_MAX; i++) {
        if (g_stream_expert_prefetch[i].active) out->staged++;
    }
    ds4_ssd_io *io = g_ssd_io_coordinator;
    if (io) {
        ds4_ssd_io_stats s;
        ds4_ssd_io_get_stats(io, &s);
        out->demand_jobs = s.demand_jobs;
        out->prefetch_jobs = s.prefetch_jobs;
        out->promoted_jobs = s.promoted_jobs;
        out->cancelled_jobs = s.cancelled_jobs;
        out->demand_bytes = s.demand_bytes;
        out->prefetch_bytes = s.prefetch_bytes;
    }
    out->prefetch_promoted = g_stream_expert_prefetch_promoted_total;
    out->prefetch_dropped = g_stream_expert_prefetch_dropped_total;
}

int ds4_gpu_stream_expert_cache_route_known(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected) {
    if (!g_ssd_streaming_mode || !ds4_gpu_ssd_io_coordinator_enabled())
        return 1;
    if (!table || !selected_ids || n_selected == 0 ||
        table->layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) {
        return 1;
    }
    if (getenv("DS4_SSD_IO_PREFETCH_DEBUG")) {
        uint32_t active = 0;
        for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_PREFETCH_MAX; i++)
            if (g_stream_expert_prefetch[i].active) active++;
        fprintf(stderr,
                "ds4: route_known layer=%u n_selected=%u active_prefetch=%u\n",
                table->layer, n_selected, active);
    }
    const uint32_t cap = ds4_gpu_stream_expert_prefetch_capacity();
    for (uint32_t s = 0; s < cap; s++) {
        ds4_gpu_stream_expert_prefetch_entry *e =
            &g_stream_expert_prefetch[s];
        if (!e->active) continue;
        if (e->layer != table->layer ||
            e->model_map != table->model_map ||
            e->model_size != table->model_size ||
            e->gate_expert_bytes != table->gate_expert_bytes ||
            e->down_expert_bytes != table->down_expert_bytes) {
            continue;
        }
        int selected = 0;
        for (uint32_t i = 0; i < n_selected; i++) {
            if (selected_ids[i] == (int32_t)e->expert) {
                selected = 1;
                break;
            }
        }
        if (!selected) {
            g_stream_expert_prefetch_dropped_total++;
            ds4_gpu_stream_expert_prefetch_retire(e, 1);
            continue;
        }
        if (ds4_gpu_stream_expert_cache_entry_matches(
                &g_stream_expert_cache[e->layer][e->expert],
                e->model_map, e->model_size,
                e->gate_abs_offset, e->up_abs_offset, e->down_abs_offset,
                e->gate_expert_bytes, e->down_expert_bytes)) {
            g_stream_expert_prefetch_dropped_total++;
            ds4_gpu_stream_expert_prefetch_retire(e, 1);
            continue;
        }
        if (e->job) {
            const double wait_t0 = ds4_gpu_now_ms();
            (void)ds4_ssd_io_promote(e->job);
            const int status = ds4_ssd_io_wait(e->job);
            const double wait_ms = ds4_gpu_now_ms() - wait_t0;
            if (status == DS4_SSD_IO_OK) {
                ds4_gpu_stream_expert_cache_entry *installed =
                    ds4_gpu_stream_expert_cache_install_loaded(
                        e->model_map,
                        e->model_size,
                        e->layer,
                        e->expert,
                        e->gate_abs_offset,
                        e->up_abs_offset,
                        e->down_abs_offset,
                        e->gate_expert_bytes,
                        e->down_expert_bytes,
                        e->gate_buffer,
                        e->up_buffer,
                        e->down_buffer,
                        e->gate_inner,
                        e->up_inner,
                        e->down_inner);
                if (installed) {
                    const uint64_t bytes =
                        e->gate_expert_bytes * 2ull +
                        e->down_expert_bytes;
                    ds4_gpu_stream_expert_cache_note_pread(e->layer,
                                                           bytes,
                                                           wait_ms);
                    ds4_ssd_io_release(e->job);
                    e->job = NULL;
                    ds4_gpu_stream_expert_prefetch_retire(e, 0);
                    g_stream_expert_prefetch_promoted_total++;
                    continue;
                }
            }
        }
        g_stream_expert_prefetch_dropped_total++;
        ds4_gpu_stream_expert_prefetch_retire(e, 1);
    }
    ds4_gpu_stream_expert_cache_prune_global(table->layer,
                                            selected_ids,
                                            n_selected);
    return 1;
}

static int ds4_gpu_stream_expert_pending_load_profile_enabled(void) {
    return getenv("DS4_METAL_STREAMING_EXPERT_EARLY_LOAD_PROFILE") != NULL;
}

static void ds4_gpu_stream_expert_pending_load_release_buffers(
        ds4_gpu_stream_expert_pending_load *p) {
    if (!p) return;
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        p->gate_bufs[i] = nil;
        p->up_bufs[i] = nil;
        p->down_bufs[i] = nil;
        p->gate_inners[i] = 0;
        p->up_inners[i] = 0;
        p->down_inners[i] = 0;
    }
}

static int ds4_gpu_stream_expert_pending_load_install(
        ds4_gpu_stream_expert_pending_load *p,
        ds4_gpu_stream_expert_cache_entry *entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED],
        double elapsed_ms) {
    if (!p || p->n_loads == 0) return 1;

    uint64_t read_bytes = 0;
    double task_busy_ms = 0.0;
    int ok = 1;
    for (uint32_t i = 0; i < p->n_tasks; i++) {
        if (!p->tasks[i].ok) ok = 0;
        task_busy_ms += p->tasks[i].ms;
        if (read_bytes > UINT64_MAX - p->tasks[i].read_bytes) {
            read_bytes = UINT64_MAX;
        } else {
            read_bytes += p->tasks[i].read_bytes;
        }
    }
    if (!ok) return 0;

    g_stream_expert_profile_read_busy_ms += task_busy_ms;
    ds4_gpu_stream_expert_cache_note_pread(p->layer, read_bytes, elapsed_ms);
    const int load_timing = ds4_gpu_stream_expert_timing_summary_enabled();
    double load_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
    double load_install_ms = 0.0;

    ds4_gpu_stream_expert_cache_entry
        *loaded_entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        loaded_entries[i] = NULL;
    }
    for (uint32_t load_i = 0; load_i < p->n_loads; load_i++) {
        const uint32_t slot = p->load_slots[load_i];
        const uint32_t expert = (uint32_t)p->selected_ids[slot];
        ds4_gpu_stream_expert_cache_entry *entry =
            ds4_gpu_stream_expert_cache_install_loaded(p->model_map,
                                                       p->model_size,
                                                       p->layer,
                                                       expert,
                                                       p->gate_abs_offsets[slot],
                                                       p->up_abs_offsets[slot],
                                                       p->down_abs_offsets[slot],
                                                       p->gate_expert_bytes,
                                                       p->down_expert_bytes,
                                                       p->gate_bufs[load_i],
                                                       p->up_bufs[load_i],
                                                       p->down_bufs[load_i],
                                                       p->gate_inners[load_i],
                                                       p->up_inners[load_i],
                                                       p->down_inners[load_i]);
        if (!entry) return 0;
        loaded_entries[slot] = entry;
        if (entries) entries[slot] = entry;
    }
    for (uint32_t i = 0; i < p->n_selected; i++) {
        if ((p->missing_mask & (1u << i)) == 0) continue;
        if (entries && entries[i]) continue;
        const uint32_t source = p->source_slots[i];
        if (source >= p->n_selected) return 0;
        ds4_gpu_stream_expert_cache_entry *entry = entries && entries[source] ?
            entries[source] : loaded_entries[source];
        if (!entry) return 0;
        entry->use_count++;
        if (entries) entries[i] = entry;
    }
    if (load_timing) {
        load_install_ms = ds4_gpu_now_ms() - load_t0;
        ds4_gpu_stream_expert_timing_note_load_detail(p->prepare_ms,
                                                      elapsed_ms,
                                                      load_install_ms);
    }
    if (ds4_gpu_stream_expert_pending_load_profile_enabled()) {
        fprintf(stderr,
                "ds4: Metal streaming expert early-load finish layer=%u experts=%u tensors=%u bytes=%.2f GiB wall=%.3f ms\n",
                p->layer,
                p->n_loads,
                p->n_tasks,
                ds4_gpu_gib(read_bytes),
                elapsed_ms);
    }
    return 1;
}

static int ds4_gpu_stream_expert_pending_load_finish(
        ds4_gpu_stream_expert_cache_entry *entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED]) {
    ds4_gpu_stream_expert_pending_load *p = &g_stream_expert_pending_load;
    if (!p->active) return 1;

    const double start_ms = p->start_ms;
    int wait_ok;
    if (p->io_jobs) {
        ds4_ssd_io *io = p->io_owner;
        wait_ok = io != NULL &&
            ds4_gpu_stream_expert_io_wait_tasks(io,
                                                p->tasks,
                                                p->n_tasks,
                                                p->io_jobs,
                                                NULL);
        free(p->io_jobs);
        p->io_jobs = NULL;
        p->n_io_jobs = 0;
        p->io_owner = NULL;
    } else {
        wait_ok = ds4_gpu_stream_expert_pread_pool_wait();
    }
    if (!wait_ok) {
        ds4_gpu_stream_expert_pending_load_release_buffers(p);
        p->active = 0;
        return 0;
    }
    const double elapsed_ms = ds4_gpu_now_ms() - start_ms;
    p->active = 0;
    const int ok = ds4_gpu_stream_expert_pending_load_install(p,
                                                              entries,
                                                              elapsed_ms);
    ds4_gpu_stream_expert_pending_load_release_buffers(p);
    p->n_tasks = 0;
    p->n_loads = 0;
    p->prepare_ms = 0.0;
    return ok;
}

static void ds4_gpu_stream_expert_pending_load_clear(void) {
    if (!g_stream_expert_pending_load.active) {
        ds4_gpu_stream_expert_pending_load_release_buffers(
                &g_stream_expert_pending_load);
        return;
    }
    (void)ds4_gpu_stream_expert_pending_load_finish(NULL);
}

static int ds4_gpu_stream_expert_pending_load_matches(
        const void   *model_map,
        uint64_t      model_size,
        uint32_t      layer,
        const int32_t *selected_ids,
        uint32_t      n_total_expert,
        uint32_t      n_selected,
        uint64_t      gate_expert_bytes,
        uint64_t      down_expert_bytes) {
    ds4_gpu_stream_expert_pending_load *p = &g_stream_expert_pending_load;
    if (!p->active ||
        p->model_map != model_map ||
        p->model_size != model_size ||
        p->layer != layer ||
        p->n_total_expert != n_total_expert ||
        p->n_selected != n_selected ||
        p->gate_expert_bytes != gate_expert_bytes ||
        p->down_expert_bytes != down_expert_bytes) {
        return 0;
    }
    for (uint32_t i = 0; i < n_selected; i++) {
        if (p->selected_ids[i] != selected_ids[i]) return 0;
    }
    return 1;
}

int ds4_gpu_stream_expert_cache_begin_selected_load(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected) {
    if (!g_ssd_streaming_mode ||
        getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_EARLY_LOAD") != NULL) {
        return 1;
    }
    if (!table) return 0;
    const void *model_map = table->model_map;
    const uint64_t model_size = table->model_size;
    const uint32_t layer = table->layer;
    const uint32_t n_total_expert = table->n_total_expert;
    const uint64_t gate_offset = table->gate_offset;
    const uint64_t up_offset = table->up_offset;
    const uint64_t down_offset = table->down_offset;
    const uint64_t gate_expert_bytes = table->gate_expert_bytes;
    const uint64_t down_expert_bytes = table->down_expert_bytes;
    if (!model_map || !selected_ids ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  n_selected) == 0) {
        return 1;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;

    if (ds4_gpu_stream_expert_pending_load_matches(model_map,
                                                   model_size,
                                                   layer,
                                                   selected_ids,
                                                   n_total_expert,
                                                   n_selected,
                                                   gate_expert_bytes,
                                                   down_expert_bytes)) {
        return 1;
    }

    (void)ds4_gpu_stream_expert_cache_route_known(table,
                                                   selected_ids,
                                                   n_selected);
    ds4_gpu_stream_expert_pending_load_clear();
    ds4_gpu_stream_expert_pending_load *p = &g_stream_expert_pending_load;
    p->active = 0;
    p->model_map = model_map;
    p->model_size = model_size;
    p->layer = layer;
    p->n_total_expert = n_total_expert;
    p->n_selected = n_selected;
    p->missing_mask = 0;
    p->n_loads = 0;
    p->n_tasks = 0;
    p->gate_expert_bytes = gate_expert_bytes;
    p->down_expert_bytes = down_expert_bytes;
    p->prepare_ms = 0.0;
    p->io_jobs = NULL;
    p->n_io_jobs = 0;
    p->io_owner = NULL;
    const int load_timing = ds4_gpu_stream_expert_timing_summary_enabled();
    const double load_prepare_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        p->selected_ids[i] = -1;
        p->load_slots[i] = 0;
        p->source_slots[i] = UINT32_MAX;
        p->gate_abs_offsets[i] = 0;
        p->up_abs_offsets[i] = 0;
        p->down_abs_offsets[i] = 0;
        p->gate_bufs[i] = nil;
        p->up_bufs[i] = nil;
        p->down_bufs[i] = nil;
        p->gate_inners[i] = 0;
        p->up_inners[i] = 0;
        p->down_inners[i] = 0;
    }
    memset(p->tasks, 0, sizeof(p->tasks));

    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected_ids[i] < 0) {
            if (g_tp_split_world > 1) continue;
            fprintf(stderr,
                    "ds4: Metal streaming early-load expert id %d is outside 0..%u\n",
                    selected_ids[i],
                    n_total_expert);
            return 0;
        }
        if ((uint32_t)selected_ids[i] >= n_total_expert) {
            fprintf(stderr,
                    "ds4: Metal streaming early-load expert id %d is outside 0..%u\n",
                    selected_ids[i],
                    n_total_expert);
            return 0;
        }
        p->selected_ids[i] = selected_ids[i];
        if (!ds4_gpu_tp_owns_expert_host(selected_ids[i], n_total_expert)) continue;
        const uint64_t expert_id = (uint64_t)(uint32_t)selected_ids[i];
        if (expert_id > UINT64_MAX / gate_expert_bytes ||
            expert_id > UINT64_MAX / down_expert_bytes) {
            fprintf(stderr, "ds4: Metal streaming early-load offset overflow\n");
            return 0;
        }
        const uint64_t gate_rel = expert_id * gate_expert_bytes;
        const uint64_t down_rel = expert_id * down_expert_bytes;
        if (gate_rel > UINT64_MAX - gate_offset ||
            gate_rel > UINT64_MAX - up_offset ||
            down_rel > UINT64_MAX - down_offset) {
            fprintf(stderr, "ds4: Metal streaming early-load offset overflow\n");
            return 0;
        }
        p->gate_abs_offsets[i] = gate_offset + gate_rel;
        p->up_abs_offsets[i] = up_offset + gate_rel;
        p->down_abs_offsets[i] = down_offset + down_rel;

        ds4_gpu_stream_expert_cache_entry *e =
            &g_stream_expert_cache[layer][(uint32_t)selected_ids[i]];
        if (ds4_gpu_stream_expert_cache_entry_matches(e,
                                                      model_map,
                                                      model_size,
                                                      p->gate_abs_offsets[i],
                                                      p->up_abs_offsets[i],
                                                      p->down_abs_offsets[i],
                                                      gate_expert_bytes,
                                                      down_expert_bytes)) {
            continue;
        }

        uint32_t source = UINT32_MAX;
        for (uint32_t prev = 0; prev < i; prev++) {
            if (selected_ids[prev] == selected_ids[i] &&
                p->gate_abs_offsets[prev] == p->gate_abs_offsets[i] &&
                p->up_abs_offsets[prev] == p->up_abs_offsets[i] &&
                p->down_abs_offsets[prev] == p->down_abs_offsets[i] &&
                (p->missing_mask & (1u << prev)) != 0) {
                source = p->source_slots[prev] != UINT32_MAX ?
                         p->source_slots[prev] : prev;
                break;
            }
        }
        if (source != UINT32_MAX) {
            p->source_slots[i] = source;
            p->missing_mask |= 1u << i;
            continue;
        }
        p->source_slots[i] = i;
        p->missing_mask |= 1u << i;
        p->load_slots[p->n_loads++] = i;
    }
    if (p->n_loads == 0) return 1;

    const uint32_t cache_budget =
        ds4_gpu_stream_expert_cache_configured_budget();
    uint32_t reserved_entries = g_stream_expert_cache_entry_count;
    ds4_gpu_stream_expert_reusable_buffers
        batch_reuse[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        batch_reuse[i] =
            (ds4_gpu_stream_expert_reusable_buffers){ nil, nil, nil, 0, 0, 0 };
    }
    uint32_t batch_reuse_count = 0;
    if (cache_budget != 0 &&
        reserved_entries >= cache_budget &&
        p->n_loads > 1 &&
        ds4_gpu_stream_expert_batch_reuse_enabled(gate_expert_bytes,
                                                  down_expert_bytes)) {
        const double reuse_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
        batch_reuse_count =
            ds4_gpu_stream_expert_cache_take_reusable_batch(
                    p->n_loads,
                    layer,
                    selected_ids,
                    n_selected,
                    gate_expert_bytes,
                    down_expert_bytes,
                    batch_reuse);
        if (load_timing) {
            ds4_gpu_stream_expert_timing_note_prepare_batch_reuse(
                    ds4_gpu_now_ms() - reuse_t0);
        }
    }
    for (uint32_t load_i = 0; load_i < p->n_loads; load_i++) {
        const uint32_t slot = p->load_slots[load_i];
        const uint32_t expert = (uint32_t)p->selected_ids[slot];
        const int force_reuse =
            cache_budget != 0 && reserved_entries >= cache_budget;

        ds4_gpu_stream_expert_readahead_range(p->gate_abs_offsets[slot],
                                              gate_expert_bytes);
        ds4_gpu_stream_expert_readahead_range(p->up_abs_offsets[slot],
                                              gate_expert_bytes);
        ds4_gpu_stream_expert_readahead_range(p->down_abs_offsets[slot],
                                              down_expert_bytes);

        if (load_i < batch_reuse_count &&
            batch_reuse[load_i].gate_buffer &&
            batch_reuse[load_i].up_buffer &&
            batch_reuse[load_i].down_buffer) {
            p->gate_bufs[load_i] = batch_reuse[load_i].gate_buffer;
            p->up_bufs[load_i] = batch_reuse[load_i].up_buffer;
            p->down_bufs[load_i] = batch_reuse[load_i].down_buffer;
            p->gate_inners[load_i] = batch_reuse[load_i].gate_inner;
            p->up_inners[load_i] = batch_reuse[load_i].up_inner;
            p->down_inners[load_i] = batch_reuse[load_i].down_inner;
        } else {
            const double buffer_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
            const int prepared =
                ds4_gpu_stream_expert_cache_prepare_load_buffers(layer,
                                                                 expert,
                                                                 layer,
                                                                 selected_ids,
                                                                 n_selected,
                                                                 gate_expert_bytes,
                                                                 down_expert_bytes,
                                                                 force_reuse,
                                                                 true,
                                                                 &p->gate_bufs[load_i],
                                                                 &p->up_bufs[load_i],
                                                                 &p->down_bufs[load_i],
                                                                 &p->gate_inners[load_i],
                                                                 &p->up_inners[load_i],
                                                                 &p->down_inners[load_i]);
            if (load_timing) {
                ds4_gpu_stream_expert_timing_note_prepare_buffer(
                        ds4_gpu_now_ms() - buffer_t0);
            }
            if (!prepared) {
                ds4_gpu_stream_expert_pending_load_release_buffers(p);
                return 0;
            }
        }
        if (!force_reuse && reserved_entries < UINT32_MAX) {
            reserved_entries++;
        }
        uint8_t *gate_dst = ds4_gpu_buffer_host_bytes(p->gate_bufs[load_i]) +
                             p->gate_inners[load_i];
        uint8_t *up_dst = ds4_gpu_buffer_host_bytes(p->up_bufs[load_i]) +
                           p->up_inners[load_i];
        uint8_t *down_dst = ds4_gpu_buffer_host_bytes(p->down_bufs[load_i]) +
                             p->down_inners[load_i];
        if (!gate_dst || !up_dst || !down_dst) {
            ds4_gpu_stream_expert_pending_load_release_buffers(p);
            return 0;
        }
        const double task_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
        p->tasks[p->n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = p->gate_abs_offsets[slot],
            .len = gate_expert_bytes,
            .dst = gate_dst,
        };
        p->tasks[p->n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = p->up_abs_offsets[slot],
            .len = gate_expert_bytes,
            .dst = up_dst,
        };
        p->tasks[p->n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = p->down_abs_offsets[slot],
            .len = down_expert_bytes,
            .dst = down_dst,
        };
        if (load_timing) {
            ds4_gpu_stream_expert_timing_note_prepare_task(
                    1,
                    ds4_gpu_now_ms() - task_t0);
        }
    }

    const uint32_t n_workers =
        ds4_gpu_stream_expert_pread_thread_count(p->n_tasks);
    p->start_ms = ds4_gpu_now_ms();
    if (load_timing) {
        p->prepare_ms = p->start_ms - load_prepare_t0;
    }
    if (g_ssd_streaming_mode && g_model_fd >= 0 &&
        ds4_gpu_ssd_io_coordinator_enabled()) {
        ds4_ssd_io *io = ds4_gpu_ssd_io_get();
        if (io) {
            ds4_ssd_io_job **jobs = calloc(p->n_tasks, sizeof(jobs[0]));
            if (jobs &&
                ds4_gpu_stream_expert_io_submit_tasks(io,
                                                      p->tasks,
                                                      p->n_tasks,
                                                      layer,
                                                      jobs)) {
                p->io_jobs = jobs;
                p->n_io_jobs = p->n_tasks;
                p->io_owner = io;
                p->active = 1;
                if (ds4_gpu_stream_expert_pending_load_profile_enabled()) {
                    fprintf(stderr,
                            "ds4: Metal streaming expert early-load begin layer=%u experts=%u tensors=%u threads=coordinator\n",
                            layer,
                            p->n_loads,
                            p->n_tasks);
                }
                return 1;
            }
            free(jobs);
        }
    }
    if (ds4_gpu_stream_expert_pread_pool_begin(p->tasks,
                                               p->n_tasks,
                                               n_workers)) {
        p->active = 1;
        if (ds4_gpu_stream_expert_pending_load_profile_enabled()) {
            fprintf(stderr,
                    "ds4: Metal streaming expert early-load begin layer=%u experts=%u tensors=%u threads=%u\n",
                    layer,
                    p->n_loads,
                    p->n_tasks,
                    n_workers);
        }
        return 1;
    }

    uint64_t read_bytes = 0;
    double read_ms = 0.0;
    if (!ds4_gpu_stream_expert_pread_tasks(p->tasks,
                                           p->n_tasks,
                                           &read_bytes,
                                           &read_ms)) {
        ds4_gpu_stream_expert_pending_load_release_buffers(p);
        return 0;
    }
    (void)read_bytes;
    for (uint32_t i = 0; i < p->n_tasks; i++) p->tasks[i].ms = 0.0;
    if (!ds4_gpu_stream_expert_pending_load_install(p, NULL, read_ms)) {
        ds4_gpu_stream_expert_pending_load_release_buffers(p);
        return 0;
    }
    ds4_gpu_stream_expert_pending_load_release_buffers(p);
    p->n_tasks = 0;
    p->n_loads = 0;
    p->prepare_ms = 0.0;
    return 1;
}

static int ds4_gpu_stream_expert_cache_load_selected_missing_with_source(
        const void    *model_map,
        uint64_t       model_size,
        uint32_t       layer,
        const int32_t *selected_ids,
        uint32_t       n_total_expert,
        uint32_t       n_selected,
        const uint64_t *gate_abs_offsets,
        const uint64_t *up_abs_offsets,
        const uint64_t *down_abs_offsets,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        uint32_t       missing_mask,
        int            gpu_copy_source,
        ds4_gpu_stream_expert_cache_entry **entries) {
    if (!g_ssd_streaming_mode ||
        !model_map ||
        !selected_ids ||
        !gate_abs_offsets ||
        !up_abs_offsets ||
        !down_abs_offsets ||
        !entries ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  n_selected) == 0) {
        return 0;
    }
    missing_mask &= (1u << n_selected) - 1u;
    if (missing_mask == 0) return 1;
    if (g_stream_expert_pending_load.active &&
        n_selected <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED) {
        if (ds4_gpu_stream_expert_pending_load_matches(model_map,
                                                       model_size,
                                                       layer,
                                                       selected_ids,
                                                       n_total_expert,
                                                       n_selected,
                                                       gate_expert_bytes,
                                                       down_expert_bytes)) {
            if (!ds4_gpu_stream_expert_pending_load_finish(entries)) return 0;
            for (uint32_t i = 0; i < n_selected; i++) {
                if ((missing_mask & (1u << i)) != 0 && entries[i]) {
                    missing_mask &= ~(1u << i);
                }
            }
            if (missing_mask == 0) return 1;
        } else {
            ds4_gpu_stream_expert_pending_load_clear();
        }
    } else if (g_stream_expert_pending_load.active) {
        ds4_gpu_stream_expert_pending_load_clear();
    }

    const int load_timing = ds4_gpu_stream_expert_timing_summary_enabled();
    double load_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
    double load_prepare_ms = 0.0;
    double load_install_ms = 0.0;

    uint32_t load_slots[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t source_slots[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        load_slots[i] = 0;
        source_slots[i] = UINT32_MAX;
    }
    uint32_t n_loads = 0;
    for (uint32_t i = 0; i < n_selected; i++) {
        if ((missing_mask & (1u << i)) == 0) continue;
        if (entries[i]) {
            source_slots[i] = i;
            continue;
        }
        if (selected_ids[i] < 0 || (uint32_t)selected_ids[i] >= n_total_expert) {
            fprintf(stderr,
                    "ds4: Metal streaming selected missing expert id %d is outside 0..%u\n",
                    selected_ids[i],
                    n_total_expert);
            return 0;
        }
        uint32_t source = UINT32_MAX;
        for (uint32_t prev = 0; prev < i; prev++) {
            if (selected_ids[prev] == selected_ids[i] &&
                gate_abs_offsets[prev] == gate_abs_offsets[i] &&
                up_abs_offsets[prev] == up_abs_offsets[i] &&
                down_abs_offsets[prev] == down_abs_offsets[i] &&
                (entries[prev] || (missing_mask & (1u << prev)) != 0)) {
                source = source_slots[prev] != UINT32_MAX ?
                         source_slots[prev] : prev;
                break;
            }
        }
        if (source != UINT32_MAX) {
            source_slots[i] = source;
            continue;
        }
        source_slots[i] = i;
        load_slots[n_loads++] = i;
    }
    if (n_loads == 0) {
        for (uint32_t i = 0; i < n_selected; i++) {
            if ((missing_mask & (1u << i)) == 0 || entries[i]) continue;
            const uint32_t source = source_slots[i];
            if (source >= n_selected || !entries[source]) return 0;
            entries[i] = entries[source];
            entries[i]->use_count++;
        }
        return 1;
    }

    __strong id<MTLBuffer> gate_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    __strong id<MTLBuffer> up_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    __strong id<MTLBuffer> down_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger gate_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger up_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    NSUInteger down_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        gate_bufs[i] = nil;
        up_bufs[i] = nil;
        down_bufs[i] = nil;
        gate_inners[i] = 0;
        up_inners[i] = 0;
        down_inners[i] = 0;
    }
    ds4_gpu_stream_expert_pread_task tasks[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED * 3u];
    memset(tasks, 0, sizeof(tasks));
    uint32_t n_tasks = 0;
    const uint32_t cache_budget =
        ds4_gpu_stream_expert_cache_configured_budget();
    uint32_t reserved_entries = g_stream_expert_cache_entry_count;
    ds4_gpu_stream_expert_reusable_buffers
        batch_reuse[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        batch_reuse[i] =
            (ds4_gpu_stream_expert_reusable_buffers){ nil, nil, nil, 0, 0, 0 };
    }
    uint32_t batch_reuse_count = 0;
    if (cache_budget != 0 &&
        reserved_entries >= cache_budget &&
        n_loads > 1 &&
        ds4_gpu_stream_expert_batch_reuse_enabled(gate_expert_bytes,
                                                  down_expert_bytes)) {
        const double reuse_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
        batch_reuse_count =
            ds4_gpu_stream_expert_cache_take_reusable_batch(
                    n_loads,
                    layer,
                    selected_ids,
                    n_selected,
                    gate_expert_bytes,
                    down_expert_bytes,
                    batch_reuse);
        if (load_timing) {
            ds4_gpu_stream_expert_timing_note_prepare_batch_reuse(
                    ds4_gpu_now_ms() - reuse_t0);
        }
    }

    for (uint32_t load_i = 0; load_i < n_loads; load_i++) {
        const uint32_t slot = load_slots[load_i];
        const uint32_t expert = (uint32_t)selected_ids[slot];
        const int force_reuse =
            cache_budget != 0 && reserved_entries >= cache_budget;

        if (!gpu_copy_source) {
            ds4_gpu_stream_expert_readahead_range(gate_abs_offsets[slot],
                                                  gate_expert_bytes);
            ds4_gpu_stream_expert_readahead_range(up_abs_offsets[slot],
                                                  gate_expert_bytes);
            ds4_gpu_stream_expert_readahead_range(down_abs_offsets[slot],
                                                  down_expert_bytes);
        }

        if (load_i < batch_reuse_count &&
            batch_reuse[load_i].gate_buffer &&
            batch_reuse[load_i].up_buffer &&
            batch_reuse[load_i].down_buffer) {
            gate_bufs[load_i] = batch_reuse[load_i].gate_buffer;
            up_bufs[load_i] = batch_reuse[load_i].up_buffer;
            down_bufs[load_i] = batch_reuse[load_i].down_buffer;
            gate_inners[load_i] = batch_reuse[load_i].gate_inner;
            up_inners[load_i] = batch_reuse[load_i].up_inner;
            down_inners[load_i] = batch_reuse[load_i].down_inner;
        } else {
            const double buffer_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
            const int prepared =
                ds4_gpu_stream_expert_cache_prepare_load_buffers(layer,
                                                                 expert,
                                                                 layer,
                                                                 selected_ids,
                                                                 n_selected,
                                                                 gate_expert_bytes,
                                                                 down_expert_bytes,
                                                                 force_reuse,
                                                                 true,
                                                                 &gate_bufs[load_i],
                                                                 &up_bufs[load_i],
                                                                 &down_bufs[load_i],
                                                                 &gate_inners[load_i],
                                                                 &up_inners[load_i],
                                                                 &down_inners[load_i]);
            if (load_timing) {
                ds4_gpu_stream_expert_timing_note_prepare_buffer(
                        ds4_gpu_now_ms() - buffer_t0);
            }
            if (!prepared) {
                return 0;
            }
        }
        if (!force_reuse && reserved_entries < UINT32_MAX) {
            reserved_entries++;
        }
        if (!gate_bufs[load_i] || !up_bufs[load_i] || !down_bufs[load_i]) {
            return 0;
        }

        uint8_t *gate_dst = (uint8_t *)[gate_bufs[load_i] contents] +
                             gate_inners[load_i];
        uint8_t *up_dst = (uint8_t *)[up_bufs[load_i] contents] +
                           up_inners[load_i];
        uint8_t *down_dst = (uint8_t *)[down_bufs[load_i] contents] +
                             down_inners[load_i];
        if (!gate_dst || !up_dst || !down_dst) return 0;
        if (gpu_copy_source &&
            (gate_abs_offsets[slot] > model_size ||
             gate_expert_bytes > model_size - gate_abs_offsets[slot] ||
             up_abs_offsets[slot] > model_size ||
             gate_expert_bytes > model_size - up_abs_offsets[slot] ||
             down_abs_offsets[slot] > model_size ||
             down_expert_bytes > model_size - down_abs_offsets[slot])) {
            fprintf(stderr,
                    "ds4: Metal streaming mapped expert source is outside the model mapping\n");
            return 0;
        }
        const double task_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
        tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = gate_abs_offsets[slot],
            .len = gate_expert_bytes,
            .dst = gate_dst,
        };
        tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = up_abs_offsets[slot],
            .len = gate_expert_bytes,
            .dst = up_dst,
        };
        tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
            .offset = down_abs_offsets[slot],
            .len = down_expert_bytes,
            .dst = down_dst,
        };
        if (load_timing) {
            ds4_gpu_stream_expert_timing_note_prepare_task(
                    1,
                    ds4_gpu_now_ms() - task_t0);
        }
    }

    if (load_timing) {
        const double now_ms = ds4_gpu_now_ms();
        load_prepare_ms = now_ms - load_t0;
        load_t0 = now_ms;
    }

    uint64_t read_bytes = 0;
    double read_ms = 0.0;
    int ok = 1;
    if (gpu_copy_source) {
        if (!g_batch_cb ||
            gate_expert_bytes > (uint64_t)NSUIntegerMax ||
            down_expert_bytes > (uint64_t)NSUIntegerMax) {
            return 0;
        }
        __strong id<MTLBuffer> gate_srcs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        __strong id<MTLBuffer> up_srcs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        __strong id<MTLBuffer> down_srcs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        NSUInteger gate_src_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        NSUInteger up_src_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        NSUInteger down_src_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
        for (uint32_t load_i = 0; load_i < n_loads; load_i++) {
            const uint32_t slot = load_slots[load_i];
            uint64_t gate_inner = 0;
            uint64_t up_inner = 0;
            uint64_t down_inner = 0;
            gate_srcs[load_i] = ds4_gpu_wrap_model_range(model_map,
                                                         model_size,
                                                         gate_abs_offsets[slot],
                                                         gate_expert_bytes,
                                                         &gate_inner);
            up_srcs[load_i] = ds4_gpu_wrap_model_range(model_map,
                                                       model_size,
                                                       up_abs_offsets[slot],
                                                       gate_expert_bytes,
                                                       &up_inner);
            down_srcs[load_i] = ds4_gpu_wrap_model_range(model_map,
                                                         model_size,
                                                         down_abs_offsets[slot],
                                                         down_expert_bytes,
                                                         &down_inner);
            if (!gate_srcs[load_i] || !up_srcs[load_i] || !down_srcs[load_i] ||
                gate_inner > (uint64_t)NSUIntegerMax ||
                up_inner > (uint64_t)NSUIntegerMax ||
                down_inner > (uint64_t)NSUIntegerMax) {
                return 0;
            }
            gate_src_inners[load_i] = (NSUInteger)gate_inner;
            up_src_inners[load_i] = (NSUInteger)up_inner;
            down_src_inners[load_i] = (NSUInteger)down_inner;
        }

        ds4_gpu_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = ds4_gpu_blit_encoder(g_batch_cb, "expert_cache_fill", n_loads * 3u);
        if (!blit) return 0;
        for (uint32_t load_i = 0; load_i < n_loads; load_i++) {
            [blit copyFromBuffer:gate_srcs[load_i]
                    sourceOffset:gate_src_inners[load_i]
                        toBuffer:gate_bufs[load_i]
               destinationOffset:gate_inners[load_i]
                            size:(NSUInteger)gate_expert_bytes];
            [blit copyFromBuffer:up_srcs[load_i]
                    sourceOffset:up_src_inners[load_i]
                        toBuffer:up_bufs[load_i]
               destinationOffset:up_inners[load_i]
                            size:(NSUInteger)gate_expert_bytes];
            [blit copyFromBuffer:down_srcs[load_i]
                    sourceOffset:down_src_inners[load_i]
                        toBuffer:down_bufs[load_i]
               destinationOffset:down_inners[load_i]
                            size:(NSUInteger)down_expert_bytes];
            const uint64_t bytes =
                gate_expert_bytes > (UINT64_MAX - down_expert_bytes) / 2u ?
                    UINT64_MAX : gate_expert_bytes * 2u + down_expert_bytes;
            read_bytes = read_bytes > UINT64_MAX - bytes ?
                UINT64_MAX : read_bytes + bytes;
        }
        [blit endEncoding];
        g_batch_has_work = YES;
    } else {
        ok = ds4_gpu_stream_expert_pread_tasks(tasks,
                                               n_tasks,
                                               &read_bytes,
                                               &read_ms);
    }
    if (!ok) return 0;
    if (load_timing) {
        load_t0 = ds4_gpu_now_ms();
    }
    if (!gpu_copy_source) {
        ds4_gpu_stream_expert_cache_note_pread(layer, read_bytes, read_ms);
    }

    if (gpu_copy_source &&
        getenv("DS4_METAL_STREAMING_PREFILL_CACHE_SEED_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal streaming expert GPU cache copy layer=%u "
                "experts=%u bytes=%.2f GiB\n",
                layer,
                n_loads,
                ds4_gpu_gib(read_bytes));
    } else if (!gpu_copy_source &&
               getenv("DS4_METAL_STREAMING_EXPERT_PREAD_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal streaming expert parallel pread layer=%u experts=%u tensors=%u "
                "threads=%u bytes=%.2f GiB wall=%.3f ms\n",
                layer,
                n_loads,
                n_tasks,
                ds4_gpu_stream_expert_pread_thread_count(n_tasks),
                ds4_gpu_gib(read_bytes),
                read_ms);
    }

    for (uint32_t load_i = 0; load_i < n_loads; load_i++) {
        const uint32_t slot = load_slots[load_i];
        const uint32_t expert = (uint32_t)selected_ids[slot];
        ds4_gpu_stream_expert_cache_entry *entry =
            ds4_gpu_stream_expert_cache_install_loaded(model_map,
                                                       model_size,
                                                       layer,
                                                       expert,
                                                       gate_abs_offsets[slot],
                                                       up_abs_offsets[slot],
                                                       down_abs_offsets[slot],
                                                       gate_expert_bytes,
                                                       down_expert_bytes,
                                                       gate_bufs[load_i],
                                                       up_bufs[load_i],
                                                       down_bufs[load_i],
                                                       gate_inners[load_i],
                                                       up_inners[load_i],
                                                       down_inners[load_i]);
        if (!entry) return 0;
        entries[slot] = entry;
    }

    for (uint32_t i = 0; i < n_selected; i++) {
        if ((missing_mask & (1u << i)) == 0 || entries[i]) continue;
        const uint32_t source = source_slots[i];
        if (source >= n_selected || !entries[source]) return 0;
        entries[i] = entries[source];
        entries[i]->use_count++;
    }
    for (uint32_t i = 0; i < n_selected; i++) {
        if ((missing_mask & (1u << i)) != 0 && !entries[i]) return 0;
    }
    if (load_timing && !gpu_copy_source) {
        load_install_ms = ds4_gpu_now_ms() - load_t0;
        ds4_gpu_stream_expert_timing_note_load_detail(load_prepare_ms,
                                                      read_ms,
                                                      load_install_ms);
    }
    return 1;
}

static int ds4_gpu_stream_expert_cache_load_selected_missing(
        const void    *model_map,
        uint64_t       model_size,
        uint32_t       layer,
        const int32_t *selected_ids,
        uint32_t       n_total_expert,
        uint32_t       n_selected,
        const uint64_t *gate_abs_offsets,
        const uint64_t *up_abs_offsets,
        const uint64_t *down_abs_offsets,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        uint32_t       missing_mask,
        ds4_gpu_stream_expert_cache_entry **entries) {
    return ds4_gpu_stream_expert_cache_load_selected_missing_with_source(
            model_map,
            model_size,
            layer,
            selected_ids,
            n_total_expert,
            n_selected,
            gate_abs_offsets,
            up_abs_offsets,
            down_abs_offsets,
            gate_expert_bytes,
            down_expert_bytes,
            missing_mask,
            0,
            entries);
}

static void ds4_gpu_stream_selected_prefetch_set(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected) {
    g_stream_selected_prefetch.active = 0;
    if (!table || !selected_ids ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED) {
        return;
    }
    g_stream_selected_prefetch.model_map = table->model_map;
    g_stream_selected_prefetch.model_size = table->model_size;
    g_stream_selected_prefetch.layer = table->layer;
    g_stream_selected_prefetch.n_total_expert = table->n_total_expert;
    g_stream_selected_prefetch.n_selected = n_selected;
    g_stream_selected_prefetch.gate_offset = table->gate_offset;
    g_stream_selected_prefetch.up_offset = table->up_offset;
    g_stream_selected_prefetch.down_offset = table->down_offset;
    g_stream_selected_prefetch.gate_expert_bytes = table->gate_expert_bytes;
    g_stream_selected_prefetch.down_expert_bytes = table->down_expert_bytes;
    for (uint32_t i = 0; i < n_selected; i++) {
        g_stream_selected_prefetch.selected_ids[i] = selected_ids[i];
    }
    g_stream_selected_prefetch.active = 1;
}

static int ds4_gpu_stream_selected_prefetch_take(
        const void *model_map,
        uint64_t    model_size,
        uint32_t    layer,
        uint32_t    n_total_expert,
        uint32_t    n_selected,
        uint64_t    gate_offset,
        uint64_t    up_offset,
        uint64_t    down_offset,
        uint64_t    gate_expert_bytes,
        uint64_t    down_expert_bytes,
        int32_t    *selected_ids_out) {
    if (!selected_ids_out || !g_stream_selected_prefetch.active) return 0;
    ds4_gpu_stream_selected_prefetch *p = &g_stream_selected_prefetch;
    if (p->model_map != model_map ||
        p->model_size != model_size ||
        p->layer != layer ||
        p->n_total_expert != n_total_expert ||
        p->n_selected != n_selected ||
        p->gate_offset != gate_offset ||
        p->up_offset != up_offset ||
        p->down_offset != down_offset ||
        p->gate_expert_bytes != gate_expert_bytes ||
        p->down_expert_bytes != down_expert_bytes) {
        return 0;
    }
    for (uint32_t i = 0; i < n_selected; i++) {
        selected_ids_out[i] = p->selected_ids[i];
    }
    p->active = 0;
    return 1;
}

int ds4_gpu_stream_expert_cache_begin_selected_load_tensor(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor              *selected,
        uint32_t                           n_selected) {
    g_stream_selected_prefetch.active = 0;
    if (!g_ssd_streaming_mode ||
        getenv("DS4_METAL_DISABLE_GLM_STREAMING_EXPERT_EARLY_LOAD") != NULL) {
        return 1;
    }
    if (!table || !selected ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED) {
        return 1;
    }

    const int timing = ds4_gpu_stream_expert_timing_summary_enabled();
    double t0 = timing ? ds4_gpu_now_ms() : 0.0;
    double selected_sync_ms = 0.0;
    double selected_copy_ms = 0.0;
    double selected_bind_ms = 0.0;
    const int had_batch = g_batch_cb != nil;
    if (had_batch) {
        if (ds4_gpu_end_commands() == 0) return 0;
        if (timing) {
            selected_sync_ms = ds4_gpu_now_ms() - t0;
            t0 = ds4_gpu_now_ms();
        }
    }

    int32_t selected_ids[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED; i++) {
        selected_ids[i] = -1;
    }
    int ok = ds4_gpu_tensor_read(selected,
                                 0,
                                 selected_ids,
                                 (uint64_t)n_selected * sizeof(selected_ids[0])) != 0;
    if (timing) {
        selected_copy_ms = ds4_gpu_now_ms() - t0;
        t0 = ds4_gpu_now_ms();
    }
    if (ok) {
        ok = ds4_gpu_stream_expert_cache_begin_selected_load(table,
                                                             selected_ids,
                                                             n_selected) != 0;
    }
    if (timing) {
        selected_bind_ms = ds4_gpu_now_ms() - t0;
        ds4_gpu_stream_expert_timing_note_selected(selected_sync_ms,
                                                   selected_copy_ms,
                                                   selected_bind_ms);
    }
    if (ok) {
        ds4_gpu_stream_selected_prefetch_set(table,
                                                 selected_ids,
                                                 n_selected);
    }
    if (had_batch && ds4_gpu_begin_commands() == 0) ok = 0;
    return ok;
}

static void ds4_gpu_stream_expert_cache_clear_layer(uint32_t layer) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) return;
    for (uint32_t expert = 0;
         expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT;
         expert++) {
        ds4_gpu_stream_expert_cache_clear_entry(layer, expert, 0);
    }
    g_stream_expert_cache_layer_count[layer] = 0;
}

typedef enum {
    DS4_STREAM_EXPERT_BATCH_ERROR,
    DS4_STREAM_EXPERT_BATCH_READY,
    DS4_STREAM_EXPERT_BATCH_DIRECT,
} ds4_gpu_stream_expert_batch_status;

static void ds4_gpu_stream_expert_cache_discard_load(
        id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> down, NSUInteger gate_inner) {
    uint32_t slot;
    if (gate == up && gate == down && ds4_gpu_stream_expert_slab_slot_for_buffer(gate, gate_inner, &slot)) {
        ds4_gpu_stream_expert_slab_unlock_slot(slot);
        ds4_gpu_stream_expert_slab_push_free_slot(slot);
    } else {
        ds4_gpu_stream_expert_unlock_explicit_buffer(gate);
        if (up != gate) ds4_gpu_stream_expert_unlock_explicit_buffer(up);
        if (down != gate && down != up) ds4_gpu_stream_expert_unlock_explicit_buffer(down);
    }
}

static ds4_gpu_stream_expert_batch_status ds4_gpu_stream_expert_cache_prepare_selected_batch(
        const void    *model_map,
        uint64_t       model_size,
        uint32_t       layer,
        const ds4_gpu_tensor *selected,
        uint32_t       n_tokens,
        uint32_t       n_total_expert,
        uint32_t       n_selected,
        uint64_t       gate_offset,
        uint64_t       up_offset,
        uint64_t       down_offset,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        bool           exact,
        id<MTLBuffer> *gate_addrs,
        id<MTLBuffer> *up_addrs,
        id<MTLBuffer> *down_addrs,
        ds4_gpu_stream_expert_cache_entry **resources,
        uint32_t      *n_resources,
        uint32_t      *unique_out,
        id<MTLBuffer> *overflow_gate,
        id<MTLBuffer> *overflow_up,
        id<MTLBuffer> *overflow_down) {
    if (overflow_gate) *overflow_gate = nil;
    if (overflow_up) *overflow_up = nil;
    if (overflow_down) *overflow_down = nil;
    if (!g_ssd_streaming_mode ||
        !model_map ||
        !selected ||
        !gate_addrs ||
        !up_addrs ||
        !down_addrs ||
        !resources ||
        !n_resources ||
        !unique_out ||
        !overflow_gate ||
        !overflow_up ||
        !overflow_down ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_tokens == 0 ||
        n_selected == 0 ||
        n_selected > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0) {
        return 0;
    }
    if (n_tokens > UINT32_MAX / n_selected) return 0;

    const uint64_t n_ids = (uint64_t)n_tokens * n_selected;
    if (n_ids > SIZE_MAX / sizeof(int32_t)) return 0;
    int32_t *ids = malloc((size_t)n_ids * sizeof(ids[0]));
    if (!ids) return 0;

    const bool profile =
        getenv("DS4_METAL_STREAMING_PREFILL_BATCH_SELECTED_ADDR_PROFILE") != NULL;
    const double t0 = profile ? ds4_gpu_now_ms() : 0.0;
    int ok = ds4_gpu_tensor_read(selected,
                                 0,
                                 ids,
                                 n_ids * sizeof(ids[0]));
    const double t_read = profile ? ds4_gpu_now_ms() : 0.0;

    bool seen[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT] = { false };
    uint32_t frequency[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT] = { 0 };
    int32_t unique_ids[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    uint32_t unique_count = 0;
    *n_resources = 0;
    *unique_out = 0;
    bool direct = false;
    const bool filter_owned = g_tp_split_world > 1;
    uint32_t own_first = 0, own_count = n_total_expert;
    if (filter_owned) ds4_gpu_tp_effective_ownership(n_total_expert, &own_first, &own_count);
    if (ok) {
        for (uint64_t i = 0; i < n_ids; i++) {
            const int32_t selected_id = ids[i];
            if ((exact && selected_id == -1) || (selected_id < 0 && g_tp_split_world > 1)) continue;
            if (selected_id < 0 || (uint32_t)selected_id >= n_total_expert) {
                fprintf(stderr,
                        "ds4: Metal streaming batch selected expert id %d is outside 0..%u at layer %u\n",
                        selected_id,
                        n_total_expert,
                        layer);
                ok = 0;
                break;
            }
            if (filter_owned && (uint32_t)selected_id - own_first >= own_count) continue;
            frequency[(uint32_t)selected_id]++;
            if (!seen[(uint32_t)selected_id]) {
                seen[(uint32_t)selected_id] = true;
                unique_ids[unique_count++] = selected_id;
            }
        }
    }
    free(ids);
    if (!ok) return DS4_STREAM_EXPERT_BATCH_ERROR;
    if (exact && unique_count > ds4_gpu_stream_expert_cache_configured_budget())
        return DS4_STREAM_EXPERT_BATCH_DIRECT;
    if (unique_count == 0)
        return ds4_gpu_stream_expert_cache_addr_buffers(layer, gate_addrs, up_addrs, down_addrs)
                   ? DS4_STREAM_EXPERT_BATCH_READY : DS4_STREAM_EXPERT_BATCH_ERROR;
    if (!ds4_gpu_stream_expert_cache_ensure_addr_buffers(layer)) return DS4_STREAM_EXPERT_BATCH_ERROR;
    ds4_gpu_stream_expert_cache_note_frequency_hotness(layer, frequency, n_total_expert);
    uint32_t view_served = 0;
    uint64_t overflow_gate_inner = 0;
    uint64_t overflow_up_inner = 0;
    uint64_t overflow_down_inner = 0;

    uint64_t unique_gate_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    uint64_t unique_up_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    uint64_t unique_down_offsets[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    ds4_gpu_stream_expert_cache_entry
        *unique_entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    uint32_t load_unique[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    __strong id<MTLBuffer>
        gate_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    __strong id<MTLBuffer>
        up_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    __strong id<MTLBuffer>
        down_bufs[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    NSUInteger gate_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    NSUInteger up_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    NSUInteger down_inners[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
    for (uint32_t i = 0; i < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; i++) {
        unique_gate_offsets[i] = 0;
        unique_up_offsets[i] = 0;
        unique_down_offsets[i] = 0;
        unique_entries[i] = NULL;
        load_unique[i] = 0;
        gate_bufs[i] = nil;
        up_bufs[i] = nil;
        down_bufs[i] = nil;
        gate_inners[i] = 0;
        up_inners[i] = 0;
        down_inners[i] = 0;
    }

    ds4_gpu_stream_expert_pread_task *tasks = NULL;
    uint32_t n_loads = 0;
    uint32_t n_installed = 0;
    uint32_t n_tasks = 0;
    double load_prepare_ms = 0.0;
    double load_install_ms = 0.0;
    double load_timing_t0 = ds4_gpu_stream_expert_timing_summary_enabled() ?
                            ds4_gpu_now_ms() : 0.0;
    const int load_timing = load_timing_t0 != 0.0;
    const bool allow_explicit_fallback = !exact || !ds4_gpu_stream_expert_slab_enabled();
    if (ok && unique_count != 0) {
        tasks = calloc((size_t)unique_count * 3u, sizeof(tasks[0]));
        if (!tasks) ok = 0;
    }
    if (ok) {
        for (uint32_t u = 0; u < unique_count; u++) {
            const uint32_t expert = (uint32_t)unique_ids[u];

            if ((uint64_t)expert > UINT64_MAX / gate_expert_bytes ||
                (uint64_t)expert > UINT64_MAX / down_expert_bytes) {
                fprintf(stderr, "ds4: Metal streaming batch selected expert offset overflow\n");
                ok = 0;
                break;
            }
            const uint64_t gate_rel = (uint64_t)expert * gate_expert_bytes;
            const uint64_t down_rel = (uint64_t)expert * down_expert_bytes;
            if (gate_rel > UINT64_MAX - gate_offset ||
                gate_rel > UINT64_MAX - up_offset ||
                down_rel > UINT64_MAX - down_offset) {
                fprintf(stderr, "ds4: Metal streaming batch selected expert offset overflow\n");
                ok = 0;
                break;
            }
            unique_gate_offsets[u] = gate_offset + gate_rel;
            unique_up_offsets[u] = up_offset + gate_rel;
            unique_down_offsets[u] = down_offset + down_rel;

            ds4_gpu_stream_expert_cache_entry *entry =
                ds4_gpu_stream_expert_cache_peek(model_map,
                                                 model_size,
                                                 layer,
                                                 expert,
                                                 n_total_expert,
                                                 n_selected,
                                                 unique_gate_offsets[u],
                                                 unique_up_offsets[u],
                                                 unique_down_offsets[u],
                                                 gate_expert_bytes,
                                                 down_expert_bytes);
            if (entry) {
                unique_entries[u] = entry;
                continue;
            }

            const uint32_t cache_budget = ds4_gpu_stream_expert_cache_configured_budget();
            const bool full = g_stream_expert_cache_entry_count + n_loads >= cache_budget;
            const double buffer_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
            int prepared = 0;
            if (cache_budget != 0 && full) {
                ds4_gpu_stream_expert_reusable_buffers reuse;
                prepared = ds4_gpu_stream_expert_cache_take_reusable(1, layer, unique_ids, unique_count,
                                                                     gate_expert_bytes, down_expert_bytes, &reuse);
                if (prepared) {
                    gate_bufs[n_loads] = reuse.gate_buffer;
                    up_bufs[n_loads] = reuse.up_buffer;
                    down_bufs[n_loads] = reuse.down_buffer;
                    gate_inners[n_loads] = reuse.gate_inner;
                    up_inners[n_loads] = reuse.up_inner;
                    down_inners[n_loads] = reuse.down_inner;
                }
            } else if (cache_budget != 0) {
                prepared = ds4_gpu_stream_expert_cache_prepare_load_buffers(layer, expert, layer, unique_ids,
                                                                            unique_count, gate_expert_bytes,
                                                                            down_expert_bytes, 0, allow_explicit_fallback,
                                                                            &gate_bufs[n_loads], &up_bufs[n_loads],
                                                                            &down_bufs[n_loads], &gate_inners[n_loads],
                                                                            &up_inners[n_loads], &down_inners[n_loads]);
            }
            if (load_timing) {
                ds4_gpu_stream_expert_timing_note_prepare_buffer(
                        ds4_gpu_now_ms() - buffer_t0);
            }
            if (!prepared) {
                if (!exact) continue;
                direct = true;
                break;
            }

            uint8_t *gate_dst = ds4_gpu_buffer_host_bytes(gate_bufs[n_loads]);
            uint8_t *up_dst = ds4_gpu_buffer_host_bytes(up_bufs[n_loads]);
            uint8_t *down_dst = ds4_gpu_buffer_host_bytes(down_bufs[n_loads]);
            if (!gate_dst || !up_dst || !down_dst) {
                ds4_gpu_stream_expert_cache_discard_load(gate_bufs[n_loads], up_bufs[n_loads], down_bufs[n_loads],
                                                         gate_inners[n_loads]);
                ok = 0;
                break;
            }

            load_unique[n_loads] = u;
            const double task_t0 = load_timing ? ds4_gpu_now_ms() : 0.0;
            tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
                .offset = unique_gate_offsets[u],
                .len = gate_expert_bytes,
                .dst = gate_dst + gate_inners[n_loads],
            };
            tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
                .offset = unique_up_offsets[u],
                .len = gate_expert_bytes,
                .dst = up_dst + up_inners[n_loads],
            };
            tasks[n_tasks++] = (ds4_gpu_stream_expert_pread_task) {
                .offset = unique_down_offsets[u],
                .len = down_expert_bytes,
                .dst = down_dst + down_inners[n_loads],
            };
            if (load_timing) {
                ds4_gpu_stream_expert_timing_note_prepare_task(
                        1,
                        ds4_gpu_now_ms() - task_t0);
            }
            n_loads++;
        }
    }
    if (ok && !direct && n_loads != 0) {
        if (load_timing_t0 != 0.0) {
            const double now_ms = ds4_gpu_now_ms();
            load_prepare_ms = now_ms - load_timing_t0;
            load_timing_t0 = now_ms;
        }
        uint64_t read_bytes = 0;
        double read_ms = 0.0;
        ok = ds4_gpu_stream_expert_pread_tasks(tasks,
                                               n_tasks,
                                               &read_bytes,
                                               &read_ms);
        if (ok) {
            ds4_gpu_stream_expert_cache_note_pread(layer, read_bytes, read_ms);
        }
        if (load_timing_t0 != 0.0) {
            load_timing_t0 = ds4_gpu_now_ms();
        }
        if (ok && getenv("DS4_METAL_STREAMING_EXPERT_PREAD_PROFILE") != NULL) {
            fprintf(stderr,
                    "ds4: Metal streaming batch expert parallel pread layer=%u experts=%u tensors=%u "
                    "threads=%u bytes=%.2f GiB wall=%.3f ms\n",
                    layer,
                    n_loads,
                    n_tasks,
                    ds4_gpu_stream_expert_pread_thread_count(n_tasks),
                    ds4_gpu_gib(read_bytes),
                    read_ms);
        }
        if (ok) {
            for (uint32_t load_i = 0; load_i < n_loads; load_i++) {
                if (g_stream_expert_cache_entry_count >= ds4_gpu_stream_expert_cache_configured_budget()) break;
                const uint32_t u = load_unique[load_i];
                const uint32_t expert = (uint32_t)unique_ids[u];
                ds4_gpu_stream_expert_cache_entry *entry =
                    ds4_gpu_stream_expert_cache_install_loaded(model_map,
                                                               model_size,
                                                               layer,
                                                               expert,
                                                               unique_gate_offsets[u],
                                                               unique_up_offsets[u],
                                                               unique_down_offsets[u],
                                                               gate_expert_bytes,
                                                               down_expert_bytes,
                                                               gate_bufs[load_i],
                                                               up_bufs[load_i],
                                                               down_bufs[load_i],
                                                               gate_inners[load_i],
                                                               up_inners[load_i],
                                                               down_inners[load_i]);
                if (!entry) {
                    ok = 0;
                    break;
                }
                unique_entries[u] = entry;
                n_installed++;
            }
        }
        if (load_timing_t0 != 0.0) {
            load_install_ms = ds4_gpu_now_ms() - load_timing_t0;
            ds4_gpu_stream_expert_timing_note_load_detail(load_prepare_ms,
                                                          read_ms,
                                                          load_install_ms);
        }
    }
    if (tasks) free(tasks);
    for (uint32_t i = n_installed; i < n_loads; i++) {
        ds4_gpu_stream_expert_cache_discard_load(gate_bufs[i], up_bufs[i], down_bufs[i], gate_inners[i]);
    }
    if (direct) return DS4_STREAM_EXPERT_BATCH_DIRECT;
    if (ok) {
        for (uint32_t u = 0; u < unique_count; u++) {
            ds4_gpu_stream_expert_cache_entry *entry = unique_entries[u];
            const uint32_t expert = (uint32_t)unique_ids[u];
            if (!entry) {
                if (exact) {
                    direct = true;
                    break;
                }
                const uint64_t gate_rel = unique_gate_offsets[u] - gate_offset;
                const uint64_t down_rel = unique_down_offsets[u] - down_offset;
                if (!*overflow_gate) {
                    const uint64_t gate_tensor_bytes =
                        (uint64_t)n_total_expert * gate_expert_bytes;
                    const uint64_t down_tensor_bytes =
                        (uint64_t)n_total_expert * down_expert_bytes;
                    uint64_t gate_view_inner = 0;
                    uint64_t up_view_inner = 0;
                    uint64_t down_view_inner = 0;
                    id<MTLBuffer> gv = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                gate_offset,
                                                                gate_tensor_bytes,
                                                                &gate_view_inner);
                    id<MTLBuffer> uv = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                up_offset,
                                                                gate_tensor_bytes,
                                                                &up_view_inner);
                    id<MTLBuffer> dv = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                down_offset,
                                                                down_tensor_bytes,
                                                                &down_view_inner);
                    if (!gv || !uv || !dv) {
                        fprintf(stderr,
                                "ds4: Metal streaming prefill batch selected addr "
                                "failed to map overflow expert views at layer %u\n",
                                layer);
                        ok = 0;
                        break;
                    }
                    *overflow_gate = gv;
                    *overflow_up = uv;
                    *overflow_down = dv;
                    overflow_gate_inner = gate_view_inner;
                    overflow_up_inner = up_view_inner;
                    overflow_down_inner = down_view_inner;
                }
                if (!ds4_gpu_stream_expert_cache_set_addr_slot_raw(
                            layer,
                            expert,
                            *overflow_gate,
                            (NSUInteger)(overflow_gate_inner + gate_rel),
                            *overflow_up,
                            (NSUInteger)(overflow_up_inner + gate_rel),
                            *overflow_down,
                            (NSUInteger)(overflow_down_inner + down_rel))) {
                    ok = 0;
                    break;
                }
                view_served++;
                continue;
            }
            if (!ds4_gpu_stream_expert_cache_set_addr_slot_raw(layer, expert, entry->gate_buffer, entry->gate_inner,
                                                               entry->up_buffer, entry->up_inner,
                                                               entry->down_buffer, entry->down_inner)) {
                ok = 0;
                break;
            }
            const uint32_t extra_uses =
                frequency[expert] > 0 ? frequency[expert] - 1u : 0;
            if (extra_uses != 0) {
                if (entry->use_count > UINT64_MAX - extra_uses) {
                    entry->use_count = UINT64_MAX;
                } else {
                    entry->use_count += extra_uses;
                }
                if (g_stream_expert_cache_hits > UINT64_MAX - extra_uses) {
                    g_stream_expert_cache_hits = UINT64_MAX;
                } else {
                    g_stream_expert_cache_hits += extra_uses;
                }
                if (g_stream_expert_cache_layer_hits[layer] >
                    UINT64_MAX - extra_uses) {
                    g_stream_expert_cache_layer_hits[layer] = UINT64_MAX;
                } else {
                    g_stream_expert_cache_layer_hits[layer] += extra_uses;
                }
            }
            resources[*n_resources] = entry;
            (*n_resources)++;
        }
    }
    if (direct) return DS4_STREAM_EXPERT_BATCH_DIRECT;

    if (!ok) {
        ds4_gpu_stream_expert_cache_clear_layer(layer);
        return 0;
    }
    if (unique_count == 0) {
        *n_resources = 0;
        *unique_out = 0;
        return 1;
    }
    if (*n_resources == 0 && view_served == 0) {
        ds4_gpu_stream_expert_cache_clear_layer(layer);
        return 0;
    }
    if (!ds4_gpu_stream_expert_cache_addr_buffers(layer,
                                                  gate_addrs,
                                                  up_addrs,
                                                  down_addrs)) {
        ds4_gpu_stream_expert_cache_clear_layer(layer);
        return 0;
    }
    *unique_out = *n_resources + view_served;
    if (view_served != 0 &&
        ds4_gpu_stream_expert_timing_summary_enabled()) {
        fprintf(stderr,
                "ds4: Metal streaming prefill batch selected addr layer=%u "
                "served %u/%u unique experts via mapped views (cache budget %u)\n",
                layer,
                view_served,
                unique_count,
                ds4_gpu_stream_expert_cache_configured_budget());
    }
    if (profile) {
        const double t_done = ds4_gpu_now_ms();
        uint64_t per_expert_bytes = UINT64_MAX;
        uint64_t logical_bytes = UINT64_MAX;
        if (gate_expert_bytes <= (UINT64_MAX - down_expert_bytes) / 2ull) {
            per_expert_bytes = gate_expert_bytes * 2ull + down_expert_bytes;
            if (per_expert_bytes == 0 ||
                *n_resources <= UINT64_MAX / per_expert_bytes) {
                logical_bytes = (uint64_t)(*n_resources) * per_expert_bytes;
            }
        }
        fprintf(stderr,
                "ds4: Metal streaming prefill batch selected addr layer=%u "
                "tokens=%u unique=%u read=%.3f ms wrap=%.3f ms bytes=%.2f GiB\n",
                layer,
                n_tokens,
                *n_resources,
                t_read - t0,
                t_done - t_read,
                ds4_gpu_gib(logical_bytes));
    }
    return DS4_STREAM_EXPERT_BATCH_READY;
}

int ds4_gpu_stream_expert_cache_seed_selected(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *selected_ids,
        uint32_t                           n_selected) {
    if (!g_ssd_streaming_mode) return 1;
    if (!table) return 0;
    const void *model_map = table->model_map;
    const uint64_t model_size = table->model_size;
    const uint32_t layer = table->layer;
    const uint32_t n_total_expert = table->n_total_expert;
    const uint64_t gate_offset = table->gate_offset;
    const uint64_t up_offset = table->up_offset;
    const uint64_t down_offset = table->down_offset;
    const uint64_t gate_expert_bytes = table->gate_expert_bytes;
    const uint64_t down_expert_bytes = table->down_expert_bytes;
    if (!model_map || !selected_ids ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_selected == 0 ||
        n_selected > 6 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  n_selected) == 0) {
        return 1;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;

    ds4_gpu_stream_expert_cache_note_selected_hotness(layer,
                                                      selected_ids,
                                                      n_selected);
    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected_ids[i] < 0) {
            if (g_tp_split_world > 1) continue;
            fprintf(stderr,
                    "ds4: Metal prefill expert-cache seed selected expert id %d is outside 0..%u\n",
                    selected_ids[i],
                    n_total_expert);
            return 0;
        }
        if ((uint32_t)selected_ids[i] >= n_total_expert) {
            fprintf(stderr,
                    "ds4: Metal prefill expert-cache seed selected expert id %d is outside 0..%u\n",
                    selected_ids[i],
                    n_total_expert);
            return 0;
        }
        if (!ds4_gpu_tp_owns_expert_host(selected_ids[i], n_total_expert)) continue;
        const uint64_t expert_id = (uint64_t)(uint32_t)selected_ids[i];
        if (expert_id > UINT64_MAX / gate_expert_bytes ||
            expert_id > UINT64_MAX / down_expert_bytes) {
            fprintf(stderr, "ds4: Metal prefill expert-cache seed offset overflow\n");
            return 0;
        }
        const uint64_t gate_rel = expert_id * gate_expert_bytes;
        const uint64_t down_rel = expert_id * down_expert_bytes;
        if (gate_rel > UINT64_MAX - gate_offset ||
            gate_rel > UINT64_MAX - up_offset ||
            down_rel > UINT64_MAX - down_offset) {
            fprintf(stderr, "ds4: Metal prefill expert-cache seed offset overflow\n");
            return 0;
        }

        if (!ds4_gpu_stream_expert_cache_get(model_map,
                                             model_size,
                                             layer,
                                             (uint32_t)selected_ids[i],
                                             n_total_expert,
                                             n_selected,
                                             gate_offset + gate_rel,
                                             up_offset + gate_rel,
                                             down_offset + down_rel,
                                             gate_expert_bytes,
                                             down_expert_bytes)) {
            return 0;
        }
    }
    ds4_gpu_stream_expert_cache_prune_layer(layer,
                                            n_total_expert,
                                            n_selected,
                                            selected_ids,
                                            n_selected);
    ds4_gpu_stream_expert_cache_prune_global(layer,
                                             selected_ids,
                                             n_selected);
    return 1;
}

static int ds4_gpu_stream_expert_cache_seed_experts_impl(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts,
        int                                gpu_copy_source) {
    if (!g_ssd_streaming_mode) return 1;
    if (!table) return 0;
    const void *model_map = table->model_map;
    const uint64_t model_size = table->model_size;
    const uint32_t layer = table->layer;
    const uint32_t n_total_expert = table->n_total_expert;
    const uint64_t gate_offset = table->gate_offset;
    const uint64_t up_offset = table->up_offset;
    const uint64_t down_offset = table->down_offset;
    const uint64_t gate_expert_bytes = table->gate_expert_bytes;
    const uint64_t down_expert_bytes = table->down_expert_bytes;
    if (!model_map || !expert_ids ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_experts == 0 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        !ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                      down_expert_bytes) ||
        ds4_gpu_stream_expert_cache_effective_cap(layer,
                                                  n_total_expert,
                                                  1) == 0) {
        return 1;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;

    ds4_gpu_stream_expert_cache_maybe_decay_route_hotness();
    ds4_gpu_stream_expert_seed_protect_set(layer, expert_ids, n_experts);
    uint32_t remaining = n_experts;
    while (remaining != 0) {
        const uint32_t batch =
            remaining > 6u ? 6u : remaining;
        remaining -= batch;

        int32_t selected_ids[6] = { -1, -1, -1, -1, -1, -1 };
        uint64_t gate_abs_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        uint64_t up_abs_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        uint64_t down_abs_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        ds4_gpu_stream_expert_cache_entry *entries[6] = {
            NULL, NULL, NULL, NULL, NULL, NULL
        };
        uint32_t missing_mask = 0;

        for (uint32_t i = 0; i < batch; i++) {
            const int32_t expert = expert_ids[remaining + i];
            const uint32_t priority =
                expert_priorities ? expert_priorities[remaining + i] : 0;
            if (expert < 0 || (uint32_t)expert >= n_total_expert) {
                fprintf(stderr,
                        "ds4: Metal streaming hotlist seed expert id %d is outside 0..%u\n",
                        expert,
                        n_total_expert);
                { ds4_gpu_stream_expert_seed_protect_clear(); return 0; }
            }
            if (!ds4_gpu_tp_owns_expert_host(expert, n_total_expert)) continue;
            const uint64_t expert_id = (uint64_t)(uint32_t)expert;
            if (expert_id > UINT64_MAX / gate_expert_bytes ||
                expert_id > UINT64_MAX / down_expert_bytes) {
                fprintf(stderr, "ds4: Metal streaming hotlist seed offset overflow\n");
                { ds4_gpu_stream_expert_seed_protect_clear(); return 0; }
            }
            const uint64_t gate_rel = expert_id * gate_expert_bytes;
            const uint64_t down_rel = expert_id * down_expert_bytes;
            if (gate_rel > UINT64_MAX - gate_offset ||
                gate_rel > UINT64_MAX - up_offset ||
                down_rel > UINT64_MAX - down_offset) {
                fprintf(stderr, "ds4: Metal streaming hotlist seed offset overflow\n");
                { ds4_gpu_stream_expert_seed_protect_clear(); return 0; }
            }

            ds4_gpu_stream_expert_cache_note_route_hotness(
                    layer,
                    (uint32_t)expert,
                    priority != 0 ? priority : 1u);
            selected_ids[i] = expert;
            gate_abs_offsets[i] = gate_offset + gate_rel;
            up_abs_offsets[i] = up_offset + gate_rel;
            down_abs_offsets[i] = down_offset + down_rel;
            entries[i] = ds4_gpu_stream_expert_cache_peek(model_map,
                                                          model_size,
                                                          layer,
                                                          (uint32_t)expert,
                                                          n_total_expert,
                                                          batch,
                                                          gate_abs_offsets[i],
                                                          up_abs_offsets[i],
                                                          down_abs_offsets[i],
                                                          gate_expert_bytes,
                                                          down_expert_bytes);
            if (!entries[i]) missing_mask |= 1u << i;
            if (entries[i] && priority != 0 &&
                entries[i]->use_count < (uint64_t)priority) {
                entries[i]->use_count = (uint64_t)priority;
            }
        }

        if (missing_mask != 0 &&
            !ds4_gpu_stream_expert_cache_load_selected_missing_with_source(
                    model_map,
                    model_size,
                    layer,
                    selected_ids,
                    n_total_expert,
                    batch,
                    gate_abs_offsets,
                    up_abs_offsets,
                    down_abs_offsets,
                    gate_expert_bytes,
                    down_expert_bytes,
                    missing_mask,
                    gpu_copy_source,
                    entries)) {
            { ds4_gpu_stream_expert_seed_protect_clear(); return 0; }
        }
        if (expert_priorities) {
            for (uint32_t i = 0; i < batch; i++) {
                const uint32_t priority = expert_priorities[remaining + i];
                if (entries[i] && priority != 0 &&
                    entries[i]->use_count < (uint64_t)priority) {
                    entries[i]->use_count = (uint64_t)priority;
                }
            }
        }
    }

    const uint32_t protect_n = n_experts;
    ds4_gpu_stream_expert_cache_prune_layer(layer,
                                            n_total_expert,
                                            1,
                                            expert_ids,
                                            protect_n);
    ds4_gpu_stream_expert_cache_prune_global(layer,
                                             expert_ids,
                                             protect_n);
    ds4_gpu_stream_expert_seed_protect_clear();
    return 1;
}

int ds4_gpu_stream_expert_cache_seed_experts(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts) {
    @autoreleasepool {
        return ds4_gpu_stream_expert_cache_seed_experts_impl(table,
                                                             expert_ids,
                                                             expert_priorities,
                                                             n_experts,
                                                             0);
    }
}

int ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(
        const ds4_gpu_stream_expert_table *table,
        const int32_t                     *expert_ids,
        const uint32_t                    *expert_priorities,
        uint32_t                           n_experts) {
    @autoreleasepool {
        return ds4_gpu_stream_expert_cache_seed_experts_impl(table,
                                                             expert_ids,
                                                             expert_priorities,
                                                             n_experts,
                                                             1);
    }
}
static uint32_t ds4_gpu_q4_expert_table_group_size(uint32_t n_total_expert) {
    const char *env = getenv("DS4_METAL_Q4_EXPERT_TABLE_GROUP_SIZE");
    if (!env || !env[0]) return 1;
    char *end = NULL;
    unsigned long v = strtoul(env, &end, 10);
    if (end == env || *end != '\0' || v < 2 || v > n_total_expert) {
        return 1;
    }
    return (uint32_t)v;
}

static bool ds4_gpu_q4_table_queue_residency_available(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        return g_queue && [g_queue respondsToSelector:@selector(addResidencySet:)];
    }
#endif
    return false;
}

int ds4_gpu_pro_q4_expert_table_auto_available(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    return !g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_PRO_Q4_EXPERT_TABLE_AUTO") != NULL &&
           getenv("DS4_METAL_DISABLE_PRO_Q4_EXPERT_TABLE_AUTO") == NULL &&
           getenv("DS4_METAL_DISABLE_Q4_EXPERT_TABLE") == NULL &&
           ds4_gpu_q4_table_queue_residency_available();
}

static id ds4_gpu_q4_expert_table_residency_set(NSMutableArray<id<MTLBuffer>> *buffers) {
    if (!buffers || [buffers count] == 0 ||
        getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") == NULL ||
        getenv("DS4_METAL_Q4_TABLE_PER_TENSOR_RESIDENCY_SET") == NULL) {
        return nil;
    }
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ds4_q4_expert_table";
        desc.initialCapacity = [buffers count];
        NSError *error = nil;
        id residency_set = [g_device newResidencySetWithDescriptor:desc error:&error];
        if (!residency_set) {
            fprintf(stderr, "ds4: Metal Q4 expert table residency set creation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return nil;
        }
        for (id<MTLBuffer> buffer in buffers) {
            [residency_set addAllocation:buffer];
        }
        [residency_set commit];
        [residency_set requestResidency];
        return residency_set;
    }
#endif
    return nil;
}

static DS4MetalQ4ExpertTable *ds4_gpu_q4_expert_table(
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                tensor_offset,
        uint64_t                expert_bytes,
        uint32_t                n_total_expert,
        id<MTLArgumentEncoder>  encoder);

static DS4MetalQ4ExpertTable *ds4_gpu_q4_expert_address_table(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    tensor_offset,
        uint64_t    expert_bytes,
        uint32_t    n_total_expert);

static DS4MetalQ4ExpertTable *ds4_gpu_q4_expert_table(
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                tensor_offset,
        uint64_t                expert_bytes,
        uint32_t                n_total_expert,
        id<MTLArgumentEncoder>  encoder) {
    if (g_ssd_streaming_mode || !model_map || !g_device || !g_q4_expert_table_cache || !encoder ||
        model_size == 0 || expert_bytes == 0 ||
        n_total_expert == 0 || n_total_expert > 384) {
        return nil;
    }
    if ((uint64_t)n_total_expert > UINT64_MAX / expert_bytes) {
        fprintf(stderr, "ds4: Metal Q4 expert table byte size overflow\n");
        return nil;
    }
    const uint64_t tensor_bytes = (uint64_t)n_total_expert * expert_bytes;
    if (tensor_offset > model_size || tensor_bytes > model_size - tensor_offset) {
        fprintf(stderr, "ds4: Metal Q4 expert table is outside the mapped model\n");
        return nil;
    }

    const uint32_t table_group_size =
        ds4_gpu_q4_expert_table_group_size(n_total_expert);
    NSString *key = [NSString stringWithFormat:@"%p:%llu:%llu:%llu:%u:%llu:%u",
                     model_map,
                     (unsigned long long)model_size,
                     (unsigned long long)tensor_offset,
                     (unsigned long long)expert_bytes,
                     n_total_expert,
                     (unsigned long long)[encoder encodedLength],
                     table_group_size];
    DS4MetalQ4ExpertTable *cached = [g_q4_expert_table_cache objectForKey:key];
    if (cached) return cached;

    id<MTLBuffer> arg_buffer =
        [g_device newBufferWithLength:[encoder encodedLength]
                               options:MTLResourceStorageModeShared];
    if (!arg_buffer) {
        fprintf(stderr, "ds4: Metal Q4 expert table argument buffer allocation failed\n");
        return nil;
    }
    arg_buffer.label = @"ds4_q4_expert_table";
    [encoder setArgumentBuffer:arg_buffer offset:0];

    NSMutableArray<id<MTLBuffer>> *expert_buffers =
        [NSMutableArray arrayWithCapacity:table_group_size > 1 ?
            (n_total_expert + table_group_size - 1u) / table_group_size :
            n_total_expert];
    if (!expert_buffers) return nil;

    if (table_group_size > 1) {
        for (uint32_t first = 0; first < n_total_expert; first += table_group_size) {
            const uint32_t remaining = n_total_expert - first;
            const uint32_t group_n =
                remaining < table_group_size ? remaining : table_group_size;
            if ((uint64_t)first > UINT64_MAX / expert_bytes ||
                (uint64_t)group_n > UINT64_MAX / expert_bytes) {
                fprintf(stderr, "ds4: Metal Q4 expert table group byte overflow\n");
                return nil;
            }
            const uint64_t rel = (uint64_t)first * expert_bytes;
            const uint64_t group_bytes = (uint64_t)group_n * expert_bytes;
            if (rel > UINT64_MAX - tensor_offset) {
                fprintf(stderr, "ds4: Metal Q4 expert table group offset overflow\n");
                return nil;
            }
            uint64_t inner = 0;
            id<MTLBuffer> group_buf =
                ds4_gpu_wrap_model_range(model_map,
                                         model_size,
                                         tensor_offset + rel,
                                         group_bytes,
                                         &inner);
            if (!group_buf) return nil;
            for (uint32_t j = 0; j < group_n; j++) {
                const uint64_t expert_inner = inner + (uint64_t)j * expert_bytes;
                [encoder setBuffer:group_buf offset:(NSUInteger)expert_inner atIndex:first + j];
            }
            [expert_buffers addObject:group_buf];
        }
    } else {
        for (uint32_t i = 0; i < n_total_expert; i++) {
            const uint64_t rel = (uint64_t)i * expert_bytes;
            if (rel > UINT64_MAX - tensor_offset) {
                fprintf(stderr, "ds4: Metal Q4 expert table offset overflow\n");
                return nil;
            }
            uint64_t inner = 0;
            id<MTLBuffer> expert_buf =
                ds4_gpu_wrap_model_exact_range_owned(model_map,
                                                     model_size,
                                                     tensor_offset + rel,
                                                     expert_bytes,
                                                     &inner);
            if (!expert_buf) return nil;
            [encoder setBuffer:expert_buf offset:(NSUInteger)inner atIndex:i];
            [expert_buffers addObject:expert_buf];
        }
    }

    if (getenv("DS4_METAL_Q4_EXPERT_TABLE_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal Q4 expert table: experts=%u group=%u buffers=%lu expert_bytes=%.2f MiB\n",
                n_total_expert,
                table_group_size,
                (unsigned long)[expert_buffers count],
                ds4_gpu_mib(expert_bytes));
    }

    DS4MetalQ4ExpertTable *table = [DS4MetalQ4ExpertTable new];
    table.argumentBuffer = arg_buffer;
    table.expertBuffers = expert_buffers;
    table.residencySet = ds4_gpu_q4_expert_table_residency_set(expert_buffers);
    table.nExpert = n_total_expert;
    table.expertBytes = expert_bytes;
    [g_q4_expert_table_cache setObject:table forKey:key];
    return table;
}

static DS4MetalQ4ExpertTable *ds4_gpu_q4_expert_address_table(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    tensor_offset,
        uint64_t    expert_bytes,
        uint32_t    n_total_expert) {
    if (g_ssd_streaming_mode || !model_map || !g_device || !g_q4_expert_table_cache ||
        model_size == 0 || expert_bytes == 0 ||
        n_total_expert == 0 || n_total_expert > 384) {
        return nil;
    }
    if ((uint64_t)n_total_expert > UINT64_MAX / expert_bytes) {
        fprintf(stderr, "ds4: Metal Q4 expert address table byte size overflow\n");
        return nil;
    }
    const uint64_t tensor_bytes = (uint64_t)n_total_expert * expert_bytes;
    if (tensor_offset > model_size || tensor_bytes > model_size - tensor_offset) {
        fprintf(stderr, "ds4: Metal Q4 expert address table is outside the mapped model\n");
        return nil;
    }

    const uint32_t table_group_size =
        ds4_gpu_q4_expert_table_group_size(n_total_expert);
    NSString *key = [NSString stringWithFormat:@"addr:%p:%llu:%llu:%llu:%u:%u",
                     model_map,
                     (unsigned long long)model_size,
                     (unsigned long long)tensor_offset,
                     (unsigned long long)expert_bytes,
                     n_total_expert,
                     table_group_size];
    DS4MetalQ4ExpertTable *cached = [g_q4_expert_table_cache objectForKey:key];
    if (cached) return cached;

    id<MTLBuffer> address_buffer =
        [g_device newBufferWithLength:(NSUInteger)n_total_expert * sizeof(uint64_t)
                               options:MTLResourceStorageModeShared];
    if (!address_buffer) {
        fprintf(stderr, "ds4: Metal Q4 expert address table allocation failed\n");
        return nil;
    }
    address_buffer.label = @"ds4_q4_expert_address_table";
    uint64_t *addresses = (uint64_t *)[address_buffer contents];
    if (!addresses) return nil;

    NSMutableArray<id<MTLBuffer>> *expert_buffers =
        [NSMutableArray arrayWithCapacity:table_group_size > 1 ?
            (n_total_expert + table_group_size - 1u) / table_group_size :
            n_total_expert];
    if (!expert_buffers) return nil;

#if TARGET_OS_OSX
    if (@available(macOS 13.0, *)) {
        for (uint32_t first = 0; first < n_total_expert; first += table_group_size) {
            const uint32_t remaining = n_total_expert - first;
            const uint32_t group_n =
                remaining < table_group_size ? remaining : table_group_size;
            if ((uint64_t)first > UINT64_MAX / expert_bytes ||
                (uint64_t)group_n > UINT64_MAX / expert_bytes) {
                fprintf(stderr, "ds4: Metal Q4 expert address table group byte overflow\n");
                return nil;
            }
            const uint64_t rel = (uint64_t)first * expert_bytes;
            const uint64_t group_bytes = (uint64_t)group_n * expert_bytes;
            if (rel > UINT64_MAX - tensor_offset) {
                fprintf(stderr, "ds4: Metal Q4 expert address table group offset overflow\n");
                return nil;
            }
            uint64_t inner = 0;
            id<MTLBuffer> group_buf = nil;
            if (table_group_size > 1) {
                group_buf = ds4_gpu_wrap_model_range(model_map,
                                                     model_size,
                                                     tensor_offset + rel,
                                                     group_bytes,
                                                     &inner);
            } else {
                group_buf = ds4_gpu_wrap_model_exact_range_owned(model_map,
                                                                 model_size,
                                                                 tensor_offset + rel,
                                                                 expert_bytes,
                                                                 &inner);
            }
            if (!group_buf) return nil;
            const uint64_t base_address = (uint64_t)[group_buf gpuAddress] + inner;
            for (uint32_t j = 0; j < group_n; j++) {
                addresses[first + j] = base_address + (uint64_t)j * expert_bytes;
            }
            [expert_buffers addObject:group_buf];
        }
    } else
#endif
    {
        fprintf(stderr, "ds4: Metal GPU addresses require macOS 13 or newer\n");
        return nil;
    }

    if (getenv("DS4_METAL_Q4_EXPERT_TABLE_PROFILE") != NULL) {
        fprintf(stderr,
                "ds4: Metal Q4 expert address table: experts=%u group=%u buffers=%lu expert_bytes=%.2f MiB\n",
                n_total_expert,
                table_group_size,
                (unsigned long)[expert_buffers count],
                ds4_gpu_mib(expert_bytes));
    }

    DS4MetalQ4ExpertTable *table = [DS4MetalQ4ExpertTable new];
    table.addressBuffer = address_buffer;
    table.expertBuffers = expert_buffers;
    table.nExpert = n_total_expert;
    table.expertBytes = expert_bytes;
    [g_q4_expert_table_cache setObject:table forKey:key];
    return table;
}


int ds4_gpu_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t                n_vocab) {
    if (!out_idx || !logits || n_vocab == 0) return 0;
    if (ds4_gpu_tensor_bytes(out_idx) < sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(logits) < (uint64_t)n_vocab * sizeof(float)) {
        fprintf(stderr, "ds4: Metal graph argmax received undersized buffers\n");
        return 0;
    }

    return ds4_gpu_indexer_topk_tensor(out_idx, logits, n_vocab, 1, 1);
}

#include "core/ds4_core_dispatch.m"

#include "core/ds4_core_matmul.m"

#include "core/ds4_core_tune.m"

static int ds4_gpu_matmul_q8_0_legacy_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        uint64_t                row_stride,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        bool                    prefer_decode_mpp,
        bool                    prefill_default);

static int ds4_gpu_matmul_q8_0_tensor_impl(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok, bool prefill_default);

int ds4_gpu_matmul_quant_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_quant_tensor(out,
                                       model_map,
                                       model_size,
                                       weight_offset,
                                       weight_type,
                                       in_dim,
                                       out_dim,
                                       x,
                                       n_tok);
}

int ds4_gpu_matmul_q8_0_f16_out_tensor(
        ds4_gpu_tensor       *out_h,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    (void)out_h; (void)model_map; (void)model_size; (void)weight_offset;
    (void)in_dim; (void)out_dim; (void)x; (void)n_tok;
    return 0;
}

uint64_t ds4_gpu_matmul_f32_rows_core_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t rows = n_tok - (n_tok % 32u);
    if (rows < 32u || (in_dim % 32u) != 0 || (out_dim % 64u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < rows * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < rows * out_dim * sizeof(float)) return 0;
        const uint64_t row_bytes = in_dim * sizeof(float);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset,
                                                      weight_bytes, &inner_offset);
        if (!wbuf) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_core_mm_encode(cb, DS4_CORE_MM_F32,
                                ds4_gpu_make_mm_args(in_dim, out_dim, rows, row_bytes), 1u,
                                wbuf, (NSUInteger)inner_offset,
                                xbuf, ds4_gpu_tensor_offset(x),
                                outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            (void)ds4_gpu_finish_command_buffer(cb, owned, "F32 tensor matmul, nothing encoded");
            return 0;
        }
        if (!ds4_gpu_finish_command_buffer(cb, owned, "F32 tensor matmul")) return 0;
        return rows;
    }
}

uint64_t ds4_gpu_matmul_core_rows(uint64_t n_tok) {
    return (n_tok % 32u) == 0u || n_tok >= 192u ? n_tok - (n_tok % 32u) : 0u;
}

uint64_t ds4_gpu_matmul_half_rows(uint64_t n_tok) {
    return ds4_gpu_mpp_available() ? ds4_gpu_matmul_core_rows(n_tok) : 0u;
}




int ds4_gpu_hc_project_rows_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_HC_PROJECT_ROWS"); on = !(e && strcmp(e, "0") == 0); }
    return on;
}






static struct {
    int pending;
    id<MTLBuffer> kv, kv_out, kv_w, q, q_out, q_w, raw;
    NSUInteger kv_off, kv_out_off, kv_w_off, q_off, q_out_off, q_w_off, raw_off;
    ds4_gpu_qkv_rms_norm_args nargs;
    ds4_gpu_rope_affine_pair_args rope;
    ds4_gpu_core_kv_fp8_store_args store;
    NSUInteger norm_threads;
} g_kv_task;

static int g_qkv_norm_defer_kv;

void ds4_gpu_core_qkv_norm_defer_kv_next(void) {
    g_qkv_norm_defer_kv = 1;
}

int ds4_gpu_kv_norm_task_pending(void) {
    return g_kv_task.pending;
}

void ds4_gpu_kv_norm_task_end_concurrent(void) {
    if (!g_batch_encoder_concurrent) return;
    ds4_gpu_close_batch_encoder();
    g_batch_encoder_concurrent = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_enc_proxy) g_m4_enc_proxy->in_conc_group = NO;
    }
#endif
}

int ds4_gpu_concurrent_group_begin(void) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (!g_m4_active || !g_m4_enc_proxy || g_batch_encoder_concurrent || g_verify_conc ||
            g_tape_rec || (g_timeline_enabled && g_timeline_batch)) {
            return 0;
        }
        static int disabled = -1;
        if (disabled < 0) disabled = getenv("DS4_METAL_DISABLE_CONC_GROUPS") != NULL ? 1 : 0;
        if (disabled) return 0;
        g_batch_encoder_concurrent = YES;
        g_m4_enc_proxy->in_conc_group = NO;
        return 1;
    }
#endif
    return 0;
}

void ds4_gpu_concurrent_group_end(int token) {
    if (!token) return;
    g_batch_encoder_concurrent = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_enc_proxy) g_m4_enc_proxy->in_conc_group = NO;
    }
#endif
}

#include "core/ds4_core_norm.m"

#include "core/ds4_core_rope.m"

int ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *q_half,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_tok,
        uint32_t              n_head,
        uint32_t              head_dim,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              n_ctx_orig,
        bool                  inverse,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        float                 eps) {
    (void)out; (void)q_half; (void)model_map; (void)model_size;
    (void)weight_offset; (void)in_dim; (void)out_dim; (void)x;
    (void)n_tok; (void)n_head; (void)head_dim; (void)n_rot; (void)pos0;
    (void)n_ctx_orig; (void)inverse; (void)freq_base; (void)freq_scale;
    (void)ext_factor; (void)attn_factor; (void)beta_fast; (void)beta_slow;
    (void)eps;
    return 0;
}


static int ds4_gpu_encode_set_rows_f32_i32(
        id<MTLCommandBuffer> cb,
        ds4_gpu_tensor    *dst,
        id<MTLBuffer>        srcbuf,
        NSUInteger           src_off,
        const int32_t       *rows,
        uint32_t             n_rows,
        uint32_t             dst_rows,
        uint32_t             width);

static int ds4_gpu_encode_cpy_ape_tile_rows(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        ape,
        NSUInteger           ape_off,
        uint32_t             ape_type,
        id<MTLBuffer>        dst,
        uint32_t             width,
        uint32_t             ratio,
        uint32_t             pos0,
        uint32_t             n_tokens);

static int ds4_gpu_encode_softmax_f32_contiguous(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             width,
        uint32_t             rows,
        uint32_t             planes);

static int ds4_gpu_encode_concat_f32_dim1(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src0,
        NSUInteger           src0_offset,
        uint32_t             src0_rows,
        uint64_t             src0_row_stride,
        id<MTLBuffer>        src1,
        NSUInteger           src1_offset,
        uint32_t             src1_rows,
        uint64_t             src1_row_stride,
        id<MTLBuffer>        dst,
        NSUInteger           dst_offset,
        uint32_t             cols,
        uint64_t             dst_row_stride);

static int ds4_gpu_matmul_q8_0_kslice_rows_impl(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t full_in_dim, uint64_t out_dim,
        uint64_t k_off, uint64_t k_cnt, const ds4_gpu_tensor *x,
        uint64_t n_rows, uint64_t x_stride, uint64_t x_off);

static int ds4_gpu_attention_output_q8_batch_impl(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens,
        bool                    round_low_bf16,
        uint64_t                full_low_dim,
        uint64_t                low_offset);


int ds4_gpu_attention_output_q8_batch_f16_tensor(
        ds4_gpu_tensor       *out_h,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens) {
    (void)out_h; (void)low; (void)model_map; (void)model_size;
    (void)out_a_offset; (void)out_b_offset; (void)group_dim; (void)rank;
    (void)n_groups; (void)out_dim; (void)heads; (void)n_tokens;
    return 0;
}

static int ds4_gpu_matmul_q8_0_kslice_rows_impl(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              out_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        const ds4_gpu_tensor *x,
        uint64_t              n_rows,
        uint64_t              x_stride,
        uint64_t              x_off) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_mpp_available() ||
        !out || !x || !model_map ||
        (full_in_dim % 64u) != 0 || (out_dim % 64u) != 0 ||
        (k_off % 32u) != 0 || (k_cnt % 64u) != 0 ||
        k_cnt == 0 || k_off > full_in_dim || k_cnt > full_in_dim - k_off ||
        x_stride > UINT32_MAX || x_off > x_stride || k_cnt > x_stride - x_off ||
        (n_rows % 32u) != 0 || n_rows == 0 ||
        full_in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        n_rows > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t row_bytes = (full_in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        const uint64_t x_bytes = n_rows * x_stride * sizeof(float);
        const uint64_t out_bytes = n_rows * out_dim * sizeof(float);
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                      model_size,
                                                      weight_offset,
                                                      weight_bytes,
                                                      &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_mul_mm_args args =
            ds4_gpu_make_mm_args(k_cnt, out_dim, n_rows, row_bytes);
        args.nb01 = row_bytes;
        args.nb02 = row_bytes * out_dim;
        args.nb03 = row_bytes * out_dim;
        args.nb11 = x_stride * sizeof(float);
        args.nb12 = n_rows * x_stride * sizeof(float);
        args.nb13 = args.nb12;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (!ds4_core_mm_encode(cb, DS4_CORE_MM_Q8_0, args, 1u,
                                wbuf, (NSUInteger)(inner_offset + (k_off / 32u) * 34u),
                                xbuf, (NSUInteger)(ds4_gpu_tensor_offset(x) + x_off * sizeof(float)),
                                outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            return 0;
        }
        return ds4_gpu_finish_command_buffer(cb,
                                             owned,
                                             "Q8_0 NAX kslice rows matmul");
    }
}

int ds4_gpu_matmul_q8_0_kslice_rows_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t full_in_dim, uint64_t out_dim,
        uint64_t k_off, uint64_t k_cnt, const ds4_gpu_tensor *x,
        uint64_t n_rows) {
    return ds4_gpu_matmul_q8_0_kslice_rows_impl(out, model_map, model_size,
        weight_offset, full_in_dim, out_dim, k_off, k_cnt, x, n_rows,
        full_in_dim, k_off);
}

static bool ds4_gpu_kslice_tok_enabled(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("DS4_METAL_DISABLE_KSLICE_TOK") == NULL;
    return cached != 0;
}

int ds4_gpu_matmul_q8_0_kslice_rows_compact_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t full_in_dim, uint64_t out_dim,
        uint64_t k_off, uint64_t k_cnt, const ds4_gpu_tensor *x,
        uint64_t n_rows) {
    const bool matrix = ds4_gpu_mpp_available() &&
                        (full_in_dim % 64u) == 0 && (out_dim % 64u) == 0 &&
                        (k_cnt % 64u) == 0 && (k_off % 32u) == 0;
    const uint64_t matrix_rows = matrix ? n_rows / 32u * 32u : 0;
    if (matrix_rows &&
        !ds4_gpu_matmul_q8_0_kslice_rows_impl(out, model_map, model_size,
            weight_offset, full_in_dim, out_dim, k_off, k_cnt, x, matrix_rows,
            k_cnt, 0)) {
        return 0;
    }
    const uint64_t tail = n_rows - matrix_rows;
    if (tail >= 2u && tail <= 8u && ds4_gpu_kslice_tok_enabled()) {
        ds4_gpu_tensor *rows = ds4_gpu_tensor_view(out,
            matrix_rows * out_dim * sizeof(float), tail * out_dim * sizeof(float));
        const int ok = rows && ds4_gpu_matmul_q8_0_kslice_tok_tensor(rows, model_map,
            model_size, weight_offset, full_in_dim, k_off, k_cnt, out_dim,
            x, matrix_rows * k_cnt, k_cnt, tail);
        ds4_gpu_tensor_free(rows);
        return ok;
    }
    for (uint64_t t = matrix_rows; t < n_rows; t++) {
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(out,
            t * out_dim * sizeof(float), out_dim * sizeof(float));
        const int ok = row && ds4_gpu_matmul_q8_0_kslice_tensor(row, model_map,
            model_size, weight_offset, full_in_dim, k_off, k_cnt, out_dim,
            x, t * k_cnt);
        ds4_gpu_tensor_free(row);
        if (!ok) return 0;
    }
    return 1;
}

int ds4_gpu_matmul_q4_K_kslice_rows_supported(uint64_t k_cnt) {
    return k_cnt != 0 && (k_cnt % 256u) == 0 && k_cnt <= UINT32_MAX &&
           getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL;
}


static NSUInteger ds4_gpu_align_up_ns(NSUInteger value, NSUInteger align) {
    return (value + align - 1u) & ~(align - 1u);
}

static int ds4_gpu_encode_copy_to_f16_1d(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        src,
        NSUInteger           src_off,
        uint32_t             src_format,
        id<MTLBuffer>        dst,
        NSUInteger           dst_off,
        uint32_t             n);

static int ds4_gpu_encode_copy_raw_ring_to_f16(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        raw,
        NSUInteger           raw_offset,
        uint32_t             raw_cap,
        uint32_t             raw_start,
        uint32_t             n_raw,
        uint32_t             head_dim,
        id<MTLBuffer>        dst,
        NSUInteger           dst_offset);

static int ds4_gpu_encode_flash_attention_prefill_raw_heads_nonvec(
        id<MTLCommandBuffer> __strong *cbp,
        ds4_gpu_tensor      *heads,
        id<MTLBuffer>          sinks_buf,
        NSUInteger             sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t               q_row0,
        uint32_t               n_q,
        uint32_t               n_kv,
        uint32_t               window,
        uint32_t               n_head,
        uint32_t               head_dim,
        bool                   raw_kv_f16,
        bool                   has_sinks,
        float                  scale);

int ds4_gpu_attention_prefill_raw_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_gpu_attention_prefill_raw_heads_range_tensor(heads,
                                                              model_map,
                                                              model_size,
                                                              sinks_offset,
                                                              q,
                                                              raw_kv,
                                                              0,
                                                              n_tokens,
                                                              n_tokens,
                                                              window,
                                                              n_head,
                                                              head_dim);
}

int ds4_gpu_attention_prefill_static_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim) {
    return ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(heads,
                                                                       model_map,
                                                                       model_size,
                                                                       sinks_offset,
                                                                       q,
                                                                       raw_kv,
                                                                       comp_kv,
                                                                       comp_kv_f16,
                                                                       0,
                                                                       n_tokens,
                                                                       n_tokens,
                                                                       n_comp,
                                                                       window,
                                                                       ratio,
                                                                       n_head,
                                                                       head_dim);
}

static NSUInteger ds4_gpu_bin_threads(uint32_t width, id<MTLComputePipelineState> pipeline) {
    NSUInteger nth_max = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth_max > 256u) nth_max = 256u;
    NSUInteger nth = 1u;
    while (2u * nth < (NSUInteger)width && nth < nth_max) nth *= 2u;
    return nth ? nth : 1u;
}

static ds4_gpu_mul_mm_id_map_args ds4_gpu_make_mul_mm_id_map_args(
        uint32_t src0_cols,
        uint32_t src0_experts,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens) {
    const uint64_t src1_row_bytes = (uint64_t)src0_cols * sizeof(float);
    return (ds4_gpu_mul_mm_id_map_args) {
        .ne02 = (int32_t)src0_experts,
        .ne10 = (int32_t)src0_cols,
        .ne11 = (int32_t)src1_expert_rows,
        .nb11 = src1_row_bytes,
        .nb12 = (uint64_t)src1_expert_rows * src1_row_bytes,
        .ne21 = (int32_t)n_tokens,
        .ne20 = (int32_t)selected_experts,
        .nb21 = (uint64_t)selected_experts * sizeof(int32_t),
    };
}

static ds4_gpu_mul_mm_id_args ds4_gpu_make_mul_mm_id_args(
        uint32_t src0_cols,
        uint32_t src0_rows,
        uint32_t src0_experts,
        uint64_t src0_row_bytes,
        uint64_t src0_expert_bytes,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens) {
    return ds4_gpu_make_mul_mm_id_args_src1_size(src0_cols,
                                                   src0_rows,
                                                   src0_experts,
                                                   src0_row_bytes,
                                                   src0_expert_bytes,
                                                   src1_expert_rows,
                                                   selected_experts,
                                                   n_tokens,
                                                   sizeof(float));
}

static ds4_gpu_mul_mm_id_args ds4_gpu_make_mul_mm_id_args_src1_size(
        uint32_t src0_cols,
        uint32_t src0_rows,
        uint32_t src0_experts,
        uint64_t src0_row_bytes,
        uint64_t src0_expert_bytes,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens,
        uint32_t src1_elem_size) {
    const uint64_t src1_row_bytes = (uint64_t)src0_cols * src1_elem_size;
    return (ds4_gpu_mul_mm_id_args) {
        .ne00 = (int32_t)src0_cols,
        .ne02 = (int32_t)src0_experts,
        .nb01 = src0_row_bytes,
        .nb02 = src0_expert_bytes,
        .nb03 = (uint64_t)src0_experts * src0_expert_bytes,
        .ne11 = (int32_t)src1_expert_rows,
        .nb10 = src1_elem_size,
        .nb11 = src1_row_bytes,
        .nb12 = (uint64_t)src1_expert_rows * src1_row_bytes,
        .nb13 = (uint64_t)n_tokens * (uint64_t)src1_expert_rows * src1_row_bytes,
        .ne20 = (int32_t)selected_experts,
        .ne21 = (int32_t)n_tokens,
        .ne0 = (int32_t)src0_rows,
        .ne1 = (int32_t)selected_experts,
        .r2 = 1,
        .r3 = 1,
    };
}

static const char *ds4_gpu_metal_tensor_type_name(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_IQ2_XXS: return "iq2_xxs";
    case DS4_METAL_TENSOR_Q2_K:    return "q2_k";
    case DS4_METAL_TENSOR_Q4_K:    return "q4_k";
    case DS4_METAL_TENSOR_Q5_K:    return "q5_k";
    case DS4_METAL_TENSOR_Q6_K:    return "q6_k";
    case DS4_METAL_TENSOR_MXFP4:   return "mxfp4";
    default:                       return "unknown";
    }
}

static const char *ds4_gpu_trim_env_value(const char *env, size_t *len_out) {
    if (len_out) *len_out = 0;
    if (!env) return NULL;

    while (isspace((unsigned char)*env)) env++;
    size_t n = strlen(env);
    while (n > 0 && isspace((unsigned char)env[n - 1])) n--;
    if (len_out) *len_out = n;
    return env;
}

static bool ds4_gpu_profile_layer_value_match(const char *env, uint32_t layer_index) {
    size_t env_len = 0;
    env = ds4_gpu_trim_env_value(env, &env_len);
    if (!env || env_len == 0) return true;
    if (ds4_gpu_env_value_eq(env, env_len, "all")) return true;

    const char *p = env;
    const char *end_env = env + env_len;
    while (p < end_env) {
        while (p < end_env && (*p == ' ' || *p == '\t' || *p == ',')) p++;
        if (p >= end_env) break;

        char *end = NULL;
        const unsigned long first = strtoul(p, &end, 10);
        if (end == p || end > end_env || first > UINT32_MAX) return false;

        unsigned long last = first;
        p = end;
        if (p < end_env && *p == '-') {
            p++;
            last = strtoul(p, &end, 10);
            if (end == p || end > end_env || last > UINT32_MAX) return false;
            p = end;
        }

        if (first <= layer_index && layer_index <= last) return true;
        while (p < end_env && (*p == ' ' || *p == '\t')) p++;
        if (p < end_env && *p != ',') return false;
    }
    return false;
}

static bool ds4_gpu_stage_profile_enabled_for_layer(const char *flag_env_name,
                                                    const char *layer_env_name,
                                                    uint32_t    layer_index) {
    size_t flag_len = 0;
    const char *flag = ds4_gpu_trim_env_value(getenv(flag_env_name), &flag_len);
    if (!flag) return false;

    size_t layer_len = 0;
    const char *layer = ds4_gpu_trim_env_value(getenv(layer_env_name), &layer_len);
    const bool has_layer_filter = layer && layer_len != 0;

    if (flag_len != 0) {
        if (ds4_gpu_env_value_eq(flag, flag_len, "0") ||
            ds4_gpu_env_value_eq(flag, flag_len, "false") ||
            ds4_gpu_env_value_eq(flag, flag_len, "no") ||
            ds4_gpu_env_value_eq(flag, flag_len, "off")) {
            return false;
        }
        if (!has_layer_filter &&
            !ds4_gpu_env_value_eq(flag, flag_len, "1") &&
            !ds4_gpu_env_value_eq(flag, flag_len, "true") &&
            !ds4_gpu_env_value_eq(flag, flag_len, "yes") &&
            !ds4_gpu_env_value_eq(flag, flag_len, "on") &&
            !ds4_gpu_env_value_eq(flag, flag_len, "all")) {
            return ds4_gpu_profile_layer_value_match(flag, layer_index);
        }
    }

    return ds4_gpu_profile_layer_value_match(layer, layer_index);
}

static id<MTLComputePipelineState> ds4_gpu_routed_mm_pipeline(uint32_t type);

static id<MTLComputePipelineState> ds4_gpu_routed_mm_addr_pipeline(uint32_t type);

static id<MTLComputePipelineState> ds4_gpu_routed_mm_f16_rhs_pipeline(uint32_t type);

static id<MTLComputePipelineState> ds4_gpu_routed_mm_addr_f16_rhs_pipeline(uint32_t type);

static int ds4_gpu_encode_mul_mm_id(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> map_pipeline,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_map_args *map_args,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off) {
    if (!cb || !map_pipeline || !mm_pipeline || !map_args || !mm_args ||
        !src0 || !src1 || !dst || !ids ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne20 <= 0 || mm_args->ne21 <= 0 || mm_args->ne02 <= 0) {
        return 0;
    }

    return ds4_gpu_encode_mul_mm_id_map(cb,
                                          map_pipeline,
                                          map_args,
                                          mm_args,
                                          ids,
                                          ids_off) &&
           ds4_gpu_encode_mul_mm_id_mapped(cb,
                                             mm_pipeline,
                                             mm_args,
                                             src0,
                                             src0_off,
                                             src1,
                                             src1_off,
                                             dst,
                                             dst_off);
}

static int ds4_gpu_encode_mul_mm_id_mapped_tile_resources(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        ds4_gpu_stream_expert_cache_entry * const *resources,
        uint32_t                    resource_count,
        uint32_t                    resource_kind,
        id<MTLBuffer>               overflow_resource,
        uint32_t                    tile_rows);

static int ds4_gpu_encode_mul_mm_id_mapped_tile(
        id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mm_id_args *args,
        id<MTLBuffer> src0, NSUInteger src0_off,
        id<MTLBuffer> src1, NSUInteger src1_off,
        id<MTLBuffer> dst, NSUInteger dst_off, NSUInteger threadgroup_bytes) {
    return ds4_gpu_encode_mul_mm_id_mapped_tile_resources(
        cb, pipeline, args, src0, src0_off, src1, src1_off, dst, dst_off,
        threadgroup_bytes, NULL, 0, 0, nil, 64);
}

static int ds4_gpu_encode_mul_mm_id_mapped(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off) {
    return ds4_gpu_encode_mul_mm_id_mapped_tile(cb,
                                                  mm_pipeline,
                                                  mm_args,
                                                  src0,
                                                  src0_off,
                                                  src1,
                                                  src1_off,
                                                  dst,
                                                  dst_off,
                                                  8192u);
}

static int ds4_gpu_encode_attn_out_low_mpp(
        id<MTLCommandBuffer>           cb,
        int                            core_format,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>                  src0,
        NSUInteger                     src0_off,
        id<MTLBuffer>                  src1,
        NSUInteger                     src1_off,
        id<MTLBuffer>                  dst,
        NSUInteger                     dst_off,
        bool                          *rbf16) {
    if (!cb || !mm_args || !src0 || !src1 || !dst ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne02 <= 0 || mm_args->ne1 <= 0 || mm_args->ne21 <= 0) {
        return 0;
    }
    const uint32_t groups = (uint32_t)mm_args->ne02;
    const ds4_gpu_mul_mm_args args = {
        .ne00 = mm_args->ne00,
        .ne02 = 1,
        .nb01 = mm_args->nb01,
        .nb02 = mm_args->nb02,
        .nb03 = mm_args->nb03,
        .ne12 = (int32_t)groups,
        .nb10 = sizeof(float),
        .nb11 = mm_args->nb12,
        .nb12 = mm_args->nb11,
        .nb13 = mm_args->nb13,
        .ne0 = mm_args->ne0,
        .ne1 = mm_args->ne21,
        .r2 = 1,
        .r3 = 1,
        .dst_nb1 = (uint64_t)groups * (uint64_t)mm_args->ne0,
        .dst_nb2 = (uint64_t)mm_args->ne0,
    };
    return ds4_core_mm_encode(cb, (ds4_core_mm_format)core_format, args, groups,
                              src0, src0_off, src1, src1_off, dst, dst_off, rbf16);
}

static int ds4_gpu_encode_moe_swiglu_weight(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        gate,
        NSUInteger           gate_off,
        id<MTLBuffer>        up,
        NSUInteger           up_off,
        id<MTLBuffer>        mid,
        NSUInteger           mid_off,
        id<MTLBuffer>        weights,
        NSUInteger           weights_off,
        uint32_t             width,
        uint32_t             rows,
        float                clamp_value,
        bool                 mid_f16);

static int ds4_gpu_encode_moe_sum_experts(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        experts,
        NSUInteger           experts_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             out_dim,
        uint32_t             n_expert,
        uint32_t             n_tokens);

#include "core/ds4_core_elementwise.m"

static int ds4_gpu_encode_router_select(
        id<MTLCommandBuffer>  cb,
        ds4_gpu_tensor     *selected,
        ds4_gpu_tensor     *weights,
        ds4_gpu_tensor     *probs,
        id<MTLBuffer>         logitsbuf,
        NSUInteger            logits_off,
        id<MTLBuffer>         biasbuf,
        NSUInteger            bias_off,
        id<MTLBuffer>         hashbuf,
        NSUInteger            hash_off,
        id<MTLBuffer>         tokensbuf,
        NSUInteger            tokens_off,
        id<MTLBuffer>         visual_biasbuf,
        NSUInteger            visual_bias_off,
        const int32_t        *single_token,
        uint32_t              hash_rows,
        uint32_t              vocab_size,
        uint32_t              n_tokens,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        float                 expert_weight_scale,
        bool                  has_bias,
        bool                  hash_mode,
        bool                  mixed_visual);

#include "core/ds4_core_attention.m"

#include "core/ds4_core_bf16.m"
#include "core/ds4_core_vision.m"
#include "core/ds4_core_vit.m"
#include "core/ds4_core_indexer.m"


#include "core/ds4_core_tp.m"

int ds4_gpu_routed_moe_set_selected_override(const int32_t *selected, uint32_t n_selected) {
    if (n_selected > DS4_METAL_MAX_ROUTED_EXPERT_USED ||
        (!selected && n_selected != 0)) return 0;
    for (uint32_t i = 0; i < n_selected; i++) {
        g_routed_moe_selected_override[i] = selected[i];
    }
    g_routed_moe_selected_override_n = n_selected;
    return 1;
}



int ds4_gpu_hc_expand_split_half_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    (void)out_hc; (void)block_out_h; (void)residual_hc; (void)split;
    (void)n_embd; (void)n_hc;
    return 0;
}

int ds4_gpu_hc_expand_add_split_half_add_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc) {
    (void)out_hc; (void)block_out; (void)block_add_h; (void)residual_hc;
    (void)split; (void)n_embd; (void)n_hc;
    return 0;
}

#include "core/ds4_core_hc.m"



#include "core/ds4_core_dspark.m"
#include "core/ds4_core_dflash.m"

#include "core/ds4_core_matvec.m"

#include "models/dsv4/ds4_metal_dsv4.m"


static int core_dsvision_encode_body(
        float                              *out,
        const float                        *patches,
        uint32_t                            grid_h,
        uint32_t                            grid_w,
        const void                         *model_map,
        uint64_t                            model_size,
        const ds4_deepseek4_vision_weights *weights);

#include "core/ds4_core_dsvision.m"

#include "models/qwen35/ds4_metal_qwen35.m"
#include "models/dsv41/ds4_metal_dsv41.m"

void ds4_gpu_set_glm_mtp_verify_mode(bool enabled) {
    (void)enabled;
}

#include "core/ds4_core_rows.m"
#include "core/ds4_core_round.m"
#include "core/ds4_core_held.m"
#include "core/ds4_core_moe.m"
#include "core/ds4_core_moe_pair.m"
#include "models/qwen4/ds4_metal_qwen4.m"

#include "models/glm53/ds4_metal_glm53.m"
#include "models/muse/ds4_metal_muse.m"
#include "models/hy4/ds4_metal_hy4.m"
#include "models/ergo/ds4_metal_ergo.m"
#include "models/mistral5/ds4_metal_mistral5.m"

int ds4_gpu_bench_dispatch_modes(double peak_bw_gbs) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        const uint32_t IN = 4096u, OUT = 4096u, NBUF = 12u, NQ8 = 32u, NTINY = 128u;
        const uint64_t row_b = (uint64_t)(IN / 32u) * 34ull;
        const uint64_t mat_b = (uint64_t)OUT * row_b;
        const uint64_t stride = (mat_b + 4095ull) & ~4095ull;
        id<MTLBuffer> wbuf = [g_device newBufferWithLength:(NSUInteger)(stride * NBUF)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> xbuf = [g_device newBufferWithLength:(NSUInteger)(IN * sizeof(float))
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> obuf = [g_device newBufferWithLength:(NSUInteger)(OUT * NBUF * sizeof(float))
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbuf = [g_device newBufferWithLength:(NSUInteger)(IN * sizeof(uint16_t))
                                                   options:MTLResourceStorageModeShared];
        if (!wbuf || !xbuf || !obuf || !hbuf) return 0;
        uint32_t *wp = (uint32_t *)[wbuf contents];
        const size_t nw = [wbuf length] / sizeof(uint32_t);
        uint64_t rng = 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < nw; i++) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            wp[i] = (uint32_t)(rng >> 32);
        }
        float *xp = (float *)[xbuf contents];
        for (uint32_t i = 0; i < IN; i++) xp[i] = 0.01f * (float)(i & 15u);

        const int16_t nsg = ds4_gpu_q8_0_mv_nsg_for_shape(ds4_gpu_make_q8_0_mv_dispatch().nsg, IN, OUT);
        id<MTLComputePipelineState> q8_pipe = ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32", nsg);
        id<MTLComputePipelineState> tiny_pipe = ds4_gpu_get_pipeline("kernel_core_f32_to_f16");
        if (!q8_pipe || !tiny_pipe) return 0;

        ds4_gpu_q8_0_matvec_args q8_args = {
            .ne00 = (int32_t)IN, .ne01 = (int32_t)OUT, .ne02 = 1,
            .nb00 = 1, .nb01 = row_b, .nb02 = row_b * OUT, .nb03 = row_b * OUT,
            .ne10 = (int32_t)IN, .ne11 = 1, .ne12 = 1,
            .nb10 = sizeof(float), .nb11 = IN * sizeof(float), .nb12 = IN * sizeof(float), .nb13 = IN * sizeof(float),
            .ne0 = (int32_t)OUT, .ne1 = 1, .nr0 = 2, .r2 = 1, .r3 = 1,
        };
        const uint64_t tiny_n = IN;
        const NSUInteger q8_groups = (NSUInteger)((OUT + 1u) / 2u);
        const NSUInteger q8_smem = 32u * 2u * sizeof(float);

        id<MTLBuffer> q8_args_buf = [g_device newBufferWithBytes:&q8_args length:sizeof(q8_args)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> tiny_args_buf = [g_device newBufferWithBytes:&tiny_n length:sizeof(tiny_n)
                                                           options:MTLResourceStorageModeShared];
        if (!q8_args_buf || !tiny_args_buf) return 0;

        const char *m3_names[4] = { "m3_serial", "m3_conc_nobar", "m3_conc_scope", "m3_conc_res" };
        for (int pass = 0; pass < 2; pass++) {
            const uint32_t nd = pass == 0 ? NTINY : NQ8;
            printf("PASS dispatch_probe_%s(n=%u):", pass == 0 ? "tiny_16KB" : "q8_4096x4096", nd);
            for (int mode = 0; mode < 4; mode++) {
                double gpu_us_sum = 0.0;
                const int reps = 6;
                for (int r = -1; r < reps; r++) {
                    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = mode == 0
                        ? [cb computeCommandEncoder]
                        : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [enc setComputePipelineState:(pass == 0 ? tiny_pipe : q8_pipe)];
                    for (uint32_t i = 0; i < nd; i++) {
                        if (mode == 2 && i > 0) {
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        } else if (mode == 3 && i > 0) {
                            id<MTLResource> res = pass == 0 ? (id<MTLResource>)hbuf : (id<MTLResource>)obuf;
                            [enc memoryBarrierWithResources:&res count:1];
                        }
                        if (pass == 0) {
                            [enc setBuffer:xbuf offset:0 atIndex:0];
                            [enc setBuffer:hbuf offset:0 atIndex:1];
                            [enc setBytes:&tiny_n length:sizeof(tiny_n) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((tiny_n + 1023u) / 1024u), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            const NSUInteger bidx = (NSUInteger)(i % NBUF);
                            [enc setBytes:&q8_args length:sizeof(q8_args) atIndex:0];
                            [enc setBuffer:wbuf offset:(NSUInteger)(bidx * stride) atIndex:1];
                            [enc setBuffer:xbuf offset:0 atIndex:2];
                            [enc setBuffer:obuf offset:(NSUInteger)(bidx * OUT * sizeof(float)) atIndex:3];
                            [enc setThreadgroupMemoryLength:q8_smem atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(q8_groups, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                        }
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (r >= 0) gpu_us_sum += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
                }
                const double us = gpu_us_sum / (double)(reps * nd);
                if (pass == 0) {
                    printf(" %s=%.2fus", m3_names[mode], us);
                } else {
                    const double bw = ((double)mat_b / 1e9) / (us * 1e-6);
                    printf(" %s=%.1fus(%.0fGB/s,%.0f%%)", m3_names[mode], us, bw, 100.0 * bw / peak_bw_gbs);
                }
            }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                if (g_metal4_queue_supported) {
                    id<MTL4CommandQueue> q4 = [g_device newMTL4CommandQueue];
                    id<MTL4CommandAllocator> alloc4 = [g_device newCommandAllocator];
                    id<MTL4CommandBuffer> cb4 = [g_device newCommandBuffer];
                    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                    atd.maxBufferBindCount = 8;
                    NSError *err = nil;
                    id<MTL4ArgumentTable> at = [g_device newArgumentTableWithDescriptor:atd error:&err];
                    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                    rsd.initialCapacity = 8;
                    id<MTLResidencySet> rset = [g_device newResidencySetWithDescriptor:rsd error:&err];
                    if (q4 && alloc4 && cb4 && at && rset) {
                        [rset addAllocation:wbuf];
                        [rset addAllocation:xbuf];
                        [rset addAllocation:obuf];
                        [rset addAllocation:hbuf];
                        [rset addAllocation:q8_args_buf];
                        [rset addAllocation:tiny_args_buf];
                        [rset commit];
                        [rset requestResidency];
                        [q4 addResidencySet:rset];
                        const char *m4_names[3] = { "m4_nobar", "m4_bar_dev", "m4_bar_none" };
                        for (int m4 = 0; m4 < 3; m4++) {
                            double gpu_us_sum = 0.0;
                            const int reps = 6;
                            for (int r = -1; r < reps; r++) {
                                [alloc4 reset];
                                [cb4 beginCommandBufferWithAllocator:alloc4];
                                [cb4 useResidencySet:rset];
                                id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                                [e4 setComputePipelineState:(pass == 0 ? tiny_pipe : q8_pipe)];
                                [e4 setArgumentTable:at];
                                for (uint32_t i = 0; i < nd; i++) {
                                    if (m4 > 0 && i > 0) {
                                        [e4 barrierAfterEncoderStages:MTLStageDispatch
                                                  beforeEncoderStages:MTLStageDispatch
                                                    visibilityOptions:(m4 == 1 ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone)];
                                    }
                                    if (pass == 0) {
                                        [at setAddress:xbuf.gpuAddress atIndex:0];
                                        [at setAddress:hbuf.gpuAddress atIndex:1];
                                        [at setAddress:tiny_args_buf.gpuAddress atIndex:2];
                                        [e4 dispatchThreadgroups:MTLSizeMake((NSUInteger)((tiny_n + 1023u) / 1024u), 1, 1)
                                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    } else {
                                        const NSUInteger bidx = (NSUInteger)(i % NBUF);
                                        [at setAddress:q8_args_buf.gpuAddress atIndex:0];
                                        [at setAddress:(wbuf.gpuAddress + (uint64_t)bidx * stride) atIndex:1];
                                        [at setAddress:xbuf.gpuAddress atIndex:2];
                                        [at setAddress:(obuf.gpuAddress + (uint64_t)bidx * OUT * sizeof(float)) atIndex:3];
                                        [e4 setThreadgroupMemoryLength:q8_smem atIndex:0];
                                        [e4 dispatchThreadgroups:MTLSizeMake(q8_groups, 1, 1)
                                           threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                                    }
                                }
                                [e4 endEncoding];
                                [cb4 endCommandBuffer];
                                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                                __block double dur_us = 0.0;
                                MTL4CommitOptions *opts = [MTL4CommitOptions new];
                                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                                    if (fb.GPUEndTime > fb.GPUStartTime) {
                                        dur_us = (fb.GPUEndTime - fb.GPUStartTime) * 1e6;
                                    }
                                    dispatch_semaphore_signal(sem);
                                }];
                                const id<MTL4CommandBuffer> cbs[1] = { cb4 };
                                [q4 commit:cbs count:1 options:opts];
                                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                                if (r >= 0) gpu_us_sum += dur_us;
                            }
                            const double us = gpu_us_sum / (double)(reps * nd);
                            if (pass == 0) {
                                printf(" %s=%.2fus", m4_names[m4], us);
                            } else {
                                const double bw = ((double)mat_b / 1e9) / (us * 1e-6);
                                printf(" %s=%.1fus(%.0fGB/s,%.0f%%)", m4_names[m4], us, bw, 100.0 * bw / peak_bw_gbs);
                            }
                        }
                        [q4 removeResidencySet:rset];
                        [rset endResidency];
                    }
                }
            }
#endif
            printf("\n");
        }
    }
    return 1;
}
