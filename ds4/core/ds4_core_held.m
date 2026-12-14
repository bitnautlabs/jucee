@interface DS4HeldBatch : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> cb;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *transients;
@property(nonatomic) uint64_t commits;
@end

@implementation DS4HeldBatch
@end

uint64_t ds4_gpu_engine_commits(void) {
    return g_engine_commits;
}

int ds4_gpu_held_begin(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_held_encoding || g_batch_hold || g_seg_n || g_tape_rec || g_timeline_enabled || g_ssd_streaming_mode ||
        g_batch_nowait_outstanding || (g_batch_cb && g_batch_has_work) ||
        getenv("DS4_METAL_UNRETAINED_COMMAND_BUFFERS") != NULL) return 0;
    if (!g_batch_cb && !ds4_gpu_begin_commands()) return 0;
    g_held_encoding = YES;
    g_held_failed = NO;
    g_held_transient_mark = [g_transient_buffers count];
    return 1;
}

ds4_gpu_held *ds4_gpu_held_end(int keep) {
    if (!g_held_encoding) return NULL;
    g_held_encoding = NO;
    ds4_gpu_parallel_ffn_reset_state(YES);
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    const NSUInteger count = [g_transient_buffers count];
    const NSUInteger mark = g_held_transient_mark <= count ? g_held_transient_mark : count;
    const NSRange mine = NSMakeRange(mark, count - mark);
    const BOOL park = keep && !g_held_failed && cb;
    NSArray<id<MTLBuffer>> *transients = park && mine.length ? [g_transient_buffers subarrayWithRange:mine] : nil;
    if (mine.length) [g_transient_buffers removeObjectsInRange:mine];
    g_stream_expert_cache_batch_seq = 0;
    if (!park) return NULL;
    DS4HeldBatch *held = [DS4HeldBatch new];
    held.cb = cb;
    held.transients = transients;
    held.commits = g_engine_commits;
    return (__bridge_retained ds4_gpu_held *)held;
}

uint64_t ds4_gpu_held_commits(const ds4_gpu_held *held) {
    return held ? ((__bridge const DS4HeldBatch *)held).commits : 0;
}

int ds4_gpu_held_commit(ds4_gpu_held *held) {
    if (!held) return 0;
    DS4HeldBatch *h = (__bridge_transfer DS4HeldBatch *)held;
    if (g_held_encoding || g_seg_n) return 0;
    if (g_batch_cb && g_batch_has_work && !ds4_gpu_flush_commands()) return 0;
    g_last_commit_ms = ds4_gpu_now_ms();
    ds4_gpu_note_engine_activity();
    [h.cb commit];
    g_engine_commits++;
    g_batch_nowait_outstanding = YES;
    ds4_gpu_track_pending_cb(h.cb);
    ds4_gpu_note_commit(h.cb, "held round");
    if (h.transients) [g_transient_buffers addObjectsFromArray:h.transients];
    return 1;
}

void ds4_gpu_held_drop(ds4_gpu_held *held) {
    if (held) (void)CFBridgingRelease(held);
}
