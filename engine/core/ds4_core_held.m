@interface DS4HeldBatch : NSObject
@property(nonatomic, strong) id<MTLCommandBuffer> cb;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *transients;
@property(nonatomic) uint64_t commits;
@property(nonatomic) int m4_slot;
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
    const NSUInteger count = [g_transient_buffers count];
    const NSUInteger mark = g_held_transient_mark <= count ? g_held_transient_mark : count;
    const NSRange mine = NSMakeRange(mark, count - mark);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (g_m4_active) {
            ds4_gpu_m4_close_encoder_hard();
            if (g_m4_cur_cb) [g_m4_cur_cb endCommandBuffer];
            const int slot = g_m4_cur_slot;
            const BOOL park = keep && !g_held_failed && slot >= 0;
            pthread_mutex_lock(&g_m4_res_set_mu);
            if (park) g_m4_slot_pinned[slot] = YES;
            g_m4_active = NO;
            __atomic_store_n(&g_m4_active_atomic, 0, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_m4_res_set_mu);
            g_m4_cur_cb = nil;
            g_m4_cur_slot = -1;
            g_m4_cur_const_buf = nil;
            g_m4_cur_const_off = 0;
            g_m4_cur_const_cap = 0;
            g_batch_cb = nil;
            g_batch_has_work = NO;
            NSArray<id<MTLBuffer>> *transients = mine.length ? [g_transient_buffers subarrayWithRange:mine] : nil;
            if (mine.length) [g_transient_buffers removeObjectsInRange:mine];
            g_stream_expert_cache_batch_seq = 0;
            if (!park) {
                if (transients) ds4_gpu_m4_res_remove_array(transients);
                return NULL;
            }
            DS4HeldBatch *held = [DS4HeldBatch new];
            held.cb = nil;
            held.m4_slot = slot;
            held.transients = transients;
            held.commits = g_engine_commits;
            return (__bridge_retained ds4_gpu_held *)held;
        }
    }
#endif
    ds4_gpu_close_batch_encoder();
    id<MTLCommandBuffer> cb = g_batch_cb;
    g_batch_cb = nil;
    g_batch_has_work = NO;
    const BOOL park = keep && !g_held_failed && cb;
    NSArray<id<MTLBuffer>> *transients = park && mine.length ? [g_transient_buffers subarrayWithRange:mine] : nil;
    if (mine.length) [g_transient_buffers removeObjectsInRange:mine];
    g_stream_expert_cache_batch_seq = 0;
    if (!park) return NULL;
    DS4HeldBatch *held = [DS4HeldBatch new];
    held.cb = cb;
    held.m4_slot = -1;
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
    if (g_held_encoding || g_seg_n) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            ds4_gpu_m4_set_slot_pinned(h.m4_slot, NO);
        }
#endif
        if (h.transients) ds4_gpu_m4_res_remove_array(h.transients);
        return 0;
    }
    if (g_batch_cb && g_batch_has_work && !ds4_gpu_flush_commands()) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            ds4_gpu_m4_set_slot_pinned(h.m4_slot, NO);
        }
#endif
        if (h.transients) ds4_gpu_m4_res_remove_array(h.transients);
        return 0;
    }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (h.m4_slot >= 0 && h.m4_slot < DS4_M4_SLOTS) {
            if (!g_m4_queue || !g_m4_cb[h.m4_slot]) {
                ds4_gpu_m4_set_slot_pinned(h.m4_slot, NO);
                if (h.transients) ds4_gpu_m4_res_remove_array(h.transients);
                return 0;
            }
            if ([g_pending_cbs count] > 0 && !ds4_gpu_wait_pending_command_buffers("held commit")) {
                ds4_gpu_m4_set_slot_pinned(h.m4_slot, NO);
                if (h.transients) ds4_gpu_m4_res_remove_array(h.transients);
                return 0;
            }
            ds4_gpu_m4_sync_ext_res();
            ds4_gpu_m4_res_commit_if_dirty();
            g_last_commit_ms = ds4_gpu_now_ms();
            __atomic_store_n(&g_m4_in_use, 1, __ATOMIC_RELEASE);
            ds4_gpu_note_engine_activity();
            const id<MTL4CommandBuffer> cbs[1] = { g_m4_cb[h.m4_slot] };
            [g_m4_queue commit:cbs count:1];
            const uint64_t seq = ++g_m4_seq;
            [g_m4_queue signalEvent:g_m4_event value:seq];
            pthread_mutex_lock(&g_m4_res_set_mu);
            g_m4_slot_seq[h.m4_slot] = seq;
            __atomic_store_n(&g_m4_pending_seq, seq, __ATOMIC_RELEASE);
            g_m4_has_pending = YES;
            __atomic_store_n(&g_m4_has_pending_atomic, 1, __ATOMIC_RELEASE);
            g_m4_slot_pinned[h.m4_slot] = NO;
            pthread_mutex_unlock(&g_m4_res_set_mu);
            g_engine_commits++;
            g_batch_nowait_outstanding = YES;
            if (h.transients) [g_transient_buffers addObjectsFromArray:h.transients];
            return 1;
        }
    }
    __atomic_store_n(&g_m4_in_use, 0, __ATOMIC_RELEASE);
#endif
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
    if (!held) return;
    DS4HeldBatch *h = (__bridge_transfer DS4HeldBatch *)held;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        ds4_gpu_m4_set_slot_pinned(h.m4_slot, NO);
    }
#endif
    if (h.transients) ds4_gpu_m4_res_remove_array(h.transients);
}
