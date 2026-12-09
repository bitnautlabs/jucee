struct ds4_metal_args_argsort {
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
    int32_t  top_k;
    uint32_t causal_start;
    uint32_t causal_ratio;
};

struct ds4_metal_args_argsort_merge {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    int32_t  top_k;
    int32_t  len;
    uint32_t causal_start;
    uint32_t causal_ratio;
    uint32_t block_width;
    uint32_t block_top_k;
};

typedef void (argsort_t)(
        constant   ds4_metal_args_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ds4_sort_order order, bool causal = false, bool shuffle = false, bool row_network = false, bool values = false>
kernel void kernel_argsort_f32_i32(
        constant   ds4_metal_args_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];
    const int width = causal ? min(args.ne00,
        int((args.causal_start + uint(i01) + 1u) / args.causal_ratio)) : args.ne00;
    if (i00 >= width) return;
    const int work_width = causal ?
        ((width - 1) / ntg.x) * args.top_k + min((width - 1) % ntg.x + 1, args.top_k) : args.ne0;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    shmem_i32[col] = i00 + col;

    threadgroup float * shmem_f32 = (threadgroup float *) (shmem_i32 + ntg.x);
    if (i00 + col < width) {
        shmem_f32[col] = src0_row[i00 + col];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int reg_idx = i00 + col;
    float reg_value = reg_idx < width ? shmem_f32[col] : 0.0f;
    int network = ntg.x;
    if (row_network) for (network = 1; network < width; network *= 2) {}
    for (int k = 2; k <= network; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            if (shuffle && j < 32) {
                if (k > 32 && j == 16) {
                    reg_idx = shmem_i32[col];
                    reg_value = reg_idx < width ? shmem_f32[reg_idx - i00] : 0.0f;
                }
                const int other = simd_shuffle_xor(reg_idx, j);
                const float value = simd_shuffle_xor(reg_value, j);
                const bool first = ((col & k) == 0) == ((col & j) == 0);
                const bool exchange = first ?
                    (reg_idx >= width || (other < width && (order == DS4_SORT_ORDER_ASC ?
                        reg_value > value : reg_value < value))) :
                    (other >= width || (reg_idx < width && (order == DS4_SORT_ORDER_ASC ?
                        reg_value < value : reg_value > value)));
                if (exchange) { reg_idx = other; reg_value = value; }
                continue;
            }
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= width ||
                       (shmem_i32[ixj] <  width && (order == DS4_SORT_ORDER_ASC ?
                            shmem_f32[shmem_i32[col] - i00] > shmem_f32[shmem_i32[ixj] - i00] :
                            shmem_f32[shmem_i32[col] - i00] < shmem_f32[shmem_i32[ixj] - i00]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= width ||
                       (shmem_i32[col] <  width && (order == DS4_SORT_ORDER_ASC ?
                            shmem_f32[shmem_i32[col] - i00] < shmem_f32[shmem_i32[ixj] - i00] :
                            shmem_f32[shmem_i32[col] - i00] > shmem_f32[shmem_i32[ixj] - i00]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (shuffle && k >= 32) {
            shmem_i32[col] = reg_idx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    if (i0 + col < work_width && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shuffle ? reg_idx : shmem_i32[col];
        if (values) {
            device float * vals = (device float *)(dst + (int64_t)args.ne0*args.ne1*args.ne2*args.ne3);
            vals[col] = shuffle ? reg_value : shmem_f32[shmem_i32[col] - i00];
        }
    }
}

template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC>;
template [[host_name("kernel_argsort_f32_i32_desc_causal")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, true>;
template [[host_name("kernel_argsort_f32_i32_desc_causal_shuffle")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, true, true>;
template [[host_name("kernel_argsort_f32_i32_desc_causal_rows")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, true, false, true>;
template [[host_name("kernel_argsort_f32_i32_desc_shuffle")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, false, true>;
template [[host_name("kernel_argsort_f32_i32_desc_shuffle_values")]] kernel argsort_t kernel_argsort_f32_i32<DS4_SORT_ORDER_DESC, false, true, false, true>;

typedef void (argsort_merge_t)(
        constant   ds4_metal_args_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ds4_sort_order order, bool causal = false, bool prefix = false>
kernel void kernel_argsort_merge_f32_i32(
        constant   ds4_metal_args_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);
    const uint width = causal ? min(uint(args.ne00),
        (args.causal_start + uint(i01) + 1u) / args.causal_ratio) : 0u;
    const int work_width = causal ? int(((width - 1u) / args.block_width) * args.block_top_k +
        min((width - 1u) % args.block_width + 1u, args.block_top_k)) : args.ne0;

    const int read_limit = prefix ? min(args.len, 512) : args.len;
    const int len0 = MIN(read_limit, MAX(0, work_width - start));
    const int len1 = MIN(read_limit, MAX(0, work_width - (start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int limit = prefix ? min(args.top_k, 512) : args.top_k;
    const int k1 = MIN(MIN(k0 + chunk, total), limit);

    if (k0 >= limit) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == DS4_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == DS4_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<DS4_SORT_ORDER_DESC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc_causal")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<DS4_SORT_ORDER_DESC, true>;
template [[host_name("kernel_argsort_merge_f32_i32_desc_causal_prefix")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<DS4_SORT_ORDER_DESC, true, true>;

struct ds4_metal_args_argsort_rank {
    int32_t  n_runs;
    int32_t  run_len;
    int32_t  last_len;
    int32_t  work_width;
    int32_t  top_k;
    uint64_t nb01;
};

kernel void kernel_argsort_rank_f32_i32_desc(
        constant ds4_metal_args_argsort_rank & args,
        device const char    * src0,
        device const int32_t * runs,
        device       int32_t * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int row = (int)gid.y;
    const int e = (int)gid.x;
    const int b = e / args.run_len;
    const int p = e - b * args.run_len;
    if (b >= args.n_runs) return;
    const int len_b = b == args.n_runs - 1 ? args.last_len : args.run_len;
    if (p >= len_b) return;

    device const float   * score = (device const float *)(src0 + args.nb01 * (uint64_t)row);
    device const int32_t * rrow  = runs + (uint64_t)row * args.work_width;
    const int32_t idx = rrow[e];
    const float v = score[idx];

    int rank = p;
    for (int r = 0; r < args.n_runs && rank < args.top_k; r++) {
        if (r == b) continue;
        device const int32_t * run = rrow + r * args.run_len;
        const int len = r == args.n_runs - 1 ? args.last_len : args.run_len;
        int lo = 0, hi = len;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const float m = score[run[mid]];
            const bool before = r < b ? (m >= v) : (m > v);
            if (before) lo = mid + 1; else hi = mid;
        }
        rank += lo;
    }
    if (rank < args.top_k) dst[(uint64_t)row * args.top_k + rank] = idx;
}

kernel void kernel_argsort_rank_shared_f32_i32_desc(
        constant ds4_metal_args_argsort_rank & args,
        device const int32_t * runs,
        device const float   * vals,
        device       int32_t * dst,
        threadgroup float    * shared_vals [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort2 ntg  [[threads_per_threadgroup]]) {
    const int b = (int)tgpig.x;
    const uint64_t row = tgpig.y;
    device const float * vrow = vals + row * (uint64_t)args.work_width;
    for (int i = tid; i < args.work_width; i += ntg.x) shared_vals[i] = vrow[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int len_b = b == args.n_runs - 1 ? args.last_len : args.run_len;
    for (int p = tid; p < len_b; p += ntg.x) {
        const float v = shared_vals[b * args.run_len + p];
        int rank = p;
        for (int r = 0; r < args.n_runs && rank < args.top_k; r++) {
            if (r == b) continue;
            threadgroup const float * run = shared_vals + r * args.run_len;
            const int len = r == args.n_runs - 1 ? args.last_len : args.run_len;
            int lo = 0, hi = len;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const float m = run[mid];
                const bool before = r < b ? (m >= v) : (m > v);
                if (before) lo = mid + 1; else hi = mid;
            }
            rank += lo;
        }
        if (rank < args.top_k)
            dst[row * (uint64_t)args.top_k + rank] = runs[row * (uint64_t)args.work_width + b * args.run_len + p];
    }
}

static inline uint ds4_rank_key(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static inline float ds4_rank_value(uint key) {
    return as_type<float>((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

#define DS4_SELECT_RUNS 1024
#define DS4_SELECT_CAP  2048

static inline bool ds4_select_before(threadgroup const float *val, uint total, ushort a, ushort c) {
    if (a >= total) return false;
    if (c >= total) return true;
    const float va = val[a], vc = val[c];
    return va > vc || (va == vc && a < c);
}

kernel void kernel_argsort_select_f32_i32_desc(
        constant ds4_metal_args_argsort_rank & args,
        device const char    * src0,
        device const int32_t * runs,
        device       int32_t * dst,
        uint   row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup uint    lens[DS4_SELECT_RUNS];
    threadgroup uint    off[DS4_SELECT_RUNS + 1];
    threadgroup uint    scratch[2 * DS4_SELECT_CAP];
    threadgroup ushort  perm[DS4_SELECT_CAP];
    threadgroup atomic_uint best;
    threadgroup float   * val = (threadgroup float *)scratch;
    threadgroup int32_t * ids = (threadgroup int32_t *)(scratch + DS4_SELECT_CAP);
    device const float   * score = (device const float *)(src0 + args.nb01 * (uint64_t)row);
    device const int32_t * rrow  = runs + (uint64_t)row * args.work_width;
    const int n_runs = args.n_runs;

    int qs[11], ms[11], levels = 0;
    for (int q = 0; q < args.run_len && levels < 11; q = 2 * q + 1) {
        const int m = (args.top_k + q) / (q + 1);
        if (m <= n_runs) { qs[levels] = q; ms[levels] = m; levels++; }
    }
    if (tid == 0) atomic_store_explicit(&best, 0u, memory_order_relaxed);
    const bool at_once = levels * n_runs <= 2 * DS4_SELECT_CAP;
    for (int l0 = 0; l0 < levels; l0 += at_once ? levels : 1) {
        const int nl = at_once ? levels : 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < nl * n_runs; e += ntg) {
            const int l = l0 + e / n_runs, b = e % n_runs;
            const int len = b == n_runs - 1 ? args.last_len : args.run_len;
            scratch[e] = qs[l] < len ? ds4_rank_key(score[rrow[b * args.run_len + qs[l]]]) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint floor_now = atomic_load_explicit(&best, memory_order_relaxed);
        for (int e = tid; e < nl * n_runs; e += ntg) {
            const int l = e / n_runs, m = ms[l0 + l];
            const uint kb = scratch[e];
            if (kb <= floor_now) continue;
            const float vb = ds4_rank_value(kb);
            threadgroup const uint * level = scratch + l * n_runs;
            int ge = 0;
            for (int r = 0; r < n_runs && ge < m; r++) ge += level[r] != 0u && ds4_rank_value(level[r]) >= vb;
            if (ge >= m) atomic_fetch_max_explicit(&best, kb, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint floor_key = atomic_load_explicit(&best, memory_order_relaxed);
    const float floor_value = ds4_rank_value(floor_key);

    for (int r = tid; r < n_runs; r += ntg) {
        device const int32_t * run = rrow + r * args.run_len;
        const int len = r == n_runs - 1 ? args.last_len : args.run_len;
        int lo = floor_key ? 0 : len, hi = len;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (score[run[mid]] >= floor_value) lo = mid + 1; else hi = mid;
        }
        lens[r] = (uint)lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint sum = 0;
        for (int r = 0; r < n_runs; r++) { off[r] = sum; sum += lens[r]; }
        off[n_runs] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = off[n_runs];

    if (total <= DS4_SELECT_CAP) {
        for (int r = tid; r < n_runs; r += ntg) {
            device const int32_t * run = rrow + r * args.run_len;
            for (uint i = 0; i < lens[r]; i++) {
                const int32_t idx = run[i];
                val[off[r] + i] = score[idx];
                ids[off[r] + i] = idx;
            }
        }
        uint n = 1;
        while (n < total) n <<= 1;
        for (uint i = tid; i < n; i += ntg) perm[i] = (ushort)i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2; k <= n; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = tid; i < n; i += ntg) {
                    const uint ixj = i ^ j;
                    if (ixj <= i) continue;
                    const ushort a = perm[i], c = perm[ixj];
                    if ((i & k) == 0 ? ds4_select_before(val, total, c, a) :
                                       ds4_select_before(val, total, a, c)) {
                        perm[i] = c;
                        perm[ixj] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (int r = tid; r < args.top_k; r += ntg) dst[(uint64_t)row * args.top_k + r] = ids[perm[r]];
        return;
    }

    for (uint s = tid; s < total; s += ntg) {
        int lo = 0, hi = n_runs;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= s) lo = mid; else hi = mid;
        }
        const int b = lo, p = (int)(s - off[b]);
        const int32_t idx = rrow[b * args.run_len + p];
        const float v = score[idx];
        int rank = p;
        for (int r = 0; r < n_runs && rank < args.top_k; r++) {
            if (r == b) continue;
            device const int32_t * run = rrow + r * args.run_len;
            int a = 0, z = (int)lens[r];
            while (a < z) {
                const int mid = (a + z) >> 1;
                const float m = score[run[mid]];
                const bool before = r < b ? (m >= v) : (m > v);
                if (before) a = mid + 1; else z = mid;
            }
            rank += a;
        }
        if (rank < args.top_k) dst[(uint64_t)row * args.top_k + rank] = idx;
    }
}

struct ds4_metal_args_topk_values {
    uint32_t n;
    uint32_t k;
};

static inline uint ds4_topk_f32_key(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) return 0u;
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

kernel void kernel_topk_f32_i32_values(
        constant ds4_metal_args_topk_values &args,
        device const float   *src,
        device       int32_t *out_ids,
        device       float   *out_values,
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint nth = ntg.x;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[8];
    threadgroup uint found[2];
    uint prefix = 0u;
    uint need = args.k;

    for (uint pass = 0u; pass < 4u; pass++) {
        const uint shift = 24u - 8u * pass;
        const uint mask_hi = pass == 0u ? 0u : (0xffffffffu << (shift + 8u));
        for (uint i = tid; i < 256u; i += nth)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < args.n; i += nth) {
            const uint key = ds4_topk_f32_key(src[i]);
            if ((key & mask_hi) == prefix)
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u,
                                          memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint count = tid < 256u ?
            atomic_load_explicit(&hist[255u - tid], memory_order_relaxed) : 0u;
        const uint local = simd_prefix_inclusive_sum(count);
        if (lane == 31u) scan[sg] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            uint above = local - count;
            for (uint g = 0u; g < sg; g++) above += scan[g];
            if (above < need && above + count >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0];
        need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint chunk = (args.n + nth - 1u) / nth;
    const uint begin = min((uint)tid * chunk, args.n);
    const uint end = min(begin + chunk, args.n);
    uint n_gt = 0u, n_eq = 0u;
    for (uint i = begin; i < end; i++) {
        const uint key = ds4_topk_f32_key(src[i]);
        n_gt += key > prefix;
        n_eq += key == prefix;
    }

    uint rank_gt = 0u, rank_eq = 0u;
    for (uint which = 0u; which < 2u; which++) {
        const uint v = which == 0u ? n_gt : n_eq;
        const uint local = simd_prefix_exclusive_sum(v);
        if (lane == 31u) scan[sg] = local + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint nsg = (nth + 31u) / 32u;
            const uint sv = lane < nsg ? scan[lane] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (lane < nsg) scan[lane] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0u) rank_gt = local + scan[sg];
        else rank_eq = local + scan[sg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint eq_base = args.k - need;
    for (uint i = begin; i < end; i++) {
        const uint key = ds4_topk_f32_key(src[i]);
        uint out = 0u;
        bool keep = false;
        if (key > prefix) {
            out = rank_gt++;
            keep = true;
        } else if (key == prefix) {
            if (rank_eq < need) {
                out = eq_base + rank_eq;
                keep = true;
            }
            rank_eq++;
        }
        if (keep) {
            out_ids[out] = (int32_t)i;
            out_values[out] = src[i];
        }
    }
}

kernel void kernel_rows_argmax_f32(
        constant uint & n_cols,
        device const float * x,
        device int32_t * out,
        threadgroup float * bv [[threadgroup(0)]],
        threadgroup uint  * bi [[threadgroup(1)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint ntg [[threads_per_threadgroup]]) {
    device const float * xr = x + (ulong)row * n_cols;
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = tid; i < n_cols; i += ntg) {
        const float xv = xr[i];
        if (xv > v) { v = xv; idx = i; }
    }
    bv[tid] = v;
    bi[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ntg / 2u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = bv[tid + stride];
            const uint oi = bi[tid + stride];
            if (ov > bv[tid] || (ov == bv[tid] && oi < bi[tid])) {
                bv[tid] = ov;
                bi[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[row] = bi[0] == 0xffffffffu ? 0 : (int32_t)bi[0];
}

struct ds4_metal_args_core_topk_select {
    uint n;
    uint rows;
    uint top_k;
    uint pass;
    uint parity;
    uint n_tg;
};

#define CORE_TOPK_BINS       2048u
#define CORE_TOPK_PER_TG     2048u
#define CORE_TOPK_HIST_WORDS (4u * CORE_TOPK_BINS)

static inline uint core_topk_select_key(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return 0u;
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline uint2 core_topk_select_scan(device atomic_uint *h, uint bins, uint k,
                                          threadgroup uint *scratch,
                                          uint tid, uint lane, uint simd) {
    const uint per = bins / 1024u;
    uint c[2] = {0u, 0u}, local = 0u;
    for (uint q = 0; q < per; q++) {
        c[q] = atomic_load_explicit(h + bins - 1u - (tid * per + q), memory_order_relaxed);
        local += c[q];
    }
    const uint excl = simd_prefix_exclusive_sum(local);
    if (lane == 31u) scratch[simd] = excl + local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        for (uint s = 0; s < 32u; s++) { const uint t = scratch[s]; scratch[s] = run; run += t; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = scratch[simd] + excl;
    for (uint q = 0; q < per; q++) {
        if (before < k && before + c[q] >= k) {
            scratch[32] = bins - 1u - (tid * per + q);
            scratch[33] = before;
        }
        before += c[q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 r = uint2(scratch[32], scratch[33]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

static inline uint3 core_topk_select_prefix(device atomic_uint *hist, uint parity, uint passes,
                                            uint top_k, threadgroup uint *scratch,
                                            uint tid, uint lane, uint simd) {
    uint prefix = 0u, k = top_k, above = 0u;
    if (passes > 0u) {
        const uint2 r = core_topk_select_scan(hist + parity * CORE_TOPK_BINS, 2048u, k, scratch, tid, lane, simd);
        prefix = r.x; k -= r.y; above += r.y;
    }
    if (passes > 1u) {
        const uint2 r = core_topk_select_scan(hist + 2u * CORE_TOPK_BINS, 2048u, k, scratch, tid, lane, simd);
        prefix = (prefix << 11) | r.x; k -= r.y; above += r.y;
    }
    if (passes > 2u) {
        const uint2 r = core_topk_select_scan(hist + 3u * CORE_TOPK_BINS, 1024u, k, scratch, tid, lane, simd);
        prefix = (prefix << 10) | r.x; k -= r.y; above += r.y;
    }
    return uint3(prefix, k, above);
}

kernel void kernel_core_topk_select_zero(
        device uint * words,
        constant uint & count,
        uint gid [[thread_position_in_grid]]) {
    if (gid < count) words[gid] = 0u;
}

kernel void kernel_core_topk_select_hist(
        constant ds4_metal_args_core_topk_select & args,
        device const float * scores,
        device atomic_uint * hist,
        threadgroup atomic_uint * bins [[threadgroup(0)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint scratch[34];
    const uint row = tgpig.y;
    device atomic_uint * h = hist + row * CORE_TOPK_HIST_WORDS;
    const uint3 sel = core_topk_select_prefix(h, args.parity, args.pass, args.top_k, scratch, tid, lane, simd);
    if (args.pass == 0u) {
        for (uint i = tgpig.x * 1024u + tid; i < 2u * CORE_TOPK_BINS; i += args.n_tg * 1024u) {
            atomic_store_explicit(h + (i < CORE_TOPK_BINS ? (args.parity ^ 1u) * CORE_TOPK_BINS + i :
                                       CORE_TOPK_BINS + i), 0u, memory_order_relaxed);
        }
    } else if (args.pass == 1u) {
        for (uint i = tgpig.x * 1024u + tid; i < CORE_TOPK_BINS; i += args.n_tg * 1024u)
            atomic_store_explicit(h + 3u * CORE_TOPK_BINS + i, 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < CORE_TOPK_BINS; i += 1024u) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float * s = scores + (ulong)row * args.n;
    for (uint j = 0; j < CORE_TOPK_PER_TG / 1024u; j++) {
        const uint i = tgpig.x * CORE_TOPK_PER_TG + j * 1024u + tid;
        if (i >= args.n) break;
        const uint key = core_topk_select_key(s[i]);
        uint bin;
        if (args.pass == 0u) bin = key >> 21;
        else if (args.pass == 1u) { if ((key >> 21) != sel.x) continue; bin = (key >> 10) & 0x7ffu; }
        else { if ((key >> 10) != sel.x) continue; bin = key & 0x3ffu; }
        atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint * out = h + (args.pass == 0u ? args.parity : args.pass + 1u) * CORE_TOPK_BINS;
    for (uint i = tid; i < CORE_TOPK_BINS; i += 1024u) {
        const uint c = atomic_load_explicit(bins + i, memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(out + i, c, memory_order_relaxed);
    }
}

kernel void kernel_core_topk_select_count(
        constant ds4_metal_args_core_topk_select & args,
        device const float * scores,
        device atomic_uint * hist,
        device uint * state,
        device uint * counts,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint scratch[34], part[64];
    const uint row = tgpig.y;
    const uint3 sel = core_topk_select_prefix(hist + row * CORE_TOPK_HIST_WORDS, args.parity, 3u, args.top_k,
                                              scratch, tid, lane, simd);
    if (tgpig.x == 0u && tid == 0u) {
        state[row * 4u] = sel.x;
        state[row * 4u + 1u] = sel.z;
        state[row * 4u + 2u] = sel.y;
    }
    device const float * s = scores + (ulong)row * args.n;
    uint gt = 0u, eq = 0u;
    for (uint j = 0; j < CORE_TOPK_PER_TG / 1024u; j++) {
        const uint i = tgpig.x * CORE_TOPK_PER_TG + j * 1024u + tid;
        if (i >= args.n) break;
        const uint key = core_topk_select_key(s[i]);
        gt += key > sel.x;
        eq += key == sel.x;
    }
    gt = simd_sum(gt); eq = simd_sum(eq);
    if (lane == 0u) { part[simd] = gt; part[32u + simd] = eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint tg_gt = 0u, tg_eq = 0u;
        for (uint q = 0; q < 32u; q++) { tg_gt += part[q]; tg_eq += part[32u + q]; }
        counts[(row * args.n_tg + tgpig.x) * 2u] = tg_gt;
        counts[(row * args.n_tg + tgpig.x) * 2u + 1u] = tg_eq;
    }
}

kernel void kernel_core_topk_select_write(
        constant ds4_metal_args_core_topk_select & args,
        device const float * scores,
        device const uint * state,
        device const uint * counts,
        device int * selected,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint part[66];
    const uint row = tgpig.y;
    const uint threshold = state[row * 4u], above = state[row * 4u + 1u], wanted = state[row * 4u + 2u];
    uint gt_before = 0u, eq_before = 0u;
    for (uint t = 0; t < tgpig.x; t++) {
        gt_before += counts[(row * args.n_tg + t) * 2u];
        eq_before += counts[(row * args.n_tg + t) * 2u + 1u];
    }
    device const float * s = scores + (ulong)row * args.n;
    device int * out = selected + (ulong)row * args.top_k;
    for (uint j = 0; j < CORE_TOPK_PER_TG / 1024u; j++) {
        const uint i = tgpig.x * CORE_TOPK_PER_TG + j * 1024u + tid;
        const bool live = i < args.n;
        const uint key = live ? core_topk_select_key(s[i]) : 0u;
        const uint gt = live && key > threshold, eq = live && key == threshold;
        const uint gt_x = simd_prefix_exclusive_sum(gt), eq_x = simd_prefix_exclusive_sum(eq);
        if (lane == 31u) { part[simd] = gt_x + gt; part[32u + simd] = eq_x + eq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run_gt = 0u, run_eq = 0u;
            for (uint q = 0; q < 32u; q++) {
                const uint a = part[q], b = part[32u + q];
                part[q] = run_gt; part[32u + q] = run_eq;
                run_gt += a; run_eq += b;
            }
            part[64] = run_gt; part[65] = run_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gt) out[gt_before + part[simd] + gt_x] = (int)i;
        if (eq) {
            const uint r = eq_before + part[32u + simd] + eq_x;
            if (r < wanted) out[above + r] = (int)i;
        }
        gt_before += part[64]; eq_before += part[65];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_core_topk_select_sort(
        constant ds4_metal_args_core_topk_select & args,
        device const float * scores,
        device int * selected,
        threadgroup uint * keys [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint * ids = keys + 2048u;
    device const float * s = scores + (ulong)row * args.n;
    device int * out = selected + (ulong)row * args.top_k;
    for (uint i = tid; i < 2048u; i += 1024u) {
        if (i < args.top_k) {
            const uint id = (uint)out[i];
            keys[i] = core_topk_select_key(s[id]);
            ids[i] = id;
        } else {
            keys[i] = 0u;
            ids[i] = 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2u; k <= 2048u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < 2048u; i += 1024u) {
                const uint o = i ^ j;
                if (o <= i) continue;
                const bool first = keys[i] > keys[o] || (keys[i] == keys[o] && ids[i] < ids[o]);
                if (((i & k) == 0u) != first) {
                    const uint tk = keys[i], ti = ids[i];
                    keys[i] = keys[o]; ids[i] = ids[o];
                    keys[o] = tk; ids[o] = ti;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < args.top_k; i += 1024u) out[i] = (int)ids[i];
}

kernel void kernel_core_topk_select_sort512(
        constant ds4_metal_args_core_topk_select & args,
        device const float * scores,
        device int * selected,
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tk[512], ti[512];
    device const float * s = scores + (ulong)row * args.n;
    device int * out = selected + (ulong)row * args.top_k;
    uint key = 0u, id = 0xffffffffu;
    if (tid < args.top_k) { id = (uint)out[tid]; key = core_topk_select_key(s[id]); }
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint pk, pi;
            if (j < 32u) {
                pk = simd_shuffle_xor(key, (ushort)j);
                pi = simd_shuffle_xor(id, (ushort)j);
            } else {
                tk[tid] = key; ti[tid] = id;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pk = tk[tid ^ j]; pi = ti[tid ^ j];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const bool mine_first = key > pk || (key == pk && id < pi);
            const bool keep_first = ((tid & j) == 0u) == ((tid & k) == 0u);
            if (mine_first != keep_first) { key = pk; id = pi; }
        }
    }
    if (tid < args.top_k) out[tid] = (int)id;
}
