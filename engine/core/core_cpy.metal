struct ds4_metal_args_cpy {
    int64_t  nk0;
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
};

template<typename T0, typename T1>
kernel void kernel_cpy_t_t(
        constant ds4_metal_args_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig[2];
    const int i02 = tgpig[1];
    const int i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tiitg/ntg[0];
    const int iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int64_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int64_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int64_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int64_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device T1 * dst_data = (device T1 *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

    for (int64_t i00 = iw0*ntg[0] + tiitg%ntg[0]; i00 < args.ne00; ) {
        device const T0 * src = (device T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        dst_data[i00] = (T1) src[0];
        break;
    }
}

typedef decltype(kernel_cpy_t_t<float, float>) kernel_cpy_t;

template [[host_name("kernel_cpy_f32_f32")]] kernel kernel_cpy_t kernel_cpy_t_t<float, float>;

template [[host_name("kernel_cpy_f32_f16")]] kernel kernel_cpy_t kernel_cpy_t_t<float, half>;

template [[host_name("kernel_cpy_f16_f32")]] kernel kernel_cpy_t kernel_cpy_t_t<half, float>;

template [[host_name("kernel_cpy_f16_f16")]] kernel kernel_cpy_t kernel_cpy_t_t<half, half>;

kernel void kernel_core_f32_high_half(
        constant uint & n,
        device const uint * src,
        device ushort * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = ushort(src[gid] >> 16);
}

kernel void kernel_core_copy_u32(
        constant uint & n,
        device const uint * src,
        device uint * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

kernel void kernel_core_copy_u4(
        constant uint & n,
        device const uint4 * src,
        device uint4 * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

kernel void kernel_core_high_half_f32(
        constant uint & n,
        device const ushort * src,
        device uint * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = uint(src[gid]) << 16;
}

kernel void kernel_core_f32_to_bf16_rne(
        constant uint & n,
        device const uint * src,
        device ushort * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const uint x = src[gid];
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        dst[gid] = ushort((x >> 16) | 0x0040u);
        return;
    }
    const uint lsb = (x >> 16) & 1u;
    dst[gid] = ushort((x + 0x7FFFu + lsb) >> 16);
}

kernel void kernel_cpy_contig_f32_f16_4(
        constant uint & n,
        device const float * src,
        device       half  * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i = gid * 4u;
    if (i >= n) {
        return;
    }

    const uint remaining = n - i;
    if (remaining >= 4u) {
        const float4 value = float4(((device const packed_float4 *)src)[gid]);
        ((device packed_half4 *)dst)[gid] = packed_half4(half4(value));
        return;
    }

    for (uint lane = 0; lane < remaining; ++lane) {
        dst[i + lane] = half(src[i + lane]);
    }
}

kernel void kernel_cpy_contig_f16_f32_4(
        constant uint & n,
        device const half  * src,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i = gid * 4u;
    if (i >= n) {
        return;
    }

    const uint remaining = n - i;
    if (remaining >= 4u) {
        const half4 value = half4(((device const packed_half4 *)src)[gid]);
        ((device packed_float4 *)dst)[gid] = packed_float4(float4(value));
        return;
    }

    for (uint lane = 0; lane < remaining; ++lane) {
        dst[i + lane] = float(src[i + lane]);
    }
}

kernel void kernel_cpy_contig_f16_f16_bits_4(
        constant uint & n,
        device const ushort * src,
        device       ushort * dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i = gid * 4u;
    if (i >= n) {
        return;
    }

    const uint remaining = n - i;
    if (remaining >= 4u) {
        ((device packed_ushort4 *)dst)[gid] = ((device const packed_ushort4 *)src)[gid];
        return;
    }

    for (uint lane = 0; lane < remaining; ++lane) {
        dst[i + lane] = src[i + lane];
    }
}

struct ds4_cpy_tile_rows_args {
    uint n_total;
    uint width;
    uint ratio;
    uint pos0;
};

kernel void kernel_cpy_tile_rows_f16_f32(
        constant ds4_cpy_tile_rows_args & args,
        device const half  * src,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n_total) return;
    const uint t = gid / args.width;
    const uint e = gid - t * args.width;
    const uint r = (args.pos0 + t) % args.ratio;
    dst[gid] = (float)src[r * args.width + e];
}

kernel void kernel_cpy_tile_rows_f32_f32(
        constant ds4_cpy_tile_rows_args & args,
        device const float * src,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n_total) return;
    const uint t = gid / args.width;
    const uint e = gid - t * args.width;
    const uint r = (args.pos0 + t) % args.ratio;
    dst[gid] = src[r * args.width + e];
}

struct ds4_copy4_args {
    uint32_t n0;
    uint32_t n1;
    uint32_t n2;
    uint32_t n3;
};

kernel void kernel_copy4_f4(
        constant ds4_copy4_args & args,
        device float4       *d0,
        device const float4 *s0,
        device float4       *d1,
        device const float4 *s1,
        device float4       *d2,
        device const float4 *s2,
        device float4       *d3,
        device const float4 *s3,
        uint gid [[thread_position_in_grid]]) {
    uint i = gid;
    if (i < args.n0) { d0[i] = s0[i]; return; }
    i -= args.n0;
    if (i < args.n1) { d1[i] = s1[i]; return; }
    i -= args.n1;
    if (i < args.n2) { d2[i] = s2[i]; return; }
    i -= args.n2;
    if (i < args.n3) { d3[i] = s3[i]; }
}

struct ds4_metal_args_flash_kv_stage_f16 {
    uint raw_cap;
    uint raw_start;
    uint n_raw;
    uint n_comp;
    uint pad_rows;
    uint shared_pad;
    uint comp_format;
};

static inline float4 core_stage_comp4(device const char *comp_src, uint row, uint col, uint format) {
    if (format == 2u) return core_fp4_e4m3_packed_load4((device const uchar *)comp_src + (ulong)row * 288u, col);
    return float4(((device const packed_float4 *)comp_src)[row * 128u + col]);
}

kernel void kernel_core_flash_kv_stage_f16(
        constant ds4_metal_args_flash_kv_stage_f16 & args,
        device const char * raw_src,
        device const char * comp_src,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        uint gid [[thread_position_in_grid]]) {
    constexpr uint row_vecs = 128;
    const uint raw_vecs = args.n_raw * row_vecs;
    const uint n_keys = args.n_raw + args.n_comp;
    const uint total_vecs = n_keys * row_vecs;

    if (gid < raw_vecs) {
        const uint logical_row = gid >> 7;
        const uint col = gid & 127u;
        uint physical_row = args.raw_start + logical_row;
        if (physical_row >= args.raw_cap) {
            physical_row -= args.raw_cap;
        }
        device const packed_float4 *raw =
            (device const packed_float4 *)raw_src;
        device packed_half4 *dst_half = (device packed_half4 *)dst;
        const float4 value =
            float4(raw[physical_row * row_vecs + col]);
        dst_half[gid] = packed_half4(half4(value));
        return;
    }

    if (gid < total_vecs) {
        device const packed_ushort4 *comp =
            (device const packed_ushort4 *)comp_src;
        device packed_ushort4 *dst_bits = (device packed_ushort4 *)dst;
        dst_bits[gid] = comp[gid - raw_vecs];
        return;
    }

    const uint pad_rows = args.pad_rows;
    const uint pad_vecs = pad_rows * row_vecs;
    uint pad_gid = gid - total_vecs;
    if (pad_gid < pad_vecs) {
        const uint row = pad_gid >> 7;
        const uint col = pad_gid & 127u;
        const uint valid_rows = n_keys % pad_rows;
        device packed_half4 *pad_half = (device packed_half4 *)pad_dst;
        device packed_ushort4 *pad_bits = (device packed_ushort4 *)pad_dst;
        if (row >= valid_rows) {
            const packed_half4 zero = packed_half4(half4(0.0h));
            pad_half[pad_gid] = zero;
            if (!args.shared_pad) {
                pad_half[pad_vecs + pad_gid] = zero;
            }
            return;
        }

        const uint logical_row = n_keys - valid_rows + row;
        if (logical_row < args.n_raw) {
            uint physical_row = args.raw_start + logical_row;
            if (physical_row >= args.raw_cap) {
                physical_row -= args.raw_cap;
            }
            device const packed_float4 *raw =
                (device const packed_float4 *)raw_src;
            const float4 value =
                float4(raw[physical_row * row_vecs + col]);
            const packed_half4 value_half = packed_half4(half4(value));
            pad_half[pad_gid] = value_half;
            if (!args.shared_pad) {
                pad_half[pad_vecs + pad_gid] = value_half;
            }
        } else {
            device const packed_ushort4 *comp =
                (device const packed_ushort4 *)comp_src;
            const packed_ushort4 value_bits =
                comp[(logical_row - args.n_raw) * row_vecs + col];
            pad_bits[pad_gid] = value_bits;
            if (!args.shared_pad) {
                pad_bits[pad_vecs + pad_gid] = value_bits;
            }
        }
        return;
    }

    pad_gid -= pad_vecs;
    if (pad_gid < pad_rows) {
        const uint valid_rows = n_keys % pad_rows;
        device const ushort *mask_bits = (device const ushort *)mask_src;
        device ushort *pad_mask_bits =
            (device ushort *)pad_dst + 2u * pad_vecs * 4u;
        pad_mask_bits[pad_gid] = pad_gid < valid_rows
            ? mask_bits[n_keys - valid_rows + pad_gid]
            : 0xfbffu;
    }
}

struct ds4_metal_args_flash_kv_stage_f16_rows {
    uint raw_cap;
    uint pos0;
    uint n_raw;
    uint n_comp;
    uint pad_rows;
    uint shared_pad;
    uint rows;
    uint ids_stride;
    uint comp_format;
};

kernel void kernel_core_flash_kv_stage_gather_f16_rows(
        constant ds4_metal_args_flash_kv_stage_f16_rows & args,
        device const char * raw_src,
        device const char * comp_src,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        device const int32_t * comp_ids,
        device const char * fresh_src,
        uint2 gid2 [[thread_position_in_grid]]) {
    constexpr uint row_vecs = 128;
    const uint gid = gid2.x, vrow = gid2.y;
    const uint n_keys = args.n_raw + args.n_comp;
    const uint total_vecs = n_keys * row_vecs;
    const uint pos = args.pos0 + vrow;
    const uint raw_start = (pos + 1u - args.n_raw) % args.raw_cap;
    const uint fresh0 = args.n_raw - (vrow + 1u);
    device const packed_float4 *raw = (device const packed_float4 *)raw_src;
    device const packed_float4 *fresh = (device const packed_float4 *)fresh_src;
    device const int32_t *ids = comp_ids + (ulong)vrow * args.ids_stride;

    if (gid < total_vecs) {
        const uint logical_row = gid >> 7;
        const uint col = gid & 127u;
        float4 value;
        if (logical_row < args.n_raw) {
            if (logical_row >= fresh0) {
                value = float4(fresh[(logical_row - fresh0) * row_vecs + col]);
            } else {
                uint physical_row = raw_start + logical_row;
                if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
                value = float4(raw[physical_row * row_vecs + col]);
            }
        } else {
            value = core_stage_comp4(comp_src, (uint)ids[logical_row - args.n_raw], col, args.comp_format);
        }
        ((device packed_half4 *)dst)[(ulong)vrow * total_vecs + gid] = packed_half4(half4(value));
        return;
    }

    const uint pad_rows = args.pad_rows;
    const uint pad_vecs = pad_rows * row_vecs;
    uint pad_gid = gid - total_vecs;
    if (pad_gid < pad_vecs) {
        const uint prow = pad_gid >> 7;
        const uint col = pad_gid & 127u;
        const uint valid_rows = n_keys % pad_rows;
        device packed_half4 *pad_half = (device packed_half4 *)pad_dst;
        packed_half4 value_half = packed_half4(half4(0.0h));
        if (prow < valid_rows) {
            const uint logical_row = n_keys - valid_rows + prow;
            float4 value;
            if (logical_row < args.n_raw) {
                if (logical_row >= fresh0) {
                    value = float4(fresh[(logical_row - fresh0) * row_vecs + col]);
                } else {
                    uint physical_row = raw_start + logical_row;
                    if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
                    value = float4(raw[physical_row * row_vecs + col]);
                }
            } else {
                value = core_stage_comp4(comp_src, (uint)ids[logical_row - args.n_raw], col, args.comp_format);
            }
            value_half = packed_half4(half4(value));
        }
        pad_half[(ulong)vrow * pad_vecs + pad_gid] = value_half;
        if (!args.shared_pad) pad_half[(ulong)(args.rows + vrow) * pad_vecs + pad_gid] = value_half;
        return;
    }

    pad_gid -= pad_vecs;
    if (pad_gid < pad_rows) {
        const uint valid_rows = n_keys % pad_rows;
        device const ushort *mask_bits = (device const ushort *)mask_src;
        device ushort *pad_mask_bits =
            (device ushort *)pad_dst + 2u * (ulong)args.rows * pad_vecs * 4u + (ulong)vrow * pad_rows;
        pad_mask_bits[pad_gid] = pad_gid < valid_rows
            ? mask_bits[n_keys - valid_rows + pad_gid]
            : 0xfbffu;
    }
}

struct ds4_metal_args_flash_kv_stage_span_f16_rows {
    uint raw_cap;
    uint raw_start;
    uint n_raw;
    uint n_block;
    uint pad_rows;
    uint shared_pad;
    uint copies;
};

kernel void kernel_core_flash_kv_stage_span_f16_rows(
        constant ds4_metal_args_flash_kv_stage_span_f16_rows & args,
        device const char * raw_src,
        device const char * block_src,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        uint2 gid2 [[thread_position_in_grid]]) {
    constexpr uint row_vecs = 128;
    const uint gid = gid2.x, copy = gid2.y;
    const uint n_keys = args.n_raw + args.n_block;
    const uint total_vecs = n_keys * row_vecs;
    device const packed_float4 *raw = (device const packed_float4 *)raw_src;
    device const packed_float4 *block = (device const packed_float4 *)block_src;

    if (gid < total_vecs) {
        const uint logical_row = gid >> 7;
        const uint col = gid & 127u;
        float4 value;
        if (logical_row < args.n_raw) {
            uint physical_row = args.raw_start + logical_row;
            if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
            value = float4(raw[physical_row * row_vecs + col]);
        } else {
            value = float4(block[(logical_row - args.n_raw) * row_vecs + col]);
        }
        ((device packed_half4 *)dst)[(ulong)copy * total_vecs + gid] = packed_half4(half4(value));
        return;
    }

    const uint pad_rows = args.pad_rows;
    const uint pad_vecs = pad_rows * row_vecs;
    uint pad_gid = gid - total_vecs;
    if (pad_gid < pad_vecs) {
        const uint prow = pad_gid >> 7;
        const uint col = pad_gid & 127u;
        const uint valid_rows = n_keys % pad_rows;
        device packed_half4 *pad_half = (device packed_half4 *)pad_dst;
        packed_half4 value_half = packed_half4(half4(0.0h));
        if (prow < valid_rows) {
            const uint logical_row = n_keys - valid_rows + prow;
            float4 value;
            if (logical_row < args.n_raw) {
                uint physical_row = args.raw_start + logical_row;
                if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
                value = float4(raw[physical_row * row_vecs + col]);
            } else {
                value = float4(block[(logical_row - args.n_raw) * row_vecs + col]);
            }
            value_half = packed_half4(half4(value));
        }
        pad_half[(ulong)copy * pad_vecs + pad_gid] = value_half;
        if (!args.shared_pad) pad_half[(ulong)(args.copies + copy) * pad_vecs + pad_gid] = value_half;
        return;
    }

    pad_gid -= pad_vecs;
    if (pad_gid < pad_rows) {
        const uint valid_rows = n_keys % pad_rows;
        device const ushort *mask_bits = (device const ushort *)mask_src;
        device ushort *pad_mask_bits =
            (device ushort *)pad_dst + 2u * (ulong)args.copies * pad_vecs * 4u + (ulong)copy * pad_rows;
        pad_mask_bits[pad_gid] = pad_gid < valid_rows
            ? mask_bits[n_keys - valid_rows + pad_gid]
            : 0xfbffu;
    }
}

static __attribute__((noinline)) void core_flash_kv_stage_gather_row(
        constant ds4_metal_args_flash_kv_stage_f16 & args,
        device const char * raw_src,
        device const char * comp_src,
        device       char * dst,
        device const char * mask_src,
        device packed_half4 * pad_k,
        device packed_half4 * pad_v,
        device ushort * pad_mask,
        device const int32_t * comp_ids,
        uint gid) {
    constexpr uint row_vecs = 128;
    const uint raw_vecs = args.n_raw * row_vecs;
    const uint n_keys = args.n_raw + args.n_comp;
    const uint total_vecs = n_keys * row_vecs;
    device const packed_float4 *raw = (device const packed_float4 *)raw_src;

    if (gid < total_vecs) {
        const uint logical_row = gid >> 7;
        const uint col = gid & 127u;
        float4 value;
        if (logical_row < args.n_raw) {
            uint physical_row = args.raw_start + logical_row;
            if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
            value = float4(raw[physical_row * row_vecs + col]);
        } else {
            value = core_stage_comp4(comp_src, (uint)comp_ids[logical_row - args.n_raw], col, args.comp_format);
        }
        ((device packed_half4 *)dst)[gid] = packed_half4(half4(value));
        return;
    }

    const uint pad_rows = args.pad_rows;
    const uint pad_vecs = pad_rows * row_vecs;
    uint pad_gid = gid - total_vecs;
    if (pad_gid < pad_vecs) {
        const uint row = pad_gid >> 7;
        const uint col = pad_gid & 127u;
        const uint valid_rows = n_keys % pad_rows;
        packed_half4 value_half = packed_half4(half4(0.0h));
        if (row < valid_rows) {
            const uint logical_row = n_keys - valid_rows + row;
            float4 value;
            if (logical_row < args.n_raw) {
                uint physical_row = args.raw_start + logical_row;
                if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
                value = float4(raw[physical_row * row_vecs + col]);
            } else {
                value = core_stage_comp4(comp_src, (uint)comp_ids[logical_row - args.n_raw], col, args.comp_format);
            }
            value_half = packed_half4(half4(value));
        }
        pad_k[pad_gid] = value_half;
        if (!args.shared_pad) pad_v[pad_gid] = value_half;
        return;
    }

    pad_gid -= pad_vecs;
    if (pad_gid < pad_rows) {
        const uint valid_rows = n_keys % pad_rows;
        device const ushort *mask_bits = (device const ushort *)mask_src;
        pad_mask[pad_gid] = pad_gid < valid_rows
            ? mask_bits[n_keys - valid_rows + pad_gid]
            : 0xfbffu;
    }
}

kernel void kernel_core_flash_kv_stage_gather_f16(
        constant ds4_metal_args_flash_kv_stage_f16 & args,
        device const char * raw_src,
        device const char * comp_src,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        device const int32_t * comp_ids,
        uint gid [[thread_position_in_grid]]) {
    const uint pad_vecs = args.pad_rows * 128u;
    device packed_half4 *pad_half = (device packed_half4 *)pad_dst;
    core_flash_kv_stage_gather_row(args, raw_src, comp_src, dst, mask_src, pad_half, pad_half + pad_vecs,
                                   (device ushort *)pad_dst + 2u * pad_vecs * 4u, comp_ids, gid);
}

struct ds4_metal_args_flash_kv_stage_session {
    ds4_metal_args_flash_kv_stage_f16 stage;
    uint group_rows;
    uint slot;
    uint q_vecs;
    uint q_row;
    ulong kv_off;
    ulong pad_off;
    ulong q_off;
};

kernel void kernel_core_flash_kv_stage_gather_f16_sessions(
        constant ds4_metal_args_flash_kv_stage_session * sessions,
        constant ulong * raws,
        constant ulong * comps,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        constant ulong * ids,
        device const char * q,
        device       char * q_dst,
        uint2 gid2 [[thread_position_in_grid]]) {
    const uint row = gid2.y, gid = gid2.x;
    constant ds4_metal_args_flash_kv_stage_session &a = sessions[row];
    if (gid < a.q_vecs)
        ((device float4 *)(q_dst + a.q_off))[gid] = ((device const float4 *)q)[(ulong)a.q_row * a.q_vecs + gid];
    const uint pad_vecs = a.stage.pad_rows * 128u;
    device char *pad = pad_dst + a.pad_off;
    device packed_half4 *pad_half = (device packed_half4 *)pad;
    core_flash_kv_stage_gather_row(a.stage, core_row_bytes(raws, row), core_row_bytes(comps, row), dst + a.kv_off,
                                   mask_src, pad_half + (ulong)a.slot * pad_vecs,
                                   pad_half + (ulong)(a.group_rows + a.slot) * pad_vecs,
                                   (device ushort *)pad + 2u * (ulong)a.group_rows * pad_vecs * 4u +
                                       (ulong)a.slot * a.stage.pad_rows,
                                   (device const int32_t *)core_row_bytes(ids, row), gid);
}

struct ds4_metal_args_flash_kv_stage_gather_block_f16 {
    uint raw_cap;
    uint raw_start;
    uint n_raw;
    uint n_comp;
    uint n_block;
    uint pad_rows;
    uint shared_pad;
    uint comp_format;
    uint write_ctx;
};

static inline float4 core_stage_gather_block4(
        constant ds4_metal_args_flash_kv_stage_gather_block_f16 & args,
        device const packed_float4 * raw,
        device const char * comp_src,
        device const int32_t * comp_ids,
        device const packed_float4 * block,
        uint logical_row,
        uint col) {
    constexpr uint row_vecs = 128;
    if (logical_row < args.n_raw) {
        uint physical_row = args.raw_start + logical_row;
        if (physical_row >= args.raw_cap) physical_row -= args.raw_cap;
        return float4(raw[physical_row * row_vecs + col]);
    }
    const uint n_ctx = args.n_raw + args.n_comp;
    if (logical_row < n_ctx) {
        return core_stage_comp4(comp_src, (uint)comp_ids[logical_row - args.n_raw], col, args.comp_format);
    }
    return float4(block[(logical_row - n_ctx) * row_vecs + col]);
}

kernel void kernel_core_flash_kv_stage_gather_block_f16(
        constant ds4_metal_args_flash_kv_stage_gather_block_f16 & args,
        device const char * raw_src,
        device const char * comp_src,
        device const int32_t * comp_ids,
        device const char * block_src,
        device       char * dst,
        device const char * mask_src,
        device       char * pad_dst,
        device       char * ctx_dst,
        uint gid [[thread_position_in_grid]]) {
    constexpr uint row_vecs = 128;
    const uint n_ctx = args.n_raw + args.n_comp;
    const uint n_keys = n_ctx + args.n_block;
    const uint total_vecs = n_keys * row_vecs;
    device const packed_float4 *raw = (device const packed_float4 *)raw_src;
    device const packed_float4 *block = (device const packed_float4 *)block_src;

    if (gid < total_vecs) {
        const uint logical_row = gid >> 7;
        const uint col = gid & 127u;
        const packed_half4 h = packed_half4(half4(core_stage_gather_block4(
            args, raw, comp_src, comp_ids, block, logical_row, col)));
        ((device packed_half4 *)dst)[gid] = h;
        if (args.write_ctx && logical_row < n_ctx) ((device packed_half4 *)ctx_dst)[gid] = h;
        return;
    }

    const uint pad_rows = args.pad_rows;
    const uint pad_vecs = pad_rows * row_vecs;
    uint pad_gid = gid - total_vecs;
    if (pad_gid < pad_vecs) {
        const uint prow = pad_gid >> 7;
        const uint col = pad_gid & 127u;
        const uint valid_rows = n_keys % pad_rows;
        device packed_half4 *pad_half = (device packed_half4 *)pad_dst;
        packed_half4 value_half = packed_half4(half4(0.0h));
        if (prow < valid_rows) {
            const uint logical_row = n_keys - valid_rows + prow;
            value_half = packed_half4(half4(core_stage_gather_block4(
                args, raw, comp_src, comp_ids, block, logical_row, col)));
        }
        pad_half[pad_gid] = value_half;
        if (!args.shared_pad) pad_half[pad_vecs + pad_gid] = value_half;
        return;
    }

    pad_gid -= pad_vecs;
    if (pad_gid < pad_rows) {
        const uint valid_rows = n_keys % pad_rows;
        device const ushort *mask_bits = (device const ushort *)mask_src;
        device ushort *pad_mask_bits = (device ushort *)pad_dst + 2u * pad_vecs * 4u;
        pad_mask_bits[pad_gid] = pad_gid < valid_rows
            ? mask_bits[n_keys - valid_rows + pad_gid]
            : 0xfbffu;
    }
}
