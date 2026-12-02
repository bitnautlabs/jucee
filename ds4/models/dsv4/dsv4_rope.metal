

kernel void kernel_dsv4_kv_rope_fp8_store_f32(
        constant ds4_metal_args_core_kv_fp8_store & args,
        constant ds4_metal_args_core_rope_affine_pair & rope,
        device        float * kv,
        device        float * raw_cache,
        threadgroup   float * scratch [[threadgroup(0)]],
        uint tid [[thread_index_in_threadgroup]]) {
    {
        const int rope_n_nope = rope.head_dim - rope.n_dims;
        if (rope_n_nope < 0) {
            return;
        }
        ds4_rope_tail_pair_affine_row(rope,
                                      (device const char *)kv,
                                      (device char *)kv,
                                      rope_n_nope,
                                      rope.pos0,
                                      tid,
                                      64u);
    }
    threadgroup_barrier(mem_flags::mem_device_and_threadgroup);
    {

    const int head_dim = args.head_dim;
    const int n_rot = args.n_rot;
    const int n_nope = head_dim - n_rot;
    if (head_dim <= 0 || n_rot < 0 || n_nope < 0 || tid >= 64) {
        return;
    }

    device float * raw = raw_cache + (int64_t)args.raw_row * head_dim;

    for (int off = 0; off < n_nope; off += 64) {
        float v = 0.0f;
        if (off + (int)tid < n_nope) {
            v = kv[off + tid];
            scratch[tid] = abs(v);
        } else {
            scratch[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) {
                scratch[tid] = max(scratch[tid], scratch[tid + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float amax = max(scratch[0], 1.0e-4f);
        const float fp8_scale = exp2(ceil(log2(amax / 448.0f)));
        if (off + (int)tid < n_nope) {
            const float q = core_e4m3fn_dequant(clamp(v / fp8_scale, -448.0f, 448.0f)) * fp8_scale;
            kv[off + tid] = q;
#ifdef DS4_METAL_KV_RAW_F32
            raw[off + tid] = q;
#else
            raw[off + tid] = (float)((half)q);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = n_nope + tid; i < head_dim; i += 64) {
#ifdef DS4_METAL_KV_RAW_F32
        raw[i] = kv[i];
#else
        raw[i] = (float)((half)kv[i]);
#endif
    }
    }
}

struct ds4_metal_args_dsv4_comp_finalize {
    ds4_metal_args_core_rope_affine_pair rope;
    float    rms_eps;
    uint32_t pad0;
};

/* layer: own: V4's compressor: its compressed row's finalize */
kernel void kernel_dsv4_comp_row_finalize_f32(
        constant ds4_metal_args_dsv4_comp_finalize & args [[buffer(0)]],
        device       float * attn_row     [[buffer(1)]],
        device const float * attn_norm_w  [[buffer(2)]],
        device       char  * attn_cache   [[buffer(3)]],
        device       float * index_row    [[buffer(4)]],
        device const float * index_norm_w [[buffer(5)]],
        device       float * attn_state_kv    [[buffer(6)]],
        device       float * attn_state_score [[buffer(7)]],
        device       float * index_state_kv    [[buffer(8)]],
        device       float * index_state_score [[buffer(9)]],
        threadgroup  float * shmem        [[threadgroup(0)]],
        uint  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constant ds4_metal_args_core_rope_affine_pair & rope_args = args.rope;

    if (tgpig == 0) {
        {
            device float4 * y4 = (device float4 *)attn_row;
            device const float4 * x4 = (device const float4 *)attn_row;
            device const float4 * w4 = (device const float4 *)attn_norm_w;
            if (sgitg == 0) {
                shmem[tiisg] = 0.0f;
            }
            float sumf = 0.0f;
            if (tiitg < 128) {
                sumf = dot(x4[tiitg], x4[tiitg]);
            }
            sumf = simd_sum(sumf);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg < 128 && tiisg == 0) {
                shmem[sgitg] = sumf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = 0.0f;
            if (tiitg < 128) {
                total = simd_sum(shmem[tiisg]);
            }
            const float mean  = total / 512.0f;
            const float scale = 1.0f/sqrt(mean + args.rms_eps);
            if (tiitg < 128) {
                y4[tiitg] = (x4[tiitg]*scale)*w4[tiitg];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        ds4_rope_tail_pair_affine_row(rope_args,
                                      (device const char *)attn_row,
                                      (device char *)attn_row,
                                      512 - rope_args.n_dims,
                                      rope_args.pos0,
                                      tiitg,
                                      64u);
        threadgroup_barrier(mem_flags::mem_device);
        for (int off = 0; off < 512 - rope_args.n_dims; off += 64) {
            float v = 0.0f;
            if (tiitg < 64) {
                v = attn_row[off + tiitg];
                shmem[tiitg] = abs(v);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 32; stride > 0; stride >>= 1) {
                if (tiitg < stride) {
                    shmem[tiitg] = max(shmem[tiitg], shmem[tiitg + stride]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float amax = max(shmem[0], 1.0e-4f);
            const float scale = exp2(ceil(log2(amax / 448.0f)));
            if (tiitg < 64) {
                const float q = core_e4m3fn_dequant(clamp(v / scale, -448.0f, 448.0f)) * scale;
                attn_row[off + tiitg] = q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiitg < 128) {
            device const float4 * x4 = (device const float4 *)attn_row;
            device half4 * o4 = (device half4 *)attn_cache;
            const float4 v = x4[tiitg];
            o4[tiitg] = half4(v);
        }
        return;
    }

    if (tgpig >= 2u) {
        const uint gid = (tgpig - 2u) * 256u + tiitg;
        const uint n0 = 4u * 1024u;
        if (gid < n0) {
            attn_state_kv[gid] = attn_state_kv[n0 + gid];
            attn_state_score[gid] = attn_state_score[n0 + gid];
            return;
        }
        const uint gid1 = gid - n0;
        const uint n1 = 4u * 256u;
        if (gid1 >= n1) return;
        index_state_kv[gid1] = index_state_kv[n1 + gid1];
        index_state_score[gid1] = index_state_score[n1 + gid1];
        return;
    }

    {
        device float4 * y4 = (device float4 *)index_row;
        device const float4 * x4 = (device const float4 *)index_row;
        device const float4 * w4 = (device const float4 *)index_norm_w;
        if (sgitg == 0) {
            shmem[tiisg] = 0.0f;
        }
        float sumf = 0.0f;
        if (tiitg < 32) {
            sumf = dot(x4[tiitg], x4[tiitg]);
        }
        sumf = simd_sum(sumf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            shmem[sgitg] = sumf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        if (tiitg < 32) {
            total = simd_sum(shmem[tiisg]);
        }
        const float mean  = total / 128.0f;
        const float scale = 1.0f/sqrt(mean + args.rms_eps);
        if (tiitg < 32) {
            y4[tiitg] = (x4[tiitg]*scale)*w4[tiitg];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    ds4_rope_tail_pair_affine_row(rope_args,
                                  (device const char *)index_row,
                                  (device char *)index_row,
                                  128 - rope_args.n_dims,
                                  rope_args.pos0,
                                  tiitg,
                                  64u);
    threadgroup_barrier(mem_flags::mem_device);
    {
        threadgroup float *vals = shmem;
        threadgroup float *absbuf = shmem + 128;
        if (tiitg < 128) {
            vals[tiitg] = index_row[tiitg];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 1u; stride < 128u; stride <<= 1u) {
            if (tiitg < 128 && (tiitg & stride) == 0u) {
                const uint base = (tiitg & ~(2u * stride - 1u)) + (tiitg & (stride - 1u));
                const float a = vals[base];
                const float b = vals[base + stride];
                vals[base] = a + b;
                vals[base + stride] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float v = 0.0f;
        if (tiitg < 128) {
            v = vals[tiitg] * 0.08838834764831845f;
            absbuf[tiitg] = abs(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint block = tiitg >> 5u;
        const uint lane = tiitg & 31u;
        const uint block_base = block * 32u;
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            if (tiitg < 128 && lane < stride) {
                absbuf[block_base + lane] = max(absbuf[block_base + lane],
                                                absbuf[block_base + lane + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tiitg < 128) {
            const float amax = max(absbuf[block_base], 7.052966104933725e-38f);
            const float scale = exp2(ceil(log2(amax / 6.0f)));
            index_row[tiitg] = core_e2m1fn_dequant(clamp(v / scale, -6.0f, 6.0f)) * scale;
        }
    }
}
