#define DS4_ROUND_POS0       0u
#define DS4_ROUND_ROWS       1u
#define DS4_ROUND_KEPT       2u
#define DS4_ROUND_NEXT       3u
#define DS4_ROUND_DRAFT_ROW  4u
#define DS4_ROUND_SEQ        5u
#define DS4_ROUND_TOKENS     8u
#define DS4_ROUND_ARGMAX     24u
#define DS4_ROUND_MAX_ROWS   16u
#define DS4_ROUND_RING_WORDS 18u

struct ds4_metal_args_core_round_accept {
    uint32_t n_stops;
    uint32_t ring_slots;
};

kernel void kernel_core_round_accept(
        constant ds4_metal_args_core_round_accept &args,
        device uint *arena,
        device const int *stops,
        device uint *ring,
        uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    device int *tokens = (device int *)(arena + DS4_ROUND_TOKENS);
    device const int *argmax = (device const int *)(arena + DS4_ROUND_ARGMAX);
    const uint rows = min(arena[DS4_ROUND_ROWS], DS4_ROUND_MAX_ROWS);
    uint kept = rows;
    for (uint r = 0; r < rows; r++) {
        bool stop = false;
        if (r + 1u < rows)
            for (uint s = 0; s < args.n_stops; s++) stop = stop || tokens[r + 1u] == stops[s];
        if (r + 1u == rows || argmax[r] != tokens[r + 1u] || stop) { kept = r + 1u; break; }
    }
    if (kept == 0u) kept = 1u;
    const int next = argmax[kept - 1u];
    const uint seq = arena[DS4_ROUND_SEQ];
    if (args.ring_slots) {
        device uint *slot = ring + (ulong)(seq % args.ring_slots) * DS4_ROUND_RING_WORDS;
        slot[0] = kept;
        slot[1] = (uint)next;
        for (uint r = 0; r < kept; r++) slot[2u + r] = (uint)tokens[r];
    }
    arena[DS4_ROUND_KEPT] = kept;
    arena[DS4_ROUND_NEXT] = (uint)next;
    arena[DS4_ROUND_DRAFT_ROW] = kept - 1u;
    arena[DS4_ROUND_POS0] = arena[DS4_ROUND_POS0] + kept;
    arena[DS4_ROUND_SEQ] = seq + 1u;
}
