static inline device float *core_row_floats(constant ulong *rows, uint row) {
    return reinterpret_cast<device float *>(rows[row]);
}

static inline device char *core_row_bytes(constant ulong *rows, uint row) {
    return reinterpret_cast<device char *>(rows[row]);
}
