# Metal on Apple Silicon (Metal 4, M5 NAX & MPP Reference)

Build with `make` inside `engine/` (requires Xcode / Command Line Tools on Apple Silicon macOS).

## Installed Apple SDK Headers (Authoritative Reference on Disk)

Do not guess Metal 4 or `MetalPerformancePrimitives` (MPP) signatures, descriptors, or barrier semantics; read the installed SDK headers directly:

- **Metal 4 Objective-C host APIs:** `$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal.framework/Headers/MTL4*.h`
  - `MTL4CommandQueue.h`: `MTL4CommandQueue`, `commit:count:`, `commit:count:options:`.
  - `MTL4CommandBuffer.h`, `MTL4CommandAllocator.h`, `MTLResidencySet.h`: `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTLResidencySet`.
  - `MTL4ComputeCommandEncoder.h`: `MTL4ComputeCommandEncoder`, `setArgumentTable:`, `dispatchThreads:threadsPerThreadgroup:`, `dispatchThreadgroups:threadsPerThreadgroup:`, indirect dispatch variants.
  - `MTL4CommandEncoder.h`: explicit barriers (`barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`, `barrierAfterQueueStages:beforeStages:visibilityOptions:`, `barrierAfterStages:beforeQueueStages:visibilityOptions:`).
  - `MTL4ArgumentTable.h`, `MTL4Counters.h`, `MTL4Compiler.h`.
- **Metal Performance Primitives (Apple10 / M5 Neural Accelerators, NAX):**
  - `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers/`
  - `MetalPerformancePrimitives.h`, `MPPTensorOpsMatMul2d.h`, `MPPTensorOpsConvolution2d.h`.

## Apple Silicon GPU Hardware Reference

- **Execution geometry:** SIMD width is `32` threads/simdgroup; max threadgroup memory is `32 KiB`; max threads per threadgroup is `1,024`.
- **Published peak unified memory bandwidth (`GB/s`, `10^9 B/s`, unambiguous SKUs matching `scripts/gate_reach.py`):**
  - `Apple M5 Ultra`: `1,228.8 GB/s`
  - `Apple M5 Max`: `614.4 GB/s`
  - `Apple M3 Ultra`: `819.2 GB/s`
  - `Apple M2 Ultra` / `Apple M1 Ultra`: `800.0 GB/s`
  - `Apple M2 Max` / `Apple M1 Max`: `400.0 GB/s`
  - Chips with multiple memory-bus SKUs under one `chipId` (such as M3 Max and M4 Max) are not hardcoded; verify against the specific SKU.

## Metal 4 & MPP (`mpp::tensor_ops::matmul2d`) Rules in `engine/`

- **Runtime feature detection (`engine/ds4_metal.m`):** `ds4_gpu_detect_metal4_features()` checks `macOS 26.0+`, `MTLGPUFamilyMetal4`, `newMTL4CommandQueue`, `MTLGPUFamilyApple10`, and compiles a tensor probe (`ds4_gpu_compile_tensor_probe()`). Setting `DS4_METAL_DISABLE_METAL4=1` forces the Metal 3 fallback; every kernel path must pass parity and NaN-poisoned tests under both Metal 4/NAX and `DS4_METAL_DISABLE_METAL4=1`.
- **Shader guards and includes:**
  - Guard `engine/` MPP shaders with `#ifdef DS4_METAL_HAS_TENSOR` (injected by `engine/ds4_metal.m` only when `g_metal4_tensor_api_enabled` is true and omitted under `DS4_METAL_DISABLE_METAL4=1`; `engine/ds4_metal.m` already supplies `<metal_tensor>`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, and `using namespace mpp::tensor_ops;` under `#ifdef DS4_METAL_HAS_TENSOR`). Standalone shaders compiled outside `ds4_metal.m` include `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` directly (which internally guards on `__METAL_VERSION__` and `__HAVE_TENSOR__`).
- **`matmul2d_descriptor` and execution scopes (`MPPTensorOpsMatMul2d.h`):**
  - `mpp::tensor_ops::matmul2d_descriptor(m, n, k, transpose_left, transpose_right, relaxed_precision, mode)` where `k` defaults to `metal::dynamic_extent` and `mode` is `matmul2d_descriptor::mode::multiply` or `matmul2d_descriptor::mode::multiply_accumulate`.
  - `Scope` template argument: `metal::execution_simdgroup` (`32` threads) or `metal::execution_simdgroups<N>` (whole threadgroup of `N` simdgroups; dispatching a mismatched simdgroup count is undefined behavior). Entry to `run()` must be execution-scope uniform.
- **Cooperative tensors (register-resident chaining):**
  - `get_destination_cooperative_tensor`, `get_left_input_cooperative_tensor`, `get_right_input_cooperative_tensor`, and row/column reduction destination tensors keep intermediate tiles in thread-private registers.
  - Adjacent `matmul2d` ops can chain directly in registers via `op2.get_left_input_cooperative_tensor<...>(dest)` without round-tripping through device memory.
  - `matmul2d_cooperative_tensor_layout::linear` (each thread owns whole contiguous rows) requires macOS deployment target `27.3+`, `execution_simdgroup`, and `M` a multiple of `32`; use default `automatic` layout on earlier macOS versions.

## Command Encoders, Barriers & Memory Visibility

- **Metal 3 encoders (`engine/ds4_metal.m`):** Default `computeCommandEncoder` uses `MTLDispatchTypeSerial` (every dispatch serializes sequentially). Concurrent encoding uses `MTLDispatchTypeConcurrent` paired with explicit `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` (see `ds4_gpu_set_verify_concurrent`).
- **Metal 4 encoders (`MTL4ComputeCommandEncoder`):** Dispatches run concurrently by default; synchronize explicitly with `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:` (intra-pass) or queue-stage barriers across encoders.
- **Cross-threadgroup visibility (MSL 4.8):** Threadgroup scheduling order is undefined on Metal. Any device buffer written by one threadgroup and read by another within a dispatch or across concurrent dispatches requires `coherent(device)` or atomic operations (`engine/docs/SHARED_GPU_LAYER.md`).
- **Fast-math & NaN safety:** `ds4` compiles shaders with fast-math enabled by default; never rely on `isnan`/`isinf` or `0 * NaN` in sliding-window or unwritten KV slots. Explicitly bound valid counts and test on NaN-poisoned buffers.
- **NAX vs GEMV crossover:** Small-row NAX or 8-warp dispatches can regress occupancy and memory bandwidth compared to 4-warp GEMV on single-token decode (`T=1`). Keep compute-bound prefill on NAX and validate any decode kernel crossover with rotated buffers larger than SLC (`engine/docs/PERFORMANCE.md`).

## Memory Sizing & Limits

- Whole-model Metal execution maps weights lazily via `mmap` and sizes budgets from `iogpu.wired_limit_mb` (falling back to 70% of physical RAM when unset).
- Multi-Mac runs scale from `N = 2` up to 8 ranks (`--tp-workers N`; see `engine/docs/DISTRIBUTED.md`).
- `--power` duty-cycle throttling is unsupported on DeepSeek V4.1, GLM-5.3, and Qwen3.8.
- Download release models with `engine/download_model.sh --list-tsv` (`engine/docs/MODELS.md`) and run them through the installed Jucee app (`CONTRIBUTING.md`).
