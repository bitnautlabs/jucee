CC ?= cc
UNAME_S := $(shell uname -s)

ifneq ($(UNAME_S),Darwin)
$(error the engine builds on macOS (Metal on Apple Silicon) only; this is $(UNAME_S))
endif

ifneq ($(filter test test-% %-acceptance %-verify-depth,$(MAKECMDGOALS)),)
GPU_BUSY := $(shell ../scripts/gpu-test-guard.sh)
ifneq ($(GPU_BUSY),)
$(error $(GPU_BUSY))
endif
endif

NATIVE_CPU_FLAG ?= -mcpu=native
SAMPLING_TEST := tests/test_sampling
GLM53_KDA_TEST := tests/test_glm53_kda
QWEN4_KERNEL_TEST := tests/test_qwen4_kernels

MACOS_MIN ?= 15.0
DEBUG_FLAGS ?= -g
CFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -mmacosx-version-min=$(MACOS_MIN) -Wall -Wextra -std=c99 -I.
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -mmacosx-version-min=$(MACOS_MIN) -Wall -Wextra -fobjc-arc -I.
QUALITY_CFLAGS ?= -O3 $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -mmacosx-version-min=$(MACOS_MIN) -Wall -Wextra -std=c11

BUILD_FLAGS_STAMP := .build-flags
BUILD_FLAGS = $(CC) | $(CFLAGS) | $(OBJCFLAGS) | $(QUALITY_CFLAGS)
MAKE_FLAG_LETTERS := $(patsubst -%,%,$(firstword $(filter-out --% %=%,$(MAKEFLAGS))))
ifeq ($(findstring n,$(MAKE_FLAG_LETTERS))$(findstring q,$(MAKE_FLAG_LETTERS))$(findstring p,$(MAKE_FLAG_LETTERS)),)
BUILD_FLAGS_REFRESH := $(shell new='$(subst ','\'',$(BUILD_FLAGS))'; f='$(BUILD_FLAGS_STAMP)'; if [ -f "$$f" ] && [ "$$(cat "$$f")" = "$$new" ]; then exit 0; fi; [ -f "$$f" ] && sleep 1; printf '%s\n' "$$new" > "$$f.$$$$" && mv -f "$$f.$$$$" "$$f")
endif
$(BUILD_FLAGS_STAMP):
$(wildcard *.o */*.o */*/*.o) ds4 jucee-engine ds4-bench ds4-eval ds4-agent jucee-gguf-join: $(BUILD_FLAGS_STAMP)

LDLIBS ?= -lm -pthread
METAL_SRCS := $(wildcard models/*/*.metal) $(wildcard core/*.metal)
METAL_HOST_SRCS := $(wildcard core/*.m) $(wildcard models/*/*.m)
DS4_TEST_MODEL ?= ds4flash.gguf
DS4_TEST_MTP ?= gguf/DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf
DS4_DSPARK_MODEL ?= $(DS4_TEST_MODEL)
DS4_DSPARK_SUPPORT ?= gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf

METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal \
                 -framework ImageIO -framework CoreGraphics
CPU_LDLIBS := $(LDLIBS) -framework CoreFoundation -framework ImageIO -framework CoreGraphics
ENGINE_SRCS = ds4.c models/dsv4/ds4_dsv4.c models/dsv41/ds4_dsv41.c models/glm53/ds4_glm53.c models/qwen4/ds4_qwen4.c models/muse/ds4_muse.c models/hy4/ds4_hy4.c models/hy4/ds4_hy4_gpu.h models/ergo/ds4_ergo.c models/ergo/ds4_ergo_gpu.h models/mistral5/ds4_mistral5.c ds4_internal.h ds4_dflash_proof.h core/ds4_core_moe_exact.h core/ds4_core_indexer_scratch.h
FAMILY_OBJS = models/dsv4/ds4_dsv4.o models/dsv41/ds4_dsv41.o models/glm53/ds4_glm53.o models/qwen4/ds4_qwen4.o models/muse/ds4_muse.o models/hy4/ds4_hy4.o models/ergo/ds4_ergo.o models/mistral5/ds4_mistral5.o
CORE_OBJS = ds4.o $(FAMILY_OBJS) core/ds4_core_spec.o core/ds4_core_dflash.o core/ds4_core_segments.o core/ds4_core_rows.o core/ds4_core_rows_follow.o core/ds4_core_decode_follow.o core/ds4_core_kvpack.o core/ds4_core_disk_rows.o core/ds4_core_stage_shard.o ds4_image.o ds4_distributed.o ds4_coprefill.o ds4_tp.o ds4_ssd.o ds4_metal.o ds4_layer_pack.o ds4_engram.o ds4_status.o ds4_request_stats.o ds4_dflash_proof.o
CPU_CORE_OBJS = ds4_cpu.o core/ds4_core_disk_rows.o core/ds4_core_stage_shard.o core/ds4_core_rows_follow.o core/ds4_core_decode_follow.o ds4_image.o ds4_distributed.o ds4_coprefill.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o ds4_engram.o ds4_status.o ds4_request_stats.o ds4_dflash_proof.o

.PHONY: all help clean test test-metal-session-batch test-metal-session-batch-dsv41 dspark-acceptance dspark-verify-depth mtp-verify-depth cpu

.PHONY: metal-decode-schedule-bench metal-speculative-variant-bench metal-prefill-variant-bench metal-dense-quant-bench session-concurrency-bench check-mxfp4-half-lut
.PHONY: test-metal-moe-prefill test-metal-dense-mpp

all: ds4 jucee-engine ds4-bench ds4-eval ds4-agent jucee-gguf-join

help:
	@echo "DS4 build targets:"
	@echo "  make              Build Metal ./ds4, ./jucee-engine, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make cpu          Build CPU-only ./ds4, ./jucee-engine, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make test         Build and run tests"
	@echo "  make metal-decode-schedule-bench  Build the balanced Metal decode schedule benchmark"
	@echo "  make metal-speculative-variant-bench  Build the balanced Metal speculative feature benchmark"
	@echo "  make session-concurrency-bench    Build the concurrency x context serving benchmark"
	@echo "  make metal-prefill-variant-bench  Build the balanced Metal prefill variant benchmark"
	@echo "  make check-mxfp4-half-lut  Verify the checked-in MXFP4 half LUT matches the generator"
	@echo "  make test-mxfp4-metal  Check the MXFP4 half LUT, then run Metal MXFP4 exactness tests"
	@echo "  make test-qwen4-kernels  Run the Qwen3.8 Metal kernel tests"
	@echo "  make test-qwen4-q2       Check exact low-bit decode and prefill tile parity"
	@echo "  make test-qwen4-vision  Compare the Qwen3.8 vision tower with HF (set DS4_QWEN4_SNAPSHOT, DS4_QWEN4_MMPROJ, DS4_QWEN4_IMAGE)"
	@echo "  make dspark-verify-depth  Run DSpark speculative verification smoke if support GGUF is present"
	@echo "  make mtp-verify-depth  Run legacy MTP speculative verification smoke if MTP GGUF is present"
	@echo "  make test-status  Check the status module: its state machine, its framing and its drops"
	@echo "  make clean        Remove build outputs"

QWEN_OBJS = ds4_qwen_lifecycle.o ds4_qwen_runtime.o ds4_qwen_scorer.o

ds4: ds4_cli.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o linenoise.o $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_cli.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o linenoise.o $(QWEN_OBJS) $(CORE_OBJS) $(METAL_LDLIBS)

jucee-engine: ds4_server.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_server.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(QWEN_OBJS) $(CORE_OBJS) $(METAL_LDLIBS)

ds4-bench: ds4_bench.o ds4_help.o ds4_spec_prefill.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_bench.o ds4_help.o ds4_spec_prefill.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-eval: ds4_eval.o ds4_eval_cases.o ds4_help.o ds4_spec_prefill.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_eval.o ds4_eval_cases.o ds4_help.o ds4_spec_prefill.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-agent: ds4_agent.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o ds4_web.o ds4_kvstore.o linenoise.o $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_agent.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o ds4_web.o ds4_kvstore.o linenoise.o $(QWEN_OBJS) $(CORE_OBJS) $(METAL_LDLIBS)

jucee-gguf-join: gguf-tools/gguf_join_split.c
	$(CC) $(QUALITY_CFLAGS) -o $@ gguf-tools/gguf_join_split.c

gguf-tools/quality-testing/score_official: gguf-tools/quality-testing/score_official.c ds4.h ds4_distributed.h ds4_tp.h $(CORE_OBJS) rax.o
ifeq ($(QUALITY_FROM_GGUF_TOOLS),1)
	cd gguf-tools && $(CC) $(QUALITY_CFLAGS) -I.. -o quality-testing/score_official quality-testing/score_official.c $(addprefix ../,$(CORE_OBJS) rax.o) $(METAL_LDLIBS)
else
	$(CC) $(QUALITY_CFLAGS) -I. -o $@ gguf-tools/quality-testing/score_official.c $(CORE_OBJS) rax.o $(METAL_LDLIBS)
endif

ifeq ($(QUALITY_FROM_GGUF_TOOLS),1)
.PHONY: force-quality-score
gguf-tools/quality-testing/score_official: force-quality-score
endif

tests/test_metal_session_batch.o: tests/test_metal_session_batch.c ds4.h ds4_internal.h ds4_tp.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_metal_session_batch.c

tests/test_metal_session_batch: tests/test_metal_session_batch.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_metal_tp_spec.o: tests/test_metal_tp_spec.c ds4.h ds4_tp.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_metal_tp_spec: tests/test_metal_tp_spec.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_metal_tp_cancel: tests/test_metal_tp_cancel.c ds4.h ds4_tp.h $(CORE_OBJS)
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)

test-metal-session-batch: tests/test_metal_session_batch
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "test-metal-session-batch: skipped, missing model $(DS4_TEST_MODEL)"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_metal_session_batch; \
	fi

test-metal-session-batch-dsv41: tests/test_metal_session_batch tests/test_deepseek41_graph
	@if [ "$(origin DS4_TEST_DSV41_DFLY2)" != undefined ]; then \
		if [ ! -f "$(DS4_TEST_DSV41_DFLY2)" ]; then \
			echo "test-metal-session-batch-dsv41: missing V4.1 DFly2 support GGUF $(DS4_TEST_DSV41_DFLY2)" >&2; exit 1; \
		fi; \
		if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
			echo "test-metal-session-batch-dsv41: missing V4.1 target GGUF $(DS4_TEST_MODEL)" >&2; exit 1; \
		fi; \
		./tests/test_deepseek41_graph "$(DS4_TEST_MODEL)" --batch-admission "$(DS4_TEST_DSV41_DFLY2)" || exit $$?; \
	else \
		echo "test-metal-session-batch-dsv41: DFly2 continuity not configured (set DS4_TEST_DSV41_DFLY2 to the matched V4.1 support GGUF)"; \
	fi; \
	if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "test-metal-session-batch-dsv41: skipped, missing model $(DS4_TEST_MODEL)"; \
	else \
		./tests/test_deepseek41_graph "$(DS4_TEST_MODEL)" --batch-admission && \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_SESSION_COUNT=8 DS4_TEST_CONTEXT_SIZE=32768 \
		DS4_TEST_BATCH_ISOLATION=1 DS4_TEST_PROMPT_FILE=tests/ring_wrap_story_prompt.txt \
		./tests/test_metal_session_batch; \
	fi

speed-bench/metal_decode_schedule_bench.o: speed-bench/metal_decode_schedule_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_decode_schedule_bench: speed-bench/metal_decode_schedule_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-decode-schedule-bench: speed-bench/metal_decode_schedule_bench

speed-bench/metal_speculative_variant_bench.o: speed-bench/metal_speculative_variant_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_speculative_variant_bench: speed-bench/metal_speculative_variant_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-speculative-variant-bench: speed-bench/metal_speculative_variant_bench

speed-bench/metal_prefill_variant_bench.o: speed-bench/metal_prefill_variant_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_prefill_variant_bench: speed-bench/metal_prefill_variant_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-prefill-variant-bench: speed-bench/metal_prefill_variant_bench

speed-bench/session_concurrency_bench.o: speed-bench/session_concurrency_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/session_concurrency_bench: speed-bench/session_concurrency_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

session-concurrency-bench: speed-bench/session_concurrency_bench

tests/test_mxfp4_metal.o: tests/test_mxfp4_metal.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_mxfp4_metal: tests/test_mxfp4_metal.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

check-mxfp4-half-lut:
	python3 core/generate_mxfp4_half_lut.py --check

test-mxfp4-metal: check-mxfp4-half-lut tests/test_mxfp4_metal
	./tests/test_mxfp4_metal

tests/test_metal_moe_prefill.o: tests/test_metal_moe_prefill.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_metal_moe_prefill: tests/test_metal_moe_prefill.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-metal-moe-prefill: tests/test_metal_moe_prefill
	./tests/test_metal_moe_prefill
	./tests/test_metal_moe_prefill --glm-decode
	./tests/test_metal_moe_prefill --v41-tp

tests/test_qwen4_moe_mm_specialize.o: tests/test_qwen4_moe_mm_specialize.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_qwen4_moe_mm_specialize: tests/test_qwen4_moe_mm_specialize.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-moe-mm-specialize
test-qwen4-moe-mm-specialize: tests/test_qwen4_moe_mm_specialize
	./tests/test_qwen4_moe_mm_specialize

tests/test_qwen4_conv_parallel.o: tests/test_qwen4_conv_parallel.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_qwen4_conv_parallel: tests/test_qwen4_conv_parallel.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-prefill-reuse
test-qwen4-prefill-reuse: tests/test_qwen4_conv_parallel tests/test_qwen4_moe_mm_specialize
	./tests/test_qwen4_conv_parallel
	./tests/test_qwen4_moe_mm_specialize

tests/test_q8_prefill_variants.o: tests/test_q8_prefill_variants.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_q8_prefill_variants: tests/test_q8_prefill_variants.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-q8-prefill-variants
test-q8-prefill-variants: tests/test_q8_prefill_variants
	./tests/test_q8_prefill_variants

tests/test_metal_ssd_experts.o: tests/test_metal_ssd_experts.c ds4_gpu.h ds4_gpu_tp.h ds4_ssd.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_metal_ssd_experts: tests/test_metal_ssd_experts.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-metal-ssd-experts
test-metal-ssd-experts: tests/test_metal_ssd_experts
	./tests/test_metal_ssd_experts
	./tests/test_metal_ssd_experts --q4
	./tests/test_metal_ssd_experts --mxfp4
	./tests/test_metal_ssd_experts --hy4
	DS4_SSD_IO_COORDINATOR=1 ./tests/test_metal_ssd_experts
	DS4_SSD_IO_COORDINATOR=1 ./tests/test_metal_ssd_experts --mxfp4
	DS4_SSD_IO_COORDINATOR=1 DS4_SSD_IO_THREADS=2 DS4_SSD_IO_CHUNK_BYTES=65536 ./tests/test_metal_ssd_experts --mxfp4
	DS4_SSD_IO_COORDINATOR=1 DS4_SSD_PREFILL_PREFETCH=1 ./tests/test_metal_ssd_experts --mxfp4

tests/test_metal_command_memory: tests/test_metal_command_memory.c ds4_gpu.h $(CORE_OBJS)
	$(CC) $(CFLAGS) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)

.PHONY: test-metal-command-memory
test-metal-command-memory: tests/test_metal_command_memory
	./tests/test_metal_command_memory buffers
	MTL_DEBUG_LAYER=1 ./tests/test_metal_command_memory
	MTL_DEBUG_LAYER=1 ./tests/test_metal_command_memory row
	MTL_DEBUG_LAYER=1 ./tests/test_metal_command_memory session
	MTL_DEBUG_LAYER=1 ./tests/test_metal_command_memory batch
	MTL_DEBUG_LAYER=1 ./tests/test_metal_command_memory big

tests/test_deepseek41_metal.o: tests/test_deepseek41_metal.c ds4_gpu.h models/dsv41/ds4_deepseek41_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_deepseek41_metal: tests/test_deepseek41_metal.o $(CORE_OBJS)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-deepseek41-metal
test-deepseek41-metal: tests/test_deepseek41_metal
	./tests/test_deepseek41_metal
	./tests/test_deepseek41_metal --attn-sessions

tests/test_deepseek41_graph.o: tests/test_deepseek41_graph.c tests/coprefill_slice.h ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_deepseek41_graph: tests/test_deepseek41_graph.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-deepseek41-admission
test-deepseek41-admission: tests/test_deepseek41_graph
	./tests/test_deepseek41_graph --batch-admission

.PHONY: test-deepseek41-sweep-copies
test-deepseek41-sweep-copies: tests/test_deepseek41_graph
	./tests/test_deepseek41_graph --window-rows

.PHONY: test-deepseek41-slice
test-deepseek41-slice: tests/test_deepseek41_graph
	./tests/test_deepseek41_graph --slice "$(DS4_TEST_MODEL)"

tests/test_coprefill_slice.o: tests/test_coprefill_slice.c tests/coprefill_slice.h ds4_unity.c ds4_coprefill.c $(ENGINE_SRCS) ds4_gpu.h ds4_distributed.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_coprefill_slice: tests/test_coprefill_slice.o $(filter-out ds4.o ds4_coprefill.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-slice test-glm53-slice test-muse-slice test-hy4-slice
test-qwen4-slice: tests/test_coprefill_slice
	./tests/test_coprefill_slice qwen4 "$(DS4_TEST_MODEL)"

test-glm53-slice: tests/test_coprefill_slice
	./tests/test_coprefill_slice glm53 "$(DS4_TEST_MODEL)"

test-muse-slice: tests/test_coprefill_slice
	./tests/test_coprefill_slice muse "$(DS4_TEST_MODEL)"

test-hy4-slice: tests/test_coprefill_slice
	./tests/test_coprefill_slice hy4 "$(DS4_TEST_MODEL)"

.PHONY: test-coprefill-hello
test-coprefill-hello: tests/test_coprefill_slice
	./tests/test_coprefill_slice hy4-hello

tests/test_status.o: tests/test_status.c ds4_status.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_status: tests/test_status.o ds4_status.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^

.PHONY: test-status
test-status: tests/test_status
	./tests/test_status

../tests/out/test_dflash_proof: tests/test_dflash_proof.c ds4_dflash_proof.o ds4_dflash_proof.h
	mkdir -p $(@D)
	$(CC) $(CFLAGS) -I. -o $@ $< ds4_dflash_proof.o $(LDLIBS)

.PHONY: test-dflash-proof
test-dflash-proof: ../tests/out/test_dflash_proof
	$<

tests/test_spec_window_held.o: tests/test_spec_window_held.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_spec_window_held: tests/test_spec_window_held.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-spec-window-held
test-spec-window-held: tests/test_spec_window_held
	./tests/test_spec_window_held

tests/test_spec_window_depth.o: tests/test_spec_window_depth.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_spec_window_depth: tests/test_spec_window_depth.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-spec-window-depth
test-spec-window-depth: tests/test_spec_window_depth
	./tests/test_spec_window_depth

tests/test_deepseek41_batch_rows.o: tests/test_deepseek41_batch_rows.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_deepseek41_batch_rows: tests/test_deepseek41_batch_rows.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

V41_ROWS_STAGES = DS4_METAL_V41_ROWS_EMBED=1 DS4_METAL_V41_ROWS_FRONT=1 DS4_METAL_V41_ROWS_HEADS=1 \
	DS4_METAL_V41_ROWS_PUBLISH=1

.PHONY: test-deepseek41-batch-rows
test-deepseek41-batch-rows: tests/test_deepseek41_batch_rows
	$(V41_ROWS_STAGES) ./tests/test_deepseek41_batch_rows
	$(V41_ROWS_STAGES) DS4_METAL_DISABLE_V41_BATCH_ROWS=1 ./tests/test_deepseek41_batch_rows --opt-out
	$(V41_ROWS_STAGES) DS4_METAL_DISABLE_V41_BATCH_TAPES=1 ./tests/test_deepseek41_batch_rows --tapes-off
	./tests/test_deepseek41_batch_rows --rows-off

tests/test_deepseek41_prefill.o: tests/test_deepseek41_prefill.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_deepseek41_prefill: tests/test_deepseek41_prefill.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-deepseek41-prefill
test-deepseek41-prefill: tests/test_deepseek41_prefill
	./tests/test_deepseek41_prefill --dispatch

tests/test_muse_tokenizer: tests/test_muse_tokenizer.c ds4_unity.c $(ENGINE_SRCS) models/muse/ds4_muse_unicode.inc $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_muse_tokenizer.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-muse-tokenizer
test-muse-tokenizer: tests/test_muse_tokenizer
	./tests/test_muse_tokenizer
	python3 tests/test_muse_chat.py

tests/test_joyai_tokenizer: tests/test_joyai_tokenizer.c ds4_unity.c $(ENGINE_SRCS) models/qwen4/ds4_qwen4_unicode.inc $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_joyai_tokenizer.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-joyai-tokenizer
test-joyai-tokenizer: tests/test_joyai_tokenizer tests/joyai_pretokenizer_cases.txt
	./tests/test_joyai_tokenizer

tests/test_mistral5_tokenizer: tests/test_mistral5_tokenizer.c ds4_unity.c $(ENGINE_SRCS) models/mistral5/mistral5_unicode.inc $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_mistral5_tokenizer.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-mistral5-tokenizer
test-mistral5-tokenizer: tests/test_mistral5_tokenizer
	./tests/test_mistral5_tokenizer

tests/test_mistral5_cpu: tests/test_mistral5_cpu.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_mistral5_cpu.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-mistral5-cpu
test-mistral5-cpu: tests/test_mistral5_cpu
	./tests/test_mistral5_cpu --selftest

tests/test_mistral5_gpu: tests/test_mistral5_gpu.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_mistral5_gpu.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-mistral5-gpu
test-mistral5-gpu: tests/test_mistral5_gpu
	./tests/test_mistral5_gpu

tests/test_hy4_escape: tests/test_hy4_escape.c ds4_unity.c ds4_tool_text.h $(ENGINE_SRCS) models/qwen4/ds4_qwen4_unicode.inc $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_hy4_escape.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

tests/test_family_contract: tests/test_family_contract.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_family_contract.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

test-family-contract: tests/test_family_contract
	./tests/test_family_contract

tests/test_engine_teardown: tests/test_engine_teardown.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_engine_teardown.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-engine-teardown
test-engine-teardown: tests/test_engine_teardown
	./tests/test_engine_teardown

.PHONY: test-hy4-escape
test-hy4-escape: tests/test_hy4_escape tests/hy4_marker_texts.txt
	./tests/test_hy4_escape

tests/deepseek41_graph_bytes: tests/deepseek41_graph_bytes.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/deepseek41_graph_bytes.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/muse_graph_bytes: tests/muse_graph_bytes.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/muse_graph_bytes.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/family_graph_bytes: tests/family_graph_bytes.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/family_graph_bytes.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/hy4_graph_bytes: tests/hy4_graph_bytes.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/hy4_graph_bytes.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/ergo_graph_bytes: tests/ergo_graph_bytes.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/ergo_graph_bytes.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-ergo-stream-cache
test-ergo-stream-cache: tests/ergo_graph_bytes
	./tests/ergo_graph_bytes --stream-cache
tests/test_hy4_chat: tests/test_hy4_chat.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_hy4_chat.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/test_hy4_batch: tests/test_hy4_batch.c tests/muse_arena.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_hy4_batch.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-hy4-batch
test-hy4-batch: tests/test_hy4_batch
	./tests/test_hy4_batch

.PHONY: test-hy4-engram-decode
test-hy4-engram-decode: tests/hy4_graph_bytes
	./tests/hy4_graph_bytes --engram-decode

.PHONY: test-hy4-positions
test-hy4-positions: tests/hy4_graph_bytes
	./tests/hy4_graph_bytes --positions

.PHONY: test-hy4-chat
test-hy4-chat: tests/test_hy4_chat
	@if [ ! -f "$(DS4_HY4_MODEL)" ]; then \
		echo "test-hy4-chat: FAIL, DS4_HY4_MODEL names no model file ($(DS4_HY4_MODEL))" >&2; exit 1; \
	fi
	DS4_TEST_LOGIT_TOLERANCE= ./tests/test_hy4_chat "$(DS4_HY4_MODEL)" "The capital of France is"

.PHONY: test-hy4-graph-bytes
test-hy4-graph-bytes: tests/hy4_graph_bytes
	./tests/hy4_graph_bytes "$(DS4_TEST_MODEL)" --check-header-contracts > /dev/null

tests/test_hy4_dfly2_gguf: tests/test_hy4_dfly2_gguf.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_hy4_dfly2_gguf.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/test_glm53_dfly2_gguf: tests/test_glm53_dfly2_gguf.c tests/model_header.h ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_glm53_dfly2_gguf.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
tests/test_glm53_dfly2: tests/test_glm53_dfly2.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_glm53_dfly2.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)
.PHONY: test-glm53-dfly2-gguf test-glm53-dfly2
test-glm53-dfly2-gguf: tests/test_glm53_dfly2_gguf
	./tests/test_glm53_dfly2_gguf
test-glm53-dfly2: tests/test_glm53_dfly2
	@test -f "$(DS4_TEST_MODEL)" || { echo "FAIL DS4_TEST_MODEL not set or missing"; exit 1; }
	./tests/test_glm53_dfly2 "$(DS4_TEST_MODEL)" "$${DS4_GLM53_DFLY2:-$$(dirname "$(DS4_TEST_MODEL)")/GLM-5.3-Flash-DFly2-Q4_K.gguf}" "$${DS4_GLM53_MMPROJ:-$$(dirname "$(DS4_TEST_MODEL)")/GLM-5.3-Flash-Vision-Encoder.gguf}" "$${DS4_GLM53_IMAGE:-/Applications/Jucee.app/Contents/Resources/console/apple-touch-icon.png}"
tests/test_hy4_dfly2: tests/test_hy4_dfly2.c ds4_unity.c $(ENGINE_SRCS) $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -o $@ tests/test_hy4_dfly2.c $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS)) $(METAL_LDLIBS)

.PHONY: test-hy4-dfly2-gguf test-hy4-dfly2
test-hy4-dfly2-gguf: tests/test_hy4_dfly2_gguf
	@if [ ! -f "$(DS4_HY4_MODEL)" ] || [ ! -f "$(DS4_HY4_DFLY2)" ]; then \
		echo "test-hy4-dfly2-gguf: FAIL, DS4_HY4_MODEL and DS4_HY4_DFLY2 name the model and its drafter" >&2; exit 1; \
	fi
	./tests/test_hy4_dfly2_gguf "$(DS4_HY4_MODEL)" "$(DS4_HY4_DFLY2)"
test-hy4-dfly2: tests/test_hy4_dfly2
	@if [ ! -f "$(DS4_HY4_MODEL)" ] || [ ! -f "$(DS4_HY4_DFLY2)" ] || [ ! -f "$(DS4_HY4_MMPROJ)" ] || [ ! -f "$(DS4_HY4_IMAGE)" ]; then \
		echo "test-hy4-dfly2: FAIL, DS4_HY4_MODEL, DS4_HY4_DFLY2, DS4_HY4_MMPROJ and DS4_HY4_IMAGE name the model, its drafter, its projector and an image" >&2; exit 1; \
	fi
	./tests/test_hy4_dfly2 "$(DS4_HY4_MODEL)" "$(DS4_HY4_DFLY2)" "$(DS4_HY4_MMPROJ)" "$(DS4_HY4_IMAGE)"


tests/test_deepseek41_pipeline.o: tests/test_deepseek41_pipeline.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_deepseek41_pipeline: tests/test_deepseek41_pipeline.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-deepseek41-pipeline
test-deepseek41-pipeline: tests/test_deepseek41_pipeline
	./tests/test_deepseek41_pipeline "$(DS4_TEST_MODEL)" 0 20 39

tests/test_metal_tp_bulk: tests/test_metal_tp_bulk.c ds4_gpu.h ds4_tp.h $(CORE_OBJS)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -o $@ $< $(CORE_OBJS) $(METAL_LDLIBS)

tests/test_deepseek41_cli.o: tests/test_deepseek41_cli.c ds4_cli.c ds4.h ds4_distributed.h ds4_image.h ds4_dflash_proof.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -c -o $@ $<

tests/test_deepseek41_cli: tests/test_deepseek41_cli.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o linenoise.o $(QWEN_OBJS) ds4_distributed_test_hooks.o $(filter-out ds4_distributed.o,$(CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_metal_dense_mpp.o: tests/test_metal_dense_mpp.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

tests/test_metal_dense_mpp: tests/test_metal_dense_mpp.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-metal-dense-mpp: tests/test_metal_dense_mpp
	./tests/test_metal_dense_mpp

speed-bench/metal_dense_quant_bench.o: speed-bench/metal_dense_quant_bench.c ds4_gpu.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ $<

speed-bench/metal_dense_quant_bench: speed-bench/metal_dense_quant_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-dense-quant-bench: speed-bench/metal_dense_quant_bench
	./speed-bench/metal_dense_quant_bench

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_eval_cases.o ds4_agent_cpu.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o ds4_web.o ds4_kvstore.o linenoise.o rax.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o ds4 ds4_cli_cpu.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o linenoise.o $(CPU_CORE_OBJS) $(CPU_LDLIBS)
	$(CC) $(CFLAGS) -o jucee-engine ds4_server_cpu.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(CPU_CORE_OBJS) $(CPU_LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench ds4_bench_cpu.o ds4_help.o ds4_spec_prefill.o $(CPU_CORE_OBJS) $(CPU_LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o ds4_eval_cases.o ds4_help.o ds4_spec_prefill.o $(CPU_CORE_OBJS) $(CPU_LDLIBS)
	$(CC) $(CFLAGS) -o ds4-agent ds4_agent_cpu.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o ds4_web.o ds4_kvstore.o linenoise.o $(CPU_CORE_OBJS) $(CPU_LDLIBS)

ds4_cpu.o: ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_model_access.h ds4_ssd.h ds4_distributed.h ds4_gpu.h ds4_gpu_tp.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -c -o $@ ds4_unity.c

ds4_image.o: ds4_image.c ds4_image.h ds4.h ds4_sha256.h third_party/iris/jpeg.h third_party/iris/png.h
	$(CC) $(CFLAGS) -c -o $@ ds4_image.c

ds4_ssd.o: ds4_ssd.c ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_ssd.c

ds4_engram.o: ds4_engram.c ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -c -o $@ ds4_engram.c

ds4_cli.o: ds4_cli.c ds4.h ds4_image.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_prompt_prefix.h ds4_spec_prefill.h ds4_dflash_proof.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_cli.c

ds4_distributed.o: ds4_distributed.c ds4_distributed.h ds4_peer_socket.h ds4_link_auth.h ds4_internal.h ds4.h ds4_ssd.h ds4_dflash_proof.h
	$(CC) $(CFLAGS) -c -o $@ ds4_distributed.c

ds4_dflash_proof.o: ds4_dflash_proof.c ds4_dflash_proof.h
	$(CC) $(CFLAGS) -c -o $@ $<

ds4_coprefill.o: ds4_coprefill.c ds4_distributed.h ds4_peer_socket.h ds4_link_auth.h ds4_internal.h ds4.h
	$(CC) $(CFLAGS) -c -o $@ ds4_coprefill.c

ds4_tp.o: ds4_tp.c ds4_tp.h ds4_peer_socket.h ds4_link_auth.h ds4.h ds4_ssd.h ds4_gpu.h ds4_gpu_tp.h core/ds4_core_decode_follow.h core/ds4_core_moe_exact.h ds4_distributed.h
	$(CC) $(CFLAGS) -c -o $@ ds4_tp.c

ds4_help.o: ds4_help.c ds4_help.h ds4_spec_prefill.h
	$(CC) $(CFLAGS) -c -o $@ ds4_help.c

ds4_prompt_prefix.o: ds4_prompt_prefix.c ds4_prompt_prefix.h ds4.h
	$(CC) $(CFLAGS) -c -o $@ ds4_prompt_prefix.c

ds4_spec_prefill.o: ds4_spec_prefill.c ds4_spec_prefill.h ds4.h
	$(CC) $(CFLAGS) -c -o $@ ds4_spec_prefill.c

ds4_qwen_runtime.o: ds4_qwen_runtime.c ds4_qwen_runtime.h ds4_model_access.h ds4_qwen_config.h ds4_gpu.h
	$(CC) $(CFLAGS) -c -o $@ ds4_qwen_runtime.c

ds4_server.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_spec_prefill.h ds4_qwen_scorer.h ds4_dflash_proof.h rax.h
	$(CC) $(CFLAGS) -c -o $@ ds4_server.c

ds4_bench.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_bench.c

ds4_eval.o: ds4_eval.c ds4_eval_cases.h ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_eval.c

ds4_eval_cases.o: ds4_eval_cases.c ds4_eval_cases.h
	$(CC) $(CFLAGS) -c -o $@ ds4_eval_cases.c

ds4_agent.o: ds4_agent.c ds4.h ds4_image.h ds4_ssd.h ds4_distributed.h ds4_tp.h ds4_help.h ds4_prompt_prefix.h ds4_kvstore.h ds4_spec_prefill.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_agent.c

ds4_web.o: ds4_web.c ds4_web.h
	$(CC) $(CFLAGS) -c -o $@ ds4_web.c

ds4_kvstore.o: ds4_kvstore.c ds4_kvstore.h ds4.h ds4_ssd.h ds4_dflash_proof.h
	$(CC) $(CFLAGS) -c -o $@ ds4_kvstore.c

ds4_test.o: tests/ds4_test.c ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_spec_prefill.h ds4_dflash_proof.h rax.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_test.c

ds4_agent_test.o: tests/ds4_agent_test.c ds4_agent.c ds4.h ds4_image.h ds4_ssd.h ds4_distributed.h ds4_tp.h ds4_help.h ds4_prompt_prefix.h ds4_spec_prefill.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_agent_test.c

rax.o: rax.c rax.h rax_malloc.h
	$(CC) $(CFLAGS) -c -o $@ rax.c

linenoise.o: linenoise.c linenoise.h
	$(CC) $(CFLAGS) -c -o $@ linenoise.c

ENGINE_HDRS = ds4_internal.h core/ds4_core_commit.h core/ds4_core_rows_follow.h core/ds4_core_decode_follow.h ds4.h ds4_model_access.h ds4_ssd.h ds4_distributed.h ds4_tp.h ds4_gpu.h ds4_gpu_tp.h models/dsv41/ds4_deepseek41_gpu.h ds4_qwen_config.h ds4_engram.h

ds4.o: ds4.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -c -o $@ ds4.c

ds4.o core/ds4_core_spec.o: ds4_dflash_proof.h

models/dsv4/ds4_dsv4.o: models/dsv4/ds4_dsv4.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/dsv4/ds4_dsv4.c

models/dsv41/ds4_dsv41.o: models/dsv41/ds4_dsv41.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/dsv41/ds4_dsv41.c

models/glm53/ds4_glm53.o: models/glm53/ds4_glm53.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/glm53/ds4_glm53.c

models/muse/ds4_muse.o: models/muse/ds4_muse.c models/muse/ds4_muse_unicode.inc $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/muse/ds4_muse.c

models/qwen4/ds4_qwen4.o: models/qwen4/ds4_qwen4.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/qwen4/ds4_qwen4.c

models/hy4/ds4_hy4.o: models/hy4/ds4_hy4.c models/hy4/ds4_hy4_gpu.h core/ds4_core_moe_exact.h core/ds4_core_indexer_scratch.h $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/hy4/ds4_hy4.c

models/ergo/ds4_ergo.o: models/ergo/ds4_ergo.c models/ergo/ds4_ergo_gpu.h $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/ergo/ds4_ergo.c

models/mistral5/ds4_mistral5.o: models/mistral5/ds4_mistral5.c models/mistral5/ds4_mistral5_gpu.h $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ models/mistral5/ds4_mistral5.c

core/ds4_core_spec.o: core/ds4_core_spec.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_spec.c

core/ds4_core_dflash.o: core/ds4_core_dflash.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_dflash.c

core/ds4_core_segments.o: core/ds4_core_segments.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_segments.c

core/ds4_core_rows.o: core/ds4_core_rows.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_rows.c

core/ds4_core_rows_follow.o: core/ds4_core_rows_follow.c core/ds4_core_rows_follow.h ds4_gpu_tp.h
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_rows_follow.c

tests/test_rows_follow.o: tests/test_rows_follow.c core/ds4_core_rows_follow.h ds4_gpu_tp.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_rows_follow.c

tests/test_rows_follow: tests/test_rows_follow.o core/ds4_core_rows_follow.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: test-rows-follow
test-rows-follow: tests/test_rows_follow
	./tests/test_rows_follow

core/ds4_core_decode_follow.o: core/ds4_core_decode_follow.c core/ds4_core_decode_follow.h ds4_gpu_tp.h
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_decode_follow.c

tests/test_decode_follow.o: tests/test_decode_follow.c core/ds4_core_decode_follow.h ds4_gpu_tp.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_decode_follow.c

tests/test_decode_follow: tests/test_decode_follow.o core/ds4_core_decode_follow.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

.PHONY: test-decode-follow
test-decode-follow: tests/test_decode_follow
	./tests/test_decode_follow

core/ds4_core_kvpack.o: core/ds4_core_kvpack.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_kvpack.c

core/ds4_core_disk_rows.o: core/ds4_core_disk_rows.c ds4_engram.h ds4_tp.h
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_disk_rows.c

core/ds4_core_stage_shard.o: core/ds4_core_stage_shard.c $(ENGINE_HDRS)
	$(CC) $(CFLAGS) -I. -c -o $@ core/ds4_core_stage_shard.c

ds4_cli_cpu.o: ds4_cli.c ds4.h ds4_image.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_prompt_prefix.h ds4_spec_prefill.h ds4_dflash_proof.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_cli.c

ds4_server_cpu.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_kvstore.h ds4_spec_prefill.h ds4_qwen_scorer.h ds4_dflash_proof.h rax.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_server.c

ds4_bench_cpu.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_bench.c

ds4_eval_cpu.o: ds4_eval.c ds4_eval_cases.h ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_eval.c

ds4_agent_cpu.o: ds4_agent.c ds4.h ds4_image.h ds4_ssd.h ds4_distributed.h ds4_help.h ds4_prompt_prefix.h ds4_spec_prefill.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_agent.c

ds4_metal.o: ds4_metal.m $(METAL_HOST_SRCS) ds4.h ds4_gpu.h ds4_gpu_tp.h ds4_tp.h models/dsv41/ds4_deepseek41_gpu.h models/hy4/ds4_hy4_gpu.h models/ergo/ds4_ergo_gpu.h models/mistral5/ds4_mistral5_gpu.h ds4_image.h core/ds4_core_moe_exact.h core/ds4_core_indexer_scratch.h $(METAL_SRCS)
	$(CC) $(OBJCFLAGS) -I. -c -o $@ ds4_metal.m

tests/test_glm53_kda.o: tests/test_glm53_kda.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_glm53_kda.c

tests/test_glm53_vision_engine.o: tests/test_glm53_vision_engine.c ds4.h ds4_image.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm53_vision_engine.c

tests/test_glm53_vision_engine: tests/test_glm53_vision_engine.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_glm53_vision_prompt.o: tests/test_glm53_vision_prompt.c ds4.h
	$(CC) $(CFLAGS) -fno-fast-math -I. -c -o $@ tests/test_glm53_vision_prompt.c

tests/test_glm53_vision_prompt: tests/test_glm53_vision_prompt.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_deepseek4_vision_image.o: tests/test_deepseek4_vision_image.c ds4_image.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_deepseek4_vision_image: tests/test_deepseek4_vision_image.o ds4_image.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) -framework CoreFoundation -framework ImageIO -framework CoreGraphics

tests/test_image_decode: tests/test_image_decode.o ds4_image.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) -framework CoreFoundation -framework ImageIO -framework CoreGraphics

tests/test_image_decode.o: tests/test_image_decode.c ds4_image.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

$(GLM53_KDA_TEST): tests/test_glm53_kda.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm53-kda
test-glm53-kda: $(GLM53_KDA_TEST)
	./$(GLM53_KDA_TEST)

tests/test_glm53_bf16_mv.o: tests/test_glm53_bf16_mv.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm53_bf16_mv.c

tests/test_glm53_bf16_mv: tests/test_glm53_bf16_mv.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm53-bf16-mv
test-glm53-bf16-mv: tests/test_glm53_bf16_mv
	./tests/test_glm53_bf16_mv

tests/test_core_bf16w_rows.o: tests/test_core_bf16w_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_bf16w_rows.c

tests/test_core_bf16w_rows: tests/test_core_bf16w_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-bf16w-rows
test-core-bf16w-rows: tests/test_core_bf16w_rows
	./tests/test_core_bf16w_rows

tests/test_glm53_bf16_mm.o: tests/test_glm53_bf16_mm.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm53_bf16_mm.c

tests/test_glm53_bf16_mm: tests/test_glm53_bf16_mm.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_hc_project_rows.o: tests/test_hc_project_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_hc_project_rows.c

tests/test_hc_project_rows: tests/test_hc_project_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-hc-project-rows
test-hc-project-rows: tests/test_hc_project_rows
	./tests/test_hc_project_rows
	DS4_HC_PROJECT_ROWS=0 ./tests/test_hc_project_rows

tests/test_norm_half.o: tests/test_norm_half.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_norm_half.c

tests/test_norm_half: tests/test_norm_half.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_stream_bf16.o: tests/test_stream_bf16.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_stream_bf16.c

tests/test_stream_bf16: tests/test_stream_bf16.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-stream-bf16
test-stream-bf16: tests/test_stream_bf16
	./tests/test_stream_bf16

.PHONY: test-norm-half
test-norm-half: tests/test_norm_half
	./tests/test_norm_half

.PHONY: test-glm53-bf16-mm
test-glm53-bf16-mm: tests/test_glm53_bf16_mm
	DS4_GLM53_BF16_CORE=0 ./tests/test_glm53_bf16_mm
	./tests/test_glm53_bf16_mm
	DS4_GLM53_BF16_NARROW_CORE=0 ./tests/test_glm53_bf16_mm
	./tests/test_glm53_bf16_mm --partial-k

tests/test_core_mm.o: tests/test_core_mm.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_mm.c

tests/test_core_mm: tests/test_core_mm.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-mm: tests/test_core_mm
	./tests/test_core_mm

tests/test_deepseek4_batch_rows.o: tests/test_deepseek4_batch_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_deepseek4_batch_rows.c

tests/test_deepseek4_batch_rows: tests/test_deepseek4_batch_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-deepseek4-batch-rows
test-deepseek4-batch-rows: tests/test_deepseek4_batch_rows
	./tests/test_deepseek4_batch_rows

tests/test_muse_batch_rows.o: tests/test_muse_batch_rows.c ds4.h ds4_internal.h ds4_gpu.h models/muse/ds4_muse_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_muse_batch_rows.c

tests/test_muse_batch_rows: tests/test_muse_batch_rows.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-muse-batch-rows
test-muse-batch-rows: tests/test_muse_batch_rows
	./tests/test_muse_batch_rows

tests/test_core_round.o: tests/test_core_round.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_round.c

tests/test_core_round: tests/test_core_round.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-round: tests/test_core_round
	./tests/test_core_round

tests/test_core_bf16_store_fold.o: tests/test_core_bf16_store_fold.c ds4_gpu.h models/dsv41/ds4_deepseek41_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_bf16_store_fold.c

tests/test_core_bf16_store_fold: tests/test_core_bf16_store_fold.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_core_bf16_copy.o: tests/test_core_bf16_copy.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_bf16_copy.c

tests/test_core_bf16_copy: tests/test_core_bf16_copy.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-bf16-copy
test-core-bf16-copy: tests/test_core_bf16_copy
	./tests/test_core_bf16_copy

.PHONY: test-core-bf16-store-fold
test-core-bf16-store-fold: tests/test_core_bf16_store_fold
	./tests/test_core_bf16_store_fold

tests/test_f16_rows_exact.o: tests/test_f16_rows_exact.c ds4_gpu.h models/dsv41/ds4_deepseek41_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_f16_rows_exact.c

tests/test_f16_rows_exact: tests/test_f16_rows_exact.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-f16-rows-exact
test-core-f16-rows-exact: tests/test_f16_rows_exact
	./tests/test_f16_rows_exact

tests/test_core_spec_held.o: tests/test_core_spec_held.c $(ENGINE_HDRS)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_spec_held.c

tests/test_core_spec_held: tests/test_core_spec_held.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-spec-held: tests/test_core_spec_held
	./tests/test_core_spec_held
tests/test_core_q8_rows.o: tests/test_core_q8_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_q8_rows.c

tests/test_core_q8_rows: tests/test_core_q8_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-q8-rows
test-core-q8-rows: tests/test_core_q8_rows
	./tests/test_core_q8_rows

tests/test_core_moe_lists.o: tests/test_core_moe_lists.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_moe_lists.c

tests/test_core_moe_lists: tests/test_core_moe_lists.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-moe-lists
test-core-moe-lists: tests/test_core_moe_lists
	./tests/test_core_moe_lists

tests/test_core_causal_comp_mask.o: tests/test_core_causal_comp_mask.c ds4_gpu.h ds4_image.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_causal_comp_mask.c

tests/test_core_causal_comp_mask: tests/test_core_causal_comp_mask.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-causal-comp-mask: tests/test_core_causal_comp_mask
	./tests/test_core_causal_comp_mask

tests/test_core_indexer_topk.o: tests/test_core_indexer_topk.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_indexer_topk.c

tests/test_core_indexer_topk: tests/test_core_indexer_topk.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-indexer-topk
test-core-indexer-topk: tests/test_core_indexer_topk
	./tests/test_core_indexer_topk

tests/test_core_topk_width.o: tests/test_core_topk_width.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_topk_width.c

tests/test_core_topk_width: tests/test_core_topk_width.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-topk-width
test-core-topk-width: tests/test_core_topk_width
	./tests/test_core_topk_width

tests/test_core_indexer_score.o: tests/test_core_indexer_score.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_indexer_score.c

tests/test_core_indexer_score: tests/test_core_indexer_score.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-core-indexer-score
test-core-indexer-score: tests/test_core_indexer_score
	./tests/test_core_indexer_score

tests/test_dsv4_indexer_rows.o: tests/test_dsv4_indexer_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_dsv4_indexer_rows.c

tests/test_dsv4_indexer_rows: tests/test_dsv4_indexer_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-dsv4-indexer-rows
test-dsv4-indexer-rows: tests/test_dsv4_indexer_rows
	./tests/test_dsv4_indexer_rows

tests/test_core_router_sigmoid_fused.o: tests/test_core_router_sigmoid_fused.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_router_sigmoid_fused.c

tests/test_core_router_sigmoid_fused: tests/test_core_router_sigmoid_fused.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-router-sigmoid-fused: tests/test_core_router_sigmoid_fused
	./tests/test_core_router_sigmoid_fused

tests/test_core_router_sort.o: tests/test_core_router_sort.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_router_sort.c

tests/test_core_router_sort: tests/test_core_router_sort.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-router-sort: tests/test_core_router_sort
	./tests/test_core_router_sort

tests/test_glm_ffn_rows.o: tests/test_glm_ffn_rows.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm_ffn_rows.c

tests/test_glm_ffn_rows: tests/test_glm_ffn_rows.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-ffn-rows
test-glm-ffn-rows: tests/test_glm_ffn_rows
	./tests/test_glm_ffn_rows

tests/test_glm_rows_table.o: tests/test_glm_rows_table.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_glm_rows_table: tests/test_glm_rows_table.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-rows-table
test-glm-rows-table: tests/test_glm_rows_table
	./tests/test_glm_rows_table

tests/test_core_hc_pre_bf16.o: tests/test_core_hc_pre_bf16.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_core_hc_pre_bf16.c

tests/test_core_hc_pre_bf16: tests/test_core_hc_pre_bf16.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-core-hc-pre-bf16: tests/test_core_hc_pre_bf16
	./tests/test_core_hc_pre_bf16

tests/test_vision_attention.o: tests/test_vision_attention.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_vision_attention.c

tests/test_vision_attention: tests/test_vision_attention.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-vision-attention
test-vision-attention: tests/test_vision_attention
	./tests/test_vision_attention

tests/test_q8_0_mv_tok.o: tests/test_q8_0_mv_tok.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_q8_0_mv_tok.c

tests/test_q8_0_mv_tok: tests/test_q8_0_mv_tok.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-q8-0-mv-tok
test-q8-0-mv-tok: tests/test_q8_0_mv_tok
	./tests/test_q8_0_mv_tok

tests/test_q4_k_mv_tok.o: tests/test_q4_k_mv_tok.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_q4_k_mv_tok.c

tests/test_q4_k_mv_tok: tests/test_q4_k_mv_tok.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-q4-k-mv-tok
test-q4-k-mv-tok: tests/test_q4_k_mv_tok
	./tests/test_q4_k_mv_tok

tests/test_glm_moe_nax.o: tests/test_glm_moe_nax.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm_moe_nax.c

tests/test_glm_moe_nax: tests/test_glm_moe_nax.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-moe-nax
test-glm-moe-nax: tests/test_glm_moe_nax
	./tests/test_glm_moe_nax

tests/test_tp_expert_shares.o: tests/test_tp_expert_shares.c ds4_gpu.h ds4_gpu_tp.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_tp_expert_shares.c

tests/test_tp_expert_shares: tests/test_tp_expert_shares.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-tp-expert-shares
test-tp-expert-shares: tests/test_tp_expert_shares
	./tests/test_tp_expert_shares

tests/test_glm_indexer_nax.o: tests/test_glm_indexer_nax.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm_indexer_nax.c

tests/test_glm_indexer_nax: tests/test_glm_indexer_nax.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-indexer-nax
test-glm-indexer-nax: tests/test_glm_indexer_nax
	./tests/test_glm_indexer_nax

tests/test_glm_batch_rows.o: tests/test_glm_batch_rows.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_glm_batch_rows: tests/test_glm_batch_rows.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

GLM_ROWS_KDA = DS4_METAL_GLM_ROWS_KDA=1
GLM_ROWS_STORE = DS4_METAL_GLM_ROWS_STORE=1
GLM_ROWS_POOL = DS4_METAL_GLM_ROWS_POOL=1
GLM_ROWS_CORE = DS4_METAL_GLM_ROWS_CORE=1
GLM_ROWS_FOUR = $(GLM_ROWS_KDA) $(GLM_ROWS_STORE) $(GLM_ROWS_POOL) $(GLM_ROWS_CORE)
GLM_ROWS_STAGES = $(GLM_ROWS_FOUR) DS4_METAL_GLM_ROWS_INDEXER_Q=1

.PHONY: test-glm-batch-rows
test-glm-batch-rows: tests/test_glm_batch_rows
	$(GLM_ROWS_STAGES) ./tests/test_glm_batch_rows
	$(GLM_ROWS_STAGES) DS4_METAL_DISABLE_GLM_BATCH_ROWS=1 ./tests/test_glm_batch_rows --opt-out
	$(GLM_ROWS_STAGES) DS4_METAL_DISABLE_GLM_BATCH_INDEXED=1 ./tests/test_glm_batch_rows --indexed-opt-out
	$(GLM_ROWS_STAGES) DS4_METAL_DISABLE_GLM_BATCH_TAPES=1 ./tests/test_glm_batch_rows
	$(GLM_ROWS_FOUR) ./tests/test_glm_batch_rows
	./tests/test_glm_batch_rows
	$(GLM_ROWS_STORE) $(GLM_ROWS_POOL) $(GLM_ROWS_CORE) ./tests/test_glm_batch_rows
	$(GLM_ROWS_KDA) $(GLM_ROWS_POOL) $(GLM_ROWS_CORE) ./tests/test_glm_batch_rows
	$(GLM_ROWS_KDA) $(GLM_ROWS_STORE) $(GLM_ROWS_CORE) ./tests/test_glm_batch_rows
	$(GLM_ROWS_KDA) $(GLM_ROWS_STORE) $(GLM_ROWS_POOL) ./tests/test_glm_batch_rows

.PHONY: test-glm53-batch-rows-mtp
test-glm53-batch-rows-mtp: tests/test_glm_batch_rows
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "FAIL test-glm53-batch-rows-mtp: DS4_TEST_MODEL must name a GLM-5.3 Flash GGUF" >&2; exit 1; \
	fi
	./tests/test_glm_batch_rows --mtp "$(DS4_TEST_MODEL)"

tests/test_glm53_stream_pipeline.o: tests/test_glm53_stream_pipeline.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_glm53_stream_pipeline: tests/test_glm53_stream_pipeline.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm53-stream-pipeline
test-glm53-stream-pipeline: tests/test_glm53_stream_pipeline
	./tests/test_glm53_stream_pipeline

tests/test_glm_batch_ffn.o: tests/test_glm_batch_ffn.c ds4_unity.c $(ENGINE_SRCS) ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_glm_batch_ffn: tests/test_glm_batch_ffn.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-batch-ffn
test-glm-batch-ffn: tests/test_glm_batch_ffn
	./tests/test_glm_batch_ffn
	DS4_METAL_Q2_SLOT_SUM=0 ./tests/test_glm_batch_ffn
	DS4_METAL_DISABLE_GLM_PARALLEL_FFN=1 ./tests/test_glm_batch_ffn
	DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION=1 ./tests/test_glm_batch_ffn
	./tests/test_glm_batch_ffn --quality

tests/test_glm_attn_nax.o: tests/test_glm_attn_nax.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm_attn_nax.c

tests/test_glm_attn_nax: tests/test_glm_attn_nax.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-attn-nax
test-glm-attn-nax: tests/test_glm_attn_nax
	./tests/test_glm_attn_nax

tests/bench_glm53_prefill_parts.o: tests/bench_glm53_prefill_parts.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/bench_glm53_prefill_parts.c

tests/bench_glm53_prefill_parts: tests/bench_glm53_prefill_parts.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: bench-glm53-prefill-parts
bench-glm53-prefill-parts: tests/bench_glm53_prefill_parts

tests/test_glm_qk_lowrank_nax.o: tests/test_glm_qk_lowrank_nax.c ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_glm_qk_lowrank_nax.c

tests/test_glm_qk_lowrank_nax: tests/test_glm_qk_lowrank_nax.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-qk-lowrank-nax
test-glm-qk-lowrank-nax: tests/test_glm_qk_lowrank_nax
	./tests/test_glm_qk_lowrank_nax

tests/test_qwen4_kernels.o: tests/test_qwen4_kernels.c ds4_gpu.h ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_qwen4_kernels.c

$(QWEN4_KERNEL_TEST): tests/test_qwen4_kernels.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_muse_kernels.o: tests/test_muse_kernels.c tests/muse_ref.h tests/muse_arena.h ds4.h ds4_gpu.h models/muse/ds4_muse_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_muse_kernels.c

tests/test_muse_kernels: tests/test_muse_kernels.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-muse-kernels
test-muse-kernels: tests/test_muse_kernels
	./tests/test_muse_kernels

tests/test_hy4_kernels.o: tests/test_hy4_kernels.c tests/muse_arena.h models/hy4/ds4_hy4_gpu.h ds4.h ds4_gpu.h core/ds4_core_moe_exact.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_hy4_kernels.c

tests/test_hy4_kernels: tests/test_hy4_kernels.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-hy4-kernels
test-hy4-kernels: tests/test_hy4_kernels
	./tests/test_hy4_kernels

tests/test_ergo_gpu.o: tests/test_ergo_gpu.c models/ergo/ds4_ergo_gpu.h ds4_gpu.h gguf-tools/quants.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_ergo_gpu.c

tests/test_ergo_gpu: tests/test_ergo_gpu.o gguf-tools/quants.c ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-ergo-gpu
test-ergo-gpu: tests/test_ergo_gpu
	./tests/test_ergo_gpu

tests/test_ergo_cli.o: tests/test_ergo_cli.c tests/ergo_fixture.h ds4_cli.c ds4.h ds4_distributed.h ds4_image.h ds4_dflash_proof.h gguf-tools/quants.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -c -o $@ tests/test_ergo_cli.c

tests/test_ergo_cli: tests/test_ergo_cli.o gguf-tools/quants.c ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o linenoise.o $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS) -I. -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-ergo-cli
test-ergo-cli: tests/test_ergo_cli
	./tests/test_ergo_cli

tests/test_ergo_session.o: tests/test_ergo_session.c tests/ergo_fixture.h ds4.h ds4_distributed.h ds4_tp.h gguf-tools/quants.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ tests/test_ergo_session.c

tests/test_ergo_session: tests/test_ergo_session.o gguf-tools/quants.c $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-ergo-session
test-ergo-session: tests/test_ergo_session
	./tests/test_ergo_session

tests/test_qwen4_vision.o: tests/test_qwen4_vision.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_qwen4_vision.c

tests/test_qwen4_vision: tests/test_qwen4_vision.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

MISTRAL5_KERNEL_TEST := tests/test_mistral5_kernels
$(MISTRAL5_KERNEL_TEST): tests/test_mistral5_kernels.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_mistral5_kernels.o: tests/test_mistral5_kernels.c ds4_gpu.h ds4.h models/mistral5/ds4_mistral5_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_mistral5_kernels.c

test-mistral5-kernels: $(MISTRAL5_KERNEL_TEST)
	./$(MISTRAL5_KERNEL_TEST)
	DS4_METAL_DISABLE_METAL4=1 ./$(MISTRAL5_KERNEL_TEST)

tests/test_carbon_roofline_kernels.o: tests/test_carbon_roofline_kernels.c ds4_gpu.h ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ tests/test_carbon_roofline_kernels.c

tests/test_carbon_roofline_kernels: tests/test_carbon_roofline_kernels.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-carbon-roofline-kernels
test-carbon-roofline-kernels: tests/test_carbon_roofline_kernels
	./tests/test_carbon_roofline_kernels
	DS4_METAL_DISABLE_METAL4=1 ./tests/test_carbon_roofline_kernels

.PHONY: test-qwen4-kernels test-qwen4-q2 test-qwen4-vision
test-qwen4-kernels: $(QWEN4_KERNEL_TEST)
	./$(QWEN4_KERNEL_TEST)
	DS4_METAL_DISABLE_QWEN4_ROWS_FORMS=1 ./$(QWEN4_KERNEL_TEST)
	DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1 DS4_METAL_QWEN4_HC_DOWN_NR0=2 ./$(QWEN4_KERNEL_TEST)
	DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1 DS4_METAL_QWEN4_HC_DOWN_NR0=4 ./$(QWEN4_KERNEL_TEST)
	DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1 DS4_METAL_QWEN4_QKV_GATE_JOIN=1 ./$(QWEN4_KERNEL_TEST)
	DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1 DS4_METAL_QWEN4_GATE_MIX_NSG=8 ./$(QWEN4_KERNEL_TEST)
	DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1 DS4_METAL_QWEN4_GATE_MIX_NSG=16 ./$(QWEN4_KERNEL_TEST)

test-qwen4-q2: $(QWEN4_KERNEL_TEST) tests/test_qwen4_moe_mm_specialize
	DS4_TEST_QWEN4_MV_EXACT=1 ./$(QWEN4_KERNEL_TEST)
	./tests/test_qwen4_moe_mm_specialize

test-qwen4-vision: tests/test_qwen4_vision
	@if [ -z "$(DS4_QWEN4_SNAPSHOT)" ] || [ -z "$(DS4_QWEN4_MMPROJ)" ] || [ -z "$(DS4_QWEN4_IMAGE)" ]; then \
		echo "test-qwen4-vision: skipped, set DS4_QWEN4_SNAPSHOT, DS4_QWEN4_MMPROJ and DS4_QWEN4_IMAGE"; \
	else \
		python3 tests/qwen4_vision_ref.py --snapshot "$(DS4_QWEN4_SNAPSHOT)" --mmproj "$(DS4_QWEN4_MMPROJ)" --image "$(DS4_QWEN4_IMAGE)"; \
	fi

tests/test_glm_attention.o: tests/test_glm_attention.c ds4.h ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_glm_attention: tests/test_glm_attention.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-glm-attention
test-glm-attention: tests/test_glm_attention
	./tests/test_glm_attention

tests/test_ssd_cache: tests/test_ssd_cache.c ds4_ssd.c ds4_ssd.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_ssd_cache.c ds4_ssd.c

.PHONY: test-ssd-cache
test-ssd-cache: tests/test_ssd_cache
	./tests/test_ssd_cache

tests/test_engram: tests/test_engram.c ds4_engram.c ds4_engram.h core/ds4_core_disk_rows.c ds4_status.c
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -o $@ tests/test_engram.c ds4_engram.c core/ds4_core_disk_rows.c ds4_status.c $(LDLIBS)

.PHONY: test-engram
test-engram: tests/test_engram
	./tests/test_engram

tests/test_deepseek41_gguf.o: tests/test_deepseek41_gguf.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_engram.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -DDS4_NO_GPU -I. -c -o $@ $<

tests/test_deepseek41_gguf: tests/test_deepseek41_gguf.o $(filter-out ds4_cpu.o,$(CPU_CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -o $@ $^ $(CPU_LDLIBS)

.PHONY: test-deepseek41-gguf
test-deepseek41-gguf: tests/test_deepseek41_gguf
	./tests/test_deepseek41_gguf

tests/test_qwen4_ngrams.o: tests/test_qwen4_ngrams.c ds4_unity.c $(ENGINE_SRCS) ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_qwen4_ngrams: tests/test_qwen4_ngrams.o $(filter-out ds4_cpu.o,$(CPU_CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-ngrams
test-qwen4-ngrams: tests/test_qwen4_ngrams
	./tests/test_qwen4_ngrams

tests/test_qwen4_ngram_state.o: tests/test_qwen4_ngram_state.c ds4_unity.c $(ENGINE_SRCS) ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_qwen4_ngram_state: tests/test_qwen4_ngram_state.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

tests/test_qwen4_ngram_gpu.o: tests/test_qwen4_ngram_gpu.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_qwen4_ngram_gpu: tests/test_qwen4_ngram_gpu.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-ngram-gpu
test-qwen4-ngram-gpu: tests/test_qwen4_ngram_gpu
	./tests/test_qwen4_ngram_gpu

tests/test_qwen4_tp_batch_split.o: tests/test_qwen4_tp_batch_split.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_qwen4_tp_batch_split: tests/test_qwen4_tp_batch_split.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

test-qwen4-tp-batch-split: tests/test_qwen4_tp_batch_split
	./tests/test_qwen4_tp_batch_split

tests/test_qwen4_round.o: tests/test_qwen4_round.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_gpu.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -Wno-unused-function -I. -c -o $@ $<

tests/test_qwen4_round: tests/test_qwen4_round.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen4-round
test-qwen4-round: tests/test_qwen4_round
	DS4_QWEN4_BATCH_WIDE16=1 ./tests/test_qwen4_round "$(DS4_TEST_MODEL)"
	./tests/test_qwen4_round "$(DS4_TEST_MODEL)" hashes
	./tests/test_qwen4_round "$(DS4_TEST_MODEL)" image
	DS4_SPEC_WINDOW=3 DS4_SPEC_WINDOW_DEPTH=1 DS4_QWEN4_BATCH_WIDE16=1 ./tests/test_qwen4_round "$(DS4_TEST_MODEL)" wide-window

tests/test_qwen4_prefill.o: tests/test_qwen4_prefill.c ds4.h
	$(CC) $(QUALITY_CFLAGS) -I. -c -o $@ $<

tests/test_qwen4_prefill: tests/test_qwen4_prefill.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

ds4.o $(FAMILY_OBJS) ds4_cpu.o ds4_cpu_test_hooks.o ds4_metal.o tests/test_qwen4_kernels.o tests/test_qwen4_ngram_state.o tests/test_qwen4_ngram_gpu.o tests/test_qwen4_round.o: models/qwen4/ds4_qwen4_vision.h

tests/test_layer_pack.o: tests/test_layer_pack.c ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_layer_pack: tests/test_layer_pack.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ds4_cpu_test_hooks.o: ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_image.h ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -DDS4_TEST_HOOKS -c -o $@ ds4_unity.c

tests/test_engine_mgpu_placement.o: tests/test_engine_mgpu_placement.c ds4.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_engine_mgpu_placement: tests/test_engine_mgpu_placement.o ds4_cpu_test_hooks.o core/ds4_core_disk_rows.o core/ds4_core_stage_shard.o ds4_image.o ds4_distributed.o ds4_coprefill.o ds4_tp.o ds4_ssd.o ds4_engram.o ds4_layer_pack.o ds4_status.o ds4_dflash_proof.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_sampling.o: tests/test_sampling.c ds4.h
	$(CC) $(CFLAGS) -fno-finite-math-only -DDS4_TEST_HOOKS -I. -c -o $@ $<

tests/test_sampling: tests/test_sampling.o ds4_cpu_test_hooks.o core/ds4_core_disk_rows.o core/ds4_core_stage_shard.o ds4_image.o ds4_distributed.o ds4_coprefill.o ds4_tp.o ds4_ssd.o ds4_engram.o ds4_layer_pack.o ds4_status.o ds4_dflash_proof.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_session_state.o: tests/test_session_state.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_gpu.h ds4_image.h ds4_tp.h ds4_kvstore.h
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -I. -c -o $@ $<

tests/test_session_state: tests/test_session_state.o ds4_kvstore.o $(filter-out ds4_cpu.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_session_state_gpu.o: tests/test_session_state.c ds4_unity.c $(ENGINE_SRCS) ds4.h ds4_gpu.h ds4_image.h ds4_tp.h ds4_kvstore.h
	$(CC) $(CFLAGS) -Wno-unused-function -I. -c -o $@ $<

tests/test_session_state_gpu: tests/test_session_state_gpu.o ds4_kvstore.o $(filter-out ds4.o $(FAMILY_OBJS),$(CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_tp_commands.o: tests/test_tp_commands.c tests/tp_select_world.h ds4_tp.c ds4_tp.h ds4.h ds4_gpu_tp.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_tp_commands: tests/test_tp_commands.o $(filter-out ds4_tp.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_hy4_tp_schedule.o: tests/test_hy4_tp_schedule.c models/hy4/ds4_hy4.c models/hy4/ds4_hy4_gpu.h ds4_internal.h ds4_gpu.h ds4_tp.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_hy4_tp_schedule: tests/test_hy4_tp_schedule.o
	$(CC) $(CFLAGS) -Wl,-dead_strip -o $@ $^

.PHONY: test-hy4-tp-schedule
test-hy4-tp-schedule: tests/test_hy4_tp_schedule
	./tests/test_hy4_tp_schedule

tests/test_tp_rdma.o: tests/test_tp_rdma.c tests/tp_select_world.h ds4_tp.c ds4_tp.h ds4.h ds4_gpu_tp.h core/ds4_core_rows_follow.h core/ds4_core_decode_follow.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_tp_rdma: tests/test_tp_rdma.o $(filter-out ds4_tp.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_tp_rdma_stub.o: tests/test_tp_rdma.c tests/tp_select_world.h ds4_tp.c ds4_tp.h ds4.h ds4_gpu_tp.h core/ds4_core_rows_follow.h core/ds4_core_decode_follow.h core/ds4_core_moe_exact.h tests/verbs-stub/infiniband/verbs.h
	$(CC) $(CFLAGS) -I. -isystem tests/verbs-stub -c -o $@ $<

tests/test_tp_rdma_stub: tests/test_tp_rdma_stub.o $(filter-out ds4_tp.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_tp_mtl_reg: tests/test_tp_mtl_reg.m
	$(CC) $(OBJCFLAGS) -o $@ $< -framework Foundation -framework Metal -ldl

tests/test_tp_link.o: tests/test_tp_link.c ds4_tp.h ds4.h ds4_gpu_tp.h core/ds4_core_rows_follow.h core/ds4_core_decode_follow.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_tp_link: tests/test_tp_link.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

tests/test_tp_tcp.o: tests/test_tp_tcp.c ds4_tp.c ds4_tp.h ds4_peer_socket.h ds4.h ds4_gpu_tp.h core/ds4_core_rows_follow.h core/ds4_core_decode_follow.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_tp_tcp: tests/test_tp_tcp.o $(filter-out ds4_tp.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

ds4_distributed_test_hooks.o: ds4_distributed.c ds4_distributed.h ds4_peer_socket.h ds4_link_auth.h ds4_internal.h ds4.h ds4_ssd.h ds4_dflash_proof.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -c -o $@ ds4_distributed.c

tests/test_multi_machine.o: tests/test_multi_machine.c ds4_tp.c ds4_tp.h ds4_peer_socket.h ds4.h ds4_gpu_tp.h ds4_internal.h ds4_dflash_proof.h core/ds4_core_moe_exact.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_multi_machine: tests/test_multi_machine.o ds4_distributed_test_hooks.o $(filter-out ds4_tp.o ds4_distributed.o,$(CPU_CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-multi-machine
test-multi-machine: tests/test_multi_machine
	./tests/test_multi_machine

.PHONY: test-session-state
test-session-state: tests/test_session_state tests/test_session_state_gpu tests/test_tp_commands tests/test_tp_rdma tests/test_tp_rdma_stub \
	tests/test_tp_tcp tests/test_hy4_tp_schedule
	./tests/test_session_state
	./tests/test_session_state_gpu
	./tests/test_tp_commands
	./tests/test_tp_rdma
	./tests/test_tp_rdma_stub
	./tests/test_tp_tcp
	./tests/test_hy4_tp_schedule

.PHONY: test-tp-token-hello
test-tp-token-hello: tests/test_tp_link
	@set -e; \
	ta=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef; \
	tb=fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_1.log 2>&1 & p1=$$!; \
	wait $$p0 || { echo 'TP token: one token on both ranks did not join - logs at /tmp/ds4_tp_token_*.log' >&2; exit 1; }; \
	wait $$p1 || { echo 'TP token: one token on both ranks did not join - logs at /tmp/ds4_tp_token_*.log' >&2; exit 1; }; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q "this end holds this run's token and the other does not" /tmp/ds4_tp_token_0.log || \
	   ! grep -q 'the other end holds a run token and this end has none' /tmp/ds4_tp_token_1.log; then \
	  echo 'TP token: a token on one rank only was not refused on both - logs at /tmp/ds4_tp_token_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	DS4_TP_TOKEN=$$tb ./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 >/tmp/ds4_tp_token_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q "does not hold this run's token" /tmp/ds4_tp_token_0.log || \
	   ! grep -q "does not hold this run's token" /tmp/ds4_tp_token_1.log; then \
	  echo 'TP token: two different tokens were not refused on both - logs at /tmp/ds4_tp_token_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 3 >/tmp/ds4_tp_token_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 3 >/tmp/ds4_tp_token_1.log 2>&1 & p1=$$!; \
	sleep 1; \
	DS4_TP_TOKEN=$$ta ./tests/test_tp_link 2 127.0.0.1 $$port tcp '' '' 3 >/tmp/ds4_tp_token_2.log 2>&1 & p2=$$!; \
	wait $$p0 && wait $$p1 && wait $$p2 || { echo 'TP token: three ranks with one token did not join - logs at /tmp/ds4_tp_token_*.log' >&2; exit 1; }; \
	echo 'TP token: one token joins, one-sided and mismatched tokens refused on both sides, three ranks join'

.PHONY: test-tp-dense-shares-hello
test-tp-dense-shares-hello: tests/test_tp_link
	@set -e; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_DENSE_SHARES=2,1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	DS4_TP_DENSE_SHARES=1,1 ./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'dense shares differ (this side 2,1, peer 1,1)' /tmp/ds4_tp_dense_0.log || \
	   ! grep -q 'dense shares differ (this side 1,1, peer 2,1)' /tmp/ds4_tp_dense_1.log; then \
	  echo 'TP dense shares: a mismatched pair was not refused - logs at /tmp/ds4_tp_dense_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_DENSE_SHARES=2,1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	DS4_TP_DENSE_SHARES=2,1 ./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	wait $$p0; wait $$p1; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_PREFILL_DENSE_SHARES=3,1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'prefill dense shares differ (this side 3,1, peer even)' /tmp/ds4_tp_dense_0.log || \
	   ! grep -q 'prefill dense shares differ (this side even, peer 3,1)' /tmp/ds4_tp_dense_1.log; then \
	  echo 'TP prefill dense shares: a mismatched pair was not refused - logs at /tmp/ds4_tp_dense_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_PREFILL_ROWS_SHARES=45,19 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'prefill rows shares differ (this side 45,19, peer even)' /tmp/ds4_tp_dense_0.log || \
	   ! grep -q 'prefill rows shares differ (this side even, peer 45,19)' /tmp/ds4_tp_dense_1.log; then \
	  echo 'TP prefill rows shares: a mismatched pair was not refused - logs at /tmp/ds4_tp_dense_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_QWEN4_TP_SHARED_SPLIT=1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'DS4_QWEN4_TP_SHARED_SPLIT is set on this side and unset on the peer' /tmp/ds4_tp_dense_0.log || \
	   ! grep -q 'DS4_QWEN4_TP_SHARED_SPLIT is unset on this side and set on the peer' /tmp/ds4_tp_dense_1.log; then \
	  echo 'TP split switches: a pair that differs was not refused - logs at /tmp/ds4_tp_dense_*.log' >&2; exit 1; \
	fi; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_PREFILL_FOLLOW=1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_dense_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'DS4_TP_PREFILL_FOLLOW is set on this side and unset on the peer' /tmp/ds4_tp_dense_0.log || \
	   ! grep -q 'DS4_TP_PREFILL_FOLLOW is unset on this side and set on the peer' /tmp/ds4_tp_dense_1.log; then \
	  echo 'TP prefill follow: a pair that differs was not refused - logs at /tmp/ds4_tp_dense_*.log' >&2; exit 1; \
	fi; \
	echo 'TP dense shares and split switches: mismatches refused on both ranks, naming them; a match runs: ok'

.PHONY: test-tp-mesh-loopback
test-tp-mesh-loopback: tests/test_tp_link tests/test_tp_commands
	@set -e; \
	for world in 3 4; do \
	  port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	  pids=; \
	  ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' $$world \
	    >/tmp/ds4_tp_mesh_0.log 2>&1 & pids="$$pids $$!"; \
	  sleep 1; \
	  rank=1; while [ $$rank -lt $$world ]; do \
	    ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' $$world \
	      >/tmp/ds4_tp_mesh_$$rank.log 2>&1 & pids="$$pids $$!"; \
	    sleep 1; rank=$$((rank + 1)); \
	  done; \
	  fail=0; \
	  for pid in $$pids; do wait $$pid || fail=1; done; \
	  if [ $$fail -ne 0 ] || ! grep -q 'mesh: rank 0 of '$$world', a link to every other rank' /tmp/ds4_tp_mesh_0.log; then \
	    echo "TP mesh loopback at world $$world FAILED - logs at /tmp/ds4_tp_mesh_*.log" >&2; exit 1; \
	  fi; \
	  echo "TP mesh loopback (world $$world, every rank linked to every other, gate/batch/big/rows): ok"; \
	done; \
	port=$$((40000 + ($$$$ + 7) % 20000)); pids=; \
	for rank in 0 1 2; do \
	  DS4_TEST_TP_MESH_EXIT=2 ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' 3 \
	    >/tmp/ds4_tp_mesh_$$rank.log 2>&1 & pids="$$pids $$!"; sleep 1; \
	done; \
	set -- $$pids; r0=0; wait $$1 || r0=$$?; r1=0; wait $$2 || r1=$$?; wait $$3 || true; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'the link from rank 0 to rank 2 failed' /tmp/ds4_tp_mesh_0.log || \
	   ! grep -q 'the link from rank 1 to rank 2 failed' /tmp/ds4_tp_mesh_1.log; then \
	  echo 'TP mesh: a rank that died was not named by both survivors - logs at /tmp/ds4_tp_mesh_*.log' >&2; exit 1; \
	fi; \
	echo 'TP mesh: rank 2 dying mid-run fails ranks 0 and 1, each naming its link to rank 2: ok'; \
	port=$$((40000 + ($$$$ + 11) % 20000)); pids=; \
	for rank in 0 1 2; do \
	  DS4_TEST_TP_SELECT_EXIT=l ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' 3 \
	    >/tmp/ds4_tp_mesh_$$rank.log 2>&1 & pids="$$pids $$!"; sleep 1; \
	done; \
	set -- $$pids; wait $$1 || true; r1=0; wait $$2 || r1=$$?; r2=0; wait $$3 || r2=$$?; \
	if [ $$r1 -eq 0 ] || [ $$r2 -eq 0 ] || \
	   ! grep -q 'the link from rank 1 to rank 0 failed' /tmp/ds4_tp_mesh_1.log || \
	   ! grep -q 'the link from rank 2 to rank 0 failed' /tmp/ds4_tp_mesh_2.log; then \
	  echo 'TP mesh: rank 0 dying at a select gate was not named by both receivers - logs at /tmp/ds4_tp_mesh_*.log' >&2; exit 1; \
	fi; \
	echo 'TP mesh: rank 0 dying at a select gate fails ranks 1 and 2, each naming its link to rank 0: ok'; \
	port=$$((40000 + ($$$$ + 13) % 20000)); pids=; \
	for rank in 0 1 2; do \
	  DS4_TEST_TP_SELECT_EXIT=r ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' 3 \
	    >/tmp/ds4_tp_mesh_$$rank.log 2>&1 & pids="$$pids $$!"; sleep 1; \
	done; \
	set -- $$pids; r0=0; wait $$1 || r0=$$?; wait $$2 || true; wait $$3 || true; \
	if [ $$r0 -eq 0 ] || ! grep -q 'the link from rank 0 to rank 1 failed' /tmp/ds4_tp_mesh_0.log; then \
	  echo 'TP mesh: a receiver dying at a select gate was not named by rank 0 - logs at /tmp/ds4_tp_mesh_*.log' >&2; exit 1; \
	fi; \
	echo 'TP mesh: rank 1 dying at a select gate fails rank 0, naming its link to rank 1: ok'

.PHONY: test-tp-carry-loopback
test-tp-carry-loopback: tests/test_tp_link
	@set -e; \
	for world in 2 3; do \
	  port=$$((40000 + ($$$$ + 17 + 4 * world) % 20000)); pids=; rank=0; \
	  while [ $$rank -lt $$world ]; do \
	    env DS4_TEST_TP_LINK_MAX_ROWS=512 ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' $$world \
	      >/tmp/ds4_tp_carry_$$rank.log 2>&1 & pids="$$pids $$!"; \
	    sleep 1; rank=$$((rank + 1)); \
	  done; \
	  fail=0; \
	  for pid in $$pids; do wait $$pid || fail=1; done; \
	  rank=0; while [ $$rank -lt $$world ]; do \
	    grep -q "prefill chunk barrier with every rank's figures and plan: PASS" /tmp/ds4_tp_carry_$$rank.log || fail=1; \
	    rank=$$((rank + 1)); \
	  done; \
	  if [ $$fail -ne 0 ]; then \
	    echo "TP prefill chunk barrier at world $$world FAILED - logs at /tmp/ds4_tp_carry_*.log" >&2; exit 1; \
	  fi; \
	  port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); pids=; rank=0; \
	  while [ $$rank -lt $$world ]; do \
	    env DS4_TEST_TP_LINK_MAX_ROWS=512 DS4_TEST_TP_OTHER_PLAN=$$((world - 1)) \
	      ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' $$world \
	      >/tmp/ds4_tp_carry_$$rank.log 2>&1 & pids="$$pids $$!"; \
	    sleep 1; rank=$$((rank + 1)); \
	  done; \
	  fail=0; \
	  for pid in $$pids; do if wait $$pid; then fail=1; fi; done; \
	  rank=0; while [ $$rank -lt $$world ]; do \
	    grep -q 'the ranks hold different prefill plans' /tmp/ds4_tp_carry_$$rank.log || fail=1; \
	    rank=$$((rank + 1)); \
	  done; \
	  if [ $$fail -ne 0 ]; then \
	    echo "TP prefill chunk barrier at world $$world: a rank holding another plan was not refused by every rank - logs at /tmp/ds4_tp_carry_*.log" >&2; exit 1; \
	  fi; \
	  echo "TP prefill chunk barrier (world $$world, figures and plan to every rank, another plan refused by every rank): ok"; \
	done

.PHONY: test-tp-split-loopback
test-tp-split-loopback: tests/test_tp_link
	@set -e; \
	port=$$((40000 + ($$$$ + 29) % 20000)); \
	for world in 2 3; do \
	  for arm in agreed other-epoch off-blocks; do \
	    port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); extra=DS4_TEST_TP_SPLIT=1; \
	    if [ $$arm = other-epoch ]; then extra=DS4_TEST_TP_OTHER_EPOCH=$$((world - 1)); fi; \
	    if [ $$arm = off-blocks ]; then extra=DS4_TEST_TP_SPLIT_OFF_BLOCKS=1; fi; \
	    pids=; rank=0; \
	    while [ $$rank -lt $$world ]; do \
	      env DS4_TEST_TP_LINK_MAX_ROWS=512 DS4_TEST_TP_SPLIT=1 $$extra \
	        ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' $$world \
	        >/tmp/ds4_tp_split_$$rank.log 2>&1 & pids="$$pids $$!"; \
	      sleep 1; rank=$$((rank + 1)); \
	    done; \
	    passed=0; \
	    for pid in $$pids; do if wait $$pid; then passed=$$((passed + 1)); fi; done; \
	    fail=0; \
	    if [ $$arm = agreed ]; then \
	      [ $$passed -eq $$world ] || fail=1; \
	      rank=0; while [ $$rank -lt $$world ]; do \
	        grep -q "decode split at epoch 4, every worker's figure with the leader: PASS" /tmp/ds4_tp_split_$$rank.log || fail=1; \
	        rank=$$((rank + 1)); \
	      done; \
	    else \
	      [ $$passed -eq 0 ] || fail=1; \
	    fi; \
	    if [ $$arm = other-epoch ]; then \
	      grep -q 'the ranks hold different decode splits: the leader moved to epoch 1' /tmp/ds4_tp_split_0.log || fail=1; \
	    fi; \
	    if [ $$arm = off-blocks ]; then \
	      grep -q 'refused it and stays at epoch 0' /tmp/ds4_tp_split_0.log || fail=1; \
	      rank=0; while [ $$rank -lt $$world ]; do \
	        grep -q 'balance move refused on rank .* do not tile 0..63 in blocks of 8' /tmp/ds4_tp_split_$$rank.log || fail=1; \
	        rank=$$((rank + 1)); \
	      done; \
	    fi; \
	    if [ $$fail -ne 0 ]; then \
	      echo "TP decode split at world $$world, arm $$arm FAILED - logs at /tmp/ds4_tp_split_*.log" >&2; exit 1; \
	    fi; \
	    echo "TP decode split (world $$world, $$arm): ok"; \
	  done; \
	done; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	DS4_TP_DECODE_FOLLOW=1 ./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_split_0.log 2>&1 & p0=$$!; \
	sleep 1; \
	./tests/test_tp_link 1 127.0.0.1 $$port tcp '' '' 2 \
	  >/tmp/ds4_tp_split_1.log 2>&1 & p1=$$!; \
	r0=0; wait $$p0 || r0=$$?; r1=0; wait $$p1 || r1=$$?; \
	if [ $$r0 -eq 0 ] || [ $$r1 -eq 0 ] || \
	   ! grep -q 'DS4_TP_DECODE_FOLLOW is set on this side and unset on the peer' /tmp/ds4_tp_split_0.log || \
	   ! grep -q 'DS4_TP_DECODE_FOLLOW is unset on this side and set on the peer' /tmp/ds4_tp_split_1.log; then \
	  echo 'TP decode follow: a pair that differs was not refused - logs at /tmp/ds4_tp_split_*.log' >&2; exit 1; \
	fi; \
	echo 'TP decode follow: a pair whose switch differs is refused on both ranks, naming it: ok'

.PHONY: test-tp-schedules-loopback
test-tp-schedules-loopback: tests/test_tp_link tests/test_tp_commands
	./tests/test_tp_commands | grep 'TP schedules'
	@set -e; \
	for run in mesh:5 mesh:8 heads:5 heads:6 heads:7 heads:8 cube:8 ring:5 ring:8; do \
	  kind=$${run%%:*}; world=$${run##*:}; \
	  case $$kind in mesh) sw=;; heads) sw=DS4_TP_SCHEDULE_HEADS=1;; \
	    cube) sw=DS4_TP_SCHEDULE_CUBE=1;; ring) sw=DS4_TP_SCHEDULE_RING=1;; esac; \
	  port=$$((40000 + ($$$$ + world * 13 + $${#kind}) % 20000)); pids=; rank=0; \
	  while [ $$rank -lt $$world ]; do \
	    env DS4_TEST_TP_LINK_MAX_ROWS=512 $$sw \
	      ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' $$world \
	      >/tmp/ds4_tp_sched_$$rank.log 2>&1 & pids="$$pids $$!"; \
	    sleep 0.5; rank=$$((rank + 1)); \
	  done; \
	  fail=0; for pid in $$pids; do wait $$pid || fail=1; done; \
	  if [ $$fail -ne 0 ] || ! grep -q "mesh: rank 0 of $$world,.*$$kind schedule" /tmp/ds4_tp_sched_0.log; then \
	    echo "TP $$kind schedule at world $$world FAILED - logs at /tmp/ds4_tp_sched_*.log" >&2; exit 1; \
	  fi; \
	  echo "TP $$kind schedule at world $$world over loopback (gate/batch/big): ok"; \
	done

.PHONY: test-tp-adoption-loopback
test-tp-adoption-loopback: tests/test_tp_link tests/test_tp_commands
	./tests/test_tp_commands
	@set -e; \
	port=$$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'); \
	pids=; \
	./tests/test_tp_link 0 127.0.0.1 $$port tcp '' '' 4 \
	  >/tmp/ds4_tp_adopt_0.log 2>&1 & pids="$$pids $$!"; \
	sleep 1; \
	for rank in 1 2 3; do \
	  DS4_TEST_TP_WORKER_WORLD=0 \
	    ./tests/test_tp_link $$rank 127.0.0.1 $$port tcp '' '' 4 \
	    >/tmp/ds4_tp_adopt_$$rank.log 2>&1 & pids="$$pids $$!"; \
	  sleep 1; \
	done; \
	fail=0; \
	for pid in $$pids; do \
	  wait $$pid || fail=1; \
	done; \
	if [ $$fail -ne 0 ]; then \
	  echo 'TP adoption loopback FAILED - logs at /tmp/ds4_tp_adopt_*.log' >&2; exit 1; \
	fi; \
	echo 'TP adoption loopback (leader world 4, unset workers adopt): ok'


ds4_test: ds4_test.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(QWEN_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_test.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(QWEN_OBJS) $(CORE_OBJS) $(METAL_LDLIBS)

ds4_agent_test: ds4_agent_test.o ds4_help.o ds4_prompt_prefix.o ds4_spec_prefill.o ds4_web.o ds4_kvstore.o linenoise.o ds4_distributed_test_hooks.o $(filter-out ds4_distributed.o,$(CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

ds4_server_test.o: ds4_server.c ds4.h ds4_kvstore.h ds4_spec_prefill.h ds4_qwen_scorer.h ds4_help.h ds4_dflash_proof.h
	$(CC) $(CFLAGS) -DDS4_SERVER_TEST -Wno-unused-function -c -o $@ ds4_server.c

ds4_server_test: ds4_server_test.o ds4_help.o ds4_kvstore.o ds4_spec_prefill.o rax.o $(QWEN_OBJS) ds4_distributed_test_hooks.o $(filter-out ds4_distributed.o,$(CORE_OBJS))
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-server-protocol
test-server-protocol: ds4_server_test tests/hy4_marker_texts.txt
	./ds4_server_test

tests/test_prompt_prefix.o: tests/test_prompt_prefix.c ds4_prompt_prefix.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_prompt_prefix: tests/test_prompt_prefix.o ds4_prompt_prefix.o
	$(CC) $(CFLAGS) -o $@ $^

tests/test_qwen_tokenizer.o: tests/test_qwen_tokenizer.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_qwen_tokenizer: tests/test_qwen_tokenizer.o $(CPU_CORE_OBJS) rax.o
	$(CC) $(CFLAGS) -o $@ $^ $(CPU_LDLIBS)

.PHONY: test-qwen-tokenizer
test-qwen-tokenizer: tests/test_qwen_tokenizer
	python3 tests/test_qwen_tokenizer_parity.py

.PHONY: test-hy4-tokenizer
test-hy4-tokenizer: tests/test_qwen_tokenizer
	@if [ ! -f "$(DS4_HY4_MODEL)" ]; then \
		echo "test-hy4-tokenizer: FAIL, DS4_HY4_MODEL names no model file ($(DS4_HY4_MODEL))" >&2; exit 1; \
	fi
	@if [ ! -f "$(DS4_HY4_TOKENIZER)" ]; then \
		echo "test-hy4-tokenizer: FAIL, DS4_HY4_TOKENIZER names no tokenizer.json ($(DS4_HY4_TOKENIZER))" >&2; exit 1; \
	fi
	python3 tests/test_qwen_tokenizer_parity.py --case hy4 "$(DS4_HY4_MODEL)" "$(DS4_HY4_TOKENIZER)"

tests/test_qwen_template.o: tests/test_qwen_template.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_qwen_template: tests/test_qwen_template.o $(CPU_CORE_OBJS) rax.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(METAL_LDLIBS)

.PHONY: test-qwen-template
test-qwen-template: tests/test_qwen_template
	python3 tests/test_qwen_template_parity.py

tests/test_qwen_scorer_parse.o: tests/test_qwen_scorer_parse.c ds4_qwen_scorer.h ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_qwen_scorer_parse: tests/test_qwen_scorer_parse.o ds4_qwen_scorer.o $(CPU_CORE_OBJS) rax.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(METAL_LDLIBS)

HY4_TEMPLATE_CASES = tests/fixtures/qwen_scorer_parse/hy4-single.json tests/fixtures/qwen_scorer_parse/hy4-tool.json tests/test_spec_prefill_native_hy4.json

.PHONY: test-hy4-template
test-hy4-template:
	python3 tests/qwen_scorer_parse_ref.py --hy4-template tests/fixtures/hy4_chat_template.jinja $(HY4_TEMPLATE_CASES)

.PHONY: test-qwen-scorer-parse
test-qwen-scorer-parse: tests/test_qwen_scorer_parse test-hy4-template
	python3 tests/test_qwen_scorer_parse_parity.py

.PHONY: test-qwen-numerical
test-qwen-numerical: tests/test_qwen_numerical
	python3 tests/qwen_numerical_ref.py gguf/Qwen3.5-0.8B-BF16-ref.gguf tests/fixtures/qwen_numerical/hello.json > /tmp/py_ref.json
	./tests/test_qwen_numerical gguf/Qwen3.5-0.8B-BF16-ref.gguf tests/fixtures/qwen_numerical/hello.json > /tmp/c_ref.json
	python3 tests/qwen_parity.py /tmp/py_ref.json /tmp/c_ref.json

.PHONY: test-qwen-scorer-select
test-qwen-scorer-select: tests/test_qwen_scorer_select
	python3 tests/test_qwen_scorer_select_parity.py

tests/test_qwen_scorer_select: tests/test_qwen_scorer_select.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o $@ $< -lm

.PHONY: test-qwen-scorer-e2e
test-qwen-scorer-e2e: tests/test_qwen_scorer_e2e
	python3 tests/test_qwen_scorer_e2e_parity.py

tests/test_qwen35_metal.o: tests/test_qwen35_metal.c ds4_gpu.h ds4_qwen_config.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_qwen35_metal: tests/test_qwen35_metal.o ds4_metal.o ds4_ssd.o ds4_image.o ds4_status.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen35-metal
test-qwen35-metal: tests/test_qwen35_metal
	./tests/test_qwen35_metal

tests/tmp_long_multi.txt: tests/make_long_multi_fixture.py tests/long_context_story_prompt.txt
	python3 tests/make_long_multi_fixture.py $@

.PHONY: test-qwen-gates
test-qwen-gates: ds4_agent_test tests/tmp_long_multi.txt tests/test_spec_prefill_native tests/test_qwen35_metal tests/test_qwen_lifecycle tests/test_spec_prefill_no_backend tests/test_spec_prefill_syntax tests/test_spec_prefill_tokenizers tests/test_qwen_yarn tests/test_spec_prefill_limits test-hy4-template
	./ds4_agent_test
	./tests/test_qwen35_metal
	./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf
	./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf --fixture tests/spec_prefill_qwen_long.txt --syntax qwen
	./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf --fixture tests/test_spec_prefill_native_hy4.txt --syntax hy4
	DS4_LC_HASH=1 ./tests/test_qwen_lifecycle gguf/Qwen3.5-0.8B-Q4_K_M.gguf
	./tests/test_spec_prefill_no_backend
	./tests/test_spec_prefill_syntax
	./tests/test_spec_prefill_tokenizers
	./tests/test_qwen_yarn
	./tests/test_spec_prefill_limits gguf/Qwen3.5-0.8B-Q4_K_M.gguf

.PHONY: test-qwen-c-review
test-qwen-c-review: tests/qwen_native_quality
	bash tests/qwen_c_review_gate.sh

tests/qwen_native_quality.o: tests/qwen_native_quality.c ds4_qwen_runtime.h ds4_qwen_scorer.h ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/qwen_native_quality: tests/qwen_native_quality.o ds4_qwen_runtime.o ds4_qwen_scorer.o $(CORE_OBJS) rax.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

ds4_qwen_lifecycle.o: ds4_qwen_lifecycle.c ds4_qwen_lifecycle.h ds4_qwen_runtime.h ds4_qwen_scorer.h ds4_spec_prefill.h ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

ds4-server-native: jucee-engine

tests/test_qwen_lifecycle.o: tests/test_qwen_lifecycle.c ds4_qwen_lifecycle.h ds4_qwen_runtime.h ds4_qwen_scorer.h ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_qwen_lifecycle: tests/test_qwen_lifecycle.o ds4_qwen_lifecycle.o ds4_qwen_runtime.o ds4_qwen_scorer.o $(CORE_OBJS) rax.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-qwen-lifecycle
test-qwen-lifecycle: tests/test_qwen_lifecycle
	./tests/test_qwen_lifecycle gguf/Qwen3.5-0.8B-Q4_K_M.gguf

tests/test_spec_prefill_native.o: tests/test_spec_prefill_native.c ds4_spec_prefill.h ds4_qwen_lifecycle.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_spec_prefill_native: tests/test_spec_prefill_native.o ds4_spec_prefill.o ds4_qwen_lifecycle.o ds4_qwen_runtime.o ds4_qwen_scorer.o $(CORE_OBJS) rax.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-spec-prefill-native
test-spec-prefill-native: tests/test_spec_prefill_native
	./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf
	./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf --fixture tests/test_spec_prefill_native_hy4.txt --syntax hy4

tests/test_spec_prefill_limits.o: tests/test_spec_prefill_limits.c ds4_spec_prefill.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_spec_prefill_limits: tests/test_spec_prefill_limits.o ds4_spec_prefill.o ds4_qwen_lifecycle.o ds4_qwen_runtime.o ds4_qwen_scorer.o $(CORE_OBJS) rax.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ $(METAL_LDLIBS)

.PHONY: test-spec-prefill-limits
test-spec-prefill-limits: tests/test_spec_prefill_limits
	./tests/test_spec_prefill_limits gguf/Qwen3.5-0.8B-Q4_K_M.gguf

tests/test_spec_prefill_no_backend.o: tests/test_spec_prefill_no_backend.c ds4_spec_prefill.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_spec_prefill_no_backend: tests/test_spec_prefill_no_backend.o ds4_spec_prefill.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ -lpthread

.PHONY: test-spec-prefill-no-backend
test-spec-prefill-no-backend: tests/test_spec_prefill_no_backend
	./tests/test_spec_prefill_no_backend

tests/test_spec_prefill_syntax.o: tests/test_spec_prefill_syntax.c ds4_spec_prefill.h ds4.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_spec_prefill_syntax: tests/test_spec_prefill_syntax.o ds4_spec_prefill.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ -lpthread

.PHONY: test-spec-prefill-syntax
test-spec-prefill-syntax: tests/test_spec_prefill_syntax
	./tests/test_spec_prefill_syntax

tests/test_spec_prefill_tokenizers.o: tests/test_spec_prefill_tokenizers.c ds4_spec_prefill.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_spec_prefill_tokenizers: tests/test_spec_prefill_tokenizers.o ds4_spec_prefill.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ -lpthread

.PHONY: test-spec-prefill-tokenizers
test-spec-prefill-tokenizers: tests/test_spec_prefill_tokenizers
	./tests/test_spec_prefill_tokenizers

tests/test_qwen_yarn.o: tests/test_qwen_yarn.c ds4_qwen_config.h
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -I. -c -o $@ $<

tests/test_qwen_yarn: tests/test_qwen_yarn.o
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -o $@ $^ -lm

.PHONY: test-qwen-yarn
test-qwen-yarn: tests/test_qwen_yarn
	./tests/test_qwen_yarn

tests/test_qwen_scorer_e2e: tests/test_qwen_scorer_e2e.c tests/qwen_forward.h tests/qwen_scorer_select.h
	$(CC) -O2 -Wall -Wextra -std=c99 -o $@ $< -lm

tests/test_qwen_numerical: tests/test_qwen_numerical.c tests/qwen_forward.h
	$(CC) -O2 -Wall -Wextra -std=c99 -o $@ $< -lm


.PHONY: test-frontends
test-frontends: ds4_test ds4_agent_test tests/test_deepseek41_cli test-web-recovery tests/hy4_marker_texts.txt
	./ds4_test --server
	./ds4_agent_test
	./tests/test_deepseek41_cli --pipeline-image-replay

.PHONY: test-web-recovery
test-web-recovery: tests/test_web_recovery
	python3 tests/test_web_recovery.py ./tests/test_web_recovery

tests/test_web_recovery: tests/test_web_recovery.c ds4_web.c ds4_web.h
	$(CC) $(CFLAGS) -Wno-unused-function -o $@ tests/test_web_recovery.c

test: ds4_test ds4_agent_test ds4-eval q4k-dot-test mxfp4-dot-test test-session-state test-multi-machine test-engram test-decode-follow test-web-recovery \
	tests/test_layer_pack tests/test_engine_mgpu_placement tests/test_engine_teardown \
	tests/test_deepseek4_vision_image tests/test_image_decode tests/test_prompt_prefix $(SAMPLING_TEST) ds4 jucee-engine ds4-bench ds4-agent
	./ds4-eval --validate-cases
	./ds4-eval --self-test-extractors
	./ds4_agent_test
	./ds4_test
	./tests/test_layer_pack
	./tests/test_engine_mgpu_placement
	./tests/test_engine_teardown
	./tests/test_cli_options.sh
	./tests/test_prompt_prefix
	./tests/test_sampling
	./tests/test_deepseek4_vision_image
	./tests/test_image_decode

dspark-acceptance: ds4
	DS4_DSPARK_MODEL="$(DS4_DSPARK_MODEL)" \
	DS4_DSPARK_SUPPORT="$(DS4_DSPARK_SUPPORT)" \
	sh tests/dspark_acceptance_fixture.sh

dspark-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "dspark-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_DSPARK_SUPPORT)" ]; then \
		echo "dspark-verify-depth: skipped, missing DSpark support $(DS4_DSPARK_SUPPORT)"; \
		echo "dspark-verify-depth: run ./download_model.sh ds4f-dspark or set DS4_DSPARK_SUPPORT=FILE"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_DSPARK="$(DS4_DSPARK_SUPPORT)" ./ds4_test --dspark-verify-depth; \
	fi

mtp-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "mtp-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_TEST_MTP)" ]; then \
		echo "mtp-verify-depth: skipped, missing MTP support $(DS4_TEST_MTP)"; \
		echo "mtp-verify-depth: set DS4_TEST_MTP=FILE to a legacy support GGUF"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_MTP="$(DS4_TEST_MTP)" ./ds4_test --mtp-verify-depth; \
	fi

q4k-dot-test: tests/test_q4k_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_q4k_dot tests/test_q4k_dot.c -lm -pthread
	./tests/test_q4k_dot

mxfp4-dot-test: tests/test_mxfp4_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_mxfp4_dot tests/test_mxfp4_dot.c -lm
	./tests/test_mxfp4_dot

.PHONY: test-download-model
test-download-model: jucee-gguf-join
	python3 tests/test_model_download.py

.PHONY: test-quality-api
QUALITY_API_OBJS = core/ds4_core_stage_shard.o ds4_distributed.o ds4_coprefill.o ds4_tp.o ds4_ssd.o ds4_engram.o ds4_image.o ds4_layer_pack.o ds4_dflash_proof.o
test-quality-api: tests/test_quality_api.c gguf-tools/quality-testing/score_official.c $(QUALITY_API_OBJS)
	$(CC) $(QUALITY_CFLAGS) -I. -ffunction-sections -fdata-sections -o tests/test_quality_api tests/test_quality_api.c $(QUALITY_API_OBJS) -Wl,-dead_strip -lm -pthread $(METAL_LDLIBS)
	./tests/test_quality_api
	python3 tests/test_collect_official.py

ds4.o $(FAMILY_OBJS) ds4_cpu.o ds4_agent.o ds4_agent_cpu.o ds4_server.o ds4_server_cpu.o \
ds4_test.o ds4_agent_test.o ds4_server_test.o \
ds4_cpu_test_hooks.o tests/test_session_state.o \
tests/test_session_state_gpu.o: ds4_tool_text.h

ds4_server.o ds4_server_cpu.o ds4_test.o ds4_server_test.o: ds4_sha256.h

clean:
	rm -f $(BUILD_FLAGS_STAMP)
	rm -f ../tests/out/test_dflash_proof
	rm -f tests/test_qwen4_ngrams
	rm -f tests/test_qwen4_ngram_state
	rm -f tests/test_qwen4_ngram_gpu tests/test_qwen4_round
	rm -f tests/test_web_recovery
	rm -f tests/test_metal_ssd_experts
	rm -f tests/test_metal_command_memory
	rm -f tests/test_deepseek41_metal
	rm -f tests/test_deepseek41_gguf
	rm -f tests/test_deepseek41_graph tests/test_deepseek41_cli tests/test_coprefill_slice tests/test_deepseek41_batch_rows
	rm -f tests/test_deepseek41_prefill tests/test_deepseek41_pipeline tests/deepseek41_graph_bytes tests/muse_graph_bytes tests/family_graph_bytes tests/hy4_graph_bytes tests/ergo_graph_bytes tests/test_ergo_gpu tests/test_ergo_cli tests/test_ergo_session tests/test_muse_tokenizer tests/test_joyai_tokenizer tests/test_hy4_escape tests/test_hy4_dfly2_gguf tests/test_hy4_dfly2 tests/test_glm53_dfly2_gguf tests/test_glm53_dfly2 tests/test_glm53_stream_pipeline
	rm -f tests/test_metal_tp_bulk
	rm -f tests/test_quality_api
	rm -f tests/test_glm_attention
	rm -f tests/test_ssd_cache tests/test_engram
	rm -f tests/test_session_state tests/test_session_state_gpu tests/test_tp_commands tests/test_hy4_tp_schedule
	rm -f tests/test_tp_rdma tests/test_tp_link tests/test_tp_tcp tests/test_tp_rdma_stub tests/test_rows_follow tests/test_decode_follow
	rm -f tests/test_metal_tp_spec
	rm -f tests/test_metal_tp_cancel
	rm -f ds4 jucee-engine ds4-server ds4-bench ds4-eval ds4-agent jucee-gguf-join ds4-gguf-join ds4_cpu ds4_native ds4_server_test ds4_test ds4_agent_test gguf-tools/quality-testing/score_official gguf-tools/quality-testing/score_official.o speed-bench/metal_decode_schedule_bench speed-bench/metal_speculative_variant_bench speed-bench/metal_prefill_variant_bench speed-bench/*.o tests/test_q4k_dot tests/test_mxfp4_dot tests/test_mxfp4_metal tests/test_metal_session_batch tests/test_metal_moe_prefill tests/test_qwen4_moe_mm_specialize tests/test_qwen4_conv_parallel tests/test_q8_prefill_variants tests/test_metal_dense_mpp tests/test_glm53_kda tests/test_glm53_vision_engine tests/test_glm53_vision_prompt tests/test_deepseek4_vision_image tests/test_prompt_prefix tests/test_sampling tests/*.o *.o models/*/*.o core/*.o
	rm -f tests/test_image_decode
	rm -f tests/test_qwen4_kernels tests/test_qwen4_vision tests/test_qwen4_prefill
	rm -f tests/test_carbon_roofline_kernels tests/test_mistral5_kernels
	rm -f speed-bench/session_concurrency_bench

ds4.o $(FAMILY_OBJS) ds4_cpu.o ds4_cpu_test_hooks.o: models/qwen4/ds4_qwen4_unicode.inc
