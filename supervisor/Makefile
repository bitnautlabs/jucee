CC ?= cc
SUP_DIRTY := $(shell git status --porcelain --untracked-files=no 2>/dev/null | head -1)
SUP_BUILD := $(shell git rev-parse --short=9 HEAD 2>/dev/null || echo unknown)$(if $(SUP_DIRTY),+)
SUP_BUILD_EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || echo 0)
MACOS_MIN ?= 15.0
CFLAGS ?= -O2 -Wall -Wextra -Werror -fstack-protector-strong -std=c11 -D_GNU_SOURCE \
          -mmacosx-version-min=$(MACOS_MIN) \
          -DSUP_BUILD='"$(SUP_BUILD)"' -DSUP_BUILD_EPOCH=$(SUP_BUILD_EPOCH)
LDFLAGS ?= -lpthread -framework IOKit -framework CoreFoundation -framework SystemConfiguration \
           -framework Metal -framework Security -framework Foundation -lobjc

BIN := jucee-supervisor

HEAD_STAMP := .head-$(SUP_BUILD)

ifneq ($(shell strings $(BIN) 2>/dev/null | grep -qx '$(SUP_BUILD)' && echo same),same)
.PHONY: $(BIN)
endif

all: $(BIN)

$(HEAD_STAMP):
	rm -f .head-*
	touch $@

SRCS := supervisor.c util.c launch.c relay.c cluster.c \
	tensor.c catalog_meta.c settings.c status.c plan.c bench.c \
	console.c setup.c update.c metrics.c access.c \
	pages.c engine_ds4.c argv.c registry.c gguf.c \
	json.c planner.c restore.c share.c
HDRS := common.h shared.h supervisor.h engine.h registry.h \
	gguf.h json.h planner.h util.h launch.h \
	relay.h cluster.h tensor.h settings.h status.h \
	plan.h bench.h console.h setup.h update.h \
	metrics.h access.h pages.h restore.h share.h ../engine/ds4.h ../engine/ds4_tp.h ../engine/core/ds4_core_moe_exact.h \
	../engine/models/hy4/ds4_hy4_gpu.h ../engine/core/ds4_core_indexer_scratch.h ../engine/gguf-tools/quants.h

$(BIN): $(SRCS) $(HDRS) $(HEAD_STAMP)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS)

RECORD := $(or $(SUP_TEST_RECORD),../tests/out/supervisor-failed.txt)
E2E := node_loss_e2e.sh app_update_e2e.sh

test: $(BIN)
	@jobs=$${SUP_TEST_JOBS:-}; \
	if [ "$${RERUN:-}" = failed ] || [ -n "$${SUP_TEST_ONLY:-}" ] || [ -n "$${SUP_TEST_SHARD:-}" ]; then \
	  if [ -n "$$jobs" ] && [ "$$jobs" != 1 ]; then echo "supervisor suite: SUP_TEST_JOBS=$$jobs is for a whole run; this one runs in one process"; fi; \
	  jobs=1; \
	fi; \
	if [ "$${jobs:-4}" != 1 ]; then exec bash ../tests/supervisor_parallel.sh ./$(BIN) "$${jobs:-4}"; fi; \
	if [ "$${RERUN:-}" = failed ]; then e2e=$$(sed -n 's/^e2e://p' $(RECORD) 2>/dev/null); \
	elif [ -n "$${SUP_TEST_ONLY:-}" ]; then e2e=; \
	elif [ -n "$${SUP_TEST_SHARD:-}" ] && [ "$${SUP_TEST_SHARD%%/*}" != "$${SUP_TEST_SHARD#*/}" ]; then e2e=; \
	else e2e="$(E2E)"; fi; \
	sh ../tests/supervisor_c_test.sh ./$(BIN); rc=$$?; \
	for s in $$e2e; do \
	  if [ $$rc = 0 ]; then sh ../tests/$$s ./$(BIN) && continue; rc=1; fi; \
	  mkdir -p $(dir $(RECORD)) && echo "e2e:$$s" >> $(RECORD); \
	done; exit $$rc

SAN_BIN := jucee-supervisor-san
SAN_FLAGS := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
test-sanitize: $(HEAD_STAMP)
	$(CC) $(filter-out -O2,$(CFLAGS)) $(SAN_FLAGS) -o $(SAN_BIN) \
	  $(SRCS) $(LDFLAGS)
	@ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 \
	  sh ../tests/supervisor_c_test.sh ./$(SAN_BIN)

clean:
	rm -f $(BIN) $(SAN_BIN) .head-* $(SAN_BIN).dSYM -r

.PHONY: all test test-sanitize clean
