.PHONY: build test run app dmg install uninstall clean omp

BINARY_NAME := Jucee
APP_NAME := Jucee.app
BUILD_DIR := .build
RELEASE_DIR := $(BUILD_DIR)/release
DMG_PATH := $(CURDIR)/Jucee.dmg
APP_PATH := $(HOME)/Applications/$(APP_NAME)
SIGN_ID ?= -
NOTARY_PROFILE ?=
SIGN_KEYCHAIN ?=
HARDENED ?=
RELEASE_REPO ?=
RELEASE_BASE ?=
APP_VERSION ?=
MACOS_MIN ?= 15.0
NATIVE_CPU_FLAG ?= -mcpu=apple-m1
KEYCHAIN_ARG := $(if $(SIGN_KEYCHAIN),--keychain "$(SIGN_KEYCHAIN)",)
ifeq ($(SIGN_ID),-)
CODESIGN := codesign -f -s - $(if $(HARDENED),--options runtime,)
else
CODESIGN := codesign -f -s "$(SIGN_ID)" $(KEYCHAIN_ARG) --options runtime --timestamp
endif
PROVISION_PROFILE ?=
TEAM_ID ?=
APP_ENTITLEMENTS := $(BUILD_DIR)/Jucee.entitlements
APP_ENTITLEMENT_ARG := $(if $(PROVISION_PROFILE),--entitlements $(APP_ENTITLEMENTS),)
RESOURCE_DIR := Sources/Jucee/Resources

DS4_ENGINE ?= $(abspath $(CURDIR)/../engine)
ENGINE_PROBE_FLAGS := --model /nonexistent.gguf --ctx 32768 --port 65535
DS4_SERVER ?= $(DS4_ENGINE)/jucee-engine
DS4_CLI ?= $(DS4_ENGINE)/ds4
DS4_JOINER ?= $(DS4_ENGINE)/jucee-gguf-join
CLI_PROBE_FLAGS := --model /nonexistent.gguf --ctx 32768 --role worker \
	--coordinator 127.0.0.1 9911 --transport auto --tensor-parallel
DS4_CONSOLE ?= $(abspath $(CURDIR)/../console)
DS4_CLIENT_EXT ?= $(abspath $(CURDIR)/../clients/jucee-models.ts)
DS4_SUPERVISOR ?= $(abspath $(CURDIR)/../supervisor)
DS4_DOWNLOADER ?= $(DS4_ENGINE)/download_model.sh
DS4_BLOCK_HASHES ?= $(dir $(DS4_DOWNLOADER))block_hashes.json
OMP_VERSION := v19.0.1
OMP_URL := https://github.com/can1357/oh-my-pi/releases/download/$(OMP_VERSION)/omp-darwin-arm64
OMP_LICENSE_URL := https://github.com/can1357/oh-my-pi/releases/download/$(OMP_VERSION)/LICENSE
OMP_BIN ?= $(BUILD_DIR)/vendor/omp-darwin-arm64
OMP_LICENSE ?= $(BUILD_DIR)/vendor/omp-LICENSE
OMP_SHA256 := 2fe420bbd00f81899816e51cbeeb9593afa59d9368d62c9d3e78535d540e32f6
OMP_LICENSE_SHA256 := 16c45f9d667442781f03fa198914cc39abcaa48ec5ed8f644643e554ca2fbf63

build:
	@echo "Building $(BINARY_NAME)..."
	swift build -c release

INSTALLED_OMP_BIN ?= /Applications/Jucee.app/Contents/Resources/omp/omp
INSTALLED_OMP_LICENSE ?= /Applications/Jucee.app/Contents/Resources/licenses/OMP-LICENSE

omp:
	@mkdir -p "$(dir $(OMP_BIN))" "$(dir $(OMP_LICENSE))"
	@if [ ! -f "$(OMP_BIN)" ] && [ -f "$(INSTALLED_OMP_BIN)" ]; then \
	  inst_sha=$$(shasum -a 256 "$(INSTALLED_OMP_BIN)" | awk '{print $$1}'); \
	  if [ "$$inst_sha" = "$(OMP_SHA256)" ]; then cp "$(INSTALLED_OMP_BIN)" "$(OMP_BIN)"; fi; \
	fi
	@if [ ! -f "$(OMP_BIN)" ]; then \
	  rm -f "$(OMP_BIN).tmp"; \
	  curl -fsSL --connect-timeout 15 --max-time 180 --retry 2 "$(OMP_URL)" -o "$(OMP_BIN).tmp" && mv "$(OMP_BIN).tmp" "$(OMP_BIN)" || { rm -f "$(OMP_BIN).tmp"; exit 1; }; \
	fi
	@actual=$$(shasum -a 256 "$(OMP_BIN)" | awk '{print $$1}'); \
	 [ "$$actual" = "$(OMP_SHA256)" ] || { rm -f "$(OMP_BIN)"; echo "OMP binary SHA-256 does not match $(OMP_VERSION)"; exit 1; }
	@if [ ! -f "$(OMP_LICENSE)" ] && [ -f "$(INSTALLED_OMP_LICENSE)" ]; then \
	  inst_lic_sha=$$(shasum -a 256 "$(INSTALLED_OMP_LICENSE)" | awk '{print $$1}'); \
	  if [ "$$inst_lic_sha" = "$(OMP_LICENSE_SHA256)" ]; then cp "$(INSTALLED_OMP_LICENSE)" "$(OMP_LICENSE)"; fi; \
	fi
	@if [ ! -f "$(OMP_LICENSE)" ]; then \
	  rm -f "$(OMP_LICENSE).tmp"; \
	  curl -fsSL --connect-timeout 15 --max-time 60 --retry 2 "$(OMP_LICENSE_URL)" -o "$(OMP_LICENSE).tmp" && mv "$(OMP_LICENSE).tmp" "$(OMP_LICENSE)" || { rm -f "$(OMP_LICENSE).tmp"; exit 1; }; \
	fi
	@actual=$$(shasum -a 256 "$(OMP_LICENSE)" | awk '{print $$1}'); \
	 [ "$$actual" = "$(OMP_LICENSE_SHA256)" ] || { rm -f "$(OMP_LICENSE)"; echo "OMP license SHA-256 does not match $(OMP_VERSION)"; exit 1; }
	@chmod +x "$(OMP_BIN)"

test:
	@echo "Testing launch contract (docs/APP_BUNDLE.md)..."
	@check_bin=$$(mktemp -t ds4-launch-contract); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/LaunchContract.swift scripts/test-launch-contract.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing that the app's timers fire under a modal window and an open menu..."
	@check_bin=$$(mktemp -t ds4-watch); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/Watch.swift scripts/test-watch.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing the Apple Account's rules for the cluster key..."
	@check_bin=$$(mktemp -t ds4-account-decision); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/AccountDecision.swift Sources/Jucee/Server/AccountMemoryStore.swift \
		scripts/test-account-decision.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing that the Thunderbolt setup window does not hold the app..."
	@check_bin=$$(mktemp -t ds4-setup-prompt); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/Watch.swift \
		Sources/Jucee/Server/ThunderboltSetupPrompt.swift \
		Sources/Jucee/Server/ThunderboltSetup.swift \
		scripts/test-setup-prompt.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing first-run and launch visibility policy..."
	@check_bin=$$(mktemp -t ds4-first-run); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/FirstRunPolicy.swift \
		scripts/test-first-run.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing quit and keep-running-in-background policy..."
	@check_bin=$$(mktemp -t ds4-quit-policy); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/QuitPolicy.swift \
		scripts/test-quit-policy.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing OMP session model policy..."
	@check_bin=$$(mktemp -t ds4-omp-session); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/OmpLaunchPolicy.swift \
		scripts/test-omp-session.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing console window background close across sheet dismissal..."
	@check_bin=$$(mktemp -t ds4-background-close); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/WindowBackgroundCloser.swift \
		scripts/test-background-close.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing Move to Applications policy and atomic install..."
	@check_bin=$$(mktemp -t ds4-move-apps); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/FirstRunPolicy.swift \
		Sources/Jucee/App/MoveToApplicationsPolicy.swift \
		scripts/test-move-to-applications.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing Thunderbolt setup script install, throttle, and uninstall..."
	@bash scripts/test-thunderbolt-setup.sh
	@echo "Testing the update installer's arming..."
	@check_bin=$$(mktemp -t ds4-update-installer); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/UpdateInstaller.swift \
		scripts/test-update-installer.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing the update installer itself..."
	@sh scripts/test-update-install.sh
	@echo "Testing bundle paths..."
	@check_bin=$$(mktemp -t ds4-bundle-paths); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/ConsoleOpenPolicy.swift \
		Sources/Jucee/Server/LaunchContract.swift \
		Sources/Jucee/Server/ServerRestartPolicy.swift \
		Sources/Jucee/Server/ServerLauncher.swift Sources/Jucee/Server/Watch.swift \
		Sources/Jucee/Server/PortSetting.swift \
		Sources/Jucee/Server/UpdateInstaller.swift \
		scripts/test-bundle-paths.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing server restart policy..."
	@check_bin=$$(mktemp -t ds4-restart); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/Server/ServerRestartPolicy.swift \
		scripts/test-server-restart.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing the Start at Login row..."
	@check_bin=$$(mktemp -t ds4-start-at-login); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/StartAtLoginPolicy.swift \
		scripts/test-start-at-login.swift -o "$$check_bin"; \
	"$$check_bin"
	@echo "Testing menu bar text and rows..."
	@check_bin=$$(mktemp -t ds4-menu-text); \
	trap 'rm -f "$$check_bin"' EXIT; \
	swiftc Sources/Jucee/App/MenuBarTextPolicy.swift \
		Sources/Jucee/App/ConsoleOpenPolicy.swift \
		Sources/Jucee/Server/LaunchContract.swift \
		Sources/Jucee/Server/ServerRestartPolicy.swift \
		Sources/Jucee/Server/ServerLauncher.swift Sources/Jucee/Server/Watch.swift \
		Sources/Jucee/Server/PortSetting.swift \
		Sources/Jucee/Server/UpdateInstaller.swift \
		scripts/test-menu-bar-text.swift -o "$$check_bin"; \
	"$$check_bin"

run: build
	@echo "Running $(BINARY_NAME) (dev: set DS4_SERVER to a built supervisor/jucee-supervisor)..."
	@./$(RELEASE_DIR)/$(BINARY_NAME)

app: omp build
	@echo "Assembling $(APP_NAME) from $(DS4_SERVER)"
	@# Build the engine first, before any input is checked or copied: the
	@# in-tree engine may be a fresh clone with no binary yet, and the whole
	@# point of the monorepo is that one command builds everything from
	@# nothing. Rebuilding rather than trusting whatever binary is lying in
	@# the tree also means an app is never assembled around a stale engine —
	@# which is the one question the build stamp exists to answer. Skipped
	@# with DS4_SKIP_ENGINE=1, which then requires an existing binary.
	@if [ -z "$(DS4_SKIP_ENGINE)" ]; then \
		echo "Building the engine in $(DS4_ENGINE)"; \
		$(MAKE) -s -C $(DS4_ENGINE) MACOS_MIN='$(MACOS_MIN)' NATIVE_CPU_FLAG='$(NATIVE_CPU_FLAG)' jucee-engine ds4 jucee-gguf-join || exit 1; \
	fi
	@# Every input is checked before anything is copied: a bundle that
	@# half-works is worse than a build that stops here.
	@[ -f "$(DS4_CONSOLE)/index.html" ] || { echo "No console at $(DS4_CONSOLE) — set DS4_CONSOLE=/path/to/console"; exit 1; }
	@for f in index.html styles.css app.js; do \
		[ -f "$(DS4_CONSOLE)/$$f" ] || { echo "Console is missing $$f (looked in $(DS4_CONSOLE))"; exit 1; }; \
	done
	@[ -f "$(DS4_DOWNLOADER)" ] || { echo "No downloader at $(DS4_DOWNLOADER) — set DS4_DOWNLOADER=/path/to/download_model.sh"; exit 1; }
	@[ -f "$(DS4_BLOCK_HASHES)" ] || { echo "No block hashes manifest at $(DS4_BLOCK_HASHES)"; exit 1; }
	@[ -x "$(DS4_SERVER)" ] || { echo "No built jucee-engine at $(DS4_SERVER) — run make -C $(DS4_ENGINE) jucee-engine (or make jucee-engine from the repo root) and re-run"; exit 1; }
	@[ -x "$(DS4_CLI)" ] || { echo "No built ds4 at $(DS4_CLI) — run make -C $(DS4_ENGINE) ds4 and re-run"; exit 1; }
	@[ -x "$(DS4_JOINER)" ] || { echo "No built jucee-gguf-join at $(DS4_JOINER): run make -C $(DS4_ENGINE) jucee-gguf-join and re-run"; exit 1; }
	@[ -x "$(OMP_BIN)" ] || { echo "No OMP binary at $(OMP_BIN)"; exit 1; }
	@[ -f "$(OMP_LICENSE)" ] || { echo "No OMP license at $(OMP_LICENSE)"; exit 1; }
	@# The engine's `make cpu` writes the same two names without Metal, and
	@# make then counts them up to date: a743910 shipped one, and every launch
	@# on the Studio exited ("network tensor parallelism requires Metal").
	@for b in $(DS4_SERVER) $(DS4_CLI); do \
		otool -L "$$b" | grep -q '/Metal.framework/' || { echo "$$b does not link Metal (a make cpu build?) — remove it and re-run"; exit 1; }; \
	done
	@# Capability probe, not a version guess: --help exits before the server
	@# binds a port or touches a model, and it rejects flags it does not know.
	@# The engine is the inference surface — the supervisor starts it with
	@# --model, --ctx and --port, and the console's own flags are the
	@# supervisor's. (The supervisor has no --help to probe with: it would
	@# start serving. Its own suite proves it takes this argv.)
	@out="$$( "$(DS4_SERVER)" $(ENGINE_PROBE_FLAGS) --help 2>&1)"; \
	 echo "$$out" | grep -q 'unknown option' && { \
	 	echo "$(DS4_SERVER) rejects the flags its supervisor passes:"; \
	 	echo "$$out" | grep 'unknown option' | head -3; \
	 	echo "Rebuild the engine, then re-run make app."; exit 1; } || true
	@out="$$( "$(DS4_CLI)" $(CLI_PROBE_FLAGS) --help 2>&1)"; \
	 echo "$$out" | grep -q 'unknown option' && { \
	 	echo "$(DS4_CLI) rejects the flags its supervisor passes:"; \
	 	echo "$$out" | grep 'unknown option' | head -3; \
	 	echo "Rebuild the engine, then re-run make app."; exit 1; } || true
	@rm -rf $(APP_NAME)
	@mkdir -p $(APP_NAME)/Contents/MacOS $(APP_NAME)/Contents/Resources/console
	@cp $(RELEASE_DIR)/$(BINARY_NAME) $(APP_NAME)/Contents/MacOS/$(BINARY_NAME)
	@cp Resources/Info.plist $(APP_NAME)/Contents/Info.plist
	@set -e; \
	 ENG=$$(cd $(DS4_ENGINE) && git rev-parse --short=9 HEAD 2>/dev/null || echo unknown); \
	 APP=$$(git rev-parse --short=9 HEAD 2>/dev/null || echo unknown); \
	 SUFFIX=$$([ "$$ENG" != "$$APP" ] && echo "-$$APP" || echo ""); \
	 DIRTY=$$(cd $(DS4_ENGINE) && test -n "$$(git status --porcelain --untracked-files=no 2>/dev/null)" && echo + || echo); \
	 COMMIT="$$ENG$$DIRTY$$SUFFIX"; \
	 VER='$(subst ','\'',$(strip $(value APP_VERSION)))'; [ -n "$$VER" ] || VER="$$COMMIT"; \
	 REPO='$(subst ','\'',$(strip $(value RELEASE_REPO)))'; \
	 BASE='$(subst ','\'',$(strip $(value RELEASE_BASE)))'; \
	 EPOCH=$$(date +%s); \
	 /usr/bin/plutil -replace CFBundleShortVersionString -string "$$VER" $(APP_NAME)/Contents/Info.plist; \
	 /usr/bin/plutil -replace CFBundleVersion -string "$$EPOCH" $(APP_NAME)/Contents/Info.plist; \
	 /usr/bin/plutil -replace JuceeBuildCommit -string "$$COMMIT" $(APP_NAME)/Contents/Info.plist; \
	 [ -z "$$REPO" ] || /usr/bin/plutil -replace JuceeReleaseRepo -string "$$REPO" $(APP_NAME)/Contents/Info.plist; \
	 [ -z "$$BASE" ] || /usr/bin/plutil -replace JuceeReleaseBase -string "$$BASE" $(APP_NAME)/Contents/Info.plist; \
	 echo "version $$VER ($$COMMIT, $$EPOCH)"
	@cp Resources/AppIcon.icns $(APP_NAME)/Contents/Resources/AppIcon.icns
	@cp $(RESOURCE_DIR)/jucee.png $(RESOURCE_DIR)/jucee-outline.png $(APP_NAME)/Contents/Resources/
	@mkdir -p $(APP_NAME)/Contents/Resources/installer
	@cp $(RESOURCE_DIR)/installer/jucee-install-update.sh $(APP_NAME)/Contents/Resources/installer/
	@cp $(RESOURCE_DIR)/installer/jucee-thunderbolt-setup.sh $(APP_NAME)/Contents/Resources/installer/
	@mkdir -p $(APP_NAME)/Contents/Resources/clients
	@cp $(DS4_CLIENT_EXT) $(APP_NAME)/Contents/Resources/clients/jucee-models.ts
	@mkdir -p $(APP_NAME)/Contents/Resources/omp
	@cp $(OMP_BIN) $(APP_NAME)/Contents/Resources/omp/omp
	@cp $(DS4_SERVER) $(APP_NAME)/Contents/Resources/jucee-engine
	@cp $(DS4_CLI) $(APP_NAME)/Contents/Resources/ds4
	@cp $(DS4_JOINER) $(APP_NAME)/Contents/Resources/jucee-gguf-join
	@# The supervisor: the registry, launches, peers, transfers and the app
	@# update. This repository's own program, compiled here and copied in as a
	@# binary — the bundle runs it directly, with no interpreter in between.
	@$(MAKE) -s -C $(DS4_SUPERVISOR) MACOS_MIN='$(MACOS_MIN)'
	@[ -x "$(DS4_SUPERVISOR)/jucee-supervisor" ] || { echo "No supervisor at $(DS4_SUPERVISOR) — set DS4_SUPERVISOR=/path/to/supervisor"; exit 1; }
	@mkdir -p $(APP_NAME)/Contents/Resources/supervisor
	@cp $(DS4_SUPERVISOR)/jucee-supervisor $(APP_NAME)/Contents/Resources/supervisor/
	@[ -d "$(DS4_ENGINE)/core" ] || { echo "No Metal sources at $(DS4_ENGINE)/core — set DS4_ENGINE=/path/to/engine"; exit 1; }
	@rm -rf $(APP_NAME)/Contents/Resources/metal
	@mkdir -p $(APP_NAME)/Contents/Resources/metal
	@cp $(DS4_ENGINE)/models/*/*.metal $(DS4_ENGINE)/core/*.metal $(APP_NAME)/Contents/Resources/metal/
	@cp $(DS4_CONSOLE)/index.html $(APP_NAME)/Contents/Resources/console/index.html
	@cp $(DS4_CONSOLE)/styles.css $(APP_NAME)/Contents/Resources/console/styles.css
	@cp $(DS4_CONSOLE)/app.js $(APP_NAME)/Contents/Resources/console/app.js
	@cp $(DS4_CONSOLE)/favicon.png $(APP_NAME)/Contents/Resources/console/favicon.png
	@cp $(DS4_CONSOLE)/jucee-mark.png $(APP_NAME)/Contents/Resources/console/jucee-mark.png
	@cp $(DS4_CONSOLE)/apple-touch-icon.png $(APP_NAME)/Contents/Resources/console/apple-touch-icon.png
	@# The wizard's head (docs/CONSOLE.md, "The wizard is one of the console's
	@# dialogs"): the mark and the wordmark's typeface, in the bundle because a
	@# LAN may have no internet to fetch them from.
	@cp $(DS4_CONSOLE)/jucee-web-mark.svg $(DS4_CONSOLE)/jucee-bounce.svg $(DS4_CONSOLE)/Fredoka.woff2 $(DS4_CONSOLE)/OFL-Fredoka.txt \
	   $(APP_NAME)/Contents/Resources/console/
	@# The benchmark's questions and the text its prompts are cut from: the
	@# supervisor finds them beside the console, and a LAN with no internet
	@# has nowhere else to get them.
	@[ -f "$(DS4_CONSOLE)/../bench/sets.tsv" ] || { echo "No benchmark data at $(DS4_CONSOLE)/../bench — run bench/make-data.py"; exit 1; }
	@rm -rf $(APP_NAME)/Contents/Resources/bench
	@mkdir -p $(APP_NAME)/Contents/Resources/bench
	@cp -R $(DS4_CONSOLE)/../bench/data $(DS4_CONSOLE)/../bench/sets.tsv $(DS4_CONSOLE)/../bench/corpus.txt $(DS4_CONSOLE)/../bench/code.txt $(DS4_CONSOLE)/../bench/code-LICENSE.txt $(DS4_CONSOLE)/../bench/ATTRIBUTION.md $(APP_NAME)/Contents/Resources/bench/
	@rm -rf $(APP_NAME)/Contents/Resources/licenses
	@mkdir -p $(APP_NAME)/Contents/Resources/licenses
	@cp $(DS4_CONSOLE)/../LICENSE $(DS4_CONSOLE)/../NOTICE $(DS4_CONSOLE)/../THIRD_PARTY_NOTICES.md $(APP_NAME)/Contents/Resources/licenses/
	@cp $(DS4_ENGINE)/LICENSE $(APP_NAME)/Contents/Resources/licenses/ds4-LICENSE
	@cp $(DS4_ENGINE)/third_party/iris/LICENSE $(APP_NAME)/Contents/Resources/licenses/IRIS-LICENSE
	@cp $(DS4_CONSOLE)/OFL-Fredoka.txt $(APP_NAME)/Contents/Resources/licenses/OFL-Fredoka.txt
	@cp $(DS4_CONSOLE)/../bench/code-LICENSE.txt $(APP_NAME)/Contents/Resources/licenses/CPython-PSF-LICENSE
	@cp $(OMP_LICENSE) $(APP_NAME)/Contents/Resources/licenses/OMP-LICENSE
	@cp $(BUILD_DIR)/checkouts/SwiftTerm/LICENSE $(APP_NAME)/Contents/Resources/licenses/SwiftTerm-LICENSE
	@cp $(DS4_DOWNLOADER) $(APP_NAME)/Contents/Resources/download_model.sh
	@cp $(DS4_BLOCK_HASHES) $(APP_NAME)/Contents/Resources/block_hashes.json
	@# The Python the downloader runs from beside itself ($$ROOT/gguf-tools): the
	@# split join and Muse Spark's validator among them. Without it the app
	@# fetched V4.1 MXFP4's nine shards and then failed at the join, "can't open
	@# file .../Resources/gguf-tools/gguf_join_split.py". The scripts only; the
	@# downloader keeps Python from writing bytecode inside the sealed bundle.
	@rm -rf $(APP_NAME)/Contents/Resources/gguf-tools
	@mkdir -p $(APP_NAME)/Contents/Resources/gguf-tools
	@cp $(dir $(DS4_DOWNLOADER))gguf-tools/*.py $(APP_NAME)/Contents/Resources/gguf-tools/
	@chmod +x $(APP_NAME)/Contents/Resources/jucee-engine $(APP_NAME)/Contents/Resources/ds4 $(APP_NAME)/Contents/Resources/jucee-gguf-join $(APP_NAME)/Contents/Resources/download_model.sh $(APP_NAME)/Contents/Resources/omp/omp
	@printf '%s\n' \
	  'import plistlib, subprocess, sys' \
	  'ver = lambda s: tuple(([int(x) for x in s.strip().split(".")] + [0, 0, 0])[:3])' \
	  'lim_s, plist_p, *bins = sys.argv[1:]' \
	  'lim = ver(lim_s)' \
	  'pmin = plistlib.load(open(plist_p, "rb")).get("LSMinimumSystemVersion", "")' \
	  'if not pmin or ver(pmin) > lim: sys.exit(f"{plist_p} LSMinimumSystemVersion={pmin!r} exceeds {lim_s}")' \
	  'for b in bins:' \
	  '    hdr = subprocess.check_output(["otool", "-h", "-arch", "all", b], text=True)' \
	  '    sl = sum(1 for l in hdr.splitlines() if l.strip() == "Mach header")' \
	  '    if sl < 1: sys.exit(f"{b}: no Mach-O slices found")' \
	  '    out = subprocess.check_output(["otool", "-l", "-arch", "all", b], text=True)' \
	  '    found = [x.split()[1] for blk in out.split("Load command ")[1:] for ls in [[y.strip() for y in blk.splitlines()]] for x in ls if ("cmd LC_BUILD_VERSION" in ls and x.startswith("minos ")) or ("cmd LC_VERSION_MIN_MACOSX" in ls and x.startswith("version "))]' \
	  '    if len(found) != sl: sys.exit(f"{b}: found {len(found)} macOS version tags across {sl} Mach-O slices")' \
	  '    for v in found:' \
	  '        if ver(v) > lim: sys.exit(f"{b} requires macOS {v} (expected <= {lim_s}): rebuild with MACOS_MIN={lim_s}")' \
	| python3 - "$(MACOS_MIN)" "$(APP_NAME)/Contents/Info.plist" \
	  "$(APP_NAME)/Contents/MacOS/$(BINARY_NAME)" \
	  "$(APP_NAME)/Contents/Resources/jucee-engine" \
	  "$(APP_NAME)/Contents/Resources/ds4" \
	  "$(APP_NAME)/Contents/Resources/jucee-gguf-join" \
	  "$(APP_NAME)/Contents/Resources/supervisor/jucee-supervisor" \
	  "$(APP_NAME)/Contents/Resources/omp/omp"
	@[ -z "$(PROVISION_PROFILE)" ] || { \
	   [ "$(SIGN_ID)" != "-" ] && [ -n "$(TEAM_ID)" ] \
	     || { echo "PROVISION_PROFILE needs SIGN_ID and TEAM_ID: iCloud is granted to a Developer ID signature under its team"; exit 1; }; \
	   cp "$(PROVISION_PROFILE)" $(APP_NAME)/Contents/embedded.provisionprofile || exit 1; \
	   mkdir -p $(BUILD_DIR); \
	   sed -e 's/@TEAM_ID@/$(TEAM_ID)/g' Resources/Jucee-iCloud.entitlements > $(APP_ENTITLEMENTS) || exit 1; \
	   echo "signed with iCloud for team $(TEAM_ID)"; }
	@# The app, for another machine to install: a zip whose top level is the
	@# bundle. It is built in a temporary directory and moved in afterwards —
	@# zipping the app into a file inside the app walks a tree it is still
	@# writing into.
	@rm -rf $(APP_NAME)/Contents/Resources/app
	@mkdir -p $(APP_NAME)/Contents/Resources/app
	@[ "$(SIGN_ID)" = "-" ] && [ -z "$(HARDENED)" ] || $(CODESIGN) $(APP_NAME)/Contents/Resources/jucee-engine \
	   $(APP_NAME)/Contents/Resources/ds4 $(APP_NAME)/Contents/Resources/jucee-gguf-join $(APP_NAME)/Contents/Resources/supervisor/jucee-supervisor
	@[ "$(SIGN_ID)" = "-" ] && [ -z "$(HARDENED)" ] || $(CODESIGN) --preserve-metadata=entitlements \
	   $(APP_NAME)/Contents/Resources/omp/omp
	@$(CODESIGN) $(APP_ENTITLEMENT_ARG) $(APP_NAME)
	@TMP=$$(mktemp -d); \
	 ditto -c -k --sequesterRsrc --keepParent $(APP_NAME) "$$TMP/$(APP_NAME).zip"; \
	 mv "$$TMP/$(APP_NAME).zip" $(APP_NAME)/Contents/Resources/app/; \
	 rmdir "$$TMP"
	@ls -l $(APP_NAME)/Contents/Resources/app/
	@$(CODESIGN) $(APP_ENTITLEMENT_ARG) $(APP_NAME)
	@echo "$(APP_NAME) assembled."

dmg: app
	@if [ -n "$(NOTARY_PROFILE)" ]; then \
	   [ "$(SIGN_ID)" != "-" ] || { echo "NOTARY_PROFILE needs SIGN_ID: the notary service takes a Developer ID signature only"; exit 1; }; \
	   rm -f $(APP_NAME)/Contents/Resources/app/$(APP_NAME).zip; \
	   $(CODESIGN) $(APP_ENTITLEMENT_ARG) $(APP_NAME) || exit 1; \
	   TMP=$$(mktemp -d); ditto -c -k --sequesterRsrc --keepParent $(APP_NAME) "$$TMP/$(APP_NAME).zip" || exit 1; \
	   echo "Notarizing inner $(APP_NAME) (for AirDrop and cluster installs)..."; \
	   out=$$(xcrun notarytool submit "$$TMP/$(APP_NAME).zip" --keychain-profile "$(NOTARY_PROFILE)" $(KEYCHAIN_ARG) --wait --output-format json); \
	   rm -rf "$$TMP"; \
	   echo "$$out" | grep -q '"status" *: *"Accepted"' || { echo "$$out"; echo "inner $(APP_NAME) was not accepted: xcrun notarytool log <id> names why"; exit 1; }; \
	   xcrun stapler staple $(APP_NAME) || exit 1; \
	   TMP=$$(mktemp -d); \
	   ditto -c -k --sequesterRsrc --keepParent $(APP_NAME) "$$TMP/$(APP_NAME).zip" || exit 1; \
	   mv "$$TMP/$(APP_NAME).zip" $(APP_NAME)/Contents/Resources/app/ || exit 1; \
	   rmdir "$$TMP"; \
	   rm -f $(APP_NAME)/Contents/CodeResources; \
	   $(CODESIGN) $(APP_ENTITLEMENT_ARG) $(APP_NAME) || exit 1; \
	   TMP=$$(mktemp -d); ditto -c -k --sequesterRsrc --keepParent $(APP_NAME) "$$TMP/$(APP_NAME).zip" || exit 1; \
	   echo "Notarizing $(APP_NAME)..."; \
	   out=$$(xcrun notarytool submit "$$TMP/$(APP_NAME).zip" --keychain-profile "$(NOTARY_PROFILE)" $(KEYCHAIN_ARG) --wait --output-format json); \
	   rm -rf "$$TMP"; \
	   echo "$$out" | grep -q '"status" *: *"Accepted"' || { echo "$$out"; echo "$(APP_NAME) was not accepted: xcrun notarytool log <id> names why"; exit 1; }; \
	   xcrun stapler staple $(APP_NAME) || exit 1; \
	 fi
	@echo "Creating $(DMG_PATH)..."
	@rm -rf $(BUILD_DIR)/dmg-root $(DMG_PATH)
	@python3 scripts/build-dmg.py $(APP_NAME) $(DMG_PATH) Jucee Resources/AppIcon.icns Resources/dmg-background.tiff
	@if [ -n "$(NOTARY_PROFILE)" ]; then \
	   codesign -f -s "$(SIGN_ID)" $(KEYCHAIN_ARG) --timestamp $(DMG_PATH) || exit 1; \
	   echo "Notarizing $(DMG_PATH)..."; \
	   out=$$(xcrun notarytool submit $(DMG_PATH) --keychain-profile "$(NOTARY_PROFILE)" $(KEYCHAIN_ARG) --wait --output-format json); \
	   echo "$$out" | grep -q '"status" *: *"Accepted"' || { echo "$$out"; echo "the disk image was not accepted: xcrun notarytool log <id> names why"; exit 1; }; \
	   xcrun stapler staple $(DMG_PATH) || exit 1; \
	 fi
	@echo "Created $(DMG_PATH)"

install: app
	@echo "Installing $(APP_NAME) to $(APP_PATH)..."
	@mkdir -p ~/Applications
	@rm -rf $(APP_PATH)
	@cp -R $(APP_NAME) $(APP_PATH)
	@codesign -f -s - "$(APP_PATH)"
	@echo "Installed. Launch $(APP_NAME) from Launchpad or Applications."

uninstall:
	@echo "Uninstalling $(APP_NAME)..."
	@rm -rf $(APP_PATH)
	@echo "Uninstall complete."

clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(APP_NAME) $(DMG_PATH)
	swift package clean
