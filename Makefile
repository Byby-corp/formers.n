# formers.n — build the BybyLang sources into formers-cli and run the tests.
#
#   make            build ./formers-cli and ./firlift/firlift
#   make firlift    build only ./firlift/firlift
#   make test       architecture-detection test (no model load, no GPU)
#   make fir-test   FIR tests (no weights loaded)
#   make smoke      tiny random Llama (2 layers, GQA) end to end on the GPU
#   make python-test  Python package tests (fake CLI, no weights)
#
# formers.n depends on the nimformers framework, installed like any Nimble
# package (`nimble install` of this repository installs it automatically).
# The package directory comes from `nimble path nimformers`; override it with
# NIMFORMERS_DIR=<dir> (for example a framework checkout with the same layout).

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

NIMFORMERS_DIR ?= $(lastword $(shell nimble path nimformers 2>/dev/null))
ifeq ($(strip $(NIMFORMERS_DIR)),)
$(error nimformers is not installed. Run: nimble install, or nimble install https://github.com/bobbyshop-vui/nimformers-framework@#head)
endif
NF := $(abspath $(NIMFORMERS_DIR))
export NIMFORMERS_DIR := $(NF)

# The module search paths the framework needs (same set the framework's own
# build uses), resolved inside the installed package.
NIM_PATHS := --path:$(NF) --path:$(NF)/vendor/bybylang --path:$(NF)/test/codestral \
  --path:$(NF)/test/mamba3 --path:$(NF)/test/deepseek-inference \
  --path:$(NF)/test/spectron --path:$(NF)/kernelfortest
NIM_COMMON := -d:release --hints:off $(NIM_PATHS)

BYBYLANG     := $(ROOT)/build/bybylang
CLI_SRC      := src/formers_cli.bybylang
CLI_BIN      := $(ROOT)/formers-cli
FIRLIFT_SRC  := firlift/firlift_main.nim
FIRLIFT_BIN  := $(ROOT)/firlift/firlift
FIR_Q4_MICRO_CHECK := tests/fixtures/q4_tensor_core_micro/model.fir
SOURCES      := $(shell find $(ROOT)/src -name '*.bybylang')
# The compiler imports the micro-VM and embeds shader sources, so a framework
# update must rebuild it even when bybylang.nim itself is unchanged.
BYBYLANG_SOURCES := $(shell find $(NF)/vendor/bybylang -type f \( -name '*.nim' -o -name '*.c' -o -name '*.h' -o -name '*.m' -o -name '*.comp' -o -name '*.glsl' \) 2>/dev/null)

export BYBYLANG_NIMCACHE ?= $(ROOT)/nimcache/formers-n
export BYBYLANG_NIM_FLAGS ?= $(NIM_PATHS)
export FIR_LIFT_TMP ?= /tmp/fir-lift-tests

.PHONY: all build build-arm64 compiler firlift test fir-test fir-graph-test fir-probe fir-lift-test smoke python-test clean

all: build

compiler: $(BYBYLANG)

# BybyLang compiles itself from the installed package sources. Nim finds the
# framework through the --path flags; nothing is written into the package.
$(BYBYLANG): $(BYBYLANG_SOURCES)
	mkdir -p $(ROOT)/build
	cd $(ROOT) && nim c -d:release --hints:off $(NIM_PATHS) --nimcache:nimcache/bybylang \
	  -o:$(BYBYLANG) $(NF)/vendor/bybylang/bybylang.nim

# BybyLang writes <out>.nim next to <out> and compiles it; Nim picks up
# nim.cfg because build/ is below it. A Nim module name cannot contain '-', so
# the binary is built as formers_cli and renamed.
build: $(BYBYLANG) firlift
	cd $(ROOT) && mkdir -p build && \
	  $(BYBYLANG) $(CLI_SRC) --aot=build/formers_cli --quiet && \
	  build/formers_cli --fir-check $(FIR_Q4_MICRO_CHECK) && \
	  cp build/formers_cli $(CLI_BIN)
	@echo "[formers.n] built $(CLI_BIN)"
ifeq ($(shell uname -s),Darwin)
ifeq ($(FORMERS_NO_ARM64),)
	$(MAKE) -C $(ROOT) build-arm64
endif
endif

firlift:
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/firlift -o:$(FIRLIFT_BIN) $(FIRLIFT_SRC)
	@echo "[formers.n] built $(FIRLIFT_BIN)"

# Apple Silicon binary built on an Intel Mac (formers-cli is x86_64 and runs under Rosetta there).
ARM64_BIN := $(ROOT)/formers-cli_arm64
build-arm64: $(BYBYLANG)
	cd $(ROOT) && mkdir -p build-arm64 && \
	  BYBYLANG_NIMCACHE=$(ROOT)/nimcache/formers-n-arm64 \
	  BYBYLANG_NIM_FLAGS='$(NIM_PATHS) --cpu:arm64 --passC:"-arch arm64" --passL:"-arch arm64"' \
	  $(BYBYLANG) $(CLI_SRC) --aot=build-arm64/formers_cli --quiet && \
	  cp build-arm64/formers_cli $(ARM64_BIN)
	@echo "[formers.n] built $(ARM64_BIN)"

test: $(BYBYLANG)
	cd $(ROOT) && mkdir -p build && \
	  $(BYBYLANG) tests/test_detect.bybylang --aot=build/test_detect --quiet && \
	  build/test_detect

fir-test: fir-graph-test $(BYBYLANG)
	cd $(ROOT) && mkdir -p build && \
	  $(BYBYLANG) tests/test_fir.bybylang --aot=build/test_fir --quiet && \
	  build/test_fir && \
	  $(BYBYLANG) tests/test_fir_script.bybylang --aot=build/test_fir_script --quiet && \
	  build/test_fir_script && \
	  $(MAKE) -C $(ROOT) build && \
	  $(CLI_BIN) --fir-check $(NF)/models/mamba3-1.5b/model.fir && \
	  for f in $(NF)/models/*/model.fir; do $(CLI_BIN) --fir-check $$f || exit 1; done

SMOKE_DIR := build/tiny-llama

# Needs a Llama tokenizer: FORMERS_MODELS_ROOT/test/deepseek-inference/models
# (a directory of downloaded models), or pass one to make_tiny_llama by hand.
smoke: build
	cd $(ROOT) && \
	  $(BYBYLANG) tests/make_tiny_llama.bybylang --aot=build/make_tiny_llama --quiet && \
	  build/make_tiny_llama $(SMOKE_DIR) && \
	  $(CLI_BIN) --models $(SMOKE_DIR) -p "def fib(n):" -n 8 --temp 0 --no-progress

python-test:
	cd $(ROOT)/python && PYTHONPATH=$(ROOT)/python python3 -m unittest discover -s tests -t .

clean:
	rm -rf $(ROOT)/build $(ROOT)/build-arm64 $(CLI_BIN) $(ARM64_BIN) $(FIRLIFT_BIN) $(ROOT)/nimcache

# The GPT-2 125M test graph: FIR parse/validate, full tiny graph on the CPU VM, bad-kernel rejection.
fir-graph-test: $(BYBYLANG)
	cd $(ROOT) && mkdir -p build && \
	  $(BYBYLANG) tests/gpt2-125m/test_model.bybylang --aot=build/test_fir_graph --quiet && \
	  build/test_fir_graph

# Trace recorder, lifter, library numeric test and builder round trip.
fir-lift-test: build
	cd $(ROOT) && nim c -r $(NIM_COMMON) --nimcache:nimcache/fir-rope-upload-test \
	  -o:build/test_rope_uploads firlift/test_rope_uploads.nim
	cd $(ROOT) && nim c -r $(NIM_COMMON) --nimcache:nimcache/fir-q4-selection-test \
	  -o:build/test_q4_selection firlift/test_q4_selection.nim
	mkdir -p $(FIR_LIFT_TMP)
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/fir-library-test \
	  -o:firlift/test_library firlift/test_library.nim
	cd $(ROOT) && firlift/test_library
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/fir-fuse-test \
	  -o:firlift/test_fuse firlift/test_fuse.nim
	cd $(ROOT) && firlift/test_fuse
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/fir-steps-test \
	  -o:build/test_steps firlift/test_steps.nim
	cd $(ROOT) && build/test_steps
	cd $(ROOT) && BYBYLANG_NIMCACHE=$(ROOT)/nimcache/fir-raw $(BYBYLANG) tests/test_fir_raw.bybylang \
	  --aot=build/test_fir_raw --quiet && build/test_fir_raw
	cd $(ROOT) && nim c $(NIM_COMMON) --mm:arc --nimcache:nimcache/session-gpu-test \
	  -o:firlift/test_session_gpu firlift/test_session_gpu.nim
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/fir-backend-available \
	  -o:build/backend_available firlift/backend_available.nim
	# Every backend present (Metal, Vulkan/MoltenVK) records an op trace through pipes (nothing is
	# written to the disk); each must lower completely.
	for b in metal vulkan; do \
	  cd $(ROOT) && build/backend_available $$b || continue; \
	  cd $(ROOT) && BACKEND=$$b BYBY_FIR_PROBE_STEPS=decode:1 $(FIRLIFT_BIN) \
	    --config firlift/coverage_config.json --out $(FIR_LIFT_TMP)/session-ops-$$b --coverage \
	    --run firlift/test_session_gpu || exit 1; \
	done
	cd $(ROOT) && nim c $(NIM_COMMON) --nimcache:nimcache/builder-test \
	  -o:firlift/builder_test firlift/builder_test.nim
	cd $(ROOT) && firlift/builder_test
	cd $(ROOT) && $(CLI_BIN) --fir-check $(FIR_LIFT_TMP)/builder/model.fir
	rm -rf $(FIR_LIFT_TMP)/builder $(FIR_LIFT_TMP)/session-ops-metal $(FIR_LIFT_TMP)/session-ops-vulkan

# JSON-lines diagnostic runner used by tests/gpt2-125m/check_hf.py.
fir-probe: $(BYBYLANG)
	cd $(ROOT) && mkdir -p build && \
	  $(BYBYLANG) tests/gpt2-125m/probe.bybylang --aot=build/fir_probe --quiet
