# Makefile — build the JAX-callable RMSNorm HIP shared library
#
# Requirements:
#   - ROCm installed  (hipcc on PATH)
#   - amdgpu-arch available (ships with ROCm LLVM)
#   - jax and jaxlib installed  (provides XLA FFI headers)
#
# Usage:
#   make           # build librmsnorm_hip.so
#   make clean
#   make check     # verify hipcc, arch, and header paths

HIPCC        ?= hipcc
TARGET_SO    := librmsnorm_hip.so
SRCS         := rmsnorm_hip.hip rmsnorm_ffi.cpp

# XLA FFI headers bundled with jaxlib — the canonical location
JAX_INCLUDE  := $(shell python3 -c "import jax.ffi as f; print(f.include_dir())")

# Detect target GPU arch (e.g. gfx1100, gfx90a).  Falls back to gfx90a.
GPU_ARCH     := $(shell amdgpu-arch 2>/dev/null | head -1 || echo gfx90a)

HIPFLAGS     := -O3 -shared -fPIC \
                --offload-arch=$(GPU_ARCH) \
                -I$(JAX_INCLUDE) \
                -std=c++17

.PHONY: all clean check

all: $(TARGET_SO)

$(TARGET_SO): $(SRCS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^
	@echo "Built $@ for arch=$(GPU_ARCH)"

clean:
	rm -f $(TARGET_SO)

check:
	@which $(HIPCC) && echo "hipcc: OK" || echo "hipcc: NOT FOUND — install ROCm"
	@echo "GPU arch  : $(GPU_ARCH)"
	@echo "JAX hdrs  : $(JAX_INCLUDE)"
	@ls $(JAX_INCLUDE)/xla/ffi/api/ffi.h 2>/dev/null && echo "XLA FFI header: OK" \
	    || echo "XLA FFI header: NOT FOUND"
