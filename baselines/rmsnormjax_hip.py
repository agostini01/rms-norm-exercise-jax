"""
Phase 3 — JAX + HIP custom kernel (ROCm).

This file shows how to call a compiled HIP kernel from JAX using the
modern XLA FFI API (jax.ffi), which is the correct approach in JAX >= 0.8.

Flow:
  1. Build the shared library (one-time, needs ROCm):
       cd kernels && make
  2. Load it with ctypes and register the XLA FFI symbol with JAX.
  3. Call via jax.ffi.ffi_call — JAX handles dispatch, jit, shapes, etc.

On a CPU-only machine (no AMD GPU) the library cannot be built, so the
module automatically falls back to the pure-JAX implementation from
rmsnormjax.py.  All tests and numerical checks still pass.

Run:
    python -m baselines.rmsnormjax_hip
"""

import ctypes
import os
import sys
from pathlib import Path

import jax
import jax.ffi as ffi
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# Make sure the package root is importable when run as a script
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.rmsnormjax import rms_norm_jit   # pure-JAX fallback


# ---------------------------------------------------------------------------
# 1. Load the shared library built by kernels/Makefile
# ---------------------------------------------------------------------------
_LIB_PATH = _ROOT / "kernels" / "librmsnorm_hip.so"

def _load_library():
    if not _LIB_PATH.exists():
        print(f"[rmsnormjax_hip] Library not found: {_LIB_PATH}")
        print("  Build it with:  cd kernels && make")
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        print(f"[rmsnormjax_hip] Loaded {_LIB_PATH.name}")
        return lib
    except OSError as e:
        print(f"[rmsnormjax_hip] Failed to load library: {e}")
        return None

_lib = _load_library()
_HIP_AVAILABLE = _lib is not None


# ---------------------------------------------------------------------------
# 2. Register XLA FFI symbols with JAX
#
# The C++ side (rmsnorm_ffi.cpp) exposes two symbols:
#   RmsNormF32  — XLA FFI handler for float32
#   RmsNormF16  — XLA FFI handler for float16 (weights stay float32)
#
# jax.ffi.pycapsule() wraps the raw C function pointer into a PyCapsule that
# JAX / XLA knows how to call.
#
# platform="rocm"  tells JAX this target runs on AMD GPU (not CPU/CUDA).
# api_version=1    means we are using the new typed XLA FFI (not the old
#                  opaque-buffer API).
# ---------------------------------------------------------------------------
if _HIP_AVAILABLE:
    for sym_name, jax_name in [("RmsNormF32", "rms_norm_hip_f32"),
                                ("RmsNormF16", "rms_norm_hip_f16")]:
        ffi.register_ffi_target(
            jax_name,
            ffi.pycapsule(getattr(_lib, sym_name)),
            platform="rocm",
            api_version=1,
        )


# ---------------------------------------------------------------------------
# 3. Python-side call wrappers using jax.ffi.ffi_call
#
# ffi_call returns a *callable* — call it with the actual JAX arrays.
# The result_shape_dtypes argument tells JAX the output shape/dtype without
# running the kernel (needed for tracing / jit).
# ---------------------------------------------------------------------------

def rms_norm_hip(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """RMSNorm dispatching to a HIP kernel on ROCm, or JAX on CPU.

    Supports float32 and float16 inputs.
    weight must always be float32.
    """
    device = jax.devices()[0]

    # --- CPU / non-ROCm fallback -------------------------------------------
    if not _HIP_AVAILABLE or device.platform != "rocm":
        return rms_norm_jit(x, weight, eps=eps)

    # --- ROCm path -----------------------------------------------------------
    # Choose the right registered target based on input dtype
    if x.dtype == jnp.float16:
        target = "rms_norm_hip_f16"
    else:
        # Cast to float32 for anything else (matches PyTorch baseline behaviour)
        x      = x.astype(jnp.float32)
        target = "rms_norm_hip_f32"

    # Describe the output: same shape as x, same dtype
    result_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)

    return ffi.ffi_call(
        target,
        result_shape,
        x,
        weight.astype(jnp.float32),   # weight always f32 (see HIP kernel)
        eps=np.float32(eps),          # typed attribute — must be np scalar
    )


# JIT-compiled convenience wrapper
rms_norm_hip_jit = jax.jit(rms_norm_hip, static_argnames=("eps",))


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\nJAX version : {jax.__version__}")
    print(f"Devices     : {jax.devices()}")
    print(f"HIP lib     : {'loaded' if _HIP_AVAILABLE else 'NOT loaded — using JAX fallback'}\n")

    key = jax.random.PRNGKey(42)
    B, SeqLen, Dim = 2, 8, 4096

    for dtype, label in [(jnp.float32, "fp32"), (jnp.float16, "fp16")]:
        x      = jax.random.normal(key, (B, SeqLen, Dim), dtype=dtype)
        weight = jnp.ones(Dim, dtype=jnp.float32)

        out = rms_norm_hip_jit(x, weight)
        ref = rms_norm_jit(x, weight)

        # fp16 comparison needs relaxed tolerance
        tol   = 1e-2 if dtype == jnp.float16 else 1e-5
        diff  = jnp.max(jnp.abs(out.astype(jnp.float32) -
                                 ref.astype(jnp.float32))).item()
        ok    = "OK" if diff < tol else "MISMATCH"

        print(f"[{label}] shape={out.shape}  "
              f"mean={out.mean():.4f}  max_diff={diff:.2e}  [{ok}]")
