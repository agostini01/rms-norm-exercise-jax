"""
RMSNorm in JAX — learning progression for ROCm/HIP.

Phase 1: Pure JAX (jnp ops, runs on any backend — CPU today, ROCm GPU later)
Phase 2: jax.jit — XLA traces the function and compiles it to HLO/XLA
Phase 3: See baselines/rmsnormjax_hip.py — custom HIP kernel via JAX custom call
"""

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Phase 1: Pure JAX
# ---------------------------------------------------------------------------
# Mirrors the PyTorch baseline in baselines/rmsnorm.py.
# Input shape assumed: (B, SeqLen, Dim)
#   - normalization is over the last axis (Dim)
#   - weight is a learnable 1-D vector of shape (Dim,)
# ---------------------------------------------------------------------------

def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Pure JAX RMSNorm.  No jit, no GPU — just numpy-like ops.

    Formula:  out_i = (x_i / RMS(x)) * g_i
    where     RMS(x) = sqrt(mean(x^2) + eps)
    """
    # Promote to float32 for numerical stability (same as PyTorch baseline)
    x32 = x.astype(jnp.float32)

    # Mean of squares along last axis, keep dims for broadcasting
    ms = jnp.mean(jnp.square(x32), axis=-1, keepdims=True)   # (..., 1)

    # Normalise: multiply by reciprocal sqrt  (rsqrt avoids a divide)
    x_normed = x32 * jax.lax.rsqrt(ms + eps)                 # (..., Dim)

    # Apply learned scale, cast back to original dtype
    return (weight * x_normed).astype(x.dtype)


# ---------------------------------------------------------------------------
# Phase 2: jax.jit
# ---------------------------------------------------------------------------
# jax.jit traces rms_norm once with abstract values, emits XLA HLO, then
# compiles that graph for the current backend (CPU now, ROCm later).
#
# Key points:
#   - `eps` is a Python scalar, not a JAX array → mark it static so XLA can
#     fold it as a constant rather than treating it as a runtime input.
#   - After the first call the compiled artifact is cached; subsequent calls
#     with same shapes/dtypes skip tracing and dispatch directly.
# ---------------------------------------------------------------------------

rms_norm_jit = jax.jit(rms_norm, static_argnames=("eps",))


# ---------------------------------------------------------------------------
# Quick smoke-test (runs when executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"JAX version : {jax.__version__}")
    print(f"Devices     : {jax.devices()}\n")

    # --- build inputs -------------------------------------------------------
    key = jax.random.PRNGKey(0)
    B, SeqLen, Dim = 2, 8, 4096
    x      = jax.random.normal(key, (B, SeqLen, Dim), dtype=jnp.float32)
    weight = jnp.ones(Dim, dtype=jnp.float32)

    # --- Phase 1: eager -----------------------------------------------------
    out_eager = rms_norm(x, weight)
    print(f"[Phase 1 eager]  shape={out_eager.shape}  "
          f"mean={out_eager.mean():.6f}  std={out_eager.std():.6f}")

    # --- Phase 2: jit -------------------------------------------------------
    # First call — triggers tracing + compilation
    out_jit = rms_norm_jit(x, weight)
    print(f"[Phase 2 jit  ]  shape={out_jit.shape}  "
          f"mean={out_jit.mean():.6f}  std={out_jit.std():.6f}")

    # Verify eager == jit
    max_diff = jnp.max(jnp.abs(out_eager - out_jit)).item()
    print(f"\nMax |eager - jit| = {max_diff:.2e}  (should be ~0)")

    # --- inspect HLO (XLA IR) -----------------------------------------------
    print("\n--- XLA HLO (first 30 lines) ---")
    hlo = jax.jit(rms_norm).lower(x, weight).as_text()
    for line in hlo.splitlines()[:30]:
        print(line)
