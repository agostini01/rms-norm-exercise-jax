/*
 * rmsnorm_ffi.cpp — JAX XLA FFI binding for the HIP RMSNorm kernel.
 *
 * Uses the modern XLA FFI C++ API (jaxlib/include/xla/ffi/api/ffi.h).
 * This is the correct approach for JAX >= 0.4.14 / 0.8.x.
 *
 * Calling convention — typed FFI, api_version=1 in Python:
 *   - Inputs/outputs are typed ffi::Buffer<DataType> objects.
 *   - Scalar kernel params (eps) are typed ffi::Attr values.
 *   - The GPU stream comes from .Ctx<ffi::PlatformStream<hipStream_t>>() in
 *     the binding; XLA FFI automatically UNWRAPS it to a plain hipStream_t
 *     for the function parameter (do NOT use PlatformStream<T> in the sig).
 *
 * Build:
 *   cd kernels && make       (GPU arch auto-detected via amdgpu-arch)
 *   # or manually:
 *   hipcc -O3 -shared -fPIC \
 *         -I$(python3 -c "import jax.ffi as f; print(f.include_dir())") \
 *         --offload-arch=gfx90a \
 *         -std=c++17 \
 *         -o librmsnorm_hip.so \
 *         rmsnorm_hip.hip rmsnorm_ffi.cpp
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>   // __half, __float2half, __half2float
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// Forward declarations of kernels defined in rmsnorm_hip.hip
extern "C" __global__ void rms_norm_f32(
    const float* x, const float* weight, float* out, int dim, float eps);

extern "C" __global__ void rms_norm_f16(
    const __half* x, const float* weight, __half* out, int dim, float eps);

// ---------------------------------------------------------------------------
// Typed FFI handler for float32 inputs
//
// XLA FFI unwraps .Ctx<PlatformStream<hipStream_t>>() to a plain hipStream_t.
// ---------------------------------------------------------------------------
ffi::Error RmsNormF32Impl(
        ffi::Buffer<ffi::DataType::F32>       x,
        ffi::Buffer<ffi::DataType::F32>       weight,
        ffi::ResultBuffer<ffi::DataType::F32> out,
        float                                 eps,
        hipStream_t                           stream)   // unwrapped by XLA FFI
{
    auto dims = x.dimensions();
    if (dims.size() < 1)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "x must be >= 1-D");

    int dim  = static_cast<int>(dims.back());
    int rows = static_cast<int>(x.element_count()) / dim;

    const int BLOCK = 256;
    int smem = (BLOCK / 64) * sizeof(float);   // one float per AMD wavefront

    rms_norm_f32<<<rows, BLOCK, smem, stream>>>(
        x.typed_data(), weight.typed_data(), out->typed_data(), dim, eps);

    return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// Typed FFI handler for float16 inputs  (weights always float32)
// ---------------------------------------------------------------------------
ffi::Error RmsNormF16Impl(
        ffi::Buffer<ffi::DataType::F16>       x,
        ffi::Buffer<ffi::DataType::F32>       weight,
        ffi::ResultBuffer<ffi::DataType::F16> out,
        float                                 eps,
        hipStream_t                           stream)
{
    auto dims = x.dimensions();
    int dim  = static_cast<int>(dims.back());
    int rows = static_cast<int>(x.element_count()) / dim;

    const int BLOCK = 256;
    int smem = (BLOCK / 64) * sizeof(float);

    rms_norm_f16<<<rows, BLOCK, smem, stream>>>(
        reinterpret_cast<const __half*>(x.typed_data()),
        weight.typed_data(),
        reinterpret_cast<__half*>(out->typed_data()),
        dim, eps);

    return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// Export XLA FFI handler symbols
//
// XLA_FFI_DEFINE_HANDLER_SYMBOL(symbol, impl, binding) expands to:
//   extern "C" XlaFfiHandler* symbol = ...;
// JAX loads these symbols from the .so via dlsym.
//
// The .Ctx<PlatformStream<hipStream_t>>() binding causes XLA FFI to unwrap
// the opaque stream context and pass a plain hipStream_t to the function.
// ---------------------------------------------------------------------------
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    RmsNormF32, RmsNormF32Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()     // x
        .Arg<ffi::Buffer<ffi::DataType::F32>>()     // weight
        .Ret<ffi::Buffer<ffi::DataType::F32>>()     // out
        .Attr<float>("eps")
        .Ctx<ffi::PlatformStream<hipStream_t>>()    // → hipStream_t in impl
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    RmsNormF16, RmsNormF16Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::F16>>()     // x  (fp16)
        .Arg<ffi::Buffer<ffi::DataType::F32>>()     // weight (fp32)
        .Ret<ffi::Buffer<ffi::DataType::F16>>()     // out (fp16)
        .Attr<float>("eps")
        .Ctx<ffi::PlatformStream<hipStream_t>>()
);
