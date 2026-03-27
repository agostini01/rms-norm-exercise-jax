/*
 * RMSNorm HIP kernel — ROCm counterpart of the Triton kernel in this repo.
 *
 * Strategy (one thread-block per row):
 *   - Each row has `dim` elements (e.g. 4096 for LLaMA).
 *   - Threads in the block cooperate to:
 *       1. compute the mean-of-squares  (parallel reduction in shared mem)
 *       2. compute rsqrt(ms + eps)
 *       3. element-wise multiply with input and weight
 *
 * Grid  : (B * SeqLen)   blocks  — one per (batch, token) row
 * Block : BLOCK_SIZE      threads — chosen to fit the warp width (64 on AMD)
 *
 * Compile (needs ROCm / hipcc):
 *   hipcc -O3 -shared -fPIC -o librmsnorm_hip.so rmsnorm_hip.hip rmsnorm_ffi.cpp
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>   // __half, __half2

// ---------------------------------------------------------------------------
// Warp-level reduction (AMD wavefront = 64 lanes by default)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float val) {
    // Each iteration halves the active lanes contributing to the sum.
    // __shfl_down_sync is spelled __shfl_down on HIP (no sync mask needed).
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down(val, offset);
    return val;
}

// ---------------------------------------------------------------------------
// FP32 kernel
// ---------------------------------------------------------------------------
extern "C" __global__ void rms_norm_f32(
        const float* __restrict__ x,       // [rows, dim]
        const float* __restrict__ weight,  // [dim]
        float*       __restrict__ out,     // [rows, dim]
        int   dim,
        float eps)
{
    // One block per row
    const int row = blockIdx.x;
    const float* x_row   = x   + row * dim;
    float*       out_row = out + row * dim;

    // --- Step 1: partial sum-of-squares per thread --------------------------
    float partial = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x)
        partial += x_row[col] * x_row[col];

    // --- Step 2: block-level reduction via shared memory -------------------
    // Shared memory: one float per warp
    extern __shared__ float smem[];   // size = (blockDim.x / warpSize) floats

    float warp_sum = warp_reduce_sum(partial);

    if ((threadIdx.x & (warpSize - 1)) == 0)          // lane 0 of each warp
        smem[threadIdx.x / warpSize] = warp_sum;

    __syncthreads();

    // First warp reduces the per-warp sums
    float block_sum = 0.0f;
    if (threadIdx.x < (blockDim.x / warpSize))
        block_sum = warp_reduce_sum(smem[threadIdx.x]);

    // Broadcast result — lane 0 of the first warp holds the total
    block_sum = __shfl(block_sum, 0);

    // --- Step 3: rsqrt normalisation + weight scale ------------------------
    const float rms = rsqrtf(block_sum / (float)dim + eps);

    for (int col = threadIdx.x; col < dim; col += blockDim.x)
        out_row[col] = x_row[col] * rms * weight[col];
}

// ---------------------------------------------------------------------------
// FP16 kernel  (operates in fp32 internally, stores fp16)
// ---------------------------------------------------------------------------
extern "C" __global__ void rms_norm_f16(
        const __half* __restrict__ x,
        const float*  __restrict__ weight,   // weights stay fp32
        __half*       __restrict__ out,
        int   dim,
        float eps)
{
    const int row = blockIdx.x;
    const __half* x_row   = x   + row * dim;
    __half*       out_row = out + row * dim;

    float partial = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        float v = __half2float(x_row[col]);
        partial += v * v;
    }

    extern __shared__ float smem[];
    float warp_sum = warp_reduce_sum(partial);
    if ((threadIdx.x & (warpSize - 1)) == 0)
        smem[threadIdx.x / warpSize] = warp_sum;
    __syncthreads();

    float block_sum = 0.0f;
    if (threadIdx.x < (blockDim.x / warpSize))
        block_sum = warp_reduce_sum(smem[threadIdx.x]);
    block_sum = __shfl(block_sum, 0);

    const float rms = rsqrtf(block_sum / (float)dim + eps);

    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        float v = __half2float(x_row[col]) * rms * weight[col];
        out_row[col] = __float2half(v);
    }
}
