
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#define MYTORCH_EXPORT extern "C" __declspec(dllexport)
#else
#define MYTORCH_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#ifndef BN_V2_THREADS
#define BN_V2_THREADS 256
#endif
#ifndef BN_V2_TILE
#define BN_V2_TILE 512
#endif
#ifndef BN_V2_SMALL_MAX_M
#define BN_V2_SMALL_MAX_M 512
#endif
#ifndef BN_V2_MEDIUM_MAX_M
#define BN_V2_MEDIUM_MAX_M 2048
#endif
#ifndef BN_V2_ACCUM_FP64
#define BN_V2_ACCUM_FP64 1
#endif
#ifndef BN_V2_DX_FP64
#define BN_V2_DX_FP64 0
#endif
#ifndef BN_V2_DX_FALLBACK_INV_STD
#define BN_V2_DX_FALLBACK_INV_STD 16.0f
#endif
#ifndef BN_V2_FUSE_MAX_TILES
#define BN_V2_FUSE_MAX_TILES 32
#endif

static_assert(BN_V2_THREADS == 256, "Block reduction requires 256 threads");
static_assert(BN_V2_TILE >= BN_V2_THREADS &&
              BN_V2_TILE % BN_V2_THREADS == 0 && BN_V2_TILE <= 2048,
              "Tile must be 256/512/1024/2048");
static_assert(BN_V2_SMALL_MAX_M >= 1, "Small threshold must be positive");
static_assert(BN_V2_SMALL_MAX_M <= BN_V2_MEDIUM_MAX_M,
              "Small threshold must not exceed medium threshold");
static_assert(BN_V2_FUSE_MAX_TILES >= 1 && BN_V2_FUSE_MAX_TILES <= 32,
              "Warp final reduction supports no more than 32 tiles");

#if BN_V2_ACCUM_FP64
using BnSum = double;
#else
using BnSum = float;
#endif

// Each of the 8 warps reduces two scalars; warp 0 combines warp sums.
// All block threads MUST participate (including lanes with no input).
__device__ __forceinline__ void bn_reduce_pair_block(
    BnSum &g, BnSum &b, BnSum *warp_g, BnSum *warp_b, BnSum *out
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        g += __shfl_down_sync(0xffffffff, g, offset);
        b += __shfl_down_sync(0xffffffff, b, offset);
    }
    if (lane == 0) {
        warp_g[warp] = g;
        warp_b[warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        BnSum a = (lane < 8) ? warp_g[lane] : (BnSum)0;
        BnSum z = (lane < 8) ? warp_b[lane] : (BnSum)0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            a += __shfl_down_sync(0xffffffff, a, offset);
            z += __shfl_down_sync(0xffffffff, z, offset);
        }
        if (lane == 0) {
            out[0] = a;
            out[1] = z;
        }
    }
    __syncthreads();
    g = out[0];
    b = out[1];
}

// Same math as prior V2; FP64 fallback for large inverse standard deviation.
// The fallback threshold is heuristic, not a universal numerical guarantee.
__device__ __forceinline__ float bn_v2_dx_element(
    float upstream, float norm, float gamma, float inv_std,
    BnSum dgamma, BnSum dbeta, int M
) {
#if BN_V2_DX_FP64
    const double up = (double)upstream;
    const double xh = (double)norm;
    const double corr = ((double)dbeta + xh * (double)dgamma) / (double)M;
    return (float)(((double)gamma * (double)inv_std) * (up - corr));
#else
    if (inv_std > BN_V2_DX_FALLBACK_INV_STD) {
        const double up = (double)upstream;
        const double xh = (double)norm;
        const double corr = ((double)dbeta + xh * (double)dgamma) / (double)M;
        return (float)(((double)gamma * (double)inv_std) * (up - corr));
    }
    const float corr = ((float)dbeta + norm * (float)dgamma) / (float)M;
    return (gamma * inv_std) * (upstream - corr);
#endif
}

// Map a per-channel flattened (n,h,w) index m to its contiguous NCHW offset.
__device__ __forceinline__ int64_t bn_nchw_offset(int m, int c, int C, int HW) {
    const int n = m / HW;
    const int p = m - n * HW;
    return ((int64_t)n * C + c) * HW + p;
}

// TINY: one warp handles a whole channel (M<=32). Eight channels/block.
// Every thread in a live warp participates in the shuffle reduction.
// No shared memory, global scratch, or synchronization is needed.
__global__ void bn_v2_warp_per_channel(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_std,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int C, int HW, int M
) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int c = (int)blockIdx.x * 8 + warp;
    if (c >= C) return; // uniform across this entire warp
    int64_t idx = 0;
    float upstream = 0.0f, norm = 0.0f;
    if (lane < M) {
        idx = bn_nchw_offset(lane, c, C, HW);
        upstream = dy[idx];
        norm = xhat[idx];
    }
    BnSum g = (BnSum)upstream * (BnSum)norm;
    BnSum b = (BnSum)upstream;
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        g += __shfl_down_sync(0xffffffff, g, delta);
        b += __shfl_down_sync(0xffffffff, b, delta);
    }
    const BnSum sum_g = __shfl_sync(0xffffffff, g, 0);
    const BnSum sum_b = __shfl_sync(0xffffffff, b, 0);
    if (lane == 0) {
        dgamma[c] = (float)sum_g;
        dbeta[c] = (float)sum_b;
    }
    if (lane < M) {
        dx[idx] = bn_v2_dx_element(
            upstream, norm, gamma[c], inv_std[c], sum_g, sum_b, M
        );
    }
}

// FAST SMALL: one launch computes all three outputs without global scratch.
// With M<=512, each of 256 threads reads at most two channel elements.
__global__ void bn_v2_small_fused(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_std,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int C, int HW, int M
) {
    const int c = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    __shared__ BnSum wg[8], wb[8], sums[2];
    BnSum g = (BnSum)0;
    BnSum b = (BnSum)0;
    for (int m = t; m < M; m += BN_V2_THREADS) {
        const int64_t idx = bn_nchw_offset(m, c, C, HW);
        const BnSum u = (BnSum)dy[idx];
        b += u;
        g += u * (BnSum)xhat[idx];
    }
    bn_reduce_pair_block(g, b, wg, wb, sums);
    if (t == 0) {
        dgamma[c] = (float)g;
        dbeta[c] = (float)b;
    }
    const float scale = gamma[c];
    const float inv = inv_std[c];
    for (int m = t; m < M; m += BN_V2_THREADS) {
        const int64_t idx = bn_nchw_offset(m, c, C, HW);
        dx[idx] = bn_v2_dx_element(dy[idx], xhat[idx], scale, inv, g, b, M);
    }
}

// MEDIUM: only one reduction/channel, no partial/tile sums and no repetition.
// scratch_g and scratch_b each require at least C doubles in this branch.
__global__ void bn_v2_medium_reduce(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    double* __restrict__ scratch_g,
    double* __restrict__ scratch_b,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int C, int HW, int M
) {
    const int c = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    __shared__ BnSum wg[8], wb[8], sums[2];
    BnSum g = (BnSum)0;
    BnSum b = (BnSum)0;
    for (int m = t; m < M; m += BN_V2_THREADS) {
        const int64_t idx = bn_nchw_offset(m, c, C, HW);
        const BnSum u = (BnSum)dy[idx];
        b += u;
        g += u * (BnSum)xhat[idx];
    }
    bn_reduce_pair_block(g, b, wg, wb, sums);
    if (t == 0) {
        scratch_g[c] = (double)g;
        scratch_b[c] = (double)b;
        dgamma[c] = (float)g;
        dbeta[c] = (float)b;
    }
}

// LARGE: tile reduction, same FP64 partial sums as previous V2.
__global__ void bn_v2_partials(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    double* __restrict__ partial_g,
    double* __restrict__ partial_b,
    int C, int HW, int M, int K
) {
    const int tile = (int)blockIdx.x % K;
    const int c = (int)blockIdx.x / K;
    const int t = (int)threadIdx.x;
    __shared__ BnSum wg[8], wb[8], sums[2];
    BnSum g = (BnSum)0;
    BnSum b = (BnSum)0;
    #pragma unroll
    for (int i = 0; i < BN_V2_TILE / BN_V2_THREADS; ++i) {
        const int m = tile * BN_V2_TILE + t + i * BN_V2_THREADS;
        if (m < M) {
            const int64_t idx = bn_nchw_offset(m, c, C, HW);
            const BnSum u = (BnSum)dy[idx];
            b += u;
            g += u * (BnSum)xhat[idx];
        }
    }
    bn_reduce_pair_block(g, b, wg, wb, sums);
    if (t == 0) {
        const int64_t out = (int64_t)c * K + tile;
        partial_g[out] = (double)g;
        partial_b[out] = (double)b;
    }
}

// LARGE K<=32: warp 0 reduces partials once per tile block (one barrier).
// This replaces V2's expensive 256-thread/block shared reduction each tile.
__global__ void bn_v2_warp_finalize_dx(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_std,
    const double* __restrict__ partial_g,
    const double* __restrict__ partial_b,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int C, int HW, int M, int K
) {
    const int tile = (int)blockIdx.x % K;
    const int c = (int)blockIdx.x / K;
    const int t = (int)threadIdx.x;
    __shared__ BnSum block_g, block_b;
    if (t < 32) {
        BnSum g = (t < K) ? (BnSum)partial_g[(int64_t)c * K + t] : (BnSum)0;
        BnSum b = (t < K) ? (BnSum)partial_b[(int64_t)c * K + t] : (BnSum)0;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, d);
            b += __shfl_down_sync(0xffffffff, b, d);
        }
        if (t == 0) {
            block_g = g;
            block_b = b;
            if (tile == 0) {
                dgamma[c] = (float)g;
                dbeta[c] = (float)b;
            }
        }
    }
    __syncthreads();
    const BnSum g = block_g;
    const BnSum b = block_b;
    const float scale = gamma[c];
    const float inv = inv_std[c];
    #pragma unroll
    for (int i = 0; i < BN_V2_TILE / BN_V2_THREADS; ++i) {
        const int m = tile * BN_V2_TILE + t + i * BN_V2_THREADS;
        if (m < M) {
            const int64_t idx = bn_nchw_offset(m, c, C, HW);
            dx[idx] = bn_v2_dx_element(dy[idx], xhat[idx], scale, inv, g, b, M);
        }
    }
}

// LARGE K>32: each channel reduces all tile partials once.
__global__ void bn_v2_finalize_only(
    const double* __restrict__ partial_g,
    const double* __restrict__ partial_b,
    double* __restrict__ total_g,
    double* __restrict__ total_b,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int K
) {
    const int c = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    __shared__ BnSum wg[8], wb[8], sums[2];
    BnSum g = (BnSum)0;
    BnSum b = (BnSum)0;
    for (int k = t; k < K; k += BN_V2_THREADS) {
        const int64_t off = (int64_t)c * K + k;
        g += (BnSum)partial_g[off];
        b += (BnSum)partial_b[off];
    }
    bn_reduce_pair_block(g, b, wg, wb, sums);
    if (t == 0) {
        total_g[c] = (double)g;
        total_b[c] = (double)b;
        dgamma[c] = (float)g;
        dbeta[c] = (float)b;
    }
}

// Linear globally coalesced dx kernel; also used after medium reduction.
__global__ void bn_v2_linear_dx(
    const float* __restrict__ dy,
    const float* __restrict__ xhat,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_std,
    const double* __restrict__ total_g,
    const double* __restrict__ total_b,
    float* __restrict__ dx,
    int C, int HW, int M, int64_t total
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = (int)((idx / HW) % C);
    dx[idx] = bn_v2_dx_element(
        dy[idx], xhat[idx], gamma[c], inv_std[c],
        (BnSum)total_g[c], (BnSum)total_b[c], M
    );
}

// Keep the V2 function name and signature: existing ctypes wrapper and
// benchmarking scripts can call the revised implementation unmodified.
MYTORCH_EXPORT int mt_batchnorm_backward_v2_f32(
    const float* dy, const float* xhat,
    const float* gamma, const float* inv_std,
    float* dx, float* dgamma, float* dbeta,
    double* scratch_g, double* scratch_b,
    double* total_g, double* total_b,
    int N, int C, int H, int W, void* stream
) {
    if (!dy || !xhat || !gamma || !inv_std || !dx || !dgamma || !dbeta ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t HW64 = (int64_t)H * W;
    if (HW64 > INT_MAX || N > INT_MAX / HW64)
        return (int)cudaErrorInvalidValue;
    const int64_t M64 = HW64 * N;
    if ((int64_t)C > INT64_MAX / M64) return (int)cudaErrorInvalidValue;
    const int64_t total = M64 * C;
    const int64_t K64 = (M64 + BN_V2_TILE - 1) / BN_V2_TILE;
    if (K64 > INT_MAX || (int64_t)C * K64 > INT_MAX ||
        (total - 1) / BN_V2_THREADS + 1 > INT_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    const int M = (int)M64;
    const int HW = (int)HW64;
    const int K = (int)K64;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (M <= 32) {
        bn_v2_warp_per_channel<<<(unsigned)((C - 1) / 8 + 1), BN_V2_THREADS, 0, s>>>(
            dy, xhat, gamma, inv_std, dx, dgamma, dbeta, C, HW, M
        );
        return (int)cudaGetLastError();
    }
    if (M <= BN_V2_SMALL_MAX_M) {
        bn_v2_small_fused<<<(unsigned)C, BN_V2_THREADS, 0, s>>>(
            dy, xhat, gamma, inv_std, dx, dgamma, dbeta, C, HW, M
        );
        return (int)cudaGetLastError();
    }
    if (!scratch_g || !scratch_b) return (int)cudaErrorInvalidValue;
    const unsigned dx_blocks = (unsigned)(
        (total - 1) / BN_V2_THREADS + 1
    );
    if (M <= BN_V2_MEDIUM_MAX_M) {
        bn_v2_medium_reduce<<<(unsigned)C, BN_V2_THREADS, 0, s>>>(
            dy, xhat, scratch_g, scratch_b, dgamma, dbeta, C, HW, M
        );
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return (int)rc;
        bn_v2_linear_dx<<<dx_blocks, BN_V2_THREADS, 0, s>>>(
            dy, xhat, gamma, inv_std, scratch_g, scratch_b,
            dx, C, HW, M, total
        );
        return (int)cudaGetLastError();
    }
    const unsigned blocks = (unsigned)((int64_t)C * K);
    bn_v2_partials<<<blocks, BN_V2_THREADS, 0, s>>>(
        dy, xhat, scratch_g, scratch_b, C, HW, M, K
    );
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return (int)rc;
    if (K <= BN_V2_FUSE_MAX_TILES) {
        bn_v2_warp_finalize_dx<<<blocks, BN_V2_THREADS, 0, s>>>(
            dy, xhat, gamma, inv_std, scratch_g, scratch_b,
            dx, dgamma, dbeta, C, HW, M, K
        );
        return (int)cudaGetLastError();
    }
    if (!total_g || !total_b) return (int)cudaErrorInvalidValue;
    bn_v2_finalize_only<<<(unsigned)C, BN_V2_THREADS, 0, s>>>(
        scratch_g, scratch_b, total_g, total_b, dgamma, dbeta, K
    );
    rc = cudaGetLastError();
    if (rc != cudaSuccess) return (int)rc;
    bn_v2_linear_dx<<<dx_blocks, BN_V2_THREADS, 0, s>>>(
        dy, xhat, gamma, inv_std, total_g, total_b, dx, C, HW, M, total
    );
    return (int)cudaGetLastError();
}

// Compile-time configuration used by existing tests/benchmarks.
MYTORCH_EXPORT int mt_bn_backward_v2_accum_bits() {
    return BN_V2_ACCUM_FP64 ? 64 : 32;
}
MYTORCH_EXPORT int mt_bn_backward_v2_dx_bits() {
    return BN_V2_DX_FP64 ? 64 : 32;
}
MYTORCH_EXPORT int mt_bn_backward_v2_tile() {
    return BN_V2_TILE;
}
MYTORCH_EXPORT int mt_bn_backward_v2_fuse_max_tiles() {
    return BN_V2_FUSE_MAX_TILES;
}
// Dispatch metadata for accurate reporting; no ABI change to kernel launcher.
MYTORCH_EXPORT int mt_bn_backward_v2_small_max_m() {
    return BN_V2_SMALL_MAX_M;
}
MYTORCH_EXPORT int mt_bn_backward_v2_medium_max_m() {
    return BN_V2_MEDIUM_MAX_M;
}
MYTORCH_EXPORT int mt_bn_backward_v2_kernel_count(int M) {
    if (M <= 0) return 0;
    if (M <= BN_V2_SMALL_MAX_M) return 1;
    if (M <= BN_V2_MEDIUM_MAX_M) return 2;
    const int64_t tiles = ((int64_t)M + BN_V2_TILE - 1) / BN_V2_TILE;
    return tiles <= BN_V2_FUSE_MAX_TILES ? 2 : 3;
}
