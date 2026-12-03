// MyTorch CUDA MatMul benchmark library, float32 row-major matrices.
// Windows: nvcc -O2 -std=c++14 -shared matmul_bench_kernels.cu -o matmul_bench.dll
// ABI: return cudaError_t as int; 0 means the launch was accepted.
// IMPORTANT: no CPU<->GPU copies and no device synchronization in this DLL.
#include <cuda_runtime.h>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// 1. Basic: 8x8 2D thread blocks. One thread computes one C element.
// Direct global-memory loads. No shared memory or explicit input-data reuse.
// This indexing and K-loop are intentionally IDENTICAL to the 16x16
// output-tiled variant: only the block width/height change in the launch.
__global__ void matmul_naive_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// 2. Output-tiled: 16x16 (optionally 32x32) 2D blocks. One thread computes one C element.
// SAME math and SAME indexing as Basic, with larger output region per block.
// This is a BLOCK-SIZE experiment, NOT a distinct data-reuse algorithm.
// The global-memory loads are the same; only the launch geometry changes.
__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// 3. Shared-memory tiled: each 16x16 (or optional 32x32) block
// cooperatively stages A and B tiles. Matches matmul_shared.cu logic.
template <int TILE>
__global__ void matmul_shared_kernel(const float* A, const float* B, float* C,
                                     int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int p = 0; p < (K + TILE - 1) / TILE; ++p) {
        const int a_col = p * TILE + tx;
        const int b_row = p * TILE + ty;
        As[ty][tx] = (row < M && a_col < K)
                   ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N)
                   ? B[b_row * N + col] : 0.0f;

        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

static inline cudaError_t validate(const float* A, const float* B, float* C,
                                   int M, int N, int K) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

// Pass a CuPy stream pointer as `stream` (0 for CUDA's null stream).
// A,B,C MUST be preallocated GPU float32 C-contiguous arrays, with shapes
// (M,K), (K,N), (M,N). No allocation or copy occurs here.
MT_EXPORT int mt_matmul_naive_f32(const float* A, const float* B, float* C,
                                  int M, int N, int K, void* stream) {
    const cudaError_t valid = validate(A, B, C, M, N, K);
    if (valid != cudaSuccess) return static_cast<int>(valid);
    const dim3 block(8, 8);
    const dim3 grid((N + 7) / 8, (M + 7) / 8);
    matmul_naive_kernel<<<grid, block, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(A, B, C, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

MT_EXPORT int mt_matmul_tiled_f32(const float* A, const float* B, float* C,
                                  int M, int N, int K, void* stream) {
    const cudaError_t valid = validate(A, B, C, M, N, K);
    if (valid != cudaSuccess) return static_cast<int>(valid);
    const dim3 block(16, 16);
    const dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_tiled_kernel<<<grid, block, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(A, B, C, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

// PPT page 74 extra experiment: output tile grows from 16x16 to 32x32.
// This keeps the SAME unshared matmul_tiled_kernel, changing only its launch.
MT_EXPORT int mt_matmul_tiled32_f32(const float* A, const float* B, float* C,
                                    int M, int N, int K, void* stream) {
    const cudaError_t valid = validate(A, B, C, M, N, K);
    if (valid != cudaSuccess) return static_cast<int>(valid);
    const dim3 block(32, 32);
    const dim3 grid((N + 31) / 32, (M + 31) / 32);
    matmul_tiled_kernel<<<grid, block, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(A, B, C, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

MT_EXPORT int mt_matmul_shared16_f32(const float* A, const float* B, float* C,
                                     int M, int N, int K, void* stream) {
    const cudaError_t valid = validate(A, B, C, M, N, K);
    if (valid != cudaSuccess) return static_cast<int>(valid);
    const dim3 block(16, 16);
    const dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_shared_kernel<16><<<grid, block, 0,
                               reinterpret_cast<cudaStream_t>(stream)>>>(A, B, C, M, N, K);
    return static_cast<int>(cudaGetLastError());
}

// Optional sixth comparison: shared-memory 32x32 block, 1024 threads,
// 8 KiB shared memory. This may be SLOWER depending on GPU occupancy.
MT_EXPORT int mt_matmul_shared32_f32(const float* A, const float* B, float* C,
                                     int M, int N, int K, void* stream) {
    const cudaError_t valid = validate(A, B, C, M, N, K);
    if (valid != cudaSuccess) return static_cast<int>(valid);
    const dim3 block(32, 32);
    const dim3 grid((N + 31) / 32, (M + 31) / 32);
    matmul_shared_kernel<32><<<grid, block, 0,
                               reinterpret_cast<cudaStream_t>(stream)>>>(A, B, C, M, N, K);
    return static_cast<int>(cudaGetLastError());
}
