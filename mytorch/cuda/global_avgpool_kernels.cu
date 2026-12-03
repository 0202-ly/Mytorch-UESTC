// MyTorch P2: Global Average Pooling (NCHW -> N,C,1,1) CUDA C++ kernels.
// Build on Windows (project root):
// nvcc -O3 -std=c++14 -shared mytorch\cuda\global_avgpool_kernels.cu -o mytorch\cuda\global_avgpool_kernels.dll
// Uses current CuPy CUDA stream (passed by pointer); no host synchronizations.
// Forward: one block per (n,c), parallel sum over H*W, then divide.
// Backward: one thread per dx element, write dy[n,c]/(H*W).
// No atomics, deterministic intra-block tree reduction (not bit-for-bit CuPy).

#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int MT_MAX_THREADS = 256;

template <typename T>
__global__ void gap_forward_kernel(const T* __restrict__ x,
                                   T* __restrict__ y,
                                   int channels, int hw) {
    const int nc = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const T* input = x + (int64_t)nc * hw;
    T accum = (T)0;
    for (int k = tid; k < hw; k += blockDim.x) {
        accum += input[k];
    }
    __shared__ T partial[MT_MAX_THREADS];
    partial[tid] = accum;
    __syncthreads();
    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) partial[tid] += partial[tid + offset];
        __syncthreads();
    }
    if (tid == 0) y[nc] = partial[0] / (T)hw;
}

template <typename T>
__global__ void gap_backward_kernel(const T* __restrict__ dy,
                                    T* __restrict__ dx,
                                    int hw, int64_t total) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        dx[idx] = dy[idx / hw] / (T)hw;
    }
}

static bool valid_dims(const void* a, const void* b, int n, int c, int h, int w) {
    if (!a || !b || n <= 0 || c <= 0 || h <= 0 || w <= 0) return false;
    const int64_t total = (int64_t)n * c * h * w;
    return total > 0 && total <= INT_MAX && (int64_t)n * c <= INT_MAX;
}

template <typename T>
static int launch_forward(const T* x, T* y, int n, int c, int h, int w, void* stream) {
    if (!valid_dims(x, y, n, c, h, w)) return (int)cudaErrorInvalidValue;
    const int hw = h * w;  // total <= INT_MAX already checked
    int threads = 32;
    while (threads < hw && threads < MT_MAX_THREADS) threads <<= 1;
    const unsigned int blocks = (unsigned int)((int64_t)n * c);
    gap_forward_kernel<T><<<blocks, threads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(x, y, c, hw);
    return (int)cudaGetLastError();
}

template <typename T>
static int launch_backward(const T* dy, T* dx, int n, int c, int h, int w, void* stream) {
    if (!valid_dims(dy, dx, n, c, h, w)) return (int)cudaErrorInvalidValue;
    const int hw = h * w;
    const int64_t total = (int64_t)n * c * hw;
    const unsigned int blocks = (unsigned int)((total + MT_MAX_THREADS - 1) / MT_MAX_THREADS);
    gap_backward_kernel<T><<<blocks, MT_MAX_THREADS, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(dy, dx, hw, total);
    return (int)cudaGetLastError();
}

MT_EXPORT int mt_gap_forward_f32(const float* x, float* y, int n, int c, int h, int w, void* s) {
    return launch_forward<float>(x, y, n, c, h, w, s);
}
MT_EXPORT int mt_gap_backward_f32(const float* dy, float* dx, int n, int c, int h, int w, void* s) {
    return launch_backward<float>(dy, dx, n, c, h, w, s);
}
MT_EXPORT int mt_gap_forward_f64(const double* x, double* y, int n, int c, int h, int w, void* s) {
    return launch_forward<double>(x, y, n, c, h, w, s);
}
MT_EXPORT int mt_gap_backward_f64(const double* dy, double* dx, int n, int c, int h, int w, void* s) {
    return launch_backward<double>(dy, dx, n, c, h, w, s);
}
