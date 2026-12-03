// P4-B: ReLU backward fused mask * upstream-grad + optional accumulation.
// No intermediate boolean mask or masked gradient is written to global memory.
// CUDA/CuPy share the current CUDA stream; no device-wide synchronization.
#include <cuda_runtime.h>
#include <cstdint>

template<typename T, bool ACCUMULATE>
__global__ void relu_backward_kernel(
    const T* __restrict__ x,
    const T* __restrict__ dy,
    T* __restrict__ dx,
    long long count)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = idx; i < count; i += stride) {
        // Multiplication, rather than a branch, matches CuPy's dy * (x > 0)
        // even for non-finite upstream gradients (e.g., inf * 0 -> NaN).
        const T masked = dy[i] * T(x[i] > T(0));
        if (ACCUMULATE) {
            dx[i] += masked;
        } else {
            dx[i] = masked;
        }
    }
}

template<typename T, bool ACCUMULATE>
static int relu_dispatch(const T* x, const T* dy, T* dx,
                         long long n, void* stream_ptr)
{
    if (!x || !dy || !dx || n < 0) return (int)cudaErrorInvalidValue;
    if (n == 0) return (int)cudaSuccess;
    const int threads = 256;
    // Cap blocks to a bounded number; use grid-stride iteration for large arrays.
    const long long blocks_ll = (n + threads - 1) / threads;
    const int blocks = (int)(blocks_ll < 4096 ? blocks_ll : 4096);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    relu_backward_kernel<T, ACCUMULATE><<<blocks, threads, 0, stream>>>(x, dy, dx, n);
    return (int)cudaGetLastError();
}

#if defined(_WIN32)
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

MT_EXPORT int mt_relu_bwd_write_f32(const float* x, const float* dy, float* dx, long long n, void* s) {
    return relu_dispatch<float, false>(x, dy, dx, n, s);
}
MT_EXPORT int mt_relu_bwd_add_f32(const float* x, const float* dy, float* dx, long long n, void* s) {
    return relu_dispatch<float, true>(x, dy, dx, n, s);
}
MT_EXPORT int mt_relu_bwd_write_f64(const double* x, const double* dy, double* dx, long long n, void* s) {
    return relu_dispatch<double, false>(x, dy, dx, n, s);
}
MT_EXPORT int mt_relu_bwd_add_f64(const double* x, const double* dy, double* dx, long long n, void* s) {
    return relu_dispatch<double, true>(x, dy, dx, n, s);
}
