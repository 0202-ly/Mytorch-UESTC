
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int BN_BWD_THREADS = 256;
#ifndef BN_BACKWARD_FP64_ACCUM
#define BN_BACKWARD_FP64_ACCUM 1
#endif

#if BN_BACKWARD_FP64_ACCUM
using Accum = double;
#else
using Accum = float;
#endif

// Each block handles one channel. Each thread sums a strided portion of N*H*W.
__global__ void bn_bwd_reduce_kernel(
    const float* __restrict__ dy,
    const float* __restrict__ x_hat,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int N, int C, int H, int W
) {
    const int c = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int HW = H * W;
    const int M = N * HW;
    __shared__ Accum shared_g[BN_BWD_THREADS];
    __shared__ Accum shared_b[BN_BWD_THREADS];

    Accum local_g = (Accum)0;
    Accum local_b = (Accum)0;

    for (int m = tid; m < M; m += BN_BWD_THREADS) {
        const int n = m / HW;
        const int p = m % HW;
        const int64_t offset = ((int64_t)n * C + c) * HW + p;
        const Accum upstream = (Accum)dy[offset];
        local_b += upstream;
        local_g += upstream * (Accum)x_hat[offset];
    }

    shared_g[tid] = local_g;
    shared_b[tid] = local_b;
    __syncthreads();

    for (int step = BN_BWD_THREADS / 2; step > 0; step >>= 1) {
        if (tid < step) {
            shared_g[tid] += shared_g[tid + step];
            shared_b[tid] += shared_b[tid + step];
        }
        __syncthreads();
    }

    if (tid == 0) {
        dgamma[c] = (float)shared_g[0];
        dbeta[c] = (float)shared_b[0];
    }
}


// dx = gamma*inv_std*(dy - (dbeta + x_hat*dgamma)/M)
__global__ void bn_bwd_dx_kernel(
    const float* __restrict__ dy,
    const float* __restrict__ x_hat,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_std,
    const float* __restrict__ dgamma,
    const float* __restrict__ dbeta,
    float* __restrict__ dx,
    int N, int C, int H, int W
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (idx >= total) return;

    const int64_t HW = (int64_t)H * W;
    const int c = (int)((idx / HW) % C);
    const double M = (double)N * H * W;

    const double upstream = (double)dy[idx];
    const double normalized = (double)x_hat[idx];
    const double correction =
        ((double)dbeta[c] + normalized * (double)dgamma[c]) / M;
    const double scale = (double)gamma[c] * (double)inv_std[c];
    dx[idx] = (float)(scale * (upstream - correction));
}


MT_EXPORT int mt_batchnorm_backward_train_f32(
    const float* dy,
    const float* x_hat,
    const float* gamma,
    const float* inv_std,
    float* dx,
    float* dgamma,
    float* dbeta,
    int N, int C, int H, int W,
    void* stream
) {
    if (!dy || !x_hat || !gamma || !inv_std || !dx || !dgamma || !dbeta ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0) {
        return (int)cudaErrorInvalidValue;
    }

    const int64_t hw = (int64_t)H * W;
    const int64_t m = (int64_t)N * hw;
    const int64_t total = m * C;
    if (hw > INT_MAX || m > INT_MAX || total <= 0 ||
        (total + BN_BWD_THREADS - 1) / BN_BWD_THREADS > INT_MAX) {
        return (int)cudaErrorInvalidValue;
    }

    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    bn_bwd_reduce_kernel<<<(unsigned int)C, BN_BWD_THREADS, 0, cuda_stream>>>(
        dy, x_hat, dgamma, dbeta, N, C, H, W
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const unsigned int blocks =
        (unsigned int)((total + BN_BWD_THREADS - 1) / BN_BWD_THREADS);
    bn_bwd_dx_kernel<<<blocks, BN_BWD_THREADS, 0, cuda_stream>>>(
        dy, x_hat, gamma, inv_std, dgamma, dbeta, dx, N, C, H, W
    );
    return (int)cudaGetLastError();
}
