// MyTorch CUDA BatchNorm2d TRAINING FORWARD (float32, contiguous NCHW).
// Two launches: per-channel mean/variance reduction; fused normalize + affine.
// Backward is intentionally handled by the existing MyTorch BatchNorm2dOp.
// Build (Windows):
// nvcc -O3 -std=c++14 -shared mytorch\cuda\batchnorm_cuda.cu -o mytorch\cuda\batchnorm_cuda.dll

#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int BN_THREADS = 256;

// One block per channel. Block threads cooperate over all N*H*W positions.
__global__ void bn_stats_train_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ batch_mean,
    float* __restrict__ batch_var,
    float* __restrict__ inv_std,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    int N, int C, int H, int W,
    float eps, float momentum
) {
    const int c = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int HW = H * W;
    const int M = N * HW;
    __shared__ float partial[BN_THREADS];
    __shared__ float channel_mean;
    // Pass 1: batch mean for channel c.
    float sum = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) {
        const int n = m / HW;
        const int p = m % HW;
        const int64_t offset = ((int64_t)n * C + c) * HW + p;
        sum += x[offset];
    }
    partial[tid] = sum;
    __syncthreads();

    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) {
        channel_mean = partial[0] / (float)M;
        batch_mean[c] = channel_mean;
    }

    __syncthreads();

    const float mu = channel_mean;

    float sum_sq = 0.0f;

    for (int m = tid; m < M; m += blockDim.x) {
        const int n = m / HW;
        const int p = m % HW;

        const int64_t offset =
            ((int64_t)n * C + c) * HW + p;

        const float d = x[offset] - mu;
        sum_sq += d * d;
    }

    partial[tid] = sum_sq;
    __syncthreads();

    for (int step = blockDim.x / 2;
        step > 0;
        step >>= 1) {

        if (tid < step) {
            partial[tid] += partial[tid + step];
        }

        __syncthreads();
    }

    if (tid == 0) {
        const float variance = partial[0] / (float)M;
        batch_var[c] = variance;
        inv_std[c] = 1.0f / sqrtf(variance + eps);

        // Match MyTorch: population variance for normalization, corrected
        // variance M/(M-1) for running_var if M > 1.
        const float corrected = (M > 1)
            ? variance * ((float)M / (float)(M - 1))
            : variance;
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mu;
        running_var[c] = (1.0f - momentum) * running_var[c] + momentum * corrected;
    }
}

// One thread per output value. No intermediate normalize/affine arrays.
__global__ void bn_apply_train_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ batch_mean,
    const float* __restrict__ inv_std,
    float* __restrict__ x_hat,
    float* __restrict__ y,
    int N, int C, int H, int W
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (idx >= total) return;

    const int64_t HW = (int64_t)H * W;
    const int c = (int)((idx / HW) % C);
    const float z = (x[idx] - batch_mean[c]) * inv_std[c];
    x_hat[idx] = z;     // Cache needed by MyTorch's existing backward.
    y[idx] = gamma[c] * z + beta[c];
}

// Inputs, including running_mean/running_var, must be device pointers.
// running_mean/running_var are UPDATED IN PLACE. No CPU synchronization.
// Returns cudaError_t cast to int (0 means kernels were launched successfully).
MT_EXPORT int mt_batchnorm_train_f32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* running_mean,
    float* running_var,
    float* y,
    float* x_hat,
    float* batch_mean,
    float* batch_var,
    float* inv_std,
    int N, int C, int H, int W,
    float eps, float momentum,
    void* stream
) {
    if (!x || !gamma || !beta || !running_mean || !running_var ||
        !y || !x_hat || !batch_mean || !batch_var || !inv_std ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        !(eps > 0.0f && eps < FLT_MAX) ||
        !(momentum >= 0.0f && momentum <= 1.0f)) {
        return (int)cudaErrorInvalidValue;
    }

    const int64_t hw = (int64_t)H * W;
    const int64_t m = (int64_t)N * hw;
    const int64_t total = m * C;
    if (hw > INT_MAX || m > INT_MAX || total <= 0 ||
        (total + BN_THREADS - 1) / BN_THREADS > INT_MAX) {
        return (int)cudaErrorInvalidValue;
    }

    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    bn_stats_train_f32_kernel<<<(unsigned int)C, BN_THREADS, 0, cuda_stream>>>(
        x, batch_mean, batch_var, inv_std, running_mean, running_var,
        N, C, H, W, eps, momentum
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const unsigned int blocks =
        (unsigned int)((total + BN_THREADS - 1) / BN_THREADS);
    bn_apply_train_f32_kernel<<<blocks, BN_THREADS, 0, cuda_stream>>>(
        x, gamma, beta, batch_mean, inv_std, x_hat, y,
        N, C, H, W
    );
    err = cudaGetLastError();
    return (int)err;
}
