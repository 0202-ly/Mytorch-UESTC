// Precision-first BatchNorm2d TRAIN forward for MyTorch.
// Inputs / public outputs are FP32. Mean, variance, inverse std and the
// normalization arithmetic remain FP64 until the final FP32 output rounding.
// This is a diagnostic accuracy implementation; FP64 performance may be low
// on consumer GeForce GPUs.
//
// Windows build (CUDA Toolkit / nvcc):
// nvcc -O3 -std=c++14 -shared mytorch\cuda\batchnorm_cuda_precise.cu -o mytorch\cuda\batchnorm_cuda_precise.dll
//
// IMPORTANT: Python wrapper batchnorm_cuda_precise.py matches this ABI.
// Backward V2 is unchanged and receives the same FP32 x_hat/inv_std shapes.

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

// Per-channel two-pass statistics. Extra FP64 caches are private to this
// forward call. The public FP32 mean/var/inv_std remain ABI-compatible with
// BatchNorm2dOp and backward V2.
__global__ void bn_stats_precise_kernel(
    const float* __restrict__ x,
    float* __restrict__ batch_mean,
    float* __restrict__ batch_var,
    float* __restrict__ inv_std,
    float* __restrict__ running_mean,
    float* __restrict__ running_var,
    double* __restrict__ mean64,
    double* __restrict__ inv64,
    int N, int C, int H, int W,
    double eps, double momentum
) {
    const int c = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int HW = H * W;
    const int M = N * HW;

    __shared__ double partial[BN_THREADS];
    __shared__ double channel_mean;

    // Pass 1: FP64 mean of exactly represented FP32 input values.
    double sum = 0.0;
    for (int m = tid; m < M; m += BN_THREADS) {
        const int n = m / HW;
        const int p = m % HW;
        const int64_t idx = ((int64_t)n * C + c) * HW + p;
        sum += (double)x[idx];
    }
    partial[tid] = sum;
    __syncthreads();
    for (int step = BN_THREADS / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }
    if (tid == 0) {
        channel_mean = partial[0] / (double)M;
        mean64[c] = channel_mean;
        batch_mean[c] = (float)channel_mean;
    }
    __syncthreads();

    // Pass 2: compute variance about FP64 mean, *not* a rounded FP32 mean.
    const double mu = channel_mean;
    double sum_sq = 0.0;
    for (int m = tid; m < M; m += BN_THREADS) {
        const int n = m / HW;
        const int p = m % HW;
        const int64_t idx = ((int64_t)n * C + c) * HW + p;
        const double d = (double)x[idx] - mu;
        sum_sq += d * d;
    }
    partial[tid] = sum_sq;
    __syncthreads();
    for (int step = BN_THREADS / 2; step > 0; step >>= 1) {
        if (tid < step) partial[tid] += partial[tid + step];
        __syncthreads();
    }

    if (tid == 0) {
        const double variance = partial[0] / (double)M;
        const double inv = 1.0 / sqrt(variance + eps);
        batch_var[c] = (float)variance;
        inv_std[c] = (float)inv;
        inv64[c] = inv;

        // Population variance for normalization; Bessel corrected variance
        // for the running variance. Only the persistent buffers are FP32.
        const double corrected = (M > 1)
            ? variance * ((double)M / (double)(M - 1))
            : variance;
        const double old_mean = (double)running_mean[c];
        const double old_var = (double)running_var[c];
        running_mean[c] = (float)((1.0 - momentum) * old_mean + momentum * mu);
        running_var[c] = (float)((1.0 - momentum) * old_var + momentum * corrected);
    }
}

// The critical difference from the existing kernel: neither mean64 nor inv64
// is rounded to float BEFORE subtracting and normalizing each input element.
__global__ void bn_apply_precise_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const double* __restrict__ mean64,
    const double* __restrict__ inv64,
    float* __restrict__ x_hat,
    float* __restrict__ y,
    int N, int C, int H, int W
) {
    const int64_t idx = (int64_t)blockIdx.x * BN_THREADS + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (idx >= total) return;

    const int64_t HW = (int64_t)H * W;
    const int c = (int)((idx / HW) % C);
    const double z = ((double)x[idx] - mean64[c]) * inv64[c];

    // Match the FP64 oracle to within final FP32 representation limits.
    // Backward still sees exactly the stored float32 x_hat value.
    x_hat[idx] = (float)z;
    y[idx] = (float)((double)gamma[c] * z + (double)beta[c]);
}

// ctypes ABI: 12 GPU pointers, 4 int dimensions, 2 double scalars, 1 stream.
// Extra GPU pointers mean64/inv64 are scratch owned by Python/CuPy.
MT_EXPORT int mt_batchnorm_train_precise_f32(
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
    double* mean64,
    double* inv64,
    int N, int C, int H, int W,
    double eps, double momentum,
    void* stream
) {
    if (!x || !gamma || !beta || !running_mean || !running_var ||
        !y || !x_hat || !batch_mean || !batch_var || !inv_std ||
        !mean64 || !inv64 || N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        !(eps > 0.0 && eps < DBL_MAX) ||
        !(momentum >= 0.0 && momentum <= 1.0)) {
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
    bn_stats_precise_kernel<<<(unsigned int)C, BN_THREADS, 0, cuda_stream>>>(
        x, batch_mean, batch_var, inv_std, running_mean, running_var,
        mean64, inv64, N, C, H, W, eps, momentum
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    const unsigned int blocks = (unsigned int)((total + BN_THREADS - 1) / BN_THREADS);
    bn_apply_precise_kernel<<<blocks, BN_THREADS, 0, cuda_stream>>>(
        x, gamma, beta, mean64, inv64, x_hat, y, N, C, H, W
    );
    return (int)cudaGetLastError();
}
