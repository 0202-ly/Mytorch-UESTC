// P4-C experimental BN + residual Add + ReLU (FP32 NCHW).
// Training: FP64-per-channel stats + fused BN affine/residual/ReLU apply;
// backward: fused ReLU gate for BN/identity branch, then reuse BN backward V2.
// No production MyTorch files are changed by this package.
// Build Windows: nvcc -O3 -std=c++14 -shared mytorch\cuda\bn_add_relu_p4c.cu -o mytorch\cuda\bn_add_relu_p4c.dll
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


__global__ void bn_add_relu_apply_train(
    const float* __restrict__ x, const float* __restrict__ identity,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    const double* __restrict__ mean64, const double* __restrict__ inv64,
    float* __restrict__ x_hat, float* __restrict__ y,
    int C, int HW, int64_t total) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)((i / HW) % C);
    const double zh = ((double)x[i] - mean64[c]) * inv64[c];
    x_hat[i] = (float)zh;
    // Match reference BN affine output's FP32 rounding before Add.
    const float bn = (float)((double)gamma[c] * zh + (double)beta[c]);
    const float z = bn + identity[i];
    y[i] = (z > 0.f || isnan(z)) ? z : 0.f;
}

__global__ void bn_add_relu_apply_eval(
    const float* __restrict__ x, const float* __restrict__ identity,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    const float* __restrict__ running_mean, const float* __restrict__ running_var,
    float* __restrict__ x_hat, float* __restrict__ y,
    int C, int HW, int64_t total, double eps) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)((i / HW) % C);
    const float inv = 1.f / sqrtf(running_var[c] + (float)eps);
    const float zh = (x[i] - running_mean[c]) * inv;
    x_hat[i] = zh;
    const float bn = gamma[c] * zh + beta[c];
    const float z = bn + identity[i];
    y[i] = (z > 0.f || isnan(z)) ? z : 0.f;
}

__global__ void bn_add_relu_bwd_mask_kernel(
    const float* __restrict__ y,
    const float* __restrict__ dy,
    float* __restrict__ d_bn,
    int64_t total) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        // Multiplication (rather than conditional selection) matches
        // the existing MyTorch ReLU backward semantics for nonfinite dy.
        d_bn[i] = dy[i] * (float)(y[i] > 0.f);
    }
}

static inline bool good_dims(int N, int C, int H, int W) {
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return false;
    int64_t m=(int64_t)N*H*W, total=m*C;
    return m<=INT_MAX && total>0 && (total+255)/256<=INT_MAX;
}
MT_EXPORT int mt_bn_add_relu_p4c_train_f32(
    const float* x, const float* identity, const float* gamma, const float* beta,
    float* running_mean, float* running_var,
    float* y, float* x_hat, float* batch_mean, float* batch_var, float* inv_std,
    double* mean64, double* inv64,
    int N, int C, int H, int W, double eps, double momentum, void* stream) {
    if (!x||!identity||!gamma||!beta||!running_mean||!running_var||
        !y||!x_hat||!batch_mean||!batch_var||!inv_std||!mean64||!inv64||
        !good_dims(N,C,H,W)||!(eps>0.0&&eps<DBL_MAX)||
        !(momentum>=0.0&&momentum<=1.0)) return (int)cudaErrorInvalidValue;
    auto s=reinterpret_cast<cudaStream_t>(stream);
    bn_stats_precise_kernel<<<(unsigned int)C,BN_THREADS,0,s>>>(
        x,batch_mean,batch_var,inv_std,running_mean,running_var,
        mean64,inv64,N,C,H,W,eps,momentum);
    cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess)return (int)e;
    int64_t total=(int64_t)N*C*H*W;
    bn_add_relu_apply_train<<<(unsigned int)((total+255)/256),256,0,s>>>(
        x,identity,gamma,beta,mean64,inv64,x_hat,y,C,H*W,total);
    return (int)cudaGetLastError();
}
MT_EXPORT int mt_bn_add_relu_p4c_eval_f32(
    const float* x, const float* identity, const float* gamma, const float* beta,
    const float* running_mean, const float* running_var,
    float* y, float* x_hat, int N, int C, int H, int W, double eps, void* stream) {
    if(!x||!identity||!gamma||!beta||!running_mean||!running_var||!y||!x_hat||
       !good_dims(N,C,H,W)||!(eps>0.0&&eps<DBL_MAX)) return (int)cudaErrorInvalidValue;
    int64_t total=(int64_t)N*C*H*W;
    auto s=reinterpret_cast<cudaStream_t>(stream);
    bn_add_relu_apply_eval<<<(unsigned int)((total+255)/256),256,0,s>>>(
        x,identity,gamma,beta,running_mean,running_var,x_hat,y,C,H*W,total,eps);
    return (int)cudaGetLastError();
}
MT_EXPORT int mt_bn_add_relu_p4c_bwd_mask_f32(
    const float* y, const float* dy, float* d_bn, int64_t count, void* stream) {
    if(!y||!dy||!d_bn||count<=0||(count+255)/256>INT_MAX)
        return (int)cudaErrorInvalidValue;
    auto s=reinterpret_cast<cudaStream_t>(stream);
    bn_add_relu_bwd_mask_kernel<<<(unsigned int)((count+255)/256),256,0,s>>>(
        y,dy,d_bn,count);
    return (int)cudaGetLastError();
}
