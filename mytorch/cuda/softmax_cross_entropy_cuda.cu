// MyTorch fused Softmax + CrossEntropy (mean), FP32 logits, int32/int64 labels.
// Forward: 1 CTA / row (row max + exp sum + NLL) followed by 1 CTA batch mean.
// Backward: 1 CTA / row; fused softmax, one-hot subtract, upstream scale,
//           optionally accumulate directly into FP32/FP64 MyTorch gradient.
// Windows: nvcc -O3 -std=c++14 --shared -Xcompiler /MD -o softmax_cross_entropy_cuda.dll softmax_cross_entropy_cuda.cu
// Linux:   nvcc -O3 -std=c++14 --shared -Xcompiler -fPIC -o libsoftmax_cross_entropy_cuda.so softmax_cross_entropy_cuda.cu
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <math_constants.h>
#if defined(_WIN32)
# define MT_EXPORT extern "C" __declspec(dllexport)
#else
# define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int kThreads = 256;

template<typename Index>
__global__ void mt_ce_forward_rows(const float* __restrict__ logits,
                                    const Index* __restrict__ target,
                                    float* __restrict__ row_losses,
                                    float* __restrict__ row_max,
                                    float* __restrict__ row_inv_sum,
                                    int C) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t start = static_cast<int64_t>(row) * C;
    __shared__ float partial[kThreads];
    __shared__ float vmax;
    __shared__ float sumexp;
    float local_max =-CUDART_INF_F;
    for (int c = tid; c < C; c += kThreads) {
        local_max = fmaxf(local_max, logits[start + c]);
    }
    partial[tid] = local_max;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride >>= 1) {
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) vmax = partial[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int c = tid; c < C; c += kThreads) {
        local_sum += expf(logits[start + c] - vmax);
    }
    partial[tid] = local_sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        sumexp = partial[0];
        row_max[row] = vmax;
        row_inv_sum[row] = 1.0f / sumexp;
        const int64_t label = static_cast<int64_t>(target[row]);
        // Invalid indices never dereference beyond the row. In fast mode
        // signal invalid labels by NaN; Python strict mode raises ValueError.
        if (label < 0 || label >= C) {
            row_losses[row] = NAN;
        } else {
            // Avoid (max + log(sum)) - target cancellation at large offsets.
            row_losses[row] = (vmax - logits[start + label]) + logf(sumexp);
        }
    }
}

__global__ void mt_ce_reduce_mean(const float* __restrict__ row_losses,
                                   float* __restrict__ loss, int N) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ double partial[kThreads];
    double sum = 0.0;
    for (int i = tid; i < N; i += kThreads) sum += static_cast<double>(row_losses[i]);
    partial[tid] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) loss[0] = static_cast<float>(partial[0] / N);
}

template<typename Index, typename Grad, typename Upstream>
__global__ void mt_ce_backward_rows(const float* __restrict__ logits,
                                     const Index* __restrict__ target,
                                     const float* __restrict__ row_max,
                                     const float* __restrict__ row_inv_sum,
                                     const Upstream* __restrict__ upstream,
                                     Grad* __restrict__ grad_logits,
                                     int N, int C, bool accumulate) {
    const int row = static_cast<int>(blockIdx.x);
    const int64_t label = static_cast<int64_t>(target[row]);
    if (label < 0 || label >= C) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t start = static_cast<int64_t>(row) * C;
    const float mx = row_max[row];
    const float inv = row_inv_sum[row];
    const double scale = static_cast<double>(upstream[0]) / static_cast<double>(N);
    for (int c = tid; c < C; c += kThreads) {
        const double p = static_cast<double>(expf(logits[start + c] - mx)) * static_cast<double>(inv);
        const double g = (p - static_cast<double>(c == label)) * scale;
        const int64_t i = start + c;
        if (accumulate) grad_logits[i] = static_cast<Grad>(static_cast<double>(grad_logits[i]) + g);
        else grad_logits[i] = static_cast<Grad>(g);
    }
}

MT_EXPORT int mt_softmax_ce_forward_f32(const void* logits, const void* target,
                                        void* row_losses, void* row_max,
                                        void* row_inv_sum, void* loss,
                                        int N, int C, int target_bits,
                                        void* stream_ptr) {
    if (!logits || !target || !row_losses || !row_max || !row_inv_sum || !loss ||
        N <= 0 || C <= 0 || (target_bits != 32 && target_bits != 64))
        return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (target_bits == 32)
        mt_ce_forward_rows<<<N, kThreads, 0, stream>>>(
            reinterpret_cast<const float*>(logits), reinterpret_cast<const int32_t*>(target),
            reinterpret_cast<float*>(row_losses), reinterpret_cast<float*>(row_max),
            reinterpret_cast<float*>(row_inv_sum), C);
    else
        mt_ce_forward_rows<<<N, kThreads, 0, stream>>>(
            reinterpret_cast<const float*>(logits), reinterpret_cast<const int64_t*>(target),
            reinterpret_cast<float*>(row_losses), reinterpret_cast<float*>(row_max),
            reinterpret_cast<float*>(row_inv_sum), C);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    mt_ce_reduce_mean<<<1, kThreads, 0, stream>>>(
        reinterpret_cast<const float*>(row_losses), reinterpret_cast<float*>(loss), N);
    return static_cast<int>(cudaPeekAtLastError());
}

template<typename Index, typename Grad>
static void dispatch_upstream(const float* logits, const Index* target,
                              const float* row_max, const float* row_inv_sum,
                              const void* upstream, Grad* grad_logits,
                              int N, int C, int upstream_bits, bool accumulate,
                              cudaStream_t stream) {
    if (upstream_bits == 32)
        mt_ce_backward_rows<<<N, kThreads, 0, stream>>>(
            logits, target, row_max, row_inv_sum, reinterpret_cast<const float*>(upstream),
            grad_logits, N, C, accumulate);
    else
        mt_ce_backward_rows<<<N, kThreads, 0, stream>>>(
            logits, target, row_max, row_inv_sum, reinterpret_cast<const double*>(upstream),
            grad_logits, N, C, accumulate);
}

MT_EXPORT int mt_softmax_ce_backward_f32(const void* logits, const void* target,
                                         const void* row_max, const void* row_inv_sum,
                                         const void* upstream, void* grad_logits,
                                         int N, int C, int target_bits,
                                         int upstream_bits, int grad_bits,
                                         int accumulate, void* stream_ptr) {
    if (!logits || !target || !row_max || !row_inv_sum || !upstream || !grad_logits ||
        N <= 0 || C <= 0 || (target_bits != 32 && target_bits != 64) ||
        (upstream_bits != 32 && upstream_bits != 64) ||
        (grad_bits != 32 && grad_bits != 64) || (accumulate != 0 && accumulate != 1))
        return static_cast<int>(cudaErrorInvalidValue);
    const float* x = reinterpret_cast<const float*>(logits);
    const float* mx = reinterpret_cast<const float*>(row_max);
    const float* inv = reinterpret_cast<const float*>(row_inv_sum);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (target_bits == 32) {
        const int32_t* t = reinterpret_cast<const int32_t*>(target);
        if (grad_bits == 32) dispatch_upstream(x, t, mx, inv, upstream,
                             reinterpret_cast<float*>(grad_logits), N, C,
                             upstream_bits, accumulate != 0, stream);
        else dispatch_upstream(x, t, mx, inv, upstream,
                             reinterpret_cast<double*>(grad_logits), N, C,
                             upstream_bits, accumulate != 0, stream);
    } else {
        const int64_t* t = reinterpret_cast<const int64_t*>(target);
        if (grad_bits == 32) dispatch_upstream(x, t, mx, inv, upstream,
                             reinterpret_cast<float*>(grad_logits), N, C,
                             upstream_bits, accumulate != 0, stream);
        else dispatch_upstream(x, t, mx, inv, upstream,
                             reinterpret_cast<double*>(grad_logits), N, C,
                             upstream_bits, accumulate != 0, stream);
    }
    return static_cast<int>(cudaPeekAtLastError());
}
