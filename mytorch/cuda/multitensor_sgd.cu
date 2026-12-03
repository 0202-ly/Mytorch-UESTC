// MyTorch Multi-Tensor Fused SGD / ZeroGrad (CUDA, stream-ordered).
// CUDA input: FP32 weights, FP32 or FP64 grads, contiguous, non-aliasing.
// One CTA owns one 256-element tile of exactly one tensor.
// Compile (Windows): nvcc -O3 --shared -Xcompiler /MD -o multitensor_sgd.dll multitensor_sgd.cu
// Compile (Linux):   nvcc -O3 --shared -Xcompiler -fPIC -o libmultitensor_sgd.so multitensor_sgd.cu
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct alignas(8) TensorDesc {
    uint64_t param;       // pointer to float32 weights (unused by zero-only op)
    uint64_t grad;        // pointer to float32 or float64 gradient
    int64_t count;        // elements (not bytes)
    int64_t first_tile;   // prefix sum of ceil(count / 256)
    double lr;
    double weight_decay;
    int32_t grad_bits;    // 32 or 64
    int32_t reserved;
};
static_assert(sizeof(TensorDesc) == 56, "TensorDesc host and device ABI mismatch");

constexpr int kThreads = 256;

__global__ void mt_sgd_kernel(const TensorDesc* __restrict__ desc,
                              int num_tensors, int operation,
                              int clear_after_step, int legacy_decay_mutates_grad) {
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    // Block -> tensor mapping. A single warp-uniform binary search per CTA.
    int lo = 0;
    int hi = num_tensors;
    while (lo + 1 < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (desc[mid].first_tile <= tile) lo = mid;
        else hi = mid;
    }
    const TensorDesc d = desc[lo];
    const int64_t i = (tile - d.first_tile) * kThreads + threadIdx.x;
    if (i >= d.count) return;

    if (d.grad_bits == 32) {
        float* g = reinterpret_cast<float*>(static_cast<uintptr_t>(d.grad));
        if (operation == 1) { // zero_grad: no weight reads / updates
            g[i] = 0.0f;
            return;
        }
        float* w = reinterpret_cast<float*>(static_cast<uintptr_t>(d.param));
        const float old_w = w[i];
        float grad = g[i];
        if (d.weight_decay != 0.0) {
            // Current MyTorch SGD: grad.add_(param, alpha=weight_decay).
            const float decay_term = __fmul_rn(old_w, static_cast<float>(d.weight_decay));
            grad = __fadd_rn(grad, decay_term);
            if (legacy_decay_mutates_grad && !clear_after_step) g[i] = grad;
        }
        const float delta = __fmul_rn(grad, -static_cast<float>(d.lr));
        w[i] = __fadd_rn(old_w, delta); // do not implicitly fuse to FMA
        if (clear_after_step) g[i] = 0.0f;
    } else {
        double* g = reinterpret_cast<double*>(static_cast<uintptr_t>(d.grad));
        if (operation == 1) {
            g[i] = 0.0;
            return;
        }
        float* w = reinterpret_cast<float*>(static_cast<uintptr_t>(d.param));
        const float old_w = w[i];
        double grad = g[i];
        if (d.weight_decay != 0.0) {
            // param.data * wd is float32 in current MyTorch, added to float64 grad.
            const float decay_term = __fmul_rn(old_w, static_cast<float>(d.weight_decay));
            grad = __dadd_rn(grad, static_cast<double>(decay_term));
            if (legacy_decay_mutates_grad && !clear_after_step) g[i] = grad;
        }
        const double delta = __dmul_rn(grad, -d.lr);
        const double result = __dadd_rn(static_cast<double>(old_w), delta);
        w[i] = __double2float_rn(result);
        if (clear_after_step) g[i] = 0.0;
    }
}

// Return cudaError_t. Caller owns descriptor device memory; current CUDA stream
// orders its H2D upload, launch, and later reuse. No host synchronization here.
// operation: 0=SGD step, 1=zero_grad; clear_after_step applies to operation 0.
EXPORT int mt_multitensor_sgd_launch(const void* device_descriptors,
                                     int num_tensors, int64_t total_tiles,
                                     int operation, int clear_after_step,
                                     int legacy_decay_mutates_grad,
                                     void* stream_ptr) {
    if (num_tensors <= 0 || total_tiles <= 0 || total_tiles > 2147483647LL ||
        !device_descriptors || (operation != 0 && operation != 1) ||
        (clear_after_step != 0 && clear_after_step != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    mt_sgd_kernel<<<static_cast<unsigned int>(total_tiles), kThreads, 0, stream>>>(
        reinterpret_cast<const TensorDesc*>(device_descriptors), num_tensors,
        operation, clear_after_step, legacy_decay_mutates_grad);
    return static_cast<int>(cudaPeekAtLastError());
}
EXPORT int mt_multitensor_sgd_tile_size() { return kThreads; }
EXPORT int mt_multitensor_sgd_descriptor_bytes() { return static_cast<int>(sizeof(TensorDesc)); }
