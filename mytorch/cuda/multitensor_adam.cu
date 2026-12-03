// MyTorch Multi-Tensor Fused Adam (FP32, coupled L2 decay), CUDA C++.
// Matches MyTorch optim.Adam's *specific* bias correction:
//   step_size = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
//   p -= step_size * m / (sqrt(v) + eps)
// Note: eps is NOT rescaled by sqrt(bias_correction2).
// Many tensors are updated by ONE CUDA kernel launch (one CTA per 256-element tile).
// No gradient mutation; w,m,v are updated in-place. Use the same CuPy stream.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <limits.h>

#ifdef _WIN32
#  define MT_EXPORT extern "C" __declspec(dllexport)
#else
#  define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct alignas(8) AdamDesc {
    uint64_t p;          // float32 parameter pointer
    uint64_t g;          // float32 or float64 gradient pointer
    uint64_t m;          // float32 first moment pointer  (MyTorch state['v'])
    uint64_t v;          // float32 second moment pointer (MyTorch state['sum'])
    int64_t  count;      // number of float32 elements
    int64_t  first_tile; // prefix sum of ceil(count / 256)
    float step_size;     // lr * sqrt(1-beta2^step) / (1-beta1^step)
    float beta1;
    float beta2;
    float eps;
    float weight_decay;  // coupled L2, evaluated using OLD parameter
    int32_t grad_bits;  // 32 or 64; moment and weight arrays remain FP32
};
static_assert(sizeof(AdamDesc) == 72, "AdamDesc ABI mismatch");
static_assert(offsetof(AdamDesc, step_size) == 48, "AdamDesc ABI offset mismatch");

constexpr int kBlockSize = 256;

__global__ void mt_multitensor_adam_kernel(const AdamDesc* __restrict__ desc,
                                           int tensor_count) {
    const int64_t tile = static_cast<int64_t>(blockIdx.x);
    int lo = 0, hi = tensor_count;
    // Find tensor owning the current tile. All threads in a CTA agree.
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (desc[mid].first_tile <= tile) lo = mid;
        else hi = mid;
    }
    const AdamDesc d = desc[lo];
    const int64_t i = (tile - d.first_tile) * kBlockSize + threadIdx.x;
    if (i >= d.count) return;

    float* p = reinterpret_cast<float*>(static_cast<uintptr_t>(d.p));
    float* m = reinterpret_cast<float*>(static_cast<uintptr_t>(d.m));
    float* v = reinterpret_cast<float*>(static_cast<uintptr_t>(d.v));

    const float old_p = p[i];
    float mi, vi;
    if (d.grad_bits == 64) {
        // The legacy MyTorch gradients may be float64, although its optimizer
        // moment buffers are float32. Compute the grad-dependent contribution
        // in double, then round to float on assignment into the moments.
        const double* g = reinterpret_cast<const double*>(static_cast<uintptr_t>(d.g));
        const double grad = g[i] + static_cast<double>(d.weight_decay) * old_p;
        const float base_m = d.beta1 * m[i];
        const float base_v = d.beta2 * v[i];
        mi = static_cast<float>(static_cast<double>(base_m) +
                                (1.0 - static_cast<double>(d.beta1)) * grad);
        vi = static_cast<float>(static_cast<double>(base_v) +
                                (1.0 - static_cast<double>(d.beta2)) * (grad * grad));
    } else {
        const float* g = reinterpret_cast<const float*>(static_cast<uintptr_t>(d.g));
        // Coupled weight decay: g_eff = g + wd * old_p, raw grad remains untouched.
        const float grad = g[i] + d.weight_decay * old_p;
        mi = d.beta1 * m[i] + (1.0f - d.beta1) * grad;
        vi = d.beta2 * v[i] + (1.0f - d.beta2) * (grad * grad);
    }
    m[i] = mi;
    v[i] = vi;
    p[i] = old_p - d.step_size * (mi / (sqrtf(vi) + d.eps));
}

// Returns CUDA runtime error code. Asynchronous, uses caller's stream.
MT_EXPORT int mt_multitensor_adam_launch(const void* descriptors,
                                         int tensor_count,
                                         int64_t total_tiles,
                                         void* stream_ptr) {
    if (!descriptors || tensor_count < 1 || total_tiles < 1 || total_tiles > INT_MAX)
        return static_cast<int>(cudaErrorInvalidValue);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    mt_multitensor_adam_kernel<<<static_cast<unsigned int>(total_tiles),
                                 kBlockSize, 0, stream>>>(
        reinterpret_cast<const AdamDesc*>(descriptors), tensor_count);
    return static_cast<int>(cudaPeekAtLastError());
}
MT_EXPORT int mt_multitensor_adam_descriptor_bytes() { return sizeof(AdamDesc); }
MT_EXPORT int mt_multitensor_adam_tile_size() { return kBlockSize; }
