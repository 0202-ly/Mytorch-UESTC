// MyTorch P3: MaxPool2D backward (input-centric gather, no atomics).
// Existing CUDA MaxPool forward must provide argmax within each KH*KW window,
// with window positions ordered row-major, and mask arranged as
// (N*OH*OW, C), exactly as _ExtremumPoolOp.backward expects.
//
// dy: (N,C,OH,OW) contiguous, mask: (N*OH*OW,C) contiguous (int32/int64),
// dx: (N,C,H,W) contiguous. Zeros are written to positions receiving no grad.
// Accumulation loops over kh,kw in the same order as _col2im_ext.
// Windows on padding may choose a padded location; gradients to padding
// are ignored implicitly because this kernel writes only real input pixels.
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

#if defined(_WIN32)
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

template <typename T, typename Index>
__global__ void maxpool_backward_gather_kernel(
    const T* __restrict__ dy,
    const Index* __restrict__ mask,
    T* __restrict__ dx,
    int N, int C, int H, int W,
    int OH, int OW, int KH, int KW,
    int SH, int SW, int PH, int PW) {
    const int total = N * C * H * W;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= total) return;
    int tmp = tid;
    const int iw = tmp % W; tmp /= W;
    const int ih = tmp % H; tmp /= H;
    const int c = tmp % C;
    const int n = tmp / C;
    const int hp = ih + PH;
    const int wp = iw + PW;
    T acc = static_cast<T>(0);

    // Iterate kernel positions rather than scanning all pooling windows.
    // For each (kh,kw), at most one output window covers this input pixel.
    for (int kh = 0; kh < KH; ++kh) {
        const int dh = hp - kh;
        if (dh < 0 || (dh % SH) != 0) continue;
        const int oh = dh / SH;
        if (oh >= OH) continue;
        for (int kw = 0; kw < KW; ++kw) {
            const int dw = wp - kw;
            if (dw < 0 || (dw % SW) != 0) continue;
            const int ow = dw / SW;
            if (ow >= OW) continue;
            const int mask_idx = ((n * OH + oh) * OW + ow) * C + c;
            if (mask[mask_idx] == static_cast<Index>(kh * KW + kw)) {
                const int dy_idx = ((n * C + c) * OH + oh) * OW + ow;
                acc += dy[dy_idx];
            }
        }
    }
    dx[tid] = acc;
}

template <typename T, typename Index>
static int launch_maxpool_backward(
    const void* dy, const void* mask, void* dx,
    int N, int C, int H, int W,
    int OH, int OW, int KH, int KW,
    int SH, int SW, int PH, int PW,
    void* stream_ptr) {
    if (!dy || !mask || !dx || N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        OH <= 0 || OW <= 0 || KH <= 0 || KW <= 0 || SH <= 0 || SW <= 0 ||
        PH < 0 || PW < 0) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t num = static_cast<int64_t>(N)*C*H*W;
    const int64_t outputs = static_cast<int64_t>(N)*OH*OW*C;
    if (num > INT_MAX || outputs > INT_MAX ||
        (int64_t)KH*KW > INT_MAX) return static_cast<int>(cudaErrorInvalidValue);
    if (H + 2LL*PH < KH || W + 2LL*PW < KW ||
        (H + 2LL*PH - KH)/SH + 1 != OH ||
        (W + 2LL*PW - KW)/SW + 1 != OW) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int threads = 256;
    const int blocks = (static_cast<int>(num) + threads - 1) / threads;
    maxpool_backward_gather_kernel<T, Index><<<
        blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        static_cast<const T*>(dy), static_cast<const Index*>(mask), static_cast<T*>(dx),
        N, C, H, W, OH, OW, KH, KW, SH, SW, PH, PW);
    return static_cast<int>(cudaGetLastError());
}

#define MT_ENTRY(SUFFIX, TYPE, INDEXTYPE)                                    \
MT_EXPORT int mt_maxpool_backward_##SUFFIX(                                 \
    const void* dy, const void* mask, void* dx,                              \
    int N, int C, int H, int W, int OH, int OW,                              \
    int KH, int KW, int SH, int SW, int PH, int PW, void* stream) {          \
    return launch_maxpool_backward<TYPE,INDEXTYPE>(                         \
        dy,mask,dx,N,C,H,W,OH,OW,KH,KW,SH,SW,PH,PW,stream);                 \
}

MT_ENTRY(f32_i32, float, int32_t)
MT_ENTRY(f32_i64, float, int64_t)
MT_ENTRY(f64_i32, double, int32_t)
MT_ENTRY(f64_i64, double, int64_t)
