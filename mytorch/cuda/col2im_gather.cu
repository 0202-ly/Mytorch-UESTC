// MyTorch P1: deterministic col2im for Conv2d input-gradient restoration.
//
// Memory layout (exactly matches mytorch.function._col2im):
//   col: [N*OH*OW, C*KH*KW], C contiguous along inner patch dimensions.
//   dx:  [N, C, H, W], contiguous NCHW.
//   OH = (H + 2*padding - KH) / stride + 1, likewise OW.
//
// One CUDA thread owns ONE output dx element; gathers all contributing
// col elements in (kh,kw) order. No atomicAdd, no scatter races, no extra
// zero-initialization allocation. Supports stride >= 1, padding >= 0,
// and rectangular kernels; dilation is NOT supported by this fast path.
//
// Windows command (run at project root in nvcc developer terminal):
//   nvcc -O3 -std=c++14 -shared mytorch\cuda\col2im_gather.cu -o mytorch\cuda\col2im_gather.dll
//
// Export ABI: (col_ptr, dx_ptr, N, C, H, W, KH, KW, stride, padding, stream_ptr)
// Both kernels are launched on the CuPy CURRENT stream, with no synchronize.

#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int MT_THREADS = 256;

template <typename T>
__global__ void mt_col2im_gather_kernel(
    const T* __restrict__ col,
    T* __restrict__ dx,
    int N, int C, int H, int W,
    int KH, int KW, int stride, int padding,
    int OH, int OW, int64_t total
) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int x = (int)(tid % W);
    const int y = (int)((tid / W) % H);
    const int c = (int)((tid / ((int64_t)W * H)) % C);
    const int n = (int)(tid / ((int64_t)W * H * C));

    T acc = (T)0;
    // Preserve the (kh, kw) summation ordering of the CuPy reference.
    for (int kh = 0; kh < KH; ++kh) {
        const int y0 = y + padding - kh;
        if (y0 < 0 || y0 % stride != 0) continue;
        const int oh = y0 / stride;
        if (oh >= OH) continue;
        for (int kw = 0; kw < KW; ++kw) {
            const int x0 = x + padding - kw;
            if (x0 < 0 || x0 % stride != 0) continue;
            const int ow = x0 / stride;
            if (ow >= OW) continue;
            const int64_t pos =
                (((((int64_t)n * OH + oh) * OW + ow) * C + c) * KH + kh) * KW + kw;
            acc += col[pos];
        }
    }
    dx[tid] = acc;
}

template <typename T>
static int launch_col2im(
    const T* col, T* dx,
    int N, int C, int H, int W,
    int KH, int KW, int stride, int padding,
    void* stream_ptr
) {
    if (!col || !dx ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        KH <= 0 || KW <= 0 || stride <= 0 || padding < 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t oh_num = (int64_t)H + 2LL * padding - KH;
    const int64_t ow_num = (int64_t)W + 2LL * padding - KW;
    if (oh_num < 0 || ow_num < 0) return (int)cudaErrorInvalidValue;
    const int64_t OH64 = oh_num / stride + 1;
    const int64_t OW64 = ow_num / stride + 1;
    if (OH64 <= 0 || OW64 <= 0 || OH64 > INT_MAX || OW64 > INT_MAX)
        return (int)cudaErrorInvalidValue;
    const int64_t total = (int64_t)N * C * H * W;
    const int64_t blocks = (total + MT_THREADS - 1) / MT_THREADS;
    if (total <= 0 || blocks <= 0 || blocks > INT_MAX)
        return (int)cudaErrorInvalidConfiguration;

    mt_col2im_gather_kernel<T><<<(unsigned int)blocks, MT_THREADS, 0,
        reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        col, dx, N, C, H, W, KH, KW, stride, padding,
        (int)OH64, (int)OW64, total
    );
    return (int)cudaGetLastError();
}

MT_EXPORT int mt_col2im_gather_f32(
    const float* col, float* dx,
    int N, int C, int H, int W,
    int KH, int KW, int stride, int padding,
    void* stream_ptr
) {
    return launch_col2im<float>(col, dx, N, C, H, W, KH, KW, stride, padding, stream_ptr);
}

MT_EXPORT int mt_col2im_gather_f64(
    const double* col, double* dx,
    int N, int C, int H, int W,
    int KH, int KW, int stride, int padding,
    void* stream_ptr
) {
    return launch_col2im<double>(col, dx, N, C, H, W, KH, KW, stride, padding, stream_ptr);
}
