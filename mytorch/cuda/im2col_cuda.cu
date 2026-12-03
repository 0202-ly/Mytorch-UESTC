// MyTorch im2col v1: NCHW contiguous float32, symmetric stride/padding, dilation=1.
// Output row-major: (N*OH*OW, C*KH*KW).
// Build on Windows in project root:
//   nvcc -O3 -std=c++14 -shared mytorch\im2col_cuda.cu -o mytorch\im2col_cuda.dll
// No host-device copies, allocation, or device synchronize in this DLL.
#include <cuda_runtime.h>
#include <stdint.h>
#include <climits>

#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

__global__ void im2col_nchw_f32_kernel(
    const float* __restrict__ x, float* __restrict__ col,
    int N, int C, int H, int W, int KH, int KW,
    int stride, int padding, int OH, int OW
) {
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t K = (int64_t)C * KH * KW;
    const int64_t M = (int64_t)N * OH * OW;
    if (index >= M * K) return;

    // Flattened output index -> (n, oh, ow, c, kh, kw)
    const int k = (int)(index % K);
    const int m = (int)(index / K);
    const int kw = k % KW;
    const int kh = (k / KW) % KH;
    const int c  = k / (KH * KW);
    const int ow = m % OW;
    const int oh = (m / OW) % OH;
    const int n  = m / (OH * OW);

    // Position in original, unpadded image.
    const int ih = oh * stride - padding + kh;
    const int iw = ow * stride - padding + kw;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        const int64_t x_index = ((int64_t)n * C + c) * H * W
                              + (int64_t)ih * W + iw;
        col[index] = x[x_index];
    } else {
        col[index] = 0.0f;  // Implicit zero-padding.
    }
}

// int return: cudaError_t, 0 means kernel launch accepted.
// x and col must be pre-allocated device buffers, contiguous float32.
// stream is the CuPy current stream pointer (or 0 for CUDA null stream).
MT_EXPORT int mt_im2col_nchw_f32(
    const float* x, float* col, int N, int C, int H, int W,
    int KH, int KW, int stride, int padding, void* stream
) {
    if (!x || !col || N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        KH <= 0 || KW <= 0 || stride <= 0 || padding < 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t OH = ((int64_t)H + 2 * padding - KH) / stride + 1;
    const int64_t OW = ((int64_t)W + 2 * padding - KW) / stride + 1;
    if ((int64_t)H + 2 * padding < KH ||
        (int64_t)W + 2 * padding < KW || OH <= 0 || OW <= 0 ||
        OH > INT_MAX || OW > INT_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t M = (int64_t)N * OH * OW;
    const int64_t K = (int64_t)C * KH * KW;
    if (M > INT_MAX || K > INT_MAX) return (int)cudaErrorInvalidValue;
    const int64_t total = M * K;
    const int64_t grid_x = (total + 255) / 256;
    if (grid_x > 2147483647LL) return (int)cudaErrorInvalidValue;

    const dim3 block(256);
    const dim3 grid((unsigned int)grid_x);
    im2col_nchw_f32_kernel<<<grid, block, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
            x, col, N, C, H, W, KH, KW, stride, padding, (int)OH, (int)OW);
    return (int)cudaGetLastError();
}
