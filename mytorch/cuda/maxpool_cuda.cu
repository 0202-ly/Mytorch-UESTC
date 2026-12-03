#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <math_constants.h>
#ifdef _WIN32
#define MT_EXPORT extern "C" __declspec(dllexport)
#else
#define MT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

__global__ void maxpool_nchw_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t* __restrict__ mask,
    int N, int C, int H, int W,
    int KH, int KW,
    int SH, int SW,
    int PH, int PW,
    int OH, int OW
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * OH * OW;
    if (idx >= total) return;

    // Flattened NCHW output index -> (n,c,oh,ow).
    const int ow = (int)(idx % OW);
    const int oh = (int)((idx / OW) % OH);
    const int c  = (int)((idx / ((int64_t)OH * OW)) % C);
    const int n  = (int)(idx / ((int64_t)C * OH * OW));

    float best = -CUDART_INF_F;
    int64_t best_k = 0;
    for (int kh = 0; kh < KH; ++kh) {
        const int64_t ih = (int64_t)oh * SH - PH + kh;
        for (int kw = 0; kw < KW; ++kw) {
            const int64_t iw = (int64_t)ow * SW - PW + kw;
            float value = 0.0f; // MyTorch's zero-padding semantics.
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                const int64_t x_idx =
                    (((int64_t)n * C + c) * H + ih) * W + iw;
                value = x[x_idx];
            }
            const int64_t k = (int64_t)kh * KW + kw;
            // k==0 handles all -inf windows; '>' preserves first tie.
            // NaN propagates and the first NaN wins, matching max/argmax.
            if (k == 0 || value > best || isnan(value)){
                best = value;
                best_k = k;
            }
        }
    }

    y[idx] = best;
    // Original MyTorch mask is [N*OH*OW,C], NOT NCHW.
    const int64_t mask_idx =
        (((int64_t)n * OH + oh) * OW + ow) * C + c;
    mask[mask_idx] = best_k;
}


MT_EXPORT int mt_maxpool_nchw_f32(
    const float* x, float* y, int64_t* mask,
    int N, int C, int H, int W,
    int KH, int KW, int SH, int SW, int PH, int PW,
    void* stream
) {
    if (!x || !y || !mask ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        KH <= 0 || KW <= 0 || SH <= 0 || SW <= 0 ||
        PH < 0 || PW < 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t h_padded = (int64_t)H + 2LL * PH;
    const int64_t w_padded = (int64_t)W + 2LL * PW;
    if (h_padded < KH || w_padded < KW) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t oh = (h_padded - KH) / SH + 1;
    const int64_t ow = (w_padded - KW) / SW + 1;
    if (oh <= 0 || ow <= 0 || oh > INT_MAX || ow > INT_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t total = (int64_t)N * C * oh * ow;
    // Check before multiplication for extreme dimensions.
    if (total <= 0 || total > (int64_t)INT_MAX * 256LL) {
        return (int)cudaErrorInvalidValue;
    }
    const int64_t blocks = (total + 255) / 256;
    if (blocks > INT_MAX) return (int)cudaErrorInvalidValue;

    maxpool_nchw_f32_kernel<<<(unsigned int)blocks, 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
            x, y, mask, N, C, H, W, KH, KW,
            SH, SW, PH, PW, (int)oh, (int)ow
        );
    return (int)cudaGetLastError();
}
