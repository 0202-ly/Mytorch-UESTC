// MyTorch CUDA lesson: shared-memory tiled matrix multiplication.
// Windows build: nvcc -O2 matmul_shared.cu -o matmul_shared.exe
// Run: matmul_shared.exe
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

#define TILE 16

#define CUDA_CHECK(call) do {                                         \
    cudaError_t e = (call);                                          \
    if (e != cudaSuccess) {                                          \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",              \
                     __FILE__, __LINE__, cudaGetErrorString(e));    \
        return 1;                                                    \
    }                                                               \
} while (0)

// A is M x K, B is K x N, C is M x N. All are float32 row-major.
__global__ void matmul_shared(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;  // Accumulator for this thread's C[row, col]

    // The same shared-memory arrays are reused for each K tile.
    for (int p = 0; p < (K + TILE - 1) / TILE; ++p) {
        int a_col = p * TILE + tx;
        int b_row = p * TILE + ty;

        // All threads participate, including those outside C's boundaries.
        // Out-of-range elements are zero-padded (K may not be a multiple of TILE).
        As[ty][tx] = (row < M && a_col < K)
                   ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N)
                   ? B[b_row * N + col] : 0.0f;

        __syncthreads();  // All shared-memory loads must finish.

        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();  // Nobody may overwrite a tile still in use.
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

int run_test(int M, int K, int N) {
    size_t sizeA = size_t(M) * K * sizeof(float);
    size_t sizeB = size_t(K) * N * sizeof(float);
    size_t sizeC = size_t(M) * N * sizeof(float);
    std::vector<float> hA(size_t(M) * K), hB(size_t(K) * N), hC(size_t(M) * N);
    for (int i = 0; i < M * K; ++i) hA[i] = float((i % 13) - 6) / 16.0f;
    for (int i = 0; i < K * N; ++i) hB[i] = float((i % 11) - 5) / 16.0f;

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&dA, sizeA));
    CUDA_CHECK(cudaMalloc((void**)&dB, sizeB));
    CUDA_CHECK(cudaMalloc((void**)&dC, sizeC));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeB, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);  // 16 x 16 threads per block
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_shared<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeC, cudaMemcpyDeviceToHost));

    double max_error = 0.0;
    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            float expected = 0.0f;
            for (int k = 0; k < K; ++k) {
                expected += hA[row * K + k] * hB[k * N + col];
            }
            double error = std::fabs(double(hC[row * N + col]) - double(expected));
            if (error > max_error) max_error = error;
        }
    }

    bool pass = max_error < 1e-5;
    std::printf("A: %dx%d, B: %dx%d, C: %dx%d | C[0,0]=%.8f | max error=%.9g | %s\n",
                M, K, K, N, M, N, hC[0], max_error, pass ? "PASS" : "FAIL");
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return pass ? 0 : 2;
}

int main() {
    if (run_test(8, 8, 8) != 0) return 1;   // Original class assignment
    if (run_test(17, 8, 19) != 0) return 1; // Multiple blocks, partial rows/cols
    if (run_test(17, 19, 19) != 0) return 1;// Multiple K tiles; zero-padding
    if (run_test(32, 32, 32) != 0) return 1;// Exactly two full K tiles
    return 0;
}
