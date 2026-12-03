# MyTorch CUDA 课件任务一：五种矩阵乘法实现（按 PPT 定义）

## 0. 依据与边界（务必先读）

对应上传课程课件《深度学习框架-19 CUDA 编程（上）》：

- **第 70 页**：先验证 8×8，最大绝对误差 `<1e-5`；分别实现基础版、分块版、共享内存版，并与 NumPy/CuPy 比较。
- **第 71 页**：基础版＝**每线程一个输出，直接读全局内存**；分块版＝**输出矩阵切成 16×16 子块，每个 CUDA Block 负责一个子块**；共享内存版＝**将子块搬到 `__shared__`，块内线程重复使用**。
- **第 72～73 页**：**五组结果**（NumPy、CuPy、CUDA 基础、CUDA 分块、CUDA 共享内存），报告平均时间、加速比、最大绝对误差、相对误差、规模；固定种子，三次测量，计算与数据传输分别记录。
- **第 74 页**：1024/2048/4096 三档规模；TILE 从 16 改为 32；使用 Nsight Compute 观测内存带宽利用率、指令发射效率（**需要在用户 GPU 上实际测量，本项目不会捏造指标**）。
- 《深度学习框架-19 CUDA 编程（下）》第 27～28 页给出 nonshared/shared 的教学示例，支持“未使用共享内存”与“共享内存版”的区分。

**关键说明：课件的分块版是输出分块，不是寄存器分块。** PPT 没有要求一线程计算多个输出，更没有要求在第二版采用寄存器 Tile。为便于实验控制，基础版采用二维 8×8 Block，分块版采用二维 16×16 Block，两者的 `row/col` 公式与全局内存 K 循环完全一样。因此两版比较的是 **Block/输出块尺寸变化**，而不是两个有根本不同数据复用算法的 GEMM。**不能**将它们的耗时差归因于共享内存或寄存器复用。

分块版与共享内存版都以 16×16 Block 为默认，在这个基础上再比较共享内存协作加载、同步与 K 分片计算的整套效果。

## 1. 文件

- `matmul_bench_kernels.cu`：3 个默认的自写 CUDA Kernel + 导出 DLL 启动接口；另有选用的 Tiled32、Shared32 接口。
- `benchmark_matmul.py`：五种方法共用一份输入、计时并检验误差，导出 CSV 和可选曲线。
- `README_matmul_benchmark.md`：本说明。

不修改你已经通过四组 PASS 的 `matmul_shared.cu`。

## 2. 在 Windows VS Code 的**已配置**终端使用

将上述文件放在 `D:\zs\testmytorch\mytorch\cuda`。你之前配置的终端已经初始化 MSVC 14.39，不需要额外运行 `.bat`。

```bat
cd /d D:\zs\testmytorch\mytorch\cuda
nvcc -O2 -std=c++14 -shared matmul_bench_kernels.cu -o matmul_bench.dll
python benchmark_matmul.py --quick
```

需要时安装：`python -m pip install numpy cupy-cuda12x`，画图另需 `matplotlib`。

DLL 本身**不调用 CuPy 矩阵乘法**：它只接收 Python/CuPy 已经分配的 GPU 指针，启动你自己写的三种 CUDA Kernel。只有独立的 CuPy 对照组调用 `cp.matmul`。要求输入 `float32`、按行连续，接口 M,K,N 为正数。

## 3. 实验命令

```bat
:: 课件要求的 8×8 正确性起步（必须 max_abs_error < 1e-5）
python benchmark_matmul.py --sizes 8

:: 额外验证 24×32 和非 TILE 整除边界
python benchmark_matmul.py --sizes 24x32x20 17x19x19

:: 课件正式规模，1024/2048/4096；每组预热 2 次，正式测量 3 次
python benchmark_matmul.py --full --repeat 3 --plot

:: 课件第 74 页扩展：输出分块与共享内存各比较 16 和 32
:: 默认五种实现 + 可选 Tiled32/Shared32；基础版保持 8×8 不变
python benchmark_matmul.py --sizes 256 512 1024 --compare-tile32 --plot

:: 具体尺寸、自选种子和 CSV 文件名
python benchmark_matmul.py --sizes 24x32x20 --seed 2026 --csv my_result.csv
```

`--full` 的 CPU NumPy 和未优化 CUDA 可能较慢；先跑 `--quick`。不要把实测结果编造成固定数值。

## 4. 计时与检查标准

- 相同随机种子、相同 `float32` 连续内存输入，NumPy CPU 参考结果。
- NumPy 计时使用 CPU `perf_counter`；CuPy 与自写 CUDA 计算使用 **同一 CUDA Stream 上的 Events**。它们分别表示 CPU/GPU 计算时间，不是完全相同的硬件测量机制。
- `cudaMemcpy` 的 H2D、D2H 拆出来计量（目前使用普通 CPU 计时、加 Stream 同步，包含调用开销）。不与 CUDA Kernel 计算耗时相加充当“Kernel 加速比”。
- GPU 核函数不在计时中重复 `cudaMalloc`、CPU/GPU 复制；共用相同设备数据，重复次数默认 3。
- 输出：均值、中位数、最小值、最大值、相对 NumPy 与 CuPy 的加速比，最大绝对误差、最大相对误差、PASS/FAIL、M/K/N、Block 规模、共享内存/Block。
- 正确性检查：普通规模使用 `np.allclose(atol=1e-5, rtol=1e-4)` 并展示绝对/相对误差；**8×8 还额外强制 `max_abs_error < 1e-5`**。实际浮点误差可能因库使用的累加顺序及硬件而变化。
- 不能因为一个配置比较快就推断其 DRAM 实际流量更小；硬件 Cache、访存合并、调度等都需要观测。

## 5. 输出与课件报告

默认生成：

- `benchmark_matmul_results.csv`
- 使用 `--plot` 时另生成 `benchmark_matmul_results_times.png`

报告应呈现：

1. 五种实现、相同规模的耗时、加速比、误差。
2. 1024/2048/4096 的趋势图、三次重复测量的稳定值。
3. H2D、计算、D2H 单独统计。
4. TILE 16→32 的额外对照（此时可选 7 行，默认实验始终 5 行）。
5. **Nsight Compute 实测**的带宽利用率、指令发射效率及截图；本代码仅做计时和正确性，**没有自动采集 Nsight 指标**。需在实际电脑上运行 Nsight Compute，不能用这里的 CSV 假装已测到访存量。
6. 明确承认：基础版与课件输出分块版的差异主要为 Block 尺寸；共享内存版才显式复用输入数据。CuPy 可能比手写 Kernel 快，这是正常结论。

## 6. 常见问题

- `ModuleNotFoundError: cupy`：`python -m pip install cupy-cuda12x`，注意 VS Code 使用相同 Python 环境。
- 找不到 DLL：先在目录中执行 `nvcc -O2 -std=c++14 -shared matmul_bench_kernels.cu -o matmul_bench.dll`。
- `nvcc` 报 MSVC 版本错误：检查是否在之前配置了 MSVC 14.39 的 VS Code 终端，不要切换到 14.50。
- `--plot` 缺模块：`python -m pip install matplotlib`。
- 当前生成环境没有 NVIDIA GPU、nvcc 和 CuPy：能验证 Python 语法、接口一致性、CPU 上的索引数学，却**不能替代在你的 RTX 4060 上验证 DLL 编译和 GPU 实测**。
