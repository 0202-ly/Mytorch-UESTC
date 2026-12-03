# 驾驶训练的统一监控与 Nsight 分析

`profile_driving.py` 是独立入口，运行既有 `train_driving.py`。阶段和算子装饰只作用于诊断子进程，退出后恢复，不修改框架源码或训练脚本。

## 命令

在项目根目录、donkey-env 环境中运行：

```powershell
# 三份独立实验：普通监控、Systems、Compute（默认 20 step，前 3 step 预热）
python profile_driving.py --mode all --output output/profiling/run1

# 完整训练过程的监控：steps=0 和 val-steps=0 表示不限制
python profile_driving.py --mode monitor --steps 0 --val-steps 0 --epochs 1 --batch-size 8 --output output/profiling/full_monitor

# 时间线与 Python 源码定位
python profile_driving.py --mode systems --steps 20 --output output/profiling/systems1

# 只采预热后第一个 step 的前 8 个核函数，可用正则进一步筛选
python profile_driving.py --mode compute --launch-count 8 --kernel im2col --output output/profiling/im2col1
```

默认 GPU=0、backend=cuda、gemm-backend=cupy、seed=2026。`--gpu` 是物理 GPU 索引，须在未重映射 CUDA_VISIBLE_DEVICES 的环境使用。
可指定 `--nsys <nsys.exe>` 和 `--ncu <ncu.exe>`；自动查找 PATH 或 Windows NVIDIA 安装目录。
只依赖已有 CuPy/NumPy/OpenCV 及 `psutil`、`nvidia-smi` 和本机 Nsight 工具。三个模式都禁用 CuPy CUB 加速器，统一使用 NVRTC reduction，避免本机旧 CuPy + 带空格 CUDA 路径/MSVC 版本的 nvcc 编译问题。
新输出目录必须为空，失败不会覆盖已有实验。`status.json` 分别记录成功/失败；失败日志保留，程序返回非零状态，不把失败报告当成成功数据。

## 12 项字段与口径

| 字段 | 单位、来源 |
|---|---|
| gpu_util_pct | %，nvidia-smi，整个选定 GPU |
| gpu_memory_mib | MiB，设备总已用显存，非本进程独占 |
| gpu_memory_peak_mib | MiB，截至采样时观测到的设备显存峰值；采样会漏掉瞬时峰值 |
| gpu_temperature_c | 摄氏度，nvidia-smi |
| gpu_power_w | W，nvidia-smi；不支持则为空 |
| cpu_util_pct | %，psutil 系统 CPU，非单进程 |
| step_ms | ms，从取 batch 开始至更新、指标检查和日志完成后的同步 |
| forward_ms | ms，model.forward；不包含损失和指标计算 |
| backward_ms | ms，loss.backward |
| optimizer_ms | ms，zero_grad + optimizer.step |
| data_load_ms | ms，同步 DataLoader 取 batch、解码、增强、拼批 |
| samples_per_sec | 当前 batch 样本数 / step 秒数；summary 用总样本/总时长 |

`other_ms` 单独记录 H2D、损失、梯度有限性检查、日志等时间，避免强行把四阶段加成总时间。
`resource_age_ms` 显示最新设备采样相对 step 的时间差；短运行可能只得到少量硬件样本，不能据此判定利用率瓶颈。
每个 epoch 的前 `--warmup` 个 step 仍落盘，但不参与 summary。`--interval` 默认 1 秒，最小 0.2 秒；查询本身开销见 resources.csv 的 query_ms。

**计时模式不同：** monitor 在各阶段边界同步，给出可解释的分阶段墙钟时间，但会改变流水并发；Systems/Compute 不插入阶段同步，其 phase 字段是主机调用时间，step 末同步。Compute 的核函数重放时间不能当训练性能。训练吞吐正式对比应使用同样配置的原 `train_driving.py` 未插桩结果，另测采集开销；此脚本不会声称监控零开销。

## 输出

- 顶层：`request.json`、`status.json`。
- 每个模式：`metrics.csv` + `metrics.jsonl`、`resources.csv`、`summary.json`、`host_events.jsonl`、`sources.json`、`run.log`，以及 training/ 中既有训练日志和 checkpoint。
- Systems：`timeline.nsys-rep`（使用 Nsight Systems GUI 打开完整 CPU/CUDA/NVTX 时间线）、`timeline.sqlite`、`nsys_ranges.csv`、`kernel_sources.csv`、`source_hotspots.csv`。
- Compute：`kernels.ncu-rep`、`ncu_metrics.csv`（完整指标）、`ncu_summary.csv`（带宽、SM 吞吐、调度等选定指标）。不要把 Memory Throughput 与 DRAM Throughput 当同一指标，前者可能包含缓存限制。

## 如何定位代码

Systems 中查找 `step:epoch:step` → `phase:forward/backward/optimizer/data_load` → `src:模块.函数`。
`sources.json` 存实际文件绝对路径、定义起始行及源码 SHA256；查看前确认文件未变化。
`kernel_sources.csv` 用 CUDA correlationId 将核函数关联到唯一 Runtime/Driver 调用，再用同一线程上的最内层 NVTX 区间定位 Python 调用来源，同时保留 step 和核函数时间。
相关 ID 有歧义时跳过，不猜测；`nsys_export_summary.json` 报告已匹配数量。`source_hotspots.csv` 聚合已匹配 kernel 时间，多 stream 重叠时不可直接相加当墙钟占比。
这是 **Python 发射上下文定位**，不是每条 CUDA 指令的 .cu 行号。若需 Nsight Compute 的 CUDA 源码逐行视图，需要另行以 `-lineinfo` 编译相应 DLL；脚本不会擅自覆盖当前 DLL。
时间线上的 GPU 空白也可能是 CPU 处理、同步或采集开销，必须对照 step、phase 与 API 后再判断，脚本不自动把空白归因成代码缺陷。

若 Compute 返回 `ERR_NVGPUCTRPERM`，表示驱动性能计数器权限不足；报告失败并保存日志，需要在 NVIDIA 控制面板启用开发者 GPU 性能计数器权限后重跑。脚本不会自动更改系统安全配置。

参考：[NVIDIA Compute NVTX filtering](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)、[Systems SQLite analysis](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)。

测试：`python -m unittest tests.test_profile_driving -v`。
