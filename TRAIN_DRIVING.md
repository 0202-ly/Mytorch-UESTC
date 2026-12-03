# MyTorch 驾驶训练

使用已有的 **ResNet18 单输出回归模型**，不是原 Paddle 仓库的 NVIDIA CNN。
数据来自 `data/driving_log.csv`，默认输入 `[N,3,66,200]`，输出和标签 `[N,1]`。
训练使用 MyTorch 的前向、反向、MSE 和 Adam，不调用 Paddle/PyTorch。

## 运行

在项目根目录及已配置的 donkey-env 环境运行。PowerShell 可以直接用：

```powershell
E:/anaconda/envs/donkey-env/python.exe train_driving.py --check-data-only

# 完整训练：默认 CuPy 算子与 GEMM，Adam lr=1e-4，batch=8，20 epochs
E:/anaconda/envs/donkey-env/python.exe train_driving.py --epochs 20 --output output/driving/resnet18_run1

# 可选：使用已有自写 CUDA 算子，GEMM 仍选 CuPy
E:/anaconda/envs/donkey-env/python.exe train_driving.py --backend cuda --gemm-backend cupy --output output/driving/resnet18_cuda_run1

# 冒烟检查：明确限制步数，不算完整 epoch，使用独立目录
E:/anaconda/envs/donkey-env/python.exe train_driving.py --epochs 1 --batch-size 2 --max-train-steps 2 --max-val-steps 2 --output output/driving/smoke

# 小数据拟合诊断：训练集只用前 16 条、关闭增强；验证集保持原划分
E:/anaconda/envs/donkey-env/python.exe train_driving.py --overfit-samples 16 --epochs 30 --output output/driving/overfit16

# 从最后一个完整保存的 epoch 恢复；epochs 是累计目标，不是新增轮数
E:/anaconda/envs/donkey-env/python.exe train_driving.py --resume output/driving/resnet18_run1/last.npz --epochs 30
```

CUDA 内核首次编译需要可用的 CUDA/CuPy 环境。`--device cpu` 可运行 NumPy 路径，但 ResNet18 CPU 训练较慢。
显存不足时减小 `--batch-size`。输入尺寸可用 `--height/--width` 配置，推理必须一致。
数据检查不初始化 GPU，只校验路径并解码首个验证批次。

## 划分、增强和训练口径

- 默认 2164 训练、547 验证、20 行间隔。`split.json` 保存实际 CSV 行索引（不含表头，从 0 开始）。
- 训练每轮打乱，按 epoch 设置增强种子；验证只用中间相机，无随机增强、不更新 BN 统计。
- 原始 RGB → 上裁 60/下裁 25 → resize → YUV → `/127.5-1` → CHW。详见 `mytorch/DRIVING_DATASET.md`。
- 可用 `--no-augment` 关闭增强，`--val-fraction`、`--gap` 控制时间划分。
- 全部批次参与统计，包括最后不足一批；指标按样本数加权，不按批次等权平均。
- MSE/MAE 使用未截断的转向预测；转弯定义 `abs(target)>0.05`（可用 `--turn-threshold` 改），无转弯时 turn_mae 为空。
- `zero_mse` 是同一批样本上始终预测 0 的基线。训练标签包含增强修正，不能与验证 MSE 当成同分布指标。
- `train_seconds` 包含数据加载、传输、前后向、优化器更新及指标/梯度检查；CUDA 结束同步。验证单独计时，保存文件和重载验证不包含在内。
- `full_epoch` 明确标记是否遍历当前训练/验证分区；`overfit_run` 标记小样本诊断，不把短程检查当完整数据训练。
- 梯度缺失或非有限、预测/标签形状不匹配会停止训练。参数更新后异常也会在验证时被检查。
- `--patience N` 以验证 MSE 早停，默认 0 关闭。没有预设训练质量或赛道成功保证。

## 输出与恢复

新训练拒绝写入非空目录；默认输出到 `output/driving/<时间戳>`。

| 文件 | 内容 |
|---|---|
| config.json | 训练配置、模型/预处理信息、CSV SHA256 |
| split.json | 训练/验证行索引及隔离设置 |
| history.csv | 每轮误差、转弯误差、样本数、训练/验证耗时及吞吐 |
| best.npz | 最佳验证 MSE 的模型（含 BN buffers）、Adam 状态和配置 |
| last.npz | 最近完成 epoch 的完整状态，用于续训 |
| best_predictions.csv | 最佳模型对应的验证预测、标签、行索引及绝对误差 |

每次更新 best 都会重新加载并对同一验证输入检查预测一致性。NPZ 不使用 pickle，并通过临时文件替换保存。
恢复训练只接受 `last.npz`，自动恢复原训练设置、Adam 一/二阶矩、步数、最佳分数、早停计数及历史；写回原目录。
恢复时 `--epochs`、`--device`、`--log-every` 可调整，其余训练参数采用 checkpoint 内设置，包含短程步数限制。
要从冒烟运行切换成完整训练，应新开输出目录重新开始。CSV 内容变更会拒绝恢复；图片文件应保持不变。
中途终止只保证恢复到上一已保存 epoch，不保存半个 epoch。

## 推理加载

本脚本的 checkpoint 是单个自包含 NPZ，使用这里的 `load_checkpoint`，不要传给 `model.load_state` 的 JSON+NPZ 接口。

```python
import cupy as cp
from mytorch import Tensor, preprocess_driving_image
from model.resnet import ResNet18Original
from train_driving import checkpoint_metadata, load_checkpoint, evaluation

path = 'output/driving/resnet18_run1/best.npz'
metadata = checkpoint_metadata(path)
cfg = metadata['config']
model = ResNet18Original(num_classes=1, backend=cfg['backend'],
                         gemm_backend=cfg['gemm_backend']).cuda()
load_checkpoint(path, model)  # 推理无需构造 Adam
image = preprocess_driving_image(rgb_uint8, cfg['height'], cfg['width'])
with evaluation(model):
    steering = float(model(Tensor(cp.asarray(image[None]))).data.item())
```

`rgb_uint8` 指模拟器原始 RGB 图像。这里仅输出转向；Socket.IO 接入和油门控制不在训练脚本中。

测试：`python -m unittest tests.test_driving_dataset tests.test_train_driving -v`。
