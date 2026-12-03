# Behavioral cloning 数据集

`mytorch/dataset.py` 中的 `DrivingLogDataset(Dataset)` 适配 `car-behavioral-cloning-paddle` 的 Udacity 数据格式。
原 `AutoDriveDataset` 和读取旧 `train.txt/val.txt` 的辅助代码已删除；MNIST 和通用 Dataset 保留。

```text
data/
  driving_log.csv  # 必须有 center,left,right,steering 表头
  IMG/
    center_....jpg
    left_....jpg
    right_....jpg
```

CSV 中路径前后空白、UTF-8 BOM 和 Windows 路径分隔符均支持。录制机器的旧 IMG 路径可按文件名映射到当前 `data/IMG`。其它列忽略，不使用文件名推断标签。初始化校验表头、有限数值标签及需要的图片路径；图片在取样时解码。

## 使用

```python
import numpy as np
from mytorch import Dataloader, split_driving_log

np.random.seed(2026)  # Dataloader 的打乱种子
train_ds, val_ds = split_driving_log(
    r"D:\zs\testmytorch\data", val_fraction=0.2, gap=20, seed=2026,
)
train_loader = Dataloader(train_ds, batch_size=8, shuffle=True)
val_loader = Dataloader(val_ds, batch_size=8, shuffle=False)

for epoch in range(10):
    train_ds.set_epoch(epoch)  # 每轮变化、可复现的训练增强
    for images, steering in train_loader:
        # images: CPU float32 [N,3,66,200]; steering: CPU float32 [N,1]
        images, steering = images.cuda(), steering.cuda()
        # 接入 model / MSELoss / optimizer
```

这段示例展示数据接口，不是完整训练程序。推荐先使用同步 `Dataloader`。
现有 AsyncDataLoader 多线程共享同一迭代器，尚未在本次适配中验证；不能据此认定多线程样本覆盖正确。

`split_driving_log` 保持 CSV 顺序：最后 ceil(N*0.2) 行验证，边界前 20 行剔除，剩余训练。
本地 2731 行默认得到 **2164 训练 / 547 验证 / 20 隔离**。同一行的三路摄像头不会跨分区。
CSV 需按时间顺序排列；多次录制应按录制会话另行指定 `indices`，并检查两组的转弯覆盖。

直接构造 `DrivingLogDataset(root, mode='train'或'val', indices=...)` 也可以。
**mode 只控制增强，不自动切分**；不传 indices 会读取全部记录。不要分别构造两个全量数据集当训练/验证集。

## 图像与标签约定

- 原始 RGB uint8 HWC，裁掉顶部 60、底部 25 像素，缩放到宽 200、高 66。
- RGB 转 YUV，`float32 / 127.5 - 1`，转连续 CHW 内存；不再额外 `/255`。
- 默认训练 60% 概率增强：随机左/右/中相机（转向 +0.2/-0.2/0），50% 水平翻转并反转转向，横移 [-50,50] 像素并加 `dx*0.002`、纵移 [-5,5] 像素，亮度倍率 [0.8,1.2]。
- 亮度增强在转回 uint8 前截断到 [0,255]，避免溢出。校正后的转向不强制裁到 [-1,1]。
- 验证始终只用中间摄像头，无随机增强。`augment=False` 可以关闭训练增强。
- `height/width` 可配置，但要与模型匹配；严格复现原网络使用默认 66x200。

推理复用 `preprocess_driving_image(rgb_uint8)`，输入原始 RGB 图像，函数输出 `[3,66,200]`；增加 batch 维后交给模型。若图像来自 OpenCV，先 BGR→RGB。

```powershell
E:/anaconda/envs/donkey-env/python.exe -m unittest tests.test_driving_dataset -v
```

参考预处理及增强：[原项目 car/utils.py](https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/car/utils.py)。实现使用 Python 标准库、NumPy、OpenCV 和 MyTorch，不依赖 Paddle 或 PyTorch。
