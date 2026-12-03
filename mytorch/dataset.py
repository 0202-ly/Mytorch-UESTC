# 文件： mytorch/dataset.py
import os
import gzip
import struct
import hashlib
import urllib.request
from urllib.error import URLError
import numpy as np
import csv
import math
import operator
from pathlib import Path

from .tensor import Tensor

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

class Dataset:
    def __getitem__(self, item):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


# ==========================================================
# 辅助函数 (用于 MD5 校验和 .gz 解析)
# (这部分不变)
# ==========================================================

def _check_md5(filepath: str, expected_md5: str) -> bool:
    """计算文件的 MD5 值并进行比较"""
    if not os.path.exists(filepath):
        return False
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    digest = hash_md5.hexdigest()
    if digest == expected_md5:
        return True
    else:
        print(f"MD5 校验失败: {filepath} (预期: {expected_md5}, 得到: {digest})")
        return False


def _parse_idx_images(filepath: str) -> np.ndarray:
    """一个辅助函数，用于解析 'idx3-ubyte.gz' 图像文件。"""
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        buffer = f.read()
        data = np.frombuffer(buffer, dtype=np.uint8)
        data = data.reshape(num_images, rows, cols)
        data = np.expand_dims(data, axis=1).astype(np.float32) / 255.0
        return data


def _parse_idx_labels(filepath: str) -> np.ndarray:
    """一个辅助函数，用于解析 'idx1-ubyte.gz' 标签文件。"""
    with gzip.open(filepath, 'rb') as f:
        magic, num_items = struct.unpack('>II', f.read(8))
        buffer = f.read()
        data = np.frombuffer(buffer, dtype=np.uint8)
        data = data.astype(np.int64)
        return data


# ==========================================================
# 具备下载功能的 MNIST Dataset
# ==========================================================

class MnistDataset(Dataset):
    """
    一个从 'data/MNIST/raw' 文件夹 加载原始 .gz 文件的数据集。
    如果文件不存在且 download=True，将自动从网络下载。
    它继承自您在 dataset.py 中定义的基类。
    """

    # --- 修正：更新 t10k-labels 的 MD5 哈希值 ---
    resources = [
        ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
        ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
        ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
        ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c")
    ]

    # S3 镜像 URL
    base_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"

    def __init__(self, data_root="data", train=True, download=False):
        super().__init__()
        self.data_root = data_root
        self.train = train

        self.raw_folder = os.path.join(self.data_root, 'MNIST', 'raw')
        os.makedirs(self.raw_folder, exist_ok=True)

        if download:
            self._download()

        if not self._check_integrity():
            raise RuntimeError(f"数据集未找到或已损坏。您可以在 {self.raw_folder} 中找到它，"
                               "或者通过设置 download=True 重新下载。")

        # (加载数据的逻辑不变)
        if self.train:
            img_file = os.path.join(self.raw_folder, self.resources[0][0])
            lbl_file = os.path.join(self.raw_folder, self.resources[1][0])
        else:
            img_file = os.path.join(self.raw_folder, self.resources[2][0])
            lbl_file = os.path.join(self.raw_folder, self.resources[3][0])

        self.data = _parse_idx_images(img_file)
        self.labels = _parse_idx_labels(lbl_file)

    def _check_integrity(self) -> bool:
        """检查文件是否存在且MD5正确"""
        resources_to_check = self.resources[:2] if self.train else self.resources[2:]

        all_files_ok = True
        for filename, md5 in resources_to_check:
            filepath = os.path.join(self.raw_folder, filename)
            # 现在将使用更新后的 MD5 列表进行检查
            if not _check_md5(filepath, md5):
                print(f"文件 {filename} 未通过完整性检查。")
                all_files_ok = False
                break

        return all_files_ok

    def _download(self):
        """下载所需文件"""
        if self._check_integrity():
            return

        resources_to_download = self.resources[:2] if self.train else self.resources[2:]

        for filename, md5 in resources_to_download:
            filepath = os.path.join(self.raw_folder, filename)
            url = self.base_url + filename

            # 检查本地文件是否 "损坏" (MD5不匹配)
            if os.path.exists(filepath) and not _check_md5(filepath, md5):
                print(f"文件 {filename} MD5不匹配，正在删除...")
                os.remove(filepath)

            if not os.path.exists(filepath):
                try:
                    urllib.request.urlretrieve(url, filepath)
                except URLError as e:
                    print(f"下载失败: {e}")
                    if os.path.exists(filepath):
                        os.remove(filepath)
                    raise RuntimeError(f"无法下载 {filename}")

            # 最终校验
            if not _check_md5(filepath, md5):
                raise RuntimeError(f"下载的文件 {filename} MD5 校验失败。")

    def __getitem__(self, item):
        img = self.data[item]
        label = self.labels[item]
        return img, label

    def __len__(self):
        return self.data.shape[0]


# Udacity behavioral-cloning dataset
def _opencv():
    if cv2 is None:
        raise ModuleNotFoundError("DrivingLogDataset requires opencv-python")
    return cv2


def preprocess_driving_image(image, height=66, width=200):
    """RGB uint8 HWC -> cropped/resized YUV float32 CHW in [-1, 1].

    Use this same function for simulator inference. Input must be the original
    camera image, not an already cropped, normalized or BGR image.
    """
    cv = _opencv()
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError("Expected an RGB uint8 image with shape (H, W, 3)")
    if image.shape[0] <= 85 or image.shape[1] == 0:
        raise ValueError("Image must be taller than 85 pixels before cropping")
    height, width = operator.index(height), operator.index(width)
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    image = cv.resize(image[60:-25], (width, height), interpolation=cv.INTER_AREA)
    image = cv.cvtColor(image, cv.COLOR_RGB2YUV)
    image = image.astype(np.float32) / np.float32(127.5) - np.float32(1)
    return np.ascontiguousarray(image.transpose(2, 0, 1))


class DrivingLogDataset(Dataset):
    """Read center/left/right/steering from driving_log.csv.

    mode='train' enables augmentation with probability 0.6; mode='val' always
    uses the center image without augmentation. Setting augment=False disables
    training augmentation as well. `indices` are zero-based CSV data-row indices
    (header excluded). Without indices this reads ALL rows, without splitting.

    Each item is (CPU Tensor[3,H,W], CPU Tensor[1]), both float32 and without
    gradients. Use MyTorch Dataloader to obtain [N,3,H,W] and [N,1].
    """
    def __init__(self, data_root="data", mode="train", indices=None,
                 csv_name="driving_log.csv", height=66, width=200,
                 augment=True, augment_probability=0.6, seed=2026,
                 check_files=True):
        if mode not in ("train", "val"):
            raise ValueError("mode must be 'train' or 'val'")
        if not 0 <= augment_probability <= 1:
            raise ValueError("augment_probability must be in [0, 1]")
        self.height, self.width = operator.index(height), operator.index(width)
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        self.data_root = Path(data_root).absolute()
        self.csv_path = self.data_root / csv_name
        self.mode = mode
        self.augment = bool(augment) and mode == "train"
        self.augment_probability = float(augment_probability)
        self.seed = operator.index(seed)
        self.set_epoch(0)
        records = self._read_csv()
        if indices is None:
            indices = range(len(records))
        self.indices = tuple(operator.index(i) for i in indices)
        if not self.indices:
            raise ValueError("Dataset selection is empty")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("Duplicate CSV row indices are not allowed")
        if min(self.indices) < 0 or max(self.indices) >= len(records):
            raise IndexError("CSV row index out of range")
        self.records = tuple(records[i] for i in self.indices)
        if check_files:
            cameras = ("center", "left", "right") if self.augment else ("center",)
            for index, row in zip(self.indices, self.records):
                for camera in cameras:
                    if not row[camera].is_file():
                        raise FileNotFoundError(
                            f"CSV row {index + 2}, {camera}: {row[camera]}")

    def _image_path(self, value):
        value = value.strip().replace("\\", "/")
        if not value:
            raise ValueError("Empty camera image path")
        path = Path(value)
        if not path.is_absolute():
            path = self.data_root / path
        if path.is_file():
            return path
        # Simulator logs may contain paths from the recording machine.
        # Remap only paths containing an IMG component; don't silently replace
        # unrelated missing relative paths with similarly named files.
        if "img" in [part.lower() for part in value.split("/")[:-1]]:
            relocated = self.data_root / "IMG" / value.rsplit("/", 1)[-1]
            if relocated.is_file():
                return relocated
        return path

    def _read_csv(self):
        records = []
        with self.csv_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, skipinitialspace=True)
            if reader.fieldnames is None:
                raise ValueError("CSV is empty")
            reader.fieldnames = [name.strip() for name in reader.fieldnames]
            required = {"center", "left", "right", "steering"}
            if not required.issubset(reader.fieldnames):
                raise ValueError("CSV requires center, left, right, steering columns")
            for row in reader:
                try:
                    steering = float(row["steering"])
                    if not math.isfinite(steering) or abs(steering) > np.finfo(np.float32).max:
                        raise ValueError("steering must be finite float32")
                    record = {camera: self._image_path(row[camera])
                              for camera in ("center", "left", "right")}
                    record["steering"] = steering
                    records.append(record)
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Invalid CSV line {reader.line_num}: {exc}") from exc
        if not records:
            raise ValueError("CSV has no data rows")
        return records

    def set_epoch(self, epoch):
        """Reset the local augmentation RNG reproducibly at each training epoch.

        Dataloader shuffling uses NumPy's separate global RNG; seed that separately.
        """
        epoch = operator.index(epoch)
        if epoch < 0 or self.seed < 0:
            raise ValueError("seed and epoch must be nonnegative")
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))

    @staticmethod
    def _read_rgb(path):
        cv = _opencv()
        # imdecode supports Windows paths containing non-ASCII characters.
        image = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        return cv.cvtColor(image, cv.COLOR_BGR2RGB)

    def _augment(self, row):
        cv = _opencv()
        camera = ("left", "right", "center")[int(self.rng.integers(3))]
        steering = row["steering"] + {"left": 0.2, "right": -0.2, "center": 0.0}[camera]
        image = self._read_rgb(row[camera])
        if self.rng.random() < 0.5:
            image = cv.flip(image, 1)
            steering = -steering
        dx, dy = self.rng.uniform(-50, 50), self.rng.uniform(-5, 5)
        steering += dx * 0.002
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        image = cv.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
        hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)
        # Clip before uint8 conversion to prevent bright pixels wrapping to black.
        hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32)
                               * self.rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        return cv.cvtColor(hsv, cv.COLOR_HSV2RGB), steering

    def __getitem__(self, index):
        row = self.records[index]
        if self.augment and self.rng.random() < self.augment_probability:
            image, steering = self._augment(row)
        else:
            image, steering = self._read_rgb(row["center"]), row["steering"]
        image = preprocess_driving_image(image, self.height, self.width)
        return (Tensor(image, requires_grad=False),
                Tensor(np.array([steering], dtype=np.float32), requires_grad=False))

    def __len__(self):
        return len(self.records)


def split_driving_log(data_root="data", val_fraction=0.2, gap=20, **kwargs):
    """Split in CSV order: earlier rows train, final rows validate.

    `gap` rows immediately BEFORE the validation boundary are excluded from
    training. All three views of a row stay in the same partition. CSV must be
    chronological; for multiple sessions choose explicit indices instead.
    kwargs configure DrivingLogDataset (except mode and indices).
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    gap = operator.index(gap)
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    full = DrivingLogDataset(data_root, mode="val", **kwargs)
    cut = len(full) - math.ceil(len(full) * val_fraction)
    if cut - gap <= 0:
        raise ValueError("Not enough rows for the requested validation fraction and gap")
    train = DrivingLogDataset(data_root, mode="train", indices=range(cut-gap), **kwargs)
    val = DrivingLogDataset(data_root, mode="val", indices=range(cut, len(full)), **kwargs)
    return train, val
