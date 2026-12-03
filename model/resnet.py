from mytorch.modules import (
    Module,
    Conv2d,
    BatchNorm2d,
    ReLU,
    MaxPool,
    AdaptiveAvgPool2d,
    Linear,
    Flatten,
)


def _validate_backend(backend):
    if backend not in ("cupy", "cuda"):
        raise ValueError(
            f"Unsupported ResNet backend {backend!r}; choose 'cupy' or 'cuda'."
        )
    return backend
# P15_INDEPENDENT_GEMM_BACKEND: GEMM is independent of BN/im2col/pool CUDA routes.
_GEMM_BACKENDS = ("cupy", "cuda", "naive", "tiled16", "shared16", "tiled32", "shared32")


def _resolve_gemm_backend(backend, gemm_backend):
    # None means legacy behavior: backend="cuda" still uses the existing
    # default self-written CUDA GEMM; explicit "cupy" opts into faster CuPy.
    selected = backend if gemm_backend is None else gemm_backend
    if selected not in _GEMM_BACKENDS:
        raise ValueError(
            f"Unsupported gemm_backend {selected!r}; choose one of {_GEMM_BACKENDS}"
        )
    return selected




class Downsample(Module):
    """Residual projection: 1x1 Conv -> BN."""

    def __init__(self, in_channels, out_channels, stride, backend="cupy", gemm_backend=None):
        super().__init__()
        self.backend = _validate_backend(backend)
        self.gemm_backend = _resolve_gemm_backend(self.backend, gemm_backend)
        self.conv = Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=stride, padding=0
        )
        self.bn = BatchNorm2d(out_channels, backend=self.backend)

    def forward(self, x):
        return self.bn(self.conv(x, backend=self.gemm_backend))


class BasicBlockOriginal(Module):
    """ResNet18 BasicBlock: Conv -> BN -> ReLU -> Conv -> BN -> Add -> ReLU."""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, backend="cupy", gemm_backend=None):
        super().__init__()
        self.backend = _validate_backend(backend)
        self.gemm_backend = _resolve_gemm_backend(self.backend, gemm_backend)

        self.conv1 = Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = BatchNorm2d(out_channels, backend=self.backend)
        self.relu1 = ReLU()

        self.conv2 = Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1
        )
        self.bn2 = BatchNorm2d(out_channels, backend=self.backend)
        self.relu2 = ReLU()

        self.downsample = None
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = Downsample(
                in_channels, out_channels * self.expansion,
                stride, backend=self.backend,
                gemm_backend=self.gemm_backend
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x, backend=self.gemm_backend)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out, backend=self.gemm_backend)
        # P4C_NATIVE_OPTIONAL_FUSION: preserve the original path by default.
        if getattr(self, "fused_bn_add_relu", False):
            if self.downsample is not None:
                identity = self.downsample(x)
            from mytorch.cuda.bn_add_relu_p4c import fused_bn_add_relu_p4c
            return fused_bn_add_relu_p4c(out, identity, self.bn2)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu2(out)


class ResNet(Module):
    """Generic ResNet with a model-wide backend selected once in __init__."""

    def __init__(self, block, num_blocks, num_classes=1000, backend="cupy", gemm_backend=None):
        super().__init__()
        self.backend = _validate_backend(backend)
        self.gemm_backend = _resolve_gemm_backend(self.backend, gemm_backend)
        self.in_channels = 64

        # Stem
        self.conv1 = Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = BatchNorm2d(64, backend=self.backend)
        self.relu = ReLU()
        self.maxpool = MaxPool(kernel_size=3, stride=2, padding=1)
        self.maxpool.pool_backend = self.backend

        # Stages
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # Classifier
        self.avgpool = AdaptiveAvgPool2d((1, 1))
        self.avgpool.pool_backend = self.backend
        self.flatten = Flatten()
        self.fc = Linear(512 * block.expansion, num_classes)

        self.set_im2col_backend(self.backend)
        self.set_col2im_backend(self.backend)

    def set_col2im_backend(self, backend):
        """Select ordinary Conv2d input-gradient restoration backend."""
        if backend not in ("cupy", "cuda"):
            raise ValueError("col2im backend must be cupy or cuda")
        seen = set()

        def visit(value):
            if isinstance(value, Module):
                if id(value) in seen:
                    return
                seen.add(id(value))
                if isinstance(value, Conv2d):
                    value.col2im_backend = backend
                for part in vars(value).values():
                    visit(part)
            elif isinstance(value, (tuple, list)):
                for part in value:
                    visit(part)
            elif isinstance(value, dict):
                for part in value.values():
                    visit(part)

        visit(self)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                block(
                    self.in_channels, out_channels,
                    s, backend=self.backend,
                    gemm_backend=self.gemm_backend
                )
            )
            self.in_channels = out_channels * block.expansion
        return layers

    def forward(self, x):
        # The model backend is stored at construction; no per-call backend needed.
        x = self.conv1(x, backend=self.gemm_backend)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        for block in self.layer1:
            x = block(x)
        for block in self.layer2:
            x = block(x)
        for block in self.layer3:
            x = block(x)
        for block in self.layer4:
            x = block(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        return self.fc(x, backend=self.gemm_backend)


def set_p4c_fusion(model, enabled=True):
    """Switch P4-C on/off for all BasicBlockOriginal instances in this ResNet.

    This does NOT alter any GEMM, col2im, BN or ReLU backend settings.
    Call outside an active forward/backward pass, not mid-graph.
    """
    if not isinstance(enabled, bool):
        raise TypeError("P4-C enabled must be bool")
    if enabled and getattr(model, "backend", None) != "cuda":
        raise ValueError("P4-C currently requires backend='cuda' with GPU tensors")
    blocks = []
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(model, stage_name, None)
        if not isinstance(stage, (list, tuple)):
            raise RuntimeError(f"Cannot locate BasicBlock stage {stage_name}")
        for block in stage:
            if not isinstance(block, BasicBlockOriginal):
                raise TypeError(f"P4-C only supports BasicBlockOriginal, got {type(block).__name__}")
            if not all(hasattr(block, name) for name in ("bn2", "relu2", "downsample")):
                raise RuntimeError("Unexpected BasicBlock: missing BN2/ReLU2/downsample")
            blocks.append(block)
    if not blocks:
        raise RuntimeError("No BasicBlocks found for P4-C")
    for block in blocks:
        block.fused_bn_add_relu = enabled
    model.fused_bn_add_relu = enabled
    return model


def ResNet18Original(num_classes=1000, backend="cupy", fused_bn_add_relu=False, gemm_backend=None):
    """Create a standard ResNet18. Choose backend once: 'cupy' or 'cuda'."""
    model = ResNet(
        BasicBlockOriginal,
        [2, 2, 2, 2],
        num_classes=num_classes,
        backend=backend,
        gemm_backend=gemm_backend,
    )
    set_p4c_fusion(model, fused_bn_add_relu)
    return model


def ResNet18(num_classes=1000, backend="cupy", fused_bn_add_relu=False, gemm_backend=None):
    """Short alias for standard ResNet18, without legacy fused flags."""
    model = ResNet18Original(num_classes=num_classes, backend=backend, gemm_backend=gemm_backend)
    set_p4c_fusion(model, fused_bn_add_relu)
    return model


BasicBlock = BasicBlockOriginal
