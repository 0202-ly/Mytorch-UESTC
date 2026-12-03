"""NumPy/CuPy 自动求导算子及 JIT 融合算子。

按辅助函数、基础运算、激活、卷积、池化、损失、归一化和融合算子组织。
融合算子复用基础计算，CUDA 内核在首次使用时编译并缓存。
"""

import time

import numpy as np

from .tensor import Tensor

# 尝试导入 CuPy 以支持 GPU 加速
try:
    import cupy as cp

    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

# =========================================================================
# 1. 辅助工具函数 (Utils)
# =========================================================================


def _to_2tuple(value):
    """
    将标量或元组统一转换为 2D 元组。
    例如: 3 -> (3, 3), (1, 2) -> (1, 2)
    """
    if isinstance(value, tuple):
        return value
    return value, value


def _im2col(input_data, kernel_h, kernel_w, stride, padding, xp=np,im2col_backend="cupy"):
    """
    展开普通对称卷积的输入窗口，返回列矩阵及原图高宽。
    """
    N, C, H, W = input_data.shape
    out_h = (H + 2 * padding - kernel_h) // stride + 1
    out_w = (W + 2 * padding - kernel_w) // stride + 1
    if im2col_backend == "cuda":
        from .cuda.im2col_cuda import im2col_cuda
        x = cp.ascontiguousarray(input_data)
        col = im2col_cuda(
            x,
            kernel_h,
            kernel_w,
            stride=stride,
            padding=padding
        )
        H, W = input_data.shape[2], input_data.shape[3]
        return col, H, W

    # 在高度和宽度维度进行填充
    img = xp.pad(
        input_data, [(0, 0), (0, 0), (padding, padding), (padding, padding)], 'constant'
    )
    col = xp.zeros((N, C, kernel_h, kernel_w, out_h, out_w), dtype=input_data.dtype)

    for y in range(kernel_h):
        y_max = y + stride * out_h
        for x in range(kernel_w):
            x_max = x + stride * out_w
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col, H, W


def _col2im(col, input_shape, kernel_h, kernel_w, stride, padding, xp=np):
    """
    将普通对称卷积的列梯度累加回图像。
    """
    N, C, H, W = input_shape
    out_h = (H + 2 * padding - kernel_h) // stride + 1
    out_w = (W + 2 * padding - kernel_w) // stride + 1

    col = col.reshape(N, out_h, out_w, C, kernel_h, kernel_w).transpose(
        0, 3, 4, 5, 1, 2
    )
    img = xp.zeros(
        (N, C, H + 2 * padding + stride - 1, W + 2 * padding + stride - 1),
        dtype=col.dtype,
    )

    for y in range(kernel_h):
        y_max = y + stride * out_h
        for x in range(kernel_w):
            x_max = x + stride * out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    return img[:, :, padding : H + padding, padding : W + padding]


def _im2col_ext(input_data, kernel_h, kernel_w, stride=1, padding=0, dilation=1, xp=np):
    """
    扩展版 im2col：完整支持非对称 stride/padding 以及 dilation。
    用于转置卷积或空洞卷积。
    """
    N, C, H, W = input_data.shape
    stride_h, stride_w = _to_2tuple(stride)
    pad_h, pad_w = _to_2tuple(padding)
    dil_h, dil_w = _to_2tuple(dilation)

    eff_kh = dil_h * (kernel_h - 1) + 1
    eff_kw = dil_w * (kernel_w - 1) + 1
    out_h = (H + 2 * pad_h - eff_kh) // stride_h + 1
    out_w = (W + 2 * pad_w - eff_kw) // stride_w + 1

    img = xp.pad(
        input_data, [(0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)], 'constant'
    )
    col = xp.zeros((N, C, kernel_h, kernel_w, out_h, out_w), dtype=input_data.dtype)

    for y in range(kernel_h):
        y_base = y * dil_h
        y_max = y_base + stride_h * out_h
        for x in range(kernel_w):
            x_base = x * dil_w
            x_max = x_base + stride_w * out_w
            col[:, :, y, x, :, :] = img[
                :, :, y_base:y_max:stride_h, x_base:x_max:stride_w
            ]

    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col, H, W, out_h, out_w


def _col2im_ext(
    col, input_shape, kernel_h, kernel_w, stride=1, padding=0, dilation=1, xp=np
):
    """
    扩展版 col2im：支持 dilation 的梯度还原。
    """
    N, C, H, W = input_shape
    stride_h, stride_w = _to_2tuple(stride)
    pad_h, pad_w = _to_2tuple(padding)
    dil_h, dil_w = _to_2tuple(dilation)

    eff_kh = dil_h * (kernel_h - 1) + 1
    eff_kw = dil_w * (kernel_w - 1) + 1
    out_h = (H + 2 * pad_h - eff_kh) // stride_h + 1
    out_w = (W + 2 * pad_w - eff_kw) // stride_w + 1

    col = col.reshape(N, out_h, out_w, C, kernel_h, kernel_w).transpose(
        0, 3, 4, 5, 1, 2
    )
    img = xp.zeros(
        (N, C, H + 2 * pad_h + stride_h - 1, W + 2 * pad_w + stride_w - 1),
        dtype=col.dtype,
    )

    for y in range(kernel_h):
        y_base = y * dil_h
        y_max = y_base + stride_h * out_h
        for x in range(kernel_w):
            x_base = x * dil_w
            x_max = x_base + stride_w * out_w
            img[:, :, y_base:y_max:stride_h, x_base:x_max:stride_w] += col[
                :, :, y, x, :, :
            ]

    return img[:, :, pad_h : H + pad_h, pad_w : W + pad_w]


# =========================================================================
# GEMM 工具函数：统一替换卷积中的 einsum
# =========================================================================


def _contiguous(x, xp):
    """
    保证传入 matmul 的矩阵是连续内存。
    对 CPU 是 np.ascontiguousarray；
    对 GPU 是 cp.ascontiguousarray。
    """
    if hasattr(xp, "ascontiguousarray"):
        return xp.ascontiguousarray(x)
    return np.ascontiguousarray(x)


def _gemm(A, B, xp,backend="cupy"):
    """
    统一 GEMM 入口。
    默认使用 NumPy/CuPy 的 matmul；
    指定自研 backend 时，调用 CUDA C++ 算子。
    """
    A = _contiguous(A, xp)
    B = _contiguous(B, xp)
    if backend=="cupy":
        return xp.matmul(A, B)
    from .cuda_matmul import matmul_forward
    return matmul_forward(A,B,xp,backend=backend)

def _grouped_gemm_forward(col_grouped, W_grouped, xp,backend="cupy"):
    """
    分组 GEMM forward。

    col_grouped: [M, G, K]
    W_grouped:   [G, F, K]

    输出:
    out_grouped: [M, G, F]

    对每个 group 执行:
        out[:, g, :] = col[:, g, :] @ W[g].T
    """
    M, G, K = col_grouped.shape
    G2, F, K2 = W_grouped.shape

    if G != G2 or K != K2:
        raise ValueError(
            f"grouped GEMM shape 不匹配: "
            f"col={col_grouped.shape}, W={W_grouped.shape}"
        )

    out_grouped = xp.empty((M, G, F), dtype=col_grouped.dtype)

    for g in range(G):
        out_grouped[:, g, :] = _gemm(col_grouped[:, g, :], W_grouped[g].T, xp,backend=backend)

    return out_grouped


def _grouped_gemm_backward(col_grouped, dO_grouped, W_grouped, xp):
    """计算分组矩阵乘法的权重梯度和输入梯度。"""
    return _grouped_gemm_backward_select(
        col_grouped, dO_grouped, W_grouped, xp, need_w=True, need_col=True
    )


def _grouped_gemm_backward_select(
    col_grouped,
    dO_grouped,
    W_grouped,
    xp,
    need_w=True,
    need_col=True,
    backend="cupy",
):
    """
    Optional-output grouped GEMM backward.

    This avoids allocating the large dCol buffer when input gradients are not
    needed, and avoids allocating dW when weights do not require gradients.
    """
    M, G, K = col_grouped.shape
    M2, G2, F = dO_grouped.shape
    G3, F2, K2 = W_grouped.shape

    if M != M2 or G != G2 or G != G3 or F != F2 or K != K2:
        raise ValueError(
            f"grouped GEMM backward shape 不匹配: "
            f"col={col_grouped.shape}, dO={dO_grouped.shape}, W={W_grouped.shape}"
        )

    dW_grouped = xp.empty((G, F, K), dtype=W_grouped.dtype) if need_w else None
    dCol_grouped = xp.empty((M, G, K), dtype=col_grouped.dtype) if need_col else None

    for g in range(G):
        if need_w:
            dW_grouped[g] = _gemm(dO_grouped[:, g, :].T, col_grouped[:, g, :], xp,backend=backend)

        if need_col:
            dCol_grouped[:, g, :] = _gemm(dO_grouped[:, g, :], W_grouped[g], xp,backend=backend)

    return dW_grouped, dCol_grouped


def _conv2d_gemm_forward(col, w_data, groups, FN, C_group, KH, KW, xp,backend="cupy"):
    """
    Conv2d forward 的统一 GEMM 入口。

    groups == 1:
        col:  [M, K]
        W:    [FN, K]
        out:  [M, FN]

    groups > 1:
        col:  [M, G, K]
        W:    [G, F, K]
        out:  [M, FN]
    """
    K = C_group * KH * KW

    if groups == 1:
        col_2d = _contiguous(col.reshape(-1, K), xp)
        W_2d = _contiguous(w_data.reshape(FN, K), xp)

        out_flat = _gemm(col_2d, W_2d.T, xp,backend=backend)
        return out_flat, col_2d

    col_grouped = _contiguous(col.reshape(-1, groups, K), xp)
    W_grouped = _contiguous(w_data.reshape(groups, FN // groups, K), xp)

    out_grouped = _grouped_gemm_forward(col_grouped, W_grouped, xp,backend=backend)

    out_flat = out_grouped.reshape(-1, FN)

    return out_flat, col_grouped


def _conv2d_gemm_backward_select(
    col,
    dO_flat,
    w_data,
    groups,
    FN,
    C_group,
    KH,
    KW,
    xp,
    need_w=True,
    need_col=True,
    backend="cupy"
):
    """
    Optional-output Conv2d GEMM backward.

    Returns:
        dW or None
        dCol or None
    """
    if not need_w and not need_col:
        return None, None

    K = C_group * KH * KW
    dO_flat = _contiguous(dO_flat, xp)

    if groups == 1:
        col_2d = _contiguous(col.reshape(-1, K), xp) if need_w else None
        W_2d = _contiguous(w_data.reshape(FN, K), xp) if need_col else None

        dW = (
            _gemm(dO_flat.T, col_2d, xp,backend=backend).reshape(FN, C_group, KH, KW)
            if need_w
            else None
        )
        dCol = _gemm(dO_flat, W_2d, xp,backend=backend) if need_col else None

        return dW, dCol

    out_channels_per_group = FN // groups

    col_grouped = _contiguous(col.reshape(-1, groups, K), xp)
    dO_grouped = _contiguous(dO_flat.reshape(-1, groups, out_channels_per_group), xp)

    W_grouped = _contiguous(w_data.reshape(groups, out_channels_per_group, K), xp)

    dW_grouped, dCol_grouped = _grouped_gemm_backward_select(
        col_grouped,
        dO_grouped,
        W_grouped,
        xp,
        need_w=need_w,
        need_col=need_col,
        backend=backend,
    )

    dW = dW_grouped.reshape(FN, C_group, KH, KW) if need_w else None
    dCol = dCol_grouped.reshape(-1, groups * K) if need_col else None

    return dW, dCol


# =========================================================================
# 2. Function 基类
# =========================================================================



class Function:
    def __init__(self):
        self.data = None
        self.grad = None
        self.xp = np

    def __call__(self, *args, **kwargs):
        base_xp = None
        # 兼容位置参数与关键字参数中的 Tensor
        all_args = (*args, *kwargs.values())
        for arg in all_args:
            if isinstance(arg, Tensor):
                if base_xp is None:
                    base_xp = arg.xp
                elif arg.xp is not base_xp:
                    raise RuntimeError(
                        "所有输入 Tensor 必须位于同一设备，"
                        "不能混用 CPU 和 CUDA Tensor。"
                    )
        # 设置当前算子使用的计算后端
        self.xp = base_xp if base_xp is not None else np
        # 执行对应子类的 forward
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        raise NotImplementedError

    def _get_inputs(self):
        raise NotImplementedError

    def infer_shape(self, *args, **kwargs):
        if args and hasattr(args[0], "shape"):
            shape = args[0].shape
            return shape() if callable(shape) else shape

        return None



# =========================================================================
# 3. 基础数学算子
# =========================================================================


class Add(Function):
    def forward(self, a, b):
        self.a, self.b = a, b
        self.data = a.data + b.data
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(self.data, requires_grad=requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        # 针对 a 和 b 分别处理梯度广播还原
        for tensor in [self.a, self.b]:
            if tensor.requires_grad:
                g = self.grad
                # 1. 维度数不同，先在前面求和以对齐维度
                while g.ndim > tensor.data.ndim:
                    g = g.sum(axis=0)
                # 2. 维度数相同但大小为 1 的轴，进行求和还原
                for i, dim in enumerate(tensor.data.shape):
                    if dim == 1 and g.shape[i] > 1:
                        g = g.sum(axis=i, keepdims=True)

                if tensor.grad is None:
                    tensor.grad = self.xp.zeros_like(tensor.data)
                tensor.grad += g

    def _get_inputs(self):
        return [self.a, self.b]


class MatMul(Function):
    """
    矩阵乘法算子 (对应于 np.matmul 或 @ 运算符)
    主要用于 Linear (全连接层) 的前向与反向传播计算。
    """

    def forward(self, a, b,backend="cupy"):
        self.a, self.b = a, b
        self.backend = backend
        if backend=="cupy":
            self.data = self.xp.matmul(a.data, b.data)
        else:
            from .cuda_matmul import matmul_forward
            self.data = matmul_forward(
                a.data, b.data, self.xp, backend=backend
            )            
        requires_grad = a.requires_grad or b.requires_grad
        return Tensor(self.data, requires_grad=requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        # 1. 计算对 a 的梯度: grad @ b.T
        if self.a.requires_grad:
            if self.a.grad is None:
                self.a.grad = self.xp.zeros_like(self.a.data)
            self.a.grad += _gemm(self.grad, self.b.data.T,self.xp,backend=self.backend)

        # 2. 计算对 b 的梯度: a.T @ grad
        if self.b.requires_grad:
            if self.b.grad is None:
                self.b.grad = self.xp.zeros_like(self.b.data)

            grad_b = _gemm(self.a.data.T, self.grad,self.xp,backend=self.backend)
            # 处理 Batch 维度（例如 a 是多维张量时，需要将前方多出的维度求和掉）
            while grad_b.ndim > self.b.data.ndim:
                grad_b = self.xp.sum(grad_b, axis=0)

            self.b.grad += grad_b

    def _get_inputs(self):
        return [self.a, self.b]


class Sum(Function):
    """
    全量求和算子，对应 Tensor.sum()。
    """

    def forward(self, x):
        self.x = x
        self.data = self.xp.sum(x.data)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            # 梯度的反向传播是全量广播
            self.x.grad += self.xp.full(self.x.data.shape, self.grad)

    def _get_inputs(self):
        return [self.x]


class ReshapeOp(Function):
    def forward(self, x, *shape):
        self.x = x
        self.old_shape = x.shape()
        self.data = x.data.reshape(*shape)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += self.grad.reshape(self.old_shape)

    def _get_inputs(self):
        return [self.x]


# =========================================================================
# 4. 激活函数算子
# =========================================================================


class ReLU(Function):
    def forward(self, x):
        self.x = x
        self.data = self.xp.maximum(0, x.data)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad
        if not self.x.requires_grad:
            return

        backend = getattr(self, "relu_backward_backend", "cupy")
        if backend == "cuda":
            if self.grad is None:
                raise RuntimeError("ReLU backward missing upstream gradient")
            from .cuda.relu_backward_cuda import relu_backward_cuda
            self.x.grad = relu_backward_cuda(
                self.x.data, self.grad, self.x.grad
            )
        elif backend == "cupy":
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += self.grad * (self.x.data > 0)
        else:
            raise ValueError(f"Unsupported ReLU backward backend: {backend}")

    def _get_inputs(self):
        return [self.x]


class ELU(Function):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        self.x = x
        mask = x.data > 0
        self.data = self.xp.where(mask, x.data, self.alpha * (self.xp.exp(x.data) - 1))
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            mask = self.x.data > 0
            # 局部导数：x>0 为 1，x<=0 为 alpha * exp(x)
            grad_local = self.xp.where(mask, 1.0, self.alpha * self.xp.exp(self.x.data))
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += self.grad * grad_local

    def _get_inputs(self):
        return [self.x]


class Sigmoid(Function):
    def forward(self, x):
        self.x = x
        self.data = 1.0 / (1.0 + self.xp.exp(-x.data))
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            # 导数 = s * (1 - s)
            grad_local = self.data * (1.0 - self.data)
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += self.grad * grad_local

    def _get_inputs(self):
        return [self.x]


# =========================================================================
# 5. 核心卷积与转置卷积 (Conv2d, ConvTranspose2d)
# =========================================================================


class Conv2dOp(Function):
    """
    二维卷积，支持分组、空洞卷积及 NumPy/CuPy 后端。

    对称且无空洞的卷积使用专用 im2col 路径，其余使用扩展路径。
    """

    def __init__(self):
        super().__init__()
        self.x = None
        self.w = None
        self.b = None
        self.stride = None
        self.padding = None
        self.dilation = None
        self.groups = None
        self.col = None
        self.x_shape = None
        self.out_h = None
        self.out_w = None

    def forward(
        self,
        x: Tensor,
        w: Tensor,
        b: Tensor = None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        backend="cupy",
        im2col_backend="cupy",
        col2im_backend="cupy"
    ):
        self.backend = backend
        if col2im_backend not in ("cupy", "cuda"):
            raise ValueError(f"Unsupported col2im backend: {col2im_backend}")
        self.col2im_backend = col2im_backend
        data = self._forward_conv(x, w, b, stride, padding, dilation, groups,backend=backend,im2col_backend=im2col_backend)
        requires_grad = (
            x.requires_grad or w.requires_grad or (b is not None and b.requires_grad)
        )
        return Tensor(data, requires_grad=requires_grad, creator=self)

    def _forward_conv(
        self,
        x: Tensor,
        w: Tensor,
        b: Tensor = None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        backend="cupy",
        im2col_backend="cupy"
    ):
        self.x = x
        self.w = w
        self.b = b

        self.stride = _to_2tuple(stride)
        self.padding = _to_2tuple(padding)
        self.dilation = _to_2tuple(dilation)
        self.groups = groups
        self.x_shape = x.shape()

        FN, C_group, KH, KW = w.shape()
        N, C_total, H, W_in = self.x_shape

        if groups <= 0 or C_total % groups != 0 or FN % groups != 0:
            raise ValueError("Groups 参数设置非法或输入输出通道数无法被整除")

        if C_group != C_total // groups:
            raise ValueError(
                f"权重输入通道与 groups 不匹配："
                f"期望 {C_total // groups}，实际得到 {C_group}"
            )

        use_fast_path = (
            self.dilation == (1, 1)
            and self.stride[0] == self.stride[1]
            and self.padding[0] == self.padding[1]
        )

        if im2col_backend not in ("cupy", "cuda"):
            raise ValueError(
                f"不支持的 im2col 后端: {im2col_backend}"
            )

        if im2col_backend == "cuda" and not use_fast_path:
            raise NotImplementedError(
                "CUDA im2col 暂不支持 dilation!=1、"
                "非对称 stride 或非对称 padding"
            )
        
        if use_fast_path:
            col, _, _ = _im2col(
                x.data,
                KH,
                KW,
                stride=self.stride[0],
                padding=self.padding[0],
                xp=self.xp,
                im2col_backend=im2col_backend,
            )
            out_h = (H + 2 * self.padding[0] - KH) // self.stride[0] + 1
            out_w = (W_in + 2 * self.padding[0] - KW) // self.stride[0] + 1
        else:
            col, _, _, out_h, out_w = _im2col_ext(
                x.data,
                KH,
                KW,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                xp=self.xp,
            )

        # 普通卷积使用二维 GEMM，分组卷积逐组计算。
        out_flat, self.col = _conv2d_gemm_forward(
            col=col,
            w_data=w.data,
            groups=groups,
            FN=FN,
            C_group=C_group,
            KH=KH,
            KW=KW,
            xp=self.xp,
            backend=backend
        )

        if b is not None:
            if b.data.size != FN:
                raise ValueError(
                    f"Bias 元素数量必须等于 out_channels={FN}，"
                    f"实际传入了 {b.data.size}。"
                )
            out_flat += b.data.reshape(1, FN)

        self.data = out_flat.reshape(N, out_h, out_w, FN).transpose(0, 3, 1, 2)
        self.out_h = out_h
        self.out_w = out_w

        return self.data

    def backward(self, grad=None):
        
        if grad is not None:
            self.grad = grad

        self._backward_conv(self.grad)

    def _backward_conv(self, dL_dO):
        """按需计算卷积梯度；dL_dO 已包含后续融合操作的局部梯度。"""

        FN, C_group, KH, KW = self.w.shape()
        groups = self.groups

        dL_dO_flat = dL_dO.transpose(0, 2, 3, 1).reshape(-1, FN)

        # 1. Bias 梯度
        if self.b is not None and self.b.requires_grad:
            dL_dB = self.xp.sum(dL_dO_flat, axis=0, keepdims=True)

            if self.b.grad is None:
                self.b.grad = self.xp.zeros_like(self.b.data)

            self.b.grad += dL_dB.reshape(self.b.shape())

        need_w_grad = self.w.requires_grad
        need_x_grad = self.x.requires_grad
        dL_dW = dL_dCol = None

        if need_w_grad or need_x_grad:
            dL_dW, dL_dCol = _conv2d_gemm_backward_select(
                col=self.col,
                dO_flat=dL_dO_flat,
                w_data=self.w.data,
                groups=groups,
                FN=FN,
                C_group=C_group,
                KH=KH,
                KW=KW,
                xp=self.xp,
                backend=self.backend,
                need_w=need_w_grad,
                need_col=need_x_grad,
            )

        # 2. Weight 梯度
        if need_w_grad:
            if self.w.grad is None:
                self.w.grad = self.xp.zeros_like(self.w.data)

            self.w.grad += dL_dW

        # 3. Input 梯度
        if need_x_grad:
            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)

            use_fast_path = (
                self.dilation == (1, 1)
                and self.stride[0] == self.stride[1]
                and self.padding[0] == self.padding[1]
            )

            if use_fast_path:
                col2im_impl = _col2im
                if self.col2im_backend == "cuda":
                    from .cuda.col2im_cuda import col2im_cuda
                    col2im_impl = col2im_cuda
                self.x.grad += col2im_impl(
                    dL_dCol,
                    self.x_shape,
                    KH,
                    KW,
                    stride=self.stride[0],
                    padding=self.padding[0],
                    xp=self.xp,
                )
            else:
                self.x.grad += _col2im_ext(
                    dL_dCol,
                    self.x_shape,
                    KH,
                    KW,
                    stride=self.stride,
                    padding=self.padding,
                    dilation=self.dilation,
                    xp=self.xp,
                )

    def _get_inputs(self):
        parents = [self.x, self.w]
        if self.b is not None:
            parents.append(self.b)
        return parents


class ConvTranspose2dOp(Function):
    """转置卷积 (反卷积) 算子"""

    def __init__(self):
        super().__init__()
        self.x = None
        self.w = None
        self.b = None
        self.stride = None
        self.padding = None
        self.output_padding = None
        self.dilation = None
        self.groups = None
        self.x_shape = None
        self.x_up_shape = None
        self.col = None
        self.conv_padding = None

    def forward(
        self, x, w, b=None, stride=1, padding=0, output_padding=0, dilation=1, groups=1
    ):
        self.x, self.w, self.b = x, w, b
        self.stride, self.padding, self.out_pad, self.dilation, self.groups = (
            _to_2tuple(stride),
            _to_2tuple(padding),
            _to_2tuple(output_padding),
            _to_2tuple(dilation),
            groups,
        )
        N, C_in, H, W = x.shape()
        C_in_w, C_out_g, KH, KW = w.shape()

        # 参数合法性与形状防御检查
        if groups <= 0:
            raise ValueError("groups 必须大于 0")
        if C_in_w != C_in:
            raise ValueError(
                f"转置卷积权重输入通道数 ({C_in_w}) 与输入 ({C_in}) 不匹配"
            )
        if C_in % groups != 0:
            raise ValueError("in_channels 必须能被 groups 整除")
        if self.out_pad[0] >= self.stride[0] or self.out_pad[1] >= self.stride[1]:
            raise ValueError("output_padding 必须严格小于 stride")

        if b is not None and b.data.size != C_out_g * groups:
            raise ValueError(
                f"bias 数量错误：应为 {C_out_g * groups}，实际为 {b.data.size}"
            )

        # 内部参数计算
        conv_pad_h = self.dilation[0] * (KH - 1) - self.padding[0]
        conv_pad_w = self.dilation[1] * (KW - 1) - self.padding[1]

        if conv_pad_h < 0 or conv_pad_w < 0:
            raise ValueError("当前实现要求 padding <= dilation * (kernel_size - 1)")

        self.conv_padding = (conv_pad_h, conv_pad_w)

        # 插空放大
        h_up, w_up = (H - 1) * self.stride[0] + 1, (W - 1) * self.stride[1] + 1
        x_up = self.xp.zeros(
            (N, C_in, h_up + self.out_pad[0], w_up + self.out_pad[1]),
            dtype=x.data.dtype,
        )
        x_up[:, :, :: self.stride[0], :: self.stride[1]] = x.data
        self.x_up_shape = x_up.shape

        # 核心逻辑
        col, _, _, out_h, out_w = _im2col_ext(
            x_up, KH, KW, 1, self.conv_padding, self.dilation, xp=self.xp
        )
        self.col = col.reshape(-1, groups, (C_in // groups) * KH * KW)
        w_conv = (
            w.data.reshape(groups, C_in // groups, C_out_g, KH, KW)
            .transpose(0, 2, 1, 3, 4)[:, :, :, ::-1, ::-1]
            .reshape(groups, C_out_g, -1)
        )

        self.w_conv = w_conv

        out_grouped = _grouped_gemm_forward(self.col, self.w_conv, self.xp)

        out_flat = out_grouped.reshape(-1, C_out_g * groups)
        if b is not None:
            out_flat += b.data.reshape(1, -1)

        self.data = out_flat.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        req_grad = (
            x.requires_grad or w.requires_grad or (b is not None and b.requires_grad)
        )
        return Tensor(self.data, requires_grad=req_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        _, C_out_g, KH, KW = self.w.shape()

        # grad: [N, C_out_total, OH, OW]
        # dL_dO: [N * OH * OW, groups, C_out_per_group]
        dL_dO = self.grad.transpose(0, 2, 3, 1).reshape(-1, self.groups, C_out_g)

        # 1. bias 梯度
        if self.b is not None and self.b.requires_grad:
            if self.b.grad is None:
                self.b.grad = self.xp.zeros_like(self.b.data)

            dL_dB = (
                self.grad.transpose(0, 2, 3, 1)
                .reshape(-1, self.grad.shape[1])
                .sum(axis=0)
                .reshape(self.b.shape())
            )

            self.b.grad += dL_dB

        # 2. 统一使用 grouped GEMM backward
        #
        # forward:
        #   out_grouped = col @ w_conv.T
        #
        # backward:
        #   dW_grouped   = dO.T @ col
        #   dCol_grouped = dO @ w_conv
        #
        # 注意：
        #   这里不能放进 if self.w.requires_grad 里面。
        #   因为即使 w 不需要梯度，x 也可能需要 dCol。
        dW_grouped, dCol_grouped = _grouped_gemm_backward(
            self.col, dL_dO, self.w_conv, self.xp
        )

        # 3. weight 梯度
        if self.w.requires_grad:
            # dW_grouped: [groups, C_out_g, C_in_g * KH * KW]
            dL_dW_c = dW_grouped.reshape(self.groups, C_out_g, -1, KH, KW)

            # forward 中 w_conv 的构造是：
            # w.data
            #   -> reshape(groups, C_in_g, C_out_g, KH, KW)
            #   -> transpose(0, 2, 1, 3, 4)
            #   -> kernel 空间翻转
            #
            # backward 这里反向还原。
            dL_dW = (
                dL_dW_c[:, :, :, ::-1, ::-1]
                .transpose(0, 2, 1, 3, 4)
                .reshape(self.w.data.shape)
            )

            if self.w.grad is None:
                self.w.grad = self.xp.zeros_like(self.w.data)

            self.w.grad += dL_dW

        # 4. input 梯度
        if self.x.requires_grad:
            dL_dCol = dCol_grouped.reshape(dL_dO.shape[0], -1)

            dL_dX_up = _col2im_ext(
                dL_dCol,
                self.x_up_shape,
                KH,
                KW,
                1,
                self.conv_padding,
                self.dilation,
                xp=self.xp,
            )

            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)

            # 转置卷积 forward 里对输入做过插空：
            # x_up[:, :, ::stride_h, ::stride_w] = x
            # 所以 backward 只取对应原输入位置的梯度。
            self.x.grad += dL_dX_up[:, :, :: self.stride[0], :: self.stride[1]]

    def _get_inputs(self):
        res = [self.x, self.w]
        if self.b is not None:
            res.append(self.b)
        return res


# =========================================================================
# 6. 池化层家族 (MaxPool, MinPool, AvgPool)
# =========================================================================


class _ExtremumPoolOp(Function):
    """最大/最小池化共用的窗口展开和梯度散布。"""

    def __init__(self):
        super().__init__()
        self.x = None
        self.mask = None
        self.x_shape = None
        self.kernel_size = None
        self.stride = None
        self.padding = None

    def forward(self, x: Tensor, kernel_size, stride, padding=0):
        self.x = x
        self.x_shape = x.shape()
        self.kernel_size = _to_2tuple(kernel_size)
        self.stride = _to_2tuple(stride)
        self.padding = _to_2tuple(padding)
        N, C, H, W = self.x_shape
        KH, KW = self.kernel_size

        col, _, _, out_h, out_w = _im2col_ext(
            x.data, KH, KW, stride=self.stride, padding=self.padding, xp=self.xp
        )
        col_reshaped = col.reshape(-1, C, KH * KW)

        self.data, self.mask = self._pool(col_reshaped)

        self.data = self.data.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            N, C, OH, OW = self.grad.shape
            dL_dO_flat = self.grad.transpose(0, 2, 3, 1).reshape(-1, C)
            KH, KW = self.kernel_size

            dL_dCol = self.xp.zeros(
                (dL_dO_flat.shape[0], C, KH * KW), dtype=self.grad.dtype
            )

            # 使用高级索引进行梯度散布
            idx_range = self.xp.arange(dL_dO_flat.shape[0])[:, None]
            c_range = self.xp.arange(C)[None, :]
            dL_dCol[idx_range, c_range, self.mask] = dL_dO_flat

            dL_dX = _col2im_ext(
                dL_dCol.reshape(dL_dO_flat.shape[0], -1),
                self.x_shape,
                KH,
                KW,
                stride=self.stride,
                padding=self.padding,
                xp=self.xp,
            )

            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += dL_dX

    def _get_inputs(self):
        return [self.x]

    def _pool(self, windows):
        raise NotImplementedError


class MaxPoolOp(_ExtremumPoolOp):
    """最大池化；并列最大值的梯度传给窗口内第一个位置。"""
    def forward(self, x, kernel_size, stride,padding=0, backend="cupy"):
        self.pool_forward_backend = backend
        if backend == "cupy":
            return super().forward(
                x, kernel_size, stride, padding
            )

        from .cuda.maxpool_cuda import maxpool_cuda
        self.x = x
        self.x_shape = x.shape()
        self.kernel_size = _to_2tuple(kernel_size)
        self.stride = _to_2tuple(stride)
        self.padding = _to_2tuple(padding)
        self.data, self.mask = maxpool_cuda(
            cp.ascontiguousarray(x.data),
            self.kernel_size,
            self.stride,
            self.padding
        )

        return Tensor(
            self.data,
            requires_grad=x.requires_grad,
            creator=self
        )

    def backward(self, grad=None):
        if getattr(self, "pool_forward_backend", "cupy") != "cuda":
            return super().backward(grad)

        if grad is not None:
            self.grad = grad.data if isinstance(grad, Tensor) else grad

        if not self.x.requires_grad:
            return

        if self.grad is None:
            raise RuntimeError("MaxPool backward missing upstream gradient")

        from .cuda.maxpool_backward_cuda import maxpool_backward_cuda

        dx = maxpool_backward_cuda(
            self.grad,
            self.mask,
            self.x_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )

        if self.x.grad is None:
            self.x.grad = self.xp.zeros_like(self.x.data)

        self.x.grad += dx
    def _pool(self, windows):
        return self.xp.max(windows, axis=2), self.xp.argmax(windows, axis=2)


class MinPoolOp(_ExtremumPoolOp):
    """最小池化；并列最小值的梯度传给窗口内第一个位置。"""

    def _pool(self, windows):
        return self.xp.min(windows, axis=2), self.xp.argmin(windows, axis=2)


class AvgPoolOp(Function):
    def __init__(self):
        super().__init__()
        self.x = None
        self.x_shape = None
        self.kernel_size = None
        self.stride = None
        self.padding = None
        self.pool_area = None

    def forward(self, x: Tensor, kernel_size, stride, padding=0):
        self.x = x
        self.x_shape = x.shape()
        self.kernel_size = _to_2tuple(kernel_size)
        self.stride = _to_2tuple(stride)
        self.padding = _to_2tuple(padding)
        KH, KW = self.kernel_size
        self.pool_area = KH * KW

        N, C, H, W = self.x_shape

        col, _, _, out_h, out_w = _im2col_ext(
            x.data, KH, KW, stride=self.stride, padding=self.padding, xp=self.xp
        )

        # 计算均值
        col_reshaped = col.reshape(-1, C, self.pool_area)
        self.data = self.xp.mean(col_reshaped, axis=2)

        self.data = self.data.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            N, C, OH, OW = self.grad.shape
            dL_dO_flat = self.grad.transpose(0, 2, 3, 1).reshape(-1, C)
            KH, KW = self.kernel_size

            # 均值池化的梯度是将梯度平均分配给窗口内的每个元素
            dL_dO_distributed = dL_dO_flat / self.pool_area
            dL_dCol = self.xp.repeat(
                dL_dO_distributed[:, :, None], self.pool_area, axis=2
            )

            dL_dX = _col2im_ext(
                dL_dCol.reshape(dL_dO_flat.shape[0], -1),
                self.x_shape,
                KH,
                KW,
                stride=self.stride,
                padding=self.padding,
                xp=self.xp,
            )

            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += dL_dX

    def _get_inputs(self):
        return [self.x]


# =========================================================================
# 7. 损失函数 (MSE, LogSoftmax, NLLLoss)
# =========================================================================


class MSE(Function):
    def forward(self, y_pred: Tensor, y_true: Tensor):
        self.y_pred = y_pred
        self.y_true = y_true

        diff = y_pred.data - y_true.data
        self.data = self.xp.mean(diff**2)

        return Tensor(self.data, requires_grad=y_pred.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.y_pred.requires_grad:
            N = self.y_pred.data.size
            grad_local = (2.0 / N) * (self.y_pred.data - self.y_true.data)

            if self.y_pred.grad is None:
                self.y_pred.grad = self.xp.zeros_like(self.y_pred.data)
            self.y_pred.grad += self.grad * grad_local

    def _get_inputs(self):
        return [self.y_pred, self.y_true]


class WeightedMSE(Function):
    def forward(self, y_pred: Tensor, y_true: Tensor, weights):
        self.y_pred = y_pred
        self.y_true = y_true

        weight_data = weights.data if isinstance(weights, Tensor) else weights
        self.weights = self.xp.asarray(weight_data, dtype=y_pred.data.dtype).reshape(-1)
        if y_pred.data.shape[-1] != self.weights.shape[0]:
            raise ValueError(
                f"WeightedMSE expected {y_pred.data.shape[-1]} weights for the last "
                f"target dimension, got {self.weights.shape[0]}."
            )

        self.diff = y_pred.data - y_true.data
        self.data = self.xp.mean((self.diff**2) * self.weights)
        return Tensor(self.data, requires_grad=y_pred.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.y_pred.requires_grad:
            n = self.diff.size
            grad_local = (2.0 / n) * self.diff * self.weights
            if self.y_pred.grad is None:
                self.y_pred.grad = self.xp.zeros_like(self.y_pred.data)
            self.y_pred.grad += self.grad * grad_local

    def _get_inputs(self):
        return [self.y_pred, self.y_true]


class LogSoftmaxOp(Function):
    """
    负责 Log(Softmax(x)) 的数值稳定 Op 实现。
    """

    def forward(self, x: Tensor):
        self.x = x

        # 数值稳定性优化：减去最大值防止溢出
        max_x = self.x.data.max(axis=1, keepdims=True)
        stable_x = self.x.data - max_x
        exp_stable_x = self.xp.exp(stable_x)

        sum_exp = exp_stable_x.sum(axis=1, keepdims=True)
        log_sum_exp = self.xp.log(sum_exp)

        self.data = stable_x - log_sum_exp
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.x.requires_grad:
            softmax = self.xp.exp(self.data)
            sum_grad = self.grad.sum(axis=1, keepdims=True)

            grad_to_pass = self.grad - (softmax * sum_grad)

            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += grad_to_pass

    def _get_inputs(self):
        return [self.x]


class NLLLossOp(Function):
    """
    负对数似然损失 (NLL Loss)。
    通常与 LogSoftmax 配合使用以完成分类任务。
    """

    def forward(self, log_probs: Tensor, target: Tensor):
        self.log_probs = log_probs
        self.target = target

        N = log_probs.data.shape[0]
        # 使用高级索引提取正确类别的对数概率
        picked_log_probs = log_probs.data[self.xp.arange(N), target.data]
        self.data = -self.xp.mean(picked_log_probs)

        return Tensor(self.data, requires_grad=log_probs.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad

        if self.log_probs.requires_grad:
            N = self.log_probs.data.shape[0]
            grad_to_pass = self.xp.zeros_like(self.log_probs.data)

            # 在目标类别的位置写入梯度 -(1/N)
            grad_to_pass[self.xp.arange(N), self.target.data] = -1.0 / N
            grad_to_pass *= self.grad

            if self.log_probs.grad is None:
                self.log_probs.grad = self.xp.zeros_like(self.log_probs.data)
            self.log_probs.grad += grad_to_pass

    def _get_inputs(self):
        return [self.log_probs, self.target]


class BatchNorm2dOp(Function):
    """
    二维批量归一化算子 (BatchNorm2dOp)
    处理形状为 (N, C, H, W) 的图像特征数据。
    """

    def __init__(self, momentum=0.1, eps=1e-5, is_train=True,backend="cupy"):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.is_train = is_train
        self.backend = backend
    def forward(self, x, gamma, beta, running_mean, running_var):
        if self.backend == "cuda" and self.is_train:
            from .cuda.batchnorm_cuda_precise import batchnorm_train_cuda

            self.x = x
            self.gamma = gamma
            self.beta = beta

            (
                self.data,
                self.x_hat,
                self.batch_mean,
                self.batch_var,
                self.std_inv,
            ) = batchnorm_train_cuda(
                cp.ascontiguousarray(x.data),
                gamma.data,
                beta.data,
                running_mean.data,
                running_var.data,
                eps=self.eps,
                momentum=self.momentum,
            )

            requires_grad = (
                x.requires_grad
                or gamma.requires_grad
                or beta.requires_grad
            )

            return Tensor(
                self.data,
                requires_grad=requires_grad,
                creator=self,
            )
        self.x = x
        self.gamma = gamma
        self.beta = beta

        N, C, H, W = x.shape()

        if self.is_train:
            # 计算当前 batch 的均值和方差，针对 (N, H, W) 维度求聚合操作，保留 C 维度
            mean = self.xp.mean(x.data, axis=(0, 2, 3), keepdims=True)
            var = self.xp.var(x.data, axis=(0, 2, 3), keepdims=True)

            # 更新全局的 running_mean 和 running_var
            # 注意 running_mean 和 running_var 是作为 Tensor 传入的 (requires_grad=False)
            m = N * H * W
            unbiased_var = var * (m / (m - 1)) if m > 1 else var

            running_mean.data = (
                1 - self.momentum
            ) * running_mean.data + self.momentum * mean
            running_var.data = (
                1 - self.momentum
            ) * running_var.data + self.momentum * unbiased_var

            self.batch_mean = mean
            self.batch_var = var
        else:
            mean = running_mean.data
            var = running_var.data

        self.std_inv = 1.0 / self.xp.sqrt(var + self.eps)
        self.x_hat = (x.data - mean) * self.std_inv

        # 获取底层数据进行计算，gamma/beta 形状设定为 (1, C, 1, 1) 可直接广播
        gamma_data = gamma.data if gamma is not None else 1.0
        beta_data = beta.data if beta is not None else 0.0

        self.data = gamma_data * self.x_hat + beta_data

        requires_grad = (
            x.requires_grad
            or (gamma is not None and gamma.requires_grad)
            or (beta is not None and beta.requires_grad)
        )
        return Tensor(self.data, requires_grad=requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad
        if self.backend == "cuda" and self.is_train:
            from .cuda.batchnorm_backward_v2 import batchnorm_backward_train_cuda_v2   
        # CUDA DLL 目前要求输入为连续的 float32
            dy = cp.ascontiguousarray(
                self.grad, dtype=cp.float32
            )

            x_hat = cp.ascontiguousarray(
                self.x_hat, dtype=cp.float32
            )

            gamma = cp.ascontiguousarray(
                self.gamma.data, dtype=cp.float32
            )

            inv_std = cp.ascontiguousarray(
                self.std_inv, dtype=cp.float32
            )

            # 调用自研 CUDA Backward V2
            dx, dgamma, dbeta = (
                batchnorm_backward_train_cuda_v2(
                    dy,
                    x_hat,
                    gamma,
                    inv_std
                )
            )

            # 输入 x 的梯度
            if self.x.requires_grad:
                if self.x.grad is None:
                    self.x.grad = self.xp.zeros_like(
                        self.x.data
                    )
                self.x.grad += dx

            # gamma 的梯度
            if self.gamma.requires_grad:
                if self.gamma.grad is None:
                    self.gamma.grad = self.xp.zeros_like(
                        self.gamma.data
                    )
                self.gamma.grad += dgamma

            # beta 的梯度
            if self.beta.requires_grad:
                if self.beta.grad is None:
                    self.beta.grad = self.xp.zeros_like(
                        self.beta.data
                    )
                self.beta.grad += dbeta

            # CUDA 分支完成，不能再执行 CuPy Backward
            return        
        
        N, C, H, W = self.x.shape()
        M = N * H * W

        gamma_data = (
            self.gamma.data if self.gamma is not None else self.xp.ones((1, C, 1, 1))
        )

        # 1. 计算 gamma 和 beta 的梯度
        if self.gamma is not None and self.gamma.requires_grad:
            dgamma = self.xp.sum(self.grad * self.x_hat, axis=(0, 2, 3), keepdims=True)
            if self.gamma.grad is None:
                self.gamma.grad = self.xp.zeros_like(self.gamma.data)
            self.gamma.grad += dgamma

        if self.beta is not None and self.beta.requires_grad:
            dbeta = self.xp.sum(self.grad, axis=(0, 2, 3), keepdims=True)
            if self.beta.grad is None:
                self.beta.grad = self.xp.zeros_like(self.beta.data)
            self.beta.grad += dbeta

        # 2. 计算输入的梯度
        if self.x.requires_grad:
            if self.is_train:
                # 训练模式下梯度的解析解
                dx_hat = self.grad * gamma_data
                dbeta_temp = self.xp.sum(dx_hat, axis=(0, 2, 3), keepdims=True)
                dgamma_temp = self.xp.sum(
                    dx_hat * self.x_hat, axis=(0, 2, 3), keepdims=True
                )

                dx = (
                    (1.0 / M)
                    * self.std_inv
                    * (M * dx_hat - dbeta_temp - self.x_hat * dgamma_temp)
                )
            else:
                # 评估模式下仅通过线性缩放传递梯度
                dx = self.grad * gamma_data * self.std_inv

            if self.x.grad is None:
                self.x.grad = self.xp.zeros_like(self.x.data)
            self.x.grad += dx

    def _get_inputs(self):
        return [self.x, self.gamma, self.beta]



class CrossEntropyOp(Function):
    """
    CUDA Softmax + CrossEntropy 融合算子。
        目前仅支持 CUDA + reduction='mean'。
        不支持 label_smoothing、class_weight、ignore_index。
    """

    def __init__(self, validate_targets=False):
        super().__init__()

        # 是否严格检查类别标签范围。
        # True 会增加 GPU 同步开销，适合调试和正确性测试。
        self.validate_targets = bool(validate_targets)

        # 保存参与前向传播的 Tensor
        self.logits = None
        self.target = None

        # CUDA 前向计算缓存
        self._ce_cache = None

    def forward(self, logits: Tensor, target: Tensor):
        """
        前向传播：
            logits -> CUDA Softmax + CrossEntropy -> Mean Loss
        """

        # ---------- 1. 输入类型检查 ----------

        if not isinstance(logits, Tensor):
            raise TypeError("logits 必须是 MyTorch Tensor")

        if not isinstance(target, Tensor):
            raise TypeError("target 必须是 MyTorch Tensor")

        if not GPU_AVAILABLE:
            raise RuntimeError(
                "CUDA CrossEntropy 需要安装 CuPy"
            )

        # ---------- 2. 设备检查 ----------

        if logits.device() != "cuda":
            raise ValueError(
                "CrossEntropyOp 要求 logits 位于 CUDA 设备"
            )

        if target.device() != "cuda":
            raise ValueError(
                "CrossEntropyOp 要求 target 位于 CUDA 设备"
            )

        # ---------- 3. 输入形状检查 ----------

        if logits.data.ndim != 2:
            raise ValueError(
                "logits 必须为二维矩阵 (N, C)，"
                f"实际 shape={logits.shape()}"
            )

        N, C = logits.shape()

        if N <= 0 or C <= 0:
            raise ValueError(
                "Batch Size 和类别数必须大于 0"
            )

        if target.shape() not in ((N,), (N, 1)):
            raise ValueError(
                "target 的 shape 必须为 (N,) 或 (N,1)，"
                f"实际 shape={target.shape()}"
            )

        # ---------- 4. dtype 检查 ----------

        if logits.data.dtype != cp.float32:
            raise TypeError(
                "当前 CUDA CrossEntropy 只支持 float32 logits，"
                f"实际 dtype={logits.data.dtype}"
            )

        if target.data.dtype not in (cp.int32, cp.int64):
            raise TypeError(
                "target 必须是 int32 或 int64 类别索引，"
                f"实际 dtype={target.data.dtype}"
            )

        # ---------- 5. 内存布局检查 ----------

        if not logits.data.flags.c_contiguous:
            raise ValueError(
                "logits 必须为 C-contiguous，"
                "请在上游显式转换连续内存"
            )

        # ---------- 6. target 不允许求导 ----------

        if target.requires_grad:
            raise ValueError(
                "CrossEntropy 的 target 是离散类别索引，"
                "不支持自动求导"
            )

        # ---------- 7. 保存输入 ----------

        self.logits = logits
        self.target = target

        # ---------- 8. 调用 CUDA 前向 Kernel ----------

        from .cuda.softmax_cross_entropy_cuda import forward_cuda

        self.data, self._ce_cache = forward_cuda(
            logits.data,
            target.data,
            validate_targets=self.validate_targets
        )

        # ---------- 9. 返回计算图中的 Tensor ----------

        return Tensor(
            self.data,
            requires_grad=logits.requires_grad,
            creator=self
        )

    def backward(self, grad=None):
        """
        反向传播：

            dL/dlogits[i,j]
              = upstream / N
                * (softmax(logits[i])[j] - one_hot[i,j])

        梯度直接累加到 logits.grad。

        不生成完整 Softmax 中间矩阵。
        """

        # ---------- 1. 接收上游梯度 ----------

        if grad is not None:
            if isinstance(grad, Tensor):
                grad = grad.data

            self.grad = grad

        # ---------- 2. 检查前向状态 ----------

        if self.logits is None or self._ce_cache is None:
            raise RuntimeError(
                "CrossEntropyOp.backward() 必须在 forward() 之后调用"
            )

        # ---------- 3. 不需要梯度则直接返回 ----------

        if not self.logits.requires_grad:
            return

        # ---------- 4. 准备上游梯度 ----------

        upstream = self.grad

        # Tensor.backward() 正常会提供 CuPy 梯度。
        # 也支持手动传入 Python 数值作为上游标量。
        if upstream is not None:
            if not isinstance(upstream, cp.ndarray):
                upstream = cp.asarray(
                    upstream,
                    dtype=cp.float64
                )

            if upstream.size != 1:
                raise ValueError(
                    "CrossEntropy Mean Loss 的上游梯度必须是标量"
                )

            if upstream.dtype not in (cp.float32, cp.float64):
                raise TypeError(
                    "上游梯度必须为 float32 或 float64"
                )

        # ---------- 5. 初始化 logits 梯度 ----------

        if self.logits.grad is None:
            # 与当前 MyTorch Tensor.backward()
            # 的 FP64 梯度初始化规则保持一致。
            self.logits.grad = cp.zeros_like(
                self.logits.data,
                dtype=cp.float64
            )

        # ---------- 6. 调用 CUDA 反向 Kernel ----------

        from .cuda.softmax_cross_entropy_cuda import backward_cuda

        backward_cuda(
            self.logits.data,
            self.target.data,
            self._ce_cache,
            self.logits.grad,
            upstream=upstream,
            accumulate=True
        )

    def _get_inputs(self):
        """
        供 MyTorch 自动求导拓扑排序使用。

        target 是整数标签，不需要传递梯度。
        """

        if self.logits is None:
            return []

        return [self.logits]

    def infer_shape(self, logits, target):
        """
        CrossEntropy Mean Loss 返回标量。
        """
        return ()
