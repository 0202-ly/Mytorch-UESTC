# mytorch/loss.py

from .tensor import Tensor
from .function import (
    MSE,
    WeightedMSE,
    LogSoftmaxOp,
    NLLLossOp,
    CrossEntropyOp
    
)
from .modules import Module


class _Loss(Module):
    """
    损失基类。
    reduction 当前主要保留接口，具体 Function 内部默认 mean。
    """
    reduction: str

    def __init__(self, reduction: str = "mean") -> None:
        super(_Loss, self).__init__()
        self.reduction = reduction


class MSELoss(_Loss):
    def __init__(self, reduction: str = "mean", fused: bool = False) -> None:
        """
        均方误差。
        """
        super().__init__(reduction)

        if reduction != "mean":
            raise NotImplementedError(
                "当前 MSELoss 只支持 reduction='mean'"
            )

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return MSE()(input, target)


class WeightedMSELoss(_Loss):
    def __init__(self, weights, reduction: str = "mean") -> None:
        super().__init__(reduction)
        if reduction != "mean":
            raise NotImplementedError(
                "当前 WeightedMSELoss 只支持 reduction='mean'"
            )
        self.weights = weights

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return WeightedMSE()(input, target, self.weights)




class CrossEntropyLoss(_Loss):
    """
    多分类交叉熵损失函数。
    """

    def __init__(
        self,
        reduction: str = "mean",
        backend: str = "reference",
        validate_targets: bool = False
    ) -> None:

        super().__init__(reduction)

        # ---------- 1. 检查 reduction ----------

        if reduction != "mean":
            raise NotImplementedError(
                "CrossEntropyLoss 当前只支持 "
                "reduction='mean'"
            )

        # ---------- 2. 检查 backend ----------

        if backend not in ("reference", "cuda"):
            raise ValueError(
                f"不支持的 CrossEntropy backend: {backend}，"
                "可选 'reference' 或 'cuda'"
            )

        self.backend = backend
        self.validate_targets = bool(validate_targets)

    def forward(
        self,
        input: Tensor,
        target: Tensor
    ) -> Tensor:
        """
        前向计算交叉熵损失。

        返回：
            标量 Tensor，表示 Batch Mean Loss。
        """

        # ---------- 2. 设备一致性检查 ----------

        if input.device() != target.device():
            raise ValueError(
                "input 和 target 必须位于同一设备，"
                f"input={input.device()}, "
                f"target={target.device()}"
            )

        # ---------- 3. 检查 logits 形状 ----------

        if input.data.ndim != 2:
            raise ValueError(
                "CrossEntropyLoss 要求 logits 为二维 (N, C)，"
                f"实际 shape={input.data.shape}"
            )

        N, C = input.data.shape

        if N <= 0:
            raise ValueError(
                "Batch Size 必须大于 0"
            )

        if C <= 0:
            raise ValueError(
                "类别数量必须大于 0"
            )

        # ---------- 4. 检查 logits dtype ----------

        if input.data.dtype.kind != "f":
            raise TypeError(
                "logits 必须是浮点数类型，"
                f"实际 dtype={input.data.dtype}"
            )

        # ---------- 5. 检查 target 形状 ----------

        if target.data.shape not in ((N,), (N, 1)):
            raise ValueError(
                f"target 形状必须为 ({N},) 或 ({N}, 1)，"
                f"实际 shape={target.data.shape}"
            )

        # ---------- 6. 检查 target dtype ----------

        target_dtype = target.data.dtype

        if (
            target_dtype.kind != "i"
            or target_dtype.itemsize not in (4, 8)
        ):
            raise TypeError(
                "target 必须使用 int32 或 int64 类别索引，"
                f"实际 dtype={target_dtype}"
            )

        # ---------- 7. target 不允许求导 ----------

        if target.requires_grad:
            raise ValueError(
                "target 是离散类别标签，不支持自动求导"
            )


        if self.backend == "cuda":

            if input.device() != "cuda":
                raise ValueError(
                    "backend='cuda' 要求输入位于 CUDA 设备"
                )


            return CrossEntropyOp(
                validate_targets=False
            )(input, target)


        labels_1d = Tensor(
            target.data.reshape(-1),
            requires_grad=False
        )

        # 计算 LogSoftmax
        log_probs = LogSoftmaxOp()(input)

        # 计算 NLLLoss
        loss = NLLLossOp()(
            log_probs,
            labels_1d
        )

        return loss
