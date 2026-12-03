class DistributedContext:
    """
    保存当前训练进程的分布式上下文信息。

    Args:
        rank:
            当前 Worker 在所有训练 Worker 中的唯一编号。
            合法范围为 [0, world_size)。

        world_size:
            参与分布式训练的 Worker 总数。
            不包含 Parameter Server。
    """

    def __init__(self, rank: int, world_size: int):
        if not isinstance(rank, int):
            raise TypeError("rank must be an integer")

        if not isinstance(world_size, int):
            raise TypeError("world_size must be an integer")

        if world_size <= 0:
            raise ValueError("world_size must be greater than 0")

        if rank < 0 or rank >= world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, "
                f"but got rank={rank}, world_size={world_size}"
            )

        self.rank = rank
        self.world_size = world_size

    def __repr__(self):
        return (
            f"DistributedContext("
            f"rank={self.rank}, "
            f"world_size={self.world_size})"
        )