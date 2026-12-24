import torch
import torch.distributed as dist

from engine.parallel.strategy import Strategy


class ManualDataParallel(Strategy):
    """
    Every worker holds a full copy of the model and trains on its own share of each bach. After every backward
    pass, the workers average their gradients, so every copy makes the same update and they stay identical.
    """

    def __init__(self, environment):
        if not environment.started_by_torchrun:
            raise ValueError("data_parallel needs several workers: start it with torchrun")
        super().__init__(environment)

    @torch.no_grad()
    def prepare(self, model):
        """Make every worker start from worker 0's weights."""
        for weight in model.parameters():
            dist.broadcast(weight, src=0)
        return model

    def batch_share(self, batch):
        """Each worker trains on its own part of the batch."""
        return self.environment.my_rows(batch)

    def synchronize_gradients(self, model):
        """Average every gradient across all workers."""
        for weight in model.parameters():
            if weight.grad is not None:
                dist.all_reduce(weight.grad)  # sum over the workers
                weight.grad /= self.environment.world_size  # sum -> average
