from torch.nn.parallel import DistributedDataParallel


class PyTorchDDP:
    """
    DistributedDataParallel (DDP).

    The idea is the same as ManualDataParallel: every worker holds a full
    copy of the model, trains on its share of the batch, and the gradients
    are averaged. Two things make DDP faster:
      1. Buckets: it packs many small gradients into a few big messages
         (25 MB each by default), instead of one message per weight tensor.
      2. Overlap: it sends a bucket as soon as its gradients are ready,
         while backward is still computing the rest.
    So the averaging happens inside loss.backward(), and there is nothing
    left to do afterwards.
    """

    def __init__(self, environment):
        if not environment.started_by_torchrun:
            raise ValueError("ddp needs several workers: start it with torchrun")
        self.environment = environment

    def prepare(self, model):
        """Wrap the model. DDP copies worker 0's weights to everyone here."""
        on_gpu = self.environment.device.type == "cuda"
        return DistributedDataParallel(
            model,
            device_ids=[self.environment.local_rank] if on_gpu else None,
            broadcast_buffers=False,
        )

    def synchronize_gradients(self, model):
        """Nothing to do: DDP already averaged the gradients during backward."""