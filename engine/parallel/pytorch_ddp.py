import inspect

from torch.nn.parallel import DistributedDataParallel

from engine.parallel.strategy import Strategy

# Buffers are saved tensors that are not trained; ours is only the attention's
# future mask. It never changes, so it only needs copying from worker 0 once at
# the start, not on every forward pass. PyTorch 2.16 renamed the option that
# controls this, and GPU services often run an older PyTorch, so use whichever
# name the installed version has.
if "forward_sync_buffers" in inspect.signature(DistributedDataParallel.__init__).parameters:
    NO_BUFFER_SYNC = {"forward_sync_buffers": False}
else:
    NO_BUFFER_SYNC = {"broadcast_buffers": False}


class PyTorchDDP(Strategy):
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
        super().__init__(environment)

    def prepare(self, model):
        """Wrap the model. DDP copies worker 0's weights to everyone here."""
        on_gpu = self.environment.device.type == "cuda"
        return DistributedDataParallel(
            model,
            device_ids=[self.environment.local_rank] if on_gpu else None,
            **NO_BUFFER_SYNC,
        )

    def batch_share(self, batch):
        """Each worker trains on its own part of the batch."""
        return self.environment.my_rows(batch)

    # synchronize_gradients is not replaced: it does nothing, because DDP
    # already averaged the gradients during backward