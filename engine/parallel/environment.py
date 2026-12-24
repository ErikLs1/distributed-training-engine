import os

import torch
import torch.distributed as dist


class DistributedEnvironment:
    """
    Answers "who am I, and how many workers are there?"

    torchrun starts several copies of the program and tells each one its
    place through environment variables: RANK (0, 1, ...), WORLD_SIZE (how
    many workers) and LOCAL_RANK (which GPU on this machine). Started with
    plain python, there is just one worker.
    """

    def __init__(self, device_type):
        self.started_by_torchrun = "RANK" in os.environ
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if device_type == "cuda":
            # One GPU per worker: worker 0 uses cuda:0, worker 1 uses cuda:1, ...
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
            self.backend = "nccl"  # NVIDIA's library for GPU-to-GPU messages
        elif device_type == "mps" and self.world_size > 1:
            raise ValueError("the Mac GPU (mps) can't be shared by several workers; use cpu")
        else:
            self.device = torch.device(device_type)
            self.backend = "gloo"  # PyTorch's library for messages between CPUs

    @property
    def is_main(self):
        """Worker 0 is the one that prints and saves files."""
        return self.rank == 0

    def my_rows(self, batch):
        """This worker's rows of a full batch: worker 0 gets the first part, and so on."""
        if len(batch) % self.world_size != 0:
            raise ValueError(f"a batch of {len(batch)} rows can't be split evenly "
                             f"between {self.world_size} workers")
        share = len(batch) // self.world_size
        start = self.rank * share
        return batch[start:start + share]

    def start(self):
        """Connect the workers to each other (only needed under torchrun)."""
        if self.started_by_torchrun and not dist.is_initialized():
            dist.init_process_group(backend=self.backend)

    def wait_for_all(self):
        """Every worker waits here until all workers have arrived."""
        if dist.is_initialized():
            dist.barrier()

    def stop(self):
        if dist.is_initialized():
            dist.destroy_process_group()
