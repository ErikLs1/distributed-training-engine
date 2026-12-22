"""
Run with:
    uv run torchrun --standalone --nproc_per_node=2 experiments/05_speed.py

For each setting, the same training step is timed twice:
  1. One worker on the whole batch (rank 0 alone, rank 1 waits).
  2. Two workers, each on half the batch, averaging gradients with all_reduce.
"""

import time

import torch
import torch.distributed as dist
import torch.nn as nn

# (model width, examples per step). First the model grows, then the batch.
SETTINGS = [
    (16, 256), (512, 256), (2048, 256),
    (1024, 1024), (1024, 4096), (1024, 16384),
]
STEPS = 10                             # timed steps per measurement
WARMUP = 3                             # untimed steps first (the first ones are slow)

def make_model(width):
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(width, width), nn.Tanh(),
        nn.Linear(width, width), nn.Tanh(),
        nn.Linear(width, 1),
    )


def train(model, X, y, world_size):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    total = communicating = 0.0
    for step in range(WARMUP + STEPS):
        start = time.perf_counter()
        optimizer.zero_grad()
        loss = torch.mean((model(X) - y) ** 2)
        loss.backward()

        comm_start = time.perf_counter()
        if world_size > 1:
            for p in model.parameters():
                dist.all_reduce(p.grad)
                p.grad /= world_size
        comm_end = time.perf_counter()

        optimizer.step()
        if step >= WARMUP:
            total += time.perf_counter() - start
            communicating += comm_end - comm_start
    return total, communicating

def main():
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if rank == 0:
        print(f"{'width':>6} {'batch':>6} {'weights':>10} {'1 worker':>10} {'2 workers':>10}"
              f" {'of which comm.':>15} {'speedup':>8}")

    for width, batch in SETTINGS:
        torch.manual_seed(1)
        X = torch.randn(batch, width)
        y = torch.randn(batch, 1)

        # 1. One worker, whole batch. The other process just waits.
        if rank == 0:
            one_time, _ = train(make_model(width), X, y, world_size=1)
        dist.barrier()

        # 2. Every worker on its own share of the batch
        share = batch // world_size
        X_mine = X[rank * share:(rank + 1) * share]
        y_mine = y[rank * share:(rank + 1) * share]
        two_time, comm_time = train(make_model(width), X_mine, y_mine, world_size)

        # The step is only done when the slowest worker is done
        slowest = torch.tensor([two_time, comm_time])
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)

        if rank == 0:
            weights = sum(p.numel() for p in make_model(width).parameters())
            ms = lambda seconds: f"{1000 * seconds / STEPS:.2f} ms"
            print(f"{width:>6} {batch:>6} {weights:>10,} {ms(one_time):>10} {ms(slowest[0]):>10}"
                  f" {ms(slowest[1]):>15} {one_time / slowest[0].item():>7.2f}x")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()

"""
    Data parallelism only speeds up training when each worker's calculation takes clearly longer than sending its gradients. 
    On a single Mac, the two processes also share same hardware, which limits the speedup to about 1.2x in this test.

"""
