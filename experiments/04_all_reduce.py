"""
Run with:
    uv run torchrun --standalone --nproc_per_node=2 experiments/04_all_reduce.py

torchrun starts this same file twice, as two separate processes. Each one
gets a different rank (0 or 1), so each can tell which worker it is.
"""

import torch
import torch.distributed as dist

def main():
    # Connect the processes. Gloo is PyTorch's backend for CPUs.
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()             # which worker am I? 0 or 1
    world_size = dist.get_world_size() # how many workers in total? 2

    # Each process holds a different number. all_reduce adds them up and gives every process the total.
    number = torch.tensor([10.0 * (rank + 1)])  # rank 0: 10, rank 1: 20
    print(f"[rank {rank}] before all_reduce: {number.item()}")
    dist.all_reduce(number)  # default operation: sum
    print(f"[rank {rank}] after all_reduce:  {number.item()}")
    dist.barrier()  # wait for each other before part 2

    # Same seed, so both processes create the same 8 examples
    torch.manual_seed(0)
    X = torch.randn(8, 3, dtype=torch.float64)
    true_w = torch.tensor([2.0, -1.0, 0.5], dtype=torch.float64)
    y = X @ true_w

    # Each worker keeps only its own half of the data
    size = len(X) // world_size
    X_mine = X[rank * size:(rank + 1) * size]
    y_mine = y[rank * size:(rank + 1) * size]

    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)  # this worker's copy
    w_check = torch.zeros(3, dtype=torch.float64, requires_grad=True)  # one worker, all data
    for step in range(200):
        # Data parallel: gradient on my half, then average with the other worker
        loss = torch.mean((X_mine @ w - y_mine) ** 2)
        loss.backward()
        dist.all_reduce(w.grad)  # sum the gradients of all workers
        w.grad /= world_size  # sum -> average
        with torch.no_grad():
            w -= 0.1 * w.grad
        w.grad.zero_()

        # Reference: the same training on all the data, in this process only
        loss_check = torch.mean((X @ w_check - y) ** 2)
        loss_check.backward()
        with torch.no_grad():
            w_check -= 0.1 * w_check.grad
        w_check.grad.zero_()

        # Collect every worker's weights, to check they ended up identical
    all_w = [torch.zeros(3, dtype=torch.float64) for _ in range(world_size)]
    dist.all_gather(all_w, w.detach())

    if rank == 0:
        print("weights on each worker:", [t.numpy().round(3) for t in all_w])
        print("workers agree?        ", all(torch.allclose(t, all_w[0]) for t in all_w))
        print("same as one worker?   ", torch.allclose(w, w_check))

    dist.destroy_process_group()

if __name__ == "__main__":
    main()