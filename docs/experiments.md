## Single-device reference, CPU vs Mac GPU

**Setup:** Apple M3, model 112,512 weights (2 layers, 64 dim,
context 64), batch 32, lr 1e-3, seed 0.

**Results**
| Device | Steps | Final val loss | Speed (chars/s) |
|---|---|---|---|
| CPU | 2000 | 1.897 | 120k–150k (varied during run) |
| mps | 5000 | 1.705 | ~327k (steady) |

**Observations**
- Loss values identical on CPU and mps for the first 2000 steps: training is
  repeatable across devices.
- mps about 2.4x faster than CPU on this tiny model. Single run each, not a
  controlled comparison.
- Val loss still falling at 5000 steps.

## Data parallelism on 2 CPU workers
**Question:** Does training on 2 data-parallel workers give the same model as
training on 1 worker, and is it faster?

**Why it matters:** Every speedup claimed later is only meaningful if the
parallel version trains the same model. This is the first strategy in the
engine, so its correctness has to be shown first.

**Setup:** Apple M3, PyTorch 2.16.0, configs/debug.yaml
(2 layers, 64 dim, context 64, batch 32, lr 1e-3, seed 0), 2000 steps, CPU.

**Results**
| Run | Steps | Final val loss | Speed (chars/s) |
|---|---|---|---|
| 1 worker, 4 threads (default) | 2000 | 1.897 | ~154k (two runs: 149k, 154k) |
| 2 workers × 1 thread (data parallel) | 2000 | 1.897 | ~84k |
| 1 worker, 1 thread | 1000 | 2.060 | ~72k |
| 1 worker, 2 threads | 1000 | 2.060 | ~115k |

| Comparison | Speedup |
|---|---|
| 2 workers vs 1 worker with 1 thread (adding a worker) | 1.16x |
| 2 workers vs 1 worker with 2 threads (same hardware) | 0.73x |
| 2 workers vs 1 worker with default threads | 0.54x |

**Observations**
- Losses identical at every check from step 0 to 2000, and the generated
  sample text is identical too: data parallelism trained the same model.
- The thread count changes only the speed, never the losses: every run
  processes the same batches, just faster or slower.
- Adding a second worker gave 1.16x, far from the ideal 2x. Scaling
  efficiency = 1.16 / 2 = 58%.
- One process with 2 threads beat two processes with 1 thread each (115k vs
  84k). Threads in one process share memory; separate processes must send
  every gradient to each other after every step (112k numbers, one message
  per weight tensor).

## Manual data parallelism vs PyTorch DDP

**Question:** Does PyTorch's DDP train the same model as manual data
parallelism, and is it faster? Where does each spend its time?

**Why it matters:** The previous experiment showed that synchronizing
gradients made 2 workers slower than 1. DDP is what real projects use; if it
is faster, the reason shows which communication costs matter.

**Results**
| Run | Final val loss | Speed (chars/s) | forward | backward | synchronize | update | total |
|---|---|---|---|---|---|---|---|
| 1 worker (4 threads) | 1.897 | 152k–156k | 3.6 ms | 8.2 ms | – | 1.1 ms | 12.9 ms |
| 2 workers, manual | 1.897 | 83k–84k | 3.6 ms | 10.9 ms | 8.9 ms | 0.9 ms | 24.2 ms |
| 2 workers, DDP | 1.897 | 121k–124k | 3.6 ms | 11.8 ms | 0 (in backward) | 0.9 ms | 16.3 ms |

**Observations**
- Losses and sample text identical for all three strategies.
- DDP 1.47x faster than the manual version.
- Manual: 8.9 ms of each 24.2 ms step is spent synchronizing (37 messages,
  one per weight tensor). DDP: synchronizing happens inside backward and adds
  only about 1 ms, so communication costs about 9x less.
- Even with communication removed, each worker's compute (15.4 ms with 1
  thread on half the batch) is slower than one worker's (12.9 ms with 4
  threads on the full batch). On this Mac the bottleneck is now compute, not
  communication.
- Timer check: 2048 characters / 12.9 ms ≈ 159k chars/s, matching the
  printed speed.

**Conclusion:** DDP trains the same model and has much cheaper
communication than the manual version. Data parallelism still doesn't pay
off on one Mac CPU, because 2 single-thread processes compute more slowly
than one 4-thread process. A real speedup needs separate devices (GPUs).


## Model parallelism: layers split across 2 workers

**Question:** Does splitting the layers between 2 workers train the same
model? How much of each step does each worker spend waiting?

**Why it matters:** Model parallelism is how a model too big for one device
gets trained. Its cost is idle time, the "bubble", which pipeline
parallelism (next) tries to shrink. This measures the starting point.

**Commands**
```
uv run python -m engine.train --config configs/debug.yaml --checkpoint-path checkpoints/mp_ref.pt
OMP_NUM_THREADS=1 uv run python -m engine.train --config configs/debug.yaml --checkpoint-path checkpoints/mp_ref1.pt
uv run torchrun --standalone --nproc_per_node=2 -m engine.train --config configs/debug.yaml --strategy model_parallel --checkpoint-path checkpoints/mp.pt
# resume check: stop at 500, continue to 1000
uv run torchrun --standalone --nproc_per_node=2 -m engine.train --config configs/debug.yaml --strategy model_parallel --max-steps 500 --checkpoint-path checkpoints/mp_resume.pt
uv run torchrun --standalone --nproc_per_node=2 -m engine.train --config configs/debug.yaml --strategy model_parallel --max-steps 1000 --checkpoint-path checkpoints/mp_resume.pt --resume
```

**Results**
| Run | Final val loss | Speed (chars/s) |
|---|---|---|
| 1 worker, 4 threads | 1.897 | 138k |
| 1 worker, 1 thread | 1.897 | 65k |
| 2 workers, model parallel (2 runs) | 1.897 | 69k, 65k |

Time per step in the model-parallel runs (ms):
| Run | Worker | forward | communicate | backward | update | total | bubble = communicate / total |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 2.81 | 14.76 | 10.94 | 0.58 | 29.09 | 51% |
| 1 | 1 | 3.61 | 14.25 | 10.47 | 0.68 | 29.02 | 49% |
| 2 | 0 | 3.14 | 15.62 | 11.53 | 0.65 | 30.95 | 50% |
| 2 | 1 | 3.85 | 15.44 | 10.92 | 0.73 | 30.94 | 50% |

Resume check: after stopping at step 500, steps 750 (2.080 / 2.132) and
1000 (2.000 / 2.060) match the uninterrupted run.

**Observations**
- Losses identical to one worker at every check, and the sample text is
  identical too: the vectors sent forward and the gradients sent back are
  correct, and gather_weights puts the two halves back together correctly.
- The two workers take turns. Worker 0 can't start its backward until
  worker 1 has finished, and worker 1 can't start its forward until worker 0
  has finished:
  ```
  worker 0:  [fwd 2.8]------- waiting 14.8 -----[ backward 10.9 ]
  worker 1:  -wait-[fwd 3.6][ backward 10.5 ]------ waiting ------
  ```
- "communicate" is almost all waiting, not sending: each worker's waiting
  time is about the other worker's working time (worker 0 waits 14.8 ms,
  worker 1 works 3.6 + 10.5 = 14.1 ms).
- Measured bubble 49–51%, matching the formula's 50%.
- Each worker computes only about half of the step (14.3 ms and 14.8 ms);
  together about 29 ms, close to the 30.8 ms of one worker with 1 thread.
  The work is split, but the halves run one after the other, so nothing is
  gained in speed.
- Worker 1's forward is slower (3.6 vs 2.8 ms) because it also runs the
  final norm, the head and the loss. The totals are close, so the two stages
  are fairly balanced.

**Conclusion:** Splitting the layers between 2 workers trains exactly the
same model, and resuming works. It is not faster (65–69k chars/s, the same
as one worker with 1 thread), because each worker is idle half of every
step, as the bubble formula predicts. Its benefit is memory: each worker
holds only half the weights, so a model too big for one device can still be
trained.
