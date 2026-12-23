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
