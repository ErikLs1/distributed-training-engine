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