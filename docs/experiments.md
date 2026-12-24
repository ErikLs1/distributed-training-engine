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


## Pipeline parallelism (GPipe): micro-batches on 2 workers

**Question:** If each batch is cut into micro-batches that flow through the
2 stages one after another, does the bubble shrink as the formula
predicts, and does training get faster? How many micro-batches is best?

**Why it matters:** The model-parallel experiment showed each worker idle
half of every step. Pipelining is the standard way to remove that idle time
while keeping the memory benefit (each worker still holds only its layers).
It is how very large models are trained across many GPUs.

**How the pipeline works (GPipe schedule):** The layers are split exactly as
in model parallelism (worker 0: embeddings + block 0, worker 1: block 1 +
head + loss). The batch of 32 is cut into m micro-batches. Worker 0 sends
micro-batch 1 and immediately starts micro-batch 2, while worker 1 works on
micro-batch 1:

```
model parallel (m = 1):               pipeline (m = 4):
worker 0: [ F ]           [ B ]       worker 0: F1 F2 F3 F4          B1 B2 B3 B4
worker 1:      [ F ][ B ]             worker 1:    F1 F2 F3 F4 B1 B2 B3 B4
```

All forwards first, then all backwards. Each micro-batch's loss is divided
by m, so the gradients that add up over the micro-batches equal the
gradient of the whole batch's average loss, and the optimizer steps once
per batch. The model learns the same thing as with one worker. Code:
`engine/parallel/pipeline_parallel.py`, which reuses ModelParallel's
`_forward` and `_backward` for each micro-batch.


**Results**
| Micro-batches | Rows per piece | Final val loss | Speed (chars/s) |
|---|---|---|---|
| 1 | 32 | 1.897 | 73k |
| 2 | 16 | 1.897 | 88k |
| 4 | 8 | 1.897 | **98k** |
| 8 | 4 | 1.897 | 91k |
| 16 | 2 | 1.897 | 76k |

Time per step (ms), worker 0 / worker 1:
| m | forward | communicate | backward | update | total | compute (fwd + bwd) | bubble measured | bubble formula |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.56 / 3.28 | 13.95 / 13.41 | 10.38 / 10.09 | 0.53 / 0.59 | 27.41 / 27.36 | 12.9 / 13.4 | 51% / 49% | 50% |
| 2 | 2.98 / 3.56 | 8.23 / 7.91 | 11.08 / 10.71 | 0.54 / 0.60 | 22.82 / 22.78 | 14.1 / 14.3 | 36% / 35% | 33% |
| 4 | 3.34 / 3.85 | 5.18 / 4.78 | 11.33 / 11.13 | 0.51 / 0.55 | 20.35 / 20.31 | 14.7 / 15.0 | 25% / 24% | 20% |
| 8 | 4.08 / 4.57 | 4.58 / 4.06 | 12.67 / 12.61 | 0.52 / 0.55 | 21.84 / 21.79 | 16.8 / 17.2 | 21% / 19% | 11% |
| 16 | 5.49 / 5.98 | 5.32 / 4.58 | 15.07 / 15.21 | 0.52 / 0.55 | 26.39 / 26.32 | 20.6 / 21.2 | 20% / 17% | 6% |

Bubble = communicate / total.

| Comparison (best, m = 4) | Speedup |
|---|---|
| vs plain model parallel (m = 1, 73k) | 1.34x |
| vs 1 worker, 1 thread (65k) | 1.51x, scaling efficiency 75% |
| vs 1 worker, 4 threads (138k) | 0.71x |

**Observations**
- Val loss 1.897 and identical sample text for every m: cutting the batch
  into micro-batches does not change what the model learns.
- m = 1 reproduces the model-parallel result (bubble ≈ 50%, 73k chars/s).
- The bubble shrinks with m: 51% → 36% → 25%, close to the formula for
  m = 2 and 4. Beyond m = 8 it stops shrinking (21% → 20%) while the formula
  says 11% → 6%.
- The compute time grows with m, although every run does the same work
  (32 rows): 12.9 ms in one piece, 20.6 ms in 16 pieces. Every operation
  (matrix multiply, softmax, ...) has a fixed start-up cost whatever its
  size; with 16 pieces each worker starts 16 times as many operations, each
  on only 2 rows.
- Why the bubble stays above the formula for large m: the formula assumes
  sending is free and both stages take exactly the same time. In reality
  every message has a fixed cost (m = 16 sends 32 messages per step instead
  of 2, and communicate rises again from 4.58 to 5.32 ms), and worker 1 is
  a bit slower than worker 0 (it also runs the head and the loss), so
  worker 0 waits for it on every piece.
- Two forces pull in opposite directions: a smaller bubble (more pieces is
  better) and less efficient computing plus more messages (fewer pieces is
  better). Here the best balance is m = 4 (98k chars/s, 20.4 ms per step).
- Best scaling efficiency so far: 75%, against 58% for manual data
  parallelism on the same 2 workers.

**Conclusion:** Pipelining works: with 4 micro-batches, 2 workers are 1.34x
faster than plain model parallelism and 1.51x faster than one worker with
1 thread, and the model is unchanged. But more micro-batches is not always
better. The bubble shrinks as the formula predicts only while the pieces
are still big; past 4 pieces, the cost of computing many small pieces and
sending many messages outweighs the smaller bubble. On a GPU the same
trade-off should be stronger, since a GPU needs big pieces to keep its
thousands of cores busy.



## Pipeline schedules: GPipe vs 1F1B

**Question:** Does the 1F1B schedule train the same model as GPipe, at the
same speed, while holding fewer micro-batches in memory?

**Why it matters:** A micro-batch's activations (what its forward computed)
stay in memory until its backward has run. GPipe runs all forwards first,
so it holds every micro-batch at once. On a GPU, activations are often what
fills the memory, so the schedule decides how big a model or batch fits.
1F1B is the schedule large training runs use (Megatron-LM, DeepSpeed).

**How 1F1B works:** The same stages and micro-batches as GPipe, in a
different order: each worker starts a micro-batch's backward as soon as it
can, which frees that micro-batch's activations.

```
GPipe:  worker 0: F1 F2 F3 F4          B1 B2 B3 B4    holds up to 4
        worker 1:    F1 F2 F3 F4 B1 B2 B3 B4          holds up to 4

1F1B:   worker 0: F1 F2    B1 F3 B2 F4 B3    B4       holds up to 2
        worker 1:    F1 B1 F2 B2 F3 B3 F4 B4          holds up to 1
```

Each worker has 3 phases: warm-up (worker s runs stages − 1 − s forwards
first; the last stage runs none), steady (one forward, then one backward)
and cool-down (the backwards that are left). The sends don't wait for
delivery (`dist.isend`): with blocking sends, worker 0 sending micro-batch
2's vectors and worker 1 sending micro-batch 1's gradient at the same time
wait for each other forever (a deadlock; tried, it froze at step 0).
Code: `engine/parallel/pipeline_1f1b.py`. The engine counts the most
micro-batches each worker held at once.

**Results**

Val loss at step 2000: 1.897 in all 12 runs.

| m | Schedule | Held at once (worker 0 / 1) | Rows of activations held (worker 0) | Speed run 1 / run 2 (chars/s) | Average |
|---|---|---|---|---|---|
| 4 | GPipe | 4 / 4 | 32 (the whole batch) | 91.8k / 95.6k | 93.7k |
| 4 | 1F1B | 2 / 1 | 16 | 101.5k / 102.4k | 102.0k |
| 8 | GPipe | 8 / 8 | 32 | 91.5k / 92.6k | 92.1k |
| 8 | 1F1B | 2 / 1 | 8 | 91.3k / 98.2k | 94.8k |
| 16 | GPipe | 16 / 16 | 32 | 75.2k / 74.0k | 74.6k |
| 16 | 1F1B | 2 / 1 | 4 | 79.7k / 80.3k | 80.0k |

Rows held = micro-batches held × rows per micro-batch (32 / m).

Worker 0, time per step (ms), run 1 / run 2:
| m | Schedule | compute (forward + backward) | communicate | total | bubble = communicate / total |
|---|---|---|---|---|---|
| 4 | GPipe | 15.4 / 15.0 | 5.77 / 5.38 | 21.75 / 20.88 | 27% / 26% |
| 4 | 1F1B | 14.5 / 14.4 | 4.63 / 4.54 | 19.65 / 19.48 | 24% / 23% |
| 8 | GPipe | 16.8 / 16.6 | 4.51 / 4.44 | 21.78 / 21.54 | 21% / 21% |
| 8 | 1F1B | 17.3 / 16.3 | 3.96 / 3.50 | 21.80 / 20.28 | 18% / 17% |
| 16 | GPipe | 20.7 / 20.9 | 5.25 / 5.46 | 26.50 / 26.93 | 20% / 20% |
| 16 | 1F1B | 20.7 / 20.4 | 3.75 / 3.87 | 24.95 / 24.80 | 15% / 16% |

Worker 1's bubble is 1–3 points lower than worker 0's in every run.

**Observations**
- Same model: val loss 1.897 and identical sample text in all 12 runs. The
  order of forwards and backwards does not change the gradients.
- Memory, as predicted: GPipe holds all m micro-batches (4, 8, 16), so it
  always holds the activations of the whole batch (32 rows), whatever m
  is. 1F1B holds at most 2 on worker 0 and 1 on worker 1 for every m, so
  its memory falls as m grows: half the batch at m = 4, 1/8 at m = 16.
- So with GPipe, more micro-batches shrink the bubble but never the memory;
  with 1F1B they shrink both. That is why 1F1B can use many micro-batches.
- The compute time is the same for both schedules at the same m (e.g.
  20.7 ms at m = 16): the schedule only changes the order, not the work.
- 1F1B was a little faster in every pair (3–9% on average), not "the same"
  as the theory says. The difference is all in "communicate", which is
  lower for 1F1B in all 6 pairs (by 0.5–1.6 ms). A likely reason: 1F1B's
  sends don't wait for delivery, so a worker starts computing while its
  message is still travelling; GPipe's sends wait. Not tested yet (it would
  need GPipe with non-blocking sends).
- The speed difference is close to the run-to-run variation (GPipe at
  m = 4 measured 92k–98k across this and the previous experiment), so it is
  a small effect. The memory result does not vary at all.
- m = 4 is still the fastest for both schedules, as in the GPipe
  experiment.

**Conclusion:** 1F1B trains exactly the same model as GPipe at the same or
slightly better speed, and its memory for activations does not grow with
the number of micro-batches: each worker holds at most (number of stages)
micro-batches, against all m for GPipe. With 16 micro-batches, worker 0
holds activations for 4 rows instead of 32, 8 times less. On this tiny CPU
model memory doesn't limit anything, but on a GPU it decides how big a
model, batch or context fits.
