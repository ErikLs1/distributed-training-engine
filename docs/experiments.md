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
