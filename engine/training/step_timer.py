import time
from contextlib import contextmanager

import torch


class StepTimer:
    """
    Measures how long each phase of a training step takes.
    """

    def __init__(self, device):
        self.device = device
        self.seconds = {}     # phase name -> total seconds
        self.counts = {}      # phase name -> how many times it was measured

    @contextmanager
    def phase(self, name):
        self._wait_for_device()
        start = time.perf_counter()
        yield
        self._wait_for_device()
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start
        self.counts[name] = self.counts.get(name, 0) + 1

    def milliseconds_per_step(self):
        """Average time of each phase, in milliseconds."""
        return {name: 1000 * self.seconds[name] / self.counts[name] for name in self.seconds}

    def describe(self):
        phases = self.milliseconds_per_step()
        parts = [f"{name} {ms:.2f} ms" for name, ms in phases.items()]
        return "time per step: " + " | ".join(parts) + f" | total {sum(phases.values()):.2f} ms"

    def _wait_for_device(self):
        # A GPU works in the background: Python continues before the GPU has
        # finished. Waiting here makes the clock measure the GPU's real work.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)