from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """All the settings that decide how the model is trained."""

    batch_size: int = 32          # windows of text per training step
    max_steps: int = 2000         # how many training steps to run
    learning_rate: float = 1e-3   # how big each update step is
    eval_interval: int = 250      # check the loss every this many steps
    eval_batches: int = 20        # how many batches to average when checking
    seed: int = 0                 # same seed -> same run, every time
    device: str = "cpu"           # "cpu", "mps" (Mac GPU) or "cuda" (NVIDIA GPU)
    checkpoint_path: str | None = None   # where to save progress; None = don't save
