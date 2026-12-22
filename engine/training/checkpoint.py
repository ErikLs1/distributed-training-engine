from pathlib import Path

import torch


class Checkpoint:
    """
    Saves the full training state to a file and loads it back, so a run
    can stop and later continue exactly where it left off.
    """

    def __init__(self, path):
        self.path = Path(path)

    def exists(self):
        return self.path.exists()

    def save(self, trainer):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Write to a temporary file first, then swap it in with one rename.
        # If the program crashes while writing, the previous checkpoint is
        # still intact instead of half-overwritten.
        temporary = self.path.with_name(self.path.name + ".tmp")
        torch.save(trainer.state_dict(), temporary)
        temporary.replace(self.path)

    def load(self, trainer):
        # Load onto the CPU first; the trainer moves things where they belong
        state = torch.load(self.path, map_location="cpu")
        trainer.load_state_dict(state)
