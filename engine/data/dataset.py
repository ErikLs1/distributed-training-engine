from pathlib import Path

import torch

from engine.data.tokenizer import CharTokenizer


class TextDataset:
    """
    A text stored as numbers, split into a training part and a validation part.

    The model learns from the training part. The validation part is kept
    aside to check how well the model does on text it has never seen.
    """

    def __init__(self, text, val_fraction=0.1):
        self.tokenizer = CharTokenizer(text)
        ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)

        # Split once, before any batches are made, so no validation text ever ends up in training
        split_point = int(len(ids) * (1 - val_fraction))
        self.train_ids = ids[:split_point]
        self.val_ids = ids[split_point:]

    @classmethod
    def from_file(cls, path, val_fraction=0.1):
        """Build a dataset from a text file."""
        text = Path(path).read_text(encoding="utf-8")
        return cls(text, val_fraction)

    def get_batch(self, split, batch_size, context_length, generator, device="cpu"):
        """
        Pick batch_size random windows of text from the "train" or "val" part.
        """
        if split == "train":
            ids = self.train_ids
        elif split == "val":
            ids = self.val_ids
        else:
            raise ValueError(f'split must be "train" or "val", not {split!r}')

        # A random starting point for each window
        starts = torch.randint(len(ids) - context_length, (batch_size,), generator=generator)

        inputs = torch.stack([ids[start:start + context_length] for start in starts])
        targets = torch.stack([ids[start + 1:start + 1 + context_length] for start in starts])
        return inputs.to(device), targets.to(device)