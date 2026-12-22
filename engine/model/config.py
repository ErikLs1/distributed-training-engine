from dataclasses import dataclass


@dataclass
class ModelConfig:
    """All the settings that decide the model's size and shape."""

    vocab_size: int            # how many different characters exist
    context_length: int        # how many characters the model sees at once
    num_layers: int = 2        # how many blocks are stacked
    embedding_dim: int = 64    # how many numbers describe each character
    num_heads: int = 2         # how many attention heads each block has
    dropout: float = 0.0       # fraction of values switched off while training

    def __post_init__(self):
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must divide evenly by num_heads")

    @property
    def head_dim(self):
        """How many numbers each attention head works with."""
        return self.embedding_dim // self.num_heads