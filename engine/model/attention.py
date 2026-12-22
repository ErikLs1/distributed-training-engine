import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """
    Lets every position collect information from the positions before it.

    Each position makes three vectors:
      query: what am I looking for?
      key:   what do I contain?
      value: what do I pass on if someone is interested?
    A position compares its query with the keys of all earlier positions,
    and takes a weighted mix of their values. "Causal" means it may never
    look at later positions, because those hold the answers it must predict.
    """

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim

        self.query = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.key = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.value = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.output = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

        # future_mask[i, j] is True when position j comes after position i
        size = config.context_length
        future_mask = torch.triu(torch.ones(size, size, dtype=torch.bool), diagonal=1)
        self.register_buffer("future_mask", future_mask, persistent=False)

    def forward(self, x):
        # x: (batch, positions, embedding_dim)
        positions = x.shape[1]

        # (batch, heads, positions, head_dim)
        queries = self._split_heads(self.query(x))
        keys = self._split_heads(self.key(x))
        values = self._split_heads(self.value(x))

        # How well each position's query matches every position's key
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)

        # Block the future: a score of -inf becomes a weight of 0 after softmax
        scores = scores.masked_fill(self.future_mask[:positions, :positions], float("-inf"))

        # Turn scores into weights that add up to 1 for each position
        weights = self.dropout(torch.softmax(scores, dim=-1))

        # Mix the values using those weights: (batch, heads, positions, head_dim)
        mixed = weights @ values
        return self.dropout(self.output(self._merge_heads(mixed)))

    def _split_heads(self, x):
        """(batch, positions, embedding_dim) -> (batch, heads, positions, head_dim)"""
        batch, positions, _ = x.shape
        return x.view(batch, positions, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        """(batch, heads, positions, head_dim) -> (batch, positions, embedding_dim)"""
        batch, _, positions, _ = x.shape
        return x.transpose(1, 2).reshape(batch, positions, self.num_heads * self.head_dim)
