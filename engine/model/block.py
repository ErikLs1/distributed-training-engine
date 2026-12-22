import torch.nn as nn

from engine.model.attention import CausalSelfAttention
from engine.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """
    One layer of the model: attention, then feed-forward.

    The model is a stack of these. Later, model and pipeline parallelism
    will place different blocks on different devices.
    """

    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x