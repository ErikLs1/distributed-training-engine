import torch.nn as nn


class FeedForward(nn.Module):
    """
    A small two-layer network, applied to
    every position on its own. Attention gathers information from other
    positions; this part works with what was gathered.
    """

    def __init__(self, config):
        super().__init__()
        hidden_dim = 4 * config.embedding_dim
        self.expand = nn.Linear(config.embedding_dim, hidden_dim)
        self.activation = nn.GELU()
        self.shrink = nn.Linear(hidden_dim, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # x: (batch, positions, embedding_dim), and the same shape comes out
        x = self.expand(x)
        x = self.activation(x)
        x = self.shrink(x)
        return self.dropout(x)