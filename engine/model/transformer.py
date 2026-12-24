import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.model.block import TransformerBlock


class Transformer(nn.Module):
    """
    The whole model: character ids in, a score for every possible next
    character out.

        ids -> embeddings -> block -> block -> ... -> final norm -> head -> scores
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

    def forward(self, ids, targets=None):
        """
        ids:     (batch, positions) character ids
        targets: (batch, positions) the correct next characters, or None

        Returns (scores, loss). scores is (batch, positions, vocab_size).
        loss is None when no targets are given.
        """
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        scores = self.output(x)

        if targets is None:
            return scores, None
        return scores, self.loss(scores, targets)

    # The three parts of forward, separately, so that model parallelism can
    # run them on different workers

    def embed(self, ids):
        """Each id becomes a vector: what the character is + where it stands."""
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.dropout(x)

    def output(self, x):
        """The last block's vectors become a score for every possible next character."""
        return self.head(self.final_norm(x))

    def loss(self, scores, targets):
        """Cross-entropy: low when the correct next character got a high score."""
        return F.cross_entropy(scores.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, ids, max_new_characters, generator=None):
        """Write new text: predict the next character, add it, repeat."""
        for _ in range(max_new_characters):
            visible = ids[:, -self.config.context_length:]   # the model's window
            scores, _ = self(visible)
            last_scores = scores[:, -1, :]                   # only the newest position
            probabilities = torch.softmax(last_scores, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1, generator=generator)
            ids = torch.cat([ids, next_id], dim=1)
        return ids
