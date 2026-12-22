import torch

from engine.model import ModelConfig
from engine.model.attention import CausalSelfAttention


def make_attention():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=10, context_length=8, embedding_dim=16, num_heads=2)
    return CausalSelfAttention(config).eval()


def test_output_has_the_same_shape_as_the_input():
    x = torch.randn(3, 8, 16)
    assert make_attention()(x).shape == (3, 8, 16)


def test_attention_cannot_see_the_future():
    # Change only the last position. All earlier positions must give exactly
    # the same output, because they are not allowed to look ahead.
    attention = make_attention()
    x = torch.randn(1, 8, 16)
    changed = x.clone()
    changed[0, -1] += 1.0
    before, after = attention(x), attention(changed)
    assert torch.allclose(before[:, :-1], after[:, :-1])
    assert not torch.allclose(before[:, -1], after[:, -1])
