import math

import torch

from engine.model import ModelConfig, Transformer


def make_model():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=10, context_length=8, num_layers=2,
                         embedding_dim=16, num_heads=2)
    return Transformer(config).eval()     # eval: dropout off, results repeatable


def test_a_score_for_every_character_at_every_position():
    scores, loss = make_model()(torch.randint(10, (3, 8)))
    assert scores.shape == (3, 8, 10)
    assert loss is None


def test_whole_model_cannot_see_the_future():
    model = make_model()
    ids = torch.randint(10, (1, 8))
    changed = ids.clone()
    changed[0, -1] = (ids[0, -1] + 1) % 10
    before, _ = model(ids)
    after, _ = model(changed)
    assert torch.allclose(before[:, :-1], after[:, :-1])


def test_untrained_model_is_close_to_guessing():
    # With 10 characters, random guessing gives a loss of ln(10), about 2.3
    _, loss = make_model()(torch.randint(10, (4, 8)), targets=torch.randint(10, (4, 8)))
    assert abs(loss.item() - math.log(10)) < 0.5


def test_model_can_memorize_one_batch():
    # If the model can't even learn 4 fixed examples, something is broken
    model = make_model().train()
    ids, targets = torch.randint(10, (4, 8)), torch.randint(10, (4, 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(200):
        _, loss = model(ids, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_generate_adds_the_requested_number_of_characters():
    start = torch.zeros((1, 1), dtype=torch.long)
    out = make_model().generate(start, max_new_characters=20)   # longer than context_length
    assert out.shape == (1, 21)
    assert out.min() >= 0 and out.max() < 10
