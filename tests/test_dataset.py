import pytest
import torch

from engine.data import TextDataset

TEXT = "hello world, hello engine" * 10


def test_train_and_val_split_the_text_without_overlap():
    dataset = TextDataset(TEXT, val_fraction=0.2)
    all_ids = torch.tensor(dataset.tokenizer.encode(TEXT))
    assert torch.equal(torch.cat([dataset.train_ids, dataset.val_ids]), all_ids)
    assert len(dataset.train_ids) == int(len(all_ids) * 0.8)


def test_batch_shapes_and_targets_are_inputs_moved_by_one():
    dataset = TextDataset(TEXT)
    dataset.train_ids = torch.arange(100)   # ids 0, 1, 2, ... so the next id is always +1
    generator = torch.Generator().manual_seed(0)
    inputs, targets = dataset.get_batch("train", batch_size=4, context_length=8, generator=generator)
    assert inputs.shape == targets.shape == (4, 8)
    assert torch.equal(targets, inputs + 1)


def test_same_seed_gives_the_same_batch():
    dataset = TextDataset(TEXT)
    a, _ = dataset.get_batch("train", 4, 8, torch.Generator().manual_seed(0))
    b, _ = dataset.get_batch("train", 4, 8, torch.Generator().manual_seed(0))
    assert torch.equal(a, b)


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        TextDataset(TEXT).get_batch("test", 4, 8, torch.Generator())
