import torch

from engine.data import TextDataset
from engine.model import ModelConfig, Transformer
from engine.training import Checkpoint, Trainer, TrainingConfig

TEXT = "abcdefgh" * 100


def make_trainer(max_steps, weights_seed=0):
    dataset = TextDataset(TEXT)
    torch.manual_seed(weights_seed)
    model = Transformer(ModelConfig(vocab_size=dataset.tokenizer.vocab_size, context_length=8,
                                    embedding_dim=16, num_heads=2, dropout=0.1))
    config = TrainingConfig(batch_size=8, max_steps=max_steps, learning_rate=1e-2,
                            eval_interval=10, eval_batches=2)
    return Trainer(model, dataset, config)


def test_resuming_gives_exactly_the_same_result_as_never_stopping(tmp_path):
    # Run A: 40 steps in one go
    uninterrupted = make_trainer(max_steps=40)
    history_a = uninterrupted.train()

    # Run B: 20 steps, save, then a brand-new trainer loads it and does 20 more
    checkpoint = Checkpoint(tmp_path / "run.pt")
    make_trainer(max_steps=20).train(checkpoint)

    # Different starting weights on purpose: if loading didn't really replace
    # them, the result could not match
    resumed = make_trainer(max_steps=40, weights_seed=123)
    checkpoint.load(resumed)
    assert resumed.step == 20
    history_b = resumed.train()

    for weight_a, weight_b in zip(uninterrupted.model.parameters(), resumed.model.parameters()):
        assert torch.equal(weight_a, weight_b)
    assert history_b == history_a[-2:]          # the loss checks at steps 30 and 40


def test_saving_leaves_only_the_checkpoint_file(tmp_path):
    make_trainer(max_steps=10).train(Checkpoint(tmp_path / "run.pt"))
    assert [p.name for p in tmp_path.iterdir()] == ["run.pt"]


def test_a_finished_run_resumes_at_its_last_step(tmp_path):
    checkpoint = Checkpoint(tmp_path / "run.pt")
    make_trainer(max_steps=10).train(checkpoint)
    trainer = make_trainer(max_steps=10)
    checkpoint.load(trainer)
    assert trainer.step == 10
    assert trainer.train() == []                # nothing left to do
