"""
Every parallel strategy must train the same model as one worker does.

The test starts 2 real worker processes, like torchrun would, trains them
for 20 steps, then compares their weights with a single-device run on the
same batches. It runs once for each strategy.
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing

from engine.data import TextDataset
from engine.model import ModelConfig, Transformer
from engine.parallel import STRATEGIES, DistributedEnvironment
from engine.training import Trainer, TrainingConfig

TEXT = "the quick brown fox jumps over the lazy dog. " * 50
WORKERS = 2


def make_trainer(strategy=None):
    dataset = TextDataset(TEXT)
    torch.manual_seed(0)
    model = Transformer(ModelConfig(vocab_size=dataset.tokenizer.vocab_size, context_length=8,
                                    embedding_dim=16, num_heads=2))   # dropout off: exact comparison
    config = TrainingConfig(batch_size=8, max_steps=20, learning_rate=1e-2,
                            eval_interval=20, eval_batches=2)
    return Trainer(model, dataset, config, strategy)


def run_worker(rank, strategy_name, port, results_folder):
    """What each worker process does. rank is 0 or 1."""
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(WORKERS),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    environment = DistributedEnvironment("cpu")
    environment.start()
    trainer = make_trainer(STRATEGIES[strategy_name](environment))
    trainer.train()
    trainer.strategy.gather_weights(trainer.model)    # model parallelism: collect all layers
    torch.save(trainer.model.state_dict(), os.path.join(results_folder, f"worker_{rank}.pt"))
    if hasattr(trainer.strategy, "most_held"):         # pipelines: how many micro-batches were held
        torch.save(trainer.strategy.most_held, os.path.join(results_folder, f"held_{rank}.pt"))
    environment.stop()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("strategy_name", ["data_parallel", "ddp", "model_parallel", "pipeline", "pipeline_1f1b"])
def test_two_workers_train_the_same_model_as_one(strategy_name, tmp_path):
    torch.multiprocessing.spawn(run_worker, args=(strategy_name, free_port(), str(tmp_path)),
                                nprocs=WORKERS)
    worker_0 = torch.load(tmp_path / "worker_0.pt")
    worker_1 = torch.load(tmp_path / "worker_1.pt")

    single = make_trainer()
    single.train()
    reference = single.model.state_dict()

    for name in reference:
        # The two workers must hold exactly the same weights
        assert torch.equal(worker_0[name], worker_1[name]), name

        # ...and match one worker, up to rounding: averaging two halves adds
        # the numbers in a different order than one mean over the whole batch.
        # Skipped: the key bias. It adds the same amount to every attention
        # score of a position, which softmax ignores, so its true gradient is
        # 0 and it never changes a prediction. Its computed gradient is pure
        # rounding noise (about 1e-10), which AdamW scales up into real steps,
        # so its value differs between runs without mattering.
        if not name.endswith("key.bias"):
            assert torch.allclose(worker_0[name], reference[name], atol=1e-5), name

    # What really matters: the parallel model makes the same predictions
    parallel_model = make_trainer().model
    parallel_model.load_state_dict(worker_0)
    inputs = torch.randint(single.dataset.tokenizer.vocab_size, (4, 8))
    assert torch.allclose(parallel_model.eval()(inputs)[0], single.model.eval()(inputs)[0], atol=1e-5)


# With 4 micro-batches on 2 stages: GPipe holds all 4 on both workers;
# 1F1B holds at most 2 on worker 0 (the number of stages) and 1 on the last.
@pytest.mark.parametrize("strategy_name, expected", [("pipeline", [4, 4]),
                                                     ("pipeline_1f1b", [2, 1])])
def test_pipeline_schedules_hold_the_expected_micro_batches(strategy_name, expected, tmp_path):
    torch.multiprocessing.spawn(run_worker, args=(strategy_name, free_port(), str(tmp_path)),
                                nprocs=WORKERS)
    held = [torch.load(tmp_path / f"held_{rank}.pt") for rank in range(WORKERS)]
    assert held == expected
