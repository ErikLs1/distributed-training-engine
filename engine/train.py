"""
Train the model, with all settings from a config file.

One worker:
      uv run python -m engine.train --config configs/debug.yaml
      uv run python -m engine.train --config configs/debug.yaml --device mps --max-steps 5000
      uv run python -m engine.train --config configs/debug.yaml --resume
Two workers (--strategy data_parallel, ddp, model_parallel, pipeline or pipeline_1f1b):
      uv run torchrun --standalone --nproc_per_node=2 -m engine.train \
          --config configs/debug.yaml --strategy data_parallel
      uv run torchrun --standalone --nproc_per_node=2 -m engine.train \
          --config configs/debug.yaml --strategy pipeline --micro-batches 8
"""

import argparse
from pathlib import Path

import torch

from engine.data import TextDataset
from engine.model import Transformer
from engine.parallel import STRATEGIES, DistributedEnvironment
from engine.run_config import RunConfig
from engine.training import Checkpoint, Trainer


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument("--config", required=True, help="path to a YAML file in configs/")
    parser.add_argument("--device", help="replaces training.device from the config")
    parser.add_argument("--max-steps", type=int, help="replaces training.max_steps")
    parser.add_argument("--checkpoint-path", help="replaces training.checkpoint_path")
    parser.add_argument("--strategy", default="single", choices=sorted(STRATEGIES),
                        help="how the work is shared between workers")
    parser.add_argument("--micro-batches", type=int, default=4,
                        help="pipeline strategies only: how many pieces each batch is cut into")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the saved checkpoint instead of starting again")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    config = RunConfig.from_yaml(arguments.config)
    if arguments.device is not None:
        config.training.device = arguments.device
    if arguments.max_steps is not None:
        config.training.max_steps = arguments.max_steps
    if arguments.checkpoint_path is not None:
        config.training.checkpoint_path = arguments.checkpoint_path

    environment = DistributedEnvironment(config.training.device)
    environment.start()
    pipeline = arguments.strategy in ("pipeline", "pipeline_1f1b")
    if pipeline:
        strategy = STRATEGIES[arguments.strategy](environment, arguments.micro_batches)
    else:
        strategy = STRATEGIES[arguments.strategy](environment)
    if environment.is_main:
        print(f"config: {arguments.config}\n{config.describe()}")
        micro = f" | micro-batches: {arguments.micro_batches}" if pipeline else ""
        print(f"strategy: {arguments.strategy} | workers: {environment.world_size}{micro}\n")

    dataset = TextDataset.from_file(config.data_path)

    torch.manual_seed(config.training.seed)       # same starting weights every run
    model = Transformer(config.model_config(dataset.tokenizer.vocab_size))
    if environment.is_main:
        weights = sum(p.numel() for p in model.parameters())
        print(f"model: {weights:,} weights | device: {environment.device}")

    trainer = Trainer(model, dataset, config.training, strategy)
    checkpoint = load_checkpoint(config.training.checkpoint_path, trainer, arguments.resume)
    # Wait until every worker has checked the checkpoint file, before
    # worker 0 starts writing to it
    environment.wait_for_all()
    trainer.train(checkpoint)

    strategy.gather_weights(model)     # collect every worker's layers
    if environment.is_main:
        print_sample(model, dataset, trainer.device, config.training.seed)
    environment.stop()


def print_sample(model, dataset, device, seed):
    """Let the trained model write something, starting from a line break."""
    start = torch.tensor([dataset.tokenizer.encode("\n")], device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    text = model.generate(start, max_new_characters=300, generator=generator)
    print("\n--- sample ---")
    print(dataset.tokenizer.decode(text[0].tolist()))


def load_checkpoint(path, trainer, resume):
    """Returns the Checkpoint to save to, after loading it if --resume was given."""
    if path is None:
        if resume:
            raise SystemExit("--resume needs training.checkpoint_path in the config")
        return None

    if trainer.strategy.every_worker_saves:
        # Each worker saves its own file: checkpoints/run.pt becomes
        # checkpoints/run.worker0.pt, checkpoints/run.worker1.pt, ...
        path = Path(path)
        path = path.with_name(f"{path.stem}.worker{trainer.environment.rank}{path.suffix}")
    checkpoint = Checkpoint(path)
    if resume:
        if not checkpoint.exists():
            raise SystemExit(f"nothing to resume: {path} does not exist")
        checkpoint.load(trainer)            # every worker loads the same file
        if trainer.environment.is_main:
            print(f"resumed from {path} at step {trainer.step}")
    elif checkpoint.exists():
        # Never overwrite a saved run by accident
        raise SystemExit(f"{path} already exists. Add --resume to continue it, "
                         f"or delete the file to start again.")
    return checkpoint


if __name__ == "__main__":
    main()