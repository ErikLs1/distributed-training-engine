"""
Train the model on one device, with all settings from a config file.

Run:  uv run python -m engine.train --config configs/debug.yaml
      uv run python -m engine.train --config configs/debug.yaml --device mps --max-steps 5000
      uv run python -m engine.train --config configs/debug.yaml --resume
"""

import argparse

import torch

from engine.data import TextDataset
from engine.model import Transformer
from engine.run_config import RunConfig
from engine.training import Checkpoint, Trainer


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the model on one device.")
    parser.add_argument("--config", required=True, help="path to a YAML file in configs/")
    parser.add_argument("--device", help="replaces training.device from the config")
    parser.add_argument("--max-steps", type=int, help="replaces training.max_steps")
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
    print(f"config: {arguments.config}\n{config.describe()}\n")

    dataset = TextDataset.from_file(config.data_path)

    torch.manual_seed(config.training.seed)       # same starting weights every run
    model = Transformer(config.model_config(dataset.tokenizer.vocab_size))
    weights = sum(p.numel() for p in model.parameters())
    print(f"model: {weights:,} weights | device: {config.training.device}")

    trainer = Trainer(model, dataset, config.training)
    checkpoint = load_checkpoint(config.training.checkpoint_path, trainer, arguments.resume)
    trainer.train(checkpoint)

    # Let the trained model write something, starting from a line break
    start = torch.tensor([dataset.tokenizer.encode("\n")], device=trainer.device)
    generator = torch.Generator(device=trainer.device).manual_seed(config.training.seed)
    text = model.generate(start, max_new_characters=300, generator=generator)
    print("\n--- sample ---")
    print(dataset.tokenizer.decode(text[0].tolist()))


def load_checkpoint(path, trainer, resume):
    """Returns the Checkpoint to save to, after loading it if --resume was given."""
    if path is None:
        if resume:
            raise SystemExit("--resume needs training.checkpoint_path in the config")
        return None

    checkpoint = Checkpoint(path)
    if resume:
        if not checkpoint.exists():
            raise SystemExit(f"nothing to resume: {path} does not exist")
        checkpoint.load(trainer)
        print(f"resumed from {path} at step {trainer.step}")
    elif checkpoint.exists():
        # Never overwrite a saved run by accident
        raise SystemExit(f"{path} already exists. Add --resume to continue it, "
                         f"or delete the file to start again.")
    return checkpoint


if __name__ == "__main__":
    main()