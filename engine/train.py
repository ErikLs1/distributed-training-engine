"""
Train the model on one device.

Run:  uv run python -m engine.train --data data/tinyshakespeare.txt
      uv run python -m engine.train --data data/tinyshakespeare.txt --device mps --max-steps 5000
"""

import argparse

import torch

from engine.data import TextDataset
from engine.model import ModelConfig, Transformer
from engine.training import Trainer, TrainingConfig


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the model on one device.")
    parser.add_argument("--data", required=True, help="path to a text file")
    parser.add_argument("--device", default="cpu", help='"cpu", "mps" or "cuda"')
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    dataset = TextDataset.from_file(arguments.data)

    model_config = ModelConfig(vocab_size=dataset.tokenizer.vocab_size, context_length=64)
    training_config = TrainingConfig(
        max_steps=arguments.max_steps, seed=arguments.seed, device=arguments.device,
    )

    torch.manual_seed(training_config.seed)      # same starting weights every run
    model = Transformer(model_config)
    weights = sum(p.numel() for p in model.parameters())
    print(f"model: {weights:,} weights | device: {training_config.device}")

    trainer = Trainer(model, dataset, training_config)
    trainer.train()

    # Let the trained model write something, starting from a line break
    start = torch.tensor([dataset.tokenizer.encode("\n")], device=trainer.device)
    generator = torch.Generator(device=trainer.device).manual_seed(training_config.seed)
    text = model.generate(start, max_new_characters=300, generator=generator)
    print("\n--- sample ---")
    print(dataset.tokenizer.decode(text[0].tolist()))


if __name__ == "__main__":
    main()