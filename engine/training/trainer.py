import time

import torch


class Trainer:
    """
    Trains a model on a dataset, on one device.

    One training step is the same loop as in the experiments:
        get a batch -> forward (guess + loss) -> backward (gradients) -> update
    """

    def __init__(self, model, dataset, config):
        self.config = config
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        self.dataset = dataset
        self.context_length = model.config.context_length

        # AdamW: the standard update rule for Transformers
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

        # Separate random number generators for training and checking, so
        # checking the loss never changes which batches training gets
        self.train_generator = torch.Generator().manual_seed(config.seed)
        self.eval_generator = torch.Generator().manual_seed(config.seed + 1)

    def train_step(self):
        """One update of the weights. Returns the loss before the update."""
        self.model.train()                   # dropout on (if it's used)
        inputs, targets = self.dataset.get_batch(
            "train", self.config.batch_size, self.context_length,
            self.train_generator, self.device,
        )
        _, loss = self.model(inputs, targets)    # forward: guess and measure the error
        self.optimizer.zero_grad()               # clear the previous step's gradients
        loss.backward()                          # backward: compute new gradients
        self.optimizer.step()                    # update the weights
        return loss.item()

    @torch.no_grad()
    def evaluate(self):
        """
        Average loss over a few batches, for both the train and val parts.

        A single batch's loss jumps around a lot, so this averages several.
        If train loss keeps falling but val loss rises, the model is
        memorizing the training text instead of learning general patterns.
        """
        self.model.eval()                    # dropout off, for a fair measurement
        losses = {}
        for split in ("train", "val"):
            total = 0.0
            for _ in range(self.config.eval_batches):
                inputs, targets = self.dataset.get_batch(
                    split, self.config.batch_size, self.context_length,
                    self.eval_generator, self.device,
                )
                _, loss = self.model(inputs, targets)
                total += loss.item()
            losses[split] = total / self.config.eval_batches
        return losses

    def train(self):
        """Run all the training steps, printing progress. Returns the loss history."""
        history = []
        characters_per_step = self.config.batch_size * self.context_length
        training_seconds = 0.0            # time spent training, not checking

        for step in range(self.config.max_steps + 1):
            if step % self.config.eval_interval == 0:
                losses = self.evaluate()
                speed = step * characters_per_step / training_seconds if step else 0
                print(f"step {step:5d} | train loss {losses['train']:.3f} | "
                      f"val loss {losses['val']:.3f} | {speed:,.0f} characters/s")
                history.append({"step": step, **losses})

            if step < self.config.max_steps:
                start = time.perf_counter()
                self.train_step()
                training_seconds += time.perf_counter() - start
        return history