import time

import torch

from engine.parallel import DistributedEnvironment, SingleDevice
from engine.training.step_timer import StepTimer


class Trainer:
    """
    Trains a model on a dataset.

    One training step is the same loop as in the experiments:
        get a batch -> forward (guess + loss) -> backward (gradients)
        -> synchronize gradients (the strategy) -> update

    The strategy decides how the work is shared between workers. Without
    one, a single worker does everything.
    """

    def __init__(self, model, dataset, config, strategy=None):
        self.config = config
        self.strategy = strategy or SingleDevice(DistributedEnvironment(config.device))
        self.environment = self.strategy.environment
        self.device = self.environment.device
        self.dataset = dataset
        self.context_length = model.config.context_length

        if config.batch_size % self.environment.world_size != 0:
            raise ValueError(f"batch_size {config.batch_size} must divide evenly "
                             f"between {self.environment.world_size} workers")
        self.model = model.to(self.device)
        self.training_model = self.strategy.prepare(self.model)

        # AdamW: the standard update rule for Transformers
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

        # Separate random number generators for training and checking, so
        # checking the loss never changes which batches training gets
        self.train_generator = torch.Generator().manual_seed(config.seed)
        self.eval_generator = torch.Generator().manual_seed(config.seed + 1)

        self.step = 0                     # how many updates have been made so far
        self.last_evaluated_step = None   # so a resumed run doesn't check the same step twice
        self.timer = StepTimer(self.device)

    def train_step(self):
        """One update of the weights. Returns the loss before the update."""
        self.training_model.train()          # dropout on (if it's used)
        # Every worker draws the same full batch, then keeps only its share.
        # Together the workers cover exactly the batch one worker would use,
        # so a parallel run can be compared with a single-device run.
        inputs, targets = self.dataset.get_batch(
            "train", self.config.batch_size, self.context_length,
            self.train_generator, self.device,
        )
        inputs, targets = self._my_share(inputs), self._my_share(targets)

        with self.timer.phase("forward"):        # guess and measure the error
            _, loss = self.training_model(inputs, targets)
        with self.timer.phase("backward"):       # compute new gradients (DDP also averages here)
            self.optimizer.zero_grad()           # clear the previous step's gradients
            loss.backward()
        with self.timer.phase("synchronize"):    # combine with the other workers
            self.strategy.synchronize_gradients(self.model)
        with self.timer.phase("update"):         # change the weights
            self.optimizer.step()
        self.step += 1
        return loss.item()

    def _my_share(self, batch):
        """This worker's rows of a full batch: worker 0 gets the first part, and so on."""
        share = len(batch) // self.environment.world_size
        start = self.environment.rank * share
        return batch[start:start + share]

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

    def train(self, checkpoint=None):
        """
        Train until config.max_steps, printing progress. If a checkpoint is
        given, the full training state is saved to it after every loss check.
        Returns the loss history of this call.
        """
        history = []
        characters_per_step = self.config.batch_size * self.context_length
        training_seconds = 0.0            # time spent training, not checking
        steps_timed = 0

        while True:
            if self.step % self.config.eval_interval == 0 and self.step != self.last_evaluated_step:
                losses = self.evaluate()
                self.last_evaluated_step = self.step
                speed = steps_timed * characters_per_step / training_seconds if steps_timed else 0
                history.append({"step": self.step, **losses})
                # Only worker 0 prints and saves, so the workers never write
                # the same file at the same time
                if self.environment.is_main:
                    print(f"step {self.step:5d} | train loss {losses['train']:.3f} | "
                          f"val loss {losses['val']:.3f} | {speed:,.0f} characters/s")
                    if checkpoint is not None:
                        checkpoint.save(self)

            if self.step >= self.config.max_steps:
                if self.environment.is_main and self.timer.seconds:
                    print(self.timer.describe())
                return history

            start = time.perf_counter()
            self.train_step()
            training_seconds += time.perf_counter() - start
            steps_timed += 1

    def state_dict(self):
        """Everything needed to continue training exactly where it stopped."""
        return {
            "step": self.step,
            "last_evaluated_step": self.last_evaluated_step,
            "model": self.model.state_dict(),             # the learned weights
            "optimizer": self.optimizer.state_dict(),     # AdamW's running numbers
            "train_generator": self.train_generator.get_state(),  # which batches come next
            "eval_generator": self.eval_generator.get_state(),
            "torch_random": torch.get_rng_state(),        # used by dropout on the CPU
        }

    def load_state_dict(self, state):
        self.step = state["step"]
        self.last_evaluated_step = state["last_evaluated_step"]
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.train_generator.set_state(state["train_generator"])
        self.eval_generator.set_state(state["eval_generator"])
        torch.set_rng_state(state["torch_random"])
