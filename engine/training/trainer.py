import time

import torch

from engine.parallel import DistributedEnvironment, SingleDevice
from engine.training.step_timer import StepTimer


class Trainer:
    """
    Trains a model on a dataset.

    One training step is the same loop as in the experiments:
        get a batch -> forward (guess + loss) -> backward (gradients) -> update

    The strategy decides how the work is shared between workers: which rows
    of the batch each worker gets, and how forward and backward run (data
    parallelism also combines the gradients, model parallelism passes
    vectors between workers). Without one, a single worker does everything.
    """

    def __init__(self, model, dataset, config, strategy=None):
        self.config = config
        self.strategy = strategy or SingleDevice(DistributedEnvironment(config.device))
        self.environment = self.strategy.environment
        self.device = self.environment.device
        self.dataset = dataset
        self.context_length = model.config.context_length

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
        inputs, targets = self.strategy.batch_share(inputs), self.strategy.batch_share(targets)

        self.optimizer.zero_grad()               # clear the previous step's gradients
        loss = self.strategy.forward_backward(self.training_model, inputs, targets, self.timer)
        with self.timer.phase("update"):         # change the weights
            self.optimizer.step()
        self.timer.step_done()
        self.step += 1
        return loss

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
                total += self.strategy.evaluation_loss(self.model, inputs, targets)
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
                if self.environment.is_main:
                    print(f"step {self.step:5d} | train loss {losses['train']:.3f} | "
                          f"val loss {losses['val']:.3f} | {speed:,.0f} characters/s")
                # When all workers hold the same weights, only worker 0 saves,
                # so they never write the same file at the same time. When
                # they hold different weights, each saves its own file.
                if checkpoint is not None and (self.environment.is_main
                                               or self.strategy.every_worker_saves):
                    checkpoint.save(self)

            if self.step >= self.config.max_steps:
                if self.timer.steps:
                    self._print_times()
                return history

            start = time.perf_counter()
            self.train_step()
            training_seconds += time.perf_counter() - start
            steps_timed += 1

    def _print_times(self):
        """Every worker prints its own times, one after the other."""
        lines = [self.timer.describe(), self.strategy.describe()]
        lines = [line for line in lines if line]          # describe() may be empty
        if self.environment.world_size == 1:
            print("\n".join(lines))
            return
        for worker in range(self.environment.world_size):
            self.environment.wait_for_all()      # take turns, so lines don't mix
            if self.environment.rank == worker:
                print("\n".join(f"worker {worker} {line}" for line in lines), flush=True)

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
