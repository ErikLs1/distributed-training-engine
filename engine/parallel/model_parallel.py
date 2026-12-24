import torch
import torch.distributed as dist

from engine.parallel.model_stage import ModelStage
from engine.parallel.strategy import Strategy


class ModelParallel(Strategy):
    """
    Model parallelism, the simplest kind: the layers are split between the
    workers, and the whole batch passes through them one after the other.

        forward:   worker 0 --vectors--> worker 1 -> loss
        backward:  worker 0 <--gradients-- worker 1

    Each worker only needs memory for its own layers, so a model too big for
    one device can still be trained. But only one worker works at a time:
    while worker 1 computes, worker 0 waits, and the other way round. That
    idle time is the "bubble" that pipeline parallelism later shrinks.
    """

    every_worker_saves = True

    def __init__(self, environment):
        if not environment.started_by_torchrun:
            raise ValueError("model_parallel needs several workers: start it with torchrun")
        super().__init__(environment)
        self.rank = environment.rank
        self.last_rank = environment.world_size - 1

    def prepare(self, model):
        if len(model.blocks) < self.environment.world_size:
            raise ValueError(f"{len(model.blocks)} blocks can't be split between "
                             f"{self.environment.world_size} workers")
        self.stage = ModelStage(model, self.rank, self.environment.world_size)
        self.embedding_dim = model.config.embedding_dim
        return model

    def forward_backward(self, training_model, inputs, targets, timer):
        x, output = self._forward(inputs, targets, timer)
        self._backward(x, output, timer)
        # Only the last stage knows the loss; the others report 0
        return output.item() if self.stage.is_last else 0.0

    def _forward(self, inputs, targets, timer):
        """
        Get the input, compute, pass the output on. Returns this stage's
        input and output, because backward needs both later.
        """
        stage = self.stage
        if stage.is_first:
            x = inputs
        else:
            with timer.phase("communicate"):
                x = self._receive(self._vector_shape(inputs), source=self.rank - 1)
            x.requires_grad_()  # so backward also computes x's gradient, to send back
        with timer.phase("forward"):
            output = stage.forward(x, targets)  # the loss on the last stage, vectors elsewhere
        if not stage.is_last:
            with timer.phase("communicate"):
                self._send(output.detach(), destination=self.rank + 1)
        return x, output

    def _backward(self, x, output, timer, loss_scale=1.0):
        """
        The same path in reverse. The last stage starts it from the loss
        (multiplied by loss_scale); the others wait for the gradient of their
        output. Then the gradient of the input goes back to the previous stage.
        """
        stage = self.stage
        if stage.is_last:
            with timer.phase("backward"):
                (output * loss_scale).backward()
        else:
            with timer.phase("communicate"):
                output_gradient = self._receive(output.shape, source=self.rank + 1)
            with timer.phase("backward"):
                output.backward(output_gradient)
        if not stage.is_first:
            with timer.phase("communicate"):
                self._send(x.grad, destination=self.rank - 1)

    def evaluation_loss(self, model, inputs, targets):
        """The same forward pass, then the last stage tells everyone the loss."""
        stage = self.stage
        x = inputs if stage.is_first else self._receive(self._vector_shape(inputs), self.rank - 1)
        output = stage.forward(x, targets)
        if not stage.is_last:
            dist.send(output, dst=self.rank + 1)

        loss = output.reshape(1) if stage.is_last else torch.zeros(1, device=self.environment.device)
        dist.broadcast(loss, src=self.last_rank)
        return loss.item()

    @torch.no_grad()
    def gather_weights(self, model):
        """Each worker sends the weights it trained to everyone else."""
        for stage_number in range(self.environment.world_size):
            owner = ModelStage(model, stage_number, self.environment.world_size)
            for weight in owner.parameters():
                dist.broadcast(weight, src=stage_number)

    def _vector_shape(self, inputs):
        """The shape of the vectors passed between stages: (batch, positions, embedding_dim)."""
        return (*inputs.shape, self.embedding_dim)

    def _send(self, tensor, destination):
        """Send and wait until it has been delivered."""
        dist.send(tensor, dst=destination)

    def _receive(self, shape, source):
        tensor = torch.empty(shape, device=self.environment.device)
        dist.recv(tensor, src=source)
        return tensor