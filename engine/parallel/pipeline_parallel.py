from engine.parallel.model_parallel import ModelParallel


class PipelineParallel(ModelParallel):
    """
    Pipeline parallelism, the GPipe schedule. The layers are split between
    the workers exactly as in ModelParallel, but each batch is cut into
    smaller micro-batches that flow through the stages one after another,
    like cars on an assembly line:

        model parallel (1 piece):        pipeline (4 micro-batches):
        worker 0: [F ]          [B ]     worker 0: F1 F2 F3 F4          B1 B2 B3 B4
        worker 1:     [F ][B ]           worker 1:    F1 F2 F3 F4 B1 B2 B3 B4

    As soon as worker 0 has sent micro-batch 1, it starts micro-batch 2,
    while worker 1 works on micro-batch 1. So both work at the same time,
    and the idle part of each step (the bubble) shrinks from 1/2 to
    (stages - 1) / (micro-batches + stages - 1): 1/5 with 4 micro-batches.

    The model learns the same thing: each micro-batch's loss is divided by
    the number of micro-batches, so the gradients that add up over the
    micro-batches equal the gradient of the whole batch's average loss.

    Memory: a micro-batch's activations (what its forward computed) stay in
    memory until its backward has run. GPipe runs all forwards first, so at
    the peak every worker holds all of them.
    """

    def __init__(self, environment, micro_batches=4):
        super().__init__(environment)
        self.micro_batches = micro_batches
        self.most_held = 0     # the most micro-batches held in memory at once, over the run

    def forward_backward(self, training_model, inputs, targets, timer):
        held = []       # (input, output) of each micro-batch whose backward hasn't run yet
        losses = []

        # 1. Forward every micro-batch
        for micro_inputs, micro_targets in self._cut(inputs, targets):
            self._forward_and_hold(micro_inputs, micro_targets, held, timer)

        # 2. Backward every micro-batch, in the same order. The gradients add
        #    up in each weight's .grad, and the optimizer steps once afterwards.
        while held:
            losses.append(self._backward_oldest(held, timer))

        # The whole batch's loss is the average of the micro-batch losses
        return sum(losses) / len(losses)

    def describe(self):
        return f"micro-batches held in memory at once: at most {self.most_held}"

    def _cut(self, inputs, targets):
        """Cut the batch into equal micro-batches: a list of (inputs, targets)."""
        count = self.micro_batches
        if len(inputs) % count != 0:
            raise ValueError(f"a batch of {len(inputs)} can't be cut into {count} equal micro-batches")
        return list(zip(inputs.chunk(count), targets.chunk(count)))

    def _forward_and_hold(self, inputs, targets, held, timer):
        """Forward one micro-batch and keep its activations for its backward."""
        held.append(self._forward(inputs, targets, timer))
        self.most_held = max(self.most_held, len(held))

    def _backward_oldest(self, held, timer):
        """
        Backward the oldest held micro-batch, which frees its activations.
        Returns its loss (0 on every stage but the last).
        """
        x, output = held.pop(0)
        self._backward(x, output, timer, loss_scale=1 / self.micro_batches)
        return output.item() if self.stage.is_last else 0.0