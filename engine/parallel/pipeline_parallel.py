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
    """

    def __init__(self, environment, micro_batches=4):
        super().__init__(environment)
        self.micro_batches = micro_batches

    def forward_backward(self, training_model, inputs, targets, timer):
        count = self.micro_batches
        if len(inputs) % count != 0:
            raise ValueError(f"a batch of {len(inputs)} can't be cut into {count} equal micro-batches")

        # 1. Forward every micro-batch. The (input, output) of each one is
        #    kept, because its backward needs them.
        saved = [self._forward(micro_inputs, micro_targets, timer)
                 for micro_inputs, micro_targets in zip(inputs.chunk(count), targets.chunk(count))]

        # 2. Backward every micro-batch, in the same order. The gradients add
        #    up in each weight's .grad, and the optimizer steps once afterwards.
        for x, output in saved:
            self._backward(x, output, timer, loss_scale=1 / count)

        # The whole batch's loss is the average of the micro-batch losses
        if self.stage.is_last:
            return sum(output.item() for _, output in saved) / count
        return 0.0
