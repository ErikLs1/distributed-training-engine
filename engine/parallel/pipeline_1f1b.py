import torch.distributed as dist

from engine.parallel.pipeline_parallel import PipelineParallel


class PipelineOneFOneB(PipelineParallel):
    """
    Pipeline parallelism with the 1F1B schedule ("one forward, one
    backward"). The same stages and micro-batches as GPipe, in a different
    order: each worker starts a micro-batch's backward as soon as it can,
    instead of waiting until all forwards are done.

        GPipe:  worker 0: F1 F2 F3 F4          B1 B2 B3 B4    holds up to 4
                worker 1:    F1 F2 F3 F4 B1 B2 B3 B4          holds up to 4

        1F1B:   worker 0: F1 F2    B1 F3 B2 F4 B3    B4       holds up to 2
                worker 1:    F1 B1 F2 B2 F3 B3 F4 B4          holds up to 1

    Each backward frees that micro-batch's activations, so a worker holds at
    most (number of stages) micro-batches instead of all of them. The
    bubble is the same as GPipe's; only the memory is smaller. That is why
    1F1B is what large training runs use.

    Each worker runs in three phases:
      warm-up:   a few forwards, to fill the pipeline. Worker s does
                 (stages - 1 - s) of them: the last stage does none, it can
                 start a backward right after its first forward.
      steady:    one forward, then one backward, repeated
      cool-down: the backwards that are left
    """

    def __init__(self, environment, micro_batches=4):
        super().__init__(environment, micro_batches)
        self.sending = []   # sends that have started but may not be delivered yet

    def forward_backward(self, training_model, inputs, targets, timer):
        pieces = self._cut(inputs, targets)
        held = []
        losses = []
        stages = self.environment.world_size
        warm_up = min(stages - 1 - self.rank, len(pieces))

        for micro_inputs, micro_targets in pieces:
            self._forward_and_hold(micro_inputs, micro_targets, held, timer)
            if len(held) > warm_up:                    # steady: 1 forward, 1 backward
                losses.append(self._backward_oldest(held, timer))
        while held:                                    # cool-down
            losses.append(self._backward_oldest(held, timer))

        # Before the next step, make sure everything sent has arrived
        with timer.phase("communicate"):
            for request, _ in self.sending:
                request.wait()
        self.sending = []
        return sum(losses) / len(losses)

    def _send(self, tensor, destination):
        """
        Start sending and continue at once, without waiting for delivery.

        Waiting (like ModelParallel does) would get stuck here: in the
        steady phase worker 0 sends micro-batch 2's vectors while worker 1
        sends micro-batch 1's gradient. If each waited for the other to
        receive, both would wait forever. The tensor is kept until the send
        is finished, so its memory isn't reused too early.
        """
        self.sending.append((dist.isend(tensor, dst=destination), tensor))