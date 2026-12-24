class ModelStage:
    """
    The part of the Transformer that one worker runs, when the layers are
    split between workers. With 2 workers and 2 blocks:

        worker 0:  embeddings -> block 0             (the first stage)
        worker 1:                block 1 -> output   (the last stage)

    Every worker still builds the whole model, so the weights start out the
    same as in a single-worker run, but it only uses and trains its own part.
    """

    def __init__(self, model, stage, stage_count):
        self.model = model
        self.is_first = stage == 0
        self.is_last = stage == stage_count - 1

        # Share the blocks as evenly as possible: with 6 blocks and 2 stages,
        # stage 0 gets blocks 0-2 and stage 1 gets blocks 3-5
        layers = len(model.blocks)
        start = stage * layers // stage_count
        end = (stage + 1) * layers // stage_count
        self.blocks = model.blocks[start:end]

    def forward(self, x, targets):
        """
        The first stage gets character ids; the others get the previous
        stage's vectors. The last stage returns the loss; the others return
        vectors for the next stage.
        """
        if self.is_first:
            x = self.model.embed(x)
        for block in self.blocks:
            x = block(x)
        if self.is_last:
            return self.model.loss(self.model.output(x), targets)
        return x

    def parameters(self):
        """The weights this stage trains."""
        parts = list(self.blocks)
        if self.is_first:
            parts += [self.model.token_embedding, self.model.position_embedding]
        if self.is_last:
            parts += [self.model.final_norm, self.model.head]
        return [weight for part in parts for weight in part.parameters()]