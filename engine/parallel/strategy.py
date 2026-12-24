class Strategy:
    """
    What every strategy decides. Each strategy answers the same questions:

        prepare          how is the model set up on this worker?
        batch_share      which rows of each batch does this worker train on?
        forward_backward how are the loss and the gradients computed?
        evaluation_loss  how is the loss measured, without training?
        gather_weights   how does every worker get the complete trained model?

    The answers below are for a worker that holds the whole model. Each
    strategy replaces only the answers it does differently.
    """
    every_worker_saves = False

    def __init__(self, environment):
        self.environment = environment

    def prepare(self, model):
        """Called once before training. Returns the model to train with."""
        return model

    def batch_share(self, batch):
        """The whole batch."""
        return batch

    def forward_backward(self, training_model, inputs, targets, timer):
        """Compute the gradients for one batch. Returns the loss."""
        with timer.phase("forward"):        # guess and measure the error
            _, loss = training_model(inputs, targets)
        with timer.phase("backward"):       # compute the gradients
            loss.backward()
        with timer.phase("synchronize"):    # combine them with the other workers
            self.synchronize_gradients(training_model)
        return loss.item()

    def synchronize_gradients(self, model):
        """Called after every backward pass. One worker: nothing to combine."""

    def evaluation_loss(self, model, inputs, targets):
        """The loss on one batch, without training."""
        _, loss = model(inputs, targets)
        return loss.item()

    def gather_weights(self, model):
        """Every worker already holds the whole model."""

    def describe(self):
        """Anything else worth printing at the end of training, besides the times."""
        return ""
