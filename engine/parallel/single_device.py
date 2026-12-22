class SingleDevice:
    """
    One worker does all the work. This is the reference every other strategy is compared against.
    """

    def __init__(self, environment):
        if environment.world_size > 1:
            raise ValueError("the single strategy runs one worker; start it without torchrun")
        self.environment = environment

    def prepare(self, model):
        """Called once before training."""
        return model

    def synchronize_gradients(self, model):
        """Called after every backward pass. One worker: nothing to combine."""

