from engine.parallel.strategy import Strategy


class SingleDevice(Strategy):
    """
    One worker does all the work. This is the reference every other strategy is compared against.
    """

    def __init__(self, environment):
        if environment.world_size > 1:
            raise ValueError("the single strategy runs one worker; start it without torchrun")
        super().__init__(environment)
