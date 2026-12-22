from engine.parallel.environment import DistributedEnvironment
from engine.parallel.manual_data_parallel import ManualDataParallel
from engine.parallel.single_device import SingleDevice

# The names that can be pass to --strategy
STRATEGIES = {
    "single": SingleDevice,
    "data_parallel": ManualDataParallel,
}