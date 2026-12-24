from engine.parallel.environment import DistributedEnvironment
from engine.parallel.manual_data_parallel import ManualDataParallel
from engine.parallel.model_parallel import ModelParallel
from engine.parallel.pipeline_1f1b import PipelineOneFOneB
from engine.parallel.pipeline_parallel import PipelineParallel
from engine.parallel.pytorch_ddp import PyTorchDDP
from engine.parallel.single_device import SingleDevice
from engine.parallel.strategy import Strategy

# The names that can be pass to --strategy
STRATEGIES = {
    "single": SingleDevice,
    "data_parallel": ManualDataParallel,
    "ddp": PyTorchDDP,
    "model_parallel": ModelParallel,
    "pipeline": PipelineParallel,
    "pipeline_1f1b": PipelineOneFOneB,
}
