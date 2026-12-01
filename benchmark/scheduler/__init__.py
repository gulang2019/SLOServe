from .base import Scheduler 

from .jitserve_adaptor import JitServeScheduler
from .qoserve_adaptor import QoServeScheduler
from .slai_adaptor import SLAIScheduler
from .slopacker_adaptor import SLOPackerScheduler
from .serialbatch_adaptor import SerialBatchScheduler
from .vtc_adaptor import VTCScheduler
from .greedy import GreedyScheduler
from collections.abc import Mapping

def create_scheduler(clock, scheduler_type, scheduler_kwargs):
    schedulers = {
        'jitserve': JitServeScheduler,
        'qoserve': QoServeScheduler,
        'vtc': VTCScheduler, 
        'slai': SLAIScheduler,
        'slopacker': SLOPackerScheduler,
        'serialbatch': SerialBatchScheduler,
        'greedy': GreedyScheduler,
    }
    if scheduler_type not in schedulers:
        raise ValueError(f'Unknown scheduler: {scheduler_type}; choose from {list(schedulers)}')
    if not isinstance(scheduler_kwargs, Mapping):
        raise TypeError('scheduler_kwargs must be a mapping')
    return schedulers[scheduler_type](clock=clock, **scheduler_kwargs)
