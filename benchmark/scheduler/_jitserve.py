"""Minimal sequence/cache objects for executing JITServe's native schedulers."""

from enum import IntEnum
from types import SimpleNamespace as NS

from ._native import InfiniteBlockManager, LOGGER, SourceLoader


class SequenceStatus(IntEnum):
    WAITING = 0
    RUNNING = 1
    SWAPPED = 2
    FINISHED_STOPPED = 3
    FINISHED_LENGTH_CAPPED = 4
    FINISHED_ABORTED = 5
    FINISHED_IGNORED = 6

    @staticmethod
    def is_finished(status): return status > SequenceStatus.SWAPPED


class Sequence:
    def __init__(self, req_id, req):
        self.seq_id = req_id
        self.request = req
        self.computed = req.cached_len or 0
        self.outputs = 0
        self.status = SequenceStatus.WAITING
        self.data = self

    def get_prompt_len(self): return self.request.context_len
    def get_output_len(self): return self.outputs
    def get_decode_len(self): return self.outputs
    def get_len(self): return self.get_prompt_len() + self.outputs
    def get_num_computed_tokens(self): return self.computed
    def get_num_uncomputed_tokens(self): return self.get_len() - self.computed
    def get_num_new_tokens(self):
        return self.get_prompt_len() - self.computed if self.is_prefill() else 1
    def is_prefill(self): return self.computed < self.get_prompt_len()
    def is_finished(self): return SequenceStatus.is_finished(self.status)


class SequenceGroup:
    def __init__(self, req_id, req, info, metrics):
        self.request_id = str(req_id)
        self.first_seq = Sequence(req_id, req)
        self.seqs = [self.first_seq]
        self.arrival_time = req.arrival
        self.request_info = info
        self.collection_id = info.collection_id
        self.client_id = req.client_id
        self.request_type = info.request_type
        self.TTFT_constraint = req.ttft
        self.TBT_constraint = req.tpot
        self.concord_metrics = metrics
        self.metrics = NS(first_scheduled_time=None)
        self.lora_request = self.prompt_adapter_request = None
        self.lora_int_id = 0
        self.num_cumulative_preemption = 0

    @property
    def deadline(self):
        return self.TTFT_constraint + self.TBT_constraint * self.request_info.output_len

    def get_seqs(self, status=None):
        return [s for s in self.seqs if status is None or s.status == status]
    def is_prefill(self): return self.first_seq.is_prefill()
    def is_finished(self): return self.first_seq.is_finished()
    def get_max_num_running_seqs(self): return int(not self.is_finished())
    def get_num_uncomputed_tokens(self): return self.first_seq.get_num_uncomputed_tokens()
    def is_encoder_decoder(self): return False
    def init_multi_step_from_lookahead_slots(self, *args, **kwargs): pass


class AllocStatus(IntEnum):
    OK = 1
    LATER = 2
    NEVER = 3


class BlockManager(InfiniteBlockManager):
    def can_allocate(self, *args, **kwargs): return AllocStatus.OK
    def can_swap_in(self, *args, **kwargs): return AllocStatus.OK
    def can_swap_out(self, *args): return True
    def can_append_slots(self, *args, **kwargs): return True
    def append_slots(self, *args): return []
    def swap_in(self, *args): return []
    def swap_out(self, *args): return []
    def get_num_blocks_number(self, *args): return 0


class ObjectCache:
    def __init__(self, builder): self.builder = builder
    def get_object(self): return self.builder()
    def reset(self): pass


def load_jitserve(clock):
    loader = SourceLoader(clock)
    imports = loader.imports
    root = "3rdparty/JITServe"
    info = loader.load(f"{root}/jitserve/request_info.py")
    imports["jitserve.request_info"] = imports["vllm.slo_tracker.request_info"] = info
    imports["vllm.logger"] = LOGGER
    imports["vllm.config"] = NS(CacheConfig=object, LoRAConfig=object, SchedulerConfig=object)
    imports["vllm.core.interfaces"] = NS(AllocStatus=AllocStatus, BlockSpaceManager=NS(
        get_block_space_manager_class=lambda _: BlockManager))
    imports["vllm.sequence"] = NS(Sequence=Sequence, SequenceGroup=SequenceGroup,
        SequenceStatus=SequenceStatus, SequenceData=Sequence,
        SequenceGroupMetadata=NS, SequenceGroupMetadataDelta=NS)
    imports["vllm.utils"] = NS(Device=object, PyObjectCache=ObjectCache)
    imports["vllm.lora.request"] = NS(LoRARequest=object)
    imports["vllm.prompt_adapter.request"] = NS(PromptAdapterRequest=object)
    policy = loader.load(f"{root}/jitserve/scheduler/policy.py")
    imports["jitserve.scheduler.policy"] = policy
    imports["vllm.slo_tracker.slo_tracker"] = loader.load(f"{root}/jitserve/slo_tracker/slo_tracker.py")
    imports["vllm.core.scheduler"] = loader.load(f"{root}/third_party/vllm/vllm/core/scheduler.py")
    native = loader.load(f"{root}/jitserve/scheduler/slo_scheduler.py")
    return loader, native, info
