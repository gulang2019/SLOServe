"""CPU lifecycle shared by the two incompatible, isolated Sarathi forks."""

import sys
from types import SimpleNamespace as NS

from .base import Scheduler
from ._native import InfiniteBlockManager, LOGGER, SourceLoader
from ..struct import Batch


def load_sarathi(clock, project, scheduler_file):
    loader = SourceLoader(clock)
    root = f"3rdparty/{project}/sarathi"
    imports = loader.imports
    imports["sarathi.logger"] = LOGGER
    imports["sarathi.config"] = NS(**{name: object for name in (
        "CacheConfig", "ModelConfig", "ParallelConfig", "BaseSchedulerConfig",
        "DeadlineSchedulerConfig", "SLAISchedulerConfig")})
    for name in ("sequence_status", "block", "sampling_params", "sequence_state", "sequence", "scheduler_output"):
        imports[f"sarathi.core.datatypes.{name}"] = loader.load(f"{root}/core/datatypes/{name}.py")
    imports["sarathi.core.policy"] = NS(PolicyFactory=NS(get_policy=lambda **_: NS()))
    imports["sarathi.metrics.metrics_store"] = NS(MetricsStore=type("MetricsStore", (), {
        "get_instance": staticmethod(lambda: NS()),
    }))
    imports["sarathi.core.block_space_manager.block_space_manager_registry"] = NS(
        BlockSpaceManagerRegistry=NS(get=lambda *args: InfiniteBlockManager(block_size=args[1])))
    for name, cls in (("deadline", "Deadline"), ("sarathi", "Sarathi")):
        imports[f"sarathi.core.block_space_manager.{name}_block_space_manager"] = NS(
            **{f"{cls}BlockSpaceManager": InfiniteBlockManager})
    imports["sarathi.core.scheduler.base_scheduler"] = loader.load(f"{root}/core/scheduler/base_scheduler.py")
    native = loader.load(f"{root}/core/scheduler/{scheduler_file}.py")
    return loader, native, imports["sarathi.core.datatypes.sequence"]


class SarathiAdapter(Scheduler):
    def _add_request(self, req_id, req):
        params = self.loader.imports["sarathi.core.datatypes.sampling_params"].SamplingParams(
            max_tokens=req.output_len, ignore_eos=True)
        seq = self.sequence_type(
            seq_id=req_id, prompt="", prompt_token_ids=[0] * req.context_len,
            block_size=16, eos_token_id=-1, arrival_time=req.arrival, sampling_params=params,
            **self._sequence_kwargs(req))
        cached = req.cached_len or 0
        if cached:
            if hasattr(seq, "update_prompt_tokens_stage_processed"):
                seq.update_prompt_tokens_stage_processed(cached)
            seq.update_prompt_tokens_processed(cached)
        self._configure_sequence(seq, req)
        self.sequences[req_id] = seq
        self.native.add_seq(seq)

    def _sequence_kwargs(self, req): return {}
    def _configure_sequence(self, seq, req): pass

    def _schedule(self):
        output = self.native.schedule()
        if output.ignored_seq_ids or output.preempted_seq_ids:
            raise RuntimeError("Unexpected ignore/preemption with unlimited KV capacity")
        work = []
        for metadata in output.scheduled_seq_metadata_list:
            seq = self.sequences[metadata.seq_id]
            seq.set_status(self.status.RUNNING)
            work.append((metadata.seq_id, metadata.num_tokens))
        return Batch(work)

    def _on_batch_complete(self, batch, start, end):
        for req_id, n in batch.n_scheduled_tokens:
            seq = self.sequences[req_id]
            if not seq.prompt_processing_finished:
                if hasattr(seq, "update_prompt_tokens_stage_processed"):
                    seq.update_prompt_tokens_stage_processed(n)
                seq.update_prompt_tokens_processed(n)
            seq.set_status(self.status.PAUSED)
            if seq.prompt_processing_finished:
                seq.append_token_id(0)
                seq.check_stop()
        self.native.on_step_completed()
        if hasattr(self.native, "set_last_batch_times"):
            self.native.set_last_batch_times(start, end)
        for req_id, _ in batch.n_scheduled_tokens:
            if self.sequences[req_id].is_finished():
                del self.sequences[req_id]

    def _init_sequences(self, module):
        # SLAI heap entries can tie in both deadline and arrival time.
        class Sequence(module.Sequence):
            def __lt__(self, other):
                if module.Sequence.__lt__ is not object.__lt__:
                    return super().__lt__(other)
                return self.seq_id < other.seq_id

        self.sequence_type = Sequence
        self.status = self.loader.imports["sarathi.core.datatypes.sequence_status"].SequenceStatus
        self.sequences = {}


def cache_config():
    return NS(block_size=16, num_gpu_blocks=sys.maxsize)
