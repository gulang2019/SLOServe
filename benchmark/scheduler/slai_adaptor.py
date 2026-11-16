"""Native 3rdparty/SLAI scheduling with observed batch-duration estimates."""

import sys
from types import SimpleNamespace as NS

from ._sarathi import SarathiAdapter, cache_config, load_sarathi


class SLAIScheduler(SarathiAdapter):
    def __init__(self, clock, *, token_budget=512, max_num_seqs=256, fcfs=False,
                 fixed_offset=False, below_memory_limit_offset=1,
                 above_memory_limit_offset=2, memory_limit=0.9,
                 user_priority=False, limit_total_decodes=None):
        super().__init__(clock)
        if token_budget < 1 or max_num_seqs < 1 or (limit_total_decodes is not None and limit_total_decodes < 1):
            raise ValueError("Batch limits must be positive")
        self.loader, module, sequences = load_sarathi(clock, "SLAI", "slai_scheduler")
        self._init_sequences(sequences)
        config = NS(type="slai", max_model_len=sys.maxsize, num_pipeline_stages=1,
                    token_budget=token_budget, max_num_seqs=max_num_seqs, fcfs=fcfs,
                    fixed_offset=fixed_offset,
                    below_memory_limit_offset=below_memory_limit_offset,
                    above_memory_limit_offset=above_memory_limit_offset,
                    memory_limit=memory_limit, user_priority=user_priority,
                    time_between_tokens=0.1,
                    limit_total_decodes=limit_total_decodes or max_num_seqs)
        self.native = module.SLAIScheduler(config, cache_config())

    def _sequence_kwargs(self, req):
        return dict(time_between_tokens=req.tpot, is_strict_tbt=True,
                    prefill_e2e_time_deadline=req.ttft,
                    is_strict_prefill_e2e_time=True)
