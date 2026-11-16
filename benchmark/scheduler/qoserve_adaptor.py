"""Native QoServe scheduling from 3rdparty/QoServe, with interactive SLOs."""

import sys
from types import SimpleNamespace as NS

from ._sarathi import SarathiAdapter, cache_config, load_sarathi


class QoServeScheduler(SarathiAdapter):
    def __init__(self, clock, *, chunk_size=512, max_num_seqs=256,
                 scheduler_type="deadline", hybrid_prioritization_param=0.008,
                 perf_model=None):
        super().__init__(clock)
        if chunk_size < 1 or max_num_seqs < 1:
            raise ValueError("Batch limits must be positive")
        if scheduler_type not in {"deadline", "deadline_no_dynamic_chunking", "fcfs", "edf", "srpf"}:
            raise ValueError(f"Unsupported QoServe policy {scheduler_type}")
        # Linear profile [k_tokens, k_requests, k_past, _, intercept]; raises if nonlinear.
        hardware = perf_model.to_legacy_hardware_params() if perf_model is not None else None
        self.loader, module, sequences = load_sarathi(clock, "QoServe", "deadline_scheduler")
        self._init_sequences(sequences)
        original = self.sequence_type

        class Sequence(original):
            def _get_TBT_deadline(self, execution_threshold, execution_threshold_batched):
                return super()._get_TBT_deadline(self.tpot, self.tpot)

        self.sequence_type = Sequence

        class DeadlineScheduler(module.DeadlineScheduler):
            def _schedule(self):
                # The native waiting-loop checks an initially empty local
                # running list. Enforce its configured admission cap here.
                active = {s.seq_id for s in self.running + self._prefill_queue}
                available = max(0, self.scheduler_config.max_num_seqs - len(active))
                deferred = self.waiting[available:]
                self.waiting = self.waiting[:available]
                try:
                    return super()._schedule()
                finally:
                    self.waiting.extend(deferred)

            def _predict_batch_time(self, decode_context, prefill_context,
                                    num_prefill_tokens, num_decode_tokens):
                # The native coefficients are profiled on the authors' GPU.
                if hardware is None:
                    return super()._predict_batch_time(
                        decode_context, prefill_context, num_prefill_tokens, num_decode_tokens)
                k_tokens, k_requests, k_past, _, intercept = hardware
                num_requests = num_decode_tokens + (num_prefill_tokens > 0)
                return (intercept + k_requests * num_requests
                        + k_tokens * (num_prefill_tokens + num_decode_tokens)
                        + k_past * (decode_context + prefill_context))

        config = NS(chunk_size=chunk_size, max_num_seqs=max_num_seqs,
                    execution_threshold=0.1, execution_threshold_batched=0.4,
                    scheduler_type=scheduler_type,
                    hybrid_prioritization_param=hybrid_prioritization_param,
                    output_len_pred=15, get_type=lambda: "deadline")
        self.native = DeadlineScheduler(NS(max_model_len=sys.maxsize), config,
                                        cache_config(), NS(pipeline_parallel_size=1))
        if perf_model is not None:
            self.native.expected_prefill_throughput = chunk_size / perf_model([(0, chunk_size)])

    def _configure_sequence(self, seq, req):
        # Replace the native random tier assignment with the benchmark SLO.
        seq.tier = 0
        seq.tier_deadline = seq.ttft_deadline = req.ttft
        seq.tpot = req.tpot
