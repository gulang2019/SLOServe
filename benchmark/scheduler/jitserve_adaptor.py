"""Native JITServe GMAX and chunked-prefill scheduling, without GPU execution."""

import sys
from types import SimpleNamespace as NS

from .base import Scheduler
from ._jitserve import SequenceGroup, SequenceStatus, load_jitserve
from ..struct import Batch


class JitServeScheduler(Scheduler):
    def __init__(self, clock, *, max_num_batched_tokens=512, max_num_seqs=256,
                 schedule_interval=50, gmax_window=0, gmax_cutoff=0.95,
                 adaptive_cutoff=True, max_swaps_per_iter=3,
                 preemption_threshold=0.1, starvation_delta=0.0,
                 fairness_weight=0.0, penalty_factor=1, output_len_pred=128,
                 oracle=False):
        super().__init__(clock)
        if min(max_num_batched_tokens, max_num_seqs, schedule_interval, output_len_pred) < 1:
            raise ValueError("Batch limits, interval, and output prediction must be positive")
        if not 0 < gmax_cutoff <= 1 or not 0 <= fairness_weight <= 1 or gmax_window < 0 or max_swaps_per_iter < 0:
            raise ValueError("Invalid GMAX configuration")
        self.loader, module, self.info = load_jitserve(clock)
        adapter = self

        class NativeScheduler(module.SLOScheduler):
            def _stop_dull_scheduling(self):
                return []  # Serve all valid requests rather than idle-aborting.

            def _accumulate_goodput(self):
                pass  # Credited at actual simulated completion, including finished groups.

            def _get_num_new_tokens(self, seq_group, status, enable_chunking, budget):
                n = super()._get_num_new_tokens(seq_group, status, enable_chunking, budget)
                if status == SequenceStatus.SWAPPED:
                    adapter._swapped_chunks[id(seq_group)] = n
                return n

            def _schedule_slo_swapped(self, seq_group, *args):
                # The checked-in caller omits num_new_tokens. Restore its
                # already-planned chunk instead of treating lookahead=0 as work.
                if len(args) == 2:
                    args = (adapter._swapped_chunks[id(seq_group)], *args)
                return super()._schedule_slo_swapped(seq_group, *args)

            def _adjust_batch_limits(self, process_list, min_tbt_required, budget):
                super()._adjust_batch_limits(process_list, min_tbt_required, budget)
                self.scheduler_config.max_num_seqs = max(1, self.scheduler_config.max_num_seqs)
                budget.max_num_seqs = max(1, budget.max_num_seqs)

        config = NS(task="generate", policy="jitserve", max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs, max_model_len=sys.maxsize, penalty_factor=penalty_factor,
            top_k_selection=1, max_swaps_per_iter=max_swaps_per_iter, search_strategy="sliding_window",
            preemption_mode="swap", gmax_cutoff=gmax_cutoff, adaptive_cutoff=adaptive_cutoff,
            gmax_window=gmax_window, starvation_delta=starvation_delta, fairness_weight=fairness_weight,
            preemption_threshold=preemption_threshold, swap_bandwidth_gbps=16.0,
            max_waiting_time=0.0, is_multi_step=False, num_scheduler_steps=1,
            chunked_prefill_enabled=True, num_lookahead_slots=0, delay_factor=0.0)
        cache = NS(block_size=16, num_gpu_blocks=sys.maxsize, num_cpu_blocks=sys.maxsize,
                   is_attention_free=False, sliding_window=None,
                   enable_prefix_caching=False, swap_space_bytes=0)
        self.native = NativeScheduler(config, cache, None)
        self.native.policy.schedule_interval = schedule_interval
        self.native.enable_artificial_preemption = False
        self.output_len_pred = output_len_pred
        self.oracle = oracle
        self.groups = {}
        self._swapped_chunks = {}

    def _add_request(self, req_id, req):
        prediction = req.output_len if self.oracle else (req.predicted_output_len or self.output_len_pred)
        info = self.info.RequestInfo(self.info.RequestType.LATENCY,
            (req.ttft, req.tpot, 0.0), req.client_id, req_id, 0.0,
            req.context_len, prediction)
        group = SequenceGroup(req_id, req, info, self.info.RequestSLOMetrics(req.arrival))
        self.groups[req_id] = group
        self.native.add_seq_group(group)

    def _schedule(self):
        self._swapped_chunks.clear()
        output = self.native._schedule()
        if output.ignored_seq_groups:
            raise RuntimeError("Unexpected JITServe rejection in serve-all mode")
        return Batch([(item.seq_group.first_seq.seq_id, item.token_chunk_size)
                      for item in output.scheduled_seq_groups])

    def _on_batch_complete(self, batch, start, end):
        for req_id, n in batch.n_scheduled_tokens:
            group = self.groups[req_id]
            seq = group.first_seq
            if group.metrics.first_scheduled_time is None:
                group.metrics.first_scheduled_time = start
            seq.computed += n
            if not seq.is_prefill():
                seq.outputs += 1
            group.request_info.output_len = max(group.request_info.output_len, seq.outputs + 1)
            if seq.outputs == seq.request.output_len:
                seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
                group.concord_metrics.TTLT = end - group.arrival_time
        self.native.slo_tracker.update_seq_group_metrics(list(self.groups.values()))
        for req_id, _ in batch.n_scheduled_tokens:
            group = self.groups[req_id]
            gain = group.concord_metrics.service_gain
            self.native._frame_goodput += gain
            self.native._client_service[group.client_id] += gain
        self.native.free_finished_seq_groups()
        self.native.get_and_reset_finished_requests_ids()
        for req_id, _ in batch.n_scheduled_tokens:
            if self.groups[req_id].is_finished():
                del self.groups[req_id]
