"""Throughput-greedy scheduler: run every decode, then fill the token budget with prefill chunks."""

from .base import Scheduler
from ..struct import Batch


class GreedyScheduler(Scheduler):
    """No SLO logic and no native state; memory decisions belong to the memory policy.

    Each step: one token for every request past its prompt, oldest first, then
    prefill chunks in arrival order until max_batch_tokens is used.
    """

    def __init__(self, clock, *, max_batch_tokens=8192, max_num_seqs=1024):
        super().__init__(clock)
        if max_batch_tokens < 1 or max_num_seqs < 1:
            raise ValueError('max_batch_tokens and max_num_seqs must be positive')
        self.max_batch_tokens = max_batch_tokens
        self.max_num_seqs = max_num_seqs

    def _add_request(self, req_id, req):
        pass

    def _schedule(self):
        order = sorted(self._requests, key=lambda r: (self._requests[r].request.arrival, r))
        budget, work = self.max_batch_tokens, []
        for req_id in order:  # decodes
            p = self._requests[req_id]
            if p.computed >= p.request.context_len - 1 and len(work) < self.max_num_seqs and budget:
                work.append((req_id, 1))
                budget -= 1
        scheduled = {r for r, _ in work}
        for req_id in order:  # prefill chunks
            if budget <= 0 or len(work) >= self.max_num_seqs:
                break
            p = self._requests[req_id]
            if req_id in scheduled:
                continue
            n = min(p.request.context_len - p.computed, budget)
            work.append((req_id, n))
            budget -= n
        return Batch(work)

    def _on_batch_complete(self, batch, start, end):
        pass

    def _preempt_request(self, req_id):
        pass

    def _on_dropped(self, req_ids):
        pass
