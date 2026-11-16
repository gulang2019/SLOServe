"""Serial batch execution contract shared by the simulation adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from ..struct import Request, Batch, Clock


@dataclass
class Progress:
    request: Request
    computed: int

    @property
    def generated(self):
        return max(0, self.computed - self.request.context_len + 1)

    @property
    def remaining(self):
        return self.request.context_len + self.request.output_len - 1 - self.computed


class Scheduler(ABC):
    """Adapters own native state; the simulator owns its separate history.

    Requests arrive once, at clock.now. schedule() reserves one batch without
    advancing token progress. Advance the clock before on_batch_complete().
    KV capacity is unlimited and requests are retained until completion.
    """

    def __init__(self, clock: Clock):
        self.clock = clock
        self._requests: dict[int, Progress] = {}
        self._seen: set[int] = set()
        self._pending: tuple[tuple[int, int], ...] | None = None
        self._scheduled_at: float | None = None

    def add_request(self, req_id: int, req: Request) -> None:
        if req_id in self._seen:
            raise ValueError(f"Request {req_id} was already added")
        if req.context_len < 1 or req.output_len < 1:
            raise ValueError("context_len and output_len must be positive")
        cached = req.cached_len or 0
        if not 0 <= cached < req.context_len:
            raise ValueError("cached_len must be in [0, context_len); leave the final prompt token to execute")
        if not all(math.isfinite(v) for v in (req.arrival, req.ttft, req.tpot)) or req.ttft <= 0 or req.tpot <= 0:
            raise ValueError("Arrival must be finite and SLO durations finite and positive")
        if req.arrival > self.clock.now:
            raise ValueError("add_request() must be called at or after arrival")
        if req.predicted_output_len is not None and req.predicted_output_len < 1:
            raise ValueError("predicted_output_len must be positive")
        self._requests[req_id] = Progress(req, cached)
        try:
            self._add_request(req_id, req)
        except Exception:
            del self._requests[req_id]
            raise
        self._seen.add(req_id)

    def schedule(self) -> Batch:
        if self._pending is not None:
            raise RuntimeError("Complete the previous batch before scheduling again")
        if not self._requests:
            return Batch([])
        batch = self._schedule()
        ids = set()
        for req_id, n in batch.n_scheduled_tokens:
            if req_id in ids or req_id not in self._requests:
                raise RuntimeError(f"Invalid or duplicate scheduled request {req_id}")
            ids.add(req_id)
            progress = self._requests[req_id]
            limit = progress.request.context_len - progress.computed
            limit = limit if limit > 0 else 1
            if not isinstance(n, int) or not 0 < n <= min(limit, progress.remaining):
                raise RuntimeError(f"Invalid token count {n} for request {req_id}")
        if not ids:
            raise RuntimeError("Scheduler stalled with active requests")
        self._pending = tuple(batch.n_scheduled_tokens)
        self._scheduled_at = self.clock.now
        return batch

    def on_batch_complete(self, batch: Batch, start: float, end: float) -> None:
        if self._pending is None or tuple(batch.n_scheduled_tokens) != self._pending:
            raise RuntimeError("Completion must match the outstanding batch")
        if start != self._scheduled_at or not math.isfinite(end) or end <= start or self.clock.now != end:
            raise ValueError("Advance clock.now to the finite batch end before completion")
        self._on_batch_complete(batch, start, end)
        for req_id, n in batch.n_scheduled_tokens:
            progress = self._requests[req_id]
            progress.computed += n
            if not progress.remaining:
                del self._requests[req_id]
        self._pending = None
        self._scheduled_at = None

    @abstractmethod
    def _add_request(self, req_id: int, req: Request) -> None: ...

    @abstractmethod
    def _schedule(self) -> Batch: ...

    @abstractmethod
    def _on_batch_complete(self, batch: Batch, start: float, end: float) -> None: ...
