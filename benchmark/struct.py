import math 
from dataclasses import dataclass, field, replace
from typing import Any, Optional
import enum


@dataclass 
class Request:
    arrival: float
    cached_len: int | None 
    context_len: int
    output_len: int
    ttft: float
    tpot: float
    client_id: int = 0
    thinking_len: int = 0
    hit_len: int = 0
    predicted_output_len: int | None = None
    prompt_ids: list[int] = field(default_factory = list)
    generated_ids: list[int] = field(default_factory = list)
    next_req: Optional[tuple[float, 'Request']] = field(default=None, repr=False, compare=False) # next request in the same session
    # Coding-agent traces (benchmark/tracelab.py): the gap after this request is
    # a tool wait ('tool') or a human wait ('human'); prompt/output structure is
    # rebuilt lazily by segment.spans(round_in_segment).
    next_gap_kind: str | None = None
    session_id: str | None = None
    call_id: int | None = None # the index of the call in this turn
    segment: Any = field(default=None, repr=False, compare=False)
    round_in_segment: int = 0

@dataclass
class KVCacheBlock:
    idx: int
    reference_cnt: int = 0
    _hash: Optional[str] = None
    parent: Optional["KVCacheBlock"] = None
    next_blocks: dict[str, "KVCacheBlock"] = field(default_factory=dict)
    prev: Optional["KVCacheBlock"] = None
    next: Optional["KVCacheBlock"] = None

@dataclass 
class BenchmarkConfig: 
    length_pattern: str
    arrival_pattern: str 
    request_range: tuple[int,int] | None
    n_device: int | None
    
    hardware: str
    model: str
    parallel_config: str 
    
    scheduler_type: str
    scheduler_kwargs: dict[str, Any]
    perf_model_kwargs: dict[str, Any] = field(default_factory=dict)
    ttft_scale: float = 5.0
    tpot: float = 0.05


RID=int

@dataclass
class RequestInstance:
    """Simulator-side state of one request across admissions and preemptions.

    n_completed_tokens counts tokens of the full sequence (prompt, then outputs)
    whose KV is computed; it drops on preemption and jumps on a prefix hit.
    history holds (time, n_completed_tokens, event) with event 'commit',
    'admit' or 'preempt'; outputs are judged only past the high-water mark.
    """
    _id: RID
    req: Request
    n_completed_tokens: int = 0
    blocks: list[KVCacheBlock] = field(default_factory = list)
    history: list[tuple[float, int, str]] = field(default_factory = list)
    n_registered_blocks: int = 0     # leading blocks published to the prefix cache
    high_water: int = 0              # most tokens ever computed
    n_preemptions: int = 0
    n_computed: int = 0              # tokens actually executed, recompute included
    n_first_hit: int | None = None   # prefix hit at first admission
    finish_time: float | None = None
    _hashes: list | None = field(default=None, repr=False)

    def __post_init__(self):
        self.n_completed_tokens = self.req.cached_len or 0
        self.high_water = self.n_completed_tokens

    @property
    def arrival(self): return self.req.arrival

    @property
    def total_tokens(self):
        return self.req.context_len + self.req.output_len - 1

    @property
    def session_id(self): return self.req.session_id

    @property
    def n_generated(self):
        """Outputs already delivered to the user (they are never regenerated)."""
        return max(0, self.high_water - self.req.context_len + 1)

    def resume_context_len(self):
        """Prompt length seen by the scheduler: the prompt plus delivered outputs."""
        return self.req.context_len + self.n_generated

    def as_request(self) -> Request:
        """Request for (re)submission whose progress equals n_completed_tokens."""
        g = self.n_generated
        context = self.req.context_len + g
        assert self.n_completed_tokens < context, 'computed tokens must leave the last prompt token'
        return replace(self.req, context_len=context, output_len=self.req.output_len - g,
                       cached_len=self.n_completed_tokens, ttft=self.req.ttft + g * self.req.tpot,
                       thinking_len=max(0, self.req.thinking_len - g),
                       predicted_output_len=None if self.req.predicted_output_len is None
                       else max(1, self.req.predicted_output_len - g))

    def hashes(self, block_size: int) -> list:
        """Chained hash of every full block of the full sequence."""
        if self._hashes is None:
            from .tracelab import block_hashes
            if self.req.segment is not None:
                prompt, output = self.req.segment.spans(self.req.round_in_segment)
            else:  # no structure: the request shares nothing
                prompt = [(('req', id(self.req), 0), self.req.context_len)]
                output = [(('req', id(self.req), 1), self.req.output_len)]
            self._hashes = block_hashes(prompt + output, block_size)
        return self._hashes

    def admit(self, t: float, n_hit: int):
        n_hit = max(n_hit, self.req.cached_len or 0)  # legacy traces declare a cached prefix
        if self.n_first_hit is None:
            self.n_first_hit = n_hit
        self.n_completed_tokens = n_hit
        self.high_water = max(self.high_water, n_hit)
        self.history.append((t, n_hit, 'admit'))

    def preempt(self, t: float):
        self.n_completed_tokens = 0
        self.n_registered_blocks = 0
        self.blocks = []
        self.n_preemptions += 1
        self.history.append((t, 0, 'preempt'))

    def commit(self, t: float, n: int):
        self.n_completed_tokens += n
        self.n_computed += n
        self.high_water = max(self.high_water, self.n_completed_tokens)
        self.history.append((t, self.n_completed_tokens, 'commit'))

    def is_finsihed(self):
        return self.n_completed_tokens >= self.total_tokens

    def stats(self):
        emitted = self.req.cached_len or 0
        lateness = - math.inf
        for t, acc, event in self.history:
            if event != 'commit' or acc <= emitted:
                continue
            emitted = acc
            if acc >= self.req.context_len + self.req.thinking_len:
                deadline = (acc - self.req.context_len) * self.req.tpot + self.req.ttft + self.req.arrival
                lateness = max(lateness, t - deadline)
        assert emitted == self.total_tokens
        return lateness > 0, lateness

@dataclass 
class Batch:
    n_scheduled_tokens: list[tuple[int, int]] # request id, n_sch_tokens
    
@dataclass 
class Clock:
    now: float = 0.0

