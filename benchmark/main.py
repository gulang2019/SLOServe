import bisect
import math 
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Callable
import heapq 

from .struct import Request, Batch, Clock, RequestInstance, BenchmarkConfig
from .scheduler import Scheduler, create_scheduler
from .perf_model import PerfModel
from .dataset import load_dataset
from .memory import Admission, MemManager, PagedKVCache
from .policies import POLICIES

class PriorityQueue:
    def __init__(self, objs: list[Any], key: Callable | None):
        self.Q = [(key(obj), i, obj) for i, obj in enumerate(objs)]
        heapq.heapify(self.Q)
        self._id = len(self.Q)
        self.key = key
    def pop(self):
        key, _, obj = heapq.heappop(self.Q)
        return key, obj
    def push(self, obj, key: Any = None):
        heapq.heappush(self.Q, (self.key(obj) if key is None else key, self._id, obj))
        self._id += 1
    def top(self): 
        return (self.Q[0][0], self.Q[0][-1])
    def __len__(self):
        return len(self.Q)


def _chain(head: Request):
    req = head
    while req is not None:
        yield req
        req = req.next_req[1] if req.next_req else None


# Fixed log bins for per-call histograms (context tokens, solo processing seconds) kept in run stats.
CTX_EDGES = [10 ** (3 + i / 10) for i in range(34)]      # 1k .. 2M tokens
PROC_EDGES = [10 ** (-2 + i / 5) for i in range(36)]     # 10 ms .. 1e5 s


def _histogram(xs, edges) -> list[int]:
    counts = [0] * (len(edges) + 1)  # [below, bins..., above]
    for x in xs:
        counts[bisect.bisect_right(edges, x)] += 1
    return counts


def solo_time(req: Request, perf_model) -> float:
    """Processing time of a call alone on the GPU: whole prompt, then one step per output token."""
    ctx, out = req.context_len, req.output_len
    t = perf_model([(0, ctx)])
    return t + (out - 1) * perf_model([(ctx, 1)]) if out > 1 else t


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else math.nan


def run(clock: Clock, heads: list[Request],
        scheduler: Scheduler, perf_model: PerfModel,
        mem_manager: MemManager | None = None, *,
        concurrency: int | None = None):
    """Simulate request chains until every request finishes.

    heads are first requests of chains linked by next_req = (gap_s, next). With
    concurrency=None each head arrives at its own arrival time (open loop);
    otherwise `concurrency` chains run at once and a finished chain starts the
    next head (closed loop). A follow-up arrives gap_s after its parent ends.
    Without a mem_manager every request gets its own KV and memory never binds.

    Closed-loop metrics cover the steady state only: requests of chains started
    from the pool (not the first `concurrency`) that arrive before the pool
    runs out, i.e. while all `concurrency` chains are active.
    """
    if mem_manager is None:
        block_size = 16
        n_blocks = sum(math.ceil((r.context_len + r.output_len) / block_size)
                       for head in heads for r in _chain(head))
        mem_manager = POLICIES['fcfs'](PagedKVCache(clock, block_size, num_blocks=max(1, n_blocks),
                                                    kv_bytes_per_token=1, c2g_bandwidth=1.0), perf_model)
    if concurrency is None and any(a.arrival > b.arrival for a, b in zip(heads, heads[1:])):
        raise ValueError('Requests must be ordered by arrival')
    mem = mem_manager.mem
    total = 0
    for head in heads:
        for req in _chain(head):
            total += 1
            if mem.n_blocks_for(req.context_len + req.output_len) > mem.num_blocks:
                raise ValueError('A request needs more KV blocks than the GPU holds')
    if not total:
        return {'n_requests': 0, 'violation_rate': 0.0, 'max_lateness': -math.inf}
    Q = PriorityQueue([], None)                    # (arrival time) -> Request
    pool = list(reversed(heads))
    if concurrency is None:
        for head in heads:
            Q.push(head, head.arrival)
        pool = []
    else:
        for _ in range(min(concurrency, len(pool))):
            head = pool.pop()
            head.arrival = clock.now
            Q.push(head, clock.now)
    measured: set[int] = set()           # id(Request) of steady-state chains
    window = [None, None]                # steady-state start / end times
    weighted = {'running': 0.0, 'held_blocks': 0.0, 'time': 0.0}

    def release(head):
        if window[0] is None:
            window[0] = clock.now
        if window[1] is None:
            measured.update(id(r) for r in _chain(head))
        head.arrival = clock.now
        Q.push(head, clock.now)
        if not pool and window[1] is None:
            window[1] = clock.now
    waiting_reqs: dict[int, RequestInstance] = {}
    pending_kv_reqs = PriorityQueue([], None)      # (ready time) -> RequestInstance
    running_reqs: dict[int, RequestInstance] = {}
    finished_reqs: list[RequestInstance] = []
    n_steps = 0
    # Admission can only change after an arrival or after memory is released
    # (finish, preemption): running keys only shrink and blocked waiters keep theirs.
    dirty = [True]

    preempted_calls = []                 # (KV tokens held, solo processing time) per preemption

    def preempt(rid):
        dirty[0] = True
        inst = running_reqs.pop(rid)
        preempted_calls.append((inst.n_completed_tokens, solo_time(inst.req, perf_model)))
        scheduler.preempt_request(rid)
        inst.preempt(clock.now)
        waiting_reqs[rid] = inst

    def start(inst):
        running_reqs[inst._id] = inst
        mem.commit(inst)
        scheduler.add_request(inst._id, inst.as_request())
        progress = getattr(scheduler, '_requests', None)  # duck-typed test schedulers have none
        assert progress is None or progress[inst._id].remaining == inst.total_tokens - inst.n_completed_tokens

    i = 0
    while len(finished_reqs) < total:
        while len(Q) and Q.top()[0] <= clock.now:
            _, req = Q.pop()
            waiting_reqs[i] = RequestInstance(i, req)
            i += 1
            dirty[0] = True

        adm = Admission([], [], clock.now, [])
        if dirty[0] and waiting_reqs:
            adm = mem_manager.admit(waiting_reqs, running_reqs)
        dirty[0] = False
        for rid in adm.preempted:
            assert rid in running_reqs
            preempt(rid)
        for rid in adm.admitted:
            start(waiting_reqs.pop(rid))
        for rid in adm.admitted_pending_kv:
            pending_kv_reqs.push(waiting_reqs.pop(rid), adm.ready_at)
        while len(pending_kv_reqs) and pending_kv_reqs.top()[0] <= clock.now:
            start(pending_kv_reqs.pop()[1])

        batch = Batch([])
        if running_reqs:
            proposal: Batch = scheduler.schedule()
            allocation = mem_manager.allocate(proposal, running_reqs)
            batch = allocation.batch
            for rid in allocation.preempted:
                assert rid in running_reqs and rid not in dict(batch.n_scheduled_tokens)
                preempt(rid)
            if not batch.n_scheduled_tokens:
                scheduler.cancel()

        if not batch.n_scheduled_tokens:
            events = [q.top()[0] for q in (Q, pending_kv_reqs) if len(q)]
            if not events:
                if running_reqs:
                    continue  # memory was freed by preemption; retry admission
                raise RuntimeError(f'Deadlock: {len(waiting_reqs)} waiting requests cannot be admitted')
            clock.now = max(clock.now, min(events))
            continue

        batch_perf_model = []
        for req_id, n in batch.n_scheduled_tokens:
            batch_perf_model.append((running_reqs[req_id].n_completed_tokens, n))
        start_time = clock.now
        elapsed = perf_model(batch_perf_model)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Batch execution time must be finite and positive')
        if window[0] is not None and window[1] is None:
            weighted['running'] += len(running_reqs) * elapsed
            weighted['held_blocks'] += (mem.num_blocks - mem.n_available) * elapsed
            weighted['time'] += elapsed
        clock.now += elapsed
        n_steps += 1
        scheduler.on_batch_complete(batch, start_time, clock.now)
        for req_id, n in batch.n_scheduled_tokens:
            inst = running_reqs[req_id]
            inst.commit(clock.now, n)
            mem.commit(inst)
            if inst.is_finsihed():
                inst.finish_time = clock.now
                mem_manager.free(inst)
                dirty[0] = True
                running_reqs.pop(req_id)
                finished_reqs.append(inst)
                if inst.req.next_req:
                    gap, next_req = inst.req.next_req
                    next_req.arrival = clock.now + gap
                    Q.push(next_req, next_req.arrival)
                elif pool:
                    release(pool.pop())
    steady = [inst for inst in finished_reqs
              if id(inst.req) in measured and inst.arrival < (window[1] if window[1] is not None else math.inf)]
    # size quartiles call the perf model, so only closed-loop (trace) runs compute them
    stats = summarize(steady or finished_reqs, mem, clock.now, n_steps,
                      perf_model if concurrency is not None else None)
    stats.update(turn_stats(heads, finished_reqs, {id(inst.req) for inst in steady} if steady else None))
    if window[0] is not None and window[1] is not None and window[1] > window[0]:
        # every turn (any chain) whose user message arrives in the steady window
        starts = {id(h) for h in heads} | {id(i.req.next_req[1]) for i in finished_reqs
                                           if i.req.next_req and i.req.next_gap_kind == 'human'}
        n = sum(1 for i in finished_reqs if id(i.req) in starts and window[0] <= i.arrival < window[1])
        stats.update(steady_window_s=window[1] - window[0], turn_throughput_per_h=3600 * n / (window[1] - window[0]))
    if concurrency is not None:  # trace runs: who gets preempted, against all calls
        calls = steady or finished_reqs
        stats.update(preempt_ctx_hist=_histogram([c for c, _ in preempted_calls], CTX_EDGES),
                     preempt_proc_hist=_histogram([p for _, p in preempted_calls], PROC_EDGES),
                     call_ctx_hist=_histogram([i.req.context_len for i in calls], CTX_EDGES),
                     call_proc_hist=_histogram([solo_time(i.req, perf_model) for i in calls], PROC_EDGES))
    t = weighted['time']
    stats.update(n_requests_total=len(finished_reqs), steady_state=bool(steady),
                 mean_running=weighted['running'] / t if t else math.nan,
                 mean_held_kv_fraction=weighted['held_blocks'] / (t * mem.num_blocks) if t else math.nan)
    return stats

import enum

class EventType(enum.Enum): 
    ARRIVAL = 1
    KV_READY = 2
    BATCH_FINISH = 3

@dataclass
class Event:
    t: float 
    _type: EventType
    payload: any
    eid: int = -1

@dataclass 
class EngineState:
    eid: int 
    queue_length: int
    total_prefill_toks_in_q: int
    avail_kv_toks: int

@dataclass 
class EngineOutput:
    completed_requests: list[RequestInstance]
    engine_state: EngineState

@dataclass 
class Engine:
    eid: int 
    clock: Clock

    perf_model: PerfModel
    scheduler: Scheduler
    mem_manager: MemManager # the engines share a global tier KV memory
    waiting_reqs: dict[int, RequestInstance] = field(default_factory=dict)
    pending_kv_reqs: PriorityQueue = field(default_factory=lambda :PriorityQueue([], None))       # (ready time) -> RequestInstance
    running_reqs: dict[int, RequestInstance] = field(default_factory=dict)
    finished_reqs: list[RequestInstance] = field(default_factory=list)
    sleep_t: float = 0.01
    busy: bool = False
    dirty: bool = True 
    busy_s: float = 0.0  # GPU time spent executing batches

    def _start(self,inst):
        self.running_reqs[inst._id] = inst
        self.mem_manager.mem.commit(inst)
        self.scheduler.add_request(inst._id, inst.as_request())

    def _preempt(self, rid):
        inst = self.running_reqs.pop(rid)
        self.scheduler.preempt_request(rid)
        inst.preempt(self.clock.now)
        self.waiting_reqs[rid] = inst

    def on_event(self, e: Event) -> list[Event]:
        assert e.eid == self.eid
        if e._type == EventType.ARRIVAL:
            self.waiting_reqs[e.payload._id] = e.payload
            self.dirty = True 
        # we need a new batch 
        rets = []
        if e._type == EventType.BATCH_FINISH:
            self.busy = False
            batch = e.payload
            self.scheduler.on_batch_complete(batch, batch.start_time, self.clock.now)
            finished_reqs = []
            for req_id, n in batch.n_scheduled_tokens:
                inst = self.running_reqs[req_id]
                inst.commit(self.clock.now, n)
                self.mem_manager.mem.commit(inst)
                if inst.is_finsihed():
                    finished_reqs.append(inst)
                    inst.finish_time = self.clock.now
                    self.mem_manager.free(inst)
                    inst._hashes = None  # finished requests are kept for stats; drop the per-block hashes (GBs per run)
                    inst.history = []    # one entry per step; only main.run's SLO stats read it, not this loop
                    self.running_reqs.pop(req_id)
                    self.dirty = True
            rets.append(Event(e.t, EventType.BATCH_FINISH,
                               EngineOutput(
                                   finished_reqs,
                                   EngineState(
                                       self.eid,
                                       len(self.waiting_reqs),
                                       sum(r.req.context_len - r.n_completed_tokens for r in self.waiting_reqs.values()),
                                       # free KV not yet promised to locally queued requests (may be negative)
                                       self.mem_manager.mem.n_available * self.mem_manager.mem.block_size
                                       - sum(r.total_tokens for r in self.waiting_reqs.values())
                                   )
                               ), -1))
        if self.busy:
            return rets
        # try allocate memory to new requests, if any 
        if self.dirty and self.waiting_reqs: 
            adm = self.mem_manager.admit(self.waiting_reqs, self.running_reqs)
            for rid in adm.preempted:
                assert rid in self.running_reqs
                self._preempt(rid)
            for rid in adm.admitted:
                self._start(self.waiting_reqs.pop(rid))
            for rid in adm.admitted_pending_kv:
                self.pending_kv_reqs.push(self.waiting_reqs.pop(rid), adm.ready_at)
                rets.append(Event(adm.ready_at, EventType.KV_READY, None, self.eid))
            self.dirty = False

        # start request that are ready
        while len(self.pending_kv_reqs) and self.pending_kv_reqs.top()[0] <= self.clock.now:
            self._start(self.pending_kv_reqs.pop()[1])

        if self.running_reqs:
            proposal: Batch = self.scheduler.schedule()
            allocation = self.mem_manager.allocate(proposal, self.running_reqs)
            batch = allocation.batch
            for rid in allocation.preempted:
                assert rid in self.running_reqs and rid not in dict(batch.n_scheduled_tokens)
                self._preempt(rid)
                self.dirty = True 
            if not batch.n_scheduled_tokens:
                # memory is held by requests still loading KV (not preemptible); their KV_READY wakes the engine
                assert len(self.pending_kv_reqs), f'engine {self.eid}: empty batch with nothing to wake it'
                self.scheduler.cancel()
                return rets
            batch_perf_model = []
            for req_id, n in batch.n_scheduled_tokens:
                batch_perf_model.append((self.running_reqs[req_id].n_completed_tokens, n))
            elapsed = self.perf_model(batch_perf_model)
            if not math.isfinite(elapsed):
                raise ValueError('Batch execution time must be finite')
            batch.start_time = e.t
            self.busy = True
            self.busy_s += elapsed
            rets.append(Event(e.t + elapsed, EventType.BATCH_FINISH, batch, self.eid))
        return rets


@dataclass(kw_only=True)
class Dispatcher:
    waiting_pool: list[RequestInstance] = field(default_factory=list)
    engine_states: list[EngineState] = field(default_factory=list)  # filled by run_event_loop
    i: int = 0
    prev_len: dict[int, int] = field(default_factory=dict)  # id(Request) -> previous call's context + output

    def on_event(self, e: Event):
        rets = []
        if e._type == EventType.ARRIVAL:
            req = e.payload
            self.waiting_pool.append(RequestInstance(self.i, req))
            self.i += 1
            

        elif e._type == EventType.BATCH_FINISH:
            engine_output = e.payload
            self.engine_states[engine_output.engine_state.eid] = engine_output.engine_state
            for req in engine_output.completed_requests:
                if req.req.next_req:
                    gap, next_req = req.req.next_req
                    next_req.arrival = req.finish_time + gap
                    self.prev_len[id(next_req)] = req.req.context_len + req.req.output_len
                    rets.append(Event(next_req.arrival, EventType.ARRIVAL, next_req, -1))
        if len(self.waiting_pool):
            placements = self.__call__()
            for req, eid in placements:
                self.waiting_pool.remove(req)
                rets.append(Event(e.t, EventType.ARRIVAL, req, eid))
        return rets

def run_event_loop(heads: list[Request], clock: Clock, dispatcher: Dispatcher, engines: list[Engine],
                   on_tick: Callable | None = None, tick_s: float = 60.0):
    """Run to completion. on_tick(t, Q, finished) samples the state every tick_s seconds of simulated time."""
    Q = PriorityQueue([Event(req.arrival, EventType.ARRIVAL, req) for req in heads],
                           lambda e: e.t)
    next_tick = 0.0
    dispatcher.engine_states = [EngineState(eng.eid, 0, 0, eng.mem_manager.mem.num_blocks * eng.mem_manager.mem.block_size)
                                for eng in engines]
    total = sum(1 for head in heads for _ in _chain(head))
    finished_reqs = []
    while len(Q):
        t, e = Q.pop()
        while on_tick is not None and next_tick <= t:
            clock.now = next_tick
            on_tick(next_tick, Q, finished_reqs)
            next_tick += tick_s
        clock.now = t
        assert isinstance(e, Event)
        if e.eid == -1: 
            for _e in dispatcher.on_event(e):
                Q.push(_e)
        else: 
            for _e in engines[e.eid].on_event(e):
                Q.push(_e)
        if e._type == EventType.BATCH_FINISH and e.eid == -1:
            finished_reqs.extend(e.payload.completed_requests)
    assert len(finished_reqs) == total, f'{total - len(finished_reqs)} requests never finished'
    # process the finished_reqs to generate per-turn and per call stats
    return finished_reqs

@dataclass
class RRDispatcher(Dispatcher):
    n_eng: int
    idx: int = 0

    def __call__(self):
        res = []
        for req in self.waiting_pool:
            res.append((req, self.idx))
            self.idx = (self.idx + 1) % self.n_eng
        return res


@dataclass
class SessionCentricDispatcher(Dispatcher):
    n_eng: int
    idx: int = 0
    session_map: dict = field(default_factory=dict)

    def __call__(self):
        res = []
        for req in self.waiting_pool:
            if req.req.session_id not in self.session_map:
                self.session_map[req.req.session_id] = self.idx
                self.idx = (self.idx + 1) % self.n_eng
            res.append((req, self.session_map[req.req.session_id]))
        return res

@dataclass
class PullBasedDispatcher(Dispatcher):
    perf_model: PerfModel
    fitting_policy: str # first_fit, best_fit, worst_fit
    sorting_policy: str # fcfs, smf, sjf, joint, las
    est_cache: dict[int, float] = field(default_factory=dict)  # id(Request) -> solo time estimate
    turn_cache: dict[int, float] = field(default_factory=dict)  # request id -> time left in its turn
    session_cache: dict[int, int] = field(default_factory = dict)
    back_filling: bool = False

    def __post_init__(self):
        if self.fitting_policy not in ('first_fit', 'best_fit', 'worst_fit', 'sticky_worst_fit'):
            raise ValueError(f'unknown fitting_policy {self.fitting_policy!r}')
        if self.sorting_policy not in ('fcfs', 'smf', 'sjf', 'joint', 'srtf', 'las', 'server_filling'):
            raise ValueError(f'unknown sorting_policy {self.sorting_policy!r}')

    def _est_latency(self, r: Request, prev_len: int | None = None):
        """Solo time: prefill past the previous call's prefix (kept in the shared tier), then decode.

        prev_len is the previous call's context + output; None looks it up for a call that has arrived."""
        if id(r) not in self.est_cache:
            if prev_len is None:
                prev_len = self.prev_len.get(id(r), 0)
            cached = min(prev_len, r.context_len - 1)
            t = self.perf_model([(cached, r.context_len - cached)])
            median_ctx_len = r.context_len + r.output_len // 2
            decode_steps = r.output_len - 1
            if decode_steps > 0:
                t += decode_steps * self.perf_model([(median_ctx_len, 1)])
            self.est_cache[id(r)] = t
        return self.est_cache[id(r)]

    def _est_turn_latency(self, req: RequestInstance):
        """Human-visible time left in this call's turn: solo times of this call and the calls after it that are
        joined by tool gaps, plus those gaps."""
        if req._id not in self.turn_cache:
            r = req.req
            t = self._est_latency(r)
            while r.next_gap_kind == 'tool':
                gap, nxt = r.next_req
                t += gap + self._est_latency(nxt, r.context_len + r.output_len)
                r = nxt
            self.turn_cache[req._id] = t
        return self.turn_cache[req._id]

    def __call__(self):
        res = []
        n_pfx = len(self.waiting_pool)
        if self.sorting_policy == 'smf':
            self.waiting_pool = sorted(self.waiting_pool,
                                       key = lambda req: req.total_tokens)
        elif self.sorting_policy == 'sjf':
            self.waiting_pool = sorted(self.waiting_pool, 
                key = lambda req: self._est_latency(req.req))
        elif self.sorting_policy == 'joint':
            self.waiting_pool = sorted(self.waiting_pool, 
                           key = lambda req: (req.req.call_id + 1) * req.total_tokens)
        elif self.sorting_policy == 'srtf':
            self.waiting_pool = sorted(self.waiting_pool, 
                key = lambda req: self._est_turn_latency(req))
        elif self.sorting_policy == 'las':
            self.waiting_pool = sorted(self.waiting_pool, 
                key = lambda req: req.req.call_id)
        elif self.sorting_policy == 'server_filling':
            self.waiting_pool = sorted(self.waiting_pool, 
                key = lambda req: (req.req.call_id + 1) * req.total_tokens)
            n_pfx = 0
            free_tks = sum(s.avail_kv_toks for s in self.engine_states)
            while n_pfx < len(self.waiting_pool) and free_tks >= 0:
                free_tks -= self.waiting_pool[n_pfx].total_tokens
                n_pfx += 1
            self.waiting_pool = sorted(self.waiting_pool[:n_pfx], key = lambda req: req.total_tokens, reverse = True)\
                + self.waiting_pool[n_pfx:]
        elif self.sorting_policy == 'backfill':
            n_pfx = 0
            free_tks = sum(s.avail_kv_toks for s in self.engine_states)
            while n_pfx < len(self.waiting_pool) and free_tks >= 0:
                free_tks -= self.waiting_pool[n_pfx].total_tokens
                n_pfx += 1
            self.waiting_pool = sorted(self.waiting_pool[:n_pfx], key = lambda req: req.total_tokens, reverse = True)\
                + self.waiting_pool[n_pfx:]
                
        for i, req in enumerate(self.waiting_pool):
            fits = [s for s in self.engine_states if s.avail_kv_toks >= req.total_tokens]
            if not fits:
                if self.back_filling or (self.sorting_policy in ('server_filling', 'backfill') and i < n_pfx):
                    continue
                break  # FCFS: head-of-line blocking; SMF: nothing larger fits either
            if self.fitting_policy == 'first_fit':
                s = fits[0]
            elif self.fitting_policy == 'best_fit':
                s = min(fits, key=lambda s: s.avail_kv_toks)
            elif self.fitting_policy == 'worst_fit':
                s = max(fits, key=lambda s: s.avail_kv_toks) 
            elif self.fitting_policy == 'sticky_worst_fit':
                eid = self.session_cache.get(req.session_id, None)
                s = max(fits, key=lambda s: math.inf if s.eid == eid else s.avail_kv_toks)
            # book the placement now so later requests in this round see it (the next report overwrites)
            s.avail_kv_toks -= req.total_tokens
            s.queue_length += 1
            s.total_prefill_toks_in_q += req.req.context_len - req.n_completed_tokens
            self.session_cache[req.session_id] = s.eid
            res.append((req, s.eid))
        return res

def turn_stats(heads: list[Request], finished: list[RequestInstance], include: set[int] | None) -> dict:
    """Human-visible turn latency: user message -> last output before the next user message.

    A turn starts at a chain head or after a 'human' gap and runs through the
    calls joined by 'tool' gaps, so it includes the recorded tool waits inside
    the turn. Turns are kept when their first call is in `include` (ids of
    requests; None keeps all).
    """
    done = {id(inst.req): inst for inst in finished}
    starts = list(heads)
    starts += [inst.req.next_req[1] for inst in finished if inst.req.next_req and inst.req.next_gap_kind == 'human']
    turn, llm = [], []
    for first in starts:
        if (include is not None and id(first) not in include) or id(first) not in done:
            continue
        req, t_llm = first, 0.0
        while True:
            inst = done[id(req)]
            t_llm += inst.finish_time - inst.arrival
            if not req.next_req or req.next_gap_kind == 'human':
                break
            req = req.next_req[1]
        turn.append(inst.finish_time - done[id(first)].arrival)
        llm.append(t_llm)
    if not turn:
        return {'n_turns': 0}
    return {'n_turns': len(turn),
            'mean_turn_latency': math.fsum(turn) / len(turn),
            'p50_turn_latency': _quantile(turn, 0.50),
            'p90_turn_latency': _quantile(turn, 0.90),
            'p99_turn_latency': _quantile(turn, 0.99),
            'mean_turn_llm': math.fsum(llm) / len(llm),
            'p99_turn_llm': _quantile(llm, 0.99)}


def summarize(finished: list[RequestInstance], mem, makespan: float, n_steps: int, perf_model=None) -> dict:
    """Headline: per-call latency = LLM latency + the tool wait after the call.

    Calls are also grouped into quartiles of their intrinsic size, (context +
    output) x solo processing time, to show which sizes a policy favours.
    """
    llm = [inst.finish_time - inst.arrival for inst in finished]
    call = [lat + (inst.req.next_req[0] if inst.req.next_gap_kind == 'tool' else 0.0)
            for lat, inst in zip(llm, finished)]
    by_size = {}
    if perf_model is not None:
        def size(inst):
            return (inst.req.context_len + inst.req.output_len) * solo_time(inst.req, perf_model)
        order = sorted(range(len(finished)), key=lambda j: size(finished[j]))
        for qi in range(4):
            idx = order[qi * len(order) // 4:(qi + 1) * len(order) // 4]
            vals = [call[j] for j in idx]
            if vals:
                by_size[f'mean_call_latency_q{qi + 1}'] = math.fsum(vals) / len(vals)
                by_size[f'p99_call_latency_q{qi + 1}'] = _quantile(vals, 0.99)
    slo = [inst.stats() for inst in finished]
    useful = sum(inst.total_tokens - (inst.n_first_hit or 0) for inst in finished)
    computed = sum(inst.n_computed for inst in finished)
    s = mem.stats
    return {
        'n_requests': len(finished),
        'mean_call_latency': math.fsum(call) / len(call),
        'p50_call_latency': _quantile(call, 0.50),
        'p90_call_latency': _quantile(call, 0.90),
        'p99_call_latency': _quantile(call, 0.99),
        'mean_llm_latency': math.fsum(llm) / len(llm),
        'p99_llm_latency': _quantile(llm, 0.99),
        'violation_rate': sum(v for v, _ in slo) / len(finished),
        'max_lateness': max(late for _, late in slo),
        'n_preemptions': sum(inst.n_preemptions for inst in finished),
        'recomputed_tokens': computed - useful,
        'computed_tokens': computed,
        'gpu_hit_rate': s.gpu_hit_tokens / s.admitted_tokens if s.admitted_tokens else 0.0,
        'cpu_hit_rate': s.cpu_hit_tokens / s.admitted_tokens if s.admitted_tokens else 0.0,
        'loaded_gb': s.loaded_bytes / 1e9,
        'cpu_missed_tokens': s.cpu_missed_tokens,
        'cpu_hit_tokens': s.cpu_hit_tokens,
        'makespan': makespan,
        'n_steps': n_steps,
        'throughput_tok_s': computed / makespan if makespan else 0.0,
        **by_size,
    }

    
def run_round_robin(reqs: list[Request], n_device: int | None,
                   scheduler_type: str, scheduler_kwargs: dict[str, Any],
                   perf_model: PerfModel):
    """Simulate requests[j::n_device] on independent devices, in device order."""
    n_device = 1 if n_device is None else n_device
    if isinstance(n_device, bool) or not isinstance(n_device, Integral) or n_device < 1:
        raise ValueError('n_device must be a positive integer')
    if not reqs:
        return {'violation_rate': 0.0, 'max_lateness': -math.inf}
    weighted_violations = []
    max_lateness = -math.inf
    for device in range(min(n_device, len(reqs))):
        requests = reqs[device::n_device]
        clock = Clock()
        scheduler = create_scheduler(clock, scheduler_type, dict(scheduler_kwargs))
        stats = run(clock, requests, scheduler, perf_model)
        weighted_violations.append(stats['violation_rate'] * len(requests))
        max_lateness = max(max_lateness, stats['max_lateness'])
    return {'violation_rate': math.fsum(weighted_violations) / len(reqs),
            'max_lateness': max_lateness}


def main(config: BenchmarkConfig):
    perf_kwargs = {'task': config.length_pattern, **config.perf_model_kwargs}
    perf_model = PerfModel(config.hardware, config.model, config.parallel_config, **perf_kwargs)
    reqs = load_dataset(length_pattern=config.length_pattern,
                        arrival_pattern=config.arrival_pattern,
                        request_range=config.request_range,
                        perf_model=perf_model,
                        ttft_scale=config.ttft_scale, tpot=config.tpot)
   
    
    scheduler_kwargs = dict(config.scheduler_kwargs)
    if config.scheduler_type == 'slopacker' and 'hardware_params' not in scheduler_kwargs:
        scheduler_kwargs['hardware_params'] = perf_model.to_legacy_hardware_params()
    if config.scheduler_type == 'serialbatch':
        scheduler_kwargs.setdefault('coefficients', perf_model.coefficients)
    if config.scheduler_type == 'qoserve':
        scheduler_kwargs.setdefault('perf_model', perf_model)
    stats = run_round_robin(reqs, config.n_device, config.scheduler_type,
                           scheduler_kwargs, perf_model)
    
    # TODO: store and report the stats 
    return stats


