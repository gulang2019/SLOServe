import math 
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

from .struct import Request, Batch, Clock
from .scheduler import Scheduler, create_scheduler
from .perf_model import PerfModel
from .dataset import load_dataset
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


@dataclass 
class RequestInstance:
    _id: int
    req: Request 
    n_completed_tokens: int = 0
    history: list[tuple[float, int]] = field(default_factory = list)
    
    def __post_init__(self):
        self.n_completed_tokens = self.req.cached_len or 0
    
    @property
    def arrival(self): return self.req.arrival 
    
    def commit(self, t: float, n: int):
        self.n_completed_tokens += n
        self.history.append((t, n)) 

    def is_finsihed(self):
        return self.n_completed_tokens >= (self.req.context_len + self.req.output_len - 1)
    
    def stats(self):
        acc = self.req.cached_len or 0
        lateness = - math.inf
        for t, n in self.history:
            acc += n
            if acc >= self.req.context_len + self.req.thinking_len:
                deadline = (acc - self.req.context_len) * self.req.tpot + self.req.ttft + self.req.arrival
                lateness = max(lateness, t - deadline)
        assert acc == self.req.context_len + self.req.output_len - 1
        return lateness > 0, lateness
            


def run(clock: Clock, reqs: list[Request], scheduler: Scheduler, perf_model: PerfModel):
    if not reqs:
        return {'violation_rate': 0.0, 'max_lateness': -math.inf}
    if any(a.arrival > b.arrival for a, b in zip(reqs, reqs[1:])):
        raise ValueError('Requests must be ordered by arrival')
    i = 0
    running_reqs: dict[int, RequestInstance] = {}
    finished_reqs: list[RequestInstance] = []
    while len(finished_reqs) < len(reqs):
        if not running_reqs and i < len(reqs):
            clock.now = max(clock.now, reqs[i].arrival)

        while i < len(reqs) and reqs[i].arrival <= clock.now:
            req_instance = RequestInstance(_id = i, req = reqs[i])
            scheduler.add_request(i, reqs[i])
            running_reqs[i] = req_instance
            i += 1 

        batch: Batch = scheduler.schedule()
        if not batch.n_scheduled_tokens:
            raise RuntimeError('Scheduler returned no work with active requests')
        batch_perf_model = []
        for req_id, n in batch.n_scheduled_tokens:
            batch_perf_model.append((running_reqs[req_id].n_completed_tokens, n))
        start = clock.now 
        elapsed = perf_model(batch_perf_model)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Batch execution time must be finite and positive')
        clock.now += elapsed
        scheduler.on_batch_complete(batch, start, clock.now)
        for req_id, n in batch.n_scheduled_tokens:
            req = running_reqs[req_id]
            req.commit(clock.now, n)
            if req.is_finsihed():
                running_reqs.pop(req_id)
                finished_reqs.append(req)
    violation_count = 0
    max_lateness = - math.inf 
    for req in finished_reqs: 
        is_violation, lateness = req.stats()
        max_lateness = max(lateness, max_lateness)
        violation_count += is_violation
    violation_rate = violation_count / len(reqs)
    return {
        'violation_rate': violation_rate, 
        'max_lateness': max_lateness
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


