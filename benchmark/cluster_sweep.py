"""Dispatcher sweep on N servers: dataset x KV per GPU x arrival rate x dispatcher x seed.

Open loop across segments, closed loop inside one: segment heads arrive as a
Poisson process (rate per GPU x N), sampled without replacement; each follow-up
arrives its recorded gap after the previous call finishes. Every engine runs
greedy batching with the FCFS memory policy and keeps preempted requests in its
own queue (no migration). All engines share one host KV tier, each loading over
its own CPU->GPU link. Sessions with a call larger than one GPU's KV are dropped.

Metrics cover calls/turns whose first call arrives in [WARMUP_H, ARRIVAL_H);
the run continues until everything drains. Results append to JSON lines, one
per run, so an interrupted sweep resumes.

    python -m benchmark.cluster_sweep --out benchmark/results/cluster/sweep.jsonl --workers 24
"""

import argparse
import json
import os
import math
import multiprocessing as mp
import queue
import random
import resource
import time
from pathlib import Path

from .main import (_chain, _quantile, run_event_loop, turn_stats, Engine, RRDispatcher,
                   SessionCentricDispatcher, PullBasedDispatcher)
from .mem_sweep import (A100_KV_GB, BLOCK_SIZE, C2G_BANDWIDTH, DATASETS, KV_BYTES_PER_TOKEN,
                        MAX_BATCH_TOKENS, MAX_NUM_SEQS, MODEL, load_workload)
from .memory import CpuTier, PagedKVCache
from .perf_model import PerfModel
from .policies import POLICIES
from .scheduler.greedy import GreedyScheduler
from .struct import Clock

N_SERVERS = 8
KV_GB = [20.0, 40.0, A100_KV_GB, 120.0]
RATES = {'codex': [10, 20, 30, 40, 50, 60], 'claude_v0': [10, 20, 30, 40, 50, 60],  # segments / h / GPU
         'copilot': [20, 40, 60, 80, 100, 120]}  # Copilot saturates near 85 / h / GPU (closed loop, A100 pool)
SEEDS = [0, 1, 2]
ARRIVAL_H, WARMUP_H = 4.0, 0.5
DISPATCHERS = {
    'rr': lambda n, perf: RRDispatcher(n_eng=n),
    'session': lambda n, perf: SessionCentricDispatcher(n_eng=n),
    'wf_fcfs': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='fcfs'),
    'wf_smf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='smf'),
    'wf_sjf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='sjf'),
    'wf_joint': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='joint'),
    'swf_fcfs': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='sticky_worst_fit', sorting_policy='fcfs'),
    'swf_smf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='sticky_worst_fit', sorting_policy='smf'),
    'swf_sjf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='sticky_worst_fit', sorting_policy='sjf'),
    'swf_joint': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='sticky_worst_fit', sorting_policy='joint'),
    'wf_srtf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='srtf'),
    'wf_las': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='las'),
    'wf_las': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='las'),
    'wf_sf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='worst_fit', sorting_policy='server_filling'),
    'swf_srtf': lambda n, perf: PullBasedDispatcher(perf_model=perf, fitting_policy='sticky_worst_fit', sorting_policy='srtf'),
}

_heads = {}


def _init(datasets):
    for name in datasets:
        _heads[name] = load_workload(name)[0]


def num_blocks(kv_gb):
    return int(kv_gb * 1e9 / (KV_BYTES_PER_TOKEN * BLOCK_SIZE))


def eligible(heads, kv_gb):
    """Segments of sessions whose every call fits one GPU's KV."""
    cap = num_blocks(kv_gb) * BLOCK_SIZE
    too_big = {h.session_id for h in heads for r in _chain(h) if r.context_len + r.output_len > cap}
    return [h for h in heads if h.session_id not in too_big], len(too_big)


def arrivals(heads, rate_per_h, seed, arrival_h=ARRIVAL_H):
    """Poisson arrival times over arrival_h hours, one segment each, sampled without replacement."""
    rng = random.Random(seed)
    pool = list(heads)
    rng.shuffle(pool)
    out, t = [], rng.expovariate(rate_per_h / 3600)
    while t < arrival_h * 3600:
        if len(out) == len(pool):
            raise ValueError(f'segment pool exhausted at {len(pool)} arrivals')
        pool[len(out)].arrival = t
        out.append(pool[len(out)])
        t += rng.expovariate(rate_per_h / 3600)
    return out


def zero_load(req, prev_len, perf):
    """Latency alone on an idle GPU: load the prefix (previous call's context + output, full blocks) from the
    CPU tier at full link bandwidth, prefill the rest in MAX_BATCH_TOKENS chunks, then decode."""
    done = min(prev_len, req.context_len - 1) // BLOCK_SIZE * BLOCK_SIZE
    t = done * KV_BYTES_PER_TOKEN / C2G_BANDWIDTH
    while done < req.context_len:
        n = min(MAX_BATCH_TOKENS, req.context_len - done)
        t += perf([(done, n)])
        done += n
    if req.output_len > 1:  # decode time is linear in context: the mean step sits at the midpoint context
        t += (req.output_len - 1) * perf([(req.context_len + (req.output_len - 2) // 2, 1)])
    return t


def _dist(prefix, xs):
    return {f'mean_{prefix}': math.fsum(xs) / len(xs), f'p50_{prefix}': _quantile(xs, 0.50),
            f'p90_{prefix}': _quantile(xs, 0.90), f'p99_{prefix}': _quantile(xs, 0.99)}


def window_stats(heads, finished, t0, t1, perf):
    ins = [i for i in finished if t0 <= i.arrival < t1]
    stats = turn_stats(heads, finished, {id(i.req) for i in ins})
    llm = [i.finish_time - i.arrival for i in ins]
    stats.update(n_calls=len(ins), mean_call_latency=math.fsum(llm) / len(llm),
                 p50_call_latency=_quantile(llm, 0.50), p90_call_latency=_quantile(llm, 0.90),
                 p99_call_latency=_quantile(llm, 0.99))
    # slowdown: latency / zero-load latency, per call and per turn (a turn's ideal adds its tool waits)
    prev, ideal, starts = {}, {}, {id(h) for h in heads}
    for h in heads:
        for r in _chain(h):
            if r.next_req:
                prev[id(r.next_req[1])] = r.context_len + r.output_len
                if r.next_gap_kind == 'human':
                    starts.add(id(r.next_req[1]))
    done = {id(i.req): i for i in finished}
    for i in finished:
        ideal[id(i.req)] = zero_load(i.req, prev.get(id(i.req), 0), perf)
    stats.update(_dist('call_slowdown', [(i.finish_time - i.arrival) / ideal[id(i.req)] for i in ins]))
    turn_sd = []
    for first in ins:
        if id(first.req) not in starts:
            continue
        r, t_ideal = first.req, 0.0
        while True:
            t_ideal += ideal[id(r)]
            if not r.next_req or r.next_gap_kind == 'human':
                break
            t_ideal += r.next_req[0]
            r = r.next_req[1]
        turn_sd.append((done[id(r)].finish_time - first.arrival) / t_ideal)
    stats.update(_dist('turn_slowdown', turn_sd))
    # throughput over the window: offered = segments arriving, completed = segments / turns ending
    hours = (t1 - t0) / 3600
    last = [i for i in finished if not i.req.next_req]
    turn_end = [i for i in finished if not i.req.next_req or i.req.next_gap_kind == 'human']
    stats.update(offered_seg_per_h=sum(t0 <= h.arrival < t1 for h in heads) / hours,
                 completed_seg_per_h=sum(t0 <= i.finish_time < t1 for i in last) / hours,
                 completed_turn_per_h=sum(t0 <= i.finish_time < t1 for i in turn_end) / hours)
    return stats


def job_key(job):
    return (job['dataset'], job['dispatcher'], float(job['kv_gb']), job['rate'], job['seed'])


def run_job(job):
    started = time.time()
    try:
        heads, n_dropped = eligible(_heads[job['dataset']], job['kv_gb'])
        n = job['n_servers']
        heads = arrivals(heads, job['rate'] * n, job['seed'])
        clock, perf = Clock(), PerfModel('single-gpu', MODEL, 'tp1')
        tier = CpuTier(clock)
        engines = [Engine(eid, clock, perf,
                          GreedyScheduler(clock, max_batch_tokens=MAX_BATCH_TOKENS, max_num_seqs=MAX_NUM_SEQS),
                          POLICIES['fcfs'](PagedKVCache(clock, BLOCK_SIZE, num_blocks=num_blocks(job['kv_gb']),
                                                        kv_bytes_per_token=KV_BYTES_PER_TOKEN,
                                                        c2g_bandwidth=C2G_BANDWIDTH, cpu_tier=tier), perf))
                   for eid in range(n)]
        finished = run_event_loop(heads, clock, DISPATCHERS[job['dispatcher']](n, perf), engines)
        stats = window_stats(heads, finished, WARMUP_H * 3600, ARRIVAL_H * 3600, perf)
        useful = sum(i.total_tokens - (i.n_first_hit or 0) for i in finished)
        computed = sum(i.n_computed for i in finished)
        mems = [e.mem_manager.mem for e in engines]
        admitted = sum(m.stats.admitted_tokens for m in mems)
        stats.update(n_segments=len(heads), n_sessions_dropped=n_dropped, makespan_h=clock.now / 3600,
                     drain_h=clock.now / 3600 - ARRIVAL_H,
                     n_preemptions=sum(i.n_preemptions for i in finished),
                     recomputed_tokens=computed - useful, computed_tokens=computed,
                     gpu_hit_rate=sum(m.stats.gpu_hit_tokens for m in mems) / admitted,
                     cpu_hit_rate=sum(m.stats.cpu_hit_tokens for m in mems) / admitted,
                     loaded_gb=sum(m.stats.loaded_bytes for m in mems) / 1e9)
        error = None
    except Exception as exc:  # keep the sweep going; the line records the failure
        stats, error = {}, f'{type(exc).__name__}: {exc}'
    return {**job, 'wall_s': time.time() - started, 'error': error,
            'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, **stats}


def jobs(datasets, kv_gbs, dispatchers, seeds, n_servers):
    out = [dict(dataset=d, dispatcher=p, kv_gb=kv, rate=r, seed=s, n_servers=n_servers)
           for d in datasets for kv in kv_gbs for r in RATES[d] for p in dispatchers for s in seeds]
    return sorted(out, key=lambda j: (j['rate'], j['kv_gb']))  # lightest first: usable results arrive early


def done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get('error'):
                    keys.add(job_key(row))
    return keys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 4))
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    parser.add_argument('--kv-gb', type=float, nargs='+', default=KV_GB)
    parser.add_argument('--dispatchers', nargs='+', default=list(DISPATCHERS))
    parser.add_argument('--rates', type=float, nargs='+', help='override RATES for every dataset')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--n-servers', type=int, default=N_SERVERS)
    parser.add_argument('--mem-frac', type=float, default=0.75, help='cap on total RAM used by running jobs')
    args = parser.parse_args(argv)
    if args.rates:
        for d in RATES:
            RATES[d] = args.rates
    args.out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys(args.out)
    pending = [j for j in jobs(args.datasets, args.kv_gb, args.dispatchers, args.seeds, args.n_servers)
               if job_key(j) not in finished]
    budget = args.mem_frac * os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
    print(f'{len(finished)} runs already done, {len(pending)} pending, up to {args.workers} workers, '
          f'RAM budget {budget:.0f} GB', flush=True)
    if not pending:
        return
    _init(args.datasets)  # load once; forked workers share it
    total = len(pending)
    t0, peak, running, done = time.time(), 3.0, 0, queue.Queue()  # peak: GB per run, raised as runs report
    # one process per run (memory goes back to the OS); start a run only if every running one could reach `peak`
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=1) as pool, args.out.open('a') as out:
        for i in range(1, total + 1):
            while pending and running < args.workers and (running + 1) * peak <= budget:
                pool.apply_async(run_job, (pending.pop(0),), callback=done.put)
                running += 1
            row = done.get()
            running -= 1
            peak = max(peak, 1.1 * row['peak_rss_gb'])
            out.write(json.dumps(row) + '\n')
            out.flush()
            status = row['error'] or (f"turn mean {row['mean_turn_latency']:.0f}s p99 {row['p99_turn_latency']:.0f}s, "
                                      f"seg/h {row['completed_seg_per_h']:.0f}/{row['offered_seg_per_h']:.0f}")
            print(f"[{i}/{total} {time.time() - t0:.0f}s] {row['dataset']} {row['dispatcher']} "
                  f"kv={row['kv_gb']:g} rate={row['rate']:g} seed={row['seed']} ({row['wall_s']:.0f}s): {status}",
                  flush=True)


if __name__ == '__main__':
    main()
