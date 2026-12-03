"""Memory-policy sweep over TraceLab workloads: dataset x policy x KV size x concurrency x seed.

Each run is a closed-loop simulation (benchmark.main.run) with the greedy
scheduler and one memory policy. Results append to a JSON-lines file, one line
per run with every parameter, so an interrupted sweep resumes where it stopped.

    python -m benchmark.mem_sweep --out benchmark/results/mem_sweep/a100.jsonl --workers 24

Headline metric: human-visible turn latency (benchmark.main.turn_stats).
"""

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

from .main import run
from .memory import PagedKVCache
from .perf_model import PerfModel
from .policies import POLICIES
from .scheduler.greedy import GreedyScheduler
from .struct import Clock
from .copilot import load_copilot
from .tracelab import load_tracelab

# Fixed setup: Qwen2.5-7B bf16 on one A100 80GB, profiled in benchmark/profiling/ (README there).
MODEL = 'Qwen/Qwen2.5-7B-Instruct@A100-80GB'
KV_BYTES_PER_TOKEN = 57344          # Qwen2.5-7B, bf16
A100_KV_TOKENS = 1078045            # SGLang KV pool at mem_fraction_static 0.92 (profile's kv_capacity_tokens)
A100_KV_GB = A100_KV_TOKENS * KV_BYTES_PER_TOKEN / 1e9  # 61.8 GB
BLOCK_SIZE = 64
MAX_BATCH_TOKENS = 8192
MAX_NUM_SEQS = 256
C2G_BANDWIDTH = 25e9                # bytes/s
UNLIMITED_GB = 2000.0

DATASETS = {
    'codex': dict(provider='codex'),
    'claude_v0': dict(provider='claude'),
    'copilot': dict(provider='copilot'),   # Azure GitHub Copilot 2026, 2026-06-01, Model A (copilot.py)
}
# One KV size, the A100 pool; N spans light load to a pool that is over 90% held (FCFS calibration).
KV_GB = {'codex': [A100_KV_GB], 'claude_v0': [A100_KV_GB], 'copilot': [A100_KV_GB]}
CONCURRENCY = [4, 8, 12, 16, 20, 24, 32, 48]
SEEDS = [0, 1, 2]

_heads = {}


def load_workload(name, **overrides):
    """(segment heads, LoadReport) of a DATASETS entry; overrides go to the loader (e.g. split_wait_s)."""
    kw = {**DATASETS[name], **overrides}
    if kw['provider'] == 'copilot':
        kw.pop('provider')
        return load_copilot(**kw)
    return load_tracelab(**kw)


def _init(datasets):
    for name in datasets:
        _heads[name] = load_workload(name)[0]


def n_segments(concurrency):
    return max(200, 10 * concurrency)


def job_key(job):
    return (job['dataset'], job['policy'], float(job['kv_gb']), job['concurrency'], job['seed'])


def run_job(job):
    heads = list(_heads[job['dataset']])
    random.Random(job['seed']).shuffle(heads)
    heads = heads[:n_segments(job['concurrency'])]
    clock = Clock()
    mem = PagedKVCache(clock, BLOCK_SIZE, num_blocks=int(job['kv_gb'] * 1e9 / (KV_BYTES_PER_TOKEN * BLOCK_SIZE)),
                       kv_bytes_per_token=KV_BYTES_PER_TOKEN, c2g_bandwidth=C2G_BANDWIDTH,
                       cpu_miss_rate=job.get('cpu_miss_rate', 0.0), cpu_miss_seed=job['seed'])
    perf = PerfModel('single-gpu', MODEL, 'tp1')
    started = time.time()
    try:
        stats = run(clock, heads, GreedyScheduler(clock, max_batch_tokens=MAX_BATCH_TOKENS, max_num_seqs=MAX_NUM_SEQS),
                    perf, POLICIES[job['policy']](mem, perf), concurrency=job['concurrency'])
        error = None
    except Exception as exc:  # keep the sweep going; the line records the failure
        stats, error = {}, f'{type(exc).__name__}: {exc}'
    return {**job, 'n_segments': len(heads), 'num_blocks': mem.num_blocks, 'wall_s': time.time() - started,
            'error': error, **stats}


def jobs():
    out = []
    for dataset in DATASETS:
        for n in CONCURRENCY:
            for seed in SEEDS:
                for kv in KV_GB[dataset]:
                    for policy in POLICIES:
                        out.append(dict(dataset=dataset, policy=policy, kv_gb=kv, concurrency=n, seed=seed))
                out.append(dict(dataset=dataset, policy='fcfs', kv_gb=UNLIMITED_GB, concurrency=n, seed=seed))
    # heaviest first (high concurrency, key-based policies) so the tail of the sweep is short
    weight = lambda j: j['concurrency'] * (3 if j['policy'] in ('srpt', 'joint') else 1)
    return sorted(out, key=weight, reverse=True)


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
    parser.add_argument('--limit', type=int, help='run at most this many pending jobs (smoke tests)')
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys(args.out)
    pending = [j for j in jobs() if job_key(j) not in finished]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f'{len(finished)} runs already done, {len(pending)} pending, {args.workers} workers', flush=True)
    if not pending:
        return
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers, initializer=_init, initargs=(list(DATASETS),)) as pool, \
            args.out.open('a') as out:
        for i, row in enumerate(pool.imap_unordered(run_job, pending), 1):
            out.write(json.dumps(row, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x) + '\n')
            out.flush()
            status = row['error'] or f"mean turn {row.get('mean_turn_latency', float('nan')):.1f}s"
            print(f"[{i}/{len(pending)} {time.time() - t0:.0f}s] {row['dataset']} {row['policy']} "
                  f"kv={row['kv_gb']:g} N={row['concurrency']} seed={row['seed']} "
                  f"({row['wall_s']:.0f}s): {status}", flush=True)


if __name__ == '__main__':
    main()
