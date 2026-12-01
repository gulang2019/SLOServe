"""Static turn-to-server assignment: how many of K sampled turns fit on N servers.

Each turn (calls of one chain up to a 'human' gap) holds its peak KV,
max(context + output) over its calls. All K turns are present at once and a
turn is served if it is placed on a server whose KV pool still has room.

* first fit / best fit: online, in sample order (best fit = fullest server that fits);
* optimal: the maximum number of turns placeable (multiple knapsack, unit values).
  The best m turns are the m smallest (swap any chosen turn for a smaller unchosen
  one), so the optimum is the largest m whose m smallest turns bin-pack into N
  servers: FFD proves feasibility, else an exact ILP (HiGHS) decides it. An ILP
  that times out leaves the optimum bracketed: optimal <= true <= optimal_ub.

    python -m benchmark.turn_packing                       # A100 KV pool, N = 1..40
    python -m benchmark.turn_packing --kv-gb 10 20 40 61.8 120 --n-max 1 \\
        --out benchmark/results/turn_packing/kv_sweep.jsonl  # per-GPU KV memory sweep
"""

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .mem_sweep import A100_KV_GB, DATASETS, KV_BYTES_PER_TOKEN
from .tracelab import load_tracelab


def turn_sizes(heads):
    sizes = []
    for req in heads:
        peak = 0
        while req is not None:
            peak = max(peak, req.context_len + req.output_len)
            nxt = req.next_req[1] if req.next_req else None
            if nxt is None or req.next_gap_kind == 'human':
                sizes.append(peak)
                peak = 0
            req = nxt
    return sizes


def first_fit(sizes, n, cap):
    free, served = [cap] * n, 0
    for s in sizes:
        b = next((b for b in range(n) if free[b] >= s), None)
        if b is not None:
            free[b] -= s
            served += 1
    return served


def best_fit(sizes, n, cap):
    free, served = [cap] * n, 0
    for s in sizes:
        fits = [b for b in range(n) if free[b] >= s]
        if fits:
            free[min(fits, key=free.__getitem__)] -= s
            served += 1
    return served


def packs(sizes, n, cap, time_limit=30.0):
    """Do all `sizes` bin-pack into n bins of capacity cap? True, False, or None (ILP timed out)."""
    s = sorted(sizes, reverse=True)
    if first_fit(s, n, cap) == len(s):  # FFD
        return True
    m = len(s)
    nb = min(n, m)
    idx = lambda i, b: i * nb + b
    A, lo, hi = [], [], []
    for i in range(m):  # each item in exactly one bin
        row = np.zeros(m * nb)
        row[[idx(i, b) for b in range(nb)]] = 1
        A.append(row); lo.append(1); hi.append(1)
    for b in range(nb):  # capacity
        row = np.zeros(m * nb)
        row[[idx(i, b) for i in range(m)]] = s
        A.append(row); lo.append(0); hi.append(cap)
    ub = np.ones(m * nb)
    for i in range(m):  # symmetry breaking: item i (descending size) only in bins 0..i
        ub[[idx(i, b) for b in range(i + 1, nb)]] = 0
    res = milp(np.zeros(m * nb), constraints=LinearConstraint(np.array(A), lo, hi),
               integrality=np.ones(m * nb), bounds=Bounds(0, ub),
               options={'time_limit': time_limit})
    if res.status == 0:
        return True
    if res.status == 2:  # proven infeasible
        return False
    return None


def optimal(sizes, n, cap):
    """(lower, upper) on the optimum; equal unless an ILP timed out."""
    s = sorted(sizes)
    upper = m = int(np.searchsorted(np.cumsum(s), n * cap, side='right'))  # volume bound
    while m > 0:
        ok = packs(s[:m], n, cap)
        if ok:
            return m, upper
        if ok is False:
            upper = m - 1
        m -= 1
    return 0, upper


POLICIES = {'first_fit': first_fit, 'best_fit': best_fit}


def sweep(job):
    """All (seed, N) rows for one dataset and one per-GPU KV size."""
    name, kv_gb, k, seeds, n_max = job
    cap = round(kv_gb * 1e9 / KV_BYTES_PER_TOKEN)
    sizes = _sizes[name]
    rows = []
    for seed in range(seeds):
        sample = random.Random(seed).sample(sizes, k)
        fit = sum(s <= cap for s in sample)  # turns that fit on an empty GPU at all
        n = 0
        while True:
            n += 1
            row = dict(dataset=name, seed=seed, k=k, n=n, kv_gb=kv_gb, cap=cap, fit=fit)
            for p, f in POLICIES.items():
                row[p] = f(sample, n, cap)
            row['optimal'], row['optimal_ub'] = optimal(sample, n, cap)
            assert row['optimal'] >= max(row['first_fit'], row['best_fit']), row
            rows.append(row)
            if n >= n_max and min(row[p] for p in ('first_fit', 'best_fit', 'optimal')) == fit:
                break
    print(f'{name} {kv_gb:g} GB done (N up to {max(r["n"] for r in rows)})', flush=True)
    return rows


_sizes = {}


def _init():
    for name, kw in DATASETS.items():
        _sizes[name] = turn_sizes(load_tracelab(**kw)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='benchmark/results/turn_packing/results.jsonl')
    ap.add_argument('--k', type=int, default=200)
    ap.add_argument('--n-max', type=int, default=40, help='sweep N to at least this, then until all turns that fit are served')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--kv-gb', type=float, nargs='+', default=[A100_KV_GB], help='KV memory per GPU')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(name, kv, args.k, args.seeds, args.n_max) for kv in args.kv_gb for name in DATASETS]
    with mp.Pool(min(args.workers, len(jobs)), initializer=_init) as pool:
        rows = [r for rows in pool.map(sweep, jobs) for r in rows]
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(f'wrote {len(rows)} rows to {out}')


if __name__ == '__main__':
    main()
