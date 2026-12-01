"""Fit benchmark/perf_model.py coefficients to profile_steps.py measurements.

Model (seconds), the form PerfModel evaluates with h and split_mixed:
  passes*a + sum over requests of (g + b*new + (d if new == 1 else h)*past + e*new*past + f*new^2)
where a batch holding both prefill (new > 1) and decode (new == 1) requests runs
as two passes. Fitted by non-negative least squares on relative error, so short
and long steps count equally. 'extend' points (one prefill chunk plus decodes in
one SGLang forward) are held out to test the two-pass assumption.

    python benchmark/profiling/fit_perf.py results/<profile>.jsonl [--holdout 0.25]
"""

import argparse
import json
import random

import numpy as np
from scipy.optimize import nnls

NAMES = ('a', 'g', 'b', 'd', 'h', 'e', 'f')


def requests(row):
    """(new, past) for every request in the measured step."""
    if row['kind'] in ('decode', 'mixed'):
        contexts = row.get('contexts') or [row['context_max']] * row['batch']
        return [(1, c) for c in contexts]
    if row['kind'] == 'prefill':
        return [(row['n_new'], row['prefix'])]
    return [(row['n_new'], row['prefix'])] + [(1, row['context'])] * row['batch']


def features(row):
    reqs = requests(row)
    passes = 2.0 if len({n == 1 for n, _ in reqs}) == 2 else 1.0
    return np.array([passes, len(reqs), sum(n for n, _ in reqs),
                     sum(p for n, p in reqs if n == 1), sum(p for n, p in reqs if n > 1),
                     sum(n * p for n, p in reqs), sum(n * n for n, _ in reqs)])


def fit(rows):
    X = np.array([features(r) for r in rows])
    y = np.array([r['latency_s'] for r in rows])
    scale = X.max(axis=0)
    scale[scale == 0] = 1
    coef, _ = nnls((X / scale) / y[:, None], np.ones(len(y)))  # relative error
    return coef / scale


def predict(coef, row):
    return float(features(row) @ coef)


def report(coef, rows, title):
    errs = [(predict(coef, r) / r['latency_s'] - 1, r) for r in rows]
    a = np.array([abs(e) for e, _ in errs])
    print(f'{title}: n={len(rows)} mean |err| {a.mean():.1%}, p90 {np.quantile(a, .9):.1%}, max {a.max():.1%}')
    by_kind = {}
    for e, r in errs:
        by_kind.setdefault(r['kind'], []).append(abs(e))
    print('  by kind: ' + ', '.join(f'{k} {np.mean(v):.1%} (max {max(v):.1%})' for k, v in by_kind.items()))
    return errs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+')
    parser.add_argument('--holdout', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--show', action='store_true', help='print every point')
    args = parser.parse_args()
    rows = [json.loads(l) for p in args.results for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get('error') and r.get('latency_s')]
    extend = [r for r in rows if r['kind'] == 'extend']
    rows = [r for r in rows if r['kind'] != 'extend']
    meta = rows[0]
    print(f"{meta['gpu']} | {meta['model'].split('/')[-3] if '/snapshots/' in meta['model'] else meta['model']} | "
          f"kv {meta['kv_cache_dtype']} | {meta['attention_backend']} | sglang {meta['sglang']} | {len(rows)} points")
    random.Random(args.seed).shuffle(rows)
    k = int(len(rows) * args.holdout)
    test, train = rows[:k], rows[k:]
    coef = fit(train)
    print('coefficients (s): ' + ', '.join(f'{n}={c:.4g}' for n, c in zip(NAMES, coef)))
    report(coef, train, 'train')
    if test:
        report(coef, test, 'held out')
    full = fit(rows)
    print('refit on all points: ' + json.dumps({n: float(f'{c:.6g}') for n, c in zip(NAMES, full)}))
    errs = report(full, rows, 'all')
    if extend:
        report(full, extend, 'extend (held out: one SGLang forward vs two-pass model)')
        errs += [(predict(full, r) / r['latency_s'] - 1, r) for r in extend]
    if args.show:
        for e, r in sorted(errs, key=lambda x: (x[1]['kind'], x[1].get('batch', 1), x[1].get('context_max') or x[1].get('prefix', 0))):
            print(f"  {r['kind']:8} B={r.get('batch', 1):<3} ctx={r.get('context_max', r.get('prefix'))!s:>8} "
                  f"n={r.get('n_new', 1)!s:>5} measured {r['latency_s']*1e3:9.2f} ms  model {predict(full, r)*1e3:9.2f} ms  {e:+.1%}")


if __name__ == '__main__':
    main()
