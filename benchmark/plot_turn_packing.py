"""Turns served vs. number of servers for each assignment policy (benchmark.turn_packing).

    python -m benchmark.plot_turn_packing benchmark/results/turn_packing/results.jsonl
    python -m benchmark.plot_turn_packing benchmark/results/turn_packing/kv_sweep.jsonl  # per-GPU KV sweep
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from .plot_mem_sweep import DATASET_LABEL, INK, INK2, SURFACE, style_axes

STYLE = {  # categorical slots 1-3 in fixed order, line style as secondary encoding
    'first_fit': dict(color='#2a78d6', linestyle='-', marker='o', label='First fit'),
    'best_fit': dict(color='#eb6834', linestyle=(0, (5, 2)), marker='s', label='Best fit'),
    'optimal': dict(color='#1baf7a', linestyle=(0, (1, 1.5)), marker='^', label='Optimal (multiple knapsack)'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
    out = Path(args.out) if args.out else Path(args.results).with_name('served_vs_n.png')
    datasets = [d for d in DATASET_LABEL if any(r['dataset'] == d for r in rows)]
    k = rows[0]['k']
    if len({r.get('kv_gb') for r in rows}) > 1:
        kv_grid(rows, datasets, k, Path(args.results).with_name('kv_sweep_grid.png'))
        kv_total(rows, datasets, k, Path(args.results).with_name('kv_sweep_total.png'))
        return

    fig, axes = plt.subplots(2, len(datasets), figsize=(5.2 * len(datasets), 6.4), facecolor=SURFACE,
                             squeeze=False, sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for c, d in enumerate(datasets):
        by_n = defaultdict(list)
        for r in rows:
            if r['dataset'] == d:
                by_n[r['n']].append(r)
        ns = sorted(by_n)
        top, bot = axes[0][c], axes[1][c]
        for p, st in STYLE.items():
            vals = np.array([[r[p] for r in by_n[n]] for n in ns])
            kw = dict(linewidth=2, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1,
                      **{x: st[x] for x in ('color', 'linestyle', 'marker')})
            top.fill_between(ns, vals.min(1), vals.max(1), color=st['color'], alpha=0.12, linewidth=0)
            top.plot(ns, vals.mean(1), label=st['label'], **kw)
            if p != 'optimal':
                lost = np.array([[r['optimal'] - r[p] for r in by_n[n]] for n in ns])
                bot.plot(ns, lost.mean(1), **kw)
        undecided = sum(r['optimal_ub'] > r['optimal'] for n in ns for r in by_n[n])
        top.axhline(k, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
        top.annotate(f'K = {k}', (ns[0], k), xytext=(2, -11), textcoords='offset points', color=INK2, fontsize=8.5)
        top.set_title(DATASET_LABEL[d], loc='left', color=INK, fontsize=10)
        top.set_ylim(0, k * 1.05)
        bot.set_ylim(bottom=0)
        bot.set_xlabel('servers N (A100 KV pool each)')
        if c == 0:
            top.set_ylabel('turns served (mean, band = min..max of seeds)')
            bot.set_ylabel('turns lost vs. optimal')
        if undecided:
            top.text(0.98, 0.04, f'{undecided} runs: optimal within +1 (ILP timeout)', transform=top.transAxes,
                     ha='right', color=INK2, fontsize=8)
        for ax in (top, bot):
            style_axes(ax)
    axes[0][0].legend(loc='lower right', frameon=False, labelcolor=INK2,
                      bbox_to_anchor=(1, 0.1))
    fig.suptitle(f'Static assignment of {k} sampled turns (peak KV) to N servers', x=0.01, ha='left',
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')
    vs_optimal(rows, datasets, k, out.with_name('served_vs_optimal.png'))


def vs_optimal(rows, datasets, k, out):
    """Turns served by each heuristic and by the optimum, vs. N."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.8), facecolor=SURFACE,
                             squeeze=False, sharey=True)
    for c, d in enumerate(datasets):
        ax = axes[0][c]
        by_n = defaultdict(list)
        for r in rows:
            if r['dataset'] == d:
                by_n[r['n']].append(r)
        ns = sorted(by_n)
        ax.axhline(k, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
        ax.annotate(f'K = {k}', (ns[0], k), xytext=(2, -11), textcoords='offset points', color=INK2, fontsize=8.5)
        for p in ('first_fit', 'best_fit', 'optimal'):
            st = STYLE[p]
            v = np.array([[r[p] for r in by_n[n]] for n in ns])
            ax.fill_between(ns, v.min(1), v.max(1), color=st['color'], alpha=0.12, linewidth=0)
            ax.plot(ns, v.mean(1), linewidth=2, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1,
                    label=st['label'], **{x: st[x] for x in ('color', 'linestyle', 'marker')})
        ax.set_ylim(0, k * 1.05)
        ax.set_title(DATASET_LABEL[d], loc='left', color=INK, fontsize=10)
        ax.set_xlabel('servers N (A100 KV pool each)')
        if c == 0:
            ax.set_ylabel('turns served')
        style_axes(ax)
    axes[0][0].legend(loc='lower right', frameon=False, labelcolor=INK2)
    fig.suptitle(f'Heuristic vs. optimal, K = {k} (mean, band = min..max of seeds)', x=0.01, ha='left',
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def _mean_by_n(rows, key):
    by_n = defaultdict(list)
    for r in rows:
        by_n[r['n']].append(r[key])
    ns = sorted(by_n)
    v = [by_n[n] for n in ns]
    return np.array(ns), np.array([np.mean(x) for x in v]), np.array([min(x) for x in v]), np.array([max(x) for x in v])


def kv_grid(rows, datasets, k, out):
    """Turns served vs. N, one panel per (dataset, per-GPU KV size)."""
    kvs = sorted({r['kv_gb'] for r in rows})
    fig, axes = plt.subplots(len(datasets), len(kvs), figsize=(3.3 * len(kvs), 3.0 * len(datasets)),
                             facecolor=SURFACE, squeeze=False, sharey=True)
    for i, d in enumerate(datasets):
        for j, kv in enumerate(kvs):
            ax = axes[i][j]
            rs = [r for r in rows if r['dataset'] == d and r['kv_gb'] == kv]
            for p, st in STYLE.items():
                ns, m, lo, hi = _mean_by_n(rs, p)
                ax.fill_between(ns, lo, hi, color=st['color'], alpha=0.12, linewidth=0)
                ax.plot(ns, m, linewidth=1.8, label=st['label'], **{x: st[x] for x in ('color', 'linestyle')})
            fit = np.mean([r['fit'] for r in rs if r['n'] == 1])
            ax.axhline(k, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
            if fit < k:
                ax.axhline(fit, color=INK2, linewidth=1, linestyle=(0, (4, 2)))
                ax.annotate(f'{fit:.0f} fit one GPU', (ns[-1], fit), xytext=(-2, -11), textcoords='offset points',
                            ha='right', color=INK2, fontsize=8)
            ax.set_ylim(0, k * 1.05)
            ax.set_xlim(0, ns[-1])
            ax.set_title(f'{DATASET_LABEL[d]}, {kv:.3g} GB KV/GPU', loc='left', color=INK, fontsize=9.5)
            if i == len(datasets) - 1:
                ax.set_xlabel('servers N')
            if j == 0:
                ax.set_ylabel('turns served')
            style_axes(ax)
    axes[0][0].legend(loc='lower right', frameon=False, labelcolor=INK2, fontsize=8)
    fig.suptitle(f'Turns served (of K = {k}) vs. N for each per-GPU KV memory (mean, band = min..max of seeds)',
                 x=0.01, ha='left', color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def kv_total(rows, datasets, k, out):
    """Same runs against total KV memory N x per-GPU size: does splitting memory across GPUs cost turns?"""
    kvs = sorted({r['kv_gb'] for r in rows})
    ramp = plt.get_cmap('Blues')(np.linspace(0.35, 0.95, len(kvs)))  # sequential: small -> large GPU
    pols = ('first_fit', 'optimal')
    fig, axes = plt.subplots(len(datasets), len(pols), figsize=(5.0 * len(pols), 3.3 * len(datasets)),
                             facecolor=SURFACE, squeeze=False, sharey=True, sharex=True)
    for i, d in enumerate(datasets):
        for j, p in enumerate(pols):
            ax = axes[i][j]
            for kv, col in zip(kvs, ramp):
                ns, m, _, _ = _mean_by_n([r for r in rows if r['dataset'] == d and r['kv_gb'] == kv], p)
                ax.plot(ns * kv, m, color=col, linewidth=1.8, label=f'{kv:.3g} GB/GPU')
            ax.axhline(k, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
            ax.set_xlim(0, 2000)
            ax.set_ylim(0, k * 1.05)
            ax.set_title(f'{DATASET_LABEL[d]}: {STYLE[p]["label"]}', loc='left', color=INK, fontsize=10)
            if i == len(datasets) - 1:
                ax.set_xlabel('total KV memory N x per-GPU (GB)')
            if j == 0:
                ax.set_ylabel('turns served')
            style_axes(ax)
    axes[0][0].legend(loc='lower right', frameon=False, labelcolor=INK2, fontsize=8)
    fig.suptitle(f'Turns served (of K = {k}) vs. total KV memory, by per-GPU size', x=0.01, ha='left',
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
