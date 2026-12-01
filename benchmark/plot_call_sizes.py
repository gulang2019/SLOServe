"""Per-call distributions of processing time, KV memory and size (memory x processing time), both datasets.

Processing time is the zero-load latency of benchmark.cluster_sweep (prefix loaded from the CPU tier, A100 perf model).
Each curve: the largest a of calls (x) account for b of the total (y); dotted = all calls equal.

    python -m benchmark.plot_call_sizes
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .cluster_sweep import MODEL, zero_load
from .main import _chain
from .mem_sweep import DATASETS, KV_BYTES_PER_TOKEN
from .perf_model import PerfModel
from .plot_mem_sweep import DATASET_LABEL, INK, INK2, SURFACE, style_axes
from .tracelab import load_tracelab
from scipy.stats import spearmanr

COLOR = {'codex': '#257de0', 'claude_v0': '#f47230'}


def calls(name, perf):
    """(processing s, memory GB, context tokens) per call, every call of every segment."""
    out = []
    for h in load_tracelab(**DATASETS[name])[0]:
        prev = 0
        for r in _chain(h):
            out.append((zero_load(r, prev, perf), (r.context_len + r.output_len) * KV_BYTES_PER_TOKEN / 1e9,
                        r.context_len))
            prev = r.context_len + r.output_len
    return np.array(out)


def context_vs_time(data, out):
    """Per call: context length vs zero-load processing time; density, binned median and P10..P90."""
    fig, axes = plt.subplots(1, len(data), figsize=(6.2 * len(data), 4.8), facecolor=SURFACE, sharex=True, sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', ['#f3f8fe', '#84b9f3', '#2370cd', '#0f4a96'])
    for ax, (d, a) in zip(axes, data.items()):
        ctx, t = a[:, 2], a[:, 0]
        hb = ax.hexbin(ctx, t, xscale='log', yscale='log', gridsize=60, bins='log', cmap=cmap, mincnt=1, linewidths=0)
        edges = np.logspace(np.log10(ctx.min()), np.log10(ctx.max()), 30)
        idx = np.digitize(ctx, edges)
        mid, q = [], []
        for k in range(1, len(edges)):
            sel = t[idx == k]
            if len(sel) >= 20:
                mid.append(np.sqrt(edges[k - 1] * edges[k]))
                q.append(np.quantile(sel, [0.1, 0.5, 0.9]))
        q = np.array(q)
        ax.plot(mid, q[:, 1], color=INK, linewidth=2, label='median per context bin')
        ax.plot(mid, q[:, 0], color=INK, linewidth=1, linestyle=(0, (4, 2)), label='P10 / P90')
        ax.plot(mid, q[:, 2], color=INK, linewidth=1, linestyle=(0, (4, 2)))
        rho = spearmanr(ctx, t).statistic
        ax.set_title(f'{DATASET_LABEL[d]}: N = {len(t):,} calls, Spearman rho = {rho:.2f}', loc='left', color=INK, fontsize=10)
        ax.set_xlabel('context length (tokens)')
        style_axes(ax)
        fig.colorbar(hb, ax=ax, label='calls per cell')
    axes[0].set_ylabel('processing time (s, zero load)')
    axes[0].legend(frameon=False, labelcolor=INK2, loc='upper left')
    fig.suptitle('Context length vs. processing time per call (zero load, A100 perf model)', x=0.01, ha='left',
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=140, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='benchmark/results/workloads/call_sizes.png')
    args = ap.parse_args()
    perf = PerfModel('single-gpu', MODEL, 'tp1')
    data = {d: calls(d, perf) for d in DATASET_LABEL}
    panels = [('processing time (s, zero load)', lambda a: a[:, 0]),
              ('KV memory (GB)', lambda a: a[:, 1]),
              ('size = memory x processing time (GB·s)', lambda a: a[:, 0] * a[:, 1])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)
    for ax, (label, f) in zip(axes, panels):
        for d, a in data.items():
            x = np.sort(f(a))[::-1]
            frac = np.arange(1, len(x) + 1) / len(x)
            ax.plot(frac, np.cumsum(x) / x.sum(), color=COLOR[d], linewidth=2,
                    label=f'{DATASET_LABEL[d]} (N = {len(x):,} calls)')
        ax.plot(frac, frac, color=INK2, linewidth=1, linestyle=(0, (1, 3)), label='all calls equal')
        ax.set_xscale('log')
        ax.set_xlim(1e-4, 1)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel('top fraction of calls, largest first')
        ax.set_title(label, loc='left', color=INK, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel('share of the total')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle('Top a of calls account for b of the total: processing time, memory, memory x time',
                 x=0.01, ha='left', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(args.out, dpi=140, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {args.out}')
    context_vs_time(data, Path(args.out).with_name('context_vs_time.png'))
    for d, a in data.items():
        for label, f in panels:
            x = np.sort(f(a))[::-1]
            top = np.cumsum(x) / x.sum()
            print(f'{d:10s} {label[:16]:16s} p50 {np.median(x):9.3g} p99 {np.quantile(x, .99):9.3g} '
                  f'| top 1% of calls = {top[len(x) // 100 - 1]:.0%} of total, top 10% = {top[len(x) // 10 - 1]:.0%}')


if __name__ == '__main__':
    main()
