"""Plots for the dispatcher sweep (benchmark.cluster_sweep): metrics vs. arrival rate, one figure per dataset.

    python -m benchmark.plot_cluster_sweep benchmark/results/cluster/sweep.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .plot_mem_sweep import DATASET_LABEL, INK, INK2, SURFACE, style_axes

STYLE = {  # categorical slots 1-6 in fixed order; line style separates FCFS from SMF ordering
    'rr': dict(color='#257de0', linestyle='-', marker='o', label='Round robin'),
    'session': dict(color='#f47230', linestyle='-', marker='s', label='Session-sticky'),
    'ff_fcfs': dict(color='#00b894', linestyle='-', marker='^', label='Pull, first fit, FCFS'),
    'bf_fcfs': dict(color='#f2a600', linestyle='-', marker='D', label='Pull, best fit, FCFS'),
    'ff_smf': dict(color='#ee7fac', linestyle=(0, (4, 2)), marker='v', label='Pull, first fit, SMF'),
    'bf_smf': dict(color='#008a17', linestyle=(0, (4, 2)), marker='P', label='Pull, best fit, SMF'),
}
WF = (0, (6, 2, 1, 2))  # dash-dot marks worst fit
STYLE_WF = {  # worst fit x sorting policy, against three baselines
    'rr': STYLE['rr'], 'session': STYLE['session'], 'ff_fcfs': STYLE['ff_fcfs'],
    'wf_fcfs': dict(color='#f2a600', linestyle=WF, marker='D', label='Pull, worst fit, FCFS'),
    'wf_smf': dict(color='#ee7fac', linestyle=WF, marker='v', label='Pull, worst fit, SMF'),
    'wf_sjf': dict(color='#6a4ce2', linestyle=WF, marker='X', label='Pull, worst fit, SJF'),
    'wf_joint': dict(color='#ec4647', linestyle=WF, marker='P', label='Pull, worst fit, joint'),
}
SWF = (0, (1, 1.5))  # dotted marks sticky worst fit; hue still marks the sorting policy
STYLE_SWF = {p: st for p, st in STYLE_WF.items() if p != 'ff_fcfs'} | {
    f'swf_{k}': {**STYLE_WF[f'wf_{k}'], 'linestyle': SWF, 'label': f'Pull, sticky worst fit, {n}'}
    for k, n in (('fcfs', 'FCFS'), ('smf', 'SMF'), ('sjf', 'SJF'), ('joint', 'joint'))}
ROWS = [  # (metric, y label, log scale)
    ('mean_turn_latency', 'turn latency, mean (s)', True),
    ('p50_turn_latency', 'turn latency, P50 (s)', True),
    ('p90_turn_latency', 'turn latency, P90 (s)', True),
    ('p99_turn_latency', 'turn latency, P99 (s)', True),
    ('mean_call_latency', 'call latency, mean (s)', True),
    ('p50_call_latency', 'call latency, P50 (s)', True),
    ('p90_call_latency', 'call latency, P90 (s)', True),
    ('p99_call_latency', 'call latency, P99 (s)', True),
    ('seg_ratio', 'segments completed / offered', False),
]

SLOWDOWN_ROWS = [(f'{q}_{k}_slowdown', f'{k} slowdown, {q.upper() if q != "mean" else q}', True)
                 for k in ('turn', 'call') for q in ('mean', 'p50', 'p90', 'p99')]


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    bad = [r for r in rows if r.get('error')]
    if bad:
        print(f'{len(bad)} failed runs skipped, e.g. {bad[0]["error"]}')
    rows = [r for r in rows if not r.get('error')]
    for r in rows:
        r['seg_ratio'] = r['completed_seg_per_h'] / r['offered_seg_per_h']
    return rows


def figure(rows, dataset, out, metrics=ROWS, styles=STYLE):
    kvs = sorted({r['kv_gb'] for r in rows if r['dataset'] == dataset})
    fig, axes = plt.subplots(len(metrics), len(kvs), figsize=(3.2 * len(kvs), 2.3 * len(metrics) + 0.8), facecolor=SURFACE,
                             squeeze=False, sharex=True, sharey='row')
    for j, kv in enumerate(kvs):
        for i, (metric, label, log) in enumerate(metrics):
            ax = axes[i][j]
            for p, st in styles.items():
                groups = defaultdict(list)
                for r in rows:
                    if r['dataset'] == dataset and r['kv_gb'] == kv and r['dispatcher'] == p and r.get(metric) is not None:
                        groups[r['rate']].append(r[metric])
                if not groups:
                    continue
                xs = sorted(groups)
                v = [groups[x] for x in xs]
                ax.fill_between(xs, [min(g) for g in v], [max(g) for g in v], color=st['color'], alpha=0.12, linewidth=0)
                ax.plot(xs, [np.mean(g) for g in v], linewidth=1.8, markersize=4.5, markeredgecolor=SURFACE,
                        markeredgewidth=0.8, label=st['label'], **{k: st[k] for k in ('color', 'linestyle', 'marker')})
            if log:
                ax.set_yscale('log')
            if metric == 'seg_ratio':
                ax.axhline(1.0, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
            if i == 0:
                ax.set_title(f'{kv:.3g} GB KV / GPU', loc='left', color=INK, fontsize=10)
            if i == len(metrics) - 1:
                ax.set_xlabel('arrival rate (segments / h / GPU)')
            if j == 0:
                ax.set_ylabel(label)
            style_axes(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=min(len(styles), 7), frameon=False, labelcolor=INK2,
               bbox_to_anchor=(0.5, 1.0 - 0.45 / fig.get_figheight()))  # header sizes in inches
    n = rows[0]['n_servers']
    fig.suptitle(f'{DATASET_LABEL[dataset]}: dispatchers on {n} servers (FCFS local policy; mean, band = min..max of seeds)',
                 x=0.01, y=1.0 - 0.1 / fig.get_figheight(), ha='left', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / fig.get_figheight()))
    fig.savefig(out, dpi=140, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


SHORT = {'rr': 'RR', 'session': 'Session', 'ff_fcfs': 'FF-FCFS', 'bf_fcfs': 'BF-FCFS',
         'ff_smf': 'FF-SMF', 'bf_smf': 'BF-SMF', 'wf_fcfs': 'WF-FCFS', 'wf_smf': 'WF-SMF',
         'wf_sjf': 'WF-SJF', 'wf_joint': 'WF-joint', 'swf_fcfs': 'SWF-FCFS', 'swf_smf': 'SWF-SMF',
         'swf_sjf': 'SWF-SJF', 'swf_joint': 'SWF-joint'}


def relative_heatmap(rows, dataset, out, styles=STYLE):
    """Per metric: each dispatcher's seed-mean relative to the best dispatcher of that setup (1 = best)."""
    means = defaultdict(list)
    for r in rows:
        if r['dataset'] == dataset:
            means[(r['kv_gb'], r['rate'], r['dispatcher'])].append(r)
    setups = sorted({(kv, rate) for kv, rate, _ in means}, key=lambda s: (-s[0], s[1]))
    setups = [s for s in setups if all((*s, p) in means for p in styles)]  # every dispatcher has data
    if not setups:
        return
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('worse', ['#f3f8fe', '#84b9f3', '#2370cd', '#0f4a96'])
    norm = matplotlib.colors.LogNorm(1, 4)
    ncol = 3
    nrow = -(-len(ROWS) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 0.27 * len(setups) * nrow + 1.4 * nrow),
                             facecolor=SURFACE, squeeze=False)
    for k, (metric, label, _) in enumerate(ROWS):
        ax = axes[k // ncol][k % ncol]
        val = np.array([[np.mean([r[metric] for r in means[(*s, p)]]) for p in styles] for s in setups])
        rel = val.max(1, keepdims=True) / val if metric == 'seg_ratio' else val / val.min(1, keepdims=True)
        ax.imshow(rel, cmap=cmap, norm=norm, aspect='auto')
        for i in range(len(setups)):
            for j in range(len(styles)):
                ax.text(j, i, f'{rel[i, j]:.2f}' if rel[i, j] < 9.95 else f'{rel[i, j]:.0f}', ha='center',
                        va='center', fontsize=7, color=SURFACE if rel[i, j] > 1.8 else INK)
        ax.set_xticks(range(len(styles)), [SHORT[p] for p in styles], rotation=40, ha='right', fontsize=8)
        ax.set_yticks(range(len(setups)), [f'{kv:.3g} GB, rate {rate:g}' for kv, rate in setups] if k % ncol == 0
                      else [], fontsize=7.5)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for i in range(1, len(setups)):  # rule between KV sizes
            if setups[i][0] != setups[i - 1][0]:
                ax.axhline(i - 0.5, color=SURFACE, linewidth=2.5)
        ax.set_title(label.replace(' (s)', '') + (' (best / value)' if metric == 'seg_ratio' else ''),
                     loc='left', color=INK, fontsize=9.5)
    for k in range(len(ROWS), nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    fig.suptitle(f'{DATASET_LABEL[dataset]}: each dispatcher relative to the best in its setup '
                 f'(1.00 = best, darker = worse; seed means)', x=0.01, ha='left', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=140, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    args = ap.parse_args()
    rows = load(args.results)
    for d in DATASET_LABEL:
        if any(r['dataset'] == d for r in rows):
            figure(rows, d, Path(args.results).with_name(f'dispatchers_{d}.png'))
            figure(rows, d, Path(args.results).with_name(f'mean_latency_{d}.png'),
                   [m for m in ROWS if m[0] in ('mean_turn_latency', 'mean_call_latency')])
            relative_heatmap(rows, d, Path(args.results).with_name(f'relative_{d}.png'))
            if any(r.get('mean_call_slowdown') is not None for r in rows if r['dataset'] == d):
                figure(rows, d, Path(args.results).with_name(f'slowdown_{d}.png'), SLOWDOWN_ROWS,
                       STYLE_SWF if any(r['dispatcher'].startswith('swf_') for r in rows) else STYLE_WF)
            if any(r['dispatcher'].startswith('wf_') for r in rows):
                figure(rows, d, Path(args.results).with_name(f'worst_fit_{d}.png'), styles=STYLE_WF)
                relative_heatmap(rows, d, Path(args.results).with_name(f'relative_worst_fit_{d}.png'),
                                 {p: STYLE_WF[p] for p in STYLE_WF if p.startswith('wf_')})
            if any(r['dispatcher'].startswith('swf_') for r in rows):
                figure(rows, d, Path(args.results).with_name(f'sticky_worst_fit_{d}.png'), styles=STYLE_SWF)
                relative_heatmap(rows, d, Path(args.results).with_name(f'relative_sticky_worst_fit_{d}.png'),
                                 STYLE_SWF)


if __name__ == '__main__':
    main()
