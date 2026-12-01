"""Plots for the memory-policy sweep (benchmark.mem_sweep).

    python -m benchmark.plot_mem_sweep benchmark/results/mem_sweep/stage1.jsonl \
        --reference benchmark/results/mem_sweep/measured_reference.json --out-dir benchmark/results/mem_sweep
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .main import CTX_EDGES, PROC_EDGES

SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
POLICY_STYLE = {  # categorical slots 1-4 in fixed order, plus line style as secondary encoding
    'fcfs': dict(color='#2a78d6', linestyle='-', marker='o', label='FCFS'),
    'srpt': dict(color='#eb6834', linestyle=(0, (5, 2)), marker='s', label='SRPT'),
    'lmf': dict(color='#1baf7a', linestyle=(0, (1, 1.5)), marker='^', label='LMF'),
    'joint': dict(color='#eda100', linestyle=(0, (6, 2, 1, 2)), marker='D', label='Joint'),
}
DATASET_LABEL = {'codex': 'Codex', 'claude_v0': 'Claude v0'}
UNLIMITED_GB = 2000.0
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_red', ['#184f95', '#6da7ec', '#f0efec', '#f19a99', '#b8282a'])  # better (blue) <- 0 -> worse (red)

plt.rcParams.update({'font.size': 9.5, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': AXIS})


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    bad = [r for r in rows if r.get('error')]
    if bad:
        print(f'{len(bad)} failed runs skipped, e.g. {bad[0]["error"]}')
    return [r for r in rows if not r.get('error')]


def aggregate(rows, metric):
    """{(dataset, policy, kv, N): (mean over seeds, min, max, n_seeds)}"""
    groups = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            groups[(r['dataset'], r['policy'], float(r['kv_gb']), r['concurrency'])].append(r[metric])
    return {k: (float(np.mean(v)), min(v), max(v), len(v)) for k, v in groups.items()}


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def latency_vs_n(rows, refs, metric, out):
    agg = aggregate(rows, metric)
    datasets = [d for d in DATASET_LABEL if any(k[0] == d for k in agg)]
    kvs = {d: sorted({k[2] for k in agg if k[0] == d and k[2] != UNLIMITED_GB}) for d in datasets}
    ncol = max(len(v) for v in kvs.values())
    fig, axes = plt.subplots(len(datasets), ncol, figsize=(3.6 * ncol, 3.2 * len(datasets)),
                             facecolor=SURFACE, squeeze=False, sharey='row')
    for i, d in enumerate(datasets):
        for j in range(ncol):
            ax = axes[i][j]
            style_axes(ax)
            if j >= len(kvs[d]):
                ax.axis('off'); continue
            kv = kvs[d][j]
            for policy, st in POLICY_STYLE.items():
                pts = sorted((k[3], v) for k, v in agg.items() if k[:3] == (d, policy, kv))
                if not pts:
                    continue
                n = [p for p, _ in pts]; m = [v[0] for _, v in pts]
                ax.fill_between(n, [v[1] for _, v in pts], [v[2] for _, v in pts], color=st['color'], alpha=0.12, linewidth=0)
                ax.plot(n, m, linewidth=2, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                        **{k: st[k] for k in ('color', 'linestyle', 'marker')}, label=st['label'])
            unl = sorted((k[3], v[0]) for k, v in agg.items() if k[:3] == (d, 'fcfs', UNLIMITED_GB))
            if unl:
                ax.plot([p for p, _ in unl], [v for _, v in unl], color=INK2, linewidth=2.2, zorder=5,
                        linestyle=(0, (2, 1.5)), label='unlimited KV (FCFS)')  # on top: it often coincides with SRPT/Joint
            if refs and d in refs and metric in refs[d]:
                ax.axhline(refs[d][metric], color=INK2, linewidth=1, linestyle=(0, (1, 3)), label='measured service')
            ax.set_xscale('log', base=2)
            ax.set_yscale('log')
            ax.set_xlabel('concurrent agents N')
            if j == 0:
                ax.set_ylabel(f'{metric.replace("_", " ")} [s]')
            ax.set_title(f'{DATASET_LABEL[d]}, KV {kv:g} GB', loc='left', color=INK, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f'{metric.replace("_", " ")} vs concurrency (mean of 3 seeds; band = min-max)', x=0.01, y=0.995,
                 ha='left', color=INK, fontsize=12)
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.01, 0.965), ncol=len(labels),
               frameon=False, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def _hist(rows, d, policy, kv_gb, n, field):
    """Histogram summed over seeds, under/overflow folded into the end bins."""
    hs = [r[field] for r in rows if r['dataset'] == d and r['policy'] == policy and float(r['kv_gb']) == kv_gb
          and r['concurrency'] == n and r.get(field)]
    if not hs:
        return None, 0
    h = np.sum(hs, axis=0).astype(float)
    h[1] += h[0]; h[-2] += h[-1]
    return h[1:-1], len(hs)


def preempted_distribution(ax, rows, d, kv_gb, n, kind):
    """Share of preemptions per bin for each policy, against the share of all calls (gray)."""
    edges, xlabel = {'ctx': (np.array(CTX_EDGES), 'KV tokens held at preemption / call context'),
                     'proc': (np.array(PROC_EDGES), 'call processing time alone on the GPU [s]')}[kind]
    calls, _ = _hist(rows, d, 'fcfs', kv_gb, n, f'call_{kind}_hist')
    used = []  # bins with data, to trim the x range
    if calls is not None and calls.sum():
        ax.stairs(calls / calls.sum(), edges, fill=True, color=GRID, label='all calls')
        used += list(np.nonzero(calls)[0])
    for policy, st in POLICY_STYLE.items():
        h, seeds = _hist(rows, d, policy, kv_gb, n, f'preempt_{kind}_hist')
        if h is None or h.sum() < 20:  # FCFS preempts a handful of times; a share of ~20 events is noise
            continue
        ax.stairs(h / h.sum(), edges, color=st['color'], linestyle=st['linestyle'], linewidth=2,
                  label=f"{st['label']} ({h.sum() / seeds:,.0f} per run)")
        used += list(np.nonzero(h)[0])
    ax.set_xscale('log')
    if used:
        ax.set_xlim(edges[max(0, min(used) - 1)], edges[min(len(edges) - 1, max(used) + 2)])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel(xlabel)
    ax.set_ylabel('share of preemptions (calls: gray)')
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc='upper left')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)


def turn_figure(rows, refs, kv_gb, out, dist_n=24):
    """Human-visible turn latency and KV utilization vs N at one KV size, one row per dataset;
    the last two columns show which calls get preempted at N = dist_n."""
    metrics = [('mean_turn_latency', 'mean turn latency [s]'), ('p50_turn_latency', 'P50 turn latency [s]'),
               ('p90_turn_latency', 'P90 turn latency [s]'),
               ('p99_turn_latency', 'P99 turn latency [s]'), ('turn_throughput_per_h', 'turn throughput [turns/h]'),
               ('mean_held_kv_fraction', 'KV held (time-weighted)')]
    agg = {m: aggregate(rows, m) for m, _ in metrics}
    datasets = [d for d in DATASET_LABEL if any(k[0] == d and k[2] == kv_gb for k in agg[metrics[0][0]])]
    fig, axes = plt.subplots(len(datasets), len(metrics) + 2, figsize=(4.2 * (len(metrics) + 2), 3.4 * len(datasets)),
                             facecolor=SURFACE, squeeze=False)
    for i, d in enumerate(datasets):
        for j, (m, label) in enumerate(metrics):
            ax = axes[i][j]
            style_axes(ax)
            for policy, st in POLICY_STYLE.items():
                pts = sorted((k[3], v) for k, v in agg[m].items() if k[:3] == (d, policy, kv_gb))
                if not pts:
                    continue
                n = [p for p, _ in pts]
                ax.fill_between(n, [v[1] for _, v in pts], [v[2] for _, v in pts], color=st['color'], alpha=0.12,
                                linewidth=0)
                ax.plot(n, [v[0] for _, v in pts], linewidth=2, markersize=7, markeredgecolor=SURFACE,
                        markeredgewidth=1.5, **{k: st[k] for k in ('color', 'linestyle', 'marker')}, label=st['label'])
            unl = sorted((k[3], v[0]) for k, v in agg[m].items() if k[:3] == (d, 'fcfs', UNLIMITED_GB))
            if unl and m != 'mean_held_kv_fraction':
                ax.plot([p for p, _ in unl], [v for _, v in unl], color=INK2, linewidth=2.2, zorder=5,
                        linestyle=(0, (2, 1.5)), label='unlimited KV (FCFS)')
            ref = (refs or {}).get(d, {}).get(m)
            if ref is not None:
                ax.axhline(ref, color=INK2, linewidth=1.2, linestyle=(0, (1, 2.5)), label='measured (TraceLab)')
                ax.annotate(f'measured {ref:,.0f} s', (1, ref), xycoords=('axes fraction', 'data'), xytext=(-4, 4),
                            textcoords='offset points', ha='right', va='bottom', fontsize=8, color=INK2)
            ax.set_xscale('log', base=2)
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            if m == 'mean_held_kv_fraction':
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            elif m == 'turn_throughput_per_h':
                ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
            else:
                ax.set_yscale('log')
            ax.set_xlabel('concurrent agents N')
            ax.set_ylabel(label)
            ax.set_title(f'{DATASET_LABEL[d]}: {label.split(" [")[0]}', loc='left', color=INK, fontsize=10)
        for j, (kind, what) in enumerate((('ctx', 'context length'), ('proc', 'processing time'))):
            ax = axes[i][len(metrics) + j]
            style_axes(ax)
            preempted_distribution(ax, rows, d, kv_gb, dist_n, kind)
            ax.set_title(f'{DATASET_LABEL[d]}: preempted calls, {what} (N = {dist_n})', loc='left', color=INK, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f'Turn latency (user message to last output of the turn, tool waits included) at KV {kv_gb:.1f} GB '
                 '(mean of seeds; band = min-max)', x=0.01, y=0.995, ha='left', color=INK, fontsize=12)
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.01, 0.96), ncol=len(labels), frameon=False,
               labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def improvement_heatmaps(rows, metric, out):
    agg = aggregate(rows, metric)
    datasets = [d for d in DATASET_LABEL if any(k[0] == d for k in agg)]
    others = ['srpt', 'lmf', 'joint']
    fig, axes = plt.subplots(len(datasets), len(others), figsize=(4.2 * len(others), 3.8 * len(datasets)),
                             facecolor=SURFACE, squeeze=False)
    fig.subplots_adjust(hspace=0.55, wspace=0.35)
    norm = TwoSlopeNorm(vcenter=0, vmin=-60, vmax=60)
    for i, d in enumerate(datasets):
        kvs = sorted({k[2] for k in agg if k[0] == d and k[2] != UNLIMITED_GB})
        ns = sorted({k[3] for k in agg if k[0] == d})
        for j, policy in enumerate(others):
            ax = axes[i][j]
            grid = np.full((len(ns), len(kvs)), np.nan)
            for a, n in enumerate(ns):
                for b, kv in enumerate(kvs):
                    base, cur = agg.get((d, 'fcfs', kv, n)), agg.get((d, policy, kv, n))
                    if base and cur:
                        grid[a, b] = 100 * (cur[0] / base[0] - 1)
            im = ax.imshow(grid, cmap=DIVERGING, norm=norm, origin='lower', aspect='auto')
            for a in range(len(ns)):
                for b in range(len(kvs)):
                    if not np.isnan(grid[a, b]):
                        v = grid[a, b]
                        ax.text(b, a, f'{v:+.0f}%', ha='center', va='center', fontsize=8.5,
                                color='#ffffff' if abs(v) > 35 else INK)
            ax.set_xticks(range(len(kvs)), [f'{k:g}' for k in kvs])
            ax.set_yticks(range(len(ns)), [str(n) for n in ns])
            ax.set_xlabel('KV size [GB]')
            ax.set_ylabel('concurrent agents N')
            ax.set_title(f'{DATASET_LABEL[d]}: {POLICY_STYLE[policy]["label"]} vs FCFS', loc='left', color=INK, fontsize=10)
            for side in ax.spines.values():
                side.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label(f'change in {metric.replace("_", " ")} vs FCFS [%] (negative = better)', color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def size_quartiles(rows, out, points):
    """Mean call latency by intrinsic-size quartile at one (KV, N) point per dataset."""
    datasets = [d for d in points if any(r['dataset'] == d and float(r['kv_gb']) == points[d][0]
                                         and r['concurrency'] == points[d][1] for r in rows)]
    if not datasets:
        print('size-quartile plot skipped: no runs at the chosen points yet')
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 3.6), facecolor=SURFACE, squeeze=False)
    for ax, d in zip(axes[0], datasets):
        style_axes(ax)
        kv, n = points[d]
        width = 0.2
        for k, (policy, st) in enumerate(POLICY_STYLE.items()):
            vals = []
            for qi in range(1, 5):
                xs = [r.get(f'mean_call_latency_q{qi}') for r in rows if r['dataset'] == d and r['policy'] == policy
                      and float(r['kv_gb']) == kv and r['concurrency'] == n]
                xs = [x for x in xs if x is not None]
                vals.append(np.mean(xs) if xs else np.nan)
            ax.bar(np.arange(4) + (k - 1.5) * width, vals, width * 0.9, color=st['color'], label=st['label'])
        ax.set_xticks(range(4), ['Q1 (smallest)', 'Q2', 'Q3', 'Q4 (largest)'])
        ax.set_ylabel('mean call latency [s]')
        ax.set_yscale('log')
        ax.set_title(f'{DATASET_LABEL[d]}, KV {kv:g} GB, N = {n}: latency by call size', loc='left', color=INK, fontsize=10)
        ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def summary_table(rows, out):
    """CSV: one line per (dataset, KV, N, policy), metrics averaged over seeds, change vs FCFS."""
    metrics = ['mean_turn_latency', 'p50_turn_latency', 'p90_turn_latency', 'p99_turn_latency', 'mean_turn_llm',
               'mean_call_latency', 'p50_call_latency', 'p90_call_latency', 'p99_call_latency',
               'mean_llm_latency', 'n_preemptions', 'recomputed_tokens', 'gpu_hit_rate', 'cpu_hit_rate',
               'mean_running', 'mean_held_kv_fraction'] + [f'mean_call_latency_q{i}' for i in range(1, 5)]
    agg = {m: aggregate(rows, m) for m in metrics}
    keys = sorted(agg['mean_call_latency'], key=lambda k: (k[0], k[2], k[3], list(POLICY_STYLE).index(k[1])))
    lines = ['dataset,kv_gb,concurrency,policy,n_seeds,' + ','.join(metrics) + ',mean_turn_vs_fcfs_pct,p99_turn_vs_fcfs_pct']
    for k in keys:
        d, policy, kv, n = k
        vals = [agg[m].get(k, (float('nan'),))[0] for m in metrics]
        pairs = [(m, agg[m].get((d, 'fcfs', kv, n))) for m in ('mean_turn_latency', 'p99_turn_latency')]
        cmp = [100 * (agg[m][k][0] / b[0] - 1) if b and k in agg[m] else float('nan') for m, b in pairs]
        lines.append(f'{d},{kv:g},{n},{policy},{agg["mean_call_latency"][k][3]},'
                     + ','.join(f'{v:.4g}' for v in vals + cmp))
    Path(out).write_text('\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    rows = load(args.results)
    refs = json.loads(args.reference.read_text()) if args.reference else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(rows)} runs')
    if any('mean_turn_latency' in r for r in rows):
        for kv in sorted({float(r['kv_gb']) for r in rows} - {UNLIMITED_GB}):
            turn_figure(rows, refs, kv, args.out_dir / f'turn_latency_kv{kv:.0f}.png')
    for metric in ('mean_call_latency', 'p99_call_latency'):
        latency_vs_n(rows, refs, metric, args.out_dir / f'{metric}_vs_n.png')
        improvement_heatmaps(rows, metric, args.out_dir / f'{metric}_vs_fcfs.png')
    size_quartiles(rows, args.out_dir / 'latency_by_size.png', {'codex': (40.0, 32), 'claude_v0': (96.0, 32)})
    summary_table(rows, args.out_dir / 'summary.csv')
    print('saved to', args.out_dir)


if __name__ == '__main__':
    main()
