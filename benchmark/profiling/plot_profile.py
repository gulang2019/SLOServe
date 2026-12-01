"""Plot profile_steps.py measurements against the fitted perf model.

    python benchmark/profiling/plot_profile.py results/a100_qwen7b_bf16.jsonl \
        --model 'Qwen/Qwen2.5-7B-Instruct@A100-80GB'

Panels: decode step time vs context, prefill time vs cached prefix, the
predicted/measured ratio for every point, and the model's decode step time for
more batch sizes (each curve ends where the batch fills the KV pool).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.perf_model import PerfModel  # noqa: E402

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']  # fixed categorical order
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
K = 1024


def batch_of(row):
    """(past, current) pairs the perf model takes for one measured step."""
    if row['kind'] in ('decode', 'mixed'):
        return [(c, 1) for c in (row.get('contexts') or [row['context_max']] * row['batch'])]
    if row['kind'] == 'prefill':
        return [(row['prefix'], row['n_new'])]
    return [(row['prefix'], row['n_new'])] + [(row['context'], 1)] * row['batch']


def tokens(x, k=K):
    return f'{x / 1e6:g}M' if x >= 1e6 else f'{x / k:g}k' if x >= k else f'{x:g}'


def tick(x, _):
    return tokens(x, 1000)


def label_points(ax, xs, ys, fmt, offset=(0, 7)):
    """Write each measured value next to its dot."""
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), xytext=offset, textcoords='offset points',
                    ha='center', va='center', fontsize=7.5, color=INK)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, which='major', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('results')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct@A100-80GB')
    p.add_argument('--out')
    args = p.parse_args()
    rows = [json.loads(l) for l in open(args.results) if l.strip()]
    rows = [r for r in rows if not r.get('error') and r.get('latency_s')]
    new = PerfModel('', args.model, '')

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    (ax_dec, ax_pre), (ax_new, ax_batch) = axes

    # Decode: step time vs context per request, one line per batch size.
    dec = [r for r in rows if r['kind'] == 'decode']
    batches = [b for b in (1, 4, 16, 64) if any(r['batch'] == b for r in dec)]
    for color, b in zip(SERIES, batches):
        pts = sorted((r['context_max'], r['latency_s']) for r in dec if r['batch'] == b)
        xs = np.array([x for x, _ in pts])
        ax_dec.plot(xs, [y * 1e3 for _, y in pts], 'o', color=color, ms=8, mec='white', mew=1.5, zorder=3)
        label_points(ax_dec, xs, [y * 1e3 for _, y in pts], '{:.1f}', offset={1: (0, -13), 4: (-15, 7)}.get(b, (0, 7)))
        grid = np.geomspace(xs.min(), xs.max(), 50).astype(int)
        ax_dec.plot(grid, [new([(int(c), 1)] * b) * 1e3 for c in grid], '-', color=color, lw=2, label=f'B={b}')
    ax_dec.set_xscale('log'); ax_dec.set_yscale('log')
    ax_dec.set_xlim(700, 1.4e6); ax_dec.set_ylim(9.3, 60)
    style(ax_dec, 'Decode step (one token per request)', 'context per request (tokens)', 'step time (ms)')
    ax_dec.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(tick))
    ax_dec.legend(title='dots measured · lines fit', title_fontsize=8, frameon=False, fontsize=9)

    # Prefill: chunk time vs cached prefix, one line per chunk size.
    pre = [r for r in rows if r['kind'] == 'prefill']
    for color, n in zip(SERIES, sorted({r['n_new'] for r in pre})):
        pts = sorted((r['prefix'], r['latency_s']) for r in pre if r['n_new'] == n)
        xs = np.array([max(x, 1000) for x, _ in pts])  # show prefix 0 at 1k on the log axis
        ax_pre.plot(xs, [y for _, y in pts], 'o', color=color, ms=8, mec='white', mew=1.5, zorder=3)
        label_points(ax_pre, xs, [y for _, y in pts], '{:.3g}')
        grid = np.geomspace(1000, max(x for x, _ in pts), 50).astype(int)
        ax_pre.plot(grid, [new([(int(c), n)]) for c in grid], '-', color=color, lw=2, label=f'{tokens(n)} new tokens')
    ax_pre.set_xscale('log'); ax_pre.set_yscale('log')
    style(ax_pre, 'Prefill chunk over a cached prefix', 'cached prefix (tokens; 0 drawn at 1k)', 'step time (s)')
    ax_pre.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(tick))
    ax_pre.legend(title='dots measured · lines fit', title_fontsize=8, frameon=False, fontsize=9)

    # Predicted / measured for every point.
    kinds = ['decode', 'prefill', 'mixed', 'extend']
    labels = {'extend': 'extend (one forward; held out)'}
    ratios = [(r['kind'], r['latency_s'], new(batch_of(r)) / r['latency_s']) for r in rows]
    for color, kind in zip(SERIES, kinds):
        pts = [(t, x) for k, t, x in ratios if k == kind]
        if pts:
            ax_new.plot([t for t, _ in pts], [x for _, x in pts], 'o', color=color, ms=8, mec='white', mew=1.5,
                        label=labels.get(kind, kind))
    ax_new.axhline(1, color=INK2, lw=1)
    ax_new.set_xscale('log'); ax_new.set_yscale('log')
    ax_new.set_ylim(0.6, 1.6)
    ax_new.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:g}×'))
    ax_new.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:g}×'))
    rs = np.array([x for k, _, x in ratios if k != 'extend'])
    style(ax_new, f'Fitted model ({args.model})\nmean |error| {np.abs(rs - 1).mean():.1%}; '
                  f'ratio {rs.min():.2g}× to {rs.max():.2g}× (excl. extend)',
          'measured step time (s)', 'predicted / measured')
    ax_new.legend(frameon=False, fontsize=9)

    # Model decode step for more batch sizes vs total context (B x context); curves end at the KV pool.
    cap = rows[0]['kv_capacity_tokens']
    for color, b in zip(SERIES, (1, 4, 16, 64, 256)):
        grid = np.geomspace(b * 1000, min(b * 1e6, cap), 60)  # >= 1k tokens per request
        ax_batch.plot(grid, [new([(int(t / b), 1)] * b) * 1e3 for t in grid], '-', color=color, lw=2, label=f'B={b}')
        pts = sorted((r['context_sum'], r['latency_s'] * 1e3) for r in dec if r['batch'] == b)
        if pts:
            ax_batch.plot([x for x, _ in pts], [y for _, y in pts], 'o', color=color, ms=8, mec='white', mew=1.5,
                          zorder=3, alpha=0.45)
    ax_batch.axvline(cap, color=INK2, lw=1, ls=(0, (1, 3)))
    ax_batch.set_xscale('log'); ax_batch.set_yscale('log')
    ax_batch.set_xlim(700, 1.6e6)
    style(ax_batch, f'Decode step by batch size (model)\nup to the {cap / 1e6:.2f}M-token KV pool (dotted)',
          'total context across requests, B x context (tokens)', 'step time (ms)')
    ax_batch.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(tick))
    ax_batch.legend(title='lines model · faded dots measured', title_fontsize=8, frameon=False, fontsize=9)

    meta = rows[0]
    fig.suptitle(f"{meta['gpu']} · Qwen2.5-7B dense, bf16 weights + KV · SGLang {meta['sglang']} "
                 f"({meta['attention_backend']}) · {len(rows)} points", color=INK, fontsize=12)
    fig.tight_layout()
    out = args.out or str(Path(args.results).with_suffix('.png'))
    fig.savefig(out, dpi=150, facecolor='white')
    print(out)

    # Decode again, against total context across the batch (B x context).
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for color, b in zip(SERIES, batches):
        pts = sorted((r['context_sum'], r['latency_s'] * 1e3) for r in dec if r['batch'] == b)
        xs = np.array([x for x, _ in pts])
        ax.plot(xs, [y for _, y in pts], 'o', color=color, ms=8, mec='white', mew=1.5, zorder=3)
        label_points(ax, xs, [y for _, y in pts], '{:.1f}', offset={1: (0, -13), 4: (-19, 3), 16: (19, -3)}.get(b, (0, 9)))
        grid = np.geomspace(xs.min(), xs.max(), 50)
        ax.plot(grid, [new([(int(t / b), 1)] * b) * 1e3 for t in grid], '-', color=color, lw=2, label=f'B={b}')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(700, 1.4e6); ax.set_ylim(9.3, 110)
    style(ax, f"Decode step vs total context in the batch ({meta['gpu']})",
          'total context across requests, B x context (tokens)', 'step time (ms)')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(tick))
    ax.legend(title='dots measured · lines fit', title_fontsize=8, frameon=False, fontsize=9)
    fig.tight_layout()
    out = str(Path(out).with_name(Path(out).stem + '_decode_total.png'))
    fig.savefig(out, dpi=150, facecolor='white')
    print(out)


if __name__ == '__main__':
    main()
