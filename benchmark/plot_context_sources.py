"""Where context tokens come from: replay each session with the tracelab.py reconstruction rules and
label every context span by origin.

  initial prompt   first call's input (system prompt + tools + first user message)
  user text        appended input attributed to user messages  } appended input of a call, split by the
  tool results     appended input attributed to tool results   } row's user-message vs tool-result chars
  model output     visible output (text + tool-call arguments); Claude's thinking is counted here
  reasoning        Codex reasoning (dropped at the next user message)
  compaction       the summary that replaces the context when it shrinks below COMPACTION x carried
  unattributed     appended input of a row with neither user nor tool-result chars

    python -m benchmark.plot_context_sources [--trace PATH] [--out PNG]
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark.tracelab import DEFAULT_PATH, load_tracelab

SOURCES = ['initial prompt', 'user text', 'tool results', 'model output', 'reasoning', 'compaction summary',
           'unattributed']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#b8b6ae']
COMPACTION = 0.5  # tracelab.py's default compaction_ratio
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
INIT, USER, TOOL, OUT, REASON, COMPACT, OTHER = range(7)


def read(path):
    rows = {'codex': defaultdict(list), 'claude': defaultdict(list)}
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            rows[r['provider']][r['session_id']].append((
                r['round_index'], r['input_tokens_total'] or 0, r['output_tokens'] or 0,
                r.get('reasoning_output_tokens') or 0, r.get('first_input_event_type'),
                r.get('current_user_message_chars') or 0, r.get('current_tool_result_chars') or 0))
    return rows


def replay(sessions, provider, keep=None):
    """Per call: context tokens by source (prompt only), and tokens appended by source before the call."""
    comp, added = [], []
    for sid, rows in sessions.items():
        if keep is not None and sid not in keep:
            continue
        ctx, turn_reasoning = [], []  # ctx: list of [source, tokens]
        pending = np.zeros(len(SOURCES))  # previous call's output, which joins this call's context
        for _, inp, out, reason, kind, uchars, tchars in sorted(rows):
            if inp == 0 and out == 0:
                continue
            add = pending.copy()
            pending = np.zeros(len(SOURCES))
            if not ctx:
                ctx = [[INIT, inp]]
                add[INIT] = inp
            else:
                if provider == 'codex' and kind == 'user_message':  # Codex drops the turn's reasoning
                    ctx = [s for s in ctx if not any(s is t for t in turn_reasoning)]
                    turn_reasoning = []
                carried = sum(n for _, n in ctx)
                if inp < COMPACTION * carried:
                    ctx = [[COMPACT, inp]]
                    add[COMPACT] = inp
                elif inp < carried:  # truncate from the end
                    kept, total = [], 0
                    for s in ctx:
                        take = min(s[1], inp - total)
                        if take <= 0:
                            break
                        kept.append([s[0], take])
                        total += take
                    ctx = kept
                elif inp > carried:
                    new = inp - carried
                    if uchars + tchars == 0:
                        parts = [(OTHER, new)]
                    else:
                        u = round(new * uchars / (uchars + tchars))
                        parts = [(USER, u), (TOOL, new - u)]
                    for src, n in parts:
                        if n > 0:
                            ctx.append([src, n])
                            add[src] += n
            c = np.zeros(len(SOURCES))
            for src, n in ctx:
                c[src] += n
            comp.append(c)
            added.append(add)
            # this call's output joins the context of the next call
            reason = min(reason, out) if provider == 'codex' else 0
            if reason:
                span = [REASON, reason]
                ctx.append(span)
                turn_reasoning.append(span)
                pending[REASON] = reason
            if out - reason > 0:
                ctx.append([OUT, out - reason])
                pending[OUT] = out - reason
    return np.array(comp), np.array(added)


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace', default=str(DEFAULT_PATH))
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results/workloads/context_sources.png'))
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    rows = read(args.trace)
    v0 = {h.session_id for h in load_tracelab(args.trace, provider='claude')[0]}
    data = {'Codex': replay(rows['codex'], 'codex'),
            'Claude v0': replay(rows['claude'], 'claude', v0),
            'Claude, all calls': replay(rows['claude'], 'claude')}
    for name, (comp, added) in data.items():
        tot = comp.sum(axis=0)
        print(f'== {name}: {len(comp)} calls; token-weighted context share: ' +
              ', '.join(f'{s} {v / tot.sum():.1%}' for s, v in zip(SOURCES, tot)))
        print('   appended per call (median / mean): ' + ', '.join(
            f'{s} {np.median(added[:, i]):.0f} / {added[:, i].mean():.0f}' for i, s in
            ((USER, 'user'), (TOOL, 'tool'), (OUT, 'output'), (REASON, 'reasoning'), (OTHER, 'other'))))
        a = added.sum(axis=0)
        print('   share of all appended tokens: ' + ', '.join(f'{s} {v / a.sum():.1%}' for s, v in zip(SOURCES, a)))

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': AXIS})
    fig = plt.figure(figsize=(22, 11), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 1, left=0.045, right=0.99, top=0.92, bottom=0.07, hspace=0.45)
    top = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.8], wspace=0.22)
    bottom = gs[1].subgridspec(1, 3, wspace=0.18)
    used = [i for i in range(len(SOURCES)) if any(d[0][:, i].sum() > 0 for d in data.values())]

    # Top: composition of the context by context length (token-weighted share within each length bin).
    edges = np.logspace(3, 6, 25)
    for col, (name, (comp, _)) in enumerate(data.items()):
        ax = fig.add_subplot(top[col])
        style(ax, f'{name}: what the context is made of', 'context length at the call (tokens)',
              'share of context tokens' if col == 0 else '')
        length = comp.sum(axis=1)
        idx = np.digitize(length, edges)
        mids, shares, counts = [], [], []
        for b in range(1, len(edges)):
            m = idx == b
            if m.sum() < 30:
                continue
            s = comp[m].sum(axis=0)
            mids.append(np.sqrt(edges[b - 1] * edges[b]))
            shares.append(s / s.sum())
            counts.append(m.sum())
        shares = np.array(shares)
        ax.stackplot(mids, *[shares[:, i] for i in used], colors=[COLORS[i] for i in used],
                     labels=[SOURCES[i] for i in used], edgecolor=SURFACE, linewidth=0.8)
        ax.set_xscale('log')
        ax.set_xlim(mids[0], mids[-1])
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f'{v / 1e6:g}M' if v >= 1e6 else f'{v / 1e3:g}k'))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(False)

    # Top right: token-weighted composition over all calls (what the KV cache holds on average).
    ax = fig.add_subplot(top[3])
    style(ax, 'All calls, token-weighted', '', '')
    names = list(data)
    for j, name in enumerate(names):
        tot = data[name][0].sum(axis=0)
        share = tot / tot.sum()
        left = 0
        for i in used:
            ax.barh(j, share[i], left=left, color=COLORS[i], edgecolor=SURFACE, linewidth=2, height=0.6)
            if share[i] > 0.06:
                ax.text(left + share[i] / 2, j, f'{share[i]:.0%}', ha='center', va='center', fontsize=9, color=INK)
            left += share[i]
    ax.set_yticks(range(len(names)), [n.replace(', ', '\n') for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis='y', visible=False)
    handles = [matplotlib.patches.Patch(color=COLORS[i], label=SOURCES[i]) for i in used]
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, loc='upper center',
              bbox_to_anchor=(0.4, -0.07), ncol=3)

    # Bottom: tokens a call adds to the context, by source (per call, calls that add none excluded).
    bins = np.logspace(0, 6, 60)
    for col, (name, (comp, added)) in enumerate(data.items()):
        ax = fig.add_subplot(bottom[col])
        style(ax, f'{name}: tokens added per call, by source', 'tokens added before the call (log bins)',
              'share of calls per bin' if col == 0 else '')
        for i in (USER, TOOL, OUT, REASON):
            x = added[:, i]
            n = len(x)
            x = x[x > 0]
            if not len(x):
                continue
            dens, e = np.histogram(x, bins=bins)
            ax.stairs(dens / n, e, color=COLORS[i], linewidth=2,
                      label=f'{SOURCES[i]}: on {len(x) / n:.0%} of calls, median {np.median(x):,.0f}, '
                            f'p99 {np.quantile(x, .99):,.0f}')
        ax.set_xscale('log')
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc='upper left')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)

    fig.suptitle('Where context tokens come from (TraceLab, replayed with the simulator reconstruction rules; '
                 'user vs tool split by characters)', x=0.01, ha='left', color=INK, fontsize=12)
    fig.savefig(args.out, dpi=130, facecolor=SURFACE)
    print('saved', args.out)


if __name__ == '__main__':
    main()
