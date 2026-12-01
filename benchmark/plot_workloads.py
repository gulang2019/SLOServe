"""TraceLab workload figure for the simulator: Codex, Claude v0, and all Claude calls.

Row 1, per call / session / turn: context + output tokens, prefill (uncached input) tokens, measured
processing time, their product, session duration, turn duration.
Row 2, per call: processing time split into fitted components, per model:
    time = const + c_cache*cached_input + c_prefill*new_input + c_decode*output + residual,
fitted as a lower envelope (quantile regression at TAU, non-negative coefficients): the fitted part is
the fastest the provider serves a call of that shape; the residual is everything above it.
Row 3: the residual, read as queuing delay, and the mean breakdown.
Row 4, per turn: LLM time, tool time, individual tool runs, and the human pause between turns.

    python -m benchmark.plot_workloads [--trace PATH] [--out PNG] [--tau 0.1]
"""
import argparse
import gzip, json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linprog

from benchmark.tracelab import DEFAULT_PATH, load_tracelab

parser = argparse.ArgumentParser()
parser.add_argument('--trace', default=str(DEFAULT_PATH))
parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results/workloads/workloads_breakdown.png'))
parser.add_argument('--tau', type=float, default=0.1)
args = parser.parse_args()
path, out, TAU = args.trace, args.out, args.tau
Path(out).parent.mkdir(parents=True, exist_ok=True)
FIT_SAMPLE, MIN_CALLS = 20000, 1000
OUT = {'reasoning', 'text', 'tool_call'}
ts = lambda s: datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()

v0_sessions = {h.session_id for h in load_tracelab(path, provider='claude')[0]}


def features(r):
    """(cached input, new input, output) tokens of one call."""
    if r['provider'] == 'claude':
        new = (r['claude_uncached_input_tokens'] or 0) + (r['claude_cache_creation_input_tokens'] or 0)
        return (r['claude_cache_read_input_tokens'] or 0, new, r['output_tokens'] or 0)
    return (r['prefix_tokens'] or 0, r['newly_append_tokens'] or 0, r['output_tokens'] or 0)


sessions = {'codex': defaultdict(list), 'claude': defaultdict(list)}
with gzip.open(path, 'rt') as f:
    for line in f:
        r = json.loads(line)
        ev = r.get('timing_events') or []
        inputs = [ts(e['timestamp']) for e in ev if e['event_type'] in ('user_message', 'tool_result')]
        outs = [ts(e['timestamp']) for e in ev if e['event_type'] in OUT]
        sessions[r['provider']][r['session_id']].append(
            (r['round_index'], inputs, min(outs) if outs else None, max(outs) if outs else None,
             (r['input_tokens_total'] or 0) + (r['output_tokens'] or 0), r['model'], features(r),
             [ts(e['timestamp']) for e in ev if e['event_type'] == 'user_message'],
             [(ts(x['emitted_at']), ts(x['result_at'])) for x in r.get('tools') or [] if x.get('emitted_at') and x.get('result_at')]))


def measure(by_sess, keep=None):
    """Per call: tokens, seconds, model, (cached, new, output)."""
    calls = []
    for sid, rows in by_sess.items():
        if keep is not None and sid not in keep:
            continue
        rows.sort(key=lambda x: x[0])
        prev_inputs, prev_out = [], None
        for _, inputs, first_out, last_out, tok, model, feat, _users, _tools in rows:
            # input ready = latest user message / tool result before the first output (this or previous row)
            ready = None
            if first_out is not None:
                cands = [t for t in inputs + prev_inputs if t <= first_out]
                ready = max(cands) if cands else prev_out
            prev_inputs = inputs
            if ready is not None and last_out is not None and 0 < last_out - ready <= 3600 and tok > 0:
                calls.append((tok, last_out - ready, model, feat))
            prev_out = last_out if last_out is not None else prev_out
    return calls


def quantile_fit(X, y, tau):
    """min sum of tau-pinball loss, coefficients >= 0 (LP: y = X b + u - v, u, v >= 0)."""
    n, k = X.shape
    scale = np.maximum(X.max(axis=0), 1)
    Xs = X / scale
    c = np.concatenate([np.zeros(k), tau * np.ones(n), (1 - tau) * np.ones(n)])
    A = np.hstack([Xs, np.eye(n), -np.eye(n)]) if n <= 2000 else None
    if A is None:
        from scipy.sparse import hstack, identity, csr_matrix
        A = hstack([csr_matrix(Xs), identity(n), -identity(n)]).tocsr()
    res = linprog(c, A_eq=A, b_eq=y, bounds=[(0, None)] * (k + 2 * n), method='highs')
    assert res.status == 0, res.message
    return res.x[:k] / scale


# ---- fit per (provider, model) on all calls of that provider ----
all_calls = {p: measure(sessions[p]) for p in sessions}
coef = {}
rng = np.random.default_rng(0)
for p, calls in all_calls.items():
    by_model = defaultdict(list)
    for c in calls:
        by_model[c[2]].append(c)
    big = {m for m, v in by_model.items() if len(v) >= MIN_CALLS}
    groups = {m: by_model[m] for m in big}
    groups[f'{p}: other'] = [c for m, v in by_model.items() if m not in big for c in v]
    for m, cs in sorted(groups.items()):
        if not cs:
            continue
        idx = rng.choice(len(cs), min(FIT_SAMPLE, len(cs)), replace=False)
        X = np.array([[1, *cs[i][3]] for i in idx], float)
        y = np.array([cs[i][1] for i in idx])
        b = quantile_fit(X, y, TAU)
        coef[m] = b
        for c in cs:
            if c[2] not in big:
                coef.setdefault(c[2], b)
        print(f'{p:6} {m:28} n={len(cs):6}  const {b[0]:6.2f} s  cache {b[1]*1e6:7.3f} us/tok  '
              f'prefill {b[2]*1e6:7.2f} us/tok  decode {b[3]*1e3:6.2f} ms/tok ({1/b[3] if b[3] else float("inf"):5.0f} tok/s)')


def breakdown(calls):
    """Per call: tokens, seconds, product, and components [const, cache, prefill, decode, residual]."""
    t = np.array([c[0] for c in calls], float)
    s = np.array([c[1] for c in calls], float)
    comp = np.array([[coef[c[2]][0], coef[c[2]][1] * c[3][0], coef[c[2]][2] * c[3][1], coef[c[2]][3] * c[3][2]]
                     for c in calls])
    resid = s - comp.sum(axis=1)
    new = np.array([c[3][1] for c in calls], float)
    return t, s, t * s, np.column_stack([comp, resid]), new


def session_spans(by_sess, keep=None):
    """Wall-clock seconds from a session's first input to its last model output."""
    spans = []
    for sid, rows in by_sess.items():
        if keep is not None and sid not in keep:
            continue
        starts = [t for r in rows for t in r[1]] + [r[2] for r in rows if r[2] is not None]
        ends = [r[3] for r in rows if r[3] is not None]
        if starts and ends and max(ends) > min(starts):
            spans.append(max(ends) - min(starts))
    return np.array(spans)


def union_length(intervals):
    """Total time covered by possibly overlapping (start, end) intervals."""
    total, cur_s, cur_e = 0.0, None, None
    for a, b in sorted(intervals):
        if cur_e is None or a > cur_e:
            total += (cur_e - cur_s) if cur_e is not None else 0
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    return total + ((cur_e - cur_s) if cur_e is not None else 0)


def turns(by_sess, keep=None):
    """Human-AI turns: from a user message to the last model output before the next one.
    Returns per turn: wall-clock seconds, LLM calls, LLM seconds, tool seconds; per gap between
    turns: human pause seconds; per tool call: its seconds."""
    secs, calls, llm, tool, pauses, indiv = [], [], [], [], [], []
    for sid, rows in by_sess.items():
        if keep is not None and sid not in keep:
            continue
        rows = sorted(rows, key=lambda x: x[0])
        start, end, n, l, tt, prev_end = None, None, 0, 0.0, 0.0, None
        prev_inputs, prev_out = [], None
        for r in rows + [None]:
            if r is None or r[7]:  # a user message opens a new turn
                if start is not None and end is not None and end > start:
                    secs.append(end - start); calls.append(n); llm.append(l); tool.append(tt)
                    prev_end = end
                if r is None:
                    break
                start, end, n, l, tt = min(r[7]), None, 0, 0.0, 0.0
                if prev_end is not None and start > prev_end:
                    pauses.append(start - prev_end)
            _, inputs, first_out, last_out = r[:4]
            n += 1
            if last_out is not None:
                end = last_out if end is None else max(end, last_out)
            if first_out is not None:  # LLM processing time, as in measure()
                cands = [t for t in inputs + prev_inputs if t <= first_out]
                ready = max(cands) if cands else prev_out
                if ready is not None and last_out is not None and 0 < last_out - ready <= 3600:
                    l += last_out - ready
            prev_inputs = inputs
            prev_out = last_out if last_out is not None else prev_out
            ok = [(a, b) for a, b in r[8] if b >= a]
            indiv.extend(b - a for a, b in ok)
            tt += union_length(ok)
    return tuple(np.array(x) for x in (secs, calls, llm, tool, pauses, indiv))


data = {'Codex': breakdown(all_calls['codex']) + (session_spans(sessions['codex']),) + turns(sessions['codex']),
        'Claude v0': breakdown(measure(sessions['claude'], v0_sessions)) + (session_spans(sessions['claude'], v0_sessions),)
                     + turns(sessions['claude'], v0_sessions),
        'Claude, all calls': breakdown(all_calls['claude']) + (session_spans(sessions['claude']),) + turns(sessions['claude'])}
q = lambda x, p: float(np.quantile(x, p))
for name, (t, s, prod, comp, new, spans, turn, ncalls, *_) in data.items():
    print(f'   turns {len(turn)}: p50 {q(turn,.5):.0f} s, p90 {q(turn,.9)/60:.1f} min, p99 {q(turn,.99)/60:.0f} min; calls p50 {np.median(ncalls):.0f} p90 {q(ncalls,.9):.0f}')
    llm_t, tool_t, pause_t, ind = data[name][8:12]
    print(f'   per turn: llm p50 {q(llm_t,.5):.1f} s, tool p50 {q(tool_t,.5):.1f} s (mean llm {llm_t.mean():.0f} s, tool {tool_t.mean():.0f} s, turn {turn.mean():.0f} s); pauses {len(pause_t)} p50 {q(pause_t,.5):.0f} s, >300 s {(pause_t>300).mean():.0%}; tools {len(ind)} p50 {q(ind,.5):.2f} s p99 {q(ind,.99):.0f} s')
    print(f'   sessions {len(spans)}: span p50 {q(spans,.5)/60:.0f} min, p90 {q(spans,.9)/3600:.1f} h, p99 {q(spans,.99)/3600:.1f} h')
    r = comp[:, 4]
    print(f'== {name}: calls={len(t)}  mean time {s.mean():.1f} s = ' +
          ' + '.join(f'{n} {comp[:, i].mean():.2f}' for i, n in enumerate(['const', 'cache', 'prefill', 'decode', 'residual'])))
    print(f'   residual p10 {q(r,.1):.2f}  p50 {q(r,.5):.2f}  p90 {q(r,.9):.2f}  p99 {q(r,.99):.1f}  share of time {r.sum()/s.sum():.0%}')

# ---- figure (light theme, reference palette) ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
STYLE = {'Codex': dict(color='#2a78d6', linestyle='-'),
         'Claude v0': dict(color='#eb6834', linestyle=(0, (5, 2))),
         'Claude, all calls': dict(color='#1baf7a', linestyle=(0, (1, 1.5)))}
COMP = ['constant (network, overhead)', 'prefix-cache read', 'prefill (new input)', 'decode (output)', 'residual (queuing)']
CCOL = ['#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#898781']
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': AXIS})
fig = plt.figure(figsize=(28, 20), facecolor=SURFACE)
gs = fig.add_gridspec(4, 1, left=0.035, right=0.99, top=0.95, bottom=0.04, hspace=0.45)
r1 = gs[0].subgridspec(1, 6, wspace=0.3)
r2 = gs[1].subgridspec(1, 3, wspace=0.15)
r3 = gs[2].subgridspec(1, 2, width_ratios=[2, 1], wspace=0.15)
r4 = gs[3].subgridspec(1, 4, wspace=0.18)


def base(ax, title, xlabel, ylabel='share of calls per bin'):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left', color=INK, fontsize=11)


# Row 1: the original three distributions.
fmt = {5: lambda v: f'{v/60:.0f} min' if v < 3600 else f'{v/3600:.1f} h', 6: lambda v: f'{v:.0f} s' if v < 120 else f'{v/60:.0f} min' if v < 3600 else f'{v/3600:.1f} h', 0: lambda v: f'{v/1e3:.0f}k', 4: lambda v: f'{v/1e3:.1f}k', 1: lambda v: f'{v:.1f} s', 2: lambda v: f'{v/1e6:.2f}M'}
panels = [(0, 'context + output tokens', 'Context + output tokens per call'),
          (4, 'new (uncached) input tokens', 'Prefill tokens per call (uncached input)'),
          (1, 'processing time [s]', 'Processing time per call (measured)'),
          (2, 'processing time × (context + output)  [token·s]', 'Product (token-seconds) per call'),
          (5, 'session duration, first input to last output [s]', 'Session duration (wall clock, per session)'),
          (6, 'turn duration', 'Turn duration (user message → last output)')]
for col, (k, xlabel, title) in enumerate(panels):
    ax = fig.add_subplot(r1[col])
    base(ax, title, xlabel)
    allx = np.concatenate([d[k] for d in data.values()])
    allx = allx[allx > 0]
    bins = np.logspace(np.log10(np.quantile(allx, 0.0005)), np.log10(allx.max()), 60)
    for name, d in data.items():
        dens, edges = np.histogram(d[k][d[k] > 0], bins=bins)
        zero = f'; {(d[k] == 0).mean():.0%} zero' if k == 4 else f'; calls {np.median(d[7]):.0f} (p90 {q(d[7], .9):.0f})' if k == 6 else ''
        ax.stairs(dens / len(d[k]), edges, linewidth=2,
                  label=f'{name}: median {fmt[k](np.median(d[k]))}, p99 {fmt[k](q(d[k], .99))}{zero}', **STYLE[name])
    ax.set_xscale('log')
    if k in (5, 6):
        ax.set_ylabel('share of sessions per bin' if k == 5 else 'share of turns per bin')
        ticks = ([(1, '1 s'), (60, '1 min'), (3600, '1 h'), (86400, '1 day'), (864000, '10 days')] if k == 5 else
                 [(1, '1 s'), (10, '10 s'), (60, '1 min'), (600, '10 min'), (3600, '1 h'), (36000, '10 h')])
        if k == 6:
            ax.set_xlim(0.5, 2e5)
        ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks])
        ax.set_xlabel('session duration, first input to last output' if k == 5 else 'turn duration, wall clock (LLM + tools)')
    ax.legend(frameon=False, labelcolor=INK2, fontsize=7.5, loc='upper left')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)

# Row 2: per workload, distribution of each fitted component and of the measured time.
bins = np.logspace(-3, np.log10(3600), 70)
for col, (name, (t, s, prod, comp, new, spans, turn, ncalls, *_)) in enumerate(data.items()):
    ax = fig.add_subplot(r2[col])
    base(ax, f'{name}: fitted components of processing time', 'seconds per call')
    dens, edges = np.histogram(s, bins=bins)
    ax.stairs(dens / len(s), edges, color=INK, linewidth=1.2, label=f'measured total: median {np.median(s):.1f} s')
    top = (dens / len(s)).max()
    for i in range(4):
        x = comp[:, i]
        dens, edges = np.histogram(x[x > 0], bins=bins)
        ax.stairs(dens / len(x), edges, color=CCOL[i], linewidth=2,
                  label=f'{COMP[i].split(" (")[0]}{" (per model, clipped)" if i == 0 else ""}: '
                        f'median {np.median(x):.2f} s, mean {x.mean():.2f} s')
        if i:
            top = max(top, (dens / len(x)).max())
    ax.set_xscale('log')
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8, loc='upper left')
    ax.set_ylim(0, top * 1.9)

# Row 3: residual distribution (left two columns) and mean breakdown (right).
ax = fig.add_subplot(r3[0])
base(ax, f'Residual = measured − fitted lower envelope (quantile τ = {TAU}), read as queuing delay',
     'residual seconds per call (symmetric log: linear within ±0.1 s)', 'share of calls with residual ≤ x')
for name, (t, s, prod, comp, new, spans, turn, ncalls, *_) in data.items():
    r = np.sort(comp[:, 4])
    ax.plot(r, np.arange(1, len(r) + 1) / len(r), linewidth=2,
            label=f'{name}: p50 {q(r,.5):.1f} s, p90 {q(r,.9):.1f} s, p99 {q(r,.99):.0f} s; '
                  f'{r.sum() / s.sum():.0%} of all processing time', **STYLE[name])
ax.axvline(0, color=INK2, linewidth=1)
ax.set_xscale('symlog', linthresh=0.1)
ax.set_xlim(-30, 3600)
ax.legend(frameon=False, labelcolor=INK2, fontsize=9, loc='upper left')

ax = fig.add_subplot(r3[1])
base(ax, 'Mean processing time per call, by component', 'mean seconds per call', '')
names = list(data)
for j, name in enumerate(names):
    comp = data[name][3]
    left = 0
    for i in range(5):
        w = comp[:, i].mean()
        ax.barh(j, w, left=left, color=CCOL[i], edgecolor=SURFACE, linewidth=2, height=0.6,
                hatch='//' if i == 4 else None, label=COMP[i] if j == 0 else None)
        if w > 1.2:
            ax.text(left + w / 2, j, f'{w:.1f}', ha='center', va='center', fontsize=8.5, color=INK)
        left += w
    ax.text(left + 0.2, j, f'{left:.1f} s', va='center', fontsize=9, color=INK2)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.grid(axis='y', visible=False)
ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
ax.legend(frameon=False, labelcolor=INK2, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)


# Row 4: what a turn is made of, and the human pause between turns.
row4 = [(8, 'LLM time per turn (sum of call processing times)', 'share of turns per bin'),
        (9, 'Tool time per turn (union of tool runs per call)', 'share of turns per bin'),
        (11, 'Individual tool run (emitted → result)', 'share of tool runs per bin'),
        (10, 'Human pause between turns (last output → next user message)', 'share of pauses per bin')]
dur = lambda v: f'{v:.1f} s' if v < 10 else f'{v:.0f} s' if v < 120 else f'{v/60:.0f} min' if v < 3600 else f'{v/3600:.1f} h'
for col, (k, title, ylabel) in enumerate(row4):
    ax = fig.add_subplot(r4[col])
    base(ax, title, 'seconds', ylabel)
    bins = np.logspace(-2, np.log10(30 * 86400), 70)
    for name, d in data.items():
        x = d[k]
        dens, edges = np.histogram(x[x > 0], bins=bins)
        zero = f'; {(x <= 0).mean():.0%} none' if k == 9 else ''
        ax.stairs(dens / len(x), edges, linewidth=2,
                  label=f'{name}: median {dur(np.median(x))}, p90 {dur(q(x, .9))}, p99 {dur(q(x, .99))}{zero}', **STYLE[name])
    ax.set_xscale('log')
    ticks = [(0.1, '0.1 s'), (1, '1 s'), (10, '10 s'), (60, '1 min'), (600, '10 min'), (3600, '1 h'), (86400, '1 day')]
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks])
    ax.set_xlim(0.03 if k != 10 else 1, 30 * 86400 if k == 10 else 2e4)
    if k == 10:
        ax.axvline(300, color=INK2, linewidth=1, linestyle=':')
        ax.text(330, 0.62, '300 s: simulator\nsplits sessions', transform=ax.get_xaxis_transform(),
                fontsize=8, color=INK2, va='top')
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc='upper left')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)

n = {k: len(v[0]) for k, v in data.items()}
fig.suptitle(f"TraceLab v0.0.1 simulator workloads: Codex (n = {n['Codex']:,}), Claude v0 (n = {n['Claude v0']:,}); "
             f"all Claude calls (n = {n['Claude, all calls']:,}) for reference.  Components fitted per model "
             f"(lower envelope, τ = {TAU})", x=0.01, ha='left', color=INK, fontsize=12)
fig.savefig(out, dpi=130, facecolor=SURFACE)
print('saved', out)
