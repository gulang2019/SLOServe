"""Per-GPU timelines for a few dispatchers on one sweep setup: memory held, queues, fragmentation.

Every SAMPLE_S of simulated time (sampled at the next dispatcher event) records, per GPU, the KV held by
running / loading calls (free + evictable blocks count as free), local waiting calls, and the dispatcher's
central queue. Two fragmentation signals:
  - fragmented free memory: the cluster's free KV at moments when the smallest waiting call fits on no single
    GPU but would fit in the pooled free memory (0 otherwise);
  - stranded GPUs: GPUs whose local FCFS head is blocked but would fit on another GPU right now.

    python -m benchmark.plot_timeline --dataset claude_v0 --kv-gb 61.81941248 --rate 30
"""

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import cluster_sweep as cs
from . import main as m
from .plot_mem_sweep import DATASET_LABEL, INK, INK2, SURFACE, style_axes

SAMPLE_S = 10
LABEL = {'rr': 'Round robin', 'session': 'Session-sticky', 'wf_joint': 'Pull, worst fit, joint',
         'swf_joint': 'Pull, sticky worst fit, joint'}


def run(job):
    dataset, kv_gb, rate, seed, disp = job
    cs._init([dataset])
    heads, _ = cs.eligible(cs._heads[dataset], kv_gb)
    heads = cs.arrivals(heads, rate * cs.N_SERVERS, seed)
    clock, perf, tier = cs.Clock(), cs.PerfModel('single-gpu', cs.MODEL, 'tp1'), set()
    engines = [m.Engine(eid, clock, perf, cs.GreedyScheduler(clock, max_batch_tokens=cs.MAX_BATCH_TOKENS,
                                                             max_num_seqs=cs.MAX_NUM_SEQS),
                        cs.POLICIES['fcfs'](cs.PagedKVCache(clock, cs.BLOCK_SIZE, num_blocks=cs.num_blocks(kv_gb),
                                                            kv_bytes_per_token=cs.KV_BYTES_PER_TOKEN,
                                                            c2g_bandwidth=cs.C2G_BANDWIDTH, cpu_tier=tier), perf))
               for eid in range(cs.N_SERVERS)]
    mems = [e.mem_manager.mem for e in engines]
    bs, cap = cs.BLOCK_SIZE, mems[0].num_blocks * cs.BLOCK_SIZE
    t, held, local, central, frag, stranded = [], [], [], [], [], []
    nxt = [0.0]
    orig = m.Dispatcher.on_event

    def on_event(self, e):
        while e.t >= nxt[0] and nxt[0] < cs.ARRIVAL_H * 3600:
            free = [x.n_available * bs for x in mems]
            waits = [sorted(x.waiting_reqs.values(), key=lambda r: (r.arrival, r._id)) for x in engines]
            needs = [r.total_tokens for w in waits for r in w] + [r.total_tokens for r in self.waiting_pool]
            small = min(needs, default=None)
            t.append(nxt[0])
            held.append([cap - f for f in free])
            local.append([len(w) + len(x.pending_kv_reqs) for w, x in zip(waits, engines)])
            central.append(len(self.waiting_pool))
            frag.append(sum(free) if small is not None and max(free) < small <= sum(free) else 0)
            stranded.append(sum(1 for k, w in enumerate(waits) if w and w[0].total_tokens > free[k]
                                and any(free[j] >= w[0].total_tokens for j in range(len(free)) if j != k)))
            nxt[0] += SAMPLE_S
        return orig(self, e)

    m.Dispatcher.on_event = on_event
    m.run_event_loop(heads, clock, cs.DISPATCHERS[disp](cs.N_SERVERS, perf), engines)
    gb = cs.KV_BYTES_PER_TOKEN / 1e9
    return disp, dict(t=np.array(t) / 3600, held=np.array(held) / cap, local=np.array(local),
                      central=np.array(central), frag_gb=np.array(frag) * gb, stranded=np.array(stranded),
                      cap_gb=cap * gb)


def plot(res, title, out):
    disps = list(res)
    seq = matplotlib.colors.LinearSegmentedColormap.from_list('seq', ['#f3f8fe', '#84b9f3', '#2370cd', '#0f4a96'])
    qmax = max(np.quantile(r['local'], 0.99) for r in res.values()) or 1
    fig, axes = plt.subplots(5, len(disps), figsize=(4.6 * len(disps), 13), facecolor=SURFACE,
                             sharex=True, sharey='row', squeeze=False,
                             gridspec_kw=dict(height_ratios=[1, 1.1, 1.1, 1, 1]))
    for j, d in enumerate(disps):
        r = res[d]
        use = r['held'].mean(1)  # every GPU has the same pool, so the mean is the cluster-wide share
        ax = axes[0][j]
        ax.fill_between(r['t'], use, color='#257de0', alpha=0.25, linewidth=0)
        ax.plot(r['t'], use, color='#257de0', linewidth=1)
        ax.set_ylim(0, 1)
        ax.set_title(f'{LABEL.get(d, d)}\nKV in use: mean {use.mean():.0%}, peak {use.max():.0%}', loc='left',
                     color=INK, fontsize=10.5)
        ext = (r['t'][0], r['t'][-1], cs.N_SERVERS - 0.5, -0.5)
        im0 = axes[1][j].imshow(r['held'].T, aspect='auto', extent=ext, cmap=seq, vmin=0, vmax=1,
                                interpolation='nearest')
        im1 = axes[2][j].imshow(r['local'].T, aspect='auto', extent=ext, cmap=seq, vmin=0, vmax=qmax,
                                interpolation='nearest')
        ax = axes[3][j]
        ax.plot(r['t'], r['central'], color='#257de0', linewidth=1.2, label='central queue (dispatcher)')
        ax.plot(r['t'], r['local'].sum(1), color='#f47230', linewidth=1.2, label='local queues, all GPUs')
        ax = axes[4][j]
        ax.plot(r['t'], r['stranded'], color='#6a4ce2', linewidth=1)
        frac = np.mean(r['frag_gb'] > 0)
        ax.set_title(f'stranded in {np.mean(r["stranded"] > 0):.0%} of samples; fragmented in {frac:.1%}',
                     loc='left', color=INK2, fontsize=8.5)
        for i in range(5):
            style_axes(axes[i][j])
        axes[4][j].set_xlabel('simulated time (h)')
    axes[0][0].set_ylabel('cluster KV in use\n/ cluster pool')
    axes[1][0].set_ylabel('GPU\n(KV in use / pool)')
    axes[2][0].set_ylabel('GPU\n(local waiting calls)')
    axes[3][0].set_ylabel('waiting calls')
    axes[4][0].set_ylabel('GPUs with a stranded head')
    axes[3][0].legend(frameon=False, labelcolor=INK2, fontsize=8, loc='upper left')
    fig.colorbar(im0, ax=list(axes[1]), fraction=0.015, pad=0.01, label='in use / pool')
    fig.colorbar(im1, ax=list(axes[2]), fraction=0.015, pad=0.01, label='calls')
    fig.suptitle(title, x=0.01, ha='left', color=INK, fontsize=12)
    fig.savefig(out, dpi=130, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def plot_per_server(res, title, out):
    """Central queue on top, then one row pair per GPU: KV in use / pool and local waiting calls, shared time axis."""
    disps = list(res)
    n = cs.N_SERVERS
    qmax = max(r['local'].max() for r in res.values()) or 1
    cmax = max(r['central'].max() for r in res.values()) or 1
    fig, axes = plt.subplots(2 * n + 1, len(disps), figsize=(4.6 * len(disps), 1.05 * (2 * n + 1) + 1),
                             facecolor=SURFACE, sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.2] + [1, 0.8] * n, hspace=0.12))
    for j, d in enumerate(disps):
        r = res[d]
        ac = axes[0][j]
        ac.fill_between(r['t'], r['central'], color='#6a4ce2', alpha=0.35, linewidth=0, step='post')
        ac.plot(r['t'], r['central'], color='#6a4ce2', linewidth=0.8, drawstyle='steps-post')
        ac.set_ylim(0, cmax)
        style_axes(ac)
        ac.tick_params(labelsize=7)
        if j == 0:
            ac.set_ylabel('central\nqueue', fontsize=8)
        for g in range(n):
            ax, aq = axes[2 * g + 1][j], axes[2 * g + 2][j]
            ax.fill_between(r['t'], r['held'][:, g], color='#257de0', alpha=0.25, linewidth=0)
            ax.plot(r['t'], r['held'][:, g], color='#257de0', linewidth=0.8)
            ax.set_ylim(0, 1)
            aq.fill_between(r['t'], r['local'][:, g], color='#f47230', alpha=0.35, linewidth=0, step='post')
            aq.plot(r['t'], r['local'][:, g], color='#f47230', linewidth=0.8, drawstyle='steps-post')
            aq.set_ylim(0, qmax)
            for a_ in (ax, aq):
                style_axes(a_)
                a_.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(f'GPU {g}\nKV used', fontsize=8)
                aq.set_ylabel('queue', fontsize=8)
        ac.set_title(f'{LABEL.get(d, d)}\ncentral queue: mean {r["central"].mean():.1f}, max {r["central"].max()}',
                     loc='left', color=INK, fontsize=10.5)
        axes[-1][j].set_xlabel('simulated time (h)')
    fig.suptitle(title + f'\ntop: central queue at the dispatcher (purple, 0-{cmax:g}); per GPU: KV in use / pool '
                 f'(blue, 0-1) and local waiting calls (orange, 0-{qmax:g}); same scales in every column', x=0.01, ha='left', color=INK, fontsize=12)
    fig.subplots_adjust(top=1 - 1.3 / fig.get_figheight(), wspace=0.15)
    fig.savefig(out, dpi=120, facecolor=SURFACE, bbox_inches='tight')
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='claude_v0')
    ap.add_argument('--kv-gb', type=float, default=cs.A100_KV_GB)
    ap.add_argument('--rate', type=float, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dispatchers', nargs='+', default=list(LABEL))
    ap.add_argument('--out-dir', default='benchmark/results/cluster/timeline')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with mp.Pool(len(args.dispatchers)) as pool:
        res = dict(pool.map(run, [(args.dataset, args.kv_gb, args.rate, args.seed, d) for d in args.dispatchers]))
    res = {d: res[d] for d in args.dispatchers}
    stem = f'{args.dataset}_kv{args.kv_gb:.3g}_rate{args.rate:g}_seed{args.seed}'
    np.savez_compressed(out / f'{stem}.npz', **{f'{d}.{k}': v for d, r in res.items() for k, v in r.items()})
    plot(res, f'{DATASET_LABEL[args.dataset]}, {args.kv_gb:.3g} GB KV / GPU, rate {args.rate:g} / h / GPU, '
              f'seed {args.seed}: per-GPU timeline (sampled every {SAMPLE_S} s)', out / f'{stem}.png')
    plot_per_server(res, f'{DATASET_LABEL[args.dataset]}, {args.kv_gb:.3g} GB KV / GPU, rate {args.rate:g} / h / GPU, '
                         f'seed {args.seed}', out / f'{stem}_per_server.png')
    for d, r in res.items():
        print(f'{d:10s} held mean {r["held"].mean():.2f} | local queue mean {r["local"].mean():.2f} '
              f'| central mean {r["central"].mean():.2f} | fragmented {np.mean(r["frag_gb"] > 0):.1%} '
              f'| stranded GPUs mean {r["stranded"].mean():.2f}')


if __name__ == '__main__':
    main()
