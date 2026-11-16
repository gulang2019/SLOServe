"""Sweep all local length traces and plot scheduler SLO metrics vs devices."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import replace
from itertools import product
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import signal
import statistics
import time
import traceback

from .dataset import DATASET_DIR, load_dataset
from .main import run_round_robin
from .perf_model import PROFILE_PATH, PerfModel


SCHEDULERS = ('slopacker', 'jitserve', 'qoserve', 'slai', 'vtc', 'serialbatch')
LABELS = ('SLOPacker', 'JITServe', 'QoServe', 'SLAI', 'VTC', 'SerialBatch')
BUDGET_KEYS = dict(zip(SCHEDULERS, (
    'max_batch_tokens', 'max_num_batched_tokens', 'chunk_size', 'token_budget', 'batch_max_tokens',
    'max_batch_tokens')))
ARRIVAL_DEFAULTS = {'sharegpt_code': 'azure_code'}
COLUMNS = ('dataset', 'arrival_pattern', 'scheduler', 'ttft_scale', 'tpot', 'n_device', 'num_requests',
           'batch_tokens', 'violation_rate', 'max_lateness', 'wall_seconds', 'status', 'error')


def discover_datasets(directory, datasets=None, arrival_pattern=None):
    lengths = {p.name.removesuffix('.requests.pkl') for p in directory.glob('*.requests.pkl')}
    arrivals = {p.name.removesuffix('.arrival.pkl') for p in directory.glob('*.arrival.pkl')}
    if not lengths or not arrivals:
        raise ValueError(f'Need request and arrival pickles in {directory}')
    selected = sorted(lengths) if datasets is None else list(dict.fromkeys(datasets))
    if set(selected) - lengths:
        raise ValueError(f'Unknown length datasets: {sorted(set(selected) - lengths)}')
    pairings = {}
    for name in selected:
        arrival = arrival_pattern or (name if name in arrivals else ARRIVAL_DEFAULTS.get(name, 'azure_chat'))
        if arrival not in arrivals and arrival_pattern is None:
            arrival = 'azure_chat' if 'azure_chat' in arrivals else sorted(arrivals)[0]
        if arrival not in arrivals:
            raise ValueError(f'Arrival trace {arrival!r} is unavailable')
        pairings[name] = arrival
    return pairings


def scheduler_options(name, batch_tokens, max_num_seqs, perf_model, overrides):
    options = {BUDGET_KEYS[name]: batch_tokens}
    options['running_max_req_size' if name == 'vtc' else 'max_num_seqs'] = max_num_seqs
    if name == 'slopacker':
        if 'hardware_params' not in overrides:
            options['hardware_params'] = perf_model.to_legacy_hardware_params()
    if name == 'serialbatch':
        options['coefficients'] = perf_model.coefficients
    options.update(overrides)
    return options


def slo_name(ttft_scale, tpot):
    return f'ttft_{ttft_scale}_tpot_{tpot}'


def result_key(row):
    return (row['dataset'], row['arrival_pattern'], row['scheduler'],
            float(row['ttft_scale']), float(row['tpot']), int(row['n_device']))


def read_completed(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    completed = {}
    for row in rows:
        if row.get('status') != 'ok':
            continue
        for key in ('ttft_scale', 'tpot', 'violation_rate', 'max_lateness', 'wall_seconds'):
            row[key] = float(row[key])
        for key in ('n_device', 'num_requests', 'batch_tokens'):
            row[key] = int(row[key])
        row['error'] = row['error'] or ''
        completed[result_key(row)] = row
    return list(completed.values())


def check_resume(args):
    previous = json.loads((args.output_dir / 'run.json').read_text())['config']
    paths = {'dataset_dir', 'profile_path', 'scheduler_config'}
    for key in ('dataset_dir', 'datasets', 'arrival_pattern', 'schedulers', 'devices',
                'num_requests', 'batch_tokens', 'max_num_seqs', 'ttft_scale', 'tpot',
                'model', 'hardware', 'parallel_config', 'profile_path', 'scheduler_config'):
        old, new = previous[key], getattr(args, key)
        if key in paths:
            old = str(Path(old).resolve()) if old is not None else None
            new = str(Path(new).resolve()) if new is not None else None
        if old != new:
            raise ValueError(f'Cannot resume with changed {key}: {old!r} -> {new!r}')


def estimate_seconds(job, completed, datasets):
    same = [r['wall_seconds'] for r in completed if r['dataset'] == job['dataset']
            and r['scheduler'] == job['scheduler'] and r['n_device'] == job['n_device']]
    if same:
        return statistics.median(same)
    # Transfer measured seconds/token from the same scheduler/device count.
    # This also puts short, previously unseen workloads ahead of long ones.
    comparable = [r for r in completed if r['scheduler'] == job['scheduler']
                  and r['n_device'] == job['n_device']]
    if not comparable:
        comparable = [r for r in completed if r['scheduler'] == job['scheduler']]
    rates = [r['wall_seconds'] / datasets[r['dataset']]['output_tokens']
             for r in comparable if datasets[r['dataset']]['output_tokens']]
    tokens = datasets[job['dataset']]['output_tokens']
    return tokens * statistics.median(rates) if rates else float(tokens)


def _init_worker(args, datasets, overrides):
    global _worker_args, _worker_datasets, _worker_overrides
    _worker_args, _worker_datasets, _worker_overrides = args, datasets, overrides


def _run_job(job):
    args = _worker_args
    data = _worker_datasets[job['dataset']]
    row = {key: value for key, value in job.items() if key != 'estimated_seconds'}
    log_dir = args.output_dir / 'logs'
    if len(args.ttft_scale) * len(args.tpot) > 1:
        log_dir /= slo_name(row['ttft_scale'], row['tpot'])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{row['dataset']}.{row['scheduler']}.{row['n_device']}.log"
    print(f"START pid={os.getpid()} {row['dataset']} {row['scheduler']} "
          f"TTFT={row['ttft_scale']:g}× TPOT={row['tpot']:g}s devices={row['n_device']} "
          f"estimate={job['estimated_seconds']:.1f}s", flush=True)
    started = time.perf_counter()
    if not row['error']:
        try:
            perf = data['perf']
            options = scheduler_options(row['scheduler'], data['budget'], args.max_num_seqs,
                                        perf, _worker_overrides.get(row['scheduler'], {}))
            row['batch_tokens'] = options[BUDGET_KEYS[row['scheduler']]]
            requests = [replace(req, ttft=row['ttft_scale'] * req.ttft, tpot=row['tpot'])
                        for req in data['requests']]
            with native_log(log_path):
                row.update(run_round_robin(requests, row['n_device'], row['scheduler'], options, perf))
            row.update(status='ok', error='')
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            with log_path.open('a') as log:
                traceback.print_exc(file=log)
    row['wall_seconds'] = time.perf_counter() - started
    return row


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def job_results(args, datasets, overrides, jobs):
    if args.workers == 1 or not jobs:
        _init_worker(args, datasets, overrides)
        yield map(_run_job, jobs)
    else:
        previous = signal.signal(signal.SIGTERM, _terminate)
        try:
            with multiprocessing.get_context('spawn').Pool(
                    args.workers, initializer=_init_worker,
                    initargs=(args, datasets, overrides)) as pool:
                yield pool.imap_unordered(_run_job, jobs, chunksize=1)
        finally:
            signal.signal(signal.SIGTERM, previous)


@contextmanager
def native_log(path):
    """Capture C++ and Python output inside an isolated worker process."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(fd) for fd in (1, 2)]
    try:
        with path.open('w') as stream:
            for fd in (1, 2):
                os.dup2(stream.fileno(), fd)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, original in zip((1, 2), saved):
            os.dup2(original, fd)
            os.close(original)


def plot_results(rows, output_dir, devices, schedulers, pairings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lookup = {(r['dataset'], r['scheduler'], r['n_device']): r for r in rows}
    styles = {name: (label, color, marker) for name, label, color, marker in zip(
        SCHEDULERS, LABELS, plt.get_cmap('tab10').colors, ('o', 's', '^', 'D', 'v', 'P'))}
    metrics = {'violation_rate': ('SLO violation rate (%)', 100),
               'max_lateness': ('Maximum lateness (s)', 1)}

    def draw(ax, dataset, metric):
        ylabel, scale = metrics[metric]
        for name in schedulers:
            label, color, marker = styles[name]
            values = []
            for device in devices:
                row = lookup.get((dataset, name, device))
                values.append(row[metric] * scale if row and row['status'] == 'ok' else math.nan)
            ax.plot(devices, values, label=label, color=color, marker=marker, linewidth=1.6)
        ax.set_xscale('log', base=2)
        ax.set_xticks(devices, labels=[str(n) for n in devices])
        ax.set_xlabel('# devices (round-robin)')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        if metric == 'violation_rate':
            ax.set_ylim(-1, 101)
        else:
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        samples = [r for r in rows if r['dataset'] == dataset]
        count = max((r['num_requests'] for r in samples), default=0)
        title = f'{dataset}\narrival={pairings[dataset]}, n={count}'
        if samples and 'ttft_scale' in samples[0]:
            title += f"\nTTFT={samples[0]['ttft_scale']:g}× prefill, TPOT={1000 * samples[0]['tpot']:g} ms"
        ax.set_title(title, fontsize=10)
        failures = sum(r['status'] != 'ok' for r in samples)
        if failures:
            ax.text(0.03, 0.04, f'{failures} failed runs; see results.csv', transform=ax.transAxes,
                    color='firebrick', fontsize=8)

    def save(fig, stem, axes):
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=len(schedulers))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        for extension in ('png', 'pdf'):
            fig.savefig(output_dir / f'{stem}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(fig)

    for dataset in pairings:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, metrics):
            draw(ax, dataset, metric)
        save(fig, f'{dataset}.comparison', list(axes))
    columns = min(3, len(pairings))
    for metric in metrics:
        fig, axes = plt.subplots(math.ceil(len(pairings) / columns), columns,
                                 figsize=(5 * columns, 3.6 * math.ceil(len(pairings) / columns)), squeeze=False)
        flat = list(axes.flat)
        for ax, dataset in zip(flat, pairings):
            draw(ax, dataset, metric)
        for ax in flat[len(pairings):]:
            ax.set_visible(False)
        save(fig, f'{metric}_vs_devices', flat)


def sweep(args, pairings, overrides):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    setups = list(product(args.ttft_scale, args.tpot))
    manifest = {'routing': 'round_robin', 'config': vars(args), 'datasets': {},
                'slo_setups': [dict(ttft_scale=scale, tpot=tpot,
                    plot_dir=slo_name(scale, tpot) if len(setups) > 1 else '.')
                    for scale, tpot in setups]}
    rows = read_completed(output / 'results.csv') if args.resume else []
    completed = {result_key(row) for row in rows}
    datasets, pending = {}, []
    total = len(pairings) * len(args.schedulers) * len(setups) * len(args.devices)
    print(f'Matrix: {len(args.schedulers)} schedulers × {len(pairings)} datasets × '
          f'{len(setups)} SLO setups × {len(args.devices)} device counts = {total} runs', flush=True)
    for dataset, arrival in pairings.items():
        prepared, error, budget, perf = [], '', args.batch_tokens, None
        try:
            perf = PerfModel(args.hardware, args.model, args.parallel_config,
                             task=dataset, profile_path=args.profile_path)
            prepared = load_dataset(dataset, arrival, perf_model=perf,
                ttft_scale=1.0, tpot=args.tpot[0], dataset_dir=args.dataset_dir,
                max_requests=args.num_requests or None)
            if not prepared:
                raise ValueError('No paired requests')
            # VTC needs its longest uncached prompt to fit without chunking.
            budget = max(budget, max(r.context_len - (r.cached_len or 0) for r in prepared))
            manifest['datasets'][dataset] = dict(arrival_pattern=arrival, num_requests=len(prepared),
                batch_tokens=budget, coefficients=perf.coefficients, scheduler_kwargs={})
            for name in args.schedulers:
                try:
                    manifest['datasets'][dataset]['scheduler_kwargs'][name] = scheduler_options(
                        name, budget, args.max_num_seqs, perf, overrides.get(name, {}))
                except Exception:
                    pass  # Record this scheduler's configuration error per job.
            print(f'{dataset}: arrivals={arrival}, requests={len(prepared)}, batch tokens={budget}', flush=True)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            manifest['datasets'][dataset] = dict(arrival_pattern=arrival, error=error)
        datasets[dataset] = dict(perf=perf, requests=prepared, budget=budget,
                                 output_tokens=sum(req.output_len for req in prepared))
        for scale, tpot in setups:
            for device in args.devices:
                for name in args.schedulers:
                    row = dict(dataset=dataset, arrival_pattern=arrival, scheduler=name,
                               ttft_scale=scale, tpot=tpot, n_device=device,
                               num_requests=len(prepared), batch_tokens=budget, violation_rate=None,
                               max_lateness=None, wall_seconds=0, status='error', error=error)
                    if result_key(row) not in completed:
                        pending.append(row)
    for job in pending:
        job['estimated_seconds'] = estimate_seconds(job, rows, datasets)
    if args.shortest_first:
        pending.sort(key=lambda job: job['estimated_seconds'])
    with (output / 'queue.csv').open('w', newline='') as stream:
        keys = ['dataset', 'scheduler', 'ttft_scale', 'tpot', 'n_device', 'estimated_seconds']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(pending)
    manifest['resumed_completed'] = len(rows)
    manifest['pending_jobs'] = len(pending)
    (output / 'run.json').write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False) + '\n')
    print(f'Keeping {len(rows)} completed runs; {len(pending)} pending; workers={args.workers}; '
          f"order={'shortest-first' if args.shortest_first else 'matrix'}", flush=True)
    checkpoint = output / 'results.csv.tmp'
    with checkpoint.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    checkpoint.replace(output / 'results.csv')
    with (output / 'results.csv').open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        with job_results(args, datasets, overrides, pending) as results:
            for row in results:
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                summary = (f"SLO={100 * row['violation_rate']:.2f}%, max lateness={row['max_lateness']:.6g}s"
                           if row['status'] == 'ok' else row['error'])
                print(f"[{len(rows)}/{total}] {row['dataset']} {row['scheduler']} "
                      f"TTFT={row['ttft_scale']:g}× TPOT={row['tpot']:g}s "
                      f"devices={row['n_device']}: {summary}", flush=True)
    for scale, tpot in setups:
        plot_dir = output / slo_name(scale, tpot) if len(setups) > 1 else output
        plot_dir.mkdir(exist_ok=True)
        selected = [r for r in rows if r['ttft_scale'] == scale and r['tpot'] == tpot]
        plot_results(selected, plot_dir, args.devices, args.schedulers, pairings)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset-dir', type=Path, default=DATASET_DIR)
    parser.add_argument('--datasets', nargs='+', help='Length patterns; omitted means every local requests pickle')
    parser.add_argument('--arrival-pattern', help='Override the automatic arrival pairing for every dataset')
    parser.add_argument('--schedulers', nargs='+', choices=SCHEDULERS, default=list(SCHEDULERS))
    parser.add_argument('--devices', nargs='+', type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument('--num-requests', type=int, default=1000, help='Maximum paired prefix per dataset; 0 means all')
    parser.add_argument('--batch-tokens', type=int, default=4096, help='Common minimum budget, raised to fit VTC prefills')
    parser.add_argument('--max-num-seqs', type=int, default=256)
    parser.add_argument('--ttft-scale', nargs='+', type=float, default=[5.0],
                        help='TTFT multipliers of isolated prefill latency; crossed with every TPOT')
    parser.add_argument('--tpot', nargs='+', type=float, default=[0.05],
                        help='TPOT budgets in seconds; crossed with every TTFT multiplier')
    parser.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--hardware', default='legacy')
    parser.add_argument('--parallel-config', default='legacy')
    parser.add_argument('--profile-path', type=Path, default=PROFILE_PATH)
    parser.add_argument('--scheduler-config', type=Path, help='JSON mapping scheduler names to kwarg overrides')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--workers', type=int, default=1, help='Independent worker processes')
    parser.add_argument('--resume', action='store_true', help='Keep successful CSV results and run only missing/failed jobs')
    parser.add_argument('--shortest-first', action='store_true', help='Order pending jobs by measured or token-scaled runtime')
    parser.add_argument('--list-datasets', action='store_true', help='Print pairings without executing simulations')
    args = parser.parse_args(argv)
    if min(args.devices + [args.batch_tokens, args.max_num_seqs, args.workers]) < 1 or args.num_requests < 0:
        parser.error('Devices and batch limits must be positive; num-requests must be nonnegative')
    if not all(math.isfinite(v) and v > 0 for v in args.ttft_scale + args.tpot):
        parser.error('ttft-scale and tpot must be finite and positive')
    args.devices = sorted(set(args.devices))
    args.schedulers = list(dict.fromkeys(args.schedulers))
    args.ttft_scale = list(dict.fromkeys(args.ttft_scale))
    args.tpot = list(dict.fromkeys(args.tpot))
    try:
        pairings = discover_datasets(args.dataset_dir, args.datasets, args.arrival_pattern)
        if args.list_datasets:
            for dataset, arrival in pairings.items():
                print(f'{dataset}: {arrival}')
            return 0
        if args.resume:
            check_resume(args)
        overrides = json.loads(args.scheduler_config.read_text()) if args.scheduler_config else {}
        if not isinstance(overrides, dict) or set(overrides) - set(SCHEDULERS) or not all(isinstance(v, dict) for v in overrides.values()):
            parser.error('scheduler-config must map known scheduler names to kwarg objects')
        import numpy
        import matplotlib
        if 'slopacker' in args.schedulers:
            from .scheduler.slopacker_adaptor import load_cpp
            load_cpp()
        if 'serialbatch' in args.schedulers:
            from .scheduler.serialbatch_adaptor import load_cpp
            load_cpp()
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    rows = sweep(args, pairings, overrides)
    failures = sum(row['status'] != 'ok' for row in rows)
    print(f"Saved results and plots to {args.output_dir.resolve()}; {len(rows) - failures}/{len(rows)} runs succeeded.")
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
