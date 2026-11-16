"""Plot all schedulers together, one figure per SLO setup, from saved results."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .driver import LABELS, SCHEDULERS, read_completed, slo_name


def plot_comparisons(results_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter

    manifest = json.loads((results_dir / 'run.json').read_text())
    config = manifest['config']
    rows = read_completed(results_dir / 'results.csv')
    datasets = list(manifest['datasets'])
    devices, schedulers = config['devices'], config['schedulers']
    output = results_dir / 'comparisons'
    output.mkdir(exist_ok=True)
    patterns = ('-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))
    styles = dict(zip(SCHEDULERS, zip(LABELS, plt.get_cmap('tab10').colors,
                                    ('o', 's', '^', 'D', 'v', 'P'), patterns)))
    lookup = {(r['dataset'], r['scheduler'], r['ttft_scale'], r['tpot'], r['n_device']): r
              for r in rows}
    handles = [Line2D([], [], label=styles[name][0], color=styles[name][1],
                      marker=styles[name][2], linestyle=styles[name][3],
                      markerfacecolor='white', markersize=7) for name in schedulers]
    artifacts = []
    for scale in config['ttft_scale']:
        for tpot in config['tpot']:
            fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 2.65 * len(datasets)),
                                     sharex=True, squeeze=False)
            for i, dataset in enumerate(datasets):
                for j, metric in enumerate(('violation_rate', 'max_lateness')):
                    ax = axes[i, j]
                    all_values = []
                    for index, name in enumerate(schedulers):
                        label, color, marker, pattern = styles[name]
                        records = [lookup.get((dataset, name, scale, tpot, n)) for n in devices]
                        values = [r[metric] * (100 if j == 0 else 1) if r else math.nan
                                  for r in records]
                        all_values.extend(v for v in values if math.isfinite(v))
                        ax.plot(devices, values, color=color, linestyle=pattern, linewidth=1.7)
                        # Put each scheduler's markers at different measured x values.
                        # All lines retain their actual measurements, including overlaps.
                        marked = range(index, len(devices), len(schedulers))
                        ax.scatter([devices[k] for k in marked], [values[k] for k in marked],
                                   marker=marker, s=45, facecolors='white', edgecolors=color,
                                   linewidths=1.5, zorder=10)
                    ax.set_xscale('log', base=2)
                    ax.set_xticks(devices, labels=[str(n) for n in devices])
                    ax.tick_params(labelbottom=True)
                    ax.grid(alpha=0.25, linewidth=0.6)
                    if j == 0:
                        ax.set_ylim(-2, 102)
                        ax.set_ylabel('SLO violation rate (%)')
                    else:
                        ax.set_yscale('symlog', linthresh=0.05)
                        lower = min(all_values + [0]) * 1.5
                        upper = max(all_values + [0]) * 1.5
                        lower, upper = min(lower, -0.01), max(upper, 0.01)
                        ax.set_ylim(lower, upper)
                        ticks = [0.0]
                        for sign, bound in ((-1, abs(lower)), (1, upper)):
                            powers = [sign * 10.0 ** power for power in
                                      range(-1, math.ceil(math.log10(bound)) + 1)]
                            valid = [tick for tick in powers if lower <= tick <= upper]
                            ticks.extend(valid or ([sign * 0.05] if bound >= 0.05 else []))
                        ax.yaxis.set_major_locator(FixedLocator(sorted(ticks)))
                        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
                        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
                        ax.set_ylabel('Maximum lateness (s; symlog)')
                    metadata = manifest['datasets'][dataset]
                    ax.set_title(f"{dataset} · {metadata['num_requests']:,} requests · "
                                 f"arrivals: {metadata['arrival_pattern']}", fontsize=10)
                    if i == len(datasets) - 1:
                        ax.set_xlabel('Devices (round-robin)')
            fig.suptitle(f'Scheduler comparison — TTFT {scale:g}× prefill latency; '
                         f'TPOT {1000 * tpot:g} ms', fontsize=14, y=0.995)
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.975), ncol=5)
            fig.text(0.5, 0.006, 'Markers alternate across measured device counts to distinguish '
                     'overlapping curves. Lateness is linear within ±0.05 s.',
                     ha='center', fontsize=9)
            fig.tight_layout(rect=(0, 0.02, 1, 0.95))
            for extension in ('png', 'pdf'):
                path = output / f'{slo_name(scale, tpot)}.comparison.{extension}'
                fig.savefig(path, dpi=170, bbox_inches='tight')
                artifacts.append(path)
            plt.close(fig)
    with ZipFile(output / 'scheduler_comparisons.zip', 'w', ZIP_DEFLATED) as archive:
        for path in artifacts:
            archive.write(path, path.name)
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', type=Path)
    args = parser.parse_args()
    paths = plot_comparisons(args.results_dir)
    print(f'Saved {len(paths) // 2} comparison figures as PNG/PDF under '
          f'{args.results_dir / "comparisons"}')


if __name__ == '__main__':
    main()
