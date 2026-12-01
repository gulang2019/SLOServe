# Simulation scheduler adapters

For the KV-memory and routing policy simulator on coding-agent traces (TraceLab),
including dataset setup, see [docs/memory_routing.md](docs/memory_routing.md).

The adapters execute the scheduling code checked into `3rdparty/` (JITServe,
QoServe, SLAI, VTC) and the SLOPacker C++ planner in `csrc/`. Model execution is
replaced by the simulator's latency model. They require Python 3.10+ and NumPy;
the GPU serving frameworks do not need to be installed.

## Sweep all datasets

```sh
./benchmark/run.sh
```

This discovers every local length dataset (currently 11), compares all five
schedulers, and sweeps 1, 2, 4, 8, and 16 devices. By default it uses up to the
first 1,000 paired requests per dataset. It requires NumPy, matplotlib, and a
`SLOsServe_C` extension matching the chosen Python interpreter. Set `PYTHON` to
select your environment; `--help` lists the options.

```sh
# Inspect the length/arrival pairings without running simulations.
./benchmark/run.sh --list-datasets

# Full evaluation: schedulers × datasets × SLO setups × device counts.
./benchmark/run.sh \
  --num-requests 0 \
  --ttft-scale 2 5 10 \
  --tpot 0.025 0.05 0.1 \
  --devices 1 2 4 8 16 32 64 \
  --output-dir benchmark/results/full

# Resume the same matrix with eight workers, shortest estimated jobs first.
# Keep the original dataset, SLO, device, and request-limit arguments.
./benchmark/run.sh \
  --num-requests 0 --ttft-scale 2 5 10 --tpot 0.025 0.05 0.1 \
  --devices 1 2 4 8 16 32 64 --output-dir benchmark/results/full \
  --resume --workers 8 --shortest-first

# A short run or selected workloads.
./benchmark/run.sh --num-requests 20 --devices 1 2 --output-dir benchmark/results/smoke
./benchmark/run.sh --datasets azure_chat reasoning --ttft-scale 5 --tpot 0.05
```

`--ttft-scale` and `--tpot` accept lists and sweep their Cartesian product.
The full evaluation example uses 9 SLO setups: TTFT of 2×, 5×, or 10× isolated
prefill latency, each combined with TPOT of 25, 50, or 100 ms. With all 5
schedulers, 11 datasets, and 7 device counts, it runs 3,465 configurations.
`--num-requests 0` uses the entire common length/arrival prefix of each dataset;
omit it to retain the 1,000-request limit. These SLO lists are example choices;
defaults remain one setup (TTFT 5×, TPOT 50 ms).

`--workers N` runs independent configurations in separate processes (default 1).
`--resume` preserves successful results and retries missing or failed jobs; the
experiment arguments must match `run.json`. Completed jobs and their native logs
are not rerun. Only the parent writes `results.csv`, flushing each completion.
`--shortest-first` sorts the pending queue by prior timings for the same dataset,
scheduler, and device count. Unmeasured jobs use output-token-scaled timings from
other datasets. This is an estimated order, not a guarantee of actual runtime.
`queue.csv` records pending jobs in submission order and their estimated seconds.

Matching arrival traces are used where present. Length-only `sharegpt_code`
uses `azure_code`; the other length-only datasets use `azure_chat`. The selected
pairings are printed and recorded. `--arrival-pattern` overrides them uniformly.
`--dataset-dir`, `--model`, and `--profile-path` select other inputs.

Results go under `benchmark/results/` by default:

- `violation_rate_vs_devices.png` / `.pdf`: all datasets, violation rate in percent.
- `max_lateness_vs_devices.png` / `.pdf`: all datasets, maximum lateness in seconds.
- `<dataset>.comparison.png` / `.pdf`: a two-panel comparison for each dataset.
- `results.csv`: every scheduler/dataset/SLO/device result, `ttft_scale`, `tpot`
  (seconds), sample count, actual token cap,
  wall time, and success/error status, flushed after each run.
- `run.json`: SLO setups, model coefficients, trace pairings, and scheduler settings.
- `logs/`: native output and failures for individual runs.

For multiple SLO setups, the PNG/PDF files are grouped into subdirectories such
as `ttft_5.0_tpot_0.05/`, with the SLO shown in each plot. Logs are grouped by the
same setup names under `logs/`. `results.csv` contains the entire matrix and
`run.json` records each setup's plot directory. Traces are read once per dataset;
the same lengths and arrivals are reused with fresh SLO budgets for each setup.

To plot every scheduler together in one figure per SLO setup from saved results:

```sh
python -m benchmark.plot_comparisons benchmark/results/full_5000
```

This writes nine figures for the example sweep under `comparisons/`, as PNG and
PDF, plus `scheduler_comparisons.zip`. Each dataset occupies a row with violation
rate and maximum lateness side by side. Line styles and alternating markers at
measured device counts distinguish coincident curves. Maximum lateness uses a
symmetric logarithmic axis with a linear region within ±0.05 seconds.

Negative maximum lateness is retained: it represents remaining deadline slack.
Failed runs produce gaps in curves and a nonzero exit status, rather than zeros.
For N devices, requests are assigned by index modulo N. Device j runs
`requests[j::N]`, keeping the original timestamps and SLOs. Devices are simulated
in order, each with a fresh clock and scheduler. The reported violation rate is
total violated requests divided by total requests, and maximum lateness is the
maximum across devices. Empty devices contribute no samples. The request limit
applies to the whole trace before routing, not separately to each device.

The default minimum token cap is 4,096 and sequence limit is 256. For each dataset,
the shared token cap is raised to its longest uncached prompt so VTC can execute
non-chunked prefills. All five schedulers receive that cap. These values and any
explicit overrides are saved; `--batch-tokens` and `--max-num-seqs` adjust them.
`--scheduler-config path.json` accepts per-scheduler kwargs, for example
`{"jitserve": {"schedule_interval": 10}}`.

```python
from benchmark.main import run
from benchmark.perf_model import PerfModel
from benchmark.scheduler import create_scheduler
from benchmark.struct import Clock, Request

clock = Clock()
scheduler = create_scheduler(clock, "qoserve", {
    "chunk_size": 512,
    "max_num_seqs": 256,
})
requests = [Request(
    arrival=0.0, cached_len=0, context_len=1024, output_len=32,
    ttft=1.0, tpot=0.05,
)]

latency_model = PerfModel(
    hardware="legacy", model="Qwen/Qwen2.5-7B-Instruct", parallel_config="legacy",
)

stats = run(clock, requests, scheduler, latency_model)
```

## Dataset loading

`load_dataset()` reads `<length_pattern>.requests.pkl` and
`<arrival_pattern>.arrival.pkl` from `assets/datasets/`, independently of the
working directory. Lengths and arrivals can come from different traces:

```python
from benchmark.dataset import load_dataset
from benchmark.main import run_round_robin

requests = load_dataset(
    "sharegpt_chat", "azure_chat", (0, 1000),
    perf_model=latency_model, ttft_scale=5.0, tpot=0.05,
)
stats = run_round_robin(requests, 4, "qoserve", {"chunk_size": 512}, latency_model)
```

`request_range` is a half-open index slice applied to both sources. `None` uses
their common available prefix. Explicit out-of-range bounds raise an error;
records are not repeated to fill a shorter trace. `max_requests` optionally caps
the common prefix without requiring explicit bounds. Simultaneous arrivals keep
their order. The selected timestamps become
`timestamp - first_selected_timestamp`, preserving all arrival intervals.
`load_dataset()` returns the chronological trace; device routing is handled by
`run_round_robin()` and `BenchmarkConfig.n_device` (a positive integer, or `None`
for one device). For N devices, the interval between consecutive arrivals on a
device is the sum of N original intervals. Timestamps are not stretched.

Each request's TTFT budget is
`ttft_scale * perf_model([(cached_len, context_len - cached_len)])`.
`BenchmarkConfig.ttft_scale` defaults to 5 and `tpot` to 0.05 seconds. Routing
does not change these SLO budgets. The model is created before loading
the requests, so the same profile determines standalone TTFT and batch execution.

The loader preserves `input_length` as the full context and `cached_length` as
its already-computed prefix. DeepSeek-R1 adds `thinking_length` to the answer
length; `reasoning` already includes thinking in `output_length`, so it is not
added again. Client IDs are preserved when supplied, otherwise zero; sessions
are not implicitly treated as separate clients or execution dependencies.

Only numeric metadata is retained. The reader discards prompt/answer text and
stops bounded slices at serialized list-chunk boundaries, so selecting a small
prefix does not load the entire multi-GB ShareGPT or DeepSeek file. No tokenizer,
serving stack, downloads, or extra on-disk caches are needed. `dataset_dir` can
select another directory containing the same serialized asset types.

## Performance model

Batch latency in seconds is

```text
T = a + sum_i(g + b*c_i + d*p_i + e*c_i*p_i + f*c_i^2)
```

`c_i` is currently scheduled input tokens, `p_i` is the computed prefix before
execution, `a` is a per-batch constant, and `g` is a per-request constant. An empty
batch takes zero time. All scheduled requests must have positive current tokens.

Edit `benchmark/perf_model.json` to configure the coefficients. Its structure is
`model -> task -> {a, b, d, e, f, g}`, with all times in seconds. The included
profiles preserve the existing linear models with `e=f=0` and the per-step cost
folded into `a`.

For example, the Qwen default is:

```json
{
  "a": 0.014, "b": 0.000051, "d": 0.00000008,
  "e": 0.0, "f": 0.0, "g": 0.0000169
}
```

Pass `task="azure_chat_23"`, etc., to select a task-specific profile. Unknown
tasks use the model default; unknown models use the global default. `main()`
uses `length_pattern` as the task unless overridden in `perf_model_kwargs`.
The loader reads only this JSON file; there are no Python defaults or asset
registry overrides. An optional `profile_path` selects a different JSON file.

Hardware and parallel configuration remain experiment labels because the
original profiles have no calibration metadata for these dimensions.

For `slopacker`, `main()` supplies the same linear profile to the C++ planner
when `scheduler_kwargs.hardware_params` is omitted. Nonzero `e` or `f` requires
an explicit separate planner profile, since the current native predictor is
linear. The public scheduling interface is unchanged.

## Runtime contract

- Call `add_request(req_id, req)` once, when the request has arrived.
- `schedule()` returns `Batch(n_scheduled_tokens=[(req_id, n), ...])`. Each ID
  occurs once, and `n` counts forward-pass input positions, not sampled outputs.
- Advance `clock.now` by the simulated batch duration, then call
  `on_batch_complete(batch, start, end)` exactly once. A second scheduling call
  before completion is an error. Adapters update their native state; the simulator
  separately updates its request history.
- Prefill completion produces the first output token. Every subsequent decode
  executes one input token and produces one output. Total scheduled work is
  `context_len + output_len - 1 - cached_len`.
- `cached_len=None` means zero. A cached prefix is part of `context_len` and must
  leave at least the final prompt token to execute: `0 <= cached_len < context_len`.
- Supply requests in arrival order. Durations must be finite and positive.
- KV capacity is unlimited. Policy-driven JITServe swaps preserve progress and
  cost zero time. There is no GPU execution, physical KV allocation, or memory
  pressure. Timing and token/sequence batch limits still affect decisions.
- Valid requests stay eligible until completion. There is no rejected queue.
  QoServe relegation remains native lower-priority work. JITServe timeout and
  idle-abort dropping are disabled. SLOPacker plans all active requests without
  admission filtering, even when `last_feasible` is false. Unexpected native
  ignores and stalled scheduling raise errors.

## Configuration and SLO mapping

All TTFT/TPOT fields are duration budgets in seconds; arrival and batch timestamps
share the simulation clock. Evaluation uses the original cumulative token
deadlines, `arrival + ttft + (output_index - 1) * tpot`. Native policies retain
their own deadline/priority semantics; they are not forced to optimize this exact
evaluation metric.

| Name | Important kwargs | Native policy input |
| --- | --- | --- |
| `qoserve` | `chunk_size=512`, `max_num_seqs=256`, `scheduler_type="deadline"`, `hybrid_prioritization_param=0.008` | Interactive tier, per-request TTFT and TPOT; batch predictor and initial prefill throughput from `perf_model` when given (`main()` passes it), otherwise the native hard-coded profile; dynamic chunks up to 2552 tokens regardless of `chunk_size` |
| `slai` | `token_budget=512`, `max_num_seqs=256`, `fcfs=False`, `limit_total_decodes`, offset settings | Per-request TTFT/TPOT; measured batch durations; native FCFS/SPF ordering |
| `vtc` | `batch_max_tokens=4096`, `running_max_req_size=256`, `max_wait_tokens=10`, `fair_weights={client_id: weight}`, `cost_func="linear"`, `input_price=1`, `output_price=2` | Client identity and weighted service; no deadline awareness |
| `jitserve` | `max_num_batched_tokens=512`, `max_num_seqs=256`, `schedule_interval=50`, GMAX/fairness settings, `output_len_pred=128`, `oracle=False` | Latency-type requests, per-request TTFT/TPOT, predicted lengths and measured iteration times |
| `slopacker` | **Required:** `hardware_params=[k_tokens, k_requests, k_past, k_steps, intercept]`; `max_batch_tokens=4096`, `max_num_seqs=256`, `output_len_pred=128`, `oracle=False` | Absolute first-token deadline, computed prefix and predicted output length; one TPOT class (the tightest seen), as in production |

`Request.client_id` defaults to zero; set different IDs to exercise multi-client
fairness. `Request.predicted_output_len` is an optional prediction used by
JITServe and SLOPacker. Otherwise they use `output_len_pred`, independently of the
true `output_len`. Predictions extend as decoding reaches their bound. Use
`oracle=True` explicitly to expose true lengths. Requests are otherwise all
latency-sensitive; mixed TTLT/collective workloads are not implemented.

VTC retains non-chunked prefills and separate decode batches, following its router's
admission cadence. Each uncached prompt must fit `batch_max_tokens`; otherwise
`add_request()` raises instead of leaving it permanently queued. Input service
is charged on the uncached prompt, and output service once per emitted token.
The profile-cost option uses the native built-in service-cost function.

SLOPacker requires an extension compiled for the running Python interpreter:

```sh
python -m pip install pybind11
cd csrc
python setup.py build_ext --inplace
```

Use calibrated coefficients, in seconds. The token coefficient must be positive.
The adapter loads a normally installed `SLOsServe_C` or the matching binary in
`csrc/`. Batch construction mirrors production `BatchPlanner._refresh_fast`
(`SLOsServe/router/adm_ctrl.py`): the C++ EDF simulation (`adm_ctrl`) decides
whether all active SLOs are still feasible. If so, the batch is sized to end at
the earliest next-token deadline and filled in EDF order, accounting for the
per-request and past-token cost terms. If not (`last_feasible` is false), it
drains a full `max_batch_tokens` batch in EDF order. It replans after every
completion and does not substitute another policy when the extension is missing.

## Source integration

Each Python adapter loads native modules with a private dependency map and virtual
`time` module. QoServe and SLAI can coexist despite both using the `sarathi`
namespace. Real `time` functions and installed framework modules are unchanged.
Native sequences and queues are reused where possible; JITServe uses minimal
sequence/cache runtime objects around its native vLLM scheduler and GMAX policy.

Small compatibility fixes live at the adapter boundary:

- QoServe's random tiers are replaced by benchmark SLOs, with a per-request TPOT
  bridge. Its batch-time predictor is replaced by the simulation profile when
  `perf_model` is given, and the adapter enforces
  `max_num_seqs` when the native intake loop would exceed it.
- SLAI gets deterministic sequence-ID tie-breaking for equal heap keys.
- JITServe's swapped-prefill call omits a token-count argument in this checkout;
  the adapter supplies the already-planned count. Adaptive sequence limits are
  floored at one, and completed goodput is credited at simulated completion.
- VTC output service is charged exactly once per emitted token, including the
  first/final tokens, rather than reproducing the router's conditional duplicate
  accounting on completion.
- C++ `time_to_batch` returns zero when the time budget exactly equals fixed
  overhead, so infeasible work can be served without a debug-build assertion.

## Validation

```sh
python -m unittest discover -s tests -p test_benchmark_adaptors.py -v
# Or, if pytest is installed:
python -m pytest tests/test_benchmark_adaptors.py -q
```

Tests execute native policies and cover arrivals, cached/chunked work, completion
feedback, deadline relegation, fairness, swap/resume, prediction isolation, and
infeasible SLOPacker work. C++ cases skip when no compatible extension is available;
build/install it to validate all five adapters.
