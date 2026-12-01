# Memory and routing policy simulator (coding-agent workloads)

A discrete-event simulator for LLM serving when the GPU is bound by KV-cache memory.
Coding-agent sessions from TraceLab are replayed with closed-loop timing.
It compares **memory policies**, which decide which requests hold KV on one GPU, and
**routing policies**, which decide which GPU a request goes to. Batching uses one simple
greedy scheduler. The SLO-aware schedulers are documented in `benchmark/README.md` and
are not used here.

## Setup

```sh
pip install numpy scipy matplotlib     # scipy is only needed by turn_packing.py
./benchmark/prepare_tracelab.sh        # TraceLab v0.0.1 trace, 52 MB, sha256-checked
python -m unittest tests.test_benchmark_memsim tests.test_benchmark_tracelab
```

`prepare_tracelab.sh` downloads `syfi_coding_trace.jsonl.gz` from the
[TraceLab](https://github.com/uw-syfi/TraceLab) `v0.0.1` release into
`assets/datasets/tracelab/`, where `benchmark/tracelab.py` looks by default
(`load_tracelab(path=...)` reads another location). To download it by hand:

```sh
mkdir -p assets/datasets/tracelab
curl -L --fail -o assets/datasets/tracelab/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
echo "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b  assets/datasets/tracelab/syfi_coding_trace.jsonl.gz" | sha256sum -c
```

The trace is released by the TraceLab authors under CC BY 4.0. It is not stored in this repository.
No GPU, tokenizer, or serving framework is needed. Only the trace and the profiled performance model
are used.

## Code map

| File | Role |
|---|---|
| `tracelab.py` | Loader. It splits sessions at human waits over 300 s and rebuilds prompt structure and block hashes from token counts. The result is closed-loop request chains (`Request.next_req`). Codex and Claude v0 are supported. |
| `struct.py` | `Request`, `RequestInstance` (progress, preemption, resubmission), `Batch`, `Clock`. |
| `memory.py` | `PagedKVCache`: paged GPU KV with a hashed prefix cache and LRU eviction. It has an infinite write-through CPU tier and a CPU→GPU link (`Link`). `MemManager` is the policy interface (`admit`, `allocate`). |
| `policies.py` | Memory policies `POLICIES = {fcfs, srpt, lmf, joint}`. Each specializes admission and decode-time allocation, including preemption. |
| `scheduler/greedy.py` | Greedy throughput batching. It supports partial completion and preemption. `scheduler/base.py` defines the contract. |
| `perf_model.py`, `perf_model.json` | Batch latency model. The study uses `Qwen/Qwen2.5-7B-Instruct@A100-80GB`, measured and fitted in `profiling/` (see `profiling/README.md`). |
| `main.py` | `run(...)` is the single-GPU loop. `Engine`, `run_event_loop` and the dispatchers are the multi-GPU event loop. `turn_stats` and `summarize` compute metrics. |
| `mem_sweep.py` | Memory-policy sweep on one GPU: dataset × policy × KV size × concurrency × seed. |
| `cluster_sweep.py` | Routing sweep on N GPUs: dataset × KV per GPU × arrival rate × dispatcher × seed. |
| `turn_packing.py` | Offline MILP packing bound for turns in a fixed KV budget (needs scipy). |
| `measured_reference.py` | Recorded (production) turn latencies from the trace, used as a reference line. |
| `plot_*.py` | Figures for the sweeps, timelines, and workload characterization. |

Modelling assumptions, reconstruction rules, and open concerns are in `docs/tracelab.md`.

### Memory policies (`policies.py`)

The main loop calls `policy.admit(waiting, running)` for arrived, unadmitted, or preempted
requests. This allocates prompt KV and may preempt running requests, or start a CPU→GPU load.
After `scheduler.schedule()`, `policy.allocate(batch, running)` trims the batch to the KV that
can grow and may preempt. Preempted requests free their blocks, which stay cached until evicted.
They are resubmitted with prompt plus delivered output.

| Policy | Key (lower runs first; at admission and when a request cannot grow, preempt running requests with a strictly larger key, largest first) |
|---|---|
| `fcfs` | Arrival order with head-of-line blocking. Never preempts to admit; on out-of-memory it preempts the newest running request. |
| `srpt` | Remaining GPU time of the current turn (oracle lengths; tool waits excluded). |
| `lmf` | Memory footprint (full sequence length). The largest is preempted first. |
| `joint` | Footprint × remaining turn time. |

### Routing policies (`main.py`, `cluster_sweep.DISPATCHERS`)

Engines report `EngineState` after each batch: queue length, queued prefill tokens, and
unpromised KV tokens. All engines share one host KV tier. Each engine has its own CPU→GPU link.

| Name | Dispatcher |
|---|---|
| `rr` | `RRDispatcher`: round robin per request. |
| `session` | `SessionCentricDispatcher`: sticky per session; new sessions go round robin. |
| `wf_*` | `PullBasedDispatcher(fitting_policy='worst_fit')`: hold requests centrally and place each on the engine with the most free KV. |
| `swf_*` | `sticky_worst_fit`: like `wf_*`, but prefer the session's previous engine when it fits. |

The suffix selects the pull order: `fcfs`, `smf` (smallest memory), `sjf` (shortest estimated
solo time), or `joint` (memory × time). `first_fit` and `best_fit` are also available.

## Running

```sh
# Memory policies on one A100 (Qwen2.5-7B, 61.8 GB KV pool); resumable JSON lines
python -m benchmark.mem_sweep --out benchmark/results/mem_sweep/a100.jsonl --workers 24
python -m benchmark.plot_mem_sweep benchmark/results/mem_sweep/a100.jsonl --out-dir benchmark/results/mem_sweep

# Routing on 8 GPUs, Poisson session arrivals, FCFS memory policy per engine
python -m benchmark.cluster_sweep --out benchmark/results/cluster/sweep.jsonl --workers 24
python -m benchmark.plot_cluster_sweep benchmark/results/cluster/sweep.jsonl
```

Use `--limit` (mem_sweep) or `--datasets/--kv-gb/--dispatchers/--rates/--seeds`
(cluster_sweep) for smaller runs. The headline metric is human-visible **turn latency**:
from the user message to the last output of the turn, with recorded tool waits included.
Both mean and P99 are reported.

Minimal single-GPU run (the wiring of `mem_sweep.run_job`):

```python
from benchmark.main import run
from benchmark.memory import PagedKVCache
from benchmark.mem_sweep import (A100_KV_GB, BLOCK_SIZE, C2G_BANDWIDTH, KV_BYTES_PER_TOKEN,
                                 MAX_BATCH_TOKENS, MAX_NUM_SEQS, MODEL)
from benchmark.perf_model import PerfModel
from benchmark.policies import POLICIES
from benchmark.scheduler.greedy import GreedyScheduler
from benchmark.struct import Clock
from benchmark.tracelab import load_tracelab

heads = load_tracelab(provider='codex')[0][:200]   # closed-loop segment chains
clock = Clock()
mem = PagedKVCache(clock, BLOCK_SIZE,
                   num_blocks=int(A100_KV_GB * 1e9 / (KV_BYTES_PER_TOKEN * BLOCK_SIZE)),
                   kv_bytes_per_token=KV_BYTES_PER_TOKEN, c2g_bandwidth=C2G_BANDWIDTH)
perf = PerfModel('single-gpu', MODEL, 'tp1')
stats = run(clock, heads, GreedyScheduler(clock, max_batch_tokens=MAX_BATCH_TOKENS, max_num_seqs=MAX_NUM_SEQS),
            perf, POLICIES['srpt'](mem, perf), concurrency=16)
print(stats['mean_turn_latency'], stats['p99_turn_latency'])
```

`cluster_sweep.run_job` shows the multi-GPU wiring with `Engine`, a dispatcher and `run_event_loop`.
